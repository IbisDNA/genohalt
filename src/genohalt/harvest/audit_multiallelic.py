"""Independent gnomAD v4.1.1 allele-dominance audit for multiallelic dbSNP passports.

Eliminates paper-to-passport circularity when a dbSNP 156+ rsID has >1 SNV alternate:
- Single-alt sites pass unchanged.
- Multiallelic SNV sites are audited across ALL SNV alternates at the same GRCh38
  (chrom, pos, ref) via gnomAD v4.1.1 joint records (cached in cache/gnomad_detail/).
  A multiallelic SNV is promoted automatically ONLY when ALL FOUR hold from gnomAD alone:
    1. Exactly one SNV alt passes joint QC (filters == []) with joint AF >= 0.05.
    2. Joint site coverage is solid (AN >= 50,000).
    3. Every sibling SNV alt at that coordinate is either not_found or joint AF < 0.001.
    4. Canonical pair is chosen purely from that dominant gnomAD alt independently of the
       paper (if the passport's chosen alt differs from dom_alt, it is rejected as
       rejected_paper_alt_mismatch rather than blessing the paper's pair).
- Singleton/filtered traps (chosen alt ac0/not_found/AF<0.001 while another alt >= 0.01)
  are rejected. Unresolved errors are quarantined rather than treated as proven absence.

Run: PYTHONPATH=src python3 -m genohalt.harvest.audit_multiallelic
"""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import gwas_v2
from .. import contracts as C

RAW = Path("data/raw")
MANIFESTS = Path("data/manifests")

MIN_DOMINANT_AF = 0.05
MIN_JOINT_AN = 50_000
MAX_SIBLING_AF = 0.001
# gnomAD v4.1.1 joint metadata annotations (not site QC failures when exome/genome pass filters=[])
_JOINT_META_TAGS = frozenset({"discrepant_frequencies", "not_called_in_exomes", "not_called_in_genomes"})


def _passes_site_qc(d: dict[str, Any]) -> bool:
    if d.get("status") != "found":
        return False
    j_bad = [f for f in (d.get("filters") or []) if f not in _JOINT_META_TAGS]
    if j_bad:
        return False
    if d.get("exome_filters") or d.get("genome_filters"):
        return False
    return True


def _all_grch38_snv_alts(refsnp: dict[str, Any]) -> tuple[str, int, str, list[str], int] | None:
    for pl in refsnp.get("primary_snapshot_data", {}).get("placements_with_allele", []) or []:
        chrom = gwas_v2._GRCH38_ACCS.get(pl.get("seq_id", ""))
        if chrom is None or chrom == "MT":
            continue
        ref_bases: set[str] = set()
        snv_alts: set[str] = set()
        raw_alts: set[str] = set()
        pos: int | None = None
        for al in pl.get("alleles", []) or []:
            spdi = (al.get("allele") or {}).get("spdi") or {}
            d = str(spdi.get("deleted_sequence", "")).upper()
            i = str(spdi.get("inserted_sequence", "")).upper()
            if spdi.get("position") is not None:
                pos = int(spdi["position"])
            if d == i:
                ref_bases.add(d)
            else:
                raw_alts.add(i)
                if len(i) == 1 and i in C.COMPLEMENT_BASE:
                    snv_alts.add(i)
        if pos is None or len(ref_bases) != 1:
            continue
        ref = next(iter(ref_bases))
        if len(ref) != 1 or ref not in C.COMPLEMENT_BASE:
            continue
        snv_alts.discard(ref)
        if snv_alts:
            return chrom, pos + 1, ref, sorted(snv_alts), len(raw_alts)
    return None


def _check_entry(
    entry: tuple[str, dict[str, Any], str, int, str, list[str], int],
    cache_dir: Path,
    *,
    sleep_s: float = 0.35,
) -> tuple[str, dict[str, Any], str, dict[str, Any]]:
    rsid, pp, chrom, pos, ref, snv_alts, raw_alt_count = entry
    chosen_alt = pp["placements"]["GRCh38"]["alts"][0]
    details: dict[str, dict[str, Any]] = {}
    for alt in snv_alts:
        vid = f"{chrom}-{pos}-{ref}-{alt}"
        cache = cache_dir / "gnomad_detail" / f"{vid}.json"
        if not cache.exists() and sleep_s > 0:
            time.sleep(sleep_s)
        details[alt] = gwas_v2.fetch_gnomad_joint_detail(vid, cache_dir)

    af_by_alt = {a: d["af"] for a, d in details.items()}
    an_by_alt = {a: d["an"] for a, d in details.items()}
    status_by_alt = {a: d["status"] for a, d in details.items()}
    filters_by_alt = {a: d["filters"] for a, d in details.items()}
    max_pop_af_by_alt = {a: d["max_pop_af"] for a, d in details.items()}

    # If any API call returned transient error, quarantine rather than making a false call
    if any(d["status"] == "error" for d in details.values()):
        status = "quarantined_api_error"
    else:
        chosen_d = details.get(chosen_alt) or {"status": "not_found", "af": 0.0, "an": 0, "filters": []}
        other_max_af = max((d["af"] for a, d in details.items() if a != chosen_alt), default=0.0)
        # Rule 1: exactly one alt passes site QC (joint non-meta filters == [] and exome/genome filters == []) with joint AF >= 0.05
        passing_dom = [
            a for a, d in details.items()
            if _passes_site_qc(d) and d["af"] >= MIN_DOMINANT_AF
        ]
        if (
            chosen_d["af"] < MAX_SIBLING_AF or chosen_d["status"] in ("ac0", "not_found")
        ) and other_max_af >= 0.01:
            status = "rejected_singleton_or_filtered_trap"
        elif len(passing_dom) == 1:
            dom_alt = passing_dom[0]
            dom_d = details[dom_alt]
            siblings_ok = all(
                d["status"] == "not_found" or d["af"] < MAX_SIBLING_AF
                for a, d in details.items()
                if a != dom_alt
            )
            if dom_d["an"] >= MIN_JOINT_AN and siblings_ok:
                if chosen_alt != dom_alt:
                    status = "rejected_paper_alt_mismatch"
                else:
                    status = "rescued_dominant_gnomad"
            else:
                status = "rejected_ambiguous_multiallelic"
        else:
            status = "rejected_ambiguous_multiallelic"

    rec = {
        "rsid": rsid,
        "chosen_alt": chosen_alt,
        "has_indel_alt": raw_alt_count > len(snv_alts),
        "af_by_alt": af_by_alt,
        "an_by_alt": an_by_alt,
        "max_pop_af_by_alt": max_pop_af_by_alt,
        "status_by_alt": status_by_alt,
        "filters_by_alt": filters_by_alt,
        "exome_filters_by_alt": {a: d.get("exome_filters", []) for a, d in details.items()},
        "genome_filters_by_alt": {a: d.get("genome_filters", []) for a, d in details.items()},
        "reason": status,
    }
    return rsid, pp, status, rec


def audit_passports(
    passports_path: Path = RAW / "seeds" / "cp4_passports.json",
    out_path: Path = RAW / "seeds" / "cp4_passports_audited.json",
    report_path: Path = MANIFESTS / "cp4-passport-audit.json",
    cache_dir: Path = RAW / "cache",
    *,
    workers: int = 1,
    sleep_s: float = 0.35,
) -> dict[str, Any]:
    passports = json.loads(passports_path.read_text())
    stats: Counter[str] = Counter()
    rejected: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    rescued: list[dict[str, Any]] = []
    kept: dict[str, dict[str, Any]] = {}
    multi_todo: list[tuple[str, dict[str, Any], str, int, str, list[str], int]] = []

    for rsid, pp in sorted(passports.items()):
        rp = cache_dir / "refsnp" / f"{rsid}.json"
        if not rp.exists():
            stats["missing_refsnp_cache_kept"] += 1
            kept[rsid] = pp
            continue
        info = _all_grch38_snv_alts(json.loads(rp.read_text()))
        if info is None:
            stats["unplaced_dropped"] += 1
            continue
        chrom, pos, ref, snv_alts, raw_alt_count = info
        if len(snv_alts) == 1 and raw_alt_count == 1:
            stats["single_alt_kept"] += 1
            kept[rsid] = pp
            continue
        stats["multiallelic_audited"] += 1
        multi_todo.append((rsid, pp, chrom, pos, ref, snv_alts, raw_alt_count))

    print(f"[audit] single_alt={stats['single_alt_kept']} multiallelic_to_audit={len(multi_todo)}", flush=True)
    lock = threading.Lock()
    done = 0

    if workers <= 1:
        iterator = (_check_entry(e, cache_dir, sleep_s=sleep_s) for e in multi_todo)
        for rsid, pp, status, rec in iterator:
            done += 1
            stats[status] += 1
            if status == "rescued_dominant_gnomad":
                kept[rsid] = pp
                rescued.append(rec)
            elif status.startswith("quarantined_"):
                quarantined.append(rec)
            else:
                rejected.append(rec)
            if done % 25 == 0 or done == len(multi_todo):
                print(
                    f"[audit] {done}/{len(multi_todo)} rescued={stats['rescued_dominant_gnomad']} "
                    f"quar={stats['quarantined_api_error']} "
                    f"rej_trap={stats['rejected_singleton_or_filtered_trap']} "
                    f"rej_mismatch={stats['rejected_paper_alt_mismatch']} "
                    f"rej_amb={stats['rejected_ambiguous_multiallelic']}",
                    flush=True,
                )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for rsid, pp, status, rec in ex.map(lambda e: _check_entry(e, cache_dir, sleep_s=sleep_s), multi_todo):
                with lock:
                    done += 1
                    stats[status] += 1
                    if status == "rescued_dominant_gnomad":
                        kept[rsid] = pp
                        rescued.append(rec)
                    elif status.startswith("quarantined_"):
                        quarantined.append(rec)
                    else:
                        rejected.append(rec)
                    if done % 50 == 0 or done == len(multi_todo):
                        print(
                            f"[audit] {done}/{len(multi_todo)} rescued={stats['rescued_dominant_gnomad']} "
                            f"quar={stats['quarantined_api_error']} "
                            f"rej_trap={stats['rejected_singleton_or_filtered_trap']} "
                            f"rej_mismatch={stats['rejected_paper_alt_mismatch']} "
                            f"rej_amb={stats['rejected_ambiguous_multiallelic']}",
                            flush=True,
                        )

    out_path.write_text(json.dumps(kept))
    quar_path = out_path.with_name("cp4_passports_quarantined.json")
    quar_path.write_text(json.dumps(quarantined, indent=2) + "\n")
    report = {
        "rules": {
            "min_dominant_joint_af": MIN_DOMINANT_AF,
            "min_joint_an": MIN_JOINT_AN,
            "max_sibling_joint_af": MAX_SIBLING_AF,
            "require_clean_site_qc": True,
            "allowed_joint_meta_tags": sorted(_JOINT_META_TAGS),
            "independent_of_paper": True,
        },
        "input_passports": len(passports),
        "output_passports": len(kept),
        "rescued_total": len(rescued),
        "quarantined_total": len(quarantined),
        "rejected_total": len(rejected),
        "stats": dict(stats),
        "rescued_sample": rescued[:25],
        "rejected_sample": rejected[:50],
        "quarantined_sample": quarantined[:50],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_sample")}, indent=2), flush=True)
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--sleep", type=float, default=0.35)
    args = ap.parse_args()
    audit_passports(workers=args.workers, sleep_s=args.sleep)
