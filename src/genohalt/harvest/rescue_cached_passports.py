"""Batch-resolve all cached RefSNP JSONs via gnomAD v4.1.1 joint records (zero NCBI calls, zero paper circularity).

Uses aliased GraphQL batching (12 variants/POST) into cache/gnomad_detail/ so ~3-4k variant
queries complete in a few minutes without rate-limit poison. Never caches transient errors.
Applies the strict 4-part independent gnomAD-dominant rescue rule for all multiallelic SNVs:
  1. Exactly one SNV alt passes site QC (clean exome/genome + no non-meta joint filters) with joint AF >= 0.05.
  2. Joint AN >= 50,000.
  3. Every sibling SNV alt is either not_found or joint AF < 0.001.
  4. Canonical pair is chosen purely from that dominant gnomAD alt independently of the paper
     (any existing passport choosing a different alt is rejected as rejected_paper_alt_mismatch).

Run: PYTHONPATH=src python3 -m genohalt.harvest.rescue_cached_passports
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from . import audit_multiallelic as AM, gwas_v2
from .. import contracts as C

RAW = Path("data/raw")
MANIFESTS = Path("data/manifests")
BATCH_SIZE = 12


def _extract_joint_rec(variant: dict[str, Any] | None) -> dict[str, Any]:
    if not variant or not variant.get("joint"):
        return {
            "status": "not_found",
            "an": 0,
            "ac": 0,
            "af": 0.0,
            "filters": [],
            "exome_filters": [],
            "genome_filters": [],
            "max_pop_af": 0.0,
            "populations": gwas_v2._extract_pop_eaf(variant),
        }
    j = variant["joint"]
    ac = int(j.get("ac") or 0)
    an = int(j.get("an") or 0)
    af = round(ac / an, 8) if an > 0 else 0.0
    filters = list(j.get("filters") or [])
    exome = variant.get("exome") or {}
    genome = variant.get("genome") or {}
    exome_filters = list(exome.get("filters") or [])
    genome_filters = list(genome.get("filters") or [])
    pops = gwas_v2._extract_pop_eaf(variant)
    is_ac0 = (
        ac == 0
        or "AC0" in filters
        or ("AC0" in exome_filters and not genome)
        or ("AC0" in genome_filters and not exome)
    )
    return {
        "status": "ac0" if is_ac0 else "found",
        "an": an,
        "ac": ac,
        "af": af,
        "filters": filters,
        "exome_filters": exome_filters,
        "genome_filters": genome_filters,
        "max_pop_af": round(max(pops.values()), 6) if pops else 0.0,
        "populations": pops,
    }


def _fetch_batch(vids: list[str], cache_dir: Path, *, max_retries: int = 5) -> dict[str, dict[str, Any]]:
    """Fetch a batch of variant IDs via aliased GraphQL POST. Returns only confirmed results."""
    parts = []
    for i, vid in enumerate(vids):
        parts.append(
            f'v{i}: variant(dataset: gnomad_r4, variantId: "{vid}") {{ '
            "variantId joint { ac an filters populations { id ac an } } "
            "exome { ac an filters populations { id ac an } } "
            "genome { ac an filters populations { id ac an } } }"
        )
    query = "query B { " + " ".join(parts) + " }"
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                gwas_v2.GNOMAD_API,
                data=json.dumps({"query": query}).encode(),
                headers={"Content-Type": "application/json", "User-Agent": gwas_v2.USER_AGENT},
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                payload = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(min(30.0, 2.0 * (2 ** attempt)))
                continue
            return {}
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                continue
            return {}
        data = payload.get("data")
        if not isinstance(data, dict):
            if attempt < max_retries - 1:
                time.sleep(min(25.0, 2.0 * (2 ** attempt)))
                continue
            return {}
        # Verify any GraphQL errors are strictly "Variant not found" — otherwise retry smaller/later
        errs = payload.get("errors") or []
        bad_errs = [e for e in errs if "not found" not in str(e.get("message", "")).lower()]
        out: dict[str, dict[str, Any]] = {}
        bad_aliases = {
            str(e["path"][0]) for e in bad_errs if isinstance(e.get("path"), list) and e["path"]
        }
        detail_dir = cache_dir / "gnomad_detail"
        detail_dir.mkdir(parents=True, exist_ok=True)
        for i, vid in enumerate(vids):
            alias = f"v{i}"
            if alias not in data:
                continue
            if alias in bad_aliases:
                continue
            if bad_errs and not bad_aliases and data[alias] is None:
                # Unattributed non-"not found" error: do NOT cache None as confirmed not_found
                continue
            rec = _extract_joint_rec(data[alias])
            (detail_dir / f"{vid}.json").write_text(json.dumps(rec))
            out[vid] = rec
        return out
    return {}


def _build_passport_from_refsnp(
    rsid: str, refsnp: dict[str, Any], chrom: str, pos: int, ref: str, alt: str, eaf: dict[str, float]
) -> dict[str, Any] | None:
    if not eaf:
        return None
    p38 = {"chromosome": chrom, "position": pos, "ref": ref, "alts": [alt]}
    p37 = gwas_v2._placement(refsnp, gwas_v2._GRCH37_ACCS, preferred_alleles={ref, alt})
    forward = sorted([ref, alt])
    aliases = []
    for merge in refsnp.get("dbsnp1_merges", []) or []:
        merged = merge.get("merged_rsid")
        if merged:
            aliases.append(f"rs{merged}")
    pp = {
        "rsid": rsid,
        "gene": "",
        "aliases": sorted(set(aliases) - {rsid}),
        "forward_alleles": forward,
        "palindromic": "".join(forward) in {"AT", "CG"},
        "placements": {"GRCh37": p37, "GRCh38": p38},
        "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": eaf},
    }
    try:
        C.validate_variant_passport(pp)
    except ValueError:
        return None
    return pp


def main() -> int:
    cache_dir = RAW / "cache"
    detail_dir = cache_dir / "gnomad_detail"
    detail_dir.mkdir(parents=True, exist_ok=True)
    refsnp_dir = cache_dir / "refsnp"
    pp_path = RAW / "seeds" / "cp4_passports.json"
    out_path = RAW / "seeds" / "cp4_passports_audited.json"
    quar_path = RAW / "seeds" / "cp4_passports_quarantined.json"
    report_path = MANIFESTS / "cp4-passport-audit.json"

    existing: dict[str, dict[str, Any]] = json.loads(pp_path.read_text()) if pp_path.exists() else {}
    cached_rsids = sorted(p.stem for p in refsnp_dir.glob("rs*.json"))
    print(f"[rescue] cached_refsnp={len(cached_rsids)} existing_passports={len(existing)}", flush=True)

    # Parse GRCh38 SNV info for every cached RefSNP (purely local, fast)
    parsed: dict[str, tuple[str, int, str, list[str], int]] = {}
    need_vids: list[str] = []
    seen_vids: set[str] = set()
    for rsid in cached_rsids:
        try:
            rs = json.loads((refsnp_dir / f"{rsid}.json").read_text())
        except Exception:
            continue
        info = AM._all_grch38_snv_alts(rs)
        if info is None:
            continue
        chrom, pos, ref, snv_alts, raw_n = info
        parsed[rsid] = (chrom, pos, ref, snv_alts, raw_n)
        # Existing single-alt passports already have verified AF; audit all multiallelic + all unbuilt
        is_single = len(snv_alts) == 1 and raw_n == 1
        if rsid in existing and is_single:
            continue
        for alt in snv_alts:
            vid = f"{chrom}-{pos}-{ref}-{alt}"
            if vid not in seen_vids and not (detail_dir / f"{vid}.json").exists():
                seen_vids.add(vid)
                need_vids.append(vid)

    print(f"[rescue] parsed={len(parsed)} missing_gnomad_detail_vids={len(need_vids)}", flush=True)
    # Fetch missing gnomAD joint details in polite aliased batches
    for i in range(0, len(need_vids), BATCH_SIZE):
        batch = need_vids[i : i + BATCH_SIZE]
        got = _fetch_batch(batch, cache_dir)
        # Fallback to single-item retries for any missed variant in batch (e.g. partial GraphQL error)
        missed = [v for v in batch if v not in got and not (detail_dir / f"{v}.json").exists()]
        if missed:
            time.sleep(1.5)
            for v in missed:
                _fetch_batch([v], cache_dir, max_retries=3)
                time.sleep(0.25)
        if (i // BATCH_SIZE + 1) % 25 == 0 or i + BATCH_SIZE >= len(need_vids):
            done = min(len(need_vids), i + BATCH_SIZE)
            print(f"[rescue] gnomad_batch {done}/{len(need_vids)} fetched_last={len(got)}/{len(batch)}", flush=True)
        time.sleep(0.65)

    # Audit every cached RefSNP purely from gnomad_detail (ZERO paper circularity!)
    stats: Counter[str] = Counter()
    all_passports = dict(existing)
    audited: dict[str, dict[str, Any]] = {}
    rescued: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []

    for rsid in cached_rsids:
        if rsid not in parsed:
            if rsid in existing:
                stats["existing_no_parsed_grch38_dropped"] += 1
            else:
                stats["unbuilt_unplaced_or_indel"] += 1
            continue
        chrom, pos, ref, snv_alts, raw_n = parsed[rsid]
        is_single = len(snv_alts) == 1 and raw_n == 1
        if rsid in existing and is_single:
            stats["single_alt_kept"] += 1
            audited[rsid] = existing[rsid]
            continue

        details: dict[str, dict[str, Any]] = {}
        missing_any = False
        for alt in snv_alts:
            vid = f"{chrom}-{pos}-{ref}-{alt}"
            dp = detail_dir / f"{vid}.json"
            if not dp.exists():
                missing_any = True
                break
            details[alt] = json.loads(dp.read_text())
        if missing_any:
            stats["quarantined_api_error"] += 1
            quarantined.append({"rsid": rsid, "reason": "quarantined_api_error"})
            continue

        if is_single:
            alt = snv_alts[0]
            d = details[alt]
            if d["status"] == "found" and d["populations"]:
                rs_json = json.loads((refsnp_dir / f"{rsid}.json").read_text())
                pp = _build_passport_from_refsnp(rsid, rs_json, chrom, pos, ref, alt, d["populations"])
                if pp is not None:
                    stats["single_alt_new_built"] += 1
                    all_passports[rsid] = pp
                    audited[rsid] = pp
                else:
                    stats["single_alt_invalid_passport"] += 1
            else:
                stats["single_alt_absent_or_ac0"] += 1
            continue

        # Multiallelic SNV: strict 4-part independent gnomAD-dominant rule!
        stats["multiallelic_audited"] += 1
        chosen_alt = existing[rsid]["placements"]["GRCh38"]["alts"][0] if rsid in existing else None
        other_max_af = max((d["af"] for a, d in details.items() if a != chosen_alt), default=0.0) if chosen_alt else 0.0
        passing_dom = [a for a, d in details.items() if AM._passes_site_qc(d) and d["af"] >= AM.MIN_DOMINANT_AF]

        if chosen_alt is not None and (
            (details.get(chosen_alt) or {"af": 0.0, "status": "not_found"})["af"] < AM.MAX_SIBLING_AF
            or (details.get(chosen_alt) or {"status": "not_found"})["status"] in ("ac0", "not_found")
        ) and other_max_af >= 0.01:
            reason = "rejected_singleton_or_filtered_trap"
        elif len(passing_dom) == 1:
            dom_alt = passing_dom[0]
            dom_d = details[dom_alt]
            siblings_ok = all(
                d["status"] == "not_found" or d["af"] < AM.MAX_SIBLING_AF
                for a, d in details.items()
                if a != dom_alt
            )
            if dom_d["an"] >= AM.MIN_JOINT_AN and siblings_ok:
                if chosen_alt is not None and chosen_alt != dom_alt:
                    reason = "rejected_paper_alt_mismatch"
                elif rsid in existing:
                    reason = "rescued_dominant_gnomad"
                    audited[rsid] = existing[rsid]
                else:
                    rs_json = json.loads((refsnp_dir / f"{rsid}.json").read_text())
                    pp = _build_passport_from_refsnp(rsid, rs_json, chrom, pos, ref, dom_alt, dom_d["populations"])
                    if pp is not None:
                        reason = "built_dominant_gnomad"
                        all_passports[rsid] = pp
                        audited[rsid] = pp
                    else:
                        reason = "rejected_ambiguous_multiallelic"
            else:
                reason = "rejected_ambiguous_multiallelic"
        else:
            reason = "rejected_ambiguous_multiallelic"

        stats[reason] += 1
        rec = {
            "rsid": rsid,
            "chosen_alt": chosen_alt or (passing_dom[0] if len(passing_dom) == 1 else None),
            "af_by_alt": {a: d["af"] for a, d in details.items()},
            "an_by_alt": {a: d["an"] for a, d in details.items()},
            "status_by_alt": {a: d["status"] for a, d in details.items()},
            "exome_filters_by_alt": {a: d.get("exome_filters", []) for a, d in details.items()},
            "genome_filters_by_alt": {a: d.get("genome_filters", []) for a, d in details.items()},
            "reason": reason,
        }
        if reason in ("rescued_dominant_gnomad", "built_dominant_gnomad"):
            rescued.append(rec)
        else:
            rejected.append(rec)

    pp_path.write_text(json.dumps(all_passports))
    out_path.write_text(json.dumps(audited))
    quar_path.write_text(json.dumps(quarantined, indent=2) + "\n")
    report = {
        "rules": {
            "min_dominant_joint_af": AM.MIN_DOMINANT_AF,
            "min_joint_an": AM.MIN_JOINT_AN,
            "max_sibling_joint_af": AM.MAX_SIBLING_AF,
            "require_clean_site_qc": True,
            "allowed_joint_meta_tags": sorted(AM._JOINT_META_TAGS),
            "independent_of_paper": True,
        },
        "input_cached_refsnp": len(cached_rsids),
        "input_passports": len(all_passports),
        "output_passports": len(audited),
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
