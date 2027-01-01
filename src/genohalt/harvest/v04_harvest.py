"""GenoHalt v0.4 corpus expansion, endpoint tagging, natural-defect screening & OR quarantine.

Extends the verified CC0/CC BY PMC XML corpus WITHOUT mutating any v0.3.* ledgers or seeds:
  - Reuses all verified articles from cp4-license-ledger.csv and scans cached data/raw/pmc_xml/.
  - Optionally harvests fresh Europe PMC pools targeting diverse disease/quantitative endpoints,
    explicit genetic models (dominant/recessive/additive), specimen terms (serum/plasma/urine),
    anchored palindromes, and retraction/corrigendum primary research articles.
  - Strict JATS <license> verification (CC0 or CC BY only; zero NC/ND/SA).
  - Extracts canonical 2-8 word endpoints per (pmcid, table_id) via harvest.endpoints.
  - Builds NCBI RefSNP + gnomAD v4.1.1 passports with strict independent multiallelic hygiene
    (dominant joint AF >= 0.05, AN >= 50,000, max sibling AF <= 0.001, clean site QC),
    prioritizing fresh PMCIDs disjoint from v0.3.* (round-robin cap per PMCID).
  - Runs natural_screen triage -> data/manifests/v0.4-triage-summary.csv.
  - Runs math_checks OR-mismatch quarantine -> data/manifests/v0.4-or-mismatch-quarantine.csv.
  - Writes data/manifests/v0.4-license-ledger.csv, data/manifests/v0.4-harvest-summary.json,
    data/raw/seeds/v04_candidates.jsonl, data/raw/seeds/v04_passports_audited.json, and
    data/raw/seeds/v04_distractor_bank.json.

Run:
  # Local cache-only pass (0 network):
  PYTHONPATH=src python3 -m genohalt.harvest.v04_harvest --offline-only
  # Full expansion pass (Europe PMC + RefSNP + gnomAD):
  PYTHONPATH=src python3 -m genohalt.harvest.v04_harvest
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import (
    audit_multiallelic as AM,
    cp4_harvest as CH,
    endpoints as EP,
    gwas_v2,
    natural_screen as NS,
    or_quarantine as OQ,
    pmc_xml,
    rescue_cached_passports as RCP,
)
from .. import contracts as C, smoke_builder as SB

RS_RE = CH.RS_RE
MODEL_RE = re.compile(r"\b(dominant|recessive|additive|codominant|overdominant)\b", re.I)
SPECIMEN_RE = re.compile(r"\b(serum|plasma|whole blood|saliva|urine|cerebrospinal fluid|synovial fluid|biopsy|buccal)\b", re.I)
EXT_EA_HDR_RE = re.compile(
    r"\b(effect|risk|coded|tested|minor)\s+allele\b|alleles\s*\|\s*risk\b|"
    r"\ballele(?:s)?\s*\(\s*(?:non[-\s]?risk\s*/\s*risk|risk\s*/\s*non[-\s]?risk|minor\s*/\s*major)\s*\)|"
    r"\bcoded\s*/\s*non[-\s]?coded\s+allele\b|\beffect\s+allele\s*\(\s*a1\s*\)|^m/m$|^allele\b",
    re.I,
)
_VERIFIED_A1_PMCIDS = frozenset({"PMC10647220", "PMC11884146", "PMC10033677", "PMC11184693"})

V04_QUERIES: dict[str, str] = {
    "effect_allele_v04": (
        '("effect allele" OR "risk allele" OR "coded allele" OR "other allele") '
        'AND ("odds ratio" OR "95% CI") AND (rs OR SNP OR GWAS) '
        'AND (diabetes OR cancer OR glaucoma OR asthma OR arthritis OR stroke OR epilepsy OR depression '
        'OR kidney OR psoriasis OR migraine OR osteoporosis OR colitis OR Alzheimer OR Parkinson OR hypertension) '
        'AND OPEN_ACCESS:y AND HAS_FT:y'
    ),
    "effect_allele_quant_v04": (
        '("effect allele" OR "risk allele" OR "coded allele") '
        'AND ("odds ratio" OR "95% CI") AND ("body mass index" OR cholesterol OR "blood pressure" '
        'OR "bone mineral density" OR "uric acid" OR "telomere" OR "hearing loss" OR "birth weight" '
        'OR "atrial fibrillation" OR "heart failure" OR "periodontitis" OR "endometriosis" '
        'OR "macular degeneration" OR "atopic dermatitis" OR "thyroid") '
        'AND OPEN_ACCESS:y AND HAS_FT:y'
    ),
    "genetic_model_v04": (
        '("dominant model" OR "recessive model" OR "additive model") '
        'AND ("effect allele" OR "risk allele" OR "odds ratio") '
        'AND ("95% CI") AND (SNP OR polymorphism OR rs) '
        'AND OPEN_ACCESS:y AND HAS_FT:y'
    ),
    "specimen_v04": (
        '("serum" OR "plasma" OR "urine" OR "saliva") '
        'AND ("effect allele" OR "risk allele") AND ("odds ratio" OR "95% CI") '
        'AND (SNP OR polymorphism OR GWAS) '
        'AND OPEN_ACCESS:y AND HAS_FT:y'
    ),
    "provenance_primary_v04": (
        '(PUB_TYPE:"Retracted Publication" OR TITLE:"Retracted:" OR TITLE:"Retraction:" '
        'OR TITLE:"Corrigendum:" OR TITLE:"Erratum:" OR "article has been retracted" OR "erratum") '
        'AND ("odds ratio" OR "95% CI" OR GWAS OR SNP) '
        'AND OPEN_ACCESS:y AND HAS_FT:y'
    ),
    "anchored_pal_v04": (
        '("GRCh38" OR "GRCh37" OR "hg38" OR "hg19" OR "HGVS" OR "SPDI" OR "flanking sequence") '
        'AND ("effect allele" OR "risk allele") AND ("odds ratio" OR "95% CI") '
        'AND (SNP OR rs) AND OPEN_ACCESS:y AND HAS_FT:y'
    ),
}

LEDGER_FIELDS = [
    "pmcid", "pmid", "doi", "license_class", "license_uri", "sha256",
    "fetched_at", "source_url", "pool", "is_v04_new", "canonical_endpoint",
    "endpoint_source", "endpoint_families", "has_genetic_model", "has_specimen",
    "has_prov_primary", "n_tables", "n_or_rows", "n_ea_rows", "n_ci_excl_one_rows",
    "n_passages",
]


def _extract_table_rows_v04(article: dict[str, Any], pmcid: str) -> tuple[list[dict[str, Any]], int]:
    """Extract rectangular OR/HR/RR table rows with rsIDs, extended EA hints, model & specimen tags."""
    out: list[dict[str, Any]] = []
    ea_rows = 0
    for t in article.get("tables", []):
        headers = [str(h) for h in t.get("headers", [])]
        if not headers or SB._header_dups(headers):
            continue
        low = [re.sub(r"\s+", " ", h).strip().lower() for h in headers]
        has_ea_col = any(
            EXT_EA_HDR_RE.search(h) and not SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h)
            for h in low
        ) or (
            pmcid in _VERIFIED_A1_PMCIDS and any(h == "a1" for h in low)
        )
        t_ctx = " ".join([str(t.get("caption", "")), " ".join(headers)])
        t_models = sorted({m.lower() for m in MODEL_RE.findall(t_ctx)})
        t_specs = sorted({m.lower() for m in SPECIMEN_RE.findall(t_ctx)})
        for ri, row in enumerate(t.get("rows", [])):
            row = [str(c) for c in row]
            if len(row) != len(headers):
                continue
            rsid_m = None
            for ci, cell in enumerate(row):
                m = RS_RE.search(cell)
                if m:
                    rsid_m = (m.group(0), ci)
                    break
            if not rsid_m:
                continue
            rsid, rs_col = rsid_m
            est = lo = hi = None
            mode = None
            est_cell = ci_cell = None
            col = ""
            for ci, cell in enumerate(row):
                if not SB.OR_HEADER_RE.search(low[ci]):
                    continue
                if SB.PRIOR_OR_PUBLISHED_HDR_RE.search(low[ci]) or SB.GENOTYPE_CONTRAST_OR_RE.search(low[ci]):
                    continue
                mm = NS._OR_CI_RE.match(cell.strip())
                if mm:
                    est, lo, hi = (float(x) for x in mm.groups())
                    mode, est_cell = "combined", ci
                    col = headers[ci]
                    break
            if est is None:
                ei = next(
                    (
                        i for i, h in enumerate(low)
                        if SB.OR_HEADER_RE.search(h)
                        and not SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h)
                        and not SB.GENOTYPE_CONTRAST_OR_RE.search(h)
                    ),
                    None,
                )
                cidx = next(
                    (
                        i for i, h in enumerate(low)
                        if ("95% ci" in h or h.strip() == "ci")
                        and not SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h)
                        and not SB.GENOTYPE_CONTRAST_OR_RE.search(h)
                    ),
                    None,
                )
                if ei is not None and cidx is not None:
                    try:
                        est = float(row[ei].replace(",", "").strip())
                    except ValueError:
                        est = None
                    mm = SB.CI_RE.match(row[cidx])
                    if mm and est is not None:
                        lo, hi = float(mm.group(1)), float(mm.group(2))
                        mode, est_cell, ci_cell = "separate", ei, cidx
                        col = headers[ei]
            if not (est is not None and lo is not None and hi is not None and est > 0 and lo > 0 and lo <= est <= hi):
                continue
            row_blob = " ".join(row)
            has_per = bool(re.search(r"\bper\s+[ACGT]\s+allele\b", row_blob, re.I))
            if has_ea_col or has_per:
                ea_rows += 1
            pair = CH._extract_allele_pair(headers, row)
            r_models = sorted(set(t_models) | {m.lower() for m in MODEL_RE.findall(row_blob)})
            r_specs = sorted(set(t_specs) | {m.lower() for m in SPECIMEN_RE.findall(row_blob)})
            out.append({
                "pmcid": pmcid,
                "table_id": t["table_id"],
                "row_idx": ri,
                "rsid": rsid,
                "rs_col": rs_col,
                "row_label": row[0] if row else "",
                "col": col,
                "est": est,
                "lo": lo,
                "hi": hi,
                "mode": mode,
                "est_cell": est_cell,
                "ci_cell": ci_cell,
                "has_ea_hint": bool(has_ea_col or has_per),
                "ci_excludes_one": bool(lo > 1.0 or hi < 1.0),
                "allele_pair": sorted(pair) if pair else None,
                "genetic_models": r_models,
                "specimens": r_specs,
            })
    return out, ea_rows


def _fetch_and_inspect_v04(res: dict[str, Any], raw_dir: Path, pool: str) -> dict[str, Any] | None:
    pmcid = res.get("pmcid")
    if not isinstance(pmcid, str) or not pmcid.startswith("PMC"):
        return None
    fetched = pmc_xml.fetch_xml(pmcid, raw_dir, sleep_s=0.05)
    if fetched is None:
        return None
    data, source_url = fetched
    lic = pmc_xml.parse_license(data)
    if not lic["accepted"]:
        return None
    try:
        art = pmc_xml.parse_jats(data)
    except Exception:
        return None
    rows, ea_rows = _extract_table_rows_v04(art, pmcid)
    if pool in ("effect_allele_v04", "effect_allele_quant_v04", "specimen_v04") and ea_rows == 0:
        return None
    if pool == "genetic_model_v04":
        blob = " ".join([art.get("title", ""), *(str(p.get("text", "")) for p in art.get("passages", [])[:15])])
        if not rows or not MODEL_RE.search(blob):
            return None
    if pool == "anchored_pal_v04" and not rows:
        return None
    if pool == "provenance_primary_v04" and not CH._is_primary_provenance(art, res):
        return None
    return {
        "pmcid": pmcid,
        "pmid": str(res.get("pmid", "") or art.get("pmid", "")),
        "doi": art.get("doi", ""),
        "license_class": lic["license_class"],
        "license_uri": lic["license_uri"],
        "sha256": hashlib.sha256(data).hexdigest(),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_url": source_url,
        "pool": pool,
        "is_v04_new": True,
        "n_tables": len(art.get("tables", [])),
        "n_or_rows": len(rows),
        "n_ea_rows": ea_rows,
        "n_passages": len(art.get("passages", [])),
        "title": res.get("title") or art.get("title", ""),
        "pub_type": str(res.get("pubType", "")),
    }


def _harvest_pool_v04(
    pool: str,
    query: str,
    raw_dir: Path,
    *,
    max_scan: int,
    max_retained: int,
    seen_global: set[str],
    workers: int = 6,
) -> list[dict[str, Any]]:
    cursor = "*"
    scanned = 0
    retained: list[dict[str, Any]] = []
    while scanned < max_scan and len(retained) < max_retained and cursor:
        try:
            payload = CH._search_page(query, cursor=cursor, page_size=min(100, max_scan - scanned))
        except Exception as exc:
            print(f"[{pool}] search error at scanned={scanned}: {exc}", flush=True)
            break
        results = (payload.get("resultList") or {}).get("result") or []
        if not results:
            break
        batch = []
        for res in results:
            scanned += 1
            pmcid = res.get("pmcid")
            if isinstance(pmcid, str) and pmcid.startswith("PMC") and pmcid not in seen_global:
                seen_global.add(pmcid)
                batch.append(res)
        if not batch:
            next_cursor = payload.get("nextCursorMark") or ""
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
            continue
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_and_inspect_v04, res, raw_dir, pool) for res in batch]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    rec = fut.result()
                except Exception:
                    rec = None
                if rec is not None:
                    retained.append(rec)
        print(f"[{pool}] scanned={scanned}/{max_scan} retained={len(retained)}/{max_retained}", flush=True)
        next_cursor = payload.get("nextCursorMark") or ""
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return retained


def _scan_one_cached_xml(p_str: str) -> dict[str, Any] | None:
    p = Path(p_str)
    data = p.read_bytes()
    low = data.lower()
    if b"creativecommons.org/licenses/by/" not in low and b"publicdomain/zero" not in low and b"cc0" not in low and b"cc-by" not in low:
        return None
    lic = pmc_xml.parse_license(data)
    if not lic["accepted"]:
        return None
    try:
        art = pmc_xml.parse_jats(data)
    except Exception:
        return None
    pmcid = p.stem
    rows, ea_rows = _extract_table_rows_v04(art, pmcid)
    is_prov = CH._is_primary_provenance(art, {})
    has_dup = bool(NS.screen_duplicate_headers(art))
    has_sum = bool(NS.screen_table_arithmetic(art))
    has_or_bad = any(
        f["rule"] in ("estimate_outside_ci", "nonpositive_estimate", "nonpositive_ci_bound")
        for f in NS.screen_or_ci_fields(art)
    )
    if not (rows or is_prov or ((has_dup or has_sum or has_or_bad) and RS_RE.search(" ".join(str(c) for t in art.get("tables", []) for r in t.get("rows", []) for c in r)))):
        return None
    return {
        "pmcid": pmcid,
        "pmid": str(art.get("pmid", "")),
        "doi": str(art.get("doi", "")),
        "license_class": lic["license_class"],
        "license_uri": lic["license_uri"],
        "sha256": hashlib.sha256(data).hexdigest(),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_url": p.with_suffix(".src").read_text().strip() if p.with_suffix(".src").exists() else "cache",
        "pool": "cached_xml_promoted",
        "is_v04_new": True,
        "n_tables": len(art.get("tables", [])),
        "n_or_rows": len(rows),
        "n_ea_rows": ea_rows,
        "n_passages": len(art.get("passages", [])),
        "title": art.get("title", ""),
        "pub_type": "",
    }


def _load_v03_pmcids(root: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for name, rel in (
        ("smoke", "data/smoke/smoke_v0.3.1.jsonl"),
        ("val", "data/val/val_v0.3.1.jsonl"),
        ("gold", "data/gold/gold_v0.3.1.jsonl"),
        ("train", "data/train/train_v0.3.2.jsonl"),
    ):
        p = root / rel
        if p.exists():
            pmcids = set()
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    pmcids.add(json.loads(line)["source_packet"]["document_header"]["pmcid"])
            out[name] = pmcids
        else:
            out[name] = set()
    return out


def _build_and_audit_new_passports(
    target_rsids: list[str],
    pair_by_rsid: dict[str, set[str]],
    cache_dir: Path,
    existing_audited: dict[str, dict[str, Any]],
    *,
    max_new_refsnp: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fetch RefSNPs politely + gnomAD v4.1.1 batched joint details + strict 4-part independent audit."""
    audited = dict(existing_audited)
    refsnp_dir = cache_dir / "refsnp"
    detail_dir = cache_dir / "gnomad_detail"
    refsnp_dir.mkdir(parents=True, exist_ok=True)
    detail_dir.mkdir(parents=True, exist_ok=True)

    todo = [r for r in target_rsids if r not in audited and C.RSID_RE.match(r)][:max_new_refsnp]
    if not todo:
        return audited, {"new_todo": 0, "new_built": 0}

    has_key = bool(os.environ.get("NCBI_API_KEY", "").strip())
    min_interval = (1.0 / 8.5) if has_key else (1.0 / 2.7)
    print(
        f"[v04-passports] existing_audited={len(audited)} todo={len(todo)} "
        f"(ncbi_key={'yes' if has_key else 'no'}, pacing={1/min_interval:.1f}/s)",
        flush=True,
    )

    last_ncbi = 0.0
    parsed: dict[str, tuple[dict[str, Any], str, int, str, list[str], int]] = {}
    need_vids: list[str] = []
    seen_vids: set[str] = set()
    fetched_rs = cached_rs = failed_rs = 0

    for idx, rsid in enumerate(todo, 1):
        rp = refsnp_dir / f"{rsid}.json"
        if rp.exists():
            cached_rs += 1
            try:
                rs = json.loads(rp.read_text())
            except Exception:
                failed_rs += 1
                continue
        else:
            wait = min_interval - (time.monotonic() - last_ncbi)
            if wait > 0:
                time.sleep(wait)
            last_ncbi = time.monotonic()
            try:
                rs = gwas_v2.fetch_refsnp(rsid, cache_dir)
                fetched_rs += 1
            except Exception:
                failed_rs += 1
                continue
        info = AM._all_grch38_snv_alts(rs)
        if info is None:
            continue
        chrom, pos, ref, snv_alts, raw_n = info
        parsed[rsid] = (rs, chrom, pos, ref, snv_alts, raw_n)
        for alt in snv_alts:
            vid = f"{chrom}-{pos}-{ref}-{alt}"
            if vid not in seen_vids and not (detail_dir / f"{vid}.json").exists():
                seen_vids.add(vid)
                need_vids.append(vid)
        if idx % 100 == 0 or idx == len(todo):
            print(f"[v04-passports] refsnp {idx}/{len(todo)} fetched={fetched_rs} cached={cached_rs} failed={failed_rs} vids_needed={len(need_vids)}", flush=True)

    # Batch-query missing gnomAD v4.1.1 joint details (12 variants/POST)
    for i in range(0, len(need_vids), RCP.BATCH_SIZE):
        batch = need_vids[i : i + RCP.BATCH_SIZE]
        got = RCP._fetch_batch(batch, cache_dir)
        missed = [v for v in batch if v not in got and not (detail_dir / f"{v}.json").exists()]
        if missed:
            time.sleep(1.2)
            for v in missed:
                RCP._fetch_batch([v], cache_dir, max_retries=3)
                time.sleep(0.25)
        if (i // RCP.BATCH_SIZE + 1) % 25 == 0 or i + RCP.BATCH_SIZE >= len(need_vids):
            print(f"[v04-passports] gnomad {min(len(need_vids), i + RCP.BATCH_SIZE)}/{len(need_vids)} last_ok={len(got)}/{len(batch)}", flush=True)
        time.sleep(0.55)

    # Strict independent 4-part gnomAD-dominant audit (ZERO paper circularity!)
    stats: Counter[str] = Counter()
    for rsid, (rs, chrom, pos, ref, snv_alts, raw_n) in parsed.items():
        details: dict[str, dict[str, Any]] = {}
        missing_any = False
        for alt in snv_alts:
            dp = detail_dir / f"{chrom}-{pos}-{ref}-{alt}.json"
            if not dp.exists():
                missing_any = True
                break
            details[alt] = json.loads(dp.read_text())
        if missing_any:
            stats["quarantined_api_error"] += 1
            continue
        if len(snv_alts) == 1 and raw_n == 1:
            alt = snv_alts[0]
            d = details[alt]
            if d["status"] == "found" and d["populations"]:
                pp = RCP._build_passport_from_refsnp(rsid, rs, chrom, pos, ref, alt, d["populations"])
                if pp is not None:
                    audited[rsid] = pp
                    stats["single_alt_new_built"] += 1
                else:
                    stats["single_alt_invalid"] += 1
            else:
                stats["single_alt_absent_or_ac0"] += 1
            continue

        # Multiallelic SNV: dominant joint AF >= 0.05, AN >= 50,000, max sibling AF <= 0.001, clean QC
        stats["multiallelic_audited"] += 1
        passing_dom = [a for a, d in details.items() if AM._passes_site_qc(d) and d["af"] >= AM.MIN_DOMINANT_AF]
        if len(passing_dom) == 1:
            dom_alt = passing_dom[0]
            dom_d = details[dom_alt]
            siblings_ok = all(
                d["status"] == "not_found" or d["af"] <= AM.MAX_SIBLING_AF
                for a, d in details.items()
                if a != dom_alt
            )
            if dom_d["an"] >= AM.MIN_JOINT_AN and siblings_ok:
                pp = RCP._build_passport_from_refsnp(rsid, rs, chrom, pos, ref, dom_alt, dom_d["populations"])
                if pp is not None:
                    audited[rsid] = pp
                    stats["built_dominant_gnomad"] += 1
                else:
                    stats["rejected_ambiguous_multiallelic"] += 1
            else:
                stats["rejected_ambiguous_multiallelic"] += 1
        else:
            stats["rejected_ambiguous_multiallelic"] += 1

    audit_summary = {
        "rules": {
            "min_dominant_joint_af": AM.MIN_DOMINANT_AF,
            "min_joint_an": AM.MIN_JOINT_AN,
            "max_sibling_joint_af": AM.MAX_SIBLING_AF,
            "require_clean_site_qc": True,
            "independent_of_paper": True,
        },
        "new_todo": len(todo),
        "refsnp_fetched": fetched_rs,
        "refsnp_cached": cached_rs,
        "refsnp_failed": failed_rs,
        "gnomad_vids_queried": len(need_vids),
        "new_passports_built": stats["single_alt_new_built"] + stats["built_dominant_gnomad"],
        "output_audited_passports": len(audited),
        "stats": dict(stats),
    }
    return audited, audit_summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GenoHalt v0.4 corpus expansion & OR-mismatch quarantine")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--manifests-dir", default="data/manifests")
    ap.add_argument("--offline-only", action="store_true", help="Zero network calls; reuse cached XMLs/RefSNPs/gnomAD only")
    ap.add_argument("--skip-cached-scan", action="store_true")
    ap.add_argument("--max-ea-scan", type=int, default=2000)
    ap.add_argument("--max-ea-retain", type=int, default=280)
    ap.add_argument("--max-quant-scan", type=int, default=1200)
    ap.add_argument("--max-quant-retain", type=int, default=150)
    ap.add_argument("--max-model-scan", type=int, default=1200)
    ap.add_argument("--max-model-retain", type=int, default=140)
    ap.add_argument("--max-spec-scan", type=int, default=900)
    ap.add_argument("--max-spec-retain", type=int, default=100)
    ap.add_argument("--max-prov-scan", type=int, default=1000)
    ap.add_argument("--max-prov-retain", type=int, default=55)
    ap.add_argument("--max-ancpal-scan", type=int, default=800)
    ap.add_argument("--max-ancpal-retain", type=int, default=90)
    ap.add_argument("--max-new-refsnp", type=int, default=1100)
    ap.add_argument("--max-rsids-per-new-pmcid", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[3]
    raw_dir = Path(args.raw_dir)
    manifests_dir = Path(args.manifests_dir)
    seeds_dir = raw_dir / "seeds"
    seeds_dir.mkdir(parents=True, exist_ok=True)

    v03_pmcids = _load_v03_pmcids(root)
    v03_heldout = v03_pmcids["gold"] | v03_pmcids["val"] | v03_pmcids["smoke"]
    v03_all = v03_heldout | v03_pmcids["train"]

    # 1. Seed ledger strictly from existing cp4-license-ledger.csv (read-only; never mutated!)
    ledger_by_pmcid: dict[str, dict[str, Any]] = {}
    cp4_led = manifests_dir / "cp4-license-ledger.csv"
    if cp4_led.exists():
        with cp4_led.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pmcid = row.get("pmcid", "")
                if pmcid.startswith("PMC"):
                    r = dict(row)
                    r["is_v04_new"] = False
                    ledger_by_pmcid[pmcid] = r
    seen_global = set(ledger_by_pmcid.keys())

    # 2. Promote valuable un-ledgered cached XMLs (strictly re-verifying license!)
    if not args.skip_cached_scan:
        xml_paths = [
            str(p) for p in sorted((raw_dir / "pmc_xml").glob("PMC*.xml"))
            if p.stem not in seen_global
        ]
        print(f"[v04-harvest] scanning {len(xml_paths)} un-ledgered cached XMLs...", flush=True)
        promoted = 0
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
            for rec in ex.map(_scan_one_cached_xml, xml_paths, chunksize=200):
                if rec is not None:
                    seen_global.add(rec["pmcid"])
                    ledger_by_pmcid[rec["pmcid"]] = rec
                    promoted += 1
        print(f"[v04-harvest] promoted {promoted} cached CC0/CC BY XMLs", flush=True)

    # 3. Fresh targeted Europe PMC harvests (skipped in --offline-only mode)
    if not args.offline_only:
        pool_specs = [
            ("effect_allele_v04", args.max_ea_scan, args.max_ea_retain),
            ("effect_allele_quant_v04", args.max_quant_scan, args.max_quant_retain),
            ("genetic_model_v04", args.max_model_scan, args.max_model_retain),
            ("specimen_v04", args.max_spec_scan, args.max_spec_retain),
            ("provenance_primary_v04", args.max_prov_scan, args.max_prov_retain),
            ("anchored_pal_v04", args.max_ancpal_scan, args.max_ancpal_retain),
        ]
        for pool_name, m_scan, m_ret in pool_specs:
            if m_scan <= 0 or m_ret <= 0:
                continue
            recs = _harvest_pool_v04(
                pool_name, V04_QUERIES[pool_name], raw_dir,
                max_scan=m_scan, max_retained=m_ret, seen_global=seen_global, workers=args.workers,
            )
            for rec in recs:
                ledger_by_pmcid[rec["pmcid"]] = rec

    # 4. Load GWAS Catalog v2 traits (memoized ~2s)
    gwas_traits = EP.load_gwas_trait_by_pmid(raw_dir / "gwas_v2")
    print(f"[v04-harvest] loaded GWAS Catalog traits for {len(gwas_traits)} PMIDs", flush=True)

    # 5. Re-verify license, parse JATS, extract endpoints, extract OR rows & natural defects
    articles_by_pmcid: dict[str, dict[str, Any]] = {}
    all_cands: list[dict[str, Any]] = []
    verified_ledger: list[dict[str, Any]] = []
    empirical_endpoints: list[str] = []
    prov_primary_pmcids: list[str] = []
    model_pmcids: list[str] = []
    specimen_pmcids: list[str] = []
    natural_defect_rsids: list[str] = []

    for pmcid in sorted(ledger_by_pmcid):
        xml_p = raw_dir / "pmc_xml" / f"{pmcid}.xml"
        if not xml_p.exists():
            continue
        raw = xml_p.read_bytes()
        lic = pmc_xml.parse_license(raw)
        if not lic["accepted"]:
            continue
        try:
            art = pmc_xml.parse_jats(raw)
        except Exception:
            continue
        base_rec = ledger_by_pmcid[pmcid]
        pmid = str(base_rec.get("pmid") or art.get("pmid") or "")
        art["pmcid"] = pmcid
        art["pmid"] = pmid
        art["license_class"] = lic["license_class"]
        art["doi"] = art.get("doi") or base_rec.get("doi", "")
        articles_by_pmcid[pmcid] = art

        cands, ea_cnt = _extract_table_rows_v04(art, pmcid)
        ci_excl_cnt = sum(1 for c in cands if c["ci_excludes_one"])
        first_tid = cands[0]["table_id"] if cands else (art["tables"][0]["table_id"] if art.get("tables") else None)
        ep_info = EP.extract_endpoint_for_table(art, first_tid, pmid=pmid, gwas_traits_by_pmid=gwas_traits)
        ep_cache: dict[str, dict[str, Any] | None] = {}
        for c in cands:
            tid = c["table_id"]
            if tid not in ep_cache:
                ep_cache[tid] = EP.extract_endpoint_for_table(art, tid, pmid=pmid, gwas_traits_by_pmid=gwas_traits)
            cep = ep_cache[tid]
            if cep is not None:
                c["canonical_endpoint"] = cep["endpoint"]
                c["endpoint_source"] = cep["source"]
                c["endpoint_families"] = cep["families"]
            else:
                c["canonical_endpoint"] = None
                c["endpoint_source"] = None
                c["endpoint_families"] = []
        all_cands.extend(cands)
        if ep_info is not None:
            empirical_endpoints.append(ep_info["endpoint"])
        for cep in ep_cache.values():
            if cep is not None:
                empirical_endpoints.append(cep["endpoint"])

        blob_head = " ".join([
            art.get("title", ""),
            *(str(p.get("text", "")) for p in art.get("passages", [])[:15]),
            *(str(t.get("caption", "")) for t in art.get("tables", [])),
        ])
        has_model = bool(MODEL_RE.search(blob_head))
        has_spec = bool(SPECIMEN_RE.search(blob_head))
        is_prov = CH._is_primary_provenance(art, {"pubType": base_rec.get("pub_type", "")})
        if has_model:
            model_pmcids.append(pmcid)
        if has_spec:
            specimen_pmcids.append(pmcid)
        if is_prov:
            prov_primary_pmcids.append(pmcid)

        rec = dict(base_rec)
        rec.update({
            "pmid": pmid,
            "doi": art["doi"],
            "license_class": lic["license_class"],
            "license_uri": lic["license_uri"],
            "sha256": rec.get("sha256") or hashlib.sha256(raw).hexdigest(),
            "is_v04_new": bool(base_rec.get("is_v04_new")),
            "canonical_endpoint": ep_info["endpoint"] if ep_info else "",
            "endpoint_source": ep_info["source"] if ep_info else "",
            "endpoint_families": "|".join(ep_info["families"]) if ep_info else "",
            "has_genetic_model": has_model,
            "has_specimen": has_spec,
            "has_prov_primary": is_prov,
            "n_tables": len(art.get("tables", [])),
            "n_or_rows": len(cands),
            "n_ea_rows": ea_cnt,
            "n_ci_excl_one_rows": ci_excl_cnt,
            "n_passages": len(art.get("passages", [])),
        })
        verified_ledger.append(rec)

    # 6. Prioritize rsIDs for fresh passport building (strictly round-robin per PMCID so we maximize fresh docs!)
    existing_audited: dict[str, dict[str, Any]] = {}
    cp4_aud_p = seeds_dir / "cp4_passports_audited.json"
    if cp4_aud_p.exists():
        existing_audited.update(json.loads(cp4_aud_p.read_text(encoding="utf-8")))
    v04_aud_p = seeds_dir / "v04_passports_audited.json"
    if v04_aud_p.exists():
        existing_audited.update(json.loads(v04_aud_p.read_text(encoding="utf-8")))

    by_pmcid_fresh_ea: dict[str, list[str]] = defaultdict(list)
    by_pmcid_fresh_or: dict[str, list[str]] = defaultdict(list)
    by_pmcid_prov: dict[str, list[str]] = defaultdict(list)
    pair_by_rsid: dict[str, set[str]] = {}
    for c in all_cands:
        if c.get("allele_pair") and c["rsid"] not in pair_by_rsid:
            pair_by_rsid[c["rsid"]] = set(c["allele_pair"])
        if c["pmcid"] in v03_all:
            continue
        if c.get("has_ea_hint") and c.get("ci_excludes_one") and c.get("canonical_endpoint"):
            if c["rsid"] not in by_pmcid_fresh_ea[c["pmcid"]]:
                by_pmcid_fresh_ea[c["pmcid"]].append(c["rsid"])
        elif c.get("ci_excludes_one") and c.get("canonical_endpoint"):
            if c["rsid"] not in by_pmcid_fresh_or[c["pmcid"]]:
                by_pmcid_fresh_or[c["pmcid"]].append(c["rsid"])

    for pmcid in prov_primary_pmcids:
        if pmcid in v03_heldout:
            continue
        art = articles_by_pmcid[pmcid]
        blob = " ".join(str(c) for t in art.get("tables", []) for r in t.get("rows", []) for c in r) + " " + " ".join(
            str(p.get("text", "")) for p in art.get("passages", [])
        )
        for rs in RS_RE.findall(blob):
            if rs not in by_pmcid_prov[pmcid]:
                by_pmcid_prov[pmcid].append(rs)
                if len(by_pmcid_prov[pmcid]) >= 3:
                    break

    def _round_robin(groups: dict[str, list[str]], cap_per_doc: int) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for k in range(cap_per_doc):
            for pmcid in sorted(groups):
                lst = groups[pmcid]
                if k < len(lst) and lst[k] not in seen:
                    seen.add(lst[k])
                    out.append(lst[k])
        return out

    # Also prioritize natural defect table rsIDs (duplicate_headers, subgroup_sum_mismatch, estimate_outside_ci)
    for pmcid, art in sorted(articles_by_pmcid.items()):
        if pmcid in v03_heldout:
            continue
        for f in NS.screen_duplicate_headers(art) + NS.screen_table_arithmetic(art) + NS.screen_or_ci_fields(art):
            if f["rule"] in ("duplicate_headers", "subgroup_sum_mismatch", "estimate_outside_ci", "nonpositive_estimate", "nonpositive_ci_bound"):
                hits = RS_RE.findall(f.get("evidence_span", ""))
                for rs in hits[:1]:
                    if rs not in existing_audited:
                        natural_defect_rsids.append(rs)
                        break

    target_rsids: list[str] = []
    seen_t: set[str] = set()
    for rs in (
        _round_robin(by_pmcid_fresh_ea, args.max_rsids_per_new_pmcid)
        + _round_robin(by_pmcid_prov, 3)
        + _round_robin(by_pmcid_fresh_or, 2)
        + natural_defect_rsids[:200]
    ):
        if rs not in seen_t and rs not in existing_audited:
            seen_t.add(rs)
            target_rsids.append(rs)

    if args.offline_only:
        # Resolve any already-cached RefSNPs not yet in existing_audited without hitting network
        refsnp_dir = raw_dir / "cache" / "refsnp"
        offline_todo = [r for r in target_rsids if (refsnp_dir / f"{r}.json").exists()]
        passports, passport_audit = _build_and_audit_new_passports(
            offline_todo, pair_by_rsid, raw_dir / "cache", existing_audited, max_new_refsnp=len(offline_todo)
        )
    else:
        passports, passport_audit = _build_and_audit_new_passports(
            target_rsids, pair_by_rsid, raw_dir / "cache", existing_audited, max_new_refsnp=args.max_new_refsnp
        )

    # 7. Run passport-aware natural_screen triage across all verified v0.4 articles
    triage_flags: list[dict[str, Any]] = []
    for pmcid in sorted(articles_by_pmcid):
        triage_flags.extend(NS.screen_article(articles_by_pmcid[pmcid], passports))

    # 8. Run deterministic math_checks OR-mismatch quarantine across ALL clean SUPPORTS/REFUTES candidates
    q_csv = manifests_dir / "v0.4-or-mismatch-quarantine.csv"
    q_res = OQ.quarantine_clean_candidates(
        all_cands, articles_by_pmcid, passports, only_clean_sr_eligible=True, out_csv=q_csv
    )
    q_keys = q_res["quarantined_keys"]
    hard_keys = q_res["hard_math_defect_keys"]
    for c in all_cands:
        ck = OQ.candidate_key(c)
        c["or_mismatch_quarantined"] = ck in q_keys
        c["hard_math_defect"] = ck in hard_keys

    # 9. Build controlled cross-category distractor bank from empirical canonical endpoints
    bank = EP.build_distractor_bank(empirical_endpoints, include_curated=True, max_per_family=80)

    # 10. Save all v0.4 outputs (zero writes to any v0.3.* files!)
    pmc_xml._write_csv(manifests_dir / "v0.4-license-ledger.csv", verified_ledger, LEDGER_FIELDS)
    NS.write_triage_summary(triage_flags, manifests_dir / "v0.4-triage-summary.csv")
    EP.save_distractor_bank(bank, seeds_dir / "v04_distractor_bank.json")
    (seeds_dir / "v04_passports_audited.json").write_text(json.dumps(passports), encoding="utf-8")
    (manifests_dir / "v0.4-passport-audit.json").write_text(json.dumps(passport_audit, indent=2) + "\n", encoding="utf-8")
    with (seeds_dir / "v04_candidates.jsonl").open("w", encoding="utf-8") as fh:
        for c in all_cands:
            fh.write(json.dumps(c) + "\n")

    # 11. Compute rich headroom summary (explicitly breaking out disjoint-from-v0.3.* articles)
    clean_ep_cands = [
        c for c in all_cands
        if c["has_ea_hint"] and c["ci_excludes_one"] and c["rsid"] in passports
        and c.get("canonical_endpoint") and not c["or_mismatch_quarantined"] and not c["hard_math_defect"]
    ]
    clean_ep_pmcids = {c["pmcid"] for c in clean_ep_cands}
    fresh_clean_ep_pmcids = clean_ep_pmcids - v03_all
    fresh_vs_heldout_pmcids = clean_ep_pmcids - v03_heldout
    fresh_pal_pmcids = {c["pmcid"] for c in clean_ep_cands if passports[c["rsid"]].get("palindromic")} - v03_all
    ep_ok_docs = sum(1 for r in verified_ledger if r["canonical_endpoint"])
    new_docs = [r for r in verified_ledger if r["is_v04_new"]]

    # Natural defect counts (article-level unique PMCIDs and total flags)
    triage_by_rule = Counter(f["rule"] for f in triage_flags)
    triage_fresh_pmcids_by_rule = defaultdict(set)
    for f in triage_flags:
        if f["pmcid"] not in v03_heldout:
            triage_fresh_pmcids_by_rule[f["rule"]].add(f["pmcid"])

    summary = {
        "schema": "genohalt-v0.4-harvest",
        "offline_only": bool(args.offline_only),
        "verified_articles_total": len(verified_ledger),
        "verified_articles_v04_new": len(new_docs),
        "license_classes": dict(Counter(r["license_class"] for r in verified_ledger)),
        "by_pool": dict(Counter(r["pool"] for r in verified_ledger)),
        "endpoint_extraction": {
            "articles_with_endpoint": ep_ok_docs,
            "articles_total": len(verified_ledger),
            "yield_pct": round(100.0 * ep_ok_docs / max(1, len(verified_ledger)), 2),
            "sources": dict(Counter(r["endpoint_source"] for r in verified_ledger if r["endpoint_source"])),
            "primary_families": dict(Counter(r["endpoint_families"].split("|")[0] for r in verified_ledger if r["endpoint_families"]).most_common()),
            "distractor_bank_total": bank["total_endpoints"],
            "distractor_bank_families": bank["family_counts"],
        },
        "feature_articles": {
            "has_genetic_model": len(model_pmcids),
            "has_specimen": len(specimen_pmcids),
            "has_prov_primary": len(prov_primary_pmcids),
            "fresh_prov_primary_disjoint_v03_heldout": len(set(prov_primary_pmcids) - v03_heldout),
        },
        "candidates": {
            "total_or_rows": len(all_cands),
            "ea_hint_or_rows": sum(1 for c in all_cands if c["has_ea_hint"]),
            "ci_excludes_one_or_rows": sum(1 for c in all_cands if c["ci_excludes_one"]),
            "clean_sr_eligible_with_endpoint_and_passport": len(clean_ep_cands),
            "clean_sr_pmcids_total": len(clean_ep_pmcids),
            "clean_sr_pmcids_disjoint_v03_heldout": len(fresh_vs_heldout_pmcids),
            "clean_sr_pmcids_brand_new_disjoint_all_v03": len(fresh_clean_ep_pmcids),
            "clean_pal_pmcids_brand_new_disjoint_all_v03": len(fresh_pal_pmcids),
            "fresh_clean_sr_rows_with_model": sum(1 for c in clean_ep_cands if c["pmcid"] not in v03_all and c.get("genetic_models")),
            "fresh_clean_sr_rows_with_specimen": sum(1 for c in clean_ep_cands if c["pmcid"] not in v03_all and c.get("specimens")),
        },
        "passports": {
            "audited_total": len(passports),
            "audited_palindromic": sum(1 for p in passports.values() if p.get("palindromic")),
            "new_passports_built": passport_audit.get("new_passports_built", 0),
            "audit_stats": passport_audit.get("stats", {}),
        },
        "or_mismatch_quarantine": {
            "checked": q_res["checked"],
            "clean_count": q_res["clean_count"],
            "quarantined_unique_rows": q_res["quarantined_unique_rows"],
            "quarantined_flags": q_res["quarantined_flags"],
            "hard_math_defect_rows": q_res["hard_math_defect_rows"],
            "rule_counts": q_res["rule_counts"],
            "csv_path": str(q_csv),
        },
        "natural_triage": {
            "total_flags": len(triage_flags),
            "by_rule": dict(triage_by_rule),
            "fresh_pmcids_disjoint_v03_heldout_by_rule": {
                k: len(v) for k, v in sorted(triage_fresh_pmcids_by_rule.items())
            },
        },
    }
    (manifests_dir / "v0.4-harvest-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
