"""Fetch clean, non-overlapping single-alt non-palindromic GWAS Catalog passports for train NEI balance.

Strictly excludes every rsID appearing in cp4_candidates.jsonl, smoke_v0.3.1.jsonl,
existing passports, and provenance_primary XMLs. Uses RefSNP pacing (2.7 req/s keyless;
8.5 req/s with NCBI_API_KEY) and aliased gnomAD v4.1.1 GraphQL batching (12 variants/POST).

Run: PYTHONPATH=src python3 -m genohalt.harvest.fetch_nei_passports --target 260
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from . import audit_multiallelic as AM, gwas_v2, rescue_cached_passports as RCP
from .. import contracts as C

RAW = Path("data/raw")
MANIFESTS = Path("data/manifests")
RS_RE = re.compile(r"\brs[1-9]\d{2,}\b")


def main(argv: list[str] | None = None) -> int:
    import random

    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=320)
    ap.add_argument("--seed", type=int, default=20270411)
    args = ap.parse_args(argv)

    out_path = RAW / "seeds" / "cp4_nei_passports.json"
    existing_nei: dict[str, dict[str, Any]] = json.loads(out_path.read_text()) if out_path.exists() else {}
    if len(existing_nei) >= args.target:
        print(f"[nei] already have {len(existing_nei)} >= {args.target}", flush=True)
        return 0

    # Ban EVERY rsID present in candidates, smoke, existing passports, provenance XMLs, OR retained XMLs
    banned: set[str] = set()
    cands_p = RAW / "seeds" / "cp4_candidates.jsonl"
    if cands_p.exists():
        for line in cands_p.read_text().splitlines():
            if line.strip():
                banned.add(json.loads(line)["rsid"])
    smoke_p = Path("data/smoke/smoke_v0.3.1.jsonl")
    if smoke_p.exists():
        for line in smoke_p.read_text().splitlines():
            if line.strip():
                banned.add(json.loads(line)["variant_passport"]["rsid"])
    pp_p = RAW / "seeds" / "cp4_passports.json"
    if pp_p.exists():
        banned.update(json.loads(pp_p.read_text()).keys())
    retained_pmcids: set[str] = set()
    for ledger_name in ("cp4-license-ledger.csv", "cp4-provenance-ledger.csv"):
        lp = MANIFESTS / ledger_name
        if lp.exists():
            for row in csv.DictReader(lp.open()):
                pmcid = row.get("pmcid", "")
                retained_pmcids.add(pmcid)
                xp = RAW / "pmc_xml" / f"{pmcid}.xml"
                if xp.exists():
                    banned.update(RS_RE.findall(xp.read_text(errors="ignore")))

    # Pure-stdlib pool: non-palindromic GWAS seed pairs first, then rsIDs from non-retained cached XMLs
    pool: list[str] = []
    seen_pool: set[str] = set(banned) | set(existing_nei.keys())
    seeds_p = RAW / "seeds" / "gwas_seed_pairs.jsonl"
    if seeds_p.exists():
        for line in seeds_p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("palindromic") and r.get("rsid") and r["rsid"] not in seen_pool:
                seen_pool.add(r["rsid"])
                pool.append(r["rsid"])
    need_pool = max(1200, (args.target - len(existing_nei)) * 4)
    rng = random.Random(args.seed)
    other_xmls = [p for p in (RAW / "pmc_xml").glob("PMC*.xml") if p.stem not in retained_pmcids]
    rng.shuffle(other_xmls)
    for xp in other_xmls:
        if len(pool) >= need_pool:
            break
        try:
            hits = RS_RE.findall(xp.read_text(errors="ignore"))
        except Exception:
            continue
        for rs in hits[:6]:
            if rs not in seen_pool:
                seen_pool.add(rs)
                pool.append(rs)
                if len(pool) >= need_pool:
                    break
    sample = pool[:need_pool]

    cache_dir = RAW / "cache"
    detail_dir = cache_dir / "gnomad_detail"
    detail_dir.mkdir(parents=True, exist_ok=True)
    has_key = bool(os.environ.get("NCBI_API_KEY", "").strip())
    min_interval = (1.0 / 8.5) if has_key else (1.0 / 2.7)

    print(f"[nei] existing={len(existing_nei)} target={args.target} pool={len(sample)} (key={'yes' if has_key else 'no'})", flush=True)
    # Fetch RefSNPs in waves until we collect target single-alt non-palindromic passports
    result = dict(existing_nei)
    idx = 0
    last_ncbi = 0.0
    while len(result) < args.target and idx < len(sample):
        wave_need = args.target - len(result)
        wave_fetch = min(len(sample) - idx, max(40, int(wave_need * 1.6)))
        candidates: list[tuple[str, dict[str, Any], str, int, str, str]] = []
        vids: list[str] = []
        for rsid in sample[idx : idx + wave_fetch]:
            idx += 1
            if not C.RSID_RE.match(rsid):
                continue
            if not (cache_dir / "refsnp" / f"{rsid}.json").exists():
                wait = min_interval - (time.monotonic() - last_ncbi)
                if wait > 0:
                    time.sleep(wait)
                last_ncbi = time.monotonic()
            try:
                rs = gwas_v2.fetch_refsnp(rsid, cache_dir)
            except Exception:
                continue
            info = AM._all_grch38_snv_alts(rs)
            if info is None:
                continue
            chrom, pos, ref, snv_alts, raw_n = info
            if len(snv_alts) != 1 or raw_n != 1:
                continue
            alt = snv_alts[0]
            if "".join(sorted([ref, alt])) in {"AT", "CG"}:
                continue
            candidates.append((rsid, rs, chrom, pos, ref, alt))
            vid = f"{chrom}-{pos}-{ref}-{alt}"
            if not (detail_dir / f"{vid}.json").exists():
                vids.append(vid)
        print(f"[nei] wave scanned_to={idx} single_alt_nonpal={len(candidates)} gnomad_to_fetch={len(vids)}", flush=True)
        for i in range(0, len(vids), RCP.BATCH_SIZE):
            RCP._fetch_batch(vids[i : i + RCP.BATCH_SIZE], cache_dir)
            time.sleep(0.55)
        for rsid, rs, chrom, pos, ref, alt in candidates:
            if len(result) >= args.target:
                break
            dp = detail_dir / f"{chrom}-{pos}-{ref}-{alt}.json"
            if not dp.exists():
                continue
            d = json.loads(dp.read_text())
            if d["status"] == "found" and d["populations"]:
                pp = RCP._build_passport_from_refsnp(rsid, rs, chrom, pos, ref, alt, d["populations"])
                if pp is not None and not pp["palindromic"]:
                    result[rsid] = pp
        out_path.write_text(json.dumps(result))
        print(f"[nei] total built={len(result)}/{args.target}", flush=True)

    print(json.dumps({"nei_passports_built": len(result), "target": args.target}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
