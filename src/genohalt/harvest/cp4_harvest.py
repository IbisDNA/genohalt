"""Checkpoint 4 scaled CC0/CC BY harvest (local 0-CU CPU + public APIs).

Expands the verified CC0/CC BY PMC XML corpus with three high-yield Europe PMC
queries (effect-allele GWAS tables, general GWAS/OR tables, and retracted or
corrected primary research articles with tables + rsIDs), enforces strict JATS
<license> filtering, runs natural_screen triage across all accepted articles,
and builds cached RefSNP SPDI + gnomAD v4.1.1 passports strictly for usable
candidate rsIDs.

Run: PYTHONPATH=src python3 -m genohalt.harvest.cp4_harvest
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
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import gwas_v2, natural_screen as NS, pmc_xml
from .. import smoke_builder as SB

EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
RS_RE = re.compile(r"\brs[1-9]\d{2,}\b")
EA_HDR_RE = re.compile(r"\b(effect|risk|coded|tested)\s+allele\b|alleles\s*\|\s*risk\b|^m/m$|^allele\b|^a1$", re.I)

QUERIES: dict[str, str] = {
    "effect_allele": (
        '("effect allele" OR "risk allele" OR "other allele" OR "coded allele") '
        'AND ("odds ratio" OR "95% CI") AND (SNP OR GWAS OR polymorphism) '
        'AND OPEN_ACCESS:y AND HAS_FT:y'
    ),
    "gwas_table": (
        '("GWAS" OR "genome-wide association" OR "meta-analysis") '
        'AND ("odds ratio" OR "95% CI") AND (SNP OR locus OR rs) '
        'AND OPEN_ACCESS:y AND HAS_FT:y'
    ),
    "provenance_primary": (
        '(PUB_TYPE:"Retracted Publication" OR TITLE:"Retracted:" OR TITLE:"Retraction:" '
        'OR "this article has been retracted" OR "corrigendum" OR "erratum") '
        'AND (GWAS OR SNP OR polymorphism OR "odds ratio") '
        'AND OPEN_ACCESS:y AND HAS_FT:y'
    ),
    "anchored_pal": (
        '("GRCh38" OR "GRCh37" OR "hg38" OR "hg19" OR "HGVS" OR "SPDI" OR "flanking sequence") '
        'AND ("effect allele" OR "risk allele" OR "odds ratio") '
        'AND (SNP OR rs) AND OPEN_ACCESS:y AND HAS_FT:y'
    ),
}

LEDGER_FIELDS = [
    "pmcid", "pmid", "doi", "license_class", "license_uri", "sha256",
    "fetched_at", "source_url", "pool", "n_tables", "n_or_rows", "n_ea_rows", "n_passages",
]


def _search_page(query: str, cursor: str = "*", page_size: int = 100, *, max_retries: int = 5) -> dict[str, Any]:
    params = urllib.parse.urlencode({
        "query": query, "format": "json", "pageSize": min(100, page_size),
        "resultType": "lite", "cursorMark": cursor,
    })
    url = f"{EUROPE_PMC_SEARCH}?{params}"
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": pmc_xml.USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(min(30.0, 2.0 * (2 ** attempt)))
                continue
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _extract_allele_pair(headers: list[str], row: list[str]) -> set[str] | None:
    """Return an explicit 2-base SNV allele pair from table columns, or None."""
    low = [re.sub(r"\s+", " ", h).strip().lower() for h in headers]
    a1 = a2 = None
    for i, h in enumerate(low):
        if re.search(r"\b(effect|risk|coded|tested|alt(?:ernative)?)\s+allele\b|alleles\s*\|\s*risk\b|^a1$|^ea$", h):
            v = row[i].strip().upper()
            if re.fullmatch(r"[ACGT]", v):
                a1 = v
                break
    for i, h in enumerate(low):
        if re.search(r"\b(other|non[-\s]?risk|ref(?:erence)?|noneffect|non-effect)\s+allele\b|alleles\s*\|\s*non[-\s]?risk\b|^a2$|^oa$", h):
            v = row[i].strip().upper()
            if re.fullmatch(r"[ACGT]", v):
                a2 = v
                break
    if a1 and a2 and a1 != a2:
        return {a1, a2}
    for i, h in enumerate(low):
        if h in ("m/m", "alleles", "alleles2", "ref/alt", "a1/a2", "major/minor") or re.match(r"^allele\b", h):
            m = re.fullmatch(r"([ACGT])\s*[/|>]\s*([ACGT])", row[i].strip().upper())
            if m and m.group(1) != m.group(2):
                return {m.group(1), m.group(2)}
    return None


def _extract_table_rows(article: dict[str, Any], pmcid: str) -> tuple[list[dict[str, Any]], int]:
    """Return all rectangular OR/HR/RR table rows with an rsID (and count with effect-allele headers)."""
    out: list[dict[str, Any]] = []
    ea_rows = 0
    for t in article.get("tables", []):
        headers = [str(h) for h in t.get("headers", [])]
        if not headers or SB._header_dups(headers):
            continue
        low = [re.sub(r"\s+", " ", h).strip().lower() for h in headers]
        has_ea_col = any(EA_HDR_RE.search(h) for h in low)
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
                mm = NS._OR_CI_RE.match(cell.strip())
                if mm:
                    est, lo, hi = (float(x) for x in mm.groups())
                    mode, est_cell = "combined", ci
                    col = headers[ci]
                    break
            if est is None:
                ei = next((i for i, h in enumerate(low) if SB.OR_HEADER_RE.search(h)), None)
                cidx = next((i for i, h in enumerate(low) if "95% ci" in h or h.strip() == "ci"), None)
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
            has_per = any(re.search(r"\bper\s+[ACGT]\s+allele\b", c, re.I) for c in row)
            if has_ea_col or has_per:
                ea_rows += 1
            pair = _extract_allele_pair(headers, row)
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
            })
    return out, ea_rows


def _is_primary_provenance(article: dict[str, Any], meta: dict[str, Any]) -> bool:
    """Keep retracted/corrected PRIMARY research articles with tables + rsIDs (not 1-paragraph notices)."""
    if len(article.get("passages", [])) < 5 or not article.get("tables"):
        return False
    blob = " ".join([str(article.get("title", "")), str(meta.get("pubType", ""))])
    p_head = " ".join(str(p.get("text", "")) for p in article.get("passages", [])[:6])
    all_txt = " ".join(str(p.get("text", "")) for p in article.get("passages", [])) + " " + " ".join(
        str(c) for t in article.get("tables", []) for r in t.get("rows", []) for c in r
    )
    if not RS_RE.search(all_txt):
        return False
    trig = re.compile(r"\bretract(?:ed|ion)\b|\bcorrigend|\berratum\b|\bpublished erratum\b", re.I)
    return bool(trig.search(blob) or trig.search(p_head))


def _fetch_and_inspect(res: dict[str, Any], raw_dir: Path, pool: str) -> dict[str, Any] | None:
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
    rows, ea_rows = _extract_table_rows(art, pmcid)
    if pool == "effect_allele" and ea_rows == 0:
        return None
    if pool in ("gwas_table", "anchored_pal") and not rows:
        return None
    if pool == "provenance_primary" and not _is_primary_provenance(art, res):
        return None
    return {
        "pmcid": pmcid,
        "pmid": str(res.get("pmid", "")),
        "doi": art.get("doi", ""),
        "license_class": lic["license_class"],
        "license_uri": lic["license_uri"],
        "sha256": hashlib.sha256(data).hexdigest(),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_url": source_url,
        "pool": pool,
        "n_tables": len(art.get("tables", [])),
        "n_or_rows": len(rows),
        "n_ea_rows": ea_rows,
        "n_passages": len(art.get("passages", [])),
        "title": res.get("title") or art.get("title", ""),
        "pub_type": str(res.get("pubType", "")),
    }


def harvest_pool(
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
            payload = _search_page(query, cursor=cursor, page_size=min(100, max_scan - scanned))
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
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_and_inspect, res, raw_dir, pool) for res in batch]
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


def build_passports_parallel(
    rsids: list[str],
    cache_dir: Path,
    existing: dict[str, dict[str, Any]],
    *,
    pair_by_rsid: dict[str, set[str]] | None = None,
    max_new: int = 1200,
    workers: int = 4,
) -> dict[str, dict[str, Any]]:
    pool = dict(existing)
    todo = [r for r in rsids if r not in pool][:max_new]
    if not todo:
        return pool
    has_key = bool(os.environ.get("NCBI_API_KEY", "").strip())
    # Rate-limit RefSNP fetches politely to prevent 429 bursts (2.7 req/s keyless; 8.5 req/s with NCBI_API_KEY)
    min_interval = (1.0 / 8.5) if has_key else (1.0 / 2.7)
    print(
        f"[passports] existing={len(pool)} fetching up to {len(todo)} new rsIDs "
        f"(ncbi_api_key={'yes' if has_key else 'no'}, pacing={1/min_interval:.1f} req/s)...",
        flush=True,
    )
    pmap = pair_by_rsid or {}
    ncbi_lock = threading.Lock()
    last_ncbi = [0.0]

    def _pace_refsnp(rsid: str) -> None:
        if (cache_dir / "refsnp" / f"{rsid}.json").exists():
            return
        with ncbi_lock:
            wait = min_interval - (time.monotonic() - last_ncbi[0])
            if wait > 0:
                time.sleep(wait)
            last_ncbi[0] = time.monotonic()

    lock = threading.Lock()
    done = ok = 0

    # Add brief gnomAD pacing inside _one via build_passports_parallel only on cache miss
    def _one(rsid: str) -> tuple[str, dict[str, Any] | None]:
        _pace_refsnp(rsid)
        return rsid, gwas_v2.build_passport(rsid, cache_dir, gene="", preferred_alleles=pmap.get(rsid))

    eff_workers = min(workers, 6 if has_key else 2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as ex:
        for rsid, pp in ex.map(_one, todo):
            with lock:
                done += 1
                if pp is not None:
                    pool[rsid] = pp
                    ok += 1
                if done % 100 == 0 or done == len(todo):
                    print(f"[passports] progress {done}/{len(todo)} built={ok} total={len(pool)}", flush=True)
    return pool


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--manifests-dir", default="data/manifests")
    ap.add_argument("--max-ea-scan", type=int, default=1200)
    ap.add_argument("--max-ea-retain", type=int, default=220)
    ap.add_argument("--max-gwas-scan", type=int, default=600)
    ap.add_argument("--max-gwas-retain", type=int, default=120)
    ap.add_argument("--max-prov-scan", type=int, default=500)
    ap.add_argument("--max-prov-retain", type=int, default=50)
    ap.add_argument("--max-ancpal-scan", type=int, default=0)
    ap.add_argument("--max-ancpal-retain", type=int, default=150)
    ap.add_argument("--max-new-passports", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-existing-cp4", action="store_true", help="Reuse all articles in cp4-license-ledger.csv without re-scanning")
    ap.add_argument("--skip-audit", action="store_true", help="Skip running audit_multiallelic after passport build")
    args = ap.parse_args(argv)

    raw_dir = Path(args.raw_dir)
    manifests_dir = Path(args.manifests_dir)
    seen: set[str] = set()

    # Load all existing ledgers to retain previous verified articles without re-querying
    ledger_by_pmcid: dict[str, dict[str, Any]] = {}
    for fname, pool_name in (
        ("pmc-license-ledger.csv", "cp1_gwas"),
        ("table-heavy-ledger.csv", "cp1_table_heavy"),
        ("provenance-candidates.csv", "cp1_provenance"),
        ("cp4-license-ledger.csv", "cp4_prev"),
    ):
        p = manifests_dir / fname
        if p.exists():
            with p.open() as fh:
                for row in csv.DictReader(fh):
                    pmcid = row.get("pmcid", "")
                    if pmcid.startswith("PMC"):
                        seen.add(pmcid)
                        ledger_by_pmcid[pmcid] = {**row, "pool": row.get("pool") or pool_name}

    ea_rows = harvest_pool(
        "effect_allele", QUERIES["effect_allele"], raw_dir,
        max_scan=args.max_ea_scan, max_retained=args.max_ea_retain, seen_global=seen, workers=args.workers,
    ) if args.max_ea_scan > 0 else []
    gw_rows = harvest_pool(
        "gwas_table", QUERIES["gwas_table"], raw_dir,
        max_scan=args.max_gwas_scan, max_retained=args.max_gwas_retain, seen_global=seen, workers=args.workers,
    ) if args.max_gwas_scan > 0 else []
    pr_rows = harvest_pool(
        "provenance_primary", QUERIES["provenance_primary"], raw_dir,
        max_scan=args.max_prov_scan, max_retained=args.max_prov_retain, seen_global=seen, workers=args.workers,
    ) if args.max_prov_scan > 0 else []
    ap_rows = harvest_pool(
        "anchored_pal", QUERIES["anchored_pal"], raw_dir,
        max_scan=args.max_ancpal_scan, max_retained=args.max_ancpal_retain, seen_global=seen, workers=args.workers,
    ) if args.max_ancpal_scan > 0 else []
    for rec in ea_rows + gw_rows + pr_rows + ap_rows:
        ledger_by_pmcid[rec["pmcid"]] = rec

    # Scan ALL accepted XMLs on disk (strictly re-verify license on every file!)
    all_cands: list[dict[str, Any]] = []
    triage_flags: list[dict[str, Any]] = []
    prov_primary: list[dict[str, Any]] = []
    verified_ledger: list[dict[str, Any]] = []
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
        art["pmcid"] = pmcid
        cands, ea_cnt = _extract_table_rows(art, pmcid)
        all_cands.extend(cands)
        rec = dict(ledger_by_pmcid[pmcid])
        rec.update({
            "license_class": lic["license_class"],
            "license_uri": lic["license_uri"],
            "n_tables": len(art.get("tables", [])),
            "n_or_rows": len(cands),
            "n_ea_rows": ea_cnt,
            "n_passages": len(art.get("passages", [])),
        })
        verified_ledger.append(rec)
        if _is_primary_provenance(art, {"pubType": rec.get("pub_type", "")}):
            prov_primary.append(rec)
        triage_flags.extend(NS.screen_article(art, {}))

    pmc_xml._write_csv(manifests_dir / "cp4-license-ledger.csv", verified_ledger, LEDGER_FIELDS)
    pmc_xml._write_csv(
        manifests_dir / "cp4-provenance-ledger.csv",
        prov_primary,
        ["pmcid", "pmid", "doi", "title", "pub_type", "license_class", "license_uri", "sha256", "n_tables", "n_passages"],
    )

    # Deduplicate candidate rsIDs prioritizing ea_hint + ci_excludes_one
    existing_passports: dict[str, dict[str, Any]] = {}
    for name in ("passports.json", "smoke_passports.json", "cp4_passports.json"):
        pp = raw_dir / "seeds" / name
        if pp.exists():
            existing_passports.update(json.loads(pp.read_text()))

    priority = sorted(
        {c["rsid"]: c for c in sorted(all_cands, key=lambda x: (not x["has_ea_hint"], not x["ci_excludes_one"], x["pmcid"]))}.values(),
        key=lambda x: (not x["has_ea_hint"], not x["ci_excludes_one"], x["pmcid"]),
    )
    # Put ea_hint+ci_excludes_one candidates first, then provenance_primary rsIDs (up to 5/doc) so
    # retracted primary papers are guaranteed passports before general table rows.
    hi_pri = [c["rsid"] for c in priority if c["has_ea_hint"] and c["ci_excludes_one"]]
    lo_pri = [c["rsid"] for c in priority if not (c["has_ea_hint"] and c["ci_excludes_one"])]
    prov_rsids: list[str] = []
    seen_target = set(hi_pri)
    for rec in prov_primary:
        xml_p = raw_dir / "pmc_xml" / f"{rec['pmcid']}.xml"
        if xml_p.exists():
            try:
                txt = xml_p.read_text(errors="ignore")
            except Exception:
                continue
            for m in RS_RE.findall(txt)[:5]:
                if m not in seen_target:
                    seen_target.add(m)
                    prov_rsids.append(m)
    target_rsids = hi_pri + prov_rsids + [r for r in lo_pri if r not in seen_target]

    pair_by_rsid: dict[str, set[str]] = {}
    for c in priority:
        if c.get("allele_pair") and c["rsid"] not in pair_by_rsid:
            pair_by_rsid[c["rsid"]] = set(c["allele_pair"])
    passports = build_passports_parallel(
        target_rsids, raw_dir / "cache", existing_passports,
        pair_by_rsid=pair_by_rsid, max_new=args.max_new_passports, workers=4,
    )
    (raw_dir / "seeds" / "cp4_passports.json").write_text(json.dumps(passports))

    # Re-run passport-aware triage across accepted articles
    triage_flags = []
    for rec in verified_ledger:
        xml_p = raw_dir / "pmc_xml" / f"{rec['pmcid']}.xml"
        if not xml_p.exists():
            continue
        try:
            art = pmc_xml.parse_jats(xml_p.read_bytes())
        except Exception:
            continue
        art["pmcid"] = rec["pmcid"]
        triage_flags.extend(NS.screen_article(art, passports))
    NS.write_triage_summary(triage_flags, manifests_dir / "cp4-triage-summary.csv")

    cands_out = raw_dir / "seeds" / "cp4_candidates.jsonl"
    with cands_out.open("w") as fh:
        for c in all_cands:
            fh.write(json.dumps(c) + "\n")

    summary = {
        "verified_articles": len(verified_ledger),
        "license_classes": dict(Counter(r["license_class"] for r in verified_ledger)),
        "by_pool": dict(Counter(r["pool"] for r in verified_ledger)),
        "provenance_primary_articles": len(prov_primary),
        "total_or_rows": len(all_cands),
        "ea_hint_or_rows": sum(1 for c in all_cands if c["has_ea_hint"]),
        "ci_excludes_one_or_rows": sum(1 for c in all_cands if c["ci_excludes_one"]),
        "unique_candidate_rsids": len({c["rsid"] for c in all_cands}),
        "passports_total": len(passports),
        "passports_palindromic": sum(1 for p in passports.values() if p.get("palindromic")),
        "triage_flags": len(triage_flags),
        "triage_rules": dict(Counter(f["rule"] for f in triage_flags)),
    }
    (manifests_dir / "cp4-harvest-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    # Run strict independent gnomAD-dominant multiallelic audit automatically after building passports
    if not args.skip_audit:
        from . import audit_multiallelic
        audit_multiallelic.audit_passports(
            passports_path=raw_dir / "seeds" / "cp4_passports.json",
            out_path=raw_dir / "seeds" / "cp4_passports_audited.json",
            report_path=manifests_dir / "cp4-passport-audit.json",
            cache_dir=raw_dir / "cache",
            workers=1,
            sleep_s=0.35,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
