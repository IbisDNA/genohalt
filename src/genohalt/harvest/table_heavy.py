"""Europe PMC table-heavy CC0 / CC BY harvest (candidate-gene / genotype-table studies).

Targeted query for OPEN_ACCESS articles mentioning rsIDs plus genotype / OR / CI terms,
strict CC0 / CC BY license filter, retained only when a parsed JATS ``<table-wrap>``
actually contains an ``rs\\d+`` cell or genotype header columns.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import pmc_xml

EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
QUERY = (
    '(genotype AND ("odds ratio" OR "95% CI" OR "Hardy-Weinberg" OR "meta-analysis")) '
    'AND (SNP OR polymorphism OR "genetic association" OR rsID) AND OPEN_ACCESS:y AND HAS_FT:y'
)
RSID_IN_CELL_RE = re.compile(r"\brs\d+\b")
GENOTYPE_HEADER_RE = re.compile(r"^[ACGTacgt]{2}$|^[ACGTacgt]/[ACGTacgt]$")
LEDGER_FIELDS = [
    "pmcid", "pmid", "doi", "license_class", "license_uri", "sha256", "fetched_at",
    "source_url", "n_tables", "n_rs_cells", "has_genotype_headers",
]


def _search(query: str, cursor: str = "*", page_size: int = 100) -> dict[str, Any]:
    params = urllib.parse.urlencode({
        "query": query, "format": "json", "pageSize": page_size,
        "resultType": "lite", "cursorMark": cursor,
    })
    req = urllib.request.Request(f"{EUROPE_PMC_SEARCH}?{params}", headers={"User-Agent": pmc_xml.USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def table_stats(article: dict[str, Any]) -> dict[str, Any]:
    rs_cells = 0
    geno_headers = 0
    for t in article.get("tables", []):
        rs_cells += sum(len(RSID_IN_CELL_RE.findall(str(c))) for c in t.get("headers", []))
        for row in t.get("rows", []):
            rs_cells += sum(len(RSID_IN_CELL_RE.findall(str(c))) for c in row)
        if sum(1 for h in t.get("headers", []) if GENOTYPE_HEADER_RE.match(str(h).strip())) >= 2:
            geno_headers += 1
    return {"n_tables": len(article.get("tables", [])), "n_rs_cells": rs_cells, "has_genotype_headers": geno_headers > 0}


def harvest_table_heavy(
    raw_dir: Path,
    manifests_dir: Path,
    *,
    max_results: int = 120,
    max_retained: int = 40,
    query: str = QUERY,
) -> dict[str, Any]:
    cursor = "*"
    scanned = 0
    retained: list[dict[str, Any]] = []
    seen: set[str] = set()
    while scanned < max_results and len(retained) < max_retained and cursor:
        payload = _search(query, cursor=cursor, page_size=min(100, max_results - scanned))
        results = (payload.get("resultList") or {}).get("result") or []
        if not results:
            break
        for res in results:
            scanned += 1
            if scanned > max_results:
                break
            pmcid = res.get("pmcid")
            if not isinstance(pmcid, str) or not pmcid.startswith("PMC") or pmcid in seen:
                continue
            seen.add(pmcid)
            fetched = pmc_xml.fetch_xml(pmcid, raw_dir, sleep_s=0.15)
            if fetched is None:
                continue
            data, source_url = fetched
            lic = pmc_xml.parse_license(data)
            if not lic["accepted"]:
                continue
            parsed = pmc_xml.parse_jats(data)
            stats = table_stats(parsed)
            if stats["n_rs_cells"] == 0 and not stats["has_genotype_headers"]:
                continue
            retained.append({
                "pmcid": pmcid,
                "pmid": res.get("pmid", ""),
                "doi": parsed.get("doi", ""),
                "license_class": lic["license_class"],
                "license_uri": lic["license_uri"],
                "sha256": hashlib.sha256(data).hexdigest(),
                "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source_url": source_url,
                **stats,
            })
        cursor = payload.get("nextCursorMark") or ""
        if cursor == "*":
            break
    path = Path(manifests_dir) / "table-heavy-ledger.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        writer.writeheader()
        for row in retained:
            writer.writerow({k: row.get(k, "") for k in LEDGER_FIELDS})
    return {"scanned": scanned, "retained": len(retained), "rows": retained}
