"""Targeted PMC Open Access JATS XML fetch, strict CC0 / CC BY license filter, ledger.

Fetches individual articles from ``s3://pmc-oa-opendata`` (anonymous, no bulk sync) with
Europe PMC ``fullTextXML`` as fallback mirror, parses the JATS ``<license>`` tags, and
accepts only CC0 or CC BY (any NC / ND / SA marker rejects the article). Accepted rows go
to ``data/manifests/pmc-license-ledger.csv`` with SHA-256; rejected rows stay in the
gitignored raw dir.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

S3_BUCKET_URL = "https://pmc-oa-opendata.s3.amazonaws.com"
EUROPE_PMC_FULLTEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_CONTACT_EMAIL = os.environ.get("GENOHALT_CONTACT_EMAIL", "").strip()
USER_AGENT = f"genohalt-harvest/0.4 (mailto:{_CONTACT_EMAIL})" if _CONTACT_EMAIL else "genohalt-harvest/0.4 (https://github.com/IbisDNA/genohalt)"

LEDGER_FIELDS = ["pmcid", "pmid", "doi", "license_class", "license_uri", "sha256", "fetched_at", "source_url"]


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _http_get(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _s3_xml_url(pmcid: str) -> str | None:
    """Resolve the versioned S3 key for a PMCID via anonymous ListObjectsV2."""
    try:
        listing = _http_get(f"{S3_BUCKET_URL}/?list-type=2&prefix={urllib.parse.quote(pmcid)}.", timeout=45)
        root = ET.fromstring(listing)
    except Exception:
        return None
    for el in root.iter():
        if _local(el.tag) == "Key" and el.text and el.text.endswith(".xml"):
            return f"{S3_BUCKET_URL}/{urllib.parse.quote(el.text)}"
    return None


def fetch_xml(pmcid: str, raw_dir: Path, *, sleep_s: float = 0.2) -> tuple[bytes, str] | None:
    """Fetch one JATS XML article (S3 first, Europe PMC fallback), cached under data/raw."""
    cache = Path(raw_dir) / "pmc_xml" / f"{pmcid}.xml"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists() and cache.stat().st_size > 0:
        src_file = cache.with_suffix(".src")
        source = src_file.read_text().strip() if src_file.exists() else "cache"
        return cache.read_bytes(), source
    s3_url = _s3_xml_url(pmcid)
    for url in [u for u in (s3_url, EUROPE_PMC_FULLTEXT.format(pmcid=pmcid)) if u]:
        try:
            data = _http_get(url)
            if data.lstrip().startswith(b"<"):
                cache.write_bytes(data)
                cache.with_suffix(".src").write_text(url)
                time.sleep(sleep_s)
                return data, url
        except Exception:
            continue
    return None


_CC_URL_RE = re.compile(
    r"https?://(?:www\.)?creativecommons\.org/(publicdomain/zero|licenses/by(?:-(?:nc|nd|sa))?)/[\d.]+/?", re.I
)
_BAD_LICENSE_TEXT_RE = re.compile(r"non[- ]?commercial|no[- ]?deriv(?:ative)?s?|share[- ]?alike", re.I)


def _classify_license(uri: str, license_type: str, text: str = "") -> str | None:
    blob = " ".join([uri or "", license_type or "", text or ""])
    urls = [m.group(0) for m in _CC_URL_RE.finditer(blob)]
    if urls:
        # every CC URL present in the license element must be CC0 or plain CC BY
        classes = []
        for u in urls:
            ul = u.lower()
            if "publicdomain/zero" in ul:
                classes.append("CC0")
            elif re.search(r"/licenses/by/\d", ul):
                classes.append("CC BY")
            else:
                classes.append(None)
        if all(c is not None for c in classes):
            # prose carve-outs (e.g. "non-commercial", "CC BY-NC for figures") still reject
            if _BAD_LICENSE_TEXT_RE.search(text or "") or re.search(r"cc[- ]by[- ](?:nc|nd|sa)\b", text or "", re.I):
                return None
            return classes[0]
        return None
    type_l = (license_type or "").strip().lower()
    text_l = (text or "").lower()
    if "cc0" in type_l or "cc0" in text_l or "public domain" in text_l:
        if not _BAD_LICENSE_TEXT_RE.search(text_l):
            return "CC0"
        return None
    if re.fullmatch(r"cc[- ]by(\s+\d(\.\d)?)?", type_l) or (
        ("creative commons attribution" in text_l or re.search(r"\bcc[- ]by\b", text_l))
        and not _BAD_LICENSE_TEXT_RE.search(text_l)
        and not re.search(r"\b(?:nc|nd|sa)\b", text_l)
    ):
        return "CC BY"
    return None


def parse_license(xml_bytes: bytes) -> dict[str, Any]:
    """Strict per-article license parsing: accept only CC0 or CC BY."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return {"accepted": False, "license_class": None, "license_uri": None, "licenses": []}
    found: list[dict[str, Any]] = []
    for el in root.iter():
        if _local(el.tag) != "license":
            continue
        uri = ""
        license_type = ""
        for k, v in el.attrib.items():
            lk = _local(k).lower()
            if lk == "href":
                uri = v
            elif lk in ("license-type", "type"):
                license_type = v
        text = _text(el)
        cls = _classify_license(uri, license_type, text)
        uri_out = uri or (next((m.group(0) for m in _CC_URL_RE.finditer(text)), ""))
        found.append({"uri": uri_out, "type": license_type, "class": cls})
    classes = [f["class"] for f in found]
    accepted = bool(found) and all(c is not None for c in classes)
    return {
        "accepted": accepted,
        "license_class": classes[0] if accepted else None,
        "license_uri": found[0]["uri"] if accepted else None,
        "licenses": found,
    }


def _span_attr(cell: ET.Element, name: str) -> int:
    try:
        return max(1, int(cell.attrib.get(name, "1")))
    except (TypeError, ValueError):
        return 1


def _row_cells(tr: ET.Element) -> list[tuple[str, int, int]]:
    return [
        (_text(c), _span_attr(c, "colspan"), _span_attr(c, "rowspan"))
        for c in tr if _local(c.tag) in ("th", "td")
    ]


def _flatten_header_rows(header_rows: list[list[tuple[str, int, int]]]) -> list[str]:
    """Expand colspan/rowspan header rows into one flat header label per column."""
    grid: dict[tuple[int, int], str] = {}
    for r, row in enumerate(header_rows):
        col = 0
        for text, colspan, rowspan in row:
            while (r, col) in grid:
                col += 1
            for dr in range(rowspan):
                for dc in range(colspan):
                    grid[(r + dr, col + dc)] = text
            col += colspan
    if not grid:
        return []
    ncols = max(c for _, c in grid) + 1
    headers: list[str] = []
    for c in range(ncols):
        parts: list[str] = []
        for r in range(len(header_rows)):
            part = grid.get((r, c), "")
            if part and (not parts or parts[-1] != part):
                parts.append(part)
        headers.append(" | ".join(parts))
    return headers


def _expand_body_rows(body_rows: list[list[tuple[str, int, int]]]) -> list[list[str]]:
    """Expand colspan/rowspan tbody rows into rectangular flat string rows."""
    grid: dict[tuple[int, int], str] = {}
    for r, row in enumerate(body_rows):
        col = 0
        for text, colspan, rowspan in row:
            while (r, col) in grid:
                col += 1
            for dr in range(rowspan):
                for dc in range(colspan):
                    grid[(r + dr, col + dc)] = text
            col += colspan
    if not grid:
        return []
    nrows = max(r for r, _ in grid) + 1
    ncols = max(c for _, c in grid) + 1
    return [[grid.get((r, c), "") for c in range(ncols)] for r in range(nrows)]


def parse_jats(xml_bytes: bytes) -> dict[str, Any]:
    """Extract title, ids, paragraphs (as passages) and structured tables from JATS XML."""
    root = ET.fromstring(xml_bytes)
    meta = next((el for el in root.iter() if _local(el.tag) == "article-meta"), None)
    ids: dict[str, str] = {}
    if meta is not None:
        for el in meta.iter():
            if _local(el.tag) == "article-id":
                kind = (el.attrib.get("pub-id-type") or "").lower()
                if kind and el.text:
                    ids.setdefault(kind, el.text.strip())
    title = ""
    if meta is not None:
        title_el = next((el for el in meta.iter() if _local(el.tag) == "article-title"), None)
        title = _text(title_el)

    passages: list[dict[str, str]] = []
    for el in root.iter():
        if _local(el.tag) != "p":
            continue
        text = _text(el)
        if len(text.split()) < 4:
            continue
        passages.append({"span_id": f"P{len(passages) + 1}", "section": "", "text": text})

    tables: list[dict[str, Any]] = []
    for wrap in root.iter():
        if _local(wrap.tag) != "table-wrap":
            continue
        table_el = next((el for el in wrap.iter() if _local(el.tag) == "table"), None)
        if table_el is None:
            continue
        caption_el = next((el for el in wrap.iter() if _local(el.tag) == "caption"), None)
        caption = _text(caption_el)
        all_trs = [tr for tr in table_el.iter() if _local(tr.tag) == "tr"]
        header_trs = [
            tr for thead in table_el.iter() if _local(thead.tag) == "thead"
            for tr in thead.iter() if _local(tr.tag) == "tr"
        ]
        if not header_trs:
            # no <thead>: leading rows containing <th> are header rows
            for tr in all_trs:
                if any(_local(c.tag) == "th" for c in tr):
                    header_trs.append(tr)
                else:
                    break
        body_trs = [tr for tr in all_trs if tr not in header_trs]
        headers = _flatten_header_rows([_row_cells(tr) for tr in header_trs])
        rows_cells = _expand_body_rows([_row_cells(tr) for tr in body_trs])
        rows_cells = [r for r in rows_cells if any(c for c in r)]
        if not headers and rows_cells:
            headers = rows_cells.pop(0)
        if not headers:
            continue
        tables.append({
            "table_id": f"T{len(tables) + 1}",
            "caption": caption,
            "headers": headers,
            "rows": rows_cells,
        })

    return {
        "pmcid": ids.get("pmcid", ""),
        "pmid": ids.get("pmid", ""),
        "doi": ids.get("doi", ""),
        "title": title,
        "passages": passages,
        "tables": tables,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def harvest_corpus(
    seed_pairs: list[dict[str, Any]],
    raw_dir: Path,
    manifests_dir: Path,
    *,
    min_accepted: int = 50,
    max_attempts: int = 400,
) -> dict[str, Any]:
    """Fetch targeted JATS XML for seed PMCIDs, apply the strict license filter, write ledger."""
    ordered: list[str] = []
    pmid_by_pmcid: dict[str, str] = {}
    for row in seed_pairs:
        pmcid = row.get("pmcid")
        if pmcid and pmcid not in pmid_by_pmcid:
            ordered.append(pmcid)
            pmid_by_pmcid[pmcid] = str(row.get("pmid", ""))

    ledger: list[dict[str, Any]] = []
    rejects: list[dict[str, Any]] = []
    attempts = 0
    for pmcid in ordered:
        if len(ledger) >= min_accepted or attempts >= max_attempts:
            break
        attempts += 1
        fetched = fetch_xml(pmcid, raw_dir)
        if fetched is None:
            rejects.append({"pmcid": pmcid, "reason": "fetch_failed"})
            continue
        data, source_url = fetched
        lic = parse_license(data)
        if not lic["accepted"]:
            rejects.append({"pmcid": pmcid, "reason": "license_rejected"})
            continue
        parsed = parse_jats(data)
        ledger.append({
            "pmcid": pmcid,
            "pmid": pmid_by_pmcid.get(pmcid, parsed.get("pmid", "")),
            "doi": parsed.get("doi", ""),
            "license_class": lic["license_class"],
            "license_uri": lic["license_uri"],
            "sha256": hashlib.sha256(data).hexdigest(),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_url": source_url,
        })

    _write_csv(manifests_dir / "pmc-license-ledger.csv", ledger, LEDGER_FIELDS)
    _write_csv(Path(raw_dir) / "pmc-license-rejects.csv", rejects, ["pmcid", "reason"])
    return {"ledger": ledger, "rejects": rejects, "attempted": attempts}


def harvest_provenance_candidates(
    raw_dir: Path,
    manifests_dir: Path,
    *,
    max_candidates: int = 60,
    page_size: int = 100,
) -> dict[str, Any]:
    """Query Europe PMC for retracted / erratum / correction genetics papers (CC0 / CC BY only)."""
    query = (
        '(PUB_TYPE:"Retracted Publication" OR PUB_TYPE:"published erratum" OR TITLE:"Retracted:" '
        'OR TITLE:"Correction:" OR TITLE:"Erratum" OR TITLE:"Corrigendum") '
        'AND (genetic OR genetics OR GWAS OR "genome-wide" OR SNP) AND OPEN_ACCESS:y'
    )
    params = urllib.parse.urlencode({"query": query, "format": "json", "pageSize": min(page_size, 100), "resultType": "lite"})
    try:
        payload = json.loads(_http_get(f"{EUROPE_PMC_SEARCH}?{params}"))
    except Exception:
        payload = {}
    results = (payload.get("resultList") or {}).get("result") or []
    candidates: list[dict[str, Any]] = []
    for res in results:
        if len(candidates) >= max_candidates:
            break
        pmcid = res.get("pmcid")
        if not isinstance(pmcid, str) or not pmcid.startswith("PMC"):
            continue
        fetched = fetch_xml(pmcid, raw_dir)
        if fetched is None:
            continue
        data, source_url = fetched
        lic = parse_license(data)
        if not lic["accepted"]:
            continue
        parsed = parse_jats(data)
        title = res.get("title") or parsed.get("title", "")
        pub_type = str(res.get("pubType", ""))
        title_l = title.lower()
        if not (
            any(k in pub_type.lower() for k in ("retract", "erratum", "correction"))
            or title_l.startswith(("retracted", "retraction", "correction", "erratum", "corrigendum"))
        ):
            continue
        candidates.append({
            "pmcid": pmcid,
            "pmid": res.get("pmid", ""),
            "title": title,
            "pub_type": pub_type,
            "license_class": lic["license_class"],
            "license_uri": lic["license_uri"],
            "sha256": hashlib.sha256(data).hexdigest(),
            "source_url": source_url,
        })
    fields = ["pmcid", "pmid", "title", "pub_type", "license_class", "license_uri", "sha256", "source_url"]
    _write_csv(manifests_dir / "provenance-candidates.csv", candidates, fields)
    return {"candidates": candidates, "hit_count": payload.get("hitCount"), "fetched": len(candidates)}
