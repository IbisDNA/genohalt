"""Cached PMC JATS XML fetcher producing canonical case-preserving GenoHalt source_packet dicts."""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from typing import Any, Callable

from ..harvest.pmc_xml import (
    EUROPE_PMC_FULLTEXT,
    _expand_body_rows,
    _flatten_header_rows,
    _local,
    _span_attr,
    _text,
    parse_jats,
    parse_license,
)
from ._cache import ConnectorResult, HttpGetFn, JsonDiskCache, RateLimiter, http_get_with_backoff

NCBI_EFETCH_PMC = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={num}&retmode=xml"
_DEFAULT_LIMITER = RateLimiter(min_interval_s=0.5)
_PMCID_RE = re.compile(r"^PMC\d+$", re.IGNORECASE)
_NUMERIC_SUP_RE = re.compile(r"^[+\-]?\d+$")


def _cell_text(el: ET.Element) -> str:
    """Extract table cell text, rendering numeric <sup> exponents as ^N (normalizing −/– to -)."""
    parts: list[str] = []

    def _walk(node: ET.Element) -> None:
        if node.text:
            parts.append(node.text)
        for ch in node:
            if _local(ch.tag) == "sup":
                sup_raw = "".join(ch.itertext()).strip().replace("\u2212", "-").replace("\u2013", "-")
                if _NUMERIC_SUP_RE.match(sup_raw):
                    parts.append(f"^{sup_raw}")
                else:
                    _walk(ch)
            else:
                _walk(ch)
            if ch.tail:
                parts.append(ch.tail)

    _walk(el)
    joined = re.sub(r"\s+", " ", "".join(parts)).strip()
    return re.sub(r"\s+\^", "^", joined)


def _row_cells_sup(tr: ET.Element) -> list[tuple[str, int, int]]:
    return [
        (_cell_text(c), _span_attr(c, "colspan"), _span_attr(c, "rowspan"))
        for c in tr if _local(c.tag) in ("th", "td")
    ]


def _extract_tables_preserving_sup(xml_bytes: bytes) -> list[dict[str, Any]]:
    root = ET.fromstring(xml_bytes)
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
            for tr in all_trs:
                if any(_local(c.tag) == "th" for c in tr):
                    header_trs.append(tr)
                else:
                    break
        body_trs = [tr for tr in all_trs if tr not in header_trs]
        headers = _flatten_header_rows([_row_cells_sup(tr) for tr in header_trs])
        rows_cells = _expand_body_rows([_row_cells_sup(tr) for tr in body_trs])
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
    return tables


def jats_xml_to_source_packet(
    xml_bytes: bytes,
    *,
    fallback_pmcid: str = "",
    expected_identifier: str | None = None,
) -> dict[str, Any]:
    """Parse JATS XML into GenoHalt's canonical source_packet (reuses harvest.pmc_xml)."""
    parsed = parse_jats(xml_bytes)
    lic = parse_license(xml_bytes)
    pmcid = (parsed.get("pmcid") or fallback_pmcid).strip().upper()
    if pmcid and not pmcid.startswith("PMC"):
        pmcid = f"PMC{pmcid}"
    doi = (parsed.get("doi") or "").strip().lower()
    pmid = (parsed.get("pmid") or "").strip()
    doc_header: dict[str, Any] = {
        "title": parsed.get("title") or "",
        "pmcid": pmcid,
        "license": lic.get("license_class") or "UNKNOWN",
    }
    if doi:
        doc_header["doi"] = doi
    if pmid:
        doc_header["pmid"] = pmid
    eid = expected_identifier or (f"doi:{doi}" if doi else f"pmcid:{pmcid}")
    return {
        "expected_identifier": eid,
        "document_header": doc_header,
        "passages": parsed.get("passages") or [],
        "tables": _extract_tables_preserving_sup(xml_bytes),
    }


def fetch_pmc_packet(
    pmcid: str,
    cache: JsonDiskCache,
    *,
    offline: bool = False,
    http_get: HttpGetFn | None = None,
    rate_limiter: RateLimiter | None = None,
    timeout: float = 60.0,
    max_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ConnectorResult:
    """Fetch and cache PMC JATS XML (Europe PMC first, NCBI E-utilities fallback) -> source_packet."""
    norm = str(pmcid).strip().upper()
    if not _PMCID_RE.match(norm):
        return ConnectorResult(ok=False, status="error", error=f"Invalid PMCID: {pmcid!r}")

    cached = cache.get_bytes("pmc_xml", norm, suffix=".xml")
    if cached is not None:
        xml_bytes, src = cached
        try:
            pkt = jats_xml_to_source_packet(xml_bytes, fallback_pmcid=norm)
        except ET.ParseError as exc:
            return ConnectorResult(ok=False, status="error", error=f"Cached XML parse error: {exc}", source_url=src)
        return ConnectorResult(ok=True, status="ok", data=pkt, from_cache=True, source_url=src)
    if offline:
        return ConnectorResult(ok=False, status="error", error=f"offline cache miss for {norm}")

    urls = [
        EUROPE_PMC_FULLTEXT.format(pmcid=norm),
        NCBI_EFETCH_PMC.format(num=norm[3:]),
    ]
    limiter = rate_limiter if rate_limiter is not None else _DEFAULT_LIMITER
    last_err: str | None = None
    saw_not_found = False
    for url in urls:
        st, body, err = http_get_with_backoff(
            url,
            http_get=http_get,
            rate_limiter=limiter,
            timeout=timeout,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )
        if st == "not_found":
            saw_not_found = True
            continue
        if st == "error":
            last_err = err
            continue
        if not body.lstrip().startswith(b"<"):
            last_err = f"Non-XML response from {url}"
            continue
        try:
            pkt = jats_xml_to_source_packet(body, fallback_pmcid=norm)
        except ET.ParseError as exc:
            last_err = f"XML parse error from {url}: {exc}"
            continue
        cache.set_bytes("pmc_xml", norm, body, source_url=url, suffix=".xml")
        return ConnectorResult(ok=True, status="ok", data=pkt, from_cache=False, source_url=url)

    if saw_not_found and last_err is None:
        return ConnectorResult(ok=False, status="not_found", error=f"{norm} not found", source_url=urls[0])
    return ConnectorResult(ok=False, status="error", error=last_err or "PMC XML fetch failed", source_url=urls[0])
