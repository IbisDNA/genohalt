"""Cached Crossref REST API connector for live Gate 1 retraction / corrigendum / erratum checks."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
from typing import Any, Callable, Mapping

from ..verify.types import Finding
from ._cache import (
    DEFAULT_USER_AGENT,
    ConnectorResult,
    HttpGetFn,
    JsonDiskCache,
    RateLimiter,
    http_get_with_backoff,
)

CROSSREF_URL = "https://api.crossref.org/works/{doi}"
_DEFAULT_LIMITER = RateLimiter(min_interval_s=0.5)
_NOTICE_TYPES = frozenset(
    {
        "retraction",
        "retracted",
        "withdrawal",
        "withdrawn",
        "corrigendum",
        "erratum",
        "correction",
        "expression_of_concern",
        "expression-of-concern",
        "addendum",
    }
)
_NOTICE_TITLE_RE = re.compile(
    r"^\s*(?:corrigendum|erratum|retraction|retracted|withdrawn|expression\s+of\s+concern|author\s+correction|publisher\s+correction)\s*[:\-—]",
    re.IGNORECASE,
)


def _normalize_doi(raw: str) -> str:
    s = str(raw).strip()
    s = re.sub(r"^doi\s*:\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.IGNORECASE)
    return s.strip().lower()


def fetch_crossref_work(
    doi: str,
    cache: JsonDiskCache,
    *,
    mailto: str = "",
    offline: bool = False,
    http_get: HttpGetFn | None = None,
    rate_limiter: RateLimiter | None = None,
    timeout: float = 30.0,
    max_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ConnectorResult:
    """Fetch Crossref metadata for a DOI with polite User-Agent/mailto and strict error handling."""
    mailto = mailto or os.environ.get("GENOHALT_CONTACT_EMAIL", "").strip()
    norm = _normalize_doi(doi)
    if not norm.startswith("10.") or "/" not in norm:
        return ConnectorResult(ok=False, status="error", error=f"Invalid DOI format: {doi!r}")

    cached = cache.get("crossref", norm)
    if cached is not None:
        st, payload, src = cached
        return ConnectorResult(ok=(st == "ok"), status=st, data=payload, from_cache=True, source_url=src)
    if offline:
        return ConnectorResult(ok=False, status="error", error=f"offline cache miss for doi:{norm}")

    url = CROSSREF_URL.format(doi=urllib.parse.quote(norm, safe=""))
    user_agent = f"genohalt-audit/0.4 (mailto:{mailto})" if mailto else DEFAULT_USER_AGENT
    headers = {"User-Agent": user_agent}
    st, body, err = http_get_with_backoff(
        url,
        headers=headers,
        http_get=http_get,
        rate_limiter=rate_limiter if rate_limiter is not None else _DEFAULT_LIMITER,
        timeout=timeout,
        max_retries=max_retries,
        sleep_fn=sleep_fn,
    )
    if st == "error":
        return ConnectorResult(ok=False, status="error", error=err, source_url=url)
    if st == "not_found":
        cache.set("crossref", norm, "not_found", None, source_url=url)
        return ConnectorResult(ok=False, status="not_found", data=None, source_url=url)
    try:
        payload = json.loads(body.decode("utf-8"))
        msg = payload.get("message")
        if not isinstance(msg, dict):
            return ConnectorResult(ok=False, status="error", error="Unexpected Crossref payload shape", source_url=url)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ConnectorResult(ok=False, status="error", error=f"Invalid Crossref JSON: {exc}", source_url=url)
    cache.set("crossref", norm, "ok", msg, source_url=url)
    return ConnectorResult(ok=True, status="ok", data=msg, from_cache=False, source_url=url)


def check_crossref_provenance(
    doi: str,
    cache: JsonDiskCache,
    *,
    offline: bool = False,
    http_get: HttpGetFn | None = None,
    rate_limiter: RateLimiter | None = None,
) -> tuple[ConnectorResult, list[Finding]]:
    """Inspect Crossref `update-to`, `updated-by` (incl. Retraction Watch), and title for Gate 1 defects."""
    res = fetch_crossref_work(doi, cache, offline=offline, http_get=http_get, rate_limiter=rate_limiter)
    if res.status == "error":
        return res, [
            Finding(
                gate="provenance",
                code=None,
                severity="advisory",
                rule="crossref_lookup_error",
                message=f"Crossref lookup failed for doi:{_normalize_doi(doi)}: {res.error} (status NOT assumed clean).",
                source_id="HEADER",
                evidence={"doi": doi, "error": res.error},
            )
        ]
    if res.status == "not_found" or not isinstance(res.data, Mapping):
        return res, [
            Finding(
                gate="provenance",
                code=None,
                severity="advisory",
                rule="crossref_doi_not_found",
                message=f"Crossref returned 404 for doi:{_normalize_doi(doi)}.",
                source_id="HEADER",
                evidence={"doi": doi},
            )
        ]

    msg = res.data
    findings: list[Finding] = []
    titles = msg.get("title") or []
    title_str = str(titles[0]) if titles else ""
    if title_str and _NOTICE_TITLE_RE.match(title_str):
        findings.append(
            Finding(
                gate="provenance",
                code="PROVENANCE_UNVERIFIED",
                severity="hard",
                rule="crossref_notice_title",
                message=f"Crossref title indicates standalone notice: {title_str!r}.",
                source_id="HEADER",
                evidence={"doi": doi, "title": title_str},
            )
        )

    for key in ("update-to", "updated-by"):
        for upd in msg.get(key) or []:
            if not isinstance(upd, Mapping):
                continue
            utype = str(upd.get("type") or "").strip().lower()
            label = str(upd.get("label") or "").strip().lower()
            source = str(upd.get("source") or "").strip().lower()
            if utype in _NOTICE_TYPES or any(nt in label for nt in _NOTICE_TYPES) or "retraction-watch" in source:
                findings.append(
                    Finding(
                        gate="provenance",
                        code="PROVENANCE_UNVERIFIED",
                        severity="hard",
                        rule=f"crossref_{key.replace('-', '_')}",
                        message=(
                            f"Crossref {key} reports type={upd.get('type')!r}, label={upd.get('label')!r}, "
                            f"source={upd.get('source')!r} (doi={upd.get('DOI')!r})."
                        ),
                        source_id="HEADER",
                        evidence={"field": key, "update": dict(upd)},
                    )
                )

    rel = msg.get("relation") or {}
    if isinstance(rel, Mapping):
        for rkey in ("is-retracted-by", "has-update", "is-corrected-by"):
            items = rel.get(rkey)
            if items:
                findings.append(
                    Finding(
                        gate="provenance",
                        code="PROVENANCE_UNVERIFIED",
                        severity="hard",
                        rule=f"crossref_relation_{rkey.replace('-', '_')}",
                        message=f"Crossref relation.{rkey} present: {items}.",
                        source_id="HEADER",
                        evidence={"relation": rkey, "entries": items},
                    )
                )
    return res, findings
