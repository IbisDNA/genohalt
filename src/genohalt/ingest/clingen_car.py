"""Cached ClinGen Allele Registry (CAR) failover connector for GRCh37/GRCh38 rsID coordinate lookup."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Mapping

from .. import contracts as C
from ._cache import ConnectorResult, HttpGetFn, JsonDiskCache, RateLimiter, http_get_with_backoff

CLINGEN_CAR_URL = "https://reg.clinicalgenome.org/alleles?dbSNP.rs={rsnum}"
_DEFAULT_LIMITER = RateLimiter(min_interval_s=1.0)
_HGVS_ACC_RE = re.compile(r"^(NC_\d{6}\.\d+):g\.(\d+)", re.IGNORECASE)


def _norm_chrom(raw: Any) -> str:
    s = str(raw or "").strip().upper()
    if s.startswith("CHR"):
        s = s[3:]
    return s


def parse_clingen_genomic_placements(payload: Any) -> dict[str, list[dict[str, Any]]]:
    """Normalize ClinGen CAR allele array into {GRCh37: [...], GRCh38: [...]} placements.

    Each entry has {"chromosome": str, "position": int (1-based), "ref": str, "alt": str}.
    """
    records = payload if isinstance(payload, list) else ([payload] if isinstance(payload, Mapping) else [])
    out: dict[str, list[dict[str, Any]]] = {"GRCh37": [], "GRCh38": []}
    seen: dict[str, set[tuple[str, int, str, str]]] = {"GRCh37": set(), "GRCh38": set()}

    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        for ga in rec.get("genomicAlleles") or []:
            if not isinstance(ga, Mapping):
                continue
            rg = str(ga.get("referenceGenome") or "").strip().upper()
            build = "GRCh38" if "38" in rg or "HG38" in rg else ("GRCh37" if "37" in rg or "HG19" in rg else "")
            if not build:
                continue
            chrom = _norm_chrom(ga.get("chromosome"))
            coords = ga.get("coordinates") or []
            if not chrom or chrom == "MT":
                continue
            if coords and isinstance(coords[0], Mapping):
                c0 = coords[0]
                start = c0.get("start")
                if start is None:
                    continue
                pos1 = int(start) + 1
                ref = str(c0.get("referenceAllele") or "").upper()
                alt = str(c0.get("allele") or "").upper()
                key = (chrom, pos1, ref, alt)
                if key not in seen[build]:
                    seen[build].add(key)
                    out[build].append({"chromosome": chrom, "position": pos1, "ref": ref, "alt": alt})
            else:
                for hv in ga.get("hgvs") or []:
                    mh = _HGVS_ACC_RE.match(str(hv))
                    if mh:
                        pos1 = int(mh.group(2))
                        key = (chrom, pos1, "", "")
                        if key not in seen[build]:
                            seen[build].add(key)
                            out[build].append({"chromosome": chrom, "position": pos1, "ref": "", "alt": ""})
                        break
    return out


def fetch_clingen_alleles(
    rsid: str,
    cache: JsonDiskCache,
    *,
    offline: bool = False,
    http_get: HttpGetFn | None = None,
    rate_limiter: RateLimiter | None = None,
    timeout: float = 30.0,
    max_retries: int = 2,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ConnectorResult:
    """Query ClinGen Allele Registry by dbSNP rsID with disk caching under clingen_car/."""
    norm = str(rsid).strip().lower()
    if not C.RSID_RE.match(norm):
        return ConnectorResult(ok=False, status="error", error=f"Invalid rsID format: {rsid!r}")

    cached = cache.get("clingen_car", norm)
    if cached is not None:
        st, payload, src = cached
        return ConnectorResult(ok=(st == "ok"), status=st, data=payload, from_cache=True, source_url=src)
    if offline:
        return ConnectorResult(ok=False, status="error", error=f"offline cache miss for {norm}")

    url = CLINGEN_CAR_URL.format(rsnum=norm[2:])
    st, body, err = http_get_with_backoff(
        url,
        http_get=http_get,
        rate_limiter=rate_limiter if rate_limiter is not None else _DEFAULT_LIMITER,
        timeout=timeout,
        max_retries=max_retries,
        sleep_fn=sleep_fn,
    )
    if st == "error":
        return ConnectorResult(ok=False, status="error", error=err, source_url=url)
    if st == "not_found":
        cache.set("clingen_car", norm, "not_found", None, source_url=url)
        return ConnectorResult(ok=False, status="not_found", data=None, source_url=url)
    try:
        raw = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ConnectorResult(ok=False, status="error", error=f"Invalid ClinGen JSON: {exc}", source_url=url)
    if not isinstance(raw, (list, dict)):
        return ConnectorResult(ok=False, status="error", error="Unexpected ClinGen payload shape", source_url=url)
    if isinstance(raw, list) and not raw:
        cache.set("clingen_car", norm, "not_found", None, source_url=url)
        return ConnectorResult(ok=False, status="not_found", data=None, source_url=url)

    placements = parse_clingen_genomic_placements(raw)
    if not placements["GRCh37"] and not placements["GRCh38"]:
        return ConnectorResult(ok=False, status="error", error="ClinGen returned no GRCh37/GRCh38 genomicAlleles", source_url=url)

    normalized = {"source": "clingen_car", "rsid": norm, "placements": placements}
    cache.set("clingen_car", norm, "ok", normalized, source_url=url)
    return ConnectorResult(ok=True, status="ok", data=normalized, from_cache=False, source_url=url)
