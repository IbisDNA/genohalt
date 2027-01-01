"""Cached NCBI Variation Services connector (<=1 req/s, strict error-vs-null separation)."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
from typing import Any, Callable, Mapping

from .. import contracts as C
from ..harvest.gwas_v2 import _GRCH37_ACCS, _GRCH38_ACCS, _placement
from ..verify.types import Finding
from ._cache import ConnectorResult, HttpGetFn, JsonDiskCache, RateLimiter, http_get_with_backoff
from .clingen_car import fetch_clingen_alleles

REFSNP_URL = "https://api.ncbi.nlm.nih.gov/variation/v0/refsnp/{rsnum}"
_RSID_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])(rs[1-9]\d*)(?![A-Za-z0-9])", re.IGNORECASE)
_DEFAULT_LIMITER = RateLimiter(min_interval_s=1.0)


def fetch_refsnp_checked(
    rsid: str,
    cache: JsonDiskCache,
    *,
    offline: bool = False,
    http_get: HttpGetFn | None = None,
    rate_limiter: RateLimiter | None = None,
    timeout: float = 30.0,
    max_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ConnectorResult:
    """Fetch NCBI RefSNP JSON with disk cache, <=1 req/s rate limit, and never caching HTTP errors."""
    norm = str(rsid).strip().lower()
    if not C.RSID_RE.match(norm):
        return ConnectorResult(ok=False, status="error", error=f"Invalid rsID format: {rsid!r}")

    cached = cache.get("ncbi_refsnp", norm)
    if cached is not None:
        st, payload, src = cached
        return ConnectorResult(ok=(st == "ok"), status=st, data=payload, from_cache=True, source_url=src)
    if offline:
        return ConnectorResult(ok=False, status="error", error=f"offline cache miss for {norm}")

    url = REFSNP_URL.format(rsnum=norm[2:])
    api_key = os.environ.get("NCBI_API_KEY", "").strip()
    if api_key:
        url = f"{url}?api_key={urllib.parse.quote(api_key)}"
    safe_url = REFSNP_URL.format(rsnum=norm[2:])  # Never record API key in cache/logs.

    st, body, err = http_get_with_backoff(
        url,
        http_get=http_get,
        rate_limiter=rate_limiter if rate_limiter is not None else _DEFAULT_LIMITER,
        timeout=timeout,
        max_retries=max_retries,
        sleep_fn=sleep_fn,
    )
    if st == "error":
        return ConnectorResult(ok=False, status="error", error=err, source_url=safe_url)
    if st == "not_found":
        cache.set("ncbi_refsnp", norm, "not_found", None, source_url=safe_url)
        return ConnectorResult(ok=False, status="not_found", data=None, source_url=safe_url)
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ConnectorResult(ok=False, status="error", error=f"Invalid JSON: {exc}", source_url=safe_url)
    if not isinstance(data, dict) or ("primary_snapshot_data" not in data and "merged_snapshot_data" not in data):
        return ConnectorResult(ok=False, status="error", error="Unexpected RefSNP payload shape", source_url=safe_url)
    cache.set("ncbi_refsnp", norm, "ok", data, source_url=safe_url)
    return ConnectorResult(ok=True, status="ok", data=data, from_cache=False, source_url=safe_url)


def _extract_all_placements(refsnp: Mapping[str, Any], acc_map: Mapping[str, str]) -> set[tuple[str, int]]:
    coords: set[tuple[str, int]] = set()
    for pl in (refsnp.get("primary_snapshot_data") or {}).get("placements_with_allele") or []:
        chrom = acc_map.get(pl.get("seq_id", ""))
        if not chrom or chrom == "MT":
            continue
        for al in pl.get("alleles") or []:
            spdi = (al.get("allele") or {}).get("spdi") or {}
            if spdi.get("position") is not None:
                coords.add((chrom.upper(), int(spdi["position"]) + 1))
                break
    return coords


def passport_from_refsnp(
    rsid: str,
    refsnp: Mapping[str, Any],
    *,
    gene: str = "",
    preferred_alleles: set[str] | None = None,
    eaf_values: Mapping[str, float] | None = None,
    eaf_source: str = "NCBI Variation Services (no EAF)",
) -> dict[str, Any] | None:
    """Construct a validated VariantPassport directly from a cached RefSNP JSON record."""
    norm = str(rsid).strip().lower()
    p38 = _placement(dict(refsnp), _GRCH38_ACCS, preferred_alleles=preferred_alleles)
    if p38 is None:
        return None
    p37 = _placement(dict(refsnp), _GRCH37_ACCS, preferred_alleles=preferred_alleles)
    forward = sorted([p38["ref"], p38["alts"][0]])
    aliases = sorted(
        {
            f"rs{m['merged_rsid']}"
            for m in (refsnp.get("dbsnp1_merges") or [])
            if m.get("merged_rsid")
        }
        - {norm}
    )
    passport = {
        "rsid": norm,
        "gene": gene,
        "aliases": aliases,
        "forward_alleles": forward,
        "palindromic": "".join(forward) in {"AT", "CG"},
        "placements": {"GRCh37": p37, "GRCh38": p38},
        "ancestry_eaf": {"source": eaf_source, "values": dict(eaf_values or {})},
    }
    C.validate_variant_passport(passport)
    return passport


def _describe_available_alleles(refsnp: Mapping[str, Any]) -> str:
    """Summarize exact GRCh38/GRCh37 SNV alleles from a RefSNP record for user disambiguation."""
    parts: list[str] = []
    for label, acc_map in (("GRCh38", _GRCH38_ACCS), ("GRCh37", _GRCH37_ACCS)):
        seen: list[str] = []
        for pl in (refsnp.get("primary_snapshot_data") or {}).get("placements_with_allele") or []:
            chrom = acc_map.get(pl.get("seq_id", ""))
            if not chrom or chrom == "MT":
                continue
            ref: str | None = None
            alts: list[str] = []
            pos1: int | None = None
            for al in pl.get("alleles") or []:
                spdi = (al.get("allele") or {}).get("spdi") or {}
                d = str(spdi.get("deleted_sequence") or "").upper()
                ins = str(spdi.get("inserted_sequence") or "").upper()
                if spdi.get("position") is None or not d:
                    continue
                pos1 = int(spdi["position"]) + 1
                if ref is None:
                    ref = d
                if ins and ins != ref and ins not in alts:
                    alts.append(ins)
            if ref and pos1 is not None:
                allele_str = "/".join([ref, *alts]) if alts else ref
                entry = f"chr{chrom}:{pos1} {allele_str}"
                if entry not in seen:
                    seen.append(entry)
        if seen:
            parts.append(f"{label}=" + ";".join(seen))
    return ", ".join(parts) if parts else "none"


def hydrate_passport(
    rsid: str,
    cache: JsonDiskCache,
    *,
    gene: str = "",
    preferred_alleles: set[str] | None = None,
    offline: bool = False,
    http_get: HttpGetFn | None = None,
    rate_limiter: RateLimiter | None = None,
) -> ConnectorResult:
    res = fetch_refsnp_checked(rsid, cache, offline=offline, http_get=http_get, rate_limiter=rate_limiter)
    if not res.ok:
        return res
    try:
        pp = passport_from_refsnp(rsid, res.data, gene=gene, preferred_alleles=preferred_alleles)
    except ValueError as exc:
        return ConnectorResult(ok=False, status="error", error=f"Passport validation failed: {exc}", source_url=res.source_url)
    if pp is None:
        avail = _describe_available_alleles(res.data)
        return ConnectorResult(
            ok=False,
            status="error",
            error=(
                f"{rsid} could not be resolved to a single-alt biallelic GRCh38 SNV "
                f"(available alleles: {avail}; pass --preferred-alleles e.g. C/T if multiallelic)."
            ),
            source_url=res.source_url,
        )
    return ConnectorResult(ok=True, status="ok", data=pp, from_cache=res.from_cache, source_url=res.source_url)


def _extract_coords_from_source(source: str, data: Mapping[str, Any]) -> set[tuple[str, int]]:
    if source == "clingen_car":
        coords: set[tuple[str, int]] = set()
        pls = data.get("placements") or {}
        for build in ("GRCh37", "GRCh38"):
            for entry in pls.get(build) or []:
                if isinstance(entry, Mapping) and entry.get("chromosome") and entry.get("position") is not None:
                    coords.add((str(entry["chromosome"]).upper().replace("CHR", ""), int(entry["position"])))
        return coords
    return _extract_all_placements(data, _GRCH38_ACCS) | _extract_all_placements(data, _GRCH37_ACCS)


def resolve_table_rsids_for_identity(
    source_packet: Mapping[str, Any],
    passport: Mapping[str, Any],
    cache: JsonDiskCache,
    *,
    max_lookups: int = 10,
    offline: bool = False,
    http_get: HttpGetFn | None = None,
    rate_limiter: RateLimiter | None = None,
    enable_clingen_failover: bool = True,
) -> list[Finding]:
    """Resolve non-matching table rsIDs via NCBI (with ClinGen CAR failover on NCBI errors only).

    Failover policy:
      - Trigger ClinGen Allele Registry strictly on NCBI transport/timeout/429/5xx (`status="error"`).
      - NEVER fail over on a clean NCBI HTTP 404 (`status="not_found"`).
      - Record `source="clingen_car"` in evidence when ClinGen serves the lookup.
      - Emit explicit `ncbi_lookup_error` whenever both NCBI and ClinGen fail.
    """
    allowed = {str(passport["rsid"]).lower(), *(str(a).lower() for a in passport.get("aliases") or [])}
    target_coords: set[tuple[str, int]] = set()
    for b in ("GRCh37", "GRCh38"):
        p = (passport.get("placements") or {}).get(b)
        if isinstance(p, Mapping) and p.get("chromosome") is not None and p.get("position") is not None:
            target_coords.add((str(p["chromosome"]).upper().replace("CHR", ""), int(p["position"])))

    candidates: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for t in source_packet.get("tables") or []:
        tid = str(t.get("table_id") or "")
        for row in t.get("rows") or []:
            for cell in row:
                for m in _RSID_TOKEN_RE.finditer(str(cell)):
                    rid = m.group(1).lower()
                    if rid not in allowed and rid not in seen_ids:
                        seen_ids.add(rid)
                        candidates.append((tid, rid))

    findings: list[Finding] = []
    for tid, rid in candidates[:max_lookups]:
        lookup_source = "ncbi_variation"
        res = fetch_refsnp_checked(rid, cache, offline=offline, http_get=http_get, rate_limiter=rate_limiter)
        ncbi_err: str | None = None
        if res.status == "error":
            ncbi_err = res.error
            # Never silently fall back on invalid rsID syntax or offline cache miss unless cached in ClinGen.
            if enable_clingen_failover and C.RSID_RE.match(rid):
                car_res = fetch_clingen_alleles(
                    rid, cache, offline=offline, http_get=http_get, rate_limiter=rate_limiter
                )
                if car_res.status == "ok":
                    res = car_res
                    lookup_source = "clingen_car"
                elif car_res.status == "not_found":
                    findings.append(
                        Finding(
                            gate="identity",
                            code="VARIANT_IDENTITY_MISMATCH",
                            severity="advisory",
                            rule="table_rsid_not_found_in_dbsnp",
                            message=f"{tid} cites rsID {rid!r}, not found in ClinGen CAR after NCBI error ({ncbi_err}).",
                            source_id=tid,
                            evidence={"rsid": rid, "source": "clingen_car", "ncbi_error": ncbi_err, "source_url": car_res.source_url},
                        )
                    )
                    continue
                else:
                    findings.append(
                        Finding(
                            gate="identity",
                            code=None,
                            severity="advisory",
                            rule="ncbi_lookup_error",
                            message=f"Both NCBI Variation ({ncbi_err}) and ClinGen CAR ({car_res.error}) failed for {rid}.",
                            source_id=tid,
                            evidence={"rsid": rid, "error": ncbi_err, "ncbi_error": ncbi_err, "clingen_error": car_res.error},
                        )
                    )
                    continue
            else:
                findings.append(
                    Finding(
                        gate="identity",
                        code=None,
                        severity="advisory",
                        rule="ncbi_lookup_error",
                        message=f"NCBI Variation lookup failed for table rsID {rid}: {ncbi_err}.",
                        source_id=tid,
                        evidence={"rsid": rid, "source": "ncbi_variation", "error": ncbi_err},
                    )
                )
                continue

        if res.status == "not_found":
            findings.append(
                Finding(
                    gate="identity",
                    code="VARIANT_IDENTITY_MISMATCH",
                    severity="advisory",
                    rule="table_rsid_not_found_in_dbsnp",
                    message=f"{tid} cites rsID {rid!r}, which returned 404 from NCBI Variation Services.",
                    source_id=tid,
                    evidence={"rsid": rid, "source": "ncbi_variation", "source_url": res.source_url},
                )
            )
            continue

        overlap = _extract_coords_from_source(lookup_source, res.data) & target_coords
        if overlap:
            ch, pos = sorted(overlap)[0]
            findings.append(
                Finding(
                    gate="identity",
                    code="VARIANT_IDENTITY_MISMATCH",
                    severity="hard",
                    rule="ncbi_resolved_coord_matches_different_rsid",
                    message=(
                        f"{tid} lists {rid!r}, which {lookup_source} resolves to target coordinate chr{ch}:{pos} "
                        f"matching {passport['rsid']} (not in passport aliases)."
                    ),
                    source_id=tid,
                    evidence={
                        "table_rsid": rid,
                        "target_rsid": passport["rsid"],
                        "coord": f"chr{ch}:{pos}",
                        "source": lookup_source,
                    },
                )
            )
    return findings
