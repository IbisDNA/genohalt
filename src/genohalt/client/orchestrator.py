"""End-to-end hybrid orchestrator: deterministic pre-checks + optional live connectors + bounded LLM re-query."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..ingest import DEFAULT_CACHE_DIR, JsonDiskCache, check_crossref_provenance, resolve_table_rsids_for_identity
from ..ingest._cache import HttpGetFn, RateLimiter
from ..verify import Finding, GateResult, HybridDecision, VerificationReport, audit_item, fuse_verification_and_rollout
from .llama_client import LLMResponse, LlamaClient


@dataclass(frozen=True)
class AuditOutcome:
    verdict: str | None
    defect_codes: tuple[str, ...]
    action: str
    llm_calls: int
    verification: VerificationReport
    decision: HybridDecision
    llm_first: LLMResponse | None
    llm_requery: LLMResponse | None
    online_enriched: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "defect_codes": list(self.defect_codes),
            "action": self.action,
            "llm_calls": self.llm_calls,
            "online_enriched": self.online_enriched,
            "hard_defects": list(self.verification.hard_defects),
            "advisory_flags": list(self.verification.advisory_flags),
            "absent_variant": self.verification.absent_variant,
            "decision": self.decision.to_dict(),
            "verification": self.verification.to_dict(),
            "llm_first": self.llm_first.to_dict() if self.llm_first else None,
            "llm_requery": self.llm_requery.to_dict() if self.llm_requery else None,
        }


def _merge_findings_into_gate(gate: GateResult, extra: list[Finding]) -> GateResult:
    if not extra:
        return gate
    all_f = gate.findings + tuple(extra)
    new_status = "defect" if any(f.severity == "hard" for f in all_f) else gate.status
    return GateResult(name=gate.name, status=new_status, findings=all_f, metadata=dict(gate.metadata))


def _enrich_report_online(
    report: VerificationReport,
    item: Mapping[str, Any],
    *,
    cache: JsonDiskCache,
    http_get: HttpGetFn | None = None,
    rate_limiter: RateLimiter | None = None,
    enable_crossref: bool = True,
    offline_enrich: bool = False,
) -> VerificationReport:
    sp = item.get("source_packet") or {}
    header = sp.get("document_header") or {}
    doi = header.get("doi") or (
        sp.get("expected_identifier") if str(sp.get("expected_identifier") or "").lower().startswith("doi:") else None
    )
    g_prov = report.provenance
    if enable_crossref and doi:
        _, cr_findings = check_crossref_provenance(
            str(doi), cache, offline=offline_enrich, http_get=http_get, rate_limiter=rate_limiter
        )
        g_prov = _merge_findings_into_gate(g_prov, cr_findings)

    g_ident = report.identity
    if report.absent_variant or any(f.rule == "prose_present_table_absent" for f in g_ident.findings):
        ncbi_findings = resolve_table_rsids_for_identity(
            sp, item["variant_passport"], cache, offline=offline_enrich, http_get=http_get, rate_limiter=rate_limiter
        )
        g_ident = _merge_findings_into_gate(g_ident, ncbi_findings)

    all_findings = g_prov.findings + g_ident.findings + report.tables.findings + report.math_checks.findings
    hard_defects: list[str] = []
    for g in (g_prov, g_ident, report.tables, report.math_checks):
        for c in g.hard_codes:
            if c not in hard_defects:
                hard_defects.append(c)
    advisory_flags = tuple(sorted({f.rule for f in all_findings if f.severity == "advisory"}))
    absent = bool(g_ident.metadata.get("absent_variant")) and not bool(g_ident.hard_codes)
    return VerificationReport(
        provenance=g_prov,
        identity=g_ident,
        tables=report.tables,
        math_checks=report.math_checks,
        all_findings=all_findings,
        hard_defects=tuple(hard_defects),
        advisory_flags=advisory_flags,
        absent_variant=absent,
        target_row_verified_clean=report.target_row_verified_clean,
        palindromic_anchor_info=dict(report.palindromic_anchor_info),
    )


def run_hybrid_audit(
    source_packet: Mapping[str, Any],
    candidate_claim: Mapping[str, Any],
    variant_passport: Mapping[str, Any],
    *,
    audit_spec: Mapping[str, Any] | None = None,
    client: LlamaClient | None = None,
    online: bool = False,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    strict_prompt_compat: bool = True,
    max_requeries: int = 1,
    http_get: HttpGetFn | None = None,
    rate_limiter: RateLimiter | None = None,
    enable_crossref: bool = True,
    offline_enrich: bool = False,
) -> AuditOutcome:
    """Execute the 4-step hybrid GenoHalt audit pipeline."""
    item: dict[str, Any] = {
        "source_packet": dict(source_packet),
        "candidate_claim": dict(candidate_claim),
        "variant_passport": dict(variant_passport),
    }
    if audit_spec is not None:
        item["audit_spec"] = dict(audit_spec)

    # Step 1: deterministic verification (+ optional live Crossref / NCBI enrichment)
    report = audit_item(item)
    if online:
        report = _enrich_report_online(
            report,
            item,
            cache=JsonDiskCache(cache_dir),
            http_get=http_get,
            rate_limiter=rate_limiter,
            enable_crossref=enable_crossref,
            offline_enrich=offline_enrich,
        )

    # Step 2: short-circuit immediately on any hard Gate 1-4 defect (zero LLM latency!)
    if report.hard_defects:
        dec = fuse_verification_and_rollout(report, None, ())
        return AuditOutcome(
            verdict=dec.verdict,
            defect_codes=dec.defect_codes,
            action=dec.action,
            llm_calls=0,
            verification=report,
            decision=dec,
            llm_first=None,
            llm_requery=None,
            online_enriched=online,
        )

    if client is None:
        dec = HybridDecision(
            verdict=None,
            defect_codes=(),
            action="deterministic_only_clean",
            needs_llm_requery=False,
            hard_defects=(),
            advisory_flags=report.advisory_flags,
            explanation="No hard deterministic defects fired and no LLM client was provided.",
        )
        return AuditOutcome(
            verdict=None,
            defect_codes=(),
            action=dec.action,
            llm_calls=0,
            verification=report,
            decision=dec,
            llm_first=None,
            llm_requery=None,
            online_enriched=online,
        )

    # Step 3: single LLM pass (strict_prompt_compat keeps trained prompt format untouched)
    llm1 = client.audit(
        item,
        strict_prompt_compat=strict_prompt_compat,
        anchor_info=report.palindromic_anchor_info,
        augmented_requery=False,
    )
    llm_calls = 1
    if not llm1.ok:
        dec = HybridDecision(
            verdict=None,
            defect_codes=(),
            action="llm_error",
            needs_llm_requery=False,
            hard_defects=report.hard_defects,
            advisory_flags=report.advisory_flags,
            explanation=f"LLM call failed or returned invalid contract: {llm1.error}",
        )
        return AuditOutcome(
            verdict=None, defect_codes=(), action=dec.action, llm_calls=llm_calls,
            verification=report, decision=dec, llm_first=llm1, llm_requery=None, online_enriched=online,
        )

    dec = fuse_verification_and_rollout(report, llm1.verdict, llm1.defect_codes)
    if not dec.needs_llm_requery or max_requeries < 1:
        return AuditOutcome(
            verdict=dec.verdict, defect_codes=dec.defect_codes, action=dec.action, llm_calls=llm_calls,
            verification=report, decision=dec, llm_first=llm1, llm_requery=None, online_enriched=online,
        )

    # Step 4: bounded single re-query with neutral verified-clean deterministic gate labels
    gate_labels = {
        "provenance": "provenance",
        "identity": "variant identity/orientation",
        "tables": "table structure",
        "math_checks": "CI/math containment",
    }
    clean_keys = [
        g.name
        for g in (report.provenance, report.identity, report.tables, report.math_checks)
        if g.status == "clean"
    ]
    if report.target_row_verified_clean and "math_checks" not in clean_keys:
        clean_keys.append("math_checks")
    clean_gates = [gate_labels.get(k, k) for k in clean_keys]
    llm2 = client.audit(
        item,
        strict_prompt_compat=False,
        clean_gates=clean_gates,
        anchor_info=report.palindromic_anchor_info,
        augmented_requery=True,
    )
    llm_calls += 1
    if not llm2.ok:
        dec2 = HybridDecision(
            verdict=None, defect_codes=(), action="requery_llm_error", needs_llm_requery=False,
            hard_defects=report.hard_defects, advisory_flags=report.advisory_flags,
            explanation=f"Bounded re-query failed: {llm2.error}",
        )
        return AuditOutcome(
            verdict=None, defect_codes=(), action=dec2.action, llm_calls=llm_calls,
            verification=report, decision=dec2, llm_first=llm1, llm_requery=llm2, online_enriched=online,
        )

    dec2 = fuse_verification_and_rollout(report, llm2.verdict, llm2.defect_codes)
    if dec2.needs_llm_requery:
        final_dec = HybridDecision(
            verdict=None, defect_codes=(), action="requery_unresolved", needs_llm_requery=False,
            hard_defects=report.hard_defects, advisory_flags=report.advisory_flags,
            explanation=f"LLM persisted with vetoed defect after bounded re-query: {dec2.explanation}",
        )
    else:
        final_dec = HybridDecision(
            verdict=dec2.verdict, defect_codes=dec2.defect_codes, action="requery_resolved",
            needs_llm_requery=False, hard_defects=report.hard_defects, advisory_flags=report.advisory_flags,
            explanation=f"Resolved on bounded re-query (clean gates: {clean_gates}).",
        )
    return AuditOutcome(
        verdict=final_dec.verdict, defect_codes=final_dec.defect_codes, action=final_dec.action,
        llm_calls=llm_calls, verification=report, decision=final_dec, llm_first=llm1, llm_requery=llm2,
        online_enriched=online,
    )
