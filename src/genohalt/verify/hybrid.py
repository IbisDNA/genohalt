"""Deterministic + LLM fusion engine following GenoHalt's ordered 5-step decision tree."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from .types import VerificationReport

CODE_PROV = "PROVENANCE_UNVERIFIED"
CODE_VAR = "VARIANT_IDENTITY_MISMATCH"
CODE_AMB = "AMBIGUOUS_ORIENTATION"
CODE_TBL = "TABLE_DEFECT"
CODE_DATA = "DATA_INCONSISTENCY"
CODE_DES = "DESIGN_CONFOUNDING"


@dataclass(frozen=True)
class HybridDecision:
    verdict: str | None
    defect_codes: tuple[str, ...]
    action: str
    needs_llm_requery: bool
    hard_defects: tuple[str, ...]
    advisory_flags: tuple[str, ...]
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fuse_verification_and_rollout(
    report: VerificationReport,
    llm_verdict: str | None,
    llm_defect_codes: Sequence[str] = (),
    *,
    veto_absent_identity_halt: bool = True,
    veto_verified_clean_gates: bool = True,
) -> HybridDecision:
    """Fuse a deterministic VerificationReport with an LLM rollout in strict 5-step priority order.

    Note: when a clean deterministic gate vetoes an unsupported LLM HALT_DEFECT (e.g. Q8_0's
    '? No -> HALT_DEFECT' DATA_INCONSISTENCY slip), `needs_llm_requery=True` signals live callers
    to re-query the LLM for SUPPORTS/REFUTES direction with the clean-check hint.
    """
    llm_codes = tuple(sorted(set(str(c) for c in llm_defect_codes)))
    adv = report.advisory_flags
    hard = report.hard_defects

    # Step 1 — Hard Provenance Gate
    if report.provenance.hard_codes:
        return HybridDecision(
            verdict="HALT_DEFECT",
            defect_codes=report.provenance.hard_codes,
            action="override_hard_defect:step1_provenance",
            needs_llm_requery=False,
            hard_defects=hard,
            advisory_flags=adv,
            explanation=f"Deterministic Gate 1 fired: {list(report.provenance.hard_codes)}.",
        )

    # Step 2 — Hard Variant Identity / Palindromic Orientation Gate
    if report.identity.hard_codes:
        codes = tuple(sorted(set(report.identity.hard_codes)))
        return HybridDecision(
            verdict="HALT_DEFECT",
            defect_codes=codes,
            action="override_hard_defect:step2_identity",
            needs_llm_requery=False,
            hard_defects=hard,
            advisory_flags=adv,
            explanation=f"Deterministic Gate 2 fired: {list(codes)}.",
        )

    # Step 3 — Absent-variant guard against false VARIANT_IDENTITY_MISMATCH / AMBIGUOUS_ORIENTATION.
    # Stand down on VARIANT_IDENTITY_MISMATCH if online NCBI enrichment saw an unresolved/404 table
    # rsID or lookup error (we do not treat unverified/missing-in-dbSNP table IDs as proof of clean absence).
    if veto_absent_identity_halt and report.absent_variant:
        unverified_table_rsid = any(
            f.rule in ("table_rsid_not_found_in_dbsnp", "ncbi_lookup_error")
            for f in report.identity.findings
        )
        can_veto_var = not (CODE_VAR in llm_codes and unverified_table_rsid)
        if can_veto_var and llm_verdict == "HALT_DEFECT" and set(llm_codes) <= {CODE_VAR, CODE_AMB}:
            return HybridDecision(
                verdict="NOT_ENOUGH_INFO",
                defect_codes=(),
                action="veto_false_alarm_to_nei:absent_variant",
                needs_llm_requery=False,
                hard_defects=hard,
                advisory_flags=adv,
                explanation=(
                    f"Target rsID/aliases/coordinates are completely absent from packet; "
                    f"vetoed LLM {list(llm_codes)} -> NOT_ENOUGH_INFO."
                ),
            )

    # Step 4 — Hard Table Defect / Data Inconsistency Gate
    step4_codes = tuple(sorted(set(report.tables.hard_codes) | set(report.math_checks.hard_codes)))
    if step4_codes:
        # Preserve DESIGN_CONFOUNDING if LLM also detected confounding alongside a hard Step 4 defect.
        merged = list(step4_codes)
        if CODE_DES in llm_codes and CODE_DES not in merged:
            merged.append(CODE_DES)
        return HybridDecision(
            verdict="HALT_DEFECT",
            defect_codes=tuple(sorted(set(merged))),
            action="override_hard_defect:step4_table_or_math",
            needs_llm_requery=False,
            hard_defects=hard,
            advisory_flags=adv,
            explanation=f"Deterministic Gate 4 fired: {merged}.",
        )

    # Step 5 — Veto unsupported quantized LLM HALT false alarms when deterministic gate verified clean
    if veto_verified_clean_gates and llm_verdict == "HALT_DEFECT" and llm_codes:
        veto_reasons: list[str] = []
        remaining_codes = list(llm_codes)

        if CODE_DATA in remaining_codes and report.math_checks.status == "clean" and report.target_row_verified_clean:
            remaining_codes.remove(CODE_DATA)
            veto_reasons.append("math_checks verified clean on target row")
        if CODE_TBL in remaining_codes and report.tables.status == "clean":
            remaining_codes.remove(CODE_TBL)
            veto_reasons.append("tables verified structurally clean")
        if CODE_PROV in remaining_codes and report.provenance.status == "clean" and report.provenance.metadata.get("title_checked"):
            remaining_codes.remove(CODE_PROV)
            veto_reasons.append("provenance verified clean")
        if CODE_AMB in remaining_codes and (
            not report.palindromic_anchor_info.get("palindromic")
            or report.palindromic_anchor_info.get("anchored")
        ):
            remaining_codes.remove(CODE_AMB)
            veto_reasons.append("variant is non-palindromic or explicitly anchored")

        if veto_reasons:
            if remaining_codes:
                return HybridDecision(
                    verdict="HALT_DEFECT",
                    defect_codes=tuple(sorted(remaining_codes)),
                    action="veto_partial_codes",
                    needs_llm_requery=False,
                    hard_defects=hard,
                    advisory_flags=adv,
                    explanation=f"Vetoed unsupported code(s) ({'; '.join(veto_reasons)}); kept {remaining_codes}.",
                )
            return HybridDecision(
                verdict=("NOT_ENOUGH_INFO" if report.absent_variant else None),
                defect_codes=(),
                action=("veto_false_alarm_to_nei:verified_clean" if report.absent_variant else "veto_false_alarm_needs_llm_requery"),
                needs_llm_requery=not report.absent_variant,
                hard_defects=hard,
                advisory_flags=adv,
                explanation=(
                    f"Vetoed LLM HALT_DEFECT {list(llm_codes)} ({'; '.join(veto_reasons)}); "
                    + ("routed to NOT_ENOUGH_INFO (absent variant)." if report.absent_variant else "live mode must re-query LLM for SUPPORTS/REFUTES.")
                ),
            )

    # Preserve LLM judgment (DESIGN_CONFOUNDING, SUPPORTS, REFUTES, NOT_ENOUGH_INFO, etc.)
    return HybridDecision(
        verdict=llm_verdict,
        defect_codes=llm_codes if llm_verdict == "HALT_DEFECT" else (),
        action="keep_llm",
        needs_llm_requery=False,
        hard_defects=hard,
        advisory_flags=adv,
        explanation="No deterministic override or veto triggered; preserved LLM output.",
    )
