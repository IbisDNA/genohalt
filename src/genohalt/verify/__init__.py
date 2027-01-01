"""Pure-Python deterministic pre-verification & hybrid fusion for GenoHalt Track A (0 CU)."""

from __future__ import annotations

from typing import Any, Mapping

from .hybrid import HybridDecision, fuse_verification_and_rollout
from .identity import check_identity, extract_palindromic_anchor, find_target_table_rows
from .math_checks import check_math
from .provenance import check_provenance
from .tables import check_tables
from .types import Finding, GateResult, VerificationReport


def audit_item(item: Mapping[str, Any]) -> VerificationReport:
    """Run all four stateless deterministic gates on a single GenoHalt packet."""
    g_prov = check_provenance(item)
    g_ident = check_identity(item)
    g_tbl = check_tables(item)
    g_math = check_math(item)

    all_findings = g_prov.findings + g_ident.findings + g_tbl.findings + g_math.findings
    hard_defects: list[str] = []
    for g in (g_prov, g_ident, g_tbl, g_math):
        for c in g.hard_codes:
            if c not in hard_defects:
                hard_defects.append(c)
    advisory_flags = tuple(sorted({f.rule for f in all_findings if f.severity == "advisory"}))

    return VerificationReport(
        provenance=g_prov,
        identity=g_ident,
        tables=g_tbl,
        math_checks=g_math,
        all_findings=all_findings,
        hard_defects=tuple(hard_defects),
        advisory_flags=advisory_flags,
        absent_variant=bool(g_ident.metadata.get("absent_variant")),
        target_row_verified_clean=bool(g_math.metadata.get("target_row_verified_clean")),
        palindromic_anchor_info=dict(g_ident.metadata.get("anchor_info") or {}),
    )


__all__ = [
    "Finding",
    "GateResult",
    "HybridDecision",
    "VerificationReport",
    "audit_item",
    "check_identity",
    "check_math",
    "check_provenance",
    "check_tables",
    "extract_palindromic_anchor",
    "find_target_table_rows",
    "fuse_verification_and_rollout",
]
