"""Structured, strictly typed data contracts for deterministic pre-verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Severity = Literal["hard", "advisory"]
GateStatus = Literal["defect", "clean", "absent", "unknown"]


@dataclass(frozen=True)
class Finding:
    gate: str
    code: str | None
    severity: Severity
    rule: str
    message: str
    source_id: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateResult:
    name: str
    status: GateStatus
    findings: tuple[Finding, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def hard_codes(self) -> tuple[str, ...]:
        seen: list[str] = []
        for f in self.findings:
            if f.severity == "hard" and f.code and f.code not in seen:
                seen.append(f.code)
        return tuple(seen)

    @property
    def advisory_findings(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity == "advisory")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "hard_codes": list(self.hard_codes),
            "findings": [f.to_dict() for f in self.findings],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class VerificationReport:
    provenance: GateResult
    identity: GateResult
    tables: GateResult
    math_checks: GateResult
    all_findings: tuple[Finding, ...]
    hard_defects: tuple[str, ...]
    advisory_flags: tuple[str, ...]
    absent_variant: bool
    target_row_verified_clean: bool
    palindromic_anchor_info: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "provenance": self.provenance.to_dict(),
            "identity": self.identity.to_dict(),
            "tables": self.tables.to_dict(),
            "math_checks": self.math_checks.to_dict(),
            "hard_defects": list(self.hard_defects),
            "advisory_flags": list(self.advisory_flags),
            "absent_variant": self.absent_variant,
            "target_row_verified_clean": self.target_row_verified_clean,
            "palindromic_anchor_info": dict(self.palindromic_anchor_info),
            "all_findings": [f.to_dict() for f in self.all_findings],
        }
