"""Gate 4 (TABLE_DEFECT): case-sensitive duplicate/typo headers, shifted headers, blank decisive cols, ragged rows."""

from __future__ import annotations

import re
from typing import Any, Mapping

from ..contracts import normalize_table_text
from .identity import find_target_table_rows
from .types import Finding, GateResult

CODE = "TABLE_DEFECT"

_MISSING_TOKENS = frozenset({"", "nr", "—", "–", "-", "missing", "na", "n/a", "unreported", "not shown"})
_DECISIVE_COL_RE = re.compile(
    r"(?<![a-z])(?:or|odds\s*ratio|beta|β|hr|rr|95%?\s*ci|ci|se|std\.?\s*error|standard\s+error)(?![a-z])",
    re.IGNORECASE,
)


def check_tables(item: Mapping[str, Any]) -> GateResult:
    """Check all tables for structural defects using exact case-preserving headers (TT != Tt != tt)."""
    sp = item.get("source_packet") or {}
    tables = sp.get("tables") or []
    if not tables:
        return GateResult(name="tables", status="clean", findings=(), metadata={"n_tables": 0})

    findings: list[Finding] = []
    passport = item.get("variant_passport")
    spec_tid = str((item.get("audit_spec") or {}).get("table_id") or "").strip()
    target_tids = {h["table_id"] for h in find_target_table_rows(sp, passport)} if isinstance(passport, Mapping) else set()
    if spec_tid:
        target_tids.add(spec_tid)

    for t in tables:
        tid = str(t.get("table_id") or "T?")
        is_target_table = (not target_tids) or (tid in target_tids)
        raw_headers = [str(h) for h in t.get("headers") or []]
        norm_headers = [normalize_table_text(h) for h in raw_headers]
        rows = [[str(c) for c in row] for row in t.get("rows") or []]

        # 1. Case-sensitive duplicate non-empty headers (catches TT/Tt/Tt and duplicated column labels).
        # Hard defect only on tables in scope (audit_spec.table_id or containing target variant/locus);
        # repeated headers on uninvolved tables (e.g. multi-trait P-value columns) become advisory.
        seen: dict[str, int] = {}
        dups: list[str] = []
        for idx, h in enumerate(norm_headers):
            if not h or h in ("—", "–", "-"):
                continue
            if h in seen:
                if h not in dups:
                    dups.append(h)
            else:
                seen[h] = idx
        dup_sev = "hard" if is_target_table else "advisory"
        dup_rule = "duplicate_header" if is_target_table else "duplicate_header_off_target"
        for d in dups:
            findings.append(
                Finding(
                    gate="tables",
                    code=CODE,
                    severity=dup_sev,  # type: ignore[arg-type]
                    rule=dup_rule,
                    message=f"{tid} has case-sensitive duplicate header {d!r}.",
                    source_id=tid,
                    evidence={
                        "row_label": "__HEADER__",
                        "col_header": d,
                        "cell_value": d,
                        "on_target_table": is_target_table,
                    },
                )
            )

        # 2. Blank / placeholder shifted header (e.g. ['SNP', '—', ...]) with blank trailing column
        if len(norm_headers) >= 3 and any(h in ("", "—", "–") for h in norm_headers[1:-1]):
            if rows and all(len(r) == len(raw_headers) and not r[-1].strip() for r in rows):
                blank_pos = [i for i in range(1, len(norm_headers) - 1) if norm_headers[i] in ("", "—", "–")]
                findings.append(
                    Finding(
                        gate="tables",
                        code=CODE,
                        severity="hard",
                        rule="shifted_header_alignment",
                        message=f"{tid} inserts blank/dash header at column(s) {blank_pos} with blank trailing column.",
                        source_id=tid,
                        evidence={"headers": raw_headers, "blank_header_indices": blank_pos},
                    )
                )

        # 3. Missing / blank decisive column across ALL data rows
        if rows and len(rows) >= 2:
            for ci, h in enumerate(norm_headers):
                if ci == 0 or not _DECISIVE_COL_RE.search(h):
                    continue
                col_vals = [r[ci].strip().lower() for r in rows if ci < len(r)]
                if col_vals and all(v in _MISSING_TOKENS for v in col_vals):
                    # Ignore bare '-' columns only when header is plain beta on an OR table?
                    # Plain empty/NR/missing/— across all rows is decisive missingness; '-' alone is advisory.
                    if set(col_vals) <= {"-"}:
                        findings.append(
                            Finding(
                                gate="tables",
                                code=CODE,
                                severity="advisory",
                                rule="dash_only_decisive_col",
                                message=f"{tid} column {h!r} contains only '-'.",
                                source_id=tid,
                                evidence={"col_header": h},
                            )
                        )
                    else:
                        findings.append(
                            Finding(
                                gate="tables",
                                code=CODE,
                                severity="hard",
                                rule="missing_decisive_col",
                                message=f"{tid} decisive column {h!r} is blank/missing across all {len(col_vals)} rows.",
                                source_id=tid,
                                evidence={"col_header": h, "sample_tokens": sorted(set(col_vals))},
                            )
                        )

        # 4. Ragged rows (len(row) != len(headers) on data rows)
        if raw_headers:
            ragged = [
                (ri, len(r))
                for ri, r in enumerate(rows)
                if len(r) != len(raw_headers) and len(r) > 1  # ignore 1-cell spanning section banners
            ]
            if ragged:
                findings.append(
                    Finding(
                        gate="tables",
                        code=CODE,
                        severity="hard",
                        rule="ragged_row_length",
                        message=f"{tid} has {len(ragged)} row(s) with column count != header count ({len(raw_headers)}).",
                        source_id=tid,
                        evidence={"header_len": len(raw_headers), "ragged_examples": ragged[:5]},
                    )
                )

    status = "defect" if any(f.severity == "hard" for f in findings) else "clean"
    return GateResult(name="tables", status=status, findings=tuple(findings), metadata={"n_tables": len(tables)})
