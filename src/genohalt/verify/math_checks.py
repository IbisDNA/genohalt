"""Gate 4 (DATA_INCONSISTENCY): CI containment, positivity, subgroup sums, Wald z/P, advisory OR cross-check."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

from ..harvest.natural_screen import _parse_number, _rounding_tolerance
from .identity import find_target_table_rows
from .types import Finding, GateResult

CODE = "DATA_INCONSISTENCY"

# Flexible OR/HR/RR/Beta + 95% CI cell matcher (handles unicode minus, en/em dash, 'to', footnote daggers).
_EST_CI_RE = re.compile(
    r"^\s*([-+]?\d+(?:\.\d+)?)\s*[†‡*a-z]?\s*\(\s*(?:95\s*%?\s*CI\s*[:\s]*)?"
    r"([-+]?\d+(?:\.\d+)?)\s*(?:[–—−\-]|to)\s*([-+]?\d+(?:\.\d+)?)\s*\)\s*[†‡*a-z]?\s*$",
    re.IGNORECASE,
)
_CI_ONLY_RE = re.compile(
    r"^\s*\[?\s*([-+]?\d+(?:\.\d+)?)\s*(?:[–—−\-]|to|,)\s*([-+]?\d+(?:\.\d+)?)\s*\]?\s*$",
    re.IGNORECASE,
)
_RATIO_COL_RE = re.compile(r"(?<![a-z])(?:or|aor|odds\s*ratio|hr|rr)(?![a-z])", re.IGNORECASE)
_BETA_COL_RE = re.compile(r"(?<![a-z])(?:beta|β|diff|mean\s+diff|log\s*or|slope)(?![a-z])", re.IGNORECASE)
_SE_COL_RE = re.compile(r"(?<![a-z])(?:se|stderr|std\.?\s*error|standard\s+error)(?![a-z])", re.IGNORECASE)
_CI_COL_RE = re.compile(r"(?<![a-z])(?:95\s*%?\s*ci|ci)(?![a-z])", re.IGNORECASE)
_P_COL_RE = re.compile(r"^(?:p|p[\s\-_]*value|pvalue)\b", re.IGNORECASE)
_SLASH_GENO_RE = re.compile(r"^\s*(\d[\d,]*)\s*/\s*(\d[\d,]*)\s*/\s*(\d[\d,]*)\s*$")
_COUNT_PCT_RE = re.compile(r"^\s*(\d[\d,]*)\s*\(\s*(\d+(?:\.\d+)?)\s*%?\s*\)\s*$")
_RISK_ALLELE_COL_RE = re.compile(r"\b(?:risk|effect)\s*allele\b", re.IGNORECASE)
_MAJOR_MINOR_COL_RE = re.compile(r"\bmajor\s*/\s*minor\b", re.IGNORECASE)
_MINOR_ALLELE_COL_RE = re.compile(r"\bminor\s*allele\b", re.IGNORECASE)
_SINGLE_BASE_RE = re.compile(r"^\s*([ACGT])\s*$", re.IGNORECASE)
_BASE_PAIR_RE = re.compile(r"^\s*([ACGT])\s*/\s*([ACGT])\s*$", re.IGNORECASE)
_GENO_LABEL_RE = re.compile(r"^\s*([ACGT]{2}(?:\s*/\s*[ACGT]{2})*)\s*$", re.IGNORECASE)
_RSID_ANY_RE = re.compile(r"(?<![A-Za-z0-9])rs[1-9]\d*(?![A-Za-z0-9])", re.IGNORECASE)


def _dec_places(text: str) -> int:
    m = re.search(r"\.(\d+)", text)
    return len(m.group(1)) if m else 0


def _est_ci_tol(est_s: str, lo_s: str, hi_s: str) -> float:
    """Half-ULP rounding slack from the least precise printed endpoint so valid rounded CIs never FP."""
    decs = max(0, min(_dec_places(est_s), _dec_places(lo_s), _dec_places(hi_s)))
    return 0.55 * (10.0 ** (-decs))


def _or_from_counts(a: float, b: float, c: float, d: float) -> float | None:
    if min(a, b, c, d) <= 0:
        return None
    return (a * d) / (b * c)


def _parse_leading_count(cell: str) -> int | None:
    m = _COUNT_PCT_RE.match(cell)
    if m:
        return int(m.group(1).replace(",", ""))
    s = cell.strip().replace(",", "")
    return int(s) if s.isdigit() else None


def _risk_allele_is_major(
    headers: list[str],
    cells: list[str],
    risk_allele: str,
    tables: list[Mapping[str, Any]],
    target_rows: set[tuple[str, int]],
) -> tuple[bool, str | None]:
    """Check whether the table packet itself demonstrates that `risk_allele` is the major allele."""
    for h, cell in zip(headers, cells):
        if _MAJOR_MINOR_COL_RE.search(h):
            m = _BASE_PAIR_RE.match(cell)
            if m:
                return (risk_allele == m.group(1).upper(), "major_minor_col")
        elif _MINOR_ALLELE_COL_RE.search(h) and not _MAJOR_MINOR_COL_RE.search(h):
            m = _SINGLE_BASE_RE.match(cell)
            if m and m.group(1).upper() != risk_allele:
                return (True, "minor_allele_col")

    # Fallback: check genotype-breakdown sub-rows directly beneath the target rsID in any packet table.
    for t in tables:
        tid = str(t.get("table_id") or "")
        th = [str(x).strip().lower() for x in t.get("headers") or []]
        trows = [[str(c).strip() for c in r] for r in t.get("rows") or []]
        ctrl_cols = [i for i, h in enumerate(th) if "control" in h or "ctrl" in h]
        for r_idx, row in enumerate(trows):
            if (tid, r_idx) not in target_rows or not ctrl_cols:
                continue
            # Only treat as a header-separator row if subsequent rows hold genotype labels (e.g. CC, TT/TC).
            hom_rr = 0
            other_cnt = 0
            saw_rr = False
            saw_other = False
            for sub in trows[r_idx + 1 : r_idx + 6]:
                if not sub:
                    continue
                lbl = sub[0].strip()
                if _RSID_ANY_RE.search(lbl):
                    break
                mg = _GENO_LABEL_RE.match(lbl)
                if not mg:
                    break
                parts = [p.strip().upper() for p in mg.group(1).split("/")]
                cnts = [c for ci in ctrl_cols if ci < len(sub) and (c := _parse_leading_count(sub[ci])) is not None]
                if not cnts:
                    continue
                total_c = sum(cnts)
                if parts == [risk_allele * 2]:
                    hom_rr += total_c
                    saw_rr = True
                elif all(risk_allele * 2 != p for p in parts):
                    other_cnt += total_c
                    saw_other = True
            if saw_rr and saw_other and hom_rr > other_cnt:
                return (True, "genotype_subrows")
    return (False, None)


def _check_advisory_or_inversion(
    tid: str,
    row_label: str,
    headers: list[str],
    cells: list[str],
    printed_ors: list[tuple[str, float]],
    *,
    tables: list[Mapping[str, Any]] = (),  # type: ignore[assignment]
    target_rows: set[tuple[str, int]] = frozenset(),  # type: ignore[assignment]
) -> list[Finding]:
    """Advisory-only cross-checks on crude minor-allele OR vs printed OR and Risk-allele labeling."""
    if not printed_ors:
        return []
    findings: list[Finding] = []
    case_triplet: tuple[int, int, int] | None = None
    ctrl_triplet: tuple[int, int, int] | None = None
    ctrl_maf: float | None = None
    non_ctrl_mafs: list[tuple[str, float]] = []
    risk_allele: str | None = None

    for h, cell in zip(headers, cells):
        hl = h.lower()
        if risk_allele is None and _RISK_ALLELE_COL_RE.search(h) and not _MAJOR_MINOR_COL_RE.search(h):
            mr = _SINGLE_BASE_RE.match(cell)
            if mr:
                risk_allele = mr.group(1).upper()
        m_tri = _SLASH_GENO_RE.match(cell)
        if m_tri:
            vals = tuple(int(g.replace(",", "")) for g in m_tri.groups())
            if "control" in hl or "ctrl" in hl:
                if ctrl_triplet is None:
                    ctrl_triplet = vals  # type: ignore[assignment]
            elif "case" in hl or "patient" in hl:
                if case_triplet is None:
                    case_triplet = vals  # type: ignore[assignment]
            continue
        if ("maf" in hl or "raf" in hl or "freq" in hl) and "hwe" not in hl:
            v = _parse_number(cell.replace("%", ""))
            if v is not None and 0 < v < 1:
                if "control" in hl or "ctrl" in hl:
                    if ctrl_maf is None:
                        ctrl_maf = v
                else:
                    non_ctrl_mafs.append((h, v))

    recomputed: tuple[str, float] | None = None
    if case_triplet and ctrl_triplet:
        c0, c1, c2 = case_triplet
        t0, t1, t2 = ctrl_triplet
        # Orient minor allele consistently regardless of major-first vs minor-first column ordering.
        if (2 * c0 + c1) + (2 * t0 + t1) <= (2 * c2 + c1) + (2 * t2 + t1):
            a_case, b_case = 2 * c0 + c1, 2 * c2 + c1
            a_ctrl, b_ctrl = 2 * t0 + t1, 2 * t2 + t1
        else:
            a_case, b_case = 2 * c2 + c1, 2 * c0 + c1
            a_ctrl, b_ctrl = 2 * t2 + t1, 2 * t0 + t1
        cand_or = _or_from_counts(a_case, b_case, a_ctrl, b_ctrl)
        if cand_or is not None:
            recomputed = ("genotype_counts", cand_or)
    elif ctrl_maf is not None and non_ctrl_mafs:
        # Prefer explicit case/patient MAF column, else first non-control MAF column (e.g. "CD | MAF").
        chosen_maf = next(
            (v for h, v in non_ctrl_mafs if "case" in h.lower() or "patient" in h.lower()),
            non_ctrl_mafs[0][1],
        )
        cand_or = (chosen_maf / (1.0 - chosen_maf)) / (ctrl_maf / (1.0 - ctrl_maf))
        recomputed = ("case_control_maf", cand_or)

    if recomputed is None:
        return []
    method, rec_or = recomputed
    is_major, major_basis = (
        _risk_allele_is_major(headers, cells, risk_allele, list(tables), set(target_rows))
        if risk_allele is not None
        else (False, None)
    )
    for col_h, p_or in printed_ors:
        if p_or <= 0 or rec_or <= 0:
            continue
        inv_or = 1.0 / p_or
        if (p_or < 0.85 and rec_or > 1.18) or (p_or > 1.18 and rec_or < 0.85):
            log_ratio_inv = abs(math.log(rec_or / inv_or))
            if log_ratio_inv < 0.25:
                findings.append(
                    Finding(
                        gate="math_checks",
                        code=None,
                        severity="advisory",
                        rule="allele_or_inversion_suspect",
                        message=(
                            f"{tid} row {row_label!r} printed {col_h}={p_or:.3g} appears inverted relative to "
                            f"{method}-recomputed minor-allele OR={rec_or:.3g} (1/printed={inv_or:.3g}); verify effect allele."
                        ),
                        source_id=tid,
                        evidence={
                            "row_label": row_label,
                            "col_header": col_h,
                            "printed_or": round(p_or, 4),
                            "recomputed_or": round(rec_or, 4),
                            "method": method,
                        },
                    )
                )
        elif risk_allele is not None and is_major and p_or < 0.85 and rec_or < 0.85:
            if abs(math.log(rec_or / p_or)) < 0.25:
                findings.append(
                    Finding(
                        gate="math_checks",
                        code=None,
                        severity="advisory",
                        rule="risk_allele_major_protective_or",
                        message=(
                            f"{tid} row {row_label!r} names major allele {risk_allele!r} as Risk/Effect allele "
                            f"({major_basis}) alongside protective {col_h}={p_or:.3g} matching {method}-recomputed "
                            f"minor-allele OR={rec_or:.3g}; verify which allele the OR references."
                        ),
                        source_id=tid,
                        evidence={
                            "row_label": row_label,
                            "col_header": col_h,
                            "risk_allele": risk_allele,
                            "major_basis": major_basis,
                            "printed_or": round(p_or, 4),
                            "recomputed_or": round(rec_or, 4),
                            "method": method,
                        },
                    )
                )
    return findings


def check_math(item: Mapping[str, Any]) -> GateResult:
    """Run exact CI containment, positivity, subgroup-sum, Wald z/P, and advisory OR checks."""
    sp = item.get("source_packet") or {}
    passport = item["variant_passport"]
    tables = sp.get("tables") or []
    target_rows = {(h["table_id"], h["row_idx"]) for h in find_target_table_rows(sp, passport)}
    findings: list[Finding] = []
    parsed_est_ci_cells = 0
    target_row_est_ci_parsed = 0
    target_row_hard_defect = False

    def _sev_for_row(is_target: bool) -> str:
        # Claim-scoped verification: when target row(s) are identified, off-target sibling rows
        # emit advisory flags rather than falsely halting a clean claim about the target variant.
        if not target_rows:
            return "hard"
        return "hard" if is_target else "advisory"

    for t in tables:
        tid = str(t.get("table_id") or "T?")
        headers = [str(h).strip() for h in t.get("headers") or []]
        low = [h.lower() for h in headers]
        rows = [[str(c).strip() for c in row] for row in t.get("rows") or []]

        # Separate ratio (OR/HR/RR) columns strictly from Beta/difference columns
        ratio_cols = {
            i for i, h in enumerate(headers)
            if _RATIO_COL_RE.search(h) and not _BETA_COL_RE.search(h)
        }
        beta_cols = {i for i, h in enumerate(headers) if _BETA_COL_RE.search(h)}
        se_cols = {i for i, h in enumerate(headers) if _SE_COL_RE.search(h)}
        ci_only_cols = {
            i for i, h in enumerate(headers)
            if _CI_COL_RE.search(h) and i not in ratio_cols and i not in beta_cols
        }
        p_cols = [i for i, h in enumerate(headers) if _P_COL_RE.search(h)]
        total_idx = next((i for i, h in enumerate(low) if h in ("total", "n total", "total n")), None)

        for r_idx, row in enumerate(rows):
            row_label = row[0] if row else f"row-{r_idx}"
            is_target = (tid, r_idx) in target_rows
            row_sev = _sev_for_row(is_target)
            row_rule_suffix = "" if row_sev == "hard" else "_off_target"
            printed_ors_row: list[tuple[str, float]] = []

            # 1. Combined "est (lo–hi)" cells in ratio or beta columns
            for ci in sorted(ratio_cols | beta_cols):
                if ci >= len(row):
                    continue
                is_ratio = ci in ratio_cols
                cell = row[ci]
                m = _EST_CI_RE.match(cell)
                if m:
                    est_s, lo_s, hi_s = m.groups()
                    est, lo, hi = float(est_s), float(lo_s), float(hi_s)
                    tol = _est_ci_tol(est_s, lo_s, hi_s)
                    parsed_est_ci_cells += 1
                    if is_target:
                        target_row_est_ci_parsed += 1
                    if is_ratio:
                        printed_ors_row.append((headers[ci], est))
                        if est <= 0 or lo <= 0 or hi <= 0:
                            findings.append(Finding(
                                gate="math_checks", code=CODE, severity=row_sev, rule=f"nonpositive_ratio_or_ci{row_rule_suffix}",  # type: ignore[arg-type]
                                message=f"{tid} row {row_label!r} {headers[ci]}={cell!r} has non-positive ratio/CI.",
                                source_id=tid, evidence={"row_label": row_label, "col_header": headers[ci], "cell_value": cell, "est": est, "lo": lo, "hi": hi, "on_target_row": is_target},
                            ))
                            if is_target:
                                target_row_hard_defect = True
                            continue
                    if lo > hi + tol:
                        findings.append(Finding(
                            gate="math_checks", code=CODE, severity=row_sev, rule=f"swapped_ci_bounds{row_rule_suffix}",  # type: ignore[arg-type]
                            message=f"{tid} row {row_label!r} {headers[ci]}={cell!r} has CI_low > CI_high.",
                            source_id=tid, evidence={"row_label": row_label, "col_header": headers[ci], "cell_value": cell, "est": est, "lo": lo, "hi": hi, "on_target_row": is_target},
                        ))
                        if is_target:
                            target_row_hard_defect = True
                    elif est < lo - tol or est > hi + tol:
                        findings.append(Finding(
                            gate="math_checks", code=CODE, severity=row_sev, rule=f"estimate_outside_ci{row_rule_suffix}",  # type: ignore[arg-type]
                            message=f"{tid} row {row_label!r} {headers[ci]}: estimate {est} outside [{lo}, {hi}] (tol={tol:.4g}).",
                            source_id=tid, evidence={"row_label": row_label, "col_header": headers[ci], "cell_value": cell, "est": est, "lo": lo, "hi": hi, "tol": tol, "on_target_row": is_target},
                        ))
                        if is_target:
                            target_row_hard_defect = True
                    continue

                # Standalone numeric estimate in a ratio/beta column (e.g. separate OR and CI columns)
                bare = _parse_number(cell)
                if bare is not None:
                    if is_ratio:
                        printed_ors_row.append((headers[ci], bare))
                        if bare <= 0:
                            findings.append(Finding(
                                gate="math_checks", code=CODE, severity=row_sev, rule=f"nonpositive_estimate{row_rule_suffix}",  # type: ignore[arg-type]
                                message=f"{tid} row {row_label!r} {headers[ci]}={bare} <= 0.",
                                source_id=tid, evidence={"row_label": row_label, "col_header": headers[ci], "cell_value": cell, "est": bare, "on_target_row": is_target},
                            ))
                            if is_target:
                                target_row_hard_defect = True
                            continue
                    # Pair with adjacent standalone CI column if present
                    for ci_col in sorted(ci_only_cols):
                        if ci_col == ci + 1 and ci_col < len(row):
                            mc = _CI_ONLY_RE.match(row[ci_col])
                            if mc:
                                lo_s, hi_s = mc.groups()
                                lo, hi = float(lo_s), float(hi_s)
                                tol = _est_ci_tol(cell, lo_s, hi_s)
                                parsed_est_ci_cells += 1
                                if is_target:
                                    target_row_est_ci_parsed += 1
                                if is_ratio and (lo <= 0 or hi <= 0):
                                    findings.append(Finding(
                                        gate="math_checks", code=CODE, severity=row_sev, rule=f"nonpositive_ci_bound{row_rule_suffix}",  # type: ignore[arg-type]
                                        message=f"{tid} row {row_label!r} {headers[ci_col]}={row[ci_col]!r} <= 0.",
                                        source_id=tid, evidence={"row_label": row_label, "col_header": headers[ci_col], "cell_value": row[ci_col], "on_target_row": is_target},
                                    ))
                                    if is_target:
                                        target_row_hard_defect = True
                                elif lo > hi + tol:
                                    findings.append(Finding(
                                        gate="math_checks", code=CODE, severity=row_sev, rule=f"swapped_ci_bounds{row_rule_suffix}",  # type: ignore[arg-type]
                                        message=f"{tid} row {row_label!r} {headers[ci_col]}={row[ci_col]!r} has CI_low > CI_high.",
                                        source_id=tid, evidence={"row_label": row_label, "col_header": headers[ci_col], "cell_value": row[ci_col], "on_target_row": is_target},
                                    ))
                                    if is_target:
                                        target_row_hard_defect = True
                                elif bare < lo - tol or bare > hi + tol:
                                    findings.append(Finding(
                                        gate="math_checks", code=CODE, severity=row_sev, rule=f"estimate_outside_ci{row_rule_suffix}",  # type: ignore[arg-type]
                                        message=f"{tid} row {row_label!r} {headers[ci]}={bare} outside {headers[ci_col]}=[{lo}, {hi}] (tol={tol:.4g}).",
                                        source_id=tid, evidence={"row_label": row_label, "col_header": headers[ci], "cell_value": cell, "est": bare, "lo": lo, "hi": hi, "tol": tol, "on_target_row": is_target},
                                    ))
                                    if is_target:
                                        target_row_hard_defect = True

            # 2. SE <= 0 check
            for si in sorted(se_cols):
                if si < len(row):
                    se = _parse_number(row[si])
                    if se is not None and se <= 0:
                        findings.append(Finding(
                            gate="math_checks", code=CODE, severity=row_sev, rule=f"nonpositive_se{row_rule_suffix}",  # type: ignore[arg-type]
                            message=f"{tid} row {row_label!r} {headers[si]}={se} <= 0.",
                            source_id=tid, evidence={"row_label": row_label, "col_header": headers[si], "cell_value": row[si], "on_target_row": is_target},
                        ))
                        if is_target:
                            target_row_hard_defect = True

            # 3. Subgroup sum check (strictly exhaustive 'Total' column rows)
            if total_idx is not None and total_idx < len(row):
                total = _parse_number(row[total_idx])
                if total is not None:
                    comps, comp_texts = [], []
                    for i, cell in enumerate(row):
                        if i in (0, total_idx):
                            continue
                        v = _parse_number(cell)
                        if v is not None:
                            comps.append(v)
                            comp_texts.append(cell)
                    if len(comps) >= 2:
                        s = sum(comps)
                        tol = _rounding_tolerance(comp_texts + [row[total_idx]])
                        if abs(s - total) > tol:
                            findings.append(Finding(
                                gate="math_checks", code=CODE, severity=row_sev, rule=f"subgroup_sum_mismatch{row_rule_suffix}",  # type: ignore[arg-type]
                                message=f"{tid} row {row_label!r}: sum={s:g} vs printed total={total:g} (tol={tol:g}).",
                                source_id=tid, evidence={"row_label": row_label, "recomputed_total": s, "printed_total": total, "tol": tol, "on_target_row": is_target},
                            ))
                            if is_target:
                                target_row_hard_defect = True

            # 4. Wald z = beta/SE vs printed P (conservative threshold)
            if beta_cols and se_cols and p_cols:
                bi, si, pi = min(beta_cols), min(se_cols), p_cols[0]
                if max(bi, si, pi) < len(row):
                    beta, se, p = _parse_number(row[bi]), _parse_number(row[si]), _parse_number(row[pi])
                    if beta is not None and se is not None and p is not None and se > 0 and 0 < p <= 1:
                        z = beta / se
                        p_calc = math.erfc(abs(z) / math.sqrt(2.0))
                        hi_p, lo_p = max(p_calc, p), min(p_calc, p)
                        if hi_p - lo_p > 0.05 and hi_p / max(lo_p, 1e-300) > 100:
                            findings.append(Finding(
                                gate="math_checks", code=CODE, severity=row_sev, rule=f"wald_p_mismatch{row_rule_suffix}",  # type: ignore[arg-type]
                                message=f"{tid} row {row_label!r}: z={z:.3g} computed_p={p_calc:.3g} vs printed_p={p:.3g}.",
                                source_id=tid, evidence={"row_label": row_label, "z": round(z, 4), "computed_p": p_calc, "printed_p": p, "on_target_row": is_target},
                            ))
                            if is_target:
                                target_row_hard_defect = True

            # 5. Advisory genotype-count / MAF-to-OR inversion & major-risk-allele checks (never hard HALT)
            if is_target and printed_ors_row:
                findings.extend(
                    _check_advisory_or_inversion(
                        tid, row_label, headers, row, printed_ors_row,
                        tables=tables, target_rows=target_rows,
                    )
                )

    has_hard = any(f.severity == "hard" for f in findings)
    target_row_verified_clean = (not has_hard) and (not target_row_hard_defect) and (target_row_est_ci_parsed > 0)
    status = "defect" if has_hard else ("clean" if parsed_est_ci_cells > 0 else "unknown")
    meta = {
        "parsed_est_ci_cells": parsed_est_ci_cells,
        "target_row_est_ci_parsed": target_row_est_ci_parsed,
        "target_row_verified_clean": target_row_verified_clean,
    }
    return GateResult(name="math_checks", status=status, findings=tuple(findings), metadata=meta)
