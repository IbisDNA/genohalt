"""OR-mismatch quarantine filter using genohalt.verify.math_checks.check_math() (v0.4).

Runs deterministic math_checks over every candidate clean SUPPORTS/REFUTES table row
(keeping all sibling tables intact so genotype-breakdown sub-row lookups like PMC8535421
T4 fire properly, while scoping the target table to the exact candidate row) and
quarantines any row firing:
  - allele_or_inversion_suspect
  - risk_allele_major_protective_or

Quarantined rows are written to data/manifests/v0.4-or-mismatch-quarantine.csv so they
never pollute clean SUPPORTS/REFUTES (or hard present-variant NEI) pools.
"""

from __future__ import annotations

import copy
import csv
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..verify.math_checks import check_math

QUARANTINE_RULES = frozenset({
    "allele_or_inversion_suspect",
    "risk_allele_major_protective_or",
    "eaf_gnomad_inversion_suspect",
})

_EAF_HDR_RE = re.compile(
    r"\b(?:eaf|raf|effect\s+allele\s+freq\w*|risk\s+allele\s+freq\w*|"
    r"coded\s+allele\s+freq\w*|freq\w*\s+of\s+(?:effect|risk|tested)\s+allele)\b",
    re.I,
)
_MAF_EXCLUDE_RE = re.compile(r"\b(?:maf|minor\s+allele\s+freq\w*|control\s+maf|case\s+maf)\b", re.I)
_PRIOR_HDR_RE = re.compile(
    r"\b(?:published|previous(?:ly)?\s+(?:reported|stud(?:y|ies)|gwas|data|results?)|"
    r"prior\s+(?:stud(?:y|ies)|gwas|results?|reports?)|literature|"
    r"reported\s+associations?\s+in|in\s+previous\s+studies)\b",
    re.I,
)
_NUM_RE = re.compile(r"^[-+]?\d+(?:\.\d+)?(?:\s*%)?$")

EAF_AUDIT_FIELDS = [
    "pmcid",
    "table_id",
    "row_idx",
    "rsid",
    "parsed_ea_forward",
    "ref_alt",
    "eaf_col_header",
    "printed_eaf",
    "exp_af_min",
    "exp_af_max",
    "opp_af_min",
    "opp_af_max",
    "min_diff_exp",
    "min_diff_opp",
    "or_col_header",
    "printed_or",
    "row_snippet",
]


_SCI_RE = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*[×xX*]\s*10\s*\^?\s*([−\-+]?\d+)\s*$")


def _parse_eaf_cell(cell: str, header: str) -> float | None:
    s = str(cell or "").strip().replace(",", ".").replace("\u2212", "-")
    if not s:
        return None
    has_pct = "%" in s or "%" in header
    ms = _SCI_RE.match(s)
    if ms:
        try:
            exp = int(ms.group(2).replace("\u2212", "-"))
            if abs(exp) > 30:
                return None
            val = float(ms.group(1)) * (10.0 ** exp)
        except (ValueError, OverflowError):
            return None
    else:
        m = _NUM_RE.match(s)
        if not m:
            return None
        try:
            val = float(s.rstrip("%").strip())
        except ValueError:
            return None
    if has_pct and 1.0 < val <= 100.0:
        val = val / 100.0
    if not (0.0 <= val <= 1.0):
        return None
    return val


def check_eaf_gnomad_mismatch(
    candidate: Mapping[str, Any],
    article: Mapping[str, Any],
    passport: Mapping[str, Any],
    effect_allele_forward: str | None,
) -> list[dict[str, Any]]:
    """Flag printed EAF/RAF columns that contradict effect_allele_forward across ALL gnomAD ancestries
    and closely match the opposite allele (1 - exp_af).

    Returns list of audit-CSV dicts (rule 'eaf_gnomad_inversion_suspect'). Never flips labels.
    """
    if not effect_allele_forward:
        return []
    ea_f = str(effect_allele_forward).strip().upper()
    p38 = (passport.get("placements") or {}).get("GRCh38") or {}
    ref = str(p38.get("ref") or "").upper()
    alts = p38.get("alts") or []
    alt = str(alts[0]).upper() if alts else ""
    if not ref or not alt:
        return []
    anc_vals = (passport.get("ancestry_eaf") or {}).get("values") or {}
    raw_afs = [float(v) for v in anc_vals.values() if isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0]
    if not raw_afs:
        return []

    if ea_f == alt:
        exp_afs = raw_afs
    elif ea_f == ref:
        exp_afs = [1.0 - v for v in raw_afs]
    else:
        return []
    opp_afs = [1.0 - v for v in exp_afs]
    if all(abs(v - 0.5) < 0.08 for v in exp_afs):
        return []

    tid = str(candidate["table_id"])
    r_idx = int(candidate["row_idx"])
    tbl = next((t for t in article.get("tables") or () if str(t.get("table_id")) == tid), None)
    if tbl is None:
        return []
    headers = [str(h) for h in tbl.get("headers") or ()]
    rows = tbl.get("rows") or ()
    if r_idx < 0 or r_idx >= len(rows):
        return []
    row = [str(c) for c in rows[r_idx]]
    if len(row) != len(headers):
        return []

    pmcid = str(candidate.get("pmcid") or article.get("pmcid") or "")
    rsid = str(candidate.get("rsid") or passport.get("rsid") or "")
    or_col = str(candidate.get("col") or "")
    printed_or = candidate.get("est", "")
    row_snippet = " | ".join(row)[:240]

    hits: list[dict[str, Any]] = []
    for ci, h in enumerate(headers):
        hn = re.sub(r"\s+", " ", h).strip()
        if not _EAF_HDR_RE.search(hn):
            continue
        if _MAF_EXCLUDE_RE.search(hn) or _PRIOR_HDR_RE.search(hn):
            continue
        f = _parse_eaf_cell(row[ci], hn)
        if f is None or abs(f - 0.5) < 0.08:
            continue
        min_diff_exp = min(abs(f - v) for v in exp_afs)
        min_diff_opp = min(abs(f - v) for v in opp_afs)
        if min_diff_opp <= 0.08 and min_diff_exp >= 0.15:
            hits.append({
                "pmcid": pmcid,
                "table_id": tid,
                "row_idx": r_idx,
                "rsid": rsid,
                "parsed_ea_forward": ea_f,
                "ref_alt": f"{ref}/{alt}",
                "eaf_col_header": hn,
                "printed_eaf": round(f, 4),
                "exp_af_min": round(min(exp_afs), 4),
                "exp_af_max": round(max(exp_afs), 4),
                "opp_af_min": round(min(opp_afs), 4),
                "opp_af_max": round(max(opp_afs), 4),
                "min_diff_exp": round(min_diff_exp, 4),
                "min_diff_opp": round(min_diff_opp, 4),
                "or_col_header": or_col,
                "printed_or": printed_or,
                "row_snippet": row_snippet,
            })
    return hits


def write_eaf_audit_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=EAF_AUDIT_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in EAF_AUDIT_FIELDS})

CSV_FIELDS = [
    "pmcid",
    "table_id",
    "row_idx",
    "rsid",
    "row_label",
    "rule",
    "col_header",
    "printed_or",
    "recomputed_or",
    "method",
    "risk_allele",
    "major_basis",
    "message",
]


def _scoped_tables_for_candidate(
    article: Mapping[str, Any],
    table_id: str,
    row_idx: int,
) -> list[dict[str, Any]] | None:
    """Keep the exact target row in `table_id` plus all other tables for sub-row lookups."""
    raw_tables = article.get("tables") or []
    out: list[dict[str, Any]] = []
    found_target = False
    for t in raw_tables:
        if str(t.get("table_id")) == str(table_id):
            rows = t.get("rows") or []
            if row_idx < 0 or row_idx >= len(rows):
                return None
            t_copy = copy.deepcopy(dict(t))
            t_copy["rows"] = [list(rows[row_idx])]
            out.append(t_copy)
            found_target = True
        else:
            out.append(copy.deepcopy(dict(t)))
    return out if found_target else None


def check_candidate_or_mismatch(
    candidate: Mapping[str, Any],
    article: Mapping[str, Any],
    passport: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], bool]:
    """Run check_math() on one candidate clean row.

    Returns (quarantine_records, has_hard_math_defect).
    """
    tid = str(candidate["table_id"])
    r_idx = int(candidate["row_idx"])
    scoped_tables = _scoped_tables_for_candidate(article, tid, r_idx)
    if scoped_tables is None:
        return [], False

    item = {
        "variant_passport": dict(passport),
        "source_packet": {
            "expected_identifier": f"pmcid:{candidate.get('pmcid') or article.get('pmcid') or ''}",
            "document_header": {
                "title": str(article.get("title") or ""),
                "license": str(article.get("license_class") or "CC BY"),
                "pmcid": str(candidate.get("pmcid") or article.get("pmcid") or ""),
            },
            "passages": [],
            "tables": scoped_tables,
        },
    }
    res = check_math(item)
    q_recs: list[dict[str, Any]] = []
    for f in res.findings:
        if f.rule in QUARANTINE_RULES:
            ev = f.evidence or {}
            q_recs.append({
                "pmcid": str(candidate.get("pmcid") or article.get("pmcid") or ""),
                "table_id": tid,
                "row_idx": r_idx,
                "rsid": str(candidate.get("rsid") or passport.get("rsid") or ""),
                "row_label": str(ev.get("row_label") or candidate.get("row_label") or ""),
                "rule": f.rule,
                "col_header": str(ev.get("col_header") or candidate.get("col") or ""),
                "printed_or": ev.get("printed_or", ""),
                "recomputed_or": ev.get("recomputed_or", ""),
                "method": str(ev.get("method") or ""),
                "risk_allele": str(ev.get("risk_allele") or ""),
                "major_basis": str(ev.get("major_basis") or ""),
                "message": f.message,
            })
    has_hard = any(f.severity == "hard" for f in res.findings)
    return q_recs, has_hard


def candidate_key(c: Mapping[str, Any]) -> tuple[str, str, int, str]:
    return (str(c["pmcid"]), str(c["table_id"]), int(c["row_idx"]), str(c["rsid"]))


def quarantine_clean_candidates(
    candidates: Sequence[Mapping[str, Any]],
    articles_by_pmcid: Mapping[str, Mapping[str, Any]],
    passports: Mapping[str, Mapping[str, Any]],
    *,
    only_clean_sr_eligible: bool = True,
    out_csv: Path | None = None,
) -> dict[str, Any]:
    """Filter candidate clean SUPPORTS/REFUTES rows via check_math() OR-mismatch quarantine.

    Returns summary dict containing:
      - clean_candidates: list of passing candidates (no OR mismatch and no hard math defect)
      - quarantined_keys: set of (pmcid, table_id, row_idx, rsid) flagged by QUARANTINE_RULES
      - quarantine_rows: detailed CSV rows written to out_csv
      - hard_math_defect_keys: set of keys firing hard DATA_INCONSISTENCY on the row
      - stats: counts
    """
    clean_cands: list[dict[str, Any]] = []
    q_rows: list[dict[str, Any]] = []
    q_keys: set[tuple[str, str, int, str]] = set()
    hard_keys: set[tuple[str, str, int, str]] = set()
    checked = 0
    rule_counts: Counter[str] = Counter()

    for c in candidates:
        if only_clean_sr_eligible and not (c.get("has_ea_hint") and c.get("ci_excludes_one")):
            continue
        pmcid = str(c.get("pmcid") or "")
        rsid = str(c.get("rsid") or "")
        art = articles_by_pmcid.get(pmcid)
        pp = passports.get(rsid)
        if art is None or pp is None:
            continue
        checked += 1
        recs, has_hard = check_candidate_or_mismatch(c, art, pp)
        key = candidate_key(c)
        if recs:
            q_keys.add(key)
            q_rows.extend(recs)
            for r in recs:
                rule_counts[r["rule"]] += 1
        if has_hard:
            hard_keys.add(key)
        if not recs and not has_hard:
            clean_cands.append(dict(c))

    if out_csv is not None:
        write_quarantine_csv(q_rows, out_csv)

    return {
        "checked": checked,
        "clean_count": len(clean_cands),
        "quarantined_unique_rows": len(q_keys),
        "quarantined_flags": len(q_rows),
        "hard_math_defect_rows": len(hard_keys),
        "rule_counts": dict(rule_counts),
        "clean_candidates": clean_cands,
        "quarantined_keys": q_keys,
        "hard_math_defect_keys": hard_keys,
        "quarantine_rows": q_rows,
    }


def write_quarantine_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})
