"""Deterministic triage screeners for naturally occurring defects in CC0 / CC BY PMC XML.

TRIAGE FLAGS ONLY — never auto-labels. Every flag carries an extracted evidence span
(sentence or table row) for human review before it can enter a benchmark split.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from .. import contracts as C

NUM_RE = re.compile(r"^[<>]?\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")
CSV_FIELDS = ["pmcid", "rule", "subject", "evidence_span", "detail"]

_GENOTYPE_HEADER_RE = re.compile(r"^([A-Za-z])([A-Za-z])$")
_ANCHOR_PATTERNS = [
    re.compile(r"NC_\d{6}\.\d+:\S+"),                       # HGVS/SPDI accession
    re.compile(r"\bspdi\b", re.I),
    re.compile(r"flanking\s+(?:sequence|base|nucleotide|region)", re.I),
    re.compile(r"[53]\s*[-']\s*flank", re.I),
    # explicit build + strand + ref/alt convention: all three must appear in one sentence
    re.compile(r"GRCh3[78][^.]*\b(?:ref|reference)\b[^.]*\b(?:alt|alternate)\b[^.]*\b(?:forward|reverse|plus)\b", re.I),
    re.compile(r"GRCh3[78][^.]*\b(?:forward|reverse|plus)\b[^.]*\b(?:ref|reference)\b[^.]*\b(?:alt|alternate)\b", re.I),
    re.compile(r"GRCh3[78][^.]*\b(?:alt|alternate)\b[^.]*\b(?:ref|reference)\b[^.]*\b(?:forward|reverse|plus)\b", re.I),
    re.compile(r"[NX][MR]_\d+\.\d+:c\.|NP_\d+\.\d+:p\."),   # explicit HGVS transcript accession
]
# A bare "forward strand" prose mention never rescues a palindrome.
_EAF_VALUE_RE = re.compile(r"(?:EAF|MAF|allele\s+frequenc\w*|risk\s+allele\s+frequenc\w*)[^.]{0,80}?(0?\.\d+|1\.0+)")
_GENO_CELL_RE = re.compile(r"^(\d[\d,]*)\s*\(\s*(\d+(?:\.\d+)?)\s*%?\s*\)$")
_OR_CI_RE = re.compile(
    r"^([-+]?\d+(?:\.\d+)?)\s*\(\s*(?:95\s*%?\s*CI[:\s]*)?([-+]?\d+(?:\.\d+)?)\s*(?:[–—-]|to)\s*([-+]?\d+(?:\.\d+)?)\s*\)$"
)
_OR_COL_RE = re.compile(r"\b(?:or|odds|hr|rr|risk|effect|estimate|ci|95%)\b")


def _is_genotype_header(h: str) -> bool:
    s = h.strip()
    return bool(re.fullmatch(r"[ACGTacgt]{2}", s) or re.fullmatch(r"[ACGTacgt]/[ACGTacgt]", s))


def _parse_number(text: str) -> float | None:
    s = str(text).strip().replace(",", "")
    if not s:
        return None
    m = NUM_RE.match(s)
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    return val


def _decimals(text: str) -> int:
    m = re.search(r"\.(\d+)", str(text))
    return len(m.group(1)) if m else 0


def _rounding_tolerance(values: Iterable[str]) -> float:
    """2x rounding tolerance from the least precise printed value."""
    decs = [ _decimals(v) for v in values if _parse_number(v) is not None ]
    if not decs:
        return 1.0
    unit = 10.0 ** (-min(decs))
    return 2.0 * 0.5 * unit  # == 1 unit of the least precise printed value


def _rows(table: Mapping[str, Any]) -> tuple[list[str], list[list[str]]]:
    headers = [str(h).strip() for h in table.get("headers", [])]
    rows = [[str(c).strip() for c in row] for row in table.get("rows", [])]
    return headers, rows


def screen_duplicate_headers(article: Mapping[str, Any]) -> list[dict[str, Any]]:
    flags = []
    for t in article.get("tables", []):
        headers, _ = _rows(t)
        norm = [re.sub(r"\s+", " ", h) for h in headers if h]
        seen, dups = set(), []
        for h in norm:
            if h in seen and h not in dups:
                dups.append(h)
            seen.add(h)
        if dups:
            flags.append({
                "rule": "duplicate_headers",
                "subject": t.get("table_id", "T?"),
                "evidence_span": f"{t.get('table_id', 'T?')} headers: " + " | ".join(headers),
                "detail": f"case-sensitive duplicate headers: {dups}",
            })
    return flags


def screen_genotype_header_alphabet(article: Mapping[str, Any]) -> list[dict[str, Any]]:
    flags = []
    for t in article.get("tables", []):
        headers, _ = _rows(t)
        bases = set()
        for h in headers:
            m = _GENOTYPE_HEADER_RE.match(h)
            if m and m.group(1).casefold() == m.group(2).casefold():
                bases.add(m.group(1).upper())
        if len(bases) > 1:
            flags.append({
                "rule": "genotype_header_alphabet",
                "subject": t.get("table_id", "T?"),
                "evidence_span": f"{t.get('table_id', 'T?')} headers: " + " | ".join(headers),
                "detail": f"mixed genotype bases: {sorted(bases)}",
            })
    return flags


def _numeric_tables(article: Mapping[str, Any]):
    for t in article.get("tables", []):
        headers, rows = _rows(t)
        yield t, headers, rows


def screen_nonpositive_estimates(article: Mapping[str, Any]) -> list[dict[str, Any]]:
    flags = []
    for t, headers, rows in _numeric_tables(article):
        low = [h.lower() for h in headers]
        for col, h in enumerate(low):
            kind = None
            if h in ("or", "odds ratio", "odds_ratio") or h.startswith("or "):
                kind = "OR"
            elif h in ("se", "std error", "standard error", "stderr"):
                kind = "SE"
            if kind is None:
                continue
            for row in rows:
                if col >= len(row):
                    continue
                val = _parse_number(row[col])
                if val is not None and val <= 0:
                    flags.append({
                        "rule": f"nonpositive_{kind.lower()}",
                        "subject": t.get("table_id", "T?"),
                        "evidence_span": " | ".join(row),
                        "detail": f"{kind}={val}",
                    })
    return flags


def screen_table_arithmetic(article: Mapping[str, Any]) -> list[dict[str, Any]]:
    flags = []
    for t, headers, rows in _numeric_tables(article):
        low = [h.lower() for h in headers]
        total_idx = next((i for i, h in enumerate(low) if h in ("total", "n total", "total n")), None)
        if total_idx is None:
            continue
        for row in rows:
            if total_idx >= len(row) or not row:
                continue
            total = _parse_number(row[total_idx])
            if total is None:
                continue
            comps = []
            comp_texts = []
            for i, cell in enumerate(row):
                if i in (0, total_idx):
                    continue
                v = _parse_number(cell)
                if v is not None:
                    comps.append(v)
                    comp_texts.append(cell)
            if len(comps) < 2:
                continue
            s = sum(comps)
            tol = _rounding_tolerance(comp_texts + [row[total_idx]])
            if abs(s - total) > tol:
                flags.append({
                    "rule": "subgroup_sum_mismatch",
                    "subject": t.get("table_id", "T?"),
                    "evidence_span": " | ".join(row),
                    "detail": f"sum={s:g} printed_total={total:g} tolerance={tol:g}",
                })
                continue
            # any component count > total
            if any(v > total for v in comps):
                flags.append({
                    "rule": "count_exceeds_total",
                    "subject": t.get("table_id", "T?"),
                    "evidence_span": " | ".join(row),
                    "detail": f"max component={max(comps):g} > total={total:g}",
                })
    return flags


def screen_wald_and_ivw(article: Mapping[str, Any]) -> list[dict[str, Any]]:
    flags = []
    for t, headers, rows in _numeric_tables(article):
        low = [h.lower() for h in headers]
        beta_i = next((i for i, h in enumerate(low) if h in ("beta", "β", "effect")), None)
        se_i = next((i for i, h in enumerate(low) if h in ("se", "std error", "standard error", "stderr")), None)
        p_i = next((i for i, h in enumerate(low) if h in ("p", "p-value", "pvalue", "p_value")), None)
        est_i = beta_i if beta_i is not None else next(
            (i for i, h in enumerate(low) if h in ("or", "odds ratio", "hr", "rr", "estimate")), None
        )
        # Wald beta/se vs printed P (non-transformed scale only)
        if beta_i is not None and se_i is not None and p_i is not None:
            for row in rows:
                if max(beta_i, se_i, p_i) >= len(row):
                    continue
                beta, se, p = _parse_number(row[beta_i]), _parse_number(row[se_i]), _parse_number(row[p_i])
                if beta is None or se is None or p is None or se <= 0 or not (0 < p <= 1):
                    continue
                z = beta / se
                p_calc = math.erfc(abs(z) / math.sqrt(2.0))
                hi, lo = max(p_calc, p), min(p_calc, p)
                if hi - lo > 0.05 and hi / max(lo, 1e-300) > 100:
                    flags.append({
                        "rule": "wald_p_mismatch",
                        "subject": t.get("table_id", "T?"),
                        "evidence_span": " | ".join(row),
                        "detail": f"z={z:.3g} computed_p={p_calc:.3g} printed_p={p:.3g}",
                    })
        # pooled estimate outside component range
        if est_i is not None and len(rows) >= 3:
            pooled = []
            comps = []
            for row in rows:
                if est_i >= len(row):
                    continue
                v = _parse_number(row[est_i])
                if v is None or not row:
                    continue
                label = row[0].lower()
                if any(k in label for k in ("pooled", "overall", "meta", "summary")):
                    pooled.append(v)
                else:
                    comps.append(v)
            if pooled and len(comps) >= 2:
                for v in pooled:
                    if v < min(comps) - 1e-9 or v > max(comps) + 1e-9:
                        flags.append({
                            "rule": "pooled_outside_component_range",
                            "subject": t.get("table_id", "T?"),
                            "evidence_span": f"pooled={v:g}; components={comps}",
                            "detail": f"pooled {v:g} outside [{min(comps):g}, {max(comps):g}]",
                        })
    return flags


def screen_genotype_percent(article: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Genotype ``k (%)`` cells: printed share vs. k / sum(k) in the row."""
    flags = []
    for t, headers, rows in _numeric_tables(article):
        geno_idx = [i for i, h in enumerate(headers) if _is_genotype_header(h)]
        if len(geno_idx) < 2:
            continue
        for row in rows:
            parsed = []
            for i in geno_idx:
                if i >= len(row):
                    continue
                m = _GENO_CELL_RE.match(row[i].strip())
                if not m:
                    continue
                k = int(m.group(1).replace(",", ""))
                pct_text = m.group(2)
                pct = float(pct_text)
                dec = len(pct_text.split(".")[1]) if "." in pct_text else 0
                parsed.append((i, k, pct, dec, row[i].strip()))
            if len(parsed) < 2:
                continue
            total = sum(p[1] for p in parsed)
            if total <= 0:
                continue
            for i, k, pct, dec, raw in parsed:
                expected = 100.0 * k / total
                if abs(pct - expected) > 10.0 ** (-dec):  # 2 x 0.5 rounding tolerance
                    flags.append({
                        "rule": "genotype_percent_mismatch",
                        "subject": t.get("table_id", "T?"),
                        "evidence_span": " | ".join(row),
                        "detail": f"{headers[i]} {raw}: k/sum(k)={expected:.2f}% printed={pct}%",
                    })
    return flags


def screen_or_ci_fields(article: Mapping[str, Any]) -> list[dict[str, Any]]:
    """OR/HR ``estimate (95% CI)`` cells: positive, inside bounds, log-symmetric."""
    flags = []
    for t, headers, rows in _numeric_tables(article):
        cols = [i for i, h in enumerate(headers) if _OR_COL_RE.search(h.lower())]
        for row in rows:
            for i in cols:
                if i >= len(row):
                    continue
                m = _OR_CI_RE.match(row[i].strip())
                if not m:
                    continue
                est, lo, hi = (float(x) for x in m.groups())
                rule = detail = None
                if est <= 0:
                    rule, detail = "nonpositive_estimate", f"{headers[i]}={row[i]}"
                elif lo <= 0 or hi <= 0:
                    rule, detail = "nonpositive_ci_bound", f"{headers[i]}={row[i]}"
                elif not (lo <= est <= hi):
                    rule, detail = "estimate_outside_ci", f"{headers[i]}={row[i]}"
                else:
                    half = (math.log(hi) - math.log(lo)) / 2.0
                    center = (math.log(hi) + math.log(lo)) / 2.0
                    if half > 0 and abs(math.log(est) - center) > 0.5 * half:
                        rule, detail = "ci_log_asymmetry", f"{headers[i]}={row[i]} center={math.exp(center):.3g}"
                if rule:
                    flags.append({
                        "rule": rule,
                        "subject": t.get("table_id", "T?"),
                        "evidence_span": " | ".join(row),
                        "detail": detail,
                    })
    return flags


def screen_duplicate_controls(article: Mapping[str, Any]) -> list[dict[str, Any]]:
    flags = []
    for t, headers, rows in _numeric_tables(article):
        seen: dict[tuple[str, ...], list[str]] = {}
        for row in rows:
            if not row:
                continue
            label = row[0].lower()
            if "control" not in label and "ctrl" not in label:
                continue
            key = tuple(c for c in row[1:] if _parse_number(c) is not None)
            if not key:
                continue
            if key in seen:
                flags.append({
                    "rule": "duplicate_control_rows",
                    "subject": t.get("table_id", "T?"),
                    "evidence_span": " | ".join(row),
                    "detail": f"duplicate control counts {key} (first row: {' | '.join(seen[key])})",
                })
            else:
                seen[key] = row
    return flags


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _sentence_with(text: str, token: str) -> str | None:
    tok = token.lower()
    for sent in _sentences(text):
        if tok in sent.lower():
            return sent
    return None


def screen_passport_rules(
    article: Mapping[str, Any],
    passports: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    flags = []
    units: list[str] = []
    for p in article.get("passages", []):
        units.extend(_sentences(str(p.get("text", ""))))
    for t in article.get("tables", []):
        if t.get("caption"):
            units.append(str(t["caption"]))
        units.extend(" | ".join(str(c) for c in row) for row in t.get("rows", []))
    text = " ".join(units)
    low = text.lower()

    def _unit_with(token: str) -> str:
        tok = token.lower()
        return next((u for u in units if tok in u.lower()), "")

    for rsid, passport in passports.items():
        if rsid.lower() not in low:
            continue
        sentence = _unit_with(rsid)
        if passport.get("palindromic"):
            anchored = any(pat.search(text) for pat in _ANCHOR_PATTERNS)
            if not anchored:
                flags.append({
                    "rule": "palindrome_unanchored",
                    "subject": rsid,
                    "evidence_span": sentence,
                    "detail": f"palindromic {passport.get('forward_alleles')} without hgvs_spdi/flanking_seq/build_strand_ref_alt anchor",
                })
        else:
            gnomad = (passport.get("ancestry_eaf") or {}).get("values") or {}
            values = [float(v) for v in gnomad.values() if isinstance(v, (int, float))]
            if not values:
                continue
            for m in _EAF_VALUE_RE.finditer(text):
                try:
                    eaf = float(m.group(1))
                except ValueError:
                    continue
                if not (0 < eaf < 1):
                    continue
                inverted = any(abs(eaf - (1.0 - g)) < C.EAF_INVERSION_BAND for g in values)
                direct = any(abs(eaf - g) < C.EAF_INVERSION_BAND for g in values)
                if inverted and not direct:
                    flags.append({
                        "rule": "eaf_inversion_suspect",
                        "subject": rsid,
                        "evidence_span": sentence or m.group(0),
                        "detail": f"EAF_study={eaf} near 1-gnomAD; gnomAD={sorted(values)}",
                    })
                    break
    return flags


def screen_article(
    article: Mapping[str, Any],
    passports: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    flags += screen_duplicate_headers(article)
    flags += screen_genotype_header_alphabet(article)
    flags += screen_nonpositive_estimates(article)
    flags += screen_table_arithmetic(article)
    flags += screen_genotype_percent(article)
    flags += screen_or_ci_fields(article)
    flags += screen_wald_and_ivw(article)
    flags += screen_duplicate_controls(article)
    if passports:
        flags += screen_passport_rules(article, passports)
    pmcid = article.get("pmcid", "")
    for f in flags:
        f["pmcid"] = pmcid
    return flags


def write_triage_summary(flags: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for f in flags:
            writer.writerow({k: f.get(k, "") for k in CSV_FIELDS})
