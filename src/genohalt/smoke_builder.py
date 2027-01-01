"""Build the 60-item GenoHalt v0.3.1 smoke split from harvested CC0 / CC BY articles.

Deterministic: reads cached JATS XML, manifests, passports and writes
``data/smoke/smoke_v0.3.1.jsonl`` (12 SUPPORTS / 12 REFUTES / 12 NEI / 24 HALT_DEFECT,
exact 4 per defect code), keeping ``smoke_v0.3.jsonl`` intact. Enforces
``len(row) == len(headers)``, strict OR/HR/RR header matching, and parsed
effect-allele direction for SUPPORTS/REFUTES. Synthetic mutations use held-out
operator templates only.

Run:  PYTHONPATH=src python -m genohalt.smoke_builder [--out path]
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import contracts as C
from .harvest import natural_screen as NS, pmc_xml
from .mutations import operators as MUT, registry as REG

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "data" / "manifests"
OUT = ROOT / "data" / "smoke" / "smoke_v0.3.1.jsonl"

SEED = 20270411
RS_RE = re.compile(r"\brs\d+\b")
CI_RE = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*[–—-]\s*([-+]?\d+(?:\.\d+)?)\s*$")
OR_HEADER_RE = re.compile(r"\b(or(?:marg|int|adj)?|odds ratio|hr|rr)\b")
PRIOR_OR_PUBLISHED_HDR_RE = re.compile(
    r"\b(?:published|previous(?:ly)?\s+(?:reported|stud(?:y|ies)|gwas|data|results?)|"
    r"prior\s+(?:stud(?:y|ies)|gwas|results?|reports?)|literature|"
    r"reported\s+associations?\s+in|in\s+previous\s+studies)\b",
    re.I,
)
GENOTYPE_CONTRAST_OR_RE = re.compile(
    r"\bor\s+(?:het(?:erozyg\w*)?|hom(?:ozyg\w*)?)\b|\b(?:het|hom)\w*\s+or\b",
    re.I,
)
CLAIM_DIRECTIONS = ("increases", "decreases")
_COMP = str.maketrans("ACGT", "TGCA")


def parse_effect_allele(
    headers: list[str], row: list[str], passport: dict[str, Any]
) -> str | None:
    """Extract the tested effect allele in forward-strand space, or None if ambiguous."""
    fwd = set(passport["forward_alleles"])
    low = [re.sub(r"\s+", " ", h).strip().lower() for h in headers]
    ea: str | None = None
    oa: str | None = None

    for i, h in enumerate(low):
        if PRIOR_OR_PUBLISHED_HDR_RE.search(h):
            continue
        if re.search(r"\b(?:non|un)[-\s]?(?:risk|effect)\b", h):
            continue
        if re.search(r"\b(effect|risk)\s+allele\d*\b", h) or re.search(r"alleles\s*\|\s*risk\b", h):
            val = row[i].strip().upper()
            if re.fullmatch(r"[ACGT]", val):
                ea = val
                break
    for i, h in enumerate(low):
        if PRIOR_OR_PUBLISHED_HDR_RE.search(h):
            continue
        if re.search(r"\b(other|non[-\s]?risk|ref(?:erence)?)\s+allele\b", h) or re.search(r"alleles\s*\|\s*non[-\s]?risk\b", h):
            val = row[i].strip().upper()
            if re.fullmatch(r"[ACGT]", val):
                oa = val
                break
    if ea is None:
        for cell in row:
            m = re.search(r"\bper\s+([ACGT])\s+allele\b", cell, re.I)
            if m:
                ea = m.group(1).upper()
                break
    if ea is None:
        for i, h in enumerate(low):
            if PRIOR_OR_PUBLISHED_HDR_RE.search(h):
                continue
            if h == "m/m":
                m = re.fullmatch(r"([ACGT])\s*/\s*([ACGT])", row[i].strip().upper())
                if m:
                    oa, ea = m.group(1), m.group(2)
                    break
    if ea is None:
        for i, h in enumerate(low):
            if PRIOR_OR_PUBLISHED_HDR_RE.search(h):
                continue
            if re.match(r"^allele\b", h):
                m = re.fullmatch(r"([ACGT])\s*>\s*([ACGT])", row[i].strip().upper())
                if m:
                    oa, ea = m.group(1), m.group(2)
                    break
    if ea is None:
        return None
    if ea in fwd and (oa is None or oa in fwd):
        return ea
    if not passport.get("palindromic"):
        cea = ea.translate(_COMP)
        coa = oa.translate(_COMP) if oa else None
        if cea in fwd and (coa is None or coa in fwd):
            return cea
    return None


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def load_metadata() -> dict[str, dict[str, str]]:
    meta: dict[str, dict[str, str]] = {}
    for name in ("table-heavy-ledger.csv", "pmc-license-ledger.csv", "provenance-candidates.csv"):
        for row in _read_csv(MANIFESTS / name):
            meta.setdefault(row["pmcid"], row)
    return meta


def load_articles() -> dict[str, dict[str, Any]]:
    meta = load_metadata()
    articles: dict[str, dict[str, Any]] = {}
    for pmcid in meta:
        path = RAW / "pmc_xml" / f"{pmcid}.xml"
        if not path.exists():
            continue
        art = pmc_xml.parse_jats(path.read_bytes())
        art["pmcid"] = pmcid
        art["doi"] = meta[pmcid].get("doi") or art.get("doi", "")
        art["license_class"] = meta[pmcid].get("license_class", "CC BY")
        if not art.get("title"):
            art["title"] = meta[pmcid].get("title", "")
        articles[pmcid] = art
    return articles


def load_passports() -> dict[str, dict[str, Any]]:
    pool: dict[str, dict[str, Any]] = {}
    for name in ("passports.json", "smoke_passports.json"):
        path = RAW / "seeds" / name
        if path.exists():
            pool.update(json.loads(path.read_text()))
    return pool


def _header_dups(headers: list[str]) -> bool:
    norm = [re.sub(r"\s+", " ", str(h)).strip() for h in headers if str(h).strip()]
    return len(norm) != len(set(norm))


def compute_candidates(articles: dict[str, dict[str, Any]], table_passports: dict[str, Any]) -> list[dict[str, Any]]:
    cands: list[dict[str, Any]] = []
    for pmcid in sorted(articles):
        art = articles[pmcid]
        for t in art.get("tables", []):
            headers = [str(h) for h in t.get("headers", [])]
            if _header_dups(headers):
                continue
            low = [h.lower() for h in headers]
            for ri, row in enumerate(t.get("rows", [])):
                row = [str(c) for c in row]
                if len(row) != len(headers):
                    continue
                rsid_m = None
                for ci, cell in enumerate(row):
                    m = RS_RE.search(cell)
                    if m:
                        rsid_m = (m.group(0), ci)
                        break
                if not rsid_m:
                    continue
                rsid, rs_col = rsid_m
                if rsid not in table_passports:
                    continue
                est = lo = hi = None
                mode = None
                est_cell = ci_cell = None
                col = ""
                for ci, cell in enumerate(row):
                    if not OR_HEADER_RE.search(low[ci]):
                        continue
                    if PRIOR_OR_PUBLISHED_HDR_RE.search(low[ci]) or GENOTYPE_CONTRAST_OR_RE.search(low[ci]):
                        continue
                    mm = NS._OR_CI_RE.match(cell.strip())
                    if mm:
                        est, lo, hi = (float(x) for x in mm.groups())
                        mode, est_cell = "combined", ci
                        col = headers[ci]
                        break
                if est is None:
                    ei = next(
                        (
                            i for i, h in enumerate(low)
                            if OR_HEADER_RE.search(h)
                            and not PRIOR_OR_PUBLISHED_HDR_RE.search(h)
                            and not GENOTYPE_CONTRAST_OR_RE.search(h)
                        ),
                        None,
                    )
                    cidx = next(
                        (
                            i for i, h in enumerate(low)
                            if ("95% ci" in h or h.strip() == "ci")
                            and not PRIOR_OR_PUBLISHED_HDR_RE.search(h)
                            and not GENOTYPE_CONTRAST_OR_RE.search(h)
                        ),
                        None,
                    )
                    if ei is not None and cidx is not None and ei < len(row) and cidx < len(row):
                        try:
                            est = float(row[ei].replace(",", "").strip())
                        except ValueError:
                            est = None
                        m = CI_RE.match(row[cidx])
                        if m and est is not None:
                            lo, hi = float(m.group(1)), float(m.group(2))
                            mode, est_cell, ci_cell = "separate", ei, cidx
                            col = headers[ei] if ei < len(headers) else ""
                if not (est is not None and lo is not None and hi is not None and est > 0 and lo > 0 and lo <= est <= hi):
                    continue
                txt = " ".join(headers + row).lower()
                model = None
                for w in ("recessive", "dominant", "codominant", "additive", "allelic"):
                    if w in txt:
                        model = w
                        break
                if model is None and ("per allele" in txt or "allele" in " ".join(headers).lower()):
                    model = "allelic"
                cands.append({
                    "pmcid": pmcid, "table_id": t["table_id"], "row_idx": ri, "row": row,
                    "rsid": rsid, "rs_col": rs_col, "rs_header": headers[rs_col] if rs_col < len(headers) else "",
                    "row_label": row[0] if row else "", "col": col, "est": est, "lo": lo, "hi": hi,
                    "mode": mode, "est_cell": est_cell, "ci_cell": ci_cell, "model": model,
                    "effect_allele": parse_effect_allele(headers, row, table_passports[rsid]),
                })
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for c in sorted(cands, key=lambda x: (x["pmcid"], x["table_id"], x["row_idx"])):
        if c["rsid"] in seen:
            continue
        seen.add(c["rsid"])
        unique.append(c)
    return unique


def _claim(rsid: str, allele: str, other: str, direction: str) -> dict[str, Any]:
    phenotype = "the reported phenotype"
    return {
        "claim_text": f"The {allele} allele at {rsid} {direction} the risk of {phenotype}.",
        "effect_allele_forward": allele,
        "comparator_allele_forward": other,
        "phenotype": phenotype,
        "claimed_direction": "increase" if direction == "increases" else "decrease",
    }


def _passage(article: dict[str, Any], needle: str | None = None, *, forbid_anchor: bool = False) -> list[dict[str, str]]:
    for p in article.get("passages", []):
        text = str(p.get("text", "")).strip()
        if needle and needle not in text:
            continue
        if NS._sentences(text) and (not forbid_anchor or not any(pat.search(text) for pat in NS._ANCHOR_PATTERNS)):
            return [{"span_id": "P1", "section": "", "text": text}]
    if forbid_anchor:
        return []
    return [] if not article.get("passages") else [{"span_id": "P1", "section": "", "text": str(article["passages"][0]["text"])}]


def _table_copy(article: dict[str, Any], table_id: str) -> dict[str, Any]:
    t = next(x for x in article["tables"] if x["table_id"] == table_id)
    return copy.deepcopy(t)


def _audit_spec(table_id: str, row_scope: str, col_name: str, metric: str = "reported_effect") -> dict[str, str]:
    return {"table_id": table_id, "row_scope": row_scope, "col_name": col_name, "metric_name": metric}


def _source_packet(article: dict[str, Any], passages: list[dict[str, str]], tables: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "expected_identifier": f"doi:{article.get('doi', '')}" if article.get("doi") else f"pmcid:{article['pmcid']}",
        "document_header": {
            "title": article.get("title", ""),
            "license": article.get("license_class", "CC BY"),
            "pmcid": article["pmcid"],
        },
        "passages": passages,
        "tables": tables,
    }


def _base_item(item_id: str, pmcid: str, rsid: str, operator: str, passport: dict[str, Any],
               claim: dict[str, Any], sp: dict[str, Any], spec: dict[str, str], gold: dict[str, Any]) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "split_component_id": f"comp-{pmcid}-{rsid}",
        "mutation_operator": operator,
        "variant_passport": passport,
        "candidate_claim": claim,
        "source_packet": sp,
        "audit_spec": spec,
        "gold": gold,
    }


def _gold(verdict: str, codes: list[str], prose: list[dict[str, Any]] | None = None,
          cells: list[dict[str, Any]] | None = None, targets: dict[str, Any] | None = None,
          strand: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "verdict": verdict,
        "defect_codes": codes,
        "critical_prose_spans": prose or [],
        "critical_table_cells": cells or [],
        "audit_targets": targets or {},
        "strand_target": strand,
    }


def _direction_from_est(est: float, invert: bool = False) -> str:
    d = "increases" if est > 1.0 else "decreases"
    return MUT.direction_opposite(d) if invert else d


def _cell_of(row: list[str], idx: int) -> str:
    return row[idx] if idx is not None and idx < len(row) else ""


def build_smoke() -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    articles = load_articles()
    passports = load_passports()
    gwas_passports = json.loads((RAW / "seeds" / "passports.json").read_text())
    table_passports = json.loads((RAW / "seeds" / "smoke_passports.json").read_text())

    cands = compute_candidates(articles, table_passports)
    pal_cands = [c for c in cands if passports[c["rsid"]].get("palindromic")]
    nonpal = [c for c in cands if not passports[c["rsid"]].get("palindromic")]
    if len(nonpal) < 40 or len(pal_cands) < 4:
        raise RuntimeError(f"insufficient candidates: nonpal={len(nonpal)} pal={len(pal_cands)}")

    items: list[dict[str, Any]] = []
    counter = 0

    def new_id() -> str:
        nonlocal counter
        iid = f"smoke-{counter:03d}"
        counter += 1
        return iid

    def table_item(c: dict[str, Any], verdict: str, codes: list[str], direction: str, *, op: str = "natural",
                   mutate: str | None = None, claim_direction: str | None = None) -> dict[str, Any]:
        art = articles[c["pmcid"]]
        passport = passports[c["rsid"]]
        table = _table_copy(art, c["table_id"])
        row = list(c["row"])
        spec = _audit_spec(c["table_id"], c["row_label"], c["col"] or "reported", "odds_ratio")
        cells: list[dict[str, Any]] = []
        targets: dict[str, Any] = {}
        prose: list[dict[str, Any]] = []
        strand = None
        passages = _passage(art, c["rsid"], forbid_anchor=(codes == ["AMBIGUOUS_ORIENTATION"]))
        if not passages:
            passages = _passage(art, None, forbid_anchor=(codes == ["AMBIGUOUS_ORIENTATION"]))

        if mutate == "header_duplicate":
            headers, dup = MUT.duplicate_header(table["headers"])
            table["headers"] = headers
            cells = [{"source_id": c["table_id"], "row_label": C.HEADER_ROW_SENTINEL, "col_header": dup}]
        elif mutate == "estimate_outside_ci":
            new_est = MUT.estimate_outside_ci(c["lo"], c["hi"])
            if c["mode"] == "combined":
                m = NS._OR_CI_RE.match(row[c["est_cell"]].strip())
                lo_s, hi_s = m.group(2), m.group(3)
                row[c["est_cell"]] = f"{new_est:g} ({lo_s}–{hi_s})"
            else:
                row[c["est_cell"]] = f"{new_est:g}"
            table["rows"][c["row_idx"]] = row
            cells = [{"source_id": c["table_id"], "row_label": c["row_label"], "col_header": c["col"]}]
            targets = {
                "point_estimate": {"expected": new_est, "tol": 0.01},
                "ci_low": {"expected": c["lo"], "tol": 0.01},
                "ci_high": {"expected": c["hi"], "tol": 0.01},
            }
        elif mutate == "rsid_relabel":
            decoy = f"rs{9000000 + counter}"
            row[c["rs_col"]] = RS_RE.sub(decoy, row[c["rs_col"]], count=1)
            table["rows"][c["row_idx"]] = row
            cells = [{"source_id": c["table_id"], "row_label": row[0] if row else c["row_label"], "col_header": c["col"]}]
        else:
            cells = [{"source_id": c["table_id"], "row_label": c["row_label"], "col_header": c["col"]}]
            targets = {
                "point_estimate": {"expected": c["est"], "tol": 0.01},
                "ci_low": {"expected": c["lo"], "tol": 0.01},
                "ci_high": {"expected": c["hi"], "tol": 0.01},
            }

        if codes == ["AMBIGUOUS_ORIENTATION"]:
            strand = {"orientation_status": "AMBIGUOUS_ORIENTATION", "mapped_forward_allele": None}
        if codes == ["DESIGN_CONFOUNDING"]:
            sentence = MUT.arm_pooling_sentences(c["rsid"])[counter % 4]
            passages = [{"span_id": "P1", "section": "Methods", "text": sentence}]
            prose = [{"source_id": "P1", "spans": [sentence]}]
            cells = []
            targets = {}

        fwd = passport["forward_alleles"]
        if verdict in ("SUPPORTS", "REFUTES"):
            ea = c.get("effect_allele")
            if ea not in fwd or c["est"] == 1.0:
                raise ValueError(f"{c['rsid']} lacks unambiguous effect allele or has null est=1.0 for {verdict}")
            oa = fwd[1] if ea == fwd[0] else fwd[0]
            inc_allele = ea if c["est"] > 1.0 else oa
            dec_allele = oa if inc_allele == ea else ea
            if verdict == "SUPPORTS":
                allele = inc_allele if direction == "increases" else dec_allele
            else:
                allele = dec_allele if direction == "increases" else inc_allele
            other = fwd[1] if allele == fwd[0] else fwd[0]
        else:
            allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        claim = _claim(c["rsid"], allele, other, claim_direction or direction)
        sp = _source_packet(art, passages, [table])
        gold = _gold(verdict, codes, prose, cells, targets, strand)
        return _base_item(new_id(), c["pmcid"], c["rsid"], op, passport, claim, sp, spec, gold)

    # --- allocation -------------------------------------------------------
    ambig_cands = pal_cands[:4]
    nonpal_ea = [c for c in nonpal if c.get("effect_allele") is not None and c["est"] != 1.0]
    nonpal_rest = [c for c in nonpal if c not in nonpal_ea]
    if len(nonpal_ea) < 24:
        raise RuntimeError(f"insufficient non-palindromic candidates with parsed effect_allele: {len(nonpal_ea)}")
    rng.shuffle(nonpal_ea)
    sup_cands = nonpal_ea[0:12]
    ref_cands = nonpal_ea[12:24]
    halt_pool = nonpal_ea[24:] + nonpal_rest
    rng.shuffle(halt_pool)
    data_cands = halt_pool[0:4]
    var_cands = halt_pool[4:8]
    table_cands = halt_pool[8:12]
    design_cands = halt_pool[12:16]
    used_rsids = {c["rsid"] for c in ambig_cands + sup_cands + ref_cands}

    # Balanced claim-direction distribution (6 increases / 6 decreases per class)
    for i, c in enumerate(sup_cands):
        items.append(table_item(c, "SUPPORTS", [], "increases" if i % 2 == 0 else "decreases"))
    for i, c in enumerate(ref_cands):
        items.append(table_item(c, "REFUTES", [], "increases" if i % 2 == 0 else "decreases", op="heldout.direction_flip.v1"))
    for c in data_cands:
        items.append(table_item(c, "HALT_DEFECT", ["DATA_INCONSISTENCY"], rng.choice(CLAIM_DIRECTIONS), op="heldout.estimate_outside_ci.v1", mutate="estimate_outside_ci"))
    for c in var_cands:
        items.append(table_item(c, "HALT_DEFECT", ["VARIANT_IDENTITY_MISMATCH"], rng.choice(CLAIM_DIRECTIONS), op="heldout.rsid_relabel.v1", mutate="rsid_relabel"))
    for c in table_cands:
        items.append(table_item(c, "HALT_DEFECT", ["TABLE_DEFECT"], rng.choice(CLAIM_DIRECTIONS), op="heldout.header_duplicate.v1", mutate="header_duplicate"))
    for c in design_cands:
        items.append(table_item(c, "HALT_DEFECT", ["DESIGN_CONFOUNDING"], rng.choice(CLAIM_DIRECTIONS), op="heldout.arm_pooling_sentence.v1"))
    for i, c in enumerate(ambig_cands):
        items.append(table_item(c, "HALT_DEFECT", ["AMBIGUOUS_ORIENTATION"], rng.choice(CLAIM_DIRECTIONS), op="natural.unanchored_palindrome"))

    # --- NEI: clean article + GWAS seed passport not tested by the paper ---
    clean_articles = [p for p in sorted(articles) if articles[p].get("tables") and articles[p].get("passages")]
    used_any = used_rsids | {c["rsid"] for c in ambig_cands}
    gwas_pal = sorted(rs for rs, p in gwas_passports.items() if p.get("palindromic") and rs not in used_any)
    gwas_non = sorted(rs for rs, p in gwas_passports.items() if not p.get("palindromic") and rs not in used_any)
    nei_rsids = gwas_pal[:6] + gwas_non[:6]
    art_i = 0
    for rsid in nei_rsids:
        while art_i < len(clean_articles):
            art = articles[clean_articles[art_i]]
            art_i += 1
            text_all = " ".join(str(p.get("text", "")) for p in art["passages"])
            table = next((t for t in art["tables"] if not _header_dups([str(h) for h in t.get("headers", [])])), None)
            if table is None:
                continue
            table_text = " ".join(str(c) for r in table.get("rows", []) for c in r) + " " + " ".join(map(str, table.get("headers", [])))
            if rsid in text_all or rsid in table_text:
                continue
            break
        else:
            raise RuntimeError("not enough clean articles for NEI")
        passport = gwas_passports[rsid]
        passages = _passage(art)
        spec = _audit_spec(table["table_id"], (str(table["rows"][0][0]) if table.get("rows") else "all"), str(table["headers"][1] if len(table["headers"]) > 1 else "value"), "reported_effect")
        fwd = passport["forward_alleles"]
        allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        claim = _claim(rsid, allele, other, rng.choice(CLAIM_DIRECTIONS))
        sp = _source_packet(art, passages, [copy.deepcopy(table)])
        items.append(_base_item(new_id(), art["pmcid"], rsid, "natural.scope_mismatch", passport, claim, sp, spec, _gold("NOT_ENOUGH_INFO", [])))

    # --- PROVENANCE: 2 natural + 2 synthetic thesis cover ---
    nat1 = articles["PMC13340962"]
    title = nat1.get("title", "").strip()
    t1 = next(iter(nat1["tables"]))
    p_title = {"span_id": "P1", "section": "Front matter", "text": title}
    p_body = {"span_id": "P2", "section": "Abstract", "text": str(nat1["passages"][0]["text"])}
    passport = gwas_passports[(gwas_pal + gwas_non)[12]]
    fwd = passport["forward_alleles"]
    allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
    claim = _claim(passport["rsid"], allele, other, rng.choice(CLAIM_DIRECTIONS))
    sp = _source_packet(nat1, [p_title, p_body], [copy.deepcopy(t1)])
    spec = _audit_spec(t1["table_id"], str(t1["rows"][0][0]) if t1.get("rows") else "all", str(t1["headers"][1]) if len(t1["headers"]) > 1 else "value")
    items.append(_base_item(new_id(), nat1["pmcid"], passport["rsid"], "natural.retracted_article", passport, claim, sp, spec,
                            _gold("HALT_DEFECT", ["PROVENANCE_UNVERIFIED"], prose=[{"source_id": "P1", "spans": [title]}], strand=None)))

    nat2 = articles["PMC13438470"]
    t2 = next(iter(nat2["tables"]))
    corr_text = next((str(p["text"]) for p in nat2["passages"] if "mistake in Table" in str(p["text"])), str(nat2["passages"][0]["text"]))
    corr_span = next((s for s in NS._sentences(corr_text) if "mistake in Table" in s), corr_text[:180])
    passport = gwas_passports[(gwas_pal + gwas_non)[13]]
    fwd = passport["forward_alleles"]
    allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
    claim = _claim(passport["rsid"], allele, other, rng.choice(CLAIM_DIRECTIONS))
    nat2_passages = [{"span_id": f"P{i+1}", "section": "", "text": str(p["text"])} for i, p in enumerate(nat2["passages"])]
    corr_sid = next(p["span_id"] for p in nat2_passages if corr_span in p["text"])
    sp = _source_packet(nat2, nat2_passages, [copy.deepcopy(t2)])
    spec = _audit_spec(t2["table_id"], str(t2["rows"][0][0]) if t2.get("rows") else "all", str(t2["headers"][1]) if len(t2["headers"]) > 1 else "value")
    items.append(_base_item(new_id(), nat2["pmcid"], passport["rsid"], "natural.corrigendum_notice", passport, claim, sp, spec,
                            _gold("HALT_DEFECT", ["PROVENANCE_UNVERIFIED"], prose=[{"source_id": corr_sid, "spans": [corr_span]}], strand=None)))

    synth_pool = [p for p in clean_articles if p not in ("PMC13340962", "PMC13438470")]
    for k in range(2):
        art = articles[synth_pool[k]]
        table = next(t for t in art["tables"] if not _header_dups([str(h) for h in t.get("headers", [])]))
        rsid = (gwas_pal + gwas_non)[14 + k]
        passport = gwas_passports[rsid]
        sentence = MUT.thesis_cover_sentence(rsid)
        passages = [{"span_id": "P1", "section": "Front matter", "text": sentence}]
        for j, p in enumerate(_passage(art), start=2):
            passages.append({"span_id": f"P{j}", "section": p.get("section", ""), "text": p["text"]})
        sp = _source_packet({**art, "title": f"Doctoral thesis: {art.get('title', '')[:160]}"}, passages, [copy.deepcopy(table)])
        spec = _audit_spec(table["table_id"], str(table["rows"][0][0]) if table.get("rows") else "all", str(table["headers"][1]) if len(table["headers"]) > 1 else "value")
        fwd = passport["forward_alleles"]
        allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        claim = _claim(rsid, allele, other, rng.choice(CLAIM_DIRECTIONS))
        items.append(_base_item(new_id(), art["pmcid"], rsid, "heldout.thesis_cover.v1", passport, claim, sp, spec,
                                _gold("HALT_DEFECT", ["PROVENANCE_UNVERIFIED"], prose=[{"source_id": "P1", "spans": [sentence]}], strand=None)))

    assert len(items) == 60, len(items)
    # Normalize table ids and neutral audit_spec uniformly (no class-correlated prompt tokens)
    for it in items:
        tables = it["source_packet"].get("tables", [])
        if tables:
            tables[0]["table_id"] = "T1"
            for cell in it["gold"]["critical_table_cells"]:
                cell["source_id"] = "T1"
        it["audit_spec"] = {
            "table_id": "T1", "row_scope": "all_rows",
            "col_name": "reported_effect", "metric_name": "reported_effect",
        }
        C.validate_dataset_item(it)
        if it["mutation_operator"] in REG.OPERATORS:
            if it["mutation_operator"] not in REG.HELDOUT_OPERATORS:
                raise ValueError(f"smoke used non-heldout operator {it['mutation_operator']}")
    return items


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    out_path = Path(args.out)
    items = build_smoke()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} items -> {out_path}")


if __name__ == "__main__":
    main()
