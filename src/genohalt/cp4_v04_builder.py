"""GenoHalt v0.4 dataset builder: train / val / sealed gold + SFT + TRL + double_code_60_v04 (0 CU).

Upgrades over v0.3.2 while leaving all v0.3.* files untouched:
  - 100% paper-extracted canonical 2-8 word endpoints (zero "the reported phenotype").
  - Unlocks unambiguous EA/OA, EA, test(ed) allele, effect/other, and single-base
    Genotype/Allele headers (never guesses unlabeled A1/A2).
  - Strict OR-mismatch quarantine (check_math() excludes allele_or_inversion_suspect &
    risk_allele_major_protective_or from clean SUPPORTS/REFUTES and hard-present NEI).
  - 50/50 NOT_ENOUGH_INFO split:
      * 50% natural.scope_mismatch.absent_rsid (clean paper, target rsID absent)
      * 50% hard present-variant NEI (~73% wrong_endpoint using empirical-only within-split
        cross-category distractors, ~27% single-model/single-specimen wrong_model/wrong_specimen
        mirrored on equal-count SUPPORTS/REFUTES items for zero lexical giveaway).
  - Richer natural + held-out defect diversity in val_v0.4 and gold_v0.4:
      * natural primary provenance, natural duplicate headers, natural math defects,
        100% natural unanchored palindromes.
      * heldout VARIANT_IDENTITY_MISMATCH split 50/50 real cached dbSNP rsID (other chr) vs
        uncatalogued/404 relabel.
      * >= 2 distinct heldout mechanisms each for TABLE_DEFECT and DATA_INCONSISTENCY.
  - Strict PMCID disjointness of gold_v0.4 (and val_v0.4) from ALL v0.3 splits (train_v0.3.2,
    val_v0.3.1, gold_v0.3.1, smoke_v0.3.1) for leak-free zero-shot transfer eval.
  - Deterministic anchor_context populated identically via contracts.derive_anchor_context().

Run:
  PYTHONPATH=src python3 -m genohalt.cp4_v04_builder
  PYTHONPATH=src python3 -m genohalt.cp4_v04_builder --export-trl-only
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import (
    contracts as C,
    cp4_builder as B,
    cp4_v032_builder as B32,
    gate as GATE,
    grader as G,
    smoke_builder as SB,
    splitting as SP,
)
from .harvest import endpoints as EP, natural_screen as NS, or_quarantine as OQ, pmc_xml
from .mutations import operators as MUT, registry as REG
from .verify import audit_item

ROOT = B.ROOT
RAW = B.RAW
MANIFESTS = B.MANIFESTS
TRAIN_DIR = ROOT / "data" / "train"
VAL_DIR = ROOT / "data" / "val"
GOLD_DIR = ROOT / "data" / "gold"

SMOKE_V31 = ROOT / "data" / "smoke" / "smoke_v0.3.1.jsonl"
VAL_V31 = ROOT / "data" / "val" / "val_v0.3.1.jsonl"
GOLD_V31 = ROOT / "data" / "gold" / "gold_v0.3.1.jsonl"
TRAIN_V32 = ROOT / "data" / "train" / "train_v0.3.2.jsonl"

TRAIN_OUT = TRAIN_DIR / "train_v0.4.jsonl"
SFT_OUT = TRAIN_DIR / "sft_warmstart_v0.4.jsonl"
TRL_OUT = TRAIN_DIR / "train_v0.4_trl.jsonl"
VAL_OUT = VAL_DIR / "val_v0.4.jsonl"
GOLD_OUT = GOLD_DIR / "gold_v0.4.jsonl"
DC_BLIND_OUT = GOLD_DIR / "double_code_60_v04d_blind.jsonl"
DC_KEY_OUT = GOLD_DIR / "double_code_60_v04d_key.jsonl"
EAF_AUDIT_OUT = MANIFESTS / "v0.4-eaf-mismatch-audit.csv"
SUMMARY_OUT = MANIFESTS / "v0.4-build-summary.json"
PRIOR_BLIND_PACKS: tuple[Path, ...] = (
    GOLD_DIR / "double_code_60_v04_blind.jsonl",
    GOLD_DIR / "double_code_60_v04b_blind.jsonl",
    GOLD_DIR / "double_code_60_v04c_blind.jsonl",
)

SCHEMA_V04 = "genohalt-v0.4"
SEED_V04 = 20270440
SEED_DC_V04D = 20270443
TRAIN_PER_CODE = 102  # 1,530 total (306/306/306/612)
VAL_PER_CODE = 10     # 150 total (30/30/30/60)
GOLD_PER_CODE = 20    # 300 total (60/60/60/120)
SFT_MAX = 900

_MR_EXCLUDE_RE = re.compile(
    r"\bmendelian\s+randomi[zs]ation\b|\btwo[- ]sample\s+mr\b|\bivw\b|"
    r"\bwald\s+ratio\b|\bprotein\s+level|\bpqtl\b|\beqtl\b|\bolink\b|"
    r"\binverse[\s\-]variance[\s\-]weighted\b",
    re.I,
)
_UNVETTED_RE = re.compile(
    r"\b(?:may|has)\s+not\s+(?:have\s+)?been\s+peer[\s\-]reviewed\b|\bhas\s+not\s+been\s+vetted\s+by\b",
    re.I,
)
_PRIMER_RE = re.compile(
    r"\b(?:primer|amplicon|oligonucleotide|oligo|pcr\s+product|product\s+length|annealing\s+temp)",
    re.I,
)
_ASSOC_HDR_RE = re.compile(
    r"\b(?:or|hr|rr|beta|odds\s+ratio|hazard\s+ratio|p[- ]?value|pvalue|95%?\s*ci)\b",
    re.I,
)
_INTERACT_RE = re.compile(
    r"\b(?:interaction|interactions|epistasis|snp[- ]snp|loci\s+between|or\s+it)\b",
    re.I,
)
_GENERIC_PIPE_PREFIX_RE = re.compile(
    r"\b(?:total|combined|overall|discovery|replication|meta|model\s*\d*|unadjusted|adjusted|"
    r"crude|multivar\w*|male|female|men|women|eur\w*|eas\w*|afr\w*|amr|sas|case|control|"
    r"allele|allelic|dominant|recessive|additive|codominant|stage|phase|cohort|group|"
    r"primary|secondary|sensitivity|pooled|all|both|set|fixed|random|analysis|study)\b",
    re.I,
)
_NON_EA_GUARD_RE = re.compile(r"\b(?:non|un)[-\s]?(?:risk|effect)\b", re.I)
_CASE_ONLY_OR_BIOMARKER_RE = re.compile(
    r"\b(?:signs?\s+and\s+symptoms?|symptoms?\s+(?:in|among|of)|psa\s+level|"
    r"ng\s*/\s*ml|mg\s*/\s*dl|mmol\s*/\s*l|[μu]mol\s*/\s*l|\bu\s*/\s*l\b|mmhg|"
    r"between\s+\w+\s+patients?\s+.*?\s+and\s+\w+\s+patients?|"
    r"in\s+(?:men|women|patients?|subjects?|individuals?|cases)\s+with\b|"
    r"among\s+(?:patients?|cases)\b|disease\s+severity|mild\s+or\s+asymptomatic\s+to\s+more\s+severe|to\s+more\s+severe|\bseverity\b|"
    r"clinical\s+(?:severity|features?|characteristics?|outcomes?|manifestations?)|"
    r"prognosis|overall\s+survival|progression[- ]free|"
    r"cirrhotic\s+.*?\s+chronic|chronic\s+.*?\s+cirrhotic|"
    r"ease\s+of\s+(?:skin\s+)?tanning|skin\s+tanning)\b|"
    r"\(\s*(?:ng/ml|mg/dl|mmhg|cm|kg/m2)\s*\)",
    re.I,
)
_BASELINE_TBL_RE = re.compile(
    r"\b(?:characteristics\s+of|demographic|baseline\s+characteristics|clinical\s+characteristics)\b",
    re.I,
)
_COUNT_PCT_CELL_RE = re.compile(r"^\s*\d+(?:[.,]\d+)?\s*(?:\(\s*\d+(?:[.,]\d+)?\s*%?\s*\)|%)\s*$")
_STRATUM_PREFIX_RE = re.compile(
    r"^(low\s*risk|high(?:\s*risk)?|intermediate|discovery|replication|male|female|men|women|"
    r"european|asian|african|stage\s*\d+|phase\s*\d+|cohort\s*\d+|total|combined|overall|meta|"
    r"cases?|controls?|group\s*\d+)\b",
    re.I,
)


def _reextract_allelic_or_from_row(headers: Sequence[str], row: Sequence[str]) -> dict[str, Any] | None:
    """Re-extract primary allelic OR/HR/RR/CI strictly from XML headers/row, skipping
    prior/published columns and genotype-contrast OR heterozygous/homozygous columns."""
    low = [re.sub(r"\s+", " ", str(h)).strip().lower() for h in headers]
    if len(row) != len(headers):
        return None
    est = lo = hi = None
    mode = None
    est_cell = ci_cell = None
    col = ""
    for ci, cell in enumerate(row):
        h = low[ci]
        if not SB.OR_HEADER_RE.search(h):
            continue
        if SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h) or SB.GENOTYPE_CONTRAST_OR_RE.search(h):
            continue
        mm = NS._OR_CI_RE.match(str(cell).strip())
        if mm:
            est, lo, hi = (float(x) for x in mm.groups())
            mode, est_cell, col = "combined", ci, str(headers[ci])
            break
    if est is None:
        ei = next(
            (
                i for i, h in enumerate(low)
                if SB.OR_HEADER_RE.search(h)
                and not SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h)
                and not SB.GENOTYPE_CONTRAST_OR_RE.search(h)
            ),
            None,
        )
        cidx = next(
            (
                i for i, h in enumerate(low)
                if ("95% ci" in h or h.strip() == "ci")
                and not SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h)
                and not SB.GENOTYPE_CONTRAST_OR_RE.search(h)
            ),
            None,
        )
        if ei is not None and cidx is not None:
            try:
                est = float(str(row[ei]).replace(",", "").strip())
            except ValueError:
                est = None
            mm = SB.CI_RE.match(str(row[cidx]))
            if mm and est is not None:
                lo, hi = float(mm.group(1)), float(mm.group(2))
                mode, est_cell, ci_cell, col = "separate", ei, cidx, str(headers[ei])
    if not (est is not None and lo is not None and hi is not None and est > 0 and lo > 0 and lo <= est <= hi):
        return None
    return {
        "col": col,
        "est": est,
        "lo": lo,
        "hi": hi,
        "mode": mode,
        "est_cell": est_cell,
        "ci_cell": ci_cell,
        "ci_excludes_one": bool(lo > 1.0 or hi < 1.0),
    }


def _is_case_only_or_biomarker_table(tbl: Mapping[str, Any]) -> bool:
    cap = str(tbl.get("caption") or "")
    hdr_str = " ".join(str(h) for h in tbl.get("headers") or ())
    return bool(_CASE_ONLY_OR_BIOMARKER_RE.search(cap + " " + hdr_str))


def _has_duplicate_or_across_alleles(tbl: Mapping[str, Any], row_idx: int, rsid: str, est_cell: int | None, est_val: float) -> bool:
    """Reject tables like PMC4311515 T1 where opposing single-base allele rows for the same SNP
    share the exact same printed OR != 1.0."""
    if abs(est_val - 1.0) < 1e-6 or est_cell is None:
        return False
    rows = tbl.get("rows") or ()
    headers = [str(h) for h in tbl.get("headers") or ()]
    if row_idx < 0 or row_idx >= len(rows) or est_cell >= len(headers):
        return False
    # Identify single-base allele column if present
    al_cols = [
        i for i, h in enumerate(headers)
        if re.search(r"\b(?:allele|genotype)\b", h, re.I) and "freq" not in h.lower()
    ]
    if not al_cols:
        return False
    target_al = None
    for ac in al_cols:
        v = str(rows[row_idx][ac]).strip().upper() if ac < len(rows[row_idx]) else ""
        if re.fullmatch(r"[ACGT]", v):
            target_al = (ac, v)
            break
    if target_al is None:
        return False
    ac_i, t_base = target_al
    # Search adjacent/sibling rows sharing the same rsid (or blank SNP cell immediately following target rsid!)
    def _row_est(rw: Sequence[Any]) -> float | None:
        if est_cell >= len(rw):
            return None
        s = str(rw[est_cell]).strip()
        mm = NS._OR_CI_RE.match(s)
        if mm:
            return float(mm.group(1))
        try:
            return float(s.replace(",", ""))
        except ValueError:
            return None

    for j in range(max(0, row_idx - 3), min(len(rows), row_idx + 4)):
        if j == row_idx or len(rows[j]) != len(headers):
            continue
        r_j = rows[j]
        row_rs = B.RS_RE.findall(" ".join(str(x) for x in r_j))
        same_snp = (rsid in row_rs) or (not row_rs and j > row_idx and all(B.RS_RE.findall(" ".join(str(x) for x in rows[k])) == [] or rsid in B.RS_RE.findall(" ".join(str(x) for x in rows[k])) for k in range(row_idx + 1, j + 1)))
        if not same_snp:
            continue
        other_al = str(r_j[ac_i]).strip().upper()
        if re.fullmatch(r"[ACGT]", other_al) and other_al != t_base:
            ej = _row_est(r_j)
            if ej is not None and abs(ej - est_val) < 1e-6:
                return True
    return False


_GENERIC_ADJ_WIDE_HDRS = frozenset({
    "study", "genetic model", "model", "subgroup", "population", "group", "cohort", "cases", "controls",
})


def _is_jats_colspan_or_multistratum_dup(tbl: Mapping[str, Any], dup: str) -> bool:
    """Reject JATS colspan count/(%) repeats, adjacent split wide labels, and multi-stratum panel repeats."""
    headers = [C.normalize_table_text(str(h)) for h in tbl.get("headers") or ()]
    rows = tbl.get("rows") or ()
    idxs = [i for i, h in enumerate(headers) if h == dup]
    if len(idxs) < 2:
        return True
    dup_clean = re.sub(r"[^a-z0-9\s]", "", dup.lower()).strip()
    dup_clean = re.sub(r"\s+", " ", dup_clean)
    # 1) Adjacent duplicate header: generic split wide header OR count + percentage/(%) or N + frequency cells
    for a, b in zip(idxs, idxs[1:]):
        if b == a + 1:
            if dup_clean in _GENERIC_ADJ_WIDE_HDRS:
                return True
            if rows:
                n_pair = n_pct = 0
                for rw in rows[:20]:
                    if len(rw) != len(headers):
                        continue
                    ca, cb = str(rw[a]).strip(), str(rw[b]).strip()
                    if not ca and not cb:
                        continue
                    n_pair += 1
                    if re.fullmatch(r"\d+(?:,\d+)*", ca) and (_COUNT_PCT_CELL_RE.match(cb) or re.fullmatch(r"\(?\s*\d+(?:\.\d+)?\s*%?\s*\)?", cb)):
                        n_pct += 1
                    elif _COUNT_PCT_CELL_RE.match(ca) and _COUNT_PCT_CELL_RE.match(cb):
                        n_pct += 1
                    elif re.fullmatch(r"\d+(?:,\d+)*", ca) and re.fullmatch(r"0?\.\d+", cb):
                        n_pct += 1
                if n_pair > 0 and (n_pct / n_pair) >= 0.5:
                    return True
    # 2) Non-adjacent repeated metric headers whose following sibling headers carry distinct stratum prefixes
    if any(b > a + 1 for a, b in zip(idxs, idxs[1:])):
        next_prefs: set[str] = set()
        for i in idxs:
            if i + 1 < len(headers):
                nxt = headers[i + 1]
                if "|" in nxt:
                    p = nxt.split("|", 1)[0].strip().lower()
                    if p:
                        next_prefs.add(p)
                else:
                    m = _STRATUM_PREFIX_RE.match(nxt)
                    if m:
                        next_prefs.add(m.group(1).lower())
        if len(next_prefs) >= 2:
            return True
    return False


def _table_has_assoc_effect_and_ci(tbl: Mapping[str, Any]) -> bool:
    headers = [str(h) for h in tbl.get("headers") or ()]
    low = [re.sub(r"\s+", " ", h).strip().lower() for h in headers]
    has_eff = any(re.search(r"\b(?:or|hr|rr|beta|odds\s+ratio|hazard\s+ratio)\b", h) for h in low)
    if not has_eff:
        return False
    has_ci_hdr = any(re.search(r"95%?\s*ci|\bci\b", h) for h in low)
    if has_ci_hdr:
        return True
    return any(
        NS._OR_CI_RE.match(str(rw[ci]).strip())
        for rw in (tbl.get("rows") or ())[:10]
        for ci in range(min(len(rw), len(low)))
        if SB.OR_HEADER_RE.search(low[ci])
    )


def _has_explicit_allele_column(headers: Sequence[str]) -> bool:
    low = [re.sub(r"\s+", " ", str(h)).strip().lower() for h in headers]
    for h in low:
        if SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h):
            continue
        if re.search(r"\b(?:effect|risk|tested?|coded|minor|major|ea|oa|nea|ref/?alt|a1|alleles?)\b", h) and not re.search(r"\b(?:freq|eaf|maf|raf)\b", h):
            return True
    return False


def _is_mr_or_unvetted(art: Mapping[str, Any]) -> bool:
    """Reject MR/pQTL/eQTL/Olink papers (by title/table captions) and unvetted disclaimers (anywhere)."""
    tc_chunks = [str(art.get("title") or "")]
    for t in art.get("tables") or ():
        tc_chunks.append(str(t.get("caption") or ""))
    if _MR_EXCLUDE_RE.search(" ".join(tc_chunks)):
        return True
    all_chunks = tc_chunks + [str(p.get("text") or "") for p in art.get("passages") or ()]
    return bool(_UNVETTED_RE.search(" ".join(all_chunks)))


_ANCESTRY_OR_COHORT_RE = re.compile(
    r"\b(?:cohort|biobank|consortium|sample|panel|diagram|ipsych|pgc|spark|ukb|finngen|mvp|topmed|"
    r"meta|gwas|asian|european|african|hispanic|latino|caucasian|white|black|han|chinese|"
    r"japanese|korean|indian|vietnam\w*|france|french|south\s+africa\w*|africa\w*|germany|german|"
    r"italy|italian|spain|spanish|finland|finnish|sweden|swedish|denmark|danish|norway|norwegian|"
    r"polish|poland|dutch|netherlands|british|uk|us|usa|canada|canadian|australia\w*|brazil\w*|"
    r"mexico|mexican|arab\w*|taiwan\w*|singapore\w*|iceland\w*|israel\w*|iran\w*|turk\w*)\b",
    re.I,
)


def _has_pipe_endpoint_conflict(col_header: str, endpoint: str, all_headers: Sequence[str] = ()) -> bool:
    if "|" not in col_header:
        return False
    prefix = col_header.split("|", 1)[0].strip()
    if not prefix:
        return False
    p_fams = EP.classify_endpoint_families(prefix)
    e_fams = EP.classify_endpoint_families(endpoint)
    if p_fams and e_fams and EP.endpoints_are_disjoint(prefix, endpoint, families_a=p_fams, families_b=e_fams):
        return True
    # Multi-outcome pipe tables (e.g. 'Atopic march | OR', 'Eczema, no asthma | OR', 'FIB4 score | OR'):
    # reject if >=2 distinct non-generic OR/HR pipe prefixes exist and this prefix shares no distinctive token with endpoint.
    if all_headers:
        or_prefixes = {
            str(h).split("|", 1)[0].strip().lower()
            for h in all_headers
            if "|" in str(h) and re.search(r"\b(?:or|hr|rr|odds\s+ratio|hazard\s+ratio)\b", str(h), re.I)
        }
        non_gen = {
            p for p in or_prefixes
            if p
            and not _GENERIC_PIPE_PREFIX_RE.fullmatch(re.sub(r"[^a-z0-9\s]", "", p).strip())
            and not _ANCESTRY_OR_COHORT_RE.search(p)
            and not re.search(r"^\s*(?:model|stage|phase|cohort|group|discovery|replication|combined|total|overall|adjusted|unadjusted|crude|fixed|random|meta|allele|allelic|dominant|recessive|additive)\b", p, re.I)
        }
        if len(non_gen) >= 2 and prefix.lower() in non_gen:
            p_toks = EP.distinctive_tokens(prefix)
            e_toks = EP.distinctive_tokens(endpoint)
            if p_toks and e_toks and not (p_toks & e_toks):
                return True
    return False


def _has_mixed_allele_convention(headers: Sequence[str], or_col_header: str = "") -> bool:
    """Reject tables mixing Minor/major allele with Risk/Effect allele or cross-cohort EA vs OR prefixes."""
    low = [re.sub(r"\s+", " ", str(h)).strip().lower() for h in headers]
    has_mm = any(re.search(r"\b(?:minor\s*/\s*major|major\s*/\s*minor)\b", h) for h in low)
    ea_hdrs = [
        str(h) for h in headers
        if re.search(r"\b(?:effect|risk|ea)\b", str(h), re.I)
        and re.search(r"\ballele|\bea\b", str(h), re.I)
        and not re.search(r"\b(?:or|hr|rr|95%?\s*ci|p[- ]?value|freq|eaf|maf)\b", str(h), re.I)
        and not (_NON_EA_GUARD_RE.search(str(h)) and "non-effect/effect" not in str(h).lower() and "non-risk/risk" not in str(h).lower())
    ]
    if has_mm and ea_hdrs:
        return True
    if or_col_header and "|" in or_col_header:
        or_pref = or_col_header.split("|", 1)[0].strip().lower()
        for eh in ea_hdrs:
            if "|" in eh:
                ea_pref = eh.split("|", 1)[0].strip().lower()
                if ea_pref and or_pref and ea_pref != or_pref and not _GENERIC_PIPE_PREFIX_RE.search(ea_pref):
                    return True
    return False


def _row_matches_passport_coord(headers: Sequence[str], row: Sequence[Any], passport: Mapping[str, Any]) -> bool:
    from .verify.identity import _CHR_COL_RE, _POS_COL_RE, _norm_chr, _norm_pos, _passport_coords

    chr_cols = [i for i, h in enumerate(headers) if _CHR_COL_RE.search(str(h).strip())]
    pos_cols = [i for i, h in enumerate(headers) if _POS_COL_RE.search(str(h).strip())]
    if not chr_cols or not pos_cols:
        return False
    coords = set(_passport_coords(passport).values())
    if not coords:
        return False
    cells = [str(c) for c in row]
    norm_chrs = {_norm_chr(cells[i]) for i in chr_cols if i < len(cells) and cells[i].strip()}
    norm_poss = {_norm_pos(cells[i]) for i in pos_cols if i < len(cells) and _norm_pos(cells[i])}
    return any((ch, po) in coords for ch in norm_chrs for po in norm_poss)


def _table_has_unique_rsid(tbl: Mapping[str, Any], rsid: str) -> bool:
    hits = sum(1 for rw in tbl.get("rows") or () if rsid in " ".join(str(x) for x in rw))
    return hits == 1

_COMP = str.maketrans("ACGT", "TGCA")
_CANON_MODELS = ("dominant", "recessive", "additive")
_ALL_MODEL_WORDS = ("dominant", "recessive", "additive", "codominant", "overdominant")
_MODEL_PAT = re.compile(r"\b(dominant|recessive|additive|codominant|overdominant)\b", re.I)

_CANON_SPECIMENS = ("serum", "plasma", "urine", "saliva")
_ALL_SPEC_WORDS = ("serum", "plasma", "whole blood", "urine", "saliva", "cerebrospinal fluid", "synovial fluid")
_SPEC_PAT = re.compile(r"\b(serum|plasma|whole blood|urine|saliva|cerebrospinal fluid|synovial fluid)\b", re.I)

_EXTRA_EA_COL_RES = (
    re.compile(r"\bea\s*/\s*(?:oa|nea|other|non[-\s]?effect)\w*\b", re.I),
    re.compile(r"\beffect\s*/\s*(?:other|non[-\s]?effect|nea|oa)\w*\b", re.I),
    re.compile(r"\brisk\s*/\s*non[-\s]?risk\s+allele", re.I),
)
_EXTRA_OA_EA_COL_RES = (
    re.compile(r"\breference\s*/\s*effect\s+allele", re.I),
    re.compile(r"\bnon[-\s]?risk\s*/\s*risk\s+allele", re.I),
    re.compile(r"\b(?:other|non[-\s]?effect|nea|oa)\s*/\s*(?:effect|ea)\b", re.I),
)


def _dup_headers(headers: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    dups: list[str] = []
    for h in headers:
        nh = C.normalize_table_text(str(h))
        if not nh:
            continue
        if nh in seen and nh not in dups:
            dups.append(nh)
        seen.add(nh)
    return dups


def parse_effect_allele_v04(
    pmcid: str, headers: Sequence[str], row: Sequence[str], passport: Mapping[str, Any]
) -> str | None:
    """Strict unambiguous effect-allele parser extending v0.3.2 with EA/OA, EA/NEA, EA,
    test(ed) allele, OR allele, Reference/effect, Non Risk/Risk, Risk Allele (Freq),
    and single-base Genotype/Allele columns. Never guesses unlabeled A1/A2."""
    ea = B32.parse_effect_allele_v032(pmcid, list(headers), list(row), dict(passport))
    if ea is not None:
        return ea
    fwd = set(passport["forward_alleles"])
    low = [re.sub(r"\s+", " ", str(h)).strip().lower() for h in headers]
    cand_ea = cand_oa = None
    for i, h in enumerate(low):
        if i >= len(row):
            continue
        cell = str(row[i]).strip().upper()
        if any(pat.search(h) for pat in _EXTRA_EA_COL_RES):
            if SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h):
                continue
            m = re.fullmatch(r"([ACGT])\s*[/|>]\s*([ACGT])", cell)
            if m and m.group(1) != m.group(2):
                cand_ea, cand_oa = m.group(1), m.group(2)
                break
        if any(pat.search(h) for pat in _EXTRA_OA_EA_COL_RES):
            if SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h):
                continue
            m = re.fullmatch(r"([ACGT])\s*[/|>]\s*([ACGT])", cell)
            if m and m.group(1) != m.group(2):
                cand_oa, cand_ea = m.group(1), m.group(2)
                break
        if re.fullmatch(r"(?:\d+\s+)?ea[a-z]?", h) and not SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h):
            if re.fullmatch(r"[ACGT]", cell):
                cand_ea = cell
                for j, hj in enumerate(low):
                    if re.fullmatch(r"(?:\d+\s+)?(?:oa|nea)[a-z]?", hj) and not SB.PRIOR_OR_PUBLISHED_HDR_RE.search(hj) and j < len(row):
                        ov = str(row[j]).strip().upper()
                        if re.fullmatch(r"[ACGT]", ov):
                            cand_oa = ov
                        break
                break
        if re.search(r"\b(?:test(?:ed)?|or)\s+allele\b", h) and "freq" not in h and "number of" not in h and not SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h):
            if re.fullmatch(r"[ACGT]", cell):
                cand_ea = cell
                break
        if re.search(r"\b(?:risk|effect)\s+allele\s*\(\s*(?:freq|eaf)", h) and not _NON_EA_GUARD_RE.search(h) and not SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h):
            m = re.match(r"^([ACGT])\s*\(", cell)
            if m:
                cand_ea = m.group(1)
                break
        if re.search(r"\bgenotype\s*(?:/|\s+)\s*allele\b", h) and not SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h):
            # Single-base allele rows ONLY (never multi-base genotypes like AA/AT).
            if re.fullmatch(r"[ACGT]", cell):
                cand_ea = cell
                break
    if cand_ea is None:
        return None
    if cand_ea in fwd and (cand_oa is None or cand_oa in fwd):
        return cand_ea
    if not passport.get("palindromic"):
        cea = cand_ea.translate(_COMP)
        coa = cand_oa.translate(_COMP) if cand_oa else None
        if cea in fwd and (coa is None or coa in fwd):
            return cea
    return None


def _full_article_text(art: Mapping[str, Any]) -> str:
    parts = [str(art.get("title") or "")]
    for p in art.get("passages") or ():
        parts.append(str(p.get("text") or ""))
    for t in art.get("tables") or ():
        parts.append(str(t.get("caption") or ""))
        parts.extend(str(h) for h in t.get("headers") or ())
        for r in t.get("rows") or ():
            parts.extend(str(c) for c in r)
    return " ".join(parts)


def _packet_text(passages: Sequence[Mapping[str, Any]], tables: Sequence[Mapping[str, Any]]) -> str:
    parts: list[str] = []
    for p in passages:
        parts.append(str(p.get("text") or ""))
    for t in tables:
        parts.append(str(t.get("caption") or ""))
        parts.extend(str(h) for h in t.get("headers") or ())
        for r in t.get("rows") or ():
            parts.extend(str(c) for c in r)
    return " ".join(parts)


def _detect_unique_model(art: Mapping[str, Any], passages: Sequence[Mapping[str, Any]], tables: Sequence[Mapping[str, Any]]) -> str | None:
    """Return canonical model iff EXACTLY ONE model appears in the full article AND inside the packet."""
    full_hits = {m.lower() for m in _MODEL_PAT.findall(_full_article_text(art))}
    if len(full_hits) != 1:
        return None
    only = next(iter(full_hits))
    if only not in _CANON_MODELS:
        return None
    pkt_hits = {m.lower() for m in _MODEL_PAT.findall(_packet_text(passages, tables))}
    return only if pkt_hits == {only} else None


def _detect_unique_specimen(art: Mapping[str, Any], passages: Sequence[Mapping[str, Any]], tables: Sequence[Mapping[str, Any]]) -> str | None:
    """Return canonical specimen iff EXACTLY ONE specimen appears in the full article AND inside the packet."""
    full_hits = {m.lower() for m in _SPEC_PAT.findall(_full_article_text(art))}
    if len(full_hits) != 1:
        return None
    only = next(iter(full_hits))
    if only not in _CANON_SPECIMENS:
        return None
    pkt_hits = {m.lower() for m in _SPEC_PAT.findall(_packet_text(passages, tables))}
    return only if pkt_hits == {only} else None


def _full_article_unique_spec(art: Mapping[str, Any]) -> str | None:
    hits = {m.lower() for m in _SPEC_PAT.findall(_full_article_text(art))}
    if len(hits) != 1:
        return None
    only = next(iter(hits))
    return only if only in _CANON_SPECIMENS else None


def _full_article_unique_model(art: Mapping[str, Any]) -> str | None:
    hits = {m.lower() for m in _MODEL_PAT.findall(_full_article_text(art))}
    if len(hits) != 1:
        return None
    only = next(iter(hits))
    return only if only in _CANON_MODELS else None


def _claim_text_v04(
    rsid: str,
    allele: str,
    endpoint: str,
    direction: str,
    *,
    is_train: bool,
    template_idx: int = 0,
    model_name: str | None = None,
    specimen_name: str | None = None,
) -> str:
    """Endpoint-grounded claim text, identical template family across SUP/REF/NEI/HALT."""
    qual = ""
    if model_name:
        qual = f" under a {model_name} model"
    elif specimen_name:
        qual = f" in {specimen_name}"
    if is_train:
        if direction == "increases":
            tmpls = [
                f"Carrying allele {allele} at {rsid} elevates odds of {endpoint}{qual}.",
                f"The {allele} allele of {rsid} confers higher susceptibility to {endpoint}{qual}.",
                f"Presence of {allele} at locus {rsid} raises likelihood of {endpoint}{qual}.",
                f"Allele {allele} at {rsid} shows an upward risk effect for {endpoint}{qual}.",
            ]
        else:
            tmpls = [
                f"Carrying allele {allele} at {rsid} lowers odds of {endpoint}{qual}.",
                f"The {allele} allele of {rsid} confers reduced susceptibility to {endpoint}{qual}.",
                f"Presence of {allele} at locus {rsid} diminishes likelihood of {endpoint}{qual}.",
                f"Allele {allele} at {rsid} shows a protective downward effect for {endpoint}{qual}.",
            ]
        return tmpls[template_idx % len(tmpls)]
    return f"The {allele} allele at {rsid} {direction} the risk of {endpoint}{qual}."


def _claim_dict_v04(
    rsid: str,
    allele: str,
    other: str,
    direction: str,
    endpoint: str,
    *,
    is_train: bool,
    template_idx: int = 0,
    model_name: str | None = None,
    specimen_name: str | None = None,
) -> dict[str, Any]:
    assert endpoint and endpoint.strip().lower() != EP.BANNED_PLACEHOLDER, f"Banned placeholder endpoint: {endpoint!r}"
    # Keep exact v0.3 candidate_claim schema keys (no extra genetic_model/specimen keys).
    return {
        "claim_text": _claim_text_v04(
            rsid, allele, endpoint, direction,
            is_train=is_train, template_idx=template_idx,
            model_name=model_name, specimen_name=specimen_name,
        ),
        "effect_allele_forward": allele,
        "comparator_allele_forward": other,
        "phenotype": endpoint,
        "claimed_direction": "increase" if direction == "increases" else "decrease",
    }


def _attach_anchor_context(item: dict[str, Any]) -> None:
    ctx = C.derive_anchor_context(item["source_packet"], item["variant_passport"])
    if ctx is not None:
        item["anchor_context"] = ctx
    elif "anchor_context" in item:
        del item["anchor_context"]


def _load_v04_corpus() -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, str],
    dict[str, str],
]:
    """Load verified v0.4 articles, audited passports, candidates, triage flags, and endpoint maps."""
    ledger_rows = list(csv.DictReader((MANIFESTS / "v0.4-license-ledger.csv").open(encoding="utf-8")))
    ep_by_pmcid: dict[str, str] = {}
    prov_pmcids: set[str] = set()
    articles: dict[str, dict[str, Any]] = {}
    for row in ledger_rows:
        pmcid = row["pmcid"]
        xp = RAW / "pmc_xml" / f"{pmcid}.xml"
        if not xp.exists():
            continue
        raw = xp.read_bytes()
        lic = pmc_xml.parse_license(raw)
        if not lic["accepted"]:
            continue
        try:
            art = pmc_xml.parse_jats(raw)
        except Exception:
            continue
        art["pmcid"] = pmcid
        art["pmid"] = row.get("pmid", "") or art.get("pmid", "")
        art["doi"] = art.get("doi") or row.get("doi", "")
        art["license_class"] = lic["license_class"]
        articles[pmcid] = art
        if row.get("canonical_endpoint"):
            ep_norm = EP.normalize_endpoint(row["canonical_endpoint"])
            if ep_norm:
                ep_by_pmcid[pmcid] = ep_norm
        if str(row.get("has_prov_primary")).lower() == "true":
            prov_pmcids.add(pmcid)

    passports = json.loads((RAW / "seeds" / "v04_passports_audited.json").read_text(encoding="utf-8"))
    cands = [
        json.loads(line)
        for line in (RAW / "seeds" / "v04_candidates.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    triage_rows = list(csv.DictReader((MANIFESTS / "v0.4-triage-summary.csv").open(encoding="utf-8")))
    # Fix 3: Strict table-caption priority over GWAS Catalog and article title!
    ep_by_pmcid_tbl: dict[tuple[str, str], str] = {}
    for pmcid, art in articles.items():
        for t in art.get("tables") or ():
            res_ep = EP.extract_endpoint_for_table(art, t["table_id"])
            if res_ep and res_ep.get("source") == "table_caption" and res_ep.get("endpoint"):
                ep_by_pmcid_tbl[(pmcid, t["table_id"])] = str(res_ep["endpoint"])
    for c in cands:
        key_pt = (c["pmcid"], c["table_id"])
        art_c = articles.get(c["pmcid"])
        if key_pt in ep_by_pmcid_tbl:
            c["canonical_endpoint"] = ep_by_pmcid_tbl[key_pt]
        elif c.get("canonical_endpoint"):
            # Do not keep study-level endpoint if table caption explicitly names a quantitative/tanning trait
            cap_low = ""
            if art_c is not None:
                tc = next((tt for tt in art_c.get("tables") or () if tt["table_id"] == c["table_id"]), None)
                cap_low = str((tc or {}).get("caption") or "").lower()
            if re.search(r"\b(?:psa\s+level|ng/ml|mg/dl|mmol/l|tanning|pigmentation|hair\s+color|eye\s+color|mmhg)\b", cap_low):
                c["canonical_endpoint"] = ""
            else:
                ep_norm = EP.normalize_endpoint(c["canonical_endpoint"])
                c["canonical_endpoint"] = ep_norm or ""
                if ep_norm:
                    ep_by_pmcid_tbl[key_pt] = ep_norm
    return articles, passports, cands, triage_rows, ep_by_pmcid, {
        f"{p}|{t}": v for (p, t), v in ep_by_pmcid_tbl.items()
    } | {p: v for p, v in ep_by_pmcid.items()}


def _load_v03_forbidden() -> dict[str, dict[str, set[str]]]:
    out: dict[str, dict[str, set[str]]] = {}
    for name, path in (("smoke", SMOKE_V31), ("val", VAL_V31), ("gold", GOLD_V31), ("train", TRAIN_V32)):
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        pmcids = {r["source_packet"]["document_header"]["pmcid"] for r in rows}
        rsids = {r["variant_passport"]["rsid"] for r in rows}
        comps = {r["split_component_id"] for r in rows}
        mentioned = set(rsids)
        for r in rows:
            sp = r["source_packet"]
            blob = " ".join(str(p.get("text", "")) for p in sp.get("passages", [])) + " " + " ".join(
                str(x) for t in sp.get("tables", []) for rw in t.get("rows", []) for x in rw
            )
            mentioned.update(B.RS_RE.findall(blob))
        out[name] = {"pmcids": pmcids, "rsids": rsids, "comps": comps, "mentioned": mentioned}
    return out


def _choose_anchor_sentence(
    art: Mapping[str, Any],
    rsid: str,
    passport: Mapping[str, Any],
    anchor_op: str,
    is_train: bool,
) -> tuple[str | None, str]:
    p38 = passport["placements"]["GRCh38"]
    ref, alt = p38["ref"], p38["alts"][0]
    nat_anc = B._find_strict_anchor_sentence(dict(art))
    if nat_anc:
        probe_sp = {"passages": [{"span_id": "P1", "text": nat_anc}], "tables": []}
        ctx = C.derive_anchor_context(probe_sp, passport)
        if ctx is not None and ctx.get("forward_ref") and ctx.get("forward_alt"):
            return nat_anc, "natural.anchored_palindrome"
    if not is_train:
        nc = B._CHROM_TO_GRCH38_NC.get(str(p38["chromosome"]))
        if not nc:
            return None, anchor_op
        sent = MUT.heldout_hgvs_anchor_sentence(rsid, nc, int(p38["position"]), ref, alt)
        return sent, "heldout.hgvs_anchor.v1"
    sent = B32._anchor_sentence(anchor_op, rsid, dict(passport))
    return sent, anchor_op


def _select_passages_with_term(
    art: Mapping[str, Any],
    *,
    needle: str | None = None,
    term_pat: re.Pattern[str] | None = None,
    forbid_anchor: bool = False,
    rng: random.Random | None = None,
) -> list[dict[str, str]]:
    raw = [str(p.get("text", "")).strip() for p in art.get("passages", [])]
    raw = [t for t in raw if NS._sentences(t)]
    if forbid_anchor:
        raw = [t for t in raw if not any(pat.search(t) for pat in NS._ANCHOR_PATTERNS)]
    if not raw:
        return []
    chosen: list[str] = []
    if term_pat is not None:
        t_hits = [t for t in raw if term_pat.search(t)]
        if t_hits:
            chosen.append(t_hits[0])
    if needle:
        n_hits = [t for t in raw if needle in t and t not in chosen]
        if n_hits:
            chosen.append(n_hits[0])
    for t in raw:
        if len(chosen) >= B.MAX_PASSAGES:
            break
        if t not in chosen:
            chosen.append(t)
    if rng is not None and len(chosen) > 1 and not needle and term_pat is None:
        rng.shuffle(chosen)
    out: list[dict[str, str]] = []
    for i, t in enumerate(chosen[: B.MAX_PASSAGES]):
        if len(t) > B.MAX_PASSAGE_CHARS:
            sents = NS._sentences(t)
            kept: list[str] = []
            cur = 0
            for s in sents:
                if cur + len(s) + 1 > B.MAX_PASSAGE_CHARS and kept:
                    break
                if C.count_tokens(s) <= C.MAX_PROSE_QUOTE_TOKENS or not kept:
                    kept.append(s)
                    cur += len(s) + 1
            t = " ".join(kept) if kept else t[: B.MAX_PASSAGE_CHARS]
        out.append({"span_id": f"P{i + 1}", "section": "", "text": t})
    return out


def _build_item_v04(
    item_id: str,
    comp_id: str,
    c: dict[str, Any],
    art: dict[str, Any],
    passport: dict[str, Any],
    verdict: str,
    codes: list[str],
    op: str,
    direction: str,
    endpoint: str,
    rng: random.Random,
    *,
    is_train: bool,
    idx_num: int,
    mutate: str | None = None,
    template_idx: int = 0,
    anchor_op: str | None = None,
    real_decoy_rsid: str | None = None,
    model_name: str | None = None,
    specimen_name: str | None = None,
    force_passages: list[dict[str, str]] | None = None,
    require_clean_gates: bool = False,
) -> dict[str, Any] | None:
    if not endpoint or endpoint.strip().lower() == EP.BANNED_PLACEHOLDER:
        return None
    raw_table = next((t for t in art.get("tables", []) if t["table_id"] == c["table_id"]), None)
    if raw_table is None or c["row_idx"] >= len(raw_table["rows"]):
        return None
    headers = [str(h) for h in raw_table["headers"]]
    if len(raw_table["rows"][c["row_idx"]]) != len(headers):
        return None
    table, new_ri = B._trim_table_window(raw_table, c["row_idx"], window=B.WINDOW_ROWS)
    table["table_id"] = "T1"
    if any(len(r) != len(headers) for r in table["rows"]):
        return None

    tables_out: list[dict[str, Any]] = [table]
    row = list(table["rows"][new_ri])
    row_label = str(row[0]) if row else ""
    col = c["col"]
    est, lo, hi = float(c["est"]), float(c["lo"]), float(c["hi"])
    mode, est_cell, rs_col = c["mode"], c["est_cell"], c["rs_col"]

    if force_passages is not None:
        passages = copy.deepcopy(force_passages)
    else:
        t_pat = _MODEL_PAT if model_name else (_SPEC_PAT if specimen_name else None)
        passages = _select_passages_with_term(
            art, needle=c["rsid"], term_pat=t_pat,
            forbid_anchor=(codes == ["AMBIGUOUS_ORIENTATION"]), rng=rng,
        )
        if not passages:
            passages = _select_passages_with_term(
                art, needle=None, term_pat=t_pat,
                forbid_anchor=(codes == ["AMBIGUOUS_ORIENTATION"]), rng=rng,
            )
    if not passages:
        return None
    if is_train and mutate in ("mixed_assay_sentence", "prov_variant") and len(passages) < 2:
        passages = B._select_passages(art, needle=None, forbid_anchor=False, rng=None) or passages

    prose: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    targets: dict[str, Any] = {}
    strand = None
    used_anchor_op: str | None = None

    # Held-out & train mutations
    if mutate == "header_duplicate":
        new_h, dup = MUT.duplicate_header(table["headers"])
        table["headers"] = new_h
        cells = [{"source_id": "T1", "row_label": C.HEADER_ROW_SENTINEL, "col_header": dup}]
    elif mutate == "heldout_missing_decisive_col":
        if not row_label.strip():
            return None
        table, rl_m, ch_m, _tok = MUT.heldout_missing_decisive_col_defect(table, new_ri, col, rng)
        tables_out[0] = table
        if not rl_m.strip() or not ch_m.strip():
            return None
        cells = [{"source_id": "T1", "row_label": rl_m, "col_header": ch_m}]
    elif mutate == "heldout_shifted_col":
        if len(table["headers"]) < 3 or not row_label.strip():
            return None
        try:
            table, rl_s, ch_s, cv_s = MUT.heldout_shifted_col_defect(table, new_ri, col)
        except ValueError:
            return None
        tables_out[0] = table
        if not rl_s.strip() or not ch_s.strip() or not cv_s.strip():
            return None
        cells = [{"source_id": "T1", "row_label": rl_s, "col_header": ch_s}]
    elif mutate == "header_typo":
        table, dup = MUT.train_header_typo_defect(table, rng)
        tables_out[0] = table
        cells = [{"source_id": "T1", "row_label": C.HEADER_ROW_SENTINEL, "col_header": dup}]
    elif mutate == "repeated_col_label":
        table, dup = MUT.train_repeated_col_label_defect(table, rng)
        tables_out[0] = table
        cells = [{"source_id": "T1", "row_label": C.HEADER_ROW_SENTINEL, "col_header": dup}]
    elif mutate == "shifted_col_alignment":
        if len(table["headers"]) < 3 or not row_label.strip():
            return None
        try:
            table, rl_s, ch_s, cv_s = MUT.train_shifted_col_alignment_defect(table, new_ri, col)
        except ValueError:
            return None
        tables_out[0] = table
        if not rl_s.strip() or not ch_s.strip() or not cv_s.strip():
            return None
        cells = [{"source_id": "T1", "row_label": rl_s, "col_header": ch_s}]
    elif mutate == "missing_decisive_col":
        if not row_label.strip():
            return None
        table, rl_m, ch_m, _tok = MUT.train_missing_decisive_col_defect(table, new_ri, col, rng)
        tables_out[0] = table
        if not rl_m.strip() or not ch_m.strip():
            return None
        cells = [{"source_id": "T1", "row_label": rl_m, "col_header": ch_m}]
    elif mutate == "estimate_outside_ci":
        new_est = MUT.estimate_outside_ci(lo, hi)
        if mode == "combined":
            mm = NS._OR_CI_RE.match(row[est_cell].strip())
            if not mm:
                return None
            row[est_cell] = f"{new_est:g} ({mm.group(2)}–{mm.group(3)})"
        else:
            row[est_cell] = f"{new_est:g}"
        table["rows"][new_ri] = row
        cells = [{"source_id": "T1", "row_label": str(row[0]), "col_header": col}]
        targets = {
            "point_estimate": {"expected": new_est, "tol": 0.01},
            "ci_low": {"expected": lo, "tol": 0.01},
            "ci_high": {"expected": hi, "tol": 0.01},
        }
    elif mutate == "heldout_subgroup_sum_mismatch":
        t2, _rl_s, tot_col, printed_t, recomputed_t = MUT.heldout_subgroup_sum_mismatch_defect(
            {"table_id": "T2", "headers": table["headers"], "rows": [[c["rsid"]] + row[1:]]},
            0, rng,
        )
        t2["table_id"] = "T2"
        tables_out.append(t2)
        cells = [{"source_id": "T2", "row_label": c["rsid"], "col_header": tot_col}]
        targets = {
            "printed_total": {"expected": printed_t, "tol": 0.01},
            "recomputed_total": {"expected": recomputed_t, "tol": 0.01},
        }
    elif mutate == "heldout_nonpositive_se":
        if len(table["headers"]) > 10 or not _table_has_unique_rsid(table, c["rsid"]):
            return None
        table, rl_se, col_se, bad_se = MUT.heldout_nonpositive_se_defect(table, new_ri, rng)
        tables_out[0] = table
        cells = [{"source_id": "T1", "row_label": rl_se, "col_header": col_se}]
        targets = {"point_estimate": {"expected": est, "tol": 0.01}}
    elif mutate == "cell_drift":
        new_est = MUT.train_cell_drift(est, lo, hi, rng)
        if mode == "combined":
            mm = NS._OR_CI_RE.match(row[est_cell].strip())
            if not mm:
                return None
            row[est_cell] = f"{new_est:g} ({mm.group(2)}–{mm.group(3)})"
        else:
            row[est_cell] = f"{new_est:g}"
        table["rows"][new_ri] = row
        cells = [{"source_id": "T1", "row_label": str(row[0]), "col_header": col}]
        targets = {
            "point_estimate": {"expected": new_est, "tol": 0.01},
            "ci_low": {"expected": lo, "tol": 0.01},
            "ci_high": {"expected": hi, "tol": 0.01},
        }
    elif mutate == "rsid_relabel_real":
        if not real_decoy_rsid:
            return None
        if not _row_matches_passport_coord(table["headers"], row, passport):
            return None
        row[rs_col] = B.RS_RE.sub(real_decoy_rsid, row[rs_col], count=1)
        table["rows"][new_ri] = row
        cells = [{"source_id": "T1", "row_label": str(row[0]), "col_header": col}]
    elif mutate == "wrong_alt_allele":
        res_wa = MUT.heldout_wrong_alt_allele_defect(table, new_ri, passport, rng)
        if res_wa is None:
            return None
        table, rl_wa, ch_wa, _nv_wa = res_wa
        tables_out[0] = table
        cells = [{"source_id": "T1", "row_label": rl_wa, "col_header": ch_wa}]
    elif mutate == "sv_conflation":
        res_sv = MUT.heldout_sv_conflation_defect(table, new_ri, rng)
        if res_sv is None:
            return None
        table, rl_sv, ch_sv, _nv_sv = res_sv
        tables_out[0] = table
        cells = [{"source_id": "T1", "row_label": rl_sv, "col_header": ch_sv}]
    elif mutate == "rsid_relabel_404":
        has_coord = _row_matches_passport_coord(table["headers"], row, passport)
        has_prose = any(c["rsid"] in str(p.get("text") or "") for p in passages)
        if not (has_coord or has_prose):
            return None
        decoy = f"rs{9000000 + idx_num}"
        row[rs_col] = B.RS_RE.sub(decoy, row[rs_col], count=1)
        table["rows"][new_ri] = row
        cells = [{"source_id": "T1", "row_label": str(row[0]), "col_header": col}]
    elif mutate == "aliased_rsid":
        decoy = MUT.train_mismatch_rsid(c["rsid"], passport.get("aliases", []), idx_num)
        row[rs_col] = B.RS_RE.sub(decoy, row[rs_col], count=1)
        table["rows"][new_ri] = row
        cells = [{"source_id": "T1", "row_label": str(row[0]), "col_header": col}]
    elif mutate == "arm_pooling_sentence":
        sentence = MUT.arm_pooling_sentences(c["rsid"])[template_idx % 4]
        passages, sid = MUT.splice_sentence_randomized(passages, sentence, rng, max_passage_chars=B.MAX_PASSAGE_CHARS)
        prose = [{"source_id": sid, "spans": [sentence]}]
    elif mutate == "mixed_assay_sentence":
        sentence = MUT.train_design_confounding_sentence(c["rsid"], rng)
        passages, sid = MUT.splice_sentence_randomized(passages, sentence, rng, max_passage_chars=B.MAX_PASSAGE_CHARS)
        prose = [{"source_id": sid, "spans": [sentence]}]
    elif mutate == "thesis_cover":
        sentence = MUT.thesis_cover_sentence(c["rsid"], template_idx=template_idx)
        passages, sid = MUT.splice_sentence_randomized(passages, sentence, rng, max_passage_chars=B.MAX_PASSAGE_CHARS)
        prose = [{"source_id": sid, "spans": [sentence]}]
    elif mutate == "prov_variant":
        sentence = MUT.train_provenance_variant(c["rsid"], op, rng)
        passages, sid = MUT.splice_sentence_randomized(passages, sentence, rng, max_passage_chars=B.MAX_PASSAGE_CHARS)
        prose = [{"source_id": sid, "spans": [sentence]}]
    else:
        if verdict != "NOT_ENOUGH_INFO":
            cells = [{"source_id": "T1", "row_label": row_label, "col_header": col}]
            targets = {
                "point_estimate": {"expected": est, "tol": 0.01},
                "ci_low": {"expected": lo, "tol": 0.01},
                "ci_high": {"expected": hi, "tol": 0.01},
            }

    if codes == ["AMBIGUOUS_ORIENTATION"]:
        if not passport.get("palindromic"):
            return None
        strand = {"orientation_status": "AMBIGUOUS_ORIENTATION", "mapped_forward_allele": None}

    fwd = passport["forward_alleles"]
    if verdict in ("SUPPORTS", "REFUTES"):
        if passport.get("palindromic") and not anchor_op:
            return None
        if not (lo > 1.0 or hi < 1.0):
            return None
        ea = parse_effect_allele_v04(c["pmcid"], headers, table["rows"][new_ri], passport)
        if ea not in fwd:
            return None
        if passport.get("palindromic") and anchor_op:
            anc_sent, used_anchor_op = _choose_anchor_sentence(art, c["rsid"], passport, anchor_op, is_train)
            if not anc_sent:
                return None
            if not any(pat.search(anc_sent) for pat in B._STRICT_ANCHOR_RES):
                return None
            passages, anc_sid = MUT.splice_sentence_randomized(passages, anc_sent, rng, max_passage_chars=B.MAX_PASSAGE_CHARS)
            prose = [{"source_id": anc_sid, "spans": [anc_sent]}]
            strand = {"orientation_status": "FORWARD_MATCH", "mapped_forward_allele": ea}
            if is_train and verdict == "SUPPORTS" and used_anchor_op in REG.TRAIN_OPERATORS:
                op = used_anchor_op
        oa = fwd[1] if ea == fwd[0] else fwd[0]
        inc_allele = ea if est > 1.0 else oa
        dec_allele = oa if inc_allele == ea else ea
        if verdict == "SUPPORTS":
            allele = inc_allele if direction == "increases" else dec_allele
        else:
            allele = dec_allele if direction == "increases" else inc_allele
        other = fwd[1] if allele == fwd[0] else fwd[0]
        claim = _claim_dict_v04(
            c["rsid"], allele, other, direction, endpoint,
            is_train=is_train, template_idx=template_idx,
            model_name=model_name, specimen_name=specimen_name,
        )
    elif verdict == "NOT_ENOUGH_INFO":
        # Hard present-variant NEI: anchor palindromes so Step 2 never overrides Step 3!
        if passport.get("palindromic"):
            anc_sent, used_anchor_op = _choose_anchor_sentence(
                art, c["rsid"], passport, anchor_op or ("train.spdi_anchor.v1" if is_train else "heldout.hgvs_anchor.v1"), is_train
            )
            if not anc_sent:
                return None
            passages, _anc_sid = MUT.splice_sentence_randomized(passages, anc_sent, rng, max_passage_chars=B.MAX_PASSAGE_CHARS)
        allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        claim = _claim_dict_v04(
            c["rsid"], allele, other, direction, endpoint,
            is_train=is_train, template_idx=template_idx,
            model_name=model_name, specimen_name=specimen_name,
        )
    else:
        allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        claim = _claim_dict_v04(
            c["rsid"], allele, other, direction, endpoint,
            is_train=is_train, template_idx=template_idx,
            model_name=model_name, specimen_name=specimen_name,
        )

    passages = [{"span_id": f"P{i + 1}", "section": "", "text": str(p.get("text", ""))} for i, p in enumerate(passages)]
    sp_out = B._source_packet(art, passages, tables_out)
    if mutate == "expected_id_mismatch":
        sp_out, _fake_id = MUT.heldout_expected_id_mismatch(sp_out, idx_num)
    elif mutate == "corrigendum_title":
        try:
            sp_out, _new_title = MUT.heldout_corrigendum_title(sp_out, template_idx)
        except ValueError:
            return None

    item: dict[str, Any] = {
        "schema_version": SCHEMA_V04,
        "item_id": item_id,
        "split_component_id": comp_id,
        "mutation_operator": op,
        "variant_passport": passport,
        "candidate_claim": claim,
        "source_packet": sp_out,
        "audit_spec": B._neutral_spec(),
        "gold": B._gold(verdict, codes, prose=prose, cells=cells, targets=targets, strand=strand),
    }
    if used_anchor_op:
        item["anchor_operator"] = used_anchor_op
    if mutate == "rsid_relabel_real" and real_decoy_rsid:
        item["relabel_decoy_rsid"] = real_decoy_rsid
    _attach_anchor_context(item)

    if not B._fit_prompt_budget(item):
        return None
    try:
        C.validate_dataset_item(item)
    except Exception:
        return None

    # Verify deterministic gate alignment where required
    if require_clean_gates:
        rep = audit_item(item)
        if rep.hard_defects:
            return None
        if any(r in rep.advisory_flags for r in OQ.QUARANTINE_RULES):
            return None
        if verdict == "NOT_ENOUGH_INFO" and rep.absent_variant:
            return None
    if passport.get("palindromic") and verdict in ("SUPPORTS", "REFUTES"):
        if "anchor_context" not in item:
            return None
    if codes == ["AMBIGUOUS_ORIENTATION"]:
        if _is_case_only_or_biomarker_table(raw_table):
            return None
        rep = audit_item(item)
        if rep.hard_defects != ("AMBIGUOUS_ORIENTATION",):
            return None
        if any(f.code == "VARIANT_IDENTITY_MISMATCH" and f.severity == "hard" for f in rep.identity.findings):
            return None
    if mutate in ("heldout_missing_decisive_col", "heldout_shifted_col"):
        rep = audit_item(item)
        if rep.hard_defects != ("TABLE_DEFECT",):
            return None
    if mutate in ("heldout_subgroup_sum_mismatch", "heldout_nonpositive_se", "estimate_outside_ci"):
        rep = audit_item(item)
        if rep.hard_defects != ("DATA_INCONSISTENCY",):
            return None
    if codes == ["PROVENANCE_UNVERIFIED"]:
        rep = audit_item(item)
        if rep.hard_defects != ("PROVENANCE_UNVERIFIED",):
            return None
    if verdict in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO") and _is_mr_or_unvetted(art):
        return None
    if verdict in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO") and _is_case_only_or_biomarker_table(raw_table):
        return None
    if verdict in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO") and _has_pipe_endpoint_conflict(col, endpoint, headers):
        return None
    if verdict in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO") and _has_mixed_allele_convention(headers, col):
        return None
    if verdict in ("SUPPORTS", "REFUTES") and SB.PRIOR_OR_PUBLISHED_HDR_RE.search(col):
        return None
    if verdict in ("SUPPORTS", "REFUTES") and SB.GENOTYPE_CONTRAST_OR_RE.search(col):
        return None
    if verdict in ("SUPPORTS", "REFUTES") and _has_duplicate_or_across_alleles(raw_table, c["row_idx"], c["rsid"], est_cell, est):
        return None
    if mutate in ("rsid_relabel_real", "wrong_alt_allele", "sv_conflation"):
        rep = audit_item(item)
        if rep.hard_defects != ("VARIANT_IDENTITY_MISMATCH",):
            return None
    if mutate == "rsid_relabel_404":
        rep = audit_item(item)
        is_ok = (
            rep.hard_defects == ("VARIANT_IDENTITY_MISMATCH",)
            or any(f.rule == "prose_present_table_absent" for f in rep.identity.findings)
        )
        if not is_ok:
            return None
    if mutate == "rsid_relabel_real":
        # Verify decoy rsID differs in chromosome and is NOT in aliases
        pass
    return item


def _try_natural_table_defect(
    item_id: str,
    comp_id: str,
    art: dict[str, Any],
    endpoint: str,
    passports: dict[str, dict[str, Any]],
    forbidden_rs: set[str],
    used_keys: set[tuple[str, str]],
    direction: str,
    rng: random.Random,
    *,
    is_train: bool,
    template_idx: int = 0,
) -> dict[str, Any] | None:
    """Promote a verified unambiguous natural TABLE_DEFECT (duplicate non-P-value header)."""
    if not endpoint:
        return None
    for tbl in art.get("tables", []):
        headers = [str(h) for h in tbl.get("headers", [])]
        rows = tbl.get("rows", [])
        if not headers or not rows or any(len(r) != len(headers) for r in rows):
            continue
        cap_hdr = str(tbl.get("caption") or "") + " " + " ".join(headers)
        if _PRIMER_RE.search(cap_hdr) or _INTERACT_RE.search(cap_hdr) or _BASELINE_TBL_RE.search(cap_hdr):
            continue
        if _is_case_only_or_biomarker_table(tbl):
            continue
        if not _table_has_assoc_effect_and_ci(tbl):
            continue
        dups = _dup_headers(headers)
        if not dups:
            continue
        # Reject JATS colspan count/(%) repeats and multi-stratum panel subheader repeats!
        good_dups = [
            d for d in dups
            if d.strip().lower() not in ("p", "p-value", "pvalue", "p value", "p_value", "or", "95% ci", "ci", "n", "%", "—", "-", "")
            and not _is_jats_colspan_or_multistratum_dup(tbl, d)
        ]
        if not good_dups:
            continue
        dup = good_dups[0]
        # Target rsID MUST be explicitly present in a row of this table!
        rs_hits = [r for r in B.RS_RE.findall(" ".join(str(x) for rw in rows for x in rw)) if r in passports and r not in forbidden_rs]
        if not rs_hits:
            continue
        rsid = next((r for r in rs_hits if (art["pmcid"], r) not in used_keys), None)
        if rsid is None:
            continue
        t_ri = next((ri for ri, rw in enumerate(rows) if rsid in " ".join(str(x) for x in rw)), 0)
        t_trim, _ = B._trim_table_window(tbl, t_ri, window=B.WINDOW_ROWS)
        t_trim["table_id"] = "T1"
        passages = B._select_passages(art, needle=rsid, rng=None) or B._select_passages(art, rng=None)
        if not passages:
            continue
        pp = passports[rsid]
        fwd = pp["forward_alleles"]
        allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        it: dict[str, Any] = {
            "schema_version": SCHEMA_V04,
            "item_id": item_id,
            "split_component_id": comp_id,
            "mutation_operator": "natural.duplicate_header",
            "variant_passport": pp,
            "candidate_claim": _claim_dict_v04(rsid, allele, other, direction, endpoint, is_train=is_train, template_idx=template_idx),
            "source_packet": B._source_packet(art, [{"span_id": f"P{i + 1}", "section": "", "text": str(p.get("text", ""))} for i, p in enumerate(passages)], [t_trim]),
            "audit_spec": B._neutral_spec(),
            "gold": B._gold("HALT_DEFECT", ["TABLE_DEFECT"], cells=[{"source_id": "T1", "row_label": C.HEADER_ROW_SENTINEL, "col_header": dup}]),
        }
        _attach_anchor_context(it)
        if not B._fit_prompt_budget(it):
            continue
        try:
            C.validate_dataset_item(it)
        except Exception:
            continue
        rep = audit_item(it)
        if rep.hard_defects == ("TABLE_DEFECT",):
            used_keys.add((art["pmcid"], rsid))
            return it
    return None


def _try_natural_data_defect(
    item_id: str,
    comp_id: str,
    art: dict[str, Any],
    endpoint: str,
    passports: dict[str, dict[str, Any]],
    forbidden_rs: set[str],
    used_keys: set[tuple[str, str]],
    direction: str,
    rng: random.Random,
    *,
    is_train: bool,
    template_idx: int = 0,
) -> dict[str, Any] | None:
    """Promote a verified natural DATA_INCONSISTENCY row (estimate_outside_ci / subgroup_sum_mismatch / nonpositive_se)."""
    if not endpoint:
        return None
    for tbl in art.get("tables", []):
        headers = [str(h) for h in tbl.get("headers", [])]
        rows = tbl.get("rows", [])
        if not headers or not rows or SB._header_dups(headers) or any(len(r) != len(headers) for r in rows):
            continue
        # Single-defect purity (Fix 5): no blank headers, association+CI table, not case-only/baseline/biomarker,
        # and explicit unambiguous allele column so TABLE_DEFECT does NOT co-fire!
        if any(not str(h).strip() for h in headers):
            continue
        cap_hdr = str(tbl.get("caption") or "") + " " + " ".join(headers)
        if _PRIMER_RE.search(cap_hdr) or _INTERACT_RE.search(cap_hdr) or _BASELINE_TBL_RE.search(cap_hdr):
            continue
        if _is_case_only_or_biomarker_table(tbl):
            continue
        if not _table_has_assoc_effect_and_ci(tbl) or not _has_explicit_allele_column(headers):
            continue
        for ri, rw in enumerate(rows):
            hits = [r for r in B.RS_RE.findall(" ".join(str(x) for x in rw)) if r in passports and r not in forbidden_rs]
            if not hits:
                continue
            rsid = hits[0]
            if (art["pmcid"], rsid) in used_keys:
                continue
            t_trim, new_ri = B._trim_table_window(tbl, ri, window=B.WINDOW_ROWS)
            t_trim["table_id"] = "T1"
            passages = B._select_passages(art, needle=rsid, rng=None) or B._select_passages(art, rng=None)
            if not passages:
                continue
            pp = passports[rsid]
            fwd = pp["forward_alleles"]
            allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
            probe: dict[str, Any] = {
                "variant_passport": pp,
                "source_packet": B._source_packet(art, passages, [t_trim]),
                "audit_spec": B._neutral_spec(),
            }
            rep = audit_item(probe)
            if rep.hard_defects != ("DATA_INCONSISTENCY",):
                continue
            math_hard = [f for f in rep.math_checks.findings if f.severity == "hard" and f.code == "DATA_INCONSISTENCY"]
            if not math_hard:
                continue
            f0 = math_hard[0]
            ev = f0.evidence or {}
            rl = str(ev.get("row_label") or t_trim["rows"][new_ri][0])
            ch = str(ev.get("col_header") or ("Total" if "printed_total" in ev else ""))
            if not rl or not ch:
                continue
            targets: dict[str, Any] = {}
            if "est" in ev and "lo" in ev and "hi" in ev:
                targets = {
                    "point_estimate": {"expected": float(ev["est"]), "tol": 0.01},
                    "ci_low": {"expected": float(ev["lo"]), "tol": 0.01},
                    "ci_high": {"expected": float(ev["hi"]), "tol": 0.01},
                }
            elif "printed_total" in ev and "recomputed_total" in ev:
                targets = {
                    "printed_total": {"expected": float(ev["printed_total"]), "tol": 0.01},
                    "recomputed_total": {"expected": float(ev["recomputed_total"]), "tol": 0.01},
                }
            elif "est" in ev:
                targets = {"point_estimate": {"expected": float(ev["est"]), "tol": 0.01}}
            op_name = f"natural.{f0.rule}"
            it: dict[str, Any] = {
                "schema_version": SCHEMA_V04,
                "item_id": item_id,
                "split_component_id": comp_id,
                "mutation_operator": op_name,
                "variant_passport": pp,
                "candidate_claim": _claim_dict_v04(rsid, allele, other, direction, endpoint, is_train=is_train, template_idx=template_idx),
                "source_packet": B._source_packet(art, [{"span_id": f"P{i + 1}", "section": "", "text": str(p.get("text", ""))} for i, p in enumerate(passages)], [t_trim]),
                "audit_spec": B._neutral_spec(),
                "gold": B._gold("HALT_DEFECT", ["DATA_INCONSISTENCY"], cells=[{"source_id": "T1", "row_label": rl, "col_header": ch}], targets=targets),
            }
            _attach_anchor_context(it)
            if not B._fit_prompt_budget(it):
                continue
            try:
                C.validate_dataset_item(it)
            except Exception:
                continue
            used_keys.add((art["pmcid"], rsid))
            return it
    return None


def _try_natural_prov(
    item_id: str,
    comp_id: str,
    art: dict[str, Any],
    endpoint: str,
    passports: dict[str, dict[str, Any]],
    forbidden_rs: set[str],
    used_keys: set[tuple[str, str]],
    direction: str,
    rng: random.Random,
    *,
    is_train: bool,
    template_idx: int = 0,
) -> dict[str, Any] | None:
    if not endpoint or not art.get("tables"):
        return None
    text_all = " ".join(str(p.get("text", "")) for p in art.get("passages", []))
    chosen_tbl = None
    chosen_ri = 0
    rsid = None
    for tbl in art.get("tables", []):
        rows, headers = tbl.get("rows", []), tbl.get("headers", [])
        if not rows or any(len(rr) != len(headers) for rr in rows):
            continue
        for ri, row in enumerate(rows):
            hits = [r for r in B.RS_RE.findall(" ".join(str(x) for x in row)) if r in passports and r not in forbidden_rs and (art["pmcid"], r) not in used_keys]
            if hits:
                chosen_tbl, chosen_ri, rsid = tbl, ri, hits[0]
                break
        if chosen_tbl is not None:
            break
    if chosen_tbl is None:
        rs_hits_p = [r for r in B.RS_RE.findall(text_all) if r in passports and r not in forbidden_rs and (art["pmcid"], r) not in used_keys]
        if rs_hits_p:
            for tbl in art.get("tables", []):
                if tbl.get("rows") and all(len(rr) == len(tbl["headers"]) for rr in tbl["rows"]):
                    chosen_tbl, chosen_ri, rsid = tbl, 0, rs_hits_p[0]
                    break
    if chosen_tbl is None or rsid is None:
        return None
    crit_sent = crit_sid = None
    passages = B._select_passages(art, needle=rsid if rsid in text_all else None, rng=None)
    title = str(art.get("title", "")).strip()
    if title and B32._TRIG_PROV_V32.search(title) and C.MIN_PROSE_QUOTE_TOKENS <= C.count_tokens(title) <= C.MAX_PROSE_QUOTE_TOKENS:
        passages, crit_sid = MUT.splice_sentence_randomized(passages, title, rng, max_passage_chars=B.MAX_PASSAGE_CHARS)
        crit_sent = title
    if not crit_sent:
        for p_raw in art.get("passages", []):
            for s in NS._sentences(str(p_raw.get("text", ""))):
                if B32._TRIG_PROV_V32.search(s) and C.MIN_PROSE_QUOTE_TOKENS <= C.count_tokens(s) <= C.MAX_PROSE_QUOTE_TOKENS:
                    passages = B._select_passages(art, needle=s, rng=None)
                    for p in passages:
                        if C.normalize_text(s) in C.normalize_text(p["text"]):
                            crit_sent, crit_sid = s, p["span_id"]
                            break
                if crit_sent:
                    break
            if crit_sent:
                break
    if not crit_sent:
        return None
    table, _ = B._trim_table_window(chosen_tbl, chosen_ri, window=B.WINDOW_ROWS)
    table["table_id"] = "T1"
    pp = passports[rsid]
    fwd = pp["forward_alleles"]
    allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
    it: dict[str, Any] = {
        "schema_version": SCHEMA_V04,
        "item_id": item_id,
        "split_component_id": comp_id,
        "mutation_operator": "natural.retracted_or_corrigendum_primary",
        "variant_passport": pp,
        "candidate_claim": _claim_dict_v04(rsid, allele, other, direction, endpoint, is_train=is_train, template_idx=template_idx),
        "source_packet": B._source_packet(art, [{"span_id": f"P{i + 1}", "section": "", "text": str(p.get("text", ""))} for i, p in enumerate(passages)], [table]),
        "audit_spec": B._neutral_spec(),
        "gold": B._gold("HALT_DEFECT", ["PROVENANCE_UNVERIFIED"], prose=[{"source_id": crit_sid, "spans": [crit_sent]}]),
    }
    _attach_anchor_context(it)
    if not B._fit_prompt_budget(it):
        return None
    try:
        C.validate_dataset_item(it)
    except Exception:
        return None
    if audit_item(it).hard_defects != ("PROVENANCE_UNVERIFIED",):
        return None
    used_keys.add((art["pmcid"], rsid))
    return it


def _build_split_v04(
    split_name: str,
    p_cands: list[dict[str, Any]],
    p_arts: list[dict[str, Any]],
    p_prov: list[dict[str, Any]],
    nei_absent_passports: list[dict[str, Any]],
    real_decoy_pool: list[dict[str, Any]],
    articles: dict[str, dict[str, Any]],
    passports: dict[str, dict[str, Any]],
    comp_of_pmcid: dict[str, str],
    ep_lookup: dict[str, str],
    forbidden_rs: set[str],
    rng: random.Random,
    *,
    per_code_target: int,
    is_train: bool,
    allow_contrastive_reuse: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sr_target = 3 * per_code_target
    half_nei = sr_target // 2
    assert sr_target % 2 == 0
    pal_sr_target = round(sr_target / 6)  # 51 for train, 5 for val, 10 for gold
    # Option (B): 100% wrong_endpoint for hard_present_NEI (eliminates all spurious specimen/model qualifiers!)
    want_wrong_ms = 0
    want_wrong_ep = half_nei

    def _ep_for(pmcid: str, table_id: str | None = None, cand: dict[str, Any] | None = None) -> str | None:
        if cand and cand.get("canonical_endpoint"):
            return str(cand["canonical_endpoint"])
        if table_id and f"{pmcid}|{table_id}" in ep_lookup:
            return ep_lookup[f"{pmcid}|{table_id}"]
        return ep_lookup.get(pmcid)

    # Classify usable candidates strictly excluding OR-mismatch, EAF-gnomAD, prior/published,
    # genotype-contrast het/hom, case-only/biomarker, and duplicate-OR-across-alleles rows!
    sr_inc_pool: list[dict[str, Any]] = []
    sr_dec_pool: list[dict[str, Any]] = []
    sr_pal_pool: list[dict[str, Any]] = []
    sr_model_pool: list[tuple[dict[str, Any], str, list[dict[str, str]]]] = []
    sr_spec_pool: list[tuple[dict[str, Any], str, list[dict[str, str]]]] = []
    pal_halt_pool: list[dict[str, Any]] = []
    other_pool: list[dict[str, Any]] = []
    filter_counts: Counter[str] = Counter()

    for c_raw in p_cands:
        pmcid, rsid = c_raw["pmcid"], c_raw["rsid"]
        if rsid not in passports or rsid in forbidden_rs or pmcid not in comp_of_pmcid:
            continue
        ep = _ep_for(pmcid, c_raw["table_id"], c_raw)
        if not ep:
            continue
        pp = passports[rsid]
        art = articles[pmcid]
        t = next((x for x in art.get("tables", []) if x["table_id"] == c_raw["table_id"]), None)
        if t is None or c_raw["row_idx"] >= len(t["rows"]) or len(t["rows"][c_raw["row_idx"]]) != len(t["headers"]):
            continue
        row_raw = [str(x) for x in t["rows"][c_raw["row_idx"]]]
        # Fix 1: re-extract OR/CI directly from parsed XML (never trust stale prior/published col from cache!)
        re_or = _reextract_allelic_or_from_row(t["headers"], row_raw)
        if re_or is None:
            old_col = str(c_raw.get("col") or "")
            if SB.PRIOR_OR_PUBLISHED_HDR_RE.search(old_col) or SB.GENOTYPE_CONTRAST_OR_RE.search(old_col):
                filter_counts["prior_or_het_hom_dropped"] += 1
            continue
        if str(c_raw.get("col") or "") != re_or["col"] or abs(float(c_raw.get("est", 0.0)) - re_or["est"]) > 1e-6:
            filter_counts["or_reextracted_from_xml"] += 1
        c = {**c_raw, **re_or}

        mr_or_unv = _is_mr_or_unvetted(art)
        case_bio = _is_case_only_or_biomarker_table(t)
        if case_bio:
            filter_counts["case_only_or_biomarker_skipped"] += 1
        col_c = str(c["col"])
        pipe_conflict = _has_pipe_endpoint_conflict(col_c, ep, t["headers"])
        mixed_al = _has_mixed_allele_convention(t["headers"], col_c)
        dup_or_al = _has_duplicate_or_across_alleles(t, c["row_idx"], rsid, c["est_cell"], float(c["est"]))
        if dup_or_al:
            filter_counts["dup_or_across_alleles_skipped"] += 1
        clean_ok = (
            not mr_or_unv
            and not case_bio
            and not pipe_conflict
            and not mixed_al
            and not dup_or_al
            and c.get("ci_excludes_one")
            and not c.get("or_mismatch_quarantined")
            and not c.get("hard_math_defect")
        )
        ea = parse_effect_allele_v04(pmcid, t["headers"], row_raw, pp) if clean_ok else None
        if ea is not None:
            # Fix 2: deterministic EAF-vs-gnomAD inversion quarantine!
            eaf_hits = OQ.check_eaf_gnomad_mismatch(c, art, pp, ea)
            if eaf_hits:
                filter_counts["eaf_gnomad_quarantined"] += 1
                ea = None
        if ea is not None and not pp.get("palindromic"):
            # Pre-verify clean math/table + no OR mismatch on unlocked EA/OA rows too!
            q_recs, has_hard = OQ.check_candidate_or_mismatch(c, art, pp)
            if q_recs or has_hard:
                filter_counts["or_math_quarantined"] += 1
                ea = None
        if pp.get("palindromic"):
            if ea is not None:
                q_recs, has_hard = OQ.check_candidate_or_mismatch(c, art, pp)
                if not q_recs and not has_hard:
                    sr_pal_pool.append(c)
            if not mr_or_unv and not case_bio:
                pal_halt_pool.append(c)
            continue
        if ea is not None:
            (sr_inc_pool if float(c["est"]) > 1.0 else sr_dec_pool).append(c)
        elif not mr_or_unv:
            other_pool.append(c)

    for arr in (sr_inc_pool, sr_dec_pool, sr_pal_pool, sr_model_pool, sr_spec_pool, pal_halt_pool, other_pool):
        rng.shuffle(arr)

    used_keys: set[tuple[str, str]] = set()
    used_decoy_rs: set[str] = set()
    seq_id = 0
    tmpl_cursor: Counter[tuple[str, str]] = Counter()

    def next_id() -> str:
        nonlocal seq_id
        iid = f"{split_name}-v04-{seq_id:04d}"
        seq_id += 1
        return iid

    def next_tidx(verdict: str, direction: str) -> int:
        val = tmpl_cursor[(verdict, direction)]
        tmpl_cursor[(verdict, direction)] += 1
        return val

    def take_unique(pool: list[dict[str, Any]]) -> dict[str, Any] | None:
        while pool:
            c = pool.pop(0)
            k = (c["pmcid"], c["rsid"])
            if k not in used_keys:
                used_keys.add(k)
                return c
        return None

    def pick_real_decoy(target_pp: Mapping[str, Any]) -> str | None:
        t_chr = str(target_pp["placements"]["GRCh38"]["chromosome"])
        banned = {target_pp["rsid"], *(target_pp.get("aliases") or [])}
        for d_pp in real_decoy_pool:
            dr = d_pp["rsid"]
            if dr in banned or dr in used_decoy_rs:
                continue
            if str(d_pp["placements"]["GRCh38"]["chromosome"]) == t_chr:
                continue
            if not (RAW / "cache" / "refsnp" / f"{dr}.json").exists():
                continue
            used_decoy_rs.add(dr)
            return dr
        return None

    # Reserve unique unanchored palindromes for AMBIGUOUS_ORIENTATION first
    seen_pal_sr: set[tuple[str, str]] = set()
    uniq_sr_pal: list[dict[str, Any]] = []
    for c in sr_pal_pool:
        k = (c["pmcid"], c["rsid"])
        if k not in seen_pal_sr:
            seen_pal_sr.add(k)
            uniq_sr_pal.append(c)

    # Reserve model/specimen candidates cleanly for EXACT 1:4 marginal rate-matching!
    # Every claimed token t in {serum, plasma, dominant, recessive, additive} appears with the
    # exact same rate in HARD_NEI as in SR (4x as many true-t SR items as swapped-to-t HARD_NEI items)
    # so source_redacted binary HARD_NEI vs SR sits dead flat at 50% chance floor.
    def _dedup_ms(pool: list[tuple[dict[str, Any], str, list[dict[str, str]]]]) -> list[tuple[dict[str, Any], str, list[dict[str, str]]]]:
        seen: set[tuple[str, str]] = set()
        out = []
        for entry in pool:
            k = (entry[0]["pmcid"], entry[0]["rsid"])
            if k not in seen:
                seen.add(k)
                out.append(entry)
        return out

    uniq_models = _dedup_ms(sr_model_pool)
    uniq_specs = _dedup_ms(sr_spec_pool)
    by_true_model: dict[str, list[tuple[dict[str, Any], str, list[dict[str, str]]]]] = defaultdict(list)
    for entry in uniq_models:
        by_true_model[entry[1]].append(entry)
    by_true_spec: dict[str, list[tuple[dict[str, Any], str, list[dict[str, str]]]]] = defaultdict(list)
    for entry in uniq_specs:
        by_true_spec[entry[1]].append(entry)

    # Plan balanced symmetric swaps (serum<->plasma, dominant<->additive, recessive<->additive)
    # strictly subject to having 4x true SR items of each claimed token!
    # Reserve palindromic SR keys first so we never steal them for wrong_model/specimen.
    pal_reserved_keys = {(c["pmcid"], c["rsid"]) for c in uniq_sr_pal}
    ms_used: set[tuple[str, str]] = set(pal_reserved_keys)

    def _avail(lst: list[tuple[dict[str, Any], str, list[dict[str, str]]]]) -> list[tuple[dict[str, Any], str, list[dict[str, str]]]]:
        return [e for e in lst if (e[0]["pmcid"], e[0]["rsid"]) not in ms_used]

    nei_model_plan: list[tuple[dict[str, Any], str, str, list[dict[str, str]]]] = []  # (c, true_m, claimed_m, pass)
    sr_model_cands: list[tuple[dict[str, Any], str, list[dict[str, str]]]] = []
    nei_spec_plan: list[tuple[dict[str, Any], str, str, list[dict[str, str]]]] = []
    sr_spec_cands: list[tuple[dict[str, Any], str, list[dict[str, str]]]] = []

    # 1) Symmetric serum <-> plasma pairs (1 NEI claiming B [from true A] + 1 NEI claiming A [from true B]
    #    + 4 true A in SR + 4 true B in SR => requires 5 true A + 5 true B per k_s!)
    av_ser = _avail(by_true_spec.get("serum", []))
    av_pla = _avail(by_true_spec.get("plasma", []))
    max_ks = min(len(av_ser) // 5, len(av_pla) // 5, max(1, want_wrong_ms // 2))
    # Leave room for wrong_model if available (or allow serum/plasma to carry full ~27% when rare models are scarce)
    for _ in range(max_ks):
        if len(nei_spec_plan) + 2 > want_wrong_ms:
            break
        s_true = av_ser.pop(0); p_true = av_pla.pop(0)
        nei_spec_plan.append((s_true[0], "serum", "plasma", s_true[2]))
        nei_spec_plan.append((p_true[0], "plasma", "serum", p_true[2]))
        ms_used.add((s_true[0]["pmcid"], s_true[0]["rsid"]))
        ms_used.add((p_true[0]["pmcid"], p_true[0]["rsid"]))
        for _j in range(4):
            sa = av_ser.pop(0); pa = av_pla.pop(0)
            sr_spec_cands.append(sa); sr_spec_cands.append(pa)
            ms_used.add((sa[0]["pmcid"], sa[0]["rsid"]))
            ms_used.add((pa[0]["pmcid"], pa[0]["rsid"]))

    # 2) Symmetric dominant <-> additive (and recessive <-> additive in train) with exact 1:4 matching!
    for rare_m in ("dominant", "recessive"):
        if len(nei_spec_plan) + len(nei_model_plan) + 2 > want_wrong_ms:
            break
        av_rare = _avail(by_true_model.get(rare_m, []))
        av_add = _avail(by_true_model.get("additive", []))
        max_km = min(len(av_rare) // 5, len(av_add) // 5)
        for _ in range(max_km):
            if len(nei_spec_plan) + len(nei_model_plan) + 2 > want_wrong_ms:
                break
            r_true = av_rare.pop(0); a_true = av_add.pop(0)
            nei_model_plan.append((r_true[0], rare_m, "additive", r_true[2]))
            nei_model_plan.append((a_true[0], "additive", rare_m, a_true[2]))
            ms_used.add((r_true[0]["pmcid"], r_true[0]["rsid"]))
            ms_used.add((a_true[0]["pmcid"], a_true[0]["rsid"]))
            for _j in range(4):
                ra = av_rare.pop(0); aa = av_add.pop(0)
                sr_model_cands.append(ra); sr_model_cands.append(aa)
                ms_used.add((ra[0]["pmcid"], ra[0]["rsid"]))
                ms_used.add((aa[0]["pmcid"], aa[0]["rsid"]))

    used_keys.update(ms_used - pal_reserved_keys)

    # 1) Build SUPPORTS & REFUTES (including mirrored model/specimen + anchored palindromes!)
    sup_list: list[dict[str, Any]] = []
    ref_list: list[dict[str, Any]] = []
    anchor_used_counts: Counter[str] = Counter()

    # 1a) Anchored palindromes: reserve ~1/6 of HARD_NEI for anchored palindromic wrong_endpoint too
    #     so palindromic=True stays identically ~16.7% across SUP, REF, HARD_NEI, ABSENT_NEI, and HALT!
    want_pal_hard_nei = max(1, round(half_nei / 6))
    nei_pal_cands = [c for c in uniq_sr_pal if (c["pmcid"], c["rsid"]) not in used_keys][:want_pal_hard_nei]
    for c in nei_pal_cands:
        used_keys.add((c["pmcid"], c["rsid"]))
    rem_pal = [c for c in uniq_sr_pal if (c["pmcid"], c["rsid"]) not in used_keys]
    if not allow_contrastive_reuse and len(rem_pal) < 2 * pal_sr_target:
        sup_pal_n = (len(rem_pal) + 1) // 2
        ref_pal_n = len(rem_pal) - sup_pal_n
    else:
        sup_pal_n = pal_sr_target
        ref_pal_n = pal_sr_target
    sup_pal_cands = rem_pal[:sup_pal_n]
    for c in sup_pal_cands:
        used_keys.add((c["pmcid"], c["rsid"]))
    ref_pal_cands = [c for c in rem_pal[sup_pal_n:] if (c["pmcid"], c["rsid"]) not in used_keys][:ref_pal_n]
    for c in ref_pal_cands:
        used_keys.add((c["pmcid"], c["rsid"]))
    if allow_contrastive_reuse and len(ref_pal_cands) < pal_sr_target:
        reuse = list(sup_pal_cands)
        rng.shuffle(reuse)
        ref_pal_cands.extend(reuse[: pal_sr_target - len(ref_pal_cands)])
    elif allow_contrastive_reuse and len(sup_pal_cands) < pal_sr_target:
        reuse_s = list(uniq_sr_pal)
        while len(sup_pal_cands) < pal_sr_target and reuse_s:
            sup_pal_cands.append(reuse_s[len(sup_pal_cands) % len(reuse_s)])

    for i, c_p in enumerate(sup_pal_cands):
        anc_op = B32.ANCHOR_OPS[i % len(B32.ANCHOR_OPS)] if is_train else "heldout.hgvs_anchor.v1"
        direction = "increases" if i % 2 == 0 else "decreases"
        it = _build_item_v04(
            next_id(), comp_of_pmcid[c_p["pmcid"]], c_p, articles[c_p["pmcid"]], passports[c_p["rsid"]],
            "SUPPORTS", [], "natural", direction, _ep_for(c_p["pmcid"], c_p["table_id"], c_p) or "", rng,
            is_train=is_train, idx_num=seq_id, template_idx=next_tidx("SUPPORTS", direction),
            anchor_op=anc_op, require_clean_gates=True,
        )
        if it:
            sup_list.append(it)
            anchor_used_counts[it.get("anchor_operator", anc_op)] += 1

    sup_by_key = {(x["source_packet"]["document_header"]["pmcid"], x["variant_passport"]["rsid"]): x for x in sup_list}
    for i, c_p in enumerate(ref_pal_cands):
        k = (c_p["pmcid"], c_p["rsid"])
        anc_op = B32.ANCHOR_OPS[(i + 1) % len(B32.ANCHOR_OPS)] if is_train else "heldout.hgvs_anchor.v1"
        if is_train and k in sup_by_key and sup_by_key[k].get("anchor_operator") == anc_op:
            anc_op = B32.ANCHOR_OPS[(i + 2) % len(B32.ANCHOR_OPS)]
        direction = (
            ("decreases" if sup_by_key[k]["candidate_claim"]["claimed_direction"] == "increase" else "increases")
            if k in sup_by_key else ("decreases" if i % 2 == 0 else "increases")
        )
        op_r = "train.direction_flip_text.v1" if is_train else "heldout.direction_flip.v1"
        it = _build_item_v04(
            next_id(), comp_of_pmcid[c_p["pmcid"]], c_p, articles[c_p["pmcid"]], passports[c_p["rsid"]],
            "REFUTES", [], op_r, direction, _ep_for(c_p["pmcid"], c_p["table_id"], c_p) or "", rng,
            is_train=is_train, idx_num=seq_id, template_idx=next_tidx("REFUTES", direction),
            anchor_op=anc_op, require_clean_gates=True,
        )
        if it:
            ref_list.append(it)
            anchor_used_counts[it.get("anchor_operator", anc_op)] += 1

    # 1b) Mirrored model/specimen-qualified SUPPORTS/REFUTES (50/50 SUP/REF WITHIN EACH token!)
    # Group by (kind, val) and alternate SUP/REF so e.g. serum is NEVER 100% SUP and plasma 100% REF!
    ms_by_tok: dict[tuple[str, str], list[tuple[dict[str, Any], str, list[dict[str, str]]]]] = defaultdict(list)
    for e in sr_model_cands:
        ms_by_tok[("model", e[1])].append(e)
    for e in sr_spec_cands:
        ms_by_tok[("specimen", e[1])].append(e)
    for (kind, val), group in sorted(ms_by_tok.items()):
        rng.shuffle(group)
        for j, (c, _v, f_pass) in enumerate(group):
            verdict = "SUPPORTS" if j % 2 == 0 else "REFUTES"
            target_list = sup_list if verdict == "SUPPORTS" else ref_list
            op = "natural" if verdict == "SUPPORTS" else ("train.direction_flip_text.v1" if is_train else "heldout.direction_flip.v1")
            direction = "increases" if (len(target_list) % 2 == 0) else "decreases"
            it = _build_item_v04(
                next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
                verdict, [], op, direction, _ep_for(c["pmcid"], c["table_id"], c) or "", rng,
                is_train=is_train, idx_num=seq_id, template_idx=next_tidx(verdict, direction),
                model_name=(val if kind == "model" else None),
                specimen_name=(val if kind == "specimen" else None),
                force_passages=f_pass, require_clean_gates=True,
            )
            if it:
                target_list.append(it)

    # 1c) Reserve clean non-palindromic pool for hard present-variant wrong_endpoint NEI BEFORE filling remaining SR!
    def _reserve_for_wrong_ep(need: int) -> list[dict[str, Any]]:
        reserved: list[dict[str, Any]] = []
        idx = 0
        while len(reserved) < need and (sr_inc_pool or sr_dec_pool):
            primary, fallback = (sr_inc_pool, sr_dec_pool) if idx % 2 == 0 else (sr_dec_pool, sr_inc_pool)
            c = take_unique(primary) or take_unique(fallback)
            if c is None:
                break
            reserved.append(c)
            idx += 1
        return reserved

    # 1c) Reserve model/specimen tokens? Also compute exact target counts for HALT_DEFECT & ABSENT_NEI
    #     matching SR's exact per-token rate! (Prevents 4-class NB from separating {SR,HARD_NEI} vs {HALT,ABSENT}.)
    sr_tok_targets: Counter[tuple[str, str]] = Counter()
    for (kind, val), group in ms_by_tok.items():
        sr_tok_targets[(kind, val)] = len(group)  # exact count across SUP+REF (= 4x HARD_NEI)

    # Round-robin candidates across PMCIDs so no single giant paper monopolizes SUP/REF or HALT endpoints!
    # Keep overflow rows at the tail (never silently drop) so smaller splits like val never starve.
    def _rr_by_pmcid(pool: list[dict[str, Any]], cap_per_pmcid: int | None = None) -> list[dict[str, Any]]:
        grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in pool:
            grp[c["pmcid"]].append(c)
        for lst in grp.values():
            rng.shuffle(lst)
        out: list[dict[str, Any]] = []
        keys = list(grp.keys())
        rng.shuffle(keys)
        max_rounds = max((len(v) for v in grp.values()), default=0)
        if cap_per_pmcid is not None:
            soft = min(cap_per_pmcid, max_rounds)
        else:
            soft = max_rounds
        for r_i in range(soft):
            for pk in keys:
                if r_i < len(grp[pk]):
                    out.append(grp[pk][r_i])
        for r_i in range(soft, max_rounds):
            for pk in keys:
                if r_i < len(grp[pk]):
                    out.append(grp[pk][r_i])
        return out

    # Fill remaining SUPPORTS & REFUTES from pooled SR candidates (NO est>1 -> SUP bias!)
    # Randomize OR-direction assignment and round-robin across PMCIDs so endpoint frequencies stay balanced.
    sr_combined_pool = _rr_by_pmcid(list(sr_inc_pool + sr_dec_pool), cap_per_pmcid=(4 if not is_train else 8))
    sr_inc_pool.clear()
    sr_dec_pool.clear()

    def _fill_sr(target_list: list[dict[str, Any]], verdict: str, op: str) -> None:
        while len(target_list) < sr_target and sr_combined_pool:
            c = take_unique(sr_combined_pool)
            if c is None:
                break
            inc_cnt = sum(1 for x in target_list if x["candidate_claim"]["claimed_direction"] == "increase")
            direction = "increases" if inc_cnt <= (len(target_list) - inc_cnt) else "decreases"
            it = _build_item_v04(
                next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
                verdict, [], op, direction, _ep_for(c["pmcid"], c["table_id"], c) or "", rng,
                is_train=is_train, idx_num=seq_id, template_idx=next_tidx(verdict, direction),
                require_clean_gates=True,
            )
            if it:
                target_list.append(it)

    # Reserve wrong_endpoint pool with generous margin (1.4x) first, then fill SUP/REF symmetrically!
    wrong_ep_reserve = _reserve_for_wrong_ep(int(math.ceil(want_wrong_ep * 1.4))) if False else []
    need_we_nonpal = max(0, int(math.ceil((want_wrong_ep - len(nei_pal_cands)) * 1.4)))
    while len(wrong_ep_reserve) < need_we_nonpal and sr_combined_pool:
        c = take_unique(sr_combined_pool)
        if c is None:
            break
        wrong_ep_reserve.append(c)

    contrastive_sr_backup = list(sr_combined_pool)
    rng.shuffle(contrastive_sr_backup)

    # Interleave SUP and REF draws identically so both share the exact same endpoint distribution!
    while (len(sup_list) < sr_target or len(ref_list) < sr_target) and sr_combined_pool:
        if len(sup_list) <= len(ref_list) and len(sup_list) < sr_target:
            c = take_unique(sr_combined_pool)
            if c is None:
                break
            inc_cnt = sum(1 for x in sup_list if x["candidate_claim"]["claimed_direction"] == "increase")
            direction = "increases" if inc_cnt <= (len(sup_list) - inc_cnt) else "decreases"
            it = _build_item_v04(
                next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
                "SUPPORTS", [], "natural", direction, _ep_for(c["pmcid"], c["table_id"], c) or "", rng,
                is_train=is_train, idx_num=seq_id, template_idx=next_tidx("SUPPORTS", direction),
                require_clean_gates=True,
            )
            if it:
                sup_list.append(it)
        elif len(ref_list) < sr_target:
            c = take_unique(sr_combined_pool)
            if c is None:
                break
            inc_cnt = sum(1 for x in ref_list if x["candidate_claim"]["claimed_direction"] == "increase")
            direction = "increases" if inc_cnt <= (len(ref_list) - inc_cnt) else "decreases"
            op_r = "train.direction_flip_text.v1" if is_train else "heldout.direction_flip.v1"
            it = _build_item_v04(
                next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
                "REFUTES", [], op_r, direction, _ep_for(c["pmcid"], c["table_id"], c) or "", rng,
                is_train=is_train, idx_num=seq_id, template_idx=next_tidx("REFUTES", direction),
                require_clean_gates=True,
            )
            if it:
                ref_list.append(it)
    sr_inc_pool = sr_combined_pool
    while (len(sup_list) < sr_target or len(ref_list) < sr_target) and wrong_ep_reserve:
        c = wrong_ep_reserve.pop()
        if len(sup_list) < sr_target:
            inc_cnt = sum(1 for x in sup_list if x["candidate_claim"]["claimed_direction"] == "increase")
            d = "increases" if inc_cnt <= (len(sup_list) - inc_cnt) else "decreases"
            it = _build_item_v04(
                next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
                "SUPPORTS", [], "natural", d,
                _ep_for(c["pmcid"], c["table_id"], c) or "", rng,
                is_train=is_train, idx_num=seq_id, template_idx=next_tidx("SUPPORTS", d),
                require_clean_gates=True,
            )
            if it:
                sup_list.append(it)
        elif len(ref_list) < sr_target:
            inc_cnt = sum(1 for x in ref_list if x["candidate_claim"]["claimed_direction"] == "increase")
            d = "increases" if inc_cnt <= (len(ref_list) - inc_cnt) else "decreases"
            op_r = "train.direction_flip_text.v1" if is_train else "heldout.direction_flip.v1"
            it = _build_item_v04(
                next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
                "REFUTES", [], op_r, d,
                _ep_for(c["pmcid"], c["table_id"], c) or "", rng,
                is_train=is_train, idx_num=seq_id, template_idx=next_tidx("REFUTES", d),
                require_clean_gates=True,
            )
            if it:
                ref_list.append(it)

    # Strictly within-train contrastive opposite-direction fill if unique non-pal SR pairs < 306
    if allow_contrastive_reuse:
        sup_dirs = {(x["source_packet"]["document_header"]["pmcid"], x["variant_passport"]["rsid"]): x["candidate_claim"]["claimed_direction"] for x in sup_list}
        ref_keys = {(x["source_packet"]["document_header"]["pmcid"], x["variant_passport"]["rsid"]) for x in ref_list}
        sup_keys = set(sup_dirs.keys())
        for c in contrastive_sr_backup:
            if len(sup_list) >= sr_target:
                break
            k = (c["pmcid"], c["rsid"])
            if k in sup_keys:
                continue
            d = "increases" if len(sup_list) % 2 == 0 else "decreases"
            it = _build_item_v04(
                next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
                "SUPPORTS", [], "natural", d, _ep_for(c["pmcid"], c["table_id"], c) or "", rng,
                is_train=is_train, idx_num=seq_id, template_idx=next_tidx("SUPPORTS", d),
                require_clean_gates=True,
            )
            if it:
                sup_list.append(it); sup_keys.add(k); sup_dirs[k] = d
        for c in contrastive_sr_backup:
            if len(ref_list) >= sr_target:
                break
            k = (c["pmcid"], c["rsid"])
            if k in ref_keys:
                continue
            if k in sup_dirs:
                d = "decreases" if sup_dirs[k] == "increase" else "increases"
            else:
                d = "decreases" if len(ref_list) % 2 == 0 else "increases"
            op_r = "train.direction_flip_text.v1" if is_train else "heldout.direction_flip.v1"
            it = _build_item_v04(
                next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
                "REFUTES", [], op_r, d, _ep_for(c["pmcid"], c["table_id"], c) or "", rng,
                is_train=is_train, idx_num=seq_id, template_idx=next_tidx("REFUTES", d),
                require_clean_gates=True,
            )
            if it:
                ref_list.append(it); ref_keys.add(k)

    # 2) Build HALT_DEFECT (6 defect codes) — round-robin across PMCIDs to avoid 1-paper endpoint monopolies!
    halt_pool = _rr_by_pmcid(
        other_pool + sr_inc_pool + sr_dec_pool + (contrastive_sr_backup if is_train else []),
        cap_per_pmcid=(3 if not is_train else 15),
    )
    halt_by_code: dict[str, list[dict[str, Any]]] = {code: [] for code in C.DEFECT_CODES}

    # 2a) Natural PROVENANCE_UNVERIFIED primaries first
    prov_arts = list(p_prov)
    rng.shuffle(prov_arts)
    for art in prov_arts:
        if len(halt_by_code["PROVENANCE_UNVERIFIED"]) >= per_code_target:
            break
        ep = _ep_for(art["pmcid"])
        if not ep:
            continue
        p_idx = len(halt_by_code["PROVENANCE_UNVERIFIED"])
        direction = "increases" if p_idx % 2 == 0 else "decreases"
        it = _try_natural_prov(
            next_id(), comp_of_pmcid[art["pmcid"]], art, ep, passports, forbidden_rs, used_keys,
            direction, rng, is_train=is_train, template_idx=next_tidx("HALT_DEFECT", direction),
        )
        if it:
            halt_by_code["PROVENANCE_UNVERIFIED"].append(it)

    # 2b) Natural TABLE_DEFECT (verified unambiguous duplicate headers) — promote diverse subset in val/gold!
    nat_tbl_cap = 1 if is_train else max(3, per_code_target // 2)
    dup_arts = [a for a in p_arts if any(SB._header_dups([str(h) for h in t.get("headers", [])]) for t in a.get("tables", []))]
    rng.shuffle(dup_arts)
    for art in dup_arts:
        if len(halt_by_code["TABLE_DEFECT"]) >= nat_tbl_cap:
            break
        ep = _ep_for(art["pmcid"])
        if not ep:
            continue
        t_idx = len(halt_by_code["TABLE_DEFECT"])
        direction = "increases" if t_idx % 2 == 0 else "decreases"
        it = _try_natural_table_defect(
            next_id(), comp_of_pmcid[art["pmcid"]], art, ep, passports, forbidden_rs, used_keys,
            direction, rng, is_train=is_train, template_idx=next_tidx("HALT_DEFECT", direction),
        )
        if it:
            halt_by_code["TABLE_DEFECT"].append(it)

    # 2c) Natural DATA_INCONSISTENCY (verified hard math defect on target row)
    nat_data_cap = 2 if is_train else max(4, per_code_target // 2)
    data_arts = list(p_arts)
    rng.shuffle(data_arts)
    for art in data_arts:
        if len(halt_by_code["DATA_INCONSISTENCY"]) >= nat_data_cap:
            break
        ep = _ep_for(art["pmcid"])
        if not ep:
            continue
        d_idx = len(halt_by_code["DATA_INCONSISTENCY"])
        direction = "increases" if d_idx % 2 == 0 else "decreases"
        it = _try_natural_data_defect(
            next_id(), comp_of_pmcid[art["pmcid"]], art, ep, passports, forbidden_rs, used_keys,
            direction, rng, is_train=is_train, template_idx=next_tidx("HALT_DEFECT", direction),
        )
        if it:
            halt_by_code["DATA_INCONSISTENCY"].append(it)

    # 2d) Fill remaining 5 non-pal HALT codes round-robin with diverse train.* / heldout.* operators!
    five_codes = ("TABLE_DEFECT", "DATA_INCONSISTENCY", "VARIANT_IDENTITY_MISMATCH", "DESIGN_CONFOUNDING", "PROVENANCE_UNVERIFIED")
    held_tbl_ops = [
        ("heldout.header_duplicate.v1", "header_duplicate"),
        ("heldout.missing_decisive_col.v1", "heldout_missing_decisive_col"),
        ("heldout.shifted_col.v1", "heldout_shifted_col"),
    ]
    held_data_ops = [
        ("heldout.estimate_outside_ci.v1", "estimate_outside_ci"),
        ("heldout.subgroup_sum_mismatch.v1", "heldout_subgroup_sum_mismatch"),
        ("heldout.nonpositive_se.v1", "heldout_nonpositive_se"),
    ]
    train_tbl_mut = {
        "train.header_typo.v1": "header_typo",
        "train.repeated_col_label.v1": "repeated_col_label",
        "train.shifted_col_alignment.v1": "shifted_col_alignment",
        "train.missing_decisive_col.v1": "missing_decisive_col",
    }
    var_real_target = per_code_target // 2
    syn_counters: Counter[str] = Counter()

    # Truthful specimen/model quota to match SR's exact per-token rate across HALT_DEFECT!
    # Also compute SR endpoint set so HALT_DEFECT draws match SR endpoints & stay spread across PMCIDs.
    halt_ms_remaining = Counter(sr_tok_targets)
    sr_ep_weights_halt = Counter(
        it["candidate_claim"]["phenotype"] for it in (sup_list + ref_list)
    )
    sr_ep_total_halt = float(sum(sr_ep_weights_halt.values())) or 1.0
    halt_ep_counts: Counter[str] = Counter(
        x["candidate_claim"]["phenotype"]
        for code in C.DEFECT_CODES for x in halt_by_code[code]
    )
    full_spec_cache: dict[str, str | None] = {}
    full_model_cache: dict[str, str | None] = {}

    def _art_us(pmcid: str) -> str | None:
        if pmcid not in full_spec_cache:
            full_spec_cache[pmcid] = _full_article_unique_spec(articles[pmcid])
        return full_spec_cache[pmcid]

    def _art_um(pmcid: str) -> str | None:
        if pmcid not in full_model_cache:
            full_model_cache[pmcid] = _full_article_unique_model(articles[pmcid])
        return full_model_cache[pmcid]

    halt_pmcid_cnt: Counter[str] = Counter(
        x["source_packet"]["document_header"]["pmcid"]
        for code in C.DEFECT_CODES for x in halt_by_code[code]
    )

    # Pre-tag already-selected natural HALT items when their own packet uniquely contains a needed token
    for code in C.DEFECT_CODES:
        for it in halt_by_code[code]:
            sp = it["source_packet"]
            art_h = articles[sp["document_header"]["pmcid"]]
            us = _detect_unique_specimen(art_h, sp["passages"], sp["tables"])
            um = _detect_unique_model(art_h, sp["passages"], sp["tables"])
            if us and halt_ms_remaining[("specimen", us)] > 0:
                cl = it["candidate_claim"]
                d_word = "increases" if cl["claimed_direction"] == "increase" else "decreases"
                it["candidate_claim"] = _claim_dict_v04(
                    it["variant_passport"]["rsid"], cl["effect_allele_forward"], cl["comparator_allele_forward"],
                    d_word, cl["phenotype"], is_train=is_train, template_idx=next_tidx("HALT_DEFECT", d_word),
                    specimen_name=us,
                )
                halt_ms_remaining[("specimen", us)] -= 1
            elif um and halt_ms_remaining[("model", um)] > 0:
                cl = it["candidate_claim"]
                d_word = "increases" if cl["claimed_direction"] == "increase" else "decreases"
                it["candidate_claim"] = _claim_dict_v04(
                    it["variant_passport"]["rsid"], cl["effect_allele_forward"], cl["comparator_allele_forward"],
                    d_word, cl["phenotype"], is_train=is_train, template_idx=next_tidx("HALT_DEFECT", d_word),
                    model_name=um,
                )
                halt_ms_remaining[("model", um)] -= 1

    halt_used_keys: set[tuple[str, str]] = {
        (x["source_packet"]["document_header"]["pmcid"], x["variant_passport"]["rsid"])
        for code in C.DEFECT_CODES for x in halt_by_code[code]
    }

    def _take_halt_cand() -> tuple[dict[str, Any] | None, str | None, str | None, list[dict[str, str]] | None]:
        """Pick next HALT candidate: prioritize truthful needed specimen/model, else lowest PMCID count + SR-endpoint overlap."""
        best_idx = -1
        best_tag: tuple[str, str] | None = None
        best_score = (99, 99, 999999)
        for idx, cand in enumerate(halt_pool):
            k = (cand["pmcid"], cand["rsid"])
            if is_train:
                if k in halt_used_keys:
                    continue
            else:
                if k in used_keys:
                    continue
            pm = cand["pmcid"]
            us = _art_us(pm)
            um = _art_um(pm)
            need_ms = (
                0 if ((us and halt_ms_remaining[("specimen", us)] > 0) or (um and halt_ms_remaining[("model", um)] > 0))
                else 1
            )
            ep_c = _ep_for(pm, cand["table_id"], cand)
            sr_w = sr_ep_weights_halt[ep_c] if ep_c else 0
            if ep_c and sr_w > 0:
                target_h = sr_w * (6.0 * per_code_target / sr_ep_total_halt)
                ep_deficit = target_h - halt_ep_counts[ep_c]
                ep_rank = 0 if ep_deficit > 0.0 else (1 if ep_deficit > -1.0 else 2)
            else:
                ep_deficit = -1.0
                ep_rank = 3
            if is_train:
                # Fix B: strictly prefer sr_w > 0 endpoints proportionally (zero HALT-only spillover!)
                has_sr = 0 if sr_w > 0 else 1
                under_t = 0 if (sr_w > 0 and ep_deficit > 0.0) else (1 if sr_w > 0 else 2)
                sc = (has_sr, under_t, -ep_deficit if sr_w > 0 else halt_ep_counts[ep_c], halt_pmcid_cnt[pm])
            else:
                sc = (need_ms, ep_rank, halt_pmcid_cnt[pm], -ep_deficit if ep_rank == 0 else idx)
                if need_ms == 0:
                    sc = (0, halt_pmcid_cnt[pm], 0 if ep_rank == 0 else 1, idx)
            if sc < best_score:
                best_score = sc
                best_idx = idx
                if need_ms == 0:
                    if us and halt_ms_remaining[("specimen", us)] > 0:
                        best_tag = ("specimen", us)
                    elif um and halt_ms_remaining[("model", um)] > 0:
                        best_tag = ("model", um)
                else:
                    best_tag = None
                if need_ms == 0 and halt_pmcid_cnt[pm] == 0 and ep_rank == 0:
                    break
        if best_idx < 0:
            return None, None, None, None
        c = halt_pool.pop(best_idx)
        k = (c["pmcid"], c["rsid"])
        used_keys.add(k)
        halt_used_keys.add(k)
        s_name = m_name = None
        f_pass = None
        if best_tag is not None:
            art_h = articles[c["pmcid"]]
            pat = _SPEC_PAT if best_tag[0] == "specimen" else _MODEL_PAT
            cand_pass = _select_passages_with_term(art_h, needle=c["rsid"], term_pat=pat)
            if best_tag[0] == "specimen" and _detect_unique_specimen(art_h, cand_pass, []) == best_tag[1]:
                s_name = best_tag[1]
                f_pass = cand_pass
            elif best_tag[0] == "model" and _detect_unique_model(art_h, cand_pass, []) == best_tag[1]:
                m_name = best_tag[1]
                f_pass = cand_pass
        return c, s_name, m_name, f_pass

    # 2d) Dedicated pre-pass for objectively verifiable held-out VARIANT_IDENTITY_MISMATCH!
    #     1) heldout.rsid_relabel_real_dbsnp.v1 STRICTLY on (chr, pos)-matched tables
    #     2) heldout.wrong_alt_allele.v1 + heldout.sv_conflation.v1 on explicit allele columns
    #     3) Fallback heldout.rsid_relabel.v1 ONLY when (chr, pos) matches OR prose cites target rsID
    if not is_train:
        def _cand_tbl(cc: dict[str, Any]) -> dict[str, Any] | None:
            return next((x for x in articles[cc["pmcid"]].get("tables", []) if x["table_id"] == cc["table_id"]), None)

        def _is_coord_cand(cc: dict[str, Any]) -> bool:
            tt = _cand_tbl(cc)
            if tt is None or cc["row_idx"] >= len(tt["rows"]):
                return False
            return _row_matches_passport_coord(tt["headers"], tt["rows"][cc["row_idx"]], passports[cc["rsid"]])

        # Pass 1: real cached dbSNP decoys strictly on (chr, pos)-matched rows
        coord_idxs = [i for i, cc in enumerate(halt_pool) if (cc["pmcid"], cc["rsid"]) not in used_keys and _is_coord_cand(cc)]
        rng.shuffle(coord_idxs)
        for ci in coord_idxs:
            if sum(1 for x in halt_by_code["VARIANT_IDENTITY_MISMATCH"] if x["mutation_operator"] == "heldout.rsid_relabel_real_dbsnp.v1") >= var_real_target:
                break
            cc = halt_pool[ci]
            k = (cc["pmcid"], cc["rsid"])
            if k in used_keys:
                continue
            ep = _ep_for(cc["pmcid"], cc["table_id"], cc)
            if not ep:
                continue
            decoy_rs = pick_real_decoy(passports[cc["rsid"]])
            if not decoy_rs:
                break
            direction = "increases" if len(halt_by_code["VARIANT_IDENTITY_MISMATCH"]) % 2 == 0 else "decreases"
            it = _build_item_v04(
                next_id(), comp_of_pmcid[cc["pmcid"]], cc, articles[cc["pmcid"]], passports[cc["rsid"]],
                "HALT_DEFECT", ["VARIANT_IDENTITY_MISMATCH"], "heldout.rsid_relabel_real_dbsnp.v1",
                direction, ep, rng, is_train=False, idx_num=seq_id, mutate="rsid_relabel_real",
                template_idx=syn_counters["VARIANT_IDENTITY_MISMATCH"], real_decoy_rsid=decoy_rs,
            )
            if it:
                halt_by_code["VARIANT_IDENTITY_MISMATCH"].append(it)
                halt_pmcid_cnt[cc["pmcid"]] += 1
                halt_ep_counts[ep] += 1
                syn_counters["VARIANT_IDENTITY_MISMATCH"] += 1
                used_keys.add(k)

        # Pass 2: split remaining slots evenly across wrong_alt_allele and sv_conflation (with prose/coord relabel fallback)
        rem_var_cands = [i for i, cc in enumerate(halt_pool) if (cc["pmcid"], cc["rsid"]) not in used_keys]
        rng.shuffle(rem_var_cands)
        alt_toggle = 0
        for ci in rem_var_cands:
            if len(halt_by_code["VARIANT_IDENTITY_MISMATCH"]) >= per_code_target:
                break
            cc = halt_pool[ci]
            k = (cc["pmcid"], cc["rsid"])
            if k in used_keys:
                continue
            ep = _ep_for(cc["pmcid"], cc["table_id"], cc)
            if not ep:
                continue
            direction = "increases" if len(halt_by_code["VARIANT_IDENTITY_MISMATCH"]) % 2 == 0 else "decreases"
            order = (
                [("heldout.wrong_alt_allele.v1", "wrong_alt_allele"), ("heldout.sv_conflation.v1", "sv_conflation")]
                if alt_toggle % 2 == 0
                else [("heldout.sv_conflation.v1", "sv_conflation"), ("heldout.wrong_alt_allele.v1", "wrong_alt_allele")]
            )
            order.append(("heldout.rsid_relabel.v1", "rsid_relabel_404"))
            built_var = None
            for op_v, mk_v in order:
                built_var = _build_item_v04(
                    next_id(), comp_of_pmcid[cc["pmcid"]], cc, articles[cc["pmcid"]], passports[cc["rsid"]],
                    "HALT_DEFECT", ["VARIANT_IDENTITY_MISMATCH"], op_v,
                    direction, ep, rng, is_train=False, idx_num=seq_id, mutate=mk_v,
                    template_idx=syn_counters["VARIANT_IDENTITY_MISMATCH"],
                )
                if built_var is not None:
                    break
            if built_var is not None:
                halt_by_code["VARIANT_IDENTITY_MISMATCH"].append(built_var)
                halt_pmcid_cnt[cc["pmcid"]] += 1
                halt_ep_counts[ep] += 1
                syn_counters["VARIANT_IDENTITY_MISMATCH"] += 1
                used_keys.add(k)
                alt_toggle += 1

    while halt_pool and any(len(halt_by_code[code]) < per_code_target for code in five_codes):
        for code in five_codes:
            if len(halt_by_code[code]) >= per_code_target:
                continue
            c, s_name, m_name, f_pass = _take_halt_cand()
            if c is None:
                continue
            ep = _ep_for(c["pmcid"], c["table_id"], c)
            if not ep:
                continue
            direction = "increases" if len(halt_by_code[code]) % 2 == 0 else "decreases"
            decoy_rs = None
            if code == "PROVENANCE_UNVERIFIED":
                if is_train:
                    op_id = B32.PROV_OPS[syn_counters[code] % len(B32.PROV_OPS)]
                    mut_kind = "prov_variant"
                else:
                    held_prov_ops = (
                        ("heldout.thesis_cover.v1", "thesis_cover"),
                        ("heldout.expected_id_mismatch.v1", "expected_id_mismatch"),
                        ("heldout.corrigendum_title.v1", "corrigendum_title"),
                    )
                    op_id, mut_kind = held_prov_ops[syn_counters[code] % len(held_prov_ops)]
            elif code == "TABLE_DEFECT":
                if is_train:
                    op_id = B32.TABLE_OPS[syn_counters[code] % len(B32.TABLE_OPS)]
                    mut_kind = train_tbl_mut[op_id]
                else:
                    op_id, mut_kind = held_tbl_ops[syn_counters[code] % len(held_tbl_ops)]
            elif code == "DATA_INCONSISTENCY":
                if is_train:
                    op_id, mut_kind = "train.cell_drift.v1", "cell_drift"
                else:
                    op_id, mut_kind = held_data_ops[syn_counters[code] % len(held_data_ops)]
            elif code == "VARIANT_IDENTITY_MISMATCH":
                if is_train:
                    op_id, mut_kind = "train.aliased_rsid.v1", "aliased_rsid"
                else:
                    op_id, mut_kind = "heldout.rsid_relabel.v1", "rsid_relabel_404"
            else:
                if is_train:
                    op_id, mut_kind = "train.mixed_assay_sentence.v1", "mixed_assay_sentence"
                else:
                    op_id, mut_kind = "heldout.arm_pooling_sentence.v1", "arm_pooling_sentence"

            # Verify specimen/model stays unique in the built item packet (tables can add mentions)
            it = _build_item_v04(
                next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
                "HALT_DEFECT", [code], op_id, direction, ep, rng,
                is_train=is_train, idx_num=seq_id, mutate=mut_kind,
                template_idx=(syn_counters[code] if not is_train else next_tidx("HALT_DEFECT", direction)),
                real_decoy_rsid=decoy_rs,
                specimen_name=s_name, model_name=m_name, force_passages=f_pass,
            )
            if it:
                halt_by_code[code].append(it)
                halt_pmcid_cnt[c["pmcid"]] += 1
                halt_ep_counts[ep] += 1
                syn_counters[code] += 1
                if s_name:
                    halt_ms_remaining[("specimen", s_name)] -= 1
                elif m_name:
                    halt_ms_remaining[("model", m_name)] -= 1

    # 2e) AMBIGUOUS_ORIENTATION: 100% natural unanchored palindromic SNPs
    while len(halt_by_code["AMBIGUOUS_ORIENTATION"]) < per_code_target and pal_halt_pool:
        if is_train:
            # Fix B: pick under-cap, SR-aligned endpoint first in train_v0.4!
            def _pal_rank(cand: dict[str, Any]) -> tuple[int, int, float, int]:
                ep_p = _ep_for(cand["pmcid"], cand["table_id"], cand) or ""
                sr_wp = sr_ep_weights_halt[ep_p]
                has_sr_p = 0 if sr_wp > 0 else 1
                tgt_p = sr_wp * (6.0 * per_code_target / sr_ep_total_halt) if sr_wp > 0 else -1.0
                def_p = tgt_p - halt_ep_counts[ep_p]
                under_p = 0 if (sr_wp > 0 and def_p > 0.0) else (1 if sr_wp > 0 else 2)
                return (has_sr_p, under_p, -def_p if sr_wp > 0 else float(halt_ep_counts[ep_p]), halt_pmcid_cnt[cand["pmcid"]])
            pal_halt_pool.sort(key=_pal_rank)
        c = take_unique(pal_halt_pool)
        if c is None:
            break
        ep = _ep_for(c["pmcid"], c["table_id"], c)
        if not ep:
            continue
        direction = "increases" if len(halt_by_code["AMBIGUOUS_ORIENTATION"]) % 2 == 0 else "decreases"
        it = _build_item_v04(
            next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
            "HALT_DEFECT", ["AMBIGUOUS_ORIENTATION"], "natural.unanchored_palindrome", direction, ep, rng,
            is_train=is_train, idx_num=seq_id, template_idx=next_tidx("HALT_DEFECT", direction),
        )
        if it:
            halt_by_code["AMBIGUOUS_ORIENTATION"].append(it)
            halt_ep_counts[ep] += 1
            halt_pmcid_cnt[c["pmcid"]] += 1
            sp = it["source_packet"]
            art_h = articles[c["pmcid"]]
            us = _detect_unique_specimen(art_h, sp["passages"], sp["tables"])
            um = _detect_unique_model(art_h, sp["passages"], sp["tables"])
            if us and halt_ms_remaining[("specimen", us)] > 0:
                cl = it["candidate_claim"]
                d_word = "increases" if cl["claimed_direction"] == "increase" else "decreases"
                it["candidate_claim"] = _claim_dict_v04(
                    it["variant_passport"]["rsid"], cl["effect_allele_forward"], cl["comparator_allele_forward"],
                    d_word, cl["phenotype"], is_train=is_train, template_idx=next_tidx("HALT_DEFECT", d_word),
                    specimen_name=us,
                )
                halt_ms_remaining[("specimen", us)] -= 1
            elif um and halt_ms_remaining[("model", um)] > 0:
                cl = it["candidate_claim"]
                d_word = "increases" if cl["claimed_direction"] == "increase" else "decreases"
                it["candidate_claim"] = _claim_dict_v04(
                    it["variant_passport"]["rsid"], cl["effect_allele_forward"], cl["comparator_allele_forward"],
                    d_word, cl["phenotype"], is_train=is_train, template_idx=next_tidx("HALT_DEFECT", d_word),
                    model_name=um,
                )
                halt_ms_remaining[("model", um)] -= 1

    # 3) Build empirical-only within-split distractor bank strictly from THIS split's positive items!
    positive_items = sup_list + ref_list + [x for code in C.DEFECT_CODES for x in halt_by_code[code]]
    empirical_split_eps = [it["candidate_claim"]["phenotype"] for it in positive_items]
    empirical_split_ep_set = set(empirical_split_eps)
    sr_ep_weights = Counter(it["candidate_claim"]["phenotype"] for it in sup_list + ref_list)

    # Exact marginal deficit quota-matching against SR's empirical endpoint distribution so
    # wrong_endpoint never oversamples e.g. coronary artery disease or rheumatoid arthritis.
    total_sr_w = float(sum(sr_ep_weights.values())) or 1.0
    we_target_n = float(max(1, half_nei - len(nei_model_plan) - len(nei_spec_plan)))
    we_ep_counts: Counter[str] = Counter()

    def _pick_freq_matched_distractor(true_ep: str, paper_text: str) -> str | None:
        """Sample a disjoint empirical endpoint matched directly to SR's marginal frequency."""
        true_fams = EP.classify_endpoint_families(true_ep)
        if not true_fams:
            return None
        paper_low = paper_text.lower()
        paper_toks = set(re.findall(r"[a-z0-9]+", paper_low))
        cands_ep: list[str] = []
        deficits: list[float] = []
        for ep_cand, w in sr_ep_weights.items():
            if not EP.endpoints_are_disjoint(true_ep, ep_cand, families_a=true_fams):
                continue
            if ep_cand.lower() in paper_low:
                continue
            dtoks = EP.distinctive_tokens(ep_cand)
            if dtoks and dtoks.issubset(paper_toks):
                continue
            if any(len(t) >= 7 and t in paper_toks for t in dtoks if t not in ("disorder", "cancer", "carcinoma", "disease", "syndrome", "failure", "chronic", "primary", "density", "length", "artery", "hearing", "birth", "weight")):
                continue
            target_c = (float(w) * we_target_n) / total_sr_w
            cur_c = float(we_ep_counts[ep_cand])
            cands_ep.append(ep_cand)
            deficits.append(target_c - cur_c)
        if not cands_ep:
            return None
        pos = [(ep, d) for ep, d in zip(cands_ep, deficits) if d > 0.0]
        if pos:
            chosen = max(pos, key=lambda pair: (pair[1], rng.random()))[0]
        else:
            # All compatible endpoints at/above quota: pick least-overshot relative to SR count
            chosen = max(zip(cands_ep, deficits), key=lambda pair: (pair[1], rng.random()))[0]
        we_ep_counts[chosen] += 1
        return chosen

    # 4) Build 50/50 NOT_ENOUGH_INFO:
    #    4a) Exact 1:4 rate-matched hard present-variant wrong_model / wrong_specimen
    nei_hard_list: list[dict[str, Any]] = []
    for c, true_m, swapped, f_pass in nei_model_plan:
        ep = _ep_for(c["pmcid"], c["table_id"], c)
        if not ep:
            continue
        direction = "increases" if len(nei_hard_list) % 2 == 0 else "decreases"
        it = _build_item_v04(
            next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
            "NOT_ENOUGH_INFO", [], "natural.scope_mismatch.wrong_model", direction, ep, rng,
            is_train=is_train, idx_num=seq_id, template_idx=next_tidx("NOT_ENOUGH_INFO", direction),
            model_name=swapped, force_passages=f_pass, require_clean_gates=True,
        )
        if it:
            it["scope_mismatch_detail"] = {"true_model": true_m, "claimed_model": swapped}
            nei_hard_list.append(it)

    for c, true_s, swapped, f_pass in nei_spec_plan:
        ep = _ep_for(c["pmcid"], c["table_id"], c)
        if not ep:
            continue
        direction = "increases" if len(nei_hard_list) % 2 == 0 else "decreases"
        it = _build_item_v04(
            next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
            "NOT_ENOUGH_INFO", [], "natural.scope_mismatch.wrong_specimen", direction, ep, rng,
            is_train=is_train, idx_num=seq_id, template_idx=next_tidx("NOT_ENOUGH_INFO", direction),
            specimen_name=swapped, force_passages=f_pass, require_clean_gates=True,
        )
        if it:
            it["scope_mismatch_detail"] = {"true_specimen": true_s, "claimed_specimen": swapped}
            nei_hard_list.append(it)

    #    4b-0) Anchored palindromic hard present-variant wrong_endpoint (keeps palindromic=1/6 in HARD_NEI!)
    for i, c_p in enumerate(nei_pal_cands):
        if len(nei_hard_list) >= half_nei:
            break
        true_ep = _ep_for(c_p["pmcid"], c_p["table_id"], c_p)
        if not true_ep:
            continue
        art = articles[c_p["pmcid"]]
        dist_ep = _pick_freq_matched_distractor(true_ep, _full_article_text(art))
        if not dist_ep:
            continue
        assert dist_ep in empirical_split_ep_set
        direction = "increases" if len(nei_hard_list) % 2 == 0 else "decreases"
        anc_op = B32.ANCHOR_OPS[i % len(B32.ANCHOR_OPS)] if is_train else "heldout.hgvs_anchor.v1"
        it = _build_item_v04(
            next_id(), comp_of_pmcid[c_p["pmcid"]], c_p, art, passports[c_p["rsid"]],
            "NOT_ENOUGH_INFO", [], "natural.scope_mismatch.wrong_endpoint", direction, dist_ep, rng,
            is_train=is_train, idx_num=seq_id, template_idx=next_tidx("NOT_ENOUGH_INFO", direction),
            anchor_op=anc_op, require_clean_gates=True,
        )
        if it:
            it["scope_mismatch_detail"] = {"true_endpoint": true_ep, "claimed_endpoint": dist_ep}
            nei_hard_list.append(it)

    #    4b) Hard present-variant wrong_endpoint (frequency-matched empirical-only within-split distractors!)
    wrong_ep_pool = list(wrong_ep_reserve) + [c for c in sr_inc_pool if (c["pmcid"], c["rsid"]) not in used_keys]
    if allow_contrastive_reuse:
        wrong_ep_pool.extend(contrastive_sr_backup)
    rng.shuffle(wrong_ep_pool)
    seen_we_keys: set[tuple[str, str]] = {(x["source_packet"]["document_header"]["pmcid"], x["variant_passport"]["rsid"]) for x in nei_hard_list}
    for c in wrong_ep_pool:
        if len(nei_hard_list) >= half_nei:
            break
        k = (c["pmcid"], c["rsid"])
        if k in seen_we_keys:
            continue
        if (not allow_contrastive_reuse) and k in used_keys and c not in wrong_ep_reserve:
            continue
        true_ep = _ep_for(c["pmcid"], c["table_id"], c)
        if not true_ep:
            continue
        art = articles[c["pmcid"]]
        dist_ep = _pick_freq_matched_distractor(true_ep, _full_article_text(art))
        if not dist_ep:
            continue
        assert dist_ep in empirical_split_ep_set, f"Curated-only leak detected: {dist_ep!r}"
        direction = "increases" if len(nei_hard_list) % 2 == 0 else "decreases"
        it = _build_item_v04(
            next_id(), comp_of_pmcid[c["pmcid"]], c, art, passports[c["rsid"]],
            "NOT_ENOUGH_INFO", [], "natural.scope_mismatch.wrong_endpoint", direction, dist_ep, rng,
            is_train=is_train, idx_num=seq_id, template_idx=next_tidx("NOT_ENOUGH_INFO", direction),
            require_clean_gates=True,
        )
        if it:
            it["scope_mismatch_detail"] = {"true_endpoint": true_ep, "claimed_endpoint": dist_ep}
            nei_hard_list.append(it)
            used_keys.add(k)
            seen_we_keys.add(k)

    #    4c) Fix 8: Absent-rsid NEI drawn strictly from THIS split's in-partition GWAS passports!
    #        Mix ~50% contrastive cross-paired GWAS SNPs (present on a different item in THIS split)
    #        + ~50% unused in-partition GWAS-table SNPs, eliminating the rare/9-digit leftover shift!
    pal_in_hard = sum(1 for x in nei_hard_list if x["variant_passport"]["palindromic"])
    want_pal_absent = max(0, round(sr_target / 6) - pal_in_hard)
    present_items_split = sup_list + ref_list + nei_hard_list + [x for code in C.DEFECT_CODES for x in halt_by_code[code]]
    present_rs_set = {x["variant_passport"]["rsid"] for x in present_items_split}
    present_rs_pmcs: dict[str, set[str]] = defaultdict(set)
    for x in present_items_split:
        present_rs_pmcs[x["variant_passport"]["rsid"]].add(x["source_packet"]["document_header"]["pmcid"])

    contrastive_nonpal = [passports[r] for r in sorted(present_rs_set) if r not in forbidden_rs and not passports[r].get("palindromic")]
    contrastive_pal = [passports[r] for r in sorted(present_rs_set) if r not in forbidden_rs and passports[r].get("palindromic")]
    unused_in_part_ids = sorted({p["rsid"] for p in nei_absent_passports} - present_rs_set - forbidden_rs)
    unused_nonpal_ip = [passports[r] for r in unused_in_part_ids if not passports[r].get("palindromic")]
    unused_pal_ip = [passports[r] for r in unused_in_part_ids if passports[r].get("palindromic")]
    for arr in (contrastive_nonpal, contrastive_pal, unused_nonpal_ip, unused_pal_ip):
        rng.shuffle(arr)

    want_contrastive = half_nei // 2
    want_unused = half_nei - want_contrastive
    # Interleave contrastive + unused in-partition GWAS SNPs while hitting palindromic target!
    def _mix_list(c_pal: list, c_non: list, u_pal: list, u_non: list) -> list[tuple[dict[str, Any], bool]]:
        out: list[tuple[dict[str, Any], bool]] = []
        pal_pool = [(p, True) for p in c_pal] + [(p, False) for p in u_pal]
        # Take ~half of desired palindromes from contrastive, half from unused (with fallback)
        cp_want = min(len(c_pal), (want_pal_absent + 1) // 2)
        up_want = min(len(u_pal), want_pal_absent - cp_want)
        if cp_want + up_want < want_pal_absent:
            extra_c = min(len(c_pal) - cp_want, want_pal_absent - cp_want - up_want)
            cp_want += extra_c
            up_want = min(len(u_pal), want_pal_absent - cp_want)
        out.extend((p, True) for p in c_pal[:cp_want])
        out.extend((p, False) for p in u_pal[:up_want])
        cn_want = max(0, want_contrastive - cp_want)
        un_want = max(0, want_unused - up_want)
        out.extend((p, True) for p in c_non[:cn_want])
        out.extend((p, False) for p in u_non[:un_want])
        # Overflow fallbacks (strictly in-partition GWAS passports, never leftover non-GWAS bin!)
        out.extend((p, True) for p in c_non[cn_want:])
        out.extend((p, False) for p in u_non[un_want:])
        out.extend((p, True) for p in c_pal[cp_want:])
        out.extend((p, False) for p in u_pal[up_want:])
        return out

    nei_ordered = _mix_list(contrastive_pal, contrastive_nonpal, unused_pal_ip, unused_nonpal_ip)
    full_xml_cache: dict[str, str] = {}

    def _full_xml_text(pmcid_k: str) -> str:
        if pmcid_k not in full_xml_cache:
            full_xml_cache[pmcid_k] = _full_article_text(articles[pmcid_k])
        return full_xml_cache[pmcid_k]

    abs_ep_counts: Counter[str] = Counter()
    abs_pmcid_cnt: Counter[str] = Counter()
    clean_arts = [
        a for a in p_arts
        if a.get("tables") and a.get("passages") and _ep_for(a["pmcid"])
        and not _is_mr_or_unvetted(a)
        and not _is_case_only_or_biomarker_table(a["tables"][0])
        and not _BASELINE_TBL_RE.search(str(a["tables"][0].get("caption") or ""))
    ]
    rng.shuffle(clean_arts)
    nei_absent_list: list[dict[str, Any]] = []
    absent_used_rs: set[str] = set()
    absent_contrastive_n = 0
    for pp, is_contrastive in nei_ordered:
        if len(nei_absent_list) >= half_nei:
            break
        rsid = pp["rsid"]
        if rsid in forbidden_rs or rsid in absent_used_rs:
            continue
        aliases = [str(al) for al in pp.get("aliases") or ()]
        found = None

        def _abs_rank(a: dict[str, Any]) -> tuple[int, int, float]:
            pm = a["pmcid"]
            ep0 = _ep_for(pm, a["tables"][0]["table_id"]) or _ep_for(pm) or ""
            w0 = float(sr_ep_weights.get(ep0, 0))
            if w0 > 0.0:
                tgt0 = (w0 * float(half_nei)) / total_sr_w
                def0 = tgt0 - float(abs_ep_counts[ep0])
                rk = 0 if def0 > 0.0 else (1 if def0 > -1.0 else 2)
            else:
                def0 = -1.0
                rk = 2
            return (rk, abs_pmcid_cnt[pm], -def0)

        ranked_clean = sorted(clean_arts, key=_abs_rank)
        rs_word_re = re.compile(rf"(?<![A-Za-z0-9])(?:{'|'.join(re.escape(x) for x in [rsid, *aliases])})(?![A-Za-z0-9])", re.I)
        for art in ranked_clean[:100]:
            if art["pmcid"] in present_rs_pmcs.get(rsid, ()):
                continue
            tbl = art["tables"][0]
            if SB._header_dups([str(h) for h in tbl.get("headers", [])]):
                continue
            # Strictly verify rsid AND all aliases are absent from the FULL XML (title, passages, tables, captions)!
            if rs_word_re.search(_full_xml_text(art["pmcid"])):
                continue
            t_trim, _ = B._trim_table_window(tbl, 0, window=B.WINDOW_ROWS)
            if any(len(r) != len(t_trim["headers"]) for r in t_trim["rows"]):
                continue
            passages = [{"span_id": f"P{i + 1}", "section": "", "text": str(p.get("text", ""))} for i, p in enumerate(B._select_passages(art, rng=rng))]
            ep = _ep_for(art["pmcid"], tbl["table_id"])
            if not ep:
                continue
            probe = {
                "variant_passport": pp,
                "source_packet": B._source_packet(art, passages, [t_trim]),
                "audit_spec": B._neutral_spec(),
            }
            rep = audit_item(probe)
            if rep.hard_defects or not rep.absent_variant:
                continue
            found = (art, passages, t_trim, ep)
            break
        if found is None:
            continue
        art, passages, t_trim, ep = found
        t_trim["table_id"] = "T1"
        fwd = pp["forward_alleles"]
        allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        direction = "increases" if len(nei_absent_list) % 2 == 0 else "decreases"
        it = {
            "schema_version": SCHEMA_V04,
            "item_id": next_id(),
            "split_component_id": comp_of_pmcid[art["pmcid"]],
            "mutation_operator": "natural.scope_mismatch.absent_rsid",
            "variant_passport": pp,
            "candidate_claim": _claim_dict_v04(
                rsid, allele, other, direction, ep,
                is_train=is_train, template_idx=next_tidx("NOT_ENOUGH_INFO", direction),
            ),
            "source_packet": B._source_packet(art, passages, [t_trim]),
            "audit_spec": B._neutral_spec(),
            "gold": B._gold("NOT_ENOUGH_INFO", []),
        }
        _attach_anchor_context(it)
        if B._fit_prompt_budget(it):
            try:
                C.validate_dataset_item(it)
                nei_absent_list.append(it)
                absent_used_rs.add(rsid)
                if is_contrastive:
                    absent_contrastive_n += 1
                abs_ep_counts[ep] += 1
                abs_pmcid_cnt[art["pmcid"]] += 1
            except Exception:
                pass

    # Exact-size assertions
    assert len(sup_list) == sr_target, f"{split_name} SUP={len(sup_list)}/{sr_target}"
    assert len(ref_list) == sr_target, f"{split_name} REF={len(ref_list)}/{sr_target}"
    assert len(nei_hard_list) == half_nei, f"{split_name} NEI_HARD={len(nei_hard_list)}/{half_nei}"
    assert len(nei_absent_list) == half_nei, f"{split_name} NEI_ABS={len(nei_absent_list)}/{half_nei}"
    for code in C.DEFECT_CODES:
        assert len(halt_by_code[code]) == per_code_target, f"{split_name} {code}={len(halt_by_code[code])}/{per_code_target}"

    all_items = sup_list + ref_list + nei_hard_list + nei_absent_list + [
        x for code in C.DEFECT_CODES for x in halt_by_code[code]
    ]
    rng.shuffle(all_items)
    for i, it in enumerate(all_items):
        it["item_id"] = f"{split_name}-v04-{i:04d}"

    # Verify zero curated-only endpoint leakage in wrong_endpoint!
    we_items = [x for x in all_items if x["mutation_operator"] == "natural.scope_mismatch.wrong_endpoint"]
    we_overlap = sum(1 for x in we_items if x["candidate_claim"]["phenotype"] in empirical_split_ep_set)
    assert we_overlap == len(we_items), f"{split_name}: {we_overlap}/{len(we_items)} wrong_endpoint in positive pool"

    # Also mirror true model/specimen phrases onto a matched slice of HALT_DEFECT?
    # Check: if SR carries 4x as many true serum/plasma/dominant/additive claims as HARD_NEI,
    # keeping exact 1:4 ratio on HALT_DEFECT too (matching SR's exact rate!) eliminates 4-class
    # model/specimen leakage completely.
    meta = {
        "anchor_used_counts": dict(sorted(anchor_used_counts.items())),
        "empirical_positive_endpoints": len(empirical_split_ep_set),
        "wrong_endpoint_in_positive_pool": f"{we_overlap}/{len(we_items)}",
        "nei_breakdown": dict(Counter(x["mutation_operator"] for x in nei_hard_list + nei_absent_list)),
        "mirrored_sr_model_count": len(sr_model_cands),
        "mirrored_sr_specimen_count": len(sr_spec_cands),
        "halt_ms_unmatched": {f"{k[0]}:{k[1]}": v for k, v in halt_ms_remaining.items() if v > 0},
        "abs_ms_unmatched": {},
        "hard_nei_palindromic_count": sum(1 for x in nei_hard_list if x["variant_passport"]["palindromic"]),
        "absent_nei_palindromic_count": sum(1 for x in nei_absent_list if x["variant_passport"]["palindromic"]),
        "absent_nei_contrastive_count": absent_contrastive_n,
        "absent_nei_unused_in_part_count": len(nei_absent_list) - absent_contrastive_n,
        "filter_counts": dict(sorted(filter_counts.items())),
    }
    return all_items, meta


def make_terse_think_v04(item: Mapping[str, Any]) -> str:
    """Terse grounded <think>...</think> following the 5-step tree with anchor_context & hard-NEI reasoning."""
    vp = item["variant_passport"]
    cl = item["candidate_claim"]
    g = item["gold"]
    rsid = vp["rsid"]
    fwd = "/".join(vp["forward_alleles"])
    ep = cl["phenotype"]
    v = g["verdict"]
    codes = g["defect_codes"]
    lines = [
        f"Check {rsid} (forward {fwd}, palindromic={vp['palindromic']}). Claim: {cl['effect_allele_forward']} {cl['claimed_direction']} risk of {ep}.",
    ]
    if v == "HALT_DEFECT":
        code = codes[0]
        if code == "PROVENANCE_UNVERIFIED":
            if g["critical_prose_spans"]:
                p = g["critical_prose_spans"][0]
                lines.append(f"Step 1 (Provenance): {p['source_id']} flags retraction/corrigendum/version issue: \"{p['spans'][0]}\" -> HALT_DEFECT [PROVENANCE_UNVERIFIED].")
            else:
                lines.append("Step 1 (Provenance): HEADER metadata flags expected-identifier mismatch or standalone editorial notice title -> HALT_DEFECT [PROVENANCE_UNVERIFIED].")
        elif code == "VARIANT_IDENTITY_MISMATCH":
            allowed = ", ".join([rsid, *(vp.get("aliases") or [])])
            c0 = g["critical_table_cells"][0]
            lines.append(f"Step 2 (Identity): passport allows {{{allowed}}}, but {c0['source_id']} row '{c0['row_label']}' reports a non-alias rsID -> HALT_DEFECT [VARIANT_IDENTITY_MISMATCH].")
        elif code == "AMBIGUOUS_ORIENTATION":
            lines.append(f"Step 2 (Orientation): {rsid} is palindromic ({fwd}) with no explicit {{hgvs_spdi, flanking_seq, build_strand_ref_alt}} anchor (EAF never resolves strand) -> HALT_DEFECT [AMBIGUOUS_ORIENTATION].")
        elif code == "TABLE_DEFECT":
            c0 = g["critical_table_cells"][0]
            op = item.get("mutation_operator", "")
            if c0["row_label"] == C.HEADER_ROW_SENTINEL:
                why = f"header row repeats `{c0['col_header']}` (case-sensitive duplicate/typo)"
            elif "shifted" in op:
                why = f"shifted spacer header misaligns `{c0['col_header']}` on row '{c0['row_label']}'"
            else:
                why = f"decisive column `{c0['col_header']}` is missing/blank on row '{c0['row_label']}'"
            lines.append(f"Step 4 (Table): {c0['source_id']} {why} -> HALT_DEFECT [TABLE_DEFECT].")
        elif code == "DATA_INCONSISTENCY":
            t = g["audit_targets"]
            if "printed_total" in t and "recomputed_total" in t:
                lines.append(f"Step 4 (Math): printed total={t['printed_total']['expected']} != recomputed sum={t['recomputed_total']['expected']} -> HALT_DEFECT [DATA_INCONSISTENCY].")
            elif "ci_low" in t and "ci_high" in t:
                est, lo, hi = t["point_estimate"]["expected"], t["ci_low"]["expected"], t["ci_high"]["expected"]
                why = "nonpositive OR<=0" if est <= 0 else (f"{est} < CI_low {lo}" if est < lo else f"{est} > CI_high {hi}")
                lines.append(f"Step 4 (Math): OR={est} vs 95% CI [{lo}, {hi}] -> {why} -> HALT_DEFECT [DATA_INCONSISTENCY].")
            else:
                lines.append(f"Step 4 (Math): row carries impossible nonpositive SE/estimate -> HALT_DEFECT [DATA_INCONSISTENCY].")
        elif code == "DESIGN_CONFOUNDING":
            p = g["critical_prose_spans"][0]
            lines.append(f"Step 4 (Design): {p['source_id']} reports design confounding: \"{p['spans'][0]}\" -> HALT_DEFECT [DESIGN_CONFOUNDING].")
    elif v == "NOT_ENOUGH_INFO":
        op = item.get("mutation_operator", "")
        det = item.get("scope_mismatch_detail") or {}
        if op == "natural.scope_mismatch.wrong_endpoint":
            lines.append(
                f"Steps 1-2 pass. Step 3 (Scope): {rsid} is cleanly reported, but packet studies "
                f"'{det.get('true_endpoint', 'a different endpoint')}', NOT claimed '{ep}' -> NOT_ENOUGH_INFO."
            )
        elif op == "natural.scope_mismatch.wrong_model":
            lines.append(
                f"Steps 1-2 pass. Step 3 (Scope): {rsid} is cleanly reported under {det.get('true_model')} model, "
                f"NOT claimed {det.get('claimed_model')} model -> NOT_ENOUGH_INFO."
            )
        elif op == "natural.scope_mismatch.wrong_specimen":
            lines.append(
                f"Steps 1-2 pass. Step 3 (Scope): {rsid} is cleanly reported in {det.get('true_specimen')}, "
                f"NOT claimed {det.get('claimed_specimen')} -> NOT_ENOUGH_INFO."
            )
        else:
            lines.append(f"Steps 1-2 pass. Step 3 (Scope): clean packet does not report {rsid} or aliases {vp.get('aliases', [])} -> NOT_ENOUGH_INFO.")
    else:
        t = g["audit_targets"]
        est, lo, hi = t["point_estimate"]["expected"], t["ci_low"]["expected"], t["ci_high"]["expected"]
        paper_ea, paper_fwd_ea, orient = B._resolve_sr_paper_strand(dict(item))
        claim_ea = str(cl["effect_allele_forward"]).upper()
        cdir = str(cl["claimed_direction"])
        paper_dir = "increase" if est > 1.0 else "decrease"
        claim_actual_dir = paper_dir if claim_ea == paper_fwd_ea else ("decrease" if paper_dir == "increase" else "increase")
        expect_v = "SUPPORTS" if claim_actual_dir == cdir else "REFUTES"
        if expect_v != v:
            raise ValueError(
                f"SR algebra mismatch on {item.get('item_id')}: paper={paper_ea}/{paper_fwd_ea} "
                f"OR={est} vs claim={claim_ea} {cdir} expected {expect_v}, got {v}"
            )
        anc_note = ""
        ac = item.get("anchor_context")
        if ac:
            anc_note = (
                f" Anchor ({ac.get('anchor_type')} in {ac.get('anchor_source_id')}): "
                f"forward ref={ac.get('forward_ref')} alt={ac.get('forward_alt')}."
            )
        strand_note = ""
        if orient == "COMPLEMENT_MAPPED":
            strand_note = f" Paper allele {paper_ea} maps via reverse complement to forward {paper_fwd_ea}."
        match_word = "matches" if v == "SUPPORTS" else "contradicts"
        if claim_ea == paper_fwd_ea:
            cmp_text = f"({paper_dir} for {paper_fwd_ea} on {ep}); claim says {claim_ea} {cdir} ({match_word}) -> {v}."
        else:
            cmp_text = (
                f"({paper_dir} for {paper_fwd_ea} on {ep}), so opposite allele {claim_ea} has inverted direction "
                f"{claim_actual_dir}; claim says {claim_ea} {cdir} ({match_word}) -> {v}."
            )
        lines.append(
            f"Steps 1-4 pass.{anc_note}{strand_note} Step 5 (Evidence): OR={est}, 95% CI [{lo}, {hi}] excludes 1.0 {cmp_text}"
        )
    return "<think>\n" + "\n".join(lines) + "\n</think>"


def _stratified_sft_v04(train_items: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []

    def _pick(pool: list[dict[str, Any]], k: int, key_fn) -> list[dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for x in pool:
            buckets[str(key_fn(x))].append(x)
        for arr in buckets.values():
            rng.shuffle(arr)
        out: list[dict[str, Any]] = []
        keys = sorted(buckets)
        idx = 0
        while len(out) < k and keys:
            prog = False
            for bk in keys:
                if idx < len(buckets[bk]) and len(out) < k:
                    out.append(buckets[bk][idx])
                    prog = True
            if not prog:
                break
            idx += 1
        return out

    # SUPPORTS / REFUTES (180 each): 30 anchored pal + 150 nonpal
    for verdict in ("SUPPORTS", "REFUTES"):
        sub = [x for x in train_items if x["gold"]["verdict"] == verdict]
        pals = [x for x in sub if x["variant_passport"]["palindromic"]]
        nonp = [x for x in sub if not x["variant_passport"]["palindromic"]]
        want_p = min(30, len(pals))
        selected.extend(_pick(pals, want_p, lambda x: x.get("anchor_operator", "")))
        selected.extend(_pick(nonp, 180 - want_p, lambda x: x["candidate_claim"]["claimed_direction"]))

    # NOT_ENOUGH_INFO (180): 90 absent_rsid + 90 hard_present_NEI (stratified across wrong_endpoint/model/specimen)
    nei = [x for x in train_items if x["gold"]["verdict"] == "NOT_ENOUGH_INFO"]
    n_abs = [x for x in nei if x["mutation_operator"] == "natural.scope_mismatch.absent_rsid"]
    n_hard = [x for x in nei if x["mutation_operator"] != "natural.scope_mismatch.absent_rsid"]
    selected.extend(_pick(n_abs, 90, lambda x: (x["variant_passport"]["palindromic"], x["candidate_claim"]["claimed_direction"])))
    selected.extend(_pick(n_hard, 90, lambda x: x["mutation_operator"]))

    # HALT_DEFECT (60 per code = 360)
    for code in C.DEFECT_CODES:
        sub = [x for x in train_items if x["gold"]["defect_codes"] == [code]]
        nats = [x for x in sub if x["mutation_operator"].startswith("natural.")]
        syns = [x for x in sub if not x["mutation_operator"].startswith("natural.")]
        if code in ("PROVENANCE_UNVERIFIED", "TABLE_DEFECT", "DATA_INCONSISTENCY"):
            take_n = min(len(nats), 20)
            selected.extend(nats[:take_n])
            selected.extend(_pick(syns, 60 - take_n, lambda x: x["mutation_operator"]))
        else:
            selected.extend(_pick(sub, 60, lambda x: x["candidate_claim"]["claimed_direction"]))

    rng.shuffle(selected)
    return selected


def _export_sft_v04(train_items: list[dict[str, Any]], rng: random.Random) -> tuple[int, int, dict[str, Any]]:
    selected = _stratified_sft_v04(train_items, rng)
    sft_n = dropped_len = 0
    think_lens: list[int] = []
    total_lens: list[int] = []
    submodes: Counter[str] = Counter()
    with SFT_OUT.open("w", encoding="utf-8") as fh:
        for it in selected:
            msgs = [
                {"role": "system", "content": C.OUTPUT_CONTRACT_PROMPT},
                {"role": "user", "content": json.dumps(C.serialize_prompt_item(it, redact_source=False, include_anchor_context=True), ensure_ascii=False, sort_keys=True)},
            ]
            think = make_terse_think_v04(it)
            ans_json = B._build_assistant_json(it)
            assistant = f"{think}\n{ans_json}"
            br = G.grade_completion(assistant, it)
            if br.parse_error is not None or br.r_verdict <= 0:
                raise RuntimeError(f"SFT target failed grading on {it['item_id']} ({it['mutation_operator']}): {br}")
            if it["gold"]["verdict"] != "NOT_ENOUGH_INFO" and not br.critical_hit:
                raise RuntimeError(f"SFT target missed critical_hit on {it['item_id']} ({it['mutation_operator']}): {br}")
            est_think = B._est_tokens(think)
            est_total = B._est_tokens(msgs[0]["content"]) + B._est_tokens(msgs[1]["content"]) + B._est_tokens(assistant) + 32
            if est_total > B.MAX_SFT_EST_TOKENS:
                dropped_len += 1
                continue
            fh.write(json.dumps({
                "item_id": it["item_id"],
                "enable_thinking": True,
                "messages": [*msgs, {"role": "assistant", "content": assistant}],
                "est_total_tokens": est_total,
                "est_think_tokens": est_think,
            }, ensure_ascii=False) + "\n")
            sft_n += 1
            think_lens.append(est_think)
            total_lens.append(est_total)
            submodes[it.get("anchor_operator") or it["mutation_operator"]] += 1
    think_lens.sort()
    total_lens.sort()
    return sft_n, dropped_len, {
        "est_think_tokens": {"min": think_lens[0], "p50": think_lens[len(think_lens) // 2], "max": think_lens[-1]},
        "est_total_tokens": {"min": total_lens[0], "p50": total_lens[len(total_lens) // 2], "max": total_lens[-1]},
        "submode_counts": dict(sorted(submodes.items())),
    }


def check_passage_metadata_shortcuts(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """CI gate verifying zero section-tag, len==5, or lone-1-sentence-injection shortcuts."""
    non_empty_sec = 0
    over_4 = 0
    halt_lens: list[int] = []
    nonhalt_lens: list[int] = []
    injected_single_sent = 0
    injected_checked = 0
    for it in items:
        sp = it.get("source_packet") or {}
        ps = sp.get("passages") or []
        if len(ps) > B.MAX_PASSAGES:
            over_4 += 1
        if (it.get("gold") or {}).get("verdict") == "HALT_DEFECT":
            halt_lens.append(len(ps))
        else:
            nonhalt_lens.append(len(ps))
        for p in ps:
            if str(p.get("section") or "") != "":
                non_empty_sec += 1
        # Check spliced injected passages (prose defect spans and anchor_context) sit inside >=2-sentence host
        by_sid = {str(p.get("span_id")): str(p.get("text") or "") for p in ps}
        multi_avail = sum(1 for t in by_sid.values() if len(NS._sentences(t)) >= 2) > 0
        sids_to_check: set[str] = set()
        for pe in (it.get("gold") or {}).get("critical_prose_spans") or []:
            if pe.get("source_id") in by_sid:
                sids_to_check.add(str(pe["source_id"]))
        ac = it.get("anchor_context")
        if isinstance(ac, Mapping) and ac.get("anchor_source_id") in by_sid:
            sids_to_check.add(str(ac["anchor_source_id"]))
        if sids_to_check and it.get("mutation_operator", "").startswith(("heldout.", "train.", "natural.retracted")):
            for sid in sids_to_check:
                injected_checked += 1
                if multi_avail and len(NS._sentences(by_sid[sid])) < 2:
                    injected_single_sent += 1
    mean_h = sum(halt_lens) / max(1, len(halt_lens))
    mean_nh = sum(nonhalt_lens) / max(1, len(nonhalt_lens))
    delta = abs(mean_h - mean_nh) if (halt_lens and nonhalt_lens) else 0.0
    passed = (non_empty_sec == 0) and (over_4 == 0) and (delta <= 0.05) and (injected_single_sent == 0)
    return {
        "passed": bool(passed),
        "non_empty_section_count": non_empty_sec,
        "max_passages": max((len((x.get("source_packet") or {}).get("passages") or []) for x in items), default=0),
        "over_4_passages_count": over_4,
        "mean_passages_halt": round(mean_h, 4),
        "mean_passages_nonhalt": round(mean_nh, 4),
        "mean_passages_delta": round(delta, 4),
        "injected_checked": injected_checked,
        "injected_single_sentence_host_count": injected_single_sent,
    }


def _export_double_code_60_v04(gold_items: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    """Fix 6: Zero-overlap fresh stratified 60-item blind subset (dc-v04d-001..060)."""
    prior_pairs: dict[str, set[tuple[str, str]]] = {}
    all_prior: set[tuple[str, str]] = set()
    for p in PRIOR_BLIND_PACKS:
        if not p.exists():
            continue
        s_p: set[tuple[str, str]] = set()
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["source_packet"]["document_header"]["pmcid"], r["variant_passport"]["rsid"])
            s_p.add(key)
            all_prior.add(key)
        prior_pairs[p.name] = s_p

    def _pair(it: Mapping[str, Any]) -> tuple[str, str]:
        return (it["source_packet"]["document_header"]["pmcid"], it["variant_passport"]["rsid"])

    def _pick_unseen(pool: list[dict[str, Any]], k: int, label: str, shortfalls: dict[str, Any]) -> list[dict[str, Any]]:
        unseen = [x for x in pool if _pair(x) not in all_prior]
        seen = [x for x in pool if _pair(x) in all_prior]
        rng.shuffle(unseen)
        rng.shuffle(seen)
        if len(unseen) < k:
            shortfalls[label] = {"requested": k, "unseen_available": len(unseen), "reused": k - len(unseen)}
        return (unseen + seen)[:k]

    picked: list[dict[str, Any]] = []
    shortfalls: dict[str, Any] = {}
    for v in ("SUPPORTS", "REFUTES"):
        sub = [x for x in gold_items if x["gold"]["verdict"] == v]
        picked.extend(_pick_unseen(sub, 12, v, shortfalls))
    n_abs = [x for x in gold_items if x["mutation_operator"] == "natural.scope_mismatch.absent_rsid"]
    n_ep = [x for x in gold_items if x["mutation_operator"] == "natural.scope_mismatch.wrong_endpoint"]
    picked.extend(_pick_unseen(n_abs, 6, "NEI:absent_rsid", shortfalls))
    picked.extend(_pick_unseen(n_ep, 6, "NEI:wrong_endpoint", shortfalls))
    for code in C.DEFECT_CODES:
        sub = [x for x in gold_items if x["gold"]["defect_codes"] == [code]]
        picked.extend(_pick_unseen(sub, 4, f"HALT:{code}", shortfalls))
    assert len(picked) == 60
    rng.shuffle(picked)
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    with DC_BLIND_OUT.open("w", encoding="utf-8") as fb, DC_KEY_OUT.open("w", encoding="utf-8") as fk:
        for i, it in enumerate(picked):
            blind_id = f"dc-v04d-{i + 1:03d}"
            fb.write(json.dumps({"blind_id": blind_id, **C.serialize_prompt_item(it, redact_source=False, include_anchor_context=True)}, ensure_ascii=False) + "\n")
            fk.write(json.dumps({
                "blind_id": blind_id,
                "item_id": it["item_id"],
                "verdict": it["gold"]["verdict"],
                "defect_codes": it["gold"]["defect_codes"],
                "mutation_operator": it["mutation_operator"],
            }, ensure_ascii=False) + "\n")
    chosen_pairs = {_pair(it) for it in picked}
    overlap_vs_prior = {name: len(chosen_pairs & sp) for name, sp in prior_pairs.items()}
    return {
        "n": 60,
        "seed": SEED_DC_V04D,
        "blind_path": str(DC_BLIND_OUT),
        "key_path": str(DC_KEY_OUT),
        "overlap_vs_prior_packs": overlap_vs_prior,
        "overlap_total_union": len(chosen_pairs & all_prior),
        "unseen_shortfalls": shortfalls,
        "nei_breakdown": dict(Counter(x["mutation_operator"] for x in picked if x["gold"]["verdict"] == "NOT_ENOUGH_INFO")),
        "class_counts": dict(Counter(x["gold"]["verdict"] for x in picked)),
        "defect_code_counts": dict(Counter(c for x in picked for c in x["gold"]["defect_codes"])),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GenoHalt v0.4 dataset builder")
    ap.add_argument("--seed", type=int, default=SEED_V04)
    ap.add_argument("--export-trl-only", action="store_true")
    ap.add_argument("--skip-blind-pack", action="store_true", help="Do not overwrite archived double_code_60_v04d_* files")
    args = ap.parse_args(argv)

    if args.export_trl_only:
        n = B.export_trl_only(TRAIN_OUT, TRL_OUT)
        digest = hashlib.sha256(TRL_OUT.read_bytes()).hexdigest()
        print(json.dumps({"trl_rows": n, "path": str(TRL_OUT), "sha256": digest}, indent=2))
        return 0

    overlaps_tmpl = MUT.check_template_fourgram_disjointness()
    assert not overlaps_tmpl, f"Template 4-gram overlap: {overlaps_tmpl}"

    rng = random.Random(args.seed)
    v03 = _load_v03_forbidden()
    v03_all_pmc = v03["smoke"]["pmcids"] | v03["val"]["pmcids"] | v03["gold"]["pmcids"] | v03["train"]["pmcids"]
    v03_held_pmc = v03["smoke"]["pmcids"] | v03["val"]["pmcids"] | v03["gold"]["pmcids"]
    v03_smoke_rs = v03["smoke"]["rsids"]

    articles, passports, cands, _triage, ep_by_pmcid, ep_lookup = _load_v04_corpus()
    prov_pmcids = {
        r["pmcid"] for r in csv.DictReader((MANIFESTS / "v0.4-license-ledger.csv").open(encoding="utf-8"))
        if str(r.get("has_prov_primary")).lower() == "true" and r["pmcid"] in articles
    }
    # Verified in_v03==False standalone Corrigendum primary with audited rs1800566 / rs6721961 rows
    if "PMC5468567" in articles and "PMC5468567" not in v03_all_pmc:
        ep_by_pmcid["PMC5468567"] = "diabetes and obesity"
        ep_lookup["PMC5468567"] = "diabetes and obesity"
        prov_pmcids.add("PMC5468567")

    # Index candidates per PMCID (excluding smoke_v0.3.1 PMCIDs and rsIDs).
    # Partition strictly by PMCID first (so unused rows of 50-SNP tables never create a 757-doc hub),
    # forbid selected rsIDs from earlier splits in later splits, and then compute final connected
    # split_component_id over the ACTUAL selected (pmcid, rsid) edges.
    elig_pmcids = sorted(p for p in articles if p not in v03["smoke"]["pmcids"])
    cands_by_pmcid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cands:
        if c["pmcid"] in articles and c["pmcid"] not in v03["smoke"]["pmcids"] and c["rsid"] not in v03_smoke_rs:
            cands_by_pmcid[c["pmcid"]].append(c)

    sr_by_pmcid: dict[str, int] = {}
    pal_by_pmcid: dict[str, int] = {}
    sr_pal_by_pmcid: dict[str, int] = {}
    halt_by_pmcid: dict[str, int] = {}
    for p in elig_pmcids:
        seen_r: set[str] = set()
        seen_p: set[str] = set()
        seen_sp: set[str] = set()
        seen_h: set[str] = set()
        art = articles[p]
        mr_or_unv = _is_mr_or_unvetted(art)
        for c in cands_by_pmcid.get(p, []):
            r = c["rsid"]
            ep_c = (
                str(c["canonical_endpoint"]) if c.get("canonical_endpoint")
                else (ep_lookup.get(f"{p}|{c['table_id']}") or ep_lookup.get(p) or ep_by_pmcid.get(p))
            )
            if r not in passports or not ep_c:
                continue
            pp = passports[r]
            t = next((x for x in art.get("tables", []) if x["table_id"] == c["table_id"]), None)
            if t is None or c["row_idx"] >= len(t["rows"]) or len(t["rows"][c["row_idx"]]) != len(t["headers"]):
                continue
            row_raw = [str(x) for x in t["rows"][c["row_idx"]]]
            re_or = _reextract_allelic_or_from_row(t["headers"], row_raw)
            if re_or is None:
                continue
            c_chk = {**c, **re_or}
            if pp.get("palindromic"):
                if not mr_or_unv:
                    seen_p.add(r)
            else:
                if not mr_or_unv:
                    seen_h.add(r)
            if (
                not mr_or_unv
                and not _is_case_only_or_biomarker_table(t)
                and not _has_pipe_endpoint_conflict(str(re_or["col"]), ep_c, t["headers"])
                and not _has_mixed_allele_convention(t["headers"], str(re_or["col"]))
                and not _has_duplicate_or_across_alleles(t, c["row_idx"], r, re_or["est_cell"], float(re_or["est"]))
                and re_or["ci_excludes_one"]
                and not c.get("or_mismatch_quarantined")
                and not c.get("hard_math_defect")
            ):
                ea = parse_effect_allele_v04(p, t["headers"], row_raw, pp)
                if ea is not None and not OQ.check_eaf_gnomad_mismatch(c_chk, art, pp, ea):
                    q_recs, has_hard = OQ.check_candidate_or_mismatch(c_chk, art, pp)
                    if not q_recs and not has_hard:
                        seen_r.add(r)
                        if pp.get("palindromic"):
                            seen_sp.add(r)
        sr_by_pmcid[p] = len(seen_r)
        pal_by_pmcid[p] = len(seen_p)
        sr_pal_by_pmcid[p] = len(seen_sp)
        halt_by_pmcid[p] = len(seen_h)

    # GOLD PMCIDs: 100% strictly disjoint from ALL 4 v0.3 splits!
    fresh_pmcids = [p for p in elig_pmcids if p not in v03_all_pmc]
    train_v03_only_pmcids = [p for p in elig_pmcids if p in v03["train"]["pmcids"] and p not in v03_held_pmc]
    rng.shuffle(fresh_pmcids)
    rng.shuffle(train_v03_only_pmcids)

    gold_pmcs: set[str] = set()
    val_pmcs: set[str] = set()
    train_pmcs: set[str] = set()

    # 1) Gold takes fresh provenance primaries first, then ALL fresh palindromic SR PMCIDs (17 PMCIDs, 21 rows!),
    #    then fresh clean SR PMCIDs until reaching >= 185 SR rows (leaving room for 150 unique gold SR rows),
    #    plus fresh natural TABLE/DATA/AMBIGUOUS/NEI articles.
    fresh_prov_p = [p for p in fresh_pmcids if p in prov_pmcids and p in ep_by_pmcid]
    if "PMC5468567" in fresh_prov_p:
        gold_pmcs.add("PMC5468567")
        fresh_prov_p = [p for p in fresh_prov_p if p != "PMC5468567"]
    for i, p in enumerate(fresh_prov_p):
        if i % 4 == 3 and len([x for x in val_pmcs if x in prov_pmcids]) < 2:
            val_pmcs.add(p)
        else:
            gold_pmcs.add(p)

    fresh_rem = [p for p in fresh_pmcids if p not in gold_pmcs and p not in val_pmcs]
    g_sr = sum(sr_by_pmcid[p] for p in gold_pmcs)
    g_sp = sum(sr_pal_by_pmcid[p] for p in gold_pmcs)
    for p in sorted(fresh_rem, key=lambda x: (-int(sr_pal_by_pmcid[x] > 0), -sr_pal_by_pmcid[x], -sr_by_pmcid[x], rng.random())):
        if sr_pal_by_pmcid[p] > 0 and g_sp < 30:
            gold_pmcs.add(p); g_sr += sr_by_pmcid[p]; g_sp += sr_pal_by_pmcid[p]
        elif sr_by_pmcid[p] > 0 and g_sr < 230:
            gold_pmcs.add(p); g_sr += sr_by_pmcid[p]

    # Route remaining fresh SR PMCIDs to val_v0.4 first!
    for p in sorted([x for x in fresh_pmcids if x not in gold_pmcs and x not in val_pmcs], key=lambda x: (-sr_by_pmcid[x], rng.random())):
        if sr_by_pmcid[p] > 0:
            val_pmcs.add(p)

    # Top up val_v0.4 SR (needs 75 unique SR rows incl. 10 palindromic SR) from train_v0.3.2-only PMCIDs (disjoint from v0.3 heldout!)
    v_sr = sum(sr_by_pmcid[p] for p in val_pmcs)
    v_sp = sum(sr_pal_by_pmcid[p] for p in val_pmcs)
    for p in sorted(train_v03_only_pmcids, key=lambda x: (-int(sr_pal_by_pmcid[x] > 0 and v_sp < 18), -min(sr_by_pmcid[x], 10), rng.random())):
        if sr_pal_by_pmcid[p] > 0 and v_sp < 18:
            val_pmcs.add(p); v_sr += sr_by_pmcid[p]; v_sp += sr_pal_by_pmcid[p]
        elif sr_by_pmcid[p] > 0 and v_sr < 130:
            val_pmcs.add(p); v_sr += sr_by_pmcid[p]

    # Add fresh non-SR articles (palindromes + natural TABLE/DATA + clean NEI papers) to gold & val
    fresh_non_sr = [p for p in fresh_pmcids if p not in gold_pmcs and p not in val_pmcs]
    g_pal = sum(pal_by_pmcid[p] for p in gold_pmcs)
    v_pal = sum(pal_by_pmcid[p] for p in val_pmcs)
    g_h = sum(halt_by_pmcid[p] for p in gold_pmcs)
    v_h = sum(halt_by_pmcid[p] for p in val_pmcs)
    for p in fresh_non_sr:
        if p in ep_by_pmcid and pal_by_pmcid[p] > 0 and g_pal < 50:
            gold_pmcs.add(p); g_pal += pal_by_pmcid[p]
        elif p in ep_by_pmcid and pal_by_pmcid[p] > 0 and v_pal < 35:
            val_pmcs.add(p); v_pal += pal_by_pmcid[p]
        elif p in ep_by_pmcid and g_h < 220 and halt_by_pmcid[p] > 0:
            gold_pmcs.add(p); g_h += halt_by_pmcid[p]
        elif p in ep_by_pmcid and v_h < 120 and halt_by_pmcid[p] > 0:
            val_pmcs.add(p); v_h += halt_by_pmcid[p]
        elif len(gold_pmcs) < 180 and p in ep_by_pmcid and articles[p].get("tables"):
            gold_pmcs.add(p)
        elif len(val_pmcs) < 90 and p in ep_by_pmcid and articles[p].get("tables"):
            val_pmcs.add(p)
    if v_pal < 35:
        for p in train_v03_only_pmcids:
            if p not in gold_pmcs and p not in val_pmcs and p in ep_by_pmcid and pal_by_pmcid[p] > 0:
                val_pmcs.add(p); v_pal += pal_by_pmcid[p]
                if v_pal >= 35:
                    break

    # Everything else goes to train_v0.4 (100% PMCID-disjoint from gold_v0.4, val_v0.4, and smoke_v0.3.1!)
    for p in elig_pmcids:
        if p not in gold_pmcs and p not in val_pmcs:
            train_pmcs.add(p)

    # Guarantee zero overlap with v0.3 heldout for val_v0.4? Wait: val_v0.4 only uses fresh_pmcids + train_v03_only_pmcids!
    assert not (gold_pmcs & v03_all_pmc), "gold_v0.4 PMCID touched v0.3!"
    assert not (val_pmcs & v03_held_pmc), "val_v0.4 PMCID touched v0.3 heldout!"
    comp_of_pmcid = {p: f"tmp-{p}" for p in elig_pmcids}

    print(
        f"[v04-build] PMCID partition: gold={len(gold_pmcs)} (sr={g_sr} sp={g_sp} pal={g_pal} h={g_h}), "
        f"val={len(val_pmcs)} (sr={v_sr} sp={v_sp} pal={v_pal} h={v_h}), train={len(train_pmcs)}",
        flush=True,
    )

    # Fix 2: Full-corpus EAF-vs-gnomAD inversion audit CSV (written before split construction)
    eaf_audit_rows: list[dict[str, Any]] = []
    for c_all in cands:
        pm_a, rs_a = c_all["pmcid"], c_all["rsid"]
        art_a = articles.get(pm_a)
        pp_a = passports.get(rs_a)
        if art_a is None or pp_a is None:
            continue
        t_a = next((x for x in art_a.get("tables", []) if x["table_id"] == c_all["table_id"]), None)
        if t_a is None or c_all["row_idx"] >= len(t_a["rows"]) or len(t_a["rows"][c_all["row_idx"]]) != len(t_a["headers"]):
            continue
        ea_a = parse_effect_allele_v04(pm_a, t_a["headers"], t_a["rows"][c_all["row_idx"]], pp_a)
        if ea_a is None:
            continue
        re_a = _reextract_allelic_or_from_row(t_a["headers"], t_a["rows"][c_all["row_idx"]])
        c_chk = {**c_all, **re_a} if re_a else c_all
        eaf_audit_rows.extend(OQ.check_eaf_gnomad_mismatch(c_chk, art_a, pp_a, ea_a))
    OQ.write_eaf_audit_csv(eaf_audit_rows, EAF_AUDIT_OUT)
    print(f"[v04-build] EAF-vs-gnomAD mismatch audit: {len(eaf_audit_rows)} flagged rows -> {EAF_AUDIT_OUT}", flush=True)

    # Reserve real-dbSNP decoys from non-candidate unused passports; Fix 8 draws absent_rsid
    # strictly from EACH split's OWN in-partition GWAS-table passports (zero rare/9-digit leftover shift!).
    rsids_by_split_pmcs = {
        s: {c["rsid"] for p in ps for c in cands_by_pmcid.get(p, []) if c["rsid"] in passports}
        for s, ps in (("gold", gold_pmcs), ("val", val_pmcs), ("train", train_pmcs))
    }
    all_cand_rs = set().union(*rsids_by_split_pmcs.values()) | v03_smoke_rs
    unused_nonpal = [r for r in sorted(passports) if r not in all_cand_rs and not passports[r].get("palindromic")]
    rng.shuffle(unused_nonpal)
    decoy_candidates = [passports[r] for r in unused_nonpal if (RAW / "cache" / "refsnp" / f"{r}.json").exists()]
    gold_decoys = decoy_candidates[:30]
    val_decoys = decoy_candidates[30:50]

    g_nei_pool = [passports[r] for r in sorted(rsids_by_split_pmcs["gold"])]
    v_nei_pool = [passports[r] for r in sorted(rsids_by_split_pmcs["val"])]
    t_nei_pool = [passports[r] for r in sorted(rsids_by_split_pmcs["train"])]

    # Build gold first -> forbid gold's selected rsIDs from val -> forbid gold+val's selected rsIDs from train!
    split_items: dict[str, list[dict[str, Any]]] = {}
    split_meta: dict[str, dict[str, Any]] = {}
    forbidden_dynamic = set(v03_smoke_rs)
    for sname, ps, target, nei_p, dec_p, is_tr, allow_reuse in (
        ("gold", gold_pmcs, GOLD_PER_CODE, g_nei_pool, gold_decoys, False, False),
        ("val", val_pmcs, VAL_PER_CODE, v_nei_pool, val_decoys, False, False),
        ("train", train_pmcs, TRAIN_PER_CODE, t_nei_pool, [], True, True),
    ):
        p_cands = [c for p in sorted(ps) for c in cands_by_pmcid.get(p, [])]
        p_arts = [articles[p] for p in sorted(ps) if articles[p].get("tables") and articles[p].get("passages")]
        p_prov = [articles[p] for p in sorted(ps) if p in prov_pmcids]
        items, meta = _build_split_v04(
            sname, p_cands, p_arts, p_prov, nei_p, dec_p,
            articles, passports, comp_of_pmcid, ep_lookup, forbidden_dynamic, rng,
            per_code_target=target, is_train=is_tr, allow_contrastive_reuse=allow_reuse,
        )
        split_items[sname] = items
        split_meta[sname] = meta
        forbidden_dynamic.update(it["variant_passport"]["rsid"] for it in items)

    # Recompute exact connected split_component_id over ACTUAL selected (pmcid, rsid) edges!
    uf_sel = B.UnionFind()
    for items in split_items.values():
        for it in items:
            p = it["source_packet"]["document_header"]["pmcid"]
            r = it["variant_passport"]["rsid"]
            uf_sel.union(f"P:{p}", f"R:{r}")
    for items in split_items.values():
        for it in items:
            p = it["source_packet"]["document_header"]["pmcid"]
            it["split_component_id"] = f"comp-v04-{uf_sel.find(f'P:{p}')}"

    # Verify strict anti-leakage checks across ALL splits!
    smoke_items = [json.loads(l) for l in SMOKE_V31.read_text(encoding="utf-8").splitlines() if l.strip()]
    v03_gold_pmc = v03["gold"]["pmcids"]
    v03_val_pmc = v03["val"]["pmcids"]
    v03_train_pmc = v03["train"]["pmcids"]

    overlaps_v04 = SP.check_split_disjointness(split_items["train"], split_items["val"], split_items["gold"])
    overlaps_smoke = SP.check_split_disjointness(split_items["train"], split_items["val"] + split_items["gold"], smoke_items)
    assert all(not v for v in overlaps_v04.values()), f"v0.4 split leakage: {overlaps_v04}"
    assert all(not v for v in overlaps_smoke.values()), f"v0.4 vs smoke leakage: {overlaps_smoke}"

    gold_v04_pmc = {it["source_packet"]["document_header"]["pmcid"] for it in split_items["gold"]}
    val_v04_pmc = {it["source_packet"]["document_header"]["pmcid"] for it in split_items["val"]}
    gold_vs_all_v03 = sorted(gold_v04_pmc & v03_all_pmc)
    val_vs_held_v03 = sorted(val_v04_pmc & (v03_gold_pmc | v03_val_pmc | v03["smoke"]["pmcids"]))
    val_vs_train_v03 = sorted(val_v04_pmc & v03_train_pmc)
    assert not gold_vs_all_v03, f"gold_v0.4 PMCID overlaps v0.3: {gold_vs_all_v03[:10]}"
    assert not val_vs_held_v03, f"val_v0.4 PMCID overlaps v0.3 heldout: {val_vs_held_v03[:10]}"

    # Zero "the reported phenotype" & zero passage metadata/length/1-sentence shortcuts across 100% of items!
    shortcut_reports: dict[str, dict[str, Any]] = {}
    for sname, items in split_items.items():
        for it in items:
            C.validate_dataset_item(it)
            assert EP.BANNED_PLACEHOLDER not in json.dumps(it["candidate_claim"]).lower(), f"{it['item_id']} contains banned placeholder!"
        sc_rep = check_passage_metadata_shortcuts(items)
        shortcut_reports[sname] = sc_rep
        assert sc_rep["non_empty_section_count"] == 0, f"{sname} non-empty section leak: {sc_rep}"
        assert sc_rep["over_4_passages_count"] == 0, f"{sname} len(passages)>4 leak: {sc_rep}"
        assert sc_rep["mean_passages_delta"] <= 0.05, f"{sname} len(passages) HALT/non-HALT skew: {sc_rep}"

    # Zero train.* / heldout.* operator overlap
    train_ops = {it["mutation_operator"] for it in split_items["train"]} & set(REG.OPERATORS)
    held_ops = {it["mutation_operator"] for it in split_items["val"] + split_items["gold"]} & set(REG.OPERATORS)
    assert train_ops.isdisjoint(held_ops), (train_ops, held_ops)

    # Write splits (never touches any v0.3.* files!)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    for out_p, items in ((TRAIN_OUT, split_items["train"]), (VAL_OUT, split_items["val"]), (GOLD_OUT, split_items["gold"])):
        with out_p.open("w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    trl_n = B.export_trl_only(TRAIN_OUT, TRL_OUT)
    trl_sha = hashlib.sha256(TRL_OUT.read_bytes()).hexdigest()
    sft_n, sft_dropped, sft_stats = _export_sft_v04(split_items["train"], rng)
    dc_meta = (
        {"skipped": True, "reason": "archived double_code_60_v04d_* preserved untouched"}
        if args.skip_blind_pack
        else _export_double_code_60_v04(split_items["gold"], random.Random(SEED_DC_V04D))
    )

    # Summary stats & trivial-policy gates
    summary_splits: dict[str, Any] = {}
    for sname, items in split_items.items():
        tg_passed, tg_worst, _tg_top = GATE.run_trivial_policy_gate(items)
        pmcs = {it["source_packet"]["document_header"]["pmcid"] for it in items}
        rsids = {it["variant_passport"]["rsid"] for it in items}
        pal_rates = {
            v: f"{sum(1 for x in items if x['gold']['verdict'] == v and x['variant_passport']['palindromic'])}/{sum(1 for x in items if x['gold']['verdict'] == v)}"
            for v in C.VERDICTS
        }
        anc_ctx_n = sum(1 for x in items if "anchor_context" in x)
        summary_splits[sname] = {
            "n": len(items),
            "unique_pmcids": len(pmcs),
            "unique_rsids": len(rsids),
            "class_counts": dict(Counter(it["gold"]["verdict"] for it in items)),
            "defect_code_counts": dict(Counter(c for it in items for c in it["gold"]["defect_codes"])),
            "operators": dict(sorted(Counter(it["mutation_operator"] for it in items).items())),
            "palindromic_by_class": pal_rates,
            "anchor_context_count": anc_ctx_n,
            "banned_placeholder_count": sum(1 for x in items if EP.BANNED_PLACEHOLDER in json.dumps(x["candidate_claim"]).lower()),
            "trivial_policy_gate": {
                "passed": bool(tg_passed),
                "max_expected_reward": round(float(tg_worst.expected_reward), 4),
                "best_policy": f"{tg_worst.policy_name}:{tg_worst.verdict}:{tg_worst.defect_code}:{tg_worst.quote_hint}",
            },
            "max_prompt_chars": max(len(json.dumps(C.serialize_prompt_item(it), ensure_ascii=False, sort_keys=True)) for it in items),
            "passage_shortcut_gate": shortcut_reports[sname],
            **split_meta[sname],
        }

    summary = {
        "schema_version": SCHEMA_V04,
        "seed": args.seed,
        "split_disjointness_v04": overlaps_v04,
        "split_disjointness_vs_smoke_v031": overlaps_smoke,
        "gold_v04_vs_all_v03_pmcid_overlap": gold_vs_all_v03,
        "val_v04_vs_v03_heldout_pmcid_overlap": val_vs_held_v03,
        "val_v04_vs_v03_train_pmcid_overlap": val_vs_train_v03,
        "template_fourgram_overlaps": overlaps_tmpl,
        "splits": summary_splits,
        "exports": {
            "trl_rows": trl_n,
            "trl_sha256": trl_sha,
            "trl_gitignored": True,
            "trl_rebuild_cmd": "PYTHONPATH=src python3 -m genohalt.cp4_v04_builder --export-trl-only",
            "sft_rows": sft_n,
            "sft_dropped_len": sft_dropped,
            **sft_stats,
        },
        "eaf_mismatch_audit_csv": str(EAF_AUDIT_OUT),
        "eaf_mismatch_audit_rows": len(eaf_audit_rows),
        "eaf_mismatch_audit_unique_pmcid_rsid": len({(r["pmcid"], r["rsid"]) for r in eaf_audit_rows}),
        "double_code_60_v04d": dc_meta,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
