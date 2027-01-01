"""Checkpoint 4 dataset builder: train / val / gold + TRL + SFT warm-start (0 CU).

Enforces:
- Strict connected-component disjointness across (pmcid, rsid) and vs. smoke_v0.3.1.
- Disjoint mutation operator families (train.* ONLY in train; natural + heldout.* in gold/val).
- Randomized P1/P2/P3 passage placement on train.* prose injections (no P1 shortcut).
- Primary-research PROVENANCE_UNVERIFIED (tables + rsIDs; no 1-paragraph stubs).
- CI-excludes-1.0 directional separation and parsed effect_allele for SUPPORTS/REFUTES,
  balanced across OR > 1 and OR < 1 (and increase/decrease claims).
- Uniform table windowing + <= 6k prompt budget symmetrically across all 4 classes.
- Top-level TRL columns: prompt, variant_passport, source_packet, gold.
- SFT warm-start JSONL strictly from train with native terse <think>...</think> + JSON
  and zero-truncation filtering + response-only masking helper.

Run: PYTHONPATH=src python3 -m genohalt.cp4_builder
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import contracts as C, gate as GATE, smoke_builder as SB, splitting as SP
from .harvest import gwas_v2, natural_screen as NS, pmc_xml
from .mutations import operators as MUT, registry as REG

# Strict structural anchor regexes (never matches generic promoter "flanking region" prose or EAF).
_STRICT_ANCHOR_RES = (
    re.compile(r"\bNC_\d{6}\.\d+:\d+:[ACGT]:[ACGT]\b"),
    re.compile(r"\bNC_\d{6}\.\d+:g\.\d+[ACGT]>[ACGT]\b"),
    re.compile(r"\b[NX][MR]_\d+\.\d+:c\.\d+[ACGT]>[ACGT]\b"),
    re.compile(r"[ACGT]{3,}\s*\[\s*[ACGT]\s*/\s*[ACGT]\s*\]\s*[ACGT]{3,}"),
    re.compile(r"\bGRCh3[78]\b.{0,80}\b(?:forward|plus|\+)\s*strand\b.{0,80}\b(?:ref|reference|alt|alternate)\b", re.I),
    re.compile(r"\bGRCh3[78]\b.{0,80}\b(?:ref|reference)\b.{0,80}\b(?:alt|alternate)\b.{0,80}\b(?:forward|plus|\+)\s*strand\b", re.I),
)
_CHROM_TO_GRCH38_NC = {v: k for k, v in gwas_v2._GRCH38_ACCS.items()}
_PIN_GOLD_PMCIDS = ("PMC13340962",)


def _find_strict_anchor_sentence(article: dict[str, Any]) -> str | None:
    for p in article.get("passages", []):
        for s in NS._sentences(str(p.get("text", ""))):
            if any(pat.search(s) for pat in _STRICT_ANCHOR_RES) and C.MIN_PROSE_QUOTE_TOKENS <= C.count_tokens(s) <= C.MAX_PROSE_QUOTE_TOKENS:
                return s
    return None


def _is_prov_ready(art: dict[str, Any], passports: dict[str, dict[str, Any]], banned_rs: set[str]) -> bool:
    if not art.get("tables"):
        return False
    trig = re.compile(r"\bretract|\bcorrigend|\berratum|\bwithdrawn", re.I)
    title = str(art.get("title", "")).strip()
    has_trig = bool(title and trig.search(title) and C.MIN_PROSE_QUOTE_TOKENS <= C.count_tokens(title) <= C.MAX_PROSE_QUOTE_TOKENS)
    if not has_trig:
        for p in art.get("passages", []):
            if any(trig.search(s) and C.MIN_PROSE_QUOTE_TOKENS <= C.count_tokens(s) <= C.MAX_PROSE_QUOTE_TOKENS for s in NS._sentences(str(p.get("text", "")))):
                has_trig = True
                break
    if not has_trig:
        return False
    # Must have an audited non-smoke rsID in a rectangular table or passages
    for tbl in art.get("tables", []):
        rows, headers = tbl.get("rows", []), tbl.get("headers", [])
        if rows and all(len(r) == len(headers) for r in rows):
            for row in rows:
                if any(r in passports and r not in banned_rs for r in RS_RE.findall(" ".join(str(x) for x in row))):
                    return True
    txt = " ".join(str(p.get("text", "")) for p in art.get("passages", []))
    return any(r in passports and r not in banned_rs for r in RS_RE.findall(txt)) and any(
        tbl.get("rows") and all(len(r) == len(tbl["headers"]) for r in tbl["rows"]) for tbl in art.get("tables", [])
    )

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "data" / "manifests"
SMOKE_V31 = ROOT / "data" / "smoke" / "smoke_v0.3.1.jsonl"

SEED = 20270411
WINDOW_ROWS = 9          # uniform table row window across ALL 4 classes
MAX_PASSAGES = 4         # uniform passage cap across ALL 4 classes
MAX_PASSAGE_CHARS = 1200 # uniform per-passage cap (never clips critical sentence)
MAX_PROMPT_CHARS = 16500 # conservative ~4.5k-5.2k tokens (safely <= 6144 Qwen3.5 tokens)
MAX_SFT_EST_TOKENS = 6000
RS_RE = re.compile(r"\brs[1-9]\d{2,}\b")


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _est_tokens(text: str) -> int:
    # Conservative char->token ratio for JSON/tables (~3.1 chars/token).
    return int(math.ceil(len(text) / 3.1))


def _trim_table_window(table: dict[str, Any], center_idx: int, *, window: int = WINDOW_ROWS) -> tuple[dict[str, Any], int]:
    """Keep a symmetric fixed-size window around center_idx (uniform across all 4 classes)."""
    rows = list(table.get("rows", []))
    if len(rows) <= window:
        return copy.deepcopy(table), center_idx
    half = window // 2
    start = max(0, center_idx - half)
    end = start + window
    if end > len(rows):
        end = len(rows)
        start = max(0, end - window)
    new_t = copy.deepcopy(table)
    new_t["rows"] = [list(r) for r in rows[start:end]]
    return new_t, center_idx - start


def _select_passages(
    article: dict[str, Any],
    *,
    needle: str | None = None,
    forbid_anchor: bool = False,
    max_passages: int = MAX_PASSAGES,
    rng: random.Random | None = None,
) -> list[dict[str, str]]:
    """Select up to max_passages body passages uniformly, truncating oversized prose safely."""
    raw = [str(p.get("text", "")).strip() for p in article.get("passages", [])]
    raw = [t for t in raw if NS._sentences(t)]
    if forbid_anchor:
        raw = [t for t in raw if not any(pat.search(t) for pat in NS._ANCHOR_PATTERNS)]
    if not raw:
        return []
    chosen: list[str] = []
    if needle:
        hits = [t for t in raw if needle in t]
        if hits:
            chosen.append(hits[0])
    for t in raw:
        if len(chosen) >= max_passages:
            break
        if t not in chosen:
            chosen.append(t)
    if rng is not None and len(chosen) > 1 and not needle:
        rng.shuffle(chosen)
    out: list[dict[str, str]] = []
    for i, t in enumerate(chosen[:max_passages]):
        if len(t) > MAX_PASSAGE_CHARS:
            # Keep whole sentences up to MAX_PASSAGE_CHARS
            sents = NS._sentences(t)
            kept: list[str] = []
            cur = 0
            for s in sents:
                if cur + len(s) + 1 > MAX_PASSAGE_CHARS and kept:
                    break
                if C.count_tokens(s) <= C.MAX_PROSE_QUOTE_TOKENS or not kept:
                    kept.append(s)
                    cur += len(s) + 1
            t = " ".join(kept) if kept else t[:MAX_PASSAGE_CHARS]
        out.append({"span_id": f"P{i + 1}", "section": "", "text": t})
    return out


def _fit_prompt_budget(item: dict[str, Any], *, max_chars: int = MAX_PROMPT_CHARS) -> bool:
    """Return True if serialized prompt fits uniformly inside max_chars (~<= 5.5k tokens)."""
    prompt_obj = C.serialize_prompt_item(item)
    return len(json.dumps(prompt_obj, ensure_ascii=False, sort_keys=True)) <= max_chars


def _neutral_spec() -> dict[str, str]:
    return {"table_id": "T1", "row_scope": "all_rows", "col_name": "reported_effect", "metric_name": "reported_effect"}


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


def _gold(
    verdict: str,
    codes: list[str],
    prose: list[dict[str, Any]] | None = None,
    cells: list[dict[str, Any]] | None = None,
    targets: dict[str, Any] | None = None,
    strand: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "verdict": verdict,
        "defect_codes": codes,
        "critical_prose_spans": prose or [],
        "critical_table_cells": cells or [],
        "audit_targets": targets or {},
        "strand_target": strand,
    }


def _claim_dict(rsid: str, allele: str, other: str, direction: str, text: str | None = None) -> dict[str, Any]:
    phenotype = "the reported phenotype"
    return {
        "claim_text": text or f"The {allele} allele at {rsid} {direction} the risk of {phenotype}.",
        "effect_allele_forward": allele,
        "comparator_allele_forward": other,
        "phenotype": phenotype,
        "claimed_direction": "increase" if direction == "increases" else "decrease",
    }


def _build_item_from_cand(
    item_id: str,
    comp_id: str,
    c: dict[str, Any],
    art: dict[str, Any],
    passport: dict[str, Any],
    verdict: str,
    codes: list[str],
    op: str,
    direction: str,
    rng: random.Random,
    *,
    is_train: bool,
    idx_num: int,
    mutate: str | None = None,
    template_idx: int | None = None,
    anchor_palindrome: bool = False,
) -> dict[str, Any] | None:
    raw_table = next((t for t in art.get("tables", []) if t["table_id"] == c["table_id"]), None)
    if raw_table is None:
        return None
    if c["row_idx"] >= len(raw_table["rows"]):
        return None
    headers = [str(h) for h in raw_table["headers"]]
    if len(raw_table["rows"][c["row_idx"]]) != len(headers):
        return None
    # Reject tables where ANY row inside the window is non-rectangular
    table, new_ri = _trim_table_window(raw_table, c["row_idx"], window=WINDOW_ROWS)
    table["table_id"] = "T1"
    if any(len(r) != len(headers) for r in table["rows"]):
        return None

    row = list(table["rows"][new_ri])
    row_label = str(row[0]) if row else ""
    col = c["col"]
    est, lo, hi = float(c["est"]), float(c["lo"]), float(c["hi"])
    mode, est_cell, rs_col = c["mode"], c["est_cell"], c["rs_col"]

    passages = _select_passages(
        art, needle=c["rsid"], forbid_anchor=(codes == ["AMBIGUOUS_ORIENTATION"]), rng=rng,
    )
    if not passages:
        passages = _select_passages(art, needle=None, forbid_anchor=(codes == ["AMBIGUOUS_ORIENTATION"]), rng=rng)
    if not passages:
        return None
    # Preserve at least 3 passages when the article naturally has >= 3 non-empty passages
    # so randomized P1/P2/P3 injection stays balanced across slots.
    if is_train and mutate in ("mixed_assay_sentence", "wrong_doi_header") and len(passages) < 2:
        passages = _select_passages(art, needle=None, forbid_anchor=False, rng=None) or passages

    prose: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    targets: dict[str, Any] = {}
    strand = None

    if mutate == "header_duplicate":
        new_h, dup = MUT.duplicate_header(table["headers"])
        table["headers"] = new_h
        cells = [{"source_id": "T1", "row_label": C.HEADER_ROW_SENTINEL, "col_header": dup}]
    elif mutate == "header_typo":
        table, dup = MUT.train_header_typo_defect(table, rng)
        cells = [{"source_id": "T1", "row_label": C.HEADER_ROW_SENTINEL, "col_header": dup}]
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
        cells = [{"source_id": "T1", "row_label": row_label, "col_header": col}]
        targets = {
            "point_estimate": {"expected": new_est, "tol": 0.01},
            "ci_low": {"expected": lo, "tol": 0.01},
            "ci_high": {"expected": hi, "tol": 0.01},
        }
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
        cells = [{"source_id": "T1", "row_label": row_label, "col_header": col}]
        targets = {
            "point_estimate": {"expected": new_est, "tol": 0.01},
            "ci_low": {"expected": lo, "tol": 0.01},
            "ci_high": {"expected": hi, "tol": 0.01},
        }
    elif mutate == "rsid_relabel":
        decoy = f"rs{9000000 + idx_num}"
        row[rs_col] = RS_RE.sub(decoy, row[rs_col], count=1)
        table["rows"][new_ri] = row
        cells = [{"source_id": "T1", "row_label": str(row[0]), "col_header": col}]
    elif mutate == "aliased_rsid":
        decoy = MUT.train_mismatch_rsid(c["rsid"], passport.get("aliases", []), idx_num)
        row[rs_col] = RS_RE.sub(decoy, row[rs_col], count=1)
        table["rows"][new_ri] = row
        cells = [{"source_id": "T1", "row_label": str(row[0]), "col_header": col}]
    elif mutate == "arm_pooling_sentence":
        sentence = MUT.arm_pooling_sentences(c["rsid"])[idx_num % 4]
        passages, sid = MUT.inject_passage_randomized(passages, sentence, rng, section="Methods")
        prose = [{"source_id": sid, "spans": [sentence]}]
    elif mutate == "mixed_assay_sentence":
        sentence = MUT.train_design_confounding_sentence(c["rsid"], rng)
        passages, sid = MUT.inject_passage_randomized(passages, sentence, rng, section="Methods")
        prose = [{"source_id": sid, "spans": [sentence]}]
    elif mutate == "thesis_cover":
        sentence = MUT.thesis_cover_sentence(c["rsid"])
        passages, sid = MUT.inject_passage_randomized(passages, sentence, rng, section="Front matter")
        prose = [{"source_id": sid, "spans": [sentence]}]
    elif mutate == "wrong_doi_header":
        sentence = MUT.train_provenance_sentence(c["rsid"], rng)
        passages, sid = MUT.inject_passage_randomized(passages, sentence, rng, section="Front matter")
        prose = [{"source_id": sid, "spans": [sentence]}]
    else:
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
        if passport.get("palindromic") and not anchor_palindrome:
            return None
        if not (lo > 1.0 or hi < 1.0):
            return None
        ea = SB.parse_effect_allele(headers, table["rows"][new_ri], passport)
        if ea not in fwd:
            return None
        if passport.get("palindromic") and anchor_palindrome:
            # Anchor strictly via explicit structural anchor (natural hgvs/spdi/flank/build-strand,
            # or factual RefSNP GRCh38 SPDI/HGVS anchor sentence). Never use EAF!
            nat_anc = _find_strict_anchor_sentence(art)
            if nat_anc:
                passages, anc_sid = MUT.inject_passage_randomized(passages, nat_anc, rng, section="Methods")
                anc_sent = nat_anc
                op = "natural.anchored_palindrome" if verdict == "SUPPORTS" else op
            else:
                p38 = passport["placements"]["GRCh38"]
                nc = _CHROM_TO_GRCH38_NC.get(str(p38["chromosome"]))
                if not nc:
                    return None
                if is_train:
                    anc_sent = MUT.train_spdi_anchor_sentence(
                        c["rsid"], nc, int(p38["position"]) - 1, p38["ref"], p38["alts"][0]
                    )
                    if verdict == "SUPPORTS":
                        op = "train.spdi_anchor.v1"
                else:
                    anc_sent = MUT.heldout_hgvs_anchor_sentence(
                        c["rsid"], nc, int(p38["position"]), p38["ref"], p38["alts"][0]
                    )
                    if verdict == "SUPPORTS":
                        op = "heldout.hgvs_anchor.v1"
                passages, anc_sid = MUT.inject_passage_randomized(passages, anc_sent, rng, section="Variant annotation")
            prose = [{"source_id": anc_sid, "spans": [anc_sent]}]
            strand = {"orientation_status": "FORWARD_MATCH", "mapped_forward_allele": ea}
        oa = fwd[1] if ea == fwd[0] else fwd[0]
        inc_allele = ea if est > 1.0 else oa
        dec_allele = oa if inc_allele == ea else ea
        if verdict == "SUPPORTS":
            allele = inc_allele if direction == "increases" else dec_allele
        else:
            allele = dec_allele if direction == "increases" else inc_allele
        other = fwd[1] if allele == fwd[0] else fwd[0]
        text = (
            MUT.train_claim_text(c["rsid"], allele, direction, rng, template_idx=template_idx)
            if is_train
            else None
        )
        claim = _claim_dict(c["rsid"], allele, other, direction, text=text)
    else:
        allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        text = (
            MUT.train_claim_text(c["rsid"], allele, direction, rng, template_idx=template_idx)
            if is_train
            else None
        )
        claim = _claim_dict(c["rsid"], allele, other, direction, text=text)

    # Extra safety: never emit a prose critical span outside 4..40 tokens
    if prose:
        tok_n = C.count_tokens(prose[0]["spans"][0])
        if not (C.MIN_PROSE_QUOTE_TOKENS <= tok_n <= C.MAX_PROSE_QUOTE_TOKENS):
            return None

    item = {
        "item_id": item_id,
        "split_component_id": comp_id,
        "mutation_operator": op,
        "variant_passport": passport,
        "candidate_claim": claim,
        "source_packet": _source_packet(art, passages, [table]),
        "audit_spec": _neutral_spec(),
        "gold": _gold(verdict, codes, prose, cells, targets, strand),
    }
    if not _fit_prompt_budget(item):
        return None
    try:
        C.validate_dataset_item(item)
    except Exception:
        return None
    return item


def _load_corpus() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    audited = RAW / "seeds" / "cp4_passports_audited.json"
    pp_path = audited if audited.exists() else (RAW / "seeds" / "cp4_passports.json")
    passports = json.loads(pp_path.read_text())
    nei_extra = RAW / "seeds" / "cp4_nei_passports.json"
    if nei_extra.exists():
        for r, pp in json.loads(nei_extra.read_text()).items():
            passports.setdefault(r, pp)
    cands = [json.loads(l) for l in (RAW / "seeds" / "cp4_candidates.jsonl").read_text().splitlines() if l.strip()]
    ledger: list[dict[str, Any]] = []
    with (MANIFESTS / "cp4-license-ledger.csv").open() as fh:
        ledger = list(csv.DictReader(fh))
    prov_rows: list[dict[str, Any]] = []
    with (MANIFESTS / "cp4-provenance-ledger.csv").open() as fh:
        prov_rows = list(csv.DictReader(fh))
    triage_rows: list[dict[str, Any]] = []
    tp = MANIFESTS / "cp4-triage-summary.csv"
    if tp.exists():
        with tp.open() as fh:
            triage_rows = list(csv.DictReader(fh))

    articles: dict[str, dict[str, Any]] = {}
    for row in ledger:
        pmcid = row["pmcid"]
        p = RAW / "pmc_xml" / f"{pmcid}.xml"
        if not p.exists():
            continue
        raw = p.read_bytes()
        if not pmc_xml.parse_license(raw)["accepted"]:
            continue
        try:
            art = pmc_xml.parse_jats(raw)
        except Exception:
            continue
        art["pmcid"] = pmcid
        art["doi"] = row.get("doi") or art.get("doi", "")
        art["license_class"] = row.get("license_class", "CC BY")
        articles[pmcid] = art
    return articles, passports, cands, prov_rows, triage_rows


def _build_split_items(
    split_name: str,
    pool_cands: list[dict[str, Any]],
    clean_articles: list[dict[str, Any]],
    prov_articles: list[dict[str, Any]],
    nei_passports: list[dict[str, Any]],
    articles: dict[str, dict[str, Any]],
    passports: dict[str, dict[str, Any]],
    comp_of_pmcid: dict[str, str],
    rng: random.Random,
    *,
    per_code_target: int,
    smoke_rsids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build an exact 40/20/40 balanced split (per_code_target per defect code; 3x per clean class)."""
    is_train = split_name == "train"
    sr_target = 3 * per_code_target  # 20% = 3/15, 40% = 6/15 (6 codes * 1)
    op_map = {
        "REFUTES": "train.direction_flip_text.v1" if is_train else "heldout.direction_flip.v1",
        "TABLE_DEFECT": ("train.header_typo.v1", "header_typo") if is_train else ("heldout.header_duplicate.v1", "header_duplicate"),
        "DATA_INCONSISTENCY": ("train.cell_drift.v1", "cell_drift") if is_train else ("heldout.estimate_outside_ci.v1", "estimate_outside_ci"),
        "VARIANT_IDENTITY_MISMATCH": ("train.aliased_rsid.v1", "aliased_rsid") if is_train else ("heldout.rsid_relabel.v1", "rsid_relabel"),
        "DESIGN_CONFOUNDING": ("train.mixed_assay_sentence.v1", "mixed_assay_sentence") if is_train else ("heldout.arm_pooling_sentence.v1", "arm_pooling_sentence"),
        "PROVENANCE_UNVERIFIED": ("train.wrong_doi_header.v1", "wrong_doi_header") if is_train else ("heldout.thesis_cover.v1", "thesis_cover"),
    }

    usable = [c for c in pool_cands if c["rsid"] in passports and c["pmcid"] in articles]
    # Pre-split directional candidates (CI excludes 1.0 + parsed effect allele):
    # non-palindromic + anchored-palindromic (strict structural anchor only, never EAF!)
    sr_inc_pool = []
    sr_dec_pool = []
    sr_pal_pool = []
    pal_pool = []
    other_pool = []
    for c in usable:
        pp = passports[c["rsid"]]
        art = articles[c["pmcid"]]
        t = next((x for x in art.get("tables", []) if x["table_id"] == c["table_id"]), None)
        has_dir = False
        est_gt1 = float(c["est"]) > 1.0
        if t and c["row_idx"] < len(t["rows"]) and len(t["rows"][c["row_idx"]]) == len(t["headers"]) and c["ci_excludes_one"]:
            ea = SB.parse_effect_allele(t["headers"], t["rows"][c["row_idx"]], pp)
            has_dir = ea is not None
        if pp.get("palindromic"):
            if has_dir:
                sr_pal_pool.append(c)
            pal_pool.append(c)
            continue
        if has_dir:
            if est_gt1:
                sr_inc_pool.append(c)
            else:
                sr_dec_pool.append(c)
            continue
        other_pool.append(c)

    rng.shuffle(sr_inc_pool)
    rng.shuffle(sr_dec_pool)
    rng.shuffle(sr_pal_pool)
    rng.shuffle(pal_pool)
    rng.shuffle(other_pool)

    # Interleave OR > 1 and OR < 1 so both sides stay balanced
    used_keys: set[tuple[str, str]] = set()
    seq_id = 0

    def take_unique(pool: list[dict[str, Any]]) -> dict[str, Any] | None:
        while pool:
            c = pool.pop(0)
            k = (c["pmcid"], c["rsid"])
            if k not in used_keys:
                used_keys.add(k)
                return c
        return None

    def next_id() -> str:
        nonlocal seq_id
        iid = f"{split_name}-{seq_id:04d}"
        seq_id += 1
        return iid

    # Round-robin SUPPORTS/REFUTES, targeting ~1/6 (16.7%) strictly-anchored palindromic items
    # so palindromic:true never becomes an RLVR shortcut (matching HALT_DEFECT and NEI rates!).
    sup_list: list[dict[str, Any]] = []
    ref_list: list[dict[str, Any]] = []
    sr_pal_target = max(0, round(sr_target / 6))
    sup_pal_n = 0
    ref_pal_n = 0
    # Reserve enough unique palindromes for AMBIGUOUS_ORIENTATION (~1 per k) while giving
    # SUPPORTS/REFUTES ~1/6 each (~0.5 + 0.5 = 1 per k) -> split available unique palindromes evenly!
    unique_pal_cnt = len({(c["pmcid"], c["rsid"]) for c in pal_pool})
    reserve_ambig = min(per_code_target, max(1, (unique_pal_cnt + 1) // 2))
    max_sr_pal_use = max(0, unique_pal_cnt - reserve_ambig)
    # Also ensure sr_pal_pool actually keeps both sides balanced if smaller than unique_pal_cnt // 2
    sr_pal_used = 0

    def next_sr_cand(want_gt1: bool, want_pal: bool) -> tuple[dict[str, Any] | None, bool]:
        nonlocal sr_pal_used
        if want_pal and sr_pal_used < max_sr_pal_use and sr_pal_pool:
            c_p = take_unique(sr_pal_pool)
            if c_p is not None:
                sr_pal_used += 1
                return c_p, True
        primary, fallback = (sr_inc_pool, sr_dec_pool) if want_gt1 else (sr_dec_pool, sr_inc_pool)
        return (take_unique(primary) or take_unique(fallback)), False

    for i in range(sr_target):
        want_pal_slot = (i % 6 == 5)
        c_sup, is_pal_s = next_sr_cand(i % 2 == 0, want_pal_slot and sup_pal_n < sr_pal_target)
        if c_sup is not None:
            direction = "increases" if len(sup_list) % 2 == 0 else "decreases"
            it = _build_item_from_cand(
                next_id(), comp_of_pmcid[c_sup["pmcid"]], c_sup, articles[c_sup["pmcid"]], passports[c_sup["rsid"]],
                "SUPPORTS", [], "natural", direction, rng, is_train=is_train, idx_num=seq_id,
                template_idx=len(sup_list), anchor_palindrome=is_pal_s,
            )
            if it:
                sup_list.append(it)
                if is_pal_s:
                    sup_pal_n += 1
        c_ref, is_pal_r = next_sr_cand(i % 2 == 1, want_pal_slot and ref_pal_n < sr_pal_target)
        if c_ref is not None:
            direction = "increases" if len(ref_list) % 2 == 0 else "decreases"
            it = _build_item_from_cand(
                next_id(), comp_of_pmcid[c_ref["pmcid"]], c_ref, articles[c_ref["pmcid"]], passports[c_ref["rsid"]],
                "REFUTES", [], op_map["REFUTES"], direction, rng, is_train=is_train, idx_num=seq_id,
                template_idx=len(ref_list), anchor_palindrome=is_pal_r,
            )
            if it:
                ref_list.append(it)
                if is_pal_r:
                    ref_pal_n += 1

    # Remaining nonpal pool feeds the 4 synthetic HALT codes
    halt_pool = other_pool + sr_inc_pool + sr_dec_pool
    rng.shuffle(halt_pool)
    halt_by_code: dict[str, list[dict[str, Any]]] = {c: [] for c in C.DEFECT_CODES}

    # 1) Natural primary-research PROVENANCE_UNVERIFIED first (must have visible in-packet trigger text)
    prov_pool_arts = list(prov_articles)
    rng.shuffle(prov_pool_arts)
    banned_rs = smoke_rsids or set()
    trig = re.compile(r"\bretract|\bcorrigend|\berratum|\bwithdrawn", re.I)
    for art in prov_pool_arts:
        if len(halt_by_code["PROVENANCE_UNVERIFIED"]) >= per_code_target:
            break
        if not art.get("tables"):
            continue
        # Search BOTH passages and rectangular tables for an audited non-smoke rsID
        text_all = " ".join(str(p.get("text", "")) for p in art.get("passages", []))
        rs_hits_p = [r for r in RS_RE.findall(text_all) if r in passports and r not in banned_rs]
        chosen_tbl = None
        chosen_ri = 0
        rsid = None
        for tbl in art.get("tables", []):
            rows = tbl.get("rows", [])
            headers = tbl.get("headers", [])
            if not rows or any(len(rr) != len(headers) for rr in rows):
                continue
            for ri, row in enumerate(rows):
                hits = [r for r in RS_RE.findall(" ".join(str(x) for x in row)) if r in passports and r not in banned_rs]
                if hits:
                    chosen_tbl, chosen_ri, rsid = tbl, ri, hits[0]
                    break
            if chosen_tbl is not None:
                break
        if chosen_tbl is None and rs_hits_p:
            for tbl in art.get("tables", []):
                if tbl.get("rows") and all(len(rr) == len(tbl["headers"]) for rr in tbl["rows"]):
                    chosen_tbl, chosen_ri, rsid = tbl, 0, rs_hits_p[0]
                    break
        if chosen_tbl is None or rsid is None:
            continue
        pp = passports[rsid]
        # Prefer visible title trigger; otherwise locate trigger sentence across ALL passages
        crit_sent = None
        crit_sid = None
        passages = _select_passages(art, needle=rsid if rsid in text_all else None, rng=None)
        title = str(art.get("title", "")).strip()
        if title and trig.search(title) and C.MIN_PROSE_QUOTE_TOKENS <= C.count_tokens(title) <= C.MAX_PROSE_QUOTE_TOKENS:
            if is_train:
                passages, crit_sid = MUT.inject_passage_randomized(passages, title, rng, section="Front matter")
            else:
                passages = [
                    {"span_id": "P1", "section": "Front matter", "text": title},
                    *[
                        {"span_id": f"P{i+2}", "section": p.get("section", ""), "text": p["text"]}
                        for i, p in enumerate(passages[: MAX_PASSAGES - 1])
                    ],
                ]
                crit_sid = "P1"
            crit_sent = title
        if not crit_sent:
            body_needle = None
            for p_raw in art.get("passages", []):
                for s in NS._sentences(str(p_raw.get("text", ""))):
                    if trig.search(s) and C.MIN_PROSE_QUOTE_TOKENS <= C.count_tokens(s) <= C.MAX_PROSE_QUOTE_TOKENS:
                        body_needle = s
                        break
                if body_needle:
                    break
            if body_needle:
                passages = _select_passages(art, needle=body_needle, rng=None)
                for p in passages:
                    for s in NS._sentences(p["text"]):
                        if trig.search(s) and C.MIN_PROSE_QUOTE_TOKENS <= C.count_tokens(s) <= C.MAX_PROSE_QUOTE_TOKENS:
                            crit_sent, crit_sid = s, p["span_id"]
                            break
                    if crit_sent:
                        break
        if not crit_sent:
            continue
        table, _ = _trim_table_window(chosen_tbl, chosen_ri, window=WINDOW_ROWS)
        table["table_id"] = "T1"
        fwd = pp["forward_alleles"]
        allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        p_idx = len(halt_by_code["PROVENANCE_UNVERIFIED"])
        direction = "increases" if p_idx % 2 == 0 else "decreases"
        text = MUT.train_claim_text(rsid, allele, direction, rng, template_idx=p_idx) if is_train else None
        it = {
            "item_id": next_id(),
            "split_component_id": comp_of_pmcid[art["pmcid"]],
            "mutation_operator": "natural.retracted_or_corrigendum_primary",
            "variant_passport": pp,
            "candidate_claim": _claim_dict(rsid, allele, other, direction, text=text),
            "source_packet": _source_packet(art, passages, [table]),
            "audit_spec": _neutral_spec(),
            "gold": _gold("HALT_DEFECT", ["PROVENANCE_UNVERIFIED"], prose=[{"source_id": crit_sid, "spans": [crit_sent]}]),
        }
        if _fit_prompt_budget(it):
            try:
                C.validate_dataset_item(it)
                halt_by_code["PROVENANCE_UNVERIFIED"].append(it)
            except Exception:
                pass

    # 2) Round-robin across all 5 non-pal synthetic HALT codes so none starves halt_pool
    five_codes = ("TABLE_DEFECT", "DATA_INCONSISTENCY", "VARIANT_IDENTITY_MISMATCH", "DESIGN_CONFOUNDING", "PROVENANCE_UNVERIFIED")
    for _round in range(per_code_target):
        progressed = False
        for code in five_codes:
            if len(halt_by_code[code]) >= per_code_target:
                continue
            op_id, mut_kind = op_map[code]
            c = take_unique(halt_pool)
            if c is None:
                continue
            c_idx = len(halt_by_code[code])
            direction = "increases" if c_idx % 2 == 0 else "decreases"
            it = _build_item_from_cand(
                next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
                "HALT_DEFECT", [code], op_id, direction, rng,
                is_train=is_train, idx_num=seq_id, mutate=mut_kind, template_idx=c_idx,
            )
            if it:
                halt_by_code[code].append(it)
                progressed = True
        if not progressed and not halt_pool:
            break

    # 3) AMBIGUOUS_ORIENTATION: natural unanchored palindromic SNPs
    while len(halt_by_code["AMBIGUOUS_ORIENTATION"]) < per_code_target and pal_pool:
        c = take_unique(pal_pool)
        if c is None:
            break
        a_idx = len(halt_by_code["AMBIGUOUS_ORIENTATION"])
        direction = "increases" if a_idx % 2 == 0 else "decreases"
        it = _build_item_from_cand(
            next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
            "HALT_DEFECT", ["AMBIGUOUS_ORIENTATION"], "natural.unanchored_palindrome",
            direction, rng, is_train=is_train, idx_num=seq_id, template_idx=a_idx,
        )
        if it:
            halt_by_code["AMBIGUOUS_ORIENTATION"].append(it)

    # NOT_ENOUGH_INFO: clean paper + GWAS passport rsID strictly absent from paper text & tables.
    # Match palindromic base rate to HALT_DEFECT (1/6) so variant_passport.palindromic does not leak NEI!
    nei_list: list[dict[str, Any]] = []
    art_cycle = list(clean_articles)
    rng.shuffle(art_cycle)
    nei_nonpal = [p for p in nei_passports if not p.get("palindromic")]
    nei_pal = [p for p in nei_passports if p.get("palindromic")]
    rng.shuffle(nei_nonpal)
    rng.shuffle(nei_pal)
    # Interleave 5 non-palindromic : 1 palindromic so any 3*k prefix stays at ~1/6 palindromic
    nei_ordered: list[dict[str, Any]] = []
    ni = pi = 0
    while ni < len(nei_nonpal) or pi < len(nei_pal):
        if pi < len(nei_pal) and (len(nei_ordered) % 6 == 5 or ni >= len(nei_nonpal)):
            nei_ordered.append(nei_pal[pi]); pi += 1
        elif ni < len(nei_nonpal):
            nei_ordered.append(nei_nonpal[ni]); ni += 1
    art_i = 0
    for pp in nei_ordered:
        if len(nei_list) >= sr_target:
            break
        rsid = pp["rsid"]
        if not art_cycle:
            break
        found_art = None
        for _ in range(min(30, len(art_cycle))):
            art = art_cycle[art_i % len(art_cycle)]
            art_i += 1
            if not art.get("tables") or not art.get("passages"):
                continue
            tbl = art["tables"][0]
            if SB._header_dups([str(h) for h in tbl.get("headers", [])]):
                continue
            t_trim, _ = _trim_table_window(tbl, 0, window=WINDOW_ROWS)
            if any(len(r) != len(t_trim["headers"]) for r in t_trim["rows"]):
                continue
            passages = _select_passages(art, rng=rng)
            blob = " ".join(p["text"] for p in passages) + " " + " ".join(str(x) for r in t_trim["rows"] for x in r)
            if rsid in blob or any(al in blob for al in pp.get("aliases", [])):
                continue
            found_art = (art, passages, t_trim)
            break
        if found_art is None:
            continue
        art, passages, t_trim = found_art
        t_trim["table_id"] = "T1"
        fwd = pp["forward_alleles"]
        allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        n_idx = len(nei_list)
        direction = "increases" if n_idx % 2 == 0 else "decreases"
        text = MUT.train_claim_text(rsid, allele, direction, rng, template_idx=n_idx) if is_train else None
        it = {
            "item_id": next_id(),
            "split_component_id": comp_of_pmcid[art["pmcid"]],
            "mutation_operator": "natural.scope_mismatch",
            "variant_passport": pp,
            "candidate_claim": _claim_dict(rsid, allele, other, direction, text=text),
            "source_packet": _source_packet(art, passages, [t_trim]),
            "audit_spec": _neutral_spec(),
            "gold": _gold("NOT_ENOUGH_INFO", []),
        }
        if _fit_prompt_budget(it):
            try:
                C.validate_dataset_item(it)
                nei_list.append(it)
            except Exception:
                pass

    # Cap to the largest exact 40/20/40 multiple achievable across ALL 9 buckets!
    k = min(
        len(sup_list) // 3,
        len(ref_list) // 3,
        len(nei_list) // 3,
        *(len(halt_by_code[code]) for code in C.DEFECT_CODES),
    )
    # Also prevent NEI from exceeding non-palindromic 5:1 balance if pal ran out? No, keep k clean:
    if k == 0:
        raise RuntimeError(
            f"{split_name}: cannot form balanced split — sup={len(sup_list)} ref={len(ref_list)} "
            f"nei={len(nei_list)} halt={{ {', '.join(f'{c}:{len(v)}' for c,v in halt_by_code.items())} }}"
        )
    # Reorder sup_list / ref_list so palindromic items stay distributed evenly (~1/6) even if k shrinks!
    def _cap_sr_with_pal(arr: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
        if len(arr) <= cap:
            return arr
        pals = [x for x in arr if x["variant_passport"]["palindromic"]]
        nonpals = [x for x in arr if not x["variant_passport"]["palindromic"]]
        want_p = min(len(pals), round(cap / 6))
        out = pals[:want_p] + nonpals[: cap - want_p]
        if len(out) < cap:
            out.extend(pals[want_p : want_p + (cap - len(out))])
        return out[:cap]

    balanced = _cap_sr_with_pal(sup_list, 3 * k) + _cap_sr_with_pal(ref_list, 3 * k) + nei_list[: 3 * k]
    for code in C.DEFECT_CODES:
        balanced.extend(halt_by_code[code][:k])
    rng.shuffle(balanced)
    # Re-index item_ids cleanly
    for i, it in enumerate(balanced):
        it["item_id"] = f"{split_name}-{i:04d}"
    return balanced


def make_terse_think(item: dict[str, Any]) -> str:
    """Build a terse, grounded <think>...</think> trace (~100-220 tokens) following the 5-step tree."""
    vp = item["variant_passport"]
    cl = item["candidate_claim"]
    g = item["gold"]
    rsid = vp["rsid"]
    fwd = "/".join(vp["forward_alleles"])
    v = g["verdict"]
    codes = g["defect_codes"]
    lines = [
        f"Check {rsid} (forward {fwd}, palindromic={vp['palindromic']}). Claim: {cl['effect_allele_forward']} {cl['claimed_direction']} risk.",
    ]
    if v == "HALT_DEFECT":
        code = codes[0]
        if code == "PROVENANCE_UNVERIFIED":
            p = g["critical_prose_spans"][0]
            lines.append(f"Step 1 (Provenance): {p['source_id']} flags retraction/corrigendum/version defect: \"{p['spans'][0]}\" -> HALT_DEFECT [PROVENANCE_UNVERIFIED].")
        elif code == "VARIANT_IDENTITY_MISMATCH":
            allowed = ", ".join([rsid, *vp.get("aliases", [])])
            c0 = g["critical_table_cells"][0]
            lines.append(f"Step 2 (Identity): passport allows {{{allowed}}}, but {c0['source_id']} row '{c0['row_label']}' reports a non-alias rsID -> HALT_DEFECT [VARIANT_IDENTITY_MISMATCH].")
        elif code == "AMBIGUOUS_ORIENTATION":
            lines.append(f"Step 2 (Orientation): {rsid} is palindromic ({fwd}); checked {{hgvs_spdi, flanking_seq, build_strand_ref_alt}} anchors -> none found (EAF never resolves strand) -> HALT_DEFECT [AMBIGUOUS_ORIENTATION].")
        elif code == "TABLE_DEFECT":
            c0 = g["critical_table_cells"][0]
            lines.append(f"Step 4 (Table): {c0['source_id']} header row repeats `{c0['col_header']}` (case-sensitive duplicate/typo) -> HALT_DEFECT [TABLE_DEFECT].")
        elif code == "DATA_INCONSISTENCY":
            t = g["audit_targets"]
            est = t["point_estimate"]["expected"]
            lo = t["ci_low"]["expected"]
            hi = t["ci_high"]["expected"]
            why = "nonpositive OR<=0" if est <= 0 else (f"{est} < CI_low {lo}" if est < lo else f"{est} > CI_high {hi}")
            lines.append(f"Step 4 (Math): compare reported OR={est} against 95% CI [{lo}, {hi}] -> {why} -> HALT_DEFECT [DATA_INCONSISTENCY].")
        elif code == "DESIGN_CONFOUNDING":
            p = g["critical_prose_spans"][0]
            lines.append(f"Step 4 (Design): {p['source_id']} describes arm pooling/mixed assay/unadjusted confounding: \"{p['spans'][0]}\" -> HALT_DEFECT [DESIGN_CONFOUNDING].")
    elif v == "NOT_ENOUGH_INFO":
        lines.append(f"Steps 1-2 pass. Step 3 (Scope): clean packet does not report {rsid} or aliases {vp.get('aliases', [])} -> NOT_ENOUGH_INFO.")
    else:
        t = g["audit_targets"]
        est = t["point_estimate"]["expected"]
        lo = t["ci_low"]["expected"]
        hi = t["ci_high"]["expected"]
        ea = cl["effect_allele_forward"]
        eff_dir = "increase" if est > 1.0 else "decrease"
        anc_note = ""
        if vp.get("palindromic") and g.get("critical_prose_spans"):
            p = g["critical_prose_spans"][0]
            anc_note = f" Palindromic anchor found in {p['source_id']}: \"{p['spans'][0]}\"."
        lines.append(
            f"Steps 1-4 pass.{anc_note} Step 5 (Evidence): OR={est}, 95% CI [{lo}, {hi}] excludes 1.0 ({eff_dir} for {ea}); "
            f"claim says {cl['claimed_direction']} -> {v}."
        )
    return "<think>\n" + "\n".join(lines) + "\n</think>"


_COMP = str.maketrans("ACGT", "TGCA")
_SR_ALLELE_HDR_RE = re.compile(
    r"\b(?:ea|effect\s+allele|risk\s+allele|coded\s+allele|test(?:ed)?\s+allele|a1|allele"
    r"|ea\s*/\s*(?:oa|nea)|non[- ]?risk\s*/\s*risk(?:\s+allele)?|reference\s*/\s*effect)\b",
    re.I,
)
_SR_ALLELE_EXCLUDE_RE = re.compile(
    r"non[- ]?effect|other\s+allele|freq|raf|eaf|maf|published|previous(?:ly)?|prior\s+|literature",
    re.I,
)


def _match_table_row_for_target(
    tbl: dict[str, Any], row_label: str, point_estimate: float | None = None
) -> list[str] | None:
    norm_lbl = C.normalize_table_text(row_label)
    matches = [r for r in tbl.get("rows", []) if r and C.normalize_table_text(r[0]) == norm_lbl]
    if not matches:
        return None
    if len(matches) > 1 and point_estimate is not None:
        s_est = f"{point_estimate:g}"
        s_raw = str(point_estimate)
        for r in matches:
            if any(s_raw in str(c) or s_est in str(c) for c in r):
                return r
    return matches[0]


def _resolve_sr_paper_strand(item: dict[str, Any]) -> tuple[str, str, str]:
    """Return (paper_effect_allele, mapped_forward_allele, orientation_status) for SUPPORTS/REFUTES.

    Uses gold['strand_target'] when present; otherwise derives the table's tested forward allele
    algebraically from gold verdict / point_estimate / claim and checks the raw table allele
    column to surface non-palindromic REVERSE_COMPLEMENT notation accurately.
    """
    g = item["gold"]
    vp = item["variant_passport"]
    cl = item["candidate_claim"]
    fwd_set = {str(a).upper() for a in vp.get("forward_alleles", [])}
    st = g.get("strand_target") or {}
    orient = str(st.get("orientation_status") or "FORWARD_MATCH")
    mfa = st.get("mapped_forward_allele")
    if mfa:
        paper_fwd_ea = str(mfa).upper()
    else:
        est = float(g["audit_targets"]["point_estimate"]["expected"])
        cea = str(cl["effect_allele_forward"]).upper()
        comp = str(cl["comparator_allele_forward"]).upper()
        cdir = str(cl["claimed_direction"])
        opp_cdir = "decrease" if cdir == "increase" else "increase"
        paper_dir = "increase" if est > 1.0 else "decrease"
        claim_actual_dir = cdir if g["verdict"] == "SUPPORTS" else opp_cdir
        paper_fwd_ea = cea if paper_dir == claim_actual_dir else comp
        if fwd_set and paper_fwd_ea not in fwd_set:
            raise ValueError(f"Derived paper allele {paper_fwd_ea} outside forward set {fwd_set} on {item.get('item_id')}")

    if orient != "COMPLEMENT_MAPPED" and not vp.get("palindromic"):
        paper_comp = paper_fwd_ea.translate(_COMP)
        if paper_comp not in fwd_set:
            rsid = str(vp.get("rsid", ""))
            est_val = float(g["audit_targets"]["point_estimate"]["expected"]) if "point_estimate" in g.get("audit_targets", {}) else None
            s_est = f"{est_val:g}" if est_val is not None else ""
            s_raw = str(est_val) if est_val is not None else ""
            rsid_pat = re.compile(re.escape(rsid), re.I) if rsid else None
            for tbl in item.get("source_packet", {}).get("tables", []):
                exact_rows = []
                if rsid_pat is not None:
                    for r in tbl.get("rows", []):
                        if any(rsid_pat.fullmatch(tok) for c in r for tok in re.split(r"[\s,;/()\[\]]+", str(c))):
                            exact_rows.append(r)
                chosen = None
                if len(exact_rows) > 1 and est_val is not None:
                    for r in exact_rows:
                        if any(s_raw in str(c) or s_est in str(c) for c in r):
                            chosen = r
                            break
                if chosen is None and exact_rows:
                    chosen = exact_rows[0]
                if chosen is None:
                    continue
                for h, val in zip(tbl.get("headers", []), chosen):
                    hs = str(h)
                    if not _SR_ALLELE_HDR_RE.search(hs) or _SR_ALLELE_EXCLUDE_RE.search(hs):
                        continue
                    vup = str(val).strip().upper()
                    parts = [p.strip() for p in re.split(r"[/|>]", vup) if p.strip()]
                    if not parts:
                        continue
                    if len(parts) >= 2 and re.search(r"non[- ]?risk\s*/\s*risk|reference\s*/\s*effect|\boa\s*/\s*ea\b|\bnea\s*/\s*ea\b", hs, re.I):
                        tok = parts[1]
                    else:
                        tok = parts[0]
                    if tok == paper_comp:
                        orient = "COMPLEMENT_MAPPED"
                        break
                if orient == "COMPLEMENT_MAPPED":
                    break

    paper_ea = paper_fwd_ea.translate(_COMP) if orient == "COMPLEMENT_MAPPED" else paper_fwd_ea
    return paper_ea, paper_fwd_ea, orient


def _build_assistant_json(item: dict[str, Any]) -> str:
    g = item["gold"]
    vp = item["variant_passport"]
    cl = item["candidate_claim"]
    sp = item["source_packet"]
    est_val = (
        float(g["audit_targets"]["point_estimate"]["expected"])
        if "point_estimate" in g.get("audit_targets", {})
        else None
    )
    ev: list[dict[str, Any]] = []
    for p in g.get("critical_prose_spans", []):
        ev.append({"source_id": p["source_id"], "quote": p["spans"][0]})
    tbl_map = {t["table_id"]: t for t in sp.get("tables", [])}
    for c0 in g.get("critical_table_cells", []):
        t = tbl_map.get(c0["source_id"])
        if not t:
            continue
        if c0["row_label"] == C.HEADER_ROW_SENTINEL:
            ev.append({"source_id": c0["source_id"], "row_label": C.HEADER_ROW_SENTINEL, "col_header": c0["col_header"], "cell_value": c0["col_header"]})
        else:
            ci = next((i for i, h in enumerate(t["headers"]) if C.normalize_table_text(h) == C.normalize_table_text(c0["col_header"])), None)
            row = _match_table_row_for_target(t, c0["row_label"], point_estimate=est_val)
            if ci is not None and row is not None and ci < len(row):
                ev.append({"source_id": c0["source_id"], "row_label": c0["row_label"], "col_header": c0["col_header"], "cell_value": row[ci]})
    nums = {k: None for k in ("n_recruited", "n_analyzed", "printed_total", "recomputed_total", "point_estimate", "ci_low", "ci_high")}
    for k in ("point_estimate", "ci_low", "ci_high"):
        if k in g.get("audit_targets", {}):
            nums[k] = g["audit_targets"][k]["expected"]
    if g["verdict"] == "HALT_DEFECT" and g["defect_codes"] == ["AMBIGUOUS_ORIENTATION"]:
        sr = {"paper_effect_allele": None, "mapped_forward_allele": None, "orientation_status": "AMBIGUOUS_ORIENTATION"}
    elif g["verdict"] in ("SUPPORTS", "REFUTES"):
        paper_ea, paper_fwd_ea, orient = _resolve_sr_paper_strand(item)
        sr = {"paper_effect_allele": paper_ea, "mapped_forward_allele": paper_fwd_ea, "orientation_status": orient}
    else:
        sr = {"paper_effect_allele": None, "mapped_forward_allele": None, "orientation_status": "NOT_STATED"}
    rationale = (
        f"Adjudicated as {g['verdict']}"
        + (f" ({', '.join(g['defect_codes'])})" if g["defect_codes"] else "")
        + f" for {vp['rsid']} against passport and source packet."
    )
    obj = {
        "verdict": g["verdict"],
        "defect_codes": list(g["defect_codes"]),
        "strand_resolution": sr,
        "extracted_numbers": nums,
        "evidence_spans": ev,
        "rationale": rationale,
    }
    return json.dumps(obj, ensure_ascii=False)


def build_response_only_example(
    prompt_msgs: list[dict[str, str]],
    assistant_text: str,
    encode_fn: Any,
    *,
    max_length: int = 6144,
    im_end: str = "<|im_end|>",
) -> dict[str, list[int]] | None:
    """Format prompt + response with response-only label masking (-100 on prompt tokens).

    Returns None if total length would exceed max_length (zero truncation invariant).
    """
    prompt_str = (
        f"<|im_start|>system\n{prompt_msgs[0]['content']}{im_end}\n"
        f"<|im_start|>user\n{prompt_msgs[1]['content']}{im_end}\n"
        f"<|im_start|>assistant\n"
    )
    resp_str = f"{assistant_text}{im_end}\n"
    p_ids = list(encode_fn(prompt_str))
    r_ids = list(encode_fn(resp_str))
    if len(p_ids) + len(r_ids) > max_length:
        return None
    return {
        "input_ids": p_ids + r_ids,
        "labels": [-100] * len(p_ids) + r_ids,
    }


def export_trl_only(
    train_jsonl: Path = ROOT / "data" / "train" / "train_v0.3.1.jsonl",
    out_path: Path = ROOT / "data" / "train" / "train_v0.3.1_trl.jsonl",
) -> int:
    """Deterministically regenerate the derived TRL GRPO JSONL byte-for-byte from train JSONL."""
    items = [json.loads(line) for line in train_jsonl.read_text().splitlines() if line.strip()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w") as fh:
        for it in items:
            msgs = [
                {"role": "system", "content": C.OUTPUT_CONTRACT_PROMPT},
                {"role": "user", "content": json.dumps(C.serialize_prompt_item(it), ensure_ascii=False, sort_keys=True)},
            ]
            row = {
                "item_id": it["item_id"],
                "prompt": msgs,
                "variant_passport": it["variant_passport"],
                "source_packet": it["source_packet"],
                "gold": it["gold"],
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def export_trl_and_sft(train_items: list[dict[str, Any]], out_dir: Path, *, sft_max: int = 900) -> dict[str, int]:
    """Export top-level TRL GRPO columns and zero-truncation SFT warm-start JSONL (enable_thinking=True)."""
    trl_path = out_dir / "train_v0.3.1_trl.jsonl"
    sft_path = out_dir / "sft_warmstart_v0.3.1.jsonl"
    trl_n = 0
    with trl_path.open("w") as fh:
        for it in train_items:
            msgs = [
                {"role": "system", "content": C.OUTPUT_CONTRACT_PROMPT},
                {"role": "user", "content": json.dumps(C.serialize_prompt_item(it), ensure_ascii=False, sort_keys=True)},
            ]
            # Exact top-level columns expected by genohalt.grader.make_trl_reward_funcs()
            row = {
                "item_id": it["item_id"],
                "prompt": msgs,
                "variant_passport": it["variant_passport"],
                "source_packet": it["source_packet"],
                "gold": it["gold"],
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            trl_n += 1

    # Stratified SFT warm-start subset strictly from train, zero truncation
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in train_items:
        g = it["gold"]
        key = g["defect_codes"][0] if g["verdict"] == "HALT_DEFECT" else g["verdict"]
        buckets[key].append(it)
    sft_n = 0
    dropped_len = 0
    per_halt = max(1, sft_max // 15)
    selected: list[dict[str, Any]] = []
    for key, arr in sorted(buckets.items()):
        cap = per_halt * 3 if key in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO") else per_halt
        selected.extend(arr[:cap])
    with sft_path.open("w") as fh:
        for it in selected:
            msgs = [
                {"role": "system", "content": C.OUTPUT_CONTRACT_PROMPT},
                {"role": "user", "content": json.dumps(C.serialize_prompt_item(it), ensure_ascii=False, sort_keys=True)},
            ]
            think = make_terse_think(it)
            ans_json = _build_assistant_json(it)
            assistant = f"{think}\n{ans_json}"
            # Verify generated SFT target earns valid parse + exact reward > 1.0!
            from . import grader as G
            br = G.grade_completion(assistant, it)
            if br.parse_error is not None or br.r_verdict <= 0:
                continue
            est_total = _est_tokens(msgs[0]["content"]) + _est_tokens(msgs[1]["content"]) + _est_tokens(assistant) + 32
            if est_total > MAX_SFT_EST_TOKENS:
                dropped_len += 1
                continue
            fh.write(json.dumps({
                "item_id": it["item_id"],
                "enable_thinking": True,
                "messages": [*msgs, {"role": "assistant", "content": assistant}],
                "est_total_tokens": est_total,
                "est_think_tokens": _est_tokens(think),
            }, ensure_ascii=False) + "\n")
            sft_n += 1
    return {"trl_rows": trl_n, "sft_rows": sft_n, "sft_dropped_len": dropped_len}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--train-per-code", type=int, default=200)
    ap.add_argument("--val-per-code", type=int, default=10)
    ap.add_argument("--gold-per-code", type=int, default=20)
    ap.add_argument(
        "--export-trl-only",
        action="store_true",
        help="Deterministically regenerate data/train/train_v0.3.1_trl.jsonl from train_v0.3.1.jsonl",
    )
    args = ap.parse_args(argv)
    if args.export_trl_only:
        import hashlib
        out_p = ROOT / "data" / "train" / "train_v0.3.1_trl.jsonl"
        n = export_trl_only(ROOT / "data" / "train" / "train_v0.3.1.jsonl", out_p)
        digest = hashlib.sha256(out_p.read_bytes()).hexdigest()
        print(json.dumps({"trl_rows": n, "path": str(out_p), "sha256": digest}, indent=2))
        return 0
    rng = random.Random(args.seed)

    # Hold out ALL smoke_v0.3.1 pmcids and rsids from train/val/gold
    smoke_items = [json.loads(l) for l in SMOKE_V31.read_text().splitlines() if l.strip()]
    smoke_pmcids = {it["source_packet"]["document_header"]["pmcid"] for it in smoke_items}
    smoke_rsids = {it["variant_passport"]["rsid"] for it in smoke_items}

    articles, passports, cands, prov_rows, triage_rows = _load_corpus()
    prov_pmcids = {r["pmcid"] for r in prov_rows if r["pmcid"] in articles}

    # Build connected components over (pmcid, rsid) BEFORE partitioning!
    uf = UnionFind()
    for c in cands:
        if c["pmcid"] in smoke_pmcids or c["rsid"] in smoke_rsids:
            continue
        if c["pmcid"] in articles and c["rsid"] in passports:
            uf.union(f"P:{c['pmcid']}", f"R:{c['rsid']}")
    # Also union provenance primary articles with any passport rsIDs appearing in their text OR tables
    for pmcid in prov_pmcids:
        if pmcid in smoke_pmcids:
            continue
        txt = " ".join(str(p.get("text", "")) for p in articles[pmcid].get("passages", []))
        tbl_txt = " ".join(str(x) for t in articles[pmcid].get("tables", []) for r in t.get("rows", []) for x in r)
        for rs in set(RS_RE.findall(txt + " " + tbl_txt)):
            if rs in passports and rs not in smoke_rsids:
                uf.union(f"P:{pmcid}", f"R:{rs}")
    for pmcid in articles:
        if pmcid not in smoke_pmcids:
            uf.find(f"P:{pmcid}")

    comp_of_pmcid = {p: f"comp-{uf.find(f'P:{p}')}" for p in articles if p not in smoke_pmcids}
    # Group candidate PMCIDs by connected component
    comp_to_pmcids: dict[str, list[str]] = defaultdict(list)
    for p, cid in comp_of_pmcid.items():
        comp_to_pmcids[cid].append(p)
    comp_to_cands: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cands:
        if c["pmcid"] in comp_of_pmcid and c["rsid"] not in smoke_rsids:
            comp_to_cands[comp_of_pmcid[c["pmcid"]]].append(c)

    # Rank components: pin natural-provenance-ready (esp. PMC13340962) and triage-flagged components
    # into gold and val FIRST, then allocate remaining pool to maximize train toward 1,200-3,000!
    triage_pmcids = {r["pmcid"] for r in triage_rows}
    prov_ready_pmcids = {p for p in prov_pmcids if p in articles and p not in smoke_pmcids and _is_prov_ready(articles[p], passports, smoke_rsids)}
    all_comps = sorted(comp_to_pmcids.keys())
    rng.shuffle(all_comps)

    def comp_sr_w(cid: str) -> int:
        cnt = 0
        seen_r: set[str] = set()
        for c in comp_to_cands.get(cid, []):
            if c["rsid"] in passports and c["rsid"] not in seen_r and c["ci_excludes_one"] and c["has_ea_hint"] and not passports[c["rsid"]].get("palindromic"):
                seen_r.add(c["rsid"])
                cnt += 1
        return cnt

    def comp_pal_w(cid: str) -> int:
        return len({c["rsid"] for c in comp_to_cands.get(cid, []) if c["rsid"] in passports and passports[c["rsid"]].get("palindromic")})

    def comp_halt_w(cid: str) -> int:
        return len({c["rsid"] for c in comp_to_cands.get(cid, []) if c["rsid"] in passports and not passports[c["rsid"]].get("palindromic")})

    gold_comps: set[str] = set()
    val_comps: set[str] = set()
    train_comps: set[str] = set()
    assigned: set[str] = set()

    def _stats(cs: set[str]) -> tuple[int, int, int, int]:
        return (
            sum(comp_sr_w(c) for c in cs),
            sum(comp_pal_w(c) for c in cs),
            sum(comp_halt_w(c) for c in cs),
            sum(1 for c in cs if any(p in prov_ready_pmcids for p in comp_to_pmcids[c])),
        )

    # 1) Pin PMC13340962 (and other natural provenance-ready components) into gold first, then val, then train
    pinned_first = [cid for cid in all_comps if any(p in _PIN_GOLD_PMCIDS for p in comp_to_pmcids[cid])]
    other_prov_ready = [cid for cid in all_comps if cid not in pinned_first and any(p in prov_ready_pmcids for p in comp_to_pmcids[cid])]
    for cid in pinned_first:
        gold_comps.add(cid)
        assigned.add(cid)
    for cid in other_prov_ready:
        _, _, _, gp = _stats(gold_comps)
        _, _, _, vp = _stats(val_comps)
        if gp < args.gold_per_code:
            gold_comps.add(cid)
        elif vp < args.val_per_code:
            val_comps.add(cid)
        else:
            train_comps.add(cid)
        assigned.add(cid)

    # 2) Route giant multi-article components (e.g. >= 5 articles sharing a classic hub rsID like rs56259923)
    # straight into train first so gold & val remain compact independent components and never starve train!
    remaining = [cid for cid in all_comps if cid not in assigned]
    giant_comps = [cid for cid in remaining if len(comp_to_pmcids[cid]) >= 5]
    for cid in giant_comps:
        train_comps.add(cid)
        assigned.add(cid)

    # 3) Budget-first allocation for gold (natural strict-anchored palindromes + triage hits prioritized),
    # then val, then ALL rest to train!
    remaining = [cid for cid in all_comps if cid not in assigned]
    nat_anc_pal_comps = [
        cid for cid in remaining
        if any(
            c["rsid"] in passports
            and passports[c["rsid"]].get("palindromic")
            and c["ci_excludes_one"]
            and _find_strict_anchor_sentence(articles[c["pmcid"]]) is not None
            for c in comp_to_cands.get(cid, [])
            if c["pmcid"] in articles
        )
    ]
    nat_anc_set = set(nat_anc_pal_comps)
    triage_pref = [cid for cid in remaining if cid not in nat_anc_set and any(p in triage_pmcids for p in comp_to_pmcids[cid])]
    non_triage = [cid for cid in remaining if cid not in nat_anc_set and cid not in set(triage_pref)]
    ordered = triage_pref + non_triage

    # Place natural strict-anchored palindromic components into gold and val first (up to ~1/6 target)
    g_nat_pal = v_nat_pal = 0
    g_nat_pal_cap = max(1, round(3 * args.gold_per_code / 6) * 2)
    v_nat_pal_cap = max(1, round(3 * args.val_per_code / 6) * 2)
    for cid in nat_anc_pal_comps:
        if g_nat_pal < g_nat_pal_cap:
            gold_comps.add(cid); g_nat_pal += 1
        elif v_nat_pal < v_nat_pal_cap:
            val_comps.add(cid); v_nat_pal += 1
        else:
            train_comps.add(cid)
        assigned.add(cid)

    g_sr_need = int(math.ceil(6 * args.gold_per_code * 1.15))
    g_pal_need = int(math.ceil(args.gold_per_code * 2.2))
    g_halt_need = int(math.ceil(11 * args.gold_per_code * 1.25))
    v_sr_need = int(math.ceil(6 * args.val_per_code * 1.15))
    v_pal_need = int(math.ceil(args.val_per_code * 2.2))
    v_halt_need = int(math.ceil(11 * args.val_per_code * 1.25))

    for cid in ordered:
        sw, pw, hw = comp_sr_w(cid), comp_pal_w(cid), comp_halt_w(cid)
        gs, gp, gh, _ = _stats(gold_comps)
        vs, vp, vh, _ = _stats(val_comps)
        if (gs < g_sr_need and sw > 0) or (gp < g_pal_need and pw > 0) or (gh < g_halt_need and hw > 0):
            gold_comps.add(cid)
        elif (vs < v_sr_need and sw > 0) or (vp < v_pal_need and pw > 0) or (vh < v_halt_need and hw > 0):
            val_comps.add(cid)
        else:
            train_comps.add(cid)

    # Keep NEI passports strictly disjoint by rsid across splits (budget gold & val first, rest to train!)
    cand_rsids_by_split = {
        s: {c["rsid"] for cid in cs for c in comp_to_cands.get(cid, [])}
        for s, cs in (("train", train_comps), ("val", val_comps), ("gold", gold_comps))
    }
    # Also exclude rsIDs present in provenance_primary tables/passages from NEI pool of other splits
    for s, cs in (("train", train_comps), ("val", val_comps), ("gold", gold_comps)):
        for cid in cs:
            for p in comp_to_pmcids[cid]:
                if p in prov_pmcids:
                    txt = " ".join(str(x.get("text", "")) for x in articles[p].get("passages", []))
                    tbl = " ".join(str(v) for t in articles[p].get("tables", []) for r in t.get("rows", []) for v in r)
                    cand_rsids_by_split[s].update(RS_RE.findall(txt + " " + tbl))

    unused_nonpal = [
        rs for rs in sorted(passports)
        if rs not in smoke_rsids and not passports[rs].get("palindromic") and all(rs not in s for s in cand_rsids_by_split.values())
    ]
    unused_pal = [
        rs for rs in sorted(passports)
        if rs not in smoke_rsids and passports[rs].get("palindromic") and all(rs not in s for s in cand_rsids_by_split.values())
    ]
    rng.shuffle(unused_nonpal)
    rng.shuffle(unused_pal)

    def _take_nei(n_total: int) -> list[dict[str, Any]]:
        n_pal = min(len(unused_pal), max(1, round(n_total / 6)))
        n_non = min(len(unused_nonpal), max(0, n_total - n_pal))
        picked = [passports[r] for r in unused_nonpal[:n_non]] + [passports[r] for r in unused_pal[:n_pal]]
        del unused_nonpal[:n_non]
        del unused_pal[:n_pal]
        return picked

    g_nei_need = int(math.ceil(3 * args.gold_per_code * 1.25))
    v_nei_need = int(math.ceil(3 * args.val_per_code * 1.25))
    nei_pool = {
        "gold": _take_nei(g_nei_need),
        "val": _take_nei(v_nei_need),
        "train": [passports[r] for r in unused_nonpal + unused_pal],
    }

    split_data: dict[str, list[dict[str, Any]]] = {}
    for split_name, cs, target in (
        ("gold", gold_comps, args.gold_per_code),
        ("val", val_comps, args.val_per_code),
        ("train", train_comps, args.train_per_code),
    ):
        p_cands = [c for cid in cs for c in comp_to_cands.get(cid, [])]
        p_arts = [articles[p] for cid in cs for p in comp_to_pmcids[cid] if articles[p].get("tables") and articles[p].get("passages")]
        p_prov = [articles[p] for cid in cs for p in comp_to_pmcids[cid] if p in prov_pmcids]
        split_data[split_name] = _build_split_items(
            split_name, p_cands, p_arts, p_prov, nei_pool[split_name],
            articles, passports, comp_of_pmcid, rng, per_code_target=target,
            smoke_rsids=smoke_rsids,
        )

    # Disjointness check across ALL 4 splits (train, val, gold, smoke_v0.3.1)!
    overlaps = SP.check_split_disjointness(split_data["train"], split_data["val"], split_data["gold"])
    overlaps_smoke = SP.check_split_disjointness(
        split_data["train"], split_data["val"] + split_data["gold"], smoke_items,
    )
    assert all(not v for v in overlaps.values()), f"SPLIT LEAKAGE: {overlaps}"
    assert all(not v for v in overlaps_smoke.values()), f"SMOKE LEAKAGE: {overlaps_smoke}"

    # Write splits
    summary: dict[str, Any] = {"schema_version": C.SCHEMA_VERSION, "split_disjointness": overlaps, "splits": {}}
    for split_name, items in split_data.items():
        out_dir = ROOT / "data" / split_name
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{split_name}_v0.3.1.jsonl"
        with path.open("w") as fh:
            for it in items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
        # P1/P2/P3 slot distribution check for train synthetic prose
        slot_dist = Counter(
            it["gold"]["critical_prose_spans"][0]["source_id"]
            for it in items
            if it["gold"]["critical_prose_spans"] and it["mutation_operator"].startswith("train.")
        )
        ops = Counter(it["mutation_operator"] for it in items)
        sr_dirs = Counter(
            it["candidate_claim"]["claimed_direction"]
            for it in items if it["gold"]["verdict"] in ("SUPPORTS", "REFUTES")
        )
        summary["splits"][split_name] = {
            "n": len(items),
            "class_counts": dict(Counter(it["gold"]["verdict"] for it in items)),
            "defect_code_counts": dict(Counter(c for it in items for c in it["gold"]["defect_codes"])),
            "operators": dict(ops),
            "sr_claim_directions": dict(sr_dirs),
            "train_prose_slot_dist": dict(slot_dist),
            "max_prompt_chars": max(len(json.dumps(C.serialize_prompt_item(it), ensure_ascii=False)) for it in items),
        }

    # Verify zero train/heldout operator overlap
    train_ops = set(summary["splits"]["train"]["operators"]) & set(REG.OPERATORS)
    held_ops = (set(summary["splits"]["gold"]["operators"]) | set(summary["splits"]["val"]["operators"])) & set(REG.OPERATORS)
    assert train_ops.isdisjoint(held_ops), (train_ops, held_ops)
    assert train_ops <= set(REG.TRAIN_OPERATORS), train_ops
    assert held_ops <= set(REG.HELDOUT_OPERATORS), held_ops

    # Record per-split palindromic rates across classes (verifying no palindromic:true shortcut!)
    for split_name, items in split_data.items():
        pal_rates = {}
        for v in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "HALT_DEFECT"):
            sub = [x for x in items if x["gold"]["verdict"] == v]
            pal_rates[v] = f"{sum(1 for x in sub if x['variant_passport']['palindromic'])}/{len(sub)}"
        summary["splits"][split_name]["palindromic_by_class"] = pal_rates

    # Export TRL GRPO + SFT warm-start strictly from train
    summary["exports"] = export_trl_and_sft(split_data["train"], ROOT / "data" / "train")

    # Export stratified 60-item blind double-coding sheet + key from gold (when gold >= 60)
    gold_items = split_data["gold"]
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in gold_items:
        g = it["gold"]
        key = g["defect_codes"][0] if g["verdict"] == "HALT_DEFECT" else g["verdict"]
        by_bucket[key].append(it)
    dc_k = min(4, *(len(by_bucket[c]) for c in C.DEFECT_CODES), *(len(by_bucket[v]) // 3 for v in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")))
    dc_items: list[dict[str, Any]] = []
    for v in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"):
        dc_items.extend(by_bucket[v][: 3 * dc_k])
    for c in C.DEFECT_CODES:
        dc_items.extend(by_bucket[c][:dc_k])
    rng.shuffle(dc_items)
    blind_path = ROOT / "data" / "gold" / "double_code_60_blind.jsonl"
    key_path = ROOT / "data" / "gold" / "double_code_60_key.jsonl"
    with blind_path.open("w") as bf, key_path.open("w") as kf:
        for idx, it in enumerate(dc_items):
            anon_id = f"dc-{idx:03d}"
            bf.write(json.dumps({
                "dc_id": anon_id,
                **C.serialize_prompt_item(it),
            }, ensure_ascii=False) + "\n")
            kf.write(json.dumps({
                "dc_id": anon_id,
                "item_id": it["item_id"],
                "gold": it["gold"],
            }, ensure_ascii=False) + "\n")
    summary["double_code_n"] = len(dc_items)
    audit_path = MANIFESTS / "cp4-passport-audit.json"
    if audit_path.exists():
        audit_data = json.loads(audit_path.read_text())
        summary["passport_audit"] = {
            k: v for k, v in audit_data.items() if k not in ("rejected_sample", "quarantined_sample")
        }

    (MANIFESTS / "cp4-build-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
