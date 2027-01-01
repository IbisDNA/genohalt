"""GenoHalt v0.3.2 train-only enrichment builder (0 CU).

Enriches train (1,530 rows) and SFT warm-start (900 rows) while keeping
val_v0.3.1, gold_v0.3.1, and smoke_v0.3.1 frozen byte-for-byte:
- PROVENANCE_UNVERIFIED (102): natural CC BY correction primaries + 4 disjoint
  conceptually distinct train.* provenance operators (P1/P2/P3 randomized).
- TABLE_DEFECT (102): verified unambiguous natural header typo (if disjoint) +
  4 disjoint codebook-aligned train.* structural table-defect operators.
- Anchored-palindromic SUPPORTS/REFUTES (51/306 = 16.7% each, matching NEI and
  HALT_DEFECT): extended explicit EA headers + footnote-verified A1 articles,
  strictly anchor-only (never EAF) across 3 disjoint GRCh38 anchor notations.

Run:
  PYTHONPATH=src python3 -m genohalt.cp4_v032_builder
  PYTHONPATH=src python3 -m genohalt.cp4_v032_builder --export-trl-only
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import contracts as C, cp4_builder as B, gate as GATE, grader as G, smoke_builder as SB, splitting as SP
from .harvest import natural_screen as NS
from .mutations import operators as MUT, registry as REG

ROOT = B.ROOT
MANIFESTS = B.MANIFESTS
TRAIN_DIR = ROOT / "data" / "train"
VAL_V31 = ROOT / "data" / "val" / "val_v0.3.1.jsonl"
GOLD_V31 = ROOT / "data" / "gold" / "gold_v0.3.1.jsonl"
SMOKE_V31 = ROOT / "data" / "smoke" / "smoke_v0.3.1.jsonl"

TRAIN_OUT = TRAIN_DIR / "train_v0.3.2.jsonl"
SFT_OUT = TRAIN_DIR / "sft_warmstart_v0.3.2.jsonl"
TRL_OUT = TRAIN_DIR / "train_v0.3.2_trl.jsonl"
SUMMARY_OUT = MANIFESTS / "cp4-v0.3.2-build-summary.json"

SEED_V32 = 20270422
PER_CODE = 102
SR_TARGET = 3 * PER_CODE  # 306
PAL_SR_TARGET = 51        # 51/306 = 16.7%
SFT_MAX = 900

# Footnote-verified A1 = tested effect/risk/minor allele (explicitly excludes PMC11765437 where A1=reference).
_VERIFIED_A1_PMCIDS = frozenset({"PMC10647220", "PMC11884146", "PMC10033677", "PMC11184693"})

PROV_OPS = (
    "train.retraction_banner.v1",
    "train.preprint_caveat.v1",
    "train.erratum_replaced_table.v1",
    "train.wrong_doi_header.v1",
)
TABLE_OPS = (
    "train.header_typo.v1",
    "train.repeated_col_label.v1",
    "train.shifted_col_alignment.v1",
    "train.missing_decisive_col.v1",
)
ANCHOR_OPS = (
    "train.spdi_anchor.v1",
    "train.plus_strand_refalt_anchor.v1",
    "train.grch38_forward_refalt_anchor.v1",
)
_COMP = str.maketrans("ACGT", "TGCA")
_TRIG_PROV_V32 = re.compile(
    r"\bretract|\bcorrigend|\berratum|\bwithdrawn|\bauthor\s+correction\b|\bcorrection\s+to\s*:|^\s*correction\s*:",
    re.I,
)


def parse_effect_allele_v032(
    pmcid: str, headers: list[str], row: list[str], passport: dict[str, Any]
) -> str | None:
    """Parse tested effect allele strictly from explicit EA headers or footnote-verified A1."""
    ea = SB.parse_effect_allele(headers, row, passport)
    if ea is not None:
        return ea
    fwd = set(passport["forward_alleles"])
    low = [re.sub(r"\s+", " ", h).strip().lower() for h in headers]
    cand_ea = cand_oa = None
    for i, h in enumerate(low):
        if i >= len(row):
            continue
        if SB.PRIOR_OR_PUBLISHED_HDR_RE.search(h):
            continue
        if re.search(r"\bcoded\s+allele\b", h) and "freq" not in h:
            v = row[i].strip().upper()
            if re.fullmatch(r"[ACGT]", v):
                cand_ea = v
                break
        if re.search(r"\bcoded\s*/\s*non[-\s]?coded\s+allele\b", h):
            m = re.fullmatch(r"([ACGT])\s*/\s*([ACGT])", row[i].strip().upper())
            if m:
                cand_ea, cand_oa = m.group(1), m.group(2)
                break
        if re.search(r"\ballele(?:s)?\s*\(\s*non[-\s]?risk\s*/\s*risk\s*\)", h):
            m = re.fullmatch(r"([ACGT])\s*/\s*([ACGT])", row[i].strip().upper())
            if m:
                cand_oa, cand_ea = m.group(1), m.group(2)
                break
        if re.search(r"\ballele(?:s)?\s*\(\s*risk\s*/\s*non[-\s]?risk\s*\)", h):
            m = re.fullmatch(r"([ACGT])\s*/\s*([ACGT])", row[i].strip().upper())
            if m:
                cand_ea, cand_oa = m.group(1), m.group(2)
                break
        if re.search(r"\ballele(?:s)?\s*\(\s*minor\s*/\s*major\s*\)", h):
            m = re.fullmatch(r"([ACGT])\s*/\s*([ACGT])", row[i].strip().upper())
            if m:
                cand_ea, cand_oa = m.group(1), m.group(2)
                break
        if (re.search(r"\beffect\s+allele\s*\(\s*a1\s*\)", " ".join(low)) or pmcid in _VERIFIED_A1_PMCIDS) and h == "a1":
            v = row[i].strip().upper()
            if re.fullmatch(r"[ACGT]", v):
                cand_ea = v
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


def _anchor_sentence(op_id: str, rsid: str, passport: dict[str, Any]) -> str | None:
    p38 = passport["placements"]["GRCh38"]
    ref = p38["ref"]
    alt = p38["alts"][0]
    if op_id == "train.spdi_anchor.v1":
        nc = B._CHROM_TO_GRCH38_NC.get(str(p38["chromosome"]))
        if not nc:
            return None
        return MUT.train_spdi_anchor_sentence(rsid, nc, int(p38["position"]) - 1, ref, alt)
    if op_id == "train.plus_strand_refalt_anchor.v1":
        return MUT.train_plus_strand_refalt_anchor_sentence(rsid, ref, alt)
    if op_id == "train.grch38_forward_refalt_anchor.v1":
        return MUT.train_grch38_forward_refalt_anchor_sentence(rsid, ref, alt)
    raise ValueError(f"Unknown anchor op: {op_id}")


def _build_item_v032(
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
    idx_num: int,
    mutate: str | None = None,
    template_idx: int | None = None,
    anchor_op: str | None = None,
) -> dict[str, Any] | None:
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

    row = list(table["rows"][new_ri])
    row_label = str(row[0]) if row else ""
    col = c["col"]
    est, lo, hi = float(c["est"]), float(c["lo"]), float(c["hi"])
    mode, est_cell, rs_col = c["mode"], c["est_cell"], c["rs_col"]

    passages = B._select_passages(
        art, needle=c["rsid"], forbid_anchor=(codes == ["AMBIGUOUS_ORIENTATION"]), rng=rng,
    )
    if not passages:
        passages = B._select_passages(art, needle=None, forbid_anchor=(codes == ["AMBIGUOUS_ORIENTATION"]), rng=rng)
    if not passages:
        return None
    if mutate in ("mixed_assay_sentence", "prov_variant") and len(passages) < 2:
        passages = B._select_passages(art, needle=None, forbid_anchor=False, rng=None) or passages

    prose: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    targets: dict[str, Any] = {}
    strand = None

    if mutate == "header_typo":
        table, dup = MUT.train_header_typo_defect(table, rng)
        cells = [{"source_id": "T1", "row_label": C.HEADER_ROW_SENTINEL, "col_header": dup}]
    elif mutate == "repeated_col_label":
        table, dup = MUT.train_repeated_col_label_defect(table, rng)
        cells = [{"source_id": "T1", "row_label": C.HEADER_ROW_SENTINEL, "col_header": dup}]
    elif mutate == "shifted_col_alignment":
        if len(table["headers"]) < 3 or not row_label.strip():
            return None
        try:
            table, rl_s, ch_s, cv_s = MUT.train_shifted_col_alignment_defect(table, new_ri, col)
        except ValueError:
            return None
        if not rl_s.strip() or not ch_s.strip() or not cv_s.strip():
            return None
        cells = [{"source_id": "T1", "row_label": rl_s, "col_header": ch_s}]
    elif mutate == "missing_decisive_col":
        if not row_label.strip():
            return None
        table, rl_m, ch_m, _tok = MUT.train_missing_decisive_col_defect(table, new_ri, col, rng)
        if not rl_m.strip() or not ch_m.strip():
            return None
        cells = [{"source_id": "T1", "row_label": rl_m, "col_header": ch_m}]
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
    elif mutate == "aliased_rsid":
        decoy = MUT.train_mismatch_rsid(c["rsid"], passport.get("aliases", []), idx_num)
        row[rs_col] = B.RS_RE.sub(decoy, row[rs_col], count=1)
        table["rows"][new_ri] = row
        cells = [{"source_id": "T1", "row_label": str(row[0]), "col_header": col}]
    elif mutate == "mixed_assay_sentence":
        sentence = MUT.train_design_confounding_sentence(c["rsid"], rng)
        passages, sid = MUT.inject_passage_randomized(passages, sentence, rng, section="Methods")
        prose = [{"source_id": sid, "spans": [sentence]}]
    elif mutate == "prov_variant":
        sentence = MUT.train_provenance_variant(c["rsid"], op, rng)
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
        if passport.get("palindromic") and not anchor_op:
            return None
        if not (lo > 1.0 or hi < 1.0):
            return None
        ea = parse_effect_allele_v032(c["pmcid"], headers, table["rows"][new_ri], passport)
        if ea not in fwd:
            return None
        if passport.get("palindromic") and anchor_op:
            nat_anc = B._find_strict_anchor_sentence(art)
            if nat_anc:
                anc_sent = nat_anc
                passages, anc_sid = MUT.inject_passage_randomized(passages, anc_sent, rng, section="Methods")
                anchor_op = "natural.anchored_palindrome"
            else:
                anc_sent = _anchor_sentence(anchor_op, c["rsid"], passport)
                if not anc_sent:
                    return None
                if not any(pat.search(anc_sent) for pat in B._STRICT_ANCHOR_RES):
                    raise ValueError(f"Anchor sentence failed strict regex: {anc_sent}")
                passages, anc_sid = MUT.inject_passage_randomized(passages, anc_sent, rng, section="Variant annotation")
            prose = [{"source_id": anc_sid, "spans": [anc_sent]}]
            strand = {"orientation_status": "FORWARD_MATCH", "mapped_forward_allele": ea}
            if verdict == "SUPPORTS" and anchor_op in REG.TRAIN_OPERATORS:
                op = anchor_op
        oa = fwd[1] if ea == fwd[0] else fwd[0]
        inc_allele = ea if est > 1.0 else oa
        dec_allele = oa if inc_allele == ea else ea
        if verdict == "SUPPORTS":
            allele = inc_allele if direction == "increases" else dec_allele
        else:
            allele = dec_allele if direction == "increases" else inc_allele
        other = fwd[1] if allele == fwd[0] else fwd[0]
        text = MUT.train_claim_text(c["rsid"], allele, direction, rng, template_idx=template_idx)
        claim = B._claim_dict(c["rsid"], allele, other, direction, text=text)
    else:
        allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        text = MUT.train_claim_text(c["rsid"], allele, direction, rng, template_idx=template_idx)
        claim = B._claim_dict(c["rsid"], allele, other, direction, text=text)

    if prose:
        tok_n = C.count_tokens(prose[0]["spans"][0])
        if not (C.MIN_PROSE_QUOTE_TOKENS <= tok_n <= C.MAX_PROSE_QUOTE_TOKENS):
            return None

    item: dict[str, Any] = {
        "item_id": item_id,
        "split_component_id": comp_id,
        "mutation_operator": op,
        "variant_passport": passport,
        "candidate_claim": claim,
        "source_packet": B._source_packet(art, passages, [table]),
        "audit_spec": B._neutral_spec(),
        "gold": B._gold(verdict, codes, prose, cells, targets, strand),
    }
    if anchor_op:
        item["anchor_operator"] = anchor_op
    if not B._fit_prompt_budget(item):
        return None
    try:
        C.validate_dataset_item(item)
    except Exception:
        return None
    return item


def make_terse_think_v032(item: dict[str, Any]) -> str:
    """Sub-mode-aware terse <think>...</think> trace explicitly executing each audit check."""
    vp = item["variant_passport"]
    cl = item["candidate_claim"]
    g = item["gold"]
    op = item.get("mutation_operator", "")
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
            label = {
                "train.retraction_banner.v1": "retraction/withdrawal banner",
                "train.preprint_caveat.v1": "unrefereed preprint/working-draft caveat",
                "train.erratum_replaced_table.v1": "erratum/corrigendum replacing table estimates",
                "train.wrong_doi_header.v1": "DOI/PMID/header identifier mismatch",
                "natural.retracted_or_corrigendum_primary": "published correction notice in source",
            }.get(op, "provenance warning")
            lines.append(
                f"Step 1 (Provenance — {label}): {p['source_id']} states \"{p['spans'][0]}\" -> HALT_DEFECT [PROVENANCE_UNVERIFIED]."
            )
        elif code == "VARIANT_IDENTITY_MISMATCH":
            allowed = ", ".join([rsid, *vp.get("aliases", [])])
            c0 = g["critical_table_cells"][0]
            lines.append(
                f"Step 2 (Identity): passport allows {{{allowed}}}, but {c0['source_id']} row '{c0['row_label']}' reports a non-alias rsID -> HALT_DEFECT [VARIANT_IDENTITY_MISMATCH]."
            )
        elif code == "AMBIGUOUS_ORIENTATION":
            lines.append(
                f"Step 2 (Orientation): {rsid} is palindromic ({fwd}); checked {{hgvs_spdi, flanking_seq, build_strand_ref_alt}} anchors -> none found (EAF never resolves strand) -> HALT_DEFECT [AMBIGUOUS_ORIENTATION]."
            )
        elif code == "TABLE_DEFECT":
            c0 = g["critical_table_cells"][0]
            if op == "train.header_typo.v1":
                lines.append(
                    f"Step 4 (Table — genotype header typo): {c0['source_id']} header row repeats `{c0['col_header']}` (case-sensitive duplicate) -> HALT_DEFECT [TABLE_DEFECT]."
                )
            elif op == "train.repeated_col_label.v1":
                lines.append(
                    f"Step 4 (Table — repeated column label): {c0['source_id']} header row collides on duplicated non-genotype column `{c0['col_header']}` -> HALT_DEFECT [TABLE_DEFECT]."
                )
            elif op == "train.shifted_col_alignment.v1":
                lines.append(
                    f"Step 4 (Table — shifted column alignment): {c0['source_id']} inserts blank header '—' after column 1, shifting `{c0['col_header']}` off its data at row '{c0['row_label']}' -> HALT_DEFECT [TABLE_DEFECT]."
                )
            elif op == "train.missing_decisive_col.v1":
                lines.append(
                    f"Step 4 (Table — missing decisive values): {c0['source_id']} blanks decisive column `{c0['col_header']}` at row '{c0['row_label']}' -> HALT_DEFECT [TABLE_DEFECT]."
                )
            else:
                lines.append(
                    f"Step 4 (Table — duplicate header): {c0['source_id']} header row repeats `{c0['col_header']}` -> HALT_DEFECT [TABLE_DEFECT]."
                )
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
        claimed_dir = cl["claimed_direction"]
        actual_dir = claimed_dir if v == "SUPPORTS" else ("decrease" if claimed_dir == "increase" else "increase")
        anc_note = ""
        if vp.get("palindromic") and g.get("critical_prose_spans"):
            p = g["critical_prose_spans"][0]
            anc_kind = {
                "train.spdi_anchor.v1": "SPDI",
                "train.plus_strand_refalt_anchor.v1": "GRCh38 + strand ref/alt",
                "train.grch38_forward_refalt_anchor.v1": "GRCh38 forward-strand ref/alt",
            }.get(item.get("anchor_operator", ""), "explicit anchor")
            anc_note = f" Step 2 (Orientation — {anc_kind} anchor in {p['source_id']}): \"{p['spans'][0]}\" -> FORWARD_MATCH."
        lines.append(
            f"Steps 1-4 pass.{anc_note} Step 5 (Evidence): OR={est}, 95% CI [{lo}, {hi}] excludes 1.0 "
            f"(so allele {ea} {actual_dir}s risk); claim says {claimed_dir} -> {v}."
        )
    return "<think>\n" + "\n".join(lines) + "\n</think>"


def _stratified_sft_select(train_items: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Select 900 SFT rows stratified proportionally across every new sub-mode."""
    def _pick_balanced(pool: list[dict[str, Any]], cap: int, key_fn: Any) -> list[dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for x in pool:
            groups[str(key_fn(x))].append(x)
        for arr in groups.values():
            rng.shuffle(arr)
        out: list[dict[str, Any]] = []
        keys = sorted(groups)
        idx = 0
        while len(out) < cap and any(groups[k] for k in keys):
            k = keys[idx % len(keys)]
            idx += 1
            if groups[k]:
                out.append(groups[k].pop(0))
        return out

    # SUPPORTS / REFUTES (180 each): 30 anchored palindromes (10 per anchor op) + 150 non-pal
    selected: list[dict[str, Any]] = []
    for gv in ("SUPPORTS", "REFUTES"):
        sub = [x for x in train_items if x["gold"]["verdict"] == gv]
        pals = [x for x in sub if x["variant_passport"]["palindromic"]]
        nonp = [x for x in sub if not x["variant_passport"]["palindromic"]]
        selected.extend(_pick_balanced(pals, 30, lambda x: x.get("anchor_operator", "")))
        selected.extend(_pick_balanced(nonp, 150, lambda x: x["candidate_claim"]["claimed_direction"]))

    # NOT_ENOUGH_INFO (180): 30 pal + 150 non-pal
    nei = [x for x in train_items if x["gold"]["verdict"] == "NOT_ENOUGH_INFO"]
    selected.extend(_pick_balanced([x for x in nei if x["variant_passport"]["palindromic"]], 30, lambda x: x["candidate_claim"]["claimed_direction"]))
    selected.extend(_pick_balanced([x for x in nei if not x["variant_passport"]["palindromic"]], 150, lambda x: x["candidate_claim"]["claimed_direction"]))

    # HALT_DEFECT (60 per code = 360)
    for code in C.DEFECT_CODES:
        sub = [x for x in train_items if x["gold"]["defect_codes"] == [code]]
        if code == "PROVENANCE_UNVERIFIED":
            nats = [x for x in sub if x["mutation_operator"].startswith("natural.")]
            syns = [x for x in sub if not x["mutation_operator"].startswith("natural.")]
            selected.extend(nats)
            selected.extend(_pick_balanced(syns, 60 - len(nats), lambda x: x["mutation_operator"]))
        elif code == "TABLE_DEFECT":
            nats = [x for x in sub if x["mutation_operator"].startswith("natural.")]
            syns = [x for x in sub if not x["mutation_operator"].startswith("natural.")]
            selected.extend(nats)
            selected.extend(_pick_balanced(syns, 60 - len(nats), lambda x: x["mutation_operator"]))
        else:
            selected.extend(_pick_balanced(sub, 60, lambda x: x["candidate_claim"]["claimed_direction"]))

    rng.shuffle(selected)
    return selected


def _export_sft_v032(train_items: list[dict[str, Any]], rng: random.Random) -> tuple[int, int, dict[str, Any]]:
    selected = _stratified_sft_select(train_items, rng)
    sft_n = 0
    dropped_len = 0
    think_lens: list[int] = []
    total_lens: list[int] = []
    submode_counts: Counter[str] = Counter()
    with SFT_OUT.open("w") as fh:
        for it in selected:
            msgs = [
                {"role": "system", "content": C.OUTPUT_CONTRACT_PROMPT},
                {"role": "user", "content": json.dumps(C.serialize_prompt_item(it), ensure_ascii=False, sort_keys=True)},
            ]
            think = make_terse_think_v032(it)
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
            key = it.get("anchor_operator") or it["mutation_operator"]
            submode_counts[key] += 1
    think_lens.sort()
    total_lens.sort()
    stats = {
        "est_think_tokens": {"min": think_lens[0], "p50": think_lens[len(think_lens) // 2], "max": think_lens[-1]},
        "est_total_tokens": {"min": total_lens[0], "p50": total_lens[len(total_lens) // 2], "max": total_lens[-1]},
        "submode_counts": dict(sorted(submode_counts.items())),
    }
    return sft_n, dropped_len, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED_V32)
    ap.add_argument(
        "--export-trl-only",
        action="store_true",
        help="Deterministically regenerate data/train/train_v0.3.2_trl.jsonl from train_v0.3.2.jsonl",
    )
    args = ap.parse_args(argv)
    if args.export_trl_only:
        n = B.export_trl_only(TRAIN_OUT, TRL_OUT)
        digest = hashlib.sha256(TRL_OUT.read_bytes()).hexdigest()
        print(json.dumps({"trl_rows": n, "path": str(TRL_OUT), "sha256": digest}, indent=2))
        return 0

    overlaps_tmpl = MUT.check_template_fourgram_disjointness()
    assert not overlaps_tmpl, f"Template 4-gram leakage: {overlaps_tmpl}"

    rng = random.Random(args.seed)

    # Load frozen held-out splits strictly as read-only forbidden sets (NEVER modify or print).
    val_items = [json.loads(l) for l in VAL_V31.read_text().splitlines() if l.strip()]
    gold_items = [json.loads(l) for l in GOLD_V31.read_text().splitlines() if l.strip()]
    smoke_items = [json.loads(l) for l in SMOKE_V31.read_text().splitlines() if l.strip()]
    held_all = val_items + gold_items + smoke_items
    forbidden_pmc = {it["source_packet"]["document_header"]["pmcid"] for it in held_all}
    forbidden_rs = {it["variant_passport"]["rsid"] for it in held_all}
    forbidden_comp = {it["split_component_id"] for it in held_all}

    articles, passports, cands, prov_rows, _triage_rows = B._load_corpus()
    prov_pmcids = {r["pmcid"] for r in prov_rows if r["pmcid"] in articles}

    # Build full connected components across corpus so train cannot touch any forbidden component.
    uf = B.UnionFind()
    for c in cands:
        if c["pmcid"] in articles and c["rsid"] in passports:
            uf.union(f"P:{c['pmcid']}", f"R:{c['rsid']}")
    for pmcid in prov_pmcids:
        txt = " ".join(str(p.get("text", "")) for p in articles[pmcid].get("passages", []))
        tbl_txt = " ".join(str(x) for t in articles[pmcid].get("tables", []) for r in t.get("rows", []) for x in r)
        for rs in set(B.RS_RE.findall(txt + " " + tbl_txt)):
            if rs in passports:
                uf.union(f"P:{pmcid}", f"R:{rs}")
    for pmcid in articles:
        uf.find(f"P:{pmcid}")

    bad_roots = {uf.find(f"P:{p}") for p in forbidden_pmc if p in articles} | {
        uf.find(f"R:{r}") for r in forbidden_rs if r in passports
    }
    comp_of_pmcid: dict[str, str] = {}
    for p in articles:
        root = uf.find(f"P:{p}")
        if p in forbidden_pmc or root in bad_roots:
            continue
        cid = f"comp-v32-{root}"
        if cid in forbidden_comp:
            continue
        comp_of_pmcid[p] = cid

    # Also track any rsIDs mentioned in held-out source packets so NEI cannot reuse them.
    held_mentioned_rs = set(forbidden_rs)
    for it in held_all:
        sp = it["source_packet"]
        blob = " ".join(p["text"] for p in sp.get("passages", [])) + " " + " ".join(
            str(x) for t in sp.get("tables", []) for r in t.get("rows", []) for x in r
        )
        held_mentioned_rs.update(B.RS_RE.findall(blob))

    usable = [
        c for c in cands
        if c["pmcid"] in comp_of_pmcid and c["rsid"] in passports and c["rsid"] not in forbidden_rs
    ]

    sr_inc_pool: list[dict[str, Any]] = []
    sr_dec_pool: list[dict[str, Any]] = []
    sr_pal_pool: list[dict[str, Any]] = []
    pal_pool: list[dict[str, Any]] = []
    other_pool: list[dict[str, Any]] = []
    for c in usable:
        pp = passports[c["rsid"]]
        art = articles[c["pmcid"]]
        t = next((x for x in art.get("tables", []) if x["table_id"] == c["table_id"]), None)
        has_dir = False
        if t and c["row_idx"] < len(t["rows"]) and len(t["rows"][c["row_idx"]]) == len(t["headers"]) and c["ci_excludes_one"]:
            ea = parse_effect_allele_v032(c["pmcid"], t["headers"], t["rows"][c["row_idx"]], pp)
            has_dir = ea is not None
        if pp.get("palindromic"):
            if has_dir:
                sr_pal_pool.append(c)
            pal_pool.append(c)
            continue
        if has_dir:
            (sr_inc_pool if float(c["est"]) > 1.0 else sr_dec_pool).append(c)
        else:
            other_pool.append(c)

    rng.shuffle(sr_inc_pool)
    rng.shuffle(sr_dec_pool)
    rng.shuffle(sr_pal_pool)
    rng.shuffle(pal_pool)
    rng.shuffle(other_pool)

    # Deduplicate sr_pal_pool by (pmcid, rsid).
    # First reserve up to 102 strictly unanchored palindromes from non-directional pal_pool so
    # AMBIGUOUS_ORIENTATION always hits 102/102 cleanly; maximize unique anchored-pal S/R pairs from the rest.
    seen_pal_sr: set[tuple[str, str]] = set()
    uniq_sr_pal: list[dict[str, Any]] = []
    for c in sr_pal_pool:
        k = (c["pmcid"], c["rsid"])
        if k not in seen_pal_sr:
            seen_pal_sr.add(k)
            uniq_sr_pal.append(c)
    sr_pal_keys = {(c["pmcid"], c["rsid"]) for c in uniq_sr_pal}
    # Cap unique anchored-pal S/R pairs to leave plenty of unique non-directional palindromes for AMBIGUOUS_ORIENTATION.
    max_unique_sr_pal = max(PAL_SR_TARGET, min(len(uniq_sr_pal), 62))
    sup_pal_cands = uniq_sr_pal[:PAL_SR_TARGET]
    rem_pal_cands = uniq_sr_pal[PAL_SR_TARGET:max_unique_sr_pal]
    ref_pal_cands = list(rem_pal_cands)
    if len(ref_pal_cands) < PAL_SR_TARGET:
        reuse = list(sup_pal_cands)
        rng.shuffle(reuse)
        ref_pal_cands.extend(reuse[: PAL_SR_TARGET - len(ref_pal_cands)])
    ref_pal_cands = ref_pal_cands[:PAL_SR_TARGET]
    unique_sr_pal_used = len({(c["pmcid"], c["rsid"]) for c in sup_pal_cands + ref_pal_cands})
    del sr_pal_keys

    used_keys: set[tuple[str, str]] = {(c["pmcid"], c["rsid"]) for c in sup_pal_cands + ref_pal_cands}
    seq_id = 0

    def next_id() -> str:
        nonlocal seq_id
        iid = f"train-v32-{seq_id:04d}"
        seq_id += 1
        return iid

    def take_unique(pool: list[dict[str, Any]]) -> dict[str, Any] | None:
        while pool:
            c = pool.pop(0)
            k = (c["pmcid"], c["rsid"])
            if k not in used_keys:
                used_keys.add(k)
                return c
        return None

    # 1) Anchored palindromic SUPPORTS (51) + REFUTES (51), balanced across all 3 anchor notations & inc/dec
    # Use a per-(verdict, direction) template counter so all 4 wording templates stay identically distributed
    # across SUPPORTS, REFUTES, NEI, and HALT_DEFECT (eliminating any claim-text lexical leak!).
    tmpl_cursor: Counter[tuple[str, str]] = Counter()

    def _next_tidx(verdict: str, direction: str) -> int:
        val = tmpl_cursor[(verdict, direction)]
        tmpl_cursor[(verdict, direction)] += 1
        return val

    sup_list: list[dict[str, Any]] = []
    ref_list: list[dict[str, Any]] = []
    anchor_used_counts: Counter[str] = Counter()
    for i, c_p in enumerate(sup_pal_cands):
        anc_op = ANCHOR_OPS[i % len(ANCHOR_OPS)]
        direction = "increases" if i % 2 == 0 else "decreases"
        it = _build_item_v032(
            next_id(), comp_of_pmcid[c_p["pmcid"]], c_p, articles[c_p["pmcid"]], passports[c_p["rsid"]],
            "SUPPORTS", [], "natural", direction, rng, idx_num=seq_id,
            template_idx=_next_tidx("SUPPORTS", direction), anchor_op=anc_op,
        )
        if not it:
            raise RuntimeError(f"Failed anchored-pal SUPPORTS build for {c_p['pmcid']} {c_p['rsid']}")
        sup_list.append(it)
        anchor_used_counts[it["anchor_operator"]] += 1

    # On reused contrastive pairs, pick a DIFFERENT anchor notation and opposite claimed direction vs SUPPORTS.
    sup_by_key = {(x["source_packet"]["document_header"]["pmcid"], x["variant_passport"]["rsid"]): x for x in sup_list}
    for i, c_p in enumerate(ref_pal_cands):
        k = (c_p["pmcid"], c_p["rsid"])
        anc_op = ANCHOR_OPS[(i + 1) % len(ANCHOR_OPS)]
        if k in sup_by_key and sup_by_key[k].get("anchor_operator") == anc_op:
            anc_op = ANCHOR_OPS[(i + 2) % len(ANCHOR_OPS)]
        if k in sup_by_key:
            direction = "decreases" if sup_by_key[k]["candidate_claim"]["claimed_direction"] == "increase" else "increases"
        else:
            direction = "decreases" if i % 2 == 0 else "increases"
        it = _build_item_v032(
            next_id(), comp_of_pmcid[c_p["pmcid"]], c_p, articles[c_p["pmcid"]], passports[c_p["rsid"]],
            "REFUTES", [], "train.direction_flip_text.v1", direction, rng, idx_num=seq_id,
            template_idx=_next_tidx("REFUTES", direction), anchor_op=anc_op,
        )
        if not it:
            raise RuntimeError(f"Failed anchored-pal REFUTES build for {c_p['pmcid']} {c_p['rsid']}")
        ref_list.append(it)
        anchor_used_counts[it["anchor_operator"]] += 1

    # Balance remaining non-palindromic SUPPORTS (255) & REFUTES (255) to 153 inc / 153 dec total each.
    def _fill_nonpal_sr(target_list: list[dict[str, Any]], verdict: str, op: str) -> None:
        idx = len(target_list)
        while len(target_list) < SR_TARGET:
            want_gt1 = (idx % 2 == 0) if verdict == "SUPPORTS" else (idx % 2 == 1)
            primary, fallback = (sr_inc_pool, sr_dec_pool) if want_gt1 else (sr_dec_pool, sr_inc_pool)
            c = take_unique(primary) or take_unique(fallback)
            if c is None:
                raise RuntimeError(f"Exhausted non-pal S/R pool for {verdict} at {len(target_list)}")
            inc_cnt = sum(1 for x in target_list if x["candidate_claim"]["claimed_direction"] == "increase")
            dec_cnt = len(target_list) - inc_cnt
            direction = "increases" if inc_cnt <= dec_cnt else "decreases"
            it = _build_item_v032(
                next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
                verdict, [], op, direction, rng, idx_num=seq_id, template_idx=_next_tidx(verdict, direction),
            )
            if it:
                target_list.append(it)
                idx += 1

    _fill_nonpal_sr(sup_list, "SUPPORTS", "natural")
    _fill_nonpal_sr(ref_list, "REFUTES", "train.direction_flip_text.v1")

    halt_pool = other_pool + sr_inc_pool + sr_dec_pool
    rng.shuffle(halt_pool)
    halt_by_code: dict[str, list[dict[str, Any]]] = {c: [] for c in C.DEFECT_CODES}

    # 2) PROVENANCE_UNVERIFIED (102): natural CC BY correction primaries first (PMC10371981, PMC7671518)
    for pmcid in sorted(prov_pmcids):
        if len(halt_by_code["PROVENANCE_UNVERIFIED"]) >= PER_CODE:
            break
        if pmcid not in comp_of_pmcid:
            continue
        art = articles[pmcid]
        if not art.get("tables"):
            continue
        text_all = " ".join(str(p.get("text", "")) for p in art.get("passages", []))
        chosen_tbl = None
        chosen_ri = 0
        rsid = None
        for tbl in art.get("tables", []):
            rows, headers = tbl.get("rows", []), tbl.get("headers", [])
            if not rows or any(len(rr) != len(headers) for rr in rows):
                continue
            for ri, row in enumerate(rows):
                hits = [r for r in B.RS_RE.findall(" ".join(str(x) for x in row)) if r in passports and r not in forbidden_rs]
                if hits:
                    chosen_tbl, chosen_ri, rsid = tbl, ri, hits[0]
                    break
            if chosen_tbl is not None:
                break
        if chosen_tbl is None:
            rs_hits_p = [r for r in B.RS_RE.findall(text_all) if r in passports and r not in forbidden_rs]
            if rs_hits_p:
                for tbl in art.get("tables", []):
                    if tbl.get("rows") and all(len(rr) == len(tbl["headers"]) for rr in tbl["rows"]):
                        chosen_tbl, chosen_ri, rsid = tbl, 0, rs_hits_p[0]
                        break
        if chosen_tbl is None or rsid is None:
            continue
        crit_sent = crit_sid = None
        passages = B._select_passages(art, needle=rsid if rsid in text_all else None, rng=None)
        title = str(art.get("title", "")).strip()
        if title and _TRIG_PROV_V32.search(title) and C.MIN_PROSE_QUOTE_TOKENS <= C.count_tokens(title) <= C.MAX_PROSE_QUOTE_TOKENS:
            passages, crit_sid = MUT.inject_passage_randomized(passages, title, rng, section="Front matter")
            crit_sent = title
        if not crit_sent:
            for p_raw in art.get("passages", []):
                for s in NS._sentences(str(p_raw.get("text", ""))):
                    if _TRIG_PROV_V32.search(s) and C.MIN_PROSE_QUOTE_TOKENS <= C.count_tokens(s) <= C.MAX_PROSE_QUOTE_TOKENS:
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
            continue
        table, _ = B._trim_table_window(chosen_tbl, chosen_ri, window=B.WINDOW_ROWS)
        table["table_id"] = "T1"
        pp = passports[rsid]
        fwd = pp["forward_alleles"]
        allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        p_idx = len(halt_by_code["PROVENANCE_UNVERIFIED"])
        direction = "increases" if p_idx % 2 == 0 else "decreases"
        it = {
            "item_id": next_id(),
            "split_component_id": comp_of_pmcid[pmcid],
            "mutation_operator": "natural.retracted_or_corrigendum_primary",
            "variant_passport": pp,
            "candidate_claim": B._claim_dict(rsid, allele, other, direction, text=MUT.train_claim_text(rsid, allele, direction, rng, template_idx=_next_tidx("HALT_DEFECT", direction))),
            "source_packet": B._source_packet(art, passages, [table]),
            "audit_spec": B._neutral_spec(),
            "gold": B._gold("HALT_DEFECT", ["PROVENANCE_UNVERIFIED"], prose=[{"source_id": crit_sid, "spans": [crit_sent]}]),
        }
        if B._fit_prompt_budget(it):
            C.validate_dataset_item(it)
            halt_by_code["PROVENANCE_UNVERIFIED"].append(it)
            used_keys.add((pmcid, rsid))

    # 3) Verified unambiguous natural TABLE_DEFECT (PMC12401613 T1: literal 'Primer (F)' typo duplicated)
    if "PMC12401613" in comp_of_pmcid:
        art = articles["PMC12401613"]
        t1 = next((x for x in art.get("tables", []) if x["table_id"] == "T1"), None)
        txt = " ".join(str(p.get("text", "")) for p in art.get("passages", []))
        pp_rs = [r for r in B.RS_RE.findall(txt) if r in passports and r not in forbidden_rs]
        if t1 and pp_rs and t1["headers"].count("Primer (F)") >= 2 and all(len(rr) == len(t1["headers"]) for rr in t1["rows"]):
            rsid = sorted(pp_rs)[0]
            pp = passports[rsid]
            t_copy = copy.deepcopy(t1)
            t_copy["table_id"] = "T1"
            passages = B._select_passages(art, needle=rsid, rng=None) or B._select_passages(art, rng=None)
            fwd = pp["forward_alleles"]
            allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
            it = {
                "item_id": next_id(),
                "split_component_id": comp_of_pmcid["PMC12401613"],
                "mutation_operator": "natural.duplicate_header",
                "variant_passport": pp,
                "candidate_claim": B._claim_dict(rsid, allele, other, "increases", text=MUT.train_claim_text(rsid, allele, "increases", rng, template_idx=0)),
                "source_packet": B._source_packet(art, passages, [t_copy]),
                "audit_spec": B._neutral_spec(),
                "gold": B._gold("HALT_DEFECT", ["TABLE_DEFECT"], cells=[{"source_id": "T1", "row_label": C.HEADER_ROW_SENTINEL, "col_header": "Primer (F)"}]),
            }
            if B._fit_prompt_budget(it):
                C.validate_dataset_item(it)
                halt_by_code["TABLE_DEFECT"].append(it)
                used_keys.add(("PMC12401613", rsid))

    # 4) Round-robin fill remaining 5 non-pal HALT codes (rotating PROVENANCE & TABLE_DEFECT operators!)
    table_mut_map = {
        "train.header_typo.v1": "header_typo",
        "train.repeated_col_label.v1": "repeated_col_label",
        "train.shifted_col_alignment.v1": "shifted_col_alignment",
        "train.missing_decisive_col.v1": "missing_decisive_col",
    }
    prov_syn_idx = 0
    tbl_syn_idx = 0
    five_codes = ("TABLE_DEFECT", "DATA_INCONSISTENCY", "VARIANT_IDENTITY_MISMATCH", "DESIGN_CONFOUNDING", "PROVENANCE_UNVERIFIED")
    while halt_pool and any(len(halt_by_code[c]) < PER_CODE for c in five_codes):
        for code in five_codes:
            if len(halt_by_code[code]) >= PER_CODE:
                continue
            c = take_unique(halt_pool)
            if c is None:
                continue
            c_idx = len(halt_by_code[code])
            direction = "increases" if c_idx % 2 == 0 else "decreases"
            if code == "PROVENANCE_UNVERIFIED":
                op_id = PROV_OPS[prov_syn_idx % len(PROV_OPS)]
                mut_kind = "prov_variant"
            elif code == "TABLE_DEFECT":
                op_id = TABLE_OPS[tbl_syn_idx % len(TABLE_OPS)]
                mut_kind = table_mut_map[op_id]
            elif code == "DATA_INCONSISTENCY":
                op_id, mut_kind = "train.cell_drift.v1", "cell_drift"
            elif code == "VARIANT_IDENTITY_MISMATCH":
                op_id, mut_kind = "train.aliased_rsid.v1", "aliased_rsid"
            else:
                op_id, mut_kind = "train.mixed_assay_sentence.v1", "mixed_assay_sentence"
            it = _build_item_v032(
                next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
                "HALT_DEFECT", [code], op_id, direction, rng,
                idx_num=seq_id, mutate=mut_kind, template_idx=_next_tidx("HALT_DEFECT", direction),
            )
            if it:
                halt_by_code[code].append(it)
                if code == "PROVENANCE_UNVERIFIED":
                    prov_syn_idx += 1
                elif code == "TABLE_DEFECT":
                    tbl_syn_idx += 1

    # 5) AMBIGUOUS_ORIENTATION (102): strictly unanchored natural palindromic SNPs unused by S/R
    while len(halt_by_code["AMBIGUOUS_ORIENTATION"]) < PER_CODE and pal_pool:
        c = take_unique(pal_pool)
        if c is None:
            break
        a_idx = len(halt_by_code["AMBIGUOUS_ORIENTATION"])
        direction = "increases" if a_idx % 2 == 0 else "decreases"
        it = _build_item_v032(
            next_id(), comp_of_pmcid[c["pmcid"]], c, articles[c["pmcid"]], passports[c["rsid"]],
            "HALT_DEFECT", ["AMBIGUOUS_ORIENTATION"], "natural.unanchored_palindrome",
            direction, rng, idx_num=seq_id, template_idx=_next_tidx("HALT_DEFECT", direction),
        )
        if it:
            halt_by_code["AMBIGUOUS_ORIENTATION"].append(it)

    # 6) NOT_ENOUGH_INFO (306): 51 palindromic + 255 non-palindromic clean scope mismatches
    cand_rsids_train = {c["rsid"] for c in usable}
    for pmcid in comp_of_pmcid:
        if pmcid in prov_pmcids:
            txt = " ".join(str(x.get("text", "")) for x in articles[pmcid].get("passages", []))
            tbl = " ".join(str(v) for t in articles[pmcid].get("tables", []) for r in t.get("rows", []) for v in r)
            cand_rsids_train.update(B.RS_RE.findall(txt + " " + tbl))
    # Also exclude any rsID already used in train NEI? No, pull strictly from unused passports not in held-out!
    nei_nonpal = [
        passports[r] for r in sorted(passports)
        if not passports[r].get("palindromic") and r not in held_mentioned_rs and r not in cand_rsids_train
    ]
    nei_pal = [
        passports[r] for r in sorted(passports)
        if passports[r].get("palindromic") and r not in held_mentioned_rs and r not in cand_rsids_train
    ]
    rng.shuffle(nei_nonpal)
    rng.shuffle(nei_pal)
    nei_ordered: list[dict[str, Any]] = []
    ni = pi = 0
    while ni < len(nei_nonpal) or pi < len(nei_pal):
        if pi < len(nei_pal) and (len(nei_ordered) % 6 == 5 or ni >= len(nei_nonpal)):
            nei_ordered.append(nei_pal[pi]); pi += 1
        elif ni < len(nei_nonpal):
            nei_ordered.append(nei_nonpal[ni]); ni += 1

    clean_arts = [articles[p] for p in sorted(comp_of_pmcid) if articles[p].get("tables") and articles[p].get("passages")]
    rng.shuffle(clean_arts)
    nei_list: list[dict[str, Any]] = []
    art_i = 0
    for pp in nei_ordered:
        if len(nei_list) >= SR_TARGET:
            break
        rsid = pp["rsid"]
        found = None
        for _ in range(min(30, len(clean_arts))):
            art = clean_arts[art_i % len(clean_arts)]
            art_i += 1
            tbl = art["tables"][0]
            if SB._header_dups([str(h) for h in tbl.get("headers", [])]):
                continue
            t_trim, _ = B._trim_table_window(tbl, 0, window=B.WINDOW_ROWS)
            if any(len(r) != len(t_trim["headers"]) for r in t_trim["rows"]):
                continue
            passages = B._select_passages(art, rng=rng)
            blob = " ".join(p["text"] for p in passages) + " " + " ".join(str(x) for r in t_trim["rows"] for x in r)
            if rsid in blob or any(al in blob for al in pp.get("aliases", [])):
                continue
            found = (art, passages, t_trim)
            break
        if found is None:
            continue
        art, passages, t_trim = found
        t_trim["table_id"] = "T1"
        fwd = pp["forward_alleles"]
        allele, other = (fwd[0], fwd[1]) if rng.random() < 0.5 else (fwd[1], fwd[0])
        n_idx = len(nei_list)
        direction = "increases" if n_idx % 2 == 0 else "decreases"
        it = {
            "item_id": next_id(),
            "split_component_id": comp_of_pmcid[art["pmcid"]],
            "mutation_operator": "natural.scope_mismatch",
            "variant_passport": pp,
            "candidate_claim": B._claim_dict(rsid, allele, other, direction, text=MUT.train_claim_text(rsid, allele, direction, rng, template_idx=_next_tidx("NOT_ENOUGH_INFO", direction))),
            "source_packet": B._source_packet(art, passages, [t_trim]),
            "audit_spec": B._neutral_spec(),
            "gold": B._gold("NOT_ENOUGH_INFO", []),
        }
        if B._fit_prompt_budget(it):
            C.validate_dataset_item(it)
            nei_list.append(it)

    # Strict exact-size assertions
    assert len(sup_list) == SR_TARGET, len(sup_list)
    assert len(ref_list) == SR_TARGET, len(ref_list)
    assert len(nei_list) == SR_TARGET, len(nei_list)
    for code in C.DEFECT_CODES:
        assert len(halt_by_code[code]) == PER_CODE, f"{code}: {len(halt_by_code[code])}"

    train_items = sup_list + ref_list + nei_list + [x for code in C.DEFECT_CODES for x in halt_by_code[code]]
    rng.shuffle(train_items)
    for i, it in enumerate(train_items):
        it["item_id"] = f"train-v32-{i:04d}"

    # Verify strict 4-way disjointness against frozen val/gold/smoke
    overlaps = SP.check_split_disjointness(train_items, val_items, gold_items)
    overlaps_smoke = SP.check_split_disjointness(train_items, val_items + gold_items, smoke_items)
    assert all(not v for v in overlaps.values()), f"SPLIT LEAKAGE: {overlaps}"
    assert all(not v for v in overlaps_smoke.values()), f"SMOKE LEAKAGE: {overlaps_smoke}"

    # Verify zero train/heldout operator overlap
    train_ops = {it["mutation_operator"] for it in train_items} & set(REG.OPERATORS)
    held_ops = {it["mutation_operator"] for it in held_all} & set(REG.OPERATORS)
    assert train_ops.isdisjoint(held_ops), (train_ops, held_ops)
    assert train_ops <= set(REG.TRAIN_OPERATORS), train_ops

    # Validate every item
    for it in train_items:
        C.validate_dataset_item(it)

    # Write train_v0.3.2.jsonl
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    with TRAIN_OUT.open("w") as fh:
        for it in train_items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    # Export TRL GRPO JSONL (gitignored) + stratified SFT warm-start JSONL (900 rows)
    trl_n = B.export_trl_only(TRAIN_OUT, TRL_OUT)
    trl_sha = hashlib.sha256(TRL_OUT.read_bytes()).hexdigest()
    sft_n, sft_dropped, sft_stats = _export_sft_v032(train_items, rng)

    slot_dist = Counter(
        it["gold"]["critical_prose_spans"][0]["source_id"]
        for it in train_items
        if it["gold"]["critical_prose_spans"] and it["mutation_operator"].startswith("train.")
    )
    prov_breakdown = Counter(
        it["mutation_operator"] for it in train_items if it["gold"]["defect_codes"] == ["PROVENANCE_UNVERIFIED"]
    )
    tbl_breakdown = Counter(
        it["mutation_operator"] for it in train_items if it["gold"]["defect_codes"] == ["TABLE_DEFECT"]
    )
    pal_rates = {
        v: f"{sum(1 for x in train_items if x['gold']['verdict'] == v and x['variant_passport']['palindromic'])}/{sum(1 for x in train_items if x['gold']['verdict'] == v)}"
        for v in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "HALT_DEFECT")
    }
    sr_dirs = Counter(
        it["candidate_claim"]["claimed_direction"]
        for it in train_items if it["gold"]["verdict"] in ("SUPPORTS", "REFUTES")
    )
    summary = {
        "schema_version": C.SCHEMA_VERSION,
        "dataset": "train_v0.3.2",
        "frozen_heldout": ["data/val/val_v0.3.1.jsonl", "data/gold/gold_v0.3.1.jsonl", "data/smoke/smoke_v0.3.1.jsonl"],
        "split_disjointness_vs_val_gold": overlaps,
        "split_disjointness_vs_smoke": overlaps_smoke,
        "template_fourgram_overlaps": overlaps_tmpl,
        "n": len(train_items),
        "class_counts": dict(Counter(it["gold"]["verdict"] for it in train_items)),
        "defect_code_counts": dict(Counter(c for it in train_items for c in it["gold"]["defect_codes"])),
        "operators": dict(sorted(Counter(it["mutation_operator"] for it in train_items).items())),
        "provenance_breakdown": dict(sorted(prov_breakdown.items())),
        "table_defect_breakdown": dict(sorted(tbl_breakdown.items())),
        "anchored_pal_sr_operators": dict(sorted(anchor_used_counts.items())),
        "anchored_pal_unique_pairs": unique_sr_pal_used,
        "anchored_pal_contrastive_reused": max(0, 2 * PAL_SR_TARGET - unique_sr_pal_used),
        "palindromic_by_class": pal_rates,
        "sr_claim_directions": dict(sr_dirs),
        "train_prose_slot_dist": dict(sorted(slot_dist.items())),
        "max_prompt_chars": max(len(json.dumps(C.serialize_prompt_item(it), ensure_ascii=False)) for it in train_items),
        "exports": {
            "trl_rows": trl_n,
            "trl_sha256": trl_sha,
            "trl_gitignored": True,
            "trl_rebuild_cmd": "PYTHONPATH=src python3 -m genohalt.cp4_v032_builder --export-trl-only",
            "sft_rows": sft_n,
            "sft_dropped_len": sft_dropped,
            **sft_stats,
        },
        "verified_a1_footnote_pmcids": sorted(_VERIFIED_A1_PMCIDS),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
