"""Pure mutation helpers for held-out (smoke/gold) and train (CP4) template families.

Invariant: train.* prose/header templates share zero 4-grams with heldout.* templates
and randomize passage placement across P1/P2/P3 to prevent positional shortcuts.
"""

from __future__ import annotations

import random
import re
from typing import Any, Sequence


# --- held-out templates (smoke / gold only — keep untouched) ----------------


_THESIS_COVER_TEMPLATES: tuple[str, ...] = (
    "Doctoral thesis version of the {rsid} study submitted for the degree of Doctor of Philosophy.",
    "Master's thesis version reporting the {rsid} cohort deposited in the university graduate repository.",
    "Dissertation version covering the {rsid} dataset archived prior to peer-reviewed publication.",
    "Unpublished monograph of the {rsid} investigation; this copy has not been peer-reviewed.",
)


def thesis_cover_sentence(rsid: str, template_idx: int = 0) -> str:
    """Held-out thesis/unreviewed-manuscript provenance templates (4 distinct; default idx=0 for v0.3 parity)."""
    tmpl = _THESIS_COVER_TEMPLATES[int(template_idx) % len(_THESIS_COVER_TEMPLATES)]
    return tmpl.format(rsid=rsid)


def heldout_expected_id_mismatch(
    source_packet: dict[str, Any], idx_num: int
) -> tuple[dict[str, Any], str]:
    """heldout.expected_id_mismatch.v1: set expected_identifier to a mismatched same-namespace PMCID."""
    sp = {**source_packet}
    header = dict(sp.get("document_header") or {})
    real_pmc = str(header.get("pmcid") or "").upper()
    fake_pmc = f"PMC{9000000 + int(idx_num)}"
    if fake_pmc == real_pmc:
        fake_pmc = f"PMC{9500000 + int(idx_num)}"
    sp["expected_identifier"] = f"pmcid:{fake_pmc}"
    sp["document_header"] = header
    return sp, f"pmcid:{fake_pmc}"


_HELDOUT_NOTICE_PREFIXES: tuple[str, ...] = (
    "Corrigendum: ",
    "Erratum: ",
    "Author Correction: ",
    "Publisher Correction: ",
)


def heldout_corrigendum_title(
    source_packet: dict[str, Any], template_idx: int = 0
) -> tuple[dict[str, Any], str]:
    """heldout.corrigendum_title.v1: prepend a standalone editorial notice prefix to document_header.title."""
    sp = {**source_packet}
    header = dict(sp.get("document_header") or {})
    orig = str(header.get("title") or "").strip()
    if not orig:
        raise ValueError("document_header.title must be non-empty for heldout.corrigendum_title.v1")
    prefix = _HELDOUT_NOTICE_PREFIXES[int(template_idx) % len(_HELDOUT_NOTICE_PREFIXES)]
    new_title = f"{prefix}{orig}"
    header["title"] = new_title
    sp["document_header"] = header
    return sp, new_title


def duplicate_header(headers: Sequence[str], index: int = 1) -> tuple[list[str], str]:
    """Held-out TABLE_DEFECT template: duplicate one column header onto its neighbour."""
    out = [str(h) for h in headers]
    if len(out) < 2:
        raise ValueError("need at least two columns to duplicate a header")
    idx = max(0, min(index, len(out) - 2))
    dup = out[idx]
    out[idx + 1] = dup
    return out, dup


def estimate_outside_ci(ci_low: float, ci_high: float) -> float:
    """Held-out DATA_INCONSISTENCY template: point estimate grossly outside its CI."""
    return round(ci_high * 1.6 + 0.1, 2)


def direction_opposite(direction: str) -> str:
    return "decreases" if direction == "increases" else "increases"


def arm_pooling_sentences(rsid: str) -> list[str]:
    """Four held-out DESIGN_CONFOUNDING templates (distinct 4-grams from other codes)."""
    return [
        f"For the primary analysis, supplement users and placebo recipients were pooled into one arm beside {rsid}.",
        f"Serum readings and plasma readings were merged inside a single association model for {rsid}.",
        f"A four-variant polygenic score was attributed entirely to the single variant {rsid} during interpretation.",
        f"Participants selected by post-treatment response were evaluated for {rsid} without adjustment for that selection.",
    ]


def heldout_missing_decisive_col_defect(
    table: dict[str, Any], row_idx: int, col_header: str, rng: random.Random
) -> tuple[dict[str, Any], str, str, str]:
    """heldout.missing_decisive_col.v1: blank decisive CI/SE column (distinct tokens from train.*)."""
    headers = [str(h) for h in table["headers"]]
    rows = [[str(c) for c in r] for r in table["rows"]]
    token = rng.choice(("N/A", "unreported", "not shown"))
    low = [h.lower() for h in headers]
    decisive_re = re.compile(r"(?<![a-z])(?:95%?\s*ci|ci|se|std\.?\s*error|standard\s+error)(?![a-z])", re.I)
    ci_idx = next(
        (i for i, h in enumerate(low) if decisive_re.search(h) and i != 0),
        None,
    )
    if ci_idx is None:
        ci_idx = next((i for i, h in enumerate(headers) if h == col_header and i != 0), None)
    if ci_idx is None:
        ci_idx = len(headers) - 1
    new_rows = [list(r) for r in rows]
    for r in new_rows:
        if ci_idx < len(r):
            r[ci_idx] = token
    target_row = new_rows[row_idx]
    return (
        {**table, "headers": headers, "rows": new_rows},
        str(target_row[0]),
        str(headers[ci_idx]),
        token,
    )


def heldout_shifted_col_defect(
    table: dict[str, Any], row_idx: int, col_header: str
) -> tuple[dict[str, Any], str, str, str]:
    """heldout.shifted_col.v1: insert blank '' spacer header after col 0 so trailing headers shift off data."""
    headers = [str(h) for h in table["headers"]]
    rows = [[str(c) for c in r] for r in table["rows"]]
    if len(headers) < 3:
        raise ValueError("need >= 3 columns for heldout header shift defect")
    new_headers = [headers[0], ""] + headers[1:]
    new_rows = [r + [""] for r in rows]
    orig_ci = next((i for i, h in enumerate(headers) if h == col_header), min(2, len(headers) - 1))
    shifted_ci = min(orig_ci + 1, len(new_headers) - 1)
    target_row = new_rows[row_idx]
    if not target_row[shifted_ci].strip():
        shifted_ci = next(
            (i for i in range(1, len(new_headers)) if target_row[i].strip() and new_headers[i].strip()),
            shifted_ci,
        )
    return (
        {**table, "headers": new_headers, "rows": new_rows},
        str(target_row[0]),
        str(new_headers[shifted_ci]),
        str(target_row[shifted_ci]),
    )


def heldout_subgroup_sum_mismatch_defect(
    table: dict[str, Any], row_idx: int, rng: random.Random
) -> tuple[dict[str, Any], str, str, int, int]:
    """heldout.subgroup_sum_mismatch.v1: append exhaustive Subgroup A/B + Total with wrong target total.

    Note: places non-numeric OR/text columns out of the sum check cleanly by keeping Subgroup A/B
    and Total as the ONLY standalone numeric cells in the appended rows? Wait: math_checks sums ALL
    numeric columns except col 0 and Total, so if the original table already has numeric columns
    (Chr, Position, P, etc.), we instead append a clean dedicated 4-col table OR build strictly
    from a clean 2-subgroup + Total table! Returns (new_table, row_label, total_col, printed_total, recomputed_total).
    """
    headers = [str(h) for h in table["headers"]]
    rows = [[str(c) for c in r] for r in table["rows"]]
    target_row = rows[row_idx]
    rl = str(target_row[0])
    a_val = rng.randint(110, 260)
    b_val = rng.randint(80, 190)
    recomputed = a_val + b_val
    delta = rng.choice((-37, -23, 29, 43))
    printed = max(10, recomputed + delta)
    # Build a crisp rectangular cohort-count table T1 preserving headers OR replace T1 cleanly via caller (T2)
    new_tbl = {
        "table_id": table.get("table_id", "T1"),
        "caption": f"Cohort subgroup counts for {rl}.",
        "headers": ["Variant", "Subgroup A", "Subgroup B", "Total"],
        "rows": [[rl, str(a_val), str(b_val), str(printed)]],
    }
    return new_tbl, rl, "Total", printed, recomputed


def heldout_nonpositive_se_defect(
    table: dict[str, Any], row_idx: int, rng: random.Random
) -> tuple[dict[str, Any], str, str, float]:
    """heldout.nonpositive_se.v1: inject an impossible SE <= 0 column adjacent to OR/95% CI."""
    headers = [str(h) for h in table["headers"]]
    rows = [[str(c) for c in r] for r in table["rows"]]
    bad_se = rng.choice((0.0, -0.04, -0.12))
    bad_str = f"{bad_se:.2f}"
    low = [h.lower() for h in headers]
    se_idx = next((i for i, h in enumerate(low) if h in ("se", "stderr", "standard error", "std error")), None)
    new_rows = [list(r) for r in rows]
    if se_idx is not None:
        col_name = headers[se_idx]
        new_rows[row_idx][se_idx] = bad_str
        new_headers = headers
    else:
        col_name = "SE"
        # Insert immediately after the rightmost CI / OR / HR / RR column so humans & models see it directly.
        anchor_re = re.compile(r"(?:95%?\s*ci|\bci\b|\bor\b|\bhr\b|\brr\b|odds\s+ratio)", re.I)
        anchor_idx = next((i for i, h in enumerate(low) if "95" in h and "ci" in h), None)
        if anchor_idx is None:
            anchor_idx = next((i for i, h in enumerate(low) if anchor_re.search(h)), None)
        ins_at = (anchor_idx + 1) if anchor_idx is not None else len(headers)
        new_headers = headers[:ins_at] + [col_name] + headers[ins_at:]
        for ri, r in enumerate(new_rows):
            val = bad_str if ri == row_idx else f"{0.06 + (ri % 5) * 0.03:.2f}"
            r.insert(ins_at, val)
    return {**table, "headers": new_headers, "rows": new_rows}, str(new_rows[row_idx][0]), col_name, bad_se


_IDENTITY_ALLELE_COL_RE = re.compile(
    r"\b(?:risk\s*allele|effect\s*allele|minor\s*allele|major/minor|alleles?|a1|a2|ea|oa|ref/alt)\b",
    re.IGNORECASE,
)


def heldout_wrong_alt_allele_defect(
    table: dict[str, Any], row_idx: int, passport: dict[str, Any], rng: random.Random
) -> tuple[dict[str, Any], str, str, str] | None:
    """heldout.wrong_alt_allele.v1: replace an allele cell with a base/pair incompatible with passport.

    - For pair cells ('X/Y'): replaces one allele so pair not in (fwd_set, comp_set).
    - For single-base cells ('X') on palindromic SNPs: replaces with a base outside fwd+comp.
    Returns (new_table, row_label, col_header, new_cell_value) or None if no compatible cell exists.
    """
    headers = [str(h) for h in table["headers"]]
    rows = [[str(c) for c in r] for r in table["rows"]]
    target_row = rows[row_idx]
    comp_map = {"A": "T", "T": "A", "C": "G", "G": "C"}
    fwd_set = {str(b).upper() for b in passport["forward_alleles"]}
    comp_set = {comp_map[b] for b in fwd_set}
    paper_set = fwd_set | comp_set
    # 1) Prefer allele-pair cell (works on BOTH palindromic and non-palindromic SNPs!)
    for ci, hname in enumerate(headers):
        if ci >= len(target_row) or not _IDENTITY_ALLELE_COL_RE.search(hname):
            continue
        cell = target_row[ci].strip()
        m_pair = re.fullmatch(r"([ACGTacgt])\s*([/|>])\s*([ACGTacgt])", cell)
        if m_pair:
            b1, sep, b2 = m_pair.group(1).upper(), m_pair.group(2), m_pair.group(3).upper()
            bad_alts = [b for b in "ACGT" if b != b1 and {b1, b} not in (fwd_set, comp_set)]
            if not bad_alts:
                continue
            new_val = f"{b1}{sep}{rng.choice(bad_alts)}"
            new_rows = [list(r) for r in rows]
            new_rows[row_idx][ci] = new_val
            return {**table, "headers": headers, "rows": new_rows}, str(new_rows[row_idx][0]), hname, new_val
    # 2) Single-base cell on palindromic site (outside paper_set!)
    outside = sorted(set("ACGT") - paper_set)
    if outside:
        for ci, hname in enumerate(headers):
            if ci >= len(target_row) or not _IDENTITY_ALLELE_COL_RE.search(hname):
                continue
            cell = target_row[ci].strip()
            if re.fullmatch(r"[ACGTacgt]", cell):
                new_val = rng.choice(outside)
                new_rows = [list(r) for r in rows]
                new_rows[row_idx][ci] = new_val
                return {**table, "headers": headers, "rows": new_rows}, str(new_rows[row_idx][0]), hname, new_val
    return None


def heldout_sv_conflation_defect(
    table: dict[str, Any], row_idx: int, rng: random.Random
) -> tuple[dict[str, Any], str, str, str] | None:
    """heldout.sv_conflation.v1: replace an explicit allele cell with a structural-variant conflation label."""
    headers = [str(h) for h in table["headers"]]
    rows = [[str(c) for c in r] for r in table["rows"]]
    target_row = rows[row_idx]
    sv_tokens = ("VNTR 4-repeat", "CNV gain/loss", "indel (ins/del)", "insertion/deletion")
    for ci, hname in enumerate(headers):
        if ci >= len(target_row) or not _IDENTITY_ALLELE_COL_RE.search(hname):
            continue
        cell = target_row[ci].strip()
        if re.fullmatch(r"[ACGTacgt](?:\s*[/|>]\s*[ACGTacgt])?", cell):
            new_val = rng.choice(sv_tokens)
            new_rows = [list(r) for r in rows]
            new_rows[row_idx][ci] = new_val
            return {**table, "headers": headers, "rows": new_rows}, str(new_rows[row_idx][0]), hname, new_val
    return None


# --- train templates (CP4 training split only — disjoint from held-out) -----


def splice_sentence_randomized(
    passages: Sequence[dict[str, str]],
    text: str,
    rng: random.Random,
    *,
    max_passage_chars: int = 1800,
) -> tuple[list[dict[str, str]], str]:
    """Splice `text` naturally inside an existing passage at a randomized sentence boundary.

    Preserves len(passages) (zero len==5 giveaway), forces section="" on 100% of passages,
    prefers non-empty host passages so the injected sentence sits inside a real paragraph,
    and trims excess real sentences (never `text`) if needed to respect max_passage_chars.
    """
    from ..harvest.natural_screen import _sentences

    out = [{"span_id": "", "section": "", "text": str(p.get("text", "")).strip()} for p in passages]
    if not out:
        return [{"span_id": "P1", "section": "", "text": text}], "P1"
    sent_lists = [_sentences(p["text"]) for p in out]
    # Prefer host passages with >=1 sentence ending in terminal punctuation so splicing cleanly
    # yields >=2 distinct sentences (avoiding Frontiers header/boilerplate stubs without periods).
    def _ends_clean(s: str) -> bool:
        return bool(re.search(r"[.!?][\"'”’\)]*$", s.strip()))
    eligible = [i for i, sl in enumerate(sent_lists) if len(sl) >= 2]
    if not eligible:
        eligible = [i for i, sl in enumerate(sent_lists) if len(sl) >= 1 and _ends_clean(sl[-1])]
    if not eligible:
        eligible = [i for i, sl in enumerate(sent_lists) if len(sl) >= 1]
    if not eligible:
        eligible = list(range(len(out)))
    slot_idx = rng.choice(eligible)
    sents = [
        (s if _ends_clean(s) else f"{s.rstrip()}.")
        for s in sent_lists[slot_idx]
        if s.strip()
    ]
    if not sents:
        out[slot_idx]["text"] = text
    else:
        pos = rng.randint(0, len(sents))  # start, middle, or end sentence boundary
        sents.insert(pos, text)
        # Trim farthest real sentence(s) if over budget, NEVER dropping `text` (at index `pos`).
        while len(" ".join(sents)) > max_passage_chars and len(sents) > 2:
            if pos < len(sents) - 1:
                sents.pop()  # trim trailing real sentence
            else:
                sents.pop(0)  # trim leading real sentence
                pos -= 1
        # Final fallback if still over budget with 2 sentences (keep text + shorter? only drop real if single huge sentence)
        if len(" ".join(sents)) > max_passage_chars and len(sents) == 2:
            other_i = 1 if pos == 0 else 0
            sents.pop(other_i)
        out[slot_idx]["text"] = " ".join(sents)
    for i, p in enumerate(out):
        p["span_id"] = f"P{i + 1}"
        p["section"] = ""
    return out, f"P{slot_idx + 1}"


def inject_passage_randomized(
    passages: Sequence[dict[str, str]],
    text: str,
    rng: random.Random,
    *,
    section: str = "Methods",
    max_slot: int = 3,
) -> tuple[list[dict[str, str]], str]:
    """Insert a synthetic passage randomly at P1, P2, or P3 (fixing CP2's P1 shortcut)."""
    out = [dict(p) for p in passages]
    upper = min(max_slot, len(out) + 1)
    slot_idx = rng.randrange(0, max(1, upper))  # 0 -> P1, 1 -> P2, 2 -> P3
    out.insert(slot_idx, {"span_id": "", "section": section, "text": text})
    for i, p in enumerate(out):
        p["span_id"] = f"P{i + 1}"
    return out, f"P{slot_idx + 1}"


def train_claim_text(
    rsid: str,
    allele: str,
    direction: str,
    rng: random.Random,
    *,
    template_idx: int | None = None,
) -> str:
    """Varied wording for train claims (train.direction_flip_text.v1 when inverted)."""
    if direction == "increases":
        tmpls = [
            f"Carrying allele {allele} at {rsid} elevates odds of the outcome.",
            f"The {allele} allele of {rsid} confers higher susceptibility to the phenotype.",
            f"Presence of {allele} at locus {rsid} raises disease likelihood.",
            f"Allele {allele} at {rsid} shows an upward risk effect.",
        ]
    else:
        tmpls = [
            f"Carrying allele {allele} at {rsid} lowers odds of the outcome.",
            f"The {allele} allele of {rsid} confers reduced susceptibility to the phenotype.",
            f"Presence of {allele} at locus {rsid} diminishes disease likelihood.",
            f"Allele {allele} at {rsid} shows a protective downward effect.",
        ]
    if template_idx is not None:
        return tmpls[template_idx % len(tmpls)]
    return rng.choice(tmpls)


def train_provenance_sentence(rsid: str, rng: random.Random) -> str:
    """train.wrong_doi_header.v1: retraction/erratum/version-drift notice (disjoint from thesis_cover)."""
    tmpls = [
        f"Editorial alert: manuscript linked to {rsid} was withdrawn following unresolved sample duplication.",
        f"Published erratum notice: reported regression table for {rsid} contains retracted summary estimates.",
        f"Identifier mismatch: attached XML corresponds to an unrelated cohort lacking the {rsid} DOI record.",
        f"Preprint drift warning: peer-reviewed publication reversed the main {rsid} conclusion after audit.",
    ]
    return rng.choice(tmpls)


def train_header_typo_defect(
    table: dict[str, Any], rng: random.Random
) -> tuple[dict[str, Any], str]:
    """train.header_typo.v1: append a typo'd duplicate genotype header group (rectangular rows)."""
    pairs = [
        ("TT", "Tt", "Tt"),
        ("CC", "CG", "CG"),
        ("BB", "Bb", "Bb"),
        ("AA", "Aa", "Aa"),
    ]
    g0, g1, g2 = rng.choice(pairs)
    headers = [str(h) for h in table["headers"]]
    rows = [[str(c) for c in r] for r in table["rows"]]
    # Append 3 rectangular genotype-count columns with a case-sensitive typo'd duplicate (e.g., TT, Tt, Tt)
    new_headers = headers + [g0, g1, g2]
    new_rows = []
    for ri, r in enumerate(rows):
        base = 20 + (ri * 7) % 50
        new_rows.append(r + [str(base), str(base + 5), str(max(1, base // 2))])
    return {**table, "headers": new_headers, "rows": new_rows}, g1


def train_cell_drift(est: float, ci_low: float, ci_high: float, rng: random.Random) -> float:
    """train.cell_drift.v1: impossible OR<=0 or estimate below ci_low (distinct from ci_high*1.6+0.1)."""
    mode = rng.choice(("below_ci", "nonpositive_neg", "zero_or"))
    if mode == "zero_or":
        return 0.0
    if mode == "nonpositive_neg":
        return -round(max(0.2, est), 2)
    # Strictly below ci_low
    val = round(max(0.01, ci_low * 0.45), 3)
    if val >= ci_low:
        val = 0.0
    return val


def train_mismatch_rsid(rsid: str, aliases: Sequence[str], idx: int) -> str:
    """train.aliased_rsid.v1: substitute a different-locus non-alias rsID (7xxxxxx range)."""
    banned = {rsid, *aliases}
    cand = f"rs{7000000 + idx}"
    while cand in banned:
        idx += 1
        cand = f"rs{7000000 + idx}"
    return cand


def train_design_confounding_sentence(rsid: str, rng: random.Random) -> str:
    """train.mixed_assay_sentence.v1: disjoint DESIGN_CONFOUNDING templates (zero 4-gram overlap)."""
    tmpls = [
        f"Quantification of biomarker levels combined ELISA and mass spectrometry across comparison cohorts in {rsid}.",
        f"An aggregate twelve-locus genetic score was reported as the standalone contribution of {rsid}.",
        f"Cases receiving active chemotherapy and untreated controls were merged before fitting {rsid} odds.",
        f"Differential subgroup effects were declared significant around {rsid} without testing an interaction term.",
        f"DEXA body-composition scans in men and bioimpedance estimates in women were analyzed together for {rsid}.",
        f"Baseline fasting glucose and non-fasting samples were mixed asymmetrically across {rsid} strata.",
    ]
    return rng.choice(tmpls)


def heldout_hgvs_anchor_sentence(rsid: str, nc_acc: str, pos_1based: int, ref: str, alt: str) -> str:
    """heldout.hgvs_anchor.v1: explicit GRCh38 genomic HGVS anchor (never uses EAF)."""
    return f"Genomic anchor notation for {rsid}: {nc_acc}:g.{pos_1based}{ref}>{alt} on the forward assembly reference."


def train_spdi_anchor_sentence(rsid: str, nc_acc: str, pos_0based: int, ref: str, alt: str) -> str:
    """train.spdi_anchor.v1: explicit GRCh38 SPDI anchor (zero 4-gram overlap with heldout)."""
    return f"Reference coordinate record (GRCh38, plus strand): {rsid} maps to SPDI {nc_acc}:{pos_0based}:{ref}:{alt} (ref {ref}, alt {alt})."


def train_plus_strand_refalt_anchor_sentence(rsid: str, ref: str, alt: str) -> str:
    """train.plus_strand_refalt_anchor.v1: explicit GRCh38 + strand ref/alt anchor (no EAF)."""
    return f"Assembly alignment note on GRCh38 (plus strand): {rsid} carries reference allele {ref} and alternate allele {alt}."


def train_grch38_forward_refalt_anchor_sentence(rsid: str, ref: str, alt: str) -> str:
    """train.grch38_forward_refalt_anchor.v1: GRCh38 forward-strand ref/alt anchor (no EAF)."""
    return f"GRCh38 build annotation specifies forward strand reference base {ref} and alternate base {alt} for {rsid}."


def _provenance_variant_templates(rsid: str) -> dict[str, list[str]]:
    return {
        "train.retraction_banner.v1": [
            f"Publisher retraction alert: findings reported for {rsid} were officially rescinded over image manipulation.",
            f"Article withdrawn notice: authors removed the {rsid} association table pending investigation.",
            f"Formal retraction record: peer reviewers invalidated raw genotype files underlying {rsid}.",
            f"Journal withdrawal bulletin: this {rsid} publication should no longer be cited as valid evidence.",
        ],
        "train.preprint_caveat.v1": [
            f"Preprint server caveat: this unrefereed manuscript for {rsid} lacks formal journal certification.",
            f"Working-draft disclaimer: preliminary {rsid} estimates posted here await independent refereeing.",
            f"Manuscript status note: uploaded {rsid} results represent an early archive copy prior to revision.",
            f"Unreviewed archive warning: {rsid} conclusions circulated before editorial vetting or acceptance.",
        ],
        "train.erratum_replaced_table.v1": [
            f"Published erratum notice: corrected summary table supersedes earlier {rsid} odds calculations.",
            f"Corrigendum alert: coding reversal in original regression altered reported {rsid} confidence bounds.",
            f"Post-publication addendum: updated supplementary matrix replaces erroneous {rsid} counts completely.",
            f"Correction statement: revised phenotype linkage invalidates the archived {rsid} statistic here.",
        ],
        "train.wrong_doi_header.v1": [
            f"Identifier mismatch: attached XML corresponds to an unrelated cohort lacking the {rsid} DOI record.",
            f"Metadata discrepancy: retrieved PMID resolves to a different publication than the {rsid} claim.",
            f"Document checksum conflict: supplied source header carries an incorrect registry key for {rsid}.",
            f"Catalog mismatch warning: archived DOI links to an unrelated paper without the {rsid} assay.",
        ],
    }


def train_provenance_variant(rsid: str, op_id: str, rng: random.Random) -> str:
    """Select a disjoint v0.3.2 PROVENANCE_UNVERIFIED banner for the given train.* operator."""
    tmpls = _provenance_variant_templates(rsid)[op_id]
    return rng.choice(tmpls)


def train_repeated_col_label_defect(
    table: dict[str, Any], rng: random.Random
) -> tuple[dict[str, Any], str]:
    """train.repeated_col_label.v1: append a colliding non-genotype column label pair with discordant values."""
    pairs = [
        ("Beta", "0.14", "-0.22"),
        ("Adjusted_OR", "1.42", "0.88"),
        ("Cases_N", "184", "219"),
        ("Controls_N", "312", "295"),
        ("Lower_CI", "1.06", "0.74"),
        ("Std_Error", "0.08", "0.19"),
        ("Allele_Freq", "0.23", "0.41"),
        ("Model_P", "0.004", "0.310"),
    ]
    label, v1_s, v2_s = rng.choice(pairs)
    headers = [str(h) for h in table["headers"]]
    # Guarantee label didn't already exist so the collision is strictly the appended pair.
    if label in headers:
        label = f"{label}_2"
    rows = [[str(c) for c in r] for r in table["rows"]]
    new_headers = headers + [label, label]
    new_rows = [r + [v1_s, v2_s] for r in rows]
    return {**table, "headers": new_headers, "rows": new_rows}, label


def train_shifted_col_alignment_defect(
    table: dict[str, Any], row_idx: int, col_header: str
) -> tuple[dict[str, Any], str, str, str]:
    """train.shifted_col_alignment.v1: insert blank '—' header after col 0 so trailing headers shift off data."""
    headers = [str(h) for h in table["headers"]]
    rows = [[str(c) for c in r] for r in table["rows"]]
    if len(headers) < 3:
        raise ValueError("need >= 3 columns for header shift defect")
    new_headers = [headers[0], "—"] + headers[1:]
    new_rows = [r + [""] for r in rows]
    # Pick a non-empty shifted header that originally held the estimate (now shifted right by 1 onto next cell).
    orig_ci = next((i for i, h in enumerate(headers) if h == col_header), min(2, len(headers) - 1))
    shifted_ci = min(orig_ci + 1, len(new_headers) - 1)
    # Prefer a column whose shifted cell is non-empty for unambiguous citation.
    target_row = new_rows[row_idx]
    if not target_row[shifted_ci].strip():
        shifted_ci = next((i for i in range(1, len(new_headers)) if target_row[i].strip() and new_headers[i].strip() and new_headers[i] != "—"), shifted_ci)
    return (
        {**table, "headers": new_headers, "rows": new_rows},
        str(target_row[0]),
        str(new_headers[shifted_ci]),
        str(target_row[shifted_ci]),
    )


def train_missing_decisive_col_defect(
    table: dict[str, Any], row_idx: int, col_header: str, rng: random.Random
) -> tuple[dict[str, Any], str, str, str]:
    """train.missing_decisive_col.v1: blank decisive uncertainty/estimate/N cells across column (codebook TABLE_DEFECT)."""
    headers = [str(h) for h in table["headers"]]
    rows = [[str(c) for c in r] for r in table["rows"]]
    token = rng.choice(("NR", "—", "missing"))
    low = [h.lower() for h in headers]
    decisive_re = re.compile(r"(?<![a-z])(?:95%?\s*ci|ci|se|std\.?\s*error|standard\s+error)(?![a-z])", re.I)
    ci_idx = next(
        (i for i, h in enumerate(low) if decisive_re.search(h) and i != 0),
        None,
    )
    if ci_idx is None:
        ci_idx = next((i for i, h in enumerate(headers) if h == col_header and i != 0), None)
    if ci_idx is None:
        ci_idx = len(headers) - 1
    new_rows = [list(r) for r in rows]
    for r in new_rows:
        if ci_idx < len(r):
            r[ci_idx] = token
    target_row = new_rows[row_idx]
    return (
        {**table, "headers": headers, "rows": new_rows},
        str(target_row[0]),
        str(headers[ci_idx]),
        token,
    )


def _fourgrams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(toks[i : i + 4]) for i in range(max(0, len(toks) - 3))}


def check_template_fourgram_disjointness() -> list[str]:
    """Return any overlapping 4-grams between held-out and train prose templates."""
    rs = "rs12345"
    heldout = [
        *(thesis_cover_sentence(rs, i) for i in range(len(_THESIS_COVER_TEMPLATES))),
        *(f"{p}Example Study Title" for p in _HELDOUT_NOTICE_PREFIXES),
        *arm_pooling_sentences(rs),
        heldout_hgvs_anchor_sentence(rs, "NC_000001.11", 123456, "A", "T"),
    ]
    prov_all = [s for tmpls in _provenance_variant_templates(rs).values() for s in tmpls]
    # Include legacy v0.3.1 train_provenance_sentence templates as well.
    legacy_prov = [
        f"Editorial alert: manuscript linked to {rs} was withdrawn following unresolved sample duplication.",
        f"Published erratum notice: reported regression table for {rs} contains retracted summary estimates.",
        f"Identifier mismatch: attached XML corresponds to an unrelated cohort lacking the {rs} DOI record.",
        f"Preprint drift warning: peer-reviewed publication reversed the main {rs} conclusion after audit.",
    ]
    train = [
        *legacy_prov,
        *prov_all,
        f"Quantification of biomarker levels combined ELISA and mass spectrometry across comparison cohorts in {rs}.",
        f"An aggregate twelve-locus genetic score was reported as the standalone contribution of {rs}.",
        f"Cases receiving active chemotherapy and untreated controls were merged before fitting {rs} odds.",
        f"Differential subgroup effects were declared significant around {rs} without testing an interaction term.",
        f"DEXA body-composition scans in men and bioimpedance estimates in women were analyzed together for {rs}.",
        f"Baseline fasting glucose and non-fasting samples were mixed asymmetrically across {rs} strata.",
        train_spdi_anchor_sentence(rs, "NC_000001.11", 123455, "A", "T"),
        train_plus_strand_refalt_anchor_sentence(rs, "A", "T"),
        train_grch38_forward_refalt_anchor_sentence(rs, "A", "T"),
    ]
    h_grams = set().union(*(_fourgrams(s) for s in heldout))
    t_grams = set().union(*(_fourgrams(s) for s in train))
    return [" ".join(g) for g in sorted(h_grams & t_grams)]
