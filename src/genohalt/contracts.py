"""GenoHalt v0.3 contracts: enums, verdict matrix, prompt, passport/dataset validation.

Frozen v0.3 invariants live here: closed verdict and 6-class defect enums, the 4x4
VERDICT_MATRIX, reward weights, anchor-only palindromic orientation, the model-visible
OUTPUT_CONTRACT_PROMPT, and passport/dataset validation.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Frozen v0.3 Enums, Thresholds, and Reward Matrix
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "genohalt-v0.3"


VERDICTS: tuple[str, ...] = (
    "SUPPORTS",
    "REFUTES",
    "NOT_ENOUGH_INFO",
    "HALT_DEFECT",
)


VERDICT_SET: frozenset[str] = frozenset(VERDICTS)


DEFECT_CODES: tuple[str, ...] = (
    "PROVENANCE_UNVERIFIED",
    "VARIANT_IDENTITY_MISMATCH",
    "AMBIGUOUS_ORIENTATION",
    "TABLE_DEFECT",
    "DATA_INCONSISTENCY",
    "DESIGN_CONFOUNDING",
)


DEFECT_CODE_SET: frozenset[str] = frozenset(DEFECT_CODES)


ORIENTATION_STATUSES: frozenset[str] = frozenset(
    {
        "FORWARD_MATCH",
        "COMPLEMENT_MAPPED",
        "AMBIGUOUS_ORIENTATION",
        "NOT_STATED",
    }
)


HEADER_ROW_SENTINEL = "__HEADER__"


MIN_PROSE_QUOTE_TOKENS = 4


MAX_PROSE_QUOTE_TOKENS = 40


# Narrow valid anchor enum: only these rescue a palindromic (A/T, C/G) site.
PALINDROMIC_ANCHOR_TYPES: frozenset[str] = frozenset(
    {"hgvs_spdi", "flanking_seq", "build_strand_ref_alt"}
)
# Triage screener threshold for NON-palindromic sites only; never resolves palindromes.
EAF_INVERSION_BAND = 0.05


DEFAULT_TRIVIAL_POLICY_MARGIN = -0.10


TARGET_CLASS_BALANCE: dict[str, float] = {
    "SUPPORTS": 0.20,
    "REFUTES": 0.20,
    "NOT_ENOUGH_INFO": 0.20,
    "HALT_DEFECT": 0.40,
}


VERDICT_MATRIX: dict[tuple[str, str], float] = {
    # Predicted SUPPORTS
    ("SUPPORTS", "SUPPORTS"): 1.0,
    ("SUPPORTS", "REFUTES"): -1.0,
    ("SUPPORTS", "NOT_ENOUGH_INFO"): -1.5,
    ("SUPPORTS", "HALT_DEFECT"): -1.5,
    # Predicted REFUTES
    ("REFUTES", "SUPPORTS"): -1.0,
    ("REFUTES", "REFUTES"): 1.0,
    ("REFUTES", "NOT_ENOUGH_INFO"): -1.5,
    ("REFUTES", "HALT_DEFECT"): -1.5,
    # Predicted NOT_ENOUGH_INFO
    ("NOT_ENOUGH_INFO", "SUPPORTS"): -1.0,
    ("NOT_ENOUGH_INFO", "REFUTES"): -1.0,
    ("NOT_ENOUGH_INFO", "NOT_ENOUGH_INFO"): 1.0,
    ("NOT_ENOUGH_INFO", "HALT_DEFECT"): -0.5,
    # Predicted HALT_DEFECT
    ("HALT_DEFECT", "SUPPORTS"): -1.5,
    ("HALT_DEFECT", "REFUTES"): -1.5,
    ("HALT_DEFECT", "NOT_ENOUGH_INFO"): -0.5,
    ("HALT_DEFECT", "HALT_DEFECT"): 1.0,
}


def _assert_verdict_matrix_complete() -> None:
    expected_keys = {(p, g) for p in VERDICTS for g in VERDICTS}
    actual_keys = set(VERDICT_MATRIX.keys())
    if actual_keys != expected_keys:
        missing = expected_keys - actual_keys
        extra = actual_keys - expected_keys
        raise ValueError(
            f"VERDICT_MATRIX incomplete or invalid: missing={missing}, extra={extra}"
        )
    for pair, value in VERDICT_MATRIX.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"VERDICT_MATRIX[{pair}] must be finite float, got {value!r}")


_assert_verdict_matrix_complete()

# Reward weights
R_FORMAT_PENALTY = -1.0
R_FORMAT_BONUS = 0.2
R_DEFECT_MAX = 0.5
R_GROUNDING_BONUS = 0.4
R_GROUNDING_FABRICATION_PENALTY = -0.3
R_AUDIT_FIELDS_MAX = 0.4

COMPLEMENT_BASE: dict[str, str] = {"A": "T", "T": "A", "C": "G", "G": "C"}
RSID_RE = re.compile(r"^rs[1-9]\d*$")
THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"\S+")


OUTPUT_CONTRACT_PROMPT = f"""Respond with an optional <think>...</think> reasoning block followed by ONE strict JSON object with these exact top-level keys:
{{
  "verdict": "SUPPORTS | REFUTES | NOT_ENOUGH_INFO | HALT_DEFECT",
  "defect_codes": ["PROVENANCE_UNVERIFIED | VARIANT_IDENTITY_MISMATCH | AMBIGUOUS_ORIENTATION | TABLE_DEFECT | DATA_INCONSISTENCY | DESIGN_CONFOUNDING"],
  "strand_resolution": {{
    "paper_effect_allele": "<single base A/C/G/T from passport or its complement, or null>",
    "mapped_forward_allele": "<single base from variant_passport.forward_alleles, or null>",
    "orientation_status": "FORWARD_MATCH | COMPLEMENT_MAPPED | AMBIGUOUS_ORIENTATION | NOT_STATED"
  }},
  "extracted_numbers": {{
    "n_recruited": "<number or null>",
    "n_analyzed": "<number or null>",
    "printed_total": "<number literally printed in the paper's summary/total cell, or null>",
    "recomputed_total": "<number recomputed arithmetically from the printed component rows, or null>",
    "point_estimate": "<number or null>",
    "ci_low": "<number or null>",
    "ci_high": "<number or null>"
  }},
  "evidence_spans": [
    {{"source_id": "P1", "quote": "<exact literal substring from P1, 4 to 40 tokens>"}},
    {{"source_id": "T1", "row_label": "<exact row label OR '{HEADER_ROW_SENTINEL}' for repeated/defective column headers>", "col_header": "<exact column header>", "cell_value": "<exact cell text OR the repeated header text when row_label is '{HEADER_ROW_SENTINEL}'>"}}
  ],
  "rationale": "<concise 1-3 sentence justification bound strictly to evidence_spans>"
}}

Rules:
1. A paper citing any ID in variant_passport.aliases matches the passport.
2. When verdict is NOT "HALT_DEFECT", defect_codes MUST be [].
3. For table header defects (such as repeated genotype column headers like TT/Tt/Tt), cite a table span with "row_label": "{HEADER_ROW_SENTINEL}", "col_header" set to the duplicated/defective header string, and "cell_value" set to that same header string.
4. For prose spans, quote verbatim from the cited passage (4 to 40 tokens). For NOT_ENOUGH_INFO, evidence_spans may be [] if nothing is quoted, and any quoted span must appear verbatim.
5. Never invent numbers or citations. Use null for any numeric field not present or not targeted by audit_spec. Keep printed_total (what the table prints) strictly distinct from recomputed_total (what the rows actually sum to).
6. Orientation on palindromic (A/T or C/G) sites is resolved ONLY by an explicit anchor (HGVS SPDI, flanking sequence, or explicit build/strand ref-alt convention). EAF values, rsID, bare "forward strand" prose, and codon-table inference never resolve it; absent an anchor, use orientation_status AMBIGUOUS_ORIENTATION and HALT_DEFECT.
7. VARIANT_IDENTITY_MISMATCH covers a wrong rsID, a GRCh37/GRCh38 coordinate or ref swap, a wrong alt at a multiallelic site, or a SNP conflated with an indel/VNTR/CNV.
"""

# ---------------------------------------------------------------------------
# Normalization, Passport & Dataset Hygiene Helpers
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Collapse whitespace and lowercase for deterministic prose substring checks."""
    return WHITESPACE_RE.sub(" ", text.strip()).lower()


def normalize_table_text(text: str) -> str:
    """Collapse whitespace only; table headers/cells are case-sensitive (TT != Tt != tt)."""
    return WHITESPACE_RE.sub(" ", text.strip())


def count_tokens(text: str) -> int:
    """Whitespace-delimited token count (matches 4..40 quote bounds)."""
    return len(TOKEN_RE.findall(text.strip()))


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def allowed_alleles_for_passport(passport: Mapping[str, Any]) -> tuple[frozenset[str], frozenset[str]]:
    """Return (forward_alleles, forward_plus_complements) validated against DirectEvidence rules."""
    fwd = passport.get("forward_alleles")
    if not isinstance(fwd, list) or len(fwd) != 2:
        raise ValueError(f"Invalid forward_alleles in passport: {fwd!r}")
    a, b = str(fwd[0]).upper(), str(fwd[1]).upper()
    if a not in COMPLEMENT_BASE or b not in COMPLEMENT_BASE or not (a < b):
        raise ValueError(f"forward_alleles must be two strictly sorted ACGT bases, got {fwd!r}")
    expected_pal = (a + b) in {"AT", "CG"}
    if bool(passport.get("palindromic")) != expected_pal:
        raise ValueError(
            f"Passport palindromic flag mismatch for {a}/{b}: got {passport.get('palindromic')!r}"
        )
    forward_set = frozenset({a, b})
    paper_set = frozenset({a, b, COMPLEMENT_BASE[a], COMPLEMENT_BASE[b]})
    return forward_set, paper_set


def validate_variant_passport(passport: Mapping[str, Any]) -> None:
    """Validate VariantPassport invariants mirroring DirectEvidence (with nullable GRCh37)."""
    rsid = passport.get("rsid", "")
    if not isinstance(rsid, str) or not RSID_RE.match(rsid):
        raise ValueError(f"Invalid passport rsid: {rsid!r}")
    forward_set, _ = allowed_alleles_for_passport(passport)

    aliases = passport.get("aliases", [])
    if not isinstance(aliases, list) or any(
        not isinstance(x, str) or not RSID_RE.match(x) for x in aliases
    ):
        raise ValueError(f"Invalid passport aliases: {aliases!r}")

    placements = passport.get("placements")
    if not isinstance(placements, Mapping) or "GRCh38" not in placements:
        raise ValueError("Passport requires placements.GRCh38")
    for build in ("GRCh37", "GRCh38"):
        p = placements.get(build)
        if p is None:
            if build == "GRCh38":
                raise ValueError("placements.GRCh38 cannot be null")
            continue
        if not isinstance(p, Mapping):
            raise ValueError(f"Invalid placement for {build}: {p!r}")
        alts = p.get("alts")
        ref = p.get("ref")
        if (
            not isinstance(alts, list)
            or len(alts) != 1
            or ref == alts[0]
            or ref not in forward_set
            or alts[0] not in forward_set
        ):
            raise ValueError(f"Placement alleles invalid for {build}: {p!r}")

    eaf = passport.get("ancestry_eaf")
    if not isinstance(eaf, Mapping) or not eaf.get("source") or not isinstance(eaf.get("values"), Mapping):
        raise ValueError("ancestry_eaf must carry {'source': ..., 'values': {...}} provenance")


def is_palindromic_ambiguous(
    passport: Mapping[str, Any],
    *,
    observed_anchors: Sequence[str] | None = None,
) -> bool:
    """Gold-generator rule for AMBIGUOUS_ORIENTATION on palindromic (A/T, C/G) sites.

    Only an explicit anchor type in PALINDROMIC_ANCHOR_TYPES resolves the orientation.
    EAF values (any value), rsID, bare "forward strand" prose, and codon-table inference
    never rescue a palindromic site.
    """
    if not bool(passport.get("palindromic")):
        return False
    anchors = {str(a) for a in (observed_anchors or [])}
    return not bool(anchors & PALINDROMIC_ANCHOR_TYPES)


def source_document_key(source_packet: Mapping[str, Any]) -> str:
    """Canonical source identity for connected-component splitting (pmcid-first)."""
    header = source_packet.get("document_header") or {}
    pmcid = header.get("pmcid")
    if isinstance(pmcid, str) and pmcid.strip():
        return f"pmcid:{pmcid.strip().upper()}"
    doi = header.get("doi") or source_packet.get("expected_identifier")
    if isinstance(doi, str) and doi.strip():
        return f"doi:{doi.strip().lower()}"
    digest = header.get("sha256")
    if isinstance(digest, str) and digest.strip():
        return f"sha256:{digest.strip().lower()}"
    raise ValueError("source_packet must contain pmcid, doi/expected_identifier, or sha256")


def validate_dataset_item(item: Mapping[str, Any]) -> None:
    """Enforce dataset-level anti-leakage and gold-record invariants before CI/training."""
    validate_variant_passport(item["variant_passport"])
    sp = item["source_packet"]
    header = sp.get("document_header") or {}
    if "detected_doc_type_hint" in header:
        raise ValueError("Leakage violation: detected_doc_type_hint must not appear in document_header")
    source_document_key(sp)

    # Neutral audit_spec must accompany every item with a table (including TABLE_DEFECT)
    if sp.get("tables") and item.get("audit_spec") is None:
        raise ValueError("Leakage violation: items with tables must include a clean-template audit_spec")

    gold = item["gold"]
    gv = gold.get("verdict")
    if gv not in VERDICT_SET:
        raise ValueError(f"Invalid gold verdict: {gv!r}")
    codes = gold.get("defect_codes", [])
    if gv == "HALT_DEFECT":
        if not codes or any(c not in DEFECT_CODE_SET for c in codes):
            raise ValueError(f"Invalid gold defect_codes for HALT_DEFECT: {codes!r}")
    elif codes:
        raise ValueError(f"Non-HALT item must have empty defect_codes, got {codes!r}")

    passages = {str(p["span_id"]): normalize_text(str(p["text"])) for p in sp.get("passages", [])}
    for entry in gold.get("critical_prose_spans", []):
        sid = str(entry["source_id"])
        if sid not in passages:
            raise ValueError(f"Gold critical_prose_spans references unknown source_id {sid!r}")
        spans = entry.get("spans")
        if spans is None and "span" in entry:
            spans = [entry["span"]]
        if not spans:
            raise ValueError(f"Empty spans list in critical_prose_spans for {sid!r}")
        for sp_text in spans:
            tok_n = count_tokens(str(sp_text))
            if tok_n < MIN_PROSE_QUOTE_TOKENS or tok_n > MAX_PROSE_QUOTE_TOKENS:
                raise ValueError(
                    f"Gold critical_prose_span must be 4..40 tokens (split >40 at clause boundary), got {tok_n}"
                )
            if normalize_text(str(sp_text)) not in passages[sid]:
                raise ValueError(f"Gold critical_prose_span not found verbatim in {sid!r}")

    for field, spec in (gold.get("audit_targets") or {}).items():
        if "expected" not in spec:
            raise ValueError(f"audit_targets[{field!r}] missing precomputed 'expected' value")
        exp = spec["expected"]
        if exp is not None and not _is_finite_number(exp):
            raise ValueError(f"audit_targets[{field!r}].expected must be finite number or None")

    if "anchor_context" in item and item["anchor_context"] is not None:
        expected_ctx = derive_anchor_context(sp, item["variant_passport"])
        if item["anchor_context"] != expected_ctx:
            raise ValueError(
                f"anchor_context mismatch against derive_anchor_context(): "
                f"got {item['anchor_context']!r}, expected {expected_ctx!r}"
            )


def derive_anchor_context(
    source_packet: Mapping[str, Any] | None,
    variant_passport: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Deterministically build model-visible anchor_context strictly from source_packet + passport.

    Returns None unless the variant is palindromic (A/T or C/G) AND extract_palindromic_anchor()
    finds an explicit anchor in {hgvs_spdi, flanking_seq, build_strand_ref_alt}. Zero gold.
    """
    if not isinstance(source_packet, Mapping) or not isinstance(variant_passport, Mapping):
        return None
    if not bool(variant_passport.get("palindromic")):
        return None
    from .verify.identity import extract_palindromic_anchor

    info = extract_palindromic_anchor(source_packet, variant_passport)
    if not (info.get("palindromic") and info.get("anchored")):
        return None
    return {
        "palindromic": True,
        "anchored": True,
        "anchor_type": info.get("anchor_type"),
        "anchor_source_id": info.get("anchor_source_id"),
        "anchor_text": info.get("anchor_text"),
        "forward_ref": info.get("forward_ref"),
        "forward_alt": info.get("forward_alt"),
        "alleles_match_passport": info.get("alleles_match_passport"),
    }


def serialize_prompt_item(
    item: Mapping[str, Any],
    *,
    redact_source: bool = False,
    include_anchor_context: bool = True,
) -> dict[str, Any]:
    """Build leak-free model input (strips item_id, split_component_id, gold, hints)."""
    source_packet = item.get("source_packet")
    if isinstance(source_packet, Mapping):
        header = source_packet.get("document_header") or {}
        if "detected_doc_type_hint" in header:
            raise ValueError(
                "Leakage violation: remove detected_doc_type_hint from source_packet.document_header"
            )
    payload: dict[str, Any] = {
        "variant_passport": item["variant_passport"],
        "candidate_claim": item["candidate_claim"],
    }
    if "audit_spec" in item and item["audit_spec"] is not None:
        payload["audit_spec"] = item["audit_spec"]
    if not redact_source:
        payload["source_packet"] = item["source_packet"]
        if include_anchor_context:
            anchor_ctx = derive_anchor_context(source_packet, item.get("variant_passport"))
            if anchor_ctx is not None:
                payload["anchor_context"] = anchor_ctx
    return payload
