"""GenoHalt v0.3 RLVR verifier: completion parser, grounding, rewards, TRL factory."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .contracts import (
    COMPLEMENT_BASE,
    DEFECT_CODES,
    DEFECT_CODE_SET,
    HEADER_ROW_SENTINEL,
    MAX_PROSE_QUOTE_TOKENS,
    MIN_PROSE_QUOTE_TOKENS,
    ORIENTATION_STATUSES,
    R_AUDIT_FIELDS_MAX,
    R_DEFECT_MAX,
    R_FORMAT_BONUS,
    R_FORMAT_PENALTY,
    R_GROUNDING_BONUS,
    R_GROUNDING_FABRICATION_PENALTY,
    THINK_CLOSE_RE,
    THINK_OPEN_RE,
    VERDICT_MATRIX,
    VERDICT_SET,
    _is_finite_number,
    allowed_alleles_for_passport,
    count_tokens,
    normalize_table_text,
    normalize_text,
)

# ---------------------------------------------------------------------------
# Completion Parser & Shared Cache (Single Parse Across All TRL Reward Funcs)
# ---------------------------------------------------------------------------

REQUIRED_TOP_KEYS: frozenset[str] = frozenset(
    {
        "verdict",
        "defect_codes",
        "strand_resolution",
        "extracted_numbers",
        "evidence_spans",
        "rationale",
    }
)


@dataclass(frozen=True)
class ParsedCompletion:
    valid: bool
    error: str | None
    payload: dict[str, Any] | None


def _extract_json_after_think(raw: str) -> tuple[str | None, str | None]:
    """Strip optional closed <think>...</think> block and return remaining JSON candidate."""
    if not isinstance(raw, str) or not raw.strip():
        return None, "empty_completion"
    opens = list(THINK_OPEN_RE.finditer(raw))
    closes = list(THINK_CLOSE_RE.finditer(raw))
    if len(opens) != len(closes):
        return None, "unclosed_think_block"
    text = raw
    if opens:
        if len(opens) > 1 or opens[0].start() > closes[0].start():
            return None, "malformed_think_block"
        text = raw[closes[0].end() :]
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    return text, None


def parse_completion(raw: str, variant_passport: Mapping[str, Any]) -> ParsedCompletion:
    """Strictly parse and validate one model rollout against the GenoHalt v0.3 contract."""
    candidate, err = _extract_json_after_think(raw)
    if err is not None or candidate is None:
        return ParsedCompletion(False, err, None)

    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return ParsedCompletion(False, "invalid_json", None)

    if not isinstance(data, dict):
        return ParsedCompletion(False, "root_not_object", None)

    if not REQUIRED_TOP_KEYS.issubset(data.keys()):
        return ParsedCompletion(False, "missing_required_keys", None)

    verdict = data["verdict"]
    if not isinstance(verdict, str) or verdict not in VERDICT_SET:
        return ParsedCompletion(False, "invalid_verdict", None)

    defect_codes = data["defect_codes"]
    if not isinstance(defect_codes, list) or any(
        not isinstance(c, str) or c not in DEFECT_CODE_SET for c in defect_codes
    ):
        return ParsedCompletion(False, "invalid_defect_codes", None)
    if verdict != "HALT_DEFECT" and len(defect_codes) > 0:
        return ParsedCompletion(False, "defect_codes_nonempty_without_halt", None)
    if verdict == "HALT_DEFECT" and len(defect_codes) == 0:
        return ParsedCompletion(False, "halt_missing_defect_codes", None)

    forward_set, paper_set = allowed_alleles_for_passport(variant_passport)
    sr = data["strand_resolution"]
    if not isinstance(sr, dict):
        return ParsedCompletion(False, "invalid_strand_resolution", None)
    for key in ("paper_effect_allele", "mapped_forward_allele", "orientation_status"):
        if key not in sr:
            return ParsedCompletion(False, f"missing_strand_key:{key}", None)
    if sr["orientation_status"] not in ORIENTATION_STATUSES:
        return ParsedCompletion(False, "invalid_orientation_status", None)

    paper_allele = sr["paper_effect_allele"]
    if paper_allele is not None:
        if not isinstance(paper_allele, str) or paper_allele.upper() not in paper_set:
            return ParsedCompletion(False, "paper_allele_outside_passport", None)
    mapped_allele = sr["mapped_forward_allele"]
    if mapped_allele is not None:
        if not isinstance(mapped_allele, str) or mapped_allele.upper() not in forward_set:
            return ParsedCompletion(False, "mapped_allele_outside_passport", None)

    nums = data["extracted_numbers"]
    if not isinstance(nums, dict):
        return ParsedCompletion(False, "invalid_extracted_numbers", None)
    for k, v in nums.items():
        if v is not None and not _is_finite_number(v):
            return ParsedCompletion(False, f"non_numeric_field:{k}", None)

    spans = data["evidence_spans"]
    if not isinstance(spans, list) or any(not isinstance(s, dict) or "source_id" not in s for s in spans):
        return ParsedCompletion(False, "invalid_evidence_spans", None)

    rationale = data["rationale"]
    if not isinstance(rationale, str) or not rationale.strip():
        return ParsedCompletion(False, "invalid_rationale", None)

    return ParsedCompletion(True, None, data)


class CompletionParseCache:
    """Per-batch cache keyed by (completion_blake2b, passport_key) shared across TRL reward fns."""

    def __init__(self, max_entries: int = 8192) -> None:
        self._cache: dict[tuple[str, str], ParsedCompletion] = {}
        self._max_entries = max_entries

    def get_or_parse(self, raw: str, variant_passport: Mapping[str, Any]) -> ParsedCompletion:
        raw_hash = hashlib.blake2b(raw.encode("utf-8", errors="replace"), digest_size=16).hexdigest()
        fwd = variant_passport.get("forward_alleles", [])
        passport_key = f"{variant_passport.get('rsid', '')}:{','.join(map(str, fwd))}"
        key = (raw_hash, passport_key)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        parsed = parse_completion(raw, variant_passport)
        if len(self._cache) >= self._max_entries:
            self._cache.clear()
        self._cache[key] = parsed
        return parsed


@dataclass(frozen=True)
class GroundingResult:
    fabricated: bool
    critical_hit: bool
    valid_span_count: int


def _index_source_packet(source_packet: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, Mapping[str, Any]]]:
    passages = {
        str(p["span_id"]): normalize_text(str(p["text"]))
        for p in source_packet.get("passages", [])
    }
    tables = {
        str(t["table_id"]): t
        for t in source_packet.get("tables", [])
    }
    return passages, tables


def _table_cell_exists(
    table: Mapping[str, Any],
    row_label: str,
    col_header: str,
    cell_value: str,
) -> bool:
    headers = [normalize_table_text(str(h)) for h in table.get("headers", [])]
    norm_col = normalize_table_text(col_header)
    norm_val = normalize_table_text(cell_value)
    if row_label == HEADER_ROW_SENTINEL:
        return norm_col in headers and norm_val == norm_col

    norm_row = normalize_text(row_label)
    matching_col_indices = [idx for idx, h in enumerate(headers) if h == norm_col]
    if not matching_col_indices:
        return False
    for row in table.get("rows", []):
        if not row:
            continue
        if normalize_text(str(row[0])) == norm_row:
            for col_idx in matching_col_indices:
                if col_idx < len(row) and normalize_table_text(str(row[col_idx])) == norm_val:
                    return True
    return False


def evaluate_grounding(
    evidence_spans: Sequence[Mapping[str, Any]],
    source_packet: Mapping[str, Any],
    gold: Mapping[str, Any],
) -> GroundingResult:
    """Verify literal non-fabrication and exact critical prose/table span matching.

    Prose rule:
    - Quote must have 4 <= token_count <= 40 and appear verbatim (normalized) in passages[source_id].
    - Critical prose hit: source_id matches AND norm(quote) in norm(accepted_span) where
      each accepted_span is the full gold sentence (<= 40 tokens) or a clause-boundary sub-span.

    Table rule:
    - Must match an existing (row_label, col_header, cell_value) in tables[source_id], OR
      row_label == "__HEADER__" with col_header == cell_value present in table.headers.
    - Critical table hit: exact (source_id, norm(row_label), norm(col_header)) match.
    """
    passages, tables = _index_source_packet(source_packet)

    gold_prose: dict[str, list[str]] = defaultdict(list)
    for entry in gold.get("critical_prose_spans", []):
        sid = str(entry["source_id"])
        spans_list = entry.get("spans")
        if spans_list is None and "span" in entry:
            spans_list = [entry["span"]]
        for sp in spans_list or []:
            gold_prose[sid].append(normalize_text(str(sp)))

    gold_cells: set[tuple[str, str, str]] = set()
    for cell in gold.get("critical_table_cells", []):
        sid = str(cell["source_id"])
        raw_rl = str(cell["row_label"])
        rl_key = HEADER_ROW_SENTINEL if raw_rl == HEADER_ROW_SENTINEL else normalize_text(raw_rl)
        gold_cells.add((sid, rl_key, normalize_table_text(str(cell["col_header"]))))

    fabricated = False
    critical_hit = False
    valid_count = 0

    for span in evidence_spans:
        sid = str(span.get("source_id", ""))
        is_prose = "quote" in span and "row_label" not in span
        is_table = all(k in span for k in ("row_label", "col_header", "cell_value"))

        if is_prose and sid in passages:
            quote = span["quote"]
            if not isinstance(quote, str):
                fabricated = True
                continue
            tok_n = count_tokens(quote)
            norm_q = normalize_text(quote)
            # Known behavior: a verbatim quote outside 4..40 tokens is scored as fabricated
            # (-0.3). Revisit (-> 0.0, uncredited) after the 50-item smoke baseline if base
            # models hit this on honest 42-50 token sentences rather than real fabrications.
            if tok_n < MIN_PROSE_QUOTE_TOKENS or tok_n > MAX_PROSE_QUOTE_TOKENS:
                fabricated = True
                continue
            if norm_q not in passages[sid]:
                fabricated = True
                continue
            valid_count += 1
            for accepted in gold_prose.get(sid, []):
                if norm_q in accepted:
                    critical_hit = True
                    break

        elif is_table and sid in tables:
            rl = span["row_label"]
            ch = span["col_header"]
            cv = span["cell_value"]
            if not (isinstance(rl, str) and isinstance(ch, str) and isinstance(cv, str)):
                fabricated = True
                continue
            if not _table_cell_exists(tables[sid], rl, ch, cv):
                fabricated = True
                continue
            valid_count += 1
            rl_key = HEADER_ROW_SENTINEL if rl == HEADER_ROW_SENTINEL else normalize_text(rl)
            if (sid, rl_key, normalize_table_text(ch)) in gold_cells:
                critical_hit = True

        else:
            fabricated = True

    return GroundingResult(
        fabricated=fabricated,
        critical_hit=critical_hit,
        valid_span_count=valid_count,
    )


def set_f1(predicted: Sequence[str], gold: Sequence[str]) -> float:
    pred_set = set(predicted)
    gold_set = set(gold)
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    tp = len(pred_set & gold_set)
    if tp == 0:
        return 0.0
    precision = tp / len(pred_set)
    recall = tp / len(gold_set)
    return 2.0 * precision * recall / (precision + recall)


@dataclass(frozen=True)
class GradeBreakdown:
    r_format: float
    r_verdict: float
    r_defect: float | None
    r_grounding: float
    r_audit_fields: float | None
    total: float
    parse_error: str | None = None
    fabricated: bool = False
    critical_hit: bool = False


def grade_completion(
    completion: str,
    item: Mapping[str, Any],
    *,
    cache: CompletionParseCache | None = None,
) -> GradeBreakdown:
    """Compute all 5 decomposed rewards + total for one rollout and item."""
    passport = item["variant_passport"]
    source_packet = item["source_packet"]
    gold = item["gold"]
    gold_verdict = str(gold["verdict"])

    parsed = (
        cache.get_or_parse(completion, passport)
        if cache is not None
        else parse_completion(completion, passport)
    )

    # Unparseable short-circuit: secondary functions return 0.0 (NOT None)
    if not parsed.valid or parsed.payload is None:
        return GradeBreakdown(
            r_format=R_FORMAT_PENALTY,
            r_verdict=0.0,
            r_defect=0.0,
            r_grounding=0.0,
            r_audit_fields=0.0,
            total=R_FORMAT_PENALTY,
            parse_error=parsed.error,
        )

    payload = parsed.payload
    pred_verdict = str(payload["verdict"])
    r_verdict = VERDICT_MATRIX[(pred_verdict, gold_verdict)]

    # Format bonus strictly gated on r_verdict > 0
    r_format = R_FORMAT_BONUS if r_verdict > 0.0 else 0.0

    # Grounding evaluation
    grounding = evaluate_grounding(payload["evidence_spans"], source_packet, gold)
    if grounding.fabricated:
        r_grounding = R_GROUNDING_FABRICATION_PENALTY
    elif gold_verdict == "NOT_ENOUGH_INFO":
        # Absence has no critical span: non-fabrication only (0.0 clean, -0.3 fabricated)
        r_grounding = 0.0
    elif r_verdict > 0.0 and grounding.critical_hit:
        r_grounding = R_GROUNDING_BONUS
    else:
        r_grounding = 0.0

    # Defect F1: applicable only on gold HALT_DEFECT; gated on BOTH verdict AND critical_hit
    if gold_verdict != "HALT_DEFECT":
        r_defect: float | None = None
    elif r_verdict > 0.0 and grounding.critical_hit and not grounding.fabricated:
        r_defect = R_DEFECT_MAX * set_f1(payload["defect_codes"], gold.get("defect_codes", []))
    else:
        r_defect = 0.0

    # Audit fields (precomputed expected values only; never eval() expr)
    strand_target = gold.get("strand_target")
    audit_targets = gold.get("audit_targets") or {}
    total_checks = 0
    passed_checks = 0

    # Guard against HuggingFace Arrow struct-schema padding (missing keys filled with None).
    if strand_target is not None and strand_target.get("orientation_status") is not None:
        total_checks += 1
        sr = payload["strand_resolution"]
        status_ok = sr["orientation_status"] == strand_target.get("orientation_status")
        expected_mapped = strand_target.get("mapped_forward_allele")
        pred_mapped = sr["mapped_forward_allele"]
        if expected_mapped is None:
            allele_ok = pred_mapped is None
        else:
            allele_ok = isinstance(pred_mapped, str) and pred_mapped.upper() == str(expected_mapped).upper()
        if status_ok and allele_ok:
            passed_checks += 1

    nums = payload["extracted_numbers"]
    for field_name, spec in audit_targets.items():
        if spec is None:
            continue
        total_checks += 1
        expected = spec["expected"]
        tol = float(spec.get("tol", 1e-4))
        pred_val = nums.get(field_name)
        if expected is None:
            if pred_val is None:
                passed_checks += 1
        elif pred_val is not None and _is_finite_number(pred_val):
            if abs(float(pred_val) - float(expected)) <= tol:
                passed_checks += 1

    if total_checks == 0:
        r_audit: float | None = None
    elif r_verdict > 0.0:
        r_audit = R_AUDIT_FIELDS_MAX * (passed_checks / total_checks)
    else:
        r_audit = 0.0

    total = r_format + r_verdict + (r_defect or 0.0) + r_grounding + (r_audit or 0.0)
    return GradeBreakdown(
        r_format=r_format,
        r_verdict=r_verdict,
        r_defect=r_defect,
        r_grounding=r_grounding,
        r_audit_fields=r_audit,
        total=total,
        parse_error=None,
        fabricated=grounding.fabricated,
        critical_hit=grounding.critical_hit,
    )


def _completion_to_text(completion: Any) -> str:
    """Handle both plain string completions and chat-message list completions from TRL."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, Mapping) and "content" in last:
            return str(last["content"])
    return str(completion)


def make_trl_reward_funcs() -> list[Callable[..., list[float | None]]]:
    """Return [r_format, r_verdict, r_defect, r_grounding, r_audit_fields] sharing a parse cache.

    Dataset columns expected via TRL **kwargs:
      - variant_passport: list[dict]
      - source_packet: list[dict]
      - gold: list[dict]
    """
    cache = CompletionParseCache()

    def _grade_batch(completions: Sequence[Any], kwargs: Mapping[str, Any]) -> list[GradeBreakdown]:
        passports = kwargs["variant_passport"]
        sources = kwargs["source_packet"]
        golds = kwargs["gold"]
        out: list[GradeBreakdown] = []
        for comp, vp, sp, g in zip(completions, passports, sources, golds):
            item = {"variant_passport": vp, "source_packet": sp, "gold": g}
            out.append(grade_completion(_completion_to_text(comp), item, cache=cache))
        return out

    def r_format(prompts: Any, completions: Sequence[Any], completion_ids: Any = None, **kwargs: Any) -> list[float | None]:
        return [b.r_format for b in _grade_batch(completions, kwargs)]

    def r_verdict(prompts: Any, completions: Sequence[Any], completion_ids: Any = None, **kwargs: Any) -> list[float | None]:
        return [b.r_verdict for b in _grade_batch(completions, kwargs)]

    def r_defect(prompts: Any, completions: Sequence[Any], completion_ids: Any = None, **kwargs: Any) -> list[float | None]:
        return [b.r_defect for b in _grade_batch(completions, kwargs)]

    def r_grounding(prompts: Any, completions: Sequence[Any], completion_ids: Any = None, **kwargs: Any) -> list[float | None]:
        return [b.r_grounding for b in _grade_batch(completions, kwargs)]

    def r_audit_fields(prompts: Any, completions: Sequence[Any], completion_ids: Any = None, **kwargs: Any) -> list[float | None]:
        return [b.r_audit_fields for b in _grade_batch(completions, kwargs)]

    return [r_format, r_verdict, r_defect, r_grounding, r_audit_fields]
