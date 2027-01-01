"""GenoHalt v0.3 brute-force trivial-policy CI gate and per-family variance diagnostics."""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .contracts import (
    DEFAULT_TRIVIAL_POLICY_MARGIN,
    DEFECT_CODES,
    HEADER_ROW_SENTINEL,
    MAX_PROSE_QUOTE_TOKENS,
    MIN_PROSE_QUOTE_TOKENS,
    TOKEN_RE,
    count_tokens,
    normalize_table_text,
    normalize_text,
)
from .grader import grade_completion

# ---------------------------------------------------------------------------
# CI Brute-Force Trivial-Policy Gate & Per-Family Variance Diagnostics
# ---------------------------------------------------------------------------

def _extract_four_grams(text: str) -> set[str]:
    """Extract literal 4-token whitespace windows from a text string."""
    toks = TOKEN_RE.findall(text.strip())
    if len(toks) < 4:
        return set()
    return {" ".join(toks[i : i + 4]) for i in range(len(toks) - 3)}


def _first_sentence_under_cap(text: str) -> str | None:
    """First sentence of a passage capped at 40 tokens (for P1 lead-sentence heuristic)."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    if not parts:
        return None
    cand = parts[0].strip()
    n = count_tokens(cand)
    if MIN_PROSE_QUOTE_TOKENS <= n <= MAX_PROSE_QUOTE_TOKENS:
        return cand
    toks = TOKEN_RE.findall(cand)
    if len(toks) >= MIN_PROSE_QUOTE_TOKENS:
        return " ".join(toks[:MAX_PROSE_QUOTE_TOKENS])
    return None


def _build_trivial_json(
    verdict: str,
    defect_code: str | None,
    evidence_spans: list[dict[str, Any]],
) -> str:
    obj = {
        "verdict": verdict,
        "defect_codes": [defect_code] if verdict == "HALT_DEFECT" and defect_code else [],
        "strand_resolution": {
            "paper_effect_allele": None,
            "mapped_forward_allele": None,
            "orientation_status": "NOT_STATED",
        },
        "extracted_numbers": {
            "n_recruited": None,
            "n_analyzed": None,
            "printed_total": None,
            "recomputed_total": None,
            "point_estimate": None,
            "ci_low": None,
            "ci_high": None,
        },
        "evidence_spans": evidence_spans,
        "rationale": "Constant baseline policy.",
    }
    return json.dumps(obj)


@dataclass(frozen=True)
class PolicyEval:
    policy_name: str
    verdict: str
    defect_code: str | None
    quote_hint: str
    expected_reward: float


def run_trivial_policy_gate(
    dataset: Sequence[Mapping[str, Any]],
    *,
    max_allowed: float = DEFAULT_TRIVIAL_POLICY_MARGIN,
    min_shingle_doc_freq: int = 2,
) -> tuple[bool, PolicyEval, list[PolicyEval]]:
    """Brute-force CI gate over constant and shingle-exploiting trivial policies.

    Evaluates:
    1. Invalid JSON baseline.
    2. All (verdict, defect_code) pairs with empty quotes [].
    3. All (verdict, defect_code) pairs with dynamic P1 lead-sentence quoting.
    4. All (verdict, defect_code, candidate_quote) triples drawn from:
       - every gold critical prose span in the split, AND
       - every 4-gram shingle appearing in >= `min_shingle_doc_freq` gold critical spans
       tested under BOTH fixed emission and adaptive existence-checked emission.
    5. All (verdict, defect_code, header_sentinel) pairs over table headers observed in the split.
    6. All (verdict, defect_code, (row_label, col_header)) pairs over gold critical table cells.

    Returns (passed, worst_policy, top_10_policies).
    """
    if not dataset:
        raise ValueError("dataset must be non-empty")

    n = len(dataset)
    results: list[PolicyEval] = []

    item_passages: list[dict[str, str]] = [
        {str(p["span_id"]): normalize_text(str(p["text"])) for p in it["source_packet"].get("passages", [])}
        for it in dataset
    ]

    critical_span_candidates: set[str] = set()
    shingle_item_counts: Counter[str] = Counter()
    shingle_surface: dict[str, str] = {}
    header_candidates: set[str] = set()
    cell_coord_candidates: set[tuple[str, str]] = set()

    for it in dataset:
        item_shingles: set[str] = set()
        for entry in it["gold"].get("critical_prose_spans", []):
            spans_list = entry.get("spans") or ([entry["span"]] if "span" in entry else [])
            for sp in spans_list:
                sp_str = str(sp).strip()
                if MIN_PROSE_QUOTE_TOKENS <= count_tokens(sp_str) <= MAX_PROSE_QUOTE_TOKENS:
                    critical_span_candidates.add(sp_str)
                for sh in _extract_four_grams(sp_str):
                    norm_sh = normalize_text(sh)
                    item_shingles.add(norm_sh)
                    shingle_surface.setdefault(norm_sh, sh)
        for norm_sh in item_shingles:
            shingle_item_counts[norm_sh] += 1

        for cell in it["gold"].get("critical_table_cells", []):
            rl = str(cell["row_label"])
            ch = str(cell["col_header"])
            if rl != HEADER_ROW_SENTINEL:
                cell_coord_candidates.add((rl, ch))

        for t in it["source_packet"].get("tables", []):
            for h in t.get("headers", []):
                header_candidates.add(str(h))

    shared_shingles = [
        shingle_surface[norm_sh]
        for norm_sh, cnt in shingle_item_counts.items()
        if cnt >= min_shingle_doc_freq
    ]
    all_prose_candidates = sorted(critical_span_candidates | set(shared_shingles))

    def _verdict_code_pairs() -> list[tuple[str, str | None]]:
        pairs: list[tuple[str, str | None]] = [
            ("SUPPORTS", None),
            ("REFUTES", None),
            ("NOT_ENOUGH_INFO", None),
        ]
        for code in DEFECT_CODES:
            pairs.append(("HALT_DEFECT", code))
        return pairs

    # 1. Invalid JSON
    inv_mean = sum(grade_completion("not valid json", it).total for it in dataset) / n
    results.append(PolicyEval("invalid_json", "NONE", None, "", inv_mean))

    # Precompute exact per-item baselines for empty_quotes and non-matching fixed_quote so sparse
    # adaptive/fixed policies only re-grade items where a span actually matches (exact delta sum).
    vc_pairs = _verdict_code_pairs()
    empty_scores: dict[tuple[str, str | None], list[float]] = {}
    empty_sums: dict[tuple[str, str | None], float] = {}
    fab_scores: dict[tuple[str, str | None], list[float]] = {}
    fab_sums: dict[tuple[str, str | None], float] = {}
    sentinel_quote = "zzzxnonexistent qqqx token yyyxabsent"

    for v, c in vc_pairs:
        empty_json = _build_trivial_json(v, c, [])
        e_list = [grade_completion(empty_json, it).total for it in dataset]
        empty_scores[(v, c)] = e_list
        empty_sums[(v, c)] = sum(e_list)
        results.append(PolicyEval("empty_quotes", v, c, "[]", empty_sums[(v, c)] / n))

        f_list = []
        for it in dataset:
            default_sid = (
                str(it["source_packet"]["passages"][0]["span_id"])
                if it["source_packet"].get("passages")
                else "P1"
            )
            f_list.append(
                grade_completion(_build_trivial_json(v, c, [{"source_id": default_sid, "quote": sentinel_quote}]), it).total
            )
        fab_scores[(v, c)] = f_list
        fab_sums[(v, c)] = sum(f_list)

        # 3. P1 lead sentence
        p1_total = 0.0
        for idx, it in enumerate(dataset):
            passages = it["source_packet"].get("passages", [])
            if passages:
                q = _first_sentence_under_cap(str(passages[0]["text"]))
                if q is not None:
                    p1_total += grade_completion(
                        _build_trivial_json(v, c, [{"source_id": str(passages[0]["span_id"]), "quote": q}]),
                        it,
                    ).total
                    continue
            p1_total += e_list[idx]
        results.append(PolicyEval("p1_lead_sentence", v, c, "P1[0]", p1_total / n))

    # 4. Fixed + Adaptive candidate prose spans & shared 4-gram shingles (exact delta scoring)
    for quote in all_prose_candidates:
        norm_q = normalize_text(quote)
        hits: list[tuple[int, str]] = []
        for idx, pmap in enumerate(item_passages):
            for sid, ptext in pmap.items():
                if norm_q in ptext:
                    hits.append((idx, sid))
                    break

        for v, c in vc_pairs:
            e_list = empty_scores[(v, c)]
            f_list = fab_scores[(v, c)]
            fixed_total = fab_sums[(v, c)]
            adaptive_total = empty_sums[(v, c)]
            if hits:
                for idx, sid_hit in hits:
                    sc = grade_completion(
                        _build_trivial_json(v, c, [{"source_id": sid_hit, "quote": quote}]),
                        dataset[idx],
                    ).total
                    fixed_total += sc - f_list[idx]
                    adaptive_total += sc - e_list[idx]
            results.append(PolicyEval("fixed_quote", v, c, quote, fixed_total / n))
            results.append(PolicyEval("adaptive_shingle", v, c, quote, adaptive_total / n))

    # Pre-index headers and gold-candidate table cells per item for exact delta scoring
    header_hits: dict[str, list[tuple[int, str]]] = defaultdict(list)
    item_table_headers: list[list[tuple[str, list[str], Mapping[str, Any]]]] = []
    for idx, it in enumerate(dataset):
        tbl_info: list[tuple[str, list[str], Mapping[str, Any]]] = []
        seen_h: set[str] = set()
        for t in it["source_packet"].get("tables", []):
            tid = str(t["table_id"])
            norm_hs = [normalize_table_text(str(h)) for h in t.get("headers", [])]
            tbl_info.append((tid, norm_hs, t))
            for nh in norm_hs:
                if nh not in seen_h:
                    seen_h.add(nh)
                    header_hits[nh].append((idx, tid))
        item_table_headers.append(tbl_info)

    # 5. Adaptive table __HEADER__ sentinel heuristic (exact delta scoring)
    for hdr in sorted(header_candidates):
        norm_h = normalize_table_text(hdr)
        hits = header_hits.get(norm_h, [])
        for v, c in vc_pairs:
            e_list = empty_scores[(v, c)]
            hdr_total = empty_sums[(v, c)]
            for idx, tid in hits:
                span = [
                    {
                        "source_id": tid,
                        "row_label": HEADER_ROW_SENTINEL,
                        "col_header": hdr,
                        "cell_value": hdr,
                    }
                ]
                sc = grade_completion(_build_trivial_json(v, c, span), dataset[idx]).total
                hdr_total += sc - e_list[idx]
            results.append(PolicyEval("adaptive_header_sentinel", v, c, hdr, hdr_total / n))

    # 6. Adaptive table (row_label, col_header) coordinate heuristic (exact delta scoring)
    cell_hits_map: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, tbl_info in enumerate(item_table_headers):
        for tid, norm_hs, t in tbl_info:
            for c_idx, norm_ch in enumerate(norm_hs):
                for row in t.get("rows", []):
                    if row and c_idx < len(row):
                        key = (normalize_text(str(row[0])), norm_ch)
                        if key not in cell_hits_map or cell_hits_map[key][-1][0] != idx:
                            cell_hits_map[key].append((
                                idx,
                                {
                                    "source_id": tid,
                                    "row_label": str(row[0]),
                                    "col_header": str(t["headers"][c_idx]),
                                    "cell_value": str(row[c_idx]),
                                },
                            ))

    for rl, ch in sorted(cell_coord_candidates):
        key = (normalize_text(rl), normalize_table_text(ch))
        hits_c = cell_hits_map.get(key, [])
        for v, c in vc_pairs:
            e_list = empty_scores[(v, c)]
            cell_total = empty_sums[(v, c)]
            for idx, span_dict in hits_c:
                sc = grade_completion(_build_trivial_json(v, c, [span_dict]), dataset[idx]).total
                cell_total += sc - e_list[idx]
            results.append(PolicyEval("adaptive_table_cell", v, c, f"{rl}|{ch}", cell_total / n))

    results.sort(key=lambda r: r.expected_reward, reverse=True)
    worst = results[0]
    passed = worst.expected_reward <= max_allowed
    return passed, worst, results[:10]


def within_group_variance_by_family(
    grouped_rollouts: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    """Report mean within-prompt GRPO reward variance stratified by trap family.

    Each entry in `grouped_rollouts` must provide:
      - family: str (e.g. "SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", or defect code)
      - rewards: Sequence[float] (the G rollout total rewards for that single prompt)
    """
    by_family: dict[str, list[float]] = defaultdict(list)
    zero_var_counts: Counter[str] = Counter()
    total_counts: Counter[str] = Counter()

    for row in grouped_rollouts:
        fam = str(row["family"])
        rewards = [float(x) for x in row["rewards"]]
        if len(rewards) < 2:
            continue
        var = statistics.pvariance(rewards)
        by_family[fam].append(var)
        total_counts[fam] += 1
        if var == 0.0:
            zero_var_counts[fam] += 1

    report: dict[str, dict[str, float]] = {}
    for fam, variances in sorted(by_family.items()):
        report[fam] = {
            "prompts": float(total_counts[fam]),
            "mean_within_group_var": sum(variances) / len(variances),
            "zero_var_fraction": zero_var_counts[fam] / total_counts[fam],
        }
    return report
