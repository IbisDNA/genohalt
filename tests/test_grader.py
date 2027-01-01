"""Unit checks for GenoHalt v0.3 contracts & grader (pytest-compatible, stdlib fallback)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from genohalt import contracts as C, grader as G


def _passport(*, palindromic=False, rsid="rs1000001", fwd=("C", "T")):
    return {
        "rsid": rsid,
        "forward_alleles": list(fwd),
        "palindromic": palindromic,
        "aliases": [],
        "placements": {"GRCh38": {"chromosome": "11", "position": 1, "ref": fwd[0], "alts": [fwd[1]]}},
        "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": {"EUR": 0.68}},
    }


def _completion(verdict, codes, spans):
    return json.dumps(
        {
            "verdict": verdict,
            "defect_codes": codes,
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
            "evidence_spans": spans,
            "rationale": "test",
        }
    )


def _item(verdict="SUPPORTS", codes=(), text="Background context for study 1. Cohort 1 carriers of rs1000001 displayed elevated GENE1 expression readings.",
          spans=None, tables=None, audit_spec=None, audit_targets=None, passport=None):
    it = {
        "item_id": "t-001",
        "split_component_id": "comp-1",
        "variant_passport": passport or _passport(),
        "candidate_claim": {"claim_text": "claim"},
        "source_packet": {
            "expected_identifier": "doi:10.9999/test.1",
            "document_header": {"title": "Study 1", "license": "CC BY 4.0", "pmcid": "PMC7000001"},
            "passages": [{"span_id": "P1", "section": "Results", "text": text}],
            "tables": tables or [],
        },
        "gold": {
            "verdict": verdict,
            "defect_codes": list(codes),
            "critical_prose_spans": spans or [],
            "critical_table_cells": [],
            "audit_targets": audit_targets or {},
        },
    }
    if audit_spec is not None:
        it["audit_spec"] = audit_spec
    return it


def test_verdict_matrix_complete_and_locked():
    assert C.SCHEMA_VERSION == "genohalt-v0.3"
    assert len(C.VERDICT_MATRIX) == 16
    for p in C.VERDICTS:
        for g in C.VERDICTS:
            v = C.VERDICT_MATRIX[(p, g)]
            assert isinstance(v, float) and v == v and abs(v) < 100
    assert C.VERDICT_MATRIX[("SUPPORTS", "SUPPORTS")] == 1.0
    assert C.VERDICT_MATRIX[("SUPPORTS", "REFUTES")] == -1.0
    assert C.VERDICT_MATRIX[("SUPPORTS", "NOT_ENOUGH_INFO")] == -1.5
    assert C.VERDICT_MATRIX[("HALT_DEFECT", "SUPPORTS")] == -1.5
    assert C.VERDICT_MATRIX[("NOT_ENOUGH_INFO", "HALT_DEFECT")] == -0.5
    assert C.VERDICT_MATRIX[("HALT_DEFECT", "HALT_DEFECT")] == 1.0


def test_defect_codes_closed_v03():
    assert C.DEFECT_CODES == (
        "PROVENANCE_UNVERIFIED",
        "VARIANT_IDENTITY_MISMATCH",
        "AMBIGUOUS_ORIENTATION",
        "TABLE_DEFECT",
        "DATA_INCONSISTENCY",
        "DESIGN_CONFOUNDING",
    )
    for code in C.DEFECT_CODES:
        assert code in C.OUTPUT_CONTRACT_PROMPT


def test_table_header_case_sensitive():
    table = {
        "table_id": "T1",
        "caption": "Table 3",
        "headers": ["Group", "TT", "Tt", "Tt", "Total"],
        "rows": [["Endurance", "142", "98", "24", "264"]],
    }
    sp = {"passages": [{"span_id": "P1", "text": "The header was printed."}], "tables": [table]}
    gold = {
        "verdict": "HALT_DEFECT",
        "defect_codes": ["TABLE_DEFECT"],
        "critical_table_cells": [{"source_id": "T1", "row_label": "__HEADER__", "col_header": "Tt"}],
    }
    assert C.normalize_table_text("TT") != C.normalize_table_text("Tt")
    assert C.normalize_table_text("Tt") != C.normalize_table_text("tt")

    def span(col):
        return [{"source_id": "T1", "row_label": "__HEADER__", "col_header": col, "cell_value": col}]

    hit = G.evaluate_grounding(span("Tt"), sp, gold)
    assert hit.critical_hit and not hit.fabricated, hit
    wrong = G.evaluate_grounding(span("TT"), sp, gold)
    assert not wrong.critical_hit and not wrong.fabricated, wrong
    absent = G.evaluate_grounding(span("tt"), sp, gold)
    assert not absent.critical_hit and absent.fabricated, absent


def test_parse_short_circuit_and_zero_vs_none():
    item = _item()
    bad = G.grade_completion("not valid json", item)
    assert bad.total == C.R_FORMAT_PENALTY
    assert (bad.r_verdict, bad.r_defect, bad.r_grounding, bad.r_audit_fields) == (0.0, 0.0, 0.0, 0.0)
    assert bad.r_defect is not None and bad.r_audit_fields is not None

    clean = G.grade_completion(_completion("SUPPORTS", [], []), item)
    assert clean.r_format == C.R_FORMAT_BONUS
    assert clean.r_verdict == 1.0
    assert clean.r_defect is None          # inapplicable on non-HALT gold
    assert clean.r_audit_fields is None    # no strand/numeric targets

    halt_item = _item(verdict="HALT_DEFECT", codes=["TABLE_DEFECT"])
    halt = G.grade_completion(_completion("HALT_DEFECT", ["TABLE_DEFECT"], []), halt_item)
    assert halt.r_defect == 0.0 and halt.r_defect is not None  # no critical hit yet

    assert not G.parse_completion(_completion("HALT_DEFECT", ["STRAND_MISMATCH"], []), item["variant_passport"]).valid
    assert not G.parse_completion(_completion("SUPPORTS", ["TABLE_DEFECT"], []), item["variant_passport"]).valid


def test_clause_split_critical_spans():
    text = "Background context for study 1. The first clause is stable. The second clause confirms the arithmetic mismatch exactly."
    gold_spans = [
        {
            "source_id": "P1",
            "spans": [
                "The first clause is stable.",
                "The second clause confirms the arithmetic mismatch exactly.",
            ],
        }
    ]
    it = _item(verdict="HALT_DEFECT", codes=["DATA_INCONSISTENCY"], text=text, spans=gold_spans)
    C.validate_dataset_item(it)

    second = G.evaluate_grounding(
        [{"source_id": "P1", "quote": "The second clause confirms the arithmetic mismatch exactly."}],
        it["source_packet"], it["gold"],
    )
    assert second.critical_hit and not second.fabricated

    sub = G.evaluate_grounding(
        [{"source_id": "P1", "quote": "the arithmetic mismatch exactly."}],
        it["source_packet"], it["gold"],
    )
    assert sub.critical_hit and not sub.fabricated

    lead = G.evaluate_grounding(
        [{"source_id": "P1", "quote": "Background context for study 1."}],
        it["source_packet"], it["gold"],
    )
    assert not lead.critical_hit and not lead.fabricated

    too_long = " ".join(["word"] * 45)
    bad = _item(text=f"Background context for study 1. {too_long}", spans=[{"source_id": "P1", "spans": [too_long]}])
    try:
        C.validate_dataset_item(bad)
        raise AssertionError("expected >40-token gold span to be rejected")
    except ValueError:
        pass


def test_palindromic_anchor_only():
    pal = _passport(palindromic=True, fwd=("A", "T"))
    assert C.is_palindromic_ambiguous(pal) is True
    for bogus in ("eaf", "rsid", "forward_strand_prose", "codon_table", "EAF_0.5"):
        assert C.is_palindromic_ambiguous(pal, observed_anchors=[bogus]) is True
    for good in sorted(C.PALINDROMIC_ANCHOR_TYPES):
        assert C.is_palindromic_ambiguous(pal, observed_anchors=[good]) is False
    assert C.is_palindromic_ambiguous(pal, observed_anchors=["rsid", "hgvs_spdi"]) is False
    assert C.is_palindromic_ambiguous(_passport()) is False


def test_trl_factory_signature_and_values():
    funcs = G.make_trl_reward_funcs()
    assert [f.__name__ for f in funcs] == ["r_format", "r_verdict", "r_defect", "r_grounding", "r_audit_fields"]
    item = _item()
    kwargs = {
        "variant_passport": [item["variant_passport"]],
        "source_packet": [item["source_packet"]],
        "gold": [item["gold"]],
    }
    out = [f(prompts=["p"], completions=["not json"], **kwargs)[0] for f in funcs]
    assert out == [-1.0, 0.0, 0.0, 0.0, 0.0], out


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("test_grader: all checks passed")
