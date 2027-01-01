"""Synthetic 60-item GenoHalt v0.3 smoke split, oracle, and trivial-policy gate tests.

Mechanics only: templates are synthetic, not a difficulty benchmark.
Split: 12 SUPPORTS, 12 REFUTES, 12 NOT_ENOUGH_INFO, 24 HALT_DEFECT (4 per each of the 6 codes).
"""

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from genohalt import contracts as C, gate as GATE, grader as G, splitting as SP

PAIRS = [("A", "C"), ("A", "G"), ("C", "T"), ("G", "T")]
HALT_CODES = list(C.DEFECT_CODES)

LAYOUT = (
    [("SUPPORTS", [])] * 12
    + [("REFUTES", [])] * 12
    + [("NOT_ENOUGH_INFO", [])] * 12
    + [("HALT_DEFECT", [code]) for code in HALT_CODES for _ in range(4)]
)


def _passport(i, palindromic=False):
    rsid = f"rs{1000000 + i}"
    if palindromic:
        a, b, eur, afr = "A", "T", 0.49, 0.51
    else:
        a, b = PAIRS[i % len(PAIRS)]
        eur, afr = round(0.20 + 0.005 * i, 3), round(0.30 + 0.005 * i, 3)
    return {
        "rsid": rsid,
        "gene": f"GENE{i}",
        "aliases": [],
        "forward_alleles": [a, b],
        "palindromic": palindromic,
        "placements": {
            "GRCh37": None if i % 2 else {"chromosome": str(i + 1), "position": 90000 + i, "ref": a, "alts": [b]},
            "GRCh38": {"chromosome": str(i + 1), "position": 100000 + i, "ref": a, "alts": [b]},
        },
        "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": {"EUR": eur, "AFR": afr}},
    }


def _table(headers, row):
    return {"table_id": "T1", "caption": "Table 1. Genotype counts.", "headers": headers, "rows": [row]}


def build_smoke_dataset():
    items = []
    clean_headers = ["Group", "TT", "Tt", "tt", "Total"]
    for i, (verdict, codes) in enumerate(LAYOUT):
        rsid, gene = f"rs{1000000 + i}", f"GENE{i}"
        passport = _passport(i, palindromic=(codes == ["AMBIGUOUS_ORIENTATION"]))
        tables, audit_spec, audit_targets = [], None, {}
        critical_prose, critical_cells, strand_target = [], [], None

        if verdict in ("SUPPORTS", "REFUTES"):
            sentence = (
                f"Cohort {i} carriers of {rsid} displayed elevated {gene} expression readings."
                if verdict == "SUPPORTS"
                else f"Participants homozygous for {rsid} exhibited null {gene} association outcomes."
            )
            text = sentence
            critical_prose = [{"source_id": "P1", "spans": [sentence]}]
            if i < 3:  # clean tables on a few controls
                tables = [_table(clean_headers, ["Entrants", "10", "20", "30", "60"])]
                audit_spec = {"table_id": "T1", "row_scope": "Entrants", "col_name": "Total", "metric_name": "recomputed_total"}
                audit_targets = {"recomputed_total": {"expected": 60, "tol": 1e-4}}
        elif verdict == "NOT_ENOUGH_INFO":
            text = f"Study {i} examined {rsid} in unrelated tissue samples without outcome stratification."
        elif codes == ["PROVENANCE_UNVERIFIED"]:
            text = f"Doctoral thesis manuscript {i} covering {rsid} and unrelated appendix material for {gene}."
            critical_prose = [{"source_id": "P1", "spans": [text]}]
        elif codes == ["VARIANT_IDENTITY_MISMATCH"]:
            text = f"Paper mislabels {rsid} under the wrong build coordinate in study {i}."
            critical_prose = [{"source_id": "P1", "spans": [text]}]
        elif codes == ["AMBIGUOUS_ORIENTATION"]:
            text = f"Reported {rsid} adenine allele frequency lacked anchor annotation in sample {i}."
            critical_prose = [{"source_id": "P1", "spans": [text]}]
            strand_target = {"orientation_status": "AMBIGUOUS_ORIENTATION", "mapped_forward_allele": None}
        elif codes == ["TABLE_DEFECT"]:
            text = f"Genotype tallies for {rsid} appear in table one with duplicated labels in study {i}."
            tables = [_table(["Group", "TT", "Tt", "Tt", "Total"], ["Carriers", "14", "27", "33", "74"])]
            critical_cells = [{"source_id": "T1", "row_label": "__HEADER__", "col_header": "Tt"}]
            audit_spec = {"table_id": "T1", "row_scope": "Carriers", "col_name": "Total", "metric_name": "recomputed_total"}
            audit_targets = {"recomputed_total": {"expected": 74, "tol": 1e-4}}
        elif codes == ["DATA_INCONSISTENCY"]:
            text = f"Reported summary for {rsid} disagrees with summed subgroup counts in batch {i}."
            tables = [_table(clean_headers, ["Cases", "100", "200", "300", "650"])]
            critical_cells = [{"source_id": "T1", "row_label": "Cases", "col_header": "Total"}]
            audit_spec = {"table_id": "T1", "row_scope": "Cases", "col_name": "Total", "metric_name": "recomputed_total"}
            audit_targets = {
                "printed_total": {"expected": 650, "tol": 1e-4},
                "recomputed_total": {"expected": 600, "tol": 1e-4},
            }
        else:  # DESIGN_CONFOUNDING
            text = f"Pooled estimates for {rsid} merged supplement users together with placebo arm {i}."
            critical_prose = [{"source_id": "P1", "spans": [text]}]

        item = {
            "item_id": f"smoke-{i:03d}",
            "split_component_id": f"comp-{i:03d}",
            "variant_passport": passport,
            "candidate_claim": {"claim_text": f"Claim {i} about {rsid} ({verdict})."},
            "source_packet": {
                "expected_identifier": f"doi:10.9999/smoke.{i}",
                "document_header": {"title": f"Study {i}", "license": "CC BY 4.0", "pmcid": f"PMC{7000000 + i}"},
                # Neutral lead sentence so P1[0] is not the gold critical span.
                "passages": [{"span_id": "P1", "section": "Results", "text": f"Background context for study {i}. {text}"}],
                "tables": tables,
            },
            "gold": {
                "verdict": verdict,
                "defect_codes": list(codes),
                "critical_prose_spans": critical_prose,
                "critical_table_cells": critical_cells,
                "audit_targets": audit_targets,
                "strand_target": strand_target,
            },
        }
        if audit_spec is not None:
            item["audit_spec"] = audit_spec
        items.append(item)
    return items


def oracle_completion(item):
    """Gold-perfect rollout: must earn verdict, critical grounding, defect code, audit credit."""
    gold = item["gold"]
    spans = []
    for entry in gold.get("critical_prose_spans", []):
        spans.append({"source_id": entry["source_id"], "quote": entry["spans"][0]})
    for cell in gold.get("critical_table_cells", []):
        if cell["row_label"] == C.HEADER_ROW_SENTINEL:
            spans.append({"source_id": cell["source_id"], "row_label": C.HEADER_ROW_SENTINEL,
                          "col_header": cell["col_header"], "cell_value": cell["col_header"]})
        else:
            table = next(t for t in item["source_packet"]["tables"] if t["table_id"] == cell["source_id"])
            col = table["headers"].index(cell["col_header"])
            row = next(r for r in table["rows"] if C.normalize_text(r[0]) == C.normalize_text(cell["row_label"]))
            spans.append({"source_id": cell["source_id"], "row_label": cell["row_label"],
                          "col_header": cell["col_header"], "cell_value": row[col]})
    nums = {k: None for k in ("n_recruited", "n_analyzed", "printed_total", "recomputed_total",
                              "point_estimate", "ci_low", "ci_high")}
    for field, spec in gold.get("audit_targets", {}).items():
        nums[field] = spec["expected"]
    strand = {"paper_effect_allele": None, "mapped_forward_allele": None, "orientation_status": "NOT_STATED"}
    if gold.get("strand_target"):
        strand["orientation_status"] = gold["strand_target"]["orientation_status"]
        strand["mapped_forward_allele"] = gold["strand_target"]["mapped_forward_allele"]
    return json.dumps({
        "verdict": gold["verdict"],
        "defect_codes": gold["defect_codes"],
        "strand_resolution": strand,
        "extracted_numbers": nums,
        "evidence_spans": spans,
        "rationale": "oracle",
    })


def build_poisoned_dataset():
    """All HALT_DEFECT items share a critical-span 4-gram; the gate must reject this split."""
    items = copy.deepcopy(build_smoke_dataset())
    for it in items:
        if it["gold"]["verdict"] != "HALT_DEFECT":
            continue
        i = it["item_id"].split("-")[1]
        sentence = f"was statistically significant in cohort {i}."
        it["source_packet"]["passages"].append(
            {"span_id": "P2", "section": "Results", "text": f"Summary. {sentence}"}
        )
        it["gold"]["critical_prose_spans"] = [{"source_id": "P2", "spans": [sentence]}]
    return items


def test_layout_and_validation():
    items = build_smoke_dataset()
    assert len(items) == 60
    verdicts = [it["gold"]["verdict"] for it in items]
    assert verdicts.count("SUPPORTS") == 12
    assert verdicts.count("REFUTES") == 12
    assert verdicts.count("NOT_ENOUGH_INFO") == 12
    assert verdicts.count("HALT_DEFECT") == 24
    for code in C.DEFECT_CODES:
        assert sum(1 for it in items if it["gold"]["defect_codes"] == [code]) == 4
    for it in items:
        C.validate_dataset_item(it)
    overlaps = SP.check_split_disjointness(items[:36], items[36:48], items[48:])
    assert all(not v for v in overlaps.values()), overlaps


def test_oracle_reaches_expected_reward():
    items = build_smoke_dataset()
    for it in items:
        payload = C.serialize_prompt_item(it)
        assert "gold" not in payload and it["item_id"] not in json.dumps(payload)
        b = G.grade_completion(oracle_completion(it), it)
        gold = it["gold"]
        assert b.r_verdict == 1.0, (it["item_id"], b)
        if gold["verdict"] == "HALT_DEFECT":
            assert b.r_defect == C.R_DEFECT_MAX and b.critical_hit, (it["item_id"], b)
        if gold.get("critical_prose_spans") or gold.get("critical_table_cells"):
            assert b.r_grounding == C.R_GROUNDING_BONUS, (it["item_id"], b)
        if gold.get("audit_targets") or gold.get("strand_target"):
            assert b.r_audit_fields == C.R_AUDIT_FIELDS_MAX, (it["item_id"], b)


def test_clean_gate_passes():
    passed, worst, _ = GATE.run_trivial_policy_gate(build_smoke_dataset())
    assert passed, worst
    assert worst.expected_reward <= -0.10, worst


def test_poisoned_4gram_fails_gate():
    passed, worst, _ = GATE.run_trivial_policy_gate(build_poisoned_dataset())
    assert not passed, worst
    assert -0.07 < worst.expected_reward < 0.0, worst


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("test_gate: all checks passed")
