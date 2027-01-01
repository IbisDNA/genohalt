"""Checks for the 60-item GenoHalt v0.3 smoke split and held-out operator separation."""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from genohalt import contracts as C, gate as GATE, smoke_builder as SB, splitting as SP
from genohalt.harvest import natural_screen as NS
from genohalt.mutations import registry as REG

SMOKE = ROOT / "data" / "smoke" / "smoke_v0.3.jsonl"
SMOKE_V31 = ROOT / "data" / "smoke" / "smoke_v0.3.1.jsonl"


def _items(path: Path = SMOKE):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_operator_templates_disjoint():
    assert REG.HELDOUT_OPERATORS.isdisjoint(REG.TRAIN_OPERATORS)
    assert REG.HELDOUT_OPERATORS and REG.TRAIN_OPERATORS


def test_smoke_layout_validation_and_disjointness():
    items = _items()
    assert len(items) == 60
    verdicts = Counter(it["gold"]["verdict"] for it in items)
    assert verdicts == {"SUPPORTS": 12, "REFUTES": 12, "NOT_ENOUGH_INFO": 12, "HALT_DEFECT": 24}
    codes = Counter(c for it in items for c in it["gold"]["defect_codes"])
    assert codes == {c: 4 for c in C.DEFECT_CODES}
    assert len({it["variant_passport"]["rsid"] for it in items}) == 60
    for it in items:
        C.validate_dataset_item(it)
        if it["mutation_operator"] in REG.OPERATORS:
            assert it["mutation_operator"] in REG.HELDOUT_OPERATORS
    pmcids = sorted({it["source_packet"]["document_header"]["pmcid"] for it in items})
    fold = {p: i % 3 for i, p in enumerate(pmcids)}
    folds = [[it for it in items if fold[it["source_packet"]["document_header"]["pmcid"]] == k] for k in range(3)]
    overlaps = SP.check_split_disjointness(*folds)
    assert all(not v for v in overlaps.values()), overlaps


def test_smoke_gate_passes():
    passed, worst, _ = GATE.run_trivial_policy_gate(_items())
    assert passed, worst
    assert worst.expected_reward <= -0.10


def test_smoke_v031_row_lengths_allele_direction_and_gate():
    items = _items(SMOKE_V31)
    assert len(items) == 60
    assert Counter(it["gold"]["verdict"] for it in items) == {"SUPPORTS": 12, "REFUTES": 12, "NOT_ENOUGH_INFO": 12, "HALT_DEFECT": 24}
    assert Counter(c for it in items for c in it["gold"]["defect_codes"]) == {c: 4 for c in C.DEFECT_CODES}
    assert len({it["variant_passport"]["rsid"] for it in items}) == 60
    for it in items:
        C.validate_dataset_item(it)
        v = it["gold"]["verdict"]
        codes = it["gold"]["defect_codes"]
        if v in ("SUPPORTS", "REFUTES") or any(
            c in codes for c in ("DATA_INCONSISTENCY", "VARIANT_IDENTITY_MISMATCH", "TABLE_DEFECT", "DESIGN_CONFOUNDING", "AMBIGUOUS_ORIENTATION")
        ):
            t = it["source_packet"]["tables"][0]
            assert all(len(r) == len(t["headers"]) for r in t["rows"]), it["item_id"]
        if v in ("SUPPORTS", "REFUTES"):
            t = it["source_packet"]["tables"][0]
            h = t["headers"]
            rs = it["variant_passport"]["rsid"]
            hit = next(r for r in t["rows"] if rs in " ".join(r))
            ea = SB.parse_effect_allele(h, hit, it["variant_passport"])
            assert ea is not None, it["item_id"]
            est = None
            for ci, cell in enumerate(hit):
                if SB.OR_HEADER_RE.search(h[ci].lower()):
                    mm = NS._OR_CI_RE.match(cell.strip())
                    if mm:
                        est = float(mm.group(1))
                        break
            if est is None:
                ei = next(i for i, hh in enumerate(h) if SB.OR_HEADER_RE.search(hh.lower()))
                est = float(hit[ei].replace(",", "").strip())
            claim_ea = it["candidate_claim"]["effect_allele_forward"]
            claim_dir = it["candidate_claim"]["claimed_direction"]
            true_inc = (claim_ea == ea and est > 1.0) or (claim_ea != ea and est < 1.0)
            expected = "SUPPORTS" if ((claim_dir == "increase") == true_inc) else "REFUTES"
            assert expected == v, f"{it['item_id']}: expected {expected}, got {v}"
    passed, worst, _ = GATE.run_trivial_policy_gate(items)
    assert passed, worst
    assert worst.expected_reward <= -0.10
