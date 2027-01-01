"""Offline unit tests for blind_coder.py and score_iaa.py (never touches key or gold_v0.3.1)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import blind_coder as BC  # noqa: E402
import score_iaa as SI  # noqa: E402


def test_blind_path_guards_and_real_blind_file(tmp_path: Path):
    for blocked in (
        "data/gold/double_code_60_key.jsonl",
        "data/gold/gold_v0.3.1.jsonl",
        str(ROOT / "data" / "gold" / "double_code_60_key.jsonl"),
        "my_secret_key.jsonl",
    ):
        try:
            BC.assert_blind_input_path(blocked)
            raise AssertionError(f"Expected ValueError for non-blind path {blocked}")
        except ValueError:
            pass

    items = BC.load_blind_items(ROOT / "data" / "gold" / "double_code_60_blind.jsonl")
    assert len(items) == 60
    assert items[0]["dc_id"] == "dc-000"
    assert all("gold" not in it and "item_id" not in it for it in items)

    # Atomic save, overwrite, delete, and contract checks
    out = tmp_path / "ratings.jsonl"
    store = BC.RatingStore(out, ["dc-000", "dc-001"])
    r0 = store.save({"dc_id": "dc-000", "verdict": "SUPPORTS", "defect_codes": [], "notes": "ok"})
    assert r0["verdict"] == "SUPPORTS"
    r1 = store.save({"dc_id": "dc-001", "verdict": "HALT_DEFECT", "defect_codes": ["TABLE_DEFECT"], "notes": "dup"})
    assert r1["defect_codes"] == ["TABLE_DEFECT"]
    # Overwrite preserves sorted unique rows
    store.save({"dc_id": "dc-000", "verdict": "REFUTES", "defect_codes": [], "notes": "flipped"})
    lines = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    assert [l["dc_id"] for l in lines] == ["dc-000", "dc-001"]
    assert lines[0]["verdict"] == "REFUTES"
    # Invalid contract combinations rejected
    for bad in (
        {"dc_id": "dc-000", "verdict": "HALT_DEFECT", "defect_codes": []},
        {"dc_id": "dc-000", "verdict": "SUPPORTS", "defect_codes": ["TABLE_DEFECT"]},
        {"dc_id": "dc-000", "verdict": "HALT_DEFECT", "defect_codes": ["MADE_UP"]},
        {"dc_id": "dc-999", "verdict": "SUPPORTS", "defect_codes": []},
    ):
        try:
            store.save(bad)
            raise AssertionError(f"Expected ValueError for {bad}")
        except ValueError:
            pass
    store.delete("dc-001")
    reloaded = BC.RatingStore(out, ["dc-000", "dc-001"])
    assert set(reloaded.snapshot()) == {"dc-000"}


def test_cohens_kappa_and_score_iaa():
    # Perfect agreement
    k, p = SI.cohens_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"])
    assert k == 1.0 and p == 1.0

    # Degenerate constant labels -> kappa None, agreement 1.0
    k0, p0 = SI.cohens_kappa([0, 0, 0], [0, 0, 0], (0, 1))
    assert k0 is None and p0 == 1.0

    # Hand-checked 2x2: [[3,1],[1,5]] n=10 -> p_o=0.8, p_e=0.4*0.4+0.6*0.6=0.52 -> k=0.28/0.48=0.583333...
    yt = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    yp = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    k2, p2 = SI.cohens_kappa(yt, yp, (0, 1))
    assert abs(p2 - 0.8) < 1e-9
    assert abs(k2 - (0.28 / 0.48)) < 1e-9

    # Synthetic 4-item key/rating round-trip
    key = [
        {"dc_id": "dc-000", "item_id": "g0", "gold": {"verdict": "SUPPORTS", "defect_codes": []}},
        {"dc_id": "dc-001", "item_id": "g1", "gold": {"verdict": "REFUTES", "defect_codes": []}},
        {"dc_id": "dc-002", "item_id": "g2", "gold": {"verdict": "HALT_DEFECT", "defect_codes": ["TABLE_DEFECT"]}},
        {"dc_id": "dc-003", "item_id": "g3", "gold": {"verdict": "HALT_DEFECT", "defect_codes": ["DATA_INCONSISTENCY"]}},
    ]
    rat = [
        {"dc_id": "dc-000", "verdict": "SUPPORTS", "defect_codes": [], "notes": ""},
        {"dc_id": "dc-001", "verdict": "HALT_DEFECT", "defect_codes": ["DATA_INCONSISTENCY"], "notes": "fp"},
        {"dc_id": "dc-002", "verdict": "HALT_DEFECT", "defect_codes": ["TABLE_DEFECT"], "notes": ""},
        {"dc_id": "dc-003", "verdict": "HALT_DEFECT", "defect_codes": ["TABLE_DEFECT"], "notes": "wrong code"},
    ]
    rep = SI.score_iaa(rat, key)
    assert rep["n_rated"] == 4 and rep["n_disagreements"] == 2
    assert rep["verdict_4class"]["percent_agreement"] == 0.75
    # HALT vs non-HALT: gold=[0,0,1,1], hum=[0,1,1,1] -> p_o=0.75, p_e=0.5*0.25+0.5*0.75=0.5 -> k=0.5
    assert rep["halt_vs_nonhalt"]["kappa"] == 0.5
    assert rep["exact_defect_code_set_agreement_on_gold_halt"] == {"n": 2, "exact_matches": 1, "rate": 0.5}
    assert rep["exact_verdict_and_code_set_agreement_all"] == 0.5
    assert rep["per_defect_binary_all_items"]["TABLE_DEFECT"]["tp"] == 1
    assert rep["per_defect_binary_all_items"]["TABLE_DEFECT"]["fp"] == 1

    # Incomplete refused without allow_partial
    try:
        SI.score_iaa(rat[:-1], key)
        raise AssertionError("Expected ValueError on incomplete ratings")
    except ValueError as exc:
        assert "Incomplete" in str(exc)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        test_blind_path_guards_and_real_blind_file(Path(td))
        test_cohens_kappa_and_score_iaa()
    print("test_iaa: all checks passed")
