"""Split-disjointness checks (component / pmcid / rsid)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from genohalt import splitting as SP


def _mini(component, pmcid, rsid):
    return {
        "split_component_id": component,
        "source_packet": {"document_header": {"pmcid": pmcid}},
        "variant_passport": {"rsid": rsid},
    }


def test_disjoint_splits_report_zero_overlap():
    out = SP.check_split_disjointness(
        [_mini("c1", "PMC1", "rs1001")],
        [_mini("c2", "PMC2", "rs1002")],
        [_mini("c3", "PMC3", "rs1003")],
    )
    assert out == {"component_overlap": [], "source_doc_overlap": [], "rsid_overlap": []}


def test_overlap_is_detected():
    out = SP.check_split_disjointness([_mini("c1", "PMC1", "rs1001")], [_mini("c1", "PMC1", "rs1001")], [])
    assert out["component_overlap"] == ["c1"]
    assert out["source_doc_overlap"] == ["pmcid:PMC1"]
    assert out["rsid_overlap"] == ["rs1001"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("test_splitting: all checks passed")
