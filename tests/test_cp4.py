"""Unit tests for CP4 mutation disjointness, P1/P2/P3 randomization, and SFT response-only masking."""

import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from genohalt import cp4_builder as CP4
from genohalt.mutations import operators as MUT


def test_train_vs_heldout_template_fourgram_disjointness():
    overlaps = MUT.check_template_fourgram_disjointness()
    assert overlaps == [], overlaps


def test_inject_passage_randomized_not_pinned_to_p1():
    rng = random.Random(20270411)
    slots = Counter()
    base = [
        {"span_id": "P1", "section": "", "text": "First original passage sentence here."},
        {"span_id": "P2", "section": "", "text": "Second original passage sentence here."},
        {"span_id": "P3", "section": "", "text": "Third original passage sentence here."},
    ]
    for i in range(90):
        out, sid = MUT.inject_passage_randomized(base, f"Injected synthetic notice {i}.", rng)
        slots[sid] += 1
        assert [p["span_id"] for p in out] == [f"P{j+1}" for j in range(len(out))]
        assert any(p["span_id"] == sid and f"notice {i}." in p["text"] for p in out)
    assert set(slots.keys()) == {"P1", "P2", "P3"}, slots
    assert all(v >= 15 for v in slots.values()), slots


def test_sft_response_only_label_masking_and_zero_truncation():
    # Character-level deterministic mock tokenizer for exact index verification
    encode = lambda s: [ord(ch) for ch in s]
    msgs = [
        {"role": "system", "content": "SYS CONTRACT"},
        {"role": "user", "content": "USER ITEM JSON"},
    ]
    resp = "<think>\nCheck rs1.\n</think>\n{\"verdict\": \"SUPPORTS\"}"
    ex = CP4.build_response_only_example(msgs, resp, encode, max_length=512)
    assert ex is not None
    ids, labels = ex["input_ids"], ex["labels"]
    assert len(ids) == len(labels)
    prefix = "<|im_start|>system\nSYS CONTRACT<|im_end|>\n<|im_start|>user\nUSER ITEM JSON<|im_end|>\n<|im_start|>assistant\n"
    suffix = f"{resp}<|im_end|>\n"
    assert labels[: len(prefix)] == [-100] * len(prefix)
    assert labels[len(prefix) :] == [ord(ch) for ch in suffix]
    assert ids == [ord(ch) for ch in (prefix + suffix)]
    # Zero truncation: oversized example MUST return None instead of clipping
    too_small = CP4.build_response_only_example(msgs, resp, encode, max_length=len(prefix) + 5)
    assert too_small is None


def test_union_find_multi_variant_and_shared_rsid():
    uf = CP4.UnionFind()
    uf.union("P:PMC1", "R:rs1")
    uf.union("P:PMC1", "R:rs2")
    uf.union("P:PMC2", "R:rs2")
    assert uf.find("P:PMC1") == uf.find("P:PMC2")
    assert uf.find("P:PMC1") != uf.find("P:PMC3")


def test_gnomad_dominant_rescue_qc_rules():
    from genohalt.harvest import audit_multiallelic as AM

    assert AM.MIN_DOMINANT_AF == 0.05
    assert AM.MIN_JOINT_AN == 50_000
    assert AM.MAX_SIBLING_AF == 0.001
    assert AM._passes_site_qc({"status": "found", "filters": ["discrepant_frequencies"], "exome_filters": [], "genome_filters": []}) is True
    assert AM._passes_site_qc({"status": "ac0", "filters": [], "exome_filters": ["AC0"], "genome_filters": []}) is False
    assert AM._passes_site_qc({"status": "found", "filters": ["AS_VQSR"], "exome_filters": [], "genome_filters": []}) is False
    assert AM._passes_site_qc({"status": "found", "filters": [], "exome_filters": ["InbreedingCoef"], "genome_filters": []}) is False
    assert AM._passes_site_qc({"status": "not_found", "filters": [], "exome_filters": [], "genome_filters": []}) is False


def test_strict_anchor_regex_rejects_promoter_flanking():
    assert not any(p.search("rs2163085 was located on the 3' flanking region of a gene.") for p in CP4._STRICT_ANCHOR_RES)
    assert not any(p.search("extract SNPs within their ±2 kb flanking regions from the dataset.") for p in CP4._STRICT_ANCHOR_RES)
    assert any(p.search(MUT.train_spdi_anchor_sentence("rs123", "NC_000001.11", 99, "A", "T")) for p in CP4._STRICT_ANCHOR_RES)
    assert any(p.search(MUT.heldout_hgvs_anchor_sentence("rs123", "NC_000001.11", 100, "A", "T")) for p in CP4._STRICT_ANCHOR_RES)
    assert any(p.search("Probe sequence flanking site: ACGTAC[A/T]GCTAGC.") for p in CP4._STRICT_ANCHOR_RES)


def test_source_redacted_reports_balanced_accuracy():
    import importlib.util
    spec = importlib.util.spec_from_file_location("source_redacted", ROOT / "eval" / "source_redacted.py")
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    # Minimal 4-class uninformative corpus -> majority accuracy 0.40, balanced accuracy 0.25
    items = []
    verdicts = ["HALT_DEFECT"] * 20 + ["SUPPORTS"] * 10 + ["REFUTES"] * 10 + ["NOT_ENOUGH_INFO"] * 10
    for i, v in enumerate(verdicts):
        items.append({
            "variant_passport": {"rsid": "rs1"},
            "candidate_claim": {"claim_text": "same claim text for every item"},
            "audit_spec": {"table_id": "T1"},
            "gold": {"verdict": v},
        })
    rep = sr.evaluate(items)
    assert rep["majority_accuracy"] == 0.4
    assert rep["chance_balanced_accuracy"] == 0.25
    assert rep["models"]["nb_min_df_1"]["balanced_accuracy"] == 0.25
    assert rep["gate_passed"] is True


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("test_cp4: all checks passed")
