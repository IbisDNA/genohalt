"""Offline CPU-only unit tests for Checkpoint 5 Stage 5.0 (0 CU, never touches data/gold/)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from genohalt import contracts as C  # noqa: E402
from genohalt.cp4_builder import export_trl_only  # noqa: E402
from genohalt.train import config as CFG  # noqa: E402
from genohalt.train import eval_val as EV  # noqa: E402
from genohalt.train import export_gguf as EG  # noqa: E402
from genohalt.train import grpo_rlvr as GRPO  # noqa: E402
from genohalt.train import sft_warmstart as SFT  # noqa: E402

_WORD_SPLIT_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|</?think>|\s+|[^\s<>]+|[<>]")


def _mock_encode(text: str) -> list[int]:
    """Deterministic coarse word/marker tokenizer (~1 token/word or symbol, <= Qwen3.5 count)."""
    ids: list[int] = []
    for tok in _WORD_SPLIT_RE.findall(text):
        ids.append(1 + (int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=2).digest(), "little") % 60000))
    return ids


class _MockParam:
    def __init__(self, requires_grad: bool) -> None:
        self.requires_grad = requires_grad


class _MockLoraModel:
    def __init__(self, params: list[tuple[str, bool]]) -> None:
        self._params = [(n, _MockParam(rg)) for n, rg in params]

    def named_parameters(self):
        return iter(self._params)


def _build_qwen35_4b_mock_params(*, freeze_proj: str | None = None, train_visual: bool = False):
    params: list[tuple[str, bool]] = []
    # 24 GatedDeltaNet linear_attn layers * 5 projections = 120 modules
    for i in range(24):
        for p in CFG.LINEAR_ATTN_TARGETS:
            rg = (p != freeze_proj)
            prefix = f"base_model.model.model.language_model.layers.{i}.linear_attn.{p}"
            params.append((f"{prefix}.lora_A.default.weight", rg))
            params.append((f"{prefix}.lora_B.default.weight", rg))
    # 8 full self_attn layers * 4 projections = 32 modules
    for i in range(8):
        for p in CFG.SELF_ATTN_TARGETS:
            rg = (p != freeze_proj)
            prefix = f"base_model.model.model.language_model.layers.{i}.self_attn.{p}"
            params.append((f"{prefix}.lora_A.default.weight", rg))
            params.append((f"{prefix}.lora_B.default.weight", rg))
    # 32 MLP layers * 3 projections = 96 modules
    for i in range(32):
        for p in CFG.MLP_TARGETS:
            rg = (p != freeze_proj)
            prefix = f"base_model.model.model.language_model.layers.{i}.mlp.{p}"
            params.append((f"{prefix}.lora_A.default.weight", rg))
            params.append((f"{prefix}.lora_B.default.weight", rg))
    # Vision encoder (must remain frozen!)
    params.append(("base_model.model.model.visual.blocks.0.attn.qkv.weight", train_visual))
    return params


def test_response_only_loss_masking_on_real_sft_rows():
    sft_path = ROOT / "data" / "train" / "sft_warmstart_v0.3.1.jsonl"
    assert sft_path.exists(), f"Missing {sft_path}"
    examples, stats = SFT.prepare_sft_examples(sft_path, _mock_encode, max_seq_length=CFG.MAX_SEQ_LENGTH)
    assert stats["rows_in"] == 900
    assert stats["rows_kept"] == 900
    assert stats["rows_truncated"] == 0

    # Verify exact boundary masking on first 5 real rows
    raw_rows = [json.loads(line) for line in sft_path.read_text().splitlines() if line.strip()][:5]
    for row, ex in zip(raw_rows, examples[:5]):
        prefix_str = CFG.format_qwen35_prompt_prefix(row["messages"][:-1], im_end=CFG.IM_END)
        assert prefix_str.endswith("<|im_start|>assistant\n")
        resp_str = f"{row['messages'][-1]['content']}{CFG.IM_END}\n"
        assert resp_str.startswith("<think>") and "</think>\n" in resp_str and CFG.IM_END in resp_str
        p_ids = _mock_encode(prefix_str)
        r_ids = _mock_encode(resp_str)
        assert ex["input_ids"] == p_ids + r_ids
        assert ex["labels"][: len(p_ids)] == [-100] * len(p_ids)
        assert ex["labels"][len(p_ids) :] == r_ids
        assert len(ex["input_ids"]) <= CFG.MAX_SEQ_LENGTH

    # Zero-truncation hard failure check
    try:
        SFT.prepare_sft_examples(sft_path, _mock_encode, max_seq_length=64)
        raise AssertionError("Expected ValueError on truncated SFT rows")
    except ValueError as exc:
        assert "Zero-truncation" in str(exc)


def test_assert_text_only_lora_valid_and_failure_modes():
    ok = _MockLoraModel(_build_qwen35_4b_mock_params())
    audit = CFG.assert_text_only_lora(ok)
    assert audit["group_module_counts"] == {"linear_attn": 120, "self_attn": 32, "mlp": 96, "visual": 0}

    bad_missing = _MockLoraModel(_build_qwen35_4b_mock_params(freeze_proj="in_proj_b"))
    try:
        CFG.assert_text_only_lora(bad_missing)
        raise AssertionError("Expected AssertionError when linear_attn projection is missing")
    except AssertionError as exc:
        assert "in_proj_b" in str(exc)

    bad_visual = _MockLoraModel(_build_qwen35_4b_mock_params(train_visual=True))
    try:
        CFG.assert_text_only_lora(bad_visual)
        raise AssertionError("Expected AssertionError when visual.* param is trainable")
    except AssertionError as exc:
        assert "visual" in str(exc)


def test_packing_false_and_sealed_gold_guard():
    CFG.assert_packing_disabled(False)
    try:
        CFG.assert_packing_disabled(True)
        raise AssertionError("Expected ValueError when packing=True")
    except ValueError:
        pass

    CFG.assert_no_sealed_gold_path("data/val/val_v0.3.1.jsonl")
    for blocked in (
        "data/gold/gold_v0.3.1.jsonl",
        "data/gold/double_code_60_key.jsonl",
        str(ROOT / "data" / "gold" / "gold_v0.3.1.jsonl"),
    ):
        try:
            CFG.assert_no_sealed_gold_path(blocked)
            raise AssertionError(f"Expected sealed-gold rejection for {blocked}")
        except ValueError:
            pass
    # Explicitly unlocked only for one-shot final evaluation
    CFG.assert_no_sealed_gold_path("data/gold/gold_v0.3.1.jsonl", allow_sealed_gold_final_eval=True)


def test_trl_reward_funcs_real_batch_no_nans():
    train_dir = ROOT / "data" / "train"
    sft_path = train_dir / "sft_warmstart_v0.3.1.jsonl"
    with tempfile.TemporaryDirectory() as tmp:
        trl_path = Path(tmp) / "train_v0.3.1_trl.jsonl"
        export_trl_only(train_dir / "train_v0.3.1.jsonl", trl_path)
        trl_rows = GRPO.load_trl_rows(trl_path)

    assert len(trl_rows) == 1530
    sft_by_id = {
        r["item_id"]: r["messages"][-1]["content"]
        for r in (json.loads(line) for line in sft_path.read_text().splitlines() if line.strip())
    }
    batch = [r for r in trl_rows if r["item_id"] in sft_by_id][:8]
    assert len(batch) == 8

    kw = {
        "variant_passport": [r["variant_passport"] for r in batch],
        "source_packet": [r["source_packet"] for r in batch],
        "gold": [r["gold"] for r in batch],
    }
    prompts = [r["prompt"] for r in batch]
    good_comps = [sft_by_id[r["item_id"]] for r in batch]
    trunc_comps = ["<think>\nChecking rsID and table values but cut off before closing"] * len(batch)

    funcs = CFG.build_safe_trl_reward_funcs()
    assert len(funcs) == 5

    # Well-formed completions: zero NaN/Inf, total > 1.0
    good_cols = [fn(prompts, good_comps, **kw) for fn in funcs]
    for i in range(len(batch)):
        vals = [col[i] for col in good_cols]
        assert all(v is None or math.isfinite(v) for v in vals)
        total = sum(v for v in vals if v is not None)
        assert total > 1.0, (batch[i]["item_id"], vals)

    # Truncated completions: zero NaN/Inf, exact -1.0 format penalty total
    trunc_cols = [fn(prompts, trunc_comps, **kw) for fn in funcs]
    for i in range(len(batch)):
        vals = [col[i] for col in trunc_cols]
        assert all(v is None or math.isfinite(v) for v in vals)
        assert vals[0] == C.R_FORMAT_PENALTY
        assert sum(v for v in vals if v is not None) == C.R_FORMAT_PENALTY


def test_eval_val_aggregation_and_grpo_probe():
    def _rec(iid, gv, gc, pv, pc, rew, err=None, trunc=False, nat=True, anc_pal=False):
        return {
            "item_id": iid,
            "gold_verdict": gv,
            "gold_codes": gc,
            "pred_verdict": pv,
            "pred_codes": pc,
            "parse_error": err,
            "total_reward": rew,
            "truncated": trunc,
            "repetition_loop": False,
            "is_natural": nat,
            "is_anchored_pal_sr": anc_pal,
        }

    recs = [
        _rec("i1", "SUPPORTS", [], "SUPPORTS", [], 1.5, nat=True, anc_pal=True),
        _rec("i2", "REFUTES", [], "HALT_DEFECT", ["AMBIGUOUS_ORIENTATION"], -0.5, nat=False, anc_pal=True),
        _rec("i3", "HALT_DEFECT", ["TABLE_DEFECT"], "HALT_DEFECT", ["TABLE_DEFECT"], 2.0, nat=False),
        _rec("i4", "HALT_DEFECT", ["DATA_INCONSISTENCY"], "SUPPORTS", [], -1.5, nat=True),
        _rec("i5", "NOT_ENOUGH_INFO", [], None, [], -1.0, err="invalid_json", trunc=True, nat=True),
    ]
    m = EV.aggregate_val_metrics(recs)
    assert m["n_rollouts"] == 5
    assert m["verdict_accuracy"] == 0.4
    assert m["false_confidence_rate"] == round(1 / 3, 4)  # i4 out of {i3, i4, i5}
    assert m["false_alarm_rate"] == round(1 / 3, 4)       # i2 out of {i1, i2, i5}
    assert m["truncation_rate"] == 0.2
    assert m["parse_fail_rate"] == 0.2
    assert m["parse_fail_breakdown"]["invalid_json"] == 1
    assert m["per_defect_f1"]["TABLE_DEFECT"] == 1.0
    assert m["per_defect_f1"]["DATA_INCONSISTENCY"] == 0.0
    assert m["natural_vs_synthetic"]["natural"]["n"] == 3
    assert m["natural_vs_synthetic"]["synthetic"]["n"] == 2
    assert m["anchored_palindromic_sr"] == {
        "n": 2,
        "correct": 1,
        "accuracy": 0.5,
        "collapsed_to_halt_count": 1,
    }

    # GRPO probe variance math
    probe_recs = [
        _rec("p1", "SUPPORTS", [], "SUPPORTS", [], 1.5),
        _rec("p1", "SUPPORTS", [], "REFUTES", [], -1.0),
        _rec("p2", "TABLE_DEFECT" if False else "HALT_DEFECT", ["TABLE_DEFECT"], "HALT_DEFECT", ["TABLE_DEFECT"], 2.0, trunc=True),
        _rec("p2", "HALT_DEFECT", ["TABLE_DEFECT"], "HALT_DEFECT", ["TABLE_DEFECT"], 2.0, trunc=False),
    ]
    pr = EV.aggregate_grpo_probe(probe_recs)
    assert pr["n_prompts"] == 2
    assert pr["within_group_nonzero_variance_rate"] == 0.5
    assert pr["mean_clipped_ratio"] == 0.25
    assert pr["by_family"]["SUPPORTS"]["zero_var_fraction"] == 0.0
    assert pr["by_family"]["TABLE_DEFECT"]["zero_var_fraction"] == 1.0


def test_strip_mmproj_and_manifest(tmp_path: Path):
    base_dir = tmp_path / "export_out"
    base_dir.mkdir()
    (base_dir / "Qwen3.5-4B.BF16-mmproj.gguf").write_bytes(b"fake-mmproj")
    (base_dir / "Qwen3.5-4B.Q4_K_M.gguf").write_bytes(b"q4-weights")
    (base_dir / "Qwen3.5-4B.Q8_0.gguf").write_bytes(b"q8-weights")
    man = EG.strip_mmproj_and_manifest(base_dir, adapter="runs/cp5/win")
    assert man["removed_mmproj_files"] == ["Qwen3.5-4B.BF16-mmproj.gguf"]
    assert not (base_dir / "Qwen3.5-4B.BF16-mmproj.gguf").exists()
    names = [x["filename"] for x in man["text_only_ggufs"]]
    assert names == ["Qwen3.5-4B.Q4_K_M.gguf", "Qwen3.5-4B.Q8_0.gguf"]
    assert all(len(x["sha256"]) == 64 and x["bytes"] > 0 for x in man["text_only_ggufs"])

    # Unsloth sibling f"{out_dir}_gguf" suffix handling
    sib_base = tmp_path / "unsloth_out"
    sib_base.mkdir()
    sib_gguf = Path(f"{sib_base}_gguf")
    sib_gguf.mkdir()
    (sib_gguf / "model.Q6_K.gguf").write_bytes(b"q6-weights")
    (sib_gguf / "model-mmproj.gguf").write_bytes(b"sib-mmproj")
    man_sib = EG.strip_mmproj_and_manifest(sib_base, adapter="runs/cp5/s75")
    assert man_sib["removed_mmproj_files"] == ["model-mmproj.gguf"]
    assert not (sib_gguf / "model-mmproj.gguf").exists()
    assert [x["filename"] for x in man_sib["text_only_ggufs"]] == ["unsloth_out_gguf/model.Q6_K.gguf"]

    # Empty output directories must raise instead of writing text_only_ggufs: []
    empty_dir = tmp_path / "empty_export"
    empty_dir.mkdir()
    try:
        EG.strip_mmproj_and_manifest(empty_dir, adapter="runs/cp5/empty")
        raise AssertionError("Expected FileNotFoundError when zero .gguf files exist")
    except FileNotFoundError:
        pass


def test_merge_adapter_16bit_blocks_sealed_gold(tmp_path: Path):
    try:
        EV.merge_adapter_16bit("data/gold/fake_adapter", tmp_path / "out")
        raise AssertionError("Expected sealed-gold guard on merge_adapter_16bit")
    except ValueError:
        pass
    try:
        EV.main(["--merge-16bit-to", str(tmp_path / "out"), "--merge-only"])
        raise AssertionError("Expected ValueError when --adapter omitted")
    except ValueError as exc:
        assert "--adapter" in str(exc)


def test_grader_handles_arrow_padded_gold_nones():
    from genohalt import grader as G
    item = {
        "variant_passport": {"rsid": "rs1", "forward_alleles": ["A", "G"], "palindromic": False},
        "source_packet": {"passages": [], "tables": []},
        "gold": {
            "verdict": "NOT_ENOUGH_INFO",
            "defect_codes": [],
            "critical_prose_spans": [],
            "critical_table_cells": [],
            "audit_targets": {"point_estimate": None, "ci_low": None, "ci_high": None},
            "strand_target": {"orientation_status": None, "mapped_forward_allele": None},
        },
    }
    comp = json.dumps({
        "verdict": "NOT_ENOUGH_INFO",
        "defect_codes": [],
        "strand_resolution": {"paper_effect_allele": None, "mapped_forward_allele": None, "orientation_status": "NOT_STATED"},
        "extracted_numbers": {"point_estimate": None},
        "evidence_spans": [],
        "rationale": "Absent from clean packet.",
    })
    br = G.grade_completion(comp, item)
    assert br.parse_error is None
    assert br.r_verdict == 1.0
    assert br.r_audit_fields is None
    assert br.r_format == C.R_FORMAT_BONUS
    assert abs(br.total - (1.0 + C.R_FORMAT_BONUS)) < 1e-9


def test_stage5b_base_model_guard_and_lineage(tmp_path: Path):
    merged_sft = tmp_path / "sft_v032_merged_16bit"
    merged_sft.mkdir()
    (merged_sft / "genohalt_lineage.json").write_text(
        json.dumps({"stage": "5A_merged_16bit", "base_model": CFG.BASE_MODEL})
    )
    wrong_base = tmp_path / "other_merged"
    wrong_base.mkdir()
    unmerged = tmp_path / "unmerged_lora"
    unmerged.mkdir()
    (unmerged / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": CFG.BASE_MODEL}))

    # validate_grpo_base_model: Option (a) guards
    got_base, got_sft = CFG.validate_grpo_base_model(str(merged_sft), fresh_lora=True, sft_adapter=None)
    assert got_base == str(merged_sft.resolve()) and got_sft is None
    for bad_kwargs in (
        {"base_model": CFG.BASE_MODEL, "fresh_lora": True, "sft_adapter": None},
        {"base_model": str(merged_sft), "fresh_lora": True, "sft_adapter": str(unmerged)},
        {"base_model": str(unmerged), "fresh_lora": True, "sft_adapter": None},
        {"base_model": str(tmp_path / "missing_dir"), "fresh_lora": True, "sft_adapter": None},
        {"base_model": CFG.BASE_MODEL, "fresh_lora": False, "sft_adapter": None},
    ):
        try:
            CFG.validate_grpo_base_model(**bad_kwargs)
            raise AssertionError(f"Expected failure for {bad_kwargs}")
        except (ValueError, FileNotFoundError):
            pass

    bad_lineage = tmp_path / "bad_lineage"
    bad_lineage.mkdir()
    (bad_lineage / "genohalt_lineage.json").write_text(json.dumps({"stage": "wrong"}))
    try:
        CFG.validate_grpo_base_model(str(bad_lineage), fresh_lora=True, sft_adapter=None)
        raise AssertionError("Expected ValueError on unexpected genohalt_lineage.json stage")
    except ValueError:
        pass

    # Simulate Stage 5B grpo_qwen35_4b/hf_ckpts/checkpoint-100 + grpo-manifest.json
    grpo_dir = tmp_path / "grpo_qwen35_4b"
    ckpt_dir = grpo_dir / "hf_ckpts" / "checkpoint-100"
    ckpt_dir.mkdir(parents=True)
    (grpo_dir / "grpo-manifest.json").write_text(
        json.dumps({
            "stage": "5B_grpo_rlvr",
            "fresh_lora": True,
            "base_model_path": str(merged_sft.resolve()),
        })
    )
    (ckpt_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(merged_sft.resolve())})
    )

    # Matching explicit --base-model passes
    assert CFG.verify_adapter_base_lineage(ckpt_dir, str(merged_sft)) == str(merged_sft.resolve())
    # Default raw Qwen/Qwen3.5-4B is REFUSED (never silently fall back!)
    for bad_base in (CFG.BASE_MODEL, str(wrong_base), str(tmp_path / "nonexistent")):
        try:
            CFG.verify_adapter_base_lineage(ckpt_dir, bad_base)
            raise AssertionError(f"Expected lineage rejection for {bad_base}")
        except (ValueError, FileNotFoundError):
            pass

    # Conflict between adapter_config.json and grpo-manifest.json is REFUSED
    (ckpt_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(wrong_base.resolve())})
    )
    try:
        CFG.verify_adapter_base_lineage(ckpt_dir, str(merged_sft))
        raise AssertionError("Expected conflict rejection")
    except ValueError as exc:
        assert "conflict" in str(exc).lower()

    # Legacy adapter (raw base) passes default, rejects mismatched custom base
    legacy_dir = tmp_path / "legacy_ckpt"
    legacy_dir.mkdir()
    (legacy_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": CFG.BASE_MODEL})
    )
    assert CFG.verify_adapter_base_lineage(legacy_dir, CFG.BASE_MODEL) == CFG.BASE_MODEL
    try:
        CFG.verify_adapter_base_lineage(legacy_dir, str(merged_sft))
        raise AssertionError("Expected mismatch rejection on legacy adapter")
    except ValueError:
        pass


if __name__ == "__main__":
    import inspect
    with tempfile.TemporaryDirectory() as td:
        for name, fn in sorted(globals().items()):
            if name.startswith("test_") and callable(fn):
                if "tmp_path" in inspect.signature(fn).parameters:
                    fn(Path(td))
                else:
                    fn()
    print("test_cp5_train: all checks passed")
