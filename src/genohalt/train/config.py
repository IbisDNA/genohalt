"""Shared Checkpoint 5 constants, LoRA/packing/gold guardrails, and response-only masking."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..contracts import R_FORMAT_PENALTY
from ..grader import make_trl_reward_funcs

BASE_MODEL = "Qwen/Qwen3.5-4B"
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.0
MAX_SEQ_LENGTH = 6144
IM_END = "<|im_end|>"

LINEAR_ATTN_TARGETS: tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
)
SELF_ATTN_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
TEXT_ONLY_LORA_TARGETS: tuple[str, ...] = LINEAR_ATTN_TARGETS + SELF_ATTN_TARGETS + MLP_TARGETS

# Exact adapted module counts verified on Qwen/Qwen3.5-4B (24 GatedDeltaNet + 8 full-attn + 32 MLP).
EXPECTED_QWEN35_4B_ADAPTED_COUNTS: dict[str, int] = {
    "linear_attn": 120,  # 24 layers * 5 projections
    "self_attn": 32,     # 8 layers * 4 projections
    "mlp": 96,           # 32 layers * 3 projections
    "visual": 0,
}

_SEALED_MARKERS = (
    "data/gold",
    "gold_v0",
    "gold_v0.3",
    "gold_v0.4",
    "double_code_60_key",
    "double_code_60_v04_key",
    "double_code_60_v04b_key",
    "double_code_60_v04c_key",
    "double_code_60_v04d_key",
)


def assert_no_sealed_gold_path(
    path: str | Path,
    *,
    allow_sealed_gold_final_eval: bool = False,
) -> Path:
    """Refuse to open sealed gold test or double-coding key paths during CP5 tuning/training."""
    resolved = Path(path).resolve()
    norm = str(resolved).replace("\\", "/").lower()
    raw_norm = str(path).replace("\\", "/").lower()
    if not allow_sealed_gold_final_eval:
        for marker in _SEALED_MARKERS:
            if marker in norm or marker in raw_norm:
                raise ValueError(
                    f"Refusing to access sealed gold path {path!r} ({resolved}); "
                    "use data/val/val_v0.3.1.jsonl or pass --allow-sealed-gold-final-eval for final eval only."
                )
    return resolved


def assert_packing_disabled(packing: bool) -> None:
    """DeltaNet recurrent state leaks across unrelated packed sequences — lock packing=False."""
    if packing:
        raise ValueError(
            "packing=True is forbidden on Qwen3.5 hybrid GatedDeltaNet models; "
            "sequence packing leaks recurrent state across unrelated papers. Set packing=False."
        )


def assert_text_only_lora(
    model: Any,
    *,
    expected_counts: Mapping[str, int] | None = EXPECTED_QWEN35_4B_ADAPTED_COUNTS,
) -> dict[str, Any]:
    """Hard-assert all 12 text-only LoRA projection families are adapted and 0 visual.* params train."""
    group_modules: dict[str, set[str]] = {
        "linear_attn": set(),
        "self_attn": set(),
        "mlp": set(),
        "visual": set(),
    }
    proj_hits: dict[str, int] = {t: 0 for t in TEXT_ONLY_LORA_TARGETS}
    visual_trainable = 0

    for name, param in model.named_parameters():
        if not getattr(param, "requires_grad", False):
            continue
        if "visual" in name.split(".") or ".visual." in name or name.startswith("visual."):
            visual_trainable += 1
            group_modules["visual"].add(name)
            continue
        # Deduplicate LoRA adapter pair (lora_A / lora_B) to one adapted module prefix.
        mod_prefix = name
        for marker in (".lora_A.", ".lora_B.", ".lora_magnitude_vector"):
            if marker in mod_prefix:
                mod_prefix = mod_prefix.split(marker, 1)[0]
                break
        parts = mod_prefix.split(".")
        leaf = parts[-1]
        if leaf in proj_hits:
            proj_hits[leaf] += 1
        if "linear_attn" in parts:
            group_modules["linear_attn"].add(mod_prefix)
        elif "self_attn" in parts:
            group_modules["self_attn"].add(mod_prefix)
        elif "mlp" in parts:
            group_modules["mlp"].add(mod_prefix)

    counts = {k: len(v) for k, v in group_modules.items()}
    if visual_trainable > 0 or counts["visual"] > 0:
        raise AssertionError(f"Expected 0 trainable visual.* parameters, found {visual_trainable}")

    missing_projs = [p for p, cnt in proj_hits.items() if cnt == 0]
    if missing_projs:
        raise AssertionError(f"Missing trainable LoRA adapters on text projections: {missing_projs}")

    if expected_counts is not None:
        for grp, exp in expected_counts.items():
            got = counts.get(grp, 0)
            if got != exp:
                raise AssertionError(
                    f"LoRA adapted module count mismatch for {grp!r}: got {got}, expected {exp} (all={counts})"
                )

    return {"group_module_counts": counts, "projection_trainable_tensors": proj_hits}


def format_qwen35_prompt_prefix(messages: Sequence[Mapping[str, str]], *, im_end: str = IM_END) -> str:
    """Format Qwen3.5 system/user prompt ending exactly at '<|im_start|>assistant\\n'."""
    parts: list[str] = []
    for msg in messages:
        role = str(msg["role"])
        if role == "assistant":
            break
        parts.append(f"<|im_start|>{role}\n{msg['content']}{im_end}\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def tokenize_response_only(
    messages: Sequence[Mapping[str, str]],
    assistant_text: str,
    encode_fn: Callable[[str], Sequence[int]],
    *,
    max_length: int = MAX_SEQ_LENGTH,
    im_end: str = IM_END,
) -> dict[str, list[int]] | None:
    """Tokenize prompt + assistant with -100 on all prompt tokens through '<|im_start|>assistant\\n'.

    Returns None if len(input_ids) > max_length (enforces zero-truncation invariant).
    """
    prompt_str = format_qwen35_prompt_prefix(messages, im_end=im_end)
    resp_str = f"{assistant_text}{im_end}\n"
    p_ids = list(encode_fn(prompt_str))
    r_ids = list(encode_fn(resp_str))
    if len(p_ids) + len(r_ids) > max_length:
        return None
    return {
        "input_ids": p_ids + r_ids,
        "labels": [-100] * len(p_ids) + r_ids,
        "attention_mask": [1] * (len(p_ids) + len(r_ids)),
    }


def build_safe_trl_reward_funcs() -> list[Callable[..., list[float | None]]]:
    """Wrap genohalt.grader.make_trl_reward_funcs() with NaN/Inf guards for GRPO stability."""
    raw_funcs = make_trl_reward_funcs()
    wrapped: list[Callable[..., list[float | None]]] = []
    for idx, fn in enumerate(raw_funcs):
        is_primary = idx in (0, 1)  # r_format, r_verdict

        def _make_guard(target: Callable[..., list[float | None]], primary: bool) -> Callable[..., list[float | None]]:
            def _guarded(prompts: Any, completions: Sequence[Any], completion_ids: Any = None, **kwargs: Any) -> list[float | None]:
                vals = target(prompts, completions, completion_ids=completion_ids, **kwargs)
                out: list[float | None] = []
                for v in vals:
                    if v is None:
                        out.append(None)
                    elif not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                        out.append(R_FORMAT_PENALTY if primary else 0.0)
                    else:
                        out.append(float(v))
                return out

            _guarded.__name__ = getattr(target, "__name__", "reward_fn")
            return _guarded

        wrapped.append(_make_guard(fn, is_primary))
    return wrapped


def read_adapter_base_model(adapter_dir: str | Path) -> str | None:
    """Return base_model_name_or_path from adapter_config.json if present."""
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    if not cfg_path.is_file():
        return None
    data = json.loads(cfg_path.read_text())
    val = data.get("base_model_name_or_path")
    return str(val) if val else None


def find_grpo_manifest(adapter_dir: str | Path) -> dict[str, Any] | None:
    """Locate grpo-manifest.json in adapter_dir or up to two parent dirs (hf_ckpts/checkpoint-*)."""
    p = Path(adapter_dir).resolve()
    for cand_dir in (p, p.parent, p.parent.parent):
        mp = cand_dir / "grpo-manifest.json"
        if mp.is_file():
            return json.loads(mp.read_text())
    return None


def _norm_base_id(base_model: str) -> str:
    p = Path(base_model)
    if p.exists() or base_model.startswith(("/", "./", "../")):
        return str(p.resolve())
    return base_model.strip()


def verify_adapter_base_lineage(
    adapter_dir: str | Path,
    requested_base_model: str,
    *,
    default_base_model: str = BASE_MODEL,
) -> str:
    """Guard against silently merging a fresh-LoRA Stage 5B adapter onto raw Qwen/Qwen3.5-4B.

    Checks adapter_config.json and any ancestor grpo-manifest.json. If the adapter was trained
    on a merged 16-bit SFT base (or any base != default_base_model), requires --base-model
    to be passed explicitly, to exist on disk (when local), and to match the recorded base path.
    """
    ad = Path(adapter_dir)
    adapter_base = read_adapter_base_model(ad)
    manifest = find_grpo_manifest(ad)

    expected_base: str | None = None
    requires_custom_base = False
    if manifest and (manifest.get("fresh_lora") or (manifest.get("base_model_path") and manifest["base_model_path"] != default_base_model)):
        expected_base = str(manifest.get("base_model_path") or manifest.get("base_model") or "")
        requires_custom_base = True
    if adapter_base and adapter_base != default_base_model:
        if expected_base and _norm_base_id(adapter_base) != _norm_base_id(expected_base):
            raise ValueError(
                f"Adapter lineage conflict for {ad}: adapter_config.json points to {adapter_base!r} "
                f"but grpo-manifest.json records {expected_base!r}."
            )
        expected_base = adapter_base
        requires_custom_base = True

    if requires_custom_base:
        assert expected_base is not None
        if requested_base_model == default_base_model:
            raise ValueError(
                f"Refusing to fall back to raw {default_base_model!r} for adapter {ad}; "
                f"it was trained on merged base {expected_base!r}. Pass --base-model {expected_base} explicitly."
            )
        req_path = Path(requested_base_model)
        if not req_path.exists():
            raise FileNotFoundError(
                f"Requested merged --base-model does not exist: {requested_base_model!r} (expected {expected_base!r})"
            )
        if _norm_base_id(requested_base_model) != _norm_base_id(expected_base):
            raise ValueError(
                f"--base-model mismatch for {ad}: got {requested_base_model!r} ({_norm_base_id(requested_base_model)}), "
                f"expected {expected_base!r} ({_norm_base_id(expected_base)})."
            )
        return str(req_path.resolve())

    # Legacy adapter trained directly on raw BASE_MODEL: reject mismatched custom base too.
    if requested_base_model != default_base_model and adapter_base:
        if _norm_base_id(requested_base_model) != _norm_base_id(adapter_base):
            raise ValueError(
                f"--base-model mismatch for legacy adapter {ad}: got {requested_base_model!r}, "
                f"adapter_config.json expects {adapter_base!r}."
            )
    return requested_base_model


def validate_grpo_base_model(
    base_model: str,
    *,
    fresh_lora: bool,
    sft_adapter: str | None,
    default_base_model: str = BASE_MODEL,
) -> tuple[str, str | None]:
    """Validate Stage 5B Option (a) merged-SFT-base + fresh-LoRA vs legacy --sft-adapter mode."""
    if fresh_lora:
        if sft_adapter:
            raise ValueError("Pass either --fresh-lora (with merged --base-model) OR --sft-adapter (legacy), not both.")
        if base_model == default_base_model:
            raise ValueError(
                f"Refusing --fresh-lora GRPO on raw {default_base_model!r}; pass the merged 16-bit SFT dir via --base-model."
            )
        bp = Path(base_model)
        if not bp.is_dir():
            raise FileNotFoundError(f"Merged 16-bit SFT --base-model directory not found: {base_model!r}")
        if (bp / "adapter_config.json").is_file():
            raise ValueError(
                f"--base-model {base_model!r} contains adapter_config.json (unmerged LoRA); merge SFT to 16-bit first."
            )
        lineage_p = bp / "genohalt_lineage.json"
        if lineage_p.is_file():
            lin = json.loads(lineage_p.read_text())
            if lin.get("stage") != "5A_merged_16bit":
                raise ValueError(f"Unexpected genohalt_lineage.json stage in {bp}: {lin!r}")
        return str(bp.resolve()), None

    if not sft_adapter:
        raise ValueError("Stage 5B requires either --fresh-lora --base-model <merged_sft_dir> or --sft-adapter <dir>.")
    return base_model, str(assert_no_sealed_gold_path(sft_adapter))
