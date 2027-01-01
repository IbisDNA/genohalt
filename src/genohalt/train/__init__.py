"""Checkpoint 5 local-prep training, validation, and GGUF export package (0 CU offline)."""

from .config import (
    BASE_MODEL,
    EXPECTED_QWEN35_4B_ADAPTED_COUNTS,
    LINEAR_ATTN_TARGETS,
    LORA_ALPHA,
    LORA_R,
    MAX_SEQ_LENGTH,
    MLP_TARGETS,
    SELF_ATTN_TARGETS,
    TEXT_ONLY_LORA_TARGETS,
    assert_no_sealed_gold_path,
    assert_packing_disabled,
    assert_text_only_lora,
    build_safe_trl_reward_funcs,
    tokenize_response_only,
)

__all__ = [
    "BASE_MODEL",
    "EXPECTED_QWEN35_4B_ADAPTED_COUNTS",
    "LINEAR_ATTN_TARGETS",
    "LORA_ALPHA",
    "LORA_R",
    "MAX_SEQ_LENGTH",
    "MLP_TARGETS",
    "SELF_ATTN_TARGETS",
    "TEXT_ONLY_LORA_TARGETS",
    "assert_no_sealed_gold_path",
    "assert_packing_disabled",
    "assert_text_only_lora",
    "build_safe_trl_reward_funcs",
    "tokenize_response_only",
]
