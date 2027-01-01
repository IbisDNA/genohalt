"""Checkpoint 5 Stage 5B: GRPO RLVR training on Qwen3.5-4B.

Preferred v0.3.2 mode (Option a — true KL regularization against SFT):
  Load the merged 16-bit Stage 5A SFT checkpoint via --base-model with --fresh-lora,
  attach a fresh 12-target text-only LoRA (r=16, lora_alpha=32, 0 visual.*), and run
  DAPO with --beta 0.02 so disable_adapter() computes KL strictly against the SFT base
  (kl ≈ 0.0 at step 0, not 0.65 against raw base).

Legacy v0.3.1 mode (still supported):
  Pass --sft-adapter <epoch-2_dir> with --beta 0.0.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

from .config import (
    BASE_MODEL,
    EXPECTED_QWEN35_4B_ADAPTED_COUNTS,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    MAX_SEQ_LENGTH,
    TEXT_ONLY_LORA_TARGETS,
    assert_no_sealed_gold_path,
    assert_text_only_lora,
    build_safe_trl_reward_funcs,
    format_qwen35_prompt_prefix,
    validate_grpo_base_model,
)

REQUIRED_TRL_COLUMNS = frozenset({"prompt", "variant_passport", "source_packet", "gold"})
MTP_SPECULATIVE_CONFIG = '{"method":"mtp","num_speculative_tokens":3}'


def load_trl_rows(
    train_file: Path,
    *,
    allow_sealed_gold_final_eval: bool = False,
) -> list[dict[str, Any]]:
    safe_path = assert_no_sealed_gold_path(
        train_file, allow_sealed_gold_final_eval=allow_sealed_gold_final_eval
    )
    rows = [json.loads(line) for line in safe_path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty TRL dataset: {safe_path}")
    for i, r in enumerate(rows):
        missing = REQUIRED_TRL_COLUMNS - set(r.keys())
        if missing:
            raise ValueError(f"TRL row {i} missing top-level columns: {sorted(missing)}")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CP5 Stage 5B: GRPO RLVR on Qwen3.5-4B")
    ap.add_argument("--sft-adapter", default=None, help="Legacy mode: Stage 5A SFT LoRA adapter dir")
    ap.add_argument("--base-model", default=BASE_MODEL, help="Merged 16-bit SFT dir (with --fresh-lora) or raw base")
    ap.add_argument("--fresh-lora", action="store_true", help="Attach a fresh 12-target text-only LoRA on merged SFT --base-model")
    ap.add_argument("--train-file", default="data/train/train_v0.3.2_trl.jsonl")
    ap.add_argument("--out-dir", default="runs/cp5_v032/grpo_qwen35_4b")
    ap.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH)
    ap.add_argument("--max-completion-length", type=int, default=768)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--per-device-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--loss-type", default="dapo", choices=("dapo", "dr_grpo", "grpo", "bnpo"))
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--kl-sanity-max", type=float, default=0.10, help="Warn/fail if step-1 KL exceeds this on --fresh-lora")
    ap.add_argument("--lora-r", type=int, default=LORA_R)
    ap.add_argument("--lora-alpha", type=int, default=LORA_ALPHA)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20270411)
    ap.add_argument("--resume-from-checkpoint", default=None)
    vllm_grp = ap.add_mutually_exclusive_group()
    vllm_grp.add_argument("--use-vllm", dest="use_vllm", action="store_true", default=False)
    vllm_grp.add_argument("--no-vllm", dest="use_vllm", action="store_false")
    args = ap.parse_args(argv)

    train_path = assert_no_sealed_gold_path(args.train_file)
    base_model_path, sft_dir_str = validate_grpo_base_model(
        args.base_model, fresh_lora=args.fresh_lora, sft_adapter=args.sft_adapter
    )
    if sft_dir_str is not None and not Path(sft_dir_str).exists():
        raise FileNotFoundError(f"SFT adapter not found: {sft_dir_str}")
    if args.fresh_lora:
        assert_no_sealed_gold_path(base_model_path)

    resume_ckpt: str | None = None
    if args.resume_from_checkpoint:
        rc = assert_no_sealed_gold_path(args.resume_from_checkpoint)
        if not rc.is_dir():
            raise FileNotFoundError(f"Resume checkpoint directory not found: {rc}")
        resume_ckpt = str(rc)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.use_vllm:
        os.environ.setdefault("UNSLOTH_VLLM_SPECULATIVE_CONFIG", MTP_SPECULATIVE_CONFIG)

    from unsloth import FastModel  # noqa: I001 — must precede transformers/trl/peft
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    rows = load_trl_rows(train_path)
    # Pre-render prompt strings identically to Stage 5A SFT (<|im_start|>assistant\n) so TRL does NOT
    # inject Qwen3.5's chat-template trailing '<think>\n' (which causes missing open-tag -1.0 penalties).
    rendered_rows = []
    for r in rows:
        rr = dict(r)
        if isinstance(r["prompt"], list):
            rr["prompt"] = format_qwen35_prompt_prefix(r["prompt"])
        rendered_rows.append(rr)
    ds = Dataset.from_list(rendered_rows)

    if args.fresh_lora:
        model, tokenizer = FastModel.from_pretrained(
            model_name=base_model_path,
            max_seq_length=args.max_seq_length,
            dtype=torch.bfloat16,
            load_in_4bit=False,
            fast_inference=args.use_vllm,
            max_lora_rank=args.lora_r,
        )
        model = FastModel.get_peft_model(
            model,
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=LORA_DROPOUT,
            target_modules=list(TEXT_ONLY_LORA_TARGETS),
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
        )
    else:
        assert sft_dir_str is not None
        model, tokenizer = FastModel.from_pretrained(
            model_name=sft_dir_str,
            max_seq_length=args.max_seq_length,
            dtype=torch.bfloat16,
            load_in_4bit=False,
            fast_inference=args.use_vllm,
            max_lora_rank=args.lora_r,
        )
        for pname, param in model.named_parameters():
            if "lora_" in pname and "visual" not in pname.split("."):
                param.requires_grad = True
            elif "visual" in pname.split("."):
                param.requires_grad = False

    tok = getattr(tokenizer, "tokenizer", tokenizer)
    FastModel.for_training(model)
    lora_audit = assert_text_only_lora(
        model,
        expected_counts=EXPECTED_QWEN35_4B_ADAPTED_COUNTS,
    )

    reward_funcs = build_safe_trl_reward_funcs()
    _seen_calls = [0]
    _orig_rf0 = reward_funcs[0]

    def _r_format_logged(prompts: Any, completions: Any, completion_ids: Any = None, **kwargs: Any) -> Any:
        vals = _orig_rf0(prompts, completions, completion_ids=completion_ids, **kwargs)
        if _seen_calls[0] < 2 and completions:
            _seen_calls[0] += 1
            c0 = str(completions[0][-1]["content"]) if isinstance(completions[0], list) else str(completions[0])
            print(
                f"[grpo-diag call={_seen_calls[0]}] r_format={vals} "
                f"head={c0[:90]!r} tail={c0[-90:]!r}",
                flush=True,
            )
        return vals

    _r_format_logged.__name__ = "r_format"
    reward_funcs[0] = _r_format_logged

    class _Step0KLSanityCallback(TrainerCallback):
        def __init__(self) -> None:
            self.checked = False

        def on_log(self, _args: Any, state: Any, _control: Any, logs: dict[str, Any] | None = None, **_kw: Any) -> None:
            if self.checked or resume_ckpt is not None or not logs or "kl" not in logs:
                return
            self.checked = True
            kl_val = float(logs["kl"])
            print(f"[grpo-kl-check] step={state.global_step} kl={kl_val:.6f} beta={args.beta} fresh_lora={args.fresh_lora}", flush=True)
            if args.fresh_lora and args.beta > 0.0 and (not math.isfinite(kl_val) or kl_val > args.kl_sanity_max):
                raise RuntimeError(
                    f"Step-0 KL sanity check FAILED: kl={kl_val:.6f} > {args.kl_sanity_max:.6f} "
                    f"(disable_adapter() may not match merged SFT base {base_model_path!r})!"
                )

    lineage_mode = "merged_sft_fresh_lora" if args.fresh_lora else "legacy_continue_sft_lora"
    grpo_args = GRPOConfig(
        output_dir=str(out_dir / "hf_ckpts"),
        learning_rate=args.lr,
        loss_type=args.loss_type,
        beta=args.beta,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        mask_truncated_completions=True,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        use_vllm=args.use_vllm,
        bf16=True,
        fp16=False,
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=8,
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=ds,
        callbacks=[_Step0KLSanityCallback()],
    )
    # Write manifest lineage BEFORE training starts so early checkpoint-* evals inherit lineage checks!
    manifest_path = out_dir / "grpo-manifest.json"
    manifest: dict[str, Any] = {
        "stage": "5B_grpo_rlvr",
        "lineage_mode": lineage_mode,
        "fresh_lora": bool(args.fresh_lora),
        "base_model": args.base_model,
        "base_model_path": base_model_path,
        "sft_adapter": sft_dir_str,
        "train_file": str(train_path),
        "rows": len(rows),
        "use_vllm": args.use_vllm,
        "mtp_speculative_config": os.environ.get("UNSLOTH_VLLM_SPECULATIVE_CONFIG") if args.use_vllm else None,
        "mask_truncated_completions": True,
        "max_completion_length": args.max_completion_length,
        "num_generations": args.num_generations,
        "max_steps": args.max_steps,
        "save_steps": args.save_steps,
        "resumed_from": resume_ckpt,
        "lr": args.lr,
        "loss_type": args.loss_type,
        "beta": args.beta,
        "temperature": args.temperature,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_audit": lora_audit,
        "status": "running",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    res = trainer.train(resume_from_checkpoint=resume_ckpt)
    final_dir = out_dir / "final_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))

    manifest["status"] = "completed"
    manifest["final_adapter"] = str(final_dir)
    manifest["train_loss"] = float(res.training_loss)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
