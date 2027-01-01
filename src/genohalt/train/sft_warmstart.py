"""Checkpoint 5 Stage 5A: SFT warm-start on Qwen/Qwen3.5-4B (bf16 LoRA, packing=False).

Trains strictly on data/train/sft_warmstart_v0.3.1.jsonl with explicit response-only loss
masking on Qwen3.5's '<|im_start|>assistant\\n' boundary, zero truncation at 6144 tokens,
all 12 text-only LoRA projections (0 visual.*), and saves epoch-1 and epoch-2 adapters.

Run on GPU (Colab A100/G4):
  PYTHONPATH=src python3 -m genohalt.train.sft_warmstart \
    --train-file data/train/sft_warmstart_v0.3.1.jsonl \
    --out-dir runs/cp5/sft_qwen35_4b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from .config import (
    BASE_MODEL,
    EXPECTED_QWEN35_4B_ADAPTED_COUNTS,
    IM_END,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    MAX_SEQ_LENGTH,
    TEXT_ONLY_LORA_TARGETS,
    assert_no_sealed_gold_path,
    assert_packing_disabled,
    assert_text_only_lora,
    tokenize_response_only,
)


def prepare_sft_examples(
    train_file: Path,
    encode_fn: Callable[[str], Sequence[int]],
    *,
    max_seq_length: int = MAX_SEQ_LENGTH,
    allow_sealed_gold_final_eval: bool = False,
) -> tuple[list[dict[str, list[int]]], dict[str, Any]]:
    """Load SFT JSONL and apply response-only masking; raises if any row would truncate."""
    safe_path = assert_no_sealed_gold_path(
        train_file, allow_sealed_gold_final_eval=allow_sealed_gold_final_eval
    )
    rows = [json.loads(line) for line in safe_path.read_text().splitlines() if line.strip()]
    examples: list[dict[str, list[int]]] = []
    truncated = 0
    lengths: list[int] = []
    resp_lengths: list[int] = []
    for row in rows:
        msgs = row["messages"]
        if not msgs or msgs[-1]["role"] != "assistant":
            raise ValueError(f"SFT row {row.get('item_id')} must end with assistant message")
        if row.get("enable_thinking") is not True:
            raise ValueError(f"SFT row {row.get('item_id')} must have enable_thinking=True")
        ex = tokenize_response_only(
            msgs[:-1],
            msgs[-1]["content"],
            encode_fn,
            max_length=max_seq_length,
            im_end=IM_END,
        )
        if ex is None:
            truncated += 1
            continue
        examples.append(ex)
        lengths.append(len(ex["input_ids"]))
        resp_lengths.append(sum(1 for x in ex["labels"] if x != -100))
    if truncated > 0:
        raise ValueError(
            f"Zero-truncation invariant violated: {truncated}/{len(rows)} SFT rows exceeded max_seq_length={max_seq_length}"
        )
    s_len = sorted(lengths)
    r_len = sorted(resp_lengths)
    stats = {
        "rows_in": len(rows),
        "rows_kept": len(examples),
        "rows_truncated": truncated,
        "total_tokens": {"min": s_len[0], "p50": s_len[len(s_len) // 2], "max": s_len[-1]} if s_len else {},
        "resp_tokens": {"min": r_len[0], "p50": r_len[len(r_len) // 2], "max": r_len[-1]} if r_len else {},
    }
    return examples, stats


def make_pad_collator(pad_token_id: int) -> Callable[[Sequence[dict[str, list[int]]]], dict[str, Any]]:
    """Pad batch tensors without overwriting response-only -100 labels."""
    def _collate(features: Sequence[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        input_ids = []
        attention_mask = []
        labels = []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_token_id] * pad)
            attention_mask.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CP5 Stage 5A: Qwen3.5-4B bf16 LoRA SFT warm-start")
    ap.add_argument("--train-file", default="data/train/sft_warmstart_v0.3.1.jsonl")
    ap.add_argument("--out-dir", default="runs/cp5/sft_qwen35_4b")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20270411)
    ap.add_argument("--lora-r", type=int, default=LORA_R)
    ap.add_argument("--lora-alpha", type=int, default=LORA_ALPHA)
    ap.add_argument("--packing", action="store_true", help="Forbidden on DeltaNet (kept solely to hard-fail if passed)")
    args = ap.parse_args(argv)

    # Hard guardrails before importing heavy GPU stack
    assert_packing_disabled(args.packing)
    train_path = assert_no_sealed_gold_path(args.train_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from unsloth import FastModel  # noqa: I001 — must precede transformers/trl/peft
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments

    model, tokenizer = FastModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    encode_fn = lambda s: tok.encode(s, add_special_tokens=False)

    examples, tok_stats = prepare_sft_examples(train_path, encode_fn, max_seq_length=args.max_seq_length)
    ds = Dataset.from_list(examples)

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
    lora_audit = assert_text_only_lora(
        model,
        expected_counts=EXPECTED_QWEN35_4B_ADAPTED_COUNTS if args.base_model == BASE_MODEL else None,
    )

    saved_epochs: list[str] = []

    class _SaveEpochAdapterCallback(TrainerCallback):
        def on_epoch_end(self, _args: Any, state: Any, _control: Any, model: Any = None, **_kw: Any) -> None:
            ep = max(1, int(round(state.epoch or 0)))
            ep_dir = out_dir / f"epoch-{ep}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ep_dir))
            tok.save_pretrained(str(ep_dir))
            saved_epochs.append(str(ep_dir))
            print(f"[sft] saved epoch-{ep} adapter -> {ep_dir}", flush=True)

    total_opt_steps = max(1, (len(examples) + args.batch_size * args.grad_accum - 1) // (args.batch_size * args.grad_accum)) * args.epochs
    warmup_steps = max(1, round(0.05 * total_opt_steps))
    train_args = TrainingArguments(
        output_dir=str(out_dir / "hf_ckpts"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=True,
        fp16=False,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=args.epochs,
        remove_unused_columns=False,
        seed=args.seed,
        report_to="none",
        dataloader_pin_memory=True,
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ds,
        data_collator=make_pad_collator(pad_id),
        callbacks=[_SaveEpochAdapterCallback()],
    )
    result = trainer.train()
    manifest = {
        "stage": "5A_sft_warmstart",
        "base_model": args.base_model,
        "train_file": str(train_path),
        "packing": False,
        "max_seq_length": args.max_seq_length,
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_targets": list(TEXT_ONLY_LORA_TARGETS),
        "lora_audit": lora_audit,
        "token_stats": tok_stats,
        "saved_epochs": saved_epochs,
        "train_loss": float(result.training_loss),
    }
    (out_dir / "sft-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
