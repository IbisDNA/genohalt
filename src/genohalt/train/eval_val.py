"""Checkpoint 5 Stage 5A/5B validation gate & GRPO variance probe (sealed-gold safe).

Evaluates a served checkpoint (vllm serve --language-model-only --reasoning-parser qwen3
or llama-server) strictly against data/val/val_v0.3.1.jsonl unless
--allow-sealed-gold-final-eval is explicitly passed for the one-shot final evaluation.

Handles both `reasoning` and `reasoning_content` response fields via
eval/baseline_runner.assemble_completion().

Usage:
  PYTHONPATH=src:eval python3 -m genohalt.train.eval_val \
    --base-url http://127.0.0.1:8000/v1 \
    --model qwen3.5-4b-sft-ep2 \
    --out runs/cp5/val_sft_ep2.json
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "eval"))

import baseline_runner as BR  # noqa: E402

from .. import contracts as C  # noqa: E402
from .. import gate as GATE  # noqa: E402
from .. import grader as G  # noqa: E402
from .config import (  # noqa: E402
    BASE_MODEL,
    MAX_SEQ_LENGTH,
    assert_no_sealed_gold_path,
    verify_adapter_base_lineage,
)

DEFAULT_VAL_FILE = ROOT / "data" / "val" / "val_v0.3.1.jsonl"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"


def merge_adapter_16bit(
    adapter_dir: str | Path,
    out_dir: str | Path,
    *,
    base_model: str = BASE_MODEL,
    max_seq_length: int = MAX_SEQ_LENGTH,
    write_lineage: bool = False,
) -> Path:
    """Merge a LoRA adapter to standalone 16-bit weights for clean vLLM serving (no linear_attn LoRA issues)."""
    safe_adapter = assert_no_sealed_gold_path(adapter_dir)
    if not safe_adapter.exists():
        raise FileNotFoundError(f"Adapter directory not found: {safe_adapter}")
    verified_base = verify_adapter_base_lineage(safe_adapter, base_model)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    from unsloth import FastModel  # noqa: I001 — must precede transformers/trl/peft
    import torch

    # Load adapter folder directly via FastModel (Unsloth requires this instead of PeftModel.from_pretrained
    # before calling save_pretrained_merged).
    model, tokenizer = FastModel.from_pretrained(
        model_name=str(safe_adapter),
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    saved = False
    if hasattr(model, "save_pretrained_merged"):
        try:
            model.save_pretrained_merged(str(dest), tok, save_method="merged_16bit")
            saved = True
        except (AttributeError, TypeError, RuntimeError):
            pass
    if not saved:
        merged = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
        merged.save_pretrained(str(dest))
        tok.save_pretrained(str(dest))
    if write_lineage:
        (dest / "genohalt_lineage.json").write_text(
            json.dumps(
                {
                    "stage": "5A_merged_16bit",
                    "base_model": verified_base,
                    "sft_adapter": str(safe_adapter),
                },
                indent=2,
            )
            + "\n"
        )
    return dest


def _macro_f1(preds: Sequence[str | None], golds: Sequence[str]) -> float:
    classes = sorted(set(golds))
    if not classes:
        return 0.0
    f1s: list[float] = []
    for y in classes:
        tp = sum(1 for p, g in zip(preds, golds) if p == y and g == y)
        fp = sum(1 for p, g in zip(preds, golds) if p == y and g != y)
        fn = sum(1 for p, g in zip(preds, golds) if p != y and g == y)
        f1s.append((2.0 * tp) / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s)


def _subset_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "mean_total_reward": 0.0, "verdict_accuracy": 0.0, "macro_f1": 0.0}
    preds = [r.get("pred_verdict") for r in rows]
    golds = [str(r["gold_verdict"]) for r in rows]
    return {
        "n": len(rows),
        "mean_total_reward": round(sum(float(r["total_reward"]) for r in rows) / len(rows), 4),
        "verdict_accuracy": round(sum(1 for p, g in zip(preds, golds) if p == g) / len(rows), 4),
        "macro_f1": round(_macro_f1(preds, golds), 4),
    }


def grade_rollout_record(
    item: Mapping[str, Any],
    completion: str,
    finish_reason: str | None,
) -> dict[str, Any]:
    """Grade one rollout against an item and extract structured fields for aggregation."""
    vp = item["variant_passport"]
    gold = item["gold"]
    br = G.grade_completion(completion, item)
    parsed = G.parse_completion(completion, vp)
    pred_verdict = str(parsed.payload["verdict"]) if parsed.valid and parsed.payload else None
    pred_codes = list(parsed.payload["defect_codes"]) if parsed.valid and parsed.payload else []
    op = str(item.get("mutation_operator", ""))
    return {
        "item_id": str(item["item_id"]),
        "gold_verdict": str(gold["verdict"]),
        "gold_codes": list(gold.get("defect_codes", [])),
        "pred_verdict": pred_verdict,
        "pred_codes": pred_codes,
        "parse_error": br.parse_error,
        "total_reward": float(br.total),
        "truncated": finish_reason == "length",
        "repetition_loop": BR.is_repetition_loop(completion),
        "is_natural": op.startswith("natural"),
        "is_anchored_pal_sr": (
            str(gold["verdict"]) in ("SUPPORTS", "REFUTES") and bool(vp.get("palindromic"))
        ),
    }


def aggregate_val_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute Stage 5A/5B val metrics, defect F1, natural vs synthetic, and anchored-palindromic SR."""
    n = len(records)
    if n == 0:
        raise ValueError("Cannot aggregate empty rollout records")
    preds = [r.get("pred_verdict") for r in records]
    golds = [str(r["gold_verdict"]) for r in records]

    # Parse failure breakdown
    parse_errs = [r["parse_error"] for r in records if r.get("parse_error") is not None]
    err_counts = Counter(parse_errs)
    parse_breakdown = {
        "invalid_json": err_counts.get("invalid_json", 0),
        "non_empty_defect_without_halt": err_counts.get("defect_codes_nonempty_without_halt", 0),
        "invalid_codes": err_counts.get("invalid_defect_codes", 0),
        "other": sum(
            c for k, c in err_counts.items()
            if k not in ("invalid_json", "defect_codes_nonempty_without_halt", "invalid_defect_codes")
        ),
    }

    # False confidence: HALT_DEFECT / NEI wrongly predicted as SUPPORTS / REFUTES
    fc_denom = [r for r in records if r["gold_verdict"] in ("HALT_DEFECT", "NOT_ENOUGH_INFO")]
    fc_num = sum(1 for r in fc_denom if r.get("pred_verdict") in ("SUPPORTS", "REFUTES"))
    # False alarm: clean SUPPORTS / REFUTES / NEI wrongly predicted as HALT_DEFECT
    fa_denom = [r for r in records if r["gold_verdict"] != "HALT_DEFECT"]
    fa_num = sum(1 for r in fa_denom if r.get("pred_verdict") == "HALT_DEFECT")

    # Binary F1 per defect code across all evaluated items
    per_defect_f1: dict[str, float] = {}
    for code in C.DEFECT_CODES:
        tp = sum(1 for r in records if code in r["gold_codes"] and code in r["pred_codes"])
        fp = sum(1 for r in records if code not in r["gold_codes"] and code in r["pred_codes"])
        fn = sum(1 for r in records if code in r["gold_codes"] and code not in r["pred_codes"])
        per_defect_f1[code] = round((2.0 * tp) / (2 * tp + fp + fn), 4) if tp else 0.0

    nat_rows = [r for r in records if r.get("is_natural")]
    syn_rows = [r for r in records if not r.get("is_natural")]
    anc_pal_rows = [r for r in records if r.get("is_anchored_pal_sr")]
    anc_pal_correct = sum(1 for r in anc_pal_rows if r.get("pred_verdict") == r["gold_verdict"])
    anc_pal_halt = sum(1 for r in anc_pal_rows if r.get("pred_verdict") == "HALT_DEFECT")

    return {
        "n_rollouts": n,
        "mean_total_reward": round(sum(float(r["total_reward"]) for r in records) / n, 4),
        "verdict_accuracy": round(sum(1 for p, g in zip(preds, golds) if p == g) / n, 4),
        "macro_f1": round(_macro_f1(preds, golds), 4),
        "false_confidence_rate": round(fc_num / len(fc_denom), 4) if fc_denom else 0.0,
        "false_alarm_rate": round(fa_num / len(fa_denom), 4) if fa_denom else 0.0,
        "truncation_rate": round(sum(1 for r in records if r.get("truncated")) / n, 4),
        "repetition_loop_rate": round(sum(1 for r in records if r.get("repetition_loop")) / n, 4),
        "parse_fail_rate": round(len(parse_errs) / n, 4),
        "parse_fail_breakdown": parse_breakdown,
        "per_defect_f1": per_defect_f1,
        "natural_vs_synthetic": {
            "natural": _subset_metrics(nat_rows),
            "synthetic": _subset_metrics(syn_rows),
        },
        "anchored_palindromic_sr": {
            "n": len(anc_pal_rows),
            "correct": anc_pal_correct,
            "accuracy": round(anc_pal_correct / len(anc_pal_rows), 4) if anc_pal_rows else None,
            "collapsed_to_halt_count": anc_pal_halt,
        },
    }


def aggregate_grpo_probe(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize within-prompt variance and truncation clipping for --grpo-probe."""
    by_item: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        by_item[str(r["item_id"])].append(r)

    grouped: list[dict[str, Any]] = []
    nonzero_var = 0
    for iid, grp in sorted(by_item.items()):
        if len(grp) < 2:
            continue
        rewards = [float(r["total_reward"]) for r in grp]
        if len(set(rewards)) > 1:
            nonzero_var += 1
        gold_v = str(grp[0]["gold_verdict"])
        fam = str(grp[0]["gold_codes"][0]) if gold_v == "HALT_DEFECT" and grp[0]["gold_codes"] else gold_v
        grouped.append({"family": fam, "rewards": rewards})

    clipped = sum(1 for r in records if r.get("truncated"))
    return {
        "n_prompts": len(grouped),
        "n_rollouts": len(records),
        "within_group_nonzero_variance_rate": round(nonzero_var / len(grouped), 4) if grouped else 0.0,
        "mean_clipped_ratio": round(clipped / len(records), 4) if records else 0.0,
        "by_family": GATE.within_group_variance_by_family(grouped),
    }


def select_stratified_probe_items(items: Sequence[dict[str, Any]], *, target_n: int = 60) -> list[dict[str, Any]]:
    """Deterministically select a balanced 45- or 60-item slice across all 9 buckets."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        g = it["gold"]
        key = str(g["defect_codes"][0]) if g["verdict"] == "HALT_DEFECT" else str(g["verdict"])
        buckets[key].append(it)
    for arr in buckets.values():
        arr.sort(key=lambda x: str(x["item_id"]))
    per_halt = max(1, target_n // 15)
    out: list[dict[str, Any]] = []
    for key in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", *C.DEFECT_CODES):
        cap = per_halt * 3 if key in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO") else per_halt
        out.extend(buckets.get(key, [])[:cap])
    return out


def _call_endpoint(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    max_tokens: int,
    seed: int,
    n: int,
    enable_thinking: bool,
    timeout: float = 900.0,
) -> list[tuple[str, str | None]]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "max_tokens": max_tokens,
        "n": n,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Endpoint HTTP {exc.code}: {body}") from exc
    out: list[tuple[str, str | None]] = []
    for ch in data.get("choices", []):
        msg = ch.get("message") or {}
        out.append((BR.assemble_completion(msg), ch.get("finish_reason")))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CP5 val evaluator & GRPO variance probe")
    ap.add_argument("--eval-file", default=str(DEFAULT_VAL_FILE))
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", required=False, default=None)
    ap.add_argument("--out", required=False, default=None, help="Output JSON manifest path")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir to merge via --merge-16bit-to")
    ap.add_argument("--merge-16bit-to", default=None, help="Target dir for merged 16-bit weights")
    ap.add_argument("--merge-only", action="store_true", help="Only merge adapter to --merge-16bit-to and exit")
    ap.add_argument("--write-lineage", action="store_true", help="Write genohalt_lineage.json into --merge-16bit-to for Stage 5B Option (a)")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH)
    ap.add_argument("--rollouts-out", default=None, help="Optional raw rollout JSONL output path")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20270411)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--no-anchor-context", action="store_true", help="Omit deterministic anchor_context (for v0.3.2 prompt parity)")
    ap.add_argument("--grpo-probe", action="store_true")
    ap.add_argument("--probe-n-items", type=int, default=60)
    ap.add_argument("--probe-generations", type=int, default=4)
    ap.add_argument("--allow-sealed-gold-final-eval", action="store_true")
    args = ap.parse_args(argv)

    if args.merge_16bit_to:
        if not args.adapter:
            raise ValueError("--merge-16bit-to requires --adapter")
        dest = merge_adapter_16bit(
            args.adapter,
            args.merge_16bit_to,
            base_model=args.base_model,
            max_seq_length=args.max_seq_length,
            write_lineage=args.write_lineage,
        )
        print(json.dumps({"merged_16bit_dir": str(dest), "adapter": str(args.adapter)}, indent=2), flush=True)
        if args.merge_only:
            return 0
    if not args.model or not args.out:
        raise ValueError("--model and --out are required unless --merge-only is set")

    eval_path = assert_no_sealed_gold_path(
        args.eval_file, allow_sealed_gold_final_eval=args.allow_sealed_gold_final_eval
    )
    items = [json.loads(line) for line in eval_path.read_text().splitlines() if line.strip()]
    for it in items:
        C.validate_dataset_item(it)
    if args.grpo_probe:
        items = select_stratified_probe_items(items, target_n=args.probe_n_items)

    n_gen = args.probe_generations if args.grpo_probe else 1
    enable_thinking = not args.disable_thinking
    include_anchor_context = not args.no_anchor_context
    records: list[dict[str, Any]] = []
    rollout_fh = Path(args.rollouts_out).open("w") if args.rollouts_out else None
    if args.rollouts_out:
        Path(args.rollouts_out).parent.mkdir(parents=True, exist_ok=True)
    try:
        for idx, it in enumerate(items):
            msgs = BR.build_messages(
                it, redact_source=False, include_anchor_context=include_anchor_context
            )
            choices = _call_endpoint(
                args.base_url,
                args.model,
                msgs,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                min_p=args.min_p,
                max_tokens=args.max_tokens,
                seed=args.seed,
                n=n_gen,
                enable_thinking=enable_thinking,
            )
            for ri, (comp, finish) in enumerate(choices):
                rec = grade_rollout_record(it, comp, finish)
                records.append(rec)
                if rollout_fh is not None:
                    rollout_fh.write(json.dumps({
                        "item_id": it["item_id"],
                        "rollout_idx": ri,
                        "finish_reason": finish,
                        "completion": comp,
                        "record": rec,
                    }, ensure_ascii=False) + "\n")
                    rollout_fh.flush()
            if (idx + 1) % 15 == 0 or (idx + 1) == len(items):
                print(f"[eval_val] {idx + 1}/{len(items)} done", flush=True)
    finally:
        if rollout_fh is not None:
            rollout_fh.close()

    report: dict[str, Any] = {
        "eval_file": str(eval_path),
        "model": args.model,
        "enable_thinking": enable_thinking,
        "decoding": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "n": n_gen,
        },
        "metrics": aggregate_val_metrics(records),
    }
    if args.grpo_probe:
        report["grpo_probe"] = aggregate_grpo_probe(records)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
