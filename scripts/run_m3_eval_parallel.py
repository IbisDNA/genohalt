#!/usr/bin/env python3
"""Parallel standalone/hybrid evaluator for M3 (and reusable for M4) using exact GenoHalt contracts.

Calls the exact same `LlamaClient`, `run_hybrid_audit`, `eval_hybrid_val.summarize_records`,
`eval_hybrid_val.verdict_defect_reward`, `eval_hybrid_val.build_deterministic_completion`,
and `eval/baseline_runner.is_repetition_loop` helpers — only adds ThreadPoolExecutor batching
so `llama-server -np 4` and `vllm` continuous batching run at full throughput.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "eval", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import baseline_runner as BR  # noqa: E402
import eval_hybrid_val as EHV  # noqa: E402
from genohalt import grader as G  # noqa: E402
from genohalt.client import LlamaClient, run_hybrid_audit  # noqa: E402
from genohalt.ingest import DEFAULT_CACHE_DIR  # noqa: E402
from genohalt.train.config import assert_no_sealed_gold_path  # noqa: E402


def _eval_one_standalone(
    it: dict[str, Any],
    *,
    server_url: str,
    model: str,
    temperature: float,
    max_tokens: int,
    seed: int,
    enable_thinking: bool,
    include_anchor_context: bool,
) -> dict[str, Any]:
    client = LlamaClient(
        server_url=server_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        enable_thinking=enable_thinking,
        include_anchor_context=include_anchor_context,
        timeout=600.0,
    )
    resp = client.audit(it, strict_prompt_compat=True, augmented_requery=False)
    gold = it["gold"]
    comp = resp.raw_text or ""
    g = G.grade_completion(comp, it) if comp else None
    v = resp.verdict if resp.ok else None
    cs = list(resp.defect_codes) if resp.ok else []
    trunc = bool(resp.finish_reason == "length")
    loop = BR.is_repetition_loop(comp) if comp else False
    pf = not resp.ok
    usage = resp.usage or {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    return {
        "item_id": it["item_id"],
        "gold_verdict": gold["verdict"],
        "gold_codes": list(gold.get("defect_codes") or []),
        "verdict": v,
        "defect_codes": cs,
        "action": "standalone",
        "llm_calls": 1,
        "vd_r": EHV.verdict_defect_reward(v, cs, gold),
        "r_strict": float(g.total) if g is not None else G.R_FORMAT_PENALTY,
        "r_delta": float(g.total) if g is not None else G.R_FORMAT_PENALTY,
        "is_natural": EHV._is_natural(it),
        "truncated": trunc,
        "repetition_loop": loop,
        "parse_fail": pf,
        "parse_error": resp.parse_error or resp.error,
        "completion_tokens": comp_toks,
        "finish_reason": resp.finish_reason,
        "reasoning_len": len(resp.reasoning or ""),
        "completion": comp,
        "mutation_operator": it.get("mutation_operator") or "",
        "is_palindromic_sr": bool(
            gold["verdict"] in ("SUPPORTS", "REFUTES") and (it.get("variant_passport") or {}).get("palindromic")
        ),
    }


def _eval_one_hybrid(
    it: dict[str, Any],
    *,
    server_url: str,
    model: str,
    temperature: float,
    max_tokens: int,
    seed: int,
    enable_thinking: bool,
    include_anchor_context: bool,
    cache_dir: Path,
) -> dict[str, Any]:
    client = LlamaClient(
        server_url=server_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        enable_thinking=enable_thinking,
        include_anchor_context=include_anchor_context,
        timeout=600.0,
    )
    out = run_hybrid_audit(
        it["source_packet"],
        it["candidate_claim"],
        it["variant_passport"],
        audit_spec=it.get("audit_spec"),
        client=client,
        online=True,
        enable_crossref=False,
        offline_enrich=True,
        cache_dir=cache_dir,
    )
    gold = it["gold"]
    rep = out.verification
    fv, fcs, faction = out.verdict, list(out.defect_codes), out.action
    calls = out.llm_calls
    if calls == 0 and fv is not None:
        comp = EHV.build_deterministic_completion(it, rep, fv, fcs)
        r_strict = float(G.grade_completion(comp, it).total)
        trunc = False
        loop = False
        pf = False
        pe = None
        comp_toks = 0
        rlen = 0
        chosen_raw = comp
    else:
        chosen = out.llm_requery if out.llm_requery is not None else out.llm_first
        chosen_raw = chosen.raw_text if chosen is not None else ""
        g = G.grade_completion(chosen_raw, it) if chosen_raw else None
        if chosen is not None and chosen.ok and fv == chosen.verdict and sorted(fcs) == sorted(chosen.defect_codes):
            r_strict = float(g.total) if g is not None else G.R_FORMAT_PENALTY
        elif fv is not None:
            det_comp = EHV.build_deterministic_completion(it, rep, fv, fcs)
            r_strict = float(G.grade_completion(det_comp, it).total)
        else:
            r_strict = float(g.total) if g is not None else G.R_FORMAT_PENALTY
        trunc = bool(chosen is not None and chosen.finish_reason == "length")
        loop = BR.is_repetition_loop(chosen_raw) if chosen_raw else False
        pf = bool(chosen is None or not chosen.ok)
        pe = None if (chosen is not None and chosen.ok) else (chosen.parse_error or chosen.error if chosen else "no_response")
        comp_toks = int(
            ((out.llm_first.usage or {}).get("completion_tokens") or 0 if out.llm_first else 0)
            + ((out.llm_requery.usage or {}).get("completion_tokens") or 0 if out.llm_requery else 0)
        )
        rlen = len((chosen.reasoning or "") if chosen else "")
    return {
        "item_id": it["item_id"],
        "gold_verdict": gold["verdict"],
        "gold_codes": list(gold.get("defect_codes") or []),
        "verdict": fv,
        "defect_codes": fcs,
        "action": faction,
        "llm_calls": calls,
        "vd_r": EHV.verdict_defect_reward(fv, fcs, gold),
        "r_strict": r_strict,
        "r_delta": r_strict,
        "is_natural": EHV._is_natural(it),
        "truncated": trunc,
        "repetition_loop": loop,
        "parse_fail": pf,
        "parse_error": pe,
        "completion_tokens": comp_toks,
        "reasoning_len": rlen,
        "mutation_operator": it.get("mutation_operator") or "",
        "is_palindromic_sr": bool(
            gold["verdict"] in ("SUPPORTS", "REFUTES") and (it.get("variant_passport") or {}).get("palindromic")
        ),
        "audit": out.to_dict(),
    }


def _compute_slices(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, pred in (
        ("nei_absent_rsid", lambda r: r["gold_verdict"] == "NOT_ENOUGH_INFO" and "absent" in r["mutation_operator"]),
        ("nei_wrong_endpoint", lambda r: r["gold_verdict"] == "NOT_ENOUGH_INFO" and "wrong_endpoint" in r["mutation_operator"]),
        ("sr_nonpal", lambda r: r["gold_verdict"] in ("SUPPORTS", "REFUTES") and not r["is_palindromic_sr"]),
        ("sr_ancpal", lambda r: r["gold_verdict"] in ("SUPPORTS", "REFUTES") and r["is_palindromic_sr"]),
    ):
        sub = [r for r in rows if pred(r)]
        if sub:
            out[key] = {
                "n": len(sub),
                "correct": sum(1 for r in sub if r["verdict"] == r["gold_verdict"]),
                "acc": round(sum(1 for r in sub if r["verdict"] == r["gold_verdict"]) / len(sub), 4),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("standalone", "hybrid"), required=True)
    ap.add_argument("--eval-file", default="data/val/val_v0.4.jsonl")
    ap.add_argument("--server-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--seed", type=int, default=20270411)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--no-anchor-context", action="store_true")
    tk = ap.add_mutually_exclusive_group()
    tk.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", default=True)
    tk.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    ap.add_argument("--allow-sealed-gold-final-eval", action="store_true")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-rollouts", required=True)
    args = ap.parse_args()

    eval_p = assert_no_sealed_gold_path(
        args.eval_file, allow_sealed_gold_final_eval=args.allow_sealed_gold_final_eval
    )
    items = [json.loads(l) for l in eval_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        items = items[: args.limit]
    inc_anc = not args.no_anchor_context
    t0 = time.monotonic()

    results_by_id: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for it in items:
            if args.mode == "standalone":
                fut = ex.submit(
                    _eval_one_standalone,
                    it,
                    server_url=args.server_url,
                    model=args.model,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                    enable_thinking=args.enable_thinking,
                    include_anchor_context=inc_anc,
                )
            else:
                fut = ex.submit(
                    _eval_one_hybrid,
                    it,
                    server_url=args.server_url,
                    model=args.model,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                    enable_thinking=args.enable_thinking,
                    include_anchor_context=inc_anc,
                    cache_dir=Path(args.cache_dir),
                )
            futs[fut] = it["item_id"]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            results_by_id[rec["item_id"]] = rec
            done += 1
            if done % 25 == 0 or done == len(items):
                print(f"[{args.mode} {args.model} t={args.temperature} tk={args.enable_thinking}] {done}/{len(items)} ({time.monotonic()-t0:.1f}s)", flush=True)

    rows = [results_by_id[it["item_id"]] for it in items]
    elapsed = round(time.monotonic() - t0, 2)

    out_r = Path(args.out_rollouts)
    out_r.parent.mkdir(parents=True, exist_ok=True)
    out_r.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    summary_core = EHV.summarize_records(rows)
    summary_core["repetition_loop_rate"] = round(sum(1 for r in rows if r.get("repetition_loop")) / len(rows), 4)
    toks = [r["completion_tokens"] for r in rows if r["completion_tokens"] > 0]
    summary_core["mean_completion_tokens_llm"] = round(sum(toks) / len(toks), 1) if toks else 0.0
    summary_core["mean_completion_tokens_all"] = round(sum(r["completion_tokens"] for r in rows) / len(rows), 1)
    summary_core["slices"] = _compute_slices(rows)

    c_zero = sum(1 for r in rows if r["llm_calls"] == 0)
    c_one = sum(1 for r in rows if r["llm_calls"] == 1)
    c_rq = sum(1 for r in rows if r["llm_calls"] >= 2)
    rq_res = sum(1 for r in rows if r["action"] == "requery_resolved")
    rq_ok = sum(1 for r in rows if r["action"] == "requery_resolved" and r["verdict"] == r["gold_verdict"])
    rq_unres = sum(1 for r in rows if r["action"] == "requery_unresolved")
    rq_err = sum(1 for r in rows if r["action"] == "requery_llm_error")
    rq_design_conv = sum(
        1 for r in rows
        if r["llm_calls"] >= 2 and "DESIGN_CONFOUNDING" in (r.get("defect_codes") or []) and r["gold_verdict"] != "HALT_DEFECT"
    )
    res: dict[str, Any] = {
        "mode": args.mode,
        "eval_file": str(eval_p),
        "n_items": len(rows),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "enable_thinking": args.enable_thinking,
        "include_anchor_context": inc_anc,
        "workers": args.workers,
        "elapsed_s": elapsed,
        "telemetry": {
            "zero_llm_calls": c_zero,
            "one_llm_call": c_one,
            "requery_calls": c_rq,
            "requery_resolved": rq_res,
            "requery_correct": rq_ok,
            "requery_unresolved": rq_unres,
            "requery_llm_error": rq_err,
            "requery_false_design_confounding": rq_design_conv,
            "mean_reasoning_chars_llm": round(
                sum(r["reasoning_len"] for r in rows if r["llm_calls"] >= 1) / max(1, sum(1 for r in rows if r["llm_calls"] >= 1)), 1
            ),
        },
        "metrics": summary_core,
    }
    out_j = Path(args.out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
