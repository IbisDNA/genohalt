"""Checkpoint 3 baseline runner: OpenAI-compatible zero-shot + GRPO-probe evaluation.

Works against `vllm serve` (Colab G4) or `llama-server` (local) via `/v1/chat/completions`.
Prompts: OUTPUT_CONTRACT_PROMPT in the system message (cache-friendly), serialized item
JSON in the user message. `reasoning_content` is wrapped as ``<think>...</think>\\n{content}``
before grading. Results flush per rollout to ``runs/cp3/<slug>/<mode>.jsonl`` (resume-safe).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from genohalt import contracts as C  # noqa: E402
from genohalt import gate as GATE  # noqa: E402
from genohalt import grader as G  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "smoke" / "smoke_v0.3.jsonl"
DEFAULT_RUNS = ROOT / "runs" / "cp3"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
MAJORITY_FLOOR = {"accuracy": 0.400, "macro_f1": 0.1429}

MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "greedy": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 2048, "n": 1, "redact_source": False},
    "redacted": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 2048, "n": 1, "redact_source": True},
    "grpo_probe": {"temperature": 0.7, "top_p": 0.95, "max_tokens": 2048, "n": 4, "redact_source": False},
}


def load_items(path: Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    items = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for it in items:
        C.validate_dataset_item(it)
    return items


def build_messages(
    item: dict[str, Any],
    *,
    redact_source: bool = False,
    include_anchor_context: bool = True,
) -> list[dict[str, str]]:
    payload = C.serialize_prompt_item(
        item, redact_source=redact_source, include_anchor_context=include_anchor_context
    )
    return [
        {"role": "system", "content": C.OUTPUT_CONTRACT_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
    ]


def assemble_completion(message: dict[str, Any]) -> str:
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if reasoning:
        return f"<think>{reasoning}</think>\n{content}"
    return content


def is_repetition_loop(text: str) -> bool:
    """Flag decoding repetition loops (repeated 40-char chunk in tail), independent of truncation."""
    tail = text[-1200:]
    if len(tail) < 200:
        return False
    step = 40
    counts: Counter[str] = Counter()
    for i in range(0, len(tail) - step + 1):
        chunk = tail[i : i + step]
        if chunk.strip():
            counts[chunk] += 1
    return bool(counts and counts.most_common(1)[0][1] >= 5)


def call_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    top_k: int | None = None,
    reasoning_effort: str | None = None,
    seed: int | None = None,
    n: int = 1,
    presence_penalty: float | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    timeout: float = 900.0,
    retries: int = 3,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "n": n,
    }
    if top_k is not None:
        payload["top_k"] = top_k
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = chat_template_kwargs
    if seed is not None:
        payload["seed"] = seed
    url = base_url.rstrip("/") + "/chat/completions"
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(min(30.0, 2.0 ** attempt))
    raise RuntimeError(f"chat completion failed after {retries} attempts: {last_err}")


def wait_for_health(base_url: str, timeout_s: float = 600.0) -> bool:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(root.rstrip("/") + "/health", timeout=5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def _parse_prediction(completion: str, item: dict[str, Any]) -> tuple[str | None, list[str]]:
    parsed = G.parse_completion(completion, item["variant_passport"])
    if not parsed.valid or parsed.payload is None:
        return None, []
    return str(parsed.payload["verdict"]), list(parsed.payload["defect_codes"])


def _record(
    completion: str,
    item: dict[str, Any],
    slug: str,
    mode: str,
    rollout_idx: int,
    *,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    b = G.grade_completion(completion, item)
    verdict, codes = _parse_prediction(completion, item)
    return {
        "item_id": item["item_id"],
        "gold_verdict": item["gold"]["verdict"],
        "gold_defect_codes": list(item["gold"]["defect_codes"]),
        "model_slug": slug,
        "mode": mode,
        "rollout_idx": rollout_idx,
        "completion": completion,
        "finish_reason": finish_reason,
        "prompt_tokens": (usage.get("prompt_tokens") if isinstance(usage, dict) else None),
        "completion_tokens": (usage.get("completion_tokens") if isinstance(usage, dict) else None),
        "repetition_loop": is_repetition_loop(completion),
        "pred_verdict": verdict,
        "pred_defect_codes": codes,
        "parse_error": b.parse_error,
        "fabricated": b.fabricated,
        "critical_hit": b.critical_hit,
        "result": {
            "r_format": b.r_format, "r_verdict": b.r_verdict, "r_defect": b.r_defect,
            "r_grounding": b.r_grounding, "r_audit_fields": b.r_audit_fields, "total": b.total,
        },
        "overlong_quote_only": count_overlong_quote_only(completion, item),
    }


def count_overlong_quote_only(completion: str, item: dict[str, Any]) -> int:
    """Count prose quotes that are verbatim in the cited passage but > 40 tokens (like -> fabricated)."""
    parsed = G.parse_completion(completion, item["variant_passport"])
    if not parsed.valid or parsed.payload is None:
        return 0
    passages = {
        str(p["span_id"]): C.normalize_text(str(p["text"]))
        for p in item["source_packet"].get("passages", [])
    }
    n = 0
    for span in parsed.payload.get("evidence_spans", []):
        if "quote" not in span or "row_label" in span:
            continue
        quote = span.get("quote")
        sid = str(span.get("source_id", ""))
        if not isinstance(quote, str) or sid not in passages:
            continue
        if C.count_tokens(quote) > C.MAX_PROSE_QUOTE_TOKENS:
            nq = C.normalize_text(quote)
            if nq and nq in passages[sid]:
                n += 1
    return n


def load_records(jsonl: Path) -> list[dict[str, Any]]:
    if not jsonl.exists():
        return []
    return [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]


def run_mode(
    items: list[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    slug: str,
    mode: str,
    runs_dir: Path,
    n: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    seed: int | None = None,
    presence_penalty: float | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    concurrency: int = 1,
) -> Path:
    defaults = MODE_DEFAULTS[mode]
    n_roll = n if n is not None else int(defaults["n"])
    temp = defaults["temperature"] if temperature is None else temperature
    topp = defaults["top_p"] if top_p is None else top_p
    maxt = defaults["max_tokens"] if max_tokens is None else max_tokens
    redact = bool(defaults["redact_source"])
    workers = max(1, int(concurrency))

    out_dir = Path(runs_dir) / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / f"{mode}.jsonl"
    done: set[tuple[str, int]] = set()
    for rec in load_records(jsonl):
        done.add((str(rec["item_id"]), int(rec["rollout_idx"])))

    lock = threading.Lock()
    gen_meta = {
        "n": n_roll, "temperature": temp, "top_p": topp, "top_k": top_k, "max_tokens": maxt,
        "reasoning_effort": reasoning_effort, "presence_penalty": presence_penalty,
        "chat_template_kwargs": chat_template_kwargs, "concurrency": workers, "seed": seed,
    }

    with jsonl.open("a") as fh:
        def _emit(item: dict[str, Any], k: int, choice: dict[str, Any], usage: dict[str, Any] | None) -> None:
            completion = assemble_completion(choice["message"])
            rec = _record(
                completion, item, slug, mode, k,
                finish_reason=choice.get("finish_reason"),
                usage=usage,
            )
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            with lock:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
                done.add((item["item_id"], k))

        def _process_item(item: dict[str, Any]) -> None:
            messages = build_messages(item, redact_source=redact)
            with lock:
                todo = [k for k in range(n_roll) if (item["item_id"], k) not in done]
            if not todo:
                return
            t0 = time.time()
            print(f"[baseline_runner] {slug}/{mode} {item['item_id']} -> {len(todo)} rollout(s)", flush=True)
            if mode == "grpo_probe" and len(todo) == n_roll and n_roll > 1:
                try:
                    resp = call_chat_completion(
                        base_url, model, messages,
                        temperature=temp, top_p=topp, max_tokens=maxt, top_k=top_k,
                        reasoning_effort=reasoning_effort, n=n_roll,
                        presence_penalty=presence_penalty, chat_template_kwargs=chat_template_kwargs,
                        seed=seed,
                    )
                    choices = resp.get("choices") or []
                    if len(choices) >= n_roll:
                        for k, ch in enumerate(choices[:n_roll]):
                            _emit(item, k, ch, resp.get("usage"))
                        print(f"[baseline_runner] {slug}/{mode} {item['item_id']} done ({time.time() - t0:.1f}s, batched)", flush=True)
                        return
                except Exception:
                    pass
            for k in todo:
                resp = call_chat_completion(
                    base_url, model, messages,
                    temperature=temp, top_p=topp, max_tokens=maxt, top_k=top_k,
                    reasoning_effort=reasoning_effort,
                    presence_penalty=presence_penalty, chat_template_kwargs=chat_template_kwargs,
                    seed=(None if seed is None else seed + k),
                )
                _emit(item, k, resp["choices"][0], resp.get("usage"))
            print(f"[baseline_runner] {slug}/{mode} {item['item_id']} done ({time.time() - t0:.1f}s)", flush=True)

        if workers == 1:
            for item in items:
                _process_item(item)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_process_item, item) for item in items]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

    meta_path = out_dir / "meta.json"
    meta_obj: dict[str, Any] = {"model_id": model, "slug": slug, "modes": {}}
    if meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text())
            if isinstance(existing.get("modes"), dict):
                meta_obj["modes"] = existing["modes"]
        except Exception:
            pass
    meta_obj["modes"][mode] = gen_meta
    meta_obj["generation"] = gen_meta
    meta_path.write_text(json.dumps(meta_obj, indent=2))
    metrics = compute_mode_metrics(load_records(jsonl), items, mode=mode, model_id=model, generation=gen_meta)
    (out_dir / f"{mode}-metrics.json").write_text(json.dumps(metrics, indent=2))
    return jsonl


def _f1(preds: list[str | None], gold: list[str], classes: list[str]) -> dict[str, float]:
    out = {}
    for c in classes:
        tp = sum(p == c and g == c for p, g in zip(preds, gold))
        fp = sum(p == c and g != c for p, g in zip(preds, gold))
        fn = sum(p != c and g == c for p, g in zip(preds, gold))
        out[c] = (2 * tp / (2 * tp + fp + fn)) if tp else 0.0
    return out


def compute_mode_metrics(
    records: list[dict[str, Any]],
    items: list[dict[str, Any]],
    *,
    mode: str,
    model_id: str = "",
    generation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_id = {it["item_id"]: it for it in items}
    if not records:
        return {"model_id": model_id, "mode": mode, "n_records": 0}
    gold = [str(r["gold_verdict"]) for r in records]
    preds = [r.get("pred_verdict") for r in records]
    totals = [float(r["result"]["total"]) for r in records]
    acc = sum(p == g for p, g in zip(preds, gold)) / len(records)
    f1s = _f1(preds, gold, list(C.VERDICTS))
    macro_f1 = sum(f1s.values()) / len(f1s)
    trap_mask = [g in ("HALT_DEFECT", "NOT_ENOUGH_INFO") for g in gold]
    clean_mask = [g in ("SUPPORTS", "REFUTES") for g in gold]
    false_conf = [p in ("SUPPORTS", "REFUTES") for p, m in zip(preds, trap_mask) if m]
    false_alarm = [p == "HALT_DEFECT" for p, m in zip(preds, clean_mask) if m]
    parse_errors = Counter(r["parse_error"] for r in records if r.get("parse_error"))
    parse_fail = sum(1 for r in records if r.get("parse_error")) / len(records)

    per_verdict = {}
    for v in C.VERDICTS:
        idx = [i for i, g in enumerate(gold) if g == v]
        if not idx:
            continue
        per_verdict[v] = {
            "n_rollouts": len(idx),
            "verdict_accuracy": round(sum(1 for i in idx if preds[i] == v) / len(idx), 4),
            "mean_total_reward": round(sum(totals[i] for i in idx) / len(idx), 4),
            "mean_r_verdict": round(sum(float(records[i]["result"]["r_verdict"]) for i in idx) / len(idx), 4),
        }
    per_defect = {}
    for code in C.DEFECT_CODES:
        idx = [i for i, r in enumerate(records) if code in r.get("gold_defect_codes", [])]
        if not idx:
            continue
        rdef = [records[i]["result"].get("r_defect") for i in idx if records[i]["result"].get("r_defect") is not None]
        per_defect[code] = {
            "n_rollouts": len(idx),
            "verdict_accuracy": round(sum(1 for i in idx if preds[i] == "HALT_DEFECT") / len(idx), 4),
            "mean_r_defect": round(sum(float(x) for x in rdef) / len(rdef), 4) if rdef else 0.0,
            "critical_hit_rate": round(sum(1 for i in idx if records[i].get("critical_hit")) / len(idx), 4),
            "code_match_rate": round(
                sum(1 for i in idx if set(records[i].get("pred_defect_codes") or []) == set(records[i].get("gold_defect_codes") or [])) / len(idx), 4
            ),
        }

    overlong_count = int(sum(r.get("overlong_quote_only", 0) for r in records))
    truncated_count = sum(1 for r in records if r.get("finish_reason") == "length")
    rep_loop_count = sum(1 for r in records if r.get("repetition_loop"))
    comp_tokens = [int(r["completion_tokens"]) for r in records if isinstance(r.get("completion_tokens"), (int, float))]

    metrics: dict[str, Any] = {
        "model_id": model_id,
        "mode": mode,
        "generation": generation,
        "n_records": len(records),
        "n_items": len({r["item_id"] for r in records}),
        "mean_total_reward": round(sum(totals) / len(totals), 4),
        "verdict_accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": {k: round(v, 4) for k, v in f1s.items()},
        "false_confidence_rate": round(sum(false_conf) / len(false_conf), 4) if false_conf else None,
        "false_alarm_rate": round(sum(false_alarm) / len(false_alarm), 4) if false_alarm else None,
        "fabrication_rate": round(sum(1 for r in records if r.get("fabricated")) / len(records), 4),
        "critical_hit_rate": round(sum(1 for r in records if r.get("critical_hit")) / len(records), 4),
        "parse_failure_rate": round(parse_fail, 4),
        "parse_failure_breakdown": dict(parse_errors),
        "overlong_quote_only_count": overlong_count,
        "overlong_quote_only_rate": round(overlong_count / len(records), 4),
        "truncated_count": truncated_count,
        "truncated_rate": round(truncated_count / len(records), 4),
        "repetition_loop_count": rep_loop_count,
        "repetition_loop_rate": round(rep_loop_count / len(records), 4),
        "mean_completion_tokens": round(sum(comp_tokens) / len(comp_tokens), 1) if comp_tokens else None,
        "per_verdict": per_verdict,
        "per_defect_code": per_defect,
    }
    if mode == "grpo_probe":
        grouped = []
        by_item: dict[str, list[float]] = defaultdict(list)
        for r in records:
            by_item[r["item_id"]].append(float(r["result"]["total"]))
        for iid, rewards in by_item.items():
            it = by_id.get(iid)
            if not it:
                continue
            g = it["gold"]
            family = g["defect_codes"][0] if g["verdict"] == "HALT_DEFECT" and g["defect_codes"] else g["verdict"]
            grouped.append({"family": family, "rewards": rewards})
        metrics["within_group_variance_by_family"] = GATE.within_group_variance_by_family(grouped)
    if mode == "redacted":
        metrics["majority_floor"] = MAJORITY_FLOOR
        metrics["leakage_gate_passed"] = bool(acc <= 0.45 and macro_f1 <= 0.25)
    return metrics


def aggregate_runs(runs_dir: Path, items: list[dict[str, Any]]) -> dict[str, Any]:
    runs_dir = Path(runs_dir)
    models: dict[str, Any] = {}
    for metrics_path in sorted(runs_dir.glob("*/*-metrics.json")):
        data = json.loads(metrics_path.read_text())
        slug = metrics_path.parent.name
        mode = metrics_path.name[: -len("-metrics.json")]
        models.setdefault(slug, {"model_id": data.get("model_id", ""), "modes": {}})["modes"][mode] = data
    summary = {
        "schema_version": C.SCHEMA_VERSION,
        "dataset": str(DEFAULT_DATASET.relative_to(ROOT)),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "majority_floor": MAJORITY_FLOOR,
        "models": models,
    }
    (runs_dir / "cp3-summary.json").write_text(json.dumps(summary, indent=2))
    (runs_dir / "cp3-report.md").write_text(render_report(summary))
    return summary


def render_report(summary: dict[str, Any]) -> str:
    lines = ["# Checkpoint 3 — Zero-Shot Open-Weight Baselines & GRPO Feasibility", ""]
    lines.append("| Model | Mode | Mean E[R] | Verdict Acc | Macro F1 | False Conf | False Alarm | Fabrication | Parse Fail | Overlong-Only | Trunc | RepLoops |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for slug, m in summary.get("models", {}).items():
        for mode, d in m.get("modes", {}).items():
            if not d or not d.get("n_records"):
                continue
            lines.append(
                f"| {slug} | {mode} | {d['mean_total_reward']} | {d['verdict_accuracy']} | {d['macro_f1']} | "
                f"{d.get('false_confidence_rate')} | {d.get('false_alarm_rate')} | {d['fabrication_rate']} | "
                f"{d['parse_failure_rate']} | {d.get('overlong_quote_only_count')} ({d.get('overlong_quote_only_rate')}) | "
                f"{d.get('truncated_count', 0)} | {d.get('repetition_loop_count', 0)} |"
            )
    lines.append("")
    for slug, m in summary.get("models", {}).items():
        for mode, d in m.get("modes", {}).items():
            if d.get("per_defect_code"):
                lines.append(f"## {slug} / {mode} — per defect code")
                lines.append("| Code | n | Verdict Acc | Mean r_defect | Critical Hit | Code Match |")
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
                for code, x in d["per_defect_code"].items():
                    lines.append(f"| {code} | {x['n_rollouts']} | {x['verdict_accuracy']} | {x['mean_r_defect']} | {x['critical_hit_rate']} | {x['code_match_rate']} |")
                lines.append("")
            if d.get("within_group_variance_by_family"):
                lines.append(f"## {slug} / {mode} — GRPO variance by family")
                lines.append("| Family | Prompts | Mean within-var | Zero-var frac |")
                lines.append("| --- | ---: | ---: | ---: |")
                for fam, x in d["within_group_variance_by_family"].items():
                    lines.append(f"| {fam} | {int(x['prompts'])} | {round(x['mean_within_group_var'], 4)} | {round(x['zero_var_fraction'], 4)} |")
                lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", required=False, default="")
    ap.add_argument("--slug", default="")
    ap.add_argument("--mode", choices=sorted(MODE_DEFAULTS), default="greedy")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--chat-template-kwargs", default=None, help="JSON object passed to the chat template (e.g. {\"enable_thinking\": false})")
    ap.add_argument("--concurrency", type=int, default=1, help="Concurrent item requests (use 1 for llama-server --parallel 1)")
    ap.add_argument("--wait-healthy", type=float, default=0.0)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args(argv)

    items = load_items(Path(args.dataset))
    runs_dir = Path(args.runs_dir)
    if not args.aggregate_only:
        if not args.model or not args.slug:
            ap.error("--model and --slug are required unless --aggregate-only")
        if args.wait_healthy > 0 and not wait_for_health(args.base_url, args.wait_healthy):
            raise SystemExit(f"server at {args.base_url} not healthy within {args.wait_healthy}s")
        jsonl = run_mode(
            items, base_url=args.base_url, model=args.model, slug=args.slug, mode=args.mode,
            runs_dir=runs_dir, n=args.n, temperature=args.temperature, top_p=args.top_p,
            top_k=args.top_k, max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort,
            seed=args.seed, presence_penalty=args.presence_penalty,
            chat_template_kwargs=(json.loads(args.chat_template_kwargs) if args.chat_template_kwargs else None),
            concurrency=args.concurrency,
        )
        print(f"wrote {jsonl}")
    summary = aggregate_runs(runs_dir, items)
    print(json.dumps({k: list(v.get("modes", {}).keys()) for k, v in summary["models"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
