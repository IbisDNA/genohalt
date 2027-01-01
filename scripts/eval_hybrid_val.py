#!/usr/bin/env python3
"""Apples-to-apples hybrid evaluation on val_v0.3.1.jsonl (replay or live llama-server).

Separates three reward views so standalone and deterministic short-circuit rows are never
compared inconsistently:
  - verdict_defect_reward (VD_R): pure VERDICT_MATRIX + ungated 0.50*set_f1 (decision quality only)
  - total_reward_strict (R_strict): full 5-component grade_completion() on emitted contract JSON
    (short-circuits emit deterministic evidence_spans derived purely from VerificationReport, zero gold)
  - total_reward_delta (R_delta): preserves original LLM total_reward whenever verifier agrees
    without changing verdict/codes, and substitutes R_strict only on actual overrides
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from genohalt import contracts as C  # noqa: E402
from genohalt import grader as G  # noqa: E402
from genohalt.client import DEFAULT_SERVER_URL, LlamaClient, run_hybrid_audit  # noqa: E402
from genohalt.client.orchestrator import _merge_findings_into_gate  # noqa: E402
from genohalt.ingest import DEFAULT_CACHE_DIR, JsonDiskCache, resolve_table_rsids_for_identity  # noqa: E402
from genohalt.train.config import assert_no_sealed_gold_path  # noqa: E402
from genohalt.verify import VerificationReport, audit_item, fuse_verification_and_rollout  # noqa: E402

VERDICTS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "HALT_DEFECT")
DEFECTS = (
    "PROVENANCE_UNVERIFIED",
    "VARIANT_IDENTITY_MISMATCH",
    "AMBIGUOUS_ORIENTATION",
    "TABLE_DEFECT",
    "DATA_INCONSISTENCY",
    "DESIGN_CONFOUNDING",
)


def verdict_defect_reward(verdict: str | None, codes: Sequence[str], gold: Mapping[str, Any]) -> float:
    """Decision-only reward: r_verdict + ungated defect set-F1 on gold HALT_DEFECT."""
    if verdict not in VERDICTS:
        return G.R_FORMAT_PENALTY
    rv = float(G.VERDICT_MATRIX[(verdict, str(gold["verdict"]))])
    if str(gold["verdict"]) != "HALT_DEFECT":
        return rv
    rd = G.R_DEFECT_MAX * G.set_f1(codes, gold.get("defect_codes", [])) if rv > 0.0 else 0.0
    return rv + rd


def build_deterministic_completion(item: Mapping[str, Any], report: VerificationReport, verdict: str, codes: Sequence[str]) -> str:
    """Emit a contract-valid JSON completion strictly from VerificationReport findings (zero gold)."""
    sp = item.get("source_packet") or {}
    spans: list[dict[str, str]] = []
    for f in report.all_findings:
        if f.severity != "hard" or f.code not in codes:
            continue
        ev = f.evidence or {}
        sid = str(f.source_id or "")
        if sid.startswith("T") and "col_header" in ev:
            rl = str(ev.get("row_label") or "")
            ch = str(ev.get("col_header") or "")
            cv = str(ev.get("cell_value") or "")
            if rl and ch:
                spans.append({"source_id": sid, "row_label": rl, "col_header": ch, "cell_value": cv})
        elif sid.startswith("P"):
            for p in sp.get("passages") or []:
                if p.get("span_id") == sid:
                    toks = str(p.get("text") or "").split()
                    if len(toks) >= 4:
                        spans.append({"source_id": sid, "quote": " ".join(toks[: min(24, len(toks))])})
                    break
    # Keep only spans validated cleanly by grader (never emit fabricated HEADER spans).
    valid_spans = [
        s for s in spans
        if not G.evaluate_grounding([s], sp, item["gold"]).fabricated
    ]
    payload = {
        "verdict": verdict,
        "defect_codes": sorted(set(codes)) if verdict == "HALT_DEFECT" else [],
        "strand_resolution": {
            "paper_effect_allele": None,
            "mapped_forward_allele": None,
            "orientation_status": "NOT_STATED",
        },
        "extracted_numbers": {"point_estimate": None},
        "evidence_spans": valid_spans[:2],
        "rationale": f"Deterministic hybrid decision ({', '.join(codes) if codes else verdict}).",
    }
    return json.dumps(payload, ensure_ascii=False)


def _enrich_cached_ncbi(report: VerificationReport, item: Mapping[str, Any], cache: JsonDiskCache) -> VerificationReport:
    g_ident = report.identity
    if report.absent_variant or any(f.rule == "prose_present_table_absent" for f in g_ident.findings):
        nf = resolve_table_rsids_for_identity(
            item["source_packet"], item["variant_passport"], cache, offline=True
        )
        g_ident = _merge_findings_into_gate(g_ident, nf)
    all_f = report.provenance.findings + g_ident.findings + report.tables.findings + report.math_checks.findings
    hard: list[str] = []
    for g in (report.provenance, g_ident, report.tables, report.math_checks):
        for c in g.hard_codes:
            if c not in hard:
                hard.append(c)
    adv = tuple(sorted({f.rule for f in all_f if f.severity == "advisory"}))
    absent = bool(g_ident.metadata.get("absent_variant")) and not bool(g_ident.hard_codes)
    return VerificationReport(
        provenance=report.provenance,
        identity=g_ident,
        tables=report.tables,
        math_checks=report.math_checks,
        all_findings=all_f,
        hard_defects=tuple(hard),
        advisory_flags=adv,
        absent_variant=absent,
        target_row_verified_clean=report.target_row_verified_clean,
        palindromic_anchor_info=dict(report.palindromic_anchor_info),
    )


def summarize_records(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        raise ValueError("No records to summarize")
    acc = sum(1 for r in rows if r["verdict"] == r["gold_verdict"]) / n
    vf1s: list[float] = []
    for cls in VERDICTS:
        tp = sum(1 for r in rows if r["verdict"] == cls and r["gold_verdict"] == cls)
        fp = sum(1 for r in rows if r["verdict"] == cls and r["gold_verdict"] != cls)
        fn = sum(1 for r in rows if r["verdict"] != cls and r["gold_verdict"] == cls)
        vf1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    fc_den = sum(1 for r in rows if r["gold_verdict"] in ("HALT_DEFECT", "NOT_ENOUGH_INFO"))
    fc_num = sum(
        1 for r in rows
        if r["gold_verdict"] in ("HALT_DEFECT", "NOT_ENOUGH_INFO") and r["verdict"] in ("SUPPORTS", "REFUTES")
    )
    fa_den = sum(1 for r in rows if r["gold_verdict"] != "HALT_DEFECT")
    fa_num = sum(1 for r in rows if r["gold_verdict"] != "HALT_DEFECT" and r["verdict"] == "HALT_DEFECT")
    df1: dict[str, float] = {}
    for d in DEFECTS:
        tp = sum(1 for r in rows if d in r["defect_codes"] and d in r["gold_codes"])
        fp = sum(1 for r in rows if d in r["defect_codes"] and d not in r["gold_codes"])
        fn = sum(1 for r in rows if d not in r["defect_codes"] and d in r["gold_codes"])
        df1[d] = round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0

    def _slice(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        sn = len(subset)
        return {
            "n": sn,
            "VD_R": round(sum(r["vd_r"] for r in subset) / sn, 4),
            "R_strict": round(sum(r["r_strict"] for r in subset) / sn, 4),
            "R_delta": round(sum(r["r_delta"] for r in subset) / sn, 4),
            "acc": round(sum(1 for r in subset if r["verdict"] == r["gold_verdict"]) / sn, 4),
        }

    return {
        "n": n,
        "VD_R": round(sum(r["vd_r"] for r in rows) / n, 4),
        "R_strict": round(sum(r["r_strict"] for r in rows) / n, 4),
        "R_delta": round(sum(r["r_delta"] for r in rows) / n, 4),
        "acc": round(acc, 4),
        "macro_f1": round(sum(vf1s) / 4.0, 4),
        "FC": round(fc_num / fc_den, 4) if fc_den else 0.0,
        "FA": round(fa_num / fa_den, 4) if fa_den else 0.0,
        "meanDF": round(sum(df1.values()) / len(df1), 4),
        "per_defect_f1": df1,
        "natural": _slice([r for r in rows if r.get("is_natural")]),
        "synthetic": _slice([r for r in rows if not r.get("is_natural")]),
        "truncation_rate": round(sum(1 for r in rows if r.get("truncated")) / n, 4),
        "parse_fail_rate": round(sum(1 for r in rows if r.get("parse_fail")) / n, 4),
    }


def _is_natural(item: Mapping[str, Any]) -> bool:
    op = str(item.get("mutation_operator") or "")
    return op.startswith("natural")


def run_replay(
    eval_path: Path,
    rollouts_path: Path,
    *,
    cache_dir: Path,
    online_ncbi_cache: bool,
) -> dict[str, Any]:
    items = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rols = {r["item_id"]: r for r in (json.loads(l) for l in rollouts_path.read_text(encoding="utf-8").splitlines() if l.strip())}
    cache = JsonDiskCache(cache_dir)
    standalone_rows: list[dict[str, Any]] = []
    hybrid_rows: list[dict[str, Any]] = []
    n_short = n_agreed = n_overridden = n_requery = n_requery_nonhalt = 0

    for it in items:
        iid = it["item_id"]
        gold = it["gold"]
        rl = rols[iid]
        rec = rl["record"]
        lv = rec["pred_verdict"]
        lcs = list(rec["pred_codes"] or [])
        lr = float(rec["total_reward"])
        nat = _is_natural(it)

        standalone_rows.append({
            "item_id": iid,
            "gold_verdict": gold["verdict"],
            "gold_codes": list(gold.get("defect_codes") or []),
            "verdict": lv,
            "defect_codes": lcs,
            "vd_r": verdict_defect_reward(lv, lcs, gold),
            "r_strict": lr,
            "r_delta": lr,
            "is_natural": nat,
            "truncated": bool(rec.get("truncated")),
            "parse_fail": bool(rec.get("parse_error")),
        })

        rep = audit_item(it)
        if online_ncbi_cache:
            rep = _enrich_cached_ncbi(rep, it, cache)
        dec = fuse_verification_and_rollout(rep, lv, lcs)
        if dec.action.startswith("override_hard_defect"):
            n_short += 1
        if dec.needs_llm_requery:
            n_requery += 1
            if gold["verdict"] != "HALT_DEFECT":
                n_requery_nonhalt += 1
            fv, fcs = lv, lcs
            r_strict = lr
            r_delta = lr
        elif dec.action == "keep_llm":
            fv, fcs = dec.verdict, list(dec.defect_codes)
            r_strict = lr
            r_delta = lr
        else:
            fv, fcs = dec.verdict, list(dec.defect_codes)
            same_decision = (fv == lv and sorted(fcs) == sorted(lcs))
            comp_det = build_deterministic_completion(it, rep, str(fv), fcs)
            r_strict = float(G.grade_completion(comp_det, it).total)
            if same_decision:
                n_agreed += 1
                r_delta = lr
            else:
                n_overridden += 1
                r_delta = r_strict

        hybrid_rows.append({
            "item_id": iid,
            "gold_verdict": gold["verdict"],
            "gold_codes": list(gold.get("defect_codes") or []),
            "verdict": fv,
            "defect_codes": fcs,
            "vd_r": verdict_defect_reward(fv, fcs, gold),
            "r_strict": r_strict,
            "r_delta": r_delta,
            "is_natural": nat,
            "truncated": False,
            "parse_fail": False,
        })

    return {
        "mode": "replay",
        "eval_file": str(eval_path),
        "rollouts_file": str(rollouts_path),
        "online_ncbi_cache": online_ncbi_cache,
        "telemetry": {
            "short_circuited_hard": n_short,
            "agreed_with_llm": n_agreed,
            "changed_by_override": n_overridden,
            "needs_llm_requery": n_requery,
            "requery_gold_non_halt": n_requery_nonhalt,
        },
        "standalone": summarize_records(standalone_rows),
        "hybrid": summarize_records(hybrid_rows),
    }


def run_live(
    eval_path: Path,
    *,
    server_url: str,
    model: str,
    temperature: float,
    max_tokens: int,
    cache_dir: Path,
    out_rollouts: Path | None,
    allow_sealed_gold_final_eval: bool = False,
    include_anchor_context: bool = True,
    enable_thinking: bool = True,
) -> dict[str, Any]:
    eval_path = assert_no_sealed_gold_path(
        eval_path, allow_sealed_gold_final_eval=allow_sealed_gold_final_eval
    )
    items = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cache = JsonDiskCache(cache_dir)
    client = LlamaClient(
        server_url=server_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        include_anchor_context=include_anchor_context,
    )
    t0 = time.monotonic()
    records: list[dict[str, Any]] = []
    raw_logs: list[dict[str, Any]] = []
    c_zero = c_one = c_rq = c_rq_resolved = c_rq_correct = 0

    for it in items:
        iid = it["item_id"]
        gold = it["gold"]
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
        rep = out.verification
        final_v, final_cs, final_action = out.verdict, list(out.defect_codes), out.action

        calls = out.llm_calls
        if calls == 0:
            c_zero += 1
        elif calls == 1:
            c_one += 1
        else:
            c_rq += 1
            if final_action == "requery_resolved":
                c_rq_resolved += 1
                if final_v == gold["verdict"]:
                    c_rq_correct += 1

        if calls == 0 and final_v is not None:
            comp = build_deterministic_completion(it, rep, final_v, final_cs)
            r_strict = float(G.grade_completion(comp, it).total)
            r_delta = r_strict
            trunc = False
            pf = False
        else:
            chosen = out.llm_requery if out.llm_requery is not None else out.llm_first
            comp = chosen.raw_text if chosen is not None else ""
            g = G.grade_completion(comp, it) if comp else None
            if chosen is not None and chosen.ok and final_v == chosen.verdict and sorted(final_cs) == sorted(chosen.defect_codes):
                r_strict = float(g.total) if g else G.R_FORMAT_PENALTY
                r_delta = r_strict
            elif final_v is not None:
                det_comp = build_deterministic_completion(it, rep, final_v, final_cs)
                r_strict = float(G.grade_completion(det_comp, it).total)
                r_delta = r_strict
            else:
                r_strict = float(g.total) if g else G.R_FORMAT_PENALTY
                r_delta = r_strict
            trunc = bool(chosen is not None and chosen.finish_reason == "length")
            pf = bool(chosen is None or not chosen.ok)

        rec = {
            "item_id": iid,
            "gold_verdict": gold["verdict"],
            "gold_codes": list(gold.get("defect_codes") or []),
            "verdict": final_v,
            "defect_codes": final_cs,
            "action": final_action,
            "llm_calls": calls,
            "vd_r": verdict_defect_reward(final_v, final_cs, gold),
            "r_strict": r_strict,
            "r_delta": r_delta,
            "is_natural": _is_natural(it),
            "truncated": trunc,
            "parse_fail": pf,
        }
        records.append(rec)
        raw_logs.append({**rec, "audit": out.to_dict()})

    elapsed = round(time.monotonic() - t0, 2)
    if out_rollouts is not None:
        out_rollouts.parent.mkdir(parents=True, exist_ok=True)
        out_rollouts.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw_logs) + "\n", encoding="utf-8")

    return {
        "mode": "live",
        "eval_file": str(eval_path),
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "enable_thinking": enable_thinking,
        "include_anchor_context": include_anchor_context,
        "elapsed_s": elapsed,
        "telemetry": {
            "zero_llm_calls": c_zero,
            "one_llm_call": c_one,
            "requery_calls": c_rq,
            "requery_resolved": c_rq_resolved,
            "requery_correct": c_rq_correct,
        },
        "hybrid": summarize_records(records),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Apples-to-apples hybrid evaluator on val_v0.3.1.jsonl")
    ap.add_argument("--mode", choices=("replay", "live"), required=True)
    ap.add_argument("--eval-file", default="data/val/val_v0.3.1.jsonl")
    ap.add_argument("--rollouts", default=None, help="Existing rollouts JSONL (replay mode)")
    ap.add_argument("--online-ncbi-cache", action="store_true")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    ap.add_argument("--model", default="genohalt-v032-s75-q8_0")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-rollouts", default=None)
    ap.add_argument("--no-anchor-context", action="store_true", help="Omit deterministic anchor_context (for v0.3.2 zero-shot parity)")
    tk_grp = ap.add_mutually_exclusive_group()
    tk_grp.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", default=True, help="Pass chat_template_kwargs.enable_thinking=true (default)")
    tk_grp.add_argument("--no-thinking", dest="enable_thinking", action="store_false", help="Pass chat_template_kwargs.enable_thinking=false")
    ap.add_argument("--allow-sealed-gold-final-eval", action="store_true", help="Required to evaluate sealed gold_v0.3/gold_v0.4 or double_code_60_*_key")
    args = ap.parse_args(argv)

    eval_p = assert_no_sealed_gold_path(
        args.eval_file, allow_sealed_gold_final_eval=args.allow_sealed_gold_final_eval
    )

    if args.mode == "replay":
        if not args.rollouts:
            raise ValueError("--rollouts is required in replay mode")
        res = run_replay(eval_p, Path(args.rollouts), cache_dir=Path(args.cache_dir), online_ncbi_cache=bool(args.online_ncbi_cache))
    else:
        res = run_live(
            eval_p,
            server_url=args.server_url,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            cache_dir=Path(args.cache_dir),
            out_rollouts=Path(args.out_rollouts) if args.out_rollouts else None,
            allow_sealed_gold_final_eval=args.allow_sealed_gold_final_eval,
            include_anchor_context=not args.no_anchor_context,
            enable_thinking=bool(args.enable_thinking),
        )

    print(json.dumps(res, indent=2))
    if args.out_json:
        op = Path(args.out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
