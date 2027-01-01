#!/usr/bin/env python3
"""Post-evaluation statistical analysis & read-only error anatomy for sealed gold_v0.4.jsonl.

Strictly read-only on gold_v0.4.jsonl (verifies SHA-256 lock before and after).
Implements every pre-registered metric, slice decomposition, lenient_verdict diagnostic
(raw-JSON fallback ONLY on parse_fail == True rows, never on requery_unresolved),
exact two-sided McNemar's test, 10,000-resample paired bootstrap 95% CIs
(RNG seed 20270411), and Holm-Bonferroni adjusted p-values from
docs/gold-preregistration-v0.4.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "eval", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import eval_hybrid_val as EHV  # noqa: E402
from genohalt.ingest import DEFAULT_CACHE_DIR, JsonDiskCache  # noqa: E402
from genohalt.train.config import assert_no_sealed_gold_path  # noqa: E402
from genohalt.verify import audit_item  # noqa: E402

GOLD_SHA256 = "ca9255e06b4fda8c8b7c5d19eadf4ce634d8b9d76a44f766b27dac0752ba5478"
Q6_SHA256 = "1e0954118d1ffdb3515b625451e949bde1f2229366b49d50a164345f72da4872"
Q8_SHA256 = "5f8a3a5168e43eb4d0937e51add38bcbd2d46902c69089c72f262e18405a55f5"
V032_Q8_SHA256 = "fea465a944fa1a5031ca7060d0e43ed17a97e5adf3632d89a9b37470bea653c7"
SEED = 20270411
N_BOOT = 10000
VERDICTS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "HALT_DEFECT")
DEFECTS = (
    "PROVENANCE_UNVERIFIED",
    "VARIANT_IDENTITY_MISMATCH",
    "AMBIGUOUS_ORIENTATION",
    "TABLE_DEFECT",
    "DATA_INCONSISTENCY",
    "DESIGN_CONFOUNDING",
)

MODEL_SPECS: list[tuple[str, str, str]] = [
    ("v04_q6k_hyb", "gold_v04_q6_k_hyb_t00", "GenoHalt v0.4 s150 Q6_K hyb (T=0.0)"),
    ("v04_q6k_std", "gold_v04_q6_k_std_t00", "GenoHalt v0.4 s150 Q6_K std (T=0.0)"),
    ("v04_q80_hyb", "gold_v04_q8_0_hyb_t00", "GenoHalt v0.4 s150 Q8_0 hyb (T=0.0)"),
    ("v04_q80_std", "gold_v04_q8_0_std_t00", "GenoHalt v0.4 s150 Q8_0 std (T=0.0)"),
    ("v04_bf16_hyb", "gold_v04_bf16_hyb_t00", "GenoHalt v0.4 s150 BF16 hyb (T=0.0)"),
    ("v04_bf16_std", "gold_v04_bf16_std_t00", "GenoHalt v0.4 s150 BF16 std (T=0.0)"),
    ("base4b_hyb", "gold_base4b_hyb_nothink_t00", "Gates 1-4 + Qwen3.5-4B BF16 (tk=F, T=0.0, 1024)"),
    ("base4b_std", "gold_base4b_std_nothink_t00", "Qwen3.5-4B BF16 std (tk=F, T=0.0, 1024)"),
    ("base27b_hyb", "gold_base27b_hyb_nothink_t00", "Gates 1-4 + Qwen3.5-27B BF16 (tk=F, T=0.0, 1024)"),
    ("base27b_std", "gold_base27b_std_nothink_t00", "Qwen3.5-27B BF16 std (tk=F, T=0.0, 1024)"),
    ("v032_q80_hyb", "gold_v032_q8_0_hyb_t00", "GenoHalt v0.3.2 s75 Q8_0 hyb (T=0.0, anc=T)"),
    ("v032_q80_std", "gold_v032_q8_0_std_t06", "GenoHalt v0.3.2 s75 Q8_0 std (T=0.6, anc=T)"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_raw_text(row: Mapping[str, Any]) -> str:
    if "completion" in row and row["completion"]:
        return str(row["completion"])
    audit = row.get("audit") or {}
    chosen = audit.get("llm_requery") if audit.get("llm_requery") is not None else audit.get("llm_first")
    if isinstance(chosen, Mapping) and chosen.get("raw_text"):
        return str(chosen["raw_text"])
    return ""


def _extract_raw_payload(row: Mapping[str, Any]) -> Mapping[str, Any] | None:
    audit = row.get("audit") or {}
    chosen = audit.get("llm_requery") if audit.get("llm_requery") is not None else audit.get("llm_first")
    if isinstance(chosen, Mapping) and isinstance(chosen.get("parsed_payload"), Mapping):
        return chosen["parsed_payload"]
    return None


def extract_lenient_verdict(row: Mapping[str, Any]) -> tuple[str | None, bool]:
    """Return (lenient_verdict, used_fallback).

    Strictly per M4 add-on: ONLY trigger raw-JSON fallback when parse_fail == True
    (never on intentional action == 'requery_unresolved' abstentions).
    """
    if not bool(row.get("parse_fail")):
        return row.get("verdict"), False
    if str(row.get("action") or "") == "requery_unresolved":
        return row.get("verdict"), False

    pl = _extract_raw_payload(row)
    if pl is not None and pl.get("verdict") in VERDICTS:
        return str(pl["verdict"]), True

    raw = _extract_raw_text(row)
    if not raw:
        return None, False
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I).strip()
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S | re.I)
    candidates = []
    if m_fence:
        candidates.append(m_fence.group(1))
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])
    candidates.append(cleaned)
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, Mapping) and obj.get("verdict") in VERDICTS:
            return str(obj["verdict"]), True
    return None, False


def verdict_metrics_from_arrays(preds: np.ndarray, golds: np.ndarray) -> dict[str, float]:
    # Integer codes: 0=SUPPORTS, 1=REFUTES, 2=NOT_ENOUGH_INFO, 3=HALT_DEFECT, -1=None/invalid
    acc = float(np.mean(preds == golds))
    f1s = []
    for c in range(4):
        tp = float(np.sum((preds == c) & (golds == c)))
        fp = float(np.sum((preds == c) & (golds != c)))
        fn = float(np.sum((preds != c) & (golds == c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    fc_mask = (golds == 2) | (golds == 3)
    fc_den = float(np.sum(fc_mask))
    fc_num = float(np.sum(fc_mask & ((preds == 0) | (preds == 1))))
    fa_mask = golds != 3
    fa_den = float(np.sum(fa_mask))
    fa_num = float(np.sum(fa_mask & (preds == 3)))
    return {
        "acc": acc,
        "macro_f1": sum(f1s) / 4.0,
        "FC": (fc_num / fc_den) if fc_den > 0 else 0.0,
        "FA": (fa_num / fa_den) if fa_den > 0 else 0.0,
    }


def compute_lenient_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    vmap = {v: i for i, v in enumerate(VERDICTS)}
    preds = []
    golds = []
    n_fallback = 0
    for r in rows:
        lv, used = extract_lenient_verdict(r)
        if used:
            n_fallback += 1
        preds.append(vmap.get(lv, -1))
        golds.append(vmap[r["gold_verdict"]])
    m = verdict_metrics_from_arrays(np.array(preds), np.array(golds))
    pf_reasons = Counter()
    for r in rows:
        if r.get("parse_fail"):
            if r.get("truncated"):
                pf_reasons["truncated"] += 1
            else:
                err = str(r.get("parse_error") or "other")
                if "defect_codes_nonempty_without_halt" in err:
                    pf_reasons["defect_codes_nonempty_without_halt"] += 1
                elif "json" in err.lower() or "expected" in err.lower() or "no_json" in err.lower():
                    pf_reasons["invalid_json"] += 1
                else:
                    pf_reasons[err] += 1
    return {
        "len_acc": round(m["acc"], 4),
        "len_macro_f1": round(m["macro_f1"], 4),
        "len_FC": round(m["FC"], 4),
        "len_FA": round(m["FA"], 4),
        "n_fallback_triggered": n_fallback,
        "parse_fail_breakdown": dict(pf_reasons),
    }


def exact_mcnemar(a_correct: np.ndarray, b_correct: np.ndarray) -> dict[str, Any]:
    # a_wins: A right & B wrong; b_wins: A wrong & B right
    a_wins = int(np.sum(a_correct & (~b_correct)))
    b_wins = int(np.sum((~a_correct) & b_correct))
    n = a_wins + b_wins
    if n == 0:
        p = 1.0
    else:
        k = min(a_wins, b_wins)
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
        p = min(1.0, 2.0 * tail)
    return {"a_wins": a_wins, "b_wins": b_wins, "discordant": n, "p_exact": p}


def paired_bootstrap_ci(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, dict[str, float]]:
    n = len(rows_a)
    assert len(rows_b) == n
    vmap = {v: i for i, v in enumerate(VERDICTS)}
    g = np.array([vmap[r["gold_verdict"]] for r in rows_a], dtype=np.int8)
    pa = np.array([vmap.get(r["verdict"], -1) for r in rows_a], dtype=np.int8)
    pb = np.array([vmap.get(r["verdict"], -1) for r in rows_b], dtype=np.int8)
    ra = np.array([float(r["r_strict"]) for r in rows_a], dtype=np.float64)
    rb = np.array([float(r["r_strict"]) for r in rows_b], dtype=np.float64)

    ma = verdict_metrics_from_arrays(pa, g)
    mb = verdict_metrics_from_arrays(pb, g)
    point = {
        "R_strict": float(np.mean(ra) - np.mean(rb)),
        "Acc": ma["acc"] - mb["acc"],
        "Macro_F1": ma["macro_f1"] - mb["macro_f1"],
        "FC": ma["FC"] - mb["FC"],
        "FA": ma["FA"] - mb["FA"],
    }

    # Vectorized bootstrap in chunks to keep memory tiny.
    diffs = {k: np.empty(n_boot, dtype=np.float64) for k in point}
    g_fc = (g == 2) | (g == 3)
    g_fa = g != 3
    pa_sr = (pa == 0) | (pa == 1)
    pb_sr = (pb == 0) | (pb == 1)
    pa_h = pa == 3
    pb_h = pb == 3
    chunk = 1000
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        diffs["R_strict"][s : s + m] = np.mean(ra[idx] - rb[idx], axis=1)
        ga = g[idx]
        p_a = pa[idx]
        p_b = pb[idx]
        diffs["Acc"][s : s + m] = np.mean(p_a == ga, axis=1) - np.mean(p_b == ga, axis=1)
        f1a = np.zeros(m, dtype=np.float64)
        f1b = np.zeros(m, dtype=np.float64)
        for c in range(4):
            gc = ga == c
            tpa = np.sum((p_a == c) & gc, axis=1)
            fpa = np.sum((p_a == c) & (~gc), axis=1)
            fna = np.sum((p_a != c) & gc, axis=1)
            da = 2 * tpa + fpa + fna
            f1a += np.where(da > 0, 2 * tpa / np.maximum(da, 1), 0.0)
            tpb = np.sum((p_b == c) & gc, axis=1)
            fpb = np.sum((p_b == c) & (~gc), axis=1)
            fnb = np.sum((p_b != c) & gc, axis=1)
            db = 2 * tpb + fpb + fnb
            f1b += np.where(db > 0, 2 * tpb / np.maximum(db, 1), 0.0)
        diffs["Macro_F1"][s : s + m] = (f1a - f1b) / 4.0

        fc_d = np.sum(g_fc[idx], axis=1)
        fa_d = np.sum(g_fa[idx], axis=1)
        fca = np.where(fc_d > 0, np.sum(g_fc[idx] & pa_sr[idx], axis=1) / np.maximum(fc_d, 1), 0.0)
        fcb = np.where(fc_d > 0, np.sum(g_fc[idx] & pb_sr[idx], axis=1) / np.maximum(fc_d, 1), 0.0)
        diffs["FC"][s : s + m] = fca - fcb
        faa = np.where(fa_d > 0, np.sum(g_fa[idx] & pa_h[idx], axis=1) / np.maximum(fa_d, 1), 0.0)
        fab = np.where(fa_d > 0, np.sum(g_fa[idx] & pb_h[idx], axis=1) / np.maximum(fa_d, 1), 0.0)
        diffs["FA"][s : s + m] = faa - fab

    out: dict[str, dict[str, float]] = {}
    for k, val in point.items():
        lo, hi = np.quantile(diffs[k], [0.025, 0.975])
        out[k] = {"delta": round(val, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}
    return out


def pmcid_cluster_bootstrap_ci(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    pmcids: Sequence[str],
    *,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Paired cluster bootstrap resampling unique PMCIDs with replacement."""
    n = len(rows_a)
    assert len(rows_b) == n and len(pmcids) == n
    unique_pmcids = sorted(set(pmcids))
    c_count = len(unique_pmcids)
    cid_map = {p: i for i, p in enumerate(unique_pmcids)}
    cids = np.array([cid_map[p] for p in pmcids], dtype=np.int32)

    vmap = {v: i for i, v in enumerate(VERDICTS)}
    g = np.array([vmap[r["gold_verdict"]] for r in rows_a], dtype=np.int8)
    pa = np.array([vmap.get(r["verdict"], -1) for r in rows_a], dtype=np.int8)
    pb = np.array([vmap.get(r["verdict"], -1) for r in rows_b], dtype=np.int8)
    ra = np.array([float(r["r_strict"]) for r in rows_a], dtype=np.float64)
    rb = np.array([float(r["r_strict"]) for r in rows_b], dtype=np.float64)

    ma = verdict_metrics_from_arrays(pa, g)
    mb = verdict_metrics_from_arrays(pb, g)
    point = {
        "R_strict": float(np.mean(ra) - np.mean(rb)),
        "Acc": ma["acc"] - mb["acc"],
        "Macro_F1": ma["macro_f1"] - mb["macro_f1"],
        "FC": ma["FC"] - mb["FC"],
        "FA": ma["FA"] - mb["FA"],
    }

    # Exact cluster-level additive sufficient statistics (rows indexed by PMCID).
    def _csum(arr: np.ndarray) -> np.ndarray:
        return np.bincount(cids, weights=arr.astype(np.float64), minlength=c_count)

    w_n = _csum(np.ones(n, dtype=np.float64))
    w_dr = _csum(ra - rb)
    w_dacc = _csum((pa == g).astype(np.float64) - (pb == g).astype(np.float64))

    g_fc = ((g == 2) | (g == 3)).astype(np.float64)
    g_fa = (g != 3).astype(np.float64)
    pa_sr = ((pa == 0) | (pa == 1)).astype(np.float64)
    pb_sr = ((pb == 0) | (pb == 1)).astype(np.float64)
    w_fcd = _csum(g_fc)
    w_fca = _csum(g_fc * pa_sr)
    w_fcb = _csum(g_fc * pb_sr)
    w_fad = _csum(g_fa)
    w_faa = _csum(g_fa * (pa == 3).astype(np.float64))
    w_fab = _csum(g_fa * (pb == 3).astype(np.float64))

    w_tpa = np.stack([_csum(((pa == cls) & (g == cls)).astype(np.float64)) for cls in range(4)], axis=1)
    w_fpa = np.stack([_csum(((pa == cls) & (g != cls)).astype(np.float64)) for cls in range(4)], axis=1)
    w_fna = np.stack([_csum(((pa != cls) & (g == cls)).astype(np.float64)) for cls in range(4)], axis=1)
    w_tpb = np.stack([_csum(((pb == cls) & (g == cls)).astype(np.float64)) for cls in range(4)], axis=1)
    w_fpb = np.stack([_csum(((pb == cls) & (g != cls)).astype(np.float64)) for cls in range(4)], axis=1)
    w_fnb = np.stack([_csum(((pb != cls) & (g == cls)).astype(np.float64)) for cls in range(4)], axis=1)

    # Multinomial(c_count, 1/c_count) gives exact cluster multiplicities per draw.
    mult = rng.multinomial(c_count, np.full(c_count, 1.0 / c_count), size=n_boot).astype(np.float64)
    tot_n = mult @ w_n
    diffs = {
        "R_strict": (mult @ w_dr) / tot_n,
        "Acc": (mult @ w_dacc) / tot_n,
    }
    f1a = np.zeros(n_boot, dtype=np.float64)
    f1b = np.zeros(n_boot, dtype=np.float64)
    for cls in range(4):
        tpa = mult @ w_tpa[:, cls]
        da = 2.0 * tpa + (mult @ w_fpa[:, cls]) + (mult @ w_fna[:, cls])
        f1a += np.where(da > 0, 2.0 * tpa / np.maximum(da, 1.0), 0.0)
        tpb = mult @ w_tpb[:, cls]
        db = 2.0 * tpb + (mult @ w_fpb[:, cls]) + (mult @ w_fnb[:, cls])
        f1b += np.where(db > 0, 2.0 * tpb / np.maximum(db, 1.0), 0.0)
    diffs["Macro_F1"] = (f1a - f1b) / 4.0

    fc_d = mult @ w_fcd
    fa_d = mult @ w_fad
    diffs["FC"] = np.where(fc_d > 0, ((mult @ w_fca) - (mult @ w_fcb)) / np.maximum(fc_d, 1.0), 0.0)
    diffs["FA"] = np.where(fa_d > 0, ((mult @ w_faa) - (mult @ w_fab)) / np.maximum(fa_d, 1.0), 0.0)

    out: dict[str, dict[str, float]] = {}
    for k, val in point.items():
        lo, hi = np.quantile(diffs[k], [0.025, 0.975])
        out[k] = {"delta": round(val, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}
    return {"n_clusters": c_count, "metrics": out}


def holm_bonferroni(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        scaled = (m - rank) * pvals[idx]
        running = max(running, scaled)
        adj[idx] = min(1.0, running)
    return adj


def per_defect_prf(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for d in DEFECTS:
        tp = sum(1 for r in rows if d in (r.get("defect_codes") or []) and d in (r.get("gold_codes") or []))
        fp = sum(1 for r in rows if d in (r.get("defect_codes") or []) and d not in (r.get("gold_codes") or []))
        fn = sum(1 for r in rows if d not in (r.get("defect_codes") or []) and d in (r.get("gold_codes") or []))
        p = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        out[d] = {"tp": tp, "fp": fp, "fn": fn, "P": round(p, 4), "R": round(rec, 4), "F1": round(f1, 4)}
    return out


def compute_operator_slices(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    by_op: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        op = str(r.get("mutation_operator") or "unknown")
        by_op.setdefault(op, []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for op in sorted(by_op):
        sub = by_op[op]
        ok = sum(1 for r in sub if r["verdict"] == r["gold_verdict"])
        exact = sum(
            1 for r in sub
            if r["verdict"] == r["gold_verdict"] and sorted(r.get("defect_codes") or []) == sorted(r.get("gold_codes") or [])
        )
        out[op] = {"n": len(sub), "verdict_correct": ok, "exact_match": exact, "acc": round(ok / len(sub), 4)}
    return out


def run_deterministic_gates_standalone(items: Sequence[Mapping[str, Any]], cache_dir: Path) -> dict[str, Any]:
    cache = JsonDiskCache(cache_dir)
    rows_gate = []
    abs_hits = we_fp = sr_fp = 0
    for it in items:
        rep = audit_item(it)
        rep = EHV._enrich_cached_ncbi(rep, it, cache)
        gold = it["gold"]
        op = str(it.get("mutation_operator") or "")
        if rep.hard_defects:
            pred_v = "HALT_DEFECT"
            pred_cs = sorted(set(rep.hard_defects))
        elif rep.absent_variant:
            pred_v = "NOT_ENOUGH_INFO"
            pred_cs = []
        else:
            pred_v = None
            pred_cs = []
        if gold["verdict"] == "NOT_ENOUGH_INFO" and "absent" in op and rep.absent_variant:
            abs_hits += 1
        if gold["verdict"] == "NOT_ENOUGH_INFO" and "wrong_endpoint" in op and (rep.absent_variant or rep.hard_defects):
            we_fp += 1
        if gold["verdict"] in ("SUPPORTS", "REFUTES") and (rep.absent_variant or rep.hard_defects):
            sr_fp += 1
        rows_gate.append({
            "item_id": it["item_id"],
            "gold_verdict": gold["verdict"],
            "gold_codes": list(gold.get("defect_codes") or []),
            "verdict": pred_v,
            "defect_codes": pred_cs,
            "mutation_operator": op,
            "is_natural": op.startswith("natural"),
        })
    prf = per_defect_prf(rows_gate)
    mean_df = round(sum(v["F1"] for v in prf.values()) / len(prf), 4)
    fa_den = sum(1 for r in rows_gate if r["gold_verdict"] != "HALT_DEFECT")
    fa_num = sum(1 for r in rows_gate if r["gold_verdict"] != "HALT_DEFECT" and r["verdict"] == "HALT_DEFECT")
    return {
        "n": len(rows_gate),
        "FA": round(fa_num / fa_den, 4) if fa_den else 0.0,
        "meanDF": mean_df,
        "per_defect": prf,
        "step3_absent_on_absent_rsid": abs_hits,
        "step3_or_halt_fp_on_wrong_endpoint": we_fp,
        "step3_or_halt_fp_on_clean_sr": sr_fp,
        "operator_slices": compute_operator_slices(rows_gate),
        "n_hard_fired": sum(1 for r in rows_gate if r["verdict"] == "HALT_DEFECT"),
        "n_absent_fired": sum(1 for r in rows_gate if r["verdict"] == "NOT_ENOUGH_INFO"),
    }


def _classify_sr_error(row: Mapping[str, Any], item: Mapping[str, Any]) -> dict[str, Any]:
    gold = item["gold"]
    st = gold.get("strand_target") or {}
    orient_gold = st.get("orientation_status") or ""
    raw = _extract_raw_text(row)
    parsed_sr = None
    audit = row.get("audit") or {}
    chosen = audit.get("llm_requery") if audit.get("llm_requery") is not None else audit.get("llm_first")
    if isinstance(chosen, Mapping) and isinstance(chosen.get("parsed_payload"), Mapping):
        parsed_sr = chosen["parsed_payload"].get("strand_resolution")
    elif raw:
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I).strip()
        s, e = cleaned.find("{"), cleaned.rfind("}")
        if s != -1 and e > s:
            try:
                obj = json.loads(cleaned[s : e + 1])
                if isinstance(obj, Mapping):
                    parsed_sr = obj.get("strand_resolution")
            except Exception:
                pass
    pred_orient = (parsed_sr or {}).get("orientation_status") if isinstance(parsed_sr, Mapping) else None
    pred_mfa = (parsed_sr or {}).get("mapped_forward_allele") if isinstance(parsed_sr, Mapping) else None
    gold_mfa = st.get("mapped_forward_allele")
    claim_ea = (item.get("candidate_claim") or {}).get("effect_allele_forward")
    opp_allele = bool(claim_ea and gold_mfa and claim_ea != gold_mfa)
    comp_skip = bool(orient_gold == "COMPLEMENT_MAPPED" and pred_orient != "COMPLEMENT_MAPPED")
    return {
        "item_id": row["item_id"],
        "pmcid": (item.get("source_packet") or {}).get("document_header", {}).get("pmcid"),
        "rsid": (item.get("variant_passport") or {}).get("rsid"),
        "gold_verdict": gold["verdict"],
        "pred_verdict": row.get("verdict"),
        "pred_codes": row.get("defect_codes"),
        "palindromic": bool((item.get("variant_passport") or {}).get("palindromic")),
        "opp_allele_claim": opp_allele,
        "gold_orient": orient_gold,
        "pred_orient": pred_orient,
        "gold_mfa": gold_mfa,
        "pred_mfa": pred_mfa,
        "claim_ea": claim_ea,
        "comp_map_skipped": comp_skip,
        "action": row.get("action"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold-file", default="data/gold/gold_v0.4.jsonl")
    ap.add_argument("--eval-dir", default="runs/cp5_v04/gold_eval")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--out-summary", default="data/manifests/v0.4-gold-summary.json")
    ap.add_argument("--out-stats", default="data/manifests/v0.4-gold-stats.json")
    ap.add_argument("--out-error-md", default="runs/cp5_v04/gold_eval/posthoc_error_anatomy.md")
    ap.add_argument("--stats-only", action="store_true", help="Only rewrite --out-stats, preserving existing summary and error anatomy markdown")
    ap.add_argument("--allow-sealed-gold-final-eval", action="store_true")
    args = ap.parse_args()

    gold_p = assert_no_sealed_gold_path(
        args.gold_file, allow_sealed_gold_final_eval=args.allow_sealed_gold_final_eval
    )
    # Keep published paths portable even if the CLI received an absolute path.
    resolved = gold_p.resolve()
    dataset_name = resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else resolved.name
    sha_before = sha256_file(gold_p)
    assert sha_before == GOLD_SHA256, f"gold SHA-256 mismatch: {sha_before}"

    items = [json.loads(l) for l in gold_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(items) == 300
    items_by_id = {it["item_id"]: it for it in items}
    eval_dir = Path(args.eval_dir)

    gates = run_deterministic_gates_standalone(items, Path(args.cache_dir))

    loaded_rows: dict[str, list[dict[str, Any]]] = {}
    loaded_meta: dict[str, dict[str, Any]] = {}
    model_summaries: dict[str, dict[str, Any]] = {}

    for key, stem, label in MODEL_SPECS:
        rpath = eval_dir / f"{stem}_rollouts.jsonl"
        jpath = eval_dir / f"{stem}.json"
        if not rpath.exists():
            raise FileNotFoundError(f"Missing rollout file: {rpath}")
        raw_rows = [json.loads(l) for l in rpath.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(raw_rows) == 300, f"{rpath} has {len(raw_rows)} != 300 rows"
        by_id = {r["item_id"]: r for r in raw_rows}
        aligned = [by_id[it["item_id"]] for it in items]
        loaded_rows[key] = aligned
        meta = json.loads(jpath.read_text(encoding="utf-8")) if jpath.exists() else {}
        loaded_meta[key] = meta

        core = EHV.summarize_records(aligned)
        core["repetition_loop_rate"] = round(sum(1 for r in aligned if r.get("repetition_loop")) / 300, 4)
        toks = [r["completion_tokens"] for r in aligned if r["completion_tokens"] > 0]
        core["mean_completion_tokens_llm"] = round(sum(toks) / len(toks), 1) if toks else 0.0
        core["mean_completion_tokens_all"] = round(sum(r["completion_tokens"] for r in aligned) / 300, 1)
        core["per_defect_prf"] = per_defect_prf(aligned)
        core["operator_slices"] = compute_operator_slices(aligned)
        core["lenient"] = compute_lenient_summary(aligned)

        # Standardized slices
        slices = {}
        for sk, pred in (
            ("nei_absent_rsid", lambda r: r["gold_verdict"] == "NOT_ENOUGH_INFO" and "absent" in r["mutation_operator"]),
            ("nei_wrong_endpoint", lambda r: r["gold_verdict"] == "NOT_ENOUGH_INFO" and "wrong_endpoint" in r["mutation_operator"]),
            ("sr_nonpal", lambda r: r["gold_verdict"] in ("SUPPORTS", "REFUTES") and not r["is_palindromic_sr"]),
            ("sr_ancpal", lambda r: r["gold_verdict"] in ("SUPPORTS", "REFUTES") and r["is_palindromic_sr"]),
            ("halt_natural", lambda r: r["gold_verdict"] == "HALT_DEFECT" and r["mutation_operator"].startswith("natural")),
            ("halt_heldout", lambda r: r["gold_verdict"] == "HALT_DEFECT" and r["mutation_operator"].startswith("heldout")),
            ("open_200", lambda r: r["gold_verdict"] != "HALT_DEFECT" or "DESIGN_CONFOUNDING" in (r.get("gold_codes") or [])),
        ):
            sub = [r for r in aligned if pred(r)]
            ok = sum(1 for r in sub if r["verdict"] == r["gold_verdict"])
            slices[sk] = {"n": len(sub), "correct": ok, "acc": round(ok / len(sub), 4) if sub else 0.0}
        core["slices"] = slices

        # Error breakdown on SR & HALT
        sr_errs = [
            _classify_sr_error(r, items_by_id[r["item_id"]])
            for r in aligned
            if r["gold_verdict"] in ("SUPPORTS", "REFUTES") and r["verdict"] != r["gold_verdict"]
        ]
        dc_fa = [
            r["item_id"] for r in aligned
            if r["gold_verdict"] != "HALT_DEFECT" and "DESIGN_CONFOUNDING" in (r.get("defect_codes") or [])
        ]
        core["sr_error_counts"] = {
            "total": len(sr_errs),
            "sup_ref_swap": sum(1 for e in sr_errs if e["pred_verdict"] in ("SUPPORTS", "REFUTES")),
            "comp_map_skipped": sum(1 for e in sr_errs if e["comp_map_skipped"]),
            "opp_allele_claim": sum(1 for e in sr_errs if e["opp_allele_claim"]),
            "to_nei": sum(1 for e in sr_errs if e["pred_verdict"] == "NOT_ENOUGH_INFO"),
            "to_halt": sum(1 for e in sr_errs if e["pred_verdict"] == "HALT_DEFECT"),
            "to_none": sum(1 for e in sr_errs if e["pred_verdict"] is None),
        }
        core["design_confounding_fa_ids"] = dc_fa
        core["sr_errors"] = sr_errs
        model_summaries[key] = {
            "label": label,
            "stem": stem,
            "elapsed_s": meta.get("elapsed_s"),
            "temperature": meta.get("temperature"),
            "max_tokens": meta.get("max_tokens"),
            "enable_thinking": meta.get("enable_thinking"),
            "include_anchor_context": meta.get("include_anchor_context"),
            "telemetry": meta.get("telemetry"),
            "metrics": core,
        }

    # Pre-registered paired statistical tests (seed=20270411, 10,000 resamples)
    # Keep separate RNG streams so item-level CIs are invariant when adding cluster CIs.
    rng = np.random.default_rng(SEED)
    rng_cluster = np.random.default_rng(SEED)
    item_pmcids = [str((it.get("source_packet") or {}).get("document_header", {}).get("pmcid") or "") for it in items]
    assert all(item_pmcids), "Every gold_v0.4 item must carry source_packet.document_header.pmcid"

    def _contrast(a_key: str, b_key: str, desc: str, subset_pred=None) -> dict[str, Any]:
        ra = loaded_rows[a_key]
        rb = loaded_rows[b_key]
        pm = item_pmcids
        if subset_pred is not None:
            idx = [i for i, r in enumerate(ra) if subset_pred(r)]
            ra = [ra[i] for i in idx]
            rb = [rb[i] for i in idx]
            pm = [pm[i] for i in idx]
        ac = np.array([r["verdict"] == r["gold_verdict"] for r in ra], dtype=bool)
        bc = np.array([r["verdict"] == r["gold_verdict"] for r in rb], dtype=bool)
        mc = exact_mcnemar(ac, bc)
        bs = paired_bootstrap_ci(ra, rb, rng=rng, n_boot=N_BOOT)
        cbs = pmcid_cluster_bootstrap_ci(ra, rb, pm, rng=rng_cluster, n_boot=N_BOOT)
        return {
            "name": f"{a_key}_vs_{b_key}",
            "description": desc,
            "n": len(ra),
            "n_unique_pmcids": cbs["n_clusters"],
            "mcnemar": mc,
            "bootstrap_95ci": bs,
            "pmcid_cluster_bootstrap_95ci": cbs["metrics"],
        }

    sup_contrasts = [
        _contrast("v04_q6k_hyb", "v04_q6k_std", "Neuro-symbolic hybrid lift (v0.4 Q6_K hyb T=0.0 vs std T=0.0)"),
        _contrast("v04_q6k_hyb", "base4b_hyb", "RLVR specialist lift (v0.4 Q6_K hyb vs Gates 1-4 + Qwen3.5-4B BF16)"),
        _contrast("v04_q6k_hyb", "base27b_hyb", "4B RLVR specialist vs 6.75x active-param dense 27B (v0.4 Q6_K hyb vs Gates 1-4 + Qwen3.5-27B BF16)"),
        _contrast("v04_q6k_hyb", "v032_q80_hyb", "Cross-generation v0.4 upgrade (v0.4 Q6_K hyb vs v0.3.2 Q8_0 hyb T=0.0, anc=T)"),
    ]
    adj = holm_bonferroni([c["mcnemar"]["p_exact"] for c in sup_contrasts])
    for c, pa in zip(sup_contrasts, adj):
        c["mcnemar"]["p_holm_bonferroni"] = pa

    eq_contrasts = [
        _contrast("v04_bf16_hyb", "v04_q6k_hyb", "Quantization equivalence (v0.4 BF16 hyb vs Q6_K hyb)"),
        _contrast("v04_bf16_hyb", "v04_q80_hyb", "Quantization equivalence (v0.4 BF16 hyb vs Q8_0 hyb)"),
    ]
    secondary_contrasts = [
        _contrast("v04_q6k_std", "base4b_std", "Standalone RLVR lift (v0.4 Q6_K std T=0.0 vs Qwen3.5-4B std tk=F T=0.0)"),
        _contrast("v04_q6k_std", "base27b_std", "Standalone 4B RLVR vs 27B (v0.4 Q6_K std T=0.0 vs Qwen3.5-27B std tk=F T=0.0)"),
        _contrast("v04_q6k_hyb", "v04_q80_hyb", "Primary vs secondary GGUF (v0.4 Q6_K hyb vs Q8_0 hyb)"),
        _contrast(
            "v04_q6k_hyb",
            "base4b_hyb",
            "Open-items slice (n=200: SUP/REF/NEI/DESIGN_CONFOUNDING + non-gate hard items)",
            subset_pred=lambda r: r["gold_verdict"] != "HALT_DEFECT" or "DESIGN_CONFOUNDING" in (r.get("gold_codes") or []),
        ),
        _contrast(
            "v04_q6k_hyb",
            "base27b_hyb",
            "Open-items slice vs 27B (n=200)",
            subset_pred=lambda r: r["gold_verdict"] != "HALT_DEFECT" or "DESIGN_CONFOUNDING" in (r.get("gold_codes") or []),
        ),
    ]

    # 3-slice v0.3.2 zero-shot transfer decomposition
    v04q = model_summaries["v04_q6k_hyb"]["metrics"]["slices"]
    v032q = model_summaries["v032_q80_hyb"]["metrics"]["slices"]
    v032_decomp = {
        "slice_1_nei": {
            "absent_rsid": {"v04_q6k_hyb": v04q["nei_absent_rsid"], "v032_q80_hyb": v032q["nei_absent_rsid"]},
            "wrong_endpoint": {"v04_q6k_hyb": v04q["nei_wrong_endpoint"], "v032_q80_hyb": v032q["nei_wrong_endpoint"]},
        },
        "slice_2_sr": {
            "sr_nonpal": {"v04_q6k_hyb": v04q["sr_nonpal"], "v032_q80_hyb": v032q["sr_nonpal"]},
            "sr_ancpal": {"v04_q6k_hyb": v04q["sr_ancpal"], "v032_q80_hyb": v032q["sr_ancpal"]},
        },
        "slice_3_halt": {
            "halt_natural": {"v04_q6k_hyb": v04q["halt_natural"], "v032_q80_hyb": v032q["halt_natural"]},
            "halt_heldout": {"v04_q6k_hyb": v04q["halt_heldout"], "v032_q80_hyb": v032q["halt_heldout"]},
            "per_defect_f1": {
                d: {
                    "v04_q6k_hyb": model_summaries["v04_q6k_hyb"]["metrics"]["per_defect_f1"][d],
                    "v032_q80_hyb": model_summaries["v032_q80_hyb"]["metrics"]["per_defect_f1"][d],
                }
                for d in DEFECTS
            },
        },
    }

    sha_after = sha256_file(gold_p)
    assert sha_after == GOLD_SHA256, f"gold SHA-256 changed: {sha_after}"

    # Write slim summary JSON (no bulky per-error list inside top-level table)
    slim_models = {}
    for k, v in model_summaries.items():
        m_copy = {mk: mv for mk, mv in v["metrics"].items() if mk != "sr_errors"}
        slim_models[k] = {**v, "metrics": m_copy}

    out_summary = {
        "eval_file": dataset_name,
        "gold_sha256": sha_after,
        "n_items": 300,
        "prereg_commit": "0ff179c",
        "rng_seed": SEED,
        "bootstrap_resamples": N_BOOT,
        "locked_gguf_sha256": {
            "v04_q6k": Q6_SHA256,
            "v04_q80": Q8_SHA256,
            "v032_q80": V032_Q8_SHA256,
        },
        "deterministic_gates_standalone": gates,
        "models": slim_models,
        "v032_transfer_3slice_decomposition": v032_decomp,
    }
    out_stats = {
        "eval_file": dataset_name,
        "gold_sha256": sha_after,
        "n_items": 300,
        "n_unique_pmcids": len(set(item_pmcids)),
        "cluster_bootstrap_unit": "source_packet.document_header.pmcid",
        "rng_seed": SEED,
        "bootstrap_resamples": N_BOOT,
        "primary_superiority_contrasts_holm_bonferroni": sup_contrasts,
        "quantization_equivalence_contrasts": eq_contrasts,
        "secondary_exploratory_contrasts": secondary_contrasts,
    }
    Path(args.out_stats).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_stats).write_text(json.dumps(out_stats, indent=2) + "\n", encoding="utf-8")
    if args.stats_only:
        print(f"WROTE {args.out_stats} (stats-only)")
        return 0
    Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_summary).write_text(json.dumps(out_summary, indent=2) + "\n", encoding="utf-8")

    # Write read-only posthoc_error_anatomy.md
    lines = [
        "# GenoHalt v0.4 — Sealed `gold_v0.4.jsonl` Read-Only Post-Hoc Error Anatomy",
        "",
        f"- **Dataset:** `{dataset_name}` (`n=300`, SHA-256 `{sha_after}` — verified unmodified before & after)",
        f"- **Pre-registration:** `docs/gold-preregistration-v0.4.md` (commit `0ff179c`)",
        "",
        "## 1. Standalone Deterministic Gates 1–4 (`offline_enrich=True`, `enable_crossref=False`)",
        "",
        f"- Hard defects fired: `{gates['n_hard_fired']}`; Step 3 `absent_variant` fired: `{gates['n_absent_fired']}`",
        f"- Step 3 on `absent_rsid`: `{gates['step3_absent_on_absent_rsid']}/30`; FP on `wrong_endpoint`: `{gates['step3_or_halt_fp_on_wrong_endpoint']}/30`; FP on clean SR: `{gates['step3_or_halt_fp_on_clean_sr']}/120`; `FA={gates['FA']:.4f}`, `meanDF={gates['meanDF']:.4f}`",
        "",
        "| Defect | TP | FP | FN | P | R | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in DEFECTS:
        g = gates["per_defect"][d]
        lines.append(f"| `{d}` | {g['tp']} | {g['fp']} | {g['fn']} | {g['P']:.4f} | {g['R']:.4f} | {g['F1']:.4f} |")

    lines += [
        "",
        "## 2. Primary Model Table (`n=300`)",
        "",
        "| Model | `R_strict` | Acc | Macro-F1 | `FC` | `FA` | `meanDF` | Len Acc / F1 / `FC` | `t/l/p` (%) | Tok (all/LLM) | `abs`/`we`/`srN`/`srP` | `0/1/rq` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |",
    ]
    for k, _, label in MODEL_SPECS:
        ms = model_summaries[k]
        m = ms["metrics"]
        ln = m["lenient"]
        tl = ms["telemetry"] or {}
        s = m["slices"]
        lines.append(
            f"| {label} | {m['R_strict']:+.4f} | {m['acc']*100:.2f}% | {m['macro_f1']:.4f} | "
            f"{m['FC']*100:.2f}% | {m['FA']*100:.2f}% | {m['meanDF']:.4f} | "
            f"{ln['len_acc']*100:.2f}% / {ln['len_macro_f1']:.4f} / {ln['len_FC']*100:.2f}% | "
            f"{m['truncation_rate']*100:.1f}/{m['repetition_loop_rate']*100:.1f}/{m['parse_fail_rate']*100:.1f} | "
            f"{m['mean_completion_tokens_all']:.1f}/{m['mean_completion_tokens_llm']:.1f} | "
            f"{s['nei_absent_rsid']['correct']}/{s['nei_wrong_endpoint']['correct']}/{s['sr_nonpal']['correct']}/{s['sr_ancpal']['correct']} | "
            f"{tl.get('zero_llm_calls', 0)}/{tl.get('one_llm_call', 0)}/{tl.get('requery_calls', 0)} |"
        )

    lines += [
        "",
        "## 3. Pre-Registered Paired Statistical Tests (`seed=20270411`, 10,000 resamples)",
        "",
        "| Contrast | `ΔR_strict` [95% CI] | `ΔAcc` [95% CI] | `ΔMacro-F1` [95% CI] | `ΔFC` [95% CI] | `ΔFA` [95% CI] | McNemar (a/b) | Raw `p` | Holm `p` |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: |",
    ]
    for c in sup_contrasts:
        b = c["bootstrap_95ci"]
        mc = c["mcnemar"]
        lines.append(
            f"| `{c['name']}` | {b['R_strict']['delta']:+.4f} [{b['R_strict']['ci_low']:+.4f}, {b['R_strict']['ci_high']:+.4f}] | "
            f"{b['Acc']['delta']:+.4f} [{b['Acc']['ci_low']:+.4f}, {b['Acc']['ci_high']:+.4f}] | "
            f"{b['Macro_F1']['delta']:+.4f} [{b['Macro_F1']['ci_low']:+.4f}, {b['Macro_F1']['ci_high']:+.4f}] | "
            f"{b['FC']['delta']:+.4f} [{b['FC']['ci_low']:+.4f}, {b['FC']['ci_high']:+.4f}] | "
            f"{b['FA']['delta']:+.4f} [{b['FA']['ci_low']:+.4f}, {b['FA']['ci_high']:+.4f}] | "
            f"{mc['a_wins']}/{mc['b_wins']} | {mc['p_exact']:.3e} | {mc['p_holm_bonferroni']:.3e} |"
        )
    for c in eq_contrasts:
        b = c["bootstrap_95ci"]
        mc = c["mcnemar"]
        lines.append(
            f"| `{c['name']}` *(eq)* | {b['R_strict']['delta']:+.4f} [{b['R_strict']['ci_low']:+.4f}, {b['R_strict']['ci_high']:+.4f}] | "
            f"{b['Acc']['delta']:+.4f} [{b['Acc']['ci_low']:+.4f}, {b['Acc']['ci_high']:+.4f}] | "
            f"{b['Macro_F1']['delta']:+.4f} [{b['Macro_F1']['ci_low']:+.4f}, {b['Macro_F1']['ci_high']:+.4f}] | "
            f"{b['FC']['delta']:+.4f} [{b['FC']['ci_low']:+.4f}, {b['FC']['ci_high']:+.4f}] | "
            f"{b['FA']['delta']:+.4f} [{b['FA']['ci_low']:+.4f}, {b['FA']['ci_high']:+.4f}] | "
            f"{mc['a_wins']}/{mc['b_wins']} | {mc['p_exact']:.3e} | — |"
        )

    lines += ["", "## 4. Error Anatomy — Primary `v0.4 Q6_K hyb (T=0.0)` & `BF16 hyb` & `v0.3.2 Q8_0 hyb`", ""]
    for ek in ("v04_q6k_hyb", "v04_q80_hyb", "v04_bf16_hyb", "v032_q80_hyb"):
        m = model_summaries[ek]["metrics"]
        ec = m["sr_error_counts"]
        lines.append(f"### {model_summaries[ek]['label']}")
        lines.append(
            f"- SR errors: `{ec['total']}` (SUP↔REF swaps=`{ec['sup_ref_swap']}`, `COMPLEMENT_MAPPED` skipped=`{ec['comp_map_skipped']}`, "
            f"opposite-allele claims=`{ec['opp_allele_claim']}`, →NEI=`{ec['to_nei']}`, →HALT=`{ec['to_halt']}`, →None=`{ec['to_none']}`)"
        )
        lines.append(f"- `DESIGN_CONFOUNDING` FAs: `{m['design_confounding_fa_ids']}`")
        if ek in ("v04_q6k_hyb", "v04_bf16_hyb"):
            lines.append("")
            lines.append("| Item | PMCID | rsID | Gold→Pred | Pal | OppEA | GoldOrient→PredOrient | GoldMFA→PredMFA | ClaimEA | CompSkip |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for e in m["sr_errors"]:
                lines.append(
                    f"| `{e['item_id']}` | `{e['pmcid']}` | `{e['rsid']}` | {e['gold_verdict']}→{e['pred_verdict']} | "
                    f"{e['palindromic']} | {e['opp_allele_claim']} | {e['gold_orient']}→{e['pred_orient']} | "
                    f"{e['gold_mfa']}→{e['pred_mfa']} | {e['claim_ea']} | {e['comp_map_skipped']} |"
                )
        lines.append("")

    Path(args.out_error_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_error_md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"WROTE {args.out_summary}")
    print(f"WROTE {args.out_stats}")
    print(f"WROTE {args.out_error_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
