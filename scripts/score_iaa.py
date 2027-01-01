#!/usr/bin/env python3
"""Deterministic inter-rater agreement (Cohen's kappa) scorer for blind double-coding.

Run ONLY after all 60 ratings are completed in runs/iaa/human_blind_ratings.jsonl.
Computes:
  - 4-class top-level verdict Cohen's kappa, percent agreement, and 4x4 confusion matrix
  - Binary HALT_DEFECT vs. non-HALT_DEFECT Cohen's kappa, percent agreement, and 2x2 matrix
  - Per-defect-code binary Cohen's kappa across all 60 items AND across the 24 gold HALT rows
  - Exact defect-code set agreement across the 24 gold HALT_DEFECT rows

Usage:
  python3 scripts/score_iaa.py \
    --ratings runs/iaa/human_blind_ratings.jsonl \
    --key data/gold/double_code_60_key.jsonl \
    --out data/gold/iaa_report.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RATINGS = ROOT / "runs" / "iaa" / "human_blind_ratings.jsonl"
DEFAULT_KEY = ROOT / "data" / "gold" / "double_code_60_key.jsonl"
DEFAULT_OUT = ROOT / "data" / "gold" / "iaa_report.json"

VERDICTS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "HALT_DEFECT")
DEFECT_CODES = (
    "PROVENANCE_UNVERIFIED",
    "VARIANT_IDENTITY_MISMATCH",
    "AMBIGUOUS_ORIENTATION",
    "TABLE_DEFECT",
    "DATA_INCONSISTENCY",
    "DESIGN_CONFOUNDING",
)


def cohens_kappa(y_true: Sequence[Any], y_pred: Sequence[Any], labels: Sequence[Any] | None = None) -> tuple[float | None, float]:
    """Return (cohens_kappa, percent_agreement). Kappa is None when p_e == 1.0 (degenerate)."""
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError(f"Mismatched or empty label sequences: {len(y_true)} vs {len(y_pred)}")
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    agree = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    p_o = agree / n
    ct = Counter(y_true)
    cp = Counter(y_pred)
    p_e = sum((ct[lbl] / n) * (cp[lbl] / n) for lbl in labels)
    if abs(1.0 - p_e) < 1e-12:
        return (None, p_o)
    return ((p_o - p_e) / (1.0 - p_e), p_o)


def _confusion_matrix(golds: Sequence[str], preds: Sequence[str], labels: Sequence[str]) -> dict[str, dict[str, int]]:
    mat = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(golds, preds):
        mat[g][p] += 1
    return mat


def _validate_rating_row(row: Mapping[str, Any]) -> tuple[str, str, tuple[str, ...]]:
    dc_id = str(row["dc_id"] if "dc_id" in row else row["blind_id"])
    v = str(row["verdict"])
    if v not in VERDICTS:
        raise ValueError(f"{dc_id}: invalid verdict {v!r}")
    codes = tuple(sorted({str(c) for c in (row.get("defect_codes") or [])}))
    bad = [c for c in codes if c not in DEFECT_CODES]
    if bad:
        raise ValueError(f"{dc_id}: invalid defect_codes {bad}")
    if v == "HALT_DEFECT" and not codes:
        raise ValueError(f"{dc_id}: HALT_DEFECT requires non-empty defect_codes")
    if v != "HALT_DEFECT" and codes:
        raise ValueError(f"{dc_id}: defect_codes must be empty when verdict={v!r}")
    return dc_id, v, codes


def score_iaa(
    ratings_rows: Sequence[Mapping[str, Any]],
    key_rows: Sequence[Mapping[str, Any]],
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    key_by_id: dict[str, tuple[str, str, tuple[str, ...]]] = {}
    for kr in key_rows:
        dc_id = str(kr["dc_id"] if "dc_id" in kr else kr["blind_id"])
        g = kr["gold"] if isinstance(kr.get("gold"), Mapping) else kr
        key_by_id[dc_id] = (
            str(kr.get("item_id", "")),
            str(g["verdict"]),
            tuple(sorted({str(c) for c in (g.get("defect_codes") or [])})),
        )

    rat_by_id: dict[str, tuple[str, tuple[str, ...], str]] = {}
    for rr in ratings_rows:
        dc_id, v, codes = _validate_rating_row(rr)
        if dc_id in rat_by_id:
            raise ValueError(f"Duplicate dc_id in ratings: {dc_id}")
        if dc_id not in key_by_id:
            raise ValueError(f"Unknown dc_id in ratings: {dc_id}")
        rat_by_id[dc_id] = (v, codes, str(rr.get("notes", "")))

    missing = sorted(set(key_by_id) - set(rat_by_id))
    if missing and not allow_partial:
        raise ValueError(f"Incomplete ratings ({len(rat_by_id)}/{len(key_by_id)}); missing {len(missing)} items (e.g. {missing[:5]})")

    shared = sorted(rat_by_id)
    gv = [key_by_id[k][1] for k in shared]
    hv = [rat_by_id[k][0] for k in shared]
    gc = [key_by_id[k][2] for k in shared]
    hc = [rat_by_id[k][1] for k in shared]

    v_kappa, v_agree = cohens_kappa(gv, hv, VERDICTS)

    gh = ["HALT_DEFECT" if v == "HALT_DEFECT" else "NON_HALT" for v in gv]
    hh = ["HALT_DEFECT" if v == "HALT_DEFECT" else "NON_HALT" for v in hv]
    h_kappa, h_agree = cohens_kappa(gh, hh, ("NON_HALT", "HALT_DEFECT"))

    per_defect_all: dict[str, Any] = {}
    halt_indices = [i for i, v in enumerate(gv) if v == "HALT_DEFECT"]
    per_defect_halt24: dict[str, Any] = {}
    for code in DEFECT_CODES:
        gt_all = [1 if code in cs else 0 for cs in gc]
        hp_all = [1 if code in cs else 0 for cs in hc]
        k_all, a_all = cohens_kappa(gt_all, hp_all, (0, 1))
        per_defect_all[code] = {
            "kappa": round(k_all, 4) if k_all is not None else None,
            "percent_agreement": round(a_all, 4),
            "tp": sum(1 for a, b in zip(gt_all, hp_all) if a == 1 and b == 1),
            "fp": sum(1 for a, b in zip(gt_all, hp_all) if a == 0 and b == 1),
            "fn": sum(1 for a, b in zip(gt_all, hp_all) if a == 1 and b == 0),
            "tn": sum(1 for a, b in zip(gt_all, hp_all) if a == 0 and b == 0),
        }
        if halt_indices:
            gt_h = [gt_all[i] for i in halt_indices]
            hp_h = [hp_all[i] for i in halt_indices]
            k_h, a_h = cohens_kappa(gt_h, hp_h, (0, 1))
            per_defect_halt24[code] = {
                "kappa": round(k_h, 4) if k_h is not None else None,
                "percent_agreement": round(a_h, 4),
                "tp": sum(1 for a, b in zip(gt_h, hp_h) if a == 1 and b == 1),
                "fp": sum(1 for a, b in zip(gt_h, hp_h) if a == 0 and b == 1),
                "fn": sum(1 for a, b in zip(gt_h, hp_h) if a == 1 and b == 0),
                "tn": sum(1 for a, b in zip(gt_h, hp_h) if a == 0 and b == 0),
            }

    exact_set_halt = sum(1 for i in halt_indices if gc[i] == hc[i])
    exact_set_all = sum(1 for i in range(len(shared)) if gv[i] == hv[i] and gc[i] == hc[i])

    disagreements = []
    for k in shared:
        item_id, gold_v, gold_c = key_by_id[k]
        hum_v, hum_c, notes = rat_by_id[k]
        if gold_v != hum_v or gold_c != hum_c:
            disagreements.append({
                "dc_id": k,
                "item_id": item_id,
                "gold_verdict": gold_v,
                "gold_defect_codes": list(gold_c),
                "human_verdict": hum_v,
                "human_defect_codes": list(hum_c),
                "human_notes": notes,
            })

    return {
        "n_key": len(key_by_id),
        "n_rated": len(shared),
        "partial": bool(missing),
        "verdict_4class": {
            "kappa": round(v_kappa, 4) if v_kappa is not None else None,
            "percent_agreement": round(v_agree, 4),
            "confusion_matrix_gold_rows_human_cols": _confusion_matrix(gv, hv, VERDICTS),
        },
        "halt_vs_nonhalt": {
            "kappa": round(h_kappa, 4) if h_kappa is not None else None,
            "percent_agreement": round(h_agree, 4),
            "confusion_matrix_gold_rows_human_cols": _confusion_matrix(gh, hh, ("NON_HALT", "HALT_DEFECT")),
        },
        "exact_verdict_and_code_set_agreement_all": round(exact_set_all / len(shared), 4),
        "exact_defect_code_set_agreement_on_gold_halt": {
            "n": len(halt_indices),
            "exact_matches": exact_set_halt,
            "rate": round(exact_set_halt / len(halt_indices), 4) if halt_indices else None,
        },
        "per_defect_binary_all_items": per_defect_all,
        "per_defect_binary_on_gold_halt": per_defect_halt24,
        "n_disagreements": len(disagreements),
        "disagreements": disagreements,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score blind double-coding Cohen's kappa (0 CU)")
    ap.add_argument("--ratings", type=Path, default=DEFAULT_RATINGS)
    ap.add_argument("--key", type=Path, default=DEFAULT_KEY)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--show-disagreements", action="store_true")
    args = ap.parse_args(argv)

    ratings_rows = [json.loads(line) for line in args.ratings.read_text().splitlines() if line.strip()]
    key_rows = [json.loads(line) for line in args.key.read_text().splitlines() if line.strip()]
    report = score_iaa(ratings_rows, key_rows, allow_partial=args.allow_partial)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    printable = dict(report)
    if not args.show_disagreements:
        printable.pop("disagreements", None)
    print(json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
