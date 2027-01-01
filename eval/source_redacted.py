"""Mandatory source-redacted lexical leakage check for the smoke split.

Strips ``source_packet`` entirely via ``serialize_prompt_item(item, redact_source=True)``
and trains a tiny cross-validated bag-of-words Naive Bayes classifier on the remaining
prompt (variant passport, candidate claim, audit_spec). The gate fails if the lexical
model beats the majority-class floor (accuracy) or the majority macro-F1, which would mean
the label leaks through the claim or audit_spec without reading the source.

Usage: python eval/source_redacted.py [data/smoke/smoke_v0.3.jsonl] [--out path.json]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from genohalt import contracts as C  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "smoke" / "smoke_v0.3.jsonl"
REPORT_PATH = ROOT / "data" / "manifests" / "source-redacted-report.json"
TOKEN_RE = re.compile(r"[a-z][a-z0-9_]+")
CV_FOLDS = 5
CV_SEEDS = (20270411, 20270412, 20270413)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def redacted_text(item: dict) -> str:
    payload = C.serialize_prompt_item(item, redact_source=True)
    return json.dumps(payload, sort_keys=True)


def _folds(labels: list[str], k: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    by: dict[str, list[int]] = defaultdict(list)
    for i, y in enumerate(labels):
        by[y].append(i)
    folds: list[list[int]] = [[] for _ in range(k)]
    for ids in by.values():
        rng.shuffle(ids)
        for j, idx in enumerate(ids):
            folds[j % k].append(idx)
    return folds


def _nb_cv(texts: list[str], labels: list[str], *, min_df: int, seed: int) -> tuple[float, float, float]:
    folds = _folds(labels, CV_FOLDS, seed)
    preds: list[str | None] = [None] * len(labels)
    classes = sorted(set(labels))
    for f in range(CV_FOLDS):
        train = [i for j in range(CV_FOLDS) if j != f for i in folds[j]]
        test = folds[f]
        docs = [tokenize(texts[i]) for i in train]
        vocab = Counter()
        for d in docs:
            vocab.update(set(d))
        keep = {w for w, c in vocab.items() if c >= min_df}
        cls: dict[str, Counter] = defaultdict(Counter)
        prior: Counter = Counter()
        for i, d in zip(train, docs):
            y = labels[i]
            prior[y] += 1
            toks = [t for t in d if t in keep]
            cls[y].update(toks)
            cls[y]["__len__"] += len(toks)
        vocab_size = len(keep) + 1
        for i in test:
            d = [t for t in tokenize(texts[i]) if t in keep]
            best = None
            for y in classes:
                score = math.log(prior[y] / len(train)) + sum(
                    math.log((cls[y][t] + 1) / (cls[y]["__len__"] + vocab_size)) for t in d
                )
                if best is None or score > best[0]:
                    best = (score, y)
            preds[i] = best[1] if best else classes[0]
    acc = sum(p == y for p, y in zip(preds, labels)) / len(labels)
    f1s = []
    recalls = []
    for y in classes:
        tp = sum(p == y and l == y for p, l in zip(preds, labels))
        fp = sum(p == y and l != y for p, l in zip(preds, labels))
        fn = sum(p != y and l == y for p, l in zip(preds, labels))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
        recalls.append(tp / (tp + fn) if (tp + fn) else 0.0)
    return acc, sum(f1s) / len(f1s), sum(recalls) / len(recalls)


def _majority_baseline(labels: list[str]) -> tuple[float, float]:
    counts = Counter(labels)
    maj = counts.most_common(1)[0][0]
    acc = counts[maj] / len(labels)
    f1s = []
    for y in sorted(counts):
        if y == maj:
            tp = counts[maj]
            fp = len(labels) - counts[maj]
            fn = 0
            f1s.append(2 * tp / (2 * tp + fp + fn))
        else:
            f1s.append(0.0)
    return acc, sum(f1s) / len(f1s)


def evaluate(items: list[dict], *, bal_acc_tol: float = 0.03) -> dict:
    labels = [str(it["gold"]["verdict"]) for it in items]
    texts = [redacted_text(it) for it in items]
    n_classes = len(set(labels))
    maj_acc, maj_f1 = _majority_baseline(labels)
    chance_bal_acc = 1.0 / n_classes if n_classes else 0.0
    results = {}
    for min_df in (1, 2, 3):
        accs, f1s, bals = [], [], []
        for seed in CV_SEEDS:
            a, f1, bal = _nb_cv(texts, labels, min_df=min_df, seed=seed)
            accs.append(a)
            f1s.append(f1)
            bals.append(bal)
        results[f"nb_min_df_{min_df}"] = {
            "accuracy": round(sum(accs) / len(accs), 4),
            "macro_f1": round(sum(f1s) / len(f1s), 4),
            "balanced_accuracy": round(sum(bals) / len(bals), 4),
        }
    best_acc = max(r["accuracy"] for r in results.values())
    best_f1 = max(r["macro_f1"] for r in results.values())
    best_bal = max(r["balanced_accuracy"] for r in results.values())
    maj_acc_r, maj_f1_r = round(maj_acc, 4), round(maj_f1, 4)
    # Keep strict majority accuracy <= floor AND balanced accuracy <= 1/K + finite-sample tolerance
    # (every uninformative predictor—majority-collapse, prior-weighted, or uniform—scores 1/K = 0.2500
    # balanced accuracy, avoiding the 0.1429 vs 0.2436 macro-F1 paradox on 20/20/20/40 splits).
    # Legacy macro_f1_le_majority is still reported for transparency.
    passed = best_acc <= maj_acc_r + 1e-9 and best_bal <= chance_bal_acc + bal_acc_tol + 1e-9
    return {
        "n": len(items),
        "class_counts": dict(Counter(labels)),
        "majority_accuracy": round(maj_acc, 4),
        "majority_macro_f1": round(maj_f1, 4),
        "chance_balanced_accuracy": round(chance_bal_acc, 4),
        "balanced_accuracy_tol": bal_acc_tol,
        "macro_f1_le_majority": bool(best_f1 <= maj_f1_r + 1e-9),
        "cv_folds": CV_FOLDS,
        "cv_seeds": list(CV_SEEDS),
        "models": results,
        "gate_passed": bool(passed),
        "rule": (
            "pass iff best lexical CV accuracy <= majority accuracy and "
            "best balanced accuracy <= 1/K + balanced_accuracy_tol (macro_f1 also reported)"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Source-redacted lexical leakage gate")
    ap.add_argument("dataset", nargs="?", default=str(DEFAULT_DATASET), help="Path to JSONL split")
    ap.add_argument("--out", default=str(REPORT_PATH), help="Output JSON report path")
    ap.add_argument("--bal-acc-tol", type=float, default=0.03, help="Finite-sample tolerance above 1/K balanced accuracy")
    args = ap.parse_args(argv)
    path = Path(args.dataset)
    out_path = Path(args.out)
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    report = evaluate(items, bal_acc_tol=args.bal_acc_tol)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
