"""Lean GenoHalt CLI: `python -m genohalt grade|gate|split`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import contracts as C, gate as GATE, grader as G, splitting as SP


def _load_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def cmd_gate(args: argparse.Namespace) -> int:
    items = _load_jsonl(args.dataset)
    for it in items:
        C.validate_dataset_item(it)
    passed, worst, top = GATE.run_trivial_policy_gate(items, max_allowed=args.max_allowed)
    result = {
        "items": len(items),
        "passed": passed,
        "max_allowed": args.max_allowed,
        "worst": {
            "policy": worst.policy_name, "verdict": worst.verdict,
            "defect_code": worst.defect_code, "quote": worst.quote_hint,
            "expected_reward": round(worst.expected_reward, 4),
        },
        "top": [
            {"expected_reward": round(p.expected_reward, 4), "policy": p.policy_name,
             "verdict": p.verdict, "defect_code": p.defect_code, "quote": p.quote_hint}
            for p in top
        ],
    }
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def cmd_split(args: argparse.Namespace) -> int:
    out = SP.check_split_disjointness(_load_jsonl(args.train), _load_jsonl(args.val), _load_jsonl(args.test))
    print(json.dumps(out, indent=2))
    return 0 if all(not v for v in out.values()) else 1


def cmd_grade(args: argparse.Namespace) -> int:
    item = json.loads(Path(args.item).read_text())
    completion = args.completion if args.completion is not None else sys.stdin.read()
    b = G.grade_completion(completion, item)
    print(json.dumps({
        "r_format": b.r_format, "r_verdict": b.r_verdict, "r_defect": b.r_defect,
        "r_grounding": b.r_grounding, "r_audit_fields": b.r_audit_fields, "total": b.total,
        "parse_error": b.parse_error, "fabricated": b.fabricated, "critical_hit": b.critical_hit,
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="genohalt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="validate items and run the brute-force trivial-policy gate")
    g.add_argument("dataset")
    g.add_argument("--max-allowed", type=float, default=C.DEFAULT_TRIVIAL_POLICY_MARGIN)
    g.set_defaults(func=cmd_gate)
    g = sub.add_parser("split", help="check split disjointness (component / pmcid / rsid)")
    g.add_argument("train"); g.add_argument("val"); g.add_argument("test")
    g.set_defaults(func=cmd_split)
    g = sub.add_parser("grade", help="grade one completion against one JSON item")
    g.add_argument("item"); g.add_argument("completion", nargs="?")
    g.set_defaults(func=cmd_grade)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
