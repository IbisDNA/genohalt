#!/usr/bin/env python3
"""GenoHalt CLI: `genohalt verify` (deterministic 0-LLM) and `genohalt audit` (hybrid)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .client import DEFAULT_SERVER_URL, LlamaClient, run_hybrid_audit
from .ingest import DEFAULT_CACHE_DIR, JsonDiskCache, fetch_pmc_packet, hydrate_passport
from .verify import VerificationReport


def _load_items_file(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    obj = json.loads(raw)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        return [obj]
    raise ValueError(f"Unsupported packet JSON root in {path}")


def _build_claim(rsid: str, effect_allele: str, comparator: str, direction: str, endpoint: str) -> dict[str, Any]:
    ea = effect_allele.strip().upper()
    ca = comparator.strip().upper()
    d = direction.strip().lower()
    verb = "increases" if d == "increase" else "decreases"
    return {
        "claim_text": f"The {ea} allele at {rsid} {verb} the risk of {endpoint}.",
        "effect_allele_forward": ea,
        "comparator_allele_forward": ca,
        "phenotype": endpoint,
        "claimed_direction": d,
    }


def _parse_preferred_alleles(raw: str | None) -> set[str] | None:
    if raw is None or not str(raw).strip():
        return None
    parts = [p.strip().upper() for p in str(raw).replace(",", "/").replace(" ", "/").split("/") if p.strip()]
    uniq = sorted(set(parts))
    if len(uniq) != 2 or any(p not in ("A", "C", "G", "T") for p in uniq):
        raise ValueError(
            f"Invalid --preferred-alleles {raw!r}: expected exactly two distinct A/C/G/T bases (e.g. C/T or C,T)."
        )
    return set(uniq)


def _fetch_live_item(
    pmcid: str,
    rsid: str,
    *,
    effect_allele: str | None,
    preferred_alleles: set[str] | None = None,
    direction: str,
    endpoint: str,
    cache_dir: Path,
    offline: bool,
) -> dict[str, Any]:
    cache = JsonDiskCache(cache_dir)
    pkt_res = fetch_pmc_packet(pmcid, cache, offline=offline)
    if not pkt_res.ok:
        raise RuntimeError(f"PMC packet fetch failed for {pmcid}: {pkt_res.status} ({pkt_res.error})")
    pp_res = hydrate_passport(rsid, cache, preferred_alleles=preferred_alleles, offline=offline)
    if not pp_res.ok:
        raise RuntimeError(f"NCBI passport fetch failed for {rsid}: {pp_res.status} ({pp_res.error})")
    passport = pp_res.data
    fwd = passport["forward_alleles"]
    ea = (effect_allele or fwd[0]).strip().upper()
    ca = next((b for b in fwd if b != ea), fwd[0])
    return {
        "item_id": f"{pmcid}:{passport['rsid']}",
        "variant_passport": passport,
        "candidate_claim": _build_claim(passport["rsid"], ea, ca, direction, endpoint),
        "audit_spec": {"row_scope": "all_rows", "col_name": "reported_effect", "metric_name": "reported_effect"},
        "source_packet": pkt_res.data,
    }


def _print_verify_table(rows: list[tuple[str, VerificationReport]]) -> None:
    print(f"{'ID':24s} {'STATUS':8s} {'HARD_DEFECTS':32s} {'ADVISORY_FLAGS'}")
    print("-" * 96)
    for iid, rep in rows:
        hard = ",".join(rep.hard_defects) or "-"
        adv = ",".join(rep.advisory_flags) or "-"
        status = "DEFECT" if rep.hard_defects else ("ABSENT" if rep.absent_variant else "CLEAN")
        print(f"{iid[:24]:24s} {status:8s} {hard[:32]:32s} {adv}")


def _cmd_verify(args: argparse.Namespace) -> int:
    online = bool(args.online and not args.offline)
    if args.packet:
        items = _load_items_file(Path(args.packet))
    elif args.pmcid and args.rsid:
        items = [
            _fetch_live_item(
                args.pmcid,
                args.rsid,
                effect_allele=args.effect_allele,
                preferred_alleles=_parse_preferred_alleles(args.preferred_alleles),
                direction=args.direction,
                endpoint=args.endpoint,
                cache_dir=Path(args.cache_dir),
                offline=bool(args.offline),
            )
        ]
    else:
        raise ValueError("Provide either <packet.json|jsonl> or --pmcid PMC... --rsid rs...")

    results: list[tuple[str, VerificationReport]] = []
    json_records: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        iid = str(it.get("item_id") or f"item-{i:03d}")
        out = run_hybrid_audit(
            it["source_packet"],
            it["candidate_claim"],
            it["variant_passport"],
            audit_spec=it.get("audit_spec"),
            client=None,
            online=online,
            cache_dir=Path(args.cache_dir),
        )
        results.append((iid, out.verification))
        json_records.append({"item_id": iid, **out.verification.to_dict()})

    _print_verify_table(results)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(json_records, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {len(json_records)} report(s) to {out_p}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    online = not bool(args.offline)
    if args.packet:
        items = _load_items_file(Path(args.packet))
        online = bool(args.online and not args.offline)
    elif args.pmcid and args.rsid:
        items = [
            _fetch_live_item(
                args.pmcid,
                args.rsid,
                effect_allele=args.effect_allele,
                preferred_alleles=_parse_preferred_alleles(args.preferred_alleles),
                direction=args.direction,
                endpoint=args.endpoint,
                cache_dir=Path(args.cache_dir),
                offline=bool(args.offline),
            )
        ]
    else:
        raise ValueError("Provide either --packet <file> or --pmcid PMC... --rsid rs...")

    client = None if args.deterministic_only else LlamaClient(
        server_url=args.server_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    records: list[dict[str, Any]] = []
    print(f"{'ID':24s} {'VERDICT':16s} {'CODES':28s} {'ACTION':28s} {'LLM'}")
    print("-" * 106)
    for i, it in enumerate(items):
        iid = str(it.get("item_id") or f"item-{i:03d}")
        out = run_hybrid_audit(
            it["source_packet"],
            it["candidate_claim"],
            it["variant_passport"],
            audit_spec=it.get("audit_spec"),
            client=client,
            online=online,
            cache_dir=Path(args.cache_dir),
            strict_prompt_compat=not bool(args.include_anchor_hint),
        )
        codes = ",".join(out.defect_codes) or "-"
        v = out.verdict or "UNRESOLVED"
        print(f"{iid[:24]:24s} {v:16s} {codes[:28]:28s} {out.action[:28]:28s} {out.llm_calls}")
        records.append({"item_id": iid, **out.to_dict()})

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {len(records)} audit record(s) to {out_p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="genohalt", description="GenoHalt hybrid genomics literature auditor")
    sub = ap.add_subparsers(dest="command", required=True)

    pv = sub.add_parser("verify", help="Deterministic-only 0-LLM pre-check audit")
    pv.add_argument("packet", nargs="?", default=None, help="Input packet JSON or JSONL path")
    pv.add_argument("--pmcid", default=None)
    pv.add_argument("--rsid", default=None)
    pv.add_argument("--effect-allele", default=None)
    pv.add_argument("--preferred-alleles", default=None, help="Explicit biallelic pair for multiallelic rsIDs (e.g. C/T or C,T)")
    pv.add_argument("--direction", default="increase", choices=("increase", "decrease"))
    pv.add_argument("--endpoint", default="the reported phenotype")
    pv.add_argument("--online", action="store_true", help="Enable Crossref & NCBI Variation live enrichment")
    pv.add_argument("--offline", action="store_true", help="Never perform network requests (cache only)")
    pv.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    pv.add_argument("--json-out", default=None)
    pv.set_defaults(func=_cmd_verify)

    pa = sub.add_parser("audit", help="Full hybrid deterministic + local llama-server audit")
    pa.add_argument("--packet", default=None, help="Input packet JSON or JSONL path")
    pa.add_argument("--pmcid", default=None)
    pa.add_argument("--rsid", default=None)
    pa.add_argument("--effect-allele", default=None)
    pa.add_argument("--preferred-alleles", default=None, help="Explicit biallelic pair for multiallelic rsIDs (e.g. C/T or C,T)")
    pa.add_argument("--direction", default="increase", choices=("increase", "decrease"))
    pa.add_argument("--endpoint", default="the reported phenotype")
    pa.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    pa.add_argument("--model", default="genohalt-v04-s150-q6_k")
    pa.add_argument("--temperature", type=float, default=0.0)
    pa.add_argument("--max-tokens", type=int, default=768)
    pa.add_argument("--online", action="store_true")
    pa.add_argument("--offline", action="store_true")
    pa.add_argument("--deterministic-only", action="store_true")
    pa.add_argument("--include-anchor-hint", action="store_true")
    pa.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    pa.add_argument("--json-out", default=None)
    pa.set_defaults(func=_cmd_audit)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
