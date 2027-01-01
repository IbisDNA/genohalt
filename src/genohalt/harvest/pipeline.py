"""Checkpoint 1 harvest pipeline: GWAS seeds -> PMC XML -> passports -> triage summary.

Run from the repo root with the ``[harvest]`` extra installed:

    PYTHONPATH=src python -m genohalt.harvest.pipeline --min-accepted 50
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from . import gwas_v2, natural_screen, pmc_xml


def run(
    raw_dir: Path = Path("data/raw"),
    manifests_dir: Path = Path("data/manifests"),
    *,
    n_palindromic: int = 200,
    n_non_palindromic: int = 200,
    min_accepted: int = 50,
    max_attempts: int = 200,
    seed: int = 20270411,
    max_provenance: int = 40,
) -> dict[str, Any]:
    gwas_v2.ensure_snapshot(raw_dir)
    seeds = gwas_v2.build_seed_table(
        raw_dir,
        raw_dir / "seeds" / "gwas_seed_pairs.jsonl",
        n_palindromic=n_palindromic,
        n_non_palindromic=n_non_palindromic,
        seed=seed,
    )
    corpus = pmc_xml.harvest_corpus(seeds, raw_dir, manifests_dir, min_accepted=min_accepted, max_attempts=max_attempts)
    accepted = {row["pmcid"] for row in corpus["ledger"]}
    relevant = [s for s in seeds if s.get("pmcid") in accepted]
    passports = gwas_v2.build_passports_for_seeds(relevant, raw_dir / "cache", max_rsids=n_palindromic + n_non_palindromic)
    (raw_dir / "seeds" / "passports.json").write_text(json.dumps(passports))

    flags: list[dict[str, Any]] = []
    for row in corpus["ledger"]:
        path = raw_dir / "pmc_xml" / f"{row['pmcid']}.xml"
        if not path.exists():
            continue
        article = pmc_xml.parse_jats(path.read_bytes())
        article["pmcid"] = row["pmcid"]
        flags.extend(natural_screen.screen_article(article, passports))
    natural_screen.write_triage_summary(flags, manifests_dir / "triage-summary.csv")

    provenance = pmc_xml.harvest_provenance_candidates(raw_dir, manifests_dir, max_candidates=max_provenance)
    summary = {
        "seed_pairs": len(seeds),
        "seed_pairs_palindromic": sum(1 for s in seeds if s.get("palindromic")),
        "unique_pmcids": len({s["pmcid"] for s in seeds if s.get("pmcid")}),
        "attempted": corpus["attempted"],
        "accepted_articles": len(corpus["ledger"]),
        "rejected_articles": len(corpus["rejects"]),
        "reject_reasons": dict(Counter(r["reason"] for r in corpus["rejects"])),
        "license_classes": dict(Counter(r["license_class"] for r in corpus["ledger"])),
        "passports_built": len(passports),
        "passports_palindromic": sum(1 for p in passports.values() if p.get("palindromic")),
        "triage_flags": len(flags),
        "triage_rules": dict(Counter(f["rule"] for f in flags)),
        "provenance_candidates": provenance["fetched"],
    }
    (manifests_dir / "checkpoint1-summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--manifests-dir", default="data/manifests")
    ap.add_argument("--min-accepted", type=int, default=50)
    ap.add_argument("--max-attempts", type=int, default=200)
    args = ap.parse_args()
    print(json.dumps(run(Path(args.raw_dir), Path(args.manifests_dir), min_accepted=args.min_accepted, max_attempts=args.max_attempts), indent=2))


if __name__ == "__main__":
    main()
