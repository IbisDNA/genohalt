"""Checkpoint 5 Stage 5C: merge winning val adapter and export text-only GGUFs (q8_0, q6_k, q4_k_m).

Explicitly deletes any emitted *mmproj*.gguf vision-projector file and writes byte sizes
and SHA-256 checksums for the text-only GGUFs to gguf-export-manifest.json.

Run on GPU (Colab A100/G4):
  PYTHONPATH=src python3 -m genohalt.train.export_gguf \
    --adapter runs/cp5/grpo_qwen35_4b/final_adapter \
    --out-dir runs/cp5/gguf_qwen35_4b
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from .config import BASE_MODEL, MAX_SEQ_LENGTH, assert_no_sealed_gold_path, verify_adapter_base_lineage

DEFAULT_QUANTS: tuple[str, ...] = ("q8_0", "q6_k", "q4_k_m")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_mmproj_and_manifest(
    out_dir: Path,
    *,
    base_model: str = BASE_MODEL,
    adapter: str = "",
    quants: Sequence[str] = DEFAULT_QUANTS,
    extra_scan_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Delete any emitted *mmproj*.gguf files and record sizes + SHA-256 for text-only GGUFs.

    Scans both ``out_dir`` and Unsloth's sibling ``f"{out_dir}_gguf"`` directory (plus any
    ``extra_scan_dirs``). Raises ``FileNotFoundError`` if zero text-only ``.gguf`` files are
    found so an empty manifest is never written silently.
    """
    scan_dirs: list[Path] = []
    for candidate in (out_dir, Path(f"{out_dir}_gguf"), *extra_scan_dirs):
        resolved = candidate.resolve()
        if resolved not in scan_dirs and candidate.exists():
            scan_dirs.append(resolved)

    removed_mmproj: list[str] = []
    kept: list[dict[str, Any]] = []
    seen_files: set[Path] = set()
    out_resolved = out_dir.resolve()
    parent_resolved = out_resolved.parent
    for sdir in scan_dirs:
        for p in sorted(sdir.rglob("*.gguf")):
            pr = p.resolve()
            if pr in seen_files:
                continue
            seen_files.add(pr)
            if "mmproj" in p.name.lower():
                removed_mmproj.append(p.name)
                p.unlink()
                continue
            try:
                rel = str(pr.relative_to(out_resolved))
            except ValueError:
                try:
                    rel = str(pr.relative_to(parent_resolved))
                except ValueError:
                    rel = str(pr)
            kept.append({
                "filename": rel,
                "bytes": pr.stat().st_size,
                "sha256": _sha256(pr),
            })

    if not kept:
        checked = ", ".join(str(d) for d in (out_dir, Path(f"{out_dir}_gguf"), *extra_scan_dirs))
        raise FileNotFoundError(f"No text-only .gguf files found in: {checked}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "stage": "5C_export_gguf",
        "base_model": base_model,
        "adapter": adapter,
        "requested_quants": list(quants),
        "scanned_dirs": [str(d) for d in scan_dirs],
        "removed_mmproj_files": removed_mmproj,
        "text_only_ggufs": kept,
    }
    (out_dir / "gguf-export-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CP5 Stage 5C: Merge LoRA and export text-only GGUFs")
    ap.add_argument("--adapter", required=True, help="Winning val LoRA adapter directory")
    ap.add_argument("--out-dir", default="runs/cp5/gguf_qwen35_4b")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH)
    ap.add_argument("--quants", nargs="+", default=list(DEFAULT_QUANTS))
    args = ap.parse_args(argv)

    adapter_dir = assert_no_sealed_gold_path(args.adapter)
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")
    verified_base = verify_adapter_base_lineage(adapter_dir, args.base_model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from unsloth import FastModel  # noqa: I001 — must precede transformers/trl/peft
    import torch

    # Load adapter folder directly via FastModel so save_pretrained_gguf merges cleanly.
    model, tokenizer = FastModel.from_pretrained(
        model_name=str(adapter_dir),
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )

    # Export all requested quants in one pass when Unsloth supports list form; fallback per quant.
    try:
        model.save_pretrained_gguf(str(out_dir), tokenizer, quantization_method=list(args.quants))
    except TypeError:
        for q in args.quants:
            model.save_pretrained_gguf(str(out_dir), tokenizer, quantization_method=q)

    manifest = strip_mmproj_and_manifest(
        out_dir, base_model=verified_base, adapter=str(adapter_dir), quants=args.quants
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
