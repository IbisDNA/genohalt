#!/usr/bin/env bash
# GenoHalt v0.4 (M2) Stage 5C: export stock Q8_0 and Q6_K text-only GGUFs from winning
# Stage 5B checkpoint merged against /tmp/sft_v04_merged_16bit.
# Drops *mmproj*.gguf, renames with exact checkpoint lineage, writes SHA-256 manifest.
set -euo pipefail
export PYTHONUNBUFFERED=1

cd /content/genohalt
WIN_STEP="${WIN_STEP:-}"
if [ -z "${WIN_STEP}" ]; then
  WIN_STEP=$(python3 -c 'import json; print(json.load(open("runs/cp5_v04/grpo_qwen35_4b/stage5b_summary.json"))["winner_step"])')
fi
MERGED_SFT_BASE="/tmp/sft_v04_merged_16bit"
ADAPTER="runs/cp5_v04/grpo_qwen35_4b/hf_ckpts/checkpoint-${WIN_STEP}"
OUT_DIR="runs/cp5_v04/gguf_qwen35_4b"
FINAL_DIR="runs/cp5_v04/gguf_qwen35_4b_final"

mkdir -p "${OUT_DIR}" "${FINAL_DIR}"
echo "=== Stage 5C GGUF Export (winner=s${WIN_STEP}, base=${MERGED_SFT_BASE}, quants=q8_0 q6_k) ==="
t0=$(date +%s)
PYTHONPATH=src python3 -u -m genohalt.train.export_gguf \
  --adapter "${ADAPTER}" \
  --base-model "${MERGED_SFT_BASE}" \
  --out-dir "${OUT_DIR}" \
  --quants q8_0 q6_k

# Rename emitted GGUFs with exact checkpoint lineage and drop any mmproj files
python3 - "${OUT_DIR}" "${FINAL_DIR}" "${WIN_STEP}" "${ADAPTER}" "${MERGED_SFT_BASE}" <<'PY'
import hashlib, json, pathlib, shutil, sys
out_dir = pathlib.Path(sys.argv[1])
final_dir = pathlib.Path(sys.argv[2])
win_step = sys.argv[3]
adapter = sys.argv[4]
base_dir = sys.argv[5]

def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

scan_dirs = [d for d in (out_dir, pathlib.Path(f"{out_dir}_gguf")) if d.exists()]
removed = []
kept = []
for sdir in scan_dirs:
    for p in sorted(sdir.rglob("*.gguf")):
        if "mmproj" in p.name.lower():
            removed.append(p.name)
            p.unlink()
            continue
        low = p.name.lower()
        if "q8_0" in low:
            target_name = f"genohalt-v0.4-s{win_step}.Q8_0.gguf"
        elif "q6_k" in low:
            target_name = f"genohalt-v0.4-s{win_step}.Q6_K.gguf"
        else:
            target_name = f"genohalt-v0.4-s{win_step}.{p.name}"
        dest = final_dir / target_name
        shutil.move(str(p), str(dest))
        kept.append({
            "filename": dest.name,
            "path": str(dest),
            "bytes": dest.stat().st_size,
            "sha256": sha256(dest),
        })
if not kept:
    raise SystemExit("ERROR: zero GGUF files exported!")
manifest = {
    "stage": "5C_export_gguf_v0.4",
    "winner_step": int(win_step),
    "base_model_merged_sft": base_dir,
    "adapter": adapter,
    "requested_quants": ["q8_0", "q6_k"],
    "removed_mmproj_files": removed,
    "text_only_ggufs": kept,
}
(final_dir / "gguf-export-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
PY
t1=$(date +%s)
echo "[v04-5c] GGUF export wall_s=$((t1 - t0))"
