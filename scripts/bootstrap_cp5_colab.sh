#!/usr/bin/env bash
# Checkpoint 5 Colab bootstrap helper (GPU VM only).
# Checks torch + CUDA version and installs causal-conv1d ONLY if a matching prebuilt wheel exists
# (never burns paid GPU minutes compiling from source).
set -euo pipefail

echo "=== GPU & Python Stack ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
python3 - <<'PY'
import importlib
for pkg in ("torch", "transformers", "trl", "peft", "accelerate", "unsloth", "fla", "vllm"):
    try:
        m = importlib.import_module(pkg)
        print(f"  {pkg}: {getattr(m, '__version__', 'installed')}")
    except Exception as exc:
        print(f"  {pkg}: MISSING ({exc})")
import torch
print(f"  cuda: {torch.version.cuda}, bf16_supported: {torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}")
PY

echo "=== Prebuilt causal-conv1d wheel check (no source builds) ==="
if python3 -c "import causal_conv1d" >/dev/null 2>&1; then
  echo "causal-conv1d already installed."
elif pip install --only-binary=:all: causal-conv1d >/dev/null 2>&1; then
  echo "Installed prebuilt causal-conv1d binary wheel."
else
  echo "No matching prebuilt causal-conv1d binary wheel found — skipping cleanly (no source build)."
fi

echo "=== Regenerating deterministic TRL export if missing ==="
if [ ! -f data/train/train_v0.3.1_trl.jsonl ]; then
  PYTHONPATH=src python3 -m genohalt.cp4_builder --export-trl-only
fi
echo "=== Bootstrap complete ==="
