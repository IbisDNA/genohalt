#!/usr/bin/env bash
# GenoHalt v0.4 (M2) Stage 5A: SFT warm-start + epoch-1/epoch-2 val_v0.4 eval + GRPO probe.
# Zero data/gold/ access; retains winning merged 16-bit SFT at /tmp/sft_v04_merged_16bit.
set -euo pipefail
export PYTHONUNBUFFERED=1

cd /content/genohalt
TRAIN_FILE="data/train/sft_warmstart_v0.4.jsonl"
OUT_DIR="runs/cp5_v04/sft_qwen35_4b"
EVAL_DIR="runs/cp5_v04"
VAL_FILE="data/val/val_v0.4.jsonl"
MERGED_SFT_OUT="/tmp/sft_v04_merged_16bit"
PORT="${PORT:-8000}"
MAX_TOKENS="${MAX_TOKENS:-768}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
BASE_URL="http://127.0.0.1:${PORT}/v1"

VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" >/dev/null 2>&1; then
    kill "${VLLM_PID}" >/dev/null 2>&1 || true
    wait "${VLLM_PID}" >/dev/null 2>&1 || true
  fi
  VLLM_PID=""
  rm -rf /tmp/genohalt_v04_merged_epoch1 /tmp/genohalt_v04_merged_epoch2
}
trap cleanup EXIT

stop_vllm() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" >/dev/null 2>&1; then
    kill "${VLLM_PID}" >/dev/null 2>&1 || true
    wait "${VLLM_PID}" >/dev/null 2>&1 || true
    sleep 3
  fi
  VLLM_PID=""
}

wait_vllm_ready() {
  local served_name="$1"
  local log_path="$2"
  for i in $(seq 1 120); do
    if ! kill -0 "${VLLM_PID}" >/dev/null 2>&1; then
      echo "[v04-5a] ERROR: vllm exited early (see ${log_path}):"
      tail -n 40 "${log_path}" || true
      exit 1
    fi
    if curl -sf --max-time 5 "${BASE_URL}/models" | grep -q "${served_name}"; then
      echo "[v04-5a] vllm ready (${served_name}) after $((i * 5))s"
      return 0
    fi
    sleep 5
  done
  echo "[v04-5a] ERROR: vllm timeout (see ${log_path})"
  tail -n 40 "${log_path}" || true
  exit 1
}

mkdir -p "${EVAL_DIR}" "${OUT_DIR}"

echo "=== [1/4] GPU & Wheel check (trl<=1.20.0, typer<0.29, json5, structlog) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
sha256sum data/train/train_v0.4_trl.jsonl data/train/sft_warmstart_v0.4.jsonl data/val/val_v0.4.jsonl
python3 - <<'PY'
import importlib, torch
for pkg in ("torch", "transformers", "trl", "peft", "accelerate", "unsloth", "typer", "json5", "structlog", "vllm"):
    try:
        m = importlib.import_module(pkg)
        print(f"  {pkg}: {getattr(m, '__version__', 'installed')}")
    except Exception as e:
        print(f"  {pkg}: MISSING ({e})")
print(f"  cuda: {torch.version.cuda}, bf16_supported: {torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}")
PY
if python3 -c "import causal_conv1d" >/dev/null 2>&1; then
  echo "causal-conv1d already installed."
elif pip install --only-binary=:all: causal-conv1d >/dev/null 2>&1; then
  echo "Installed prebuilt causal-conv1d binary wheel."
else
  echo "No matching prebuilt causal-conv1d wheel — skipping cleanly (no source build)."
fi

echo "=== [2/4] Stage 5A SFT warm-start (${TRAIN_FILE}, 2 epochs, packing=False, lr=1e-4) ==="
t0=$(date +%s)
PYTHONPATH=src python3 -u -m genohalt.train.sft_warmstart \
  --train-file "${TRAIN_FILE}" \
  --out-dir "${OUT_DIR}" \
  --max-seq-length 6144 \
  --epochs 2 \
  --lr 1e-4
t1=$(date +%s)
echo "[v04-5a] SFT train wall_s=$((t1 - t0))"

echo "=== [3/4] Merged-16bit val_v0.4 eval (epoch-1 & epoch-2, T=0.6) ==="
for ep in 1 2; do
  adapter="${OUT_DIR}/epoch-${ep}"
  merged="/tmp/genohalt_v04_merged_epoch${ep}"
  served="qwen35-4b-v04-sft-ep${ep}"
  vlog="${EVAL_DIR}/vllm_sft_ep${ep}.log"

  PYTHONPATH=src:eval python3 -u -m genohalt.train.eval_val \
    --adapter "${adapter}" \
    --merge-16bit-to "${merged}" \
    --merge-only

  vllm serve "${merged}" \
    --served-model-name "${served}" \
    --language-model-only \
    --reasoning-parser qwen3 \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    > "${vlog}" 2>&1 &
  VLLM_PID=$!
  wait_vllm_ready "${served}" "${vlog}"

  PYTHONPATH=src:eval python3 -u -m genohalt.train.eval_val \
    --eval-file "${VAL_FILE}" \
    --base-url "${BASE_URL}" \
    --model "${served}" \
    --temperature 0.6 \
    --max-tokens "${MAX_TOKENS}" \
    --out "${EVAL_DIR}/val_sft_ep${ep}.json" \
    --rollouts-out "${EVAL_DIR}/val_sft_ep${ep}_rollouts.jsonl"

  stop_vllm
  rm -rf "${merged}"
done

echo "=== [4/4] Merge winning epoch -> ${MERGED_SFT_OUT} (+ lineage) ==="
WINNER_EP=$(python3 - <<PY
import json
e1 = json.load(open("${EVAL_DIR}/val_sft_ep1.json"))["metrics"]
e2 = json.load(open("${EVAL_DIR}/val_sft_ep2.json"))["metrics"]
k1 = (e1["mean_total_reward"], -e1["false_confidence_rate"], e1["verdict_accuracy"])
k2 = (e2["mean_total_reward"], -e2["false_confidence_rate"], e2["verdict_accuracy"])
print("2" if k2 >= k1 else "1")
PY
)
echo "[v04-5a] winning epoch: epoch-${WINNER_EP}"

rm -rf "${MERGED_SFT_OUT}"
PYTHONPATH=src:eval python3 -u -m genohalt.train.eval_val \
  --adapter "${OUT_DIR}/epoch-${WINNER_EP}" \
  --merge-16bit-to "${MERGED_SFT_OUT}" \
  --write-lineage \
  --merge-only

t2=$(date +%s)
python3 - <<PY
import json, pathlib
e1 = json.load(open("${EVAL_DIR}/val_sft_ep1.json"))["metrics"]
e2 = json.load(open("${EVAL_DIR}/val_sft_ep2.json"))["metrics"]
sft_m = json.load(open("${OUT_DIR}/sft-manifest.json"))
summary = {
    "dataset": "${TRAIN_FILE}",
    "val_file": "${VAL_FILE}",
    "winner_epoch": int("${WINNER_EP}"),
    "winner_adapter": "${OUT_DIR}/epoch-${WINNER_EP}",
    "winner_merged_16bit_dir": "${MERGED_SFT_OUT}",
    "wall_s_train": int("${t1}") - int("${t0}"),
    "wall_s_total": int("${t2}") - int("${t0}"),
    "token_stats": sft_m.get("token_stats"),
    "lora_audit": sft_m.get("lora_audit"),
    "epoch_1": e1,
    "epoch_2": e2,
}
pathlib.Path("${EVAL_DIR}/stage5a_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
echo "=== Stage 5A v0.4 complete (retained ${MERGED_SFT_OUT}) ==="
