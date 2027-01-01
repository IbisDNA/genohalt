#!/usr/bin/env bash
# Checkpoint 5 Stage 5A (v0.3.2): SFT warm-start + val gate + GRPO variance probe.
# Retains the winning merged 16-bit SFT checkpoint at MERGED_SFT_OUT (default
# /tmp/sft_v032_merged_16bit) with genohalt_lineage.json so Stage 5B Option (a)
# attaches a fresh LoRA on top with true KL (beta=0.02) against SFT.
set -euo pipefail
export PYTHONUNBUFFERED=1

TRAIN_FILE="${TRAIN_FILE:-data/train/sft_warmstart_v0.3.2.jsonl}"
OUT_DIR="${OUT_DIR:-runs/cp5_v032/sft_qwen35_4b}"
EVAL_DIR="${EVAL_DIR:-runs/cp5_v032}"
VAL_FILE="${VAL_FILE:-data/val/val_v0.3.1.jsonl}"
MERGED_SFT_OUT="${MERGED_SFT_OUT:-/tmp/sft_v032_merged_16bit}"
PORT="${PORT:-8000}"
MAX_TOKENS="${MAX_TOKENS:-768}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
BASE_URL="http://127.0.0.1:${PORT}/v1"

VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" >/dev/null 2>&1; then
    echo "[stage5a] stopping vllm pid=${VLLM_PID}..."
    kill "${VLLM_PID}" >/dev/null 2>&1 || true
    wait "${VLLM_PID}" >/dev/null 2>&1 || true
  fi
  VLLM_PID=""
  # Keep MERGED_SFT_OUT intact for Stage 5B Option (a)! Only clean per-epoch scratch merges.
  rm -rf /tmp/genohalt_v032_merged_epoch1 /tmp/genohalt_v032_merged_epoch2
}
trap cleanup EXIT

stop_vllm() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" >/dev/null 2>&1; then
    echo "[stage5a] stopping vllm pid=${VLLM_PID}..."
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
      echo "[stage5a] ERROR: vllm exited early (see ${log_path}):"
      tail -n 40 "${log_path}" || true
      exit 1
    fi
    if curl -sf --max-time 5 "${BASE_URL}/models" | grep -q "${served_name}"; then
      echo "[stage5a] vllm ready (${served_name}) after $((i * 5))s"
      return 0
    fi
    sleep 5
  done
  echo "[stage5a] ERROR: vllm did not become ready within 600s (see ${log_path})"
  tail -n 40 "${log_path}" || true
  exit 1
}

mkdir -p "${EVAL_DIR}"

echo "=== [1/4] Bootstrap ==="
bash scripts/bootstrap_cp5_colab.sh

echo "=== [2/4] Stage 5A SFT warm-start (${TRAIN_FILE}, 2 epochs, packing=False) ==="
PYTHONPATH=src python3 -u -m genohalt.train.sft_warmstart \
  --train-file "${TRAIN_FILE}" \
  --out-dir "${OUT_DIR}"

echo "=== [3/4] Merged-16bit val evaluation (epoch 1 & epoch 2 on frozen ${VAL_FILE}) ==="
for ep in 1 2; do
  adapter="${OUT_DIR}/epoch-${ep}"
  merged="/tmp/genohalt_v032_merged_epoch${ep}"
  served="qwen35-4b-v032-sft-ep${ep}"
  vlog="${EVAL_DIR}/vllm_sft_ep${ep}.log"

  echo "[stage5a] merging ${adapter} -> ${merged}"
  PYTHONPATH=src:eval python3 -u -m genohalt.train.eval_val \
    --adapter "${adapter}" \
    --merge-16bit-to "${merged}" \
    --merge-only

  echo "[stage5a] serving ${served} from ${merged}"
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

  echo "[stage5a] evaluating ${served} on ${VAL_FILE}"
  PYTHONPATH=src:eval python3 -u -m genohalt.train.eval_val \
    --eval-file "${VAL_FILE}" \
    --base-url "${BASE_URL}" \
    --model "${served}" \
    --max-tokens "${MAX_TOKENS}" \
    --out "${EVAL_DIR}/val_sft_ep${ep}.json" \
    --rollouts-out "${EVAL_DIR}/val_sft_ep${ep}_rollouts.jsonl"

  stop_vllm
  rm -rf "${merged}"
done

echo "=== [4/4] Merge & probe winning epoch (retaining ${MERGED_SFT_OUT} for Stage 5B) ==="
WINNER_EP=$(python3 - <<PY
import json
e1 = json.load(open("${EVAL_DIR}/val_sft_ep1.json"))["metrics"]["mean_total_reward"]
e2 = json.load(open("${EVAL_DIR}/val_sft_ep2.json"))["metrics"]["mean_total_reward"]
print("2" if e2 >= e1 else "1")
PY
)
echo "[stage5a] winning epoch by mean_total_reward: epoch-${WINNER_EP}"

WIN_ADAPTER="${OUT_DIR}/epoch-${WINNER_EP}"
WIN_SERVED="qwen35-4b-v032-sft-ep${WINNER_EP}-probe"
WIN_LOG="${EVAL_DIR}/vllm_probe_ep${WINNER_EP}.log"

rm -rf "${MERGED_SFT_OUT}"
PYTHONPATH=src:eval python3 -u -m genohalt.train.eval_val \
  --adapter "${WIN_ADAPTER}" \
  --merge-16bit-to "${MERGED_SFT_OUT}" \
  --write-lineage \
  --merge-only

vllm serve "${MERGED_SFT_OUT}" \
  --served-model-name "${WIN_SERVED}" \
  --language-model-only \
  --reasoning-parser qwen3 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  > "${WIN_LOG}" 2>&1 &
VLLM_PID=$!
wait_vllm_ready "${WIN_SERVED}" "${WIN_LOG}"

PYTHONPATH=src:eval python3 -u -m genohalt.train.eval_val \
  --eval-file "${VAL_FILE}" \
  --base-url "${BASE_URL}" \
  --model "${WIN_SERVED}" \
  --max-tokens "${MAX_TOKENS}" \
  --grpo-probe \
  --probe-n-items 60 \
  --probe-generations 4 \
  --out "${EVAL_DIR}/grpo_probe_sft_ep${WINNER_EP}.json" \
  --rollouts-out "${EVAL_DIR}/grpo_probe_sft_ep${WINNER_EP}_rollouts.jsonl"

stop_vllm

python3 - <<PY
import json, pathlib
e1 = json.load(open("${EVAL_DIR}/val_sft_ep1.json"))["metrics"]
e2 = json.load(open("${EVAL_DIR}/val_sft_ep2.json"))["metrics"]
probe_doc = json.load(open("${EVAL_DIR}/grpo_probe_sft_ep${WINNER_EP}.json"))
probe = probe_doc["grpo_probe"]
trunc_ok = probe["mean_clipped_ratio"] < 0.05
var_ok = probe["within_group_nonzero_variance_rate"] > 0.0
summary = {
    "dataset": "${TRAIN_FILE}",
    "winner_epoch": int("${WINNER_EP}"),
    "winner_adapter": "${WIN_ADAPTER}",
    "winner_merged_16bit_dir": "${MERGED_SFT_OUT}",
    "epoch_1": e1,
    "epoch_2": e2,
    "grpo_probe": probe,
    "gates": {
        "truncation_lt_5pct": trunc_ok,
        "nonzero_variance_gt_0": var_ok,
        "ready_for_stage5b": bool(trunc_ok and var_ok),
    },
}
pathlib.Path("${EVAL_DIR}/stage5a_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
echo "=== Stage 5A complete (retained ${MERGED_SFT_OUT} for Stage 5B Option a) ==="
