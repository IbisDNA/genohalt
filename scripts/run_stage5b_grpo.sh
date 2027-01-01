#!/usr/bin/env bash
# Checkpoint 5 Stage 5B (v0.3.2 Option a): GRPO RLVR with fresh LoRA on merged 16-bit SFT base
# and true KL regularization (--beta 0.02 against SFT, NOT raw Qwen3.5-4B).
# Evaluates checkpoints 50/100/150 on frozen data/val/val_v0.3.1.jsonl (0 data/gold/).
set -euo pipefail
export PYTHONUNBUFFERED=1

cd /content/genohalt
MERGED_SFT_BASE="${MERGED_SFT_BASE:-/tmp/sft_v032_merged_16bit}"
TRAIN_FILE="${TRAIN_FILE:-data/train/train_v0.3.2_trl.jsonl}"
OUT_DIR="${OUT_DIR:-runs/cp5_v032/grpo_qwen35_4b}"
SFT_VAL_JSON="${SFT_VAL_JSON:-runs/cp5_v032/stage5a_summary.json}"
VAL_FILE="${VAL_FILE:-data/val/val_v0.3.1.jsonl}"
BETA="${BETA:-0.02}"
LR="${LR:-5e-6}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
PORT="${PORT:-8000}"
MAX_TOKENS="${MAX_TOKENS:-768}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
BASE_URL="http://127.0.0.1:${PORT}/v1"

if [ ! -d "${MERGED_SFT_BASE}" ]; then
  echo "[stage5b] ERROR: MERGED_SFT_BASE not found: ${MERGED_SFT_BASE}" >&2
  exit 1
fi

VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" >/dev/null 2>&1; then
    kill "${VLLM_PID}" >/dev/null 2>&1 || true
    wait "${VLLM_PID}" >/dev/null 2>&1 || true
  fi
  VLLM_PID=""
  # Retain MERGED_SFT_BASE until Stage 5C export_gguf.py finishes!
  rm -rf /tmp/genohalt_v032_merged_step50 /tmp/genohalt_v032_merged_step100 /tmp/genohalt_v032_merged_step150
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
      echo "[stage5b] ERROR: vllm exited early (see ${log_path}):"
      tail -n 40 "${log_path}" || true
      exit 1
    fi
    if curl -sf --max-time 5 "${BASE_URL}/models" | grep -q "${served_name}"; then
      echo "[stage5b] vllm ready (${served_name}) after $((i * 5))s"
      return 0
    fi
    sleep 5
  done
  echo "[stage5b] ERROR: vllm timeout (see ${log_path})"
  tail -n 40 "${log_path}" || true
  exit 1
}

mkdir -p "${OUT_DIR}"

echo "=== [1/2] Stage 5B GRPO RLVR (Option a: merged SFT base=${MERGED_SFT_BASE}, fresh-lora, dapo, beta=${BETA}, lr=${LR}, temp=0.9, n=4, steps=150, save_steps=25) ==="
RESUME_ARGS=()
if [ -n "${RESUME_FROM:-}" ]; then
  RESUME_ARGS=(--resume-from-checkpoint "${RESUME_FROM}")
fi
PYTHONPATH=src python3 -u -m genohalt.train.grpo_rlvr \
  --base-model "${MERGED_SFT_BASE}" \
  --fresh-lora \
  --train-file "${TRAIN_FILE}" \
  --out-dir "${OUT_DIR}" \
  --no-vllm \
  --loss-type dapo \
  --beta "${BETA}" \
  --lr "${LR}" \
  --temperature 0.9 \
  --num-generations 4 \
  --per-device-batch-size "${PER_DEVICE_BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --max-completion-length 768 \
  --save-steps 25 \
  --max-steps 150 \
  "${RESUME_ARGS[@]}"

echo "=== [2/2] Merged-16bit val evaluation (step 50, 100, 150; explicit --base-model ${MERGED_SFT_BASE}) ==="
for step in 50 100 150; do
  adapter="${OUT_DIR}/hf_ckpts/checkpoint-${step}"
  if [ ! -d "${adapter}" ]; then
    echo "[stage5b] WARNING: missing ${adapter}, skipping"
    continue
  fi
  merged="/tmp/genohalt_v032_merged_step${step}"
  served="qwen35-4b-v032-grpo-s${step}"
  vlog="${OUT_DIR}/vllm_step${step}.log"

  echo "[stage5b] merging ${adapter} onto ${MERGED_SFT_BASE} -> ${merged}"
  PYTHONPATH=src:eval python3 -u -m genohalt.train.eval_val \
    --adapter "${adapter}" \
    --base-model "${MERGED_SFT_BASE}" \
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
    --max-tokens "${MAX_TOKENS}" \
    --out "${OUT_DIR}/val_grpo_step${step}.json" \
    --rollouts-out "${OUT_DIR}/val_grpo_step${step}_rollouts.jsonl"

  stop_vllm
  rm -rf "${merged}"
done

python3 - <<PY
import json, pathlib
out_dir = pathlib.Path("${OUT_DIR}")
summary = {"base_model_path": "${MERGED_SFT_BASE}", "beta": float("${BETA}"), "lr": float("${LR}")}
s5a = pathlib.Path("${SFT_VAL_JSON}")
if s5a.exists():
    d = json.load(s5a.open())
    wep = d.get("winner_epoch")
    if wep in (1, 2):
        summary[f"sft_epoch_{wep}"] = d[f"epoch_{wep}"]
for step in (50, 100, 150):
    p = out_dir / f"val_grpo_step{step}.json"
    if p.exists():
        summary[f"step_{step}"] = json.load(p.open())["metrics"]
(out_dir / "stage5b_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
echo "=== Stage 5B complete (keep ${MERGED_SFT_BASE} for Stage 5C export_gguf.py --base-model ${MERGED_SFT_BASE}) ==="
