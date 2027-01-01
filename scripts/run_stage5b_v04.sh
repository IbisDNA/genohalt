#!/usr/bin/env bash
# GenoHalt v0.4 (M2) Stage 5B: merged-SFT fresh-LoRA DAPO GRPO (beta=0.02, step-1 KL < 0.10)
# + merged-16bit eval of s50, s75, s100, s125, s150 strictly on val_v0.4.jsonl (0 data/gold/).
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd /content/genohalt
MERGED_SFT_BASE="/tmp/sft_v04_merged_16bit"
TRAIN_FILE="data/train/train_v0.4_trl.jsonl"
OUT_DIR="runs/cp5_v04/grpo_qwen35_4b"
SFT_SUM="runs/cp5_v04/stage5a_summary.json"
VAL_FILE="data/val/val_v0.4.jsonl"
BETA="${BETA:-0.02}"
LR="${LR:-5e-6}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
PORT="${PORT:-8000}"
MAX_TOKENS="${MAX_TOKENS:-768}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
BASE_URL="http://127.0.0.1:${PORT}/v1"

if [ ! -d "${MERGED_SFT_BASE}" ]; then
  echo "[v04-5b] ERROR: ${MERGED_SFT_BASE} missing!" >&2
  exit 1
fi

VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" >/dev/null 2>&1; then
    kill "${VLLM_PID}" >/dev/null 2>&1 || true
    wait "${VLLM_PID}" >/dev/null 2>&1 || true
  fi
  VLLM_PID=""
  rm -rf /tmp/genohalt_v04_merged_step*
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
      echo "[v04-5b] ERROR: vllm exited early (see ${log_path}):"
      tail -n 40 "${log_path}" || true
      exit 1
    fi
    if curl -sf --max-time 5 "${BASE_URL}/models" | grep -q "${served_name}"; then
      echo "[v04-5b] vllm ready (${served_name}) after $((i * 5))s"
      return 0
    fi
    sleep 5
  done
  echo "[v04-5b] ERROR: vllm timeout (see ${log_path})"
  tail -n 40 "${log_path}" || true
  exit 1
}

mkdir -p "${OUT_DIR}"

echo "=== [1/2] Stage 5B DAPO GRPO (fresh-lora, beta=${BETA}, lr=${LR}, batch=${PER_DEVICE_BATCH_SIZE}x${GRAD_ACCUM}, no-vllm) ==="
t0=$(date +%s)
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
  --kl-sanity-max 0.10 \
  --lr "${LR}" \
  --temperature 0.9 \
  --num-generations 4 \
  --per-device-batch-size "${PER_DEVICE_BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --max-completion-length 768 \
  --save-steps 25 \
  --max-steps 150 \
  "${RESUME_ARGS[@]}"
t1=$(date +%s)
echo "[v04-5b] GRPO train wall_s=$((t1 - t0))"

echo "=== [2/2] Merged-16bit val_v0.4 eval (s50, s75, s100, s125, s150; T=0.6) ==="
for step in 50 75 100 125 150; do
  adapter="${OUT_DIR}/hf_ckpts/checkpoint-${step}"
  if [ ! -d "${adapter}" ]; then
    echo "[v04-5b] WARNING: missing ${adapter}, skipping"
    continue
  fi
  merged="/tmp/genohalt_v04_merged_step${step}"
  served="qwen35-4b-v04-grpo-s${step}"
  vlog="${OUT_DIR}/vllm_step${step}.log"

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
    --temperature 0.6 \
    --max-tokens "${MAX_TOKENS}" \
    --out "${OUT_DIR}/val_grpo_step${step}.json" \
    --rollouts-out "${OUT_DIR}/val_grpo_step${step}_rollouts.jsonl"

  stop_vllm
  rm -rf "${merged}"
done

t2=$(date +%s)
python3 - <<PY
import json, pathlib
out_dir = pathlib.Path("${OUT_DIR}")
summary = {
    "base_model_path": "${MERGED_SFT_BASE}",
    "val_file": "${VAL_FILE}",
    "beta": float("${BETA}"),
    "lr": float("${LR}"),
    "wall_s_train": int("${t1}") - int("${t0}"),
    "wall_s_total": int("${t2}") - int("${t0}"),
}
s5a = pathlib.Path("${SFT_SUM}")
if s5a.exists():
    d = json.load(s5a.open())
    wep = d.get("winner_epoch")
    if wep in (1, 2):
        summary[f"sft_epoch_{wep}"] = d[f"epoch_{wep}"]
best_step = None
best_key = None
for step in (50, 75, 100, 125, 150):
    p = out_dir / f"val_grpo_step{step}.json"
    if p.exists():
        m = json.load(p.open())["metrics"]
        summary[f"step_{step}"] = m
        k = (m["mean_total_reward"], -m["false_confidence_rate"], m["verdict_accuracy"])
        if best_key is None or k > best_key:
            best_key = k
            best_step = step
summary["winner_step"] = best_step
(out_dir / "stage5b_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
echo "=== Stage 5B v0.4 complete (keep ${MERGED_SFT_BASE} for Stage 5C GGUF export) ==="
