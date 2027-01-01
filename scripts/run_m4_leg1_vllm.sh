#!/usr/bin/env bash
# GenoHalt v0.4 Milestone M4 — Leg 1 (A100-80GB / H100-80GB, vLLM BF16).
# Strictly ONE pass per locked model/mode cell on sealed gold_v0.4.jsonl (ca9255e0...).
set -euo pipefail
export PYTHONUNBUFFERED=1

cd /content/genohalt
OUT=/content/genohalt/runs/cp5_v04/gold_eval
MAN=/content/genohalt/data/manifests
GOLD=data/gold/gold_v0.4.jsonl
VAL=data/val/val_v0.4.jsonl
PROBE=data/val/val_v0.4_27b_probe30.jsonl
SFT_ADAPTER=runs/cp5_v04/sft_qwen35_4b/epoch-2
GRPO_ADAPTER=runs/cp5_v04/grpo_qwen35_4b/hf_ckpts/checkpoint-150
SFT_MERGED=/tmp/sft_v04_merged_16bit
FINAL_MERGED=/tmp/grpo_s150_merged_16bit
mkdir -p "$OUT" "$MAN"

echo "=== [0/5] Pre-flight GPU, Disk & SHA-256 locks ==="
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h / /tmp | tail -n 2
EXPECTED_GOLD="ca9255e06b4fda8c8b7c5d19eadf4ce634d8b9d76a44f766b27dac0752ba5478"
ACTUAL_GOLD=$(sha256sum "$GOLD" | awk '{print $1}')
if [ "$ACTUAL_GOLD" != "$EXPECTED_GOLD" ]; then
  echo "FATAL: gold_v0.4.jsonl SHA-256 mismatch: $ACTUAL_GOLD != $EXPECTED_GOLD" >&2
  exit 1
fi
echo "GOLD SHA-256 VERIFIED: $ACTUAL_GOLD"
sha256sum "$VAL" "$PROBE"

echo "=== [1/5] Install/verify pinned stack (no source builds) ==="
if ! python3 -c "import unsloth, vllm, typer, json5, structlog" >/dev/null 2>&1; then
  pip install -q "trl<=1.20.0,>=0.18.2" "typer<0.29,>=0.19.0" "json5>=0.9.25" "structlog>=24.1.0" "unsloth" "vllm" "hf_transfer"
fi
python3 - <<'PY'
import torch, transformers, peft, trl, vllm
print(f"torch={torch.__version__} transformers={transformers.__version__} peft={peft.__version__} trl={trl.__version__} vllm={vllm.__version__}")
PY

VPID=""
stop_vllm() {
  if [ -n "${VPID}" ] && kill -0 "${VPID}" >/dev/null 2>&1; then
    kill "${VPID}" >/dev/null 2>&1 || true
    wait "${VPID}" >/dev/null 2>&1 || true
  fi
  VPID=""
  sleep 4
}
trap stop_vllm EXIT

wait_vllm() {
  local name="$1" logp="$2" max_iters="${3:-180}"
  for i in $(seq 1 "$max_iters"); do
    if ! kill -0 "$VPID" 2>/dev/null; then
      echo "ERROR: vLLM ($name) exited early:"
      tail -n 50 "$logp" || true
      return 1
    fi
    if curl -sf --max-time 5 http://127.0.0.1:8000/v1/models | grep -q "$name"; then
      echo "vLLM READY ($name) after $((i * 5))s"
      nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
      return 0
    fi
    sleep 5
  done
  echo "ERROR: vLLM ($name) timed out"
  tail -n 50 "$logp" || true
  return 1
}

echo "=== [2/5] Sequential two-stage BF16 merge (Qwen3.5-4B -> epoch-2 -> ckpt-150) ==="
date -u
rm -rf "$SFT_MERGED" "$FINAL_MERGED"
PYTHONPATH=src:eval python3 -u -m genohalt.train.eval_val \
  --adapter "$SFT_ADAPTER" \
  --base-model "Qwen/Qwen3.5-4B" \
  --merge-16bit-to "$SFT_MERGED" \
  --write-lineage \
  --merge-only
PYTHONPATH=src:eval python3 -u -m genohalt.train.eval_val \
  --adapter "$GRPO_ADAPTER" \
  --base-model "$SFT_MERGED" \
  --merge-16bit-to "$FINAL_MERGED" \
  --write-lineage \
  --merge-only
rm -rf "$SFT_MERGED"
ls -lh "$FINAL_MERGED"

echo "=== [3/5] MODEL 1: GenoHalt v0.4 s150 BF16 (val sanity -> sealed gold_v0.4) ==="
date -u
vllm serve "$FINAL_MERGED" \
  --served-model-name "genohalt-v04-s150-bf16" \
  --language-model-only \
  --reasoning-parser qwen3 \
  --max-model-len 8192 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  --host 127.0.0.1 \
  --port 8000 \
  > "$OUT/vllm_v04_bf16.log" 2>&1 &
VPID=$!
wait_vllm "genohalt-v04-s150-bf16" "$OUT/vllm_v04_bf16.log" 120

# Mandatory pre-unseal val_v0.4 T=0.0 sanity check (~77-80% acc, 0/0/0)
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py \
  --mode standalone --eval-file "$VAL" \
  --server-url http://127.0.0.1:8000 --model "genohalt-v04-s150-bf16" \
  --temperature 0.0 --max-tokens 768 --enable-thinking --workers 16 \
  --out-json "$OUT/sanity_val_v04_bf16_t00.json" \
  --out-rollouts "$OUT/sanity_val_v04_bf16_t00_rollouts.jsonl"

python3 - <<'PY'
import json
d = json.load(open("/content/genohalt/runs/cp5_v04/gold_eval/sanity_val_v04_bf16_t00.json"))
m = d["metrics"]
print(f"SANITY val_v0.4 BF16 T=0.0: R={m['R_strict']:+.4f} acc={m['acc']:.4f} F1={m['macro_f1']:.4f} t/l/p={m['truncation_rate']}/{m['repetition_loop_rate']}/{m['parse_fail_rate']}")
assert m["truncation_rate"] == 0.0 and m["repetition_loop_rate"] == 0.0, f"Loop/trunc in sanity check: {m}"
assert m["parse_fail_rate"] <= 0.02, f"High parse_fail in sanity check: {m}"
assert 0.72 <= m["acc"] <= 0.90, f"Unexpected BF16 merge accuracy (expected ~0.77-0.80): {m['acc']}"
print("SANITY GATE PASSED — proceeding to sealed gold_v0.4.jsonl")
PY

# ONE-SHOT sealed gold_v0.4.jsonl: v0.4 s150 BF16 (standalone T=0.0 + hybrid T=0.0)
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py \
  --mode standalone --eval-file "$GOLD" --allow-sealed-gold-final-eval \
  --server-url http://127.0.0.1:8000 --model "genohalt-v04-s150-bf16" \
  --temperature 0.0 --max-tokens 768 --enable-thinking --workers 16 \
  --out-json "$OUT/gold_v04_bf16_std_t00.json" \
  --out-rollouts "$OUT/gold_v04_bf16_std_t00_rollouts.jsonl"

PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py \
  --mode hybrid --eval-file "$GOLD" --allow-sealed-gold-final-eval \
  --server-url http://127.0.0.1:8000 --model "genohalt-v04-s150-bf16" \
  --temperature 0.0 --max-tokens 768 --enable-thinking --workers 16 \
  --out-json "$OUT/gold_v04_bf16_hyb_t00.json" \
  --out-rollouts "$OUT/gold_v04_bf16_hyb_t00_rollouts.jsonl"

stop_vllm
rm -rf "$FINAL_MERGED"

echo "=== [4/5] MODEL 2: Untrained Qwen/Qwen3.5-4B BF16 (locked: tk=False, T=0.0, 1024) ==="
date -u
vllm serve "Qwen/Qwen3.5-4B" \
  --served-model-name "qwen35-4b-base" \
  --language-model-only \
  --reasoning-parser qwen3 \
  --max-model-len 12288 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  --host 127.0.0.1 \
  --port 8000 \
  > "$OUT/vllm_base_4b.log" 2>&1 &
VPID=$!
wait_vllm "qwen35-4b-base" "$OUT/vllm_base_4b.log" 120

PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py \
  --mode standalone --eval-file "$GOLD" --allow-sealed-gold-final-eval \
  --server-url http://127.0.0.1:8000 --model "qwen35-4b-base" \
  --temperature 0.0 --max-tokens 1024 --no-thinking --workers 16 \
  --out-json "$OUT/gold_base4b_std_nothink_t00.json" \
  --out-rollouts "$OUT/gold_base4b_std_nothink_t00_rollouts.jsonl"

PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py \
  --mode hybrid --eval-file "$GOLD" --allow-sealed-gold-final-eval \
  --server-url http://127.0.0.1:8000 --model "qwen35-4b-base" \
  --temperature 0.0 --max-tokens 1024 --no-thinking --workers 16 \
  --out-json "$OUT/gold_base4b_hyb_nothink_t00.json" \
  --out-rollouts "$OUT/gold_base4b_hyb_nothink_t00_rollouts.jsonl"

stop_vllm

echo "=== [5/5] MODEL 3: Qwen/Qwen3.5-27B BF16 (n=30 val probe -> locked sealed gold_v0.4) ==="
date -u
export HF_HUB_ENABLE_HF_TRANSFER=1
vllm serve "Qwen/Qwen3.5-27B" \
  --served-model-name "qwen35-27b-base" \
  --language-model-only \
  --reasoning-parser qwen3 \
  --max-model-len 12288 \
  --max-num-seqs 4 \
  --gpu-memory-utilization 0.92 \
  --host 127.0.0.1 \
  --port 8000 \
  > "$OUT/vllm_base_27b.log" 2>&1 &
VPID=$!
if ! wait_vllm "qwen35-27b-base" "$OUT/vllm_base_27b.log" 240; then
  echo "Retrying Qwen/Qwen3.5-27B with --max-num-seqs 2 --gpu-memory-utilization 0.95..."
  stop_vllm
  vllm serve "Qwen/Qwen3.5-27B" \
    --served-model-name "qwen35-27b-base" \
    --language-model-only \
    --reasoning-parser qwen3 \
    --max-model-len 12288 \
    --max-num-seqs 2 \
    --gpu-memory-utilization 0.95 \
    --host 127.0.0.1 \
    --port 8000 \
    > "$OUT/vllm_base_27b_retry.log" 2>&1 &
  VPID=$!
  wait_vllm "qwen35-27b-base" "$OUT/vllm_base_27b_retry.log" 240
fi

# Deterministic stratified n=30 open-item val_v0.4 probe (zero gold access)
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py \
  --mode hybrid --eval-file "$PROBE" \
  --server-url http://127.0.0.1:8000 --model "qwen35-27b-base" \
  --temperature 0.0 --max-tokens 1024 --no-thinking --workers 4 \
  --out-json "$OUT/probe30_27b_hyb_nothink_t00.json" \
  --out-rollouts "$OUT/probe30_27b_hyb_nothink_t00_rollouts.jsonl"

PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py \
  --mode hybrid --eval-file "$PROBE" \
  --server-url http://127.0.0.1:8000 --model "qwen35-27b-base" \
  --temperature 0.6 --max-tokens 4096 --enable-thinking --workers 4 \
  --out-json "$OUT/probe30_27b_hyb_think4096_t06.json" \
  --out-rollouts "$OUT/probe30_27b_hyb_think4096_t06_rollouts.jsonl"

WIN_MODE=$(python3 - <<'PY'
import json, pathlib
a = json.load(open("/content/genohalt/runs/cp5_v04/gold_eval/probe30_27b_hyb_nothink_t00.json"))
b = json.load(open("/content/genohalt/runs/cp5_v04/gold_eval/probe30_27b_hyb_think4096_t06.json"))
ma, mb = a["metrics"], b["metrics"]
ka = (ma["R_strict"], ma["acc"], -ma["truncation_rate"])
kb = (mb["R_strict"], mb["acc"], -mb["truncation_rate"])
winner = "think4096" if kb > ka else "nothink"
rec = {
    "probe_file": "data/val/val_v0.4_27b_probe30.jsonl",
    "n_items": 30,
    "selection_rule": "higher strict R_strict, tie-break higher strict verdict acc, then lower truncation_rate",
    "nothink_t00_1024": {"key": list(ka), "metrics": ma, "elapsed_s": a["elapsed_s"]},
    "think4096_t06_4096": {"key": list(kb), "metrics": mb, "elapsed_s": b["elapsed_s"]},
    "winner": winner,
    "locked_tuple": (
        {"enable_thinking": True, "temperature": 0.6, "max_tokens": 4096}
        if winner == "think4096"
        else {"enable_thinking": False, "temperature": 0.0, "max_tokens": 1024}
    ),
}
pathlib.Path("/content/genohalt/data/manifests/v0.4-27b-val-probe.json").write_text(json.dumps(rec, indent=2) + "\n")
print(winner)
PY
)
echo "=== 27B PROBE WINNER: $WIN_MODE ==="
cat "$MAN/v0.4-27b-val-probe.json"

if [ "$WIN_MODE" = "think4096" ]; then
  W_TEMP="0.6"; W_MAX="4096"; W_TK="--enable-thinking"; W_TAG="think4096_t06"
else
  W_TEMP="0.0"; W_MAX="1024"; W_TK="--no-thinking"; W_TAG="nothink_t00"
fi

PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py \
  --mode standalone --eval-file "$GOLD" --allow-sealed-gold-final-eval \
  --server-url http://127.0.0.1:8000 --model "qwen35-27b-base" \
  --temperature "$W_TEMP" --max-tokens "$W_MAX" "$W_TK" --workers 4 \
  --out-json "$OUT/gold_base27b_std_${W_TAG}.json" \
  --out-rollouts "$OUT/gold_base27b_std_${W_TAG}_rollouts.jsonl"

PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py \
  --mode hybrid --eval-file "$GOLD" --allow-sealed-gold-final-eval \
  --server-url http://127.0.0.1:8000 --model "qwen35-27b-base" \
  --temperature "$W_TEMP" --max-tokens "$W_MAX" "$W_TK" --workers 4 \
  --out-json "$OUT/gold_base27b_hyb_${W_TAG}.json" \
  --out-rollouts "$OUT/gold_base27b_hyb_${W_TAG}_rollouts.jsonl"

stop_vllm
echo "=== ALL M4 LEG 1 EVALUATIONS COMPLETE ==="
date -u
