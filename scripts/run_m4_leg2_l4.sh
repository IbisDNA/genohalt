#!/usr/bin/env bash
# GenoHalt v0.4 Milestone M4 — Leg 2 (L4, llama-server b13729 commit e555b548a).
# Verifies exact pre-registered SHA-256s BEFORE any gold_v0.4.jsonl pass.
# Strictly ONE pass per locked model/mode cell:
#   - v0.4 s150 Q6_K (primary): std T=0.0 + hyb T=0.0 (max_tokens=768, include_anchor_context=True)
#   - v0.4 s150 Q8_0 (secondary): std T=0.0 + hyb T=0.0 (max_tokens=768, include_anchor_context=True)
#   - v0.3.2 s75 Q8_0 (zero-shot transfer): std T=0.6 + hyb T=0.0 (max_tokens=768, include_anchor_context=True)
set -euo pipefail
export PYTHONUNBUFFERED=1

cd /content/genohalt
OUT=/content/genohalt/runs/cp5_v04/gold_eval
GGUF_DIR=/content/genohalt/runs/cp5_v04/gguf_qwen35_4b_final
GOLD=data/gold/gold_v0.4.jsonl
Q6="$GGUF_DIR/genohalt-v0.4-s150.Q6_K.gguf"
Q8="$GGUF_DIR/genohalt-v0.4-s150.Q8_0.gguf"
V032_Q8="$GGUF_DIR/genohalt-v0.3.2-grpo-s75.Q8_0.gguf"
mkdir -p "$OUT" "$GGUF_DIR"

echo "=== [0/4] Download v0.3.2 Q8_0 from HF & verify ALL SHA-256 locks ==="
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if [ ! -f "$V032_Q8" ]; then
  curl -fsSL "https://huggingface.co/IbisDNA/genohalt-4b-v0.3.2-GGUF/resolve/main/genohalt-v0.3.2-grpo-s75.Q8_0.gguf" -o "$V032_Q8"
fi
echo "ca9255e06b4fda8c8b7c5d19eadf4ce634d8b9d76a44f766b27dac0752ba5478  $GOLD" | sha256sum -c -
echo "1e0954118d1ffdb3515b625451e949bde1f2229366b49d50a164345f72da4872  $Q6" | sha256sum -c -
echo "5f8a3a5168e43eb4d0937e51add38bcbd2d46902c69089c72f262e18405a55f5  $Q8" | sha256sum -c -
echo "fea465a944fa1a5031ca7060d0e43ed17a97e5adf3632d89a9b37470bea653c7  $V032_Q8" | sha256sum -c -
echo "ALL 4 SHA-256 LOCKS VERIFIED!"

echo "=== [1/4] Install llama.cpp b13729 (commit e555b548a, cuda13) ==="
if ! find /root/.unsloth/llama.cpp -name llama-server -type f 2>/dev/null | grep -q .; then
  mkdir -p /content/llama_dl /root/.unsloth/llama.cpp
  curl -fsSL "https://github.com/unslothai/llama.cpp/releases/download/b13729-mix-2232914/app-b13729-mix-2232914-linux-x64-cuda13-older.tar.gz" -o /content/llama_dl/llama.tar.gz
  tar -xzf /content/llama_dl/llama.tar.gz -C /root/.unsloth/llama.cpp --strip-components=1 || tar -xzf /content/llama_dl/llama.tar.gz -C /root/.unsloth/llama.cpp
  rm -f /content/llama_dl/llama.tar.gz
fi
LSRV=$(find /root/.unsloth/llama.cpp -name llama-server -type f | head -n 1)
LBIN=$(dirname "$LSRV")
export LD_LIBRARY_PATH="$LBIN:${LD_LIBRARY_PATH:-}"
"$LBIN/llama-server" --version 2>&1 | head -n 5 || true

SRV_PID=""
stop_llama() {
  if [ -n "${SRV_PID}" ] && kill -0 "${SRV_PID}" >/dev/null 2>&1; then
    kill "${SRV_PID}" >/dev/null 2>&1 || true
    wait "${SRV_PID}" >/dev/null 2>&1 || true
  fi
  SRV_PID=""
  sleep 3
}
trap stop_llama EXIT

start_llama() {
  local mp="$1" lp="$2" np="${3:-4}"
  local ctx=$((8192 * np))
  stop_llama
  "$LBIN/llama-server" -m "$mp" --host 127.0.0.1 --port 18080 --jinja --reasoning-format deepseek -c "$ctx" -np "$np" -ngl 99 -fa on > "$lp" 2>&1 &
  SRV_PID=$!
  for i in $(seq 1 90); do
    if curl -sf http://127.0.0.1:18080/health >/dev/null 2>&1; then
      echo "llama-server READY (pid=$SRV_PID, np=$np, ctx=$ctx, ${i}s)"
      return 0
    fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      tail -n 25 "$lp" || true
      return 1
    fi
    sleep 1
  done
  return 1
}

serve_fb() {
  local mp="$1" lp="$2"
  if start_llama "$mp" "$lp" 4; then WORKERS=4
  elif start_llama "$mp" "$lp" 2; then WORKERS=2
  else start_llama "$mp" "$lp" 1; WORKERS=1
  fi
}

echo "=== [2/4] MODEL A (PRIMARY): GenoHalt v0.4 s150 Q6_K (std T=0.0 + hyb T=0.0) ==="
date -u
serve_fb "$Q6" "$OUT/srv_gold_v04_q6_k.log"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode standalone --eval-file "$GOLD" --allow-sealed-gold-final-eval --server-url http://127.0.0.1:18080 --model genohalt-v0.4-s150-q6_k --temperature 0.0 --max-tokens 768 --enable-thinking --workers "$WORKERS" --out-json "$OUT/gold_v04_q6_k_std_t00.json" --out-rollouts "$OUT/gold_v04_q6_k_std_t00_rollouts.jsonl"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode hybrid --eval-file "$GOLD" --allow-sealed-gold-final-eval --server-url http://127.0.0.1:18080 --model genohalt-v0.4-s150-q6_k --temperature 0.0 --max-tokens 768 --enable-thinking --workers "$WORKERS" --out-json "$OUT/gold_v04_q6_k_hyb_t00.json" --out-rollouts "$OUT/gold_v04_q6_k_hyb_t00_rollouts.jsonl"
stop_llama

echo "=== [3/4] MODEL B (SECONDARY): GenoHalt v0.4 s150 Q8_0 (std T=0.0 + hyb T=0.0) ==="
date -u
serve_fb "$Q8" "$OUT/srv_gold_v04_q8_0.log"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode standalone --eval-file "$GOLD" --allow-sealed-gold-final-eval --server-url http://127.0.0.1:18080 --model genohalt-v0.4-s150-q8_0 --temperature 0.0 --max-tokens 768 --enable-thinking --workers "$WORKERS" --out-json "$OUT/gold_v04_q8_0_std_t00.json" --out-rollouts "$OUT/gold_v04_q8_0_std_t00_rollouts.jsonl"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode hybrid --eval-file "$GOLD" --allow-sealed-gold-final-eval --server-url http://127.0.0.1:18080 --model genohalt-v0.4-s150-q8_0 --temperature 0.0 --max-tokens 768 --enable-thinking --workers "$WORKERS" --out-json "$OUT/gold_v04_q8_0_hyb_t00.json" --out-rollouts "$OUT/gold_v04_q8_0_hyb_t00_rollouts.jsonl"
stop_llama

echo "=== [4/4] MODEL C (TRANSFER): GenoHalt v0.3.2 s75 Q8_0 (std T=0.6 + hyb T=0.0, include_anchor_context=True) ==="
date -u
serve_fb "$V032_Q8" "$OUT/srv_gold_v032_q8_0.log"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode standalone --eval-file "$GOLD" --allow-sealed-gold-final-eval --server-url http://127.0.0.1:18080 --model genohalt-v0.3.2-s75-q8_0 --temperature 0.6 --max-tokens 768 --enable-thinking --workers "$WORKERS" --out-json "$OUT/gold_v032_q8_0_std_t06.json" --out-rollouts "$OUT/gold_v032_q8_0_std_t06_rollouts.jsonl"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode hybrid --eval-file "$GOLD" --allow-sealed-gold-final-eval --server-url http://127.0.0.1:18080 --model genohalt-v0.3.2-s75-q8_0 --temperature 0.0 --max-tokens 768 --enable-thinking --workers "$WORKERS" --out-json "$OUT/gold_v032_q8_0_hyb_t00.json" --out-rollouts "$OUT/gold_v032_q8_0_hyb_t00_rollouts.jsonl"
stop_llama

echo "=== ALL M4 LEG 2 EVALUATIONS COMPLETE ==="
date -u
