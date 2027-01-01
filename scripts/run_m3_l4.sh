#!/usr/bin/env bash
# GenoHalt v0.4 Milestone M3 on Colab L4 (val_v0.4.jsonl ONLY; ZERO gold_v0.4 access).
# Leg A: llama-server b13729 (--port 18080, -c 8192/slot --jinja --reasoning-format deepseek -np 4 -fa on)
#        - Q8_0 (5f8a3a51...): standalone T=0.6 & T=0.0, hybrid T=0.6 & T=0.0
#        - Q6_K (1e095411...): standalone (both T=0.0 & T=0.6), hybrid T=0.0
# Leg B: vLLM BF16 (--port 8000, --language-model-only --reasoning-parser qwen3)
#        - Untrained Qwen/Qwen3.5-4B BF16: 8-item live hybrid parity smoke + full 150-item probe:
#          * enable_thinking=False, max_tokens=1024 (standalone T=0.0 + hybrid T=0.0)
#          * enable_thinking=True,  max_tokens=4096 (standalone T=0.0 + hybrid T=0.0)
set -euo pipefail
export PYTHONUNBUFFERED=1

cd /content/genohalt
OUT=/content/genohalt/runs/cp5_v04/m3_val
GGUF_DIR=/content/genohalt/runs/cp5_v04/gguf_qwen35_4b_final
Q8="$GGUF_DIR/genohalt-v0.4-s150.Q8_0.gguf"
Q6="$GGUF_DIR/genohalt-v0.4-s150.Q6_K.gguf"
mkdir -p "$OUT"

echo "=== [0/4] Verify SHA-256 & GPU ==="
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
sha256sum "$Q8" "$Q6" data/val/val_v0.4.jsonl

echo "=== [1/4] Install llama.cpp b13729 (cuda13) + python deps ==="
if ! find /root/.unsloth/llama.cpp -name llama-server -type f 2>/dev/null | grep -q .; then
  mkdir -p /content/llama_dl /root/.unsloth/llama.cpp
  curl -fsSL "https://github.com/unslothai/llama.cpp/releases/download/b13729-mix-2232914/app-b13729-mix-2232914-linux-x64-cuda13-older.tar.gz" -o /content/llama_dl/llama.tar.gz
  tar -xzf /content/llama_dl/llama.tar.gz -C /root/.unsloth/llama.cpp --strip-components=1 || tar -xzf /content/llama_dl/llama.tar.gz -C /root/.unsloth/llama.cpp
  rm -f /content/llama_dl/llama.tar.gz
fi
LSRV=$(find /root/.unsloth/llama.cpp -name llama-server -type f | head -n 1)
LBIN=$(dirname "$LSRV")
export LD_LIBRARY_PATH="$LBIN:${LD_LIBRARY_PATH:-}"
echo "LBIN=$LBIN"
"$LBIN/llama-server" --version 2>&1 | head -n 5 || true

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

serve_llama_fb() {
  local mp="$1" lp="$2"
  if start_llama "$mp" "$lp" 4; then
    WORKERS=4
  elif start_llama "$mp" "$lp" 2; then
    WORKERS=2
  else
    start_llama "$mp" "$lp" 1
    WORKERS=1
  fi
}

SRV_PID=""
stop_llama() {
  if [ -n "$SRV_PID" ]; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
    sleep 3
  fi
}
trap stop_llama EXIT

echo "=== [2/4] LEG A: llama-server b13729 — Q8_0 & Q6_K on val_v0.4.jsonl ==="
date -u
serve_llama_fb "$Q8" "$OUT/srv_q8_0.log"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode standalone --server-url http://127.0.0.1:18080 --model genohalt-v0.4-s150-q8_0 --temperature 0.6 --max-tokens 768 --workers "$WORKERS" --out-json "$OUT/std_q8_0_t06.json" --out-rollouts "$OUT/std_q8_0_t06_rollouts.jsonl"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode standalone --server-url http://127.0.0.1:18080 --model genohalt-v0.4-s150-q8_0 --temperature 0.0 --max-tokens 768 --workers "$WORKERS" --out-json "$OUT/std_q8_0_t00.json" --out-rollouts "$OUT/std_q8_0_t00_rollouts.jsonl"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode hybrid --server-url http://127.0.0.1:18080 --model genohalt-v0.4-s150-q8_0 --temperature 0.6 --max-tokens 768 --workers "$WORKERS" --out-json "$OUT/hyb_q8_0_t06.json" --out-rollouts "$OUT/hyb_q8_0_t06_rollouts.jsonl"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode hybrid --server-url http://127.0.0.1:18080 --model genohalt-v0.4-s150-q8_0 --temperature 0.0 --max-tokens 768 --workers "$WORKERS" --out-json "$OUT/hyb_q8_0_t00.json" --out-rollouts "$OUT/hyb_q8_0_t00_rollouts.jsonl"
stop_llama

serve_llama_fb "$Q6" "$OUT/srv_q6_k.log"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode standalone --server-url http://127.0.0.1:18080 --model genohalt-v0.4-s150-q6_k --temperature 0.0 --max-tokens 768 --workers "$WORKERS" --out-json "$OUT/std_q6_k_t00.json" --out-rollouts "$OUT/std_q6_k_t00_rollouts.jsonl"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode standalone --server-url http://127.0.0.1:18080 --model genohalt-v0.4-s150-q6_k --temperature 0.6 --max-tokens 768 --workers "$WORKERS" --out-json "$OUT/std_q6_k_t06.json" --out-rollouts "$OUT/std_q6_k_t06_rollouts.jsonl"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode hybrid --server-url http://127.0.0.1:18080 --model genohalt-v0.4-s150-q6_k --temperature 0.0 --max-tokens 768 --workers "$WORKERS" --out-json "$OUT/hyb_q6_k_t00.json" --out-rollouts "$OUT/hyb_q6_k_t00_rollouts.jsonl"
stop_llama
echo "=== LEG A COMPLETE ==="
date -u

echo "=== [3/4] Install vLLM (if missing) & serve untrained Qwen/Qwen3.5-4B BF16 on :8000 ==="
if ! python3 -c "import vllm" >/dev/null 2>&1; then
  pip install -q "vllm" "typer<0.29,>=0.19.0" "json5>=0.9.25" "structlog>=24.1.0"
fi
python3 -c "import vllm, torch; print('vllm:', vllm.__version__, 'torch:', torch.__version__)"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader

vllm serve "Qwen/Qwen3.5-4B" \
  --served-model-name "qwen35-4b-base" \
  --language-model-only \
  --reasoning-parser qwen3 \
  --max-model-len 12288 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.90 \
  --host 127.0.0.1 \
  --port 8000 \
  > "$OUT/vllm_base_4b.log" 2>&1 &
VPID=$!
trap 'kill "${VPID}" >/dev/null 2>&1 || true' EXIT

for i in $(seq 1 120); do
  if ! kill -0 "$VPID" 2>/dev/null; then
    echo "ERROR: vLLM exited early:"
    tail -n 40 "$OUT/vllm_base_4b.log" || true
    exit 1
  fi
  if curl -sf --max-time 5 http://127.0.0.1:8000/v1/models | grep -q "qwen35-4b-base"; then
    echo "vLLM READY after $((i * 5))s"
    break
  fi
  sleep 5
done

echo "=== [4/4] LEG B: Parity smoke (8 items) + untrained Qwen/Qwen3.5-4B probe ==="
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode hybrid --limit 8 --server-url http://127.0.0.1:8000 --model qwen35-4b-base --temperature 0.6 --max-tokens 4096 --enable-thinking --workers 4 --out-json "$OUT/parity_smoke_vllm_8.json" --out-rollouts "$OUT/parity_smoke_vllm_8_rollouts.jsonl"

# Raw vLLM message key verification (reasoning vs reasoning_content)
PYTHONPATH=src python3 - <<'PY'
import json, urllib.request
from genohalt.client.llama_client import assemble_message_completion, build_audit_messages
it = json.loads(open("data/val/val_v0.4.jsonl").readline())
msgs = build_audit_messages(it, strict_prompt_compat=True)
req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps({
        "model": "qwen35-4b-base", "messages": msgs,
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
        "max_tokens": 512, "seed": 20270411,
        "chat_template_kwargs": {"enable_thinking": True},
    }).encode(),
    headers={"Content-Type": "application/json"},
)
resp = json.loads(urllib.request.urlopen(req, timeout=180).read())
msg = resp["choices"][0]["message"]
r, st = assemble_message_completion(msg)
print("PARITY_MSG_KEYS:", sorted(msg.keys()), "has_reasoning:", bool(msg.get("reasoning")), "has_reasoning_content:", bool(msg.get("reasoning_content")), "assembled_len:", len(st), "reasoning_len:", len(r))
PY

# Mode 1: (enable_thinking=False, T=0.0, max_tokens=1024)
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode standalone --server-url http://127.0.0.1:8000 --model qwen35-4b-base --temperature 0.0 --max-tokens 1024 --no-thinking --workers 8 --out-json "$OUT/base4b_std_nothink_t00.json" --out-rollouts "$OUT/base4b_std_nothink_t00_rollouts.jsonl"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode hybrid --server-url http://127.0.0.1:8000 --model qwen35-4b-base --temperature 0.0 --max-tokens 1024 --no-thinking --workers 8 --out-json "$OUT/base4b_hyb_nothink_t00.json" --out-rollouts "$OUT/base4b_hyb_nothink_t00_rollouts.jsonl"

# Mode 2: (enable_thinking=True, T=0.6, max_tokens=4096)
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode standalone --server-url http://127.0.0.1:8000 --model qwen35-4b-base --temperature 0.6 --max-tokens 4096 --enable-thinking --workers 8 --out-json "$OUT/base4b_std_think4096_t06.json" --out-rollouts "$OUT/base4b_std_think4096_t06_rollouts.jsonl"
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode hybrid --server-url http://127.0.0.1:8000 --model qwen35-4b-base --temperature 0.6 --max-tokens 4096 --enable-thinking --workers 8 --out-json "$OUT/base4b_hyb_think4096_t06.json" --out-rollouts "$OUT/base4b_hyb_think4096_t06_rollouts.jsonl"

# Mode 3 (diagnostic check): (enable_thinking=True, T=0.0, max_tokens=4096) standalone
PYTHONPATH=src:eval:scripts python3 -u scripts/run_m3_eval_parallel.py --mode standalone --server-url http://127.0.0.1:8000 --model qwen35-4b-base --temperature 0.0 --max-tokens 4096 --enable-thinking --workers 8 --out-json "$OUT/base4b_std_think4096_t00.json" --out-rollouts "$OUT/base4b_std_think4096_t00_rollouts.jsonl"

kill "$VPID" >/dev/null 2>&1 || true
echo "=== ALL M3 L4 EVALUATIONS COMPLETE ==="
date -u
