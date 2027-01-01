#!/bin/bash
# Compare Qwen4 per-expert VRAM promotion ON vs OFF in ONE GPU window (Strata down once):
#   A) promotion OFF (RUSTLLAMA_QWEN4_EXPERT_PROMOTE=0) -> static per-layer placement, 20 host layers
#   B) promotion ON  (default)                          -> Strata-style hot experts promoted to VRAM
# Both with RUSTLLAMA_MULTI_GPU=pp. Reports placement + decode tok/s + VRAM each.
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
source ~/.cargo/env 2>/dev/null || true

BIN=~/rustllama-src/target/release/rustllama
CFG=~/serve/config-pp-test.toml
PROMPT='Write a short story about a robot discovering emotions.'

run_case() {
  local label="$1"; shift
  local log=~/serve/moe-$label.log
  echo ""
  echo "################ CASE $label ################"
  # Start rustllama with the given env overrides on 11435
  env "$@" RUSTLLAMA_MULTI_GPU=pp $BIN serve --config $CFG --port 11435 > $log 2>&1 &
  local pid=$!
  for i in $(seq 1 60); do
    sleep 5
    if grep -q 'listening on' $log 2>/dev/null; then echo "[$label] ready after $((i*5))s"; break; fi
    if ! kill -0 $pid 2>/dev/null; then echo "[$label] DIED during load"; tail -20 $log; return 1; fi
  done

  echo "--- [$label] placement / promotion ---"
  grep -iE 'stages=|host_expert_layers|gpu_dense|promoted hottest|promoted.*expert|moe tier|pipeline placement' $log | head -8

  echo "--- [$label] VRAM after load ---"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

  echo "--- [$label] decode (128 tok, default reasoning) ---"
  curl -s http://127.0.0.1:11435/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":128,\"temperature\":0}" \
    | python3 -c "import sys,json; d=json.load(sys.stdin); u=d.get('usage',{}); m=d['choices'][0]['message']; c=m.get('content') or ''; print('tokens=%s content_chars=%d decode_ms=%.0f'%(u.get('completion_tokens'),len(c),u.get('decode_ms',0))); print('decode_tok_s=%.1f'%(u.get('completion_tokens',0)/(u.get('decode_ms',1)/1000)) if u.get('decode_ms') else 'no decode_ms')"

  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 3
}

echo "=== Stopping Strata (one window) ==="
~/.local/bin/strata launch --stop 2>&1 | tail -2
for i in $(seq 1 60); do ss -ltn | grep -q ':11434 ' || break; sleep 1; done
echo "port free after ${i}s"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

# Case A: promotion OFF (baseline static placement)
run_case "nopromote" RUSTLLAMA_QWEN4_EXPERT_PROMOTE=0

# Case B: promotion ON (Strata-style hot-expert VRAM cache)
run_case "promote"

echo ""
echo "=== Restarting Strata ==="
setsid nohup bash ~/serve/strata.sh > ~/serve/strata.log 2>&1 < /dev/null &
echo "DONE"