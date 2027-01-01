#!/bin/bash
# Test: does forcing pipeline (pp) multi-GPU mode split Qwen4 across both GPUs
# and improve decode vs the tuner's tp winner? Env overrides the tuner cache.
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
source ~/.cargo/env 2>/dev/null || true

BIN=~/rustllama-src/target/release/rustllama
GGUF=~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
LOG=~/serve/pp-test.log

echo "=== Stopping Strata ==="
~/.local/bin/strata launch --stop 2>&1 | tail -2
for i in $(seq 1 60); do ss -ltn | grep -q ':11434 ' || break; sleep 1; done
echo "port free after ${i}s"

echo "=== nvidia-smi BEFORE (GPUs should be free) ==="
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

echo "=== Starting rustllama with RUSTLLAMA_MULTI_GPU=pp on 11435 ==="
RUSTLLAMA_MULTI_GPU=pp $BIN serve --config ~/serve/config-pp-test.toml --port 11435 > $LOG 2>&1 &
RL_PID=$!
for i in $(seq 1 60); do
  sleep 5
  if grep -q 'listening on' $LOG 2>/dev/null; then echo "ready after $((i*5))s"; break; fi
  if ! kill -0 $RL_PID 2>/dev/null; then echo "DIED during load"; tail -30 $LOG; break; fi
done

echo ""
echo "=== Placement decision (look for stages= / gpu_dense / host_expert) ==="
grep -iE 'multi-GPU mode|stages=|gpu_dense|gpu_experts|host_expert|pipeline placement' $LOG | head -10

echo ""
echo "=== nvidia-smi AFTER load (is GPU 1 used now?) ==="
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

echo ""
echo "=== Decode test (chat/completions, DEFAULT reasoning format=auto) ==="
curl -s http://127.0.0.1:11435/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Write a short story about a robot discovering emotions."}],"max_tokens":128,"temperature":0}' \
  | python3 -c "import sys,json; d=json.load(sys.stdin); u=d.get('usage',{}); m=d['choices'][0]['message']; c=m.get('content') or ''; rc=m.get('reasoning_content') or ''; print('tokens=%s content_chars=%d reasoning_chars=%d decode_ms=%.0f'%(u.get('completion_tokens'),len(c),len(rc),u.get('decode_ms',0))); print('decode_throughput=%.1f tok/s'%(u.get('completion_tokens',0)/(u.get('decode_ms',1)/1000)) if u.get('decode_ms') else 'no decode_ms'); print('content[:200]:', c[:200]); print('reasoning[:120]:', rc[:120])"

echo ""
echo "=== Stopping rustllama + restarting Strata ==="
kill $RL_PID 2>/dev/null; wait $RL_PID 2>/dev/null
setsid nohup bash ~/serve/strata.sh > ~/serve/strata.log 2>&1 < /dev/null &
echo "DONE"
