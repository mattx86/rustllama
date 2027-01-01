#!/bin/bash
# Profile Qwen4 device decode with RUSTLLAMA_PHASE_PROFILE=1 in ONE GPU window.
# Prints a per-op µs/%/count breakdown after every 64 decode steps (dev_seq::prof).
# Single-GPU-resident run (no pipeline split) to isolate decode-path overhead from
# cross-GPU handoff cost.
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
source ~/.cargo/env 2>/dev/null || true

BIN=~/rustllama-src/target/release/rustllama
CFG=~/serve/config-pp-test.toml
PROMPT='Write a short story about a robot discovering emotions.'
LOG=~/serve/qwen4_profile.log

echo "=== Stopping Strata (one window) ==="
~/.local/bin/strata launch --stop 2>&1 | tail -2
for i in $(seq 1 60); do ss -ltn | grep -q ':11434 ' || break; sleep 1; done
echo "port free after ${i}s"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

echo ""
echo "=== Launching rustllama with PHASE_PROFILE (pipeline split, as production) ==="
# RUSTLLAMA_MULTI_GPU=pp matches production; PHASE_PROFILE times device ops.
# Promotion is OFF by default now, so this profiles the clean baseline (experts on host).
env RUSTLLAMA_PHASE_PROFILE=1 RUSTLLAMA_MULTI_GPU=pp \
    $BIN serve --config $CFG --port 11435 > $LOG 2>&1 &
PID=$!
for i in $(seq 1 60); do
  sleep 5
  if grep -q 'listening on' $LOG 2>/dev/null; then echo "ready after $((i*5))s"; break; fi
  if ! kill -0 $PID 2>/dev/null; then echo "DIED during load"; tail -30 $LOG; exit 1; fi
done

echo "--- placement ---"
grep -iE 'stages=|host_expert_layers|gpu_dense|promoted hottest' $LOG | head -4

echo ""
echo "=== Decode: 128 tokens (triggers profile table at step 64) ==="
DECODE=$(curl -s http://127.0.0.1:11435/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":128,\"temperature\":0}" \
  | python3 -c "import sys,json; d=json.load(sys.stdin); u=d.get('usage',{}); print('tokens=%s decode_ms=%.0f tok_s=%.1f'%(u.get('completion_tokens'),u.get('decode_ms',0),u.get('completion_tokens',0)/(u.get('decode_ms',1)/1000) if u.get('decode_ms') else 0))")
echo "$DECODE"

echo ""
echo "=== MoE device vs host (profile labels) ==="
grep -oE 'moe \((device|host)\)' $LOG | sort | uniq -c

echo ""
echo "=== Per-op profile tables (decode steps) ==="
grep -A 20 'profile.*row(s)' $LOG | head -60

kill $PID 2>/dev/null; wait $PID 2>/dev/null
sleep 3

echo ""
echo "=== Restarting Strata ==="
setsid nohup bash ~/serve/strata.sh > ~/serve/strata.log 2>&1 < /dev/null &
echo "DONE"