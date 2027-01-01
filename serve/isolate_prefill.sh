#!/bin/bash
# Isolate causation: does Qwen4 device prefill work WITHOUT expert promotion?
# Run 1: promotion OFF (baseline). Run 2: promotion ON. Compare device-prefill success + decode.
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
source ~/.cargo/env 2>/dev/null || true

BIN=~/rustllama-src/target/release/rustllama
CFG=~/serve/config-pp-test.toml
PROMPT='Write a short story about a robot discovering emotions.'

run_case() {
  local label="$1"; shift
  local log=~/serve/isolate-$label.log
  echo ""
  echo "################ CASE $label ################"
  env "$@" RUSTLLAMA_MULTI_GPU=pp $BIN serve --config $CFG --port 11435 > $log 2>&1 &
  local pid=$!
  for i in $(seq 1 60); do
    sleep 5
    if grep -q 'listening on' $log 2>/dev/null; then echo "[$label] ready after $((i*5))s"; break; fi
    if ! kill -0 $pid 2>/dev/null; then echo "[$label] DIED during load"; tail -20 $log; return 1; fi
  done

  echo "--- [$label] promotion + device-prefill status ---"
  grep -iE 'promoted host-expert|host_expert_layers|device-resident prefill|device prefill failed' $log | head -5

  echo "--- [$label] decode (128 tok) ---"
  curl -s http://127.0.0.1:11435/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":128,\"temperature\":0}" \
    | python3 -c "import sys,json; d=json.load(sys.stdin); u=d.get('usage',{}); print('tokens=%s decode_ms=%.0f tok_s=%.1f'%(u.get('completion_tokens'),u.get('decode_ms',0),u.get('completion_tokens',0)/(u.get('decode_ms',1)/1000) if u.get('decode_ms') else 0))"

  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 3
}

echo "=== Stopping Strata (one window) ==="
~/.local/bin/strata launch --stop 2>&1 | tail -2
for i in $(seq 1 60); do ss -ltn | grep -q ':11434 ' || break; sleep 1; done
echo "port free after ${i}s"

# Case A: promotion OFF (baseline — does device prefill work?)
run_case "nopromote" RUSTLLAMA_QWEN4_EXPERT_PROMOTE=0

# Case B: promotion ON (current behavior)
run_case "promote"

echo ""
echo "=== Restarting Strata ==="
setsid nohup bash ~/serve/strata.sh > ~/serve/strata.log 2>&1 < /dev/null &
echo "DONE"