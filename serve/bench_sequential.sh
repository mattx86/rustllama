#!/bin/bash
# Sequential tok/s benchmark: Strata vs rustllama on Qwen4-35B-A3B.
# They NEVER run at once — Strata is stopped before rustllama loads, then restarted.
# Same prompt, greedy (temp 0), 128 tokens; tok/s from the API usage.completion_tokens.
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
source ~/.cargo/env 2>/dev/null || true

BIN=~/rustllama-src/target/release/rustllama
GGUF=~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
PROMPT="Write a short story about a robot discovering emotions."
MAXTOK=128

measure() {
  local url="$1" model="$2" label="$3"
  # warm-up
  curl -s "$url" -H "Content-Type: application/json" \
    -d "{\"model\": \"$model\", \"messages\": [{\"role\": \"user\", \"content\": \"Hi\"}], \"max_tokens\": 5, \"temperature\": 0}" >/dev/null 2>&1
  local start=$(date +%s%N)
  local resp=$(curl -s "$url" -H "Content-Type: application/json" \
    -d "{\"model\": \"$model\", \"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"max_tokens\": $MAXTOK, \"temperature\": 0}")
  local end=$(date +%s%N)
  local ms=$(( (end - start) / 1000000 ))
  local toks=$(echo "$resp" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('usage',{}).get('completion_tokens','?'))" 2>/dev/null || echo "?")
  local chars=$(echo "$resp" | python3 -c "import sys,json; d=json.load(sys.stdin); print(len(d.get('choices',[{}])[0].get('message',{}).get('content','')))" 2>/dev/null || echo "?")
  echo "[$label] time=${ms}ms tokens=$toks chars=$chars"
  if [ "$toks" != "?" ] && [ "$toks" != "0" ]; then
    python3 -c "print(f'[$label] throughput = {$toks / ($ms/1000):.1f} tok/s')"
  else
    echo "[$label] could not parse completion_tokens"
  fi
}

echo "############ PHASE 1: STRATA (running now on 11434) ############"
# Wait for Strata ready
for i in $(seq 1 24); do
  sleep 5
  if curl -s http://192.168.2.26:11434/v1/models 2>/dev/null | grep -q '"id"'; then
    echo "Strata ready after $((i*5))s"; break
  fi
done
measure "http://192.168.2.26:11434/v1/chat/completions" "qwen4-35b-a3b-compact" "STRATA"

echo ""
echo "############ PHASE 2: RUSTLLAMA (Strata will be stopped by gpu-window) ############"
# This phase is wrapped by gpu-window.sh in the caller; here we just start+measure+stop.
# Stop Strata gracefully.
echo "Stopping Strata..."
~/.local/bin/strata launch --stop 2>&1 | tail -2
for i in $(seq 1 60); do ss -ltn | grep -q ':11434 ' || break; sleep 1; done
echo "port 11434 free after ${i}s"

$BIN serve --config ~/serve/config-mtp.toml --port 11435 > /tmp/rl-bench.log 2>&1 &
RL_PID=$!
echo "rustllama PID $RL_PID; waiting for load..."
for i in $(seq 1 60); do
  sleep 5
  if grep -q 'listening on' /tmp/rl-bench.log 2>/dev/null; then echo "rustllama ready after $((i*5))s"; break; fi
  if ! kill -0 $RL_PID 2>/dev/null; then echo "rustllama DIED during load"; tail -20 /tmp/rl-bench.log; break; fi
done
if grep -q 'external NextN/MTP draft head attached' /tmp/rl-bench.log; then echo "MTP head: ACTIVE"; else echo "MTP head: NOT attached"; fi

measure "http://127.0.0.1:11435/v1/chat/completions" "qwen4" "RUSTLLAMA"

echo ""
echo "Stopping rustllama..."
kill $RL_PID 2>/dev/null; wait $RL_PID 2>/dev/null
echo "Restarting Strata..."
setsid nohup bash ~/serve/strata.sh > ~/serve/strata.log 2>&1 < /dev/null &
echo "=== BENCH COMPLETE ==="