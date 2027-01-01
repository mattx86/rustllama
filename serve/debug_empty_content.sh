#!/bin/bash
# Debug the empty-content bug: start rustllama, hit chat/completions + completions,
# dump RAW json so we can see whether content is missing or mis-parsed.
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
source ~/.cargo/env 2>/dev/null || true

BIN=~/rustllama-src/target/release/rustllama
LOG=/tmp/dbg-rl.log

echo "=== Stopping Strata ==="
~/.local/bin/strata launch --stop 2>&1 | tail -2
for i in $(seq 1 60); do ss -ltn | grep -q ':11434 ' || break; sleep 1; done
echo "port free after ${i}s"

echo "=== Starting rustllama on 11435 ==="
$BIN serve --config ~/serve/config-mtp.toml --port 11435 > $LOG 2>&1 &
RL_PID=$!
for i in $(seq 1 60); do
  sleep 5
  if grep -q 'listening on' $LOG 2>/dev/null; then echo "ready after $((i*5))s"; break; fi
  if ! kill -0 $RL_PID 2>/dev/null; then echo "DIED"; tail -20 $LOG; break; fi
done

echo ""
echo "=== /v1/models ==="
curl -s http://127.0.0.1:11435/v1/models | python3 -m json.tool 2>/dev/null | head -25

echo ""
echo "=== /v1/chat/completions RAW (non-stream) ==="
curl -s http://127.0.0.1:11435/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":30,"temperature":0}' | python3 -m json.tool

echo ""
echo "=== /v1/completions RAW (non-stream) ==="
curl -s http://127.0.0.1:11435/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","prompt":"The capital of France is","max_tokens":30,"temperature":0}' | python3 -m json.tool

echo ""
echo "=== /v1/chat/completions STREAMING (raw SSE) ==="
curl -sN http://127.0.0.1:11435/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":30,"temperature":0,"stream":true}' | head -25

echo ""
echo "=== server log tail ==="
tail -15 $LOG

echo ""
echo "=== Stopping rustllama + restarting Strata ==="
kill $RL_PID 2>/dev/null; wait $RL_PID 2>/dev/null
setsid nohup bash ~/serve/strata.sh > ~/serve/strata.log 2>&1 < /dev/null &
echo "DONE"
