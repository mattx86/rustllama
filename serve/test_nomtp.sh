#!/bin/bash
# Test rustllama Qwen4-35B-A3B Compact decode — MTP DISABLED baseline.
# Run THROUGH gpu-window.sh so Strata is stopped first and restarted after.
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
source ~/.cargo/env 2>/dev/null || true

BIN=~/rustllama-src/target/release/rustllama
GGUF=~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
LOG=/tmp/qwen4_nomtp.log

echo "=== Starting server (MTP DISABLED) on port 11434 ==="
$BIN serve --config ~/serve/config-nomtp.toml --port 11434 > $LOG 2>&1 &
SERVER_PID=$!
echo "Server PID: $SERVER_PID"

# Wait for the server to report ready (model loaded), up to 300s.
READY=0
for i in $(seq 1 300); do
  if grep -q "listening\|engine ready\|Serving" $LOG; then READY=1; break; fi
  if ! kill -0 $SERVER_PID 2>/dev/null; then echo "SERVER DIED during load"; break; fi
  sleep 1
done

if [ "$READY" != "1" ]; then
  echo "=== Server not ready after wait — last 40 log lines ==="
  tail -40 $LOG
  kill $SERVER_PID 2>/dev/null || true
  exit 1
fi
echo "=== Server ready after ${i}s ==="

echo ""
echo "=== Generate test (120s timeout) ==="
timeout 120 $BIN generate "The capital of France is" --max-tokens 50 --base-url http://127.0.0.1:11434 2>&1 | head -40
GEN_RC=$?

echo ""
echo "=== Stopping server ==="
kill $SERVER_PID 2>/dev/null || true
wait $SERVER_PID 2>/dev/null || true
echo "Done (generate rc=$GEN_RC)"