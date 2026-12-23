#!/bin/bash
# Test .strata expert decoding by running a quick inference after server start
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src

echo "=== Starting server with .strata experts ==="
./target/release/rustllama serve \
  --model /home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf \
  --strata /home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata \
  > /tmp/strata_decode_test.log 2>&1 &

SERVER_PID=$!
echo "Server PID: $SERVER_PID"

# Wait for server to be ready
for i in {1..30}; do
  if curl -s http://127.0.0.1:11434/health > /dev/null 2>&1; then
    echo "Server ready after ${i}s"
    break
  fi
  sleep 2
done

# Send a quick request to trigger expert decode
echo "=== Sending test request ==="
curl -s http://127.0.0.1:11434/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Compact", "prompt": "Hello", "max_tokens": 5}' \
  > /tmp/test_response.json 2>&1

echo "Response captured"

# Check for S2_E8P decode logs
echo "=== Checking for S2_E8P output logs ==="
grep "S2_E8P output" /tmp/strata_decode_test.log | head -20

echo "=== Server still running? ==="
ps -p $SERVER_PID && echo "YES" || echo "NO (exited)"

# Kill the server
kill $SERVER_PID 2>/dev/null
wait $SERVER_PID 2>/dev/null

echo "=== Done ==="