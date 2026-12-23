#!/bin/bash
# Quick test to trigger S2_E8P decode logging during expert load
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src

echo "=== Testing .strata expert decoding (S2_E8P debug logs) ==="
timeout 300 ./target/release/rustllama serve \
  --model /home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf \
  --strata /home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata \
  > /tmp/strata_decode_test.log 2>&1 &

SERVER_PID=$!
echo "Server PID: $SERVER_PID"

# Wait for expert decode logs to appear (they happen during model load)
sleep 60

echo "=== Checking for S2_E8P output logs ==="
grep "S2_E8P output" /tmp/strata_decode_test.log | head -20

echo "=== Server still running? ==="
ps -p $SERVER_PID && echo "YES" || echo "NO (exited)"

# Kill the server after capturing logs
kill $SERVER_PID 2>/dev/null
wait $SERVER_PID 2>/dev/null

echo "=== Done ==="