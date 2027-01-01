#!/bin/bash
# Test Compact Qwen4 (GGUF backbone + .strata experts) via serve
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

COMPACT_GGUF=/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf
STRATA_CONTAINER=/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata

PORT=11435

echo "=== Testing Compact Qwen4 (GGUF + .strata) ==="
echo ""

# Start server in background
./rustllama serve \
    --model "$COMPACT_GGUF" \
    --strata "$STRATA_CONTAINER" \
    --port $PORT \
    --ip 127.0.0.1 \
    > /tmp/compact-serve.log 2>&1 &
SERVER_PID=$!

echo "  Server PID: $SERVER_PID"
echo "  Waiting for port $PORT..."

# Wait up to 120s for server to be ready
for i in $(seq 1 24); do
    sleep 5
    if curl -s http://127.0.0.1:$PORT/healthz >/dev/null 2>&1; then
        echo "  Server ready after $((i * 5))s"
        break
    fi
done

# Quick coherence test
echo ""
echo "--- Coherence test ---"
RESPONSE=$(curl -s http://127.0.0.1:$PORT/v1/completions \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"compact\",\"prompt\":\"The capital of France is\",\"max_tokens\":20,\"temperature\":0}" 2>/dev/null)

echo "  Response: $(echo "$RESPONSE" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("choices",[{}])[0].get("text","ERROR"))' 2>/dev/null || echo "parse error")"

# Cleanup
kill $SERVER_PID 2>/dev/null
wait $SERVER_PID 2>/dev/null

echo ""
echo "=== Done ==="