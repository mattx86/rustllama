#!/bin/bash
# Comprehensive Qwen4 performance test: GGUF vs Strata Compact
# Runs both tests sequentially with proper cleanup

set -e

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

cd ~/rustllama-src/target/release

GGUF=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
COMPACT_GGUF=/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf
STRATA_FILE=/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata
PORT=11435

echo "=========================================="
echo "Qwen4-35B-A3B Performance Test"
echo "Target: 33-35 tok/s (Strata baseline)"
echo "=========================================="
echo ""

# Backup config once
cp config.toml config.toml.bak
sed -i "s/ctx_size = .*/ctx_size = 8192/" config.toml

echo "=== Test 1: GGUF Model (3-shard, 31GB) ==="
echo ""

./rustllama serve --model $GGUF --port $PORT > /tmp/test-gguf.log 2>&1 &
PID=$!

# Wait for port to be listening (up to 5 minutes)
echo "Waiting for server to start..."
for i in $(seq 1 100); do 
    sleep 3
    if ss -ltn | grep -q ":$PORT "; then
        echo "✓ Server listening on port $PORT after $((i*3))s"
        break
    fi
done

if ! kill -0 $PID 2>/dev/null; then
    echo "✗ ERROR: Server failed to start"
    tail -50 /tmp/test-gguf.log
    mv config.toml.bak config.toml
    exit 1
fi

# Give it a moment to fully initialize
sleep 5

echo "Running inference test..."
START=$(date +%s%N)
RESP=$(curl -s http://127.0.0.1:$PORT/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain expert caching in MoE models."}],"max_tokens":64,"temperature":0}')
END=$(date +%s%N)

MS=$(( (END-START)/1000000 ))

echo "$RESP" | python3 -c "
import sys, json
d = json.load(sys.stdin)
u = d.get('usage', {})
t = u.get('completion_tokens', 0)
txt = d.get('choices', [{}])[0].get('message', {}).get('content', '')
print(f'  Tokens: {t}')
print(f'  Time: ${MS}ms')
if t > 0:
    print(f'  Speed: {t/($MS/1000):.1f} tok/s')
print(f'  Preview: {txt[:80]}...')
" 2>/dev/null || echo "  (no response parsed)"

kill $PID 2>/dev/null; wait $PID 2>/dev/null
sleep 5

echo ""
echo "=== Test 2: Strata Compact Model ==="
echo ""

./rustllama serve --model $COMPACT_GGUF --strata $STRATA_FILE --port $PORT > /tmp/test-compact.log 2>&1 &
PID=$!

# Wait for port to be listening (up to 5 minutes)
echo "Waiting for server to start..."
for i in $(seq 1 100); do 
    sleep 3
    if ss -ltn | grep -q ":$PORT "; then
        echo "✓ Server listening on port $PORT after $((i*3))s"
        break
    fi
done

if ! kill -0 $PID 2>/dev/null; then
    echo "✗ ERROR: Server failed to start"
    tail -50 /tmp/test-compact.log
    mv config.toml.bak config.toml
    exit 1
fi

# Give it a moment to fully initialize
sleep 5

echo "Running inference test..."
START=$(date +%s%N)
RESP=$(curl -s http://127.0.0.1:$PORT/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain expert caching in MoE models."}],"max_tokens":64,"temperature":0}')
END=$(date +%s%N)

MS=$(( (END-START)/1000000 ))

echo "$RESP" | python3 -c "
import sys, json
d = json.load(sys.stdin)
u = d.get('usage', {})
t = u.get('completion_tokens', 0)
txt = d.get('choices', [{}])[0].get('message', {}).get('content', '')
print(f'  Tokens: {t}')
print(f'  Time: ${MS}ms')
if t > 0:
    print(f'  Speed: {t/($MS/1000):.1f} tok/s')
print(f'  Preview: {txt[:80]}...')
" 2>/dev/null || echo "  (no response parsed)"

kill $PID 2>/dev/null; wait $PID 2>/dev/null
sleep 5

# Restore config
mv config.toml.bak config.toml

echo ""
echo "=========================================="
echo "Test Complete"
echo "=========================================="