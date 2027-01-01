#!/bin/bash
# Test Qwen4-35B-A3B performance: GGUF vs Strata Compact
# Measure decode tok/s against Strata's 33-35 tok/s baseline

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

# Backup config
cp config.toml config.toml.bak

# Ensure ctx_size is reasonable for testing
sed -i "s/ctx_size = .*/ctx_size = 8192/" config.toml

echo "=== Test 1: GGUF Model (3-shard) ==="
echo ""

./rustllama serve --model $GGUF --port $PORT > /tmp/test-gguf.log 2>&1 &
PID=$!

# Wait for server to start
for i in $(seq 1 40); do 
    sleep 3
    grep -q "listening\|Server started" /tmp/test-gguf.log && break
done

if ! kill -0 $PID 2>/dev/null; then
    echo "ERROR: Server failed to start"
    tail -50 /tmp/test-gguf.log
    exit 1
fi

echo "Server started. Running inference test..."

# Run a generation test with timing
START=$(date +%s%N)
RESP=$(curl -s http://127.0.0.1:$PORT/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain the benefits of expert caching in MoE models. Be detailed."}],"max_tokens":128,"temperature":0}')
END=$(date +%s%N)

MS=$(( (END-START)/1000000 ))

echo "$RESP" | python3 -c "
import sys, json
d = json.load(sys.stdin)
u = d.get('usage', {})
t = u.get('completion_tokens', 0)
txt = d.get('choices', [{}])[0].get('message', {}).get('content', '')
print(f'  Tokens generated: {t}')
print(f'  Time: ${MS}ms')
if t > 0:
    print(f'  Speed: {t/($MS/1000):.1f} tok/s')
print(f'  Text preview: {txt[:100]}...')
" 2>/dev/null

kill $PID 2>/dev/null; wait $PID 2>/dev/null
sleep 3

echo ""
echo "=== Test 2: Strata Compact Model ==="
echo ""

./rustllama serve --model $COMPACT_GGUF --strata $STRATA_FILE --port $PORT > /tmp/test-compact.log 2>&1 &
PID=$!

# Wait for server to start
for i in $(seq 1 40); do 
    sleep 3
    grep -q "listening\|Server started" /tmp/test-compact.log && break
done

if ! kill -0 $PID 2>/dev/null; then
    echo "ERROR: Server failed to start"
    tail -50 /tmp/test-compact.log
    exit 1
fi

echo "Server started. Running inference test..."

# Run the same generation test
START=$(date +%s%N)
RESP=$(curl -s http://127.0.0.1:$PORT/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain the benefits of expert caching in MoE models. Be detailed."}],"max_tokens":128,"temperature":0}')
END=$(date +%s%N)

MS=$(( (END-START)/1000000 ))

echo "$RESP" | python3 -c "
import sys, json
d = json.load(sys.stdin)
u = d.get('usage', {})
t = u.get('completion_tokens', 0)
txt = d.get('choices', [{}])[0].get('message', {}).get('content', '')
print(f'  Tokens generated: {t}')
print(f'  Time: ${MS}ms')
if t > 0:
    print(f'  Speed: {t/($MS/1000):.1f} tok/s')
print(f'  Text preview: {txt[:100]}...')
" 2>/dev/null

kill $PID 2>/dev/null; wait $PID 2>/dev/null
sleep 3

# Restore config
mv config.toml.bak config.toml

echo ""
echo "=========================================="
echo "Test Complete"
echo "=========================================="