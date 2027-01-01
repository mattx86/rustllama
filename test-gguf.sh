#!/bin/bash
# Test Qwen4-35B-A3B GGUF performance
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

cd ~/rustllama-src/target/release

GGUF=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
PORT=11435

echo "=== Testing GGUF Model ==="

# Backup and adjust config
cp config.toml config.toml.bak
sed -i "s/ctx_size = .*/ctx_size = 8192/" config.toml

./rustllama serve --model $GGUF --port $PORT > /tmp/gguf-test.log 2>&1 &
PID=$!

# Wait for server (up to 5 minutes - model loading takes time)
echo "Waiting for server to start..."
for i in $(seq 1 100); do 
    sleep 3
    # Check if port is actually listening, not just log messages
    if ss -ltn | grep -q ":$PORT "; then
        echo "Server listening on port $PORT after $((i*3))s"
        break
    fi
done

if ! kill -0 $PID 2>/dev/null; then
    echo "ERROR: Server failed to start"
    tail -50 /tmp/gguf-test.log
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
print(f'Tokens: {t}')
print(f'Time: ${MS}ms')
if t > 0:
    print(f'Speed: {t/($MS/1000):.1f} tok/s')
" 2>/dev/null

kill $PID 2>/dev/null; wait $PID 2>/dev/null
sleep 2
mv config.toml.bak config.toml

echo "=== GGUF Test Complete ==="