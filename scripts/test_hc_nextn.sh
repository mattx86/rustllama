#!/bin/bash
# Test hyper-connection NextN head with DevParker's MTP draft model
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Testing external NextN head with HC support ==="
echo "Model: Qwen4-35B-A3B Q4_K_M"
echo "Draft: DevParker MTP (hyper-connection variant)"

# Back up existing config, add our test settings to the [inference] section
cp config.toml config.toml.bak 2>/dev/null || true

# Reduce context size for faster test loading (131K -> 4K)
sed -i 's/ctx_size = 131072/ctx_size = 4096/' config.toml

# Add nextn_head_path and speculative_mtp to existing [inference] section
sed -i '/^\[inference\]/a nextn_head_path = "/home/mcs/serve/models/mtp/mtp-Qwen4-35B-A3B-Q4_K-full-vocab-Q4_0-tables.gguf"\nspeculative_mtp = true' config.toml

# Also add model path if not present
if ! grep -q "^\[model\]" config.toml; then
    cat >> config.toml << 'EOF'

[model]
path = "/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
EOF
fi

echo "Config after modification:"
cat config.toml
echo "---"

echo "Starting server with --model flag..."
./rustllama serve --model /home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --port 11435 > /tmp/hc-test.log 2>&1 &
SERVER_PID=$!

# Wait up to 600 seconds for model to load (35B model + GPU upload + tune can take 5+ min)
echo "Waiting for model load (up to 600s)..."
for i in $(seq 1 60); do
    sleep 10
    if grep -q "listening on\|rustllama-server listening" /tmp/hc-test.log; then
        echo "Server ready after $((i * 10)) seconds"
        break
    fi
    # Check for fatal errors (not benign tune warnings)
    if grep -q "panic\|FATAL\|cannot.*load\|model.*error" /tmp/hc-test.log; then
        echo "FATAL ERROR detected at $((i * 10))s:"
        grep -i "panic\|FATAL\|cannot\|error" /tmp/hc-test.log | tail -5
        break
    fi
    if [ $((i % 6)) -eq 0 ]; then
        echo "  ...still loading ($((i * 10))s) - $(tail -1 /tmp/hc-test.log | head -c 80)"
    fi
done

# Check logs for model loading and HC detection
echo "--- Server log (last 40 lines) ---"
tail -40 /tmp/hc-test.log

if grep -q "hyper-connection variant tensors detected" /tmp/hc-test.log; then
    echo "✓ Hyper-connection tensors detected!"
elif grep -qi "loaded\|model.*ready\|listening" /tmp/hc-test.log; then
    echo "? Model appears loaded, checking for HC activation..."
else
    echo "✗ Server may not have loaded model properly"
fi

# Quick generation test
echo "Testing generation..."
RESPONSE=$(curl -s http://localhost:11435/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen4", "prompt": "Hello, my name is", "max_tokens": 20}' 2>/dev/null)

if [ -n "$RESPONSE" ]; then
    echo "$RESPONSE" | python3 -c "import sys,json; d=json.load(sys.stdin); print('Output:', d.get('choices',[{}])[0].get('text','NO OUTPUT')[:100])" 2>/dev/null || echo "Raw response: $RESPONSE" | head -c 200
else
    echo "No response from server"
fi

# Cleanup: restore original config
kill $SERVER_PID 2>/dev/null
wait $SERVER_PID 2>/dev/null
if [ -f config.toml.bak ]; then
    mv config.toml.bak config.toml
fi

echo "=== Test complete ==="