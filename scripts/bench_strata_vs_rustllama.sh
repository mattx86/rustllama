#!/bin/bash
# Benchmark: Strata (Compact Qwen4 + MTP) vs rustllama (Qwen4 Q4_K_M + external HC NextN head)
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

echo "=== Performance Comparison ==="
echo ""

# --- Baseline: Strata (currently running, port 11434) ---
echo "--- STRATA BASELINE (Compact 256k, MTP on, int8 KV) ---"
STRATA_URL="http://192.168.2.26:11434/v1/chat/completions"
STRATA_MODEL="qwen4-35b-a3b-compact"

# Warm-up request
curl -s "$STRATA_URL" -H "Content-Type: application/json" \
  -d "{\"model\": \"$STRATA_MODEL\", \"messages\": [{\"role\": \"user\", \"content\": \"Hi\"}], \"max_tokens\": 5, \"temperature\": 0}" > /dev/null 2>&1

# Timed generation test (greedy, 100 tokens)
START=$(date +%s%N)
RESPONSE=$(curl -s "$STRATA_URL" -H "Content-Type: application/json" \
  -d "{\"model\": \"$STRATA_MODEL\", \"messages\": [{\"role\": \"user\", \"content\": \"Write a short story about a robot discovering emotions.\"}], \"max_tokens\": 100, \"temperature\": 0}")
END=$(date +%s%N)

ELAPSED_MS=$(( (END - START) / 1000000 ))
TOKS=$(echo "$RESPONSE" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('usage',{}).get('completion_tokens','?'))" 2>/dev/null || echo "?")
TEXT_LEN=$(echo "$RESPONSE" | python3 -c "import sys,json; d=json.load(sys.stdin); print(len(d.get('choices',[{}])[0].get('message',{}).get('content','')))" 2>/dev/null || echo "?")

echo "  Time: ${ELAPSED_MS}ms | Tokens: $TOKS | Text length: $TEXT_LEN chars"
if [ "$TOKS" != "?" ] && [ "$TOKS" != "0" ]; then
    TOK_S=$(python3 -c "print(f'{$TOKS / ($ELAPSED_MS/1000):.1f}')" 2>/dev/null || echo "?")
    echo "  Throughput: ~$TOK_S tok/s"
fi

echo ""

# --- Test: rustllama with external HC NextN head (port 11435) ---
echo "--- RUSTLLAMA (Qwen4 Q4_K_M + DevParker MTP HC head) ---"
cd ~/rustllama-src/target/release

# Start server in background
./rustllama serve --model /home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --port 11435 > /tmp/rustllama-bench.log 2>&1 &
SERVER_PID=$!

echo "  Waiting for model load..."
for i in $(seq 1 60); do
    sleep 5
    if grep -q "listening on" /tmp/rustllama-bench.log 2>/dev/null; then
        echo "  Server ready after $((i * 5))s"
        break
    fi
    if [ $((i % 6)) -eq 0 ]; then
        echo "    ...still loading ($((i * 5))s)"
    fi
done

# Check if NextN head attached
if grep -q "external NextN/MTP draft head attached" /tmp/rustllama-bench.log; then
    echo "  ✓ External HC NextN head active"
else
    echo "  ✗ NextN head NOT attached (check log)"
fi

# Warm-up
curl -s http://127.0.0.1:11435/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen4", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 5, "temperature": 0}' > /dev/null 2>&1

# Timed generation test (same prompt, greedy, 100 tokens)
START=$(date +%s%N)
RESPONSE=$(curl -s http://127.0.0.1:11435/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen4", "messages": [{"role": "user", "content": "Write a short story about a robot discovering emotions."}], "max_tokens": 100, "temperature": 0}')
END=$(date +%s%N)

ELAPSED_MS=$(( (END - START) / 1000000 ))
TOKS=$(echo "$RESPONSE" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('usage',{}).get('completion_tokens','?'))" 2>/dev/null || echo "?")
TEXT_LEN=$(echo "$RESPONSE" | python3 -c "import sys,json; d=json.load(sys.stdin); print(len(d.get('choices',[{}])[0].get('message',{}).get('content','')))" 2>/dev/null || echo "?")

echo "  Time: ${ELAPSED_MS}ms | Tokens: $TOKS | Text length: $TEXT_LEN chars"
if [ "$TOKS" != "?" ] && [ "$TOKS" != "0" ]; then
    TOK_S=$(python3 -c "print(f'{$TOKS / ($ELAPSED_MS/1000):.1f}')" 2>/dev/null || echo "?")
    echo "  Throughput: ~$TOK_S tok/s"
fi

# Cleanup
kill $SERVER_PID 2>/dev/null
wait $SERVER_PID 2>/dev/null

echo ""
echo "=== Comparison Complete ==="
echo "Note: Strata uses Compact quantization + int8 KV; rustllama uses Q4_K_M + f32 KV."
echo "Direct speed comparison is approximate due to different quant/KV configs."