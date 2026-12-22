#!/bin/bash
# Extended smoke test: longer prompt, more tokens, check for coherent output

set -e

# Source Intel oneAPI for SYCL libraries
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

RUSTLLAMA="$HOME/rustllama-src/target/release/rustllama"
GGUF="$HOME/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf"
STRATA="$HOME/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata"

echo "=== Qwen4 Compact .strata extended test ==="
echo ""

# Start the server in background with --strata flag
"$RUSTLLAMA" serve \
    --model "$GGUF" \
    --strata "$STRATA" \
    --port 11435 \
    > ~/serve/extended_test.log 2>&1 &

SERVER_PID=$!
echo "Server PID: $SERVER_PID"
echo "Waiting for server to start..."
sleep 30

# Check if server is running
if ! kill -0 $SERVER_PID 2>/dev/null; then
    echo "ERROR: Server failed to start."
    cat ~/serve/extended_test.log | tail -50
    exit 1
fi

echo "Server started. Running generation with longer prompt..."
echo ""

# Try a more substantial prompt
timeout 120 "$RUSTLLAMA" generate \
    --base-url http://127.0.0.1:11435 \
    "The quick brown fox jumps over the lazy dog. This is a test of the expert cache system. Please explain how it works:" \
    --max-tokens 50 \
    --temperature 0.7 \
    2>&1 | tee ~/serve/extended_output.txt

echo ""
echo "=== Checking output for coherence ==="
# Check if output contains mostly PAD tokens or actual text
PAD_COUNT=$(grep -o "\[PAD" ~/serve/extended_output.txt | wc -l)
TOTAL_TOKENS=$(wc -w < ~/serve/extended_output.txt)
echo "PAD tokens: $PAD_COUNT"
echo "Total words: $TOTAL_TOKENS"

if [ "$PAD_COUNT" -gt "$((TOTAL_TOKENS / 2))" ]; then
    echo "WARNING: Output is mostly PAD tokens - expert cache may not be working correctly"
else
    echo "SUCCESS: Output appears to contain actual text"
fi

# Clean up
echo ""
echo "Stopping server..."
kill $SERVER_PID 2>/dev/null || true
wait $SERVER_PID 2>/dev/null || true

echo ""
echo "=== Extended test complete ==="