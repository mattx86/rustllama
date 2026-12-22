#!/bin/bash
# Quick smoke test: load Qwen4 Compact with .strata and generate a few tokens
# This verifies the expert cache wiring works without needing full benchmark infrastructure.

set -e

# Source Intel oneAPI for SYCL libraries
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

RUSTLLAMA="$HOME/rustllama-src/target/release/rustllama"
GGUF="$HOME/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf"
STRATA="$HOME/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata"

echo "=== Qwen4 Compact .strata expert cache smoke test ==="
echo "GGUF: $GGUF"
echo "STRATA: $STRATA"
echo ""

# Check if files exist
if [ ! -f "$GGUF" ]; then
    echo "ERROR: GGUF not found at $GGUF"
    exit 1
fi

if [ ! -f "$STRATA" ]; then
    echo "ERROR: .strata file not found at $STRATA"
    exit 1
fi

echo "Files exist. Starting server with --strata..."
echo ""

# Start the server in background with --strata flag
"$RUSTLLAMA" serve \
    --model "$GGUF" \
    --strata "$STRATA" \
    --port 11435 \
    > ~/serve/smoke_server.log 2>&1 &

SERVER_PID=$!
echo "Server PID: $SERVER_PID"
echo "Waiting for server to start (this may take a while for large models)..."
sleep 30

# Check if server is running
if ! kill -0 $SERVER_PID 2>/dev/null; then
    echo "ERROR: Server failed to start. Check ~/serve/smoke_server.log"
    cat ~/serve/smoke_server.log | tail -50
    exit 1
fi

echo "Server started. Running generation test..."
echo ""

# Run a quick generation test via the server
timeout 60 "$RUSTLLAMA" generate \
    --base-url http://127.0.0.1:11435 \
    "Hello, my name is" \
    --max-tokens 10 \
    --temperature 0.7 \
    2>&1 | head -50

# Clean up
echo ""
echo "Stopping server..."
kill $SERVER_PID 2>/dev/null || true
wait $SERVER_PID 2>/dev/null || true

echo ""
echo "=== Smoke test complete ==="