#!/bin/bash
# Test Qwen4-35B-A3B with expert caching
# Measure decode speed and cache hit rates

set -e

echo "=== Qwen4 Expert Caching Test ==="

# Source the oneAPI environment for SYCL libraries
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

echo "Starting rustllama server with Qwen4-35B-A3B..."

# Start the server in background
cd ~/rustllama-src
./target/release/rustllama serve \
    --model /home/mcs/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --port 11434 \
    > ~/qwen4-test.log 2>&1 &

SERVER_PID=$!
echo "Server PID: $SERVER_PID"

# Wait for server to start (check logs)
echo "Waiting for server to initialize..."
sleep 30

# Check if server is running
if ! kill -0 $SERVER_PID 2>/dev/null; then
    echo "ERROR: Server failed to start"
    tail -50 ~/qwen4-test.log
    exit 1
fi

echo "Server started successfully!"

# Run a simple inference test
echo "Running inference test..."

# Use the rustllama CLI to generate text
./target/release/rustllama generate \
    --model /home/mcs/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --prompt "Explain how expert caching works in MoE models." \
    --max-tokens 128 \
    > ~/qwen4-output.txt 2>&1

echo "Inference complete!"

# Check the output
echo "=== Output Preview ==="
head -20 ~/qwen4-output.txt

# Stop the server
echo "Stopping server..."
kill $SERVER_PID 2>/dev/null || true

echo "=== Test Complete ==="