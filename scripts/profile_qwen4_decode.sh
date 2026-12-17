#!/bin/bash
# Quick profiling of Qwen4 decode to understand the 8 tok/s bottleneck.
# Run on the Linux box with GPU access.

set -e

echo "=== Qwen4 Decode Profiling ==="
echo ""

# Check if we can run with device prefill at n=1
echo "Test 1: Device prefill at n=1 (RUSTLLAMA_QWEN4_DEV_MIN_ROWS=1)"
export RUSTLLAMA_QWEN4_DEV_MIN_ROWS=1
export RUSTLLAMA_PHASE_PROFILE=1

# Run a short generation and capture timing
timeout 30s ./rustllama generate \
    --model ~/models/Qwen4-35B-A3B-Q4_K_M.gguf \
    --prompt "Hello, my name is" \
    --max-tokens 10 \
    2>&1 | tee /tmp/qwen4_decode_profile.log || true

echo ""
echo "=== Baseline (host forward) ==="
unset RUSTLLAMA_QWEN4_DEV_MIN_ROWS
unset RUSTLLAMA_PHASE_PROFILE

timeout 30s ./rustllama generate \
    --model ~/models/Qwen4-35B-A3B-Q4_K_M.gguf \
    --prompt "Hello, my name is" \
    --max-tokens 10 \
    2>&1 | tee /tmp/qwen4_decode_baseline.log || true

echo ""
echo "Done. Check /tmp/qwen4_decode_profile.log and /tmp/qwen4_decode_baseline.log"