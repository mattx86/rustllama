#!/bin/bash
# Quick test - just load and generate one token

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

cd ~/rustllama-src/target/release

M=/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf

echo "=== Loading Compact Qwen4 with PLE ==="
RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model $M \
    --ctx-size 8192 \
    --prompt-tokens 63 \
    --decode-tokens 64 \
    --repeats 1 \
    2>&1 | tail -50

echo ""
echo "=== Done ==="