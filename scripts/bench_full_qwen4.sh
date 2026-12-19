#!/bin/bash
# Benchmark full Qwen4 to check device decode performance

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

cd ~/rustllama-src/target/release

M=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf

echo "=== Benchmarking Full Qwen4 (checking device decode) ==="
RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model $M \
    --ctx-size 8192 \
    --prompt-tokens 63 \
    --decode-tokens 64 \
    --repeats 1 \
    2>&1 | grep -E "load|prefill|decode|tok/s|device|Error"

echo ""
echo "=== Done ==="