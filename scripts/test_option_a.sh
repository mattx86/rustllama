#!/bin/bash
# Test Option A: RUSTLLAMA_QWEN4_DEV_MIN_ROWS=1 to see if device prefill can handle n=1

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Baseline (host forward, min_rows=64) ==="
RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 3 --no-head 2>&1 | tee ~/serve/baseline-bench.log

echo ""
echo "=== Option A: Device prefill at n=1 (min_rows=1) ==="
RUSTLLAMA_QWEN4_DEV_MIN_ROWS=1 RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 3 --no-head 2>&1 | tee ~/serve/option-a-bench.log

echo ""
echo "=== Done ==="