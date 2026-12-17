#!/bin/bash
# Test skip DeltaNet download optimization

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Baseline (min_rows=1, no skip) ==="
RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 3 --no-head 2>&1 | tee ~/serve/baseline-skip.log

echo ""
echo "=== With RUSTLLAMA_QWEN4_SKIP_DN_DOWNLOAD=1 ==="
RUSTLLAMA_QWEN4_SKIP_DN_DOWNLOAD=1 RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 3 --no-head 2>&1 | tee ~/serve/skip-dn-bench.log

echo ""
echo "=== Done ==="