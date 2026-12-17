#!/bin/bash
# Test device MoE at n=1 (decode)

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Device MoE decode test ==="
RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 3 --no-head 2>&1 | tee ~/serve/device-moe-bench.log

echo ""
echo "=== Done ==="