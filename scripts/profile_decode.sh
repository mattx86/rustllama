#!/bin/bash
# Profile device decode to find bottlenecks

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Profiled device decode (RUSTLLAMA_PHASE_PROFILE=1) ==="
RUSTLLAMA_PHASE_PROFILE=1 RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 1 --no-head 2>&1 | tee ~/serve/profiled-decode.log

echo ""
echo "=== Done ==="