#!/bin/bash
# Profile with device MoE enabled

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Profiled decode with RUSTLLAMA_DEV_STEP_MOE=1 ==="
RUSTLLAMA_PHASE_PROFILE=1 RUSTLLAMA_DEV_STEP_MOE=1 RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 1 --no-head 2>&1 | tee ~/serve/profiled-moe-device.log

echo ""
echo "=== Done ==="