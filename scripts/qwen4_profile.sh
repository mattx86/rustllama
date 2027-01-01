#!/bin/bash
# Profile Qwen4 decode — single run, full phase profile
set -e

source /opt/intel/oneapi/setvars.sh --force 2>/dev/null || true
source ~/.cargo/env
cd ~/rustllama-src

export RUSTLLAMA_PHASE_PROFILE=1
export RUSTLLAMA_QWEN4_HEAT_DEBUG=0

./target/release/rustllama model bench \
    --model /home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 1 \
    --ctx-size 640 \
    2>&1 | tee ~/serve/qwen4_profile.log

echo ""
echo "=== Phase profile summary ==="
grep -E '\[phase\]|moe|host|device-resident|tok/s' ~/serve/qwen4_profile.log | tail -30