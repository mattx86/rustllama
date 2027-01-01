#!/bin/bash
# Qwen4 heat tier benchmark — normal path (no FORCE_HOST), repeats 3
set -e

LOG=~/serve/qwen4_heat_tier_bench.log
MODEL=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf

echo "=== Qwen4 heat tier bench (normal path, repeats 3) ==="
source /opt/intel/oneapi/setvars.sh 2>/dev/null || true
source ~/.cargo/env
cd ~/rustllama-src

RUSTLLAMA_PHASE_PROFILE=1 ./target/release/rustllama model bench \
    --model "$MODEL" \
    --repeats 3 \
    --ctx-size 1024 \
    > "$LOG" 2>&1

echo "=== headline numbers ==="
grep -E "(prefill|decode|tok/s)" "$LOG" | tail -20 || echo "No timing lines found"

echo "=== heat tier engagement check ==="
grep -i "heat tier\|promoted\|swap" "$LOG" | head -10 || echo "No heat tier markers found"

echo "=== phase profile (top) ==="
grep -A 5 "phase profile" "$LOG" | tail -10 || echo "No profile section"

echo "=== bench exit code: $? ==="