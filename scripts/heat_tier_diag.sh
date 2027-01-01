#!/bin/bash
# Quick heat tier diagnostic — check if promoted tensors are being used
# No set -e: we want to see all diagnostics even if bench fails/times out

LOG=~/serve/heat_tier_diag.log
MODEL=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf

echo "=== Heat tier diagnostic ==="
source /opt/intel/oneapi/setvars.sh 2>/dev/null || true
source ~/.cargo/env
cd ~/rustllama-src

export RUSTLLAMA_QWEN4_HEAT_DEBUG=1

echo "Running bench with debug (skip autotune)..."
export RUSTLLAMA_TUNE_CHILD=1
timeout 180 ./target/release/rustllama model bench \
  --model "$MODEL" \
  --ctx-size 640 \
  --repeats 1 \
  > /tmp/diag_stdout.log 2>/tmp/diag_stderr.log || true

echo ""
echo "Exit code: $?"
echo ""
echo "Heat tier messages:"
grep -c 'heat tier' /tmp/diag_stderr.log || echo "0"
echo ""
echo "Promoted tensor usage:"
grep -c 'using promoted' /tmp/diag_stderr.log || echo "0"
echo ""
echo "First 10 heat tier lines:"
grep 'heat tier' /tmp/diag_stderr.log | head -10
echo ""
echo "Last 5 stderr lines:"
tail -5 /tmp/diag_stderr.log