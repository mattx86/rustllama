#!/bin/bash
# Qwen4-35B-A3B bench on the NORMAL path (no FORCE_HOST) — real deployment config.
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

LOG=~/qwen4_normal.log

echo "=== Qwen4 normal-path bench (device prefill + GPU MoE where placed) ==="
RUSTLLAMA_PHASE_PROFILE=1 ./rustllama model bench \
  --model /home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --repeats 3 --ctx-size 1024 > "$LOG" 2>&1
echo "bench exit=$?"

echo "=== headline numbers ==="
grep -E 'run +[0-9]+/[0-9]+|prefill *=|decode *=|tok/s' "$LOG" | tail -15
echo "=== phase profile (top) ==="
grep -E 'us +%|ms +%|hprof|GEMM' "$LOG" | tail -25