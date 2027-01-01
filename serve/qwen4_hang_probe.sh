#!/bin/bash
# Controlled Qwen4 bench run: hard timeout + backtrace, capture hang point.
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

LOG=~/qwen4_hang.log
export RUST_BACKTRACE=1
export RUSTLLAMA_QWEN4_FORCE_HOST=1

echo "=== starting bench under timeout 180s ==="
timeout 180 ./rustllama model bench \
  --model /home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --repeats 1 --ctx-size 1024 > "$LOG" 2>&1
RC=$?
echo "=== bench exit code: $RC (124 = timed out / hung) ==="

echo "=== last 25 lines before hang ==="
tail -25 "$LOG"
echo "=== any panic/backtrace/moe lines ==="
grep -nE 'panic|backtrace|thread|moe|expert|deadlock|RUST_BACKTRACE' "$LOG" | tail -20