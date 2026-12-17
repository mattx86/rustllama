#!/bin/bash
# Quick check if draft model loads

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Config ==="
grep speculative config.toml

echo ""
echo "=== Quick load test (5 seconds) ==="
timeout 10 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 1 --no-head 2>&1 | head -30 &

PID=$!
sleep 8
kill $PID 2>/dev/null

echo ""
echo "=== Checking for draft model files ==="
ls -lh ~/serve/models/mtp/*.gguf

echo ""
echo "=== Done ==="