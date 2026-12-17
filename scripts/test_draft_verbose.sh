#!/bin/bash
# Test with verbose logging to see if draft model loads

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Checking config ==="
cat config.toml

echo ""
echo "=== Running bench with RUSTLLAMA_LOG=debug ==="
RUSTLLAMA_QWEN4_SKIP_DN_DOWNLOAD=1 RUSTLLAMA_LOG=debug ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 1 --no-head 2>&1 | grep -i "draft\|speculative\|mtp" | head -30

echo ""
echo "=== Done ==="