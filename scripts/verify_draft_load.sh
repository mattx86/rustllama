#!/bin/bash
# Verify the external MTP draft model loads correctly

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Config ==="
cat config.toml

echo ""
echo "=== Draft model file ==="
ls -lh ~/serve/models/mtp/*.gguf

echo ""
echo "=== Load test (model bench, 1 repeat) ==="
RUSTLLAMA_QWEN4_SKIP_DN_DOWNLOAD=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 1 --no-head 2>&1 | tail -20

echo ""
echo "=== Exit code: $? ==="
echo "=== Done ==="