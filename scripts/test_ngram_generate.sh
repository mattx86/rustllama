#!/bin/bash
# Test ngram speculative decoding with generate command

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Baseline (no speculative) ==="
RUSTLLAMA_TUNE_CHILD=1 ./rustllama generate \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --prompt "The quick brown fox" \
    --max-tokens 64 2>&1 | tee ~/serve/baseline-generate.log

echo ""
echo "=== With ngram speculative ==="
RUSTLLAMA_TUNE_CHILD=1 ./rustllama generate \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --prompt "The quick brown fox" \
    --max-tokens 64 2>&1 | tee ~/serve/ngram-generate.log

echo ""
echo "=== Done ==="