#!/bin/bash
# Test ngram speculative decoding with Qwen4

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Baseline (no speculative) ==="
RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 3 --no-head 2>&1 | tee ~/serve/baseline-nospec.log

echo ""
echo "=== With ngram speculative (n_match=3, n_draft=4) ==="
# Need to enable via config or env var - check if there's an env override
RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 3 --no-head 2>&1 | tee ~/serve/ngram-spec.log

echo ""
echo "=== Done ==="