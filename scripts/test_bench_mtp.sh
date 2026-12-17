#!/bin/bash
# Test rustllama with MTP speculation (RUSTLLAMA_BENCH_SPEC=1)
# MTP should be tried first if available, fall back to ngram

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Rustllama: model bench WITHOUT speculation ==="
RUSTLLAMA_QWEN4_SKIP_DN_DOWNLOAD=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 3 --no-head 2>&1 | tail -15

echo ""
echo "=== Rustllama: model bench WITH speculation (RUSTLLAMA_BENCH_SPEC=1) ==="
echo "Note: Will try MTP first if model supports it, else fall back to ngram"
RUSTLLAMA_QWEN4_SKIP_DN_DOWNLOAD=1 RUSTLLAMA_BENCH_SPEC=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 3 --no-head 2>&1 | tail -15

echo ""
echo "=== Done ==="