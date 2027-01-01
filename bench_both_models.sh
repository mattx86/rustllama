#!/bin/bash
# Benchmark both GGUF and .strata versions of Qwen4-35B-A3B
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

GGUF=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
STRATA_MODEL=/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata

echo "=== Qwen4-35B-A3B Performance Benchmark ==="
echo ""

echo "--- GGUF Version (Q4_K_M, 3 shards) ---"
RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model "$GGUF" \
    --ctx-size 8192 \
    --prompt-tokens 512 \
    --decode-tokens 64 \
    --repeats 3 \
    --no-head \
    2>&1 | grep -E "load|prefill|decode|tok/s|Error|device|backend"

echo ""
echo "--- .strata Version (Compact, Q4-Lite experts) ---"
RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model "$STRATA_MODEL" \
    --ctx-size 8192 \
    --prompt-tokens 512 \
    --decode-tokens 64 \
    --repeats 3 \
    --no-head \
    2>&1 | grep -E "load|prefill|decode|tok/s|Error|device|backend"

echo ""
echo "=== Done ==="