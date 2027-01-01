#!/bin/bash
# Benchmark Compact Qwen4 (GGUF + .strata) via model bench --strata
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

COMPACT_GGUF=/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf
STRATA_CONTAINER=/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata

echo "=== Compact Qwen4 Benchmark (GGUF backbone + .strata experts) ==="
echo ""

RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model "$COMPACT_GGUF" \
    --strata "$STRATA_CONTAINER" \
    --ctx-size 8192 \
    --prompt-tokens 512 \
    --decode-tokens 64 \
    --repeats 3 \
    --no-head \
    2>&1 | grep -E "load|prefill|decode|tok/s|Error|device|backend|strata"

echo ""
echo "=== Done ==="