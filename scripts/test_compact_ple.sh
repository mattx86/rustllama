#!/bin/bash
# Test Compact Qwen4 with external PLE support via gpu-window

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

echo "=== Testing Compact Qwen4 with External PLE ==="
echo ""

cd ~/rustllama-src/target/release

M=/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf
PLE=/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf

# Verify config has ple_path set
grep -q "ple_path" config.toml && echo "Config has ple_path: OK" || echo "WARNING: ple_path not in config!"

echo ""
echo "--- Running benchmark (3 repeats, 63 prompt tokens, 64 decode tokens) ---"
RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model $M \
    --ctx-size 8192 \
    --prompt-tokens 63 \
    --decode-tokens 64 \
    --repeats 3 \
    2>&1 | grep -E "load|prefill|decode|tok/s|Error|device"

echo ""
echo "=== Test Complete ==="