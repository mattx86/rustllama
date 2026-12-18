#!/bin/bash
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== rustllama Qwen4 Benchmark (GPU window: Strata stopped) ==="
echo ""

M=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
HC=/home/mcs/serve/models/mtp/mtp-Qwen4-35B-A3B-Q4_K-full-vocab-Q4_0-tables.gguf

# --- Test 1: Baseline (no MTP) ---
echo "--- BASELINE: No NextN head ---"
cp config.toml config.toml.bak
sed -i "/nextn_head_path/d; /speculative_mtp/d" config.toml
sed -i "s/ctx_size = 131072/ctx_size = 8192/" config.toml

RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench --model $M --ctx-size 8192 --prompt-tokens 512 --decode-tokens 64 --repeats 3 2>&1 | grep -E "run|prefill|decode|wall|tok/s"

echo ""

# --- Test 2: With HC NextN head + MTP ---
echo "--- WITH HC NEXTN HEAD (MTP speculation) ---"
sed -i "/^\[inference\]/a nextn_head_path = \"$HC\"\nspeculative_mtp = true" config.toml

RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench --model $M --ctx-size 8192 --prompt-tokens 512 --decode-tokens 64 --repeats 3 2>&1 | grep -E "run|prefill|decode|wall|tok/s|NextN|attached"

echo ""
mv config.toml.bak config.toml
echo "=== Done ==="
echo ""
echo "Note: Strata baseline was measured separately via HTTP API before this job."
echo "Strata (Compact + MTP): ~22.8 tok/s decode at ctx 8192 equivalent."