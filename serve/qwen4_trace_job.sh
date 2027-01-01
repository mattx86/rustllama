#!/bin/bash
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release
RUSTLLAMA_QWEN4_FORCE_HOST=1 ./rustllama model bench \
  --model /home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --repeats 1 --ctx-size 1024 > ~/qwen4_trace.log 2>&1
echo "BENCH EXIT $?"
echo '=== trace counts ==='
for tag in FWD EMBED LAYER MOE; do printf '%s: %s\n' "$tag" "$(grep -c "QWEN4-$tag" ~/qwen4_trace.log)"; done
echo '=== last 12 QWEN4 lines ==='
grep 'QWEN4-' ~/qwen4_trace.log | tail -12