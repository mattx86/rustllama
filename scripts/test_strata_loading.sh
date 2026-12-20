#!/bin/bash
# Test .strata expert loading with chunked f16 direct-write approach
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src

echo "=== Starting Compact Qwen4 with .strata experts (30min timeout) ==="
timeout 1800 ./target/release/rustllama serve \
  --model /home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf \
  --strata /home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata \
  > /tmp/serve_strata_test.log 2>&1

echo "=== Exit code: $? ==="
echo "=== Layers completed: $(grep -c 'layer.*experts 256/256' /tmp/serve_strata_test.log) ==="
tail -20 /tmp/serve_strata_test.log