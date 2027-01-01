#!/bin/bash
# Qwen4 heat tier benchmark — contexts >= 512 to match the fixed prompt size
set -e

LOG=~/serve/qwen4_heat_tier_ctx512plus.log
MODEL=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf

echo "=== Qwen4 heat tier bench (ctx >= 512) ==="
source /opt/intel/oneapi/setvars.sh 2>/dev/null || true
source ~/.cargo/env
cd ~/rustllama-src

# Contexts that can handle the 512-token prompt: 512, 1024, 2048
CONTEXTS=(512 1024 2048)

echo ""
echo "Testing ${#CONTEXTS[@]} context lengths: ${CONTEXTS[*]}"
echo ""

for ctx in "${CONTEXTS[@]}"; do
    echo "--- Context size: $ctx tokens ---"
    
    RUSTLLAMA_PHASE_PROFILE=1 ./target/release/rustllama model bench \
        --model "$MODEL" \
        --repeats 3 \
        --ctx-size "$ctx" \
        >> "$LOG" 2>&1
    
    # Extract decode speed for this run
    decode_line=$(grep "decode.*tok/s" "$LOG" | tail -1)
    echo "Result: $decode_line"
    echo ""
done

echo ""
echo "=== Summary across all contexts ==="
grep "decode.*tok/s" "$LOG" | tail -${#CONTEXTS[@]} | \
    awk '{print $NF}' | sort -n | \
    awk 'BEGIN {min=999999; max=0; sum=0; count=0} 
         {if ($1 < min) min=$1; if ($1 > max) max=$1; sum+=$1; count++} 
         END {printf "min=%.2f  avg=%.2f  max=%.2f  (n=%d)\n", min, sum/count, max, count}'

echo ""
echo "=== Heat tier engagement ==="
grep -c "heat tier round produced" "$LOG" || echo "0 rounds logged"
grep "moe device-resident expert matvecs" "$LOG" | tail -1 || echo "No device matvec count found"