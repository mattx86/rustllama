#!/bin/bash
# Compare rustllama vs Strata with same workload

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Rustllama: model bench (no speculation) ==="
RUSTLLAMA_QWEN4_SKIP_DN_DOWNLOAD=1 RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --repeats 3 --no-head 2>&1 | tail -15

echo ""
echo "=== Strata: chat completions (with speculation) ==="
for i in 1 2 3; do
    curl -s http://192.168.2.26:11434/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{"model":"qwen4-35b-a3b-compact","messages":[{"role":"user","content":"Write a detailed explanation of how neural networks learn through backpropagation, covering gradient descent, activation functions, and the chain rule."}],"max_tokens":128,"stream":false}' \
        2>/dev/null | python3 -c "
import sys,json,time
start=time.time()
d=json.load(sys.stdin)
elapsed=time.time()-start
usage=d.get(\"usage\",{})
completion=usage.get(\"completion_tokens\",0)
print(f\"run $i: tokens={completion} time={elapsed:.2f}s tok/s={completion/elapsed:.1f}\")"
done

echo ""
echo "=== Done ==="