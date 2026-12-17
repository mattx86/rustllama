#!/bin/bash
# Compare rustllama (with speculation) vs Strata via API
# Run this through gpu-window.sh when Strata can be paused

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Starting rustllama server with speculation ==="
RUSTLLAMA_QWEN4_SKIP_DN_DOWNLOAD=1 ./rustllama serve \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --port 11435 &
SERVER_PID=$!

sleep 10  # Wait for model to load

echo ""
echo "=== Rustllama with ngram speculation (config: speculative_ngram=true) ==="
for i in 1 2 3; do
    curl -s http://127.0.0.1:11435/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{"model":"qwen4","messages":[{"role":"user","content":"The quick brown fox jumps over the lazy dog. This is a classic pangram used for typing practice and font testing. It contains every letter of the English alphabet at least once."}],"max_tokens":64,"stream":false}' \
        2>/dev/null | python3 -c "
import sys,json,time
start=time.time()
d=json.load(sys.stdin)
elapsed=time.time()-start
usage=d.get(\"usage\",{})
completion=usage.get(\"completion_tokens\",0)
prompt=usage.get(\"prompt_tokens\",0)
print(f\"run $i: prompt={prompt} completion={completion} time={elapsed:.2f}s tok/s={completion/elapsed:.1f}\")"
done

echo ""
echo "=== Strata (for comparison, --spec 2) ==="
for i in 1 2 3; do
    curl -s http://192.168.2.26:11434/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{"model":"qwen4-35b-a3b-compact","messages":[{"role":"user","content":"The quick brown fox jumps over the lazy dog. This is a classic pangram used for typing practice and font testing. It contains every letter of the English alphabet at least once."}],"max_tokens":64,"stream":false}' \
        2>/dev/null | python3 -c "
import sys,json,time
start=time.time()
d=json.load(sys.stdin)
elapsed=time.time()-start
usage=d.get(\"usage\",{})
completion=usage.get(\"completion_tokens\",0)
prompt=usage.get(\"prompt_tokens\",0)
print(f\"run $i: prompt={prompt} completion={completion} time={elapsed:.2f}s tok/s={completion/elapsed:.1f}\")"
done

kill $SERVER_PID 2>/dev/null
wait $SERVER_PID 2>/dev/null

echo ""
echo "=== Done ==="