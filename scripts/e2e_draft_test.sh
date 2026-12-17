#!/bin/bash
# End-to-end test: rustllama with draft model vs Strata on real text

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Starting rustllama server with draft model ==="
RUSTLLAMA_QWEN4_SKIP_DN_DOWNLOAD=1 ./rustllama serve \
    --model ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --port 11435 &
SERVER_PID=$!

echo "Waiting for server to start..."
sleep 15

# Check if server is up
if ! curl -s http://127.0.0.1:11435/v1/models >/dev/null 2>&1; then
    echo "ERROR: Server failed to start"
    kill $SERVER_PID 2>/dev/null
    exit 1
fi

echo ""
echo "=== Rustllama with draft model (k=2) ==="
for i in 1 2 3; do
    curl -s http://127.0.0.1:11435/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain in detail how quantum computing works, including superposition, entanglement, and the role of qubits in modern cryptography. Be thorough and technical."}],"max_tokens":128,"stream":false}' \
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
echo "=== Strata (for comparison, --spec 2 with MTP) ==="
for i in 1 2 3; do
    curl -s http://192.168.2.26:11434/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{"model":"qwen4-35b-a3b-compact","messages":[{"role":"user","content":"Explain in detail how quantum computing works, including superposition, entanglement, and the role of qubits in modern cryptography. Be thorough and technical."}],"max_tokens":128,"stream":false}' \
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
echo "=== Stopping rustllama server ==="
kill $SERVER_PID 2>/dev/null
wait $SERVER_PID 2>/dev/null

echo ""
echo "=== Done ==="