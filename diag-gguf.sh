#!/bin/bash
# Diagnose the GGUF empty-response issue. No code changes.
# Stops Strata, starts GGUF server, sends ONE request, captures raw response.

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

cd ~/rustllama-src/target/release

GGUF=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
PORT=11435

echo "=== GGUF diagnostic ==="

# Stop Strata to free VRAM
~/.local/bin/strata launch --stop >/dev/null 2>&1
for i in $(seq 1 120); do
  pf=1; ss -ltn | grep -q ':11434 ' && pf=0
  pg=1; pgrep -f "strata_control.runtime" >/dev/null && pg=0
  [ $pf -eq 1 ] && [ $pg -eq 1 ] && break
  sleep 1
done
echo "Strata stopped after ${i}s"

# Backup config, disable MTP for clean decode
cp config.toml config.toml.bak
sed -i 's/^speculative_mtp = .*/speculative_mtp = false/' config.toml
sed -i 's/^speculative_ngram = .*/speculative_ngram = false/' config.toml
sed -i '/^nextn_head_path/d' config.toml

restore() { [ -f config.toml.bak ] && mv config.toml.bak config.toml; }
trap restore EXIT

echo "Starting GGUF server..."
./rustllama serve --model "$GGUF" --port $PORT > /tmp/diag-gguf.log 2>&1 &
PID=$!

# Wait for port to listen (up to 4 min)
for i in $(seq 1 80); do
  sleep 3
  ss -ltn | grep -q ":$PORT " && { echo "Port up after $((i*3))s"; break; }
  kill -0 $PID 2>/dev/null || { echo "SERVER DIED"; tail -20 /tmp/diag-gguf.log; exit 1; }
done

sleep 3
echo ""
echo "=== Health check ==="
curl -s --max-time 10 http://127.0.0.1:$PORT/healthz; echo ""
echo ""
echo "=== Models list ==="
curl -s --max-time 10 http://127.0.0.1:$PORT/v1/models | head -c 400; echo ""
echo ""
echo "=== Single chat request (raw response) ==="
START=$(date +%s%N)
RESP=$(curl -s --max-time 120 http://127.0.0.1:$PORT/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Say hello."}],"max_tokens":32,"temperature":0}')
END=$(date +%s%N)
MS=$(( (END-START)/1000000 ))
echo "Wall: ${MS}ms"
echo "Raw response:"
echo "$RESP" | head -c 800
echo ""
echo ""
echo "=== Parsed ==="
echo "$RESP" | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    t = d.get('usage', {}).get('completion_tokens', 0)
    txt = d.get('choices',[{}])[0].get('message',{}).get('content','')
    print(f'tokens={t} speed={t/($MS/1000):.1f} tok/s' if t else 'no tokens')
    print(f'text: {txt[:60]}')
except Exception as e:
    print(f'PARSE ERROR: {e}')
" 2>&1

kill $PID 2>/dev/null; wait $PID 2>/dev/null
echo ""
echo "=== Restarting Strata ==="
setsid nohup bash ~/serve/strata.sh > ~/serve/strata.log 2>&1 < /dev/null &
for i in $(seq 1 96); do
  sleep 5
  st=$(~/.local/bin/strata launch --status 2>/dev/null)
  case "$st" in *ready*) echo "Strata ready after $((i*5))s"; break;; esac
done
echo "=== Done ==="