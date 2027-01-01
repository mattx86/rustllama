#!/bin/bash
# Test GGUF output coherence: completions (raw) vs chat (templated).
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

GGUF=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
PORT=11435

~/.local/bin/strata launch --stop >/dev/null 2>&1
for i in $(seq 1 120); do
  pf=1; ss -ltn | grep -q ':11434 ' && pf=0
  pg=1; pgrep -f "strata_control.runtime" >/dev/null && pg=0
  [ $pf -eq 1 ] && [ $pg -eq 1 ] && break
  sleep 1
done
echo "Strata stopped after ${i}s"

cp config.toml config.toml.bak
sed -i 's/^speculative_mtp = .*/speculative_mtp = false/' config.toml
sed -i 's/^speculative_ngram = .*/speculative_ngram = false/' config.toml
sed -i '/^nextn_head_path/d' config.toml
trap '{ [ -f config.toml.bak ] && mv config.toml.bak config.toml; }' EXIT

./rustllama serve --model "$GGUF" --port $PORT > /tmp/coherence.log 2>&1 &
PID=$!
for i in $(seq 1 80); do
  sleep 3
  ss -ltn | grep -q ":$PORT " && { echo "Port up after $((i*3))s"; break; }
  kill -0 $PID 2>/dev/null || { echo "DIED"; tail -20 /tmp/coherence.log; exit 1; }
done
sleep 3

echo ""
echo "=== TEST A: /v1/completions (raw prompt, no chat template) ==="
RA=$(curl -s --max-time 120 http://127.0.0.1:$PORT/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","prompt":"The capital of France is","max_tokens":16,"temperature":0}')
echo "$RA" | python3 -c "
import sys,json
d=json.load(sys.stdin)
t=d.get('choices',[{}])[0].get('text','')
u=d.get('usage',{})
print(f'completion_tokens={u.get(\"completion_tokens\",0)} prefill_ms={u.get(\"prefill_ms\",0):.0f} decode_ms={u.get(\"decode_ms\",0):.0f}')
print(f'text: {repr(t[:80])}')
" 2>&1

echo ""
echo "=== TEST B: /v1/chat/completions (templated) ==="
RB=$(curl -s --max-time 120 http://127.0.0.1:$PORT/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is the capital of France? Answer in one word."}],"max_tokens":16,"temperature":0}')
echo "$RB" | python3 -c "
import sys,json
d=json.load(sys.stdin)
t=d.get('choices',[{}])[0].get('message',{}).get('content','')
u=d.get('usage',{})
print(f'completion_tokens={u.get(\"completion_tokens\",0)} prefill_ms={u.get(\"prefill_ms\",0):.0f} decode_ms={u.get(\"decode_ms\",0):.0f}')
print(f'text: {repr(t[:80])}')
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