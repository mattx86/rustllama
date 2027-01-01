#!/bin/bash
# Check tokenizer + embedding sanity for Qwen4.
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

RUSTLLAMA_QWEN4_EXPERT_CACHE=0 ./rustllama serve --model "$GGUF" --port $PORT > /tmp/tok.log 2>&1 &
PID=$!
for i in $(seq 1 80); do
  sleep 3
  ss -ltn | grep -q ":$PORT " && { echo "port up after $((i*3))s"; break; }
  kill -0 $PID 2>/dev/null || { echo "DIED"; tail -15 /tmp/tok.log; exit 1; }
done
sleep 3

echo ""
echo "=== tokenize 'The capital of France is' and check IDs ==="
# Use the tokenize endpoint if available, else completions with echo+logprobs to see token strings
curl -s --max-time 60 http://127.0.0.1:$PORT/tokenize -H "Content-Type: application/json" \
  -d '{"content":"The capital of France is Paris"}' 2>/dev/null | head -c 400
echo ""
echo "--- (if no /tokenize, try via completions echo) ---"

echo ""
echo "=== completions with echo=true to see prompt tokens as the model sees them ==="
curl -s --max-time 60 http://127.0.0.1:$PORT/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4","prompt":"Hello world","max_tokens":12,"temperature":0,"echo":true}' \
  | python3 -c "
import sys,json
d=json.load(sys.stdin)
t=d.get('choices',[{}])[0].get('text','')
print(f'echoed+generated: {repr(t[:120])}')
" 2>&1

echo ""
echo "=== check model info / tokenizer config in log ==="
grep -iE "tokenizer|vocab|chat_template|bos|eos|detok" /tmp/tok.log | head -10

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