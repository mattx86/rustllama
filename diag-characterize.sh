#!/bin/bash
# Characterize the Qwen4 garbage output: multiple prompts, check patterns.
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
# Disable my cache (it's a net negative and output is garbage anyway)
export RUSTLLAMA_QWEN4_EXPERT_CACHE=0
trap '{ [ -f config.toml.bak ] && mv config.toml.bak config.toml; }' EXIT

RUSTLLAMA_QWEN4_EXPERT_CACHE=0 ./rustllama serve --model "$GGUF" --port $PORT > /tmp/char.log 2>&1 &
PID=$!
for i in $(seq 1 80); do
  sleep 3
  ss -ltn | grep -q ":$PORT " && { echo "port up after $((i*3))s"; break; }
  kill -0 $PID 2>/dev/null || { echo "DIED"; tail -15 /tmp/char.log; exit 1; }
done
sleep 3

echo ""
echo "=== Prompt 1: factual ==="
curl -s --max-time 90 http://127.0.0.1:$PORT/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4","prompt":"The capital of France is","max_tokens":24,"temperature":0}' \
  | python3 -c "import sys,json; d=json.load(sys.stdin); print(repr(d.get('choices',[{}])[0].get('text','')))" 2>&1

echo ""
echo "=== Prompt 2: instruction ==="
curl -s --max-time 90 http://127.0.0.1:$PORT/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4","prompt":"def hello_world():","max_tokens":24,"temperature":0}' \
  | python3 -c "import sys,json; d=json.load(sys.stdin); print(repr(d.get('choices',[{}])[0].get('text','')))" 2>&1

echo ""
echo "=== Prompt 3: chat-style raw ==="
curl -s --max-time 90 http://127.0.0.1:$PORT/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4","prompt":"Q: What is 2+2?\nA:","max_tokens":24,"temperature":0}' \
  | python3 -c "import sys,json; d=json.load(sys.stdin); print(repr(d.get('choices',[{}])[0].get('text','')))" 2>&1

echo ""
echo "=== Prompt 4: longer context, check if it ever becomes coherent ==="
curl -s --max-time 90 http://127.0.0.1:$PORT/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4","prompt":"Once upon a time","max_tokens":48,"temperature":0.7}' \
  | python3 -c "import sys,json; d=json.load(sys.stdin); print(repr(d.get('choices',[{}])[0].get('text','')))" 2>&1

echo ""
echo "=== check logprobs on first token (is the model confident?) ==="
curl -s --max-time 90 http://127.0.0.1:$PORT/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4","prompt":"The capital of France is","max_tokens":8,"temperature":0,"logprobs":5,"echo":true}' \
  | python3 -c "
import sys,json
d=json.load(sys.stdin)
lp=d.get('choices',[{}])[0].get('logprobs',{})
if lp:
    toks=lp.get('tokens',[])[:12]
    lps=lp.get('token_logprobs',[])[:12]
    print('tokens:', toks)
    print('logprobs:', [round(x,2) if isinstance(x,float) else x for x in lps])
else:
    print('no logprobs returned')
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