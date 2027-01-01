#!/bin/bash
# A/B test: GGUF expert cache ON vs OFF — is the cache corrupting output?
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

GGUF=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
PORT=11435
PROMPT="The capital of France is"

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

run_one() {
  local label="$1"; local cacheval="$2"
  echo ""
  echo "=== $label (RUSTLLAMA_QWEN4_EXPERT_CACHE=$cacheval) ==="
  RUSTLLAMA_QWEN4_EXPERT_CACHE=$cacheval ./rustllama serve --model "$GGUF" --port $PORT > /tmp/ab-$label.log 2>&1 &
  local pid=$!
  for i in $(seq 1 80); do
    sleep 3
    ss -ltn | grep -q ":$PORT " && { echo "  port up after $((i*3))s"; break; }
    kill -0 $pid 2>/dev/null || { echo "  SERVER DIED"; tail -15 /tmp/ab-$label.log; return 1; }
  done
  sleep 3
  # confirm cache state from log
  grep -E "initialized GGUF expert cache|expert cache" /tmp/ab-$label.log | head -1
  local resp=$(curl -s --max-time 120 http://127.0.0.1:$PORT/v1/completions \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"qwen4\",\"prompt\":\"$PROMPT\",\"max_tokens\":16,\"temperature\":0}")
  echo "$resp" | python3 -c "
import sys,json
d=json.load(sys.stdin)
t=d.get('choices',[{}])[0].get('text','')
u=d.get('usage',{})
print(f'  tokens={u.get(\"completion_tokens\",0)} prefill_ms={u.get(\"prefill_ms\",0):.0f} decode_ms={u.get(\"decode_ms\",0):.0f}')
print(f'  text: {repr(t[:80])}')
" 2>&1
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 5
}

run_one "cacheON" "1"
run_one "cacheOFF" "0"

echo ""
echo "=== Restarting Strata ==="
setsid nohup bash ~/serve/strata.sh > ~/serve/strata.log 2>&1 < /dev/null &
for i in $(seq 1 96); do
  sleep 5
  st=$(~/.local/bin/strata launch --status 2>/dev/null)
  case "$st" in *ready*) echo "Strata ready after $((i*5))s"; break;; esac
done
echo "=== Done ==="