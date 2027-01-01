#!/bin/bash
# Compare rustllama vs Strata on IDENTICAL prompts — establish ground truth.
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

PROMPTS=("The capital of France is" "Hello world" "def quicksort(arr):")

echo "=== GROUND TRUTH: same prompts, rustllama vs Strata ==="
echo ""

# --- Strata (currently running on 11434) ---
echo "--- STRATA (port 11434) ---"
for p in "${PROMPTS[@]}"; do
  echo "Prompt: '$p'"
  curl -s --max-time 60 http://192.168.2.26:11434/v1/completions -H "Content-Type: application/json" \
    -d "{\"model\":\"qwen4\",\"prompt\":\"$p\",\"max_tokens\":16,\"temperature\":0}" 2>/dev/null \
    | python3 -c "import sys,json; d=json.load(sys.stdin); print('  out:', repr(d.get('choices',[{}])[0].get('text','')[:80]))" 2>&1 || echo "  (strata completions failed — may need chat endpoint)"
done

echo ""
echo "--- STRATA via chat endpoint ---"
for p in "${PROMPTS[@]}"; do
  echo "Prompt: '$p'"
  curl -s --max-time 60 http://192.168.2.26:11434/v1/chat/completions -H "Content-Type: application/json" \
    -d "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}],\"max_tokens\":16,\"temperature\":0}" 2>/dev/null \
    | python3 -c "import sys,json; d=json.load(sys.stdin); print('  out:', repr(d.get('choices',[{}])[0].get('message',{}).get('content','')[:80]))" 2>&1 || echo "  (failed)"
done

echo ""
echo "=== Now rustllama on the same prompts (stop strata first) ==="
~/.local/bin/strata launch --stop >/dev/null 2>&1
for i in $(seq 1 120); do
  pf=1; ss -ltn | grep -q ':11434 ' && pf=0
  pg=1; pgrep -f "strata_control.runtime" >/dev/null && pg=0
  [ $pf -eq 1 ] && [ $pg -eq 1 ] && break
  sleep 1
done
echo "Strata stopped after ${i}s"

cd ~/rustllama-src/target/release
GGUF=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
PORT=11435

cp config.toml config.toml.bak
sed -i 's/^speculative_mtp = .*/speculative_mtp = false/' config.toml
sed -i 's/^speculative_ngram = .*/speculative_ngram = false/' config.toml
sed -i '/^nextn_head_path/d' config.toml
trap '{ [ -f config.toml.bak ] && mv config.toml.bak config.toml; }' EXIT

RUSTLLAMA_QWEN4_EXPERT_CACHE=0 ./rustllama serve --model "$GGUF" --port $PORT > /tmp/gt.log 2>&1 &
PID=$!
for i in $(seq 1 80); do
  sleep 3
  ss -ltn | grep -q ":$PORT " && { echo "rustllama port up after $((i*3))s"; break; }
  kill -0 $PID 2>/dev/null || { echo "DIED"; tail -15 /tmp/gt.log; exit 1; }
done
sleep 3

echo "--- RUSTLLAMA completions ---"
for p in "${PROMPTS[@]}"; do
  echo "Prompt: '$p'"
  curl -s --max-time 60 http://127.0.0.1:$PORT/v1/completions -H "Content-Type: application/json" \
    -d "{\"model\":\"qwen4\",\"prompt\":\"$p\",\"max_tokens\":16,\"temperature\":0}" 2>/dev/null \
    | python3 -c "import sys,json; d=json.load(sys.stdin); print('  out:', repr(d.get('choices',[{}])[0].get('text','')[:80]))" 2>&1 || echo "  (failed)"
done

echo ""
echo "--- RUSTLLAMA chat ---"
for p in "${PROMPTS[@]}"; do
  echo "Prompt: '$p'"
  curl -s --max-time 60 http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
    -d "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}],\"max_tokens\":16,\"temperature\":0}" 2>/dev/null \
    | python3 -c "import sys,json; d=json.load(sys.stdin); print('  out:', repr(d.get('choices',[{}])[0].get('message',{}).get('content','')[:80]))" 2>&1 || echo "  (failed)"
done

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