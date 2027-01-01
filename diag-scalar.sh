#!/bin/bash
# Isolate: tiled attention vs scalar fallback — which produces coherent output?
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

run_one() {
  local label="$1"; local scalarval="$2"
  echo ""
  echo "=== $label (RUSTLLAMA_QWEN4_FORCE_SCALAR=$scalarval) ==="
  RUSTLLAMA_QWEN4_FORCE_SCALAR=$scalarval RUSTLLAMA_QWEN4_EXPERT_CACHE=0 ./rustllama serve --model "$GGUF" --port $PORT > /tmp/scalar-$label.log 2>&1 &
  local pid=$!
  for i in $(seq 1 80); do
    sleep 3
    ss -ltn | grep -q ":$PORT " && { echo "  port up after $((i*3))s"; break; }
    kill -0 $pid 2>/dev/null || { echo "  SERVER DIED"; tail -15 /tmp/scalar-$label.log; return 1; }
  done
  sleep 3
  # two prompts: factual + code (the echo-symptom case)
  for p in "The capital of France is" "def quicksort(arr):"; do
    echo "  prompt: '$p'"
    curl -s --max-time 90 http://127.0.0.1:$PORT/v1/completions -H "Content-Type: application/json" \
      -d "{\"model\":\"qwen4\",\"prompt\":\"$p\",\"max_tokens\":16,\"temperature\":0}" 2>/dev/null \
      | python3 -c "import sys,json; d=json.load(sys.stdin); print('    out:', repr(d.get('choices',[{}])[0].get('text','')[:70]))" 2>&1 || echo "    (failed)"
  done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 5
}

run_one "tiled" "0"
run_one "scalar" "1"

echo ""
echo "=== Restarting Strata ==="
setsid nohup bash ~/serve/strata.sh > ~/serve/strata.log 2>&1 < /dev/null &
for i in $(seq 1 96); do
  sleep 5
  st=$(~/.local/bin/strata launch --status 2>/dev/null)
  case "$st" in *ready*) echo "Strata ready after $((i*5))s"; break;; esac
done
echo "=== Done ==="