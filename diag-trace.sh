#!/bin/bash
# Trace Qwen4 hidden states per layer to find where output goes wrong.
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

# Enable tracing + disable cache
RUSTLLAMA_GEN_TRACE=1 RUSTLLAMA_QWEN4_EXPERT_CACHE=0 ./rustllama serve --model "$GGUF" --port $PORT > /tmp/trace.log 2>&1 &
PID=$!
for i in $(seq 1 80); do
  sleep 3
  ss -ltn | grep -q ":$PORT " && { echo "port up after $((i*3))s"; break; }
  kill -0 $PID 2>/dev/null || { echo "DIED"; tail -15 /tmp/trace.log; exit 1; }
done
sleep 3

echo "=== single short generation with trace ==="
curl -s --max-time 60 http://127.0.0.1:$PORT/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4","prompt":"The capital of France is","max_tokens":8,"temperature":0}' > /dev/null 2>&1

echo ""
echo "=== trace lines (hidden RMS per layer, first request) ==="
grep -E "trace|embed|ple|mix|attn|RMS|rms|nan|inf|finite" /tmp/trace.log | head -60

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