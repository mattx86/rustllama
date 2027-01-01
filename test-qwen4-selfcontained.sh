#!/bin/bash
# Self-contained Qwen4 perf test: manages Strata stop/restart INSIDE the script
# so the gpu-window EXIT trap never races an in-flight inference.
# Measures raw decode tok/s for GGUF (3-shard) and Strata Compact, MTP off.

# NOTE: no `set -u` — oneAPI's setvars.sh references unset vars and aborts under it.

# Always restore config.toml on exit (even if killed), so a mid-run kill
# doesn't leave the server config mutated.
restore_config() {
  [ -f config.toml.bak ] && mv config.toml.bak config.toml 2>/dev/null
}
trap restore_config EXIT

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

cd ~/rustllama-src/target/release

GGUF=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
COMPACT_GGUF=/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf
STRATA_FILE=/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata
PORT=11435

stop_strata() {
  ~/.local/bin/strata launch --stop >/dev/null 2>&1
  # wait for full deregistration: port free AND no control-runtime proc
  for i in $(seq 1 120); do
    pf=1; ss -ltn | grep -q ':11434 ' && pf=0
    pg=1; pgrep -f "strata_control.runtime" >/dev/null && pg=0
    [ $pf -eq 1 ] && [ $pg -eq 1 ] && break
    sleep 1
  done
  echo "[test] Strata stopped (port free, proc gone) after ${i}s"
}

restart_strata() {
  setsid nohup bash ~/serve/strata.sh > ~/serve/strata.log 2>&1 < /dev/null &
  for i in $(seq 1 96); do
    sleep 5
    st=$(~/.local/bin/strata launch --status 2>/dev/null)
    case "$st" in *ready*) echo "[test] Strata ready after $((i*5))s"; return 0;; esac
    ss -ltn | grep -q ':11434 ' && { echo "[test] Strata port up after $((i*5))s"; return 0; }
  done
  echo "[test] WARNING: Strata not ready after 480s"
}

run_test() {
  local label="$1"; shift
  local log="/tmp/qwen4-${label}.log"
  ./rustllama "$@" --model "$MODEL" --port $PORT > "$log" 2>&1 &
  local pid=$!

  # wait for the port to actually listen (model load can take minutes)
  local up=0
  for i in $(seq 1 120); do
    sleep 3
    ss -ltn | grep -q ":$PORT " && { up=1; break; }
    kill -0 $pid 2>/dev/null || { echo "[test] $label: server died"; tail -20 "$log"; return 1; }
  done
  [ $up -eq 1 ] || { echo "[test] $label: TIMEOUT waiting for port"; tail -20 "$log"; kill $pid 2>/dev/null; return 1; }

  sleep 3  # let it settle

  local start=$(date +%s%N)
  local resp=$(curl -s --max-time 300 http://127.0.0.1:$PORT/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain expert caching in MoE models."}],"max_tokens":64,"temperature":0}')
  local end=$(date +%s%N)
  local ms=$(( (end-start)/1000000 ))

  echo "$resp" | python3 -c "
import sys, json
d = json.load(sys.stdin)
t = d.get('usage', {}).get('completion_tokens', 0)
txt = d.get('choices',[{}])[0].get('message',{}).get('content','')
print(f'  tokens={t}  wall=${ms}ms')
print(f'  speed={t/($ms/1000):.1f} tok/s' if t else '  (no tokens)')
print(f'  preview: {txt[:70]}')
" 2>/dev/null || echo "  (curl/parse failed; raw resp below)" && echo "$resp" | head -c 300

  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 5
}

echo "=========================================="
echo "Qwen4-35B-A3B decode benchmark (MTP off)"
echo "Target: 33-35 tok/s (Strata baseline)"
echo "=========================================="

# Backup config, force a clean raw-decode measurement (no MTP/ngram speculation)
cp config.toml config.toml.bak
sed -i 's/^speculative_mtp = .*/speculative_mtp = false/' config.toml
sed -i 's/^speculative_ngram = .*/speculative_ngram = false/' config.toml
sed -i '/^nextn_head_path/d' config.toml
sed -i 's/^ctx_size = .*/ctx_size = 8192/' config.toml

echo ""
echo ">>> Stopping Strata to free VRAM..."
stop_strata

echo ""
echo "=== Test 1: GGUF (3-shard, 31GB) ==="
MODEL=$GGUF
run_test gguf serve

echo ""
echo "=== Test 2: Strata Compact (GGUF + .strata) ==="
MODEL=$COMPACT_GGUF
run_test compact serve --strata "$STRATA_FILE"

echo ""
echo ">>> Restarting Strata..."
restart_strata

# Restore config
mv config.toml.bak config.toml

echo ""
echo "=========================================="
echo "Done"
echo "=========================================="