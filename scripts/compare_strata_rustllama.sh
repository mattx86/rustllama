#!/bin/bash
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

echo "=== Strata vs rustllama Performance Comparison ==="
echo ""

# --- Strata baseline (via HTTP, port 11434) ---
echo "--- STRATA (Compact Qwen4 + MTP, int8 KV) ---"
STRATA_URL="http://192.168.2.26:11434/v1/chat/completions"
MODEL="qwen4-35b-a3b-compact"

# Wait for ready
for i in $(seq 1 30); do
    sleep 5
    if curl -s "http://192.168.2.26:11434/v1/models" 2>/dev/null | grep -q loaded; then
        echo "  Ready after $((i*5))s"; break
    fi
done

# Warm-up
curl -s "$STRATA_URL" -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b-compact","messages":[{"role":"user","content":"Hi"}],"max_tokens":5,"temperature":0}' >/dev/null 2>&1

# Timed test: 100 tokens greedy
START=$(date +%s%N)
RESP=$(curl -s "$STRATA_URL" -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b-compact","messages":[{"role":"user","content":"Write exactly three sentences about AI."}],"max_tokens":100,"temperature":0}')
END=$(date +%s%N)
MS=$(( (END-START)/1000000 ))

TOKS=$(echo "$RESP" | python3 -c "import sys,json;d=json.load(sys.stdin);print(d.get('usage',{}).get('completion_tokens','?'))" 2>/dev/null||echo "?")
CHARS=$(echo "$RESP" | python3 -c "import sys,json;d=json.load(sys.stdin);print(len(d.get('choices',[{}])[0].get('message',{}).get('content','')))" 2>/dev/null||echo "?")

echo "  Time: ${MS}ms | Tokens: $TOKS | Chars: $CHARS"
if [ "$TOKS" != "?" ] && [ "$TOKS" != "0" ]; then
    SPEED=$(python3 -c "print(f'{$TOKS/($MS/1000):.1f}')" 2>/dev/null||echo "?")
    echo "  Speed: $SPEED tok/s"
fi

echo ""

# --- rustllama model bench (full Qwen4 + HC NextN) ---
echo "--- RUSTLLAMA (Qwen4 Q4_K_M + DevParker HC MTP head) ---"
cd ~/rustllama-src/target/release
M=/home/mcs/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf

cp config.toml config.toml.bak
sed -i "/nextn_head_path/d; /speculative_mtp/d" config.toml
sed -i "s/ctx_size = 131072/ctx_size = 8192/" config.toml

echo "  pp512 tg64 x3..."
RUSTLLAMA_TUNE_CHILD=1 ./rustllama model bench --model $M --ctx-size 8192 --prompt-tokens 512 --decode-tokens 64 --repeats 3 2>&1 | grep -E "run|prefill|decode|wall|tok/s"

echo ""
mv config.toml.bak config.toml
echo "=== Done ==="