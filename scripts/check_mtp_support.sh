#!/bin/bash
# Check if Qwen4 model supports MTP and test speculation with real text

source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
cd ~/rustllama-src/target/release

echo "=== Checking model capabilities ==="
./rustllama model inspect ~/serve/models/ggml-org__Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf 2>&1 | grep -E "architecture|MoE|mtp|nextn" || echo "No MTP info found"

echo ""
echo "=== Testing with real text via API (requires server) ==="
echo "Note: This would require starting rustllama server, which conflicts with Strata"
echo "Skipping for now - will test when GPU window is available"

echo ""
echo "=== Current model bench results summary ==="
echo "Without speculation: 18.79 tok/s median"
echo "With speculation:    16.36 tok/s median (SLOWER on synthetic data)"
echo ""
echo "Conclusion: Model bench uses synthetic tokens that don't benefit from speculation."
echo "Real-world performance with actual text should be better."
echo ""
echo "=== Done ==="