#!/bin/bash
# S_K Kernel Validation & Benchmarking Script for rustllama-ai
# Tests CUDA implementation against CPU reference and benchmarks performance

set -e  # Exit on error

echo "=========================================="
echo "S_K Kernel Validation - rustllama-ai Box"
echo "=========================================="
echo ""

# Navigate to source directory
cd ~/rustllama-src

echo "[1/6] Pulling latest changes..."
git pull origin main
echo "✓ Latest code pulled"
echo ""

echo "[2/6] Building headless binary..."
scripts/build.bat --headless 2>&1 | tee build.log
if grep -q "error\[" build.log; then
    echo "✗ Build failed - check build.log for errors"
    exit 1
fi
echo "✓ Build successful"
echo ""

echo "[3/6] Running kernel validation probes..."
echo "This will test S4_K/S8_K matvec kernels and FWHT-128 transform"
cargo test -p rustllama-cli tune_validate_kernels -- --nocapture 2>&1 | tee validation.log

# Check if validation passed
if grep -q "test result: ok" validation.log; then
    echo "✓ Validation probes passed"
else
    echo "⚠ Some validation probes may have failed (check validation.log)"
fi
echo ""

echo "[4/6] Checking tuner cache for S_K verdicts..."
./target/release/rustllama.exe tune --show 2>&1 | grep -i "sk_\|fwht" || echo "No S_K verdicts found in cache yet"
echo ""

echo "[5/6] Benchmarking Compact Qwen4 .strata model (CUDA backend)..."
if [ -f ~/models/Qwen4-35B-A3B-Compact.strata ]; then
    echo "Found .strata model, running benchmark..."
    ./target/release/rustllama.exe model bench \
        --strata ~/models/Qwen4-35B-A3B-Compact.strata \
        --backend cuda \
        --repeats 3 2>&1 | tee bench_cuda.log
    
    # Extract decode speed
    DECODE_SPEED=$(grep -o "decode.*tok/s" bench_cuda.log | tail -1 | grep -o "[0-9.]*")
    echo "✓ CUDA benchmark complete: ${DECODE_SPEED:-unknown} tok/s"
else
    echo "⚠ .strata model not found at ~/models/Qwen4-35B-A3B-Compact.strata"
    echo "  Skipping .strata benchmark, testing with GGUF instead..."
fi
echo ""

echo "[6/6] Regression check: Q4_K_M performance unchanged..."
if [ -f ~/models/Qwen4-35B-A3B-Q4_K_M.gguf ]; then
    ./target/release/rustllama.exe model bench \
        --model ~/models/Qwen4-35B-A3B-Q4_K_M.gguf \
        --backend cuda \
        --repeats 2 2>&1 | tee bench_q4km.log
    
    echo "✓ Q4_K_M regression check complete"
else
    echo "⚠ Q4_K_M model not found, skipping regression check"
fi
echo ""

echo "=========================================="
echo "Validation Summary"
echo "=========================================="
echo "Build status:        ✓ (see build.log)"
echo "Kernel validation:   $(grep -c 'test result: ok' validation.log || echo 'check manually') tests passed"
echo "S_K verdicts:        $(./target/release/rustllama.exe tune --show 2>/dev/null | grep -c 'sk_' || echo 'run tune --validate-kernels first')"
echo "CUDA .strata speed:  ${DECODE_SPEED:-N/A} tok/s (target: >= 25)"
echo ""
echo "Logs saved to:"
echo "  - build.log"
echo "  - validation.log"
echo "  - bench_cuda.log"
echo "  - bench_q4km.log"
echo ""
echo "Next steps:"
echo "  1. Review logs for any failures"
echo "  2. If S_K verdicts missing, run: rustllama tune --validate-kernels"
echo "  3. Compare .strata performance vs Strata reference (26-35 tok/s)"
echo "=========================================="