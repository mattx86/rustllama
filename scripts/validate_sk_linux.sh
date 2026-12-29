#!/bin/bash
# S_K Kernel Validation for rustllama-ai (Linux)
# Step-by-step manual validation

set -e

echo "=== S_K CUDA Validation on rustllama-ai ==="
echo ""

cd ~/rustllama-src

echo "[1] Building headless binary..."
# Use the Linux build script or direct cargo
if [ -f scripts/build-linux-gpu-docker.sh ]; then
    echo "Using Docker build script..."
    bash scripts/build-linux-gpu-docker.sh --headless 2>&1 | tee /tmp/build.log
else
    echo "Building with cargo directly..."
    source /opt/intel/oneapi/setvars.sh --force 2>/dev/null || true
    export CUDA_PATH=/usr/local/cuda
    cargo build --release -p rustllama-cli 2>&1 | tee /tmp/build.log
    
    if grep -q "error\[" /tmp/build.log; then
        echo "✗ Build failed"
        tail -50 /tmp/build.log
        exit 1
    fi
fi

echo "✓ Build complete"
echo ""

echo "[2] Checking binary exists..."
if [ -f target/release/rustllama ]; then
    echo "✓ Binary found: target/release/rustllama"
else
    echo "✗ Binary not found"
    exit 1
fi
echo ""

echo "[3] Running kernel validation..."
./target/release/rustllama tune --validate-kernels 2>&1 | tee /tmp/validation.log

# Check for S_K verdicts
echo ""
echo "[4] Checking tuner cache..."
./target/release/rustllama tune --show 2>&1 | grep -i "sk_\|fwht" || echo "No S_K verdicts in cache"
echo ""

echo "[5] Looking for test models..."
ls -lh ~/models/*.strata 2>/dev/null || echo "No .strata models found in ~/models/"
ls -lh ~/models/*.gguf 2>/dev/null | head -3 || echo "No GGUF models found"
echo ""

echo "[6] Validation summary..."
echo "Build log:     /tmp/build.log"
echo "Validation log: /tmp/validation.log"
echo ""
echo "Next steps:"
echo "  - Review logs for errors"
echo "  - If models exist, run benchmarks"
echo "  - Check tuner cache shows S_K verdicts after validation"
echo ""
echo "=== Done ==="