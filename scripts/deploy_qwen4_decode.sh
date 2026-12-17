#!/bin/bash
# Deploy Qwen4 device decode scaffold to the Linux box and test.

set -e

echo "=== Deploying Qwen4 device decode scaffold ==="

# Create a tarball of the current changes
cd /c/Users/mcs/rustllama
tar czf /tmp/qwen4_dev_decode.tar.gz \
    crates/rustllama-models/src/qwen4_arch.rs \
    crates/rustllama-models/src/qwen4_arch/dev_decode.rs \
    scripts/profile_qwen4_decode.sh

echo "Created tarball: /tmp/qwen4_dev_decode.tar.gz"

# Deploy to the box
scp -F .ssh/config /tmp/qwen4_dev_decode.tar.gz rustllama-ai:~/rustllama-src/

ssh -F .ssh/config rustllama-ai << 'ENDSSH'
cd ~/rustllama-src
tar xzf qwen4_dev_decode.tar.gz
echo "Deployed files to ~/rustllama-src"
ENDSSH

echo ""
echo "=== Next steps on the box ==="
echo "1. Build: cd ~/rustllama-src && scripts/build-env.bat build --release"
echo "2. Test device prefill at n=1:"
echo "   RUSTLLAMA_QWEN4_DEV_MIN_ROWS=1 ./rustllama generate --model ... --max-tokens 10"
echo "3. Compare with baseline (host forward)"
echo ""
echo "If device prefill at n=1 works and is faster, we're done!"
echo "If it's slower or broken, we need to implement a proper device decode path."