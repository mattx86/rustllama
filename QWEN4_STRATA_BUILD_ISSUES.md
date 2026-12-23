# Qwen4 .strata Investigation - Build Status Summary

## Date: 2026-12-22 23:45 UTC

### Current Situation 🔴

**Build is failing** with multiple issues:
1. Initial build attempt failed due to missing Intel oneAPI environment
2. After sourcing oneAPI, build fails with `could not find native static library 'cudart_static'`
3. CUDA toolkit appears to be partially installed (`/usr/lib/x86_64-linux-gnu/libcudart_static.a` exists) but cargo can't find it
4. Subsequent build attempts exit immediately after dependency checks without compiling

### What We Were Trying To Do 🎯

Debug why S2_E8P decoding produces corrupted gate/up values (~250K range) despite:
- ✅ Correct fp16 D scale conversion (verified: 0x3C00 → 1.0)
- ✅ Correct uint16 payload reading
- ✅ Simplified decoder matching Strata reference byte-by-byte
- ✅ Correct E8P_TABLE contents (verified entries match reference)
- ✅ Correct dimensions and offsets (d=2048, d_ff=512, dn_offset=574464)

Added debug logging to see actual scaled output values:
```rust
let scaled = val * eff[t / 64];
eprintln!("strata_reader: S2_E8P output - t={}, val={}, eff[{}]={}, scaled={}", ...);
out[sb_idx * 256 + t] = scaled;
```

### Root Cause Analysis 🔍

The build issues suggest:
1. **Previous builds may have been done in Docker** (CLAUDE.md mentions "scripts/Dockerfile.linux-gpu")
2. **CUDA environment not properly set up** on this bare-metal box
3. **Cargo caching issues** - thinks everything is "Fresh" even after file changes
4. **Multiple CUDA architectures being compiled** (sm_80, sm_86, sm_89, sm_90) which takes a long time

### Alternative Approaches 💡

1. **Use Docker build** as documented in CLAUDE.md:
   - `scripts/build-linux-gpu-docker.bat` from Windows
   - Or run inside the GPU Docker image directly

2. **Skip CUDA kernels temporarily** to test just the strata decoding logic
   - Would need to modify Cargo.toml or use feature flags

3. **Use pre-compiled binary** from previous successful build (if available)
   - Current binary is from 22:27 but may not have our debug logging

4. **Test on laptop instead** where builds are known to work
   - Though laptop doesn't have NVIDIA GPU for full testing

### Next Steps ⏭️

Given the build complexity and time spent, I recommend:

1. **Check if there's a Docker-based build workflow** that was used previously
2. **Look for pre-compiled binaries** or ask about the standard build process for this box
3. **Consider testing on laptop** with CPU-only mode to at least verify the decoding logic
4. **Document the exact build commands** that worked before so we can replicate them

---

*Latest commit: 7f35ebd (debug(strata): log final S2_E8P output values after scaling)*  
*Build status: Failing - CUDA library linking issues*  
*Recommendation: Need clarification on standard build process for this box*