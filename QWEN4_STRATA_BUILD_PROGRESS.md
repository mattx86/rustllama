# Qwen4 .strata Investigation - Build Progress Update

## Date: 2026-12-22 23:15 UTC

### Current Status 🔄

**Build in progress** (started at 22:46 UTC, now ~29 minutes in)
- Currently compiling CUDA kernels with `ptxas` for sm_89 architecture
- `ptxas` started 57 seconds ago and is running at 99.9% CPU
- This is the expensive part of the build (CUDA kernel compilation)

### What's Happening 🔧

The build process:
1. ✅ Compiled Rust crates (rustllama-strata, rustllama-models, etc.)
2. ✅ Started GUI dependencies (winit, egui, eframe)
3. 🔄 **NOW**: Compiling CUDA kernels (`nvcc` → `ptxas`)
4. ⏳ Will link everything together after CUDA compilation

### Expected Timeline ⏱️

Based on CLAUDE.md:
- Box builds sm_86 only: 4-13 min incremental
- But this is building sm_89 (different architecture)
- Current build has been running ~29 minutes total
- `ptxas` just started, so CUDA compilation will take several more minutes

### Next Steps ✅

Once the build completes:
1. Run the test script to generate logs
2. Check the S2_E8P output debug logging to see actual scaled values
3. Determine why we're getting huge outputs despite reasonable inputs

---

*Build PID: 1011768 (cargo)*  
*Current subprocess: ptxas compiling sm_89 CUDA kernels*  
*Status: Normal progress, just taking time for CUDA compilation*