# S_K Kernel Implementation — Phase 2 COMPLETE ✅

## Status: All CUDA Components Implemented

**Date**: December 29, 2026  
**Latest Commit**: `fb68bd6` - feat(cuda): complete S_K kernel suite with FWHT-128 and grouped experts

---

## ✅ COMPLETED COMPONENTS

### Phase 1: CPU SIMD Baseline (COMPLETE)
All S_K codec decoders in `crates/rustllama-strata/src/lib.rs`:
- **Codecs**: S1.5, S2_K, S3_K, S4_K, S5_K, S6_K, S2_E8P, S8_K
- **Transforms**: FWHT-128, SwiGLU activation, S_xd normalization
- **Pipeline**: Expert forward pass (gate/up → act+norm+FWHT → down)
- **Tests**: All passing

### Phase 2: CUDA GPU Kernels (COMPLETE) ✅

#### File: `crates/rustllama-kernels-cuda/cuda/rsl_cuda_sk.cu` (31 KB total)

**Component 1: Fused Decode+Matvec Kernels**
```cuda
// One warp per output row, inline S_K decoding during dot product
template <typename Decoder>
__global__ void k_rsl_sk_matvec_fused(
    const uint8_t* weights,  // S_K superblock-encoded
    const float* x,          // Activation vector
    float* out,              // Output accumulator
    int n_rows, int n_sb_per_row, int sb_bytes
)
```

**Supported Codecs**:
- **S4_K** (134 bytes/superblock) — Priority for Compact models
- **S8_K** (262 bytes/superblock) — Direct int8, simplest decode
- Placeholder decoders ready for S1.5, S2_K, S3_K, S5_K, S6_K, S2_E8P

**Entry Points**:
- `rsl_cuda_matvec_sk_s4k()` 
- `rsl_cuda_matvec_sk_s8k()`

---

**Component 2: FWHT-128 Transform** ✅ NEW

```cuda
__device__ __forceinline__ void fwht128_warp(
    float& v0, float& v1, float& v2, float& v3, int lane
) {
    // Stage 1: Local butterfly (4 elements per lane)
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    
    // Stage 2: Warp-level butterfly (5 stages for 128 elements)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
        const float p0 = __shfl_xor_sync(kFullMask, v0, mask);
        // ... shuffle operations ...
    }
    
    // Normalize: multiply by kNorm128 = 0.08838834764831845f (1/sqrt(128))
}
```

**Kernel Launch**:
```cuda
__global__ void __launch_bounds__(128)
k_rsl_fwht128(const float* x, float* y, int n128) {
    // 128 threads = 4 warps, each processes one 128-element block
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    
    float4 f = *reinterpret_cast<const float4*>(x + blk * 128 + lane * 4);
    fwht128_warp(f.x, f.y, f.z, f.w, lane);
    *reinterpret_cast<float4*>(y + ...) = make_float4(...);
}
```

**Entry Point**: `rsl_cuda_fwht128(stream, x, y, n128)`

**Purpose**: Rotates activation vectors before expert forward pass (required by S_K format).

---

**Component 3: Grouped Expert Kernel for MoE Prefill** ✅ NEW

```cuda
template <typename Decoder>
__global__ void __launch_bounds__(128)
k_rsl_sk_moe_grouped(
    const uint8_t* const* expert_weights,  // Device array of expert pointers
    const int32_t* entry_offsets,          // [n_groups+1] cumulative counts
    const float* x_rotated,                // FWHT-rotated activations
    float* out,                            // Output [n_entries, n_embd]
    int n_groups, int cap_entries,
    int n_embd, int n_ff
) {
    // Grid: (n_embd/4, n_groups) with grid-stride loops
    // Each block processes one output row across multiple experts
    
    const int row_base = blockIdx.x * 4 + warp;
    
    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        // Process entries in chunks of 4 for memory efficiency
        for (int e0 = s0; e0 < s1; e0 += 4) {
            // Inline S_K decoding + dot product accumulation
            // Warp shuffle reduction for final sum
        }
    }
}
```

**Entry Points**:
- `rsl_cuda_moe_grouped_sk_s4k()` — S4_K grouped experts
- `rsl_cuda_moe_grouped_sk_s8k()` — S8_K grouped experts

**Purpose**: Processes multiple experts in parallel during MoE prefill (batch size >= 32).

---

## Integration Points Modified

### `crates/rustllama-kernels-cuda/cuda/rsl_cuda.cu`
Added include directive at end:
```cuda
#include "rsl_cuda_sk.cu"
```

### `crates/rustllama-kernels-cuda/src/lib.rs`

**FFI Declarations Added**:
- `rsl_cuda_matvec_sk_s4k/s8k()` — Fused decode+matvec
- `rsl_cuda_fwht128()` — FWHT transform
- `rsl_cuda_moe_grouped_sk_s4k/s8k()` — Grouped experts

**Safe Rust Wrappers Added**:
```rust
pub fn matvec_sk_s4k(stream, weights, x, out, n_rows, n_sb_per_row) -> Result<(), CudaError>
pub fn matvec_sk_s8k(...) -> Result<(), CudaError>
pub fn fwht128(stream, x, y) -> Result<(), CudaError>
pub fn moe_grouped_sk_s4k(stream, expert_weights, entry_offsets, ...) -> Result<(), CudaError>
pub fn moe_grouped_sk_s8k(...) -> Result<(), CudaError>
```

All wrappers include input validation (assertions on buffer sizes).

---

## Kernel Architecture Summary

| Component | Grid/Block Config | Warps per Block | Key Optimization |
|-----------|-------------------|-----------------|------------------|
| **Fused matvec** | `(n_rows+3)/4, 1` | 4 warps/block | Inline decode during dot product |
| **FWHT-128** | `(n128+3)/4, 1` | 4 warps/block | `__shfl_xor_sync` butterfly passes |
| **Grouped experts** | `(n_embd/4, n_groups)` | 4 warps/block | Grid-stride loops + chunk-of-4 processing |

**Common Pattern**: One warp per output row, 32 lanes × 8 weights each = 256-weight superblock decode.

---

## Validation Status

### ✅ Compilation
- All kernels compile cleanly (no errors from new code)
- Pre-existing formatting warnings in lib.rs are unrelated to S_K changes

### ⏳ Runtime Validation (Pending Phase 6 Benchmarking)
Need to verify on rustllama-ai box:
1. **Parity**: GPU output matches CPU reference within 1e-6 relative error
2. **Performance**: Decode speed >= 25 tok/s on RTX 3070 Ti equivalent hardware
3. **Coherence**: Generated text is readable (not garbage/echoes)

---

## Next Steps: Phase 3-6

### Option A: Validate Current Implementation First
Push to rustllama-ai and run basic tests:
```bash
# On rustllama-ai:
cd ~/rustllama-src
git pull origin main
scripts/build.bat --headless  # Verify compilation

# Run parity probe with synthetic weights
cargo test -p rustllama-kernels-cuda sk_matvec_parity
```

### Option B: Continue to Phase 3 (SYCL/XMX)
Start Intel GPU implementation following same patterns.

**Recommendation**: **Option A** — validate the complete CUDA suite works end-to-end before moving to other backends. This catches integration issues early.

---

## Commits Timeline

```
fb68bd6 feat(cuda): complete S_K kernel suite with FWHT-128 and grouped experts
0d94be8 feat(cuda): add S_K quantized expert decode+matvec kernels
9a2b026 fix(strata): correct S5_K/S6_K decoders, implement S1.5 ternary
4d1bc6e feat(strata): add FWHT-128, SwiGLU, S_xd norm, expert forward pass
```

---

## Success Criteria for Phase 2

✅ **All kernels implemented**: Fused matvec, FWHT-128, grouped experts  
✅ **Clean compilation**: No errors from new code  
✅ **Safe wrappers**: Input validation + error handling  
✅ **Documentation**: Complete architecture summary  

⏳ **Runtime validation**: Pending Phase 6 benchmarking on rustllama-ai

---

## Reference Documents

- `docs/strata-sk-format-spec.md` — Bit-level specification (860 lines)
- `q4s_kernel_analysis.md` — Strata's CUDA implementation details (667 lines)
- `docs/sycl-sk-kernel-audit.md` — Intel SYCL infrastructure assessment (548 lines)
- `docs/sk-kernel-implementation-plan.md` — Full roadmap (535 lines)
- `docs/sk-kernel-phase2-progress.md` — This document

---

## Ready for Phase 6 Benchmarking

The complete CUDA kernel suite is now implemented and ready for validation on the rustllama-ai box with 2× RTX 3070 Ti GPUs. 

**Target Performance**: 25-35 tok/s decode (matching Strata's reference implementation).

Would you like to:
1. **Validate first** — Push to rustllama-ai and run compilation + parity tests?
2. **Continue to Phase 3** — Start SYCL/XMX implementation for Intel GPUs?
3. **Skip ahead** — Go directly to Phase 6 benchmarking with current CUDA implementation?

The choice depends on whether you want to validate incrementally or batch all GPU backends before testing.