# S_K Quantized Expert Kernel Implementation Plan

## Overview

Port Strata's S_K quantized MoE expert format into rustllama as native CPU (SIMD), CUDA, SYCL (Intel), and Metal/MLX kernel paths. Goal: match or exceed Strata's ~26-35 tok/s decode performance on Qwen4-35B-A3B Compact across all GPU backends.

## Reference Documents

- `docs/strata-sk-format-spec.md` — Complete S_K format specification (bit layouts, codecs, formulas)
- `q4s_kernel_analysis.md` — Strata's CUDA kernel implementation details
- `docs/sycl-sk-kernel-audit.md` — Intel SYCL infrastructure assessment

## Architecture: Fused Decode+Matvec

Strata's key performance insight: **fuse S_K decoding into the matvec kernel** rather than doing separate dequantization. This avoids:
- Memory round-trip (decode → store → reload)
- CPU-side decode overhead (~100ms per cache miss)
- Separate kernel launch latency

Each backend needs a fused kernel that:
1. Reads S_K superblock bytes directly from weight buffer
2. Decodes 256 weights inline using codec-specific bit manipulation
3. Accumulates dot product with activation vector in registers
4. Applies subgroup scaling on-the-fly

## Phase 1: CPU SIMD Baseline (Days 1-3)

### Goal
Implement fast scalar/SIMD S_K decode+matvec for all platforms as the correctness reference and fallback path.

### Tasks

#### 1.1 Complete S_K Codec Decoders in rustllama-strata
**File**: `crates/rustllama-strata/src/lib.rs`

Current state: Has basic decoders but missing FWHT-128, SwiGLU, S_xd normalization.

Add:
```rust
// New functions needed:
pub fn fwht128_inplace(data: &mut [f32])  // Walsh-Hadamard transform
pub fn swiglu_gate_up(gate: &[f32], up: &[f32], out: &mut [f32])
pub fn apply_sxd_norm(act: &mut [f32], sxd: &[f16])
pub fn decode_expert_forward(body: &[u8], header: &Q4sBlobHeader, 
                             x: &[f32], out: &mut [f32])  // Full expert forward pass
```

Validation: Bit-exact match against Strata's `q4_moe_cpu.cpp` reference.

#### 1.2 SIMD-Optimized Matvec Kernels
**File**: `crates/rustllama-kernels-cpu/src/sk_matvec.rs` (new)

Implement per-codec fused decode+matvec using AVX2/AVX-512/NEON:

```rust
// Template pattern (follow existing Q4_K matvec structure):
pub unsafe fn matvec_sk_s4_k_f32(
    w: *const u8,      // S_K encoded weights
    x: *const f32,     // activation vector  
    y: *mut f32,       // output accumulator
    n: usize,          // number of superblocks
) {
    // Per-superblock: decode 256 weights inline, accumulate dot product
    // Use SIMD for parallel weight extraction and FMA accumulation
}
```

Codecs to implement (priority order):
1. **S4_K** (code 4) — most common in Compact models, good speed/accuracy tradeoff
2. **S8_K** (code 8) — signed int8, simplest decode
3. **S2_K/S3_K** (codes 2-3) — lower precision variants
4. **S5_K/S6_K** (codes 5-6) — higher precision
5. **S2_E8P** (code 7) — Gosset lattice, needs codebook lookup
6. **S1.5** (code 1) — ternary, legacy support

SIMD strategy:
- AVX2: Process 8 weights per iteration (4 bytes → 8 decoded values via LUT)
- AVX-512: Process 16 weights per iteration
- NEON: Process 4 or 8 weights depending on platform

#### 1.3 Integration with MoE Dispatch
**File**: `crates/rustllama-models/src/qwen4_arch.rs`

Replace current CPU-only on-demand decode with native matvec dispatch:

```rust
// In moe() function, replace ExpertCache::get_expert() calls with:
if uses_sk_format {
    // Direct fused decode+matvec via kernels-cpu
    rustllama_kernels_cpu::matvec_sk_s4_k_f32(weight_ptr, x_ptr, y_ptr, n_sb);
} else {
    // Existing Q4_K path
    run_routed(...)
}
```

### Deliverables
- Complete S_K decode pipeline in rustllama-strata (CPU reference)
- SIMD-accelerated matvec kernels for x86_64 + aarch64
- Integration into Qwen4 MoE forward pass
- Validation tests: bit-exact vs Strata CPU reference

### Expected Performance
- **Laptop (Iris Xe, no dGPU)**: ~15-20 tok/s (vs current ~8-12 with GGUF Q4_K_M)
- Improvement comes from avoiding separate decode pass + better cache utilization

---

## Phase 2: CUDA GPU Kernels (Days 4-7)

### Goal
Port Strata's `q4s_expert_grouped` CUDA kernel to rustllama's kernels-cuda crate.

### Tasks

#### 2.1 Implement S_K Decode Primitives in CUDA
**File**: `crates/rustllama-kernels-cuda/cuda/rsl_cuda_sk.cu` (new)

Based on Strata's `engine/src/kernels/cuda/q4s_expert.cu`:

```cuda
// Warp-level S_K superblock decoder
__device__ void decode_sk_superblock_s4k(
    const uint8_t* sb,           // 134-byte superblock
    float* out,                  // 256 decoded weights
    int lane                     // lane ID within warp
) {
    // Each lane decodes 8 weights (256 / 32 lanes)
    // Use register-based bit extraction + subgroup scaling
}

// Fused decode+matvec kernel (one warp per output row)
__global__ void k_rsl_sk_matvec_s4k(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows, int n_sb_per_row
) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    
    // Accumulate over superblocks
    float acc = 0.0f;
    for (int sb_idx = 0; sb_idx < n_sb_per_row; sb_idx++) {
        // Decode 8 weights for this lane
        float vals[8];
        decode_sk_superblock_s4k(weights + sb_idx * 134, vals, lane);
        
        // Dot product with activation slice
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            acc += vals[i] * x[row * n_sb_per_row * 256 + sb_idx * 256 + lane * 8 + i];
        }
    }
    
    // Warp reduction
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}
```

Key optimizations from Strata's implementation:
- **Shared memory codebooks** for E8P/S1.5 codecs (avoid global memory lookups)
- **Warp shuffle reductions** instead of shared memory atomics
- **Double-buffered async copy** for prefill path (cp.async on sm_80+)

#### 2.2 Grouped Expert Kernel
**File**: Same file, add grouped variant

```cuda
// Process multiple experts in parallel (Strata's q4s_expert_grouped pattern)
__global__ void k_rsl_sk_moe_grouped(
    const uint8_t* __restrict__ expert_weights[],  // device array of pointers
    const int32_t* __restrict__ entry_offsets,     // [n_entries+1]
    const float* __restrict__ x_rotated,           // FWHT-rotated activations
    float* __restrict__ out,                       // [n_entries, n_embd]
    int n_groups, int cap_entries,
    int n_embd, int n_ff
) {
    // Grid: (rows_per_group, n_groups)
    // Each block processes one group's entries
    // Within block: warps handle different rows in parallel
}
```

Thread organization (from Strata analysis):
- **Block**: 128 threads (4 warps), processes 4 output rows simultaneously
- **Warp**: One warp per output row, 32 lanes each handle 8 weights
- **Grid.y**: Loop over expert groups with grid stride

#### 2.3 FWHT-128 Activation Transform
**File**: `crates/rustllama-kernels-cuda/cuda/rsl_cuda_fwht.cu` (new)

```cuda
// Warp-level FWHT-128 using shuffle operations (no local memory)
__device__ void fwht128_warp(float* data, int lane) {
    const float inv_sqrt128 = 0.08838834764831845f;
    
    // Butterfly passes via __shfl_xor_sync
    for (int stride = 64; stride >= 1; stride >>= 1) {
        float other = __shfl_xor_sync(0xffffffff, data[lane ^ stride], stride);
        data[lane] += other;
        data[lane ^ stride] -= other; // Note: need careful handling for in-place
    }
    
    // Normalize
    data[lane] *= inv_sqrt128;
}
```

Actually, Strata uses a more sophisticated approach with multiple butterfly stages. Refer to `q4s_kernel_analysis.md` section 3 for exact algorithm.

#### 2.4 Tensor Core Prefill Path (Optional, Days 6-7)
For sm_70+ GPUs with sufficient batch size (n_entries >= 32):

```cuda
// FP16 hi+lo split for exact integer arithmetic on Tensor Cores
// Double-buffered cp.async pipeline for weight streaming
// Activates automatically when batch size threshold met
```

This is complex and can be deferred — scalar/warp-level path works for decode (n=1).

#### 2.5 Build System Integration
**File**: `crates/rustllama-kernels-cuda/build.rs`

Add compilation of new .cu files:
```rust
// Add to nvcc invocation:
"cuda/rsl_cuda_sk.cu",
"cuda/rsl_cuda_fwht.cu",
```

Expose C entry points via FFI in `src/lib.rs`.

#### 2.6 MoE Dispatch Integration
**File**: `crates/rustllama-models/src/qwen4_arch.rs` + `accel.rs`

Add verdict-gated dispatch:
```rust
// Check if S_K format detected and CUDA kernel available
if uses_sk_format && cuda_sk_available() {
    // Use fused GPU kernel
    rsl_cuda_moe_ffn_grouped_sk(expert_ptrs, ..., stream);
} else {
    // Fall back to CPU path or existing Q4_K kernels
}
```

### Deliverables
- CUDA S_K decode+matvec kernels (S4_K, S8_K priority)
- FWHT-128 transform kernel
- Grouped expert kernel for MoE prefill
- Build system integration
- Parity validation vs CPU reference

### Expected Performance
- **RTX 3070 Ti (sm_86)**: ~25-35 tok/s decode (matching Strata)
- Prefill with TC path: additional 1.5-2× speedup for long prompts

---

## Phase 3: Intel SYCL/XMX Kernels (Days 8-10)

### Goal
Implement S_K kernels for Intel GPUs using SYCL, with XMX/DPAS acceleration on Arc/PVC.

### Tasks

#### 3.1 SYCL S_K Decode Kernel
**File**: `crates/rustllama-kernels-sycl/cpp/rsl_sk_kernels.cpp` (new or extend existing)

```cpp
// SYCL kernel for fused S_K decode+matvec
template <typename T>
void rsl_matvec_sk_s4k_sycl(
    const uint8_t* weights,
    const T* x,
    T* y,
    int n_rows, int n_sb_per_row,
    sycl::queue& q
) {
    q.parallel_for(sycl::range<1>(n_rows), [=](sycl::id<1> idx) {
        auto row = idx[0];
        T acc = T(0);
        
        for (int sb = 0; sb < n_sb_per_row; sb++) {
            // Decode superblock inline
            float vals[256];
            decode_sk_superblock_s4k(weights + sb * 134, vals);
            
            // Dot product
            for (int i = 0; i < 256; i++) {
                acc += vals[i] * x[row * n_sb_per_row * 256 + sb * 256 + i];
            }
        }
        
        y[row] = acc;
    });
}
```

Note: SYCL doesn't have direct warp-level primitives like CUDA. Use work-group size tuning and local memory for codebooks.

#### 3.2 XMX/DPAS Optimization for Arc/PVC
**File**: Extend `cpp/rsl_xmx.hpp`

For prefill-size batches on XMX-capable hardware:
```cpp
// Dequantize S_K → bf16 on-device, then use existing XMX joint_matrix GEMM
// This leverages Intel's matrix extension instructions for 2× throughput
template <typename T>
void rsl_prefill_sk_xmx(
    const uint8_t* weights_bf16_dequantized,  // Pre-dequantized on device
    const T* x,
    T* y,
    int M, int N, int K,
    sycl::queue& q
) {
    // Use sycl::joint_matrix for DPAS-accelerated GEMM
}
```

Strategy: Two-pass approach
1. Pass 1: Decode S_K → bf16 tensors (device-resident scratch buffer)
2. Pass 2: Run existing XMX bf16 GEMM on decoded weights

This trades memory for compute — acceptable since Arc has 16GB+ VRAM.

#### 3.3 Device Detection & Gating
Leverage existing `xmx_capable` flag from `device_info()`:
```rust
if device.xmx_capable && n_entries >= 16 {
    // Use XMX two-pass path
} else {
    // Use software matvec path (works on Iris Xe)
}
```

#### 3.4 Verdict Validation
Add parity probe similar to existing `tune --validate-kernels`:
- Run S_K matvec on synthetic weights
- Compare against CPU reference
- Cache pass/fail verdict for auto-enable/disable

### Deliverables
- SYCL S_K decode+matvec kernels (software path)
- XMX two-pass optimization for Arc/PVC
- Device detection and verdict gating
- Integration with Qwen4 MoE dispatch

### Expected Performance
| GPU | Path | Expected Decode |
|-----|------|-----------------|
| Iris Xe (Xe-LP) | Software matvec | ~15-20 tok/s |
| Arc A770 (HPG) | XMX GEMM prefill | ~30-40 tok/s |
| PVC (Xe-HPC) | XMX GEMM prefill | ~40-50 tok/s |

---

## Phase 4: Metal/MLX Kernels (Days 11-13)

### Goal
Implement S_K kernels for Apple Silicon using Metal shaders.

### Tasks

#### 4.1 Metal Shader for S_K Decode+Matvec
**File**: `crates/rustllama-kernels-mlx/cpp/metal/rsl_sk.metal` (new)

```metal
// Metal kernel for fused S_K decode+matvec
kernel void rsl_matvec_sk_s4k(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_rows [[buffer(3)]],
    constant uint& n_sb_per_row [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_index [[threadgroup_index_in_threadgroup]]
) {
    // Threadgroup processes one output row
    // Threads cooperate to decode superblocks and accumulate
    
    threadgroup float shared_vals[256];  // Decoded superblock cache
    
    // Cooperative decode across threadgroup
    for (uint sb = 0; sb < n_sb_per_row; sb++) {
        // Each thread decodes subset of weights
        // Store to shared memory
        // Barrier sync
        // Accumulate dot product
    }
}
```

Apple Silicon advantages:
- Unified memory (no PCIe transfers)
- High-bandwidth LPDDR5
- Threadgroup-level parallelism maps well to expert computation

#### 4.2 ObjC++ Shim Integration
**File**: `crates/rustllama-kernels-mlx/cpp/rsl_mlx_shim.mm`

Add C entry points wrapping Metal kernels:
```objc
int rsl_moe_ffn_sk_grouped(
    void* expert_weights,
    const int32_t* entry_offsets,
    const float* x_rotated,
    float* out,
    int n_groups, int n_entries,
    int n_embd, int n_ff,
    void* stream
) {
    // Create Metal command buffer
    // Encode S_K decode+matvec kernel
    // Commit and wait
}
```

#### 4.3 MoE Dispatch Integration
Follow existing pattern in `crates/rustllama-models/src/qwen4_arch.rs`:
- Detect Apple Silicon + M-series GPU
- Check if model uses S_K format
- Route to Metal kernel path

### Deliverables
- Metal shader kernels for S_K decode+matvec
- ObjC++ shim integration
- Build system updates (xcrun metal compilation)
- Validation on M1/M2/M3/M4 hardware

### Expected Performance
- **M2 Ultra / M3 Max**: ~25-35 tok/s (unified memory advantage)
- **M1/M2 base**: ~15-25 tok/s (depends on memory bandwidth)

---

## Phase 5: Integration & Tuning (Day 14+)

### Tasks

#### 5.1 Unified Expert Cache with S_K Support
Update `ExpertCache` to handle both Q4_K and S_K formats:
- Track which format each expert uses
- Decode-on-demand for S_K experts (with GPU acceleration)
- LRU eviction accounting for different byte sizes

#### 5.2 Auto-Tuning Integration
Add S_K-specific sweeps to `tune --all`:
- Benchmark S_K vs Q4_K performance per device
- Bank winner in tuner cache
- Auto-select best format at load time

#### 5.3 End-to-End Validation
Test on all target hardware:
- Laptop (Intel Iris Xe, no dGPU)
- Desktop with NVIDIA RTX 3070 Ti
- Desktop with Intel Arc A770
- Apple Silicon Mac (M2/M3/M4)

Measure:
- Decode tok/s (target: match/exceed Strata's 26-35)
- Prefill latency
- Memory usage
- Output quality (bit-exact vs Strata reference)

#### 5.4 Documentation & User Guide
Document:
- How to use `.strata` models with rustllama
- Performance expectations per hardware
- Troubleshooting common issues
- Comparison table vs Strata

---

## Risk Assessment

### High Risk
1. **Bit-exactness**: S_K decoding must match Strata exactly or outputs diverge
   - Mitigation: Extensive parity testing against `q4_moe_cpu.cpp` reference
   
2. **Complexity of fused kernels**: Combining decode+matvec is non-trivial across 4 backends
   - Mitigation: Start with CPU baseline, then port incrementally

3. **XMX two-pass overhead**: Dequantizing to bf16 uses extra VRAM
   - Mitigation: Only activate for prefill (n>=16), not decode

### Medium Risk
4. **Intel SYCL maturity**: Less battle-tested than CUDA
   - Mitigation: Software fallback path always available

5. **Metal threadgroup tuning**: Apple GPU architecture varies across generations
   - Mitigation: Runtime autotuning of workgroup sizes

### Low Risk
6. **Build system complexity**: Adding new .cu/.metal files to build.rs
   - Mitigation: Follow existing patterns exactly

---

## Timeline Summary

| Phase | Duration | Deliverable |
|-------|----------|-------------|
| 1. CPU SIMD | Days 1-3 | Baseline correctness + laptop performance |
| 2. CUDA | Days 4-7 | NVIDIA GPU acceleration |
| 3. SYCL/XMX | Days 8-10 | Intel GPU acceleration |
| 4. Metal/MLX | Days 11-13 | Apple Silicon acceleration |
| 5. Integration | Day 14+ | End-to-end validation + tuning |

**Total estimate**: ~14 working days for full implementation across all backends.

---

## Success Criteria

1. ✅ Qwen4-35B-A3B Compact loads and runs correctly on all backends
2. ✅ Decode speed >= Strata's 26 tok/s on RTX 3070 Ti equivalent hardware
3. ✅ Bit-exact output match vs Strata reference (or within 1e-6 relative error)
4. ✅ No regressions in existing Q4_K_M performance
5. ✅ Documentation covers all supported hardware configurations

---

## Next Steps

1. Review and approve this plan
2. Set up development environment (all toolchains: nvcc, icx, xcrun)
3. Begin Phase 1 (CPU SIMD baseline)
4. Establish parity testing infrastructure early

**Ready to proceed?**