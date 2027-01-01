# Intel SYCL GPU Kernel Infrastructure Audit — S_K Expert Decode Implementation

**Date**: December 29, 2026  
**Objective**: Assess rustllama's SYCL backend capabilities for implementing S_K quantized expert decode+matvec kernels on Intel GPUs (Iris Xe / Arc with XMX/DPAS)

---

## Executive Summary

rustllama has a mature SYCL kernel infrastructure with:
- **XMX/DPAS bf16 tensor-core GEMM** already implemented and gated (Arc/PVC only)
- **Complete MoE FFN device-resident paths** for decode and prefill
- **Block-based quantized matvec kernels** supporting Q4_K, Q6_K, Q8_0, and other formats
- **Verdict-gated dispatch system** with on-device self-validation

**Key Finding**: The infrastructure exists to add S_K expert decode kernels, but requires:
1. New S_K codec decoders in the SYCL kernel TU (C++ side)
2. Integration into the existing MoE FFN device-resident paths
3. XMX/DPAS optimization for prefill-size batches on Arc/PVC hardware

**Strata Reference**: Strata has custom CUDA/Metal kernels that decode S_K codes on-device during matmul, achieving ~26-35 tok/s. rustllama currently lacks GPU-side S_K decoding, forcing CPU decode + upload (~100ms per miss).

---

## 1. SYCL Kernel Structure & Build System

### 1.1 Crate Layout
```
crates/rustllama-kernels-sycl/
├── build.rs              # Compiles C++ kernel TU with icx/icpx
├── cpp/
│   ├── rsl_kernels.cpp   # Main SYCL kernel implementations (~13K lines)
│   └── rsl_xmx.hpp       # Intel XMX/DPAS joint_matrix GEMM (237 lines)
├── include/
│   └── rsl_kernels.h     # C ABI header for FFI (~1.1K lines)
├── src/
│   ├── lib.rs            # Rust FFI wrappers + safe APIs (~11.5K lines)
│   └── iq_encoder.rs     # IQ quantization encoder (optional feature)
└── Cargo.toml
```

### 1.2 Build Pipeline
- **x86_64 Windows/Linux**: Real SYCL backend compiled with `icx`/`icpx`
  - Windows: `icx -fsycl -fsycl-targets=spir64 -shared` → `.dll` + import lib
  - Linux: `icpx -fsycl -fsycl-targets=spir64 -shared` → `.so`
  - **Always compiled** with `-DRSL_SYCL_XMX` (XMX path available, runtime-gated)
- **Non-x86_64 / macOS**: No-op stub library (SYCL is x86_64-only, never existed on macOS)
  - `rsl_sycl_device_count()` returns 0 → engine falls back to CPU + native GPU backend

### 1.3 FFI Architecture
- **C++ side**: `extern "C"` functions with POD signatures in `rsl_kernels.h`
- **Rust side**: `extern "C"` declarations in `src/lib.rs` under `mod imp`
- **Safe wrappers**: High-level Rust APIs wrapping the FFI calls
- **Error handling**: C++ exceptions caught at FFI boundary, converted to `SyclError`

### 1.4 Device Detection
```rust
// crates/rustllama-kernels-sycl/src/lib.rs:4615
pub fn device_info(device_index: u32) -> Result<DeviceInfo> {
    let mut info = imp::device_info(device_index)?;
    // Probe XMX capability on ephemeral stream
    if let Ok(stream) = imp::create_stream(device_index) {
        info.xmx_capable = xmx_available(&stream);
    }
    Ok(info)
}

pub struct DeviceInfo {
    pub name: String,
    pub vendor_id: u32,
    pub vram_bytes: u64,
    pub is_integrated: bool,  // Iris Xe (integrated) vs Arc (discrete)
    pub xmx_capable: bool,    // Arc Xe-HPG / PVC Xe-HPC only
}
```

---

## 2. XMX/DPAS Tensor-Core Implementation

### 2.1 Current State: bf16 GEMM Only
**File**: `cpp/rsl_xmx.hpp` (237 lines)

**What exists**:
- Intel Xe-Matrix-Extensions (XMX) / DPAS (Dot-Product-Accumulate-Systolic) GEMM
- Uses SYCL's `sycl::ext::oneapi::experimental::matrix::joint_matrix` API
- **bf16 × bf16 → f32** matrix multiply on XMX systolic array
- Tile shape: TM=8, TN=16, TK=16 (documented DPAS tile dims)
- Sub-group size: 16 lanes (Xe execution width)

**Architecture**:
```cpp
// One work-group == one sub-group per (tile_m, tile_n)
sycl::nd_range<2> ndr(
    sycl::range<2>(tiles_m, tiles_n * RSL_XMX_SG),
    sycl::range<2>(1, RSL_XMX_SG));

// K loop: stage A (TM×TK) and B (TK×TN) through SLM, then joint_matrix_mad
for (int k0 = 0; k0 < K; k0 += RSL_XMX_TK) {
    // Stage operands to local memory as bf16
    // ... SLM staging loops ...
    
    syclex::joint_matrix_load(sg, a_frag, A, RSL_XMX_TK);
    syclex::joint_matrix_load(sg, b_frag, B, RSL_XMX_TN);
    syclex::joint_matrix_mad(sg, c_frag, a_frag, b_frag, c_frag);
}
```

**Gating**:
- **Compile-time**: `-DRSL_SYCL_XMX` (always set by build.rs)
- **Runtime**: `rsl_sycl_xmx_available(stream)` probes `sycl::aspect::ext_intel_matrix`
- **Dispatch**: Only engages on XMX-capable devices (Arc Xe-HPG / PVC Xe-HPC)
- **Verdict**: `kernel_verdict("xmx:gemm")` must pass on-device self-check

**Limitation**: Currently only accelerates **prefill/batched matmul** (n ≥ 16). Decode-time GEMV keeps the existing software-decode SYCL path (tensor cores need matrix shape).

### 2.2 XMX Capability for Quantized Matvec
**Relevant to S_K**: The XMX path could accelerate S_K expert decode if:
1. We dequantize S_K weights to bf16 on-device
2. Batch the matvec into a GEMM (prefill or grouped expert decode)
3. Use `joint_matrix` for the bf16 multiply-accumulate

**Challenge**: Decode is typically single-row (n=1), which doesn't benefit from tensor cores. However, **grouped expert decode** (multiple experts in parallel) could be batched into a GEMM shape.

---

## 3. Existing MoE/Expert Kernels

### 3.1 Device-Resident MoE FFN Paths
**Files**: `cpp/rsl_kernels.cpp` lines 12039-12114 (decode), 12431-12550+ (prefill)

**Decode path** (`rsl_moe_ffn_usm`):
```cpp
int rsl_moe_ffn_usm(rsl_stream* s, const float* x, int d_model, int d_ff, int n,
                    const void* const* wg, const void* const* wu, int kgu,
                    const void* const* wd, int kd, const float* weights, int stage_x)
{
    // Validates block formats (kgu, kd) support MMVQ (matvec) path
    rsl_block_kind_mmvq(kgu, [&](auto) { fmt_ok = true; });
    rsl_block_kind_mmvq(kd, [&](auto) { fmt_ok_d = true; });
    
    // Stages input x to shared USM slab
    // Runs gate/up matvecs for each expert
    rsl_block_kind_mmvq(kgu, [&](auto t) {
        rsl_moe_gu_run<typename decltype(t)::type>(q, dtab, n, px, pact, d_ff, d_model);
    });
    
    // Runs down matvecs + combines with weights
    rsl_block_kind_mmvq(kd, [&](auto t) {
        rsl_moe_down_run<typename decltype(t)::type>(q, dtab, n, pact, s->blk_slab, d_model, d_ff);
    });
}
```

**Prefill path** (`rsl_moe_prefill_usm`):
- Handles sorted (token, pick) rows by expert
- Runs grouped GEMMs over expert weights
- Combines outputs with routing weights

### 3.2 Block-Based Quantized Matvec Kernels
**Pattern**: `rsl_block_mv_nowait` and `rsl_block_mm_nowait` are template functions dispatched via `rsl_block_kind_mmvq` and `rsl_block_kind_deq`.

**Supported formats** (from `BlockFmt` enum in `rustllama-kernels-common`):
- Q4_K, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1
- IQ4_Nl, IQ4_Xs, IQ3_S, IQ3_Xxs, IQ2_Xxs, IQ2_Xs, IQ2_S, IQ1_S, IQ1_M
- MXFP4_G, NVFP4_G
- **Missing**: S_K codecs (S2_K through S8_K, S2_E8P)

**Matvec pattern** (decode):
```cpp
// One work-item per output row, processes 256-weight superblocks
template <typename T>
static void rsl_block_mv_kernel(sycl::queue& q, int kind, const void* w, 
                                 const float* x, float* out, int M, int K) {
    // Each work-item computes one row of output
    // Iterates over superblocks, decodes weights, accumulates dot product
}
```

### 3.3 Expert Weight Management
**Current approach** (from `crates/rustllama-models/src/accel.rs`):
- Experts are preloaded to device-resident USM via `resolve_block_weight_usm()`
- Each expert's gate/up/down weights uploaded separately
- MoE FFN kernels take arrays of weight pointers

**For S_K**: Would need to:
1. Decode S_K superblocks on-device (new kernel)
2. Either dequantize to f32/bf16 for existing matvec paths, OR
3. Fuse decode+matvec in a single kernel (Strata's approach)

---

## 4. Device Detection & Dispatch Mechanism

### 4.1 Startup Device Detection
**File**: `crates/rustllama-models/src/accel.rs`

```rust
// Line 92: Check if SYCL devices exist
if ck::device_count() == 0 {
    // No SYCL device → fall back to CPU + native GPU backend
}

// Line 1417: XMX GEMM dispatch (batched prefill)
fn try_gemm_xmx_batched(w: &Tensor, x: &[f32], out: &mut [f32], 
                        m: usize, k: usize, n: usize) -> bool {
    if !sk::xmx_available(&ctx.stream) {
        return false;  // Not XMX-capable device
    }
    
    // Dequantize weight to f32, then run bf16 XMX GEMM
    let w_f32 = dequant_to_f32(w);
    sk::gemm_bf16_xmx_f32_host(&ctx.stream, &w_f32, x, out, m, k, n)
}
```

### 4.2 Verdict-Gated Dispatch
**Pattern**: All specialized paths are gated by on-device self-checks (`kernel_verdict`).

**Verdict names** (from `crates/rustllama-tuner/src/lib.rs`):
- `"xmx:gemm"` — Intel XMX bf16 GEMM correctness
- `"gemm:q4_k_f32"` — Q4_K prefill GEMM (bit-exact)
- `"gemm:q4_k_w8a8_tc"` — Q4_K int8 tensor-core GEMM (lossy, faster)
- `"moe:dev_ffn_sycl"` — SYCL MoE decode FFN correctness
- `"moe:dev_prefill_sycl"` — SYCL MoE prefill FFN correctness

**Self-heal mechanism**: 
- Kernel build hash (`KERNEL_HASH`) changes on source edit
- First load re-runs `tune --validate-kernels` if hash differs
- Verdicts cached in tuner's `TuningResult.kernel_verdicts`

### 4.3 Multi-GPU Placement
**File**: `crates/rustllama-engine/src/placement.rs` (referenced in CLAUDE.md)

- VRAM-fit placement decides device use
- Weighted by measured performance and VRAM
- Supports mixed SYCL+CUDA systems
- True cross-GPU layer distribution is the target (multi-GPU roadmap)

---

## 5. Strata S_K Format & Reference Implementation

### 5.1 S_K Quantization Format Summary
**Source**: `docs/strata-sk-format-spec.md` (860 lines, complete spec)

**Key characteristics**:
- **Superblock granularity**: 256 weights per superblock
- **Subgroup scaling**: 4 subgroups of 64 weights each
- **Codec variants**: S2_K (2-bit), S3_K (3-bit), S4_K (4-bit), S5_K (5-bit), S6_K (6-bit), S8_K (signed int8), S2_E8P (Gosset lattice)
- **Superblock header**: 6 bytes (FP16 D_scale + 4×uint8 subgroup scales)
- **Effective scale**: `eff[g] = D_scale * (u[g] / 255.0)`

**Codec sizes** (bytes per 256 weights):
| Code | Name    | Bytes | Bits/Weight |
|------|---------|-------|-------------|
| 2    | S2_K    | 70    | 2.1875      |
| 3    | S3_K    | 102   | 3.1875      |
| 4    | S4_K    | 134   | 4.1875      |
| 5    | S5_K    | 166   | 5.1875      |
| 6    | S6_K    | 198   | 6.1875      |
| 7    | S2_E8P  | 70    | 2.1875      |
| 8    | S8_K    | 262   | 8.1875      |

### 5.2 Expert Forward Pass Pipeline
**Three stages** (from spec section 9):

1. **Gate/Up projection** (`expert_gu`):
   - Input: `x_rot[D]` (rotated activations)
   - Output: `gu[2*I]` (gate and up projections)
   - Operation: `gu[r] = dot_row(S_K_code, W_gu_row, D, x_rot)`

2. **Activation + Normalization** (`expert_act`):
   - Input: `gu[2*I]`, S_xd normalization scales (FP16)
   - Output: `act[I]` (normalized activations)
   - Operation: `act[i] = FWHT128(swiglu(gate[i], up[i]) / S_xd[i])`

3. **Down projection** (`expert_dn`):
   - Input: `act[I]`
   - Output: `ye[D]` (expert output)
   - Operation: `ye[r] = dot_row(S_K_code, W_dn_row, I, act)`

### 5.3 Strata's GPU Approach
**From docs**: "Strata decodes S_K codes ON-DEVICE during matmul (custom CUDA kernels that parse the codec format inside the GEMM loop)"

**Key insight**: Fuses decode+matvec in a single kernel pass, avoiding:
- Separate dequantization pass
- Memory round-trip (decode → store → reload for matvec)
- CPU-side decode overhead

**Performance**: ~26-35 tok/s on Qwen4-35B-A3B Compact with 2× RTX 3070 Ti

### 5.4 Strata Source Locations
**Referenced in spec**:
- Codec ABI: `C:\Users\mcs\strata-src\engine\include\strata\nemochonk\nemochonk_abi.hpp`
- Expert kernels: `C:\Users\mcs\strata-src\engine\src\q4lite\q4_moe.cu`
- CPU reference: `C:\Users\mcs\strata-src\engine\src\q4lite\q4_moe_cpu.cpp`

**Note**: Strata uses CUDA/Metal, not SYCL. No existing Intel/SYCL S_K implementation found in strata-src.

---

## 6. Integration Points for S_K Kernels

### 6.1 New Kernel Entry Points Needed
**In `cpp/rsl_kernels.cpp`**:

```cpp
// S_K superblock decoder (device-side)
template <int CODE>
static inline void rsl_decode_sk_superblock(const uint8_t* sb, float* out, int n_weights);

// Fused S_K matvec (decode + dot product in one pass)
template <int CODE>
static void rsl_matvec_sk_fused(sycl::queue& q, const uint8_t* w, const float* x,
                                 float* out, int M, int K);

// Expert forward pass with S_K weights
void rsl_moe_ffn_sk_usm(rsl_stream* s, /* ... S_K-specific params ... */);
```

### 6.2 Block Format Extension
**In `crates/rustllama-kernels-common/src/lib.rs`**:

```rust
// Add S_K variants to BlockFmt enum
pub enum BlockFmt {
    // ... existing formats ...
    Sk2K,  // Code 2
    Sk3K,  // Code 3
    Sk4K,  // Code 4
    Sk5K,  // Code 5
    Sk6K,  // Code 6
    SkE8P, // Code 7 (S2_E8P)
    Sk8K,  // Code 8
}
```

### 6.3 MoE FFN Integration
**In `crates/rustllama-models/src/accel.rs`**:

```rust
// Extend sycl_moe_codes to recognize S_K formats
fn sycl_moe_codes(e: &DevMoeExperts<'_>, d_model: usize) -> Option<(i32, i32)> {
    // Map S_K BlockFmt to kernel codes
    // Return (kgu, kd) format codes for rsl_moe_ffn_usm
}

// New dispatch path for S_K experts
pub fn try_moe_ffn_sk_sycl(
    x: &[f32],
    d_model: usize,
    routed: &DevMoeExperts<'_>,
    shared: Option<&DevMoeExperts<'_>>,
) -> DevMoeOutcome {
    // Validate S_K formats
    // Call rsl_moe_ffn_sk_usm with S_K weight pointers
}
```

### 6.4 XMX Optimization Opportunity
**For prefill-size batches** (n ≥ 16):

```cpp
// Dequantize S_K weights to bf16 on-device
template <int CODE>
static void rsl_dequant_sk_to_bf16(sycl::queue& q, const uint8_t* w, 
                                    sycl::ext::oneapi::bfloat16* out, int n);

// Use existing XMX GEMM path
// rsl_xmx_gemm_bf16_f32(q, w_bf16, x_bf16, out_f32, M, K, N)
```

**Limitation**: Only beneficial for batched matmul (prefill or grouped expert decode). Single-row decode doesn't benefit from tensor cores.

---

## 7. Implementation Strategy

### 7.1 Phase 1: Basic S_K Decode Kernels (CPU-equivalent performance)
**Goal**: Match Strata's CPU reference implementation on GPU

**Tasks**:
1. Implement S_K superblock decoders for all codecs (S2_K through S8_K, S2_E8P)
2. Add `rsl_matvec_sk_fused` kernels (decode + matvec in one pass)
3. Integrate into existing MoE FFN device-resident paths
4. Validate bit-exactness against CPU reference

**Effort**: ~2-3 days  
**Files**: `cpp/rsl_kernels.cpp`, `include/rsl_kernels.h`, `src/lib.rs`

### 7.2 Phase 2: Expert Forward Pass Pipeline
**Goal**: Complete expert computation (gate/up → activation → down)

**Tasks**:
1. Implement FWHT-128 transform kernel
2. Implement SwiGLU activation with S_xd normalization
3. Create `rsl_expert_forward_sk` orchestration kernel
4. Wire into Qwen4 MoE forward pass

**Effort**: ~1-2 days  
**Files**: `cpp/rsl_kernels.cpp`, `crates/rustllama-models/src/qwen4_arch.rs`

### 7.3 Phase 3: XMX/DPAS Optimization (Arc/PVC only)
**Goal**: Accelerate prefill-size batches with tensor cores

**Tasks**:
1. Add S_K → bf16 dequantization kernels
2. Batch grouped expert decode into GEMM shape
3. Route through existing `rsl_xmx_gemm_bf16_f32` path
4. Validate correctness + measure speedup

**Effort**: ~1 day (if Phase 1-2 complete)  
**Files**: `cpp/rsl_xmx.hpp`, `cpp/rsl_kernels.cpp`

### 7.4 Phase 4: Verdict Validation & Tuning
**Goal**: On-device self-checks for correctness + performance

**Tasks**:
1. Add parity probes (S_K GPU vs CPU reference)
2. Record verdicts: `"moe:dev_ffn_sk_sycl"`, `"matvec:sk_fused"`
3. Integrate with `tune --validate-kernels` workflow
4. Test on Iris Xe (no XMX) and Arc (with XMX)

**Effort**: ~0.5 days  
**Files**: `crates/rustllama-tuner/src/lib.rs`, test scripts

---

## 8. Hardware Compatibility Matrix

| GPU Model              | XMX/DPAS | S_K Decode Path           | Expected Performance |
|------------------------|----------|---------------------------|----------------------|
| Intel Iris Xe (Xe-LP)  | ❌ No    | Software matvec only      | Baseline (CPU-like)  |
| Intel Arc A770 (HPG)   | ✅ Yes   | XMX GEMM for prefill      | ~1.5-2× speedup      |
| Intel PVC (Xe-HPC)     | ✅ Yes   | XMX GEMM for prefill      | ~2-3× speedup        |
| NVIDIA RTX 3070 Ti     | ❌ No    | CUDA kernels (existing)   | Strata reference     |

**Note**: Iris Xe lacks XMX units, so S_K decode will use the software matvec path (same as current Q4_K/Q6_K decode). Arc/PVC can leverage XMX for prefill-size batches.

---

## 9. Key Challenges & Mitigations

### 9.1 Challenge: S_K Decode Complexity
**Issue**: S_K codecs have varied encoding schemes (2-bit packed, split planes, Gosset lattice)

**Mitigation**: 
- Template-based kernel generation for each codec
- Reuse Strata's CPU reference algorithms (proven correct)
- Extensive parity testing against CPU implementation

### 9.2 Challenge: Memory Bandwidth
**Issue**: S_K decode + matvec is memory-bound on integrated GPUs (Iris Xe)

**Mitigation**:
- Fuse decode+matvec to avoid intermediate storage
- Use shared USM for expert weights (page-mapped on both CPU/GPU)
- Leverage Iris Xe's unified memory architecture

### 9.3 Challenge: XMX Limitations
**Issue**: Tensor cores only benefit matrix-shaped operations (n ≥ 16)

**Mitigation**:
- Decode path: software matvec (no tensor core benefit)
- Prefill path: batch experts into GEMM shape, use XMX
- Grouped expert decode: batch multiple experts for prefill

### 9.4 Challenge: Verdict Validation
**Issue**: Need on-device self-checks for correctness + performance

**Mitigation**:
- Follow existing pattern (Q4_K, Q6_K, MoE FFN all have verdicts)
- Parity probes: S_K GPU output vs CPU reference (bit-exact or within tolerance)
- Perf probes: S_K GPU vs software matvec baseline

---

## 10. Recommendations

### 10.1 Immediate Next Steps
1. **Study Strata's CUDA kernels** (`q4_moe.cu`) for S_K decode patterns
2. **Prototype S_K decoder** in SYCL (start with S4_K, simplest codec)
3. **Validate bit-exactness** against `rustllama-strata` CPU decoders
4. **Benchmark** on Iris Xe and Arc hardware

### 10.2 Architecture Decision
**Option A**: Fuse decode+matvec (Strata's approach)
- **Pros**: Single kernel pass, no intermediate storage, best performance
- **Cons**: More complex kernels, harder to validate

**Option B**: Separate decode + existing matvec paths
- **Pros**: Reuse existing Q4_K/Q6_K matvec infrastructure, simpler validation
- **Cons**: Extra memory round-trip, slower on integrated GPUs

**Recommendation**: **Option A** for production, **Option B** for initial validation.

### 10.3 Performance Targets
- **Iris Xe**: Match Strata's CPU decode performance (~15-20 tok/s)
- **Arc A770**: Exceed Strata's CUDA performance via XMX (~30-40 tok/s prefill)
- **PVC**: Maximize XMX utilization (~40-50 tok/s prefill)

### 10.4 Timeline Estimate
- **Phase 1** (basic S_K decode): 2-3 days
- **Phase 2** (expert forward pass): 1-2 days
- **Phase 3** (XMX optimization): 1 day
- **Phase 4** (validation + tuning): 0.5 days
- **Total**: ~4-6 days of focused implementation

---

## 11. References

### 11.1 rustllama Files
- `crates/rustllama-kernels-sycl/cpp/rsl_kernels.cpp` — Main SYCL kernels (13K lines)
- `crates/rustllama-kernels-sycl/cpp/rsl_xmx.hpp` — XMX/DPAS GEMM (237 lines)
- `crates/rustllama-kernels-sycl/include/rsl_kernels.h` — C ABI header (1.1K lines)
- `crates/rustllama-kernels-sycl/src/lib.rs` — Rust FFI wrappers (11.5K lines)
- `crates/rustllama-models/src/accel.rs` — Device dispatch + MoE paths (25K lines)
- `crates/rustllama-tuner/src/lib.rs` — Verdict system + kernel validation

### 11.2 Strata Reference
- `docs/strata-sk-format-spec.md` — Complete S_K format specification (860 lines)
- `C:\Users\mcs\strata-src\engine\src\q4lite\q4_moe.cu` — CUDA expert kernels
- `C:\Users\mcs\strata-src\engine\include\strata\nemochonk\nemochonk_codecs.hpp` — Codec ABI

### 11.3 Intel Documentation
- [Programming Intel XMX Using SYCL Joint Matrix Extension](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2023-1/programming-intel-xmx-using-sycl-joint-matrix.html)
- [Custom GPU Kernel Development — Intel Xe GPU Software](https://dgpu-docs.intel.com/configuration-and-optimization/custom-gpu-kernel-development.html)

---

## Conclusion

rustllama's SYCL kernel infrastructure is **well-positioned** to implement S_K expert decode kernels:

✅ **Existing**: XMX/DPAS GEMM, MoE FFN device-resident paths, block-based quantized matvec, verdict-gated dispatch  
❌ **Missing**: S_K codec decoders, fused decode+matvec kernels, FWHT-128 transform, SwiGLU+S_xd pipeline

**Path forward**: Implement S_K decoders following Strata's reference algorithms, integrate into existing MoE FFN paths, then optimize with XMX for Arc/PVC hardware. Expected timeline: 4-6 days for full implementation with validation.

**Hardware advantage**: Intel Arc GPUs with XMX can potentially **exceed Strata's CUDA performance** on prefill-size batches via tensor-core acceleration, while Iris Xe provides a software fallback matching CPU decode performance.

---

**Audit completed by**: Hermes Agent  
**Date**: December 29, 2026  
**Status**: Infrastructure assessment complete, implementation strategy defined