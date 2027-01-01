# Phase 3: SYCL/XMX Implementation Plan for Intel GPUs

## Overview

Add S_K quantized expert decode+matvec kernels to the Intel SYCL backend, following the same architecture as the CUDA implementation but adapted for Intel's execution model.

**Target Hardware**: 
- Iris Xe (integrated GPU, no XMX)
- Arc A-series (discrete GPU with XMX/DPAS tensor cores)
- PVC Xe-HPC (data center GPU with XMX)

**Performance Target**: Match Strata's 26-35 tok/s on compatible Intel hardware.

---

## Architecture Analysis

### Current SYCL Infrastructure ✅

From `docs/sycl-sk-kernel-audit.md`:

1. **XMX/DPAS bf16 GEMM already implemented** (`cpp/rsl_xmx.hpp`)
   - Uses SYCL's `joint_matrix` API
   - Tile shape: TM=8, TN=16, TK=16
   - Sub-group size: 16 lanes (Xe execution width)
   - Runtime-gated on XMX capability

2. **Complete MoE FFN device-resident paths** (`rsl_moe_ffn_usm`)
   - Shared USM slab for staged inputs
   - Block-based quantization support (Q4_K, Q6_K, Q8_0)
   - Grid-stride loops with work-group parallelism

3. **Verdict-gated dispatch system**
   - On-device self-validation via `tune --validate-kernels`
   - Auto-enable specialized paths where they match CPU reference

### Key Differences from CUDA

| Aspect | CUDA | SYCL/Intel |
|--------|------|------------|
| **Warp size** | 32 lanes | 16 lanes (sub-group) |
| **Shared memory** | `__shared__` | USM (`sycl::malloc_shared`) |
| **Shuffle ops** | `__shfl_xor_sync` | `sycl::group_shuffle` / `sg_shfl` |
| **Tensor cores** | Tensor Cores (sm_70+) | XMX/DPAS (Arc/PVC only) |
| **Execution model** | Warps within blocks | Work-groups with sub-groups |

---

## Implementation Strategy

### Option A: Software Matvec Only (Recommended for Phase 3)

Implement S_K decode+matvec using scalar/warp-level operations without tensor cores. This works on ALL Intel GPUs (Iris Xe, Arc, PVC).

**Pros**:
- Works on integrated Iris Xe (no XMX)
- Simpler implementation, faster to validate
- Matches Strata's approach for non-tensor-core paths

**Cons**:
- Lower peak performance vs tensor core path
- May not reach 35 tok/s on Arc/PVC

### Option B: Two-Pass Approach (XMX Optimized)

1. **Software decode pass**: Decode S_K superblocks to bf16 in shared memory
2. **XMX GEMM pass**: Use existing `joint_matrix` for bf16 × bf16 → f32 matmul

**Pros**:
- Leverages XMX tensor cores on Arc/PVC
- Higher peak performance potential
- Reuses existing XMX infrastructure

**Cons**:
- Only works on XMX-capable hardware (Arc/PVC)
- More complex: two kernel launches + intermediate buffer
- Requires careful memory management for decoded weights

### Recommendation

**Start with Option A** (software matvec), then add Option B as an optimization layer gated by XMX capability verdict. This ensures:
- Baseline functionality on all Intel GPUs
- Performance scaling on Arc/PVC via tensor cores
- Incremental validation and debugging

---

## Detailed Implementation Plan

### Step 1: Add S_K Codec Decoders to SYCL Kernel TU

**File**: `crates/rustllama-kernels-sycl/cpp/rsl_kernels.cpp`

Add after existing block-based decoders (~line 5000):

```cpp
// ============================================================================
// S_K Superblock Decoders (Strata format)
// Warp-level parallelism adapted for Intel sub-groups (16 lanes)
// ============================================================================

template <typename T>
struct SkDecoder {
    static constexpr int superblock_bytes();
    
    // Decode 8 weights per lane from one superblock
    static void decode(const uint8_t* sb, float vals[8], int lane);
};

// Specializations for each codec:
template<> struct SkDecoder<S4K> { /* ... */ };
template<> struct SkDecoder<S8K> { /* ... */ };
// ... etc for all 8 codecs
```

**Key Adaptations**:
- Use `sycl::sub_group` instead of CUDA warp
- Sub-group size = 16 lanes (not 32)
- Each lane decodes 16 weights (not 8) to cover 256-weight superblock
- Use `sycl::group_shuffle` for reductions

### Step 2: Implement Fused Decode+Matvec Kernel

**File**: Same file, new kernel function

```cpp
template <typename Decoder>
void rsl_sk_matvec_fused(
    sycl::queue& q,
    const uint8_t* weights,
    const float* x,
    float* out,
    int n_rows,
    int n_sb_per_row
) {
    // Grid: (n_rows / rows_per_wg, 1)
    // Work-group: 64 threads = 4 sub-groups
    
    q.parallel_for(sycl::nd_range<1>(...), [=](sycl::nd_item<1> item) {
        const int sg_id = item.get_sub_group().get_local_linear_id() / 16;
        const int lane = item.get_sub_group().get_local_linear_id() % 16;
        
        // One sub-group per output row
        const int row = item.get_group(0) * 4 + sg_id;
        
        float acc = 0.0f;
        
        for (int sb_idx = 0; sb_idx < n_sb_per_row; sb_idx++) {
            const uint8_t* sb = weights + row * n_sb_per_row * SB_BYTES + sb_idx * SB_BYTES;
            
            // Decode 16 weights for this lane
            float vals[16];
            Decoder::decode(sb, vals, lane);
            
            // Dot product with activation slice
            const float* x_slice = x + row * n_sb_per_row * 256 + sb_idx * 256 + lane * 16;
            
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                acc += vals[i] * x_slice[i];
            }
        }
        
        // Sub-group reduction via shuffle
        for (int offset = 8; offset > 0; offset >>= 1) {
            acc += sycl::group_shuffle(item.get_sub_group(), acc, offset);
        }
        
        // Lane 0 writes result
        if (lane == 0) {
            out[row] = acc;
        }
    });
}
```

### Step 3: Add FWHT-128 Transform

**File**: Same file

```cpp
// Intel sub-group butterfly using sycl::group_shuffle
void fwht128_sycl(sycl::nd_item<1>& item, float& v0, float& v1, float& v2, float& v3) {
    const int lane = item.get_sub_group().get_local_linear_id() % 16;
    
    // Stage 1: Local butterfly (4 elements per lane)
    // ... same as CUDA version ...
    
    // Stage 2: Sub-group butterfly (4 stages for 128 elements with 16 lanes)
    const auto sg = item.get_sub_group();
    #pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
        float p0 = sycl::group_shuffle(sg, v0, mask);
        // ... shuffle operations ...
    }
    
    // Normalize by kNorm128
}
```

**Note**: Intel sub-groups are 16 lanes (not 32), so we need only 4 butterfly stages instead of 5.

### Step 4: Integrate into MoE FFN Path

**File**: Modify `rsl_moe_ffn_usm` function (~line 12039)

Add S_K format detection and routing:

```cpp
int rsl_moe_ffn_usm(...) {
    // Existing block-based path for Q4_K/Q6_K/etc.
    
    // NEW: Check if weights are S_K encoded
    if (is_sk_format(kgu)) {
        // Route to S_K fused decode+matvec kernel
        rsl_sk_matvec_fused<SkDecoder<S4K>>(q, wg[e], px, pact, ...);
    } else {
        // Existing block-based path
        rsl_block_kind_mmvq(kgu, [&](auto t) {
            rsl_moe_gu_run<typename decltype(t)::type>(...);
        });
    }
}
```

### Step 5: Add XMX Optimization (Optional, Phase 3.5)

**File**: New file `cpp/rsl_sk_xmx.hpp`

For Arc/PVC hardware with XMX capability:

```cpp
// Two-pass approach:
// Pass 1: Decode S_K superblocks to bf16 in shared memory
// Pass 2: Use existing joint_matrix GEMM for bf16 × bf16 → f32

void rsl_sk_matvec_xmx(sycl::queue& q, ...) {
    // Allocate USM buffer for decoded weights
    float* decoded = sycl::malloc_shared<float>(n_rows * n_sb_per_row * 256, q);
    
    // Pass 1: Decode all superblocks
    q.parallel_for(..., [=](sycl::nd_item<1> item) {
        // S_K decode to bf16/f32
    }).wait();
    
    // Pass 2: XMX GEMM
    rsl_gemm_xmx_bf16(q, decoded, x, out, ...);
}
```

Gate this path with verdict check:
```cpp
if (xmx_capable() && sk_xmx_verdict_passed()) {
    rsl_sk_matvec_xmx(...);
} else {
    rsl_sk_matvec_fused(...);  // Software fallback
}
```

---

## Validation Strategy

### 1. Compilation Test
```bash
# On Intel GPU box with oneAPI installed:
cd ~/rustllama-src
source /opt/intel/oneapi/setvars.sh --force
cargo build -p rustllama-kernels-sycl
```

Expected: Clean compilation with `icx` compiler.

### 2. Parity Probe
Run same weights through CPU and SYCL paths:
```rust
let synthetic_weights = generate_test_data();
let cpu_result = expert_forward_cpu(&synthetic_weights);
let gpu_result = rsl_sycl_matvec_sk_s4k(&synthetic_weights);

assert!((gpu_result - cpu_result).abs() < 1e-6);
```

### 3. Performance Benchmark
Measure tok/s on Intel hardware:
```bash
rustllama model bench --strata Qwen4-35B-A3B-Compact.strata --backend sycl
```

Target: >= 20 tok/s on Iris Xe, >= 25 tok/s on Arc.

---

## Success Criteria for Phase 3

1. ✅ **Compilation**: All S_K kernels compile cleanly with `icx`
2. ⏳ **Correctness**: GPU output matches CPU reference within 1e-6 relative error
3. ⏳ **Performance**: Decode speed >= 20 tok/s on Iris Xe equivalent hardware
4. ⏳ **No Regression**: Existing Q4_K_M performance unchanged (< 5% variance)

---

## Estimated Timeline

| Component | Duration | Dependencies |
|-----------|----------|--------------|
| S_K codec decoders | 1 day | None |
| Fused matvec kernel | 1 day | Codec decoders |
| FWHT-128 transform | 0.5 days | Sub-group shuffles |
| MoE FFN integration | 0.5 days | All kernels |
| Validation & testing | 1 day | Intel GPU hardware |
| **Total** | **4 days** | |

Plus optional XMX optimization: +2 days (Phase 3.5).

---

## Next Actions

**Option A**: Start with software matvec implementation (recommended)
- Add S_K decoders to `rsl_kernels.cpp`
- Implement fused decode+matvec kernel
- Test on available Intel hardware

**Option B**: Validate CUDA implementation first
- Push to rustllama-ai box and verify compilation
- Establish baseline before starting SYCL work

**Recommendation**: Proceed with Option A in parallel with any validation needs. The SYCL implementation is independent of the CUDA validation and can proceed concurrently.

Ready to start implementing S_K decoders for SYCL?