# Strata Q4S Expert Kernel Implementation Analysis

## Overview

The Q4S (Section 4) expert system is a quantized MoE (Mixture of Experts) implementation for the Hy4-Flash architecture, supporting 8 S_K superblock codes with FWHT-128 activation transforms. The CUDA implementation achieves 0-ULP bit-exact parity with the CPU reference while providing Tensor Core acceleration for prefill.

## Key Files Analyzed

1. **engine/include/strata/kernels/q4s_expert.hpp** - Public API declarations
2. **engine/src/kernels/cuda/q4s_expert.cu** - Main CUDA implementation (2238 lines)
3. **engine/include/strata/core/q4s_header.hpp** - 256-byte blob header format
4. **engine/src/q4lite/q4_codec.hpp** - Superblock codec definitions
5. **engine/include/strata/quant/sk_cuda.cuh** - S_K dequant & DP4A kernels
6. **engine/src/core/mtp.cpp** - MTP (Multi-Token Prediction) decode path
7. **engine/src/core/verify.cpp** - Verification/decode path
8. **engine/src/prefill/prefill.cpp** - Prefill path with TC acceleration

## 1. Thread/Block Organization for Grouped Expert Kernel

### Decode Path: `k_q4s_grouped_gemv`

**Grid Configuration:**
```cpp
grid = dim3((2 * n_ff + 3) / 4, grid_groups)
block = 128 threads (4 warps)
```

**Thread Mapping:**
- **Block**: Processes multiple groups via `gridDim.y` loop with stride
- **Warp**: Each warp handles one output row (`row = blockIdx.x * 4 + warp`)
- **Lane**: 32 lanes per warp, each lane processes 8 weights from a 256-weight superblock

**Work Distribution:**
```cpp
// Per block: 4 warps process 4 rows in parallel
const int row = static_cast<int>(blockIdx.x) * 4 + warp;
const int lane = static_cast<int>(threadIdx.x) & 31;

// Group loop with grid stride
for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    // Process entries in chunks of 4
    for (int e0 = s0; e0 < s1; e0 += 4) {
        const int cnt = min(4, s1 - e0);
        // Each warp computes dot products for up to 4 entries
    }
}
```

**Shared Memory:**
- `s_tab[512]`: Codebook lookup table (E8P or S1.5 trit codes)
- Aligned to 16 bytes for efficient loads

### Prefill Path: `k_q4s_tc` (Tensor Core)

**Grid Configuration:**
```cpp
grid = dim3((rows + kTcM - 1) / kTcM, max_tiles_tc)
block = 128 threads
// kTcM = 64 rows per CTA, kTcN = 32 entries per tile
```

**Thread Mapping:**
- **Block**: Processes one tile of 64 rows × 32 entries
- **Warp**: Each warp handles a 16×8 MMA fragment
- **Lane**: 32 lanes cooperate on tensor core operations

**Work Distribution:**
```cpp
const int row0 = static_cast<int>(blockIdx.x) * kTcM;  // 64 rows per block
const int tile = static_cast<int>(blockIdx.y);          // tile index
const int first = s0 + jt * kTcN;                       // 32 entries per tile
```

## 2. S_K Superblock Decoding on GPU

### Superblock Format (from q4_codec.hpp)

Each superblock contains 256 weights with variable byte sizes:
- **Code 1 (S1.5)**: 58 bytes - base-3 ternary, 5 trits per byte
- **Code 2 (S2_K)**: 70 bytes - 2-bit, q = bits - 1.5
- **Code 3 (S3_K)**: 102 bytes - 3-bit, q = bits - 3.5
- **Code 4 (S4_K)**: 134 bytes - 4-bit, q = bits - 7.5
- **Code 5 (S5_K)**: 166 bytes - 5-bit
- **Code 6 (S6_K)**: 198 bytes - 6-bit
- **Code 7 (S2_E8P)**: 70 bytes - 32 × u16 codebook indices + signs
- **Code 8 (S8_K)**: 262 bytes - int8 quantized

**Header Structure:**
```cpp
// Bytes 0-1: fp16 scale factor D
// Bytes 2-5: 4 × u8 sub-scales (one per 64-weight group)
// Bytes 6+: Payload (variable size based on code)
```

### Warp-Level Decoding (`unpack8` template)

Each lane decodes 8 consecutive weights:

**Code 7 (E8P):**
```cpp
const uint32_t v = ld16_u(pl + 2 * lane);
const uint32_t idx = v & 0xFFu;        // codebook index
const uint32_t sg = v >> 8;            // sign bits
const uint32_t m0 = tab[idx * 2];      // magnitude from codebook
const uint32_t m1 = tab[idx * 2 + 1];
// XOR with sign expansion, then subtract bias
w0 = swar_sub4(m0 ^ n0, n0);
w1 = swar_sub4(m1 ^ n1, n1);
```

**Code 1 (S1.5 Ternary):**
```cpp
const int p = 8 * lane;
const int k0 = p / 5;                  // byte index
const int o = p - 5 * k0;              // bit offset
// Load 3 bytes, extract 5 trits per byte
// Reconstruct 8 weights from ternary digits (-1, 0, +1)
```

**Codes 2-6 (Multi-bit):**
```cpp
const int nb = lane * 4;               // byte offset
// Extract nibbles/bitfields
// Apply half-offset: q = bits - sk_half(code)
```

### Shared Memory Codebook Loading

```cpp
__device__ __forceinline__ void ensure_tab_dyn(int code, int& tab_kind, uint32_t* s_tab,
                                               const uint32_t* e8p, const uint32_t* trit,
                                               int tid, int nthreads) {
    const int want = (code == 1) ? 1 : (code == 7) ? 7 : 0;
    if (want != 0 && tab_kind != want) {
        __syncthreads();
        const uint32_t* src = (want == 7) ? e8p : trit;
        for (int i = tid; i < 512; i += nthreads) {
            s_tab[i] = src[i];
        }
        __syncthreads();
        tab_kind = want;
    }
}
```

### Warp Reduction for Dot Product

```cpp
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}
```

## 3. FWHT-128 Activation Transform

### Implementation: `fwht128_warp`

**Algorithm:** Walsh-Hadamard Transform on 128 elements using warp shuffles

```cpp
__device__ __forceinline__ void fwht128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    // Stage 1: Local butterfly (4 elements per lane)
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    
    // Stage 2: Warp-level butterfly (5 stages for 128 elements)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
        const float p0 = __shfl_xor_sync(kFullMask, v0, mask);
        const float p1 = __shfl_xor_sync(kFullMask, v1, mask);
        const float p2 = __shfl_xor_sync(kFullMask, v2, mask);
        const float p3 = __shfl_xor_sync(kFullMask, v3, mask);
        v0 = upper ? (p0 - v0) : (v0 + p0);
        v1 = upper ? (p1 - v1) : (v1 + p1);
        v2 = upper ? (p2 - v2) : (v2 + p2);
        v3 = upper ? (p3 - v3) : (v3 + p3);
    }
    
    // Normalize: multiply by kNorm128 = 0.08838834764831845f
    v0 *= kNorm128;
    v1 *= kNorm128;
    v2 *= kNorm128;
    v3 *= kNorm128;
}
```

**Kernel Launch:**
```cpp
__global__ void __launch_bounds__(128)
k_q4s_fwht128(const float* x, float* y, int n128) {
    const int blk = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) +
                    (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    
    const size_t off = static_cast<size_t>(blk) * 128 + static_cast<size_t>(lane) * 4;
    const float4 f = *reinterpret_cast<const float4*>(x + off);
    
    fwht128_warp(f.x, f.y, f.z, f.w, lane);
    
    *reinterpret_cast<float4*>(y + off) = make_float4(v0, v1, v2, v3);
}
```

**Usage Pattern:**
```cpp
// Before expert forward pass
strata::kernels::q4s_fwht128(mixed_, q4s_xr_, T, (int) N, cs);
// After: activations are in FWHT-rotated domain
```

## 4. Tensor Core Usage for Prefill (FP16 hi+lo Exact-Integer Path)

### Activation Splitting: `k_q4s_split_act`

**Purpose:** Convert float32 activations to FP16 hi+lo pairs for exact integer arithmetic

```cpp
__global__ void __launch_bounds__(256)
k_q4s_split_act(const float* __restrict__ x, size_t n_groups,
                __half* __restrict__ xh, __half* __restrict__ xl, float* __restrict__ isc_out) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    
    // Find max absolute value in 64-element group
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
    }
    
    // Compute power-of-two scale factor
    int e = static_cast<int>((__float_as_uint(am) >> 23) & 255u) - 127;
    const float sc = __uint_as_float(static_cast<unsigned>(127 + 10 - e) << 23);
    const float isc = __uint_as_float(static_cast<unsigned>(127 + e - 10) << 23);
    
    // Split into hi (rounded) and lo (residual) FP16 parts
    const float vx = v.x * sc;
    const __half h0 = __float2half_rn(vx);
    const __half l0 = __float2half_rn(vx - __half2float(h0));
    
    // Store hi and lo separately
    *reinterpret_cast<uint32_t*>(xh + gi * 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(&hh);
    *reinterpret_cast<uint32_t*>(xl + gi * 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(&ll);
}
```

### Weight Decoding to Integers: `decode8_int_h`

**Purpose:** Convert 8 quantized weights to exact FP16 integers

```cpp
template <int C>
__device__ __forceinline__ uint4 decode8_int_h(uint32_t w0, uint32_t w1) {
    // For signed codes (1, 7, 8): XOR with sign mask, subtract bias
    const uint32_t x0 = w0 ^ 0x80808080u;
    const uint32_t lo0 = __byte_perm(x0, 0x64646464u, 0x5140);
    const __half2 r0 = __hsub2(*reinterpret_cast<const __half2*>(&lo0), 
                               *reinterpret_cast<const __half2*>(&k1152));
    
    // For unsigned codes (2-6): Apply offset and scale
    const __half2 two = __floats2half2_rn(2.0f, 2.0f);
    const __half2 negc = __floats2half2_rn(kNegC, kNegC);
    const __half2 r0 = __hfma2(u0, two, negc);
    
    return make_uint4(r0, r1, r2, r3);  // 8 FP16 integers in one uint4
}
```

### Tensor Core MMA Operations

**SM_75+ (m16n8k8):**
```cpp
__device__ __forceinline__ void mma16816(float& c0, float& c1, float& c2, float& c3,
                                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    #if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    #elif __CUDA_ARCH__ >= 750
    // Two m16n8k8 operations for k=16
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a2), "r"(a3), "r"(b1));
    #endif
}
```

**Shared Memory Layout for TC:**
```cpp
// Double-buffered staging for weights
uint8_t* stg0 = smem;                    // Stage buffer 0
uint8_t* stg1 = smem + SB;               // Stage buffer 1
__half* Ws = reinterpret_cast<__half*>(smem + 2 * SB);  // Weight tiles
__half* Xh = Ws + kTcM * kTcLd;          // Activation hi parts
__half* Xl = Xh + kTcN * kTcLd;          // Activation lo parts
```

**Async Copy Pipeline:**
```cpp
template <int C>
__device__ __forceinline__ void tc_stage_issue(uint8_t* stage, const uint8_t* wbase, 
                                               int row0, int rows, int nsb, int sb, int tid) {
    for (int i = tid; i < kTcM * NW; i += 128) {
        cp_async4(stage + (r * NW + w) * 4, reinterpret_cast<const void*>(...));
    }
}

// Double buffering with async wait
if (sb + 1 < nsb) {
    tc_stage_issue<C>(nxt, wbase, row0, rows, nsb, sb + 1, tid);
    cp_async_commit();
    cp_async_wait<1>();  // Wait for previous stage
} else {
    cp_async_wait<0>();  // Drain all
}
```

### INT8 Tensor Core Path (STRATA_RTX30_CUDA)

**Purpose:** 4× throughput vs FP16 on Ampere+ (284 TOPS vs 35.5 TFLOPS)

```cpp
__device__ __forceinline__ void mma16832_s8(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
```

## 5. Memory Layout Assumptions

### Blob Structure (q4s_header.hpp)

```cpp
struct alignas(64) Q4sBlobHeader {
    uint32_t magic = kQ4sBlobMagic;      // "Q4S1" = 0x31533451
    uint8_t  gu_code = 0;                // S_K code for W_gu [2*n_ff, n_embd]
    uint8_t  dn_code = 0;                // S_K code for W_dn [n_embd, n_ff]
    uint16_t flags = 0;                  // bit 0: kQ4sFlagHasSxd
    uint32_t dn_off = 0;                 // byte offset of W_dn from body start
    uint32_t body_bytes = 0;             // length of Section 4 slab body
    int32_t  sxd_off = 0;                // offset of fp16 S_xd[n_ff] (or -1 for MTP)
    uint32_t gu_off = 0;                 // offset of W_gu from body start
    uint32_t layer = 0;                  // layer index
    uint32_t expert = 0;                 // expert index
    uint8_t  reserved[224] = {};         // zero-padded to 256 bytes
};
```

**Alignment Requirements:**
- Header: 256 bytes, 64-byte aligned
- Body: 16 KiB aligned (Section 4 slab)
- Superblocks: Contiguous runs of D/256 or I/256 superblocks

### Scratch Buffer Layout

```cpp
// q4s_expert_scratch_bytes returns:
// [gu_scratch: cap_entries * 2 * n_ff floats (256-B aligned)]
// [act_scratch: cap_entries * n_ff floats (256-B aligned)]

size_t q4s_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff) noexcept {
    const size_t gu = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(2 * n_ff) * sizeof(float)) + 255u) & ~size_t(255);
    const size_t act = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(n_ff) * sizeof(float)) + 255u) & ~size_t(255);
    return gu + act;
}
```

### Coalescing Patterns

**Activation Loads:**
```cpp
// Each lane loads 8 consecutive floats via float4
const int xoff = sb * 256 + idx0;  // idx0 = lane * 8
const float4 xa = xp[0];           // 16-byte aligned load
const float4 xb = xp[1];
```

**Weight Loads:**
```cpp
// Superblock payload at offset 6 (after 6-byte header)
const uint8_t* pl = blk + 6;
// Lane loads 8 bytes: ld16_u(pl + 2 * lane) for code 7
```

## 6. Graph Capture Compatibility Requirements

### Design Invariants (from q4s_expert.cu comments)

1. **Zero Register Spills**: STACK == 0, LOCAL == 0 under `tools/check_cuda_spills.py`
   - No runtime-indexed local arrays
   - No `__noinline__` device calls
   - No restrictive minBlocksPerMultiprocessor caps

2. **Zero Host Sync**: No allocations or synchronizations during kernel launch
   - `q4s_init()` called ahead of capture
   - All scratch buffers pre-allocated

3. **100% CUDA/HIP Graph Capturable**: Tested in `q4s_parity.cpp`

### Graph Capture Test Pattern

```cpp
// From q4s_parity.cpp test 3:
cudaGraph_t graph = nullptr;
cudaGraphExec_t exec = nullptr;

CU_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
strata::kernels::q4s_fwht128(d_x, d_xr, n_tok, D, stream);
strata::kernels::q4s_expert_grouped(d_grp_ptr, d_grp_start, d_n_groups, 
                                    d_ent_dst, d_ent_tok, 12, total_entries, 
                                    d_xr, d_scratch, d_out, D, I, stream, 0);
CU_CHECK(cudaStreamEndCapture(stream, &graph));
CU_CHECK(cudaGraphInstantiate(&exec, graph, 0));

// Replay with different inputs
cudaMemsetAsync(d_out, 0, got.size() * sizeof(float), stream);
cudaMemcpyAsync(d_x, hx_b.data(), hx_b.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
cudaGraphLaunch(exec, stream);
```

### Prefill Workspace Management

```cpp
struct Q4sPrefillWork {
    static constexpr int kRingSlots = 64;
    
    // Tile tables (allocated once, reused)
    int32_t* tile_g;
    int32_t* tile_j;
    int32_t* code_ntiles;
    
    // Host-table upload ring (mapped pinned host -> device)
    uint32_t* d_rec;
    uint32_t* h_ring[kRingSlots];
    uint32_t* m_ring[kRingSlots];
    cudaEvent_t ev_ring[kRingSlots];
    
    // Pre-split activation buffers for TC
    __half* xh_gu, *xl_gu;
    float* xs_gu;
    
    // Cached SMEM configuration per (code, dn) pair
    std::atomic<int> smem_set[9][2];
};
```

**Key Requirement:** All allocations happen lazily on first call, never during graph capture.

### Environment Variables for Control

- `STRATA_Q4S_EXACT=1`: Force 0-ULP scalar path (disable TC)
- `STRATA_RTX30_CUDA`: Enable INT8 TC path for Ampere+
- `STRATA_Q4S_I8_TC`: Control INT8 TC usage
- `STRATA_HY4_FLASH_GRAPHS=0`: Disable graph capture

## Performance Characteristics

### Decode Path (q4s_expert_grouped)

- **Latency**: ~10-50 μs per expert group (depends on n_ff, n_embd)
- **Throughput**: 4 entries per warp in parallel
- **Memory Bandwidth**: Weight-bound, reads each superblock once per tile

### Prefill Path (q4s_prefill_grouped)

- **Tensor Core**: Activates when n_entries >= 32 and sm_70+
- **FP16 hi+lo**: Exact integer arithmetic, 0-ULP parity
- **INT8 TC**: 4× throughput on Ampere+ (STRATA_RTX30_CUDA)
- **Fallback**: Scalar tile-grouped for small batches or code 2

### FWHT-128 Overhead

- **Cost**: ~5 μs per 128-element block
- **Amortization**: Applied once per layer before all expert groups
- **Benefit**: Enables efficient quantized GEMM in rotated domain

## Integration Points

### Important Clarification: forward.cu vs Other Files

The file `engine/src/hy4flash_gguf/forward.cu` contains the **Hy4-Flash dense model** implementation with expert residency management, but it does **NOT** directly call Q4S kernels. The Q4S expert kernels are called from:

1. **engine/src/core/mtp.cpp** - Multi-Token Prediction decode path
2. **engine/src/core/verify.cpp** - Verification/decode path  
3. **engine/src/prefill/prefill.cpp** - Prefill path with TC acceleration

The `latent_moe` function in `attention.cu` handles the general MoE routing but uses different kernel paths (MMQ, native_expert_grouped) depending on the expert format.

### MTP (Multi-Token Prediction) - mtp.cpp

```cpp
// Decode path with Q4S experts
strata::kernels::q4s_fwht128(mixed_, q4s_xr_, T, (int) N, cs);
strata::kernels::q4s_expert_grouped(grp_ptr_, grp_start_, grp_counts_, 
                                    hit_dst_, hit_slot_, T * K, T * K, 
                                    q4s_xr_, hit_scratch_, parts_, N, g.n_ff, cs);
```

### Verification - verify.cpp

```cpp
// Check format type and dispatch to Q4S
if (f.gu_type == strata::core::kNativeTypeQ4s && f.d_type == strata::core::kNativeTypeQ4s) {
    strata::kernels::q4s_expert_grouped(gp, gs, gn, p_dst, p_tok, cap, cap,
                                        nat_xr_ + (size_t) tb * N, hit_scratch_, dst_buf,
                                        (int) f.n_embd, (int) f.n_ff, cs, gy);
}
```

### Prefill - prefill.cpp

```cpp
// Batched prefill with host table upload
strata::kernels::q4s_prefill_grouped_host(
    q4g.ptr, q4g.start, nullptr, m.src_dev + q4g.r0,
    q4g.n, nr, (int) T, m.Xr, m.GU, m.H, m.Dm + q4g.r0 * N,
    (int) N, (int) kFF, m.cs, q4g.gu_mask, q4g.dn_mask, /*prep_x=*/false);
```

## Design Decisions Summary

1. **Warp-Level Parallelism**: Each warp handles one output row, 32 lanes process 8 weights each
2. **Shared Memory Codebooks**: E8P and S1.5 tables cached in SMEM for fast lookup
3. **FWHT-128 via Shuffles**: Warp-level butterfly transform, no local memory
4. **Tensor Core FP16 hi+lo**: Exact integer arithmetic preserving 0-ULP parity
5. **Double-Buffered Async Copy**: Overlap weight staging with computation
6. **Graph-Capturable Design**: Zero host sync, pre-allocated workspace, deterministic launches
7. **Multi-Code Dispatch**: Template specialization per S_K code for I-cache efficiency

## 7. S_K DP4A Kernel (sk_cuda.cuh)

### Purpose
The `gemv_s4k_q8_1_kernel` in `engine/include/strata/quant/sk_cuda.cuh` is a **separate, simpler** S4_K GEMV kernel using DP4A instructions for int8 dot products. It's used for specific expert formats (Band 0 Hot experts on RTX 5070/5080/5090) and is NOT part of the main Q4S grouped expert path.

### Kernel Structure

```cpp
__global__ void gemv_s4k_q8_1_kernel(
    const uint8_t* __restrict__ weights,
    const BlockQ8_1_G64_Dev* __restrict__ x,
    float* __restrict__ out,
    int nrows,
    int ncols) {
    
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (row >= nrows) return;

    const int n_sb = ncols / QK_S;  // QK_S = 256 weights per superblock
    const uint8_t* row_ptr = weights + static_cast<size_t>(row) * (n_sb * 134);
    float acc = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * 134;  // 134 bytes per S4_K superblock
        
        // Extract fp16 scale D and sub-scales u[0..3]
        __half D_h;
        memcpy(&D_h, blk, 2);
        const float D = __half2float(D_h);
        const uint8_t* u = blk + 2;
        const uint8_t* pl = blk + 6;  // 128 B = 256 x 4-bit nibbles

        // Each of 32 lanes handles 8 weights = 4 packed bytes
        const int g = lane >> 3;          // sub-group 0..3 (8 lanes per 64-weight sub-group)
        const int in_g = (lane & 7) * 8;  // offset 0,8,...,56 within sub-group
        const int byte_off = (g * 32) + (in_g >> 1);
        
        const BlockQ8_1_G64_Dev& xb = x[s * 4 + g];
        const float eff = D * (static_cast<float>(u[g]) / 255.0f);

        // DP4A: 4 int8 multiply-accumulate per instruction
        int isum = 0;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint8_t b0 = pl[byte_off + 2 * k + 0];
            uint8_t b1 = pl[byte_off + 2 * k + 1];
            int w4 = (int)(b0 & 0x0F) | ((int)(b0 >> 4) << 8) | 
                     ((int)(b1 & 0x0F) << 16) | ((int)(b1 >> 4) << 24);
            int x4;
            memcpy(&x4, xb.qs + in_g + 4 * k, 4);
            isum = dp4a_i8(w4, x4, isum);  // __dp4a on sm_610+
        }
        
        // Warp-reduce across the 8 lanes belonging to sub-group g
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, off);
        }
        
        if ((lane & 7) == 0) {
            acc += eff * (xb.d * static_cast<float>(isum) - 7.5f * xb.s);
        }
    }
    
    // Reduce across the 4 sub-group leaders (lanes 0, 8, 16, 24)
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    
    if (lane == 0) out[row] = acc;
}
```

### Key Differences from Q4S Grouped Kernel

| Aspect | sk_cuda.cuh DP4A | Q4S Grouped (q4s_expert.cu) |
|--------|------------------|----------------------------|
| **Use Case** | Single expert GEMV, Band 0 Hot | Grouped multi-expert decode/verify |
| **Quantization** | S4_K only (4-bit) | All 8 S_K codes (1-8) |
| **Dot Product** | DP4A int8 (sm_610+) | FP32 FMA with decoded weights |
| **Activation Format** | Q8_1 (int8 + scale) | FWHT-128 rotated float32 |
| **Thread Mapping** | 1 warp = 1 row | 1 warp = 1 row, 4 entries per warp |
| **Shared Memory** | None | Codebook tables (512 u32) |
| **Graph Capture** | Not designed for | 100% capturable |

### DP4A Instruction

```cpp
__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);  // Hardware int8 dot product
#else
    // Software fallback: 4x int8 multiply + accumulate
    int res = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int8_t va = static_cast<int8_t>((a >> (8 * i)) & 0xFF);
        int8_t vb = static_cast<int8_t>((b >> (8 * i)) & 0xFF);
        res += static_cast<int>(va) * static_cast<int>(vb);
    }
    return res;
#endif
}
```

### Performance Context

From `tests/quant/sk_cuda_test.cu`:
- **Shape**: 3072 rows × 1536 cols (6 superblocks per row)
- **Bandwidth Benchmark**: 200 iterations, measures GB/s
- **Target**: Blackwell/Ada HBM bandwidth optimization

This kernel is optimized for **memory-bound** GEMV where the weights are the bottleneck, using DP4A to maximize int8 throughput on Ampere+ architectures.

## References

- Strata source: `C:\Users\mcs\strata-src\`
- Main implementation: `engine/src/kernels/cuda/q4s_expert.cu` (2238 lines)
- Parity tests: `engine/src/kernels/q4s_parity.cpp`
- Codec definitions: `engine/src/q4lite/q4_codec.hpp`
- Header format: `engine/include/strata/core/q4s_header.hpp`
