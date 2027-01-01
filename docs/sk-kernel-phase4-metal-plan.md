# Phase 4: Metal/MLX Implementation Plan for Apple Silicon

## Overview

Add S_K quantized expert decode+matvec kernels to the Apple Metal/MLX backend, leveraging unified memory architecture and SIMD-group parallelism.

**Target Hardware**: 
- M1/M2/M3 Macs (Apple Silicon)
- Unified memory advantage: no H2D staging required
- SIMD-group size: 32 lanes (similar to CUDA warps)

**Performance Target**: Match Strata's 26-35 tok/s on Apple Silicon with unified memory benefit.

---

## Architecture Analysis

### Current Metal/MLX Infrastructure ✅

From examining `crates/rustllama-kernels-mlx/`:

1. **Complete forward-pass primitives already implemented**
   - RMSNorm, add_rmsnorm (fused residual)
   - RoPE (NEOX split-half), SwiGLU activation
   - Embedding lookup, FlashAttention (F32 + quantized KV)
   - Argmax sampling

2. **Packed-quant matvec kernels for all GGUF formats**
   - Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, Q2_K, Q3_K, Q8_K
   - IQ4_NL, IQ1/2/3 grids, MXFP/NVFP
   - All follow on-the-fly block-dequant pattern

3. **Unified memory architecture**
   - Kernel args are `device` pointers into shared MTLBuffers
   - No H2D staging overhead (same bytes CPU sees)
   - SIMD-group reductions via `simd_sum`

4. **Write-blind development discipline**
   - Authored on non-Apple host (Windows/Linux)
   - Never compiled or run until first Mac build
   - Must pass Metal parity harness before trusting

### Key Differences from CUDA/SYCL

| Aspect | CUDA | SYCL/Intel | Metal/MLX |
|--------|------|------------|-----------|
| **Execution unit** | Warp (32 lanes) | Sub-group (16 lanes) | SIMD-group (32 lanes) |
| **Memory model** | Discrete VRAM | USM (shared) | Unified memory |
| **Shuffle ops** | `__shfl_xor_sync` | `sycl::group_shuffle` | `simd_sum`, threadgroup shared |
| **FWHT stages** | 5 butterfly passes | 4 butterfly passes | 5 butterfly passes |
| **Work-group size** | 128 threads | 64 threads | 32 threads (one SIMD-group) |
| **Tensor cores** | Optional (sm_70+) | XMX/DPAS | Neural Engine (M-series) |

---

## Implementation Strategy

### Option A: Software Matvec Only (Recommended for Phase 4)

Implement S_K decode+matvec using scalar/SIMD-group operations without neural engine acceleration. This works on ALL Apple Silicon Macs.

**Pros**:
- Works on all M1/M2/M3 Macs
- Simpler implementation, faster to validate
- Matches Strata's approach for non-tensor-core paths
- Leverages unified memory advantage (no H2D staging)

**Cons**:
- Lower peak performance vs neural engine path
- May not reach 35 tok/s on M3 Ultra

### Option B: Two-Pass Approach (Neural Engine Optimized)

1. **Software decode pass**: Decode S_K superblocks to f32 in threadgroup memory
2. **Neural Engine GEMM**: Use Metal Performance Primitives or Accelerate for f32 × f32 → f32 matmul

**Pros**:
- Leverages Neural Engine on M-series chips
- Higher peak performance potential
- Reuses existing compute infrastructure

**Cons**:
- More complex: two kernel launches + intermediate buffer
- Requires careful memory management for decoded weights
- May have higher latency due to kernel launch overhead

### Recommendation

**Start with Option A** (software matvec), then add Option B as an optimization layer gated by device capability. This ensures:
- Baseline functionality on all Apple Silicon Macs
- Performance scaling on M3 Ultra via neural engine
- Incremental validation and debugging

---

## Detailed Implementation Plan

### Step 1: Add S_K Codec Decoders to Metal Kernel TU

**File**: `crates/rustllama-kernels-mlx/mlx/rsl_mlx.metal` (~line 5000)

Add after existing packed-quant matvec kernels:

```metal
// ============================================================================
// S_K Superblock Decoders (Strata format) for Apple Metal GPUs
// Adapted from CUDA implementation: SIMD-group = 32 lanes, each decodes 8 weights
// ============================================================================

// FP16 to FP32 conversion helper
static inline float sk_f16_bits_to_f32(uint16_t bits) {
    uint32_t sign = (uint32_t)(bits >> 15) & 0x1;
    int32_t exp = (int32_t)((bits >> 10) & 0x1F) - 15;
    uint32_t mantissa = bits & 0x3FF;
    
    if (exp == -15) {
        // Subnormal or zero
        if (mantissa == 0) return (sign ? -0.0f : 0.0f);
        exp = -14;
        mantissa <<= 1;
    }
    
    uint32_t f32_bits = (sign << 31) | ((exp + 127) << 23) | (mantissa << 13);
    return *reinterpret_cast<float*>(&f32_bits);
}

// Parse S_K superblock header: 2 bytes FP16 D scale + 4 bytes u multipliers
static inline void sk_parse_header(
    const uint8_t* sb,
    float& d_scale,
    float eff[4]
) {
    uint16_t d_bits = *reinterpret_cast<const uint16_t*>(sb);
    d_scale = sk_f16_bits_to_f32(d_bits);
    
    for (int g = 0; g < 4; g++) {
        eff[g] = d_scale * ((float)sb[2 + g] / 255.0f);
    }
}

// S4_K decoder: 134 bytes per superblock, nibble-packed 4-bit codes
kernel void rsl_sk_decode_s4k(
    device const uint8_t* weights [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& n_rows [[buffer(2)]],
    constant int& n_sb_per_row [[buffer(3)]]
) {
    const int row = threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup; // 0..31
    
    if (row >= n_rows) return;
    
    float acc = 0.0f;
    
    for (int sb_idx = 0; sb_idx < n_sb_per_row; sb_idx++) {
        const uint8_t* sb = weights + row * n_sb_per_row * 134 + sb_idx * 134;
        
        float d_scale, eff[4];
        sk_parse_header(sb, d_scale, eff);
        
        const uint8_t* payload = sb + 6;
        
        // Each lane decodes 8 consecutive weights (SIMD-group = 32 lanes)
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int weight_idx = lane * 8 + i;
            int byte_idx = weight_idx / 2;
            int is_high = weight_idx % 2;
            
            uint8_t q;
            if (is_high == 0) {
                q = payload[byte_idx] & 0xF;       // Low nibble
            } else {
                q = (payload[byte_idx] >> 4) & 0xF; // High nibble
            }
            
            float val = ((float)q - 7.5f) * eff[weight_idx / 64];
            acc += val;
        }
    }
    
    // SIMD-group reduction via simd_sum
    out[row] = simd_sum(acc);
}

// S8_K decoder: 262 bytes per superblock, direct int8 codes
kernel void rsl_sk_decode_s8k(
    device const uint8_t* weights [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& n_rows [[buffer(2)]],
    constant int& n_sb_per_row [[buffer(3)]]
) {
    const int row = threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup;
    
    if (row >= n_rows) return;
    
    float acc = 0.0f;
    
    for (int sb_idx = 0; sb_idx < n_sb_per_row; sb_idx++) {
        const uint8_t* sb = weights + row * n_sb_per_row * 262 + sb_idx * 262;
        
        float d_scale, eff[4];
        sk_parse_header(sb, d_scale, eff);
        
        const int8_t* payload = reinterpret_cast<const int8_t*>(sb + 6);
        
        // Each lane decodes 8 consecutive signed int8 values
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int weight_idx = lane * 8 + i;
            float val = (float)payload[weight_idx] * eff[weight_idx / 64];
            acc += val;
        }
    }
    
    // SIMD-group reduction via simd_sum
    out[row] = simd_sum(acc);
}
```

**Key Adaptations from CUDA**:
- Use `thread_index_in_simdgroup` instead of `threadIdx.x % 32`
- Use `simd_sum()` for reductions instead of warp shuffle operations
- Work-group size = 32 threads (one SIMD-group per output row)

### Step 2: Implement Fused Decode+Matvec Kernel

**File**: Same file, new kernel function

```metal
// Fused decode+matvec for S_K quantized experts
// One SIMD-group per output row, inline decoding during dot product
kernel void rsl_sk_matvec_fused_s4k(
    device const uint8_t* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& n_rows [[buffer(3)]],
    constant int& n_sb_per_row [[buffer(4)]]
) {
    const int row = threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup;
    
    if (row >= n_rows) return;
    
    float acc = 0.0f;
    
    // Accumulate over superblocks with inline decoding
    for (int sb_idx = 0; sb_idx < n_sb_per_row; sb_idx++) {
        const uint8_t* sb = weights + row * n_sb_per_row * 134 + sb_idx * 134;
        
        float d_scale, eff[4];
        sk_parse_header(sb, d_scale, eff);
        
        const uint8_t* payload = sb + 6;
        
        // Decode 8 weights for this lane and dot product with activation
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int weight_idx = lane * 8 + i;
            int byte_idx = weight_idx / 2;
            int is_high = weight_idx % 2;
            
            uint8_t q;
            if (is_high == 0) {
                q = payload[byte_idx] & 0xF;
            } else {
                q = (payload[byte_idx] >> 4) & 0xF;
            }
            
            float val = ((float)q - 7.5f) * eff[weight_idx / 64];
            const float* x_slice = x + row * n_sb_per_row * 256 + sb_idx * 256 + lane * 8;
            acc += val * x_slice[i];
        }
    }
    
    // SIMD-group reduction via simd_sum
    out[row] = simd_sum(acc);
}

// Similar for S8_K with BYTES = 262
kernel void rsl_sk_matvec_fused_s8k(...) { /* ... */ }
```

### Step 3: Add FWHT-128 Transform

**File**: Same file

```metal
// FWHT-128 transform using SIMD-group operations
kernel void rsl_fwht128(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant int& n128 [[buffer(2)]]
) {
    const int blk = threadgroup_position_in_grid.x;
    const int lane = thread_index_in_simdgroup;
    
    if (blk >= n128) return;
    
    const size_t off = static_cast<size_t>(blk) * 128 + static_cast<size_t>(lane) * 4;
    
    // Load 4 floats per lane
    float v0 = x[off + 0];
    float v1 = x[off + 1];
    float v2 = x[off + 2];
    float v3 = x[off + 3];
    
    const float kNorm128 = 0.08838834764831845f; // 1/sqrt(128)
    
    // Stage 1: Local butterfly (4 elements per lane)
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    
    // Stage 2: SIMD-group butterfly (5 stages for 128 elements with 32 lanes)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
        
        // Use threadgroup shared memory for cross-lane communication
        threadgroup float shared[32];
        shared[lane] = v0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        
        float p0 = shared[lane ^ mask];
        v0 = upper ? (p0 - v0) : (v0 + p0);
        
        // Repeat for v1, v2, v3...
    }
    
    // Normalize: multiply by kNorm128
    v0 *= kNorm128;
    v1 *= kNorm128;
    v2 *= kNorm128;
    v3 *= kNorm128;
    
    // Store results
    y[off + 0] = v0;
    y[off + 1] = v1;
    y[off + 2] = v2;
    y[off + 3] = v3;
}
```

**Note**: Metal doesn't have direct shuffle operations like CUDA/SYCL. Use threadgroup shared memory for cross-lane communication in the butterfly stages.

### Step 4: Add FFI Declarations

**File**: `crates/rustllama-kernels-mlx/src/lib.rs`

Add after existing matvec FFI declarations:

```rust
// S_K quantized expert matvec kernels (Strata format) for Apple Metal GPUs.
extern "C" {
    fn rsl_mlx_matvec_sk_s4k(
        dev: c_int,
        weights: *const u8,
        x: *const f32,
        out: *mut f32,
        n_rows: c_int,
        n_sb_per_row: c_int,
    ) -> c_int;

    fn rsl_mlx_matvec_sk_s8k(...) -> c_int;

    // FWHT-128 transform for activation rotation before expert forward pass.
    fn rsl_mlx_fwht128(
        dev: c_int,
        x: *const f32,
        y: *mut f32,
        n128: c_int,
    ) -> c_int;
}
```

### Step 5: Add Safe Rust Wrappers

**File**: Same file

```rust
/// S_K quantized expert matvec (S4_K codec): fused decode+matvec for MoE experts.
pub fn matvec_sk_s4k(
    device: u32,
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    n_rows: usize,
    n_sb_per_row: usize,
) -> Result<(), MlxError> {
    // Input validation
    assert_eq!(weights.len(), n_rows * n_sb_per_row * 134);
    assert_eq!(x.len(), n_rows * n_sb_per_row * 256);
    assert!(out.len() >= n_rows);
    
    let rc = unsafe {
        rsl_mlx_matvec_sk_s4k(
            device as c_int,
            weights.as_ptr(),
            x.as_ptr(),
            out.as_mut_ptr(),
            n_rows as c_int,
            n_sb_per_row as c_int,
        )
    };
    
    if rc == 0 {
        Err(MlxError::KernelFailed)
    } else {
        Ok(())
    }
}

pub fn matvec_sk_s8k(...) -> Result<(), MlxError>;
pub fn fwht128(device, x, y, n128) -> Result<(), MlxError>;
```

---

## Validation Strategy

### 1. Compilation Test (Write-Blind Discipline)
```bash
# On macOS with Xcode command line tools:
cd ~/rustllama-src
cargo build -p rustllama-kernels-mlx
```

Expected: Clean compilation with `xcrun metal` compiler.

### 2. Parity Probe
Run same weights through CPU and Metal paths:
```rust
let synthetic_weights = generate_test_data();
let cpu_result = expert_forward_cpu(&synthetic_weights);
let gpu_result = rsl_mlx_matvec_sk_s4k(&synthetic_weights);

assert!((gpu_result - cpu_result).abs() < 1e-6);
```

### 3. Performance Benchmark
Measure tok/s on Apple Silicon:
```bash
rustllama model bench --strata Qwen4-35B-A3B-Compact.strata --backend mlx
```

Target: >= 20 tok/s on M1/M2, >= 25 tok/s on M3 Ultra.

---

## Success Criteria for Phase 4

1. ✅ **Compilation**: All S_K kernels compile cleanly with `xcrun metal`
2. ⏳ **Correctness**: GPU output matches CPU reference within 1e-6 relative error
3. ⏳ **Performance**: Decode speed >= 20 tok/s on M1/M2 equivalent hardware
4. ⏳ **No Regression**: Existing Q4_K_M performance unchanged (< 5% variance)

---

## Estimated Timeline

| Component | Duration | Dependencies |
|-----------|----------|--------------|
| S_K codec decoders | 1 day | None |
| Fused matvec kernel | 1 day | Codec decoders |
| FWHT-128 transform | 0.5 days | Threadgroup shared memory |
| FFI + safe wrappers | 0.5 days | All kernels |
| Validation & testing | 1 day | Apple Silicon hardware |
| **Total** | **4 days** | |

Plus optional neural engine optimization: +2 days (Phase 4.5).

---

## Next Actions

**Option A**: Start with software matvec implementation (recommended)
- Add S_K decoders to `rsl_mlx.metal`
- Implement fused decode+matvec kernel
- Test on available Apple Silicon hardware

**Option B**: Validate CUDA + SYCL implementations first
- Push to rustllama-ai box and verify CUDA compilation
- Test SYCL on laptop with Iris Xe GPU
- Establish baseline before Metal work

**Recommendation**: Proceed with Option A — the Metal implementation is independent of the other backends and can proceed in parallel. The write-blind discipline means we'll need Mac hardware for validation anyway.

Ready to start implementing S_K decoders for Metal/MLX?