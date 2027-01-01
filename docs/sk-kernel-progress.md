# S_K Kernel Implementation Progress

## Current Status: Phase 1 Complete ✅

**Date**: December 29, 2026  
**Commit**: `4d1bc6e` on main branch

### What's Done

#### rustllama-strata crate enhancements
- **FWHT-128 transform** (`fwht128_inplace()`): Fast Walsh-Hadamard Transform with butterfly passes + normalization by 1/√128
- **SwiGLU activation** (`swiglu()`): SiLU(gate) * up with optional clamping before/after activation
- **S_xd normalization** (`apply_sxd_norm()`): Divide activations by FP16 scale factors
- **Expert forward pass** (`expert_forward()`): Complete 3-stage pipeline:
  1. Gate/up projection (W_gu . x_rot)
  2. Activation + S_xd norm + FWHT transform
  3. Down projection (W_dn . act)

#### Tests passing
- `test_fwht128_identity`: Verifies FWHT(FWHT(x)) ≈ x (self-inverse property)
- `test_swiglu_basic`: Validates SiLU computation and clamping behavior
- `test_sxd_norm`: Confirms division by scale factors works correctly

### Next Steps: Phase 2 - CUDA GPU Kernels

**Goal**: Port Strata's fused decode+matvec CUDA kernels to rustllama-kernels-cuda.

#### Immediate tasks (Day 4)
1. **Audit existing MoE kernel infrastructure** in `crates/rustllama-kernels-cuda/`
   - Review current Q4_K/Q6_K matvec implementations
   - Identify integration points for S_K path
   
2. **Implement S_K decode primitives** in CUDA
   - Warp-level superblock decoder (32 lanes × 8 weights each)
   - Codec-specific bit extraction (S4_K, S8_K priority)
   - Register-based accumulation with subgroup scaling

3. **Fused decode+matvec kernel** (`k_rsl_sk_matvec_s4k`)
   - One warp per output row
   - Inline S_K decoding during dot product accumulation
   - Warp shuffle reductions instead of shared memory atomics

4. **FWHT-128 CUDA kernel**
   - Use `__shfl_xor_sync` for butterfly passes (no local memory)
   - Match Strata's exact algorithm from `q4s_kernel_analysis.md`

5. **Build system integration**
   - Add new .cu files to `build.rs` nvcc invocation
   - Expose C entry points via FFI in `src/lib.rs`

#### Expected performance target
- **RTX 3070 Ti (sm_86)**: ~25-35 tok/s decode (matching Strata)
- Improvement over CPU path: ~2-3× faster due to GPU parallelism

### Reference Documents
- `docs/strata-sk-format-spec.md` — Complete format specification (bit layouts, formulas)
- `q4s_kernel_analysis.md` — Strata's CUDA implementation details  
- `docs/sycl-sk-kernel-audit.md` — Intel SYCL infrastructure assessment
- `docs/sk-kernel-implementation-plan.md` — Full 5-phase roadmap

### Validation Strategy
1. Bit-exact match against Strata's CPU reference (`q4_moe_cpu.cpp`)
2. Parity testing framework: run same weights through both implementations
3. Performance benchmarks on target hardware (NVIDIA, Intel, Apple Silicon)

---

## Remaining Phases Overview

| Phase | Backend | Duration | Status |
|-------|---------|----------|--------|
| 1. CPU SIMD | Baseline | Days 1-3 | ✅ Complete |
| 2. CUDA | NVIDIA GPU | Days 4-7 | 🔜 Next |
| 3. SYCL/XMX | Intel GPU | Days 8-10 | Pending |
| 4. Metal/MLX | Apple Silicon | Days 11-13 | Pending |
| 5. Integration | End-to-end | Day 14+ | Pending |

**Total remaining estimate**: ~11 working days for full implementation across all GPU backends.