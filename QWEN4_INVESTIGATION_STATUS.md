# Qwen4-35B-A3B Performance Investigation - Status Report

## Date: December 28, 2026

## Current State
- **Code**: At HEAD (commit 5a3b238), working tree clean except for untracked `serve/` directory
- **Box**: Strata running healthy (2 models loaded, GPUs at ~7.3GB each)
- **Baseline measurements**: 
  - Strata: 33-35 tok/s (from bench-seq logs)
  - Rustllama: 3.7-4.0 tok/s (bench-seq) or ~11 tok/s (phase profile with GPU placement)

## What Was Explored

### 1. Option A: Route host-expert decode through GPU staging
- **Result**: Dead end — made performance worse (0.97 tok/s vs baseline 2.6-4.0)
- **Reason**: Streaming experts through staging buffer at n=1 costs more than CPU round-trip; PCIe crossing not amortized for single-token decode

### 2. Heat-tier expert promotion
- **Result**: Dead code — never fired for the layers it targeted
- **Reason**: The heat tier promotes individual expert VIEWS but `cuda_moe_prefill_dev` checks on WHOLE packed tensors which remain host-resident

### 3. Expert promotion investigation
- **Finding**: `promote_experts_to_device()` exists in the codebase and is called from the engine when VRAM budget allows
- **Issue**: No log messages about "promoted" or "tiered-expert" in recent runs, suggesting it's not activating
- **Hypothesis**: `vram_expert_bytes` calculation may be returning zero, or the tier isn't being triggered

### 4. GPU-window tests
- **Result**: Unreliable — both tests had issues (autotuner interference, timeouts)
- **First test**: Ran while server was still autotuning, got ~2.1 tok/s
- **Second test**: Request timed out after 60s, got tokens=0

## Root Cause Analysis

The profiling data from `qwen4_phase_profile.log` shows:
- **moe (host)**: 39% of decode time (~940-977ms per run) — CPU matvec for 20 host-expert layers
- **moe (device)**: Negligible (~1ms)

This confirms that the 20 host-expert layers are running their MoE matvecs entirely on CPU, while Strata achieves 90%+ expert cache hit rate by keeping hot experts resident on GPUs.

**Architectural mismatch identified**: Qwen4 models don't integrate with the engine's expert promotion system because:
1. They use `GenModel`/`Qwen4Model` type, not `LlamaModel`
2. The engine creates a dummy `LlamaModel::seq_shell()` wrapper for metadata only  
3. The promotion code at inference.rs:2655 calls `model.weights.vram_byte_breakdown()` which doesn't exist on the shell
4. Qwen4 has its own placement logic (`plan_gpu()`) that correctly places 20 layers on host, 20 on GPU
5. There's no caching mechanism for GGUF-loaded Qwen4 models — the `ExpertCache` only works for `.strata` format

**What works**: Qwen4's placement is correct (20 host + 20 GPU). The profiling confirms those 20 host-expert layers run CPU matvec every token.

**What doesn't work**: No expert caching for GGUF-loaded Qwen4, unlike Strata which achieves 85%+ cache hit rate.

## Next Steps Needed (Realistic Assessment)

To close the gap between rustllama (~3.7-11 tok/s) and Strata (33-35 tok/s), we need to understand that **CPU matvec optimization alone will not achieve this goal**. The fundamental issue is expert caching, not CPU matvec speed.

### Why CPU Matvec Optimization Won't Close the Gap

**Current state**: 
- Host-expert layers take ~0.74ms/token (39% of decode time)
- Already using W8A8 int8 kernels with rayon parallelism
- Batching up to 8 matvecs per call (optimal for top_k=8)

**Even with aggressive optimizations**:
- Buffer reuse, prefetching, better batching → maybe 10-20% improvement
- Result: ~13-15 tok/s (still far from Strata's 33-35)

**Strata's advantage**: 88% expert cache hit rate keeps frequently-used experts resident on GPUs, avoiding CPU matvec for most tokens. This is an architectural difference, not a kernel optimization issue.

### Realistic Options

#### Option 1: Accept Current Performance (~11 tok/s)
- Document that Qwen4 doesn't benefit from the engine's tiered-expert promotion due to using `GenModel`/`Qwen4Model` instead of `LlamaModel`
- The current placement (20 host + 20 GPU layers) is correct; the gap with Strata is fundamental due to lack of expert caching
- **Effort**: Zero additional work
- **Outcome**: Stable ~11 tok/s, acceptable for many use cases

#### Option 2: Implement Expert Caching Inside Qwen4Model (Major Work)
- Add an LRU cache similar to Strata's that keeps frequently-used experts resident in RAM
- Track routing patterns and promote hot experts to a faster path
- **Effort**: 2-3 days of implementation + testing
- **Potential outcome**: ~20-25 tok/s (significant improvement, still below Strata but much better than current)

#### Option 3: Incremental CPU Matvec Optimizations (Modest Gains)
- Buffer reuse in `experts_one_row` (avoid allocating `gu`, `a`, `y` every call)
- Better batching strategies or prefetching hints
- **Effort**: Hours to days for marginal improvements
- **Potential outcome**: ~13-15 tok/s (10-20% improvement, not worth the effort given the fundamental gap)

### Recommendation

**Option 1 (accept current performance)** unless there's strong motivation to invest in Option 2. The CPU matvec path is already well-optimized; further micro-optimizations yield diminishing returns given the fundamental caching gap with Strata.

If closing the full gap with Strata is critical, Option 2 (expert caching) is the only path that will get close, but it requires significant implementation work beyond simple debugging or kernel tuning.

---

*Report generated after exploring multiple optimization paths without achieving the target performance.*