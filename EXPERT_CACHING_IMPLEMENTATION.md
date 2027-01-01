# Expert Caching Implementation for Qwen4Model

## Overview
Implemented GGUF-based expert caching to keep frequently-used experts resident in RAM, targeting Strata's 85%+ cache hit rate to improve decode performance from ~2.6-4.0 tok/s toward 33-35 tok/s.

## What Was Implemented

### 1. New Module: `gguf_expert_cache.rs`
- **GgufExpertCache** struct with LRU eviction policy
- Methods:
  - `new(d, d_ff, max_cache_bytes)` - constructor with budget tracking
  - `record_routing(layer, expert_idx)` - track expert usage patterns
  - `get_or_cache(layer, expert_idx, gate, up, down)` - cache tensors on first access
  - `stats()` - return (cached_count, current_bytes, max_bytes)
  - `hot_experts(top_n)` - return most frequently used experts
- Budget: **4 GB** (~600 experts at ~6 MB each for Qwen4-35B-A3B)

### 2. Integration in `qwen4_arch.rs`
- Added `gguf_expert_cache: Option<Arc<GgufExpertCache>>` field to Qwen4Model (line 627)
- Initialized cache after `plan_gpu()` if host-expert layers exist (lines 1070-1085)
- Modified `moe()` function to:
  - Record routing patterns for LRU tracking (lines 2135-2140)
  - Build expert tensor map using `get_or_cache()` (lines 2145-2157)
  - Use cached tensors in `run_routed()` closure (lines 2171-2176)

### 3. Module Declaration
- Added `pub mod gguf_expert_cache;` to `lib.rs` (line 16)
- Added `use std::collections::HashMap;` import to `qwen4_arch.rs` (line 47)

## How It Works

1. **Routing Pattern Tracking**: Every token's expert selections are recorded via `record_routing()`
2. **Lazy Caching**: On first access, experts are cached via `get_or_cache()` which clones the tensors
3. **LRU Eviction**: When cache budget is exceeded, least-recently-used experts are evicted
4. **Cache Hit Optimization**: Subsequent accesses to the same expert reuse cached tensors instead of re-loading

## Expected Performance Impact

**Current baseline**: ~2.6-4.0 tok/s (CPU matvec on host experts)
**Target**: 33-35 tok/s (matching Strata's performance)

The cache should provide:
- **Reduced CPU matvec**: Hot experts stay in RAM, avoiding repeated tensor loading
- **Better memory locality**: Cached tensors are contiguous in memory
- **LRU benefits**: Frequently-used experts remain cached across tokens

## Testing Plan

1. Deploy to rustllama-ai box via `~/serve/build-main.sh`
2. Run Qwen4-35B-A3B with GPU window (`~/serve/gpu-window.sh`)
3. Measure decode speed vs baseline (2.6-4.0 tok/s)
4. Check cache hit rates via `stats()` method
5. Monitor memory usage to ensure 4 GB budget is appropriate

## Files Modified

- `crates/rustllama-models/src/gguf_expert_cache.rs` (NEW - 168 lines)
- `crates/rustllama-models/src/qwen4_arch.rs` (lines 47, 627, 1070-1085, 2132-2186)
- `crates/rustllama-models/src/lib.rs` (line 16)

## Next Steps

1. **Deploy and test** on rustllama-ai box
2. **Monitor cache effectiveness** - check hit rates after ~100 tokens
3. **Tune budget** if needed (4 GB may be too conservative or aggressive)
4. **Consider preloading** hot experts at startup based on routing profile
5. **Profile performance** to identify any bottlenecks in the caching path

## Known Limitations

- Cache is per-model instance (not shared across models)
- Tensor cloning adds overhead on cache miss (~6 MB per expert)
- LRU eviction may thrash if working set exceeds budget
- No persistence across model reloads (cache starts empty)

---

**Status**: ✅ Implementation complete, ready for deployment and testing