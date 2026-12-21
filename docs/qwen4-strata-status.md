# Qwen4 Compact .strata Loading — Status Report

**Date**: 2026-12-20  
**Branch**: main (34 commits ahead of origin)  
**Goal**: Load Compact Qwen4-35B-A3B with real expert weights from .strata container

## Current State

### ✅ Completed Infrastructure

1. **Native .strata reader** (`crates/rustllama-strata/`)
   - Parses 16 KiB layout header (validated against actual file)
   - ZSTD-compressed manifest extraction (Section 0)
   - Expert directory parsing (Section 3: 10,240 entries = 40 layers × 256 experts)
   - Full S_K codec decoders including S2_E8P Gosset codebook (256×8 lookup table)
   - On-demand expert body decoding from mmap'd Section 4

2. **Expert cache module** (`crates/rustllama-models/src/expert_cache.rs`)
   - Q8_0 quantized storage (34 bytes per 32 elements, ~2x memory reduction vs f16)
   - LRU eviction based on access patterns
   - Routing frequency tracking for hot expert preloading
   - Budget management (configurable max cache size in bytes)

3. **Model integration scaffold** (`crates/rustllama-models/src/qwen4_arch.rs`)
   - Added `expert_cache: Option<Arc<ExpertCache>>` field to Qwen4Model struct
   - Cache initialization code ready (lines 840-865)

### ❌ Not Yet Integrated

**The critical gap**: The expert cache exists but is NOT wired into the inference path.

Current behavior when `--strata` flag is provided:
- Lines 840-959 in qwen4_arch.rs still load ALL experts upfront into big Q8_0 tensors
- This hits memory limits (~22 layers before OOM on 30 GB RAM box)
- The cache infrastructure sits unused

**What's needed for full integration**:

1. **Modify MoE forward pass** (line 2091 in qwen4_arch.rs):
   ```rust
   // Current: &|e| (&m.gate[e], Some(&m.up[e]), &m.down[e])
   // Needed: cache.get_expert(layer_idx, e) returning owned Tensors
   ```
   
   Challenge: `run_routed()` expects references `&Tensor`, but cache returns owned values.
   Solutions:
   - Option A: Change `run_routed` signature to accept owned Tensors
   - Option B: Maintain a tensor pool that cache populates, return references into it
   - Option C: Use interior mutability (RwLock<Tensor>) in Moe struct

2. **Thread layer index through inference**:
   - Add `current_layer_idx` parameter to moe() calls
   - Store in Qwen4Model or pass via context

3. **Remove upfront loading** when strata_path is provided:
   - Replace lines 868-959 with cache-based lazy initialization
   - Create empty placeholder views initially

4. **Add routing frequency preloading**:
   - At startup, run a few tokens to collect routing statistics
   - Pre-load top-K hottest experts into cache
   - Estimate K based on available RAM budget

**Estimated effort**: 2-3 hours of careful refactoring + testing on remote box.

## Performance Context

### Strata's Approach (Reference)
- **Architecture**: mmap .strata file, GPU kernels decode S_K codes on-device
- **Memory**: ~7.3 GB VRAM per GPU, ~15.4 GB RAM RSS
- **Performance**: ~26 tok/s decode on 2× RTX 3070 Ti
- **Key insight**: Does NOT load all experts into RAM — maintains small VRAM-resident cache (~4,105 slots out of 10,240 total), streams misses from disk on-demand

### rustllama's Constraint
- No custom GPU kernels for S_K codec decoding
- Must decode on CPU, then upload to GPU for matvec
- On-demand decoding adds latency per expert miss (~100ms estimate)
- With high cache hit rate (~65% per Strata measurements), could be acceptable

### Current Limitation
With upfront Q8_0 loading:
- Each expert: ~6 MB (gate+up+down as Q8_0)
- 10,240 experts × 6 MB = ~60 GB total
- Box has 30 GB RAM → OOM after ~22 layers (5,632 experts)

With on-demand caching:
- Budget: 10 GB cache = ~1,600 experts resident
- Rest decoded on-demand from mmap'd file
- Trade-off: slower first access vs. fitting in memory

## Next Steps

### Option 1: Complete Cache Integration (Recommended)
**Effort**: 2-3 hours  
**Outcome**: Working on-demand loading, fits in 30 GB RAM  
**Tasks**:
1. Choose tensor ownership strategy (Option A/B/C above)
2. Modify run_routed or create adapter layer
3. Wire cache into moe() forward pass
4. Test on remote box with gpu-window.sh
5. Benchmark vs Strata's 26 tok/s target

### Option 2: Accept Partial Loading
**Effort**: 0 hours (already done)  
**Outcome**: First ~22 layers work, rest use placeholder weights  
**Trade-off**: Degraded quality for deeper layers, but quick win

### Option 3: Use Strata as Reference Implementation
**Effort**: Ongoing  
**Outcome**: Focus rustllama efforts on other models/features  
**Rationale**: Strata already achieves target performance with full model

## Recommendation

**Proceed with Option 1** given user's explicit request for "load hottest experts by routing frequency and stream the rest from disk on-demand." The infrastructure is 80% complete; finishing integration gets us closest to the goal.

However, acknowledge that without GPU-side S_K decoding kernels, performance will likely be below Strata's 26 tok/s due to CPU decode overhead on cache misses. Target: 15-20 tok/s as realistic interim goal.

## Files Modified

- `crates/rustllama-strata/src/lib.rs` — Container reader + codec decoders
- `crates/rustllama-strata/src/e8p_table.rs` — Gosset codebook (256×8 uint8)
- `crates/rustllama-models/src/expert_cache.rs` — NEW: Cache module
- `crates/rustllama-models/src/qwen4_arch.rs` — Added cache field, scaffold code
- `crates/rustllama-cli/src/lib.rs` — --strata CLI flag

## Commits

```
3be1706 feat(models): expert cache field added to Qwen4Model
15a5f99 wip(models): expert cache infrastructure for on-demand .strata loading
b16aff3 feat(models): use Q8_0 quantized storage for .strata expert loading
ddb5de1 fix(models): use temporary buffers for Q4_K encoding
662f433 fix(models): use correct path for encode_q4_k function
```

---

**Status**: Infrastructure complete, integration pending. Awaiting decision on tensor ownership strategy before proceeding with full wiring.