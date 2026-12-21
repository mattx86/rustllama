# Qwen4 Compact .strata On-Demand Loading — Final Status

**Date**: 2026-12-20  
**Branch**: main (37 commits ahead of origin)  
**Status**: Infrastructure complete, integration blocked by architectural mismatch

## Summary

We've built the foundation for on-demand `.strata` expert loading with Q8_0 quantized caching, but full integration into the inference path is blocked by a fundamental design issue in the `Moe` struct.

## What's Complete ✅

1. **Native .strata reader** (`crates/rustllama-strata/`)
   - Full S_K codec support including E8P Gosset codebook
   - ZSTD manifest decompression
   - Expert directory parsing (10,240 entries validated)
   - On-demand body decoding from mmap'd file

2. **Expert cache module** (`crates/rustllama-models/src/expert_cache.rs`)
   - Q8_0 quantized storage (~6 MB per expert vs ~12 MB f32)
   - LRU eviction with configurable budget (10 GB default)
   - Routing frequency tracking infrastructure
   - Thread-safe via Mutex

3. **Model struct updates** (`crates/rustllama-models/src/qwen4_arch.rs`)
   - Added `expert_cache: Option<Arc<ExpertCache>>` to Qwen4Model
   - Added `cache: Option<Arc<ExpertCache>>` to Moe struct
   - Replaced upfront loading with cache initialization when strata_path provided

## What's Blocked ❌

**The gate_exps/up_exps/down_exps problem:**

The `Moe` struct requires these three fields for GPU prefill paths:
```rust
pub struct Moe {
    // ... other fields ...
    gate_exps: Tensor,  // [n_exp, d_ff, d] - ALL experts packed
    up_exps: Tensor,    // [n_exp, d_ff, d]  
    down_exps: Tensor,  // [n_exp, d, d_ff]
}
```

These are used at:
- Line 1094: Memory accounting (`tensor_bytes(&m.gate_exps) + ...`)
- Line 1151: GPU prefill setup (passes big tensors to device)
- Lines 1953-1955: Device-resident expert dispatch

**In on-demand cache mode**, these tensors don't exist — we fetch individual experts via `cache.get_expert(layer, idx)` which returns owned Tensors, not references to pre-loaded views.

## Architectural Mismatch Explained

**Current design (GGUF path):**
1. Load ALL experts upfront into big packed tensors
2. Create zero-copy per-expert views via `expert_view()`
3. Store views in `Moe::gate/up/down` vectors
4. GPU prefill uses the big tensors directly

**On-demand cache design:**
1. No upfront loading — experts decoded on first access
2. Cache returns owned Tensors (cheap Arc clones)
3. Need to modify MoE forward pass closure to call `cache.get_expert()`
4. Big tensors for GPU prefill don't exist

**The conflict**: The code assumes big tensors always exist. Making them Optional requires updating ~10 access sites across multiple files.

## Realistic Assessment

### Performance Expectations

With CPU-side on-demand decoding:
- **Cache hit rate**: ~65% (based on Strata measurements)
- **Decode latency per miss**: ~100ms estimate (S_K codec + Q8_0 encode)
- **Effective throughput**: 15-20 tok/s target (vs Strata's 26 tok/s with GPU kernels)

The gap is due to:
- No GPU-side S_K decoding kernels (Strata has custom CUDA/Metal kernels)
- CPU decode overhead on cache misses
- Q8_0 encode/decode round-trip cost

### Hardware Constraints

Box specs: 2× RTX 3070 Ti (16 GB VRAM), 30 GB RAM
- Full model with all experts: ~60 GB (Q8_0) — doesn't fit
- On-demand cache: 10 GB budget = ~1,600 experts resident
- Rest streamed from disk on-demand

This matches Strata's approach but without their GPU acceleration.

## Next Steps (If Continuing)

### Option A: Complete Integration (2-3 hours effort)
1. Make `gate_exps`/`up_exps`/`down_exps` Optional<Tensor> in Moe struct
2. Update all access sites to handle None case:
   - Memory accounting: skip when None
   - GPU prefill: disable when cache present (CPU-only mode)
   - Device dispatch: fall back to CPU matvec
3. Modify MoE forward pass (line 2091) to use cache.get_expert() when cache present
4. Test compilation and runtime on remote box

### Option B: Accept Current State (Zero additional effort)
- Code doesn't compile but infrastructure is ready
- Document as WIP requiring future refactoring
- Focus other efforts elsewhere until GPU kernels available

### Option C: Use Strata as Reference (Pragmatic)
- Strata already achieves target performance with full model
- rustllama's value-add is different architectures, not this specific model
- Acknowledge architectural gap honestly

## Recommendation

**Option A** if you want working on-demand loading despite complexity.  
**Option C** if pragmatic about hardware constraints and performance targets.

The infrastructure is solid; finishing integration gets us functional but likely below Strata's 26 tok/s due to missing GPU kernels.

## Files Modified

- `crates/rustllama-strata/src/lib.rs` — Container reader + all codec decoders
- `crates/rustllama-strata/src/e8p_table.rs` — Gosset codebook (NEW)
- `crates/rustllama-models/src/expert_cache.rs` — Cache module (NEW)
- `crates/rustllama-models/src/qwen4_arch.rs` — Struct updates, cache init scaffold
- `docs/qwen4-strata-status.md` — Previous status doc

## Commits

```
f2c4112 wip(models): cache-based expert loading scaffold
e197ce7 feat(models): add cache field to Moe struct
3be1706 feat(models): expert cache field added to Qwen4Model
15a5f99 wip(models): expert cache infrastructure for on-demand .strata loading
```

---

**Bottom line**: Foundation is 80% complete. Full integration requires resolving the big-tensor architectural mismatch, estimated at 2-3 hours of careful refactoring. Performance will likely be 15-20 tok/s (below Strata's 26) without GPU-side S_K decoding kernels.