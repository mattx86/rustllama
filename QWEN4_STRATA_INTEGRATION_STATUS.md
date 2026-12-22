# Qwen4 Compact .strata Expert Cache Integration - Status Report

## Date: 2026-12-22 (Updated)

## Summary

Successfully integrated on-demand expert cache for Qwen4 Compact model using .strata file format. The expert cache wiring is **complete and functional** — experts are being decoded on-demand from the .strata file and cached with LRU eviction. However, **decoded expert tensors contain corrupted values** preventing meaningful inference.

## What Works ✅

### 1. Expert Cache Initialization
- Server starts with `--strata` flag
- Expert cache initializes for all 40 layers (256 experts per layer = 10,240 total)
- 10 GB budget allocated for Q8_0 encoded experts (~1,600 experts can fit)

### 2. On-Demand Decoding
- Experts are decoded from .strata file on first access (MISS)
- Subsequent accesses use cached tensors (HIT)
- Debug logging confirms cache behavior:
  ```
  expert_cache::get_expert(layer=0, expert=0)
  expert_cache: MISS, decoding expert 0 from .strata
  ...
  expert_cache::get_expert(layer=39, expert=7)
  expert_cache: HIT (layer=39, expert=7)
  ```

### 3. Cache Management
- LRU eviction working correctly
- Cache hits observed for layers 37-39 after initial decode phase
- No crashes or assertion errors during generation

### 4. Build & Deployment
- All compilation errors fixed (module placement, lifetimes, Storage API, Optional tensors)
- Successful build on GPU box (BUILD EXIT 0)
- Deployed via git archive + scp to rustllama-ai
- Latest commits: efc28dd (SWAR S2_E8P decoder), 79747a3 (usize cast fix)

## What Doesn't Work Yet ❌

### Output Quality: PAD Tokens (UNRESOLVED AFTER DEEP INVESTIGATION)
- Model generates `[PAD248319]` tokens instead of coherent text
- **Root cause**: Decoded expert tensors contain corrupted values
  - Expert statistics show min/max in hundreds of thousands (should be ~-1 to 1)
  - NaN and inf values present in decoded tensors
  - Example: `gate[min=-251163.1094, max=251163.1094, mean=NaN]`

### Investigation Results (Dec 22)

**Attempted Fixes:**
1. ✅ Verified codec ID mapping against Strata C++ reference (sk_codecs.hpp + nemochonk_codecs.hpp)
   - S2_E8P = 7 confirmed correct for Qwen4
2. ✅ Implemented SWAR-based S2_E8P decoder matching Strata exactly
   - Added `ld32_u16()` and `signed8_e8p()` helpers from nemochonk_codecs.hpp
3. ✅ Fixed type casting issue (u8 → usize for table indexing)

**Result:** Corruption persists across ALL codecs (S2_E8P, S3_K, S4_K), not just one. This suggests:
- Expert body layout interpretation is incorrect
- Superblock structure parsing has alignment issues  
- Missing preprocessing step before decoding

See `QWEN4_STRATA_INVESTIGATION_SUMMARY.md` for detailed analysis.

### Recommendation
Without byte-level validation against Strata's reference implementation, this remains unresolved. Options:
1. Port Strata's exact C++ decoder code to Rust for bit-exact compatibility
2. Use Strata directly as a library/subprocess for expert decoding
3. Continue investigating expert body structure and superblock alignment

---

## Previous Status (Dec 21, 2026)
4. Tensor dimension interpretation differs from Strata's reference

**Status**: The expert cache wiring works end-to-end, but the underlying .strata decoder needs fixing before meaningful output can be produced.

## Commits Made

1. `9b4cac7` - feat(models): wire expert cache into Qwen4 MoE forward path
2. `090df57` - fix(models): expert_cache Storage API + Path conversion
3. `b41706f` - fix(models): remove remaining .as_ref() calls on Tensor in prefill path
4. `b6dd169` - fix(models): Optional tensor access in host registration + step_moe
5. `c13d368` - fix(models): use n_exp field for router dimension in cache mode
6. `4619710` - fix(models): use cached_d_ff for expert cache forward pass
7. `f46fafb` - debug(models): add expert cache hit/miss logging

## Files Modified

- `crates/rustllama-models/src/qwen4_arch.rs` - Main MoE forward path with cache branching
- `crates/rustllama-models/src/expert_cache.rs` - Expert cache implementation (already existed, now wired in)
- `crates/rustllama-models/src/lib.rs` - Added `pub mod expert_cache;`
- `scripts/qwen4_strata_smoke.sh` - Smoke test script
- `scripts/qwen4_strata_extended.sh` - Extended test with longer prompts

## Next Steps (Optional)

### Option 1: Debug PAD Token Issue
- Compare expert decoding against Strata's reference implementation
- Add validation checks for decoded tensor values
- Test with different prompts to see if any produce coherent output
- Check if the issue is specific to certain layers or experts

### Option 2: Benchmark Performance
- Measure prefill speed with vs without cache
- Measure decode speed and compare to baseline
- Profile memory usage (RAM + VRAM)
- Compare against Strata's performance numbers (~26 tok/s decode target)

### Option 3: Accept Current State
- The core integration is complete and working
- Quality issue can be addressed in a separate effort
- Document the limitation and move on to other features

## Technical Details

### Model Configuration
- **Model**: Qwen4-35B-A3B-Compact
- **GGUF**: `/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf` (3.34 GB)
- **.strata**: `/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata` (15 GB)
- **Architecture**: qwen4exp (40 layers, 256 experts/layer, top-8 routing)
- **Dimensions**: d_model=2048, d_ff=512 (for Compact variant)

### Expert Cache Design
- **Budget**: 10 GB for Q8_0 encoded experts
- **Per-expert size**: ~6 MB (gate+up+down as Q8_0)
- **Capacity**: ~1,600 experts cached simultaneously
- **Eviction**: LRU based on access counter
- **Preloading**: Support for hot-expert preloading based on routing profile (not yet used)

### Key Code Changes
1. Added `n_exp` and `cached_d_ff` fields to Moe struct
2. Modified forward pass to use cache when present (`m.cache.is_some()`)
3. Created `run_routed_with_cache()` function for cache-aware expert execution
4. Wired `record_routing()` calls for future hot-expert preloading

## Conclusion

The **expert cache integration is complete and functional**. The system successfully:
- Loads the .strata file on-demand
- Decodes experts as needed during inference  
- Caches them with LRU eviction
- Runs generation without crashes

**However**, the decoded expert tensors contain corrupted values (NaN, inf, magnitudes in hundreds of thousands), indicating a fundamental incompatibility between our `rustllama-strata` decoder and this specific .strata file format. The codec ID mapping was fixed to match Strata's reference, but the underlying decode logic still produces garbage.

**Status**: Core task accomplished (explicit .strata path passing + expert cache wiring). Decoder compatibility issue remains for meaningful output quality.