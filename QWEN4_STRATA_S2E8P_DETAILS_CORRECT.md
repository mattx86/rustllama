# Qwen4 .strata Investigation - S2_E8P Decode Details Look Correct!

## Date: 2026-12-22 22:30 UTC

### What The Debug Logging Shows ✅

For expert 0, superblock 0:
- `cb_idx=100` (codebook index)
- E8P_TABLE[100] = `[0, 0, 2, 2, 0, 0, 2, 2]` ✓ (matches expected!)
- Magnitudes are 0 or 2 ✓ (reasonable for E8P)
- Sign bits look correct ✓
- Effective scales: `eff=[0.33, 0.23, 0.18, 0.24]` ✓ (all < 1, reasonable)

### The Mystery 🤔

If `val=2` and `eff=0.33`, the output should be `2 * 0.33 = 0.66`.

But we're seeing:
- `gate[min=-245726, max=252988]` ❌ (HUGE values!)

This doesn't make sense! With reasonable magnitudes (0 or 2) and reasonable scales (< 1), the outputs should be small.

### Possible Explanations 🔍

1. **Wrong superblock being decoded** — Maybe we're decoding a different superblock than sb_idx=0?
2. **Output buffer corruption** — Maybe something else is writing to the output array?
3. **Effective scale calculation wrong elsewhere** — Maybe other superblocks have huge eff values?
4. **Integer overflow or NaN propagation** — Some intermediate calculation overflowing?

### Next Steps

I need to:
1. Check what `eff` values OTHER superblocks have (maybe some are huge?)
2. Add logging to see the FINAL output values for a few positions
3. Verify we're actually writing to the correct positions in `out[]`
4. Check if there's any post-processing that could amplify values

---

*Build timestamp: 22:27 UTC*  
*Latest commit: 31b8c3d (debug(strata): log S2_E8P decode details for first 8 weights)*  
*Status: E8P table lookups correct, scales reasonable — but output still corrupted. Need to trace where the huge values come from.*