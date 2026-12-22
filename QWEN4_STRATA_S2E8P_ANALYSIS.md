# Qwen4 .strata Investigation - S2_E8P Payload Analysis

## Current Status (2026-12-22 20:17 UTC)

### What We've Confirmed ✅

1. **fp16 D scale conversion correct**: `d_bits=0x3C00` → `d_scale=1.0` ✓
2. **Effective scales reasonable**: `[0.33, 0.23, 0.18, 0.24]` for sb_idx=0
3. **Payload bytes look valid**: First superblock payload starts with `[100, 59, 188, 60, ...]`

### The Mystery 🤔

Despite all the parsing being correct, we still get corrupted values:
- `gate[min=-222885, max=222885, mean=NaN]`
- Some `-inf/inf` values

This suggests the issue is NOT in:
- ❌ Header parsing
- ❌ Section layout detection  
- ❌ Expert directory parsing
- ❌ fp16 conversion
- ❌ Effective scale calculation

The issue MUST be in one of these:
1. **Superblock structure interpretation** — maybe the payload offset or size is wrong?
2. **E8P table lookup** — maybe we're using the wrong E8P_TABLE?
3. **SWAR operations** — maybe `ld32_u16()` or `signed8_e8p()` has a bug?
4. **Output indexing** — maybe we're writing to the wrong positions in `out[]`?

### Next Steps

I need to:
1. Compare against Python reference implementation's decode output for the SAME expert
2. Check if the superblock byte count (70) matches what Strata expects
3. Verify the E8P table contents match Strata's `fill_canonical_e8p_table()`
4. Add more granular logging inside the S2_E8P decode loop to see intermediate values

---

*Build timestamp: 20:16 UTC*  
*Latest commit: 7845d86 (debug(strata): log S2_E8P payload bytes and effective scales)*