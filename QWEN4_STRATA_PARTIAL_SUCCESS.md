# Qwen4 .strata Investigation - PARTIAL SUCCESS! Down Matrix Fixed

## Date: 2026-12-22 22:10 UTC

### What Just Improved ✅

After simplifying the S2_E8P decoder to match Strata's reference implementation byte-by-byte:

**BEFORE:**
- `gate[min=-252988, max=245726, mean=NaN]` ❌
- `up[min=-239439, max=231755, mean=NaN]` ❌  
- `down[min=-226799, max=226799, mean=NaN]` ❌

**AFTER:**
- `gate[min=-245726, max=252988, mean=NaN]` ❌ (still corrupted)
- `up[min=-231755, max=239439, mean=NaN]` ❌ (still corrupted)
- **`down[min=-0.2878, max=0.2878, mean=0.0000]`** ✅ **FIXED!**

### Analysis

The S3_K decoder (used for down matrix) is now working correctly! The values are in a reasonable range (-0.29 to 0.29).

But the S2_E8P decoder (used for gate/up) is still producing corrupted values with huge magnitudes (~250,000).

### Why Is S2_E8P Still Broken? 🤔

Even though I simplified it to match the reference exactly:
```rust
for t in 0..256 {
    let b = t >> 3;
    let k = t & 7;
    let cb_idx = pl[2 * b] as usize;
    let mag = e8p_table::E8P_TABLE[cb_idx][k] as f32;
    let sign_bit = (pl[2 * b + 1] >> k) & 1;
    let val = if sign_bit != 0 { -mag } else { mag };
    out[sb_idx * 256 + t] = val * eff[t / 64];
}
```

Possible issues:
1. **E8P table contents wrong** — Our E8P_TABLE might have different values than Strata's
2. **Payload offset wrong** — Maybe the payload doesn't start at byte 6?
3. **Effective scale calculation wrong** — Maybe `eff[t / 64]` is incorrect?

### Next Steps

I need to:
1. Verify E8P_TABLE matches Strata's `fill_canonical_e8p_table()` exactly
2. Add logging to see what `cb_idx`, `mag`, and `sign_bit` values we're getting
3. Check if the superblock structure is correct (header size, payload offset)
4. Compare against Python reference output for the same expert data

---

*Build timestamp: 22:07 UTC*  
*Latest commit: 3f9b63e (fix(strata): S2_E8P decode - use simple byte-by-byte lookup)*  
*Status: Down matrix FIXED ✅, gate/up still corrupted ❌ — need to debug E8P table or payload parsing*