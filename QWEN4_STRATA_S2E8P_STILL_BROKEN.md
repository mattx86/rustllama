# Qwen4 .strata Investigation - S2_E8P Fix Applied But Still Corrupted

## Current Status (2026-12-22 20:45 UTC)

### What We Fixed ✅

1. **S2_E8P uint16 reading**: Changed from reading individual bytes to reading uint16 pairs correctly
   - Before: `idx8 = pl[2*b]`, `sgn8 = pl[2*b+1]`
   - After: `cw = u16::from_le_bytes([pl[2*b], pl[2*b+1]])`, then extract low/high bytes

### What's Still Wrong ❌

Despite the fix, tensors are STILL corrupted:
- `gate[min=-252988, max=245726, mean=NaN]`
- Some `-inf/inf` values persist

### Analysis

The output indexing looks correct:
- Python writes 256 values per superblock (32 codebook entries × 8 weights each)
- Our Rust also writes 256 values (32 iterations × 8 values each via q_lo/q_hi)

**Possible remaining issues:**
1. **E8P table contents wrong** — maybe our E8P_TABLE doesn't match Strata's `fill_canonical_e8p_table()`?
2. **SWAR operations buggy** — maybe `ld32_u16()` or `signed8_e8p()` has an error?
3. **Different codec also broken** — expert 0 uses S2_E8P (gu) AND S3_K (dn), so maybe S3_K is also wrong?
4. **Superblock byte count mismatch** — maybe Strata expects different superblock size than our 70 bytes?

### Next Steps

I need to:
1. Verify E8P_TABLE matches Strata's reference implementation exactly
2. Check if S3_K decoder has similar issues
3. Compare decoded values against Python reference for the SAME expert data
4. Add more granular logging inside the decode loops

---

*Build timestamp: 20:40 UTC*  
*Latest commit: 752af0b (fix(strata): S2_E8P decode - read uint16 pairs correctly)*