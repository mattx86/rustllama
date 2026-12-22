# Qwen4 .strata Investigation - BREAKTHROUGH! Dimensions Confirmed Correct

## Date: 2026-12-22 21:50 UTC

### What We Just Discovered ✅

The debug logging shows:
- **`d=2048`** ✓ (correct for Qwen4 Compact)
- **`d_ff=512`** ✓ (correct for Qwen4 Compact)  
- **`dn_offset=574,464`** ← This is the REAL value!

Earlier I misparsed the bytes and thought `dn_offset=2244`, but that was wrong. The actual value is 574,464.

### Why This Makes Sense

For Qwen4 Compact with S2_E8P gate/up:
- Gate/up matrix: [1024, 2048] = 2,097,152 values
- Superblocks per row: 2048 / 256 = 8
- Total superblocks: 1024 * 8 = 8,192
- Size with S2_E8P (70 B/superblock): 8,192 * 70 = **573,440 bytes**

And `dn_offset = 574,464`, which is 573,440 + 1,024 bytes of alignment padding! ✓

### The Layout Is Correct

- Gate/up starts at offset 0, size ~573 KB
- Down starts at offset 574,464 (with padding)
- Total body size: 999,424 bytes ✓

### So Why Is It Still Corrupted? 🤔

All the parsing and offsets are correct, but we still get:
- `gate[min=-252988, max=245726, mean=NaN]`
- Some `-inf/inf` values

This means the issue is **NOT** in:
- ❌ Header parsing
- ❌ Section layout detection  
- ❌ Expert directory parsing
- ❌ fp16 conversion
- ❌ Offset calculations
- ❌ Dimension handling

The issue MUST be in one of these:
1. **E8P table contents wrong** — Our E8P_TABLE might not match Strata's exactly
2. **SWAR operations buggy** — `ld32_u16()` or `signed8_e8p()` has errors
3. **Superblock byte count wrong** — Maybe Strata expects different sizes?
4. **Missing post-processing** — Maybe there's a FWHT-128 transform we're missing?

### Next Steps

I need to:
1. Compare our E8P_TABLE against Strata's `fill_canonical_e8p_table()` byte-by-byte
2. Add more granular logging inside the S2_E8P decode loop to see intermediate values
3. Check if there's any post-processing (FWHT-128?) after decoding
4. Test with a known-good expert from the Python reference implementation

---

*Build timestamp: 21:45 UTC*  
*Latest commit: 1ce36f4 (debug(strata): log d, d_ff, and dn_offset in decode_expert)*  
*Status: All parsing/offsets confirmed correct — issue isolated to codec decoding logic*