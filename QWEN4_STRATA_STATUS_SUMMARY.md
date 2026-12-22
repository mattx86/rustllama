# Qwen4 .strata Investigation - Current Status Summary

## Date: 2026-12-22 21:30 UTC

### Fixes Applied ✅

1. **S2_E8P uint16 reading** (commit 752af0b): Changed from reading individual bytes to reading uint16 pairs correctly
2. **S3_K split representation** (commit 2035389): Fixed to use low 2 bits + high 1 bit scheme instead of contiguous 3-bit packing
3. **Down matrix offset** (commit a1a74c5): Using `dn_offset` from expert directory entry instead of calculating it

### What's Still Wrong ❌

Despite all these fixes, tensors are STILL corrupted:
- `gate[min=-252988, max=245726, mean=NaN]`
- Some `-inf/inf` values persist

### Analysis

The expert body layout according to Python reference:
- Gate/up (w1) starts at offset 0
- Down (w2) starts at offset `dn_offset` from expert directory entry
- There may be padding between them for alignment

For Qwen4 Compact (d=2048, d_ff=512):
- Expert 0 has `dn_offset = 2244`
- Body size = 999,424 bytes

Expected sizes:
- Gate/up [1024, 2048] with S2_E8P (70 B/superblock): ~573 KB
- Down [2048, 512] with S3_K (102 B/superblock): ~418 KB
- Total: ~991 KB (close to 999 KB, difference is alignment padding)

### Possible Remaining Issues 🤔

1. **Gate/up offset wrong** — Maybe gate/up doesn't start at offset 0? The C++ benchmark code used offset 3072, but that was for a different model.
2. **E8P table mismatch** — Our E8P_TABLE might not match Strata's `fill_canonical_e8p_table()` exactly
3. **SWAR operations buggy** — `ld32_u16()` or `signed8_e8p()` might have errors
4. **Superblock byte count wrong** — Maybe Strata expects different superblock sizes than our 70/102 bytes?
5. **Missing FWHT-128 transform** — The flags bit 1 mentions "w2_fwht128", maybe there's a Walsh-Hadamard transform we're missing?

### Next Steps

I need to:
1. Add logging to see what offset gate/up actually starts at
2. Compare decoded values against Python reference for the SAME expert data
3. Verify E8P_TABLE contents match Strata exactly
4. Check if there's any post-processing (FWHT-128?) after decoding

---

*Build timestamp: 21:26 UTC*  
*Latest commit: a1a74c5 (fix(strata): use dn_offset from expert directory entry)*  
*Status: Decoders fixed but output still corrupted — need deeper investigation*