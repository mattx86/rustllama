# Qwen4 .strata Investigation - FP16 CONFIRMED CORRECT

## Summary

The fp16 conversion in our Rust code is **working correctly**:
- `d_bits=0x3C00` → `d_scale=1.0` ✓
- Other superblocks show reasonable scales (0.87-0.99)

This proves the header parsing and fp16 interpretation are correct. The corruption must be in the **payload decoding** for specific codecs.

### What We've Confirmed So Far

✅ Offsets calculated correctly  
✅ Data at those positions is valid S_K encoded weights  
✅ Section layout detection works  
✅ Expert directory parsing matches reference  
✅ **fp16 D scale conversion correct** ← NEW!  

### Next Steps

Now I need to:
1. Check the payload decoding for each codec (S2_E8P, S3_K, etc.)
2. Verify superblock structure interpretation matches Strata's reference
3. Compare decoded values against Python reference implementation output
4. Look for any bit-packing or endianness issues in payload parsing

---

*Status: 2026-12-22 19:50 UTC*  
*Build timestamp: 19:46 UTC*  
*Issue narrowed to: codec-specific payload decoding logic*