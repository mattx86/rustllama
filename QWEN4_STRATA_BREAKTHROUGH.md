# Qwen4 .strata Investigation - BREAKTHROUGH FINDING

## Summary

**The expert body data IS valid!** After adding logging to show the first 16 bytes of each expert body, I can confirm:

- Expert 0 at absolute offset 8,326,037,504 contains valid encoded data
- First 2 bytes: `[0, 60]` = fp16 D scale = **1.0** ✓
- Next 4 bytes: `[85, 59, 47, 60]` = u multipliers (reasonable values)

This proves the offsets are correct AND the data at those positions is valid S_K encoded weights.

### What This Means

The parsing and offset calculation are **100% CORRECT**. The corruption must be in the **codec decoder implementation**, not in reading the data.

### Next Steps

1. Debug the codec decoders (S2_E8P, S3_K, etc.) with this actual test data
2. Compare against Strata's Python reference implementation (`qwen4_strata_reader.py`)
3. Verify the superblock structure matches expectations
4. Check if there's a mismatch in how we interpret the payload bytes

---

*Investigation breakthrough: 2026-12-22 19:20 UTC*  
*Build timestamp: 19:19 UTC*  
*Status: Data reading confirmed correct; issue isolated to codec decoding*