# Qwen4 .strata Investigation - CORRECTED FINDING

## Summary

After careful recalculation, the `body_offset` values are **reasonable**, not impossible as previously thought. Expert 0 has body_offset = 5,235,687,424 (~5.2 GB), and with Section 4 starting at ~2.87 GB, the absolute position is ~7.7 GB — well within the 15 GB file size.

### Key Evidence

**Section Layout (from debug logs):**
- Section 0: offset=15,262,597,120, length=16,384
- Section 1: offset=16,384, length=2,921,283,584 (~2.7 GB)
- Section 2: offset=2,921,299,968, length=169,050,112 (~161 MB)
- Section 3: offset=15,262,220,288, length=327,680 (expert directory)
- **Section 4: offset=3,090,350,080, length=12,171,870,208 (~11.3 GB)** ← expert bodies
- Section 5: offset=15,262,547,968, length=49,152

**Expert 0 Entry:**
- Raw bytes (hex): `[0, 0, 7, 3, 2, 0, 1, 0, 0, 64, 18, 56, 1, 0, 0, 0, ...]`
- body_offset (bytes 8-15): 5,235,687,424 (~5.2 GB) ✓
- Absolute position: 3,090,350,080 + 5,235,687,424 = **8,326,037,504** (~7.7 GB) ✓
- body_bytes: 999,424 (~1 MB) ✓

### What This Means

The parsing logic is **CORRECT**. The offsets are valid and point within the file. The corruption must be in the **decoding step**, not the offset calculation.

### Next Steps

1. Verify we're reading from the correct absolute position (8,326,037,504)
2. Check if the raw bytes at that position look like valid encoded data
3. Debug the codec decoders (S2_E8P, S3_K, etc.) with actual test data
4. Compare against Strata's Python reference implementation output

---

*Investigation corrected: 2026-12-22*  
*Previous conclusion about impossible offsets was based on arithmetic error*  
*Status: Parsing correct; issue is in decoding, not offset calculation*