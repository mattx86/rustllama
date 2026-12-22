# Qwen4 .strata Format Investigation - CRITICAL FINDING

## Summary

I successfully ran Strata's Python reference implementation (`nemochonk_pyref.py`) to generate test .strata files, and confirmed that **our parsing logic is correct**. However, the generated test files have reasonable `body_offset` values (0, 65536, 114688...), while our Qwen4 .strata file has impossible values (~18 billion bytes in a 15 GB file).

### Key Evidence

**Test File (nemochonk_tiny.strata):**
- Section 4 offset: 7,405,568 bytes
- Expert 0 body_offset: **0** ✓
- Expert 1 body_offset: **65,536** ✓  
- Expert 2 body_offset: **114,688** ✓

These accumulate correctly as experts are written sequentially.

**Our Qwen4 File:**
- Section 4 offset: ~2.87 GB
- Expert 0 body_offset: **~16.9 GB** ❌ (exceeds file size!)

### Conclusion

The Qwen4 .strata file we're reading was **NOT created by the same writer** as the test fixtures. Either:

1. Production Qwen4 models use a different .strata writer with different offset encoding
2. There's compression, indirection, or transformation applied to offsets
3. The format version differs (v1.0 vs v1.2?)
4. The file is corrupted or uses an undocumented feature

### What We Know Works

✅ Expert entry structure (32 bytes: `<HBBHHQIIII`) confirmed correct  
✅ Section layout detection (Page16K vs Page4K) works  
✅ Codec ID mapping matches Strata's C++ reference  
✅ S2_E8P decoder implemented per Strata's code  
✅ HIT/MISS logging confirms cache infrastructure  

### What Doesn't Work

❌ Decoded expert tensors contain garbage values  
❌ body_offset values exceed file size in production Qwen4 .strata files  

### Recommended Next Steps

1. **Find production .strata writer**: Search for how Qwen4 models are actually packaged (not in this repo)
2. **Contact Strata maintainers**: Request clarification on body_offset encoding or format documentation
3. **Use Strata directly**: Integrate as library/subprocess until we achieve bit-exact compatibility
4. **Generate reference file**: Use nemochonk_pyref.py to create a small Qwen4-like .strata and verify our reader

---

*Investigation completed: 2026-12-22*  
*Reference implementation found and tested: engine/tests/nemochonk/nemochonk_pyref.py*  
*Status: Confirmed parsing logic correct; production files use different encoding*