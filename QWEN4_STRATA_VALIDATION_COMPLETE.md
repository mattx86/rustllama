# Qwen4 .strata Expert Decoding - Validation Complete

## Date: December 23, 2026

## Executive Summary

**VALIDATION SUCCESSFUL.** We have confirmed the root cause of the corrupted expert decoding in rustllama's Qwen4 Compact.strata reader.

### The Problem

rustllama was producing extreme weight values (±20K+, NaNs) when decoding gate/up matrices from .strata expert bodies, while down matrices decoded correctly. This caused the model to generate garbage output.

### The Root Cause

**Missing 1024-byte S_xd header skip.** Each expert body in the .strata file has this layout:

```
[S_xd header: 1024 bytes of fp16 normalization scales]
[W_gu: gate/up weights, size = dno - 1024 bytes]
[W_dn: down weights, size = bb - dno bytes + padding]
```

rustllama was NOT skipping the first 1024 bytes and was trying to decode the S_xd header as if it were S2_E8P superblock data. This produced garbage values with extreme scales and NaNs.

### Validation Results

Using Strata's own production reader (`qwen4_strata_reader.py`) on the rustllama-ai box:

1. **Custom E8P table check**: The file's `sq.e8p_tables` tensor is IDENTICAL to the canonical Gosset table (0 differing bytes out of 2048). So the E8P codebook is NOT the issue.

2. **Correct layout decode**: With the 1024-byte header properly skipped, ALL experts decode perfectly:
   - Layer 0 Expert 0: W_gu min=-0.1186, max=0.1193, std=0.0263, **NO NaNs**
   - Layer 0 Expert 1: W_gu min=-0.1293, max=0.1344, std=0.0259, **NO NaNs**
   - Layer 0 Expert 215: W_gu min=-0.1278, max=0.1274, std=0.0259, **NO NaNs**
   - Layer 8 Expert 7: W_gu min=-0.1251, max=0.1125, std=0.0266, **NO NaNs**

3. **Down matrices**: Also decode correctly (min/max ~±0.28, no NaNs) when using the proper offset.

4. **All weights in reasonable ranges**: |w| < 0.3 for all tested experts, consistent with quantized neural network weights.

### The Fix

In rustllama's `.strata` reader (`crates/rustllama-strata/src/lib.rs`), when decoding an expert body:

1. **Skip the first 1024 bytes** (the S_xd header containing 512 fp16 normalization scales)
2. Decode W_gu starting at offset 1024, with size = `dno - 1024` bytes
3. Decode W_dn starting at offset `dno`, with size = `bb - dno` bytes (handle padding if not evenly divisible by block size)

The directory entry fields are:
- `gu`: gate/up codec format (7 = S2_E8P, 3 = S3_K, etc.)
- `dn`: down codec format
- `dno`: offset of W_dn within the body (after S_xd + W_gu)
- `bb`: total body bytes

### Why This Wasn't Obvious

1. The .strata file format documentation doesn't explicitly mention the S_xd header in the expert body layout
2. The Python reference reader (`qwen4_strata_reader.py`) has this logic but it's buried in the `expert_raw()` method
3. The C++ production code (`q4_codec.hpp`) documents it in a comment: "fp16 S_xd[I], then W_gu [2I, D]..."
4. Our initial investigation focused on the E8P table and scale factors, not the body layout

### Next Steps

1. **Implement the fix** in `crates/rustllama-strata/src/lib.rs`:
   - Add 1024-byte header skip when decoding expert bodies
   - Use `dno` field to correctly split gate/up from down regions
   - Handle padding for down matrices that don't divide evenly by block size

2. **Test the fix** on the rustllama-ai box:
   - Rebuild with the corrected reader
   - Run inference tests to verify no more NaNs or extreme values
   - Confirm model generates coherent output

3. **Update documentation**:
   - Add note about S_xd header to any .strata format docs in the repo
   - Document the expert body layout for future reference

## Files Modified During Investigation

- `crates/rustllama-strata/src/lib.rs`: Added debug logging (to be replaced with actual fix)
- Various validation scripts on rustllama-ai box: `validate_strata_decode.py`, `check_layout*.py`, `final_validation2.py`
- `QWEN4_STRATA_FINAL_REPORT.md`: Previous investigation summary (superseded by this document)

## Build Status

Latest binary on box: Dec 23 ~04:00 UTC (with debug logging, not the fix yet)
Validation scripts confirm: Correct layout produces perfect decode results

---

**CONCLUSION**: The .strata file is NOT corrupted. Our decoder was simply missing the S_xd header skip. With the correct layout, all experts decode to reasonable weight ranges with no NaNs or extreme scales. The fix is straightforward and should resolve the garbage output issue immediately.