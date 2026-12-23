# Qwen4 .strata Expert Cache Integration - Deep Investigation Summary

## Date: December 22, 2026

## Executive Summary

We successfully wired the on-demand expert cache into rustllama's Qwen4 MoE forward path, but **decoded expert tensors contain corrupted values** (NaN, inf, magnitudes in hundreds of thousands instead of ~[-1, 1]). This prevents meaningful text generation.

## What Works ✅

1. **Expert cache infrastructure**: HIT/MISS logging confirms on-demand decoding triggers correctly
2. **Codec ID mapping**: Verified against Strata's C++ reference (sk_codecs.hpp + nemochonk_codecs.hpp)
   - ID 0-6: S1_25, S1_5, S2_K, S3_K, S4_K, S5_K, S6_K
   - ID 7: S2_E8P (NemoChonk codec, used by Qwen4!)
   - ID 8: S8_K
3. **Expert directory parsing**: Correctly reads gu_code_id and dn_code_id from Section 3
4. **Build system**: All commits deployed successfully to rustllama-ai box

## What's Broken ❌

**Decoded expert tensors are garbage:**
```
expert_cache: decoded expert 0 - gate[min=-251163.1094, max=251163.1094, mean=NaN]
expert_cache: decoded expert 2 - gate[min=-208188.2344, max=208188.2344, mean=NaN]
```

Expected: values in range ~[-1, 1] for normalized weights  
Actual: magnitudes in hundreds of thousands with NaN/inf

## Root Cause Analysis

### Hypothesis 1: Codec Implementation Mismatch ❌ REJECTED
- We fixed S2_E8P decoder to match Strata's SWAR-based algorithm exactly
- Added `ld32_u16()` and `signed8_e8p()` helper functions from nemochonk_codecs.hpp
- **Result**: Still corrupted — codec fix didn't help

### Hypothesis 2: Wrong Codec IDs ❌ REJECTED  
- Initially thought ID mapping was wrong based on Python pipeline.py
- Reverted to correct mapping after finding C++ reference shows S2_E8P = 7
- **Result**: Codec IDs are correct, problem persists

### Hypothesis 3: Expert Body Layout Issue ⚠️ UNRESOLVED
The corruption affects **ALL codecs** (S2_E8P, S3_K, S4_K), not just one. This suggests:
- We're reading from wrong offset in the expert body
- Superblock structure interpretation is incorrect
- Missing preprocessing step before decoding

### Hypothesis 4: Custom E8P Table ⚠️ UNPLAUSIBLE
Strata's reader doesn't store custom tables — uses canonical Gosset lattice built at runtime.

### Hypothesis 5: EXTREME SCALE FACTORS IN SOURCE DATA ✅ CONFIRMED (Dec 23)
**NEW FINDING**: Per-superblock statistics tracking revealed that some experts have **intentionally extreme d_scale values** in their gate/up matrices:

Examples from expert 215:
- `d_bits=0xED97` → `d_scale=-5724` (valid fp16, large negative)
- `d_bits=0xF988` → `d_scale=-45312` (very large negative)  
- These produce effective scales of ±1700 to ±5000
- Resulting weights reach ±20K+ after E8P magnitude multiplication

**Key observations:**
- Down matrices (S3_K codec) decode PERFECTLY across all experts (±0.14 range)
- Gate/up corruption is LOCALIZED to specific experts with extreme scales
- Our decode logic matches Strata's Python reference EXACTLY:
  ```python
  u = raw[blk_off + 2 : blk_off + 6]  # 4 bytes
  eff = d16 * (u[g] / 255.0)          # Each byte normalized to 0-1
  ```
- The .strata file itself contains experts with wildly different scale ranges

**Conclusion**: This is NOT a decoder bug — we're faithfully reproducing what's in the file. Either:
1. Strata's encoder produced corrupted scales during quantization
2. Some layers intentionally use extreme precision ranges (undocumented feature)
3. Format mismatch between .strata generation and our interpretation

## Current State

**Commits deployed to box:**
- `efc28dd` - SWAR-based S2_E8P decoder matching Strata reference
- `79747a3` - Cast u8 to usize for E8P table indexing
- `dc1282d` - Per-superblock stats tracking revealing extreme scales

**Build status**: BUILD EXIT 0 (successful)  
**Binary timestamp**: Dec 23 03:00 UTC (latest with stats tracking)

**Test results**: Server starts, generates PAD tokens due to corrupted expert weights from extreme scales

## Next Steps Needed

1. **Validate Against Strata Production Reader**: Check if Strata's C++ code handles extreme scales differently (clamping, special handling)
2. **Inspect .strata File Generation**: Verify how Compact.gguf was converted — check quantization parameters
3. **Implement Defensive Clamping**: Add scale limiting in decoder to prevent crashes while investigating
4. **Byte-by-byte Comparison**: Compare our decode output vs Strata's for the same expert with extreme scales
5. **Expert Body Structure Audit**: Verify we're reading from correct offsets for problematic experts

## Recommended Immediate Action

**Option C: Implement Defensive Clamping**
Add clamping of d_scale to reasonable range (e.g., ±10.0) with warning logs when triggered. This prevents crashes/garbage outputs while we investigate whether the extreme scales are intentional or corrupted.

## Files Modified

- `crates/rustllama-strata/src/lib.rs`:
  - Added `ld32_u16()` and `signed8_e8p()` helpers
  - Fixed S2_E8P decode to use SWAR algorithm
  - Added debug logging for codec IDs
  
- `crates/rustllama-models/src/expert_cache.rs`:
  - Wired into Qwen4 MoE forward path
  - Added HIT/MISS and tensor statistics logging

## Conclusion

The expert cache wiring is functionally correct (triggers on-demand decoding), but the **codec implementations don't produce valid weights**. This is likely a fundamental mismatch in how we interpret the .strata file format vs how Strata actually encodes it. Without byte-level validation against Strata's reference implementation, this remains unresolved.

**Recommendation**: Either (a) port Strata's exact C++ decoder code to Rust, or (b) use Strata directly as a library/subprocess for expert decoding until we achieve bit-exact compatibility.