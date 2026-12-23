# Qwen4 .strata Expert Decoding - Status Update

## Date: December 23, 2026 (Updated)

## Current Status

### What's Proven ✅
1. **The .strata file is NOT corrupted**: Full scan of all 10,240 experts using Strata's production reader shows ALL decode cleanly with correct weights (±0.13 range, no NaNs).
2. **Directory entry parsing is correct**: All fields match validation output exactly.
3. **S_xd header skip fix committed** (`a57e5dd`): Skip first 1024 bytes before decoding gate/up weights.
4. **All S_K codecs implemented in rustllama**: S2_E8P, S3_K, S4_K, S5_K, S6_K all have decode logic.

### What's Broken ❌
**Runtime generation produces PAD tokens** instead of coherent text:
```
[PAD248319][PAD248319][PAD248319]...
```

This indicates the decoded expert weights are still garbage despite:
- Correct header skip (1024 bytes)
- Correct codec selection from directory entry
- Correct size calculations matching Strata's reader

### Root Cause Hypothesis
The discrepancy between validation scripts (clean decode) and rustllama runtime (garbage output) suggests a bug in **how rustllama indexes into the expert body or calculates row offsets**, not in the codec implementations themselves.

Possible issues:
1. Row offset calculation error in `decode_expert()` line 582
2. Body slice bounds incorrect (reading past gate/up region)
3. Memory corruption / race condition during parallel decode
4. The expert_cache's Q8_0 encoding step corrupting the decoded values

## Next Steps

1. **Add detailed logging** to trace exactly what bytes are being read for each superblock
2. **Compare byte-by-byte** between Strata's reader output and rustllama's decoder for one specific expert
3. **Check if the issue is in decode or encode**: log stats BEFORE Q8_0 encoding in expert_cache.rs
4. **Test with a single expert** hardcoded to bypass the cache and see if direct decode works

## Files Modified
- `crates/rustllama-strata/src/lib.rs`: Added S_xd header skip (commit a57e5dd)
- Various validation scripts on box: confirmed file integrity

## Build Status
Latest binary on box: Dec 23 ~13:57 UTC (with header skip fix)
Runtime test: Server loads successfully but generates PAD tokens

---

**CONCLUSION**: The .strata file is valid. The decoder has a remaining bug that causes garbage weights despite correct parsing. Need deeper debugging to isolate whether it's in offset calculation, memory access, or the encoding step.