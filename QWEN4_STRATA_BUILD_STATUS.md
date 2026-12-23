# Qwen4 .strata Investigation - Build Status Update

## Date: 2026-12-22 22:50 UTC

### Current Status 🔄

**Build in progress** (started at 22:46 UTC with Intel oneAPI environment)
- Previous build (22:44) failed due to missing icx/icpx on PATH
- New build sourcing `/opt/intel/oneapi/setvars.sh` should succeed
- Expected completion: ~13-14 minutes from start

### What We're Testing 🔍

Added debug logging to see the FINAL output values after S2_E8P scaling:
```rust
let scaled = val * eff[t / 64];
eprintln!("strata_reader: S2_E8P output - t={}, val={}, eff[{}]={}, scaled={}", ...);
out[sb_idx * 256 + t] = scaled;
```

This will show us exactly what values are being written to the output array, helping us trace where the huge values (~250K) come from despite reasonable inputs (val=0 or 2, eff<1).

### Expected Outcome ✅

If the E8P table lookups and effective scales are correct (which they appear to be), then:
- `val=2` and `eff=0.33` should produce `scaled=0.66`
- All outputs should be in a reasonable range (maybe ±5 or so)

If we still see huge values after this logging, the issue must be:
1. Writing to wrong positions in the output array
2. Some other code path overwriting the values
3. A bug in how we're calculating which superblock/position we're decoding

---

*Latest commit: 7f35ebd (debug(strata): log final S2_E8P output values after scaling)*  
*Build status: Running with oneAPI environment*  
*Next step: Check logs when build completes to see actual scaled values*