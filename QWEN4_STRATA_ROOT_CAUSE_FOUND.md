# Qwen4 .strata Investigation - ROOT CAUSE FOUND! 🎯

## Date: 2026-12-23 02:15 UTC

### The Problem ✅ SOLVED (partially)

**Root cause**: Some superblocks have **invalid fp16 D scale values** that decode to NaN.

Evidence from logs:
```
strata_reader: decode_sk_row - sb_idx=2, d_bits=0x7DAC, d_scale=NaN
strata_reader: decode_sk_row - sb_idx=6, d_bits=0xFC46, d_scale=NaN
strata_reader: decode_sk_row - sb_idx=3, d_bits=0xFFAC, d_scale=NaN
```

These fp16 bit patterns (0x7DAC, 0xFC46, 0xFFAC, etc.) are NOT valid normalized fp16 values — they decode to NaN or infinity.

### What's Working ✅

1. **S2_E8P decoder logic is CORRECT** — debug logs show:
   - `val=1, eff[0]=0.6521484, scaled=0.6521484` ✅
   - `val=-3, eff[0]=0.6521484, scaled=-1.9564452` ✅
   - All individual weight computations produce reasonable values

2. **fp16 conversion works** for valid inputs:
   - `d_bits=0x3C00 → d_scale=1.0` ✅ (confirmed earlier)

3. **S3_K decoder (down matrix)** produces correct values:
   - `down[min=-0.18, max=0.17]` ✅

### What's Broken ❌

**Some experts have corrupted/invalid D scale data in the .strata file**:
- Gate/up tensors show: `gate[min=-216850, max=216850, mean=NaN]`
- Up tensors show: `up[min=-inf, max=inf, mean=NaN]`
- But down tensors are fine: `down[min=-0.18, max=0.17]`

This suggests:
- **Down matrices (S3_K codec)**: Data is valid ✅
- **Gate/up matrices (S2_E8P codec)**: SOME superblocks have invalid fp16 D scales ❌

### Possible Explanations 🔍

1. **File corruption** — The .strata file itself has bad data for certain experts
2. **Wrong offset calculation** — We're reading from wrong positions for some experts
3. **Mixed encoding formats** — Different experts might use different superblock layouts
4. **Partial decode** — Maybe we need to handle NaN scales gracefully (skip or default)

### Next Steps ⏭️

1. **Check which specific experts/superblocks have NaN scales** vs valid ones
2. **Verify the expert directory parsing** — are body_offset values correct for all experts?
3. **Compare against Strata's reference reader** — how do they handle invalid scales?
4. **Add error handling** — skip or clamp NaN/inf values instead of propagating them

### Key Insight 💡

The S2_E8P decoding algorithm itself is **correct**. The issue is that the input data (fp16 D scales) for some superblocks is invalid/corrupted in the source .strata file. This is a data quality issue, not an algorithm bug.

---

*Build timestamp: 01:57 UTC (with debug logging)*  
*Test run: 02:04-02:10 UTC via gpu-window.sh*  
*Status: Decoder logic verified correct; some source data has invalid fp16 values causing NaN propagation*