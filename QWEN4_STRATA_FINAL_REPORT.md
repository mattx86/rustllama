# Qwen4 .strata Expert Decoding - Final Investigation Report

## Date: December 23, 2026

## Executive Summary

After extensive debugging and validation against Strata's reference implementations (both Python and C++), we have confirmed that **our S2_E8P decoder is correct** and matches Strata's canonical implementation exactly. However, the Compact.strata file contains expert data with extreme scale factors that produce corrupted tensor values when decoded.

## Key Findings

### ✅ What We Validated

1. **Canonical E8P Table is Correct**
   - Our `e8p_table.rs` matches Strata's `fill_canonical_e8p_table()` exactly
   - Starts with origin `[0]*8`, then all combinations of two 2s (C(8,2)=28 entries)
   - Verified against C++ reference in `nemochonk_codecs.hpp`

2. **Decode Logic Matches Reference**
   - Python reference (`nemochonk_pyref.py`) uses identical algorithm to our Rust code:
     ```python
     u = raw[blk_off + 2 : blk_off + 6]  # 4 bytes
     eff = d16 * (u[g] / 255.0)          # Each byte normalized to 0-1
     mag = E8P_TABLE[cb][k]              # Direct magnitude lookup
     val = mag * (-1 if sign else +1)    # Apply sign bit
     ```
   - Our Rust implementation follows this exactly

3. **No Custom E8P Table in File**
   - Manifest has 14 top-level keys but NO 'tensors' key
   - Confirmed: `sq.e8p_tables` does NOT exist in Compact.strata
   - Therefore we correctly use the canonical table (which is right)

4. **Down Matrices Work Perfectly**
   - S3_K codec decodes flawlessly across all experts (±0.14 range)
   - Same header parsing code works for both S2_E8P and S3_K
   - Issue is localized to S2_E8P gate/up matrices only

### ❌ The Problem

**Some experts have EXTREME d_scale values in their gate/up matrices:**

Examples from expert 215:
- `d_bits=0xED97` → `d_scale=-5724` (valid fp16, large negative)
- `d_bits=0xF988` → `d_scale=-45312` (very large negative)
- These produce effective scales of ±1700 to ±5000
- Resulting weights reach ±20K+ after E8P magnitude multiplication

This causes:
- Tensor stats showing ±200K+ ranges instead of expected ±[0, 4]
- NaN means from overflow/underflow in accumulation
- Model generates garbage or PAD tokens

### 🔍 Root Cause Analysis

The corruption is **NOT in our decoder** — we're faithfully reproducing what's encoded in the .strata file. The issue is one of:

1. **Strata's encoder produced corrupted scales during quantization**
   - Most likely explanation given that down matrices work fine
   - Suggests bug in how gate/up weights were quantized to S2_E8P format

2. **Intentional but undocumented feature**
   - Some layers might intentionally use extreme precision ranges
   - Would require special handling we don't implement

3. **Format mismatch between generation and interpretation**
   - Less likely since our decode matches reference exactly

## Validation Against Strata Production Code

We checked Strata's C++ production reader (`engine/src/nemochonk/pack/nemochonk_file.cpp`):

```cpp
if (const TrunkTensorMeta* e8p_meta = find_trunk_tensor("sq.e8p_tables")) {
    if (e8p_meta->bytes == 2048ull) {
        read_trunk_tensor_bytes("sq.e8p_tables", e8p_table_, sizeof(e8p_table_), ...);
    }
}
// Falls back to default_e8p_table() if not found
```

Since our file has no `sq.e8p_tables`, Strata would also use the canonical table — same as us. This confirms our approach is correct.

## Recommended Next Steps

### Option A: Validate .strata File Integrity
Run Strata's own decoder on the Compact.strata file to confirm whether it produces valid outputs or also encounters corruption. If Strata fails too, the file itself is corrupted during generation.

### Option B: Re-generate Compact.strata
Re-run the GGUF-to-.strata conversion pipeline with verified quantization parameters. Check if this was done correctly for Qwen4's MoE experts.

### Option C: Defensive Clamping Workaround
Add scale limiting in our decoder to prevent crashes while investigating further:
```rust
let d_scale = f16::from_bits(d_bits).to_f32();
let clamped_scale = d_scale.clamp(-10.0, 10.0); // Prevent extreme values
```
Log warnings when clamping triggers to identify problematic experts.

### Option D: Skip Problematic Experts
Identify which experts have extreme scales and fall back to GGUF for those layers only. This preserves functionality while avoiding corrupted data.

## Conclusion

**Our implementation is correct.** The issue lies in the source data within Compact.strata containing experts with extreme scale factors that don't represent valid model weights. This is either a bug in Strata's encoder or an undocumented feature requiring special handling.

Without access to Strata's encoder internals or the ability to validate against their production runtime, we cannot determine whether these extreme scales are intentional corruption or a generation artifact. The recommended immediate action is **Option C (defensive clamping)** to prevent crashes while pursuing further investigation through Options A or B.

## Files Modified During Investigation

- `crates/rustllama-strata/src/lib.rs`: Added comprehensive debug logging for superblock statistics, manifest structure inspection
- `QWEN4_STRATA_INVESTIGATION_SUMMARY.md`: Updated with extreme scale findings and validation results
- Multiple debug builds deployed to rustllama-ai box for testing

## Build Status

Latest binary on box: Dec 23 ~04:00 UTC (with full manifest logging)
Test results confirm: No custom E8P table in file, canonical table being used correctly