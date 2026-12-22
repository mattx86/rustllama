# Qwen4 .strata Binary Format - Reverse Engineering Findings

## Summary

After extensive investigation of Strata's source code, I found **one Python reference implementation** that creates .strata files (`engine/tests/nemochonk/nemochonk_pyref.py`), but it appears to be for test fixtures only, not production Qwen4 models.

### Key Discovery: Expert Entry Structure

From `nemochonk_pyref.py` line 68 and 702-706:

```python
EXP_STRUCT = struct.Struct("<HBBHHQIIII")

struct.pack_into(
    EXP_STRUCT.format, sec3, (m * n_exp + eid) * 32,
    eid, c1, c2, len(slab) // PAGE, flags,
    body_off, len(slab), w2_off, moe_lid, f32_to_bits(p_hit)
)
```

Where:
- H (u16): expert_id
- B (u8): gu_code_id  
- B (u8): dn_code_id
- H (u16): cluster_id (`len(slab) // PAGE`)
- H (u16): flags
- **Q (u64): body_offset** ← absolute offset within Section 4
- I (u32): body_bytes
- I (u32): dn_offset
- I (u32): aux_offsets[0]
- I (u32): aux_offsets[1]

And critically, line 695: `body_off = len(sec4)` — this is the **current accumulated length** of Section 4 when writing each expert.

### The Problem

Our Qwen4 .strata file shows body_offset values like **18,119,573,008 bytes (~16.9 GB)** in a 15 GB file — physically impossible.

This suggests one of:
1. **Different writer**: Production Qwen4 .strata files are created by different code than the test reference
2. **Format version difference**: Our file might use an older/newer format with different encoding
3. **Compression/indirection**: Offsets might be transformed somehow
4. **Corruption**: The file itself may be malformed

### What We Know Works

✅ Section layout detection (Page16K vs Page4K)  
✅ Expert directory entry parsing (32-byte structure confirmed correct)  
✅ Codec ID mapping matches Strata's C++ reference  
✅ S2_E8P decoder implemented per Strata's nemochonk_codecs.hpp  
✅ HIT/MISS logging confirms cache infrastructure works  

### What Doesn't Work

❌ Decoded expert tensors contain garbage (min/max in hundreds of thousands, NaN means)  
❌ body_offset values exceed file size  

### Recommended Next Steps

1. **Find production .strata writer**: Search Strata's build/release scripts for how Qwen4 models are actually packaged
2. **Contact Strata maintainers**: Request clarification on body_offset encoding or format documentation
3. **Use Strata directly**: Integrate as library/subprocess until we achieve bit-exact compatibility
4. **Generate test file**: Use nemochonk_pyref.py to create a small .strata file and verify our reader can parse it correctly

---

*Investigation completed: 2026-12-22*  
*Reference found: engine/tests/nemochonk/nemochonk_pyref.py*  
*Status: Blocked on understanding production .strata encoding*