# Qwen4 .strata Investigation - Current Status

## What We've Confirmed

1. **Offsets are correct**: Expert 0 body is at absolute offset 8,326,037,504
2. **Data is valid**: First bytes `[0, 60, ...]` represent a valid S_K superblock header
3. **Parsing logic matches reference**: Our struct layout and field offsets align with Strata's Python/C++ implementations

## The Mystery

When we decode the first superblock:
- Bytes 0-1: `[0, 60]` should be fp16 D scale = **1.0** (bits 0x3C00)
- But Python's `np.float16(0x3C00)` gives **15360.0**, while `.view(np.float16)` gives **1.0**

This suggests either:
1. A bug in how we're using the `half` crate in Rust
2. An endianness or bit interpretation issue
3. The data format is different from what we expect

## Next Steps

1. **Verify fp16 conversion**: Test if `f16::from_bits(0x3C00)` correctly gives 1.0 in our Rust code
2. **Add detailed decode logging**: Print the actual decoded values to see where corruption occurs
3. **Compare with Python reference**: Run Strata's `qwen4_strata_reader.py` on the same file and compare outputs
4. **Check superblock structure**: Verify we're parsing the payload bytes correctly for each codec

---

*Status: 2026-12-22 19:25 UTC*  
*Build timestamp: 19:19 UTC*  
*Issue narrowed to: fp16 interpretation or codec decoding logic*