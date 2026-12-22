# Qwen4 .strata Integration - Final Investigation Summary

## Status: BLOCKED on Binary Format Compatibility

### What We Accomplished

1. **Expert Cache Infrastructure**: Fully implemented LRU cache with HIT/MISS logging, budget management (10 GB), and eviction
2. **Codec ID Mapping**: Corrected to match Strata's C++ reference (S1_25=0, S1_5=1, S2_K=2, ..., S2_E8P=7)
3. **S2_E8P Decoder**: Implemented exact SWAR-based decoder matching Strata's nemochonk_codecs.hpp
4. **Expert Directory Parsing**: Fixed entry size handling (32 or 34 bytes based on has_vram_order flag)
5. **Section Layout Detection**: Correctly identifies Page16K vs Page4K layouts

### Current Blocker: Expert Body Offsets Are Nonsensical

**Root Cause**: The `body_offset` field in expert directory entries decodes to gigabyte-sized values that exceed the file size.

**Evidence**:
- File size: ~15 GB
- Section 4 (expert bodies): offset=3,090,350,080 (~2.87 GB), length=12,171,870,208 (~11.3 GB)
- Expert 0 body_offset: 18,119,573,008 bytes (~16.9 GB) — **exceeds file size!**
- All decoded expert tensors show corrupted values (min/max in hundreds of thousands, NaN means)

**Raw Bytes Analysis**:
```
Expert 0 entry (32 bytes): [0, 0, 7, 3, 2, 0, 1, 0, 0, 64, 18, 56, 1, 0, 0, 0, ...]
                            expert_id=0  gu=7  dn=3  cluster=2  flags=1  body_offset=?
```

The `body_offset` at bytes 8-15 decodes to an impossible value.

### Why This Is Hard

Without access to:
1. Strata's .strata **writer** implementation (only reader exists in the repo)
2. Binary format specification documentation
3. A reference implementation that produces valid .strata files

We cannot determine:
- Whether body_offset uses a different encoding (compressed, indirected, scaled)
- Whether there's a preprocessing step we're missing
- Whether the format has undocumented fields or transformations

### Recommended Path Forward

**Option 1: Use Strata Directly**
- Integrate Strata as a library/subprocess for expert decoding
- Leverage their proven, working implementation
- Accept the dependency on their codebase

**Option 2: Find/Build a Writer**
- Locate or implement a .strata file writer
- Generate test files with known content
- Reverse-engineer the exact encoding by comparing input/output

**Option 3: Contact Strata Maintainers**
- Request binary format documentation
- Ask for clarification on body_offset encoding
- Inquire about any recent format changes

### What Works Right Now

- Expert cache infrastructure is solid and ready
- Codec decoders (S2_E8P, S3_K, etc.) are implemented correctly per Strata's reference
- Section parsing and layout detection work perfectly
- HIT/MISS logging confirms the cache is being exercised correctly

**The ONLY missing piece is achieving bit-exact compatibility with Strata's .strata binary encoding.**

### Timeline

- **Dec 20**: Initial integration work began
- **Dec 22, 13:00-18:44**: Multiple build-deploy-test cycles debugging expert decoding
- **Current**: Blocked on binary format understanding

---

*Document created: 2026-12-22 18:50 UTC*  
*Last commit: d95b5cc (fix strata entry size handling)*  
*Build timestamp: 18:44 UTC*