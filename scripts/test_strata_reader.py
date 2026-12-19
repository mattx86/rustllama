#!/usr/bin/env python3
"""
Test script to validate .strata expert directory parsing.
Run this on the remote box (rustllama-ai) to verify our understanding.
"""

import struct
import sys

STRATA_PATH = "/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata"

def parse_header(data: bytes):
    """Parse the .strata header and return section table."""
    if len(data) < 8 or data[:8] != b'STRATA\x00\x01':
        raise ValueError("Invalid magic")
    
    flags = struct.unpack('<I', data[8:12])[0]
    profile = struct.unpack('<H', data[12:14])[0]
    num_sections = struct.unpack('<H', data[14:16])[0]
    
    print(f"Header: flags={flags:#x}, profile={profile}, num_sections={num_sections}")
    
    # Try both layouts
    sections_4k = []
    sections_16k = []
    
    for i in range(6):
        # 4K layout at 0x10
        off_4k = 0x10 + i * 64
        file_offset = struct.unpack('<Q', data[off_4k:off_4k+8])[0]
        byte_length = struct.unpack('<Q', data[off_4k+8:off_4k+16])[0]
        section_id = struct.unpack('<I', data[off_4k+48:off_4k+52])[0]
        sections_4k.append((section_id, file_offset, byte_length))
        
        # 16K layout at 0x20
        off_16k = 0x20 + i * 64
        file_offset = struct.unpack('<Q', data[off_16k:off_16k+8])[0]
        byte_length = struct.unpack('<Q', data[off_16k+8:off_16k+16])[0]
        section_id = struct.unpack('<I', data[off_16k+48:off_16k+52])[0]
        sections_16k.append((section_id, file_offset, byte_length))
    
    # Check which layout is valid (section_id == index, offset >= page_size)
    valid_4k = all(sid == i and fo >= 4096 for i, (sid, fo, bl) in enumerate(sections_4k))
    valid_16k = all(sid == i and fo >= 16384 for i, (sid, fo, bl) in enumerate(sections_16k))
    
    print(f"\n4K layout valid: {valid_4k}")
    print(f"16K layout valid: {valid_16k}")
    
    if valid_16k:
        print("\nUsing 16K layout:")
        for i, (sid, fo, bl) in enumerate(sections_16k):
            print(f"  Section {i}: id={sid}, offset={fo:#x} ({fo:,}), len={bl:,}")
        return sections_16k, "16K"
    elif valid_4k:
        print("\nUsing 4K layout:")
        for i, (sid, fo, bl) in enumerate(sections_4k):
            print(f"  Section {i}: id={sid}, offset={fo:#x} ({fo:,}), len={bl:,}")
        return sections_4k, "4K"
    else:
        raise ValueError("Neither layout is valid")

def parse_expert_directory(data: bytes, dir_offset: int, dir_length: int):
    """Parse the expert directory from Section 3."""
    print(f"\nExpert directory: offset={dir_offset:#x}, length={dir_length:,}")
    
    # Each entry is 32 bytes
    num_entries = dir_length // 32
    print(f"Expected entries: {num_entries} (40 layers x 256 experts = 10,240)")
    
    entries = []
    for i in range(min(num_entries, 10)):  # Just show first 10 for verification
        off = dir_offset + i * 32
        
        expert_id = struct.unpack('<H', data[off:off+2])[0]
        gu_code_id = data[off+2]
        dn_code_id = data[off+3]
        cluster_id = struct.unpack('<H', data[off+4:off+6])[0]
        flags = struct.unpack('<H', data[off+6:off+8])[0]
        body_offset = struct.unpack('<Q', data[off+8:off+16])[0]
        body_bytes = struct.unpack('<I', data[off+16:off+20])[0]
        dn_offset = struct.unpack('<I', data[off+20:off+24])[0]
        aux_offsets = [
            struct.unpack('<I', data[off+24:off+28])[0],
            struct.unpack('<I', data[off+28:off+32])[0],
        ]
        
        print(f"  Entry {i}: expert={expert_id}, gu_code={gu_code_id}, dn_code={dn_code_id}, "
              f"cluster={cluster_id}, flags={flags:#x}, body_off={body_offset:#x}, "
              f"body_bytes={body_bytes:,}, dn_off={dn_offset:#x}")
        
        entries.append({
            'expert_id': expert_id,
            'gu_code_id': gu_code_id,
            'dn_code_id': dn_code_id,
            'cluster_id': cluster_id,
            'flags': flags,
            'body_offset': body_offset,
            'body_bytes': body_bytes,
            'dn_offset': dn_offset,
        })
    
    return entries

def main():
    print(f"Opening: {STRATA_PATH}")
    
    # Read first 512 bytes for header + section table
    with open(STRATA_PATH, 'rb') as f:
        header_data = f.read(512)
        
        sections, layout = parse_header(header_data)
        
        # Get Section 3 (expert directory) info
        dir_section = sections[3]
        print(f"\nSection 3 (Expert Directory): offset={dir_section[1]:#x}, len={dir_section[2]:,}")
        
        # Read the expert directory
        f.seek(dir_section[1])
        dir_data = f.read(dir_section[2])
        
        entries = parse_expert_directory(dir_data, 0, len(dir_data))
        
        # Verify we have the right number of entries
        expected = 40 * 256  # 40 layers x 256 experts
        actual = len(dir_data) // 32
        print(f"\nVerification: expected {expected} entries, found {actual}")
        
        if actual == expected:
            print("✓ Expert directory size matches expected!")
        else:
            print(f"✗ MISMATCH: {actual} != {expected}")

if __name__ == "__main__":
    main()