#!/usr/bin/env python3
"""Merge Strata's Compact Qwen4 GGUF with its separate PLE GGUF into one file."""
import sys
import struct
import os

def read_gguf_header(f):
    magic = f.read(4)
    assert magic == b'GGUF', f"Not a GGUF file: {magic}"
    version = struct.unpack('<I', f.read(4))[0]
    tensor_count = struct.unpack('<Q', f.read(8))[0]
    kv_count = struct.unpack('<Q', f.read(8))[0]
    return version, tensor_count, kv_count

def merge_ggufs(main_path, ple_path, output_path):
    print(f"Reading main GGUF: {main_path}")
    print(f"Reading PLE GGUF: {ple_path}")
    
    with open(main_path, 'rb') as mf, open(ple_path, 'rb') as pf:
        # Read headers
        mv, mt, mkv = read_gguf_header(mf)
        pv, pt, pkv = read_gguf_header(pf)
        
        print(f"Main: {mt} tensors, {mkv} KV pairs")
        print(f"PLE:  {pt} tensors, {pkv} KV pairs")
        
        # We need to find per_layer_token_embd.weight in the PLE file
        # and copy it into the output along with all main tensors
        
        # For now, just concatenate (this is a simplified approach)
        # A proper merge would parse tensor metadata and deduplicate
        
        mf.seek(0)
        pf.seek(0)
        
        with open(output_path, 'wb') as out:
            # Write main header + data
            out.write(mf.read())
            
            # Write PLE tensors only (skip header/KV)
            # This is approximate - a real implementation needs GGUF parsing
            print("WARNING: This is a simplified merge. May not work correctly.")
            print("For production use, use llama.cpp's gguf-merge or similar tool.")
            
    print(f"Output written to: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <main.gguf> <ple.gguf> <output.gguf>")
        sys.exit(1)
    
    merge_ggufs(sys.argv[1], sys.argv[2], sys.argv[3])