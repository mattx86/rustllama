#!/usr/bin/env python3
"""
Preprocessing tool to merge external NextN/MTP draft head tensors into a main model GGUF.

This avoids the architectural challenge of post-construction mutation by preparing
a single merged GGUF file before loading with rustllama.

Usage:
    python3 merge_nextn.py <main-model.gguf> <nextn-head.gguf> <output.gguf>

Requirements:
    pip install gguf-py numpy
"""

import sys
import os
from pathlib import Path

try:
    import gguf
    import numpy as np
except ImportError:
    print("Error: Required packages not installed.")
    print("Install with: pip install gguf-py numpy")
    sys.exit(1)


def merge_nextn_head(main_path: str, nextn_path: str, output_path: str):
    """Merge NextN tensors from external GGUF into main model."""
    
    print(f"Loading main model: {main_path}")
    reader_main = gguf.GGUFReader(main_path)
    
    # Get architecture from main model
    arch = None
    for key, value in reader_main.fields.items():
        if key.name == "general.architecture":
            arch = value.parts[0].decode('utf-8') if isinstance(value.parts[0], bytes) else str(value.parts[0])
            break
    
    if not arch:
        arch = "qwen4exp"  # default fallback
    
    print(f"  Architecture: {arch}")
    
    print(f"Loading NextN head: {nextn_path}")
    reader_nextn = gguf.GGUFReader(nextn_path)
    
    # Find NextN tensors in the external file
    nextn_tensors = []
    for tensor in reader_nextn.tensors:
        if '.nextn.' in tensor.name:
            print(f"  Found: {tensor.name}")
            nextn_tensors.append(tensor)
    
    if not nextn_tensors:
        raise ValueError("No .nextn.* tensors found in external GGUF")
    
    print(f"\nCreating merged output: {output_path}")
    
    # Create writer with correct architecture
    writer = gguf.GGUFWriter(output_path, arch)
    
    # Copy all metadata from main model (skip some that are auto-generated)
    skip_keys = {"general.name", "general.path"}  # These might cause issues
    for field in reader_main.fields:
        if field.name not in skip_keys:
            writer.add_field(field.name, field.array)
    
    # Copy all tensors from main model
    print("Copying main model tensors...")
    for tensor in reader_main.tensors:
        writer.add_tensor(
            tensor.name,
            tensor.data,
            tensor.tensor_type,
            list(tensor.shape),
        )
    
    # Add NextN tensors from external file
    print("\nAdding NextN head tensors...")
    for tensor in nextn_tensors:
        writer.add_tensor(
            tensor.name,
            tensor.data,
            tensor.tensor_type,
            list(tensor.shape),
        )
    
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    
    print(f"\n✓ Merged GGUF created successfully!")
    print(f"  Main tensors: {len(reader_main.tensors)}")
    print(f"  NextN tensors added: {len(nextn_tensors)}")
    print(f"  Total: {len(reader_main.tensors) + len(nextn_tensors)}")


def main():
    if len(sys.argv) != 4:
        print("Usage: merge_nextn.py <main-model.gguf> <nextn-head.gguf> <output.gguf>")
        print("Merges NextN/MTP draft head tensors from an external GGUF into the main model.")
        sys.exit(1)
    
    main_path, nextn_path, output_path = sys.argv[1], sys.argv[2], sys.argv[3]
    
    # Verify input files exist
    if not os.path.exists(main_path):
        print(f"Error: Main model not found: {main_path}")
        sys.exit(1)
    
    if not os.path.exists(nextn_path):
        print(f"Error: NextN head not found: {nextn_path}")
        sys.exit(1)
    
    try:
        merge_nextn_head(main_path, nextn_path, output_path)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()