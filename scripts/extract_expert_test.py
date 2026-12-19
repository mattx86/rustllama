#!/usr/bin/env python3
"""Extract routed experts from .strata file into numpy arrays for testing."""
import sys
sys.path.insert(0, '/home/mcs/.local/share/strata/terminal/0.1.79/tools')
import qwen4_strata_reader as q4s
import numpy as np

S = q4s.Strata('/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata')

# Get e8p table if needed
e8p_table = None
if 'sq.e8p_tables' in S.manifest.get('trunk_tensors', []):
    # Find and decode it
    for t in S.manifest['trunk_tensors']:
        if t['name'] == 'sq.e8p_tables':
            raw = S.get_raw(t['offset'], t['bytes'])
            e8p_table = np.frombuffer(raw, dtype=np.uint8).reshape(256, 8)
            break

print(f"E8P table shape: {e8p_table.shape if e8p_table is not None else 'None'}")

# Try to extract one expert from layer 0, expert 0
layer = 0
expert_idx = 0
ent, raw_bytes = S.expert_raw(layer, expert_idx)
print(f"Expert ({layer}, {expert_idx}) entry: {ent}")
print(f"Raw bytes length: {len(raw_bytes)}")

# The code_id is ent[1]
code_id = ent[1]
code_name = q4s.ID_TO_NAME.get(code_id, f"unknown_{code_id}")
print(f"Codec: {code_name} (id={code_id})")

# Try to decode
try:
    decoded = q4s.decode_sk(raw_bytes, code_name, e8p_table)
    print(f"Decoded shape: {decoded.shape}, dtype: {decoded.dtype}")
    print(f"First few values: {decoded[:10]}")
except Exception as e:
    print(f"Decode failed: {e}")