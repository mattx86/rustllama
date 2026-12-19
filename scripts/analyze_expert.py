#!/usr/bin/env python3
"""Decode one expert from .strata and analyze its structure."""
import sys
sys.path.insert(0, '/home/mcs/.local/share/strata/terminal/0.1.79/tools')
import qwen4_strata_reader as q4s
import numpy as np

S = q4s.Strata('/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata')

# Get e8p table
e8p_table = S.e8p  # Should be set in __init__ if sq.e8p_tables exists
print(f"E8P table: {e8p_table.shape if e8p_table is not None else 'None'}")

# Try expert (0, 0)
layer, expert_idx = 0, 0
ent, raw_bytes = S.expert_raw(layer, expert_idx)
print(f"\nExpert ({layer}, {expert_idx}):")
print(f"  Entry: eid={ent[0]} gu={ent[1]} dn={ent[2]} cl={ent[3]} fl={ent[4]}")
print(f"  Offset={ent[5]} Bytes={ent[6]} Dno={ent[7]}")

gu_code = q4s.ID_TO_NAME.get(ent[1], f"unknown_{ent[1]}")
dn_code = q4s.ID_TO_NAME.get(ent[2], f"unknown_{ent[2]}")
print(f"  Gate/Up codec: {gu_code} (id={ent[1]})")
print(f"  Down codec: {dn_code} (id={ent[2]})")

# The raw data likely contains gate+up concatenated, then down
# Let's see if we can split it based on the format sizes
sb_gu = q4s.SB_BYTES.get(gu_code, 0)
sb_dn = q4s.SB_BYTES.get(dn_code, 0)
print(f"  Superblock sizes: gu={sb_gu} dn={sb_dn}")

# Try decoding the whole thing as one stream first
try:
    decoded_all = q4s.decode_sk(raw_bytes, gu_code, e8p_table)
    print(f"  Decoded all with {gu_code}: shape={decoded_all.shape}")
except Exception as e:
    print(f"  Decode all failed: {e}")

# Maybe the data is structured differently - let's check if there's a pattern
# Look at first few bytes
print(f"\n  First 32 raw bytes (hex): {raw_bytes[:32].hex()}")
print(f"  Last 32 raw bytes (hex): {raw_bytes[-32:].hex()}")

# Try to figure out the structure by looking at multiple experts
print("\n--- Checking expert structure across layers ---")
for l in [0, 1, 2]:
    for e in [0, 1]:
        ent_l, raw_l = S.expert_raw(l, e)
        print(f"  Layer {l}, Expert {e}: gu={ent_l[1]} dn={ent_l[2]} bytes={ent_l[6]} dno={ent_l[7]}")