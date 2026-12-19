#!/usr/bin/env python3
"""Debug S_K decoding step by step."""
import sys
sys.path.insert(0, '/home/mcs/.local/share/strata/terminal/0.1.79/tools')
import qwen4_strata_reader as q4s
import numpy as np

def debug_decode(strata_path: str, layer: int, expert_idx: int):
    S = q4s.Strata(strata_path)
    
    ent, raw_bytes = S.expert_raw(layer, expert_idx)
    eid, gu_code_id, dn_code_id, cl, fl, offset, body_bytes, dno, a0, a1 = ent
    
    gu_code = q4s.ID_TO_NAME.get(gu_code_id)
    dn_code = q4s.ID_TO_NAME.get(dn_code_id)
    
    # raw_bytes is np.ndarray from expert_raw; convert to bytes for slicing
    raw = bytes(raw_bytes)
    
    print(f"Expert ({layer}, {expert_idx}): GU={gu_code}({gu_code_id}) DN={dn_code}({dn_code_id})")
    print(f"Body bytes: {body_bytes}")
    
    # Try decoding just the first superblock of gate/up
    QK_S = 256
    sb_b = q4s.SB_BYTES[gu_code]
    
    first_sb = raw[:sb_b]
    print(f"\nFirst superblock ({sb_b} bytes):")
    print(f"  Hex (first 16): {first_sb[:16].hex()}")
    
    # Parse header manually
    d_bits = int.from_bytes(first_sb[:2], 'little')
    D_fp16 = np.float16(d_bits)
    D_f32 = float(D_fp16)
    u_bytes = first_sb[2:6]
    u_vals = np.frombuffer(u_bytes, dtype=np.uint8)
    
    print(f"  D bits: {d_bits} -> fp16: {D_fp16} -> f32: {D_f32}")
    print(f"  u values: {u_vals}")
    
    # Now try decode_sk on just this one superblock
    try:
        result = q4s.decode_sk(first_sb, gu_code, S.e8p)
        print(f"  First few values: {result[:10]}")
        print(f"  Has NaN: {np.isnan(result).any()}")
    except Exception as e:
        print(f"  Decode failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    strata_path = '/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata'
    
    # Test with expert (0, 0) which uses S2_E8P for gate/up
    debug_decode(strata_path, 0, 0)