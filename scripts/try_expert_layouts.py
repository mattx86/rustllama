#!/usr/bin/env python3
"""Try different layout hypotheses for expert decoding."""
import sys
sys.path.insert(0, '/home/mcs/.local/share/strata/terminal/0.1.79/tools')
import qwen4_strata_reader as q4s
import numpy as np

def try_decode_with_offset(strata_path: str, layer: int, expert_idx: int, sxd_bytes: int):
    """Try decoding with a specific S_xd size."""
    S = q4s.Strata(strata_path)
    
    ent, raw_bytes = S.expert_raw(layer, expert_idx)
    eid, gu_code_id, dn_code_id, cl, fl, offset, body_bytes, dno, a0, a1 = ent
    
    gu_code = q4s.ID_TO_NAME.get(gu_code_id)
    dn_code = q4s.ID_TO_NAME.get(dn_code_id)
    
    n_embd = 2048
    n_ff = 512
    
    gu_rows = 2 * n_ff  # 1024
    dn_rows = n_embd    # 2048
    
    QK_S = 256
    gu_n_sb = n_embd // QK_S  # 8
    dn_n_sb = n_ff // QK_S    # 2
    
    gu_sb_bytes = q4s.SB_BYTES[gu_code]
    dn_sb_bytes = q4s.SB_BYTES[dn_code]
    
    gu_data_size = gu_rows * gu_n_sb * gu_sb_bytes
    dn_data_size = dn_rows * dn_n_sb * dn_sb_bytes
    
    # Try with sxd_bytes offset
    gu_start = sxd_bytes
    dn_start = gu_start + gu_data_size
    
    print(f"Trying S_xd={sxd_bytes} bytes:")
    print(f"  GU at [{gu_start}:{gu_start+gu_data_size}]")
    print(f"  DN at [{dn_start}:{dn_start+dn_data_size}]")
    print(f"  Total used: {dn_start + dn_data_size}, body: {body_bytes}")
    
    if dn_start + dn_data_size > body_bytes:
        print(f"  ERROR: Exceeds body size!")
        return None, None
    
    try:
        e8p_table = S.e8p
        
        gate_up_flat = q4s.decode_sk(raw_bytes[gu_start:gu_start+gu_data_size], gu_code, e8p_table)
        gate_up = gate_up_flat.reshape(gu_rows, n_embd)
        
        down_flat = q4s.decode_sk(raw_bytes[dn_start:dn_start+dn_data_size], dn_code, e8p_table)
        down = down_flat.reshape(dn_rows, n_ff)
        
        print(f"  SUCCESS!")
        return gate_up, down
        
    except Exception as e:
        print(f"  FAILED: {e}")
        return None, None

if __name__ == '__main__':
    strata_path = '/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata'
    
    # Try various S_xd sizes
    for sxd_bytes in [0, 1024, 2048, 4096, 8192]:
        print(f"\n{'='*60}")
        gate_up, down = try_decode_with_offset(strata_path, 0, 0, sxd_bytes)
        
        if gate_up is not None:
            print(f"  Gate/Up shape: {gate_up.shape}")
            print(f"  Down shape: {down.shape}")
            print(f"  Sample values:")
            print(f"    Gate[0,:5]: {gate_up[0, :5]}")
            print(f"    Down[0,:5]: {down[0, :5]}")
            break