#!/usr/bin/env python3
"""Verify expert decoding works across multiple layers/experts."""
import sys
sys.path.insert(0, '/home/mcs/.local/share/strata/terminal/0.1.79/tools')
import qwen4_strata_reader as q4s
import numpy as np

def decode_expert(strata_path: str, layer: int, expert_idx: int):
    """Decode one expert with S_xd=0 layout."""
    S = q4s.Strata(strata_path)
    
    ent, raw_bytes = S.expert_raw(layer, expert_idx)
    eid, gu_code_id, dn_code_id, cl, fl, offset, body_bytes, dno, a0, a1 = ent
    
    gu_code = q4s.ID_TO_NAME.get(gu_code_id)
    dn_code = q4s.ID_TO_NAME.get(dn_code_id)
    
    n_embd = 2048
    n_ff = 512
    
    gu_rows = 2 * n_ff
    dn_rows = n_embd
    
    QK_S = 256
    gu_n_sb = n_embd // QK_S
    dn_n_sb = n_ff // QK_S
    
    gu_sb_bytes = q4s.SB_BYTES[gu_code]
    dn_sb_bytes = q4s.SB_BYTES[dn_code]
    
    gu_data_size = gu_rows * gu_n_sb * gu_sb_bytes
    dn_data_size = dn_rows * dn_n_sb * dn_sb_bytes
    
    # No S_xd, direct split
    gate_up_flat = q4s.decode_sk(raw_bytes[:gu_data_size], gu_code, S.e8p)
    gate_up = gate_up_flat.reshape(gu_rows, n_embd)
    
    down_flat = q4s.decode_sk(raw_bytes[gu_data_size:gu_data_size+dn_data_size], dn_code, S.e8p)
    down = down_flat.reshape(dn_rows, n_ff)
    
    return gate_up, down, gu_code, dn_code

if __name__ == '__main__':
    strata_path = '/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata'
    
    # Test a few experts from different layers
    test_cases = [(0, 0), (0, 1), (1, 0), (5, 10), (20, 50), (39, 255)]
    
    print("Testing expert decoding across layers:")
    for layer, expert_idx in test_cases:
        try:
            gate_up, down, gu_code, dn_code = decode_expert(strata_path, layer, expert_idx)
            
            print(f"\nLayer {layer}, Expert {expert_idx}:")
            print(f"  GU codec: {gu_code}, DN codec: {dn_code}")
            print(f"  Gate shape: {gate_up.shape}, Down shape: {down.shape}")
            print(f"  Gate mean: {gate_up.mean():.6f}, std: {gate_up.std():.6f}")
            print(f"  Down mean: {down.mean():.6f}, std: {down.std():.6f}")
            
            # Check for NaN/Inf
            if np.isnan(gate_up).any() or np.isinf(gate_up).any():
                print(f"  WARNING: Gate has NaN/Inf!")
            if np.isnan(down).any() or np.isinf(down).any():
                print(f"  WARNING: Down has NaN/Inf!")
                
        except Exception as e:
            print(f"\nLayer {layer}, Expert {expert_idx}: FAILED - {e}")