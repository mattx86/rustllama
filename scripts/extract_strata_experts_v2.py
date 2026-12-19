#!/usr/bin/env python3
"""
Extract routed experts from Strata .strata file using Strata's own decode functions.

This uses qwen4_strata_reader's decode_sk which properly handles all S_K codecs.
"""
import sys
sys.path.insert(0, '/home/mcs/.local/share/strata/terminal/0.1.79/tools')
import qwen4_strata_reader as q4s
import numpy as np

def decode_expert_simple(strata_path: str, layer: int, expert_idx: int):
    """Decode one expert using Strata's reader."""
    S = q4s.Strata(strata_path)
    
    ent, raw_bytes = S.expert_raw(layer, expert_idx)
    
    eid, gu_code_id, dn_code_id, cl, fl, offset, body_bytes, dno, a0, a1 = ent
    
    gu_code = q4s.ID_TO_NAME.get(gu_code_id, f"unknown_{gu_code_id}")
    dn_code = q4s.ID_TO_NAME.get(dn_code_id, f"unknown_{dn_code_id}")
    
    print(f"Expert ({layer}, {expert_idx}):")
    print(f"  Gate/Up codec: {gu_code} (id={gu_code_id})")
    print(f"  Down codec: {dn_code} (id={dn_code_id})")
    print(f"  Body bytes: {body_bytes}")
    
    # Get dimensions
    config = S.manifest.get('config', {})
    text_config = config.get('text_config', {})
    n_embd = text_config.get('hidden_size', 2048)
    n_ff = text_config.get('moe_intermediate_size', 512)
    
    print(f"  Dimensions: n_embd={n_embd}, n_ff={n_ff}")
    
    # The body layout based on q4s_header.hpp:
    # [optional S_xd (fp16 scales)] [W_gu] [W_dn]
    # 
    # For now, assume no S_xd and try to split the body
    # W_gu is [2*n_ff, n_embd] = [1024, 2048]
    # W_dn is [n_embd, n_ff] = [2048, 512]
    
    gu_rows = 2 * n_ff  # 1024
    dn_rows = n_embd    # 2048
    
    gu_cols = n_embd    # 2048
    dn_cols = n_ff      # 512
    
    # Calculate superblock counts
    QK_S = 256
    gu_n_sb = gu_cols // QK_S  # 2048 / 256 = 8
    dn_n_sb = dn_cols // QK_S  # 512 / 256 = 2
    
    # Get superblock sizes
    gu_sb_bytes = q4s.SB_BYTES.get(gu_code, 0)
    dn_sb_bytes = q4s.SB_BYTES.get(dn_code, 0)
    
    print(f"  GU superblocks: {gu_n_sb} x {gu_sb_bytes} bytes = {gu_rows * gu_n_sb * gu_sb_bytes}")
    print(f"  DN superblocks: {dn_n_sb} x {dn_sb_bytes} bytes = {dn_rows * dn_n_sb * dn_sb_bytes}")
    
    total_expected = gu_rows * gu_n_sb * gu_sb_bytes + dn_rows * dn_n_sb * dn_sb_bytes
    print(f"  Total expected: {total_expected}, actual body: {body_bytes}")
    
    if total_expected != body_bytes:
        print(f"  WARNING: Size mismatch! May have S_xd prefix or different layout.")
        # Try to figure out the offset
        # If there's an S_xd, it would be fp16[n_ff] = 512 * 2 = 1024 bytes
        sxd_size = n_ff * 2
        if body_bytes - total_expected == sxd_size:
            print(f"  Likely has S_xd prefix of {sxd_size} bytes")
            gu_start = sxd_size
        else:
            print(f"  Unknown layout difference: {body_bytes - total_expected} bytes unaccounted")
            return None, None
    
    # Try decoding with Strata's decode_sk
    try:
        e8p_table = S.e8p  # Should be set if sq.e8p_tables exists
        
        # Decode gate/up
        gu_data_size = gu_rows * gu_n_sb * gu_sb_bytes
        gu_start = sxd_size if body_bytes - total_expected == sxd_size else 0
        
        gate_up_flat = q4s.decode_sk(
            raw_bytes[gu_start:gu_start + gu_data_size], 
            gu_code, 
            e8p_table
        )
        
        # Reshape to [2*n_ff, n_embd]
        gate_up = gate_up_flat.reshape(gu_rows, gu_cols)
        
        # Decode down
        dn_start = gu_start + gu_data_size
        dn_data_size = dn_rows * dn_n_sb * dn_sb_bytes
        
        down_flat = q4s.decode_sk(
            raw_bytes[dn_start:dn_start + dn_data_size], 
            dn_code, 
            e8p_table
        )
        
        # Reshape to [n_embd, n_ff]
        down = down_flat.reshape(dn_rows, dn_cols)
        
        print(f"  SUCCESS! Decoded shapes:")
        print(f"    Gate/Up: {gate_up.shape}")
        print(f"    Down: {down.shape}")
        
        return gate_up, down
        
    except Exception as e:
        print(f"  Decode failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == '__main__':
    strata_path = '/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata'
    
    # Test with first few experts
    for layer in [0, 1]:
        for expert_idx in [0, 1]:
            gate_up, down = decode_expert_simple(strata_path, layer, expert_idx)
            
            if gate_up is not None:
                print(f"\n  Sample values:")
                print(f"    Gate row 0, first 5: {gate_up[0, :5]}")
                print(f"    Down row 0, first 5: {down[0, :5]}")