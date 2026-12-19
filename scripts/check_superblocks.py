#!/usr/bin/env python3
"""Check all superblocks in an expert for validity."""
import sys
sys.path.insert(0, '/home/mcs/.local/share/strata/terminal/0.1.79/tools')
import qwen4_strata_reader as q4s
import numpy as np

def check_superblocks(strata_path: str, layer: int, expert_idx: int):
    S = q4s.Strata(strata_path)
    
    ent, raw_bytes = S.expert_raw(layer, expert_idx)
    raw = bytes(raw_bytes)
    
    eid, gu_code_id, dn_code_id, cl, fl, offset, body_bytes, dno, a0, a1 = ent
    
    gu_code = q4s.ID_TO_NAME.get(gu_code_id)
    dn_code = q4s.ID_TO_NAME.get(dn_code_id)
    
    print(f"Expert ({layer}, {expert_idx}): GU={gu_code} DN={dn_code}")
    
    # Check gate/up superblocks
    QK_S = 256
    gu_sb_b = q4s.SB_BYTES[gu_code]
    n_embd = 2048
    gu_rows = 1024  # 2 * n_ff
    gu_n_sb_per_row = n_embd // QK_S  # 8
    total_gu_sbs = gu_rows * gu_n_sb_per_row
    
    print(f"\nChecking {total_gu_sbs} gate/up superblocks ({gu_sb_b} bytes each):")
    
    bad_count = 0
    for i in range(total_gu_sbs):
        sb_offset = i * gu_sb_b
        if sb_offset + gu_sb_b > len(raw):
            print(f"  SB {i}: OUT OF BOUNDS!")
            break
            
        sb = raw[sb_offset:sb_offset + gu_sb_b]
        
        # Parse D and u
        d_bits = int.from_bytes(sb[:2], 'little')
        D_fp16 = np.float16(d_bits)
        D_f32 = float(D_fp16)
        u_vals = np.frombuffer(sb[2:6], dtype=np.uint8)
        
        # Check for issues
        if np.isnan(D_f32) or np.isinf(D_f32):
            print(f"  SB {i}: Invalid D={D_f32}")
            bad_count += 1
        
        if any(u_vals == 0):
            # u=0 means eff=0, which is OK but worth noting
            pass
        
        # Try decoding this superblock
        try:
            decoded = q4s.decode_sk(sb, gu_code, S.e8p)
            if np.isnan(decoded).any() or np.isinf(decoded).any():
                print(f"  SB {i}: Decoded has NaN/Inf! D={D_f32}, u={u_vals}")
                bad_count += 1
        except Exception as e:
            print(f"  SB {i}: Decode error: {e}")
            bad_count += 1
    
    print(f"\nBad superblocks: {bad_count} / {total_gu_sbs}")
    
    if bad_count == 0:
        print("All gate/up superblocks look valid!")

if __name__ == '__main__':
    strata_path = '/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata'
    check_superblocks(strata_path, 0, 0)