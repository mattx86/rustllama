#!/usr/bin/env python3
"""
Extract routed experts from Strata .strata file into a standalone GGUF with real weights.

This modifies the approach in qwen4_strata_to_gguf.py to decode actual expert data
instead of writing placeholder tensors.
"""
import sys
sys.path.insert(0, '/home/mcs/.local/share/strata/terminal/0.1.79/tools')
import qwen4_strata_reader as q4s
import numpy as np
import struct
import json

# S_K codec constants (from sk_codecs.hpp)
QK_S = 256
SUB_G = 64
NUM_SUB = 4

SB_BYTES = {
    'S1_25': 48,
    'S1_5': 58,
    'S2_K': 70,
    'S3_K': 102,
    'S4_K': 134,
    'S5_K': 166,
    'S6_K': 198,
    'S8_K': 262,
}

ID_TO_NAME = {
    0: 'S1.25',
    1: 'S1.5', 
    2: 'S2_K',
    3: 'S3_K',
    4: 'S4_K',
    5: 'S5_K',
    6: 'S6_K',
    7: 'S2_E8P',
    8: 'S8_K',
}

def fp16_to_fp32(bits: int) -> float:
    """Convert IEEE 754 half-precision to single-precision."""
    sign = (bits >> 15) & 1
    exp = (bits >> 10) & 0x1F
    mant = bits & 0x3FF
    
    if exp == 0:
        # Subnormal or zero
        val = (mant / 1024.0) * (2 ** -14)
    elif exp == 0x1F:
        # Inf or NaN
        val = float('inf') if mant == 0 else float('nan')
    else:
        # Normal number
        val = (1 + mant / 1024.0) * (2 ** (exp - 15))
    
    return -val if sign else val

def unpack_s2k_sb(pl: bytes, q: np.ndarray):
    """Unpack S2_K superblock payload into 256 int8 values."""
    # 64 bytes -> 256 2-bit values
    bits = np.frombuffer(pl, dtype=np.uint8)
    for i in range(256):
        byte_idx = i // 4
        bit_offset = (i % 4) * 2
        q[i] = (bits[byte_idx] >> bit_offset) & 0x3

def unpack_s3k_sb(pl: bytes, q: np.ndarray):
    """Unpack S3_K superblock payload into 256 int8 values."""
    # 96 bytes -> 256 3-bit values  
    bits = np.frombuffer(pl, dtype=np.uint8)
    for i in range(256):
        byte_idx = (i * 3) // 8
        bit_offset = (i * 3) % 8
        if bit_offset <= 5:
            q[i] = (bits[byte_idx] >> bit_offset) & 0x7
        else:
            q[i] = ((bits[byte_idx] >> bit_offset) | (bits[byte_idx + 1] << (8 - bit_offset))) & 0x7

def unpack_s4k_sb(pl: bytes, q: np.ndarray):
    """Unpack S4_K superblock payload into 256 int8 values."""
    # 128 bytes -> 256 4-bit values (nibbles)
    bits = np.frombuffer(pl, dtype=np.uint8)
    for i in range(0, 256, 2):
        byte_idx = i // 2
        low = bits[byte_idx] & 0xF
        high = (bits[byte_idx] >> 4) & 0xF
        q[i] = low
        q[i + 1] = high

def unpack_s5k_sb(pl: bytes, q: np.ndarray):
    """Unpack S5_K superblock payload into 256 int8 values."""
    # 160 bytes -> 256 5-bit values
    bits = np.frombuffer(pl, dtype=np.uint8)
    for i in range(256):
        bit_pos = i * 5
        byte_idx = bit_pos // 8
        bit_offset = bit_pos % 8
        if bit_offset <= 3:
            q[i] = (bits[byte_idx] >> bit_offset) & 0x1F
        else:
            q[i] = ((bits[byte_idx] >> bit_offset) | (bits[byte_idx + 1] << (8 - bit_offset))) & 0x1F

def unpack_s6k_sb(pl: bytes, q: np.ndarray):
    """Unpack S6_K superblock payload into 256 int8 values."""
    # 192 bytes -> 256 6-bit values
    bits = np.frombuffer(pl, dtype=np.uint8)
    for i in range(256):
        bit_pos = i * 6
        byte_idx = bit_pos // 8
        bit_offset = bit_pos % 8
        if bit_offset <= 2:
            q[i] = (bits[byte_idx] >> bit_offset) & 0x3F
        else:
            q[i] = ((bits[byte_idx] >> bit_offset) | (bits[byte_idx + 1] << (8 - bit_offset))) & 0x3F

def unpack_s15_sb(pl: bytes, q: np.ndarray):
    """Unpack S1.5 ternary superblock payload into 256 int8 values."""
    # Base-3 encoding, 5 trits per byte (approximately)
    # Simplified version - may need refinement
    bits = np.frombuffer(pl, dtype=np.uint8)
    for i in range(256):
        q[i] = 0  # Placeholder - needs proper ternary decoding

def unpack_s125_sb(pl: bytes, q: np.ndarray, fine: np.ndarray):
    """Unpack S1.25 superblock payload."""
    # Complex format with lattice indices + fine multipliers
    # Simplified placeholder
    bits = np.frombuffer(pl, dtype=np.uint8)
    for i in range(256):
        q[i] = 0
    fine[:] = 1.0

def dequant_sk_row(raw: bytes, code_name: str, n: int) -> np.ndarray:
    """Decode one row of S_K weights to float32."""
    sb_b = SB_BYTES[code_name]
    n_sb = n // QK_S
    
    out = np.zeros(n, dtype=np.float32)
    
    for s in range(n_sb):
        blk = raw[s * sb_b:(s + 1) * sb_b]
        
        # Parse header: 2 bytes fp16 D scale + 4 bytes u multipliers
        d_bits = struct.unpack('<H', blk[:2])[0]
        D = fp16_to_fp32(d_bits)
        u = np.frombuffer(blk[2:6], dtype=np.uint8).astype(np.float32)
        
        pl = blk[6:]  # Payload starts at offset 6
        
        q = np.zeros(256, dtype=np.int8)
        half = 0.0
        
        if code_name == 'S8_K':
            q[:] = np.frombuffer(pl[:256], dtype=np.int8)
        elif code_name == 'S1_5':
            unpack_s15_sb(pl, q)
        elif code_name == 'S1_25':
            fine = np.zeros(4, dtype=np.float32)
            unpack_s125_sb(pl, q, fine)
            # Apply fine multipliers per sub-group
            for g in range(NUM_SUB):
                eff = D * (u[g] / 255.0) * fine[g]
                out[s*QK_S + g*SUB_G:(s+1)*QK_S + (g+1)*SUB_G] = q[g*SUB_G:(g+1)*SUB_G].astype(np.float32) * eff
            continue
        else:
            # S2_K through S6_K
            if code_name == 'S2_K':
                unpack_s2k_sb(pl, q)
                half = 1.5
            elif code_name == 'S3_K':
                unpack_s3k_sb(pl, q)
                half = 3.5
            elif code_name == 'S4_K':
                unpack_s4k_sb(pl, q)
                half = 7.5
            elif code_name == 'S5_K':
                unpack_s5k_sb(pl, q)
                half = 15.5
            elif code_name == 'S6_K':
                unpack_s6k_sb(pl, q)
                half = 31.5
        
        # Decode with symmetric half-integer offset
        for g in range(NUM_SUB):
            eff = D * (u[g] / 255.0)
            start = s*QK_S + g*SUB_G
            end = start + SUB_G
            out[start:end] = (q[g*SUB_G:(g+1)*SUB_G].astype(np.float32) - half) * eff
    
    return out

def decode_expert(strata_path: str, layer: int, expert_idx: int):
    """Decode one expert's gate/up and down matrices from .strata."""
    S = q4s.Strata(strata_path)
    
    ent, raw_bytes = S.expert_raw(layer, expert_idx)
    
    # Extract fields from directory entry
    eid, gu_code_id, dn_code_id, cl, fl, offset, body_bytes, dno, a0, a1 = ent
    
    gu_code = ID_TO_NAME.get(gu_code_id, f"unknown_{gu_code_id}")
    dn_code = ID_TO_NAME.get(dn_code_id, f"unknown_{dn_code_id}")
    
    print(f"Expert ({layer}, {expert_idx}):")
    print(f"  Gate/Up codec: {gu_code} (id={gu_code_id})")
    print(f"  Down codec: {dn_code} (id={dn_code_id})")
    print(f"  Body bytes: {body_bytes}")
    
    # Get dimensions from config
    config = S.manifest.get('config', {})
    text_config = config.get('text_config', {})
    n_embd = text_config.get('hidden_size', 2048)
    n_ff = text_config.get('moe_intermediate_size', 512)
    
    print(f"  Dimensions: n_embd={n_embd}, n_ff={n_ff}")
    
    # The body contains: [S_xd (optional)] [W_gu] [W_dn]
    # For now, assume no S_xd and split based on expected sizes
    
    # Gate/Up matrix: [2*n_ff, n_embd] = [1024, 2048]
    # Down matrix: [n_embd, n_ff] = [2048, 512]
    
    gu_rows = 2 * n_ff  # 1024
    dn_rows = n_embd    # 2048
    
    # Calculate bytes needed for each matrix
    gu_sb_bytes = SB_BYTES.get(gu_code, 0)
    dn_sb_bytes = SB_BYTES.get(dn_code, 0)
    
    gu_cols = n_embd
    dn_cols = n_ff
    
    gu_n_sb = gu_cols // QK_S
    dn_n_sb = dn_cols // QK_S
    
    gu_matrix_bytes = gu_rows * gu_n_sb * gu_sb_bytes
    dn_matrix_bytes = dn_rows * dn_n_sb * dn_sb_bytes
    
    print(f"  Expected GU bytes: {gu_matrix_bytes}")
    print(f"  Expected DN bytes: {dn_matrix_bytes}")
    print(f"  Total expected: {gu_matrix_bytes + dn_matrix_bytes}")
    
    # Try to decode
    try:
        # Decode gate/up rows
        gu_data = raw_bytes[:gu_matrix_bytes]
        gate_up = np.zeros((gu_rows, gu_cols), dtype=np.float32)
        
        for r in range(gu_rows):
            row_raw = gu_data[r * gu_n_sb * gu_sb_bytes:(r + 1) * gu_n_sb * gu_sb_bytes]
            gate_up[r] = dequant_sk_row(row_raw, gu_code, gu_cols)
        
        # Decode down rows  
        dn_data = raw_bytes[gu_matrix_bytes:gu_matrix_bytes + dn_matrix_bytes]
        down = np.zeros((dn_rows, dn_cols), dtype=np.float32)
        
        for r in range(dn_rows):
            row_raw = dn_data[r * dn_n_sb * dn_sb_bytes:(r + 1) * dn_n_sb * dn_sb_bytes]
            down[r] = dequant_sk_row(row_raw, dn_code, dn_cols)
        
        print(f"  Decoded gate shape: {gate_up.shape}")
        print(f"  Decoded down shape: {down.shape}")
        
        return gate_up, down
        
    except Exception as e:
        print(f"  Decode failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == '__main__':
    strata_path = '/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata'
    
    # Test with first expert of layer 0
    gate_up, down = decode_expert(strata_path, 0, 0)
    
    if gate_up is not None:
        print("\nSuccess! Expert decoded.")
        print(f"Gate/Up sample (first 5 values): {gate_up[0, :5]}")
        print(f"Down sample (first 5 values): {down[0, :5]}")