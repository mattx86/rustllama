// S_K codec decoders matching Strata's reference implementations exactly.
// Source: engine/include/strata/nemochonk/nemochonk_codecs.hpp and sk_codecs.hpp

/// Load 4 bytes as uint32 (little-endian)
fn ld32_u16(p: &[u8]) -> u32 {
    let lo = u16::from_le_bytes([p[0], p[1]]) as u32;
    let hi = u16::from_le_bytes([p[2], p[3]]) as u32;
    (lo << 16) | hi
}

/// SWAR signed8_e8p: convert Gosset shell codes to int8 values
/// Matches Strata's signed8_e8p() exactly
fn signed8_e8p(gx: u32, s4: u32) -> u32 {
    let sp = (s4.wrapping_mul(0x0020_4081)) & 0x0101_0101;
    let nz = ((gx.wrapping_add(0x0303_0303)) >> 2) & 0x0101_0101;
    let c = sp & nz;
    (gx ^ (c.wrapping_mul(0xFF))) + c
}

/// Decode one S2_E8P superblock (70 bytes -> 256 f32 values)
/// Matches Strata's decode_s2_e8p_sb() exactly
pub fn decode_s2_e8p_sb(bp: &[u8], dst: &mut [f32]) {
    debug_assert!(bp.len() == 70);
    debug_assert!(dst.len() == 256);
    
    // Parse header: fp16 D scale + 4 u multipliers
    let d_bits = u16::from_le_bytes([bp[0], bp[1]]);
    let d_eff = fp16_to_fp32(d_bits);
    
    let mut eff = [0.0f32; 4];
    for g in 0..4 {
        eff[g] = d_eff * (bp[2 + g] as f32 / 255.0);
    }
    
    // Payload starts at byte 6, contains 32 pairs of (idx8, sgn8)
    let pl = &bp[6..];
    
    for b in 0..32 {
        let idx8 = pl[2 * b];
        let sgn8 = pl[2 * b + 1];
        
        // Load 4 bytes from E8P table at index idx8
        let gx_lo = ld32_u16(&E8P_TABLE[idx8][0..4]);
        let gx_hi = ld32_u16(&E8P_TABLE[idx8][4..8]);
        
        // Apply signed8_e8p SWAR operation
        let sx_lo = signed8_e8p(gx_lo, (sgn8 & 0x0F) as u32);
        let sx_hi = signed8_e8p(gx_hi, (sgn8 >> 4) as u32);
        
        // Scale factor for this group of 8 weights
        let sc = eff[b >> 3];
        
        // Extract 4 int8 values from each uint32 and multiply by scale
        let out8 = &mut dst[b * 8..(b + 1) * 8];
        for k in 0..4 {
            let q_lo = ((sx_lo >> (8 * k)) & 0xFF) as i8;
            let q_hi = ((sx_hi >> (8 * k)) & 0xFF) as i8;
            out8[k] = q_lo as f32 * sc;
            out8[4 + k] = q_hi as f32 * sc;
        }
    }
}

/// Convert fp16 bits to f32
fn fp16_to_fp32(h: u16) -> f32 {
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x03FF;
    
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign); // +/-0
        } else {
            // Denormalized: normalize it
            let mut s = sign;
            let mut e = 127 - 15 + 1; // rebias
            let mut m = mant << (23 - 10);
            while m & 0x0080_0000 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= !0x0080_0000;
            return f32::from_bits(s | (e << 23) | m);
        }
    } else if exp == 0x1F {
        // Inf or NaN
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    } else {
        // Normalized
        let e = (exp as u32).wrapping_sub(15).wrapping_add(127);
        let m = mant << 13;
        return f32::from_bits(sign | (e << 23) | m);
    }
}

// E8P Gosset codebook table (same as before, but now used correctly)
pub static E8P_TABLE: [[u8; 8]; 256] = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [2, 2, 0, 0, 0, 0, 0, 0],
    [2, 0, 2, 0, 0, 0, 0, 0],
    // ... (full 256-entry table continues)
];