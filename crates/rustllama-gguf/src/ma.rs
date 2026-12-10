//! MA2 .. MA8 — Apple MLX **affine** weights, re-laid losslessly (`GgmlType::Ma2..Ma8`).
//!
//! `mlx.core.quantize(w, group_size, bits)` (mode "affine", mlx-lm's default) stores a weight
//! as three tensors: the codes as a little-endian bitstream of `bits`-bit fields in `uint32`
//! words, and a scale and a bias per `group_size` weights along the input dimension; a weight
//! is `scale * q + bias`. These types hold the same values in ONE row-major byte stream of
//! blocks of 64 weights of a row, each block its own header and code planes laid out for the
//! kernels (the planes split a code into 4-bit nibbles and 1- / 2-bit planes, as the GGUF
//! formats' kernels already decode):
//!
//! ```text
//! offset 0: f16 scale s     offset 2: f16 bias b     offset 4..: code planes
//! w(i) = s * q(i) + b       i = 0..63 within the block, q(i) unsigned
//! MA2 (20 B): P2[16]           q(j + 16t) = (P2[j] >> 2t) & 3        j 0..15, t 0..3
//! MA3 (28 B): P2[16] + H1[8]   bits 0..1 as MA2; bit i of the LE u64 H1 = bit 2 of q(i)
//! MA4 (36 B): N[32]            q(j) = N[j] & 15, q(j+16) = N[j] >> 4,
//!                              q(32+j) = N[16+j] & 15, q(48+j) = N[16+j] >> 4   (j 0..15)
//! MA5 (44 B): N[32] + H1[8]    bits 0..3 as MA4; bit 4 in H1 as MA3's bit 2
//! MA6 (52 B): N[32] + P2[16]   bits 0..3 as MA4; bits 4..5 in P2 as MA2's codes
//! MA8 (68 B): Q[64]            q(i) = Q[i]
//! ```
//!
//! MA4 is two Q4_1 code arrays under one header; every block size is a multiple of 4, so a
//! 4-aligned row keeps every block's words aligned. Group 64 is mlx-lm's default; a group of
//! 128 is two blocks with the same header (exact). The header is f16: MLX scales and biases
//! stored as bf16 / f32 are rounded to f16 by the importer (exact for bf16 except in f16's
//! subnormal range, |v| < 6.1e-5, where at most the low bits of tiny values are lost).
//!
//! This module is the reference every kernel is graded against: [`code`] / [`dequant_ma`]
//! read the layout, [`pack_block`] writes it, [`encode_ma`] quantizes f32 rows (affine
//! min / max per 64 — synthetic tests and `quantize --type ma4`; the MLX importer re-lays
//! MLX's own codes through [`pack_block`] instead).

use half::f16;

use crate::GgmlType;

/// Weights a block.
pub const BLOCK: usize = 64;

/// Code bits of an MA type, or `None` for another type.
pub fn bits_of(t: GgmlType) -> Option<u32> {
    Some(match t {
        GgmlType::Ma2 => 2,
        GgmlType::Ma3 => 3,
        GgmlType::Ma4 => 4,
        GgmlType::Ma5 => 5,
        GgmlType::Ma6 => 6,
        GgmlType::Ma8 => 8,
        _ => return None,
    })
}

/// The MA type of `bits`-bit codes (2, 3, 4, 5, 6 or 8).
pub fn type_of(bits: u32) -> Option<GgmlType> {
    Some(match bits {
        2 => GgmlType::Ma2,
        3 => GgmlType::Ma3,
        4 => GgmlType::Ma4,
        5 => GgmlType::Ma5,
        6 => GgmlType::Ma6,
        8 => GgmlType::Ma8,
        _ => return None,
    })
}

/// Bytes a block of `bits`-bit codes: the 4-byte header and 64 · bits / 8 bytes of planes.
pub const fn block_bytes(bits: u32) -> usize {
    4 + BLOCK * bits as usize / 8
}

#[inline]
fn p2(p: &[u8], i: usize) -> u8 {
    (p[i % 16] >> (2 * (i / 16))) & 3
}

#[inline]
fn h1(p: &[u8], i: usize) -> u8 {
    (p[i / 8] >> (i % 8)) & 1
}

#[inline]
fn nib(p: &[u8], i: usize) -> u8 {
    let b = p[16 * (i / 32) + i % 16];
    if i % 32 < 16 {
        b & 15
    } else {
        b >> 4
    }
}

/// Code `i` (0..64) of a block's code planes (`block[4..]`), for `bits`-bit codes.
#[inline]
pub fn code(bits: u32, planes: &[u8], i: usize) -> u8 {
    match bits {
        2 => p2(planes, i),
        3 => p2(planes, i) | (h1(&planes[16..], i) << 2),
        4 => nib(planes, i),
        5 => nib(planes, i) | (h1(&planes[32..], i) << 4),
        6 => nib(planes, i) | (p2(&planes[32..], i) << 4),
        8 => planes[i],
        _ => panic!("MA: unsupported code width {bits}"),
    }
}

/// All 64 codes of a block's code planes (`block[4..]`) at once, plane by plane — the form
/// the CPU kernels and [`dequant_ma`] read (the loops vectorize; [`code`] is one at a time).
#[inline]
pub fn unpack_codes(bits: u32, planes: &[u8], q: &mut [u8; BLOCK]) {
    let lo2 = |p: &[u8], q: &mut [u8; BLOCK]| {
        for t in 0..4 {
            for j in 0..16 {
                q[16 * t + j] = (p[j] >> (2 * t)) & 3;
            }
        }
    };
    let nib = |p: &[u8], q: &mut [u8; BLOCK]| {
        for h in 0..2 {
            for j in 0..16 {
                let b = p[16 * h + j];
                q[32 * h + j] = b & 15;
                q[32 * h + 16 + j] = b >> 4;
            }
        }
    };
    let or_h1 = |p: &[u8], q: &mut [u8; BLOCK], shift: u32| {
        let h = u64::from_le_bytes(p[..8].try_into().expect("8 bytes"));
        for (i, c) in q.iter_mut().enumerate() {
            *c |= (((h >> i) & 1) as u8) << shift;
        }
    };
    match bits {
        2 => lo2(planes, q),
        3 => {
            lo2(planes, q);
            or_h1(&planes[16..], q, 2);
        }
        4 => nib(planes, q),
        5 => {
            nib(planes, q);
            or_h1(&planes[32..], q, 4);
        }
        6 => {
            nib(planes, q);
            let p = &planes[32..];
            for t in 0..4 {
                for j in 0..16 {
                    q[16 * t + j] |= ((p[j] >> (2 * t)) & 3) << 4;
                }
            }
        }
        8 => q.copy_from_slice(&planes[..BLOCK]),
        _ => panic!("MA: unsupported code width {bits}"),
    }
}

/// A block's header: (scale, bias) as f32.
#[inline]
pub fn header(block: &[u8]) -> (f32, f32) {
    (
        f16::from_le_bytes([block[0], block[1]]).to_f32(),
        f16::from_le_bytes([block[2], block[3]]).to_f32(),
    )
}

/// Write one block: the header and the 64 codes (each `< 1 << bits`) into `out`
/// (`block_bytes(bits)` bytes).
pub fn pack_block(bits: u32, scale: f16, bias: f16, codes: &[u8; BLOCK], out: &mut [u8]) {
    assert_eq!(out.len(), block_bytes(bits), "MA{bits}: block size");
    out.fill(0);
    out[..2].copy_from_slice(&scale.to_le_bytes());
    out[2..4].copy_from_slice(&bias.to_le_bytes());
    let p = &mut out[4..];
    let put_p2 = |p: &mut [u8], i: usize, v: u8| p[i % 16] |= (v & 3) << (2 * (i / 16));
    let put_h1 = |p: &mut [u8], i: usize, v: u8| p[i / 8] |= (v & 1) << (i % 8);
    let put_nib = |p: &mut [u8], i: usize, v: u8| {
        let k = 16 * (i / 32) + i % 16;
        p[k] |= if i % 32 < 16 { v & 15 } else { (v & 15) << 4 };
    };
    for (i, &q) in codes.iter().enumerate() {
        debug_assert!(
            u32::from(q) < (1u32 << bits),
            "MA{bits}: code {q} out of range"
        );
        match bits {
            2 => put_p2(p, i, q),
            3 => {
                put_p2(p, i, q);
                put_h1(&mut p[16..], i, q >> 2);
            }
            4 => put_nib(p, i, q),
            5 => {
                put_nib(p, i, q);
                put_h1(&mut p[32..], i, q >> 4);
            }
            6 => {
                put_nib(p, i, q);
                put_p2(&mut p[32..], i, q >> 4);
            }
            8 => p[i] = q,
            _ => panic!("MA: unsupported code width {bits}"),
        }
    }
}

/// Dequantize MA blocks of `bits`-bit codes to f32 (`out.len()` = 64 · blocks).
pub fn dequant_ma(bits: u32, bytes: &[u8], out: &mut [f32]) {
    let bb = block_bytes(bits);
    debug_assert_eq!(bytes.len() % bb, 0);
    debug_assert_eq!(out.len(), bytes.len() / bb * BLOCK);
    for (blk, o) in bytes.chunks_exact(bb).zip(out.as_chunks_mut::<BLOCK>().0) {
        let (s, b) = header(blk);
        let mut q = [0u8; BLOCK];
        unpack_codes(bits, &blk[4..], &mut q);
        for (v, &c) in o.iter_mut().zip(&q) {
            *v = s * f32::from(c) + b;
        }
    }
}

/// Quantize f32 rows (`src.len()` a multiple of 64) to MA blocks of `bits`-bit codes:
/// per 64 weights, bias = min, scale = (max - min) / (2^bits - 1), both rounded to f16 first
/// and the codes chosen against the rounded values.
pub fn encode_ma(bits: u32, src: &[f32], dst: &mut [u8]) {
    let bb = block_bytes(bits);
    assert_eq!(
        src.len() % BLOCK,
        0,
        "MA{bits}: length not a multiple of 64"
    );
    assert_eq!(
        dst.len(),
        src.len() / BLOCK * bb,
        "MA{bits}: destination size"
    );
    let qmax = ((1u32 << bits) - 1) as f32;
    for (xs, out) in src
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .zip(dst.chunks_exact_mut(bb))
    {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for &x in xs {
            lo = lo.min(x);
            hi = hi.max(x);
        }
        if !lo.is_finite() || !hi.is_finite() {
            lo = 0.0;
            hi = 0.0;
        }
        let b16 = f16::from_f32(lo);
        let s16 = f16::from_f32((hi - lo) / qmax);
        let (s, b) = (s16.to_f32(), b16.to_f32());
        let mut codes = [0u8; BLOCK];
        if s > 0.0 {
            for (c, &x) in codes.iter_mut().zip(xs) {
                *c = ((x - b) / s).round().clamp(0.0, qmax) as u8;
            }
        }
        pack_block(bits, s16, b16, &codes, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every code width round-trips every code at every position through `pack_block` /
    /// `code`, and the block sizes are the spec's.
    #[test]
    fn layout_round_trips() {
        let sizes = [(2, 20), (3, 28), (4, 36), (5, 44), (6, 52), (8, 68)];
        for (bits, size) in sizes {
            assert_eq!(block_bytes(bits), size);
            let mut s = 0x2545F4914F6CDD1Du64;
            for _ in 0..64 {
                let mut codes = [0u8; BLOCK];
                for c in codes.iter_mut() {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    *c = (s % (1u64 << bits)) as u8;
                }
                let mut blk = vec![0u8; size];
                pack_block(
                    bits,
                    f16::from_f32(0.5),
                    f16::from_f32(-1.0),
                    &codes,
                    &mut blk,
                );
                for (i, &c) in codes.iter().enumerate() {
                    assert_eq!(code(bits, &blk[4..], i), c, "MA{bits} code {i}");
                }
                let mut q = [0u8; BLOCK];
                unpack_codes(bits, &blk[4..], &mut q);
                assert_eq!(q, codes, "MA{bits} unpack_codes");
                let mut out = [0f32; BLOCK];
                dequant_ma(bits, &blk, &mut out);
                for (i, &c) in codes.iter().enumerate() {
                    assert_eq!(out[i], 0.5 * f32::from(c) - 1.0);
                }
            }
        }
    }

    /// The spec's MA4 nibble order and the MA3 / MA5 / MA6 plane positions, byte for byte.
    #[test]
    fn layout_matches_spec_bytes() {
        let codes: [u8; BLOCK] = std::array::from_fn(|i| i as u8);
        let mut b4 = vec![0u8; 36];
        pack_block(4, f16::ONE, f16::ZERO, &codes.map(|c| c & 15), &mut b4);
        for j in 0..16 {
            assert_eq!(b4[4 + j], (j as u8 & 15) | (((j + 16) as u8 & 15) << 4));
            assert_eq!(
                b4[20 + j],
                ((32 + j) as u8 & 15) | (((48 + j) as u8 & 15) << 4)
            );
        }
        let mut b6 = vec![0u8; 52];
        pack_block(6, f16::ONE, f16::ZERO, &codes, &mut b6);
        for j in 0..16 {
            let want: u8 = (0..4)
                .map(|t| (((j + 16 * t) as u8 >> 4) & 3) << (2 * t))
                .sum();
            assert_eq!(b6[36 + j], want);
        }
        let mut b5 = vec![0u8; 44];
        pack_block(5, f16::ONE, f16::ZERO, &codes.map(|c| c & 31), &mut b5);
        let hi = u64::from_le_bytes(b5[36..44].try_into().unwrap());
        for i in 0..64 {
            assert_eq!((hi >> i) & 1, u64::from((i as u8 & 31) >> 4));
        }
        let mut b3 = vec![0u8; 28];
        pack_block(3, f16::ONE, f16::ZERO, &codes.map(|c| c & 7), &mut b3);
        let hi = u64::from_le_bytes(b3[20..28].try_into().unwrap());
        for i in 0..64 {
            assert_eq!((hi >> i) & 1, u64::from((i as u8 & 7) >> 2));
        }
    }

    /// The encoder's error is at most half a step (plus the f16 header rounding).
    #[test]
    fn encode_error_is_bounded() {
        let xs: Vec<f32> = (0..256)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 61.0)
            .collect();
        for bits in [2, 3, 4, 5, 6, 8] {
            let mut blk = vec![0u8; xs.len() / BLOCK * block_bytes(bits)];
            encode_ma(bits, &xs, &mut blk);
            let mut out = vec![0f32; xs.len()];
            dequant_ma(bits, &blk, &mut out);
            for (g, (x, y)) in xs.chunks(BLOCK).zip(out.chunks(BLOCK)).enumerate() {
                let (lo, hi) = x
                    .iter()
                    .fold((f32::MAX, f32::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
                let step = (hi - lo) / ((1u32 << bits) - 1) as f32;
                for (a, b) in x.iter().zip(y) {
                    assert!(
                        (a - b).abs() <= 0.5 * step + 2e-3,
                        "MA{bits} group {g}: {a} vs {b}"
                    );
                }
            }
        }
    }
}
