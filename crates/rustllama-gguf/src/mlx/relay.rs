//! Re-laying MLX-stored weights into GGUF block formats, row by row.
//!
//! MLX's affine quantization stores a weight row as `bits`-wide unsigned codes packed
//! LSB-first into little-endian u32 words (a row of K codes is `K * bits / 32` words, so
//! every row starts on a word), plus one scale and one bias per `group_size` codes:
//! `w = scale * q + bias`. The block formats here hold the SAME codes, scales and
//! biases — only the bit layout moves — so the re-lay is exact except for the scale /
//! bias header, which the GGUF blocks keep as f16 (a bf16 / f32 header rounds where its
//! value is not an f16: only f16-subnormal magnitudes in practice; counted).
//!
//! The micro-scaled modes (`mxfp4`, `nvfp4`, `mxfp8`) keep their codes and their one
//! scale byte per group: the GGUF blocks are `[codes][scale byte]`, in MLX's own element
//! order (element `2m` in byte `m`'s low nibble).

use half::f16;

use super::st::StDtype;

/// What an affine-quantized MLX weight becomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AffineTarget {
    /// 32-weight blocks `{d, m, 16 nibble bytes}` (4-bit codes; any group of 32 / 64 / 128).
    Q4_1,
    /// 32-weight blocks `{d, m, qh, 16 nibble bytes}` (5-bit codes).
    Q5_1,
    /// The MLX-affine block formats (64 weights a block, `bits` 2 / 3 / 4 / 5 / 6 / 8).
    Ma(u32),
    /// Dequantized to f16 (`scale * q + bias` in f32, rounded): no block format holds
    /// these codes exactly.
    F16,
}

impl AffineTarget {
    /// Bytes of a row of `k` weights.
    pub(crate) fn row_bytes(self, k: usize) -> usize {
        match self {
            AffineTarget::Q4_1 => k / 32 * 20,
            AffineTarget::Q5_1 => k / 32 * 24,
            AffineTarget::Ma(b) => k / 64 * ma_block_bytes(b),
            AffineTarget::F16 => k * 2,
        }
    }
}

/// Bytes of one MA<bits> block (64 weights).
pub(crate) fn ma_block_bytes(bits: u32) -> usize {
    match bits {
        2 => 20,
        3 => 28,
        4 => 36,
        5 => 44,
        6 => 52,
        8 => 68,
        _ => 0,
    }
}

/// Unpack `out.len()` codes of `bits` bits, LSB-first, starting at bit 0 of `src`.
#[inline]
pub(crate) fn unpack_codes(src: &[u8], bits: u32, out: &mut [u8]) {
    if bits == 8 {
        out.copy_from_slice(&src[..out.len()]);
        return;
    }
    if bits == 4 {
        for (pair, &b) in out.chunks_mut(2).zip(src) {
            pair[0] = b & 15;
            if pair.len() > 1 {
                pair[1] = b >> 4;
            }
        }
        return;
    }
    let mask = (1u64 << bits) - 1;
    let mut acc = 0u64;
    let mut have = 0u32;
    let mut bytes = src.iter();
    for o in out.iter_mut() {
        while have < bits {
            acc |= (*bytes.next().unwrap_or(&0) as u64) << have;
            have += 8;
        }
        *o = (acc & mask) as u8;
        acc >>= bits;
        have -= bits;
    }
}

/// A per-group scale or bias vector as stored (f32 / f16 / bf16), read as f32.
#[derive(Clone, Copy)]
pub(crate) struct Header<'a> {
    pub bytes: &'a [u8],
    pub dtype: StDtype,
}

impl Header<'_> {
    #[inline]
    pub(crate) fn get(&self, i: usize) -> f32 {
        match self.dtype {
            StDtype::F32 => f32::from_le_bytes(self.bytes[4 * i..4 * i + 4].try_into().unwrap()),
            StDtype::F16 => f16::from_le_bytes([self.bytes[2 * i], self.bytes[2 * i + 1]]).to_f32(),
            StDtype::BF16 => {
                half::bf16::from_le_bytes([self.bytes[2 * i], self.bytes[2 * i + 1]]).to_f32()
            }
            _ => 0.0,
        }
    }
}

/// `v` as the f16 a block header stores, counting a rounding.
#[inline]
fn header_f16(v: f32, inexact: &mut u64) -> [u8; 2] {
    let h = f16::from_f32(v);
    if h.to_f32() != v && !v.is_nan() {
        *inexact += 1;
    }
    h.to_le_bytes()
}

/// One row of an affine-quantized MLX weight.
pub(crate) struct AffineRow<'a> {
    /// The row's packed codes (`k * bits / 8` bytes).
    pub codes: &'a [u8],
    pub scales: Header<'a>,
    pub biases: Header<'a>,
    /// Index of the row's first group in `scales` / `biases`.
    pub g0: usize,
    pub k: usize,
    pub bits: u32,
    pub group: usize,
}

/// Re-lay one row into `out` (exactly `target.row_bytes(row.k)` bytes). Returns the
/// number of header values that rounded on the way to f16.
pub(crate) fn relay_affine_row(target: AffineTarget, row: &AffineRow, out: &mut [u8]) -> u64 {
    debug_assert_eq!(out.len(), target.row_bytes(row.k));
    let mut inexact = 0u64;
    let mut q = [0u8; 64];
    match target {
        AffineTarget::Q4_1 | AffineTarget::Q5_1 => {
            let bb = if target == AffineTarget::Q4_1 { 20 } else { 24 };
            let code_bytes = 32 * row.bits as usize / 8;
            for (c, blk) in out.chunks_exact_mut(bb).enumerate() {
                unpack_codes(
                    &row.codes[c * code_bytes..(c + 1) * code_bytes],
                    row.bits,
                    &mut q[..32],
                );
                let g = row.g0 + c * 32 / row.group;
                blk[0..2].copy_from_slice(&header_f16(row.scales.get(g), &mut inexact));
                blk[2..4].copy_from_slice(&header_f16(row.biases.get(g), &mut inexact));
                let qs_at = if target == AffineTarget::Q4_1 { 4 } else { 8 };
                for j in 0..16 {
                    blk[qs_at + j] = (q[j] & 15) | (q[j + 16] & 15) << 4;
                }
                if target == AffineTarget::Q5_1 {
                    let qh = (0..32).fold(0u32, |h, j| h | (((q[j] >> 4) & 1) as u32) << j);
                    blk[4..8].copy_from_slice(&qh.to_le_bytes());
                }
            }
        }
        AffineTarget::Ma(bits) => {
            debug_assert_eq!(bits, row.bits);
            let bb = ma_block_bytes(bits);
            let code_bytes = 64 * bits as usize / 8;
            for (c, blk) in out.chunks_exact_mut(bb).enumerate() {
                unpack_codes(
                    &row.codes[c * code_bytes..(c + 1) * code_bytes],
                    bits,
                    &mut q,
                );
                let g = row.g0 + c * 64 / row.group;
                blk[0..2].copy_from_slice(&header_f16(row.scales.get(g), &mut inexact));
                blk[2..4].copy_from_slice(&header_f16(row.biases.get(g), &mut inexact));
                write_ma_payload(bits, &q, &mut blk[4..]);
            }
        }
        AffineTarget::F16 => {
            let code_bytes = row.group * row.bits as usize / 8;
            let mut qg = vec![0u8; row.group];
            for (c, dst) in out.chunks_exact_mut(row.group * 2).enumerate() {
                unpack_codes(
                    &row.codes[c * code_bytes..(c + 1) * code_bytes],
                    row.bits,
                    &mut qg,
                );
                let s = row.scales.get(row.g0 + c);
                let b = row.biases.get(row.g0 + c);
                for (o, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(&qg) {
                    o.copy_from_slice(&f16::from_f32(s * v as f32 + b).to_le_bytes());
                }
            }
        }
    }
    inexact
}

/// The code planes of one MA<bits> block (everything after the 4-byte header).
pub(crate) fn write_ma_payload(bits: u32, q: &[u8; 64], out: &mut [u8]) {
    // Low 2 bits, four 16-element planes per byte (MA2 / MA3).
    let p2 = |shift: u32, out: &mut [u8]| {
        for j in 0..16 {
            out[j] = (0..4).fold(0u8, |b, t| b | ((q[j + 16 * t] >> shift) & 3) << (2 * t));
        }
    };
    // Low 4 bits, two Q4_1-ordered 32-halves (MA4 / MA5 / MA6).
    let n4 = |out: &mut [u8]| {
        for j in 0..16 {
            out[j] = (q[j] & 15) | (q[j + 16] & 15) << 4;
            out[16 + j] = (q[32 + j] & 15) | (q[48 + j] & 15) << 4;
        }
    };
    // One bit of every code, a LE u64.
    let h1 = |bit: u32, out: &mut [u8]| {
        let h = (0..64).fold(0u64, |h, i| h | (((q[i] >> bit) & 1) as u64) << i);
        out[..8].copy_from_slice(&h.to_le_bytes());
    };
    match bits {
        2 => p2(0, &mut out[..16]),
        3 => {
            p2(0, &mut out[..16]);
            h1(2, &mut out[16..24]);
        }
        4 => n4(&mut out[..32]),
        5 => {
            n4(&mut out[..32]);
            h1(4, &mut out[32..40]);
        }
        6 => {
            n4(&mut out[..32]);
            p2(4, &mut out[32..48]);
        }
        8 => out[..64].copy_from_slice(q),
        _ => unreachable!("MA{bits}"),
    }
}

/// Reference decode of MA<bits> blocks (the spec, scalar): `w = s * q + b`.
#[cfg(test)]
pub(crate) fn dequant_ma_ref(bits: u32, bytes: &[u8], out: &mut [f32]) {
    let bb = ma_block_bytes(bits);
    for (blk, o) in bytes.chunks_exact(bb).zip(out.as_chunks_mut::<64>().0) {
        let s = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let b = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let p = &blk[4..];
        let h1 =
            |at: usize, i: usize| (u64::from_le_bytes(p[at..at + 8].try_into().unwrap()) >> i) & 1;
        for (i, w) in o.iter_mut().enumerate() {
            let (j, t) = (i % 16, i / 16);
            let lo2 = || ((p[j] >> (2 * t)) & 3) as u64;
            let n = || {
                let byte = p[(i / 32) * 16 + i % 16];
                (if (i / 16) % 2 == 0 {
                    byte & 15
                } else {
                    byte >> 4
                }) as u64
            };
            let q = match bits {
                2 => lo2(),
                3 => lo2() | h1(16, i) << 2,
                4 => n(),
                5 => n() | h1(32, i) << 4,
                6 => n() | (((p[32 + j] >> (2 * t)) & 3) as u64) << 4,
                8 => p[i] as u64,
                _ => unreachable!(),
            };
            *w = s * q as f32 + b;
        }
    }
}

/// Micro-scaled MLX modes: codes + one scale byte per group, no bias.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Micro {
    /// E2M1 codes, E8M0 scale per 32 (our `Mxfp4`, 17-byte blocks).
    Mxfp4,
    /// E2M1 codes, E4M3 scale per 16 (our `Nvfp4`, 9-byte blocks).
    Nvfp4,
    /// E4M3 codes, E8M0 scale per 32 (our `Mxfp8`, 33-byte blocks).
    Mxfp8,
}

impl Micro {
    pub(crate) fn group(self) -> usize {
        match self {
            Micro::Mxfp4 | Micro::Mxfp8 => 32,
            Micro::Nvfp4 => 16,
        }
    }
    pub(crate) fn bits(self) -> usize {
        match self {
            Micro::Mxfp4 | Micro::Nvfp4 => 4,
            Micro::Mxfp8 => 8,
        }
    }
    pub(crate) fn row_bytes(self, k: usize) -> usize {
        k / self.group() * (self.group() * self.bits() / 8 + 1)
    }
}

/// Re-lay one micro-scaled row: each group's code bytes, then its scale byte.
pub(crate) fn relay_micro_row(mode: Micro, codes: &[u8], scales: &[u8], out: &mut [u8]) {
    let cb = mode.group() * mode.bits() / 8;
    for ((blk, c), &s) in out
        .chunks_exact_mut(cb + 1)
        .zip(codes.chunks_exact(cb))
        .zip(scales)
    {
        blk[..cb].copy_from_slice(c);
        blk[cb] = s;
    }
}

#[cfg(test)]
pub(crate) mod tests_support {
    /// Pack codes LSB-first the way MLX does (`bits`-wide fields in u32 words).
    pub(crate) fn pack(codes: &[u8], bits: u32) -> Vec<u8> {
        let mut words = vec![0u32; (codes.len() * bits as usize).div_ceil(32)];
        for (i, &c) in codes.iter().enumerate() {
            let bit = i * bits as usize;
            let (w, s) = (bit / 32, bit % 32);
            words[w] |= (c as u32) << s;
            if s + bits as usize > 32 {
                words[w + 1] |= (c as u32) >> (32 - s);
            }
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::tests_support::pack;
    use super::*;

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    #[test]
    fn unpack_matches_pack_every_width() {
        let mut seed = 7;
        for bits in [2u32, 3, 4, 5, 6, 8] {
            let codes: Vec<u8> = (0..640)
                .map(|_| (lcg(&mut seed) % (1 << bits)) as u8)
                .collect();
            let packed = pack(&codes, bits);
            let mut out = vec![0u8; codes.len()];
            unpack_codes(&packed, bits, &mut out);
            assert_eq!(out, codes, "bits {bits}");
        }
    }

    /// Every block format re-lays the codes and headers exactly: its decode equals MLX's
    /// `scale * q + bias` (with f16 headers) element for element.
    #[test]
    fn affine_relay_is_exact() {
        let mut seed = 11;
        let k = 256;
        for (bits, group, target) in [
            (4, 64, AffineTarget::Q4_1),
            (4, 32, AffineTarget::Q4_1),
            (4, 128, AffineTarget::Q4_1),
            (5, 64, AffineTarget::Q5_1),
            (2, 64, AffineTarget::Ma(2)),
            (3, 64, AffineTarget::Ma(3)),
            (4, 64, AffineTarget::Ma(4)),
            (5, 64, AffineTarget::Ma(5)),
            (6, 64, AffineTarget::Ma(6)),
            (8, 64, AffineTarget::Ma(8)),
            (6, 128, AffineTarget::Ma(6)),
            (3, 64, AffineTarget::F16),
        ] {
            let codes: Vec<u8> = (0..k)
                .map(|_| (lcg(&mut seed) % (1 << bits)) as u8)
                .collect();
            let packed = pack(&codes, bits);
            let ng = k / group;
            // f16-exact headers, stored as bf16 where bf16 holds them too.
            let sc: Vec<f32> = (0..ng).map(|g| 0.0078125 * (1 + g) as f32).collect();
            let bi: Vec<f32> = (0..ng).map(|g| -0.25 + 0.03125 * g as f32).collect();
            let to_bf16 = |v: &[f32]| -> Vec<u8> {
                v.iter()
                    .flat_map(|&x| half::bf16::from_f32(x).to_le_bytes())
                    .collect()
            };
            let (sb, bb) = (to_bf16(&sc), to_bf16(&bi));
            let row = AffineRow {
                codes: &packed,
                scales: Header {
                    bytes: &sb,
                    dtype: StDtype::BF16,
                },
                biases: Header {
                    bytes: &bb,
                    dtype: StDtype::BF16,
                },
                g0: 0,
                k,
                bits,
                group,
            };
            let mut out = vec![0u8; target.row_bytes(k)];
            let inexact = relay_affine_row(target, &row, &mut out);
            assert_eq!(inexact, 0);
            let mut got = vec![0f32; k];
            match target {
                AffineTarget::Q4_1 => crate::dequant::dequant_q4_1(&out, &mut got),
                AffineTarget::Q5_1 => crate::dequant::dequant_q5_1(&out, &mut got),
                AffineTarget::Ma(b) => dequant_ma_ref(b, &out, &mut got),
                AffineTarget::F16 => crate::dequant::dequant_f16(&out, &mut got),
            }
            for i in 0..k {
                let want = sc[i / group] * codes[i] as f32 + bi[i / group];
                let want = if target == AffineTarget::F16 {
                    f16::from_f32(want).to_f32()
                } else {
                    want
                };
                assert_eq!(got[i], want, "bits {bits} group {group} {target:?} i {i}");
            }
        }
    }

    #[test]
    fn micro_relay_keeps_codes_then_scale() {
        let codes: Vec<u8> = (0..32).collect();
        let scales = [127u8, 128];
        let mut out = vec![0u8; Micro::Mxfp4.row_bytes(64)];
        relay_micro_row(Micro::Mxfp4, &codes, &scales, &mut out);
        assert_eq!(&out[..16], &codes[..16]);
        assert_eq!(out[16], 127);
        assert_eq!(&out[17..33], &codes[16..]);
        assert_eq!(out[33], 128);
    }
}
