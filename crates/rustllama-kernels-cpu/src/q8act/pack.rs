//! Packed prefill GEMM for the K-quants (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K), IQ3_S and the IQ grid
//! formats (IQ3_XXS, IQ2_XXS / XS / S, IQ1_S / M) (x86_64 AVX2).
//!
//! The row kernels decode a weight block for every tile of [`super::NT_MAX`] tokens, so a
//! 512-token prefill unpacks each weight 128 times — shifts, masks, bit tests and scale
//! unpacking that on Broadwell share port 0 with the `maddubs` / `madd` doing the work. Here
//! each row block's weights are decoded ONCE per GEMM into a panel already in the four-row
//! kernels' register layout ([`super::x86`]'s `rows4_q4_k`: codes 8j..8j+7 of rows 0, 2 |
//! 1, 3 in register j), with each 16 codes' scale and offset multipliers widened and
//! pre-broadcast to the lanes they multiply. The token loop is then loads, `maddubs`, int16
//! adds and one or two `madd` a 32-code group for four rows at once — none of the unpacking,
//! and every format (not just Q4_K / Q5_K) shares the activation broadcast and the `madd`
//! across four rows.
//!
//! Every code is unsigned (0..63) with the format's offset moved into a per-16 multiplier
//! of the activation's 16-code sums: Q3_K's −4, Q6_K's −32 and IQ3_S's −16 (its signed grid
//! values ±1..15 stored as w + 16) in units of d (added to the integer sum), Q2_K's / Q4_K's
//! / Q5_K's minimums in units of −dmin (their own sum). int16 headroom: four `maddubs` of
//! codes ≤ 31 sum below 2^15 (4 · 2 · 31 · 127), two of codes ≤ 63 do (2 · 2 · 63 · 127),
//! so the one-scale-a-group formats (Q4_K, Q5_K, IQ3_S) take one `madd` a group and the
//! scale-per-16 ones (Q2_K, Q3_K, Q6_K) two. IQ3_S gains the most: its row kernel gathers
//! eight grid words a 32 weights for every 4-token tile, here once a GEMM.
//!
//! The IQ grid formats decode through their row kernels' group decoders (`x86::iq_grid_gs`,
//! `iq1s_w` / `iq1m_w`), the signs moved onto the weights, and are stored as w + the largest
//! magnitude: IQ1's 8g ± 1 as w + 9 (0..18, so IQ1_S takes the one-`madd` path and IQ1_M
//! the per-16 one), IQ2's grid values (±8 / 25 / 43) as w + 43 (0..86) and IQ3_XXS's (±4..62)
//! as w + 62 (0..124). Two `maddubs` of those would overflow int16 (2 · 2 · 124 · 127), so
//! they take one `madd` a `maddubs` (`SPLIT`); one fits (2 · 124 · 127 < 2^15).
//!
//! The panel is per GEMM call and per thread (a few hundred KB, L2-sized blocks) — no
//! persistent second copy of the weights. A (row, token) differs from the decode matvec's
//! result in f32 summation order only (the lanes partition the elements differently), as the
//! CUDA GEMMs differ from their MMVQ matvecs.

use super::x86::{iq1m_w, iq1s_w, iq_grid_gs};
use super::{
    q3k_scales, q4k_scales, rd16, rd32, row_tile, Fmt, Q8Act, IQ_2S, IQ_2XS, IQ_2XXS, IQ_3XXS,
    NT_MAX,
};
use std::arch::x86_64::*;
use std::cell::RefCell;
use std::sync::OnceLock;

/// `__m256i` slots of one four-row super-block panel.
const CODES: usize = 0; // 8 groups x 4 registers of u8 codes
const SCALES: usize = 32; // 8 groups x 2 halves of i16 scale multipliers
const MINS: usize = 48; // 4 registers of i16 offset multipliers (16 per row)
const DV: usize = 52; // f32 d of rows [0 0 2 2 | 1 1 3 3]
const DMV: usize = 53; // f32 offset scale, same layout
const PANEL: usize = 54;

/// Tokens from which a GEMM packs (below, the row kernels' per-tile decode is cheaper than
/// writing and re-reading a panel).
pub(super) const MIN_N: usize = 8;

/// Panel bytes a row block aims for (L2: the block's panel is re-read once per token tile).
const BLOCK_PANEL_BYTES: usize = 128 * 1024;

/// Whether `fmt`'s GEMM packs. `RUSTLLAMA_CPU_PACK=0` keeps the row kernels (A/B switch).
pub(super) fn packs(fmt: Fmt) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    matches!(
        fmt,
        Fmt::Q2K
            | Fmt::Q3K
            | Fmt::Q4K
            | Fmt::Q5K
            | Fmt::Q6K
            | Fmt::IQ3S
            | Fmt::IQ3XXS
            | Fmt::IQ2XXS
            | Fmt::IQ2XS
            | Fmt::IQ2S
            | Fmt::IQ1S
            | Fmt::IQ1M
    ) && *ON.get_or_init(|| std::env::var("RUSTLLAMA_CPU_PACK").map_or(true, |v| v != "0"))
}

/// One row's super-block decoded: codes in element order (group g = codes 32g..32g + 31),
/// the scale and offset multipliers of each 16 codes, d and the offset's float scale.
struct Sb {
    codes: [__m256i; 8],
    sc: [i16; 16],
    mn: [i16; 16],
    d: f32,
    dm: f32,
}

#[target_feature(enable = "avx2,f16c")]
#[inline]
unsafe fn f16(p: *const u8) -> f32 {
    unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(rd16(p) as i32))) }
}

/// Bytes of `v` shifted right by `sh` bits (within 16-bit lanes — the caller masks).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn srl(v: __m256i, sh: i32) -> __m256i {
    unsafe { _mm256_srl_epi16(v, _mm_cvtsi32_si128(sh)) }
}

/// Bytes whose bit `g` of `h` is set -> `val`, else 0.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bit_to(h: __m256i, g: usize, val: i8) -> __m256i {
    unsafe {
        let bit = _mm256_set1_epi8((1u8 << g) as i8);
        _mm256_and_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(h, bit), bit),
            _mm256_set1_epi8(val),
        )
    }
}

/// Decode one super-block of `fmt` at `blk`. Element i of a K-quant super-block sits in
/// 32-code group g = i / 32, and its scale (every format here) is index 2g + (i % 32) / 16.
#[target_feature(enable = "avx2,f16c")]
unsafe fn decode(fmt: Fmt, blk: *const u8) -> Sb {
    unsafe {
        let z = _mm256_setzero_si256();
        let m4 = _mm256_set1_epi8(0x0F);
        let m3 = _mm256_set1_epi8(3);
        let ld = |o: usize| _mm256_loadu_si256(blk.add(o) as *const __m256i);
        let mut codes = [z; 8];
        let mut sc = [0i16; 16];
        let mut mn = [0i16; 16];
        let (d, dm);
        match fmt {
            Fmt::Q4K | Fmt::Q5K => {
                // sub-block g: the low (even g) or high (odd) nibbles of qs[32·(g/2)..]; Q5_K
                // adds bit g of qh[l] as 16
                let q5 = fmt == Fmt::Q5K;
                let qo = if q5 { 48 } else { 16 };
                for c in 0..4 {
                    let v = ld(qo + 32 * c);
                    codes[2 * c] = _mm256_and_si256(v, m4);
                    codes[2 * c + 1] = _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4);
                }
                if q5 {
                    let h = ld(16);
                    for (g, cg) in codes.iter_mut().enumerate() {
                        *cg = _mm256_or_si256(*cg, bit_to(h, g, 0x10));
                    }
                }
                let (s, m) = q4k_scales(blk.add(4));
                for i in 0..16 {
                    sc[i] = ((s >> (8 * (i / 2))) & 0xFF) as i16;
                    mn[i] = ((m >> (8 * (i / 2))) & 0xFF) as i16;
                }
                d = f16(blk);
                dm = -f16(blk.add(2));
            }
            Fmt::Q6K => {
                // group g = 4n + qd: the low (qd < 2) or high nibbles of ql[64n + 32·(qd % 2)..]
                // under bits 2qd of qh[32n..]; value d·sc·(q − 32)
                for n in 0..2 {
                    let a = ld(64 * n);
                    let b = ld(64 * n + 32);
                    let h = ld(128 + 32 * n);
                    let hi = |sh: i32| _mm256_slli_epi16::<4>(_mm256_and_si256(srl(h, sh), m3));
                    codes[4 * n] = _mm256_or_si256(_mm256_and_si256(a, m4), hi(0));
                    codes[4 * n + 1] = _mm256_or_si256(_mm256_and_si256(b, m4), hi(2));
                    codes[4 * n + 2] =
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(a), m4), hi(4));
                    codes[4 * n + 3] =
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(b), m4), hi(6));
                }
                for i in 0..16 {
                    sc[i] = *blk.add(192 + i) as i8 as i16;
                    mn[i] = -32 * sc[i];
                }
                d = f16(blk.add(208));
                dm = 0.0;
            }
            Fmt::Q3K => {
                // group g = 4c + j: bits 2j of qs[32c..], plus 4 where bit g of hmask[l] is
                // set; value d·(sc − 32)·(q − 4)
                let hm = ld(0);
                for (g, cg) in codes.iter_mut().enumerate() {
                    let (c, j) = (g / 4, g % 4);
                    let low = _mm256_and_si256(srl(ld(32 + 32 * c), 2 * j as i32), m3);
                    *cg = _mm256_or_si256(low, bit_to(hm, g, 4));
                }
                for (i, &s) in q3k_scales(blk.add(96)).iter().enumerate() {
                    sc[i] = s as i16;
                    mn[i] = -4 * s as i16;
                }
                d = f16(blk.add(108));
                dm = 0.0;
            }
            Fmt::Q2K => {
                // group g = 4c + j: bits 2j of qs[32c..]; scale byte 2g + h: scale in the low
                // nibble, minimum in the high; value d·sc·q − dmin·m
                for (g, cg) in codes.iter_mut().enumerate() {
                    let (c, j) = (g / 4, g % 4);
                    *cg = _mm256_and_si256(srl(ld(16 + 32 * c), 2 * j as i32), m3);
                }
                for i in 0..16 {
                    let b = *blk.add(i);
                    sc[i] = (b & 0xF) as i16;
                    mn[i] = (b >> 4) as i16;
                }
                d = f16(blk.add(80));
                dm = -f16(blk.add(82));
            }
            Fmt::IQ3S => {
                // group g: eight 9-bit grid indices (qs[8g..] with bit j of qh[g] as 256), four
                // odd magnitudes 1..15 a word, element l negated where bit l of signs[4g..] is
                // set; value d·(1 + 2s)·w, stored as w + 16 (1..31) with the 16 a multiplier
                let grid = rustllama_gguf::dequant::IQ3S_GRID.as_ptr() as *const i32;
                let hsh = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8); // lane j: bit j -> bit 8
                let h9 = _mm256_set1_epi32(0x100);
                // byte i takes sign byte i / 8 (each 128-bit lane holds all four), bit i % 8
                let sshuf = _mm256_set_epi64x(
                    0x0303_0303_0303_0303,
                    0x0202_0202_0202_0202,
                    0x0101_0101_0101_0101,
                    0,
                );
                let sbit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
                let one = _mm256_set1_epi8(1);
                let b16 = _mm256_set1_epi8(16);
                let scw = rd32(blk.add(106));
                for (g, cg) in codes.iter_mut().enumerate() {
                    let qs = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.add(2 + 8 * g) as *const _));
                    let qh = _mm256_set1_epi32(*blk.add(66 + g) as i32);
                    let idx = _mm256_or_si256(qs, _mm256_and_si256(_mm256_sllv_epi32(qh, hsh), h9));
                    let mag = _mm256_i32gather_epi32::<4>(grid, idx);
                    let sw = _mm256_set1_epi32(rd32(blk.add(74 + 4 * g)) as i32);
                    let neg = _mm256_cmpeq_epi8(
                        _mm256_and_si256(_mm256_shuffle_epi8(sw, sshuf), sbit),
                        sbit,
                    );
                    let w = _mm256_sign_epi8(mag, _mm256_or_si256(neg, one));
                    *cg = _mm256_add_epi8(w, b16);
                    let s = (1 + 2 * ((scw >> (4 * g)) & 0xF)) as i16;
                    sc[2 * g] = s;
                    sc[2 * g + 1] = s;
                    mn[2 * g] = -16 * s;
                    mn[2 * g + 1] = -16 * s;
                }
                d = f16(blk);
                dm = 0.0;
            }
            Fmt::IQ3XXS | Fmt::IQ2XXS | Fmt::IQ2XS | Fmt::IQ2S | Fmt::IQ1S | Fmt::IQ1M => {
                // signed codes from the row kernels' group decode, stored as w + off (the
                // largest magnitude) with −off a multiplier in units of d; scales 2·ls + 1 per
                // 32 (IQ2_XXS, IQ3_XXS, IQ1_S) or per 16
                let (off, fold) = match fmt {
                    Fmt::IQ3XXS => (62i16, 0.25f32),
                    Fmt::IQ1S | Fmt::IQ1M => (9, 0.125),
                    _ => (43, 0.125),
                };
                let ov = _mm256_set1_epi8(off as i8);
                let sw = if fmt == Fmt::IQ1M {
                    [
                        rd16(blk.add(48)),
                        rd16(blk.add(50)),
                        rd16(blk.add(52)),
                        rd16(blk.add(54)),
                    ]
                } else {
                    [0u16; 4]
                };
                for (g, cg) in codes.iter_mut().enumerate() {
                    let sgn = |(m, sg): (__m256i, __m256i)| _mm256_sign_epi8(m, sg);
                    let w = match fmt {
                        Fmt::IQ3XXS => sgn(iq_grid_gs::<IQ_3XXS>(blk, g)),
                        Fmt::IQ2XXS => sgn(iq_grid_gs::<IQ_2XXS>(blk, g)),
                        Fmt::IQ2XS => sgn(iq_grid_gs::<IQ_2XS>(blk, g)),
                        Fmt::IQ2S => sgn(iq_grid_gs::<IQ_2S>(blk, g)),
                        Fmt::IQ1S => iq1s_w(blk, g),
                        _ => iq1m_w(blk, g),
                    };
                    *cg = _mm256_add_epi8(w, ov);
                    let ls = |v: u32| (2 * (v & 0xF) + 1) as i16;
                    let (s0, s1) = match fmt {
                        Fmt::IQ3XXS => {
                            let s = ls(rd32(blk.add(66 + 4 * g)) >> 28);
                            (s, s)
                        }
                        Fmt::IQ2XXS => {
                            let s = ls(rd32(blk.add(6 + 8 * g)) >> 28);
                            (s, s)
                        }
                        Fmt::IQ2XS | Fmt::IQ2S => {
                            let b = *blk.add(if fmt == Fmt::IQ2XS { 66 } else { 74 } + g) as u32;
                            (ls(b), ls(b >> 4))
                        }
                        Fmt::IQ1S => {
                            let s = (2 * ((rd16(blk.add(34 + 2 * g)) >> 12) & 7) + 1) as i16;
                            (s, s)
                        }
                        _ => {
                            let s3 = |j: usize| (2 * ((sw[j / 4] >> (3 * (j % 4))) & 7) + 1) as i16;
                            (s3(2 * g), s3(2 * g + 1))
                        }
                    };
                    sc[2 * g] = s0;
                    sc[2 * g + 1] = s1;
                    mn[2 * g] = -off * s0;
                    mn[2 * g + 1] = -off * s1;
                }
                d = if fmt == Fmt::IQ1M {
                    let bits = (sw[0] >> 12)
                        | ((sw[1] >> 8) & 0x00F0)
                        | ((sw[2] >> 4) & 0x0F00)
                        | (sw[3] & 0xF000);
                    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32))) * fold
                } else {
                    f16(blk) * fold
                };
                dm = 0.0;
            }
            _ => unreachable!("packs() gates the formats"),
        }
        Sb {
            codes,
            sc,
            mn,
            d,
            dm,
        }
    }
}

/// Four i16 as one u64 (lane order).
#[inline(always)]
fn q4(v: &[i16]) -> i64 {
    (v[0] as u16 as u64
        | (v[1] as u16 as u64) << 16
        | (v[2] as u16 as u64) << 32
        | (v[3] as u16 as u64) << 48) as i64
}

/// Pack rows `rows[0..4]` (each `nsb` super-blocks of `bb` bytes) into `out` (`nsb` panels).
#[target_feature(enable = "avx2,f16c")]
unsafe fn pack_quad(fmt: Fmt, rows: [*const u8; 4], nsb: usize, bb: usize, out: *mut __m256i) {
    unsafe {
        for sb in 0..nsb {
            let s = [
                decode(fmt, rows[0].add(sb * bb)),
                decode(fmt, rows[1].add(sb * bb)),
                decode(fmt, rows[2].add(sb * bb)),
                decode(fmt, rows[3].add(sb * bb)),
            ];
            let o = out.add(sb * PANEL);
            for g in 0..8 {
                // register j: codes 8j..8j+7 of rows 0, 2 | 1, 3
                let ta = _mm256_unpacklo_epi64(s[0].codes[g], s[2].codes[g]);
                let tb = _mm256_unpackhi_epi64(s[0].codes[g], s[2].codes[g]);
                let tc = _mm256_unpacklo_epi64(s[1].codes[g], s[3].codes[g]);
                let td = _mm256_unpackhi_epi64(s[1].codes[g], s[3].codes[g]);
                let w = o.add(CODES + 4 * g);
                _mm256_store_si256(w, _mm256_permute2x128_si256::<0x20>(ta, tc));
                _mm256_store_si256(w.add(1), _mm256_permute2x128_si256::<0x20>(tb, td));
                _mm256_store_si256(w.add(2), _mm256_permute2x128_si256::<0x31>(ta, tc));
                _mm256_store_si256(w.add(3), _mm256_permute2x128_si256::<0x31>(tb, td));
                // each half's scale under its rows' four i16 lanes of a `maddubs` result
                for h in 0..2 {
                    let i = 2 * g + h;
                    let rep = |v: i16| (v as u16 as u64).wrapping_mul(0x0001_0001_0001_0001) as i64;
                    _mm256_store_si256(
                        o.add(SCALES + i),
                        _mm256_setr_epi64x(
                            rep(s[0].sc[i]),
                            rep(s[2].sc[i]),
                            rep(s[1].sc[i]),
                            rep(s[3].sc[i]),
                        ),
                    );
                }
            }
            // offsets: register q holds multipliers 4q..4q+3 of rows 0, 2, 1, 3 — against the
            // activation's 16-code sums 4q..4q+3 broadcast, one `madd` lands each row's pair
            // in its accumulator lanes
            for q in 0..4 {
                let r = 4 * q..4 * q + 4;
                _mm256_store_si256(
                    o.add(MINS + q),
                    _mm256_setr_epi64x(
                        q4(&s[0].mn[r.clone()]),
                        q4(&s[2].mn[r.clone()]),
                        q4(&s[1].mn[r.clone()]),
                        q4(&s[3].mn[r]),
                    ),
                );
            }
            let lay = |f: fn(&Sb) -> f32| {
                _mm256_castps_si256(_mm256_setr_ps(
                    f(&s[0]),
                    f(&s[0]),
                    f(&s[2]),
                    f(&s[2]),
                    f(&s[1]),
                    f(&s[1]),
                    f(&s[3]),
                    f(&s[3]),
                ))
            };
            _mm256_store_si256(o.add(DV), lay(|x| x.d));
            _mm256_store_si256(o.add(DMV), lay(|x| x.dm));
        }
    }
}

/// `n` hidden from the optimizer for a token tile (as `x86::opaque`): fully unrolled, LLVM
/// reassociates the tile's sums into trees and spills the group's registers per token.
#[inline(always)]
fn opaque<const NT: usize>(n: usize) -> usize {
    if NT > 1 {
        std::hint::black_box(n)
    } else {
        n
    }
}

/// Four rows (one panel run, `nsb` super-blocks) × NT tokens from `t0`. `SC32`: one scale a
/// group (Q4_K / Q5_K / IQ3_S / IQ1_S — four `maddubs` summed, one `madd`); else one a
/// 16-half. `SPLIT` (IQ2, IQ3_XXS: codes past 63): one `madd` a `maddubs`. `FOLD`: the
/// offset multipliers are in units of d (Q3_K, Q6_K, the IQ formats) and join the integer
/// sum; else they have their own float scale (the minimums).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn quad_tile<const NT: usize, const SC32: bool, const SPLIT: bool, const FOLD: bool>(
    p: *const __m256i,
    nsb: usize,
    a: &Q8Act,
    t0: usize,
) -> [[f32; 4]; NT] {
    unsafe {
        let k = a.k;
        let mut acc = [_mm256_setzero_ps(); NT];
        for sb in 0..nsb {
            let o = p.add(sb * PANEL);
            let mut ai = [_mm256_setzero_si256(); NT];
            for g in 0..opaque::<NT>(8) {
                let w = o.add(CODES + 4 * g);
                let (w0, w1) = (_mm256_load_si256(w), _mm256_load_si256(w.add(1)));
                let (w2, w3) = (_mm256_load_si256(w.add(2)), _mm256_load_si256(w.add(3)));
                let s0 = _mm256_load_si256(o.add(SCALES + 2 * g));
                let s1 = _mm256_load_si256(o.add(SCALES + 2 * g + 1));
                for t in 0..NT {
                    let xp = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * g) as *const i64;
                    let x = |i: usize| _mm256_set1_epi64x(std::ptr::read_unaligned(xp.add(i)));
                    if SPLIT {
                        let m = |w: __m256i, i: usize, s: __m256i| {
                            _mm256_madd_epi16(_mm256_maddubs_epi16(w, x(i)), s)
                        };
                        let v = _mm256_add_epi32(
                            _mm256_add_epi32(m(w0, 0, s0), m(w1, 1, s0)),
                            _mm256_add_epi32(m(w2, 2, s1), m(w3, 3, s1)),
                        );
                        ai[t] = _mm256_add_epi32(ai[t], v);
                        continue;
                    }
                    let lo = _mm256_add_epi16(
                        _mm256_maddubs_epi16(w0, x(0)),
                        _mm256_maddubs_epi16(w1, x(1)),
                    );
                    let hi = _mm256_add_epi16(
                        _mm256_maddubs_epi16(w2, x(2)),
                        _mm256_maddubs_epi16(w3, x(3)),
                    );
                    let v = if SC32 {
                        _mm256_madd_epi16(_mm256_add_epi16(lo, hi), s0)
                    } else {
                        _mm256_add_epi32(_mm256_madd_epi16(lo, s0), _mm256_madd_epi16(hi, s1))
                    };
                    ai[t] = _mm256_add_epi32(ai[t], v);
                }
            }
            let dv = _mm256_castsi256_ps(_mm256_load_si256(o.add(DV)));
            let dmv = _mm256_castsi256_ps(_mm256_load_si256(o.add(DMV)));
            let mv = [
                _mm256_load_si256(o.add(MINS)),
                _mm256_load_si256(o.add(MINS + 1)),
                _mm256_load_si256(o.add(MINS + 2)),
                _mm256_load_si256(o.add(MINS + 3)),
            ];
            for t in 0..NT {
                let tt = t0 + t;
                let sp = a.s16.as_ptr().add(tt * (k / 16) + sb * 16) as *const i64;
                let s = |q: usize| _mm256_set1_epi64x(std::ptr::read_unaligned(sp.add(q)));
                let mi = _mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_madd_epi16(mv[0], s(0)),
                        _mm256_madd_epi16(mv[1], s(1)),
                    ),
                    _mm256_add_epi32(
                        _mm256_madd_epi16(mv[2], s(2)),
                        _mm256_madd_epi16(mv[3], s(3)),
                    ),
                );
                let da = _mm256_set1_ps(*a.d.get_unchecked(tt * nsb + sb));
                if FOLD {
                    let v = _mm256_add_epi32(ai[t], mi);
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), _mm256_mul_ps(dv, da), acc[t]);
                } else {
                    acc[t] =
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(ai[t]), _mm256_mul_ps(dv, da), acc[t]);
                    acc[t] =
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(mi), _mm256_mul_ps(dmv, da), acc[t]);
                }
            }
        }
        let mut r = [[0f32; 4]; NT];
        for t in 0..NT {
            // [r0 r2 r0 r2 | r1 r3 r1 r3]
            let h = _mm256_hadd_ps(acc[t], acc[t]);
            let lo = _mm256_castps256_ps128(h);
            let hi = _mm256_extractf128_ps::<1>(h);
            r[t] = [
                _mm_cvtss_f32(lo),
                _mm_cvtss_f32(hi),
                _mm_cvtss_f32(_mm_shuffle_ps::<1>(lo, lo)),
                _mm_cvtss_f32(_mm_shuffle_ps::<1>(hi, hi)),
            ];
        }
        r
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn tile<const NT: usize>(
    fmt: Fmt,
    p: *const __m256i,
    nsb: usize,
    a: &Q8Act,
    t0: usize,
) -> [[f32; 4]; NT] {
    unsafe {
        match fmt {
            Fmt::Q4K | Fmt::Q5K => quad_tile::<NT, true, false, false>(p, nsb, a, t0),
            Fmt::IQ3S | Fmt::IQ1S => quad_tile::<NT, true, false, true>(p, nsb, a, t0),
            Fmt::Q2K => quad_tile::<NT, false, false, false>(p, nsb, a, t0),
            Fmt::IQ3XXS | Fmt::IQ2XXS | Fmt::IQ2XS | Fmt::IQ2S => {
                quad_tile::<NT, false, true, true>(p, nsb, a, t0)
            }
            _ => quad_tile::<NT, false, false, true>(p, nsb, a, t0),
        }
    }
}

thread_local! {
    static BUF: RefCell<Vec<__m256i>> = const { RefCell::new(Vec::new()) };
}

/// Rows a packed block: a multiple of 4 whose panel fits [`BLOCK_PANEL_BYTES`], at least 4,
/// and at most what leaves every thread ~4 blocks.
pub(super) fn block_rows(m: usize, k: usize, threads: usize) -> usize {
    let quad = k / 256 * PANEL * 32;
    let by_cache = (BLOCK_PANEL_BYTES / quad.max(1)).max(1) * 4;
    let by_balance = m.div_ceil(4 * threads.max(1)).next_multiple_of(4).max(4);
    by_cache.min(by_balance)
}

/// Rows `r0 .. r0 + nr` of `w` against tokens `0 .. a.n()`: `out[t·ldo + r]` (relative to
/// `out`, as `super::rows_tokens`). Whole quads from the panel, the remaining rows through
/// the row kernels.
///
/// # Safety
/// `cpu_ok`, [`packs`]`(fmt)`; `w` holds `r0 + nr` rows of `fmt.row_bytes(a.k)` bytes; `out`
/// is valid for writes at every `t · ldo + (r - r0)`.
pub(super) unsafe fn rows_tokens(
    fmt: Fmt,
    w: &[u8],
    r0: usize,
    nr: usize,
    a: &Q8Act,
    out: *mut f32,
    ldo: usize,
) {
    let k = a.k;
    let nsb = k / 256;
    let bb = fmt.row_bytes(256);
    let rb = fmt.row_bytes(k);
    let n = a.n;
    let nq = nr / 4;
    BUF.with(|buf| {
        let mut buf = buf.borrow_mut();
        let need = nq * nsb * PANEL;
        if buf.len() < need {
            // SAFETY: an all-zero __m256i is a valid value
            buf.resize(need, unsafe { _mm256_setzero_si256() });
        }
        let p = buf.as_mut_ptr();
        unsafe {
            for q in 0..nq {
                let base = w.as_ptr().add((r0 + 4 * q) * rb);
                pack_quad(
                    fmt,
                    [base, base.add(rb), base.add(2 * rb), base.add(3 * rb)],
                    nsb,
                    bb,
                    p.add(q * nsb * PANEL),
                );
            }
            let put = |t: usize, q: usize, v: [f32; 4]| {
                let o = out.add(t * ldo + 4 * q);
                for (j, &x) in v.iter().enumerate() {
                    *o.add(j) = x;
                }
            };
            let mut t = 0;
            while t + NT_MAX <= n {
                for q in 0..nq {
                    let v = tile::<NT_MAX>(fmt, p.add(q * nsb * PANEL), nsb, a, t);
                    for (i, vi) in v.iter().enumerate() {
                        put(t + i, q, *vi);
                    }
                }
                t += NT_MAX;
            }
            while t < n {
                for q in 0..nq {
                    put(t, q, tile::<1>(fmt, p.add(q * nsb * PANEL), nsb, a, t)[0]);
                }
                t += 1;
            }
            // the rows past the last whole quad
            for r in 4 * nq..nr {
                let row = w.as_ptr().add((r0 + r) * rb);
                for t in 0..n {
                    *out.add(t * ldo + r) = row_tile::<1>(fmt, row, a, t)[0];
                }
            }
        }
    });
}
