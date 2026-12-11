//! Packed prefill GEMM for the K-quants, IQ4_XS, IQ3_S and the IQ grid formats (IQ3_XXS,
//! IQ2_XXS / XS / S, IQ1_S / M) on aarch64 (`sdot`): the twin of the x86 [`pack`](self) module
//! (`pack.rs`), for the same reason — the row kernels decode every weight block once per tile
//! of [`NT_MAX`] tokens; here a row block is decoded ONCE per GEMM into a panel the token loop
//! only loads from. The IQ grid formats' row kernels gathered four or eight grid entries and
//! their sign vectors per 32 weights for every 4-token tile: Qwen3-4B IQ3_XXS's prefill on an
//! M4 ran at half llama.cpp's. Their decode is the row kernels' (`neon::iq_grid_group` /
//! `iq1_group`), signed codes with a per-16 (or per-32) scale, so they take the K-quant
//! panels as they are.
//!
//! The panel is laid out for `sdot` BY ELEMENT (`sdot acc.4s, w.16b, x.4b[i]`): register k
//! of a 16-code chunk holds codes 4k..4k+3 of rows 0, 1, 2, 3, so one instruction against a
//! 4-code group of the activation adds a row's 4 products into its own int32 lane — four
//! `sdot`s cover 16 codes of four rows, the activation load is shared by the rows, and each
//! row's per-16 scale is one `mla` of the chunk's sums (`vmlaq_s32`). `sdot` is signed x
//! signed, so Q3_K's −4, Q6_K's −32, the IQ4 codebook and the IQ formats' signed grid values
//! go straight into the int8 codes;
//! only the minimums (Q2_K, Q4_K, Q5_K) remain a per-16 term against the activation's
//! 16-code sums, in units of −dmin.
//!
//! int32 headroom: a chunk's sum is at most 16 · 128 · 127, times a scale of at most 128,
//! times 16 chunks — below 2^31. A (row, token) differs from the decode matvec's result in
//! f32 summation order only. Validated under QEMU (no aarch64 host here).
//!
//! Where the CPU has Armv8.6 `i8mm` (DGX Spark's X925 / A725, Graviton 3+, Apple M2+), the
//! tile runs on `smmla` instead ([`i8mm`]): one instruction multiplies a 2 x 8 block of two
//! rows' codes by two tokens' eight codes into a 2 x 2 int32 block — 32 multiply-adds where
//! an `sdot` does 16. The panel then holds each chunk as rows (0, 1) / (2, 3) x 8 codes
//! (`M_*` slots), the activation comes two tokens interleaved eight codes at a time
//! (`Q8Act::qp`, built once per GEMM input), and a 16-code chunk of four rows x two tokens
//! is four `smmla` + two scale `mla`s where `sdot` took eight + two. Q2_K and Q3_K take
//! each chunk's scale INTO the int8 codes (Q2_K sc·q <= 45; Q3_K −sc·(q − 4) in [−128, 124]
//! with d negated — the CUDA raw-block GEMMs' absorption), so their chunks are four `smmla`
//! straight into the super-block's sums. Same int32 headroom; again f32 summation order
//! only.
//!
//! The 32-weight formats (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, type-39 MXFP4) pack on
//! `i8mm` alone ([`l32`]): their row kernels already take one `sdot` per 16 codes with
//! nothing to unpack (Q8_0) or little, but a block's two `sdot`s, its float fold and its
//! activation loads are per (row, token) — here a 32-code block of four rows x two tokens is
//! eight `smmla` and one float fold per row pair (the f32 scales [`B_DV`] times the token
//! pair's activation scales, `Q8Act::dp`; Q4_1 / Q5_1's minimum one more FMA against
//! `Q8Act::sp`). Qwen3-0.6B Q8_0's prefill on an M4 spent ~80% of its samples in the row
//! kernel.

use super::neon::{iq1_group, iq1_head, iq_grid_bb_fold, iq_grid_group, ma_codes_rt};
use super::{
    e8m0_half, iq4xs_scales, l32_layout, q3k_scales, q4k_scales, rd16, rd32, row_tile, Fmt, Q8Act,
    IQ_2S, IQ_2XS, IQ_2XXS, IQ_3XXS, L_MA8, L_MXG, L_NL, L_Q41, L_Q50, L_Q51, NT_MAX,
};
use std::arch::aarch64::*;
use std::arch::asm;
use std::cell::RefCell;
use std::sync::OnceLock;

/// `int8x16_t` slots of one four-row super-block panel.
const CODES: usize = 0; // 16 chunks x 4 registers: codes 4k..4k+3 of rows 0..3
const SCALES: usize = 64; // 16 i32x4: each chunk's scale of rows 0..3
const MINS: usize = 80; // 8 i16x8: chunks 2i / 2i + 1's minimum multipliers of rows 0..3
const DV: usize = 88; // f32x4: d of rows 0..3
const DMV: usize = 89; // f32x4: the minimums' scale (−dmin)
const PANEL: usize = 90;

/// `i8mm` (`smmla`) panel slots of one four-row super-block — a register is a 2 x 8 int8
/// matrix: two rows' eight codes.
const M_CODES: usize = 0; // 16 chunks x 4: rows 0/1 codes 16c..+8, rows 0/1 16c+8..+16, rows 2/3 ditto
const M_SCALES: usize = 64; // 16 chunks x 2 i32x4: [s0 s0 s1 s1], [s2 s2 s3 s3]
const M_MINS: usize = 96; // as MINS
const M_DV: usize = 104;
const M_DMV: usize = 105;
const M_PANEL: usize = 106;

/// `i8mm` panel slots of one four-row 32-code block ([`l32`] formats).
const B_CODES: usize = 0; // rows 0/1 codes 8g..8g + 8 (g = 0..3), then rows 2/3 ditto
const B_DV: usize = 8; // f32x4 [d0 d0 d1 d1], [d2 d2 d3 d3]
const B_MV: usize = 10; // the minimums the same (Q4_1 / Q5_1)
const B_PANEL: usize = 12;

/// Token pairs an `smmla` tile takes at once.
const NP_MAX: usize = 4;

/// Tokens from which a GEMM packs.
pub(super) const MIN_N: usize = 8;

/// Panel bytes a row block aims for (L2).
const BLOCK_PANEL_BYTES: usize = 128 * 1024;

/// `RUSTLLAMA_CPU_PACK=0` keeps the row kernels (A/B switch).
fn pack_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_CPU_PACK").map_or(true, |v| v != "0"))
}

/// Whether `fmt`'s GEMM packs.
pub(super) fn packs(fmt: Fmt) -> bool {
    (matches!(
        fmt,
        Fmt::Q2K
            | Fmt::Q3K
            | Fmt::Q4K
            | Fmt::Q5K
            | Fmt::Q6K
            | Fmt::IQ4XS
            | Fmt::IQ3S
            | Fmt::IQ3XXS
            | Fmt::IQ2XXS
            | Fmt::IQ2XS
            | Fmt::IQ2S
            | Fmt::IQ1S
            | Fmt::IQ1M
    ) || (l32(fmt) && i8mm()))
        && pack_on()
}

/// The 32-weight formats whose GEMM packs on `smmla` (none on `sdot`: see the module doc),
/// and the MLX affine formats as their 32-weight halves.
fn l32(fmt: Fmt) -> bool {
    matches!(
        fmt,
        Fmt::Q8_0 | Fmt::Q4_0 | Fmt::Q4_1 | Fmt::Q5_0 | Fmt::Q5_1 | Fmt::IQ4NL | Fmt::Mxfp4G
    ) || fmt.ma_kind().is_some()
}

/// The [`l32`] formats with a minimum (`d·q + m`).
fn l32_mins(fmt: Fmt) -> bool {
    matches!(fmt, Fmt::Q4_1 | Fmt::Q5_1) || fmt.ma_kind().is_some()
}

/// Whether the packed GEMM runs on `smmla` (the CPU has `i8mm`). `RUSTLLAMA_CPU_I8MM=0`
/// keeps `sdot` (A/B switch).
pub(super) fn i8mm() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::arch::is_aarch64_feature_detected!("i8mm")
            && std::arch::is_aarch64_feature_detected!("dotprod")
            && std::env::var("RUSTLLAMA_CPU_I8MM").map_or(true, |v| v != "0")
    })
}

/// Whether activations of `n` tokens in `blk`-code blocks feed the `smmla` GEMM, so
/// [`build_pairs`] lays them out for it (a 32-code [`Q8Act`] may serve any format of its
/// slot, so it is laid out whenever one of them could pack).
pub(super) fn wants_pairs(blk: usize, n: usize) -> bool {
    (blk == 256 || blk == 32) && n >= MIN_N && pack_on() && i8mm()
}

/// Fill `a.qp`: each token pair's codes interleaved eight at a time (see `Q8Act::qp`); for
/// 32-code blocks also `a.dp` / `a.sp`, each (pair, block)'s activation scales and `d·Σq`
/// as `[t0 t1 t0 t1]` (0 for a pad token).
pub(super) fn build_pairs(a: &mut Q8Act) {
    build_codes(a);
    let (k, n) = (a.k, a.n);
    a.dp.clear();
    a.sp.clear();
    if a.blk != 32 {
        return;
    }
    let nb = k / 32;
    let np = n.div_ceil(2);
    a.dp.resize(np * nb * 4, 0.0);
    a.sp.resize(np * nb * 4, 0.0);
    for p in 0..np {
        for b in 0..nb {
            let (t0, t1) = (2 * p, 2 * p + 1);
            let at = |v: &[f32], t: usize| if t < n { v[t * nb + b] } else { 0.0 };
            let (d0, d1) = (at(&a.d, t0), at(&a.d, t1));
            let (s0, s1) = (at(&a.ds, t0), at(&a.ds, t1));
            let o = (p * nb + b) * 4;
            a.dp[o..o + 4].copy_from_slice(&[d0, d1, d0, d1]);
            a.sp[o..o + 4].copy_from_slice(&[s0, s1, s0, s1]);
        }
    }
}

fn build_codes(a: &mut Q8Act) {
    let (k, n) = (a.k, a.n);
    let mut qp = std::mem::take(&mut a.qp);
    qp.clear();
    qp.resize(n.div_ceil(2) * 2 * k, 0);
    let qs = &a.qs;
    let fill = |p: usize, dst: &mut [i8]| {
        for h in 0..2 {
            let t = 2 * p + h;
            if t < n {
                for (g, src) in qs[t * k..(t + 1) * k].as_chunks::<8>().0.iter().enumerate() {
                    dst[16 * g + 8 * h..16 * g + 8 * h + 8].copy_from_slice(src);
                }
            }
        }
    };
    if n * k >= 1 << 18 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        qp.par_chunks_mut(2 * k)
            .enumerate()
            .for_each(|(p, d)| fill(p, d));
    } else {
        for (p, d) in qp.chunks_mut(2 * k).enumerate() {
            fill(p, d);
        }
    }
    a.qp = qp;
}

/// The formats whose chunk scales go into the `i8mm` panel's int8 codes.
fn absorbs(fmt: Fmt) -> bool {
    matches!(fmt, Fmt::Q2K | Fmt::Q3K)
}

/// The formats whose offsets stay a separate minimum term.
fn has_mins(fmt: Fmt) -> bool {
    matches!(fmt, Fmt::Q2K | Fmt::Q4K | Fmt::Q5K)
}

/// `acc[r] += Σ_j a[4r + j] · b[4·L + j]` (`sdot` by element).
macro_rules! sdot_lane {
    ($acc:expr, $a:expr, $b:expr, $l:literal) => {{
        let mut acc: int32x4_t = $acc;
        let (a, b): (int8x16_t, int8x16_t) = ($a, $b);
        asm!(
            ".arch_extension dotprod",
            concat!("sdot {acc:v}.4s, {a:v}.16b, {b:v}.4b[", $l, "]"),
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
        acc
    }};
}

/// `acc += A · Bᵀ` (`smmla`): `a` two rows of eight int8 (row i = bytes 8i..8i + 8), `b` two
/// tokens' eight; lane 2i + j += row i · token j.
macro_rules! smmla {
    ($acc:expr, $a:expr, $b:expr) => {{
        let mut acc: int32x4_t = $acc;
        let (a, b): (int8x16_t, int8x16_t) = ($a, $b);
        asm!(
            ".arch_extension i8mm",
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
        acc
    }};
}

/// f16 bits -> f32 (as `neon::f16_bits`: base Armv8 FP).
#[inline(always)]
unsafe fn f16(p: *const u8) -> f32 {
    let r: f32;
    unsafe {
        asm!(
            "ins {t:v}.h[0], {i:w}",
            "fcvt {o:s}, {t:h}",
            i = in(reg) rd16(p) as u32,
            t = out(vreg) _,
            o = lateout(vreg) r,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    r
}

/// One row's super-block decoded: signed codes in element order (chunk c = codes 16c..),
/// each 16 codes' scale and minimum multipliers, d and the minimums' scale.
struct Sb {
    codes: [int8x16_t; 16],
    sc: [i32; 16],
    mn: [i16; 16],
    d: f32,
    dm: f32,
}

/// Bytes of `v` shifted right by `sh` (a runtime amount).
#[target_feature(enable = "neon")]
#[inline]
unsafe fn shr(v: uint8x16_t, sh: usize) -> uint8x16_t {
    unsafe { vshlq_u8(v, vdupq_n_s8(-(sh as i8))) }
}

/// `val` where bit `g` of a byte of `h` is set, else 0.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn bit_to(h: uint8x16_t, g: usize, val: u8) -> uint8x16_t {
    unsafe { vandq_u8(vtstq_u8(h, vdupq_n_u8(1u8 << g)), vdupq_n_u8(val)) }
}

/// Decode one super-block of `fmt` at `blk`. Chunk c holds elements 16c..16c + 15, whose
/// scale (and minimum) is index c in every format here.
#[target_feature(enable = "neon")]
unsafe fn decode(fmt: Fmt, blk: *const u8) -> Sb {
    unsafe {
        let ld = |o: usize| vld1q_u8(blk.add(o));
        let m4 = vdupq_n_u8(0x0F);
        let m3 = vdupq_n_u8(3);
        let mut u = [vdupq_n_u8(0); 16];
        let mut sc = [0i32; 16];
        let mut mn = [0i16; 16];
        let (d, dm);
        // subtract a per-format bias from every code (as signed bytes)
        let mut bias = 0u8;
        match fmt {
            Fmt::Q4K | Fmt::Q5K => {
                // sub-block g = 2c + s: the low (s = 0) or high nibbles of qs[32c..32c + 32];
                // Q5_K adds bit g of qh[l] as 16
                let q5 = fmt == Fmt::Q5K;
                let qo = if q5 { 48 } else { 16 };
                for c in 0..4 {
                    for hh in 0..2 {
                        let v = ld(qo + 32 * c + 16 * hh);
                        u[4 * c + hh] = vandq_u8(v, m4);
                        u[4 * c + 2 + hh] = vshrq_n_u8::<4>(v);
                    }
                }
                if q5 {
                    let h = [ld(16), ld(32)];
                    for (ch, uc) in u.iter_mut().enumerate() {
                        *uc = vorrq_u8(*uc, bit_to(h[ch % 2], ch / 2, 0x10));
                    }
                }
                let (s, m) = q4k_scales(blk.add(4));
                for i in 0..16 {
                    sc[i] = ((s >> (8 * (i / 2))) & 0xFF) as i32;
                    mn[i] = ((m >> (8 * (i / 2))) & 0xFF) as i16;
                }
                d = f16(blk);
                dm = -f16(blk.add(2));
            }
            Fmt::Q6K => {
                // sub-block g = 4n + qd: the low (qd < 2) or high nibbles of ql[64n + 32·(qd %
                // 2)..] under bits 2qd of qh[32n..]; value d·sc·(q − 32)
                for n in 0..2 {
                    for hh in 0..2 {
                        let a = ld(64 * n + 16 * hh);
                        let b = ld(64 * n + 32 + 16 * hh);
                        let h = ld(128 + 32 * n + 16 * hh);
                        let hi = |sh: usize| vshlq_n_u8::<4>(vandq_u8(shr(h, sh), m3));
                        let g = 4 * n;
                        u[2 * g + hh] = vorrq_u8(vandq_u8(a, m4), hi(0));
                        u[2 * (g + 1) + hh] = vorrq_u8(vandq_u8(b, m4), hi(2));
                        u[2 * (g + 2) + hh] = vorrq_u8(vshrq_n_u8::<4>(a), hi(4));
                        u[2 * (g + 3) + hh] = vorrq_u8(vshrq_n_u8::<4>(b), hi(6));
                    }
                }
                bias = 32;
                for i in 0..16 {
                    sc[i] = *blk.add(192 + i) as i8 as i32;
                }
                d = f16(blk.add(208));
                dm = 0.0;
            }
            Fmt::Q3K => {
                // sub-block g = 4c + j: bits 2j of qs[32c..], plus 4 where bit g of hmask[l]
                // is set; value d·(sc − 32)·(q − 4)
                for g in 0..8 {
                    let (c, j) = (g / 4, g % 4);
                    for hh in 0..2 {
                        let low = vandq_u8(shr(ld(32 + 32 * c + 16 * hh), 2 * j), m3);
                        u[2 * g + hh] = vorrq_u8(low, bit_to(ld(16 * hh), g, 4));
                    }
                }
                bias = 4;
                for (i, &s) in q3k_scales(blk.add(96)).iter().enumerate() {
                    sc[i] = s as i32;
                }
                d = f16(blk.add(108));
                dm = 0.0;
            }
            Fmt::Q2K => {
                // sub-block g = 4c + j: bits 2j of qs[32c..]; scale byte c: scale in the low
                // nibble, minimum in the high; value d·sc·q − dmin·m
                for g in 0..8 {
                    let (c, j) = (g / 4, g % 4);
                    for hh in 0..2 {
                        u[2 * g + hh] = vandq_u8(shr(ld(16 + 32 * c + 16 * hh), 2 * j), m3);
                    }
                }
                for i in 0..16 {
                    let b = *blk.add(i);
                    sc[i] = (b & 0xF) as i32;
                    mn[i] = (b >> 4) as i16;
                }
                d = f16(blk.add(80));
                dm = -f16(blk.add(82));
            }
            Fmt::IQ4XS => {
                // sub-block ib: the low nibbles of qs[16ib..] then the high ones, through the
                // codebook; value d·(ls − 32)·grid[q]
                let lut = vld1q_s8(crate::KVALUES_IQ4XS.as_ptr());
                let ls = iq4xs_scales(blk);
                for ib in 0..8 {
                    let q = ld(8 + 16 * ib);
                    u[2 * ib] = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vandq_u8(q, m4)));
                    u[2 * ib + 1] = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vshrq_n_u8::<4>(q)));
                    sc[2 * ib] = ls[ib] as i32;
                    sc[2 * ib + 1] = ls[ib] as i32;
                }
                d = f16(blk);
                dm = 0.0;
            }
            Fmt::IQ3S => {
                // group ib = chunks 2ib, 2ib + 1: eight 9-bit grid indices (qs[8ib..] with bit
                // j of qh[ib] as 256), four odd magnitudes 1..15 a word, element l negated
                // where bit l of signs[4ib..] is set (`(w ^ m) − m`); value d·(1 + 2s)·w —
                // signed codes, no bias
                let grid = rustllama_gguf::dequant::IQ3S_GRID.as_ptr();
                let sbit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
                for ib in 0..8 {
                    let qs = blk.add(2 + 8 * ib);
                    let qh = *blk.add(66 + ib) as usize;
                    let mut gw = [0u32; 8];
                    for (j, g) in gw.iter_mut().enumerate() {
                        *g = *grid.add(*qs.add(j) as usize | ((qh << (8 - j)) & 0x100));
                    }
                    let sg = blk.add(74 + 4 * ib);
                    for hh in 0..2 {
                        let m = vtstq_u8(
                            vcombine_u8(vdup_n_u8(*sg.add(2 * hh)), vdup_n_u8(*sg.add(2 * hh + 1))),
                            sbit,
                        );
                        let mag = vreinterpretq_u8_u32(vld1q_u32(gw.as_ptr().add(4 * hh)));
                        u[2 * ib + hh] = vsubq_u8(veorq_u8(mag, m), m);
                    }
                    let s = 1 + 2 * ((*blk.add(106 + ib / 2) >> (4 * (ib & 1))) & 0xF) as i32;
                    sc[2 * ib] = s;
                    sc[2 * ib + 1] = s;
                }
                d = f16(blk);
                dm = 0.0;
            }
            Fmt::IQ3XXS | Fmt::IQ2XXS | Fmt::IQ2XS | Fmt::IQ2S => {
                // the row kernel's group decode (`neon::iq_grid_group`): signed grid values,
                // each 16's scale 2·ls + 1 (IQ2_XXS / IQ3_XXS: one per 32); value d·s·w with
                // d the f16 times 1/8 (IQ3_XXS 1/4) — no bias
                let f = match fmt {
                    Fmt::IQ3XXS => IQ_3XXS,
                    Fmt::IQ2XXS => IQ_2XXS,
                    Fmt::IQ2XS => IQ_2XS,
                    _ => IQ_2S,
                };
                for ib in 0..8 {
                    let (w0, w1, s0, s1) = match f {
                        IQ_3XXS => iq_grid_group::<IQ_3XXS>(blk, ib),
                        IQ_2XXS => iq_grid_group::<IQ_2XXS>(blk, ib),
                        IQ_2XS => iq_grid_group::<IQ_2XS>(blk, ib),
                        _ => iq_grid_group::<IQ_2S>(blk, ib),
                    };
                    u[2 * ib] = vreinterpretq_u8_s8(w0);
                    u[2 * ib + 1] = vreinterpretq_u8_s8(w1);
                    sc[2 * ib] = s0;
                    sc[2 * ib + 1] = s1;
                }
                d = f16(blk) * iq_grid_bb_fold(f).1;
                dm = 0.0;
            }
            Fmt::IQ1S | Fmt::IQ1M => {
                // `neon::iq1_group`: each grid entry as 8g ± 1 (odd, |.| <= 9), the 1/8 in d
                let m = fmt == Fmt::IQ1M;
                let (dd, sw) = if m {
                    iq1_head::<true>(blk)
                } else {
                    iq1_head::<false>(blk)
                };
                for ib in 0..8 {
                    let (w0, w1, s0, s1) = if m {
                        iq1_group::<true>(blk, ib, &sw)
                    } else {
                        iq1_group::<false>(blk, ib, &sw)
                    };
                    u[2 * ib] = vreinterpretq_u8_s8(w0);
                    u[2 * ib + 1] = vreinterpretq_u8_s8(w1);
                    sc[2 * ib] = s0;
                    sc[2 * ib + 1] = s1;
                }
                d = dd;
                dm = 0.0;
            }
            _ => unreachable!("packs() gates the formats"),
        }
        let b = vdupq_n_u8(bias);
        let mut codes = [vdupq_n_s8(0); 16];
        for (cd, uc) in codes.iter_mut().zip(&u) {
            *cd = vreinterpretq_s8_u8(vsubq_u8(*uc, b));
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

/// Pack rows `rows[0..4]` (each `nsb` super-blocks of `bb` bytes) into `out` (`nsb` panels).
#[target_feature(enable = "neon")]
unsafe fn pack_quad(fmt: Fmt, rows: [*const u8; 4], nsb: usize, bb: usize, out: *mut int8x16_t) {
    unsafe {
        for sb in 0..nsb {
            let s = [
                decode(fmt, rows[0].add(sb * bb)),
                decode(fmt, rows[1].add(sb * bb)),
                decode(fmt, rows[2].add(sb * bb)),
                decode(fmt, rows[3].add(sb * bb)),
            ];
            let o = out.add(sb * PANEL);
            for c in 0..16 {
                // 4x4 transpose of 32-bit groups: register k = group k of rows 0..3
                let r = |i: usize| vreinterpretq_u32_s8(s[i].codes[c]);
                let t0 = vtrn1q_u32(r(0), r(1));
                let t1 = vtrn2q_u32(r(0), r(1));
                let t2 = vtrn1q_u32(r(2), r(3));
                let t3 = vtrn2q_u32(r(2), r(3));
                let w = o.add(CODES + 4 * c);
                let q = |a: uint32x4_t, b: uint32x4_t, hi: bool| {
                    let (a, b) = (vreinterpretq_u64_u32(a), vreinterpretq_u64_u32(b));
                    vreinterpretq_s8_u64(if hi {
                        vtrn2q_u64(a, b)
                    } else {
                        vtrn1q_u64(a, b)
                    })
                };
                *w = q(t0, t2, false);
                *w.add(1) = q(t1, t3, false);
                *w.add(2) = q(t0, t2, true);
                *w.add(3) = q(t1, t3, true);
                let scv = [s[0].sc[c], s[1].sc[c], s[2].sc[c], s[3].sc[c]];
                *o.add(SCALES + c) = vreinterpretq_s8_s32(vld1q_s32(scv.as_ptr()));
            }
            put_mins_d(&s, o.add(MINS), o.add(DV), o.add(DMV));
        }
    }
}

/// The four rows' minimum multipliers (8 i16x8: chunks 2i / 2i + 1 of rows 0..3), d and
/// the minimums' scale (f32x4 each).
#[target_feature(enable = "neon")]
unsafe fn put_mins_d(s: &[Sb; 4], mins: *mut int8x16_t, dv: *mut int8x16_t, dmv: *mut int8x16_t) {
    unsafe {
        for i in 0..8 {
            let mv = [
                s[0].mn[2 * i],
                s[1].mn[2 * i],
                s[2].mn[2 * i],
                s[3].mn[2 * i],
                s[0].mn[2 * i + 1],
                s[1].mn[2 * i + 1],
                s[2].mn[2 * i + 1],
                s[3].mn[2 * i + 1],
            ];
            *mins.add(i) = vreinterpretq_s8_s16(vld1q_s16(mv.as_ptr()));
        }
        let d = [s[0].d, s[1].d, s[2].d, s[3].d];
        let dm = [s[0].dm, s[1].dm, s[2].dm, s[3].dm];
        *dv = vreinterpretq_s8_f32(vld1q_f32(d.as_ptr()));
        *dmv = vreinterpretq_s8_f32(vld1q_f32(dm.as_ptr()));
    }
}

/// [`pack_quad`] for the `smmla` tile (`M_*` slots): each chunk as rows (0, 1) and (2, 3) x
/// eight codes; Q2_K / Q3_K with the chunk scale multiplied into the codes ([`absorbs`]).
#[target_feature(enable = "neon")]
unsafe fn pack_quad_mm(fmt: Fmt, rows: [*const u8; 4], nsb: usize, bb: usize, out: *mut int8x16_t) {
    unsafe {
        let abs = absorbs(fmt);
        let neg = fmt == Fmt::Q3K;
        for sb in 0..nsb {
            let mut s = [
                decode(fmt, rows[0].add(sb * bb)),
                decode(fmt, rows[1].add(sb * bb)),
                decode(fmt, rows[2].add(sb * bb)),
                decode(fmt, rows[3].add(sb * bb)),
            ];
            if abs {
                // Q2_K: sc·q, sc 0..15 and q 0..3; Q3_K: −sc·(q − 4), sc −32..31 and q − 4
                // −4..3, so [−128, 124] (un-negated it would reach +128), d negated
                for r in s.iter_mut() {
                    for c in 0..16 {
                        let m = if neg { -r.sc[c] } else { r.sc[c] };
                        r.codes[c] = vmulq_s8(r.codes[c], vdupq_n_s8(m as i8));
                    }
                    if neg {
                        r.d = -r.d;
                    }
                }
            }
            let o = out.add(sb * M_PANEL);
            for c in 0..16 {
                let r = |i: usize| vreinterpretq_u64_s8(s[i].codes[c]);
                let w = o.add(M_CODES + 4 * c);
                *w = vreinterpretq_s8_u64(vzip1q_u64(r(0), r(1)));
                *w.add(1) = vreinterpretq_s8_u64(vzip2q_u64(r(0), r(1)));
                *w.add(2) = vreinterpretq_s8_u64(vzip1q_u64(r(2), r(3)));
                *w.add(3) = vreinterpretq_s8_u64(vzip2q_u64(r(2), r(3)));
                let s01 = [s[0].sc[c], s[0].sc[c], s[1].sc[c], s[1].sc[c]];
                let s23 = [s[2].sc[c], s[2].sc[c], s[3].sc[c], s[3].sc[c]];
                *o.add(M_SCALES + 2 * c) = vreinterpretq_s8_s32(vld1q_s32(s01.as_ptr()));
                *o.add(M_SCALES + 2 * c + 1) = vreinterpretq_s8_s32(vld1q_s32(s23.as_ptr()));
            }
            put_mins_d(&s, o.add(M_MINS), o.add(M_DV), o.add(M_DMV));
        }
    }
}

/// Four rows (one panel run, `nsb` super-blocks) × NT tokens from `t0`; `MN`: the format
/// has minimums.
#[target_feature(enable = "neon,dotprod")]
unsafe fn quad_tile<const NT: usize, const MN: bool>(
    p: *const int8x16_t,
    nsb: usize,
    a: &Q8Act,
    t0: usize,
) -> [[f32; 4]; NT] {
    unsafe {
        let k = a.k;
        let mut acc = [vdupq_n_f32(0.0); NT];
        for sb in 0..nsb {
            let o = p.add(sb * PANEL);
            let mut ai = [vdupq_n_s32(0); NT];
            for c in 0..16 {
                let w = o.add(CODES + 4 * c);
                let (w0, w1, w2, w3) = (*w, *w.add(1), *w.add(2), *w.add(3));
                let sc = vreinterpretq_s32_s8(*o.add(SCALES + c));
                for t in 0..NT {
                    let x = vld1q_s8(a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 16 * c));
                    let mut s = vdupq_n_s32(0);
                    s = sdot_lane!(s, w0, x, "0");
                    s = sdot_lane!(s, w1, x, "1");
                    s = sdot_lane!(s, w2, x, "2");
                    s = sdot_lane!(s, w3, x, "3");
                    ai[t] = vmlaq_s32(ai[t], s, sc);
                }
            }
            let dv = vreinterpretq_f32_s8(*o.add(DV));
            let dmv = vreinterpretq_f32_s8(*o.add(DMV));
            for t in 0..NT {
                let tt = t0 + t;
                let da = *a.d.get_unchecked(tt * nsb + sb);
                acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(ai[t]), vmulq_n_f32(dv, da));
                if MN {
                    let s16 = a.s16.as_ptr().add(tt * (k / 16) + sb * 16);
                    let mut mi = vdupq_n_s32(0);
                    for i in 0..8 {
                        let m = vreinterpretq_s16_s8(*o.add(MINS + i));
                        mi = vmlal_n_s16(mi, vget_low_s16(m), *s16.add(2 * i));
                        mi = vmlal_n_s16(mi, vget_high_s16(m), *s16.add(2 * i + 1));
                    }
                    acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(mi), vmulq_n_f32(dmv, da));
                }
            }
        }
        let mut r = [[0f32; 4]; NT];
        for t in 0..NT {
            vst1q_f32(r[t].as_mut_ptr(), acc[t]);
        }
        r
    }
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn tile<const NT: usize>(
    fmt: Fmt,
    p: *const int8x16_t,
    nsb: usize,
    a: &Q8Act,
    t0: usize,
) -> [[f32; 4]; NT] {
    unsafe {
        if has_mins(fmt) {
            quad_tile::<NT, true>(p, nsb, a, t0)
        } else {
            quad_tile::<NT, false>(p, nsb, a, t0)
        }
    }
}

/// Four rows (one `smmla` panel run, `nsb` super-blocks) x NP token pairs from pair `p0`
/// (`a.qp`): `[pair][token of the pair][row]` — a pad token past `a.n` is left 0. `MN`: the
/// format has minimums; `ABS`: its chunk scales are in the codes.
#[target_feature(enable = "neon,dotprod")]
unsafe fn quad_tile_mm<const NP: usize, const MN: bool, const ABS: bool>(
    p: *const int8x16_t,
    nsb: usize,
    a: &Q8Act,
    p0: usize,
) -> [[[f32; 4]; 2]; NP] {
    unsafe {
        let (k, n) = (a.k, a.n);
        let qp = a.qp.as_ptr();
        let mut acc = [[vdupq_n_f32(0.0); 2]; NP];
        for sb in 0..nsb {
            let o = p.add(sb * M_PANEL);
            // [pair][row pair]: lanes (2h, t0), (2h, t1), (2h + 1, t0), (2h + 1, t1)
            let mut ai = [[vdupq_n_s32(0); 2]; NP];
            for c in 0..16 {
                let w = o.add(M_CODES + 4 * c);
                let (w0, w1, w2, w3) = (*w, *w.add(1), *w.add(2), *w.add(3));
                let (sc0, sc1) = if ABS {
                    (vdupq_n_s32(0), vdupq_n_s32(0))
                } else {
                    (
                        vreinterpretq_s32_s8(*o.add(M_SCALES + 2 * c)),
                        vreinterpretq_s32_s8(*o.add(M_SCALES + 2 * c + 1)),
                    )
                };
                for (q, aq) in ai.iter_mut().enumerate() {
                    let x = qp.add(((p0 + q) * (k / 8) + sb * 32 + 2 * c) * 16);
                    let (x0, x1) = (vld1q_s8(x), vld1q_s8(x.add(16)));
                    if ABS {
                        aq[0] = smmla!(aq[0], w0, x0);
                        aq[0] = smmla!(aq[0], w1, x1);
                        aq[1] = smmla!(aq[1], w2, x0);
                        aq[1] = smmla!(aq[1], w3, x1);
                    } else {
                        let s0 = smmla!(smmla!(vdupq_n_s32(0), w0, x0), w1, x1);
                        let s1 = smmla!(smmla!(vdupq_n_s32(0), w2, x0), w3, x1);
                        aq[0] = vmlaq_s32(aq[0], s0, sc0);
                        aq[1] = vmlaq_s32(aq[1], s1, sc1);
                    }
                }
            }
            let dv = vreinterpretq_f32_s8(*o.add(M_DV));
            let dmv = vreinterpretq_f32_s8(*o.add(M_DMV));
            for q in 0..NP {
                // token t0's rows 0..3 are lanes 0 and 2 of both row pairs, t1's lanes 1 and 3
                let tr = [
                    vuzp1q_s32(ai[q][0], ai[q][1]),
                    vuzp2q_s32(ai[q][0], ai[q][1]),
                ];
                for (j, &tj) in tr.iter().enumerate() {
                    let tt = 2 * (p0 + q) + j;
                    if tt >= n {
                        continue;
                    }
                    let da = *a.d.get_unchecked(tt * nsb + sb);
                    acc[q][j] = vfmaq_f32(acc[q][j], vcvtq_f32_s32(tj), vmulq_n_f32(dv, da));
                    if MN {
                        let s16 = a.s16.as_ptr().add(tt * (k / 16) + sb * 16);
                        let mut mi = vdupq_n_s32(0);
                        for i in 0..8 {
                            let m = vreinterpretq_s16_s8(*o.add(M_MINS + i));
                            mi = vmlal_n_s16(mi, vget_low_s16(m), *s16.add(2 * i));
                            mi = vmlal_n_s16(mi, vget_high_s16(m), *s16.add(2 * i + 1));
                        }
                        acc[q][j] = vfmaq_f32(acc[q][j], vcvtq_f32_s32(mi), vmulq_n_f32(dmv, da));
                    }
                }
            }
        }
        let mut r = [[[0f32; 4]; 2]; NP];
        for q in 0..NP {
            for j in 0..2 {
                vst1q_f32(r[q][j].as_mut_ptr(), acc[q][j]);
            }
        }
        r
    }
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn tile_mm<const NP: usize>(
    fmt: Fmt,
    p: *const int8x16_t,
    nsb: usize,
    a: &Q8Act,
    p0: usize,
) -> [[[f32; 4]; 2]; NP] {
    unsafe {
        match (has_mins(fmt), absorbs(fmt)) {
            (true, true) => quad_tile_mm::<NP, true, true>(p, nsb, a, p0),
            (true, false) => quad_tile_mm::<NP, true, false>(p, nsb, a, p0),
            (false, true) => quad_tile_mm::<NP, false, true>(p, nsb, a, p0),
            (false, false) => quad_tile_mm::<NP, false, false>(p, nsb, a, p0),
        }
    }
}

/// One [`l32`] block decoded: elements 0..15 and 16..31 as int8 codes, d and the minimum
/// (the row kernels' `row_q8_0` / `row_q4_0` / `row_l32` arithmetic).
#[target_feature(enable = "neon")]
unsafe fn decode32(fmt: Fmt, blk: *const u8) -> (int8x16_t, int8x16_t, f32, f32) {
    unsafe {
        let m4 = vdupq_n_u8(0x0F);
        match fmt {
            Fmt::Q8_0 => (
                vld1q_s8(blk.add(2) as *const i8),
                vld1q_s8(blk.add(18) as *const i8),
                f16(blk),
                0.0,
            ),
            Fmt::Q4_0 => {
                let q = vld1q_u8(blk.add(2));
                let v8 = vdupq_n_s8(8);
                (
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4)), v8),
                    vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)), v8),
                    f16(blk),
                    0.0,
                )
            }
            _ => {
                let kind = match fmt {
                    Fmt::Q4_1 => L_Q41,
                    Fmt::Q5_0 => L_Q50,
                    Fmt::Q5_1 => L_Q51,
                    Fmt::IQ4NL => L_NL,
                    _ => L_MXG,
                };
                let (_, qo) = l32_layout(kind);
                let q = vld1q_u8(blk.add(qo));
                let mut lo = vandq_u8(q, m4);
                let mut hi = vshrq_n_u8::<4>(q);
                if kind == L_Q50 || kind == L_Q51 {
                    let qh = rd32(blk.add(qo - 4));
                    let bitm = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
                    let m10 = vdupq_n_u8(0x10);
                    let hl = vcombine_u8(vdup_n_u8(qh as u8), vdup_n_u8((qh >> 8) as u8));
                    let hh = vcombine_u8(vdup_n_u8((qh >> 16) as u8), vdup_n_u8((qh >> 24) as u8));
                    lo = vorrq_u8(lo, vandq_u8(vtstq_u8(hl, bitm), m10));
                    hi = vorrq_u8(hi, vandq_u8(vtstq_u8(hh, bitm), m10));
                }
                let (wl, wh) = if kind == L_NL || kind == L_MXG {
                    let lut = vld1q_s8(if kind == L_MXG {
                        crate::mxfp::E2M1_X2_I8.as_ptr()
                    } else {
                        crate::KVALUES_IQ4XS.as_ptr()
                    });
                    (vqtbl1q_s8(lut, lo), vqtbl1q_s8(lut, hi))
                } else if kind == L_Q50 {
                    let v16 = vdupq_n_s8(16);
                    (
                        vsubq_s8(vreinterpretq_s8_u8(lo), v16),
                        vsubq_s8(vreinterpretq_s8_u8(hi), v16),
                    )
                } else {
                    (vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(hi))
                };
                let d = if kind == L_MXG {
                    e8m0_half(*blk)
                } else {
                    f16(blk)
                };
                let mn = if kind == L_Q41 || kind == L_Q51 {
                    f16(blk.add(2))
                } else {
                    0.0
                };
                (wl, wh, d, mn)
            }
        }
    }
}

/// One MLX affine block's two 32-weight halves decoded as [`decode32`]'s blocks: the same
/// scale for both, the minimum `b` (MA8: `b + 128 s`, its codes signed).
#[inline(always)]
unsafe fn decode_ma(kind: u8, blk: *const u8) -> [(int8x16_t, int8x16_t, f32, f32); 2] {
    unsafe {
        let w = ma_codes_rt(kind, blk);
        let s = f16(blk);
        let mut mn = f16(blk.add(2));
        if kind == L_MA8 {
            mn += 128.0 * s;
        }
        [(w[0][0], w[0][1], s, mn), (w[1][0], w[1][1], s, mn)]
    }
}

/// Pack rows `rows[0..4]` (each `nb` [`l32`] 32-weight units) into `out` (`nb` panels of
/// [`B_PANEL`]). An MLX affine block is two units: decoded once, packed as two panels.
#[target_feature(enable = "neon")]
unsafe fn pack_quad32(fmt: Fmt, rows: [*const u8; 4], nb: usize, out: *mut int8x16_t) {
    unsafe {
        let bb = fmt.block_bytes();
        if let Some(kind) = fmt.ma_kind() {
            for b2 in 0..nb / 2 {
                let s: [_; 4] = std::array::from_fn(|i| decode_ma(kind, rows[i].add(b2 * bb)));
                for h in 0..2 {
                    put_quad32(
                        [s[0][h], s[1][h], s[2][h], s[3][h]],
                        out.add((2 * b2 + h) * B_PANEL),
                    );
                }
            }
            return;
        }
        for b in 0..nb {
            let s = [
                decode32(fmt, rows[0].add(b * bb)),
                decode32(fmt, rows[1].add(b * bb)),
                decode32(fmt, rows[2].add(b * bb)),
                decode32(fmt, rows[3].add(b * bb)),
            ];
            put_quad32(s, out.add(b * B_PANEL));
        }
    }
}

/// One unit of four rows (decoded as [`decode32`]'s) into its panel at `o`.
#[inline(always)]
unsafe fn put_quad32(s: [(int8x16_t, int8x16_t, f32, f32); 4], o: *mut int8x16_t) {
    unsafe {
        for (h, (i, j)) in [(0usize, 1usize), (2, 3)].into_iter().enumerate() {
            let u = |v: int8x16_t| vreinterpretq_u64_s8(v);
            let w = o.add(B_CODES + 4 * h);
            *w = vreinterpretq_s8_u64(vzip1q_u64(u(s[i].0), u(s[j].0)));
            *w.add(1) = vreinterpretq_s8_u64(vzip2q_u64(u(s[i].0), u(s[j].0)));
            *w.add(2) = vreinterpretq_s8_u64(vzip1q_u64(u(s[i].1), u(s[j].1)));
            *w.add(3) = vreinterpretq_s8_u64(vzip2q_u64(u(s[i].1), u(s[j].1)));
            let dv = [s[i].2, s[i].2, s[j].2, s[j].2];
            let mv = [s[i].3, s[i].3, s[j].3, s[j].3];
            *o.add(B_DV + h) = vreinterpretq_s8_f32(vld1q_f32(dv.as_ptr()));
            *o.add(B_MV + h) = vreinterpretq_s8_f32(vld1q_f32(mv.as_ptr()));
        }
    }
}

/// Four rows (one [`pack_quad32`] run, `nb` blocks) x NP token pairs from pair `p0`, laid
/// out as [`quad_tile_mm`]'s. `MN`: the format has a minimum.
#[target_feature(enable = "neon,dotprod")]
unsafe fn quad_tile32<const NP: usize, const MN: bool>(
    p: *const int8x16_t,
    nb: usize,
    a: &Q8Act,
    p0: usize,
) -> [[[f32; 4]; 2]; NP] {
    unsafe {
        let k = a.k;
        let (qp, dp, sp) = (a.qp.as_ptr(), a.dp.as_ptr(), a.sp.as_ptr());
        let mut acc = [[vdupq_n_f32(0.0); 2]; NP];
        for b in 0..nb {
            let o = p.add(b * B_PANEL);
            let w: [int8x16_t; 8] = std::array::from_fn(|i| *o.add(B_CODES + i));
            let dv = [
                vreinterpretq_f32_s8(*o.add(B_DV)),
                vreinterpretq_f32_s8(*o.add(B_DV + 1)),
            ];
            for (q, aq) in acc.iter_mut().enumerate() {
                let x = qp.add(((p0 + q) * (k / 8) + 4 * b) * 16);
                let xs: [int8x16_t; 4] = std::array::from_fn(|g| vld1q_s8(x.add(16 * g)));
                let sa = (p0 + q) * nb + b;
                let da = vld1q_f32(dp.add(4 * sa));
                for (h, ah) in aq.iter_mut().enumerate() {
                    let mut s = smmla!(vdupq_n_s32(0), w[4 * h], xs[0]);
                    s = smmla!(s, w[4 * h + 1], xs[1]);
                    s = smmla!(s, w[4 * h + 2], xs[2]);
                    s = smmla!(s, w[4 * h + 3], xs[3]);
                    *ah = vfmaq_f32(*ah, vcvtq_f32_s32(s), vmulq_f32(dv[h], da));
                    if MN {
                        let mv = vreinterpretq_f32_s8(*o.add(B_MV + h));
                        *ah = vfmaq_f32(*ah, mv, vld1q_f32(sp.add(4 * sa)));
                    }
                }
            }
        }
        let mut r = [[[0f32; 4]; 2]; NP];
        for q in 0..NP {
            // token j of the pair: rows (0, 1) are lanes j / 2 + j of acc[q][0], (2, 3) of [1]
            vst1q_f32(r[q][0].as_mut_ptr(), vuzp1q_f32(acc[q][0], acc[q][1]));
            vst1q_f32(r[q][1].as_mut_ptr(), vuzp2q_f32(acc[q][0], acc[q][1]));
        }
        r
    }
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn tile32<const NP: usize>(
    fmt: Fmt,
    p: *const int8x16_t,
    nb: usize,
    a: &Q8Act,
    p0: usize,
) -> [[[f32; 4]; 2]; NP] {
    unsafe {
        if l32_mins(fmt) {
            quad_tile32::<NP, true>(p, nb, a, p0)
        } else {
            quad_tile32::<NP, false>(p, nb, a, p0)
        }
    }
}

thread_local! {
    static BUF: RefCell<Vec<int8x16_t>> = const { RefCell::new(Vec::new()) };
}

/// Rows a packed block: a multiple of 4 whose panel fits [`BLOCK_PANEL_BYTES`], at least 4,
/// and at most what leaves every thread ~4 blocks.
pub(super) fn block_rows(m: usize, k: usize, threads: usize) -> usize {
    let quad = k / 256 * if i8mm() { M_PANEL } else { PANEL } * 16;
    let by_cache = (BLOCK_PANEL_BYTES / quad.max(1)).max(1) * 4;
    let by_balance = m.div_ceil(4 * threads.max(1)).next_multiple_of(4).max(4);
    by_cache.min(by_balance)
}

/// Rows `r0 .. r0 + nr` of `w` against tokens `0 .. a.n()`: `out[t·ldo + r]` (as the x86
/// `pack::rows_tokens`).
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
    if l32(fmt) {
        // SAFETY: as this function's (`a.qp` / `a.dp` are only built where `i8mm` runs; an
        // input laid out without them takes the row kernels).
        unsafe {
            if a.dp.is_empty() {
                super::rows_tokens(fmt, w, r0, nr, a, 0, n, out, ldo);
            } else {
                rows_tokens_mm32(fmt, w, r0, nr, a, out, ldo);
            }
        }
        return;
    }
    if !a.qp.is_empty() {
        // SAFETY: as this function's (`a.qp` is only built where `i8mm` runs).
        unsafe { rows_tokens_mm(fmt, w, r0, nr, a, out, ldo) };
        return;
    }
    BUF.with(|buf| {
        let mut buf = buf.borrow_mut();
        let need = nq * nsb * PANEL;
        if buf.len() < need {
            // SAFETY: NEON is baseline on aarch64
            buf.resize(need, unsafe { vdupq_n_s8(0) });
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
            for r in 4 * nq..nr {
                let row = w.as_ptr().add((r0 + r) * rb);
                for t in 0..n {
                    *out.add(t * ldo + r) = row_tile::<1>(fmt, row, a, t)[0];
                }
            }
        }
    });
}

/// [`rows_tokens`] on the `smmla` panels (`a.qp` built): token pairs NP_MAX at a time.
///
/// # Safety
/// As [`rows_tokens`], and the CPU has `i8mm`.
unsafe fn rows_tokens_mm(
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
    let np = n.div_ceil(2);
    let nq = nr / 4;
    BUF.with(|buf| {
        let mut buf = buf.borrow_mut();
        let need = nq * nsb * M_PANEL;
        if buf.len() < need {
            // SAFETY: NEON is baseline on aarch64
            buf.resize(need, unsafe { vdupq_n_s8(0) });
        }
        let p = buf.as_mut_ptr();
        unsafe {
            for q in 0..nq {
                let base = w.as_ptr().add((r0 + 4 * q) * rb);
                pack_quad_mm(
                    fmt,
                    [base, base.add(rb), base.add(2 * rb), base.add(3 * rb)],
                    nsb,
                    bb,
                    p.add(q * nsb * M_PANEL),
                );
            }
            let put = |pp: usize, q: usize, v: &[[f32; 4]; 2]| {
                for (j, vj) in v.iter().enumerate() {
                    let t = 2 * pp + j;
                    if t < n {
                        let o = out.add(t * ldo + 4 * q);
                        for (i, &x) in vj.iter().enumerate() {
                            *o.add(i) = x;
                        }
                    }
                }
            };
            let mut pp = 0;
            while pp + NP_MAX <= np {
                for q in 0..nq {
                    let v = tile_mm::<NP_MAX>(fmt, p.add(q * nsb * M_PANEL), nsb, a, pp);
                    for (i, vi) in v.iter().enumerate() {
                        put(pp + i, q, vi);
                    }
                }
                pp += NP_MAX;
            }
            while pp < np {
                for q in 0..nq {
                    put(
                        pp,
                        q,
                        &tile_mm::<1>(fmt, p.add(q * nsb * M_PANEL), nsb, a, pp)[0],
                    );
                }
                pp += 1;
            }
            for r in 4 * nq..nr {
                let row = w.as_ptr().add((r0 + r) * rb);
                for t in 0..n {
                    *out.add(t * ldo + r) = row_tile::<1>(fmt, row, a, t)[0];
                }
            }
        }
    });
}

/// [`rows_tokens`] for the [`l32`] formats on `smmla` (`a.qp` and `a.dp` built).
///
/// # Safety
/// As [`rows_tokens`], and the CPU has `i8mm`.
unsafe fn rows_tokens_mm32(
    fmt: Fmt,
    w: &[u8],
    r0: usize,
    nr: usize,
    a: &Q8Act,
    out: *mut f32,
    ldo: usize,
) {
    let k = a.k;
    let nb = k / 32;
    let rb = fmt.row_bytes(k);
    let n = a.n;
    let np = n.div_ceil(2);
    let nq = nr / 4;
    BUF.with(|buf| {
        let mut buf = buf.borrow_mut();
        let need = nq * nb * B_PANEL;
        if buf.len() < need {
            // SAFETY: NEON is baseline on aarch64
            buf.resize(need, unsafe { vdupq_n_s8(0) });
        }
        let p = buf.as_mut_ptr();
        unsafe {
            for q in 0..nq {
                let base = w.as_ptr().add((r0 + 4 * q) * rb);
                pack_quad32(
                    fmt,
                    [base, base.add(rb), base.add(2 * rb), base.add(3 * rb)],
                    nb,
                    p.add(q * nb * B_PANEL),
                );
            }
            let put = |pp: usize, q: usize, v: &[[f32; 4]; 2]| {
                for (j, vj) in v.iter().enumerate() {
                    let t = 2 * pp + j;
                    if t < n {
                        let o = out.add(t * ldo + 4 * q);
                        for (i, &x) in vj.iter().enumerate() {
                            *o.add(i) = x;
                        }
                    }
                }
            };
            let mut pp = 0;
            while pp + NP_MAX <= np {
                for q in 0..nq {
                    let v = tile32::<NP_MAX>(fmt, p.add(q * nb * B_PANEL), nb, a, pp);
                    for (i, vi) in v.iter().enumerate() {
                        put(pp + i, q, vi);
                    }
                }
                pp += NP_MAX;
            }
            while pp < np {
                for q in 0..nq {
                    put(
                        pp,
                        q,
                        &tile32::<1>(fmt, p.add(q * nb * B_PANEL), nb, a, pp)[0],
                    );
                }
                pp += 1;
            }
            for r in 4 * nq..nr {
                let row = w.as_ptr().add((r0 + r) * rb);
                for t in 0..n {
                    *out.add(t * ldo + r) = row_tile::<1>(fmt, row, a, t)[0];
                }
            }
        }
    });
}
