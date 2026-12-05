// deliberate: needless_range_loop — explicit lane / block / token indexing in the int8 dot
// kernels; unused_unsafe — explicit `unsafe` blocks kept inside the `#[target_feature]`
// unsafe fns for edition-2024 `unsafe_op_in_unsafe_fn` forward-compat.
#![allow(clippy::needless_range_loop, unused_unsafe, clippy::too_many_arguments)]

//! W·A8 CPU matvec + prefill GEMM (x86_64 AVX2, aarch64 NEON `sdot`): the f32 activation is
//! quantized to int8 ONCE (per matvec, or per prefill chunk), and each weight format's integer
//! codes are dotted against it (`maddubs` / `madd` on x86, `sdot` on ARM), the block scales
//! applied in f32 once per block.
//!
//! The f32-activation kernels in `lib.rs` widen every code to f32 and FMA it — ~4-5x the
//! µops a weight of an integer dot — and run one row at a time, so on an AVX2 host (no
//! AVX-512 / VNNI) they were compute-bound well short of DRAM, and prefill re-streamed
//! every weight per token. Here a weight block is decoded once and applied to a tile of up
//! to [`NT_MAX`] tokens.
//!
//! LOSSY (the activation's int8 rounding), like llama.cpp's CPU backend and our GPU int8
//! paths, so it is off unless enabled ([`set_formats`], driven by the `cpu:w8a8:<fmt>`
//! verdicts — graded against the fair W8A8 reference [`Q8Act::dequantize`] + the f32
//! kernel, and enabled only where it is faster too; `RUSTLLAMA_CPU_W8A8=0|1` overrides).
//!
//! The activation is int8 codes with an f32 scale per block — 32 codes for the 32-weight
//! formats (Q8_0, Q4_0: the weight scale changes every 32 anyway), 256 for the K-quants
//! (Q4_K, Q6_K, as llama.cpp's CPU backend quantizes them) so a super-block's sub-block
//! scales go INTO the integer dot (`madd` / `mla` by the 6- or 8-bit scale) and the whole
//! super-block accumulates in int32 — one convert and one FMA a super-block and token, not
//! one a 32-weight sub-block. Each 16 codes' integer sum rides along (the offset / minimum
//! terms — Q4_0's −8, Q6_K's −32, Q4_K's mins — become one integer correction per block,
//! never a per-weight op). On Broadwell the multiplies (`maddubs`, `madd`) and the nibble
//! shifts all issue on port 0; with the K-quants' per-sub-block float work gone, that port
//! is what bounds them (2 µops a 32-weight sub-block and token). On ARM (`sdot`, signed ×
//! signed) Q4_0's −8 and Q6_K's −32 go into the codes instead (one subtract a weight vector,
//! shared by the token tile).

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

#[cfg(target_arch = "aarch64")]
use neon::{quantize_span_simd, row_tile, simd_ok};
#[cfg(target_arch = "x86_64")]
use x86::{quantize_span_simd, row_tile, simd_ok};

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

/// Codes per activation block of the 32-weight formats (the K-quants' is 256).
pub const QK: usize = 32;
/// Tokens a kernel call takes at once (the prefill tile).
pub const NT_MAX: usize = 4;

/// The weight formats with a W·A8 kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmt {
    Q8_0,
    Q4_0,
    Q4K,
    Q6K,
}

impl Fmt {
    /// Bit of this format in the [`set_formats`] mask.
    pub const fn bit(self) -> u32 {
        match self {
            Fmt::Q8_0 => 1,
            Fmt::Q4_0 => 2,
            Fmt::Q4K => 4,
            Fmt::Q6K => 8,
        }
    }
    /// All formats.
    pub const ALL: [Fmt; 4] = [Fmt::Q8_0, Fmt::Q4_0, Fmt::Q4K, Fmt::Q6K];
    /// The verdict / log name.
    pub const fn name(self) -> &'static str {
        match self {
            Fmt::Q8_0 => "q8_0",
            Fmt::Q4_0 => "q4_0",
            Fmt::Q4K => "q4_k",
            Fmt::Q6K => "q6_k",
        }
    }
    /// Weights a block (the K granularity).
    pub const fn qk(self) -> usize {
        match self {
            Fmt::Q8_0 | Fmt::Q4_0 => 32,
            Fmt::Q4K | Fmt::Q6K => 256,
        }
    }
    const fn block_bytes(self) -> usize {
        match self {
            Fmt::Q8_0 => 34,
            Fmt::Q4_0 => 18,
            Fmt::Q4K => 144,
            Fmt::Q6K => 210,
        }
    }
    /// Bytes of one row of `k` weights.
    pub const fn row_bytes(self, k: usize) -> usize {
        k / self.qk() * self.block_bytes()
    }
    /// Codes per activation scale this format's kernel takes (= its weight block).
    pub const fn act_block(self) -> usize {
        self.qk()
    }
}

static FORMATS: AtomicU32 = AtomicU32::new(0);

/// Enable the W·A8 path for the formats in `mask` ([`Fmt::bit`]s; 0 = off, the default).
pub fn set_formats(mask: u32) {
    FORMATS.store(mask, Ordering::Relaxed);
}

fn env_override() -> Option<bool> {
    static E: OnceLock<Option<bool>> = OnceLock::new();
    *E.get_or_init(
        || match std::env::var("RUSTLLAMA_CPU_W8A8").ok().as_deref() {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        },
    )
}

/// The kernels can run here: AVX2 + FMA + F16C on x86_64, the dot-product extension on
/// aarch64 (Armv8.2+: Neoverse, Cortex-X / A7xx, Apple M).
pub fn cpu_ok() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(simd_ok)
}

/// Whether `fmt`'s matvecs / GEMMs take this path (`k` must be a multiple of its block).
pub fn enabled(fmt: Fmt, k: usize) -> bool {
    if !cpu_ok() || k == 0 || k % fmt.qk() != 0 {
        return false;
    }
    match env_override() {
        Some(on) => on,
        None => FORMATS.load(Ordering::Relaxed) & fmt.bit() != 0,
    }
}

/// Activations (`n` tokens of `k`) quantized to int8 per block of `blk` (32 or 256, from
/// [`Fmt::act_block`]): codes, the block's f32 scale (`amax / 127`, codes
/// `round_ties_even(x · 127 / amax)`), each 16 codes' sum, and per block Σcodes and
/// `d · Σcodes`.
#[derive(Default, Clone)]
pub struct Q8Act {
    k: usize,
    n: usize,
    blk: usize,
    qs: Vec<i8>,
    d: Vec<f32>,
    s16: Vec<i16>,
    s32: Vec<i32>,
    ds: Vec<f32>,
}

impl Q8Act {
    /// Quantize `xs` (`n` rows of `k`, `k` a multiple of the block) for `fmt`'s kernels.
    pub fn quantize(fmt: Fmt, xs: &[f32], k: usize, n: usize) -> Self {
        let mut a = Q8Act::default();
        a.quantize_into(fmt, xs, k, n);
        a
    }

    /// [`Self::quantize`] into this buffer (reused across calls).
    pub fn quantize_into(&mut self, fmt: Fmt, xs: &[f32], k: usize, n: usize) {
        let blk = fmt.act_block();
        assert!(k % blk == 0 && xs.len() >= k * n);
        let nb = k / blk;
        self.k = k;
        self.n = n;
        self.blk = blk;
        self.qs.resize(k * n, 0);
        self.d.resize(nb * n, 0.0);
        self.s16.resize(k / 16 * n, 0);
        self.s32.resize(nb * n, 0);
        self.ds.resize(nb * n, 0.0);
        let total = nb * n;
        let p = BlockPtrs {
            qs: self.qs.as_mut_ptr(),
            d: self.d.as_mut_ptr(),
            s16: self.s16.as_mut_ptr(),
            s32: self.s32.as_mut_ptr(),
            ds: self.ds.as_mut_ptr(),
        };
        // a prompt chunk's quantization is ~1 ms serial (512 tokens × 2560): split it
        if k * n >= 1 << 17 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            let step = (1usize << 15) / blk;
            (0..total.div_ceil(step)).into_par_iter().for_each(|c| {
                let pp = p;
                // SAFETY: each task writes only its own blocks' slots.
                unsafe { quantize_blocks(xs, pp, blk, c * step, (c * step + step).min(total)) };
            });
        } else {
            // SAFETY: the buffers hold `total` blocks.
            unsafe { quantize_blocks(xs, p, blk, 0, total) };
        }
    }

    /// The activations these codes stand for (`q · d`) — the fair W8A8 reference's input:
    /// an f32 kernel over these computes what the int8 kernels do, up to f32 summation order.
    pub fn dequantize(&self) -> Vec<f32> {
        (0..self.k * self.n)
            .map(|i| self.qs[i] as f32 * self.d[i / self.blk])
            .collect()
    }

    /// Tokens held.
    pub fn n(&self) -> usize {
        self.n
    }
}

#[derive(Clone, Copy)]
struct BlockPtrs {
    qs: *mut i8,
    d: *mut f32,
    s16: *mut i16,
    s32: *mut i32,
    ds: *mut f32,
}
// SAFETY: the quantization tasks write disjoint blocks through it.
unsafe impl Send for BlockPtrs {}
unsafe impl Sync for BlockPtrs {}

/// Quantize blocks `b0 .. b1` (of `blk` codes) of `xs` into `p`'s slots.
///
/// # Safety
/// `xs` holds `b1 · blk` values and `p`'s buffers `b1` blocks; no other writer of these
/// blocks runs concurrently.
unsafe fn quantize_blocks(xs: &[f32], p: BlockPtrs, blk: usize, b0: usize, b1: usize) {
    let simd = cpu_ok();
    for b in b0..b1 {
        let x = &xs[b * blk..(b + 1) * blk];
        unsafe {
            let q = std::slice::from_raw_parts_mut(p.qs.add(b * blk), blk);
            // the SIMD ISA present when simd; x / q hold blk (a multiple of 32) elements.
            let d = if simd {
                quantize_span_simd(x.as_ptr(), q.as_mut_ptr(), blk)
            } else {
                quantize_block_scalar(x, q)
            };
            let mut sum = 0i32;
            for (g, c) in q.as_chunks::<16>().0.iter().enumerate() {
                let s: i32 = c.iter().map(|&v| v as i32).sum();
                *p.s16.add(b * blk / 16 + g) = s as i16;
                sum += s;
            }
            *p.d.add(b) = d;
            *p.s32.add(b) = sum;
            *p.ds.add(b) = d * sum as f32;
        }
    }
}

/// The scalar definition of the block quantization (the SIMD forms give the same bits).
pub fn quantize_block_scalar(x: &[f32], q: &mut [i8]) -> f32 {
    let amax = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
    let (d, inv) = if amax > 0.0 {
        (amax / 127.0, 127.0 / amax)
    } else {
        (0.0, 0.0)
    };
    for (o, &v) in q.iter_mut().zip(x) {
        *o = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    d
}

#[inline(always)]
unsafe fn rd16(p: *const u8) -> u16 {
    unsafe { std::ptr::read_unaligned(p as *const u16) }
}
#[inline(always)]
unsafe fn rd32(p: *const u8) -> u32 {
    unsafe { std::ptr::read_unaligned(p as *const u32) }
}

/// The 6-bit scales and minimums of a Q4_K super-block (12 bytes at `p`), byte j of each
/// result sub-block j's: sub-blocks 0..3 the low 6 bits of bytes 0..3 (scales) / 4..7
/// (mins); 4..7 the nibbles of bytes 8..11 with the top two bits of bytes 0..3 / 4..7
/// above them.
#[inline(always)]
unsafe fn q4k_scales(p: *const u8) -> (u64, u64) {
    unsafe {
        let w0 = rd32(p);
        let w1 = rd32(p.add(4));
        let w2 = rd32(p.add(8));
        let sc_lo = w0 & 0x3f3f_3f3f;
        let mn_lo = w1 & 0x3f3f_3f3f;
        let sc_hi = (w2 & 0x0f0f_0f0f) | (((w0 >> 6) & 0x0303_0303) << 4);
        let mn_hi = ((w2 >> 4) & 0x0f0f_0f0f) | (((w1 >> 6) & 0x0303_0303) << 4);
        (
            ((sc_hi as u64) << 32) | sc_lo as u64,
            ((mn_hi as u64) << 32) | mn_lo as u64,
        )
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{q4k_scales, rd16, Fmt, Q8Act, QK};
    use std::arch::x86_64::*;

    pub(super) fn simd_ok() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }

    /// Quantize `len` (a multiple of 32) values with one scale (the same bits as
    /// `quantize_block_scalar`).
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn quantize_span_simd(x: *const f32, q: *mut i8, len: usize) -> f32 {
        unsafe {
            let sign = _mm256_set1_ps(-0.0);
            let mut m = _mm256_setzero_ps();
            let mut i = 0;
            while i < len {
                m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(x.add(i))));
                i += 8;
            }
            let m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<0x55>(m2, m2));
            let amax = _mm_cvtss_f32(m1);
            let (d, inv) = if amax > 0.0 {
                (amax / 127.0, 127.0 / amax)
            } else {
                (0.0, 0.0)
            };
            let iv = _mm256_set1_ps(inv);
            let mut i = 0;
            while i < len {
                // cvtps rounds to nearest-even (the default MXCSR) = round_ties_even; |x·inv| <= 127
                let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x.add(i)), iv));
                let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x.add(i + 8)), iv));
                let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x.add(i + 16)), iv));
                let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x.add(i + 24)), iv));
                // packs interleave the 128-bit lanes: dwords come out as elements
                // [0-3, 8-11, 16-19, 24-27 | 4-7, 12-15, 20-23, 28-31]
                let p = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
                let p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                _mm256_storeu_si256(q.add(i) as *mut __m256i, p);
                i += 32;
            }
            d
        }
    }

    /// f16 bits -> f32 (F16C, one lane).
    #[target_feature(enable = "avx2,f16c")]
    #[inline]
    unsafe fn f16_bits(h: u16) -> f32 {
        unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32))) }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        unsafe {
            let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
            _mm_cvtss_f32(s)
        }
    }

    /// One row × NT tokens of Q8_0 (34-byte blocks: f16 d, 32 × i8). The weight's sign moves
    /// onto the activation (`maddubs` takes an unsigned first operand).
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_q8_0<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let ones = _mm256_set1_epi16(1);
            let mut acc = [_mm256_setzero_ps(); NT];
            for b in 0..nb {
                let blk = row.add(b * 34);
                let dw = f16_bits(rd16(blk));
                let w = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let aw = _mm256_sign_epi8(w, w);
                for t in 0..NT {
                    let tt = t0 + t;
                    let x =
                        _mm256_loadu_si256(a.qs.as_ptr().add(tt * k + b * QK) as *const __m256i);
                    let p =
                        _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w)), ones);
                    let s = _mm256_set1_ps(dw * *a.d.get_unchecked(tt * nb + b));
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, acc[t]);
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = hsum_ps(acc[t]);
            }
            r
        }
    }

    /// One row × NT tokens of Q4_0 (18-byte blocks: f16 d, 16 bytes of nibbles — low nibbles
    /// elements 0..15, high 16..31; value = d·(q − 8)). The −8 comes off each of the 8 lanes as
    /// the block's code sum (8 lanes × Σa = 8·Σa), exact in integer.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_q4_0<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let ones = _mm256_set1_epi16(1);
            let m4 = _mm_set1_epi8(0x0F);
            let mut acc = [_mm256_setzero_ps(); NT];
            for b in 0..nb {
                let blk = row.add(b * 18);
                let dw = f16_bits(rd16(blk));
                let q = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let lo = _mm_and_si128(q, m4);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), m4);
                let w = _mm256_set_m128i(hi, lo);
                for t in 0..NT {
                    let tt = t0 + t;
                    let x =
                        _mm256_loadu_si256(a.qs.as_ptr().add(tt * k + b * QK) as *const __m256i);
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), ones);
                    let p =
                        _mm256_sub_epi32(p, _mm256_set1_epi32(*a.s32.get_unchecked(tt * nb + b)));
                    let s = _mm256_set1_ps(dw * *a.d.get_unchecked(tt * nb + b));
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, acc[t]);
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = hsum_ps(acc[t]);
            }
            r
        }
    }

    /// One row × NT tokens of Q4_K (144-byte super-blocks: f16 d, f16 dmin, 12 bytes of 6-bit
    /// scales / mins, 128 bytes of nibbles — chunk c's low nibbles are sub-block 2c, its high
    /// nibbles 2c + 1; value = d·sc·q − dmin·m) against 256-code activation blocks: each
    /// sub-block's `maddubs` pairs are `madd`-ed against its scale (16 × i16 broadcast,
    /// shared by the tile) and summed in int32 over the super-block; the minimums are one
    /// `madd` of the 16-code sums against [m_j, m_j] pairs.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_q4_k<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m4 = _mm256_set1_epi8(0x0F);
            let mut acc = [_mm256_setzero_ps(); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 144);
                let d = f16_bits(rd16(blk));
                let dmin = f16_bits(rd16(blk.add(2)));
                let (scb, mnb) = q4k_scales(blk.add(4));
                let mn8 = _mm_set_epi64x(0, mnb as i64);
                let mn_dup = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mn8, mn8));
                let mut ai = [_mm256_setzero_si256(); NT];
                let qb = blk.add(16);
                for c in 0..4 {
                    let q = _mm256_loadu_si256(qb.add(32 * c) as *const __m256i);
                    let lo = _mm256_and_si256(q, m4);
                    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(q), m4);
                    let sl = _mm256_set1_epi16(((scb >> (16 * c)) & 0xff) as i16);
                    let sh = _mm256_set1_epi16(((scb >> (16 * c + 8)) & 0xff) as i16);
                    for t in 0..NT {
                        let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 64 * c);
                        let xl = _mm256_loadu_si256(ap as *const __m256i);
                        let xh = _mm256_loadu_si256(ap.add(32) as *const __m256i);
                        let pl = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, xl), sl);
                        let ph = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, xh), sh);
                        ai[t] = _mm256_add_epi32(ai[t], _mm256_add_epi32(pl, ph));
                    }
                }
                for t in 0..NT {
                    let tt = t0 + t;
                    let bs = _mm256_loadu_si256(
                        a.s16.as_ptr().add(tt * (k / 16) + sb * 16) as *const __m256i
                    );
                    let mi = _mm256_madd_epi16(bs, mn_dup);
                    let da = *a.d.get_unchecked(tt * nsb + sb);
                    acc[t] =
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(ai[t]), _mm256_set1_ps(d * da), acc[t]);
                    acc[t] =
                        _mm256_fnmadd_ps(_mm256_cvtepi32_ps(mi), _mm256_set1_ps(dmin * da), acc[t]);
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = hsum_ps(acc[t]);
            }
            r
        }
    }

    /// One row × NT tokens of Q6_K (210-byte super-blocks: ql[128] low nibbles, qh[64] high
    /// bit pairs, 16 × i8 scales, f16 d; 32-element group j = 4n + p takes ql bytes
    /// 64n + 32(p & 1) .. (low nibbles for p < 2, high for p >= 2) and bit pair p of qh bytes
    /// 32n.., scale index = element / 16; value = d·sc·(q − 32)) against 256-code activation
    /// blocks. The group's two 16-element scales go INTO the integer dot (`madd` against
    /// [sc_2j × 8 | sc_2j+1 × 8]) and the super-block sums in int32; the −32 is one `madd` of
    /// the scales against the activation's 16-code sums.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_q6_k<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m4 = _mm256_set1_epi8(0x0F);
            let m30 = _mm256_set1_epi8(0x30);
            // per 128-bit lane: low lane all i16 0 of the dword (sc_2j), high lane i16 1 (sc_2j+1)
            let pick = _mm256_setr_epi8(
                0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
                2, 3, 2, 3,
            );
            let mut acc = [_mm256_setzero_ps(); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 210);
                let d = f16_bits(rd16(blk.add(208)));
                let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(blk.add(192) as *const __m128i));
                let mut ai = [_mm256_setzero_si256(); NT];
                for t in 0..NT {
                    // lane j: sc_2j·Σ(codes 32j..32j+15) + sc_2j+1·Σ(32j+16..32j+31), times −32
                    let bs = _mm256_loadu_si256(
                        a.s16.as_ptr().add((t0 + t) * (k / 16) + sb * 16) as *const __m256i
                    );
                    ai[t] = _mm256_sub_epi32(
                        _mm256_setzero_si256(),
                        _mm256_slli_epi32::<5>(_mm256_madd_epi16(sc16, bs)),
                    );
                }
                for n in 0..2 {
                    let ql0 = _mm256_loadu_si256(blk.add(64 * n) as *const __m256i);
                    let ql1 = _mm256_loadu_si256(blk.add(64 * n + 32) as *const __m256i);
                    let qh = _mm256_loadu_si256(blk.add(128 + 32 * n) as *const __m256i);
                    for p in 0..4 {
                        let low = match p {
                            0 => _mm256_and_si256(ql0, m4),
                            1 => _mm256_and_si256(ql1, m4),
                            2 => _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), m4),
                            _ => _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), m4),
                        };
                        let high = match p {
                            0 => _mm256_and_si256(_mm256_slli_epi16::<4>(qh), m30),
                            1 => _mm256_and_si256(_mm256_slli_epi16::<2>(qh), m30),
                            2 => _mm256_and_si256(qh, m30),
                            _ => _mm256_and_si256(_mm256_srli_epi16::<2>(qh), m30),
                        };
                        let q6 = _mm256_or_si256(low, high);
                        let j = 4 * n + p;
                        let scv = _mm256_shuffle_epi8(
                            _mm256_permutevar8x32_epi32(sc16, _mm256_set1_epi32(j as i32)),
                            pick,
                        );
                        for t in 0..NT {
                            let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * j);
                            let x = _mm256_loadu_si256(ap as *const __m256i);
                            ai[t] = _mm256_add_epi32(
                                ai[t],
                                _mm256_madd_epi16(_mm256_maddubs_epi16(q6, x), scv),
                            );
                        }
                    }
                }
                for t in 0..NT {
                    let da = *a.d.get_unchecked((t0 + t) * nsb + sb);
                    acc[t] =
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(ai[t]), _mm256_set1_ps(d * da), acc[t]);
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = hsum_ps(acc[t]);
            }
            r
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn row_tile<const NT: usize>(
        fmt: Fmt,
        row: *const u8,
        a: &Q8Act,
        t0: usize,
    ) -> [f32; NT] {
        unsafe {
            match fmt {
                Fmt::Q8_0 => row_q8_0::<NT>(row, a, t0),
                Fmt::Q4_0 => row_q4_0::<NT>(row, a, t0),
                Fmt::Q4K => row_q4_k::<NT>(row, a, t0),
                Fmt::Q6K => row_q6_k::<NT>(row, a, t0),
            }
        }
    }
}

/// The aarch64 kernels: `sdot` (signed int8 × int8, four products into each int32 lane) on
/// the dot-product extension, which every Armv8.2+ server / client core has (DGX Spark's
/// Cortex-X925 / A725, Grace's Neoverse V2, Apple M). `sdot` and the f16 conversion are
/// inline asm: the `vdotq_s32` intrinsic is newer than the crate's MSRV.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{q4k_scales, rd16, Fmt, Q8Act, QK};
    use std::arch::aarch64::*;
    use std::arch::asm;

    pub(super) fn simd_ok() -> bool {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }

    /// `acc[i] += Σ_j a[4i + j] · b[4i + j]` over the 16 signed bytes.
    macro_rules! sdot {
        ($acc:expr, $a:expr, $b:expr) => {{
            let mut acc: int32x4_t = $acc;
            let (a, b): (int8x16_t, int8x16_t) = ($a, $b);
            asm!(
                ".arch_extension dotprod",
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) acc,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
            acc
        }};
    }

    /// f16 bits -> f32 (`fcvt` from a half register — base Armv8 FP, no FP16 extension).
    #[inline(always)]
    unsafe fn f16_bits(h: u16) -> f32 {
        let r: f32;
        unsafe {
            asm!(
                "ins {t:v}.h[0], {i:w}",
                "fcvt {o:s}, {t:h}",
                i = in(reg) h as u32,
                t = out(vreg) _,
                o = lateout(vreg) r,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        r
    }

    /// Quantize `len` (a multiple of 32) values with one scale (the same bits as
    /// `quantize_block_scalar`).
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn quantize_span_simd(x: *const f32, q: *mut i8, len: usize) -> f32 {
        unsafe {
            let mut m = vdupq_n_f32(0.0);
            let mut i = 0;
            while i < len {
                m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x.add(i))));
                m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x.add(i + 4))));
                i += 8;
            }
            let amax = vmaxvq_f32(m);
            let (d, inv) = if amax > 0.0 {
                (amax / 127.0, 127.0 / amax)
            } else {
                (0.0, 0.0)
            };
            let mut i = 0;
            while i < len {
                // vcvtn rounds to nearest, ties to even = round_ties_even; |x·inv| <= 127
                let mut h = [vdup_n_s16(0); 8];
                for (c, hc) in h.iter_mut().enumerate() {
                    let v = vld1q_f32(x.add(i + 4 * c));
                    *hc = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v, inv)));
                }
                let b0 = vqmovn_s16(vcombine_s16(h[0], h[1]));
                let b1 = vqmovn_s16(vcombine_s16(h[2], h[3]));
                let b2 = vqmovn_s16(vcombine_s16(h[4], h[5]));
                let b3 = vqmovn_s16(vcombine_s16(h[6], h[7]));
                vst1q_s8(q.add(i), vcombine_s8(b0, b1));
                vst1q_s8(q.add(i + 16), vcombine_s8(b2, b3));
                i += 32;
            }
            d
        }
    }

    /// One row × NT tokens of Q8_0 (34-byte blocks: f16 d, 32 × i8).
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_q8_0<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let mut acc = [vdupq_n_f32(0.0); NT];
            for b in 0..nb {
                let blk = row.add(b * 34);
                let dw = f16_bits(rd16(blk));
                let w0 = vld1q_s8(blk.add(2) as *const i8);
                let w1 = vld1q_s8(blk.add(18) as *const i8);
                for t in 0..NT {
                    let tt = t0 + t;
                    let ap = a.qs.as_ptr().add(tt * k + b * QK);
                    let p = sdot!(vdupq_n_s32(0), w0, vld1q_s8(ap));
                    let p = sdot!(p, w1, vld1q_s8(ap.add(16)));
                    let s = dw * *a.d.get_unchecked(tt * nb + b);
                    acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(p), s);
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = vaddvq_f32(acc[t]);
            }
            r
        }
    }

    /// One row × NT tokens of Q4_0 (18-byte blocks: f16 d, 16 bytes of nibbles — low nibbles
    /// elements 0..15, high 16..31; value = d·(q − 8)): the −8 goes into the signed codes.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_q4_0<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let m4 = vdupq_n_u8(0x0F);
            let v8 = vdupq_n_s8(8);
            let mut acc = [vdupq_n_f32(0.0); NT];
            for b in 0..nb {
                let blk = row.add(b * 18);
                let dw = f16_bits(rd16(blk));
                let q = vld1q_u8(blk.add(2));
                let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4)), v8);
                let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)), v8);
                for t in 0..NT {
                    let tt = t0 + t;
                    let ap = a.qs.as_ptr().add(tt * k + b * QK);
                    let p = sdot!(vdupq_n_s32(0), lo, vld1q_s8(ap));
                    let p = sdot!(p, hi, vld1q_s8(ap.add(16)));
                    let s = dw * *a.d.get_unchecked(tt * nb + b);
                    acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(p), s);
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = vaddvq_f32(acc[t]);
            }
            r
        }
    }

    /// One row × NT tokens of Q4_K (the x86 kernel's layout notes apply) against 256-code
    /// activation blocks: each sub-block's two `sdot` sums are multiplied by its scale in
    /// integer (`mla`) and the super-block sums in int32; the minimums are one widening
    /// multiply of the activation's per-sub-block code sums against the mins.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_q4_k<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m4 = vdupq_n_u8(0x0F);
            let mut acc = [vdupq_n_f32(0.0); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 144);
                let d = f16_bits(rd16(blk));
                let dmin = f16_bits(rd16(blk.add(2)));
                let (scb, mnb) = q4k_scales(blk.add(4));
                let mn = vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(mnb)));
                let mut ai = [vdupq_n_s32(0); NT];
                let qb = blk.add(16);
                for c in 0..4 {
                    let q0 = vld1q_u8(qb.add(32 * c));
                    let q1 = vld1q_u8(qb.add(32 * c + 16));
                    let lo0 = vreinterpretq_s8_u8(vandq_u8(q0, m4));
                    let lo1 = vreinterpretq_s8_u8(vandq_u8(q1, m4));
                    let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0));
                    let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1));
                    let sl = ((scb >> (16 * c)) & 0xff) as i32;
                    let sh = ((scb >> (16 * c + 8)) & 0xff) as i32;
                    for t in 0..NT {
                        let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 64 * c);
                        let pl = sdot!(vdupq_n_s32(0), lo0, vld1q_s8(ap));
                        let pl = sdot!(pl, lo1, vld1q_s8(ap.add(16)));
                        let ph = sdot!(vdupq_n_s32(0), hi0, vld1q_s8(ap.add(32)));
                        let ph = sdot!(ph, hi1, vld1q_s8(ap.add(48)));
                        ai[t] = vmlaq_n_s32(vmlaq_n_s32(ai[t], pl, sl), ph, sh);
                    }
                }
                for t in 0..NT {
                    let tt = t0 + t;
                    let bs = a.s16.as_ptr().add(tt * (k / 16) + sb * 16);
                    // sub-block j's code sum = its two 16-code sums (|sum| <= 4064: fits i16)
                    let sj = vpaddq_s16(vld1q_s16(bs), vld1q_s16(bs.add(8)));
                    let mi = vmlal_high_s16(vmull_s16(vget_low_s16(sj), vget_low_s16(mn)), sj, mn);
                    let da = *a.d.get_unchecked(tt * nsb + sb);
                    acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(ai[t]), d * da);
                    acc[t] = vfmsq_n_f32(acc[t], vcvtq_f32_s32(mi), dmin * da);
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = vaddvq_f32(acc[t]);
            }
            r
        }
    }

    /// One row × NT tokens of Q6_K (the x86 kernel's layout notes apply) against 256-code
    /// activation blocks. The −32 goes into the signed codes; each 16 elements' `sdot` sum is
    /// multiplied by its scale in integer and the super-block sums in int32.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_q6_k<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m4 = vdupq_n_u8(0x0F);
            let m30 = vdupq_n_u8(0x30);
            let v32 = vdupq_n_s8(32);
            let mut acc = [vdupq_n_f32(0.0); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 210);
                let d = f16_bits(rd16(blk.add(208)));
                let sc = blk.add(192) as *const i8;
                let mut ai = [vdupq_n_s32(0); NT];
                for n in 0..2 {
                    let ql0 = [vld1q_u8(blk.add(64 * n)), vld1q_u8(blk.add(64 * n + 16))];
                    let ql1 = [
                        vld1q_u8(blk.add(64 * n + 32)),
                        vld1q_u8(blk.add(64 * n + 48)),
                    ];
                    let qh = [
                        vld1q_u8(blk.add(128 + 32 * n)),
                        vld1q_u8(blk.add(128 + 32 * n + 16)),
                    ];
                    for p in 0..4 {
                        let mut q6 = [vdupq_n_s8(0); 2];
                        for h in 0..2 {
                            let low = match p {
                                0 => vandq_u8(ql0[h], m4),
                                1 => vandq_u8(ql1[h], m4),
                                2 => vshrq_n_u8::<4>(ql0[h]),
                                _ => vshrq_n_u8::<4>(ql1[h]),
                            };
                            let high = match p {
                                0 => vandq_u8(vshlq_n_u8::<4>(qh[h]), m30),
                                1 => vandq_u8(vshlq_n_u8::<2>(qh[h]), m30),
                                2 => vandq_u8(qh[h], m30),
                                _ => vandq_u8(vshrq_n_u8::<2>(qh[h]), m30),
                            };
                            q6[h] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(low, high)), v32);
                        }
                        let j = 4 * n + p;
                        let s0 = *sc.add(2 * j) as i32;
                        let s1 = *sc.add(2 * j + 1) as i32;
                        for t in 0..NT {
                            let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * j);
                            let p0 = sdot!(vdupq_n_s32(0), q6[0], vld1q_s8(ap));
                            let p1 = sdot!(vdupq_n_s32(0), q6[1], vld1q_s8(ap.add(16)));
                            ai[t] = vmlaq_n_s32(vmlaq_n_s32(ai[t], p0, s0), p1, s1);
                        }
                    }
                }
                for t in 0..NT {
                    let da = *a.d.get_unchecked((t0 + t) * nsb + sb);
                    acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(ai[t]), d * da);
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = vaddvq_f32(acc[t]);
            }
            r
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn row_tile<const NT: usize>(
        fmt: Fmt,
        row: *const u8,
        a: &Q8Act,
        t0: usize,
    ) -> [f32; NT] {
        unsafe {
            match fmt {
                Fmt::Q8_0 => row_q8_0::<NT>(row, a, t0),
                Fmt::Q4_0 => row_q4_0::<NT>(row, a, t0),
                Fmt::Q4K => row_q4_k::<NT>(row, a, t0),
                Fmt::Q6K => row_q6_k::<NT>(row, a, t0),
            }
        }
    }
}

/// Rows `r0 .. r0 + nr` of `w` against tokens `t_begin .. t_end` of `a`: `out[t·ldo + r]`
/// (relative to `out`, so a row chunk passes its own slice base and `r` from 0). Token tiles
/// of [`NT_MAX`], the remainder one token at a time; the row block is walked once per tile,
/// so its weights come from L1/L2 after the first.
///
/// # Safety
/// [`cpu_ok`]; `w` holds `r0 + nr` rows of `fmt.row_bytes(a.k)` bytes; `out` is valid for
/// writes at every `(t - t_begin) · ldo + (r - r0)` written.
unsafe fn rows_tokens(
    fmt: Fmt,
    w: &[u8],
    r0: usize,
    nr: usize,
    a: &Q8Act,
    t_begin: usize,
    t_end: usize,
    out: *mut f32,
    ldo: usize,
) {
    let rb = fmt.row_bytes(a.k);
    debug_assert!(w.len() >= (r0 + nr) * rb);
    let mut t = t_begin;
    unsafe {
        while t + NT_MAX <= t_end {
            for r in 0..nr {
                let v = row_tile::<NT_MAX>(fmt, w.as_ptr().add((r0 + r) * rb), a, t);
                for i in 0..NT_MAX {
                    *out.add((t + i - t_begin) * ldo + r) = v[i];
                }
            }
            t += NT_MAX;
        }
        while t < t_end {
            for r in 0..nr {
                let v = row_tile::<1>(fmt, w.as_ptr().add((r0 + r) * rb), a, t);
                *out.add((t - t_begin) * ldo + r) = v[0];
            }
            t += 1;
        }
    }
}

/// Serial W·A8 matvec of one token: `out[r] = W[r] · x̂` for the `m` rows in `w`.
///
/// # Panics
/// If [`cpu_ok`] is false or the shapes do not match.
pub fn matvec_rows(fmt: Fmt, w: &[u8], a: &Q8Act, token: usize, out: &mut [f32], m: usize) {
    assert!(cpu_ok() && token < a.n && out.len() >= m && a.blk == fmt.act_block());
    assert!(w.len() >= m * fmt.row_bytes(a.k));
    // SAFETY: the SIMD ISA checked; w holds m rows; out holds m (ldo = m, one token).
    unsafe { rows_tokens(fmt, w, 0, m, a, token, token + 1, out.as_mut_ptr(), m) };
}

/// Weight bytes a prefill work unit covers (its rows stay in L2 across the token tiles).
const ROW_BLOCK_BYTES: usize = 96 * 1024;

/// W·A8 GEMM over all `a.n()` tokens: `out[t·m + r] = W[r] · x̂_t`, row blocks across the
/// rayon pool (each block's weights read from DRAM once, then from cache per token tile).
///
/// # Panics
/// If [`cpu_ok`] is false or the shapes do not match.
pub fn gemm(fmt: Fmt, w: &[u8], a: &Q8Act, out: &mut [f32], m: usize) {
    use rayon::prelude::*;
    let n = a.n;
    assert!(cpu_ok() && out.len() >= n * m && a.blk == fmt.act_block());
    let rb = fmt.row_bytes(a.k);
    assert!(w.len() >= m * rb);
    let threads = rayon::current_num_threads().max(1);
    // rows a block: what fits the cache budget, but at least 4 blocks a thread to balance
    let by_cache = (ROW_BLOCK_BYTES / rb.max(1)).max(1);
    let by_balance = m.div_ceil(4 * threads).max(1);
    let rows = by_cache.min(by_balance).max(1);
    let nblocks = m.div_ceil(rows);
    let outp = SendPtr(out.as_mut_ptr());
    (0..nblocks).into_par_iter().for_each(|bi| {
        let r0 = bi * rows;
        let nr = rows.min(m - r0);
        let o = outp;
        // SAFETY: cpu_ok; rows r0..r0+nr exist; each block writes only its own columns
        // r0..r0+nr of every token row (disjoint across blocks).
        unsafe { rows_tokens(fmt, w, r0, nr, a, 0, n, o.0.add(r0), m) };
    });
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: the blocks of `gemm` write disjoint elements through it.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// Deterministic generator of the probe's / tests' synthetic data.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 31) as f32 - 0.5
    }
}

/// `m` rows of `k` synthetic `fmt` weights: random codes / packed scales, small positive
/// f16 block scales (no inf / NaN) — the self-check's and the tests' input.
pub fn synth_weights(fmt: Fmt, m: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng(seed);
    let rb = fmt.row_bytes(k);
    let mut w: Vec<u8> = (0..m * rb).map(|_| r.next() as u8).collect();
    let bb = fmt.block_bytes();
    for blk in w.chunks_mut(bb) {
        let mut put = |o: usize, v: f32| {
            blk[o..o + 2].copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
        };
        match fmt {
            Fmt::Q8_0 | Fmt::Q4_0 => put(0, 0.01 + 0.02 * r.f().abs()),
            Fmt::Q4K => {
                put(0, 0.01 + 0.02 * r.f().abs());
                put(2, 0.005 + 0.01 * r.f().abs());
            }
            Fmt::Q6K => put(208, 0.01 + 0.02 * r.f().abs()),
        }
    }
    w
}

/// The f32-activation kernel of `fmt` (serial) — the path this one replaces, and over
/// [`Q8Act::dequantize`]d activations the fair reference.
fn f32_kernel(fmt: Fmt, w: &[u8], x: &[f32], out: &mut [f32], m: usize, k: usize) {
    match fmt {
        Fmt::Q8_0 => crate::matvec_q8_0_w_f32_a(w, x, out, m, k),
        Fmt::Q4_0 => crate::matvec_q4_0_w_f32_a(w, x, out, m, k),
        Fmt::Q4K => crate::matvec_q4_k_w_f32_a(w, x, out, m, k),
        Fmt::Q6K => crate::matvec_q6_k_w_f32_a(w, x, out, m, k),
    }
}

/// Max relative error (vs the largest reference output) of the GEMM over `n` tokens and
/// the one-token matvec against the fair reference; `None` if the matvec and the GEMM's
/// last token differ in any bit.
fn fair_error(fmt: Fmt, m: usize, k: usize, n: usize, seed: u64) -> Option<f32> {
    let w = synth_weights(fmt, m, k, seed);
    let mut r = Rng(seed ^ 0x9e37_79b9);
    let xs: Vec<f32> = (0..k * n).map(|_| r.f() * 4.0).collect();
    let a = Q8Act::quantize(fmt, &xs, k, n);
    let xh = a.dequantize();
    let mut want = vec![0f32; n * m];
    for t in 0..n {
        f32_kernel(
            fmt,
            &w,
            &xh[t * k..(t + 1) * k],
            &mut want[t * m..(t + 1) * m],
            m,
            k,
        );
    }
    let mut got = vec![0f32; n * m];
    gemm(fmt, &w, &a, &mut got, m);
    let mut one = vec![0f32; m];
    matvec_rows(fmt, &w, &a, n - 1, &mut one, m);
    if (0..m).any(|i| one[i].to_bits() != got[(n - 1) * m + i].to_bits()) {
        return None;
    }
    let scale = want.iter().fold(0f32, |s, v| s.max(v.abs())).max(1e-6);
    Some(
        got.iter()
            .zip(&want)
            .fold(0f32, |e, (g, w)| e.max((g - w).abs() / scale)),
    )
}

/// Outcome of [`validate`] for one format.
#[derive(Clone, Copy, Debug)]
pub struct Verdict {
    /// Matches the fair W8A8 reference (f32 kernel over the dequantized int8 activations)
    /// within 2e-5 of the largest output, the matvec bit-identical to the GEMM.
    pub correct: bool,
    /// One decode-shaped matvec (quantization included), best of several, µs.
    pub w8a8_us: f64,
    /// The f32-activation kernel on the same matvec, µs.
    pub f32_us: f64,
}

impl Verdict {
    /// Correct AND at least 3% faster than the f32 kernel: what `cpu:w8a8:<fmt>` records.
    pub fn pass(&self) -> bool {
        self.correct && self.w8a8_us < 0.97 * self.f32_us
    }
}

/// The `cpu:w8a8:<fmt>` probe (`tune --validate-kernels`, `doctor --cpu-parity`):
/// correctness against the fair reference over GEMM + matvec shapes, then a serial
/// 2560 × 2560 matvec timed both ways (the int8 side pays its activation quantization).
/// `None` where the kernels cannot run on this CPU.
pub fn validate(fmt: Fmt) -> Option<Verdict> {
    if !cpu_ok() {
        return None;
    }
    let mut correct = true;
    for (i, &(m, k, n)) in [(7usize, 512usize, 6usize), (33, 1024, 9), (5, 2560, 1)]
        .iter()
        .enumerate()
    {
        match fair_error(fmt, m, k, n, 0x5eed + i as u64) {
            Some(e) if e < 2e-5 => {}
            _ => correct = false,
        }
    }
    let (m, k) = (2560usize, 2560usize);
    let w = synth_weights(fmt, m, k, 0xbe7c);
    let mut r = Rng(17);
    let x: Vec<f32> = (0..k).map(|_| r.f() * 4.0).collect();
    let mut out = vec![0f32; m];
    let mut act = Q8Act::default();
    let time = |f: &mut dyn FnMut()| {
        f();
        (0..7)
            .map(|_| {
                let t = std::time::Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e6
            })
            .fold(f64::INFINITY, f64::min)
    };
    let w8a8_us = time(&mut || {
        act.quantize_into(fmt, &x, k, 1);
        matvec_rows(fmt, &w, &act, 0, &mut out, m);
    });
    let f32_us = time(&mut || f32_kernel(fmt, &w, &x, &mut out, m, k));
    Some(Verdict {
        correct,
        w8a8_us,
        f32_us,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_simd_matches_scalar() {
        if !cpu_ok() {
            return;
        }
        let mut r = Rng(7);
        for len in [32usize, 256] {
            for _ in 0..200 {
                let x: Vec<f32> = (0..len).map(|_| r.f() * 10.0).collect();
                let mut a = vec![0i8; len];
                let mut b = vec![0i8; len];
                let da = quantize_block_scalar(&x, &mut a);
                let db = unsafe { quantize_span_simd(x.as_ptr(), b.as_mut_ptr(), len) };
                assert_eq!(a, b);
                assert_eq!(da.to_bits(), db.to_bits());
            }
            let z = vec![0f32; len];
            let mut q = vec![1i8; len];
            assert_eq!(
                unsafe { quantize_span_simd(z.as_ptr(), q.as_mut_ptr(), len) },
                0.0
            );
            assert!(q.iter().all(|&v| v == 0));
        }
    }

    /// The probe grades every format correct here (speed is the host's business).
    #[test]
    fn validate_grades_correct() {
        for fmt in Fmt::ALL {
            if let Some(v) = validate(fmt) {
                eprintln!("{}: {v:?} pass={}", fmt.name(), v.pass());
                assert!(v.correct, "{fmt:?}");
            }
        }
    }

    /// Every format, matvec and GEMM (with a token-tile remainder), against the f32 kernel
    /// over the dequantized int8 activations: equal up to f32 summation order.
    #[test]
    fn w8a8_matches_fair_reference() {
        if !cpu_ok() {
            return;
        }
        for fmt in Fmt::ALL {
            for &(m, k, n) in &[(7usize, 512usize, 6usize), (33, 1024, 9), (5, 2560, 1)] {
                let e = fair_error(fmt, m, k, n, 0x5eed ^ (m * k) as u64);
                assert!(
                    matches!(e, Some(e) if e < 2e-5),
                    "{fmt:?} m{m} k{k} n{n}: {e:?}"
                );
            }
        }
    }
}
