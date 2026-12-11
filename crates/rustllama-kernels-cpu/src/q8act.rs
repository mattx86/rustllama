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
//! formats (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL: the weight scale changes every 32 anyway),
//! 256 for the K-quants and IQ4_XS
//! (Q4_K, Q5_K, Q6_K, as llama.cpp's CPU backend quantizes them) so a super-block's sub-block
//! scales go INTO the integer dot (`madd` / `mla` by the 6- or 8-bit scale) and the whole
//! super-block accumulates in int32 — one convert and one FMA a super-block and token, not
//! one a 32-weight sub-block. Each 16 codes' integer sum rides along (the offset / minimum
//! terms — Q4_0's −8, Q6_K's −32, Q4_K's / Q5_K's mins — become one integer correction per block,
//! never a per-weight op). On Broadwell the multiplies (`maddubs`, `madd`) and the nibble
//! shifts all issue on port 0; with the K-quants' per-sub-block float work gone, that port
//! is what bounds them (2 µops a 32-weight sub-block and token). On ARM (`sdot`, signed ×
//! signed) Q4_0's −8 and Q6_K's −32 go into the codes instead (one subtract a weight vector,
//! shared by the token tile).

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

// The packed prefill GEMM (each row block decoded once per GEMM): x86 AVX2 and its aarch64
// `sdot` twin, one module name.
#[cfg(target_arch = "x86_64")]
mod pack;
#[cfg(target_arch = "aarch64")]
#[path = "q8act/pack_neon.rs"]
mod pack;

#[cfg(target_arch = "aarch64")]
use neon::{quantize_span_simd, row_tile, rows4_ok, rows4_tile, simd_ok, sums16_simd};
#[cfg(target_arch = "x86_64")]
use x86::{quantize_span_simd, row_tile, rows4_ok, rows4_tile, simd_ok, sums16_simd};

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
    Q5K,
    Q6K,
    Q4_1,
    Q5_0,
    Q5_1,
    IQ4NL,
    IQ4XS,
    Q3K,
    Q2K,
    IQ3S,
    IQ3XXS,
    IQ2XXS,
    IQ2XS,
    IQ2S,
    IQ1S,
    IQ1M,
    /// NVFP4 as `Dtype::Nvfp4Raw` stores it: 9-byte blocks of 16 (8 code bytes, element 2j
    /// in byte j's low nibble, 2j + 1 in its high; an E4M3 scale) — taken two at a time.
    Nvfp4,
    /// GGUF type 40 (`Dtype::Nvfp4GgmlRaw`): 36-byte super-blocks of 64.
    Nvfp4G,
    Mxfp4,
    /// GGUF type 39 (`Dtype::Mxfp4GgmlRaw`, gpt-oss): 17 bytes a 32 — the E8M0 scale, then
    /// IQ4_NL's nibble order (element j in byte j's low nibble, j + 16 in its high).
    Mxfp4G,
    /// GGUF type 42 (`Dtype::Q2_0Raw`): `{f16 d, 16 bytes}` a 64, weight `d (code - 1)`.
    Q2_0,
    /// MLX affine, b bits (`Dtype::Ma<b>Raw`): `{f16 s, f16 b, code planes}` a 64, weight
    /// `s · q + b` (the planes: `rustllama_gguf` `dequant_ma*`). MA2 (20 bytes) a 2-bit plane
    /// at 4, q(j + 16t) = (P[j] >> 2t) & 3; MA3 (28) that plus a bit-2 plane at 20, bit i of
    /// a LE u64; MA4 (36) two 32-halves of nibbles at 4 in Q4_1's order; MA5 (44) that plus a
    /// bit-4 plane at 36; MA6 (52) that plus bits 4..5 at 36 laid out as MA2's plane; MA8
    /// (68) the code bytes. Each 32-weight half runs as a 32-weight block with a minimum —
    /// Q4_1's arithmetic, `s` and `b` shared.
    Ma2,
    Ma3,
    Ma4,
    Ma5,
    Ma6,
    Ma8,
}

impl Fmt {
    /// Bit of this format in the [`set_formats`] mask.
    pub const fn bit(self) -> u32 {
        match self {
            Fmt::Q8_0 => 1,
            Fmt::Q4_0 => 2,
            Fmt::Q4K => 4,
            Fmt::Q6K => 8,
            Fmt::Q5K => 16,
            Fmt::Q4_1 => 32,
            Fmt::Q5_0 => 64,
            Fmt::Q5_1 => 128,
            Fmt::IQ4NL => 256,
            Fmt::IQ4XS => 512,
            Fmt::Q3K => 1024,
            Fmt::Q2K => 2048,
            Fmt::IQ3S => 4096,
            Fmt::IQ3XXS => 1 << 13,
            Fmt::IQ2XXS => 1 << 14,
            Fmt::IQ2XS => 1 << 15,
            Fmt::IQ2S => 1 << 16,
            Fmt::IQ1S => 1 << 17,
            Fmt::Nvfp4 => 1 << 18,
            Fmt::Nvfp4G => 1 << 19,
            Fmt::Mxfp4 => 1 << 20,
            Fmt::Q2_0 => 1 << 21,
            Fmt::IQ1M => 1 << 22,
            Fmt::Mxfp4G => 1 << 23,
            Fmt::Ma2 => 1 << 24,
            Fmt::Ma3 => 1 << 25,
            Fmt::Ma4 => 1 << 26,
            Fmt::Ma5 => 1 << 27,
            Fmt::Ma6 => 1 << 28,
            Fmt::Ma8 => 1 << 29,
        }
    }
    /// All formats.
    pub const ALL: [Fmt; 30] = [
        Fmt::Q8_0,
        Fmt::Q4_0,
        Fmt::Q4_1,
        Fmt::Q5_0,
        Fmt::Q5_1,
        Fmt::IQ4NL,
        Fmt::IQ4XS,
        Fmt::Q2K,
        Fmt::Q3K,
        Fmt::IQ3S,
        Fmt::Q4K,
        Fmt::Q5K,
        Fmt::Q6K,
        Fmt::IQ3XXS,
        Fmt::IQ2XXS,
        Fmt::IQ2XS,
        Fmt::IQ2S,
        Fmt::IQ1S,
        Fmt::IQ1M,
        Fmt::Nvfp4,
        Fmt::Nvfp4G,
        Fmt::Mxfp4,
        Fmt::Mxfp4G,
        Fmt::Q2_0,
        Fmt::Ma2,
        Fmt::Ma3,
        Fmt::Ma4,
        Fmt::Ma5,
        Fmt::Ma6,
        Fmt::Ma8,
    ];
    /// The verdict / log name.
    pub const fn name(self) -> &'static str {
        match self {
            Fmt::Q8_0 => "q8_0",
            Fmt::Q4_0 => "q4_0",
            Fmt::Q4K => "q4_k",
            Fmt::Q5K => "q5_k",
            Fmt::Q6K => "q6_k",
            Fmt::Q4_1 => "q4_1",
            Fmt::Q5_0 => "q5_0",
            Fmt::Q5_1 => "q5_1",
            Fmt::IQ4NL => "iq4_nl",
            Fmt::IQ4XS => "iq4_xs",
            Fmt::Q3K => "q3_k",
            Fmt::Q2K => "q2_k",
            Fmt::IQ3S => "iq3_s",
            Fmt::IQ3XXS => "iq3_xxs",
            Fmt::IQ2XXS => "iq2_xxs",
            Fmt::IQ2XS => "iq2_xs",
            Fmt::IQ2S => "iq2_s",
            Fmt::IQ1S => "iq1_s",
            Fmt::IQ1M => "iq1_m",
            Fmt::Nvfp4 => "nvfp4",
            Fmt::Nvfp4G => "nvfp4_ggml",
            Fmt::Mxfp4 => "mxfp4",
            Fmt::Mxfp4G => "mxfp4_ggml",
            Fmt::Q2_0 => "q2_0",
            Fmt::Ma2 => "ma2",
            Fmt::Ma3 => "ma3",
            Fmt::Ma4 => "ma4",
            Fmt::Ma5 => "ma5",
            Fmt::Ma6 => "ma6",
            Fmt::Ma8 => "ma8",
        }
    }
    /// Weights a block (the K granularity).
    pub const fn qk(self) -> usize {
        match self {
            Fmt::Q8_0
            | Fmt::Q4_0
            | Fmt::Q4_1
            | Fmt::Q5_0
            | Fmt::Q5_1
            | Fmt::IQ4NL
            | Fmt::Nvfp4
            | Fmt::Mxfp4
            | Fmt::Mxfp4G => 32,
            Fmt::Nvfp4G
            | Fmt::Q2_0
            | Fmt::Ma2
            | Fmt::Ma3
            | Fmt::Ma4
            | Fmt::Ma5
            | Fmt::Ma6
            | Fmt::Ma8 => 64,
            Fmt::Q4K
            | Fmt::Q5K
            | Fmt::Q6K
            | Fmt::IQ4XS
            | Fmt::Q3K
            | Fmt::Q2K
            | Fmt::IQ3S
            | Fmt::IQ3XXS
            | Fmt::IQ2XXS
            | Fmt::IQ2XS
            | Fmt::IQ2S
            | Fmt::IQ1S
            | Fmt::IQ1M => 256,
        }
    }
    const fn block_bytes(self) -> usize {
        match self {
            Fmt::Q8_0 => 34,
            Fmt::Q4_0 => 18,
            Fmt::Q4K => 144,
            Fmt::Q5K => 176,
            Fmt::Q6K => 210,
            Fmt::Q4_1 => 20,
            Fmt::Q5_0 => 22,
            Fmt::Q5_1 => 24,
            Fmt::IQ4NL => 18,
            Fmt::IQ4XS => 136,
            Fmt::Q3K | Fmt::IQ3S => 110,
            Fmt::Q2K => 84,
            Fmt::IQ3XXS => 98,
            Fmt::IQ2XXS => 66,
            Fmt::IQ2XS => 74,
            Fmt::IQ2S => 82,
            Fmt::IQ1S => 50,
            Fmt::IQ1M => 56,
            Fmt::Nvfp4 | Fmt::Q2_0 => 18,
            Fmt::Mxfp4 | Fmt::Mxfp4G => 17,
            Fmt::Nvfp4G => 36,
            Fmt::Ma2 => 20,
            Fmt::Ma3 => 28,
            Fmt::Ma4 => 36,
            Fmt::Ma5 => 44,
            Fmt::Ma6 => 52,
            Fmt::Ma8 => 68,
        }
    }
    /// Bytes of one row of `k` weights.
    pub const fn row_bytes(self, k: usize) -> usize {
        k / self.qk() * self.block_bytes()
    }
    /// Codes per activation scale this format's kernel takes: its weight block, but 32 for
    /// the 64-weight formats (type 40's four scales are per 16; Q2_0's one per 64 would
    /// leave its activation one scale for 64 codes, coarser than any other here; an MA
    /// block runs as two 32-weight halves).
    pub const fn act_block(self) -> usize {
        match self.qk() {
            64 => 32,
            qk => qk,
        }
    }

    /// The MLX affine formats' [`l32_layout`] kind (else `None`).
    const fn ma_kind(self) -> Option<u8> {
        match self {
            Fmt::Ma2 => Some(L_MA2),
            Fmt::Ma3 => Some(L_MA3),
            Fmt::Ma4 => Some(L_MA4),
            Fmt::Ma5 => Some(L_MA5),
            Fmt::Ma6 => Some(L_MA6),
            Fmt::Ma8 => Some(L_MA8),
            _ => None,
        }
    }
    /// Whether this format's kernel takes its activations in the pair-16 order: each 64
    /// codes' middle two 16-code groups swapped (x86 IQ4_XS — a 32-byte load of its nibbles
    /// holds two sub-blocks, whose low nibbles are then the chunk's first 32 stored codes and
    /// whose high nibbles the last 32, with no lane permute).
    pub const fn act_pair16(self) -> bool {
        cfg!(target_arch = "x86_64") && matches!(self, Fmt::IQ4XS)
    }
    /// Which activation layout this format's kernel takes: 0 = 32-code blocks, 1 = 256-code
    /// blocks, 2 = 256-code blocks in the pair-16 order — formats with the same slot can
    /// share one [`Q8Act`].
    pub const fn act_slot(self) -> usize {
        if self.act_block() == 32 {
            0
        } else if self.act_pair16() {
            2
        } else {
            1
        }
    }
}

static FORMATS: AtomicU32 = AtomicU32::new(0);
static GEMM_FORMATS: AtomicU32 = AtomicU32::new(0);

/// Enable the W·A8 decode matvec for the formats in `mask` ([`Fmt::bit`]s; 0 = off, the
/// default).
pub fn set_formats(mask: u32) {
    FORMATS.store(mask, Ordering::Relaxed);
}

/// Enable the W·A8 prefill GEMM for the formats in `mask`. Its own switch: the GEMM decodes
/// each weight block once per tile of tokens, so it can win big where the matvec only ties
/// (Q8_0 on a Broadwell Xeon: matvec 0.99x, GEMM ~4.6x).
pub fn set_gemm_formats(mask: u32) {
    GEMM_FORMATS.store(mask, Ordering::Relaxed);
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

fn on_in(mask: &AtomicU32, fmt: Fmt, k: usize) -> bool {
    if !cpu_ok() || k == 0 || k % fmt.qk() != 0 {
        return false;
    }
    match env_override() {
        Some(on) => on,
        None => mask.load(Ordering::Relaxed) & fmt.bit() != 0,
    }
}

/// Whether `fmt`'s single-token matvecs take this path (`k` must be a multiple of its
/// block).
pub fn enabled(fmt: Fmt, k: usize) -> bool {
    on_in(&FORMATS, fmt, k)
}

/// Whether `fmt`'s multi-token (prefill) matvecs run as the W·A8 [`gemm`].
pub fn gemm_enabled(fmt: Fmt, k: usize) -> bool {
    on_in(&GEMM_FORMATS, fmt, k)
}

/// Activations (`n` tokens of `k`) quantized to int8 per block of `blk` (32 or 256, from
/// [`Fmt::act_block`]): codes, the block's f32 scale (`amax / 127`, codes
/// `round_ties_even(x · 127 / amax)`), each 16 codes' sum, and per block Σcodes and
/// `d · Σcodes`. Codes are stored in the order [`Fmt::act_pair16`] asks for (the sums are
/// of the stored 16-code groups).
#[derive(Default, Clone)]
pub struct Q8Act {
    k: usize,
    n: usize,
    blk: usize,
    pair16: bool,
    qs: Vec<i8>,
    d: Vec<f32>,
    s16: Vec<i16>,
    s32: Vec<i32>,
    ds: Vec<f32>,
    /// aarch64 `i8mm`: the codes again, two tokens interleaved eight at a time — token pair
    /// p, 8-code group g at `(p · k/8 + g) · 16`: token 2p's codes 8g..8g + 8 then token
    /// 2p + 1's (zeros past the last token) — the `smmla` operand the packed GEMM loads
    /// whole. Built only where that GEMM runs (`pack::wants_pairs`), else empty.
    #[cfg(target_arch = "aarch64")]
    qp: Vec<i8>,
    /// aarch64 `i8mm`, 32-code blocks: each (token pair, block)'s activation scales `[d(t0)
    /// d(t1) d(t0) d(t1)]` (0 past the last token) — the factor of the 32-weight formats'
    /// packed `smmla` tile — and `sp` the same of `d · Σcodes` (their minimum term). Built
    /// with `qp`, else empty.
    #[cfg(target_arch = "aarch64")]
    dp: Vec<f32>,
    #[cfg(target_arch = "aarch64")]
    sp: Vec<f32>,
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
        self.pair16 = fmt.act_pair16();
        self.qs.resize(k * n, 0);
        self.d.resize(nb * n, 0.0);
        self.s16.resize(k / 16 * n, 0);
        self.s32.resize(nb * n, 0);
        self.ds.resize(nb * n, 0.0);
        let total = nb * n;
        let pair16 = self.pair16;
        let p = BlockPtrs {
            qs: self.qs.as_mut_ptr(),
            d: self.d.as_mut_ptr(),
            s16: self.s16.as_mut_ptr(),
            s32: self.s32.as_mut_ptr(),
            ds: self.ds.as_mut_ptr(),
        };
        // a prompt chunk's quantization is ~1 ms serial (512 tokens × 2560): split it. A
        // short input's too, on the spin pool (its workers still spinning from the GEMM
        // before): an embedding model's 27-token projections quantized 20-46K values a call,
        // 12-41 us on one laptop P-core, a third of the GEMM after it.
        if k * n >= 1 << 17 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            let step = (1usize << 15) / blk;
            (0..total.div_ceil(step)).into_par_iter().for_each(|c| {
                let pp = p;
                // SAFETY: each task writes only its own blocks' slots.
                unsafe {
                    quantize_blocks(xs, pp, blk, pair16, c * step, (c * step + step).min(total))
                };
            });
        } else if n > 1 && k * n >= 1 << 13 && crate::spin_pool::free_here() {
            let step = ((1usize << 12) / blk).max(1);
            crate::spin_pool::par_for(total.div_ceil(step), |c| {
                let pp = p;
                // SAFETY: each task writes only its own blocks' slots.
                unsafe {
                    quantize_blocks(xs, pp, blk, pair16, c * step, (c * step + step).min(total))
                };
            });
        } else {
            // SAFETY: the buffers hold `total` blocks.
            unsafe { quantize_blocks(xs, p, blk, pair16, 0, total) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            self.qp.clear();
            self.dp.clear();
            self.sp.clear();
            if pack::wants_pairs(blk, n) {
                pack::build_pairs(self);
            }
        }
    }

    /// The activations these codes stand for (`q · d`) — the fair W8A8 reference's input:
    /// an f32 kernel over these computes what the int8 kernels do, up to f32 summation order.
    /// In element order, whatever order the codes are stored in.
    pub fn dequantize(&self) -> Vec<f32> {
        (0..self.k * self.n)
            .map(|i| self.qs[self.stored(i)] as f32 * self.d[i / self.blk])
            .collect()
    }

    /// Where element `i`'s code is stored (pair-16: groups 1 and 2 of each 64 swapped — its
    /// own inverse).
    fn stored(&self, i: usize) -> usize {
        if self.pair16 {
            let g = (i >> 4) & 3;
            if g == 1 || g == 2 {
                return i ^ 0b11_0000;
            }
        }
        i
    }

    /// Tokens held.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Whether these activations are laid out for `fmt`'s kernel.
    pub fn fits(&self, fmt: Fmt) -> bool {
        self.blk == fmt.act_block() && self.pair16 == fmt.act_pair16()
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

/// Quantize blocks `b0 .. b1` (of `blk` codes) of `xs` into `p`'s slots (in the pair-16
/// order with `pair16`, see [`Fmt::act_pair16`]).
///
/// # Safety
/// `xs` holds `b1 · blk` values and `p`'s buffers `b1` blocks; no other writer of these
/// blocks runs concurrently.
unsafe fn quantize_blocks(
    xs: &[f32],
    p: BlockPtrs,
    blk: usize,
    pair16: bool,
    b0: usize,
    b1: usize,
) {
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
            if pair16 {
                // the amax scale is the block's either way: permute the codes
                for c in q.as_chunks_mut::<64>().0 {
                    let (a, b) = c[16..48].split_at_mut(16);
                    a.swap_with_slice(b);
                }
            }
            let sum = if simd {
                // q holds blk (a multiple of 32) codes, s16 blk / 16 slots from here
                sums16_simd(q.as_ptr(), blk, p.s16.add(b * blk / 16))
            } else {
                let mut sum = 0i32;
                for (g, c) in q.as_chunks::<16>().0.iter().enumerate() {
                    let s: i32 = c.iter().map(|&v| v as i32).sum();
                    *p.s16.add(b * blk / 16 + g) = s as i16;
                    sum += s;
                }
                sum
            };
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

/// Q3_K's sixteen 6-bit scales (12 packed bytes at `p`: low nibbles in bytes 0..7, the
/// top two bits in bytes 8..11) minus their 32 bias.
#[inline(always)]
#[cfg_attr(target_arch = "x86_64", allow(dead_code))] // the x86 kernels unpack in SIMD
unsafe fn q3k_scales(p: *const u8) -> [i8; 16] {
    const M1: u32 = 0x0303_0303;
    const M2: u32 = 0x0f0f_0f0f;
    let (a0, a1, t) = unsafe { (rd32(p), rd32(p.add(4)), rd32(p.add(8))) };
    let aux = [
        (a0 & M2) | ((t & M1) << 4),
        (a1 & M2) | (((t >> 2) & M1) << 4),
        ((a0 >> 4) & M2) | (((t >> 4) & M1) << 4),
        ((a1 >> 4) & M2) | (((t >> 6) & M1) << 4),
    ];
    let mut r = [0i8; 16];
    for (i, w) in aux.iter().enumerate() {
        for (b, v) in w.to_le_bytes().iter().enumerate() {
            r[4 * i + b] = *v as i8 - 32;
        }
    }
    r
}

/// IQ4_XS's eight sub-block scales of the super-block at `blk` (f16 d, u16 scales_h, 4
/// bytes scales_l): low nibble from scales_l, top two bits from scales_h, minus 32.
#[inline(always)]
#[cfg_attr(target_arch = "x86_64", allow(dead_code))] // the x86 kernels unpack in SIMD
unsafe fn iq4xs_scales(blk: *const u8) -> [i16; 8] {
    unsafe {
        let sh = rd16(blk.add(2)) as u32;
        let sl = rd32(blk.add(4));
        let mut r = [0i16; 8];
        for (j, v) in r.iter_mut().enumerate() {
            let lo = (sl >> (4 * j)) & 0xF;
            let hi = (sh >> (2 * j)) & 3;
            *v = (lo | (hi << 4)) as i16 - 32;
        }
        r
    }
}

/// The 32-weight formats [`x86::row_l32`] / `neon::row_b32` take (a const parameter).
const L_Q41: u8 = 0;
const L_Q50: u8 = 1;
const L_Q51: u8 = 2;
const L_NL: u8 = 3;
/// Q4_0 and Q8_0 in the four-row kernel (their one-row kernels are their own).
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const L_Q40: u8 = 4;
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const L_Q80: u8 = 5;
/// GGUF type-39 MXFP4: IQ4_NL's layout with the E8M0 scale in byte 0 and the E2M1 codebook
/// doubled to int8 (`E2M1_X2_I8`; the 2 folded into the scale, [`e8m0_half`]).
const L_MXG: u8 = 6;
/// The MLX affine formats ([`Fmt::Ma2`] ..): a 64-weight block holds TWO 32-weight units, each
/// unit a Q4_1-style block (`s · q + b`, the minimum `b` through the activation's `d·Σq`)
/// sharing the block's `s` / `b`. Their codes are unsigned b-bit (MA8: XOR 0x80, signed,
/// its minimum `b + 128 s`).
const L_MA2: u8 = 7;
const L_MA3: u8 = 8;
const L_MA4: u8 = 9;
const L_MA5: u8 = 10;
const L_MA6: u8 = 11;
const L_MA8: u8 = 12;

/// Whether `kind` is an MLX affine kind (two 32-weight units a block).
const fn l32_ma(kind: u8) -> bool {
    kind >= L_MA2
}

/// The block of 32-weight unit `b` of a row at `row`, and which half of it (0 but for the
/// MLX affine kinds, whose blocks hold two units).
#[inline(always)]
unsafe fn l32_unit(kind: u8, row: *const u8, b: usize) -> (*const u8, usize) {
    let bb = l32_layout(kind).0;
    unsafe {
        if l32_ma(kind) {
            (row.add((b >> 1) * bb), b & 1)
        } else {
            (row.add(b * bb), 0)
        }
    }
}

/// Half `h` of the MLX affine block at `blk` (`kind` an `L_MA*`): its 32 codes as the int8
/// the kernels multiply (MA8: XOR 0x80), in element order — the format spec, one element at
/// a time (the f32-activation reference's decode and the SIMD decoders' test reference).
unsafe fn ma_unit_codes(kind: u8, blk: *const u8, h: usize) -> [i8; 32] {
    let mut r = [0i8; 32];
    unsafe {
        let bit = |o: usize, i: usize| (rd32(blk.add(o + 4 * (i / 32))) >> (i % 32)) & 1;
        let plane2 = |o: usize, i: usize| (*blk.add(o + i % 16) as u32 >> (2 * (i / 16))) & 3;
        for (j, v) in r.iter_mut().enumerate() {
            let i = 32 * h + j;
            let q = match kind {
                L_MA8 => *blk.add(4 + i) as u32 ^ 0x80,
                L_MA2 => plane2(4, i),
                L_MA3 => plane2(4, i) | bit(20, i) << 2,
                _ => {
                    let n = *blk.add(4 + 16 * (i / 32) + i % 16) as u32;
                    let lo = if (i / 16) % 2 == 0 { n & 15 } else { n >> 4 };
                    match kind {
                        L_MA5 => lo | bit(36, i) << 4,
                        L_MA6 => lo | plane2(36, i) << 4,
                        _ => lo,
                    }
                }
            };
            *v = q as u8 as i8;
        }
    }
    r
}

/// The grid formats `row_iq_grid` takes (a const parameter).
const IQ_2XXS: u8 = 0;
const IQ_2XS: u8 = 1;
const IQ_2S: u8 = 2;
const IQ_3XXS: u8 = 3;
/// The E2M1 formats `row_e2m1` takes.
const FP4_NV: u8 = 0;
const FP4_NVG: u8 = 1;
const FP4_MX: u8 = 2;

/// Block bytes and the codes' offset of the [`L_Q41`]-style kinds; the fifth bits (Q5_0,
/// Q5_1) sit just before the nibbles, the minimum (Q4_1, Q5_1) after `d`.
const fn l32_layout(kind: u8) -> (usize, usize) {
    match kind {
        L_Q41 => (20, 4),
        L_Q50 => (22, 6),
        L_Q51 => (24, 8),
        L_Q80 => (34, 2),
        L_MXG => (17, 1),
        L_MA2 => (20, 4),
        L_MA3 => (28, 4),
        L_MA4 => (36, 4),
        L_MA5 => (44, 4),
        L_MA6 => (52, 4),
        L_MA8 => (68, 4),
        _ => (18, 2),
    }
}

/// An E8M0 block scale times ½ (the doubled E2M1 codebook's 2 folded in): 2^(e − 128),
/// exact; the reserved 0xFF is NaN.
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]
#[inline(always)]
fn e8m0_half(e: u8) -> f32 {
    if (2..0xFF).contains(&e) {
        f32::from_bits(((e - 1) as u32) << 23)
    } else {
        crate::mxfp::e8m0_to_f32(e) * 0.5
    }
}

/// Bytes of an MA block of `bits`-bit codes.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const fn ma_block_bytes(bits: u8) -> usize {
    4 + 8 * bits as usize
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

/// `KSIGNS_IQ2XS[i]` (seven sign bits + their parity) spelled out as eight ±1 bytes, byte
/// j −1 where bit j is set: an 8-weight group's sign vector is one 64-bit gather.
static KSIGN_PM1: [u64; 128] = {
    let mut t = [0u64; 128];
    let mut i = 0;
    while i < 128 {
        let s = rustllama_gguf::dequant::KSIGNS_IQ2XS[i];
        let mut v = 0u64;
        let mut j = 0;
        while j < 8 {
            let b: u64 = if s & (1 << j) != 0 { 0xFF } else { 0x01 };
            v |= b << (8 * j);
            j += 1;
        }
        t[i] = v;
        i += 1;
    }
    t
};

/// FP8 E4M3 byte -> f32, `crate::nvfp4::e4m3_to_f32` as a table (exact: (1 + m/8)·2^(e−7)
/// and m·2^−9 are representable; NaN at 0x7F / 0xFF).
static E4M3_F32: [f32; 256] = {
    let mut t = [0f32; 256];
    let mut b = 0;
    while b < 256 {
        let e = (b >> 3) & 0xF;
        let m = (b & 7) as f32;
        let v = if e == 0xF && b & 7 == 7 {
            f32::NAN
        } else if e == 0 {
            m * (1.0 / 512.0)
        } else {
            (1.0 + m / 8.0) * f32::from_bits(((e + 127 - 7) as u32) << 23)
        };
        t[b] = if b & 0x80 != 0 { -v } else { v };
        b += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{
        e8m0_half, l32_layout, q4k_scales, rd16, rd32, Fmt, Q8Act, E4M3_F32, FP4_MX, FP4_NV,
        FP4_NVG, IQ_2S, IQ_2XS, IQ_2XXS, IQ_3XXS, KSIGN_PM1, L_MXG, L_NL, L_Q40, L_Q41, L_Q50,
        L_Q51, L_Q80, QK,
    };
    use std::arch::x86_64::*;

    pub(super) fn simd_ok() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }

    /// Prefetch the 64-byte lines of a four-row group (rows `row + j·rb`) from offset `*pf`
    /// through `upto`, advancing `*pf`; an offset past a row's end prefetches the same row
    /// of the next group (`row + (4 + j)·rb`). See [`super::prefetch_dist`]. A prefetch never
    /// faults: the addresses past the matrix are wrapping arithmetic, never dereferenced.
    #[inline(always)]
    unsafe fn pf4(row: *const u8, rb: usize, pf: &mut usize, upto: usize) {
        while *pf <= upto {
            let o = if *pf < rb { *pf } else { *pf + 3 * rb };
            for j in 0..4 {
                // SAFETY: prefetch takes any address.
                unsafe { _mm_prefetch::<_MM_HINT_T0>(row.wrapping_add(j * rb + o) as *const i8) };
            }
            *pf += 64;
        }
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

    /// Each 16 codes' sum of `len` (a multiple of 32) codes at `q` into `s16`; their total.
    /// The scalar loop's values (|sum| <= 16 · 127).
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sums16_simd(q: *const i8, len: usize, s16: *mut i16) -> i32 {
        unsafe {
            let ones8 = _mm256_set1_epi8(1);
            let ones16 = _mm256_set1_epi16(1);
            let mut tot = 0i32;
            let mut i = 0;
            while i < len {
                let v = _mm256_loadu_si256(q.add(i) as *const __m256i);
                // ones (unsigned) × codes (signed), pairs summed: |pair| <= 254, no saturation;
                // then fours as i32, two hadds leave each 128-bit lane's 16-code sum
                let f = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, v), ones16);
                let h = _mm256_hadd_epi32(f, f);
                let h = _mm256_hadd_epi32(h, h);
                let lo = _mm256_cvtsi256_si32(h);
                let hi = _mm256_extract_epi32::<4>(h);
                *s16.add(i / 16) = lo as i16;
                *s16.add(i / 16 + 1) = hi as i16;
                tot += lo + hi;
                i += 32;
            }
            tot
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

    /// The 16 sub-block scales of a K-quant super-block (`s8`, i8 — or u8 nibbles with
    /// `UNSIGNED`) widened to i16 with the EVEN ones in the low 128-bit lane and the ODD ones
    /// in the high, so [`scale_pair`] gets a 32-element chunk's [sc_2j × 8 | sc_2j+1 × 8] in
    /// one in-lane shuffle. The cross-lane permute + shuffle it replaces was lowered to three
    /// port-5 ops a chunk (vpshuflw / vpshufd / vpermq), next to the chunk's own shuffles.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn scales_even_odd<const UNSIGNED: bool>(s8: __m128i) -> __m256i {
        unsafe {
            let eo = _mm_shuffle_epi8(
                s8,
                _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15),
            );
            if UNSIGNED {
                _mm256_cvtepu8_epi16(eo)
            } else {
                _mm256_cvtepi8_epi16(eo)
            }
        }
    }

    /// Chunk `j`'s scale vector [sc_2j × 8 | sc_2j+1 × 8] (i16) from [`scales_even_odd`]'s
    /// layout (or, with both lanes the same 8 scales, [sc_j × 16] — IQ4_XS). The selector
    /// comes from a table, so `j` may be a runtime loop index (see [`opaque`]).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn scale_pair(eo: __m256i, j: usize) -> __m256i {
        #[repr(align(32))]
        struct Sel([[u8; 32]; 8]);
        static SEL: Sel = {
            let mut t = [[0u8; 32]; 8];
            let mut j = 0;
            while j < 8 {
                let mut b = 0;
                while b < 32 {
                    t[j][b] = (2 * j + (b & 1)) as u8;
                    b += 1;
                }
                j += 1;
            }
            Sel(t)
        };
        unsafe {
            _mm256_shuffle_epi8(
                eo,
                _mm256_load_si256(SEL.0.get_unchecked(j).as_ptr() as *const __m256i),
            )
        }
    }

    /// `n` for a token tile (`NT > 1`), hidden from the optimizer — a kernel's chunk loop over
    /// a super-block runs to it so LLVM keeps it a loop. Fully unrolled, it reassociated each
    /// token's int32 sum into a tree and computed the tile token by token, spilling every
    /// chunk's decoded weights (codes, |codes|, scale) to the stack and reloading them per
    /// token: ~2x the kernel's own uops (IQ4_XS 4-token tile, Broadwell). One token has no
    /// such reuse to lose, and there the unrolled form measured faster (Q3_K 9.8 vs 7.5 G/s).
    #[inline(always)]
    fn opaque<const NT: usize>(n: usize) -> usize {
        if NT > 1 {
            std::hint::black_box(n)
        } else {
            n
        }
    }

    /// IQ4_XS's eight signed sub-block scales (ls_j − 32, i16): the even ones in the low lane,
    /// the odd ones in the high ([s0 s2 s4 s6 × 2 | s1 s3 s5 s7 × 2]) — so
    /// [`scale_pair`]`(v, p)` is [s_2p × 8 | s_2p+1 × 8], the scales of the two sub-blocks one
    /// 32-byte load of nibbles holds.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn iq4xs_scales_eo(blk: *const u8) -> __m256i {
        unsafe {
            let sh = _mm256_set1_epi32(rd16(blk.add(2)) as i32);
            let sl = _mm256_set1_epi32(rd32(blk.add(4)) as i32);
            let lo = _mm256_and_si256(
                _mm256_srlv_epi32(sl, _mm256_setr_epi32(0, 8, 16, 24, 4, 12, 20, 28)),
                _mm256_set1_epi32(0xF),
            );
            let hi = _mm256_and_si256(
                _mm256_srlv_epi32(sh, _mm256_setr_epi32(0, 4, 8, 12, 2, 6, 10, 14)),
                _mm256_set1_epi32(3),
            );
            let v = _mm256_sub_epi32(
                _mm256_or_si256(lo, _mm256_slli_epi32::<4>(hi)),
                _mm256_set1_epi32(32),
            );
            _mm256_packs_epi32(v, v)
        }
    }

    /// Q3_K's 16 scales (12 packed bytes at `p`: 4-bit lows, 2-bit highs, minus 32 —
    /// [`q3k_scales`]) as i8 in one register. The scalar unpack built them a byte at a time
    /// (16 `vpinsrb` and a stack round trip), the largest cost in the Q3_K kernel.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn q3k_scales_v(p: *const u8) -> __m128i {
        unsafe {
            let a = _mm_shuffle_epi32::<0b01_00_01_00>(_mm_loadl_epi64(p as *const __m128i));
            let t = _mm_set1_epi32(rd32(p.add(8)) as i32);
            let lo = _mm_and_si128(
                _mm_srlv_epi32(a, _mm_setr_epi32(0, 0, 4, 4)),
                _mm_set1_epi32(0x0f0f_0f0f),
            );
            let hi = _mm_and_si128(
                _mm_srlv_epi32(t, _mm_setr_epi32(0, 2, 4, 6)),
                _mm_set1_epi32(0x0303_0303),
            );
            _mm_sub_epi8(_mm_or_si128(lo, _mm_slli_epi32::<4>(hi)), _mm_set1_epi8(32))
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

    /// One row × NT tokens of a 32-weight format with a minimum, a fifth bit or a codebook:
    /// Q4_1 (20-byte blocks: f16 d, f16 m, 16 bytes of nibbles; d·q + m), Q5_0 (22: f16 d, u32
    /// qh, nibbles; d·(q5 − 16)), Q5_1 (24: f16 d, f16 m, u32 qh, nibbles; d·q5 + m), IQ4_NL
    /// (18: f16 d, nibbles; d·kvalues[q]). Element e (low nibbles 0..15, high 16..31) takes
    /// bit e of qh, spread to its byte by one shuffle and tested by compare. Q5_0's −16 comes
    /// off as the block's code sum (2·Σa from each of the 8 lanes); a minimum is m·d_a·Σa, one
    /// scalar FMA a block and token; IQ4_NL's signed codes take Q8_0's sign trick.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_l32<const NT: usize, const F: u8>(
        row: *const u8,
        a: &Q8Act,
        t0: usize,
    ) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let (bb, qo) = l32_layout(F);
            let five = F == L_Q50 || F == L_Q51;
            let has_min = F == L_Q41 || F == L_Q51;
            let ones = _mm256_set1_epi16(1);
            let m4 = _mm_set1_epi8(0x0F);
            let m10 = _mm256_set1_epi8(0x10);
            let spread = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                3, 3, 3, 3,
            );
            let bitm = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            let book = if F == L_MXG {
                crate::mxfp::E2M1_X2_I8.as_ptr()
            } else {
                crate::KVALUES_IQ4XS.as_ptr()
            };
            let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(book as *const __m128i));
            let nl = F == L_NL || F == L_MXG;
            let mut acc = [_mm256_setzero_ps(); NT];
            let mut accm = [0f32; NT];
            for b in 0..nb {
                let blk = row.add(b * bb);
                let dw = if F == L_MXG {
                    e8m0_half(*blk)
                } else {
                    f16_bits(rd16(blk))
                };
                let q = _mm_loadu_si128(blk.add(qo) as *const __m128i);
                let lo = _mm_and_si128(q, m4);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), m4);
                let mut w = _mm256_set_m128i(hi, lo);
                if five {
                    let qh = rd32(blk.add(qo - 4));
                    let hb = _mm256_shuffle_epi8(_mm256_set1_epi32(qh as i32), spread);
                    let set = _mm256_cmpeq_epi8(_mm256_and_si256(hb, bitm), bitm);
                    w = _mm256_or_si256(w, _mm256_and_si256(set, m10));
                }
                // IQ4_NL / MXFP4: the signed code values, |w| into maddubs (a zero code
                // zeroes its activation too)
                let ws = _mm256_shuffle_epi8(lut, w);
                let wu = if nl { _mm256_sign_epi8(ws, ws) } else { w };
                let mn = if has_min {
                    f16_bits(rd16(blk.add(2)))
                } else {
                    0.0
                };
                for t in 0..NT {
                    let tt = t0 + t;
                    let mut x =
                        _mm256_loadu_si256(a.qs.as_ptr().add(tt * k + b * QK) as *const __m256i);
                    if nl {
                        x = _mm256_sign_epi8(x, ws);
                    }
                    let mut p = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, x), ones);
                    if F == L_Q50 {
                        p = _mm256_sub_epi32(
                            p,
                            _mm256_set1_epi32(2 * *a.s32.get_unchecked(tt * nb + b)),
                        );
                    }
                    let s = _mm256_set1_ps(dw * *a.d.get_unchecked(tt * nb + b));
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, acc[t]);
                    if has_min {
                        accm[t] += mn * *a.ds.get_unchecked(tt * nb + b);
                    }
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = hsum_ps(acc[t]) + accm[t];
            }
            r
        }
    }

    /// One row × NT tokens of IQ4_XS (136-byte super-blocks: f16 d, u16 scales_h, 4 bytes
    /// scales_l, 128 bytes of nibbles — sub-block j's 16 bytes hold its elements 0..15 in the
    /// low nibbles and 16..31 in the high; value = d·(ls_j − 32)·kvalues[q]) against 256-code
    /// activation blocks in the pair-16 order ([`Fmt::act_pair16`]). One 32-byte load is two
    /// sub-blocks; its low nibbles line up with the 64-code chunk's first 32 stored codes and
    /// its high nibbles with the last 32 — no lane permute — and one scale vector (a lane per
    /// sub-block, [`iq4xs_scales_eo`]) serves both halves inside the integer dot (`madd`).
    /// The codebook is a byte shuffle, the signs move onto the activation (Q8_0's trick); the
    /// super-block sums in int32 (|ls| ≤ 32 · 4 · 127²). Each pair's nibbles are loaded one
    /// step ahead (the chain behind them — mask, shuffle, sign, maddubs, madd — is long),
    /// through a pointer, not an index: the index arithmetic was ~10 scalar ops a pair
    /// (Broadwell, one thread: 8.4 -> 11.7 G weight-tokens/s for the matvec, 14.4 -> 18.0
    /// for a 4-token tile, with the pair-16 layout). Splitting each pair into a
    /// sign + maddubs stage and a madd stage a step later spilled and lost (15.3).
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_iq4_xs<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m4 = _mm256_set1_epi8(0x0F);
            let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                crate::KVALUES_IQ4XS.as_ptr() as *const __m128i
            ));
            let mut q = _mm256_loadu_si256(row.add(8) as *const __m256i);
            let npr = opaque::<NT>(4);
            let mut acc = [_mm256_setzero_ps(); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 136);
                let d = f16_bits(rd16(blk));
                let ls = iq4xs_scales_eo(blk);
                // the look-ahead past the last pair: the next super-block's first (past the
                // row's end, this one's again rather than read beyond it)
                let first_next = if sb + 1 < nsb {
                    blk.add(136 + 8)
                } else {
                    blk.add(8)
                };
                let mut ai = [_mm256_setzero_si256(); NT];
                for pr in 0..npr {
                    let cur = q;
                    let nx = if pr + 1 < npr {
                        blk.add(8 + 32 * (pr + 1))
                    } else {
                        first_next
                    };
                    q = _mm256_loadu_si256(nx as *const __m256i);
                    let lo = _mm256_and_si256(cur, m4);
                    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(cur), m4);
                    let wl = _mm256_shuffle_epi8(lut, lo);
                    let ul = _mm256_abs_epi8(wl);
                    let wh = _mm256_shuffle_epi8(lut, hi);
                    let uh = _mm256_abs_epi8(wh);
                    let sc = scale_pair(ls, pr);
                    for t in 0..NT {
                        let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 64 * pr);
                        let xl = _mm256_sign_epi8(_mm256_loadu_si256(ap as *const __m256i), wl);
                        let xh =
                            _mm256_sign_epi8(_mm256_loadu_si256(ap.add(32) as *const __m256i), wh);
                        let pl = _mm256_madd_epi16(_mm256_maddubs_epi16(ul, xl), sc);
                        let ph = _mm256_madd_epi16(_mm256_maddubs_epi16(uh, xh), sc);
                        ai[t] = _mm256_add_epi32(ai[t], _mm256_add_epi32(pl, ph));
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

    /// One row × NT tokens of Q5_K (176-byte super-blocks: f16 d, f16 dmin, 12 bytes of 6-bit
    /// scales / mins, qh[32], 128 bytes of nibbles — Q4_K's layout with a fifth bit: element
    /// 64c + l of the low nibbles takes bit 2c of qh[l], of the high nibbles bit 2c + 1).
    /// The bit is tested by compare (no shift: Broadwell's vector shifts share port 0 with the
    /// multiplies) and OR'd in as 0x10; the codes are 0..31, so `maddubs` pairs stay below
    /// 2 · 31 · 127. The rest is [`row_q4_k`].
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_q5_k<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m4 = _mm256_set1_epi8(0x0F);
            let m10 = _mm256_set1_epi8(0x10);
            let mut acc = [_mm256_setzero_ps(); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 176);
                let d = f16_bits(rd16(blk));
                let dmin = f16_bits(rd16(blk.add(2)));
                let (scb, mnb) = q4k_scales(blk.add(4));
                let mn8 = _mm_set_epi64x(0, mnb as i64);
                let mn_dup = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mn8, mn8));
                let hb = _mm256_loadu_si256(blk.add(16) as *const __m256i);
                let mut ai = [_mm256_setzero_si256(); NT];
                let qb = blk.add(48);
                for c in 0..4 {
                    let q = _mm256_loadu_si256(qb.add(32 * c) as *const __m256i);
                    let ml = _mm256_set1_epi8((1u8 << (2 * c)) as i8);
                    let mh = _mm256_set1_epi8((1u8 << (2 * c + 1)) as i8);
                    let bl = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, ml), ml), m10);
                    let bh = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, mh), mh), m10);
                    let lo = _mm256_or_si256(_mm256_and_si256(q, m4), bl);
                    let hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(q), m4), bh);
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
            let mut acc = [_mm256_setzero_ps(); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 210);
                let d = f16_bits(rd16(blk.add(208)));
                let s8 = _mm_loadu_si128(blk.add(192) as *const __m128i);
                let sc16 = _mm256_cvtepi8_epi16(s8);
                let eo = scales_even_odd::<false>(s8);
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
                for n in 0..opaque::<NT>(2) {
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
                        let scv = scale_pair(eo, j);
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

    /// Four rows (`row + i·rb`) × NT tokens of Q4_K, the rows' bytes interleaved on the fly
    /// so that each `maddubs` covers 8 weights of all four rows: four of them (one 32-weight
    /// sub-block) sum in int16 (≤ 4 · 3810) before ONE `madd` by the four rows' scales — one
    /// `madd` per four `maddubs` instead of one each. On a CPU whose integer multiplies
    /// share one port (Broadwell: `maddubs`, `madd` and the nibble shift all on port 0) that
    /// is ~1.5x the throughput; the interleave is shuffles (port 5) shared by the token tile,
    /// the activations 8-byte broadcast loads. Lanes: 128-bit lane 0 holds rows 0 and 2,
    /// lane 1 rows 1 and 3, so the per-row i32 / f32 pairs come out [r0 r0 r2 r2 | r1 r1 r3
    /// r3] — the layout `hadd_epi32` of the minimum terms lands in too. Each (row, token)
    /// runs the same operations whatever NT, so a matvec matches the GEMM bit for bit.
    /// `Q5` = Q5_K: the rows' qh bytes interleave like their nibbles and each sub-block's
    /// fifth bits are OR'd in by compare ([`row_q5_k`]); four `maddubs` of 0..31 codes still
    /// sum below 2^15 in int16 (4 · 2 · 31 · 127).
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn rows4_q4_k<const NT: usize, const Q5: bool>(
        row: *const u8,
        rb: usize,
        a: &Q8Act,
        t0: usize,
    ) -> [[f32; 4]; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m4 = _mm256_set1_epi8(0x0F);
            // byte j of each row's 8 scale bytes, zero-extended into 4 i16 lanes a row
            let idx0 = _mm256_setr_epi8(
                0, -128, 0, -128, 0, -128, 0, -128, 8, -128, 8, -128, 8, -128, 8, -128, 0, -128, 0,
                -128, 0, -128, 0, -128, 8, -128, 8, -128, 8, -128, 8, -128,
            );
            let lay = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
            let m10 = _mm256_set1_epi8(0x10);
            let (bb, qo) = if Q5 { (176, 48) } else { (144, 16) };
            // weight bytes 8j..8j+7 of rows 0, 2 | 1, 3 (the four rows' 32 bytes at `o`)
            let ilv = |b0: *const u8, b1: *const u8, b2: *const u8, b3: *const u8, o: usize| {
                let q0 = _mm256_loadu_si256(b0.add(o) as *const __m256i);
                let q1 = _mm256_loadu_si256(b1.add(o) as *const __m256i);
                let q2 = _mm256_loadu_si256(b2.add(o) as *const __m256i);
                let q3 = _mm256_loadu_si256(b3.add(o) as *const __m256i);
                let ta = _mm256_unpacklo_epi64(q0, q2);
                let tb = _mm256_unpackhi_epi64(q0, q2);
                let tc = _mm256_unpacklo_epi64(q1, q3);
                let td = _mm256_unpackhi_epi64(q1, q3);
                [
                    _mm256_permute2x128_si256::<0x20>(ta, tc),
                    _mm256_permute2x128_si256::<0x20>(tb, td),
                    _mm256_permute2x128_si256::<0x31>(ta, tc),
                    _mm256_permute2x128_si256::<0x31>(tb, td),
                ]
            };
            let mut acc = [_mm256_setzero_ps(); NT];
            let pd = super::prefetch_dist();
            let mut pf = pd & !63;
            for sb in 0..nsb {
                if pd != 0 {
                    pf4(row, rb, &mut pf, sb * bb + pd);
                }
                let b0 = row.add(sb * bb);
                let (b1, b2, b3) = (b0.add(rb), b0.add(2 * rb), b0.add(3 * rb));
                // d / dmin of rows 0, 2, 1, 3 -> [x0 x0 x2 x2 | x1 x1 x3 x3]
                let h4 = |o: usize| {
                    (rd16(b0.add(o)) as u64)
                        | (rd16(b2.add(o)) as u64) << 16
                        | (rd16(b1.add(o)) as u64) << 32
                        | (rd16(b3.add(o)) as u64) << 48
                };
                let dv = _mm256_permutevar8x32_ps(
                    _mm256_castps128_ps256(_mm_cvtph_ps(_mm_set_epi64x(0, h4(0) as i64))),
                    lay,
                );
                let mv = _mm256_permutevar8x32_ps(
                    _mm256_castps128_ps256(_mm_cvtph_ps(_mm_set_epi64x(0, h4(2) as i64))),
                    lay,
                );
                let (s0, n0) = q4k_scales(b0.add(4));
                let (s1, n1) = q4k_scales(b1.add(4));
                let (s2, n2) = q4k_scales(b2.add(4));
                let (s3, n3) = q4k_scales(b3.add(4));
                let sz = _mm256_setr_epi64x(s0 as i64, s2 as i64, s1 as i64, s3 as i64);
                let ma = _mm256_cvtepu8_epi16(_mm_set_epi64x(n1 as i64, n0 as i64));
                let mb = _mm256_cvtepu8_epi16(_mm_set_epi64x(n3 as i64, n2 as i64));
                let hv = if Q5 {
                    ilv(b0, b1, b2, b3, 16)
                } else {
                    [_mm256_setzero_si256(); 4]
                };
                let mut ai = [_mm256_setzero_si256(); NT];
                for c in 0..4 {
                    // v[j]: weight bytes 8j..8j+7 of rows 0, 2 | 1, 3
                    let v = ilv(b0, b1, b2, b3, qo + 32 * c);
                    for half in 0..2 {
                        let j = 2 * c + half;
                        let sc = _mm256_shuffle_epi8(
                            sz,
                            _mm256_add_epi8(idx0, _mm256_set1_epi8(j as i8)),
                        );
                        let mut w = [_mm256_setzero_si256(); 4];
                        for (i, wi) in w.iter_mut().enumerate() {
                            *wi = if half == 0 {
                                _mm256_and_si256(v[i], m4)
                            } else {
                                _mm256_and_si256(_mm256_srli_epi16::<4>(v[i]), m4)
                            };
                            if Q5 {
                                let bit = _mm256_set1_epi8((1u8 << j) as i8);
                                let set = _mm256_cmpeq_epi8(_mm256_and_si256(hv[i], bit), bit);
                                *wi = _mm256_or_si256(*wi, _mm256_and_si256(set, m10));
                            }
                        }
                        for t in 0..NT {
                            let xp =
                                a.qs.as_ptr()
                                    .add((t0 + t) * k + sb * 256 + 64 * c + 32 * half)
                                    as *const i64;
                            let x =
                                |i: usize| _mm256_set1_epi64x(std::ptr::read_unaligned(xp.add(i)));
                            let p = _mm256_add_epi16(
                                _mm256_add_epi16(
                                    _mm256_maddubs_epi16(w[0], x(0)),
                                    _mm256_maddubs_epi16(w[1], x(1)),
                                ),
                                _mm256_add_epi16(
                                    _mm256_maddubs_epi16(w[2], x(2)),
                                    _mm256_maddubs_epi16(w[3], x(3)),
                                ),
                            );
                            ai[t] = _mm256_add_epi32(ai[t], _mm256_madd_epi16(p, sc));
                        }
                    }
                }
                for t in 0..NT {
                    let tt = t0 + t;
                    let bs = a.s16.as_ptr().add(tt * (k / 16) + sb * 16) as *const __m128i;
                    // the 8 sub-blocks' code sums, in both lanes
                    let s8 = _mm_hadd_epi16(_mm_loadu_si128(bs), _mm_loadu_si128(bs.add(1)));
                    let s8 = _mm256_broadcastsi128_si256(s8);
                    let mi =
                        _mm256_hadd_epi32(_mm256_madd_epi16(ma, s8), _mm256_madd_epi16(mb, s8));
                    let da = _mm256_set1_ps(*a.d.get_unchecked(tt * nsb + sb));
                    acc[t] =
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(ai[t]), _mm256_mul_ps(dv, da), acc[t]);
                    acc[t] =
                        _mm256_fnmadd_ps(_mm256_cvtepi32_ps(mi), _mm256_mul_ps(mv, da), acc[t]);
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

    /// One row × NT tokens of Q3_K (110-byte super-blocks: hmask[32], qs[64] of 2-bit low
    /// codes, 12 bytes of packed 6-bit scales, f16 d) against 256-code activation blocks.
    /// 32-element group j = 4n + s takes bits 2s of qs bytes 32n.. and bit j of the 32 hmask
    /// bytes; scale index = element / 16; value = d·(sc − 32)·(q3 − 4) with q3 = low |
    /// high << 2. The 0..7 codes go into `maddubs` unsigned, the group's two scales into the
    /// `madd` ([`row_q6_k`]), the −4 one `madd` of the scales against the activation's 16-code
    /// sums. The high bit is tested by compare, off the shift port.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_q3_k<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m3 = _mm256_set1_epi8(3);
            let m4 = _mm256_set1_epi8(4);
            let mut acc = [_mm256_setzero_ps(); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 110);
                let d = f16_bits(rd16(blk.add(108)));
                let s8 = q3k_scales_v(blk.add(96));
                let sc16 = _mm256_cvtepi8_epi16(s8);
                let eo = scales_even_odd::<false>(s8);
                let mut ai = [_mm256_setzero_si256(); NT];
                for (t, at) in ai.iter_mut().enumerate() {
                    let bs = _mm256_loadu_si256(
                        a.s16.as_ptr().add((t0 + t) * (k / 16) + sb * 16) as *const __m256i
                    );
                    *at = _mm256_sub_epi32(
                        _mm256_setzero_si256(),
                        _mm256_slli_epi32::<2>(_mm256_madd_epi16(sc16, bs)),
                    );
                }
                let hm = _mm256_loadu_si256(blk as *const __m256i);
                for n in 0..opaque::<NT>(2) {
                    let qs = _mm256_loadu_si256(blk.add(32 + 32 * n) as *const __m256i);
                    for sh in 0..4 {
                        let low = match sh {
                            0 => _mm256_and_si256(qs, m3),
                            1 => _mm256_and_si256(_mm256_srli_epi16::<2>(qs), m3),
                            2 => _mm256_and_si256(_mm256_srli_epi16::<4>(qs), m3),
                            _ => _mm256_and_si256(_mm256_srli_epi16::<6>(qs), m3),
                        };
                        let j = 4 * n + sh;
                        let bit = _mm256_set1_epi8((1u8 << j) as i8);
                        let set = _mm256_cmpeq_epi8(_mm256_and_si256(hm, bit), bit);
                        let q3 = _mm256_or_si256(low, _mm256_and_si256(set, m4));
                        let scv = scale_pair(eo, j);
                        for (t, at) in ai.iter_mut().enumerate() {
                            let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * j);
                            let x = _mm256_loadu_si256(ap as *const __m256i);
                            *at = _mm256_add_epi32(
                                *at,
                                _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x), scv),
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

    /// One row × NT tokens of Q2_K (84-byte super-blocks: 16 scale bytes — scale in the low
    /// nibble, minimum in the high — qs[64] of 2-bit codes in Q3_K's arrangement, f16 d,
    /// f16 dmin; value = d·sc·q − dmin·m per 16 elements) against 256-code activation
    /// blocks: the scales go into the `madd` ([`row_q3_k`]), the minimums are one `madd`
    /// against the activation's 16-code sums.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_q2_k<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m3 = _mm256_set1_epi8(3);
            let m4l = _mm_set1_epi8(0x0F);
            let mut acc = [_mm256_setzero_ps(); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 84);
                let d = f16_bits(rd16(blk.add(80)));
                let dmin = f16_bits(rd16(blk.add(82)));
                let sbytes = _mm_loadu_si128(blk as *const __m128i);
                let eo = scales_even_odd::<true>(_mm_and_si128(sbytes, m4l));
                let mn16 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16::<4>(sbytes), m4l));
                let mut ai = [_mm256_setzero_si256(); NT];
                let mut mi = [_mm256_setzero_si256(); NT];
                for (t, mt) in mi.iter_mut().enumerate() {
                    let bs = _mm256_loadu_si256(
                        a.s16.as_ptr().add((t0 + t) * (k / 16) + sb * 16) as *const __m256i
                    );
                    *mt = _mm256_madd_epi16(mn16, bs);
                }
                for n in 0..opaque::<NT>(2) {
                    let qs = _mm256_loadu_si256(blk.add(16 + 32 * n) as *const __m256i);
                    for sh in 0..4 {
                        let q2 = match sh {
                            0 => _mm256_and_si256(qs, m3),
                            1 => _mm256_and_si256(_mm256_srli_epi16::<2>(qs), m3),
                            2 => _mm256_and_si256(_mm256_srli_epi16::<4>(qs), m3),
                            _ => _mm256_and_si256(_mm256_srli_epi16::<6>(qs), m3),
                        };
                        let j = 4 * n + sh;
                        let scv = scale_pair(eo, j);
                        for (t, at) in ai.iter_mut().enumerate() {
                            let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * j);
                            let x = _mm256_loadu_si256(ap as *const __m256i);
                            *at = _mm256_add_epi32(
                                *at,
                                _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x), scv),
                            );
                        }
                    }
                }
                for t in 0..NT {
                    let da = *a.d.get_unchecked((t0 + t) * nsb + sb);
                    acc[t] =
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(ai[t]), _mm256_set1_ps(d * da), acc[t]);
                    acc[t] = _mm256_fnmadd_ps(
                        _mm256_cvtepi32_ps(mi[t]),
                        _mm256_set1_ps(dmin * da),
                        acc[t],
                    );
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = hsum_ps(acc[t]);
            }
            r
        }
    }

    /// One row × NT tokens of IQ3_S (110-byte super-blocks: f16 d, qs[64], qh[8], signs[32],
    /// scales[4]; each qs byte with one bit of its 32-group's qh byte is a 9-bit index into
    /// the 512-word grid of four odd magnitudes 1..15; value = d·(1 + 2s)·grid·sign per 32)
    /// against 256-code activation blocks: one gather of the eight grid words a 32 weights —
    /// the group's bytes in order — the signs moved onto the activation (`sign_epi8`), the
    /// unsigned magnitudes `maddubs`'d, the group's scale in the `madd` (|Σ| ≤ 32 · 15 · 127
    /// · 31 a group, eight a super-block: int32).
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_iq3_s<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let grid = rustllama_gguf::dequant::IQ3S_GRID.as_ptr() as *const i32;
            // lane j's qh bit j up to bit 8
            let hsh = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
            let h9 = _mm256_set1_epi32(0x100);
            // byte i of the 32 takes sign byte i / 8 (each 128-bit lane holds all four), bit i % 8
            let sshuf = _mm256_set_epi64x(
                0x0303_0303_0303_0303,
                0x0202_0202_0202_0202,
                0x0101_0101_0101_0101,
                0,
            );
            let sbit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            let one = _mm256_set1_epi8(1);
            let mut acc = [_mm256_setzero_ps(); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 110);
                let d = f16_bits(rd16(blk));
                let sc = rd32(blk.add(106));
                let mut ai = [_mm256_setzero_si256(); NT];
                for ib in 0..opaque::<NT>(8) {
                    let qs = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        blk.add(2 + 8 * ib) as *const __m128i
                    ));
                    let qh = _mm256_set1_epi32(*blk.add(66 + ib) as i32);
                    let idx = _mm256_or_si256(qs, _mm256_and_si256(_mm256_sllv_epi32(qh, hsh), h9));
                    let g = _mm256_i32gather_epi32::<4>(grid, idx);
                    let sw = _mm256_set1_epi32(rd32(blk.add(74 + 4 * ib)) as i32);
                    let neg = _mm256_cmpeq_epi8(
                        _mm256_and_si256(_mm256_shuffle_epi8(sw, sshuf), sbit),
                        sbit,
                    );
                    let sg = _mm256_or_si256(neg, one); // -1 where the sign bit is set, else +1
                    let scv = _mm256_set1_epi16((1 + 2 * ((sc >> (4 * ib)) & 0xF)) as i16);
                    for (t, at) in ai.iter_mut().enumerate() {
                        let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * ib);
                        let x = _mm256_sign_epi8(_mm256_loadu_si256(ap as *const __m256i), sg);
                        *at = _mm256_add_epi32(
                            *at,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(g, x), scv),
                        );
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

    /// The sixteen per-16 scales `2s + 1` of an IQ2_XS / IQ2_S super-block (8 bytes at `p`:
    /// sub-block j's low nibble its first 16 weights, the high nibble its last 16) in
    /// [`scales_even_odd`]'s layout, so [`scale_pair`]`(v, j)` is sub-block j's two.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn iq2_scales_eo(p: *const u8) -> __m256i {
        unsafe {
            let m4 = _mm_set1_epi8(0x0F);
            let sc = _mm_loadl_epi64(p as *const __m128i);
            let s = _mm_unpacklo_epi8(
                _mm_and_si128(sc, m4),
                _mm_and_si128(_mm_srli_epi16::<4>(sc), m4),
            );
            scales_even_odd::<true>(_mm_add_epi8(_mm_add_epi8(s, s), _mm_set1_epi8(1)))
        }
    }

    /// Group `ib` (32 weights) of an IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS super-block at `blk`
    /// ([`row_iq_grid`]'s layout notes): the grid entries' unsigned magnitudes in element
    /// order (one gather) and the ±1 sign bytes (a gather of [`KSIGN_PM1`], or IQ2_S's sign
    /// byte's bits compared). The row kernel moves the signs onto the activation, the packed
    /// GEMM's decode (`pack`) onto the weights.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    pub(super) unsafe fn iq_grid_gs<const F: u8>(blk: *const u8, ib: usize) -> (__m256i, __m256i) {
        unsafe {
            let sgn = KSIGN_PM1.as_ptr() as *const i64;
            let ssh = _mm_setr_epi32(0, 7, 14, 21);
            let m7 = _mm_set1_epi32(127);
            match F {
                IQ_2XXS => {
                    let q = blk.add(2 + 8 * ib);
                    let aux = rd32(q.add(4));
                    let gi = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(rd32(q) as i32));
                    let si = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(aux as i32), ssh), m7);
                    (
                        _mm256_i32gather_epi64::<8>(
                            rustllama_gguf::dequant::IQ2XXS_GRID.as_ptr() as *const i64,
                            gi,
                        ),
                        _mm256_i32gather_epi64::<8>(sgn, si),
                    )
                }
                IQ_2XS => {
                    let q =
                        _mm_cvtepu16_epi32(_mm_loadl_epi64(blk.add(2 + 8 * ib) as *const __m128i));
                    (
                        _mm256_i32gather_epi64::<8>(
                            rustllama_gguf::dequant::IQ2XS_GRID.as_ptr() as *const i64,
                            _mm_and_si128(q, _mm_set1_epi32(511)),
                        ),
                        _mm256_i32gather_epi64::<8>(sgn, _mm_srli_epi32::<9>(q)),
                    )
                }
                IQ_2S => {
                    let lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(rd32(blk.add(2 + 4 * ib)) as i32));
                    let qh = _mm_set1_epi32(*blk.add(66 + ib) as i32);
                    let gi = _mm_or_si128(
                        lo,
                        _mm_and_si128(
                            _mm_sllv_epi32(qh, _mm_setr_epi32(8, 6, 4, 2)),
                            _mm_set1_epi32(0x300),
                        ),
                    );
                    // byte i of the 32 takes sign byte i / 8 (each 128-bit lane holds all four),
                    // bit i % 8
                    let sshuf = _mm256_set_epi64x(
                        0x0303_0303_0303_0303,
                        0x0202_0202_0202_0202,
                        0x0101_0101_0101_0101,
                        0,
                    );
                    let sbit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
                    let sw = _mm256_set1_epi32(rd32(blk.add(34 + 4 * ib)) as i32);
                    let neg = _mm256_cmpeq_epi8(
                        _mm256_and_si256(_mm256_shuffle_epi8(sw, sshuf), sbit),
                        sbit,
                    );
                    (
                        _mm256_i32gather_epi64::<8>(
                            rustllama_gguf::dequant::IQ2S_GRID.as_ptr() as *const i64,
                            gi,
                        ),
                        _mm256_or_si256(neg, _mm256_set1_epi8(1)),
                    )
                }
                _ => {
                    let gi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        blk.add(2 + 8 * ib) as *const __m128i
                    ));
                    let aux = rd32(blk.add(66 + 4 * ib));
                    let si = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(aux as i32), ssh), m7);
                    (
                        _mm256_i32gather_epi32::<4>(
                            rustllama_gguf::dequant::IQ3XXS_GRID.as_ptr() as *const i32,
                            gi,
                        ),
                        _mm256_i32gather_epi64::<8>(sgn, si),
                    )
                }
            }
        }
    }

    /// Group `ib` of an IQ1_S super-block (50 bytes, [`row_iq1_s`]'s notes) as signed
    /// `8g ± 1` bytes in element order.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    pub(super) unsafe fn iq1s_w(blk: *const u8, ib: usize) -> __m256i {
        unsafe {
            let grid = rustllama_gguf::iq1_grid::IQ1S_GRID.as_ptr() as *const i64;
            let qh = rd16(blk.add(34 + 2 * ib)) as u32;
            let lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(rd32(blk.add(2 + 4 * ib)) as i32));
            let hb = _mm_and_si128(
                _mm_srlv_epi32(_mm_set1_epi32(qh as i32), _mm_setr_epi32(0, 3, 6, 9)),
                _mm_set1_epi32(7),
            );
            let g = _mm256_i32gather_epi64::<8>(grid, _mm_or_si128(lo, _mm_slli_epi32::<8>(hb)));
            let dl = if qh & 0x8000 != 0 { -1i8 } else { 1 };
            _mm256_add_epi8(
                _mm256_sign_epi8(_mm256_set1_epi8(8), g),
                _mm256_set1_epi8(dl),
            )
        }
    }

    /// Group `ib` of an IQ1_M super-block (56 bytes, [`row_iq1_m`]'s notes) as signed
    /// `8g ± 1` bytes in element order (a delta per 8 weights).
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    pub(super) unsafe fn iq1m_w(blk: *const u8, ib: usize) -> __m256i {
        unsafe {
            let grid = rustllama_gguf::iq1_grid::IQ1S_GRID.as_ptr() as *const i64;
            // byte i (8-weight group l = i / 8) takes qh byte l / 2, its bit 3 + 4(l % 2)
            let dshuf = _mm256_set_epi64x(0x0101_0101_0101_0101, 0x0101_0101_0101_0101, 0, 0);
            let dbit = _mm256_set_epi64x(
                0x8080_8080_8080_8080u64 as i64,
                0x0808_0808_0808_0808,
                0x8080_8080_8080_8080u64 as i64,
                0x0808_0808_0808_0808,
            );
            let qh = rd16(blk.add(32 + 2 * ib)) as u32;
            let lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(rd32(blk.add(4 * ib)) as i32));
            let hb = _mm_and_si128(
                _mm_srlv_epi32(_mm_set1_epi32(qh as i32), _mm_setr_epi32(0, 4, 8, 12)),
                _mm_set1_epi32(7),
            );
            let g = _mm256_i32gather_epi64::<8>(grid, _mm_or_si128(lo, _mm_slli_epi32::<8>(hb)));
            let neg = _mm256_cmpeq_epi8(
                _mm256_and_si256(
                    _mm256_shuffle_epi8(_mm256_set1_epi16(qh as i16), dshuf),
                    dbit,
                ),
                dbit,
            );
            _mm256_add_epi8(
                _mm256_sign_epi8(_mm256_set1_epi8(8), g),
                _mm256_or_si256(neg, _mm256_set1_epi8(1)),
            )
        }
    }

    /// One row × NT tokens of a codebook format whose 32-weight groups are four 8-byte grid
    /// entries of unsigned magnitudes and a sign per weight — IQ2_XXS (66-byte super-blocks:
    /// f16 d, then per group a word of four 8-bit grid indices and a word of four 7-bit sign
    /// indices + a 4-bit scale; value d·(2s + 1)/8·grid·sign), IQ2_XS (74: f16 d, a u16 a group
    /// of 8 — 9-bit index, 7-bit sign index — then 8 scale bytes, a nibble a 16; d·(2s + 1)/8),
    /// IQ2_S (82: f16 d, 32 low index bytes, 32 sign bytes, 8 bytes of index high bits, 8 scale
    /// bytes; 10-bit index; d·(2s + 1)/8), IQ3_XXS (98: f16 d, 64 index bytes into a grid of
    /// four-byte entries, then IQ2_XXS's sign / scale word a group; d·(2s + 1)/4) — against
    /// 256-code activation blocks. The grid entries come by one gather (in element order), the
    /// sign vector by a gather of [`KSIGN_PM1`] or a compare of the sign byte's bits, moved
    /// onto the activation (`sign_epi8`); the magnitudes (≤ 62) go into `maddubs`, the scale
    /// into the `madd`, and the super-block sums in int32 (|Σ| ≤ 256 · 62 · 127 · 31).
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_iq_grid<const NT: usize, const F: u8>(
        row: *const u8,
        a: &Q8Act,
        t0: usize,
    ) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let (bb, fold) = match F {
                IQ_2XXS => (66, 0.125f32),
                IQ_2XS => (74, 0.125),
                IQ_2S => (82, 0.125),
                _ => (98, 0.25),
            };
            let mut acc = [_mm256_setzero_ps(); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * bb);
                let d = f16_bits(rd16(blk)) * fold;
                let eo = match F {
                    IQ_2XS => iq2_scales_eo(blk.add(66)),
                    IQ_2S => iq2_scales_eo(blk.add(74)),
                    _ => _mm256_setzero_si256(),
                };
                let mut ai = [_mm256_setzero_si256(); NT];
                for ib in 0..opaque::<NT>(8) {
                    let (g, sg) = iq_grid_gs::<F>(blk, ib);
                    let scv = match F {
                        IQ_2XXS => {
                            _mm256_set1_epi16((2 * (rd32(blk.add(6 + 8 * ib)) >> 28) + 1) as i16)
                        }
                        IQ_3XXS => {
                            _mm256_set1_epi16((2 * (rd32(blk.add(66 + 4 * ib)) >> 28) + 1) as i16)
                        }
                        _ => scale_pair(eo, ib),
                    };
                    for (t, at) in ai.iter_mut().enumerate() {
                        let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * ib);
                        let x = _mm256_sign_epi8(_mm256_loadu_si256(ap as *const __m256i), sg);
                        *at = _mm256_add_epi32(
                            *at,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(g, x), scv),
                        );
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

    /// One row × NT tokens of IQ1_S (50-byte super-blocks: f16 d, qs[32], qh u16[8]; group j's
    /// four 11-bit indices are qs[4j + l] with bits 3l..3l+2 of qh[j] above them, into a grid
    /// of eight −1 / 0 / +1 bytes; value d·(2s + 1)·(g ± 1/8), s = qh bits 12..14, − where bit
    /// 15 is set) against 256-code activation blocks. 8·(g ± 1/8) = 8g ± 1 is an odd int8, so
    /// its magnitude (1, 7 or 9) goes into `maddubs` and its sign onto the activation; the
    /// 1/8 into the super-block's float scale.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_iq1_s<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let mut acc = [_mm256_setzero_ps(); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 50);
                let d = f16_bits(rd16(blk)) * 0.125;
                let mut ai = [_mm256_setzero_si256(); NT];
                for ib in 0..opaque::<NT>(8) {
                    let qh = rd16(blk.add(34 + 2 * ib)) as u32;
                    let w = iq1s_w(blk, ib);
                    let uw = _mm256_abs_epi8(w);
                    let scv = _mm256_set1_epi16((2 * ((qh >> 12) & 7) + 1) as i16);
                    for (t, at) in ai.iter_mut().enumerate() {
                        let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * ib);
                        let x = _mm256_sign_epi8(_mm256_loadu_si256(ap as *const __m256i), w);
                        *at = _mm256_add_epi32(
                            *at,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(uw, x), scv),
                        );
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

    /// One row × NT tokens of IQ1_M (56-byte super-blocks: qs[32], qh[16], four u16 scale
    /// words whose top nibbles are the f16 d; group j's indices are qs[4j + l] with bits
    /// 4(l % 2)..+2 of qh byte 2j + l / 2 above them, the delta's sign bit 3 above those; its
    /// per-16 scales are 3-bit fields 3s of word j / 2, s = 2(j % 2) + half; value
    /// d·(2s + 1)·(g ± 1/8)) — [`row_iq1_s`] with a delta per 8 weights and a scale per 16
    /// ([`scale_pair`]).
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_iq1_m<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let mut acc = [_mm256_setzero_ps(); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 56);
                let sw = [
                    rd16(blk.add(48)),
                    rd16(blk.add(50)),
                    rd16(blk.add(52)),
                    rd16(blk.add(54)),
                ];
                let d_bits = (sw[0] >> 12)
                    | ((sw[1] >> 8) & 0x00F0)
                    | ((sw[2] >> 4) & 0x0F00)
                    | (sw[3] & 0xF000);
                let d = f16_bits(d_bits) * 0.125;
                let mut s8 = [0u8; 16];
                for (j, v) in s8.iter_mut().enumerate() {
                    *v = 2 * ((sw[j / 4] >> (3 * (j % 4))) & 7) as u8 + 1;
                }
                let eo = scales_even_odd::<true>(_mm_loadu_si128(s8.as_ptr() as *const __m128i));
                let mut ai = [_mm256_setzero_si256(); NT];
                for ib in 0..opaque::<NT>(8) {
                    let w = iq1m_w(blk, ib);
                    let uw = _mm256_abs_epi8(w);
                    let scv = scale_pair(eo, ib);
                    for (t, at) in ai.iter_mut().enumerate() {
                        let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * ib);
                        let x = _mm256_sign_epi8(_mm256_loadu_si256(ap as *const __m256i), w);
                        *at = _mm256_add_epi32(
                            *at,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(uw, x), scv),
                        );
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

    /// One row × NT tokens of an E2M1 format against 32-code activation blocks: NVFP4 as
    /// `Dtype::Nvfp4Raw` holds it (two 9-byte blocks of 16 a 32: 8 code bytes, element 2j in
    /// byte j's low nibble, then an E4M3 scale), type-40 NVFP4 (36-byte super-blocks of 64: four
    /// E4M3 scales, then four 8-byte runs whose low nibbles are a block's elements 0..7 and
    /// high nibbles 8..15) and MXFP4 (17-byte blocks of 32: 16 code bytes as NVFP4's, then an
    /// E8M0 scale). The codes go through a `pshufb` lookup of the codebook doubled to
    /// integers (`E2M1_X2_I8`, ≤ 12; the 2 into the scale), magnitudes into `maddubs`, signs
    /// onto the activation; NVFP4's two scales of a 32 ride one float vector (lanes 0..3 the
    /// first 16 weights' pair sums, 4..7 the last 16's).
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_e2m1<const NT: usize, const F: u8>(
        row: *const u8,
        a: &Q8Act,
        t0: usize,
    ) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let ones = _mm256_set1_epi16(1);
            let m4 = _mm_set1_epi8(0x0F);
            let lut = _mm_loadu_si128(crate::mxfp::E2M1_X2_I8.as_ptr() as *const __m128i);
            let mut acc = [_mm256_setzero_ps(); NT];
            for b in 0..nb {
                let (q, s0, s1) = match F {
                    FP4_NV => {
                        let blk = row.add(b * 18);
                        (
                            _mm_unpacklo_epi64(
                                _mm_loadl_epi64(blk as *const __m128i),
                                _mm_loadl_epi64(blk.add(9) as *const __m128i),
                            ),
                            E4M3_F32[*blk.add(8) as usize],
                            E4M3_F32[*blk.add(17) as usize],
                        )
                    }
                    FP4_NVG => {
                        let blk = row.add(b / 2 * 36);
                        let h = b % 2;
                        (
                            _mm_loadu_si128(blk.add(4 + 16 * h) as *const __m128i),
                            E4M3_F32[*blk.add(2 * h) as usize],
                            E4M3_F32[*blk.add(2 * h + 1) as usize],
                        )
                    }
                    _ => {
                        let blk = row.add(b * 17);
                        // 2^(e − 127): the float with that exponent field (0 / 0xFF aside)
                        let e = *blk.add(16);
                        let s = if e != 0 && e != 0xFF {
                            f32::from_bits((e as u32) << 23)
                        } else {
                            crate::mxfp::e8m0_to_f32(e)
                        };
                        (_mm_loadu_si128(blk as *const __m128i), s, s)
                    }
                };
                let lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m4));
                let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(q), m4));
                let w = if F == FP4_NVG {
                    _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi))
                } else {
                    _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi))
                };
                let uw = _mm256_abs_epi8(w);
                let sv = _mm256_setr_ps(
                    0.5 * s0,
                    0.5 * s0,
                    0.5 * s0,
                    0.5 * s0,
                    0.5 * s1,
                    0.5 * s1,
                    0.5 * s1,
                    0.5 * s1,
                );
                for t in 0..NT {
                    let tt = t0 + t;
                    let x = _mm256_sign_epi8(
                        _mm256_loadu_si256(a.qs.as_ptr().add(tt * k + b * QK) as *const __m256i),
                        w,
                    );
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, x), ones);
                    let s = _mm256_mul_ps(sv, _mm256_set1_ps(*a.d.get_unchecked(tt * nb + b)));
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

    /// One row × NT tokens of Q2_0 (GGUF type 42: 18-byte blocks of 64, f16 d and 16 bytes —
    /// weight j's 2-bit code in byte j / 4 at bits 2(j % 4); value d·(code − 1)) against
    /// 32-code activation blocks. The codes (0..3) go into `maddubs` unsigned, spread to
    /// element order by four shift / masks and two rounds of unpacks; the −1 comes off as the
    /// activation block's code sum, exact in int32.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_q2_0<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let ones = _mm256_set1_epi16(1);
            let m3 = _mm_set1_epi8(3);
            let mut acc = [_mm256_setzero_ps(); NT];
            for sb in 0..k / 64 {
                let blk = row.add(sb * 18);
                let dw = f16_bits(rd16(blk));
                let q = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let q0 = _mm_and_si128(q, m3);
                let q1 = _mm_and_si128(_mm_srli_epi16::<2>(q), m3);
                let q2 = _mm_and_si128(_mm_srli_epi16::<4>(q), m3);
                let q3 = _mm_and_si128(_mm_srli_epi16::<6>(q), m3);
                let (l01, l23) = (_mm_unpacklo_epi8(q0, q1), _mm_unpacklo_epi8(q2, q3));
                let (h01, h23) = (_mm_unpackhi_epi8(q0, q1), _mm_unpackhi_epi8(q2, q3));
                let ws = [
                    _mm256_set_m128i(_mm_unpackhi_epi16(l01, l23), _mm_unpacklo_epi16(l01, l23)),
                    _mm256_set_m128i(_mm_unpackhi_epi16(h01, h23), _mm_unpacklo_epi16(h01, h23)),
                ];
                for (h, &w) in ws.iter().enumerate() {
                    let b = 2 * sb + h;
                    for t in 0..NT {
                        let tt = t0 + t;
                        let x = _mm256_loadu_si256(
                            a.qs.as_ptr().add(tt * k + b * QK) as *const __m256i
                        );
                        let p = _mm256_sub_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), ones),
                            _mm256_setr_epi32(
                                *a.s32.get_unchecked(tt * nb + b),
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                            ),
                        );
                        let s = _mm256_set1_ps(dw * *a.d.get_unchecked(tt * nb + b));
                        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, acc[t]);
                    }
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = hsum_ps(acc[t]);
            }
            r
        }
    }

    /// An MA block's 64 codes ([`Fmt::Ma4`] etc., `B` bits) in element order as two 32-byte
    /// halves (elements 0..31, 32..63): unsigned, except MA8's, which come as the signed
    /// bytes q − 128 (`maddubs` takes 8-bit codes only unsigned against a signed operand, and
    /// 255 · 127 pairs would saturate its int16 sums). A 2-bit plane or a half's nibbles are
    /// one 16-byte broadcast load whose high lane is shifted by one plane, so a half is two
    /// ALU ops a 32 codes; a bit plane (MA3 / MA5) is spread a bit a byte by Q5_0's shuffle +
    /// compare.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn ma_halves<const B: u8>(blk: *const u8) -> [__m256i; 2] {
        unsafe {
            let bc = |o: usize| {
                _mm256_broadcastsi128_si256(_mm_loadu_si128(blk.add(o) as *const __m128i))
            };
            let m3 = _mm256_set1_epi8(3);
            let m4 = _mm256_set1_epi8(0x0F);
            let mut w = if B == 8 {
                let x80 = _mm256_set1_epi8(-128);
                [
                    _mm256_xor_si256(_mm256_loadu_si256(blk.add(4) as *const __m256i), x80),
                    _mm256_xor_si256(_mm256_loadu_si256(blk.add(36) as *const __m256i), x80),
                ]
            } else if B <= 3 {
                // lanes [P | P >> 2]: codes 0..15 | 16..31 in bits 0..1, 32..47 | 48..63 in 4..5
                let p = bc(4);
                let q = _mm256_blend_epi32::<0xF0>(p, _mm256_srli_epi16::<2>(p));
                [
                    _mm256_and_si256(q, m3),
                    _mm256_and_si256(_mm256_srli_epi16::<4>(q), m3),
                ]
            } else {
                // a half's bytes: low nibbles its codes 0..15, high nibbles 16..31
                let h = |o: usize| {
                    let n = bc(o);
                    _mm256_and_si256(_mm256_blend_epi32::<0xF0>(n, _mm256_srli_epi16::<4>(n)), m4)
                };
                [h(4), h(20)]
            };
            if B == 3 || B == 5 {
                let (o, v) = if B == 3 { (20, 4i8) } else { (36, 0x10) };
                let spread = _mm256_setr_epi8(
                    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3,
                    3, 3, 3, 3, 3, 3,
                );
                let bitm = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
                let val = _mm256_set1_epi8(v);
                for (hf, wh) in w.iter_mut().enumerate() {
                    let h32 = rd32(blk.add(o + 4 * hf));
                    let hb = _mm256_shuffle_epi8(_mm256_set1_epi32(h32 as i32), spread);
                    let set = _mm256_cmpeq_epi8(_mm256_and_si256(hb, bitm), bitm);
                    *wh = _mm256_or_si256(*wh, _mm256_and_si256(set, val));
                }
            }
            if B == 6 {
                // bits 4..5 of code j + 16t are bits 2t..2t+1 of byte j: shifted into place
                // per lane, then masked
                let p = bc(36);
                let m30 = _mm256_set1_epi8(0x30);
                let h0 = _mm256_blend_epi32::<0xF0>(
                    _mm256_slli_epi16::<4>(p),
                    _mm256_slli_epi16::<2>(p),
                );
                let h1 = _mm256_blend_epi32::<0xF0>(p, _mm256_srli_epi16::<2>(p));
                w[0] = _mm256_or_si256(w[0], _mm256_and_si256(h0, m30));
                w[1] = _mm256_or_si256(w[1], _mm256_and_si256(h1, m30));
            }
            w
        }
    }

    /// One row × NT tokens of an MLX affine format (`B` = 2, 3, 4, 5, 6, 8 code bits; 64-weight
    /// blocks of f16 s, f16 b, codes — w = s·q + b) against 32-code activation blocks: each
    /// 32-half is Q4_1's sum, `s·d_a·Σ q·x + b·d_a·Σx`, the bias one scalar FMA a half and
    /// token on the activation block's `d · Σcodes`. MA8's signed q − 128 take Q8_0's sign
    /// trick, its bias b + 128·s.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn row_ma<const NT: usize, const B: u8>(
        row: *const u8,
        a: &Q8Act,
        t0: usize,
    ) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let bb = super::ma_block_bytes(B);
            let ones = _mm256_set1_epi16(1);
            let mut acc = [_mm256_setzero_ps(); NT];
            let mut accm = [0f32; NT];
            for sb in 0..k / 64 {
                let blk = row.add(sb * bb);
                let s = f16_bits(rd16(blk));
                let mut mn = f16_bits(rd16(blk.add(2)));
                if B == 8 {
                    mn = s.mul_add(128.0, mn);
                }
                let w = ma_halves::<B>(blk);
                let wu = if B == 8 {
                    [_mm256_sign_epi8(w[0], w[0]), _mm256_sign_epi8(w[1], w[1])]
                } else {
                    w
                };
                for h in 0..2 {
                    let b = 2 * sb + h;
                    for t in 0..NT {
                        let tt = t0 + t;
                        let mut x = _mm256_loadu_si256(
                            a.qs.as_ptr().add(tt * k + b * QK) as *const __m256i
                        );
                        if B == 8 {
                            x = _mm256_sign_epi8(x, w[h]);
                        }
                        let p = _mm256_madd_epi16(_mm256_maddubs_epi16(wu[h], x), ones);
                        let i = tt * nb + b;
                        let sc = _mm256_set1_ps(s * *a.d.get_unchecked(i));
                        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), sc, acc[t]);
                        accm[t] += mn * *a.ds.get_unchecked(i);
                    }
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = hsum_ps(acc[t]) + accm[t];
            }
            r
        }
    }

    /// Four rows × NT tokens of a 32-weight format (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL —
    /// the [`row_q8_0`] / [`row_q4_0`] / [`row_l32`] block layouts), the rows' bytes
    /// interleaved as in [`rows4_q4_k`]: register j holds codes 8j..8j+7 of rows 0, 2 | 1, 3
    /// against one 8-byte activation broadcast, so each activation load and each scale
    /// conversion serves four rows and a block costs one int->float + one FMA for all four.
    /// The 4-/5-bit codes sum their four `maddubs` in int16 before one `madd` (|Σ| ≤ 4 · 2 ·
    /// 31 · 127 < 2^15); Q8_0 / IQ4_NL move the weight's sign onto the activation and `madd`
    /// each (one pair alone reaches 2 · 127²). A row's total is two int32 lanes, so the code
    /// offsets come off as half the one-row kernels' per-lane amounts.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn rows4_b32<const NT: usize, const F: u8>(
        row: *const u8,
        rb: usize,
        a: &Q8Act,
        t0: usize,
    ) -> [[f32; 4]; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let (bb, qo) = l32_layout(F);
            let five = F == L_Q50 || F == L_Q51;
            let has_min = F == L_Q41 || F == L_Q51;
            let nl = F == L_NL || F == L_MXG;
            let signed = F == L_Q80 || nl;
            let ones = _mm256_set1_epi16(1);
            let m4 = _mm256_set1_epi8(0x0F);
            let m10 = _mm256_set1_epi8(0x10);
            let bitm = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            let book = if F == L_MXG {
                crate::mxfp::E2M1_X2_I8.as_ptr()
            } else {
                crate::KVALUES_IQ4XS.as_ptr()
            };
            let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(book as *const __m128i));
            let lay = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
            let mut acc = [_mm256_setzero_ps(); NT];
            let pd = super::prefetch_dist();
            let mut pf = pd & !63;
            for b in 0..nb {
                if pd != 0 {
                    pf4(row, rb, &mut pf, b * bb + pd);
                }
                let b0 = row.add(b * bb);
                let (b1, b2, b3) = (b0.add(rb), b0.add(2 * rb), b0.add(3 * rb));
                // f16 fields of rows 0, 2, 1, 3 -> [x0 x0 x2 x2 | x1 x1 x3 x3]
                let h4 = |o: usize| {
                    let v = (rd16(b0.add(o)) as u64)
                        | (rd16(b2.add(o)) as u64) << 16
                        | (rd16(b1.add(o)) as u64) << 32
                        | (rd16(b3.add(o)) as u64) << 48;
                    _mm256_permutevar8x32_ps(
                        _mm256_castps128_ps256(_mm_cvtph_ps(_mm_set_epi64x(0, v as i64))),
                        lay,
                    )
                };
                let dv = if F == L_MXG {
                    // the E8M0 bytes: [s0 s0 s2 s2 | s1 s1 s3 s3]
                    let (s0, s1, s2, s3) = (
                        e8m0_half(*b0),
                        e8m0_half(*b1),
                        e8m0_half(*b2),
                        e8m0_half(*b3),
                    );
                    _mm256_setr_ps(s0, s0, s2, s2, s1, s1, s3, s3)
                } else {
                    h4(0)
                };
                // codes 8j..8j+7 of rows 0, 2 | 1, 3
                let mut w = [_mm256_setzero_si256(); 4];
                if F == L_Q80 {
                    let q0 = _mm256_loadu_si256(b0.add(qo) as *const __m256i);
                    let q1 = _mm256_loadu_si256(b1.add(qo) as *const __m256i);
                    let q2 = _mm256_loadu_si256(b2.add(qo) as *const __m256i);
                    let q3 = _mm256_loadu_si256(b3.add(qo) as *const __m256i);
                    let ta = _mm256_unpacklo_epi64(q0, q2);
                    let tb = _mm256_unpackhi_epi64(q0, q2);
                    let tc = _mm256_unpacklo_epi64(q1, q3);
                    let td = _mm256_unpackhi_epi64(q1, q3);
                    w = [
                        _mm256_permute2x128_si256::<0x20>(ta, tc),
                        _mm256_permute2x128_si256::<0x20>(tb, td),
                        _mm256_permute2x128_si256::<0x31>(ta, tc),
                        _mm256_permute2x128_si256::<0x31>(tb, td),
                    ];
                } else {
                    // nibble bytes 0..7 hold codes 0..7 (low) and 16..23 (high), 8..15 the rest
                    let qa = _mm256_set_m128i(
                        _mm_loadu_si128(b1.add(qo) as *const __m128i),
                        _mm_loadu_si128(b0.add(qo) as *const __m128i),
                    );
                    let qb = _mm256_set_m128i(
                        _mm_loadu_si128(b3.add(qo) as *const __m128i),
                        _mm_loadu_si128(b2.add(qo) as *const __m128i),
                    );
                    let l = _mm256_unpacklo_epi64(qa, qb);
                    let h = _mm256_unpackhi_epi64(qa, qb);
                    w[0] = _mm256_and_si256(l, m4);
                    w[1] = _mm256_and_si256(h, m4);
                    w[2] = _mm256_and_si256(_mm256_srli_epi16::<4>(l), m4);
                    w[3] = _mm256_and_si256(_mm256_srli_epi16::<4>(h), m4);
                    if five {
                        // code e of a row takes bit e of its qh: byte j of qh to every byte
                        // of register j's row lane, tested against each byte's own bit
                        let qh = _mm256_setr_epi64x(
                            rd32(b0.add(qo - 4)) as i64,
                            rd32(b2.add(qo - 4)) as i64,
                            rd32(b1.add(qo - 4)) as i64,
                            rd32(b3.add(qo - 4)) as i64,
                        );
                        for (j, wj) in w.iter_mut().enumerate() {
                            let jb = j as i8;
                            let idx = _mm256_setr_epi8(
                                jb,
                                jb,
                                jb,
                                jb,
                                jb,
                                jb,
                                jb,
                                jb,
                                8 + jb,
                                8 + jb,
                                8 + jb,
                                8 + jb,
                                8 + jb,
                                8 + jb,
                                8 + jb,
                                8 + jb,
                                jb,
                                jb,
                                jb,
                                jb,
                                jb,
                                jb,
                                jb,
                                jb,
                                8 + jb,
                                8 + jb,
                                8 + jb,
                                8 + jb,
                                8 + jb,
                                8 + jb,
                                8 + jb,
                                8 + jb,
                            );
                            let hb = _mm256_shuffle_epi8(qh, idx);
                            let set = _mm256_cmpeq_epi8(_mm256_and_si256(hb, bitm), bitm);
                            *wj = _mm256_or_si256(*wj, _mm256_and_si256(set, m10));
                        }
                    }
                    if nl {
                        for wj in w.iter_mut() {
                            *wj = _mm256_shuffle_epi8(lut, *wj);
                        }
                    }
                }
                // signed codes: |w| into maddubs, the sign onto the activation
                let mut wu = w;
                if signed {
                    for (u, wj) in wu.iter_mut().zip(&w) {
                        *u = _mm256_sign_epi8(*wj, *wj);
                    }
                }
                // a minimum: one lane a row, [m0 0 m2 0 | m1 0 m3 0]
                let mv = if has_min {
                    _mm256_blend_ps::<0b1010_1010>(h4(2), _mm256_setzero_ps())
                } else {
                    _mm256_setzero_ps()
                };
                for t in 0..NT {
                    let tt = t0 + t;
                    let xp = a.qs.as_ptr().add(tt * k + b * QK) as *const i64;
                    let x = |j: usize| _mm256_set1_epi64x(std::ptr::read_unaligned(xp.add(j)));
                    let mut p = if signed {
                        let pj = |j: usize| {
                            _mm256_madd_epi16(
                                _mm256_maddubs_epi16(wu[j], _mm256_sign_epi8(x(j), w[j])),
                                ones,
                            )
                        };
                        _mm256_add_epi32(
                            _mm256_add_epi32(pj(0), pj(1)),
                            _mm256_add_epi32(pj(2), pj(3)),
                        )
                    } else {
                        let s16 = _mm256_add_epi16(
                            _mm256_add_epi16(
                                _mm256_maddubs_epi16(w[0], x(0)),
                                _mm256_maddubs_epi16(w[1], x(1)),
                            ),
                            _mm256_add_epi16(
                                _mm256_maddubs_epi16(w[2], x(2)),
                                _mm256_maddubs_epi16(w[3], x(3)),
                            ),
                        );
                        _mm256_madd_epi16(s16, ones)
                    };
                    let i = tt * nb + b;
                    if F == L_Q40 {
                        p = _mm256_sub_epi32(p, _mm256_set1_epi32(4 * *a.s32.get_unchecked(i)));
                    } else if F == L_Q50 {
                        p = _mm256_sub_epi32(p, _mm256_set1_epi32(8 * *a.s32.get_unchecked(i)));
                    }
                    let da = _mm256_set1_ps(*a.d.get_unchecked(i));
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(dv, da), acc[t]);
                    if has_min {
                        acc[t] =
                            _mm256_fmadd_ps(mv, _mm256_set1_ps(*a.ds.get_unchecked(i)), acc[t]);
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

    /// Four rows × NT tokens of an MLX affine format ([`row_ma`]'s blocks) in
    /// [`rows4_b32`]'s register layout: register j of a 32-half holds its codes 8j..8j+7 of
    /// rows 0, 2 | 1, 3 against one 8-byte activation broadcast, the four rows' s and b
    /// converted once a 64-block (both halves share them). The planes decode straight into
    /// that layout — a row's 16 plane bytes as [bytes 0..7 of rows 0, 2 | 1, 3] and bytes
    /// 8..15 likewise, each code plane one shift + mask of those — and a bit plane by one
    /// shuffle + compare a register. int16 headroom: four `maddubs` of codes ≤ 31 sum below
    /// 2^15 (4 · 2 · 31 · 127), two of MA6's ≤ 63 (2 · 2 · 63 · 127); MA8's signed q − 128
    /// take one `madd` each (one pair reaches 2 · 128 · 127).
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn rows4_ma<const NT: usize, const B: u8>(
        row: *const u8,
        rb: usize,
        a: &Q8Act,
        t0: usize,
    ) -> [[f32; 4]; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let bb = super::ma_block_bytes(B);
            let ones = _mm256_set1_epi16(1);
            let m3 = _mm256_set1_epi8(3);
            let m4 = _mm256_set1_epi8(0x0F);
            let m30 = _mm256_set1_epi8(0x30);
            let bitm = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            let lay = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
            let and = |v: __m256i, m: __m256i| _mm256_and_si256(v, m);
            let mut acc = [_mm256_setzero_ps(); NT];
            let pd = super::prefetch_dist();
            let mut pf = pd & !63;
            for sb in 0..k / 64 {
                if pd != 0 {
                    pf4(row, rb, &mut pf, sb * bb + pd);
                }
                let b0 = row.add(sb * bb);
                let (b1, b2, b3) = (b0.add(rb), b0.add(2 * rb), b0.add(3 * rb));
                // f16 fields of rows 0, 2, 1, 3 -> [x0 x0 x2 x2 | x1 x1 x3 x3]
                let h4 = |o: usize| {
                    let v = (rd16(b0.add(o)) as u64)
                        | (rd16(b2.add(o)) as u64) << 16
                        | (rd16(b1.add(o)) as u64) << 32
                        | (rd16(b3.add(o)) as u64) << 48;
                    _mm256_permutevar8x32_ps(
                        _mm256_castps128_ps256(_mm_cvtph_ps(_mm_set_epi64x(0, v as i64))),
                        lay,
                    )
                };
                let dv = h4(0);
                let bv = if B == 8 {
                    _mm256_fmadd_ps(dv, _mm256_set1_ps(128.0), h4(2))
                } else {
                    h4(2)
                };
                // the bias: one lane a row, [b0 0 b2 0 | b1 0 b3 0]
                let mv = _mm256_blend_ps::<0b1010_1010>(bv, _mm256_setzero_ps());
                // 16 bytes at `o` of each row: (bytes 0..7, bytes 8..15) of [rows 0, 2 | 1, 3]
                let pair = |o: usize| {
                    let qa = _mm256_set_m128i(
                        _mm_loadu_si128(b1.add(o) as *const __m128i),
                        _mm_loadu_si128(b0.add(o) as *const __m128i),
                    );
                    let qb = _mm256_set_m128i(
                        _mm_loadu_si128(b3.add(o) as *const __m128i),
                        _mm_loadu_si128(b2.add(o) as *const __m128i),
                    );
                    (_mm256_unpacklo_epi64(qa, qb), _mm256_unpackhi_epi64(qa, qb))
                };
                let mut w = [[_mm256_setzero_si256(); 4]; 2];
                if B <= 3 {
                    // byte j holds codes j, j + 16, j + 32, j + 48
                    let (l, h) = pair(4);
                    w[0] = [
                        and(l, m3),
                        and(h, m3),
                        and(_mm256_srli_epi16::<2>(l), m3),
                        and(_mm256_srli_epi16::<2>(h), m3),
                    ];
                    w[1] = [
                        and(_mm256_srli_epi16::<4>(l), m3),
                        and(_mm256_srli_epi16::<4>(h), m3),
                        and(_mm256_srli_epi16::<6>(l), m3),
                        and(_mm256_srli_epi16::<6>(h), m3),
                    ];
                } else if B == 8 {
                    let x80 = _mm256_set1_epi8(-128);
                    for (hf, wh) in w.iter_mut().enumerate() {
                        let o = 4 + 32 * hf;
                        let q0 = _mm256_loadu_si256(b0.add(o) as *const __m256i);
                        let q1 = _mm256_loadu_si256(b1.add(o) as *const __m256i);
                        let q2 = _mm256_loadu_si256(b2.add(o) as *const __m256i);
                        let q3 = _mm256_loadu_si256(b3.add(o) as *const __m256i);
                        let ta = _mm256_unpacklo_epi64(q0, q2);
                        let tb = _mm256_unpackhi_epi64(q0, q2);
                        let tc = _mm256_unpacklo_epi64(q1, q3);
                        let td = _mm256_unpackhi_epi64(q1, q3);
                        *wh = [
                            _mm256_xor_si256(_mm256_permute2x128_si256::<0x20>(ta, tc), x80),
                            _mm256_xor_si256(_mm256_permute2x128_si256::<0x20>(tb, td), x80),
                            _mm256_xor_si256(_mm256_permute2x128_si256::<0x31>(ta, tc), x80),
                            _mm256_xor_si256(_mm256_permute2x128_si256::<0x31>(tb, td), x80),
                        ];
                    }
                } else {
                    // a half's byte j: its code j (low nibble) and j + 16 (high)
                    for (hf, wh) in w.iter_mut().enumerate() {
                        let (l, h) = pair(4 + 16 * hf);
                        *wh = [
                            and(l, m4),
                            and(h, m4),
                            and(_mm256_srli_epi16::<4>(l), m4),
                            and(_mm256_srli_epi16::<4>(h), m4),
                        ];
                    }
                }
                if B == 3 || B == 5 {
                    // code 32·hf + 8j + i takes bit i of byte 4·hf + j of its row's plane
                    let (o, v) = if B == 3 { (20, 4i8) } else { (36, 0x10) };
                    let rd64 = |p: *const u8| std::ptr::read_unaligned(p.add(o) as *const i64);
                    let qh = _mm256_setr_epi64x(rd64(b0), rd64(b2), rd64(b1), rd64(b3));
                    let val = _mm256_set1_epi8(v);
                    for (hf, wh) in w.iter_mut().enumerate() {
                        for (j, wj) in wh.iter_mut().enumerate() {
                            let jb = (4 * hf + j) as i8;
                            let lo = _mm_set_epi64x(
                                (8 + jb) as u8 as i64 * 0x0101_0101_0101_0101,
                                jb as u8 as i64 * 0x0101_0101_0101_0101,
                            );
                            let hb = _mm256_shuffle_epi8(qh, _mm256_set_m128i(lo, lo));
                            let set = _mm256_cmpeq_epi8(_mm256_and_si256(hb, bitm), bitm);
                            *wj = _mm256_or_si256(*wj, _mm256_and_si256(set, val));
                        }
                    }
                }
                if B == 6 {
                    // bits 4..5 of code j + 16t: bits 2t..2t+1 of plane byte j
                    let (l, h) = pair(36);
                    let hi = [
                        [
                            _mm256_slli_epi16::<4>(l),
                            _mm256_slli_epi16::<4>(h),
                            _mm256_slli_epi16::<2>(l),
                            _mm256_slli_epi16::<2>(h),
                        ],
                        [l, h, _mm256_srli_epi16::<2>(l), _mm256_srli_epi16::<2>(h)],
                    ];
                    for (wh, hh) in w.iter_mut().zip(&hi) {
                        for (wj, &v) in wh.iter_mut().zip(hh) {
                            *wj = _mm256_or_si256(*wj, and(v, m30));
                        }
                    }
                }
                let mut wu = w;
                if B == 8 {
                    for (uh, wh) in wu.iter_mut().zip(&w) {
                        for (u, &wj) in uh.iter_mut().zip(wh) {
                            *u = _mm256_sign_epi8(wj, wj);
                        }
                    }
                }
                for hf in 0..2 {
                    let b = 2 * sb + hf;
                    let (wh, uh) = (&w[hf], &wu[hf]);
                    for t in 0..NT {
                        let tt = t0 + t;
                        let xp = a.qs.as_ptr().add(tt * k + b * QK) as *const i64;
                        let x = |j: usize| _mm256_set1_epi64x(std::ptr::read_unaligned(xp.add(j)));
                        let mb = |j: usize| _mm256_maddubs_epi16(uh[j], x(j));
                        let p = if B == 8 {
                            let pj = |j: usize| {
                                _mm256_madd_epi16(
                                    _mm256_maddubs_epi16(uh[j], _mm256_sign_epi8(x(j), wh[j])),
                                    ones,
                                )
                            };
                            _mm256_add_epi32(
                                _mm256_add_epi32(pj(0), pj(1)),
                                _mm256_add_epi32(pj(2), pj(3)),
                            )
                        } else if B == 6 {
                            _mm256_add_epi32(
                                _mm256_madd_epi16(_mm256_add_epi16(mb(0), mb(1)), ones),
                                _mm256_madd_epi16(_mm256_add_epi16(mb(2), mb(3)), ones),
                            )
                        } else {
                            let s16 = _mm256_add_epi16(
                                _mm256_add_epi16(mb(0), mb(1)),
                                _mm256_add_epi16(mb(2), mb(3)),
                            );
                            _mm256_madd_epi16(s16, ones)
                        };
                        let i = tt * nb + b;
                        let da = _mm256_set1_ps(*a.d.get_unchecked(i));
                        acc[t] =
                            _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(dv, da), acc[t]);
                        acc[t] =
                            _mm256_fmadd_ps(mv, _mm256_set1_ps(*a.ds.get_unchecked(i)), acc[t]);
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

    /// Whether [`rows4_tile`] has a kernel for `fmt` (else rows run one at a time).
    pub(super) fn rows4_ok(fmt: Fmt) -> bool {
        matches!(
            fmt,
            Fmt::Q4K
                | Fmt::Q5K
                | Fmt::Q8_0
                | Fmt::Q4_0
                | Fmt::Q4_1
                | Fmt::Q5_0
                | Fmt::Q5_1
                | Fmt::IQ4NL
                | Fmt::Mxfp4G
                | Fmt::Ma2
                | Fmt::Ma3
                | Fmt::Ma4
                | Fmt::Ma5
                | Fmt::Ma6
                | Fmt::Ma8
        ) && super::rows4_env()
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn rows4_tile<const NT: usize>(
        fmt: Fmt,
        row: *const u8,
        rb: usize,
        a: &Q8Act,
        t0: usize,
    ) -> [[f32; 4]; NT] {
        unsafe {
            match fmt {
                Fmt::Q4K => rows4_q4_k::<NT, false>(row, rb, a, t0),
                Fmt::Q5K => rows4_q4_k::<NT, true>(row, rb, a, t0),
                Fmt::Q8_0 => rows4_b32::<NT, L_Q80>(row, rb, a, t0),
                Fmt::Q4_0 => rows4_b32::<NT, L_Q40>(row, rb, a, t0),
                Fmt::Q4_1 => rows4_b32::<NT, L_Q41>(row, rb, a, t0),
                Fmt::Q5_0 => rows4_b32::<NT, L_Q50>(row, rb, a, t0),
                Fmt::Q5_1 => rows4_b32::<NT, L_Q51>(row, rb, a, t0),
                Fmt::IQ4NL => rows4_b32::<NT, L_NL>(row, rb, a, t0),
                Fmt::Mxfp4G => rows4_b32::<NT, L_MXG>(row, rb, a, t0),
                Fmt::Ma2 => rows4_ma::<NT, 2>(row, rb, a, t0),
                Fmt::Ma3 => rows4_ma::<NT, 3>(row, rb, a, t0),
                Fmt::Ma4 => rows4_ma::<NT, 4>(row, rb, a, t0),
                Fmt::Ma5 => rows4_ma::<NT, 5>(row, rb, a, t0),
                Fmt::Ma6 => rows4_ma::<NT, 6>(row, rb, a, t0),
                Fmt::Ma8 => rows4_ma::<NT, 8>(row, rb, a, t0),
                _ => unreachable!("rows4_ok gates the formats"),
            }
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
                Fmt::Q5K => row_q5_k::<NT>(row, a, t0),
                Fmt::Q6K => row_q6_k::<NT>(row, a, t0),
                Fmt::Q4_1 => row_l32::<NT, L_Q41>(row, a, t0),
                Fmt::Q5_0 => row_l32::<NT, L_Q50>(row, a, t0),
                Fmt::Q5_1 => row_l32::<NT, L_Q51>(row, a, t0),
                Fmt::IQ4NL => row_l32::<NT, L_NL>(row, a, t0),
                Fmt::IQ4XS => row_iq4_xs::<NT>(row, a, t0),
                Fmt::Q3K => row_q3_k::<NT>(row, a, t0),
                Fmt::Q2K => row_q2_k::<NT>(row, a, t0),
                Fmt::IQ3S => row_iq3_s::<NT>(row, a, t0),
                Fmt::IQ3XXS => row_iq_grid::<NT, IQ_3XXS>(row, a, t0),
                Fmt::IQ2XXS => row_iq_grid::<NT, IQ_2XXS>(row, a, t0),
                Fmt::IQ2XS => row_iq_grid::<NT, IQ_2XS>(row, a, t0),
                Fmt::IQ2S => row_iq_grid::<NT, IQ_2S>(row, a, t0),
                Fmt::IQ1S => row_iq1_s::<NT>(row, a, t0),
                Fmt::IQ1M => row_iq1_m::<NT>(row, a, t0),
                Fmt::Nvfp4 => row_e2m1::<NT, FP4_NV>(row, a, t0),
                Fmt::Nvfp4G => row_e2m1::<NT, FP4_NVG>(row, a, t0),
                Fmt::Mxfp4 => row_e2m1::<NT, FP4_MX>(row, a, t0),
                Fmt::Mxfp4G => row_l32::<NT, L_MXG>(row, a, t0),
                Fmt::Q2_0 => row_q2_0::<NT>(row, a, t0),
                Fmt::Ma2 => row_ma::<NT, 2>(row, a, t0),
                Fmt::Ma3 => row_ma::<NT, 3>(row, a, t0),
                Fmt::Ma4 => row_ma::<NT, 4>(row, a, t0),
                Fmt::Ma5 => row_ma::<NT, 5>(row, a, t0),
                Fmt::Ma6 => row_ma::<NT, 6>(row, a, t0),
                Fmt::Ma8 => row_ma::<NT, 8>(row, a, t0),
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
    use super::{
        e8m0_half, iq4xs_scales, l32_layout, l32_ma, l32_unit, q3k_scales, q4k_scales, rd16, rd32,
        Fmt, Q8Act, E4M3_F32, FP4_MX, FP4_NV, FP4_NVG, IQ_2S, IQ_2XS, IQ_2XXS, IQ_3XXS, KSIGN_PM1,
        L_MA2, L_MA3, L_MA4, L_MA5, L_MA6, L_MA8, L_MXG, L_NL, L_Q40, L_Q41, L_Q50, L_Q51, L_Q80,
        QK,
    };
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

    /// Each 16 codes' sum of `len` (a multiple of 16) codes at `q` into `s16`; their total.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn sums16_simd(q: *const i8, len: usize, s16: *mut i16) -> i32 {
        unsafe {
            let mut tot = 0i32;
            let mut i = 0;
            while i < len {
                let s = vaddlvq_s8(vld1q_s8(q.add(i)));
                *s16.add(i / 16) = s;
                tot += s as i32;
                i += 16;
            }
            tot
        }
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

    /// The 32 fifth bits of a Q5_0 / Q5_1 block (`qh`, bit j = element j) as two byte
    /// vectors to `vtst` against `0x8040_2010_0804_0201`: bytes 0, 1 of `qh` each repeated 8
    /// times (elements 0..15), then bytes 2, 3 (16..31). One move into a vector register and
    /// two table lookups — four `dup`s from general registers cost Q5_0 ~15% a block.
    #[inline(always)]
    unsafe fn qh_spread(qh: u32) -> (uint8x16_t, uint8x16_t) {
        const LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        const HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
        unsafe {
            let v = vreinterpretq_u8_u32(vdupq_n_u32(qh));
            (
                vqtbl1q_u8(v, vld1q_u8(LO.as_ptr())),
                vqtbl1q_u8(v, vld1q_u8(HI.as_ptr())),
            )
        }
    }

    /// Four f16 bit patterns -> f32 (`fcvtl`: base Armv8 NEON, no FP16 extension).
    #[inline(always)]
    unsafe fn f16x4_f32(h: uint16x4_t) -> float32x4_t {
        let r: float32x4_t;
        unsafe {
            asm!(
                "fcvtl {o:v}.4s, {i:v}.4h",
                i = in(vreg) h,
                o = lateout(vreg) r,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        r
    }

    /// The f16 at byte `off` of each of the four blocks, as f32.
    #[inline(always)]
    unsafe fn f16_at4(p: &[*const u8; 4], off: usize) -> float32x4_t {
        unsafe {
            let mut h = vdup_n_u16(0);
            h = vset_lane_u16::<0>(rd16(p[0].add(off)), h);
            h = vset_lane_u16::<1>(rd16(p[1].add(off)), h);
            h = vset_lane_u16::<2>(rd16(p[2].add(off)), h);
            h = vset_lane_u16::<3>(rd16(p[3].add(off)), h);
            f16x4_f32(h)
        }
    }

    /// The 32-weight formats' constant vectors (built once a call).
    struct B32c {
        m3: uint8x16_t,
        m4: uint8x16_t,
        m04: uint8x16_t,
        m10: uint8x16_t,
        m30: uint8x16_t,
        x80: uint8x16_t,
        v8: int8x16_t,
        v16: int8x16_t,
        bitm: uint8x16_t,
        lut: int8x16_t,
    }

    #[inline(always)]
    unsafe fn b32c<const F: u8>() -> B32c {
        unsafe {
            B32c {
                m3: vdupq_n_u8(0x03),
                m4: vdupq_n_u8(0x0F),
                m04: vdupq_n_u8(0x04),
                m10: vdupq_n_u8(0x10),
                m30: vdupq_n_u8(0x30),
                x80: vdupq_n_u8(0x80),
                v8: vdupq_n_s8(8),
                v16: vdupq_n_s8(16),
                bitm: vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201)),
                lut: vld1q_s8(if F == L_MXG {
                    crate::mxfp::E2M1_X2_I8.as_ptr()
                } else {
                    crate::KVALUES_IQ4XS.as_ptr()
                }),
            }
        }
    }

    /// One block's 32 signed codes of a 32-weight format (`F`, an `L_*` layout — the x86
    /// kernels' layout notes apply): Q8_0's bytes as they are; the nibbles, the fifth bits
    /// tested out of qh (`cmtst`), Q4_0's −8 / Q5_0's −16 into the codes, IQ4_NL's / MXFP4's
    /// codebook one table lookup; Q4_1 / Q5_1 unsigned (their minimum is a term of its own).
    #[inline(always)]
    unsafe fn b32_codes<const F: u8>(blk: *const u8, c: &B32c) -> [int8x16_t; 2] {
        unsafe {
            if F == L_Q80 {
                return [
                    vld1q_s8(blk.add(2) as *const i8),
                    vld1q_s8(blk.add(18) as *const i8),
                ];
            }
            let qo = l32_layout(F).1;
            let q = vld1q_u8(blk.add(qo));
            let mut lo = vandq_u8(q, c.m4);
            let mut hi = vshrq_n_u8::<4>(q);
            if F == L_Q50 || F == L_Q51 {
                let (hl, hh) = qh_spread(rd32(blk.add(qo - 4)));
                lo = vorrq_u8(lo, vandq_u8(vtstq_u8(hl, c.bitm), c.m10));
                hi = vorrq_u8(hi, vandq_u8(vtstq_u8(hh, c.bitm), c.m10));
            }
            if F == L_NL || F == L_MXG {
                [vqtbl1q_s8(c.lut, lo), vqtbl1q_s8(c.lut, hi)]
            } else if F == L_Q50 {
                [
                    vsubq_s8(vreinterpretq_s8_u8(lo), c.v16),
                    vsubq_s8(vreinterpretq_s8_u8(hi), c.v16),
                ]
            } else if F == L_Q40 {
                [
                    vsubq_s8(vreinterpretq_s8_u8(lo), c.v8),
                    vsubq_s8(vreinterpretq_s8_u8(hi), c.v8),
                ]
            } else {
                [vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(hi)]
            }
        }
    }

    /// Both 32-weight halves of an MLX affine block (`F` an `L_MA*` kind) as int8 codes:
    /// `[half][elements 0..15, 16..31]`. The 2-bit plane (MA2 / MA3, and MA6's bits 4..5)
    /// holds element `j + 16t` in bits `2t..2t + 1` of byte j, so one load and three shifts
    /// give all four 16-element groups; the nibbles (MA4 / MA5 / MA6) are Q4_1's, one 16
    /// bytes a half; MA3's / MA5's extra bit comes a half from one 32-bit word, spread as
    /// Q5_0's fifth bits; MA8's bytes XOR 0x80 (signed: its minimum carries the 128 s).
    /// Codes stay unsigned otherwise (<= 63): `s · q + b`, the `b` a minimum term.
    #[inline(always)]
    unsafe fn ma_codes<const F: u8>(blk: *const u8, c: &B32c) -> [[int8x16_t; 2]; 2] {
        unsafe {
            let s8 = |v: uint8x16_t| vreinterpretq_s8_u8(v);
            if F == L_MA8 {
                let q: [int8x16_t; 4] =
                    std::array::from_fn(|i| s8(veorq_u8(vld1q_u8(blk.add(4 + 16 * i)), c.x80)));
                return [[q[0], q[1]], [q[2], q[3]]];
            }
            let mut v: [uint8x16_t; 4];
            if F == L_MA2 || F == L_MA3 {
                let p = vld1q_u8(blk.add(4));
                v = [
                    vandq_u8(p, c.m3),
                    vandq_u8(vshrq_n_u8::<2>(p), c.m3),
                    vandq_u8(vshrq_n_u8::<4>(p), c.m3),
                    vshrq_n_u8::<6>(p),
                ];
            } else {
                let n0 = vld1q_u8(blk.add(4));
                let n1 = vld1q_u8(blk.add(20));
                v = [
                    vandq_u8(n0, c.m4),
                    vshrq_n_u8::<4>(n0),
                    vandq_u8(n1, c.m4),
                    vshrq_n_u8::<4>(n1),
                ];
            }
            if F == L_MA3 || F == L_MA5 {
                let (ho, bit) = if F == L_MA3 { (20, c.m04) } else { (36, c.m10) };
                for h in 0..2 {
                    let (hl, hh) = qh_spread(rd32(blk.add(ho + 4 * h)));
                    v[2 * h] = vorrq_u8(v[2 * h], vandq_u8(vtstq_u8(hl, c.bitm), bit));
                    v[2 * h + 1] = vorrq_u8(v[2 * h + 1], vandq_u8(vtstq_u8(hh, c.bitm), bit));
                }
            }
            if F == L_MA6 {
                // bits 4..5 of group t are bits 2t..2t + 1 of the plane
                let p = vld1q_u8(blk.add(36));
                v[0] = vorrq_u8(v[0], vandq_u8(vshlq_n_u8::<4>(p), c.m30));
                v[1] = vorrq_u8(v[1], vandq_u8(vshlq_n_u8::<2>(p), c.m30));
                v[2] = vorrq_u8(v[2], vandq_u8(p, c.m30));
                v[3] = vorrq_u8(v[3], vandq_u8(vshrq_n_u8::<2>(p), c.m30));
            }
            [[s8(v[0]), s8(v[1])], [s8(v[2]), s8(v[3])]]
        }
    }

    /// [`ma_codes`] for a runtime kind (the packed GEMM's panel packer).
    #[inline(always)]
    pub(super) unsafe fn ma_codes_rt(kind: u8, blk: *const u8) -> [[int8x16_t; 2]; 2] {
        unsafe {
            // the codebook vector is never read by the MLX affine kinds
            let c = b32c::<L_MA4>();
            match kind {
                L_MA2 => ma_codes::<L_MA2>(blk, &c),
                L_MA3 => ma_codes::<L_MA3>(blk, &c),
                L_MA4 => ma_codes::<L_MA4>(blk, &c),
                L_MA5 => ma_codes::<L_MA5>(blk, &c),
                L_MA6 => ma_codes::<L_MA6>(blk, &c),
                _ => ma_codes::<L_MA8>(blk, &c),
            }
        }
    }

    /// A block's weight scale (MXFP4: the E8M0 byte, halved for the doubled codebook).
    #[inline(always)]
    unsafe fn b32_scale<const F: u8>(blk: *const u8) -> f32 {
        unsafe {
            if F == L_MXG {
                e8m0_half(*blk)
            } else {
                f16_bits(rd16(blk))
            }
        }
    }

    /// The scales of the blocks at `p` as one vector.
    #[inline(always)]
    unsafe fn b32_scale4<const F: u8>(p: &[*const u8; 4]) -> float32x4_t {
        unsafe {
            if F == L_MXG {
                let e = [
                    e8m0_half(*p[0]),
                    e8m0_half(*p[1]),
                    e8m0_half(*p[2]),
                    e8m0_half(*p[3]),
                ];
                vld1q_f32(e.as_ptr())
            } else {
                f16_at4(p, 0)
            }
        }
    }

    /// One row × NT tokens of a 32-weight format (`F`: an `L_*` layout — Q8_0, Q4_0, Q4_1,
    /// Q5_0, Q5_1, IQ4_NL, type-39 MXFP4), FOUR BLOCKS a step: their integer dots summed whole
    /// (exact) into one vector by pairwise adds, the four weight scales loaded into one and
    /// widened by one `fcvtl`, the activation's four scales one load — one int-to-float,
    /// multiply and FMA a token for 128 weights (Q4_1 / Q5_1: one more for the minimums).
    /// A block at a time that was, every 32 weights, a scalar scale load, its move into a
    /// vector register and convert, an int-to-float and an FMA: one M4 P-core, 2560 x 2560
    /// from cache, Q8_0 ran 15.6 G weights/s — 16.5 GB/s, compute-bound on every core in a
    /// decode. The row stays one sequential stream (see [`rows4_ok`]). Blocks past the last
    /// whole four go one at a time. The MLX affine kinds run each 64-weight block as its two
    /// 32-weight halves (two blocks a step), the codes of both halves decoded at once.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_b32<const NT: usize, const F: u8>(
        row: *const u8,
        a: &Q8Act,
        t0: usize,
    ) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let bb = l32_layout(F).0;
            let ma = l32_ma(F);
            let has_min = F == L_Q41 || F == L_Q51 || ma;
            let c = b32c::<F>();
            let mut acc = [vdupq_n_f32(0.0); NT];
            let mut accm = [vdupq_n_f32(0.0); NT];
            let nb4 = nb / 4 * 4;
            let mut b = 0;
            while b < nb4 {
                let p = if ma {
                    let b0 = row.add(b / 2 * bb);
                    [b0, b0, b0.add(bb), b0.add(bb)]
                } else {
                    [
                        row.add(b * bb),
                        row.add((b + 1) * bb),
                        row.add((b + 2) * bb),
                        row.add((b + 3) * bb),
                    ]
                };
                let dw = b32_scale4::<F>(&p);
                let mut mn = if has_min {
                    f16_at4(&p, 2)
                } else {
                    vdupq_n_f32(0.0)
                };
                if F == L_MA8 {
                    mn = vfmaq_n_f32(mn, dw, 128.0);
                }
                let w = if ma {
                    let w0 = ma_codes::<F>(p[0], &c);
                    let w1 = ma_codes::<F>(p[2], &c);
                    [w0[0], w0[1], w1[0], w1[1]]
                } else {
                    [
                        b32_codes::<F>(p[0], &c),
                        b32_codes::<F>(p[1], &c),
                        b32_codes::<F>(p[2], &c),
                        b32_codes::<F>(p[3], &c),
                    ]
                };
                for t in 0..NT {
                    let tt = t0 + t;
                    let ap = a.qs.as_ptr().add(tt * k + b * QK);
                    let mut s = [vdupq_n_s32(0); 4];
                    for (j, (sj, wj)) in s.iter_mut().zip(&w).enumerate() {
                        let x = ap.add(32 * j);
                        *sj = sdot!(
                            sdot!(vdupq_n_s32(0), wj[0], vld1q_s8(x)),
                            wj[1],
                            vld1q_s8(x.add(16))
                        );
                    }
                    let tot = vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]));
                    let da = vld1q_f32(a.d.as_ptr().add(tt * nb + b));
                    acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(tot), vmulq_f32(dw, da));
                    if has_min {
                        let ds = vld1q_f32(a.ds.as_ptr().add(tt * nb + b));
                        accm[t] = vfmaq_f32(accm[t], mn, ds);
                    }
                }
                b += 4;
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = vaddvq_f32(vaddq_f32(acc[t], accm[t]));
            }
            while b < nb {
                let (blk, h) = l32_unit(F, row, b);
                let dw = b32_scale::<F>(blk);
                let mut mn = if has_min {
                    f16_bits(rd16(blk.add(2)))
                } else {
                    0.0
                };
                if F == L_MA8 {
                    mn += 128.0 * dw;
                }
                let w = if ma {
                    ma_codes::<F>(blk, &c)[h]
                } else {
                    b32_codes::<F>(blk, &c)
                };
                for t in 0..NT {
                    let tt = t0 + t;
                    let ap = a.qs.as_ptr().add(tt * k + b * QK);
                    let p = sdot!(vdupq_n_s32(0), w[0], vld1q_s8(ap));
                    let p = sdot!(p, w[1], vld1q_s8(ap.add(16)));
                    r[t] += vaddvq_s32(p) as f32 * (dw * *a.d.get_unchecked(tt * nb + b));
                    if has_min {
                        r[t] += mn * *a.ds.get_unchecked(tt * nb + b);
                    }
                }
                b += 1;
            }
            r
        }
    }

    /// One row × NT tokens of IQ4_XS (the x86 kernel's layout notes apply): the codebook a
    /// table lookup, each sub-block's two `sdot` sums times its signed scale in integer.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_iq4_xs<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m4 = vdupq_n_u8(0x0F);
            let lut = vld1q_s8(crate::KVALUES_IQ4XS.as_ptr());
            let mut acc = [vdupq_n_f32(0.0); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 136);
                let d = f16_bits(rd16(blk));
                let ls = iq4xs_scales(blk);
                let mut ai = [vdupq_n_s32(0); NT];
                for j in 0..8 {
                    let q = vld1q_u8(blk.add(8 + 16 * j));
                    let wl = vqtbl1q_s8(lut, vandq_u8(q, m4));
                    let wh = vqtbl1q_s8(lut, vshrq_n_u8::<4>(q));
                    let sc = ls[j] as i32;
                    for t in 0..NT {
                        let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * j);
                        let p = sdot!(vdupq_n_s32(0), wl, vld1q_s8(ap));
                        let p = sdot!(p, wh, vld1q_s8(ap.add(16)));
                        ai[t] = vmlaq_n_s32(ai[t], p, sc);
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

    /// One row × NT tokens of Q5_K (the x86 kernel's layout notes apply): Q4_K's kernel with
    /// each sub-block's fifth bits tested out of qh (`cmtst`) and OR'd in as 0x10.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_q5_k<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m4 = vdupq_n_u8(0x0F);
            let m10 = vdupq_n_u8(0x10);
            let mut acc = [vdupq_n_f32(0.0); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 176);
                let d = f16_bits(rd16(blk));
                let dmin = f16_bits(rd16(blk.add(2)));
                let (scb, mnb) = q4k_scales(blk.add(4));
                let mn = vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(mnb)));
                let h0 = vld1q_u8(blk.add(16));
                let h1 = vld1q_u8(blk.add(32));
                let mut ai = [vdupq_n_s32(0); NT];
                let qb = blk.add(48);
                for c in 0..4 {
                    let q0 = vld1q_u8(qb.add(32 * c));
                    let q1 = vld1q_u8(qb.add(32 * c + 16));
                    let ml = vdupq_n_u8(1u8 << (2 * c));
                    let mh = vdupq_n_u8(1u8 << (2 * c + 1));
                    let five = |h: uint8x16_t, m: uint8x16_t| vandq_u8(vtstq_u8(h, m), m10);
                    let lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, m4), five(h0, ml)));
                    let lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, m4), five(h1, ml)));
                    let hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(q0), five(h0, mh)));
                    let hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(q1), five(h1, mh)));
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

    /// One row × NT tokens of Q3_K (the x86 kernel's layout notes apply): the −4 goes into
    /// the signed codes (high bit by `cmtst`), each 16 elements' `sdot` sum times its scale
    /// in integer, the super-block summed in int32.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_q3_k<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m3 = vdupq_n_u8(3);
            let m4 = vdupq_n_u8(4);
            let v4 = vdupq_n_s8(4);
            let mut acc = [vdupq_n_f32(0.0); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 110);
                let d = f16_bits(rd16(blk.add(108)));
                let sc = q3k_scales(blk.add(96));
                let hm = [vld1q_u8(blk), vld1q_u8(blk.add(16))];
                let mut ai = [vdupq_n_s32(0); NT];
                for n in 0..2 {
                    let qs = [
                        vld1q_u8(blk.add(32 + 32 * n)),
                        vld1q_u8(blk.add(48 + 32 * n)),
                    ];
                    for sh in 0..4 {
                        let j = 4 * n + sh;
                        let bit = vdupq_n_u8(1u8 << j);
                        let mut q3 = [vdupq_n_s8(0); 2];
                        for h in 0..2 {
                            let low = match sh {
                                0 => vandq_u8(qs[h], m3),
                                1 => vandq_u8(vshrq_n_u8::<2>(qs[h]), m3),
                                2 => vandq_u8(vshrq_n_u8::<4>(qs[h]), m3),
                                _ => vshrq_n_u8::<6>(qs[h]),
                            };
                            let hi = vandq_u8(vtstq_u8(hm[h], bit), m4);
                            q3[h] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(low, hi)), v4);
                        }
                        let s0 = sc[2 * j] as i32;
                        let s1 = sc[2 * j + 1] as i32;
                        for (t, at) in ai.iter_mut().enumerate() {
                            let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * j);
                            let p0 = sdot!(vdupq_n_s32(0), q3[0], vld1q_s8(ap));
                            let p1 = sdot!(vdupq_n_s32(0), q3[1], vld1q_s8(ap.add(16)));
                            *at = vmlaq_n_s32(vmlaq_n_s32(*at, p0, s0), p1, s1);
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

    /// The super-block bytes of IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS ([`IQ_2XXS`]..) and the
    /// float factor on its f16 `d` (the grid values' 1/8; IQ3_XXS 1/4).
    #[inline(always)]
    pub(super) fn iq_grid_bb_fold(f: u8) -> (usize, f32) {
        match f {
            IQ_2XXS => (66, 0.125),
            IQ_2XS => (74, 0.125),
            IQ_2S => (82, 0.125),
            _ => (98, 0.25),
        }
    }

    /// Group `ib` (32 weights) of an IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS super-block at `blk`,
    /// signed (the x86 `row_iq_grid`'s layout notes apply): each 8-weight group's grid entry
    /// looked up, its signs applied as ±1 bytes ([`KSIGN_PM1`], `mul`) or IQ2_S's sign
    /// byte's mask (`(w ^ m) − m`); elements 0..15 and 16..31, and their scales `2·ls + 1`
    /// (the same value twice where the format scales per 32). The row kernel and the packed
    /// GEMM's decode (`pack_neon`) both read a group through it.
    #[inline(always)]
    pub(super) unsafe fn iq_grid_group<const F: u8>(
        blk: *const u8,
        ib: usize,
    ) -> (int8x16_t, int8x16_t, i32, i32) {
        unsafe {
            let pm = |i: u32| vld1_s8(KSIGN_PM1.as_ptr().add(i as usize) as *const i8);
            let (w, s0, s1) = match F {
                IQ_2XXS | IQ_3XXS => {
                    let (aux, gw) = if F == IQ_2XXS {
                        let q = blk.add(2 + 8 * ib);
                        let g = rustllama_gguf::dequant::IQ2XXS_GRID.as_ptr();
                        let mut gw = [0u64; 4];
                        for (l, v) in gw.iter_mut().enumerate() {
                            *v = *g.add(*q.add(l) as usize);
                        }
                        (rd32(q.add(4)), gw)
                    } else {
                        let q = blk.add(2 + 8 * ib);
                        let g = rustllama_gguf::dequant::IQ3XXS_GRID.as_ptr();
                        let mut gw = [0u64; 4];
                        for (l, v) in gw.iter_mut().enumerate() {
                            *v = *g.add(*q.add(2 * l) as usize) as u64
                                | (*g.add(*q.add(2 * l + 1) as usize) as u64) << 32;
                        }
                        (rd32(blk.add(66 + 4 * ib)), gw)
                    };
                    let mut w = [vdup_n_s8(0); 4];
                    for (l, v) in w.iter_mut().enumerate() {
                        *v = vmul_s8(
                            vreinterpret_s8_u64(vcreate_u64(gw[l])),
                            pm((aux >> (7 * l)) & 127),
                        );
                    }
                    let s = 2 * (aux >> 28) as i32 + 1;
                    (w, s, s)
                }
                IQ_2XS => {
                    let q = blk.add(2 + 8 * ib);
                    let g = rustllama_gguf::dequant::IQ2XS_GRID.as_ptr();
                    let mut w = [vdup_n_s8(0); 4];
                    for (l, v) in w.iter_mut().enumerate() {
                        let c = rd16(q.add(2 * l)) as u32;
                        *v = vmul_s8(
                            vreinterpret_s8_u64(vcreate_u64(*g.add((c & 511) as usize))),
                            pm(c >> 9),
                        );
                    }
                    let sc = *blk.add(66 + ib) as i32;
                    (w, 2 * (sc & 0xF) + 1, 2 * (sc >> 4) + 1)
                }
                _ => {
                    let g = rustllama_gguf::dequant::IQ2S_GRID.as_ptr();
                    let qh = *blk.add(66 + ib) as usize;
                    // the four sign bytes spread by one table lookup each half (four `dup`s
                    // from general registers before)
                    let sbit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
                    let (hl, hh) = qh_spread(rd32(blk.add(34 + 4 * ib)));
                    let (ml, mh) = (vtstq_u8(hl, sbit), vtstq_u8(hh, sbit));
                    let mut w = [vdup_n_s8(0); 4];
                    for (l, v) in w.iter_mut().enumerate() {
                        let idx = *blk.add(2 + 4 * ib + l) as usize | ((qh << (8 - 2 * l)) & 0x300);
                        let m = vreinterpret_s8_u8(match l {
                            0 => vget_low_u8(ml),
                            1 => vget_high_u8(ml),
                            2 => vget_low_u8(mh),
                            _ => vget_high_u8(mh),
                        });
                        let mag = vreinterpret_s8_u64(vcreate_u64(*g.add(idx)));
                        *v = vsub_s8(veor_s8(mag, m), m);
                    }
                    let sc = *blk.add(74 + ib) as i32;
                    (w, 2 * (sc & 0xF) + 1, 2 * (sc >> 4) + 1)
                }
            };
            (vcombine_s8(w[0], w[1]), vcombine_s8(w[2], w[3]), s0, s1)
        }
    }

    /// One row × NT tokens of IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS: each group through
    /// [`iq_grid_group`], two `sdot`s a 32 — or one a 16 where the scale is per 16 — the
    /// scale times the sum in integer.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_iq_grid<const NT: usize, const F: u8>(
        row: *const u8,
        a: &Q8Act,
        t0: usize,
    ) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let (bb, fold) = iq_grid_bb_fold(F);
            let mut acc = [vdupq_n_f32(0.0); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * bb);
                let d = f16_bits(rd16(blk)) * fold;
                let mut ai = [vdupq_n_s32(0); NT];
                for ib in 0..8 {
                    let (w0, w1, s0, s1) = iq_grid_group::<F>(blk, ib);
                    for (t, at) in ai.iter_mut().enumerate() {
                        let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * ib);
                        if s0 == s1 {
                            let p = sdot!(vdupq_n_s32(0), w0, vld1q_s8(ap));
                            let p = sdot!(p, w1, vld1q_s8(ap.add(16)));
                            *at = vmlaq_n_s32(*at, p, s0);
                        } else {
                            let p0 = sdot!(vdupq_n_s32(0), w0, vld1q_s8(ap));
                            let p1 = sdot!(vdupq_n_s32(0), w1, vld1q_s8(ap.add(16)));
                            *at = vmlaq_n_s32(vmlaq_n_s32(*at, p0, s0), p1, s1);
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

    /// An IQ1_S (50 bytes) / IQ1_M (56, `M`) super-block's float scale — its f16 `d` (IQ1_M:
    /// assembled from the top nibbles of its four scale words) times the codes' 1/8 — and
    /// IQ1_M's scale words.
    #[inline(always)]
    pub(super) unsafe fn iq1_head<const M: bool>(blk: *const u8) -> (f32, [u16; 4]) {
        unsafe {
            if M {
                let sw = [
                    rd16(blk.add(48)),
                    rd16(blk.add(50)),
                    rd16(blk.add(52)),
                    rd16(blk.add(54)),
                ];
                let d_bits = (sw[0] >> 12)
                    | ((sw[1] >> 8) & 0x00F0)
                    | ((sw[2] >> 4) & 0x0F00)
                    | (sw[3] & 0xF000);
                (f16_bits(d_bits) * 0.125, sw)
            } else {
                (f16_bits(rd16(blk)) * 0.125, [0u16; 4])
            }
        }
    }

    /// Group `ib` (32 weights) of an IQ1_S / IQ1_M super-block (the x86 kernels' layout notes
    /// apply): each 8-weight group's grid entry (−1 / 0 / +1) as `8g ± 1` (a shift and an add
    /// of its delta); elements 0..15 and 16..31, and their scales `2·s + 1` (IQ1_S: one per
    /// 32). Shared by [`row_iq1`] and the packed GEMM's decode (`pack_neon`).
    #[inline(always)]
    pub(super) unsafe fn iq1_group<const M: bool>(
        blk: *const u8,
        ib: usize,
        sw: &[u16; 4],
    ) -> (int8x16_t, int8x16_t, i32, i32) {
        unsafe {
            let grid = rustllama_gguf::iq1_grid::IQ1S_GRID.as_ptr();
            let mut w = [vdup_n_s8(0); 4];
            let (s0, s1);
            if M {
                let qh = rd16(blk.add(32 + 2 * ib)) as u32;
                for (l, v) in w.iter_mut().enumerate() {
                    let h = (qh >> (4 * l)) & 0xF;
                    let idx = *blk.add(4 * ib + l) as usize | ((h & 7) as usize) << 8;
                    let g = vreinterpret_s8_u64(vcreate_u64(*grid.add(idx)));
                    let dl = if h & 8 != 0 { -1 } else { 1 };
                    *v = vadd_s8(vshl_n_s8::<3>(g), vdup_n_s8(dl));
                }
                let word = sw[ib / 2] as i32 >> (6 * (ib % 2));
                s0 = 2 * (word & 7) + 1;
                s1 = 2 * ((word >> 3) & 7) + 1;
            } else {
                let qh = rd16(blk.add(34 + 2 * ib)) as u32;
                let dl = if qh & 0x8000 != 0 { -1 } else { 1 };
                for (l, v) in w.iter_mut().enumerate() {
                    let idx =
                        *blk.add(2 + 4 * ib + l) as usize | (((qh >> (3 * l)) & 7) as usize) << 8;
                    let g = vreinterpret_s8_u64(vcreate_u64(*grid.add(idx)));
                    *v = vadd_s8(vshl_n_s8::<3>(g), vdup_n_s8(dl));
                }
                s0 = 2 * ((qh >> 12) & 7) as i32 + 1;
                s1 = s0;
            }
            (vcombine_s8(w[0], w[1]), vcombine_s8(w[2], w[3]), s0, s1)
        }
    }

    /// One row × NT tokens of IQ1_S / IQ1_M: each group through [`iq1_group`], two `sdot`s a
    /// 32 (IQ1_M: one a 16, its per-16 scales), the 1/8 in the float scale.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_iq1<const NT: usize, const M: bool>(
        row: *const u8,
        a: &Q8Act,
        t0: usize,
    ) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let bb = if M { 56 } else { 50 };
            let mut acc = [vdupq_n_f32(0.0); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * bb);
                let (d, sw) = iq1_head::<M>(blk);
                let mut ai = [vdupq_n_s32(0); NT];
                for ib in 0..8 {
                    let (w0, w1, s0, s1) = iq1_group::<M>(blk, ib, &sw);
                    for (t, at) in ai.iter_mut().enumerate() {
                        let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * ib);
                        let p0 = sdot!(vdupq_n_s32(0), w0, vld1q_s8(ap));
                        let p1 = sdot!(vdupq_n_s32(0), w1, vld1q_s8(ap.add(16)));
                        *at = vmlaq_n_s32(vmlaq_n_s32(*at, p0, s0), p1, s1);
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

    /// One row × NT tokens of NVFP4 (ours / type 40) / MXFP4 (the x86 `row_e2m1`'s layout
    /// notes apply): the codes through one `tbl` of the doubled codebook, `zip`ped into
    /// element order where a byte holds two neighbours, one `sdot` a 16, each 16's scale in
    /// the float FMA.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_e2m1<const NT: usize, const F: u8>(
        row: *const u8,
        a: &Q8Act,
        t0: usize,
    ) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let m4 = vdupq_n_u8(0x0F);
            let lut = vld1q_s8(crate::mxfp::E2M1_X2_I8.as_ptr());
            let mut acc = [vdupq_n_f32(0.0); NT];
            for b in 0..nb {
                let (q, s0, s1) = match F {
                    FP4_NV => {
                        let blk = row.add(b * 18);
                        (
                            vcombine_u8(vld1_u8(blk), vld1_u8(blk.add(9))),
                            E4M3_F32[*blk.add(8) as usize],
                            E4M3_F32[*blk.add(17) as usize],
                        )
                    }
                    FP4_NVG => {
                        let blk = row.add(b / 2 * 36);
                        let h = b % 2;
                        (
                            vld1q_u8(blk.add(4 + 16 * h)),
                            E4M3_F32[*blk.add(2 * h) as usize],
                            E4M3_F32[*blk.add(2 * h + 1) as usize],
                        )
                    }
                    _ => {
                        let blk = row.add(b * 17);
                        let e = *blk.add(16);
                        let s = if e != 0 && e != 0xFF {
                            f32::from_bits((e as u32) << 23)
                        } else {
                            crate::mxfp::e8m0_to_f32(e)
                        };
                        (vld1q_u8(blk), s, s)
                    }
                };
                let lo = vandq_u8(q, m4);
                let hi = vshrq_n_u8::<4>(q);
                let (c0, c1) = if F == FP4_NVG {
                    (
                        vcombine_u8(vget_low_u8(lo), vget_low_u8(hi)),
                        vcombine_u8(vget_high_u8(lo), vget_high_u8(hi)),
                    )
                } else {
                    (vzip1q_u8(lo, hi), vzip2q_u8(lo, hi))
                };
                let (w0, w1) = (vqtbl1q_s8(lut, c0), vqtbl1q_s8(lut, c1));
                for t in 0..NT {
                    let tt = t0 + t;
                    let ap = a.qs.as_ptr().add(tt * k + b * QK);
                    let da = 0.5 * *a.d.get_unchecked(tt * nb + b);
                    let p0 = sdot!(vdupq_n_s32(0), w0, vld1q_s8(ap));
                    let p1 = sdot!(vdupq_n_s32(0), w1, vld1q_s8(ap.add(16)));
                    acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(p0), s0 * da);
                    acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(p1), s1 * da);
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = vaddvq_f32(acc[t]);
            }
            r
        }
    }

    /// One row × NT tokens of Q2_0 (the x86 kernel's layout notes apply): the 2-bit codes
    /// spread to element order by shifts and two rounds of `zip`, minus 1 (signed), two
    /// `sdot`s a 32.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_q2_0<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nb = k / QK;
            let m3 = vdupq_n_u8(3);
            let one = vdupq_n_s8(1);
            let mut acc = [vdupq_n_f32(0.0); NT];
            for sb in 0..k / 64 {
                let blk = row.add(sb * 18);
                let dw = f16_bits(rd16(blk));
                let q = vld1q_u8(blk.add(2));
                let q0 = vandq_u8(q, m3);
                let q1 = vandq_u8(vshrq_n_u8::<2>(q), m3);
                let q2 = vandq_u8(vshrq_n_u8::<4>(q), m3);
                let q3 = vshrq_n_u8::<6>(q);
                let (l01, l23) = (vzip1q_u8(q0, q1), vzip1q_u8(q2, q3));
                let (h01, h23) = (vzip2q_u8(q0, q1), vzip2q_u8(q2, q3));
                let e = |a: uint8x16_t, b: uint8x16_t, hi: bool| {
                    let (a, b) = (vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b));
                    let z = if hi {
                        vzip2q_u16(a, b)
                    } else {
                        vzip1q_u16(a, b)
                    };
                    vsubq_s8(vreinterpretq_s8_u16(z), one)
                };
                let ws = [
                    (e(l01, l23, false), e(l01, l23, true)),
                    (e(h01, h23, false), e(h01, h23, true)),
                ];
                for (h, &(w0, w1)) in ws.iter().enumerate() {
                    let b = 2 * sb + h;
                    for t in 0..NT {
                        let tt = t0 + t;
                        let ap = a.qs.as_ptr().add(tt * k + b * QK);
                        let p = sdot!(vdupq_n_s32(0), w0, vld1q_s8(ap));
                        let p = sdot!(p, w1, vld1q_s8(ap.add(16)));
                        let s = dw * *a.d.get_unchecked(tt * nb + b);
                        acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(p), s);
                    }
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = vaddvq_f32(acc[t]);
            }
            r
        }
    }

    /// One row × NT tokens of IQ3_S (the x86 kernel's layout notes apply): each 32-group's
    /// eight grid words looked up by its 9-bit indices, the signs applied to the magnitudes
    /// (`(w ^ m) - m`, m = 0xFF where the sign bit is set), two `sdot`s, the group's sum times
    /// its scale in integer.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_iq3_s<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let grid = rustllama_gguf::dequant::IQ3S_GRID.as_ptr();
            let sbit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
            let mut acc = [vdupq_n_f32(0.0); NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 110);
                let d = f16_bits(rd16(blk));
                let mut ai = [vdupq_n_s32(0); NT];
                for ib in 0..8 {
                    let qs = blk.add(2 + 8 * ib);
                    let qh = *blk.add(66 + ib) as usize;
                    // the eight grid words straight into vector lanes (`ld1 {v.s}[i]`): through
                    // a stack array, eight scalar stores and two vector loads of them, every
                    // 32 weights waited on store forwarding (cold, M4, 10 threads: 25.6 GB/s)
                    let g = |j: usize| grid.add(*qs.add(j) as usize | ((qh << (8 - j)) & 0x100));
                    let mut v0 = vld1q_dup_u32(g(0));
                    v0 = vld1q_lane_u32::<1>(g(1), v0);
                    v0 = vld1q_lane_u32::<2>(g(2), v0);
                    v0 = vld1q_lane_u32::<3>(g(3), v0);
                    let mut v1 = vld1q_dup_u32(g(4));
                    v1 = vld1q_lane_u32::<1>(g(5), v1);
                    v1 = vld1q_lane_u32::<2>(g(6), v1);
                    v1 = vld1q_lane_u32::<3>(g(7), v1);
                    let (hl, hh) = qh_spread(rd32(blk.add(74 + 4 * ib)));
                    let m0 = vreinterpretq_s8_u8(vtstq_u8(hl, sbit));
                    let m1 = vreinterpretq_s8_u8(vtstq_u8(hh, sbit));
                    let w0 = vsubq_s8(veorq_s8(vreinterpretq_s8_u32(v0), m0), m0);
                    let w1 = vsubq_s8(veorq_s8(vreinterpretq_s8_u32(v1), m1), m1);
                    let s = 1 + 2 * ((*blk.add(106 + ib / 2) >> (4 * (ib & 1))) & 0xF) as i32;
                    for (t, at) in ai.iter_mut().enumerate() {
                        let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * ib);
                        let p = sdot!(vdupq_n_s32(0), w0, vld1q_s8(ap));
                        let p = sdot!(p, w1, vld1q_s8(ap.add(16)));
                        *at = vmlaq_n_s32(*at, p, s);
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

    /// One row × NT tokens of Q2_K (the x86 kernel's layout notes apply): the 0..3 codes
    /// straight into `sdot`, each 16 elements' sum times its scale in integer, the minimums
    /// a widening multiply-accumulate of the mins against the activation's 16-code sums.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn row_q2_k<const NT: usize>(row: *const u8, a: &Q8Act, t0: usize) -> [f32; NT] {
        unsafe {
            let k = a.k;
            let nsb = k / 256;
            let m3 = vdupq_n_u8(3);
            let mut acc = [vdupq_n_f32(0.0); NT];
            let mut accm = [0f32; NT];
            for sb in 0..nsb {
                let blk = row.add(sb * 84);
                let d = f16_bits(rd16(blk.add(80)));
                let dmin = f16_bits(rd16(blk.add(82)));
                let sbytes = vld1q_u8(blk);
                let mins = vreinterpretq_s8_u8(vshrq_n_u8::<4>(sbytes));
                let mn_lo = vmovl_s8(vget_low_s8(mins));
                let mn_hi = vmovl_s8(vget_high_s8(mins));
                let mut ai = [vdupq_n_s32(0); NT];
                for n in 0..2 {
                    let qs = [
                        vld1q_u8(blk.add(16 + 32 * n)),
                        vld1q_u8(blk.add(32 + 32 * n)),
                    ];
                    for sh in 0..4 {
                        let j = 4 * n + sh;
                        let mut q2 = [vdupq_n_s8(0); 2];
                        for h in 0..2 {
                            q2[h] = vreinterpretq_s8_u8(match sh {
                                0 => vandq_u8(qs[h], m3),
                                1 => vandq_u8(vshrq_n_u8::<2>(qs[h]), m3),
                                2 => vandq_u8(vshrq_n_u8::<4>(qs[h]), m3),
                                _ => vshrq_n_u8::<6>(qs[h]),
                            });
                        }
                        let s0 = (*blk.add(2 * j) & 0x0F) as i32;
                        let s1 = (*blk.add(2 * j + 1) & 0x0F) as i32;
                        for (t, at) in ai.iter_mut().enumerate() {
                            let ap = a.qs.as_ptr().add((t0 + t) * k + sb * 256 + 32 * j);
                            let p0 = sdot!(vdupq_n_s32(0), q2[0], vld1q_s8(ap));
                            let p1 = sdot!(vdupq_n_s32(0), q2[1], vld1q_s8(ap.add(16)));
                            *at = vmlaq_n_s32(vmlaq_n_s32(*at, p0, s0), p1, s1);
                        }
                    }
                }
                for t in 0..NT {
                    let tt = t0 + t;
                    let bs = a.s16.as_ptr().add(tt * (k / 16) + sb * 16);
                    let (b0, b1) = (vld1q_s16(bs), vld1q_s16(bs.add(8)));
                    let m = vmlal_s16(
                        vmull_s16(vget_low_s16(mn_lo), vget_low_s16(b0)),
                        vget_high_s16(mn_lo),
                        vget_high_s16(b0),
                    );
                    let m = vmlal_s16(
                        vmlal_s16(m, vget_low_s16(mn_hi), vget_low_s16(b1)),
                        vget_high_s16(mn_hi),
                        vget_high_s16(b1),
                    );
                    let da = *a.d.get_unchecked(tt * nsb + sb);
                    acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(ai[t]), d * da);
                    accm[t] += dmin * da * vaddvq_s32(m) as f32;
                }
            }
            let mut r = [0f32; NT];
            for t in 0..NT {
                r[t] = vaddvq_f32(acc[t]) - accm[t];
            }
            r
        }
    }

    /// No four-row kernels on aarch64. `sdot` leaves no int16 step to amortize, and the
    /// per-block fold that is left [`row_b32`] amortizes over four consecutive blocks of ONE
    /// row instead: four rows at a time read as four streams a row long where a row at a
    /// time is one sequential stream the hardware prefetcher follows across rows — from
    /// DRAM (M4, 10 threads, 4096 x 4096 cycled) Q4_0 102.5 GB/s a row at a time, 88.5 four
    /// (a prefetch of the next four rows made it worse), and on four threads too.
    pub(super) fn rows4_ok(_fmt: Fmt) -> bool {
        false
    }

    pub(super) unsafe fn rows4_tile<const NT: usize>(
        _fmt: Fmt,
        _row: *const u8,
        _rb: usize,
        _a: &Q8Act,
        _t0: usize,
    ) -> [[f32; 4]; NT] {
        unreachable!("rows4_ok is false on aarch64")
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
                Fmt::Q8_0 => row_b32::<NT, L_Q80>(row, a, t0),
                Fmt::Q4_0 => row_b32::<NT, L_Q40>(row, a, t0),
                Fmt::Q4K => row_q4_k::<NT>(row, a, t0),
                Fmt::Q5K => row_q5_k::<NT>(row, a, t0),
                Fmt::Q6K => row_q6_k::<NT>(row, a, t0),
                Fmt::Q4_1 => row_b32::<NT, L_Q41>(row, a, t0),
                Fmt::Q5_0 => row_b32::<NT, L_Q50>(row, a, t0),
                Fmt::Q5_1 => row_b32::<NT, L_Q51>(row, a, t0),
                Fmt::IQ4NL => row_b32::<NT, L_NL>(row, a, t0),
                Fmt::IQ4XS => row_iq4_xs::<NT>(row, a, t0),
                Fmt::Q3K => row_q3_k::<NT>(row, a, t0),
                Fmt::Q2K => row_q2_k::<NT>(row, a, t0),
                Fmt::IQ3S => row_iq3_s::<NT>(row, a, t0),
                Fmt::IQ3XXS => row_iq_grid::<NT, IQ_3XXS>(row, a, t0),
                Fmt::IQ2XXS => row_iq_grid::<NT, IQ_2XXS>(row, a, t0),
                Fmt::IQ2XS => row_iq_grid::<NT, IQ_2XS>(row, a, t0),
                Fmt::IQ2S => row_iq_grid::<NT, IQ_2S>(row, a, t0),
                Fmt::IQ1S => row_iq1::<NT, false>(row, a, t0),
                Fmt::IQ1M => row_iq1::<NT, true>(row, a, t0),
                Fmt::Nvfp4 => row_e2m1::<NT, FP4_NV>(row, a, t0),
                Fmt::Nvfp4G => row_e2m1::<NT, FP4_NVG>(row, a, t0),
                Fmt::Mxfp4 => row_e2m1::<NT, FP4_MX>(row, a, t0),
                Fmt::Mxfp4G => row_b32::<NT, L_MXG>(row, a, t0),
                Fmt::Q2_0 => row_q2_0::<NT>(row, a, t0),
                Fmt::Ma2 => row_b32::<NT, L_MA2>(row, a, t0),
                Fmt::Ma3 => row_b32::<NT, L_MA3>(row, a, t0),
                Fmt::Ma4 => row_b32::<NT, L_MA4>(row, a, t0),
                Fmt::Ma5 => row_b32::<NT, L_MA5>(row, a, t0),
                Fmt::Ma6 => row_b32::<NT, L_MA6>(row, a, t0),
                Fmt::Ma8 => row_b32::<NT, L_MA8>(row, a, t0),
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
    // whole groups of four rows through the interleaved kernel, the rest one at a time
    let nr4 = if rows4_ok(fmt) { nr / 4 * 4 } else { 0 };
    // One pass of `NT` tokens over the block's rows (each pass reads every weight once).
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile<const NT: usize>(
        fmt: Fmt,
        w: &[u8],
        rb: usize,
        r0: usize,
        nr: usize,
        nr4: usize,
        a: &Q8Act,
        t: usize,
        t_begin: usize,
        out: *mut f32,
        ldo: usize,
    ) {
        unsafe {
            for r in (0..nr4).step_by(4) {
                let v = rows4_tile::<NT>(fmt, w.as_ptr().add((r0 + r) * rb), rb, a, t);
                for (i, vi) in v.iter().enumerate() {
                    let o = out.add((t + i - t_begin) * ldo + r);
                    for (j, &x) in vi.iter().enumerate() {
                        *o.add(j) = x;
                    }
                }
            }
            for r in nr4..nr {
                let v = row_tile::<NT>(fmt, w.as_ptr().add((r0 + r) * rb), a, t);
                for (i, &x) in v.iter().enumerate() {
                    *out.add((t + i - t_begin) * ldo + r) = x;
                }
            }
        }
    }
    let mut t = t_begin;
    unsafe {
        while t + NT_MAX <= t_end {
            tile::<NT_MAX>(fmt, w, rb, r0, nr, nr4, a, t, t_begin, out, ldo);
            t += NT_MAX;
        }
        // The last 1..NT_MAX - 1 tokens as ONE pass (a token's sums do not depend on the
        // tile width: the same bits). They ran a pass a token — 27 tokens were six 4-token
        // passes and three single-token ones, each reading every weight again.
        match t_end - t {
            0 => {}
            1 => tile::<1>(fmt, w, rb, r0, nr, nr4, a, t, t_begin, out, ldo),
            2 => tile::<2>(fmt, w, rb, r0, nr, nr4, a, t, t_begin, out, ldo),
            3 => tile::<3>(fmt, w, rb, r0, nr, nr4, a, t, t_begin, out, ldo),
            _ => unreachable!("NT_MAX is 4"),
        }
    }
}

/// Bytes ahead of each row's read position that the x86 four-row kernels prefetch
/// (`RUSTLLAMA_CPU_PREFETCH=<bytes>`, 0 = none; default 512). A four-row group reads four
/// rows at once, each its own stream, and the L2 streamer neither crosses a 4 KiB boundary
/// nor keeps up with forty streams over ten cores: from DRAM (copies of a 4096x4096 matrix
/// cycled past the L3 — `doctor --kernel-bench`'s `matvec-cold` row — 10-core Broadwell) Q4_K
/// ran 33.7 GB/s a row at a time and 27.6 four rows at a time. A prefetch past a row's end
/// goes to the same row of the next group. Cold, by distance 0 / 256 / 512 / 1024: Q4_0
/// 30.8 / 30.8 / 35.6 / 30.9 GB/s, Q4_K 28.6 / 30.3 / 35.3 / 30.8 (Q8_0 34.2 at every one).
/// Qwen3-4B CPU decode, 0 -> 512: Q4_0 13.1 -> 14.4 tok/s (llama.cpp 14.2), Q4_K_M 14.1 -> 15.4.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn prefetch_dist() -> usize {
    static D: OnceLock<usize> = OnceLock::new();
    *D.get_or_init(|| {
        std::env::var("RUSTLLAMA_CPU_PREFETCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(512)
    })
}

/// `RUSTLLAMA_CPU_ROWS4=0` runs every row through the one-row kernels (A/B switch; the
/// four-row ones differ only in float summation order).
// the aarch64 kernels have no four-row form
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn rows4_env() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_CPU_ROWS4").map_or(true, |v| v != "0"))
}

/// Serial W·A8 matvec of one token: `out[r] = W[r] · x̂` for the `m` rows in `w`.
///
/// # Panics
/// If [`cpu_ok`] is false or the shapes do not match.
pub fn matvec_rows(fmt: Fmt, w: &[u8], a: &Q8Act, token: usize, out: &mut [f32], m: usize) {
    assert!(cpu_ok() && token < a.n && out.len() >= m && a.fits(fmt));
    assert!(w.len() >= m * fmt.row_bytes(a.k));
    // SAFETY: the SIMD ISA checked; w holds m rows; out holds m (ldo = m, one token).
    unsafe { rows_tokens(fmt, w, 0, m, a, token, token + 1, out.as_mut_ptr(), m) };
}

/// Weight bytes a prefill work unit covers (its rows stay in L2 across the token tiles).
const ROW_BLOCK_BYTES: usize = 96 * 1024;

/// Multiply-adds below which a GEMM's blocks go over the spin pool ([`crate::spin_pool`]),
/// whose workers are still spinning from the call before, instead of a rayon injection
/// from outside the pool (wake-ups and a blocking join, ~50 us on the 10-core Broadwell):
/// a short input's GEMMs are a few hundred microseconds of work. The same tasks either way.
const SPIN_GEMM_MACS: usize = 1 << 26;

/// `f(i)` for every block `i < n` of a GEMM of `macs` multiply-adds.
fn gemm_blocks(n: usize, macs: usize, f: impl Fn(usize) + Sync + Send) {
    use rayon::prelude::*;
    if macs < SPIN_GEMM_MACS {
        crate::spin_pool::par_for(n, f);
    } else {
        (0..n).into_par_iter().for_each(f);
    }
}

/// W·A8 GEMM over all `a.n()` tokens: `out[t·m + r] = W[r] · x̂_t`, row blocks across the
/// rayon pool (each block's weights read from DRAM once, then from cache per token tile).
///
/// # Panics
/// If [`cpu_ok`] is false or the shapes do not match.
pub fn gemm(fmt: Fmt, w: &[u8], a: &Q8Act, out: &mut [f32], m: usize) {
    gemm_multi(&mut [GemmPart { fmt, w, out, m }], a);
}

/// One matrix of a [`gemm_multi`]: `m` rows of `fmt` weights `w`, written to `out`
/// (`[n][m]`).
pub struct GemmPart<'a> {
    pub fmt: Fmt,
    pub w: &'a [u8],
    pub out: &'a mut [f32],
    pub m: usize,
}

/// [`gemm`] of several matrices over the SAME activations (q / k / v, gate / up): every
/// matrix's row blocks in ONE parallel call — one pool join where there were one a matrix,
/// and the small matrices' blocks balance against the large ones'. Each matrix is cut into
/// the blocks [`gemm`] would cut, so every output is the bits of its own call.
///
/// # Panics
/// If [`cpu_ok`] is false or a part's shapes do not match.
pub fn gemm_multi(parts: &mut [GemmPart<'_>], a: &Q8Act) {
    let n = a.n;
    assert!(cpu_ok());
    let threads = rayon::current_num_threads().max(1);
    struct Plan<'w> {
        fmt: Fmt,
        w: &'w [u8],
        out: SendPtr,
        m: usize,
        rows: usize,
        packed: bool,
    }
    let mut plans = Vec::with_capacity(parts.len());
    // the first block of each part, and the total last
    let mut starts = Vec::with_capacity(parts.len() + 1);
    let (mut nblocks, mut macs) = (0usize, 0usize);
    for p in parts.iter_mut() {
        let (fmt, m) = (p.fmt, p.m);
        assert!(p.out.len() >= n * m && a.fits(fmt));
        let rb = fmt.row_bytes(a.k);
        assert!(p.w.len() >= m * rb);
        let packed = packed_gemm(fmt, n);
        let rows = if m == 0 {
            1
        } else if packed {
            pack::block_rows(m, a.k, threads)
        } else {
            // rows a block: what fits the cache budget, but at least 4 blocks a thread to
            // balance; a multiple of 4: the four-row kernels group rows from each block's
            // start, and the matvec splits at multiples of 4 too, so a (row, token) is
            // computed identically by both
            let by_cache = (ROW_BLOCK_BYTES / rb.max(1)).max(1);
            let by_balance = m.div_ceil(4 * threads).max(1);
            by_cache.min(by_balance).max(1).next_multiple_of(4)
        };
        starts.push(nblocks);
        nblocks += m.div_ceil(rows);
        macs += n * m * a.k;
        let out = SendPtr(p.out.as_mut_ptr());
        plans.push(Plan {
            fmt,
            w: p.w,
            out,
            m,
            rows,
            packed,
        });
    }
    starts.push(nblocks);
    gemm_blocks(nblocks, macs, |gi| {
        // the last part starting at or before block gi (an empty part shares its start)
        let pi = starts.partition_point(|&s| s <= gi) - 1;
        let p = &plans[pi];
        let r0 = (gi - starts[pi]) * p.rows;
        let nr = p.rows.min(p.m - r0);
        let o = p.out;
        // SAFETY: cpu_ok (and packs(fmt) where packed); rows r0..r0+nr of this part exist;
        // each block writes only its own columns r0..r0+nr of its part's token rows
        // (disjoint across blocks and parts).
        unsafe {
            if p.packed {
                pack::rows_tokens(p.fmt, p.w, r0, nr, a, o.0.add(r0), p.m)
            } else {
                rows_tokens(p.fmt, p.w, r0, nr, a, 0, n, o.0.add(r0), p.m)
            }
        };
    });
}

/// Whether an `n`-token GEMM of `fmt` runs on the packed panels ([`pack`]: the K-quants and
/// IQ3_S, and IQ4_XS on aarch64 — with `i8mm` the 32-weight formats too — from
/// [`pack::MIN_N`] tokens).
fn packed_gemm(fmt: Fmt, n: usize) -> bool {
    pack::packs(fmt) && n >= pack::MIN_N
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
            Fmt::Q8_0 | Fmt::Q4_0 | Fmt::Q5_0 | Fmt::IQ4NL => put(0, 0.01 + 0.02 * r.f().abs()),
            Fmt::Q4_1 | Fmt::Q5_1 => {
                put(0, 0.01 + 0.02 * r.f().abs());
                put(2, 0.2 * r.f());
            }
            Fmt::Q4K | Fmt::Q5K => {
                put(0, 0.01 + 0.02 * r.f().abs());
                put(2, 0.005 + 0.01 * r.f().abs());
            }
            Fmt::Q6K => put(208, 0.01 + 0.02 * r.f().abs()),
            Fmt::IQ4XS => put(0, 0.001 + 0.002 * r.f().abs()),
            Fmt::Q3K => put(108, 0.002 + 0.004 * r.f().abs()),
            Fmt::Q2K => {
                put(80, 0.01 + 0.02 * r.f().abs());
                put(82, 0.005 + 0.01 * r.f().abs());
            }
            Fmt::IQ3S | Fmt::IQ3XXS | Fmt::IQ2XXS | Fmt::IQ2XS | Fmt::IQ2S | Fmt::IQ1S => {
                put(0, 0.001 + 0.002 * r.f().abs())
            }
            Fmt::Q2_0 => put(0, 0.01 + 0.02 * r.f().abs()),
            // d lives in the four scale words' top nibbles
            Fmt::IQ1M => {
                let d = half::f16::from_f32(0.001 + 0.002 * r.f().abs()).to_bits();
                for w in 0..4 {
                    let o = 48 + 2 * w + 1;
                    blk[o] = (blk[o] & 0x0F) | (((d >> (4 * w)) & 0xF) as u8) << 4;
                }
            }
            // E4M3 scales 2^-3 .. 0.94 (no NaN), E8M0 2^-7 .. 1
            Fmt::Nvfp4 => {
                blk[8] = 0x20 + (r.next() % 24) as u8;
                blk[17] = 0x20 + (r.next() % 24) as u8;
            }
            Fmt::Nvfp4G => {
                for b in &mut blk[..4] {
                    *b = 0x20 + (r.next() % 24) as u8;
                }
            }
            Fmt::Mxfp4 => blk[16] = 120 + (r.next() % 8) as u8,
            Fmt::Mxfp4G => blk[0] = 120 + (r.next() % 8) as u8,
            // MLX's affine header: the step and the group's minimum (a code's 0)
            Fmt::Ma2 | Fmt::Ma3 | Fmt::Ma4 | Fmt::Ma5 | Fmt::Ma6 | Fmt::Ma8 => {
                put(0, 0.002 + 0.01 * r.f().abs());
                put(2, 0.4 * r.f());
            }
        }
    }
    w
}

/// MLX affine rows times an f32 activation, from the format spec one weight at a time
/// (`s · q + b`, q the unsigned code): the MA formats' f32-activation reference.
fn matvec_ma_w_f32_a(fmt: Fmt, w: &[u8], x: &[f32], out: &mut [f32], m: usize, k: usize) {
    let kind = fmt.ma_kind().expect("an MLX affine format");
    let rb = fmt.row_bytes(k);
    for (r, o) in out.iter_mut().enumerate().take(m) {
        let row = w[r * rb..(r + 1) * rb].as_ptr();
        let mut acc = 0f32;
        for b in 0..k / QK {
            // SAFETY: unit b of a row of `rb` bytes
            let (c, s, bias) = unsafe {
                let (blk, h) = l32_unit(kind, row, b);
                (
                    ma_unit_codes(kind, blk, h),
                    half::f16::from_bits(rd16(blk)).to_f32(),
                    half::f16::from_bits(rd16(blk.add(2))).to_f32(),
                )
            };
            for (j, &cj) in c.iter().enumerate() {
                let q = if kind == L_MA8 {
                    cj as u8 ^ 0x80
                } else {
                    cj as u8
                };
                acc += (s * q as f32 + bias) * x[b * QK + j];
            }
        }
        *o = acc;
    }
}

/// The f32-activation kernel of `fmt` (serial) — the path this one replaces, and over
/// [`Q8Act::dequantize`]d activations the fair reference.
fn f32_kernel(fmt: Fmt, w: &[u8], x: &[f32], out: &mut [f32], m: usize, k: usize) {
    match fmt {
        Fmt::Q8_0 => crate::matvec_q8_0_w_f32_a(w, x, out, m, k),
        Fmt::Q4_0 => crate::matvec_q4_0_w_f32_a(w, x, out, m, k),
        Fmt::Q4K => crate::matvec_q4_k_w_f32_a(w, x, out, m, k),
        Fmt::Q5K => crate::matvec_q5_k_w_f32_a(w, x, out, m, k),
        Fmt::Q6K => crate::matvec_q6_k_w_f32_a(w, x, out, m, k),
        Fmt::Q4_1 => crate::matvec_q4_1_w_f32_a(w, x, out, m, k),
        Fmt::Q5_0 => crate::matvec_q5_0_w_f32_a(w, x, out, m, k),
        Fmt::Q5_1 => crate::matvec_q5_1_w_f32_a(w, x, out, m, k),
        Fmt::IQ4NL => crate::matvec_iq4_nl_w_f32_a(w, x, out, m, k),
        Fmt::IQ4XS => crate::matvec_iq4_xs_w_f32_a(w, x, out, m, k),
        Fmt::Q3K => crate::matvec_q3_k_w_f32_a(w, x, out, m, k),
        Fmt::Q2K => crate::matvec_q2_k_w_f32_a(w, x, out, m, k),
        Fmt::IQ3S => crate::matvec_iq3_s_w_f32_a(w, x, out, m, k),
        Fmt::IQ3XXS => crate::matvec_iq3_xxs_w_f32_a(w, x, out, m, k),
        Fmt::IQ2XXS => crate::matvec_iq2_xxs_w_f32_a(w, x, out, m, k),
        Fmt::IQ2XS => crate::matvec_iq2_xs_w_f32_a(w, x, out, m, k),
        Fmt::IQ2S => crate::matvec_iq2_s_w_f32_a(w, x, out, m, k),
        Fmt::IQ1S => crate::matvec_iq1_s_w_f32_a(w, x, out, m, k),
        Fmt::IQ1M => crate::matvec_iq1_m_w_f32_a(w, x, out, m, k),
        Fmt::Nvfp4 => crate::nvfp4::matvec_nvfp4_w_f32_a(w, x, out, m, k),
        Fmt::Nvfp4G => crate::nvfp4::matvec_nvfp4_ggml_w_f32_a(w, x, out, m, k),
        Fmt::Mxfp4 => crate::mxfp::matvec_mxfp4_w_f32_a(w, x, out, m, k),
        Fmt::Mxfp4G => crate::mxfp::matvec_mxfp4_ggml_w_f32_a(w, x, out, m, k),
        Fmt::Q2_0 => crate::matvec_q2_0_w_f32_a(w, x, out, m, k),
        Fmt::Ma2 | Fmt::Ma3 | Fmt::Ma4 | Fmt::Ma5 | Fmt::Ma6 | Fmt::Ma8 => {
            matvec_ma_w_f32_a(fmt, w, x, out, m, k)
        }
    }
}

/// Max relative error (vs the largest reference output) of the GEMM over `n` tokens and
/// the one-token matvec against the fair reference; `None` if the matvec and the GEMM's
/// last token differ in any bit — except where the GEMM runs on packed panels, whose lanes
/// sum in another order (there both are graded against the reference).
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
    let last = &want[(n - 1) * m..];
    if !packed_gemm(fmt, n) && (0..m).any(|i| one[i].to_bits() != got[(n - 1) * m + i].to_bits()) {
        return None;
    }
    let scale = want.iter().fold(0f32, |s, v| s.max(v.abs())).max(1e-6);
    let err = |g: &[f32], w: &[f32]| {
        g.iter()
            .zip(w)
            .fold(0f32, |e, (g, w)| e.max((g - w).abs() / scale))
    };
    Some(err(&got, &want).max(err(&one, last)))
}

/// Outcome of [`validate`] for one format.
#[derive(Clone, Copy, Debug)]
pub struct Verdict {
    /// Matches the fair W8A8 reference (f32 kernel over the dequantized int8 activations)
    /// within 2e-5 of the largest output, the matvec bit-identical to the GEMM.
    pub correct: bool,
    /// One decode-shaped matvec (quantization included) over the spin pool with its weights
    /// from DRAM, best of several, µs.
    pub w8a8_us: f64,
    /// The f32-activation kernel on the same matvec, µs.
    pub f32_us: f64,
    /// A prefill-shaped GEMM (256 rows x 16 tokens, quantization included), serial, µs.
    pub gemm_w8a8_us: f64,
    /// The path it replaces: the f32-activation matvec once per token, µs.
    pub gemm_f32_us: f64,
}

impl Verdict {
    /// Correct AND at least 3% faster than the f32 kernel: what `cpu:w8a8:<fmt>` records.
    pub fn pass(&self) -> bool {
        self.correct && self.w8a8_us < 0.97 * self.f32_us
    }
    /// The same for the GEMM: what `cpu:w8a8_gemm:<fmt>` records.
    pub fn gemm_pass(&self) -> bool {
        self.correct && self.gemm_w8a8_us < 0.97 * self.gemm_f32_us
    }
}

/// The `cpu:w8a8:<fmt>` / `cpu:w8a8_gemm:<fmt>` probe (`tune --validate-kernels`,
/// `doctor --cpu-parity`): correctness against the fair reference over GEMM + matvec
/// shapes, then a 2560 × 2560 matvec as decode runs it (every pool thread, weights from
/// DRAM) and a serial 256-row x 16-token GEMM, each timed both ways (the int8 side pays its
/// activation quantization). `None` where the kernels cannot run on this CPU.
pub fn validate(fmt: Fmt) -> Option<Verdict> {
    if !cpu_ok() {
        return None;
    }
    let mut correct = true;
    for (i, &(m, k, n)) in [
        (7usize, 512usize, 6usize),
        (33, 1024, 9),
        (5, 2560, 1),
        (14, 2560, 21),
    ]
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
        (0..5)
            .map(|_| {
                let t = std::time::Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e6
            })
            .fold(f64::INFINITY, f64::min)
    };
    // The matvec as a model's decode runs it: its rows over the spin pool, cut as `run_w8a8`
    // cuts them, and its weights from DRAM — copies cycled past the caches (>= 64 MiB), the
    // time a call the sweep's over the copies. Timed serially on one cache-resident matrix,
    // an M4 measured Q8_0's int8 matvec 1.02-1.11x the f32 one, 15.6 G weights/s against
    // Q4_0's 43, run to run either side of the 3% bar — while int8 decoded Qwen3-0.6B Q8_0
    // at 124.6 tok/s against 99.6.
    let copies = (64usize << 20).div_ceil(w.len()).max(1);
    let big = w.repeat(copies);
    let rb = fmt.row_bytes(k);
    let threads = crate::spin_pool::threads().max(1);
    let chunk = m.div_ceil(4 * threads).max(16).next_multiple_of(4).min(m);
    let tasks = m.div_ceil(chunk);
    let op = SendPtr(out.as_mut_ptr());
    let rows = |t: usize| (t * chunk, chunk.min(m - t * chunk));
    // SAFETY (both sweeps): each task writes only its own rows r0..r0 + nr of `out`.
    let sweep_w8a8 = |act: &mut Q8Act| {
        for wc in big.chunks_exact(w.len()) {
            act.quantize_into(fmt, &x, k, 1);
            let a = &*act;
            crate::spin_pool::par_for(tasks, |t| {
                let (r0, nr) = rows(t);
                let o = unsafe { std::slice::from_raw_parts_mut({ op }.0.add(r0), nr) };
                matvec_rows(fmt, &wc[r0 * rb..(r0 + nr) * rb], a, 0, o, nr);
            });
        }
    };
    let sweep_f32 = || {
        for wc in big.chunks_exact(w.len()) {
            crate::spin_pool::par_for(tasks, |t| {
                let (r0, nr) = rows(t);
                let o = unsafe { std::slice::from_raw_parts_mut({ op }.0.add(r0), nr) };
                f32_kernel(fmt, &wc[r0 * rb..(r0 + nr) * rb], &x, o, nr, k);
            });
        }
    };
    // the two kernels' timings interleaved, so a clock or core change hits both
    let (mut w8a8_us, mut f32_us) = (f64::INFINITY, f64::INFINITY);
    for _ in 0..3 {
        w8a8_us = w8a8_us.min(time(&mut || sweep_w8a8(&mut act)) / copies as f64);
        f32_us = f32_us.min(time(&mut || sweep_f32()) / copies as f64);
    }
    drop(big);
    // the GEMM on the first 256 rows: serial, so it grades the kernel, not the pool
    let (gm, gn) = (256usize, 16usize);
    let gw = &w[..gm * fmt.row_bytes(k)];
    let xs: Vec<f32> = (0..k * gn).map(|_| r.f() * 4.0).collect();
    let mut gout = vec![0f32; gm * gn];
    let gemm_w8a8_us = time(&mut || {
        act.quantize_into(fmt, &xs, k, gn);
        // SAFETY: cpu_ok; gw holds gm rows; gout holds gn token rows of gm (ldo = gm).
        if packed_gemm(fmt, gn) {
            unsafe { pack::rows_tokens(fmt, gw, 0, gm, &act, gout.as_mut_ptr(), gm) };
            return;
        }
        unsafe { rows_tokens(fmt, gw, 0, gm, &act, 0, gn, gout.as_mut_ptr(), gm) };
    });
    let gemm_f32_us = time(&mut || {
        for (xt, ot) in xs.chunks_exact(k).zip(gout.chunks_exact_mut(gm)) {
            f32_kernel(fmt, gw, xt, ot, gm, k);
        }
    });
    Some(Verdict {
        correct,
        w8a8_us,
        f32_us,
        gemm_w8a8_us,
        gemm_f32_us,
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

    /// A batch's quantization (split over the pool from 8K values, the per-16 sums in SIMD)
    /// is each row's own, and its sums are the codes' sums.
    #[test]
    fn batch_quantize_matches_rows() {
        if !cpu_ok() {
            return;
        }
        let mut r = Rng(11);
        for fmt in [Fmt::Q8_0, Fmt::Q4K, Fmt::IQ4XS] {
            let (k, n) = (1024usize, 27usize);
            let xs: Vec<f32> = (0..k * n).map(|_| r.f() * 4.0).collect();
            let a = Q8Act::quantize(fmt, &xs, k, n);
            let blk = fmt.act_block();
            for t in 0..n {
                let one = Q8Act::quantize(fmt, &xs[t * k..(t + 1) * k], k, 1);
                assert_eq!(&a.qs[t * k..(t + 1) * k], &one.qs[..], "{fmt:?} t{t}");
                let nb = k / blk;
                let ds: Vec<u32> = a.d[t * nb..(t + 1) * nb]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let ds1: Vec<u32> = one.d.iter().map(|v| v.to_bits()).collect();
                assert_eq!(ds, ds1, "{fmt:?} t{t}");
            }
            for (g, c) in a.qs.chunks(16).enumerate() {
                assert_eq!(a.s16[g] as i32, c.iter().map(|&v| v as i32).sum::<i32>());
            }
            for (b, c) in a.qs.chunks(blk).enumerate() {
                let s: i32 = c.iter().map(|&v| v as i32).sum();
                assert_eq!(a.s32[b], s);
                assert_eq!(a.ds[b].to_bits(), (a.d[b] * s as f32).to_bits());
            }
        }
    }

    /// Several matrices in one [`gemm_multi`] write the bits of a [`gemm`] each.
    #[test]
    fn gemm_multi_matches_separate() {
        if !cpu_ok() {
            return;
        }
        let mut r = Rng(5);
        for fmt in [Fmt::Q8_0, Fmt::Q4K, Fmt::Q6K] {
            let (k, n) = (512usize, 13usize);
            let ms = [40usize, 0, 12, 100];
            let ws: Vec<Vec<u8>> = ms
                .iter()
                .enumerate()
                .map(|(i, &m)| synth_weights(fmt, m, k, 90 + i as u64))
                .collect();
            let xs: Vec<f32> = (0..k * n).map(|_| r.f()).collect();
            let a = Q8Act::quantize(fmt, &xs, k, n);
            let mut sep: Vec<Vec<f32>> = ms.iter().map(|&m| vec![0f32; n * m]).collect();
            for ((w, o), &m) in ws.iter().zip(sep.iter_mut()).zip(&ms) {
                gemm(fmt, w, &a, o, m);
            }
            let mut fused: Vec<Vec<f32>> = ms.iter().map(|&m| vec![1f32; n * m]).collect();
            let mut parts: Vec<GemmPart> = ws
                .iter()
                .zip(fused.iter_mut())
                .zip(&ms)
                .map(|((w, o), &m)| GemmPart {
                    fmt,
                    w,
                    out: &mut o[..],
                    m,
                })
                .collect();
            gemm_multi(&mut parts, &a);
            for (s, f) in sep.iter().zip(&fused) {
                let sb: Vec<u32> = s.iter().map(|v| v.to_bits()).collect();
                let fb: Vec<u32> = f.iter().map(|v| v.to_bits()).collect();
                assert_eq!(sb, fb, "{fmt:?}");
            }
        }
    }

    /// The kernels' E4M3 table is the NVFP4 decode's, bit for bit.
    #[test]
    fn e4m3_table_matches_decode() {
        for b in 0..=255u8 {
            let (t, r) = (E4M3_F32[b as usize], crate::nvfp4::e4m3_to_f32(b));
            assert!(
                t.to_bits() == r.to_bits() || (t.is_nan() && r.is_nan()),
                "{b:#x}"
            );
        }
    }

    /// The probe grades every format correct here (speed is the host's business).
    #[test]
    fn validate_grades_correct() {
        for fmt in Fmt::ALL {
            if let Some(v) = validate(fmt) {
                eprintln!(
                    "{}: {v:?} pass={} gemm_pass={}",
                    fmt.name(),
                    v.pass(),
                    v.gemm_pass()
                );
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
            for &(m, k, n) in &[
                (7usize, 512usize, 6usize),
                (33, 1024, 9),
                (5, 2560, 1),
                (14, 2560, 21),
            ] {
                let e = fair_error(fmt, m, k, n, 0x5eed ^ (m * k) as u64);
                assert!(
                    matches!(e, Some(e) if e < 2e-5),
                    "{fmt:?} m{m} k{k} n{n}: {e:?}"
                );
            }
        }
    }

    /// On an `i8mm` CPU a packing format's GEMM input carries the `smmla` pair layout (the
    /// fair-reference test above then grades that path): token pairs interleaved eight codes
    /// at a time, an odd count's last pair zero-padded.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn i8mm_pairs_built_where_smmla_runs() {
        if !cpu_ok() {
            return;
        }
        let n = 9;
        let xs: Vec<f32> = (0..256 * n).map(|i| (i % 7) as f32 - 3.0).collect();
        let a = Q8Act::quantize(Fmt::Q4K, &xs, 256, n);
        eprintln!("i8mm: {}", pack::i8mm());
        assert_eq!(!a.qp.is_empty(), pack::i8mm());
        if pack::i8mm() {
            for g in [0usize, 3, 31] {
                let at = |p: usize, h: usize| &a.qp[(p * 32 + g) * 16 + 8 * h..][..8];
                assert_eq!(at(1, 0), &a.qs[2 * 256 + 8 * g..][..8]);
                assert_eq!(at(1, 1), &a.qs[3 * 256 + 8 * g..][..8]);
                assert_eq!(at(4, 0), &a.qs[8 * 256 + 8 * g..][..8]);
                assert!(at(4, 1).iter().all(|&v| v == 0));
            }
        }
    }

    /// Profiling loop, not a check: one format's serial kernel on a cache-resident
    /// 2560 x 2560 matrix for `RL_SECS` seconds (default 5) — `RL_FMT` (default q4_k),
    /// `RL_NT` tokens a call (1 = the decode matvec, else a GEMM over that many tokens — on
    /// the packed panels where those run).
    /// Prints weights / s; run under `perf record` to annotate the kernel.
    #[test]
    #[ignore]
    fn kernel_loop() {
        if !cpu_ok() {
            return;
        }
        let name = std::env::var("RL_FMT").unwrap_or_else(|_| "q4_k".into());
        let fmt = Fmt::ALL
            .into_iter()
            .find(|f| f.name() == name)
            .expect("RL_FMT");
        let nt: usize = std::env::var("RL_NT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let secs: f64 = std::env::var("RL_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5.0);
        let env = |n: &str, d: usize| {
            std::env::var(n)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let (m, k) = (env("RL_M", 2560), env("RL_K", 2560));
        // RL_COLD=<MiB>: cycle copies of the weights totalling that much (each call reads
        // DRAM, as a model's decode does); RL_PAR=1: one-token rows over the spin pool,
        // cut into tasks as `run_w8a8` cuts them.
        let cold_mib = env("RL_COLD", 0);
        let par = env("RL_PAR", 0) != 0 && nt == 1;
        let w1 = synth_weights(fmt, m, k, 3);
        let copies = (cold_mib << 20).div_ceil(w1.len()).max(1);
        let ws: Vec<Vec<u8>> = (0..copies).map(|_| w1.clone()).collect();
        let mut r = Rng(5);
        let xs: Vec<f32> = (0..k * nt).map(|_| r.f() * 4.0).collect();
        let act = Q8Act::quantize(fmt, &xs, k, nt);
        let mut out = vec![0f32; m * nt];
        let threads = crate::spin_pool::threads().max(1);
        let chunk = m.div_ceil(4 * threads).max(16).next_multiple_of(4).min(m);
        let rb = fmt.row_bytes(k);
        let t = std::time::Instant::now();
        let mut calls = 0u64;
        while t.elapsed().as_secs_f64() < secs {
            let w = &ws[calls as usize % copies];
            if par {
                let o = out.as_mut_ptr() as usize;
                crate::spin_pool::par_for(m.div_ceil(chunk), |i| {
                    let r0 = i * chunk;
                    let nr = chunk.min(m - r0);
                    // SAFETY: each task writes its own rows of out.
                    unsafe {
                        let o = (o as *mut f32).add(r0);
                        let wi = &w[r0 * rb..(r0 + nr) * rb];
                        rows_tokens(fmt, wi, 0, nr, &act, 0, 1, o, nr)
                    };
                });
                calls += 1;
                continue;
            }
            // SAFETY: cpu_ok; w holds m rows; out holds nt token rows of m (ldo = m).
            if packed_gemm(fmt, nt) {
                unsafe { pack::rows_tokens(fmt, w, 0, m, &act, out.as_mut_ptr(), m) };
                calls += 1;
                continue;
            }
            unsafe { rows_tokens(fmt, w, 0, m, &act, 0, nt, out.as_mut_ptr(), m) };
            calls += 1;
        }
        let s = t.elapsed().as_secs_f64();
        eprintln!(
            "{name} nt={nt}: {:.1} us/call, {:.2} G weight-tokens/s, {:.1} GB/s (sum {})",
            s / calls as f64 * 1e6,
            (m * k * nt) as f64 * calls as f64 / s / 1e9,
            w1.len() as f64 * calls as f64 / s / 1e9,
            out.iter().sum::<f32>()
        );
    }
}
