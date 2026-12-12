//! Parallel, vectorized causal GQA attention over an f32 K/V cache — x86_64 (AVX2 + FMA) and
//! aarch64 (NEON) share the tiling, threading and softmax bookkeeping; only the three inner
//! primitives (`dots2`, `softmax_row`, `pv2`) are per-ISA.
//!
//! The kernels this replaces (`gqa_attention_flash_{prefill,decode}_{avx2,neon}`) ran one head
//! after another on ONE thread and did the online softmax a key at a time: two scalar `exp`s
//! and a read-modify-write of the whole output row per (query, key). That chain bounded them,
//! not the arithmetic. Here a key TILE at a time:
//!
//! * scores for two query rows × four keys per pass (each K load serves both rows, each Q load
//!   four keys; the four horizontal sums come out of one pairwise-add tree),
//! * one max and a vector `exp` (`expf_approx_{avx2,neon}`, ~2e-6 relative) over the tile,
//! * P·V with the two rows' output held in registers 32 floats at a time — each V load feeds
//!   both rows, each output element is loaded and stored once a tile, not once a key.
//!
//! Work is split over the decode pool (`spin_pool`): prefill by (kv head, block of query
//! positions) — the group's query heads ride in the same task so each K/V tile is read once
//! for all of them —
//! and decode by (kv head, key range) with a split-softmax combine when there are too few kv
//! heads to fill the pool. Small calls stay on the calling thread.
//!
//! The arithmetic is the reference's (scaled dot, max-subtracted exp, normalize by the sum)
//! with a different summation order and the polynomial `exp`: within ~1e-5 of
//! `gqa_attention_flash_prefill_scalar` (`tiled_matches_scalar_reference`).
//! `RUSTLLAMA_CPU_ATTN_TILED=0` steps back to the per-key kernels.
//!
//! An f16 / bf16 cache ([`decode_half`], [`prefill_half`]) takes the same path: each task
//! converts a key tile's K and V rows into its own f32 scratch once (`half`'s slice conversion
//! — F16C / the aarch64 FP16 converts) and every row of the task runs on that. The forward used
//! to allocate and dequantize the whole live K/V of a layer for every decode token, which grew
//! with the context (Qwen3-4B decode at depth 512: half the depth-128 rate).

use std::sync::atomic::{AtomicU8, Ordering};

/// Keys a tile. A tile's K and V rows (64 × head_dim × 4 B each — 64 KB together at 128) stay in
/// L2 while every row of the task takes them.
const KT: usize = 64;
/// Score / weight scratch a row: a tile plus the 4-key group overrun and the 8-lane padding.
const SP: usize = KT + 8;
/// Query rows (positions × the group's heads) a prefill task aims for: enough to reuse a K/V
/// tile many times, few enough that the output rows stay cache-resident.
const ROWS_TARGET: usize = 32;
/// Work (heads × keys × head_dim) below which a call runs on the calling thread — a fork/join
/// over the pool costs more than the attention there.
const PAR_MIN: usize = 1 << 18;

static STATE: AtomicU8 = AtomicU8::new(0);

/// True when the tiled kernels run for this head size: the ISA present (AVX2 + FMA; NEON is
/// baseline on aarch64), not switched off, `head_dim` a multiple of 32 (the P·V register
/// block) and at most 512.
pub fn usable(head_dim: usize) -> bool {
    let mut s = STATE.load(Ordering::Relaxed);
    if s == 0 {
        let off = std::env::var("RUSTLLAMA_CPU_ATTN_TILED")
            .map(|v| v.trim() == "0")
            .unwrap_or(false);
        s = if !off && simd::supported() { 1 } else { 2 };
        STATE.store(s, Ordering::Relaxed);
    }
    s == 1 && head_dim > 0 && head_dim % 32 == 0 && head_dim <= 512
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use super::{KT, SP};
    use std::arch::x86_64::*;

    pub fn supported() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }

    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
    }

    #[inline(always)]
    unsafe fn hmax(v: __m256) -> f32 {
        let s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_max_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_max_ss(s, _mm_movehdup_ps(s)))
    }

    /// The four vectors' sums.
    #[inline(always)]
    unsafe fn hsum4(a: __m256, b: __m256, c: __m256, d: __m256) -> __m128 {
        let z = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
        _mm_add_ps(_mm256_castps256_ps128(z), _mm256_extractf128_ps::<1>(z))
    }

    /// Scaled scores of rows `q0`, `q1` against keys `0..n` of `k` into `s[0]`, `s[1]` (four
    /// keys a pass; a short last group repeats the last key and writes past `n`, ignored).
    #[target_feature(enable = "avx,avx2,fma")]
    pub unsafe fn dots2(
        q0: *const f32,
        q1: *const f32,
        k: *const f32,
        hd: usize,
        n: usize,
        scale: f32,
        s: &mut [[f32; SP]; 2],
    ) {
        let sc = _mm_set1_ps(scale);
        let mut t = 0;
        while t < n {
            let k0 = k.add(t * hd);
            let k1 = k.add((t + 1).min(n - 1) * hd);
            let k2 = k.add((t + 2).min(n - 1) * hd);
            let k3 = k.add((t + 3).min(n - 1) * hd);
            let z = _mm256_setzero_ps();
            let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
            let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
            let mut d = 0;
            while d < hd {
                let x0 = _mm256_loadu_ps(q0.add(d));
                let x1 = _mm256_loadu_ps(q1.add(d));
                let w = _mm256_loadu_ps(k0.add(d));
                a0 = _mm256_fmadd_ps(x0, w, a0);
                b0 = _mm256_fmadd_ps(x1, w, b0);
                let w = _mm256_loadu_ps(k1.add(d));
                a1 = _mm256_fmadd_ps(x0, w, a1);
                b1 = _mm256_fmadd_ps(x1, w, b1);
                let w = _mm256_loadu_ps(k2.add(d));
                a2 = _mm256_fmadd_ps(x0, w, a2);
                b2 = _mm256_fmadd_ps(x1, w, b2);
                let w = _mm256_loadu_ps(k3.add(d));
                a3 = _mm256_fmadd_ps(x0, w, a3);
                b3 = _mm256_fmadd_ps(x1, w, b3);
                d += 8;
            }
            _mm_storeu_ps(
                s[0].as_mut_ptr().add(t),
                _mm_mul_ps(hsum4(a0, a1, a2, a3), sc),
            );
            _mm_storeu_ps(
                s[1].as_mut_ptr().add(t),
                _mm_mul_ps(hsum4(b0, b1, b2, b3), sc),
            );
            t += 4;
        }
    }

    /// Online-softmax step of one row over a tile whose first `n` of `nmax` scores it admits:
    /// `p[..nmax]` gets the weights (0 past `n`), `m` / `l` move on; returns the factor the
    /// row's output so far is rescaled by.
    #[target_feature(enable = "avx,avx2,fma")]
    pub unsafe fn softmax_row(
        s: &mut [f32; SP],
        p: &mut [f32; SP],
        n: usize,
        nmax: usize,
        m: &mut f32,
        l: &mut f32,
    ) -> f32 {
        let nmax8 = (nmax + 7) & !7;
        if n == 0 {
            p[..nmax8].fill(0.0);
            return 1.0;
        }
        let n8 = (n + 7) & !7;
        s[n..n8].fill(f32::NEG_INFINITY);
        let mut mx = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut c = 0;
        while c < n8 {
            mx = _mm256_max_ps(mx, _mm256_loadu_ps(s.as_ptr().add(c)));
            c += 8;
        }
        let m_old = *m;
        let m_new = m_old.max(hmax(mx));
        let alpha = if m_old == f32::NEG_INFINITY {
            0.0
        } else {
            (m_old - m_new).exp()
        };
        let mv = _mm256_set1_ps(m_new);
        let mut sum = _mm256_setzero_ps();
        let mut c = 0;
        while c < n8 {
            // exp(-inf) comes out exactly 0 (clamped to -88, whose 2^n underflows to 0).
            let e = crate::expf_approx_avx2(_mm256_sub_ps(_mm256_loadu_ps(s.as_ptr().add(c)), mv));
            _mm256_storeu_ps(p.as_mut_ptr().add(c), e);
            sum = _mm256_add_ps(sum, e);
            c += 8;
        }
        p[n8..nmax8].fill(0.0);
        *l = *l * alpha + hsum(sum);
        *m = m_new;
        alpha
    }

    /// `o0 = o0 * a0 + Σ_t p0[t] v[t]`, `o1` likewise, over keys `0..n` — 32 output floats of
    /// each row in registers at a time, every V load feeding both rows.
    #[target_feature(enable = "avx,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn pv2(
        o0: *mut f32,
        o1: *mut f32,
        a0: f32,
        a1: f32,
        p0: &[f32; SP],
        p1: &[f32; SP],
        v: *const f32,
        hd: usize,
        n: usize,
    ) {
        let va0 = _mm256_set1_ps(a0);
        let va1 = _mm256_set1_ps(a1);
        let mut dc = 0;
        while dc < hd {
            let mut c0 = _mm256_mul_ps(_mm256_loadu_ps(o0.add(dc)), va0);
            let mut c1 = _mm256_mul_ps(_mm256_loadu_ps(o0.add(dc + 8)), va0);
            let mut c2 = _mm256_mul_ps(_mm256_loadu_ps(o0.add(dc + 16)), va0);
            let mut c3 = _mm256_mul_ps(_mm256_loadu_ps(o0.add(dc + 24)), va0);
            let mut e0 = _mm256_mul_ps(_mm256_loadu_ps(o1.add(dc)), va1);
            let mut e1 = _mm256_mul_ps(_mm256_loadu_ps(o1.add(dc + 8)), va1);
            let mut e2 = _mm256_mul_ps(_mm256_loadu_ps(o1.add(dc + 16)), va1);
            let mut e3 = _mm256_mul_ps(_mm256_loadu_ps(o1.add(dc + 24)), va1);
            let mut vr = v.add(dc);
            for t in 0..n {
                let b0 = _mm256_set1_ps(*p0.get_unchecked(t));
                let b1 = _mm256_set1_ps(*p1.get_unchecked(t));
                let w = _mm256_loadu_ps(vr);
                c0 = _mm256_fmadd_ps(b0, w, c0);
                e0 = _mm256_fmadd_ps(b1, w, e0);
                let w = _mm256_loadu_ps(vr.add(8));
                c1 = _mm256_fmadd_ps(b0, w, c1);
                e1 = _mm256_fmadd_ps(b1, w, e1);
                let w = _mm256_loadu_ps(vr.add(16));
                c2 = _mm256_fmadd_ps(b0, w, c2);
                e2 = _mm256_fmadd_ps(b1, w, e2);
                let w = _mm256_loadu_ps(vr.add(24));
                c3 = _mm256_fmadd_ps(b0, w, c3);
                e3 = _mm256_fmadd_ps(b1, w, e3);
                vr = vr.add(hd);
            }
            _mm256_storeu_ps(o0.add(dc), c0);
            _mm256_storeu_ps(o0.add(dc + 8), c1);
            _mm256_storeu_ps(o0.add(dc + 16), c2);
            _mm256_storeu_ps(o0.add(dc + 24), c3);
            _mm256_storeu_ps(o1.add(dc), e0);
            _mm256_storeu_ps(o1.add(dc + 8), e1);
            _mm256_storeu_ps(o1.add(dc + 16), e2);
            _mm256_storeu_ps(o1.add(dc + 24), e3);
            dc += 32;
        }
    }

    const _: () = assert!(KT % 8 == 0);
}

#[cfg(target_arch = "aarch64")]
mod simd {
    use super::{KT, SP};
    use std::arch::aarch64::*;

    pub fn supported() -> bool {
        true
    }

    /// The four vectors' sums.
    #[inline(always)]
    unsafe fn hsum4(a: float32x4_t, b: float32x4_t, c: float32x4_t, d: float32x4_t) -> float32x4_t {
        vpaddq_f32(vpaddq_f32(a, b), vpaddq_f32(c, d))
    }

    /// As the x86 `dots2`: 4-float steps, two rows × four keys of accumulators.
    #[target_feature(enable = "neon")]
    pub unsafe fn dots2(
        q0: *const f32,
        q1: *const f32,
        k: *const f32,
        hd: usize,
        n: usize,
        scale: f32,
        s: &mut [[f32; SP]; 2],
    ) {
        let sc = vdupq_n_f32(scale);
        let mut t = 0;
        while t < n {
            let k0 = k.add(t * hd);
            let k1 = k.add((t + 1).min(n - 1) * hd);
            let k2 = k.add((t + 2).min(n - 1) * hd);
            let k3 = k.add((t + 3).min(n - 1) * hd);
            let z = vdupq_n_f32(0.0);
            let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
            let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
            let mut d = 0;
            while d < hd {
                let x0 = vld1q_f32(q0.add(d));
                let x1 = vld1q_f32(q1.add(d));
                let w = vld1q_f32(k0.add(d));
                a0 = vfmaq_f32(a0, x0, w);
                b0 = vfmaq_f32(b0, x1, w);
                let w = vld1q_f32(k1.add(d));
                a1 = vfmaq_f32(a1, x0, w);
                b1 = vfmaq_f32(b1, x1, w);
                let w = vld1q_f32(k2.add(d));
                a2 = vfmaq_f32(a2, x0, w);
                b2 = vfmaq_f32(b2, x1, w);
                let w = vld1q_f32(k3.add(d));
                a3 = vfmaq_f32(a3, x0, w);
                b3 = vfmaq_f32(b3, x1, w);
                d += 4;
            }
            vst1q_f32(
                s[0].as_mut_ptr().add(t),
                vmulq_f32(hsum4(a0, a1, a2, a3), sc),
            );
            vst1q_f32(
                s[1].as_mut_ptr().add(t),
                vmulq_f32(hsum4(b0, b1, b2, b3), sc),
            );
            t += 4;
        }
    }

    /// As the x86 `softmax_row`, 4 lanes a step (still padded to 8 so the callers agree).
    #[target_feature(enable = "neon")]
    pub unsafe fn softmax_row(
        s: &mut [f32; SP],
        p: &mut [f32; SP],
        n: usize,
        nmax: usize,
        m: &mut f32,
        l: &mut f32,
    ) -> f32 {
        let nmax8 = (nmax + 7) & !7;
        if n == 0 {
            p[..nmax8].fill(0.0);
            return 1.0;
        }
        let n8 = (n + 7) & !7;
        s[n..n8].fill(f32::NEG_INFINITY);
        let mut mx = vdupq_n_f32(f32::NEG_INFINITY);
        let mut c = 0;
        while c < n8 {
            mx = vmaxq_f32(mx, vld1q_f32(s.as_ptr().add(c)));
            c += 4;
        }
        let m_old = *m;
        let m_new = m_old.max(vmaxvq_f32(mx));
        let alpha = if m_old == f32::NEG_INFINITY {
            0.0
        } else {
            (m_old - m_new).exp()
        };
        let mv = vdupq_n_f32(m_new);
        let mut sum = vdupq_n_f32(0.0);
        let mut c = 0;
        while c < n8 {
            // exp(-inf) comes out exactly 0 (clamped to -88, whose 2^n underflows to 0).
            let e = crate::expf_approx_neon(vsubq_f32(vld1q_f32(s.as_ptr().add(c)), mv));
            vst1q_f32(p.as_mut_ptr().add(c), e);
            sum = vaddq_f32(sum, e);
            c += 4;
        }
        p[n8..nmax8].fill(0.0);
        *l = *l * alpha + vaddvq_f32(sum);
        *m = m_new;
        alpha
    }

    /// As the x86 `pv2`: 32 floats of each row = 8 + 8 accumulators (of NEON's 32 registers).
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn pv2(
        o0: *mut f32,
        o1: *mut f32,
        a0: f32,
        a1: f32,
        p0: &[f32; SP],
        p1: &[f32; SP],
        v: *const f32,
        hd: usize,
        n: usize,
    ) {
        let mut dc = 0;
        while dc < hd {
            let mut c = [vdupq_n_f32(0.0); 8];
            let mut e = [vdupq_n_f32(0.0); 8];
            for i in 0..8 {
                c[i] = vmulq_n_f32(vld1q_f32(o0.add(dc + 4 * i)), a0);
                e[i] = vmulq_n_f32(vld1q_f32(o1.add(dc + 4 * i)), a1);
            }
            let mut vr = v.add(dc);
            for t in 0..n {
                let b0 = *p0.get_unchecked(t);
                let b1 = *p1.get_unchecked(t);
                for i in 0..8 {
                    let w = vld1q_f32(vr.add(4 * i));
                    c[i] = vfmaq_n_f32(c[i], w, b0);
                    e[i] = vfmaq_n_f32(e[i], w, b1);
                }
                vr = vr.add(hd);
            }
            for i in 0..8 {
                vst1q_f32(o0.add(dc + 4 * i), c[i]);
                vst1q_f32(o1.add(dc + 4 * i), e[i]);
            }
            dc += 32;
        }
    }

    const _: () = assert!(KT % 8 == 0);
}

/// Where a kv head's K / V rows come from: f32 rows used in place, or f16 / bf16 bit rows,
/// or int8 rows with one scale a row (the Q8_0 K/V cache), converted a tile at a time.
#[derive(Clone, Copy)]
enum Src {
    F32 {
        k: *const f32,
        v: *const f32,
    },
    Half {
        k: *const u16,
        v: *const u16,
        bf16: bool,
    },
    Q8 {
        k: *const i8,
        ks: *const f32,
        v: *const i8,
        vs: *const f32,
    },
}

impl Src {
    /// The same source moved to element `off` (a kv head's row 0, a multiple of `hd`).
    unsafe fn at(self, off: usize, hd: usize) -> Src {
        match self {
            Src::F32 { k, v } => Src::F32 {
                k: k.add(off),
                v: v.add(off),
            },
            Src::Half { k, v, bf16 } => Src::Half {
                k: k.add(off),
                v: v.add(off),
                bf16,
            },
            Src::Q8 { k, ks, v, vs } => Src::Q8 {
                k: k.add(off),
                ks: ks.add(off / hd),
                v: v.add(off),
                vs: vs.add(off / hd),
            },
        }
    }
}

/// `dst[d] = src[d] * s` — one int8 K/V row back to f32 (vectorized inside [`core`]'s
/// target features).
#[inline(always)]
fn deq_i8_row(src: &[i8], s: f32, dst: &mut [f32]) {
    for (d, &q) in dst.iter_mut().zip(src) {
        *d = q as f32 * s;
    }
}

// SAFETY: as `Sp` — read-only inputs carried into the rayon closures.
unsafe impl Send for Src {}
unsafe impl Sync for Src {}

#[derive(Clone, Copy)]
struct Sp<T>(T);
// SAFETY: the pointers are only dereferenced inside tasks that touch disjoint output rows /
// read-only inputs; the wrapper just carries them into the rayon closure.
unsafe impl<T> Send for Sp<T> {}
unsafe impl<T> Sync for Sp<T> {}

/// Where key `t` of a kv head sits: `row(t)` elements past the head's row 0 — row `t` of a
/// contiguous cache (`rs` the row stride), or row `t % ring` of a ring of `ring` rows, or,
/// with `keys` (non-null), row `keys[t]`: the `t`-th of a picked subset of positions.
#[derive(Clone, Copy)]
struct Geo {
    rs: usize,
    ring: usize,
    keys: *const u32,
}

// SAFETY: `keys` is a read-only list the caller keeps alive for the call.
unsafe impl Send for Geo {}
unsafe impl Sync for Geo {}

impl Geo {
    #[inline(always)]
    fn row(self, t: usize) -> usize {
        if !self.keys.is_null() {
            // SAFETY: `t` indexes the caller's key list (decode_src bounds it).
            return unsafe { *self.keys.add(t) } as usize * self.rs;
        }
        (if self.ring > 0 { t % self.ring } else { t }) * self.rs
    }
}

/// Rows `q[r]` (outputs `o[r]`, unnormalized, state `m[r]` / `l[r]`) against keys
/// `[t_begin, t_end)` of one kv head (`src` at its row 0, its rows placed by `geo`); row r
/// admits keys in `[lo[r], lim[r])`. Scores are `scale · q·k`, soft-capped `c·tanh(s / c)`
/// where `softcap` > 0. Key tile outer, row pairs inner, so a tile is read from cache by
/// every row (a half-precision, int8, strided or ring tile is gathered into f32 once, before
/// the rows).
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx,avx2,fma"))]
#[allow(clippy::too_many_arguments)]
unsafe fn core(
    q: &[*const f32],
    o: &[*mut f32],
    lim: &[usize],
    lo: &[usize],
    m: &mut [f32],
    l: &mut [f32],
    src: Src,
    geo: Geo,
    hd: usize,
    t_begin: usize,
    t_end: usize,
    scale: f32,
    softcap: f32,
) {
    use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
    let nr = q.len();
    let mut s = [[0f32; SP]; 2];
    let mut p = [[0f32; SP]; 2];
    let mut dummy = [0f32; 512];
    // Rows `t * hd` apart from row 0, no ring, no key list: a tile is one contiguous run.
    let flat = geo.rs == hd && geo.ring == 0 && geo.keys.is_null();
    let (mut kt, mut vt) = match src {
        Src::F32 { .. } if flat => (Vec::new(), Vec::new()),
        _ => (vec![0f32; KT * hd], vec![0f32; KT * hd]),
    };
    let mut t0 = t_begin;
    while t0 < t_end {
        let t1 = (t0 + KT).min(t_end);
        let (kb, vb) = match src {
            Src::F32 { k, v } if flat => (k.add(t0 * hd), v.add(t0 * hd)),
            Src::F32 { k, v } => {
                for t in t0..t1 {
                    let (a, r) = ((t - t0) * hd, geo.row(t));
                    std::ptr::copy_nonoverlapping(k.add(r), kt.as_mut_ptr().add(a), hd);
                    std::ptr::copy_nonoverlapping(v.add(r), vt.as_mut_ptr().add(a), hd);
                }
                (kt.as_ptr(), vt.as_ptr())
            }
            Src::Half { k, v, bf16 } => {
                // One conversion over the whole tile where it is contiguous, else a row at
                // a time.
                let runs: &mut dyn Iterator<Item = (usize, usize, usize)> = if flat {
                    &mut std::iter::once((t0 * hd, 0, (t1 - t0) * hd))
                } else {
                    &mut (t0..t1).map(|t| (geo.row(t), (t - t0) * hd, hd))
                };
                for (r, a, n) in runs {
                    let ks = std::slice::from_raw_parts(k.add(r), n);
                    let vs = std::slice::from_raw_parts(v.add(r), n);
                    if bf16 {
                        ks.reinterpret_cast::<half::bf16>()
                            .convert_to_f32_slice(&mut kt[a..a + n]);
                        vs.reinterpret_cast::<half::bf16>()
                            .convert_to_f32_slice(&mut vt[a..a + n]);
                    } else {
                        ks.reinterpret_cast::<half::f16>()
                            .convert_to_f32_slice(&mut kt[a..a + n]);
                        vs.reinterpret_cast::<half::f16>()
                            .convert_to_f32_slice(&mut vt[a..a + n]);
                    }
                }
                (kt.as_ptr(), vt.as_ptr())
            }
            Src::Q8 { k, ks, v, vs } => {
                for t in t0..t1 {
                    let (a, b) = ((t - t0) * hd, (t - t0 + 1) * hd);
                    let r = geo.row(t);
                    let kr = std::slice::from_raw_parts(k.add(r), hd);
                    let vr = std::slice::from_raw_parts(v.add(r), hd);
                    deq_i8_row(kr, *ks.add(r / hd), &mut kt[a..b]);
                    deq_i8_row(vr, *vs.add(r / hd), &mut vt[a..b]);
                }
                (kt.as_ptr(), vt.as_ptr())
            }
        };
        let mut r = 0;
        while r < nr {
            let pair = r + 1 < nr;
            let r1 = if pair { r + 1 } else { r };
            // Each row's admitted keys in this tile: `[a, b)` from the tile's start.
            let span = |r: usize| {
                let b = lim[r].min(t1).saturating_sub(t0);
                (lo[r].saturating_sub(t0).min(b), b)
            };
            let (a0, b0) = span(r);
            let (a1, b1) = if pair { span(r1) } else { (0, 0) };
            let nmax = b0.max(b1);
            if nmax > 0 {
                simd::dots2(q[r], q[r1], kb, hd, nmax, scale, &mut s);
                let [s0, s1] = &mut s;
                let [p0, p1] = &mut p;
                let n0 = mask_scores(s0, a0, b0, softcap);
                let n1 = mask_scores(s1, a1, b1, softcap);
                let w0 = simd::softmax_row(s0, p0, n0, nmax, &mut m[r], &mut l[r]);
                let (w1, o1) = if pair {
                    let w1 = simd::softmax_row(s1, p1, n1, nmax, &mut m[r1], &mut l[r1]);
                    (w1, o[r1])
                } else {
                    p1[..(nmax + 7) & !7].fill(0.0);
                    (1.0, dummy.as_mut_ptr())
                };
                simd::pv2(o[r], o1, w0, w1, p0, p1, vb, hd, nmax);
            }
            r += 2;
        }
        t0 = t1;
    }
}

/// A row's tile scores before its softmax: keys below `a` masked out (`-inf`, which the
/// softmax turns into an exact 0), keys `[a, b)` soft-capped where `softcap` > 0. Returns the
/// key count the softmax takes: `b`, or 0 where no key is admitted (all masked).
#[inline(always)]
fn mask_scores(s: &mut [f32; SP], a: usize, b: usize, softcap: f32) -> usize {
    if a >= b {
        return 0;
    }
    s[..a].fill(f32::NEG_INFINITY);
    if softcap > 0.0 {
        for x in &mut s[a..b] {
            *x = softcap * (*x / softcap).tanh();
        }
    }
    b
}

#[inline]
unsafe fn scale_row(o: *mut f32, hd: usize, f: f32) {
    for d in 0..hd {
        *o.add(d) *= f;
    }
}

/// The tasks on the decode pool ([`crate::spin_pool`]): a decode step's attention is one
/// of a few hundred short parallel calls a token, where rayon's per-call cost showed.
fn run(ntask: usize, par: bool, f: impl Fn(usize) + Sync + Send) {
    if par {
        crate::spin_pool::par_for(ntask, f);
    } else {
        (0..ntask).for_each(f);
    }
}

/// Attention beyond the plain causal form: the score scale, a soft-cap, a sliding window, a
/// chunk mask and per-head sink logits.
#[derive(Clone, Copy, Debug)]
pub struct Opts<'a> {
    /// Score scale (`1/sqrt(head_dim)` in the plain form).
    pub scale: f32,
    /// `c` of the score soft-cap `c·tanh(s / c)` (Gemma 2); 0 = none.
    pub softcap: f32,
    /// A query at position p admits keys `> p - window` (sliding-window layers); 0 = every
    /// earlier key.
    pub window: usize,
    /// A query at p admits keys `>= p / chunk * chunk` (Llama 4's chunked attention); 0 =
    /// none.
    pub chunk: usize,
    /// One logit per query head that joins the softmax's denominator with no value
    /// (attention sinks).
    pub sinks: Option<&'a [f32]>,
    /// Keys up to this many positions AFTER the query are admitted too, among those of the
    /// call (a bidirectional encoder: `usize::MAX` = every key, a symmetric window `w` =
    /// `w - 1` beside `window: w`); 0 = causal. Prefill only: a decode query is the last key.
    pub future: usize,
}

impl Opts<'_> {
    /// Plain causal attention: scale `1/sqrt(head_dim)`, nothing else.
    pub fn plain(head_dim: usize) -> Self {
        Self {
            scale: 1.0 / (head_dim as f32).sqrt(),
            softcap: 0.0,
            window: 0,
            chunk: 0,
            sinks: None,
            future: 0,
        }
    }

    /// The first key a query at position `p` admits.
    #[inline]
    fn lo(&self, p: usize) -> usize {
        let a = if self.window > 0 {
            (p + 1).saturating_sub(self.window)
        } else {
            0
        };
        // Chunked attention: not before the query's own chunk (chunk 0 = none).
        match p.checked_div(self.chunk) {
            Some(c) => a.max(c * self.chunk),
            None => a,
        }
    }

    /// `1 / (l + exp(sink - m))`: the normalizer of query head `h`'s output, its sink logit
    /// in the denominator where there is one.
    #[inline]
    fn norm(&self, h: usize, m: f32, l: f32) -> f32 {
        let den = match self.sinks {
            // m = -inf (no key) makes the sink term +inf: the output is 0, as it should be.
            Some(sk) => l + (sk[h] - m).exp(),
            None => l,
        };
        if den > 0.0 {
            1.0 / den
        } else {
            0.0
        }
    }
}

/// Where a K / V cache keeps its rows, in elements: kv head h's row 0 at `h * head_stride`,
/// the rows of consecutive positions `row_stride` apart — position t's at row `t % ring` on a
/// ring of `ring` rows (0: row t).
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub head_stride: usize,
    pub row_stride: usize,
    pub ring: usize,
}

impl Layout {
    /// `[n_kv_heads, max_ctx, head_dim]`: the layout the entry points without one take.
    pub fn head_major(max_ctx: usize, head_dim: usize) -> Self {
        Self {
            head_stride: max_ctx * head_dim,
            row_stride: head_dim,
            ring: 0,
        }
    }

    /// `[position][n_kv_heads * head_dim]` (each position's rows of every kv head side by
    /// side), a ring of `ring` positions where `ring` > 0.
    pub fn position_major(n_kv_heads: usize, head_dim: usize, ring: usize) -> Self {
        Self {
            head_stride: head_dim,
            row_stride: n_kv_heads * head_dim,
            ring,
        }
    }

    fn geo(&self) -> Geo {
        Geo {
            rs: self.row_stride,
            ring: self.ring,
            keys: std::ptr::null(),
        }
    }

    /// Elements a K (or V) slice must hold for the keys below `kv_end`.
    fn need(&self, n_kv_heads: usize, head_dim: usize, kv_end: usize) -> usize {
        let rows = if self.ring > 0 {
            self.ring.min(kv_end)
        } else {
            kv_end
        };
        if rows == 0 || n_kv_heads == 0 {
            return 0;
        }
        (n_kv_heads - 1) * self.head_stride + (rows - 1) * self.row_stride + head_dim
    }
}

/// Causal prefill: `n_new` queries at cache positions `kv_len_base..`, query i attending keys
/// `[0, kv_len_base + i]`. Layouts as `gqa_attention_flash_prefill` (q / out
/// `[n_new, n_heads, head_dim]`, K / V `[n_kv_heads, max_ctx, head_dim]`). Call only where
/// [`usable`] holds.
#[allow(clippy::too_many_arguments)]
pub fn prefill(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
) {
    assert!(kv_len_base + n_new <= max_ctx);
    prefill_ex(
        q,
        k,
        v,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        Layout::head_major(max_ctx, head_dim),
        kv_len_base,
        n_new,
        Opts::plain(head_dim),
    );
}

/// [`prefill`] over a cache in any [`Layout`], with [`Opts`].
#[allow(clippy::too_many_arguments)]
pub fn prefill_ex(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    layout: Layout,
    kv_len_base: usize,
    n_new: usize,
    opts: Opts<'_>,
) {
    let need = layout.need(n_kv_heads, head_dim, kv_len_base + n_new);
    assert!(k.len() >= need && v.len() >= need);
    let src = Src::F32 {
        k: k.as_ptr(),
        v: v.as_ptr(),
    };
    prefill_src(
        q,
        src,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        layout,
        kv_len_base,
        n_new,
        opts,
    );
}

/// [`prefill`] over an f16 (`bf16 = false`) or bf16 cache given as its bit patterns, same
/// layout.
#[allow(clippy::too_many_arguments)]
pub fn prefill_half(
    q: &[f32],
    k: &[u16],
    v: &[u16],
    bf16: bool,
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
) {
    assert!(kv_len_base + n_new <= max_ctx);
    prefill_half_ex(
        q,
        k,
        v,
        bf16,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        Layout::head_major(max_ctx, head_dim),
        kv_len_base,
        n_new,
        Opts::plain(head_dim),
    );
}

/// [`prefill_half`] over a cache in any [`Layout`], with [`Opts`].
#[allow(clippy::too_many_arguments)]
pub fn prefill_half_ex(
    q: &[f32],
    k: &[u16],
    v: &[u16],
    bf16: bool,
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    layout: Layout,
    kv_len_base: usize,
    n_new: usize,
    opts: Opts<'_>,
) {
    let need = layout.need(n_kv_heads, head_dim, kv_len_base + n_new);
    assert!(k.len() >= need && v.len() >= need);
    let src = Src::Half {
        k: k.as_ptr(),
        v: v.as_ptr(),
        bf16,
    };
    prefill_src(
        q,
        src,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        layout,
        kv_len_base,
        n_new,
        opts,
    );
}

/// [`prefill`] over a Q8_0 K/V cache: int8 rows `[n_kv_heads, max_ctx, head_dim]` with one
/// f32 scale a row (`[n_kv_heads, max_ctx]`).
#[allow(clippy::too_many_arguments)]
pub fn prefill_q8(
    q: &[f32],
    k: &[i8],
    k_scales: &[f32],
    v: &[i8],
    v_scales: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
) {
    assert!(k.len() >= n_kv_heads * max_ctx * head_dim);
    assert!(v.len() >= n_kv_heads * max_ctx * head_dim);
    assert!(k_scales.len() >= n_kv_heads * max_ctx && v_scales.len() >= n_kv_heads * max_ctx);
    assert!(kv_len_base + n_new <= max_ctx);
    let src = Src::Q8 {
        k: k.as_ptr(),
        ks: k_scales.as_ptr(),
        v: v.as_ptr(),
        vs: v_scales.as_ptr(),
    };
    prefill_src(
        q,
        src,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        Layout::head_major(max_ctx, head_dim),
        kv_len_base,
        n_new,
        Opts::plain(head_dim),
    );
}

#[allow(clippy::too_many_arguments)]
fn prefill_src(
    q: &[f32],
    src: Src,
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    layout: Layout,
    kv_len_base: usize,
    n_new: usize,
    opts: Opts<'_>,
) {
    assert!(usable(head_dim));
    assert!(n_heads % n_kv_heads == 0);
    assert!(q.len() >= n_new * n_heads * head_dim && out.len() >= n_new * n_heads * head_dim);
    assert!(opts.sinks.is_none_or(|sk| sk.len() >= n_heads));
    if n_new == 0 {
        return;
    }
    if layout.ring > 0 {
        // Every query of the call must find its keys still in the ring.
        assert!(kv_len_base + n_new - opts.lo(kv_len_base) <= layout.ring);
    }
    let g = n_heads / n_kv_heads;
    let hd = head_dim;
    let geo = layout.geo();
    // One past the last key a query at `p` admits: itself, or up to `future` later keys of
    // the call.
    let kv_end = kv_len_base + n_new;
    let lim_of = |p: usize| (p + 1).saturating_add(opts.future).min(kv_end);
    let threads = rayon::current_num_threads().max(1);
    // Keys a query sees on average: the earlier ones (half the call's, causal) and up to
    // `future` later ones — a bidirectional encoder's query sees every key of the call, and
    // counted as causal its 23-row calls (EmbeddingGemma) ran on one thread.
    let avg_keys = kv_len_base + n_new.min(n_new.div_ceil(2).saturating_add(opts.future));
    let work = n_heads * n_new * avg_keys * hd;
    let par = threads > 1 && work >= PAR_MIN;
    let mut qb = (ROWS_TARGET / g).clamp(1, n_new);
    if par {
        // Two tasks a thread at least: the causal blocks differ in cost and stealing evens it.
        while qb > 1 && n_kv_heads * n_new.div_ceil(qb) < 2 * threads {
            qb = qb.div_ceil(2);
        }
    }
    let nqb = n_new.div_ceil(qb);
    let (qp, op) = (Sp(q.as_ptr()), Sp(out.as_mut_ptr()));
    run(n_kv_heads * nqb, par, move |i| {
        let (qp, op) = (qp, op);
        // The latest query blocks (most keys) first.
        let b = nqb - 1 - i / n_kv_heads;
        let kvh = i % n_kv_heads;
        let qa = b * qb;
        let qe = (qa + qb).min(n_new);
        let rows = (qe - qa) * g;
        let mut qr = Vec::with_capacity(rows);
        let mut or = Vec::with_capacity(rows);
        let mut lim = Vec::with_capacity(rows);
        let mut lo = Vec::with_capacity(rows);
        for qi in qa..qe {
            let p = kv_len_base + qi;
            for gi in 0..g {
                let off = (qi * n_heads + kvh * g + gi) * hd;
                // SAFETY: in bounds by the asserts; this task's rows are its own.
                unsafe {
                    qr.push(qp.0.add(off));
                    let o = op.0.add(off);
                    std::ptr::write_bytes(o, 0, hd);
                    or.push(o);
                }
                lim.push(lim_of(p));
                lo.push(opts.lo(p));
            }
        }
        let mut m = vec![f32::NEG_INFINITY; rows];
        let mut l = vec![0f32; rows];
        // `lo` never decreases with the position: the block's first query admits the
        // earliest key any of its rows does.
        let t_begin = opts.lo(kv_len_base + qa);
        // SAFETY: usable() checked the CPU features; the callers checked the cache holds
        // every key below kv_len_base + qe in `layout`.
        unsafe {
            core(
                &qr,
                &or,
                &lim,
                &lo,
                &mut m,
                &mut l,
                src.at(kvh * layout.head_stride, hd),
                geo,
                hd,
                t_begin,
                lim_of(kv_len_base + qe - 1),
                opts.scale,
                opts.softcap,
            );
            for r in 0..rows {
                let h = kvh * g + r % g;
                scale_row(or[r], hd, opts.norm(h, m[r], l[r]));
            }
        }
    });
}

/// Single-query decode over keys `0..kv_len`, layouts as `gqa_attention_flash_decode`. Splits
/// the keys of each kv head across tasks when the kv heads alone cannot fill the pool, then
/// combines the parts' softmax states. Call only where [`usable`] holds.
#[allow(clippy::too_many_arguments)]
pub fn decode(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
) {
    assert!(kv_len <= max_ctx);
    decode_ex(
        q,
        k,
        v,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        Layout::head_major(max_ctx, head_dim),
        kv_len,
        Opts::plain(head_dim),
    );
}

/// [`decode`] over a cache in any [`Layout`], with [`Opts`] (the query at position
/// `kv_len - 1`).
#[allow(clippy::too_many_arguments)]
pub fn decode_ex(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    layout: Layout,
    kv_len: usize,
    opts: Opts<'_>,
) {
    let need = layout.need(n_kv_heads, head_dim, kv_len);
    assert!(k.len() >= need && v.len() >= need);
    let src = Src::F32 {
        k: k.as_ptr(),
        v: v.as_ptr(),
    };
    decode_src(
        q, src, out, n_heads, n_kv_heads, head_dim, layout, kv_len, opts, None,
    );
}

/// [`decode`] over an f16 (`bf16 = false`) or bf16 cache given as its bit patterns, same
/// layout.
#[allow(clippy::too_many_arguments)]
pub fn decode_half(
    q: &[f32],
    k: &[u16],
    v: &[u16],
    bf16: bool,
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
) {
    assert!(kv_len <= max_ctx);
    decode_half_ex(
        q,
        k,
        v,
        bf16,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        Layout::head_major(max_ctx, head_dim),
        kv_len,
        Opts::plain(head_dim),
    );
}

/// [`decode_half`] over a cache in any [`Layout`], with [`Opts`].
#[allow(clippy::too_many_arguments)]
pub fn decode_half_ex(
    q: &[f32],
    k: &[u16],
    v: &[u16],
    bf16: bool,
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    layout: Layout,
    kv_len: usize,
    opts: Opts<'_>,
) {
    let need = layout.need(n_kv_heads, head_dim, kv_len);
    assert!(k.len() >= need && v.len() >= need);
    let src = Src::Half {
        k: k.as_ptr(),
        v: v.as_ptr(),
        bf16,
    };
    decode_src(
        q, src, out, n_heads, n_kv_heads, head_dim, layout, kv_len, opts, None,
    );
}

/// [`decode`] over a Q8_0 K/V cache, layouts as [`prefill_q8`].
#[allow(clippy::too_many_arguments)]
pub fn decode_q8(
    q: &[f32],
    k: &[i8],
    k_scales: &[f32],
    v: &[i8],
    v_scales: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
) {
    assert!(k.len() >= n_kv_heads * max_ctx * head_dim);
    assert!(v.len() >= n_kv_heads * max_ctx * head_dim);
    assert!(k_scales.len() >= n_kv_heads * max_ctx && v_scales.len() >= n_kv_heads * max_ctx);
    assert!(kv_len <= max_ctx);
    let src = Src::Q8 {
        k: k.as_ptr(),
        ks: k_scales.as_ptr(),
        v: v.as_ptr(),
        vs: v_scales.as_ptr(),
    };
    decode_src(
        q,
        src,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        Layout::head_major(max_ctx, head_dim),
        kv_len,
        Opts::plain(head_dim),
        None,
    );
}

/// Single-query decode over an f16 (`bf16 = false`) or bf16 cache in a ring-free [`Layout`],
/// admitting only the key positions `keys` (distinct, any order) — a sparse attention's
/// picks (Qwen4's QSA indexer). `opts.window` / `opts.chunk` must be 0 (the picks are the
/// mask); the scale, soft-cap and sinks apply.
#[allow(clippy::too_many_arguments)]
pub fn decode_half_keys(
    q: &[f32],
    k: &[u16],
    v: &[u16],
    bf16: bool,
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    layout: Layout,
    keys: &[u32],
    opts: Opts<'_>,
) {
    assert!(layout.ring == 0 && opts.window == 0 && opts.chunk == 0);
    let end = keys.iter().map(|&t| t as usize + 1).max().unwrap_or(0);
    let need = layout.need(n_kv_heads, head_dim, end);
    assert!(k.len() >= need && v.len() >= need);
    let src = Src::Half {
        k: k.as_ptr(),
        v: v.as_ptr(),
        bf16,
    };
    decode_src(
        q,
        src,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        layout,
        keys.len(),
        opts,
        Some(keys),
    );
}

/// The decode over keys `0..kv_len` — or, with `keys`, over the positions `keys[0..kv_len]`
/// (`kv_len = keys.len()`, the window and chunk masks not applied).
#[allow(clippy::too_many_arguments)]
fn decode_src(
    q: &[f32],
    src: Src,
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    layout: Layout,
    kv_len: usize,
    opts: Opts<'_>,
    keys: Option<&[u32]>,
) {
    assert!(usable(head_dim));
    assert!(n_heads % n_kv_heads == 0);
    assert!(q.len() >= n_heads * head_dim && out.len() >= n_heads * head_dim);
    assert!(opts.sinks.is_none_or(|sk| sk.len() >= n_heads));
    assert!(keys.is_none_or(|ks| ks.len() == kv_len));
    let hd = head_dim;
    if kv_len == 0 {
        out[..n_heads * hd].fill(0.0);
        return;
    }
    // The keys the query (at kv_len - 1) admits; every head admits the same ones. A key
    // list is indexed from 0, unmasked.
    let kv_lo = if keys.is_some() {
        0
    } else {
        opts.lo(kv_len - 1)
    };
    if layout.ring > 0 {
        assert!(kv_len - kv_lo <= layout.ring);
    }
    let span = kv_len - kv_lo;
    let g = n_heads / n_kv_heads;
    let mut geo = layout.geo();
    if let Some(ks) = keys {
        geo.keys = ks.as_ptr();
    }
    let threads = rayon::current_num_threads().max(1);
    let par = threads > 1 && n_heads * span * hd >= PAR_MIN;
    let splits = if par {
        threads.div_ceil(n_kv_heads).min(span.div_ceil(KT)).max(1)
    } else {
        1
    };
    let chunk = span.div_ceil(splits);
    let splits = span.div_ceil(chunk);
    let qp = Sp(q.as_ptr());
    if splits == 1 {
        let op = Sp(out.as_mut_ptr());
        run(n_kv_heads, par, move |kvh| {
            let (qp, op) = (qp, op);
            let mut qr = Vec::with_capacity(g);
            let mut or = Vec::with_capacity(g);
            for gi in 0..g {
                let off = (kvh * g + gi) * hd;
                // SAFETY: in bounds; each task owns its group's output rows.
                unsafe {
                    qr.push(qp.0.add(off));
                    let o = op.0.add(off);
                    std::ptr::write_bytes(o, 0, hd);
                    or.push(o);
                }
            }
            let lim = vec![kv_len; g];
            let lo = vec![kv_lo; g];
            let mut m = vec![f32::NEG_INFINITY; g];
            let mut l = vec![0f32; g];
            // SAFETY: features checked by usable(); the callers checked the keys exist.
            unsafe {
                core(
                    &qr,
                    &or,
                    &lim,
                    &lo,
                    &mut m,
                    &mut l,
                    src.at(kvh * layout.head_stride, hd),
                    geo,
                    hd,
                    kv_lo,
                    kv_len,
                    opts.scale,
                    opts.softcap,
                );
                for gi in 0..g {
                    scale_row(or[gi], hd, opts.norm(kvh * g + gi, m[gi], l[gi]));
                }
            }
        });
        return;
    }
    // Parts: head h's split s at acc[(h * splits + s) * hd ..], its state at ms / ls[h * splits + s].
    let mut acc = vec![0f32; n_heads * splits * hd];
    let mut ms = vec![f32::NEG_INFINITY; n_heads * splits];
    let mut ls = vec![0f32; n_heads * splits];
    {
        let (ap, mp, lp) = (
            Sp(acc.as_mut_ptr()),
            Sp(ms.as_mut_ptr()),
            Sp(ls.as_mut_ptr()),
        );
        run(n_kv_heads * splits, par, move |i| {
            let (qp, ap, mp, lp) = (qp, ap, mp, lp);
            let kvh = i / splits;
            let sidx = i % splits;
            let t0 = kv_lo + sidx * chunk;
            let t1 = (t0 + chunk).min(kv_len);
            let mut qr = Vec::with_capacity(g);
            let mut or = Vec::with_capacity(g);
            for gi in 0..g {
                let h = kvh * g + gi;
                // SAFETY: in bounds; part (h, sidx) belongs to this task alone (acc is zeroed).
                unsafe {
                    qr.push(qp.0.add(h * hd));
                    or.push(ap.0.add((h * splits + sidx) * hd));
                }
            }
            let lim = vec![t1; g];
            let lo = vec![t0; g];
            let mut m = vec![f32::NEG_INFINITY; g];
            let mut l = vec![0f32; g];
            // SAFETY: as above.
            unsafe {
                core(
                    &qr,
                    &or,
                    &lim,
                    &lo,
                    &mut m,
                    &mut l,
                    src.at(kvh * layout.head_stride, hd),
                    geo,
                    hd,
                    t0,
                    t1,
                    opts.scale,
                    opts.softcap,
                );
                for gi in 0..g {
                    let j = (kvh * g + gi) * splits + sidx;
                    *mp.0.add(j) = m[gi];
                    *lp.0.add(j) = l[gi];
                }
            }
        });
    }
    for h in 0..n_heads {
        let st = h * splits;
        let mx = ms[st..st + splits]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let o = &mut out[h * hd..(h + 1) * hd];
        o.fill(0.0);
        let mut lt = 0f32;
        for s in 0..splits {
            if ms[st + s] == f32::NEG_INFINITY {
                continue;
            }
            let w = (ms[st + s] - mx).exp();
            lt += w * ls[st + s];
            let a = &acc[(st + s) * hd..(st + s + 1) * hd];
            for d in 0..hd {
                o[d] += w * a[d];
            }
        }
        let inv = opts.norm(h, mx, lt);
        for x in o.iter_mut() {
            *x *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(n: usize, seed: u32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x % 20001) as f32 / 10000.0 - 1.0
            })
            .collect()
    }

    fn check(a: &[f32], b: &[f32], what: &str) {
        let amax = b.iter().fold(0f32, |m, x| m.max(x.abs()));
        let err = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            err <= 1e-5 * amax.max(1e-3),
            "{what}: max err {err} (amax {amax})"
        );
    }

    #[test]
    fn tiled_matches_scalar_reference() {
        if !usable(64) {
            return;
        }
        // (n_heads, n_kv, head_dim, max_ctx, base, n_new)
        for &(nh, nkv, hd, mc, base, nn) in &[
            (16usize, 8usize, 128usize, 200usize, 0usize, 37usize),
            (8, 2, 64, 300, 100, 5),
            (4, 4, 64, 80, 0, 1),
            (32, 8, 128, 160, 70, 90),
            (6, 2, 96, 40, 3, 17),
        ] {
            // q / k amplitude 3 so the softmax is far from uniform
            let q: Vec<f32> = fill(nn * nh * hd, 1).iter().map(|x| 3.0 * x).collect();
            let k: Vec<f32> = fill(nkv * mc * hd, 2).iter().map(|x| 3.0 * x).collect();
            let v = fill(nkv * mc * hd, 3);
            let mut want = vec![0f32; nn * nh * hd];
            crate::gqa_attention_flash_prefill_scalar(
                &q, &k, &v, &mut want, nh, nkv, hd, mc, base, nn, 0, 0.0,
            );
            let mut got = vec![f32::NAN; nn * nh * hd];
            prefill(&q, &k, &v, &mut got, nh, nkv, hd, mc, base, nn);
            check(
                &got,
                &want,
                &format!("prefill {nh}/{nkv}/{hd} base {base} n {nn}"),
            );
        }
        for &(nh, nkv, hd, mc, kvl) in &[
            (16usize, 8usize, 128usize, 1024usize, 700usize),
            (32, 8, 128, 4096, 4000),
            (4, 4, 64, 8, 3),
            (8, 1, 64, 600, 513),
        ] {
            let q: Vec<f32> = fill(nh * hd, 4).iter().map(|x| 3.0 * x).collect();
            let k: Vec<f32> = fill(nkv * mc * hd, 5).iter().map(|x| 3.0 * x).collect();
            let v = fill(nkv * mc * hd, 6);
            let mut want = vec![0f32; nh * hd];
            crate::gqa_attention_flash_decode_scalar(
                &q, &k, &v, &mut want, nh, nkv, hd, mc, kvl, 0, 0.0,
            );
            let mut got = vec![f32::NAN; nh * hd];
            decode(&q, &k, &v, &mut got, nh, nkv, hd, mc, kvl);
            check(&got, &want, &format!("decode {nh}/{nkv}/{hd} kv {kvl}"));
        }
    }

    /// The direct form of [`Opts`] over per-position K / V rows `kr` / `vr`
    /// (`[pos][n_kv * hd]`): query row `qi` at position `base + qi`.
    #[allow(clippy::too_many_arguments)]
    fn reference_ex(
        q: &[f32],
        kr: &[f32],
        vr: &[f32],
        nh: usize,
        nkv: usize,
        hd: usize,
        base: usize,
        nn: usize,
        o: &Opts<'_>,
    ) -> Vec<f32> {
        let g = nh / nkv;
        let mut out = vec![0f32; nn * nh * hd];
        for qi in 0..nn {
            let p = base + qi;
            for h in 0..nh {
                let kvh = h / g;
                let qv = &q[(qi * nh + h) * hd..][..hd];
                let hi = p.saturating_add(o.future).min(base + nn - 1);
                let keys: Vec<usize> = (o.lo(p)..=hi).collect();
                let sc: Vec<f64> = keys
                    .iter()
                    .map(|&t| {
                        let kv = &kr[(t * nkv + kvh) * hd..][..hd];
                        let d: f64 = qv.iter().zip(kv).map(|(a, b)| *a as f64 * *b as f64).sum();
                        let s = d * o.scale as f64;
                        if o.softcap > 0.0 {
                            o.softcap as f64 * (s / o.softcap as f64).tanh()
                        } else {
                            s
                        }
                    })
                    .collect();
                let sink = o.sinks.map(|sk| sk[h] as f64);
                let mx = sc
                    .iter()
                    .copied()
                    .chain(sink)
                    .fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let den: f64 = w.iter().sum::<f64>() + sink.map_or(0.0, |s| (s - mx).exp());
                let or = &mut out[(qi * nh + h) * hd..][..hd];
                for (j, &t) in keys.iter().enumerate() {
                    let vv = &vr[(t * nkv + kvh) * hd..][..hd];
                    for d in 0..hd {
                        or[d] += (w[j] / den * vv[d] as f64) as f32;
                    }
                }
            }
        }
        out
    }

    /// Window, chunk, soft-cap, sinks and a non-default scale over a position-major ring
    /// cache (f32 and f16) and a head-major one, prefill and decode (split and unsplit).
    #[test]
    fn opts_and_layouts_match_reference() {
        if !usable(64) {
            return;
        }
        let sinks: Vec<f32> = fill(16, 21).iter().map(|x| 2.0 * x).collect();
        let cases: [(usize, usize, usize, usize, usize, Opts<'_>); 7] = [
            // (n_heads, n_kv, hd, base, n_new, opts)
            (
                8,
                2,
                64,
                30,
                40,
                Opts {
                    scale: 0.11,
                    softcap: 0.0,
                    window: 24,
                    chunk: 0,
                    sinks: None,
                    future: 0,
                },
            ),
            (
                8,
                1,
                128,
                0,
                70,
                Opts {
                    scale: 0.09,
                    softcap: 5.0,
                    window: 0,
                    chunk: 0,
                    sinks: None,
                    future: 0,
                },
            ),
            (
                16,
                4,
                64,
                50,
                33,
                Opts {
                    scale: 0.125,
                    softcap: 0.0,
                    window: 0,
                    chunk: 16,
                    sinks: None,
                    future: 0,
                },
            ),
            (
                16,
                8,
                64,
                10,
                20,
                Opts {
                    scale: 0.125,
                    softcap: 0.0,
                    window: 9,
                    chunk: 0,
                    sinks: Some(&sinks),
                    future: 0,
                },
            ),
            (
                4,
                4,
                96,
                700,
                1,
                Opts {
                    scale: 0.1,
                    softcap: 3.0,
                    window: 300,
                    chunk: 0,
                    sinks: Some(&sinks),
                    future: 0,
                },
            ),
            // Bidirectional (an encoder's full layer): every query sees every key.
            (
                8,
                2,
                64,
                0,
                70,
                Opts {
                    scale: 0.11,
                    softcap: 0.0,
                    window: 0,
                    chunk: 0,
                    sinks: None,
                    future: usize::MAX,
                },
            ),
            // An encoder's sliding layer: |query - key| < 9.
            (
                4,
                1,
                96,
                0,
                40,
                Opts {
                    scale: 0.1,
                    softcap: 2.0,
                    window: 9,
                    chunk: 0,
                    sinks: None,
                    future: 8,
                },
            ),
        ];
        for (ci, &(nh, nkv, hd, base, nn, o)) in cases.iter().enumerate() {
            let end = base + nn;
            let q: Vec<f32> = fill(nn * nh * hd, 30 + ci as u32)
                .iter()
                .map(|x| 3.0 * x)
                .collect();
            let kr: Vec<f32> = fill(end * nkv * hd, 40 + ci as u32)
                .iter()
                .map(|x| 3.0 * x)
                .collect();
            let vr = fill(end * nkv * hd, 50 + ci as u32);
            // f16-rounded copies, so the f16 cache and its reference hold the same values.
            let r16 = |x: &[f32]| -> Vec<f32> {
                x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
            };
            let (k16r, v16r) = (r16(&kr), r16(&vr));
            let want = reference_ex(&q, &kr, &vr, nh, nkv, hd, base, nn, &o);
            let want16 = reference_ex(&q, &k16r, &v16r, nh, nkv, hd, base, nn, &o);
            // Head-major f32 cache.
            let mc = end + 3;
            let mut kh = vec![0f32; nkv * mc * hd];
            let mut vh = vec![0f32; nkv * mc * hd];
            for t in 0..end {
                for h in 0..nkv {
                    let src = (t * nkv + h) * hd;
                    let dst = (h * mc + t) * hd;
                    kh[dst..dst + hd].copy_from_slice(&kr[src..src + hd]);
                    vh[dst..dst + hd].copy_from_slice(&vr[src..src + hd]);
                }
            }
            let mut got = vec![f32::NAN; nn * nh * hd];
            let hm = Layout::head_major(mc, hd);
            if nn == 1 {
                decode_ex(&q, &kh, &vh, &mut got, nh, nkv, hd, hm, end, o);
            } else {
                prefill_ex(&q, &kh, &vh, &mut got, nh, nkv, hd, hm, base, nn, o);
            }
            check(&got, &want, &format!("case {ci} head-major f32"));
            // Position-major f16 ring: as small as the queries allow, written in order.
            let ring = if o.window > 0 { o.window + nn } else { 0 };
            let slots = if ring > 0 { ring } else { end };
            let row = nkv * hd;
            let mut kp = vec![0u16; slots * row];
            let mut vp = vec![0u16; slots * row];
            for t in 0..end {
                let sl = if ring > 0 { t % ring } else { t };
                for d in 0..row {
                    kp[sl * row + d] = half::f16::from_f32(kr[t * row + d]).to_bits();
                    vp[sl * row + d] = half::f16::from_f32(vr[t * row + d]).to_bits();
                }
            }
            let pm = Layout::position_major(nkv, hd, ring);
            let mut got = vec![f32::NAN; nn * nh * hd];
            if nn == 1 {
                decode_half_ex(&q, &kp, &vp, false, &mut got, nh, nkv, hd, pm, end, o);
            } else {
                prefill_half_ex(&q, &kp, &vp, false, &mut got, nh, nkv, hd, pm, base, nn, o);
            }
            check(
                &got,
                &want16,
                &format!("case {ci} position-major f16 ring {ring}"),
            );
            // Every query of a prefill as its own decode step: the split decode path.
            if nn > 1 {
                let mut got = vec![f32::NAN; nh * hd];
                let qi = nn - 1;
                decode_ex(
                    &q[qi * nh * hd..],
                    &kh,
                    &vh,
                    &mut got,
                    nh,
                    nkv,
                    hd,
                    hm,
                    end,
                    o,
                );
                check(
                    &got,
                    &want[qi * nh * hd..],
                    &format!("case {ci} decode of the last row"),
                );
            }
        }
        // A decode long enough to split across the pool, with a window, sinks and a cap.
        let (nh, nkv, hd, end) = (16usize, 2usize, 128usize, 3000usize);
        let o = Opts {
            scale: 0.1,
            softcap: 4.0,
            window: 2500,
            chunk: 0,
            sinks: Some(&sinks),
            future: 0,
        };
        let q: Vec<f32> = fill(nh * hd, 61).iter().map(|x| 3.0 * x).collect();
        let kr: Vec<f32> = fill(end * nkv * hd, 62).iter().map(|x| 3.0 * x).collect();
        let vr = fill(end * nkv * hd, 63);
        let want = reference_ex(&q, &kr, &vr, nh, nkv, hd, end - 1, 1, &o);
        let mut got = vec![f32::NAN; nh * hd];
        decode_ex(
            &q,
            &kr,
            &vr,
            &mut got,
            nh,
            nkv,
            hd,
            Layout::position_major(nkv, hd, 0),
            end,
            o,
        );
        check(&got, &want, "split decode position-major");
    }

    /// The f16 / bf16 cache path against the scalar reference over the same rounded values.
    #[test]
    fn half_cache_matches_scalar_reference() {
        if !usable(64) {
            return;
        }
        for bf16 in [false, true] {
            let enc = |x: &[f32]| -> (Vec<u16>, Vec<f32>) {
                let bits: Vec<u16> = x
                    .iter()
                    .map(|&v| {
                        if bf16 {
                            half::bf16::from_f32(v).to_bits()
                        } else {
                            half::f16::from_f32(v).to_bits()
                        }
                    })
                    .collect();
                let back = bits
                    .iter()
                    .map(|&b| {
                        if bf16 {
                            half::bf16::from_bits(b).to_f32()
                        } else {
                            half::f16::from_bits(b).to_f32()
                        }
                    })
                    .collect();
                (bits, back)
            };
            for &(nh, nkv, hd, mc, kvl) in &[
                (16usize, 8usize, 128usize, 1024usize, 700usize),
                (32, 8, 128, 600, 513),
                (4, 4, 64, 8, 3),
            ] {
                let q: Vec<f32> = fill(nh * hd, 7).iter().map(|x| 3.0 * x).collect();
                let k: Vec<f32> = fill(nkv * mc * hd, 8).iter().map(|x| 3.0 * x).collect();
                let (kb, kr) = enc(&k);
                let (vb, vr) = enc(&fill(nkv * mc * hd, 9));
                let mut want = vec![0f32; nh * hd];
                crate::gqa_attention_flash_decode_scalar(
                    &q, &kr, &vr, &mut want, nh, nkv, hd, mc, kvl, 0, 0.0,
                );
                let mut got = vec![f32::NAN; nh * hd];
                decode_half(&q, &kb, &vb, bf16, &mut got, nh, nkv, hd, mc, kvl);
                check(
                    &got,
                    &want,
                    &format!("decode_half bf16={bf16} {nh}/{nkv}/{hd} kv {kvl}"),
                );
            }
            let (nh, nkv, hd, mc, base, nn) =
                (16usize, 8usize, 128usize, 200usize, 40usize, 37usize);
            let q: Vec<f32> = fill(nn * nh * hd, 10).iter().map(|x| 3.0 * x).collect();
            let k: Vec<f32> = fill(nkv * mc * hd, 11).iter().map(|x| 3.0 * x).collect();
            let (kb, kr) = enc(&k);
            let (vb, vr) = enc(&fill(nkv * mc * hd, 12));
            let mut want = vec![0f32; nn * nh * hd];
            crate::gqa_attention_flash_prefill_scalar(
                &q, &kr, &vr, &mut want, nh, nkv, hd, mc, base, nn, 0, 0.0,
            );
            let mut got = vec![f32::NAN; nn * nh * hd];
            prefill_half(&q, &kb, &vb, bf16, &mut got, nh, nkv, hd, mc, base, nn);
            check(&got, &want, &format!("prefill_half bf16={bf16}"));
        }
    }

    /// The picked-key decode against an f64 softmax over just those keys: position-major f16
    /// rows, keys out of order, a list long enough to split over the pool, one of one key.
    #[test]
    fn half_key_subset_matches_scalar_reference() {
        if !usable(64) {
            return;
        }
        for &(nh, nkv, hd, len, nk) in &[
            (16usize, 2usize, 256usize, 3000usize, 2052usize),
            (8, 8, 64, 50, 7),
            (4, 2, 128, 300, 1),
        ] {
            let q: Vec<f32> = fill(nh * hd, 13).iter().map(|x| 3.0 * x).collect();
            let kf: Vec<f32> = fill(len * nkv * hd, 14).iter().map(|x| 3.0 * x).collect();
            let vf = fill(len * nkv * hd, 15);
            let kb: Vec<u16> = kf
                .iter()
                .map(|&x| half::f16::from_f32(x).to_bits())
                .collect();
            let vb: Vec<u16> = vf
                .iter()
                .map(|&x| half::f16::from_f32(x).to_bits())
                .collect();
            // Distinct (7919 is prime, no length here a multiple of it), not ascending.
            let keys: Vec<u32> = (0..nk).map(|i| ((i * 7919 + 13) % len) as u32).collect();
            let g = nh / nkv;
            let scale = 1.0 / (hd as f64).sqrt();
            let row = |b: &[u16], t: u32, kvh: usize| -> Vec<f64> {
                let o = (t as usize * nkv + kvh) * hd;
                b[o..o + hd]
                    .iter()
                    .map(|&x| half::f16::from_bits(x).to_f32() as f64)
                    .collect()
            };
            let mut want = vec![0f32; nh * hd];
            for h in 0..nh {
                let kvh = h / g;
                let qh = &q[h * hd..(h + 1) * hd];
                let s: Vec<f64> = keys
                    .iter()
                    .map(|&t| {
                        let kr = row(&kb, t, kvh);
                        qh.iter().zip(&kr).map(|(a, b)| *a as f64 * b).sum::<f64>() * scale
                    })
                    .collect();
                let mx = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let p: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                let den: f64 = p.iter().sum();
                let mut acc = vec![0f64; hd];
                for (j, &t) in keys.iter().enumerate() {
                    let vr = row(&vb, t, kvh);
                    for d in 0..hd {
                        acc[d] += p[j] / den * vr[d];
                    }
                }
                for d in 0..hd {
                    want[h * hd + d] = acc[d] as f32;
                }
            }
            let mut got = vec![f32::NAN; nh * hd];
            decode_half_keys(
                &q,
                &kb,
                &vb,
                false,
                &mut got,
                nh,
                nkv,
                hd,
                Layout::position_major(nkv, hd, 0),
                &keys,
                Opts::plain(hd),
            );
            check(
                &got,
                &want,
                &format!("decode_half_keys {nh}/{nkv}/{hd} keys {nk}"),
            );
        }
    }

    /// int8 rows + a scale a row (the Q8_0 K/V cache) against the scalar kernels over the
    /// same rows dequantized.
    #[test]
    fn q8_cache_matches_scalar_reference() {
        if !usable(64) {
            return;
        }
        let enc = |x: &[f32], hd: usize| -> (Vec<i8>, Vec<f32>, Vec<f32>) {
            let mut qs = vec![0i8; x.len()];
            let mut sc = vec![0f32; x.len() / hd];
            let mut back = vec![0f32; x.len()];
            for (r, row) in x.chunks(hd).enumerate() {
                let amax = row.iter().fold(0f32, |a, &v| a.max(v.abs()));
                let d = amax / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                sc[r] = d;
                for (i, &v) in row.iter().enumerate() {
                    let q = (v * id).round().clamp(-127.0, 127.0) as i8;
                    qs[r * hd + i] = q;
                    back[r * hd + i] = q as f32 * d;
                }
            }
            (qs, sc, back)
        };
        for &(nh, nkv, hd, mc, kvl) in &[
            (16usize, 8usize, 128usize, 1024usize, 700usize),
            (32, 8, 128, 600, 513),
            (4, 4, 64, 8, 3),
        ] {
            let q: Vec<f32> = fill(nh * hd, 7).iter().map(|x| 3.0 * x).collect();
            let k: Vec<f32> = fill(nkv * mc * hd, 8).iter().map(|x| 3.0 * x).collect();
            let (kq, ks, kr) = enc(&k, hd);
            let (vq, vs, vr) = enc(&fill(nkv * mc * hd, 9), hd);
            let mut want = vec![0f32; nh * hd];
            crate::gqa_attention_flash_decode_scalar(
                &q, &kr, &vr, &mut want, nh, nkv, hd, mc, kvl, 0, 0.0,
            );
            let mut got = vec![f32::NAN; nh * hd];
            decode_q8(&q, &kq, &ks, &vq, &vs, &mut got, nh, nkv, hd, mc, kvl);
            check(&got, &want, &format!("decode_q8 {nh}/{nkv}/{hd} kv {kvl}"));
        }
        let (nh, nkv, hd, mc, base, nn) = (16usize, 8usize, 128usize, 200usize, 40usize, 37usize);
        let q: Vec<f32> = fill(nn * nh * hd, 10).iter().map(|x| 3.0 * x).collect();
        let k: Vec<f32> = fill(nkv * mc * hd, 11).iter().map(|x| 3.0 * x).collect();
        let (kq, ks, kr) = enc(&k, hd);
        let (vq, vs, vr) = enc(&fill(nkv * mc * hd, 12), hd);
        let mut want = vec![0f32; nn * nh * hd];
        crate::gqa_attention_flash_prefill_scalar(
            &q, &kr, &vr, &mut want, nh, nkv, hd, mc, base, nn, 0, 0.0,
        );
        let mut got = vec![f32::NAN; nn * nh * hd];
        prefill_q8(&q, &kq, &ks, &vq, &vs, &mut got, nh, nkv, hd, mc, base, nn);
        check(&got, &want, "prefill_q8");
    }
}
