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
//! Work is split over the rayon pool: prefill by (kv head, block of query positions) — the
//! group's query heads ride in the same task so each K/V tile is read once for all of them —
//! and decode by (kv head, key range) with a split-softmax combine when there are too few kv
//! heads to fill the pool. Small calls stay on the calling thread.
//!
//! The arithmetic is the reference's (scaled dot, max-subtracted exp, normalize by the sum)
//! with a different summation order and the polynomial `exp`: within ~1e-5 of
//! `gqa_attention_flash_prefill_scalar` (`tiled_matches_scalar_reference`).
//! `RUSTLLAMA_CPU_ATTN_TILED=0` steps back to the per-key kernels.

use std::sync::atomic::{AtomicU8, Ordering};

use rayon::prelude::*;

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

#[derive(Clone, Copy)]
struct Sp<T>(T);
// SAFETY: the pointers are only dereferenced inside tasks that touch disjoint output rows /
// read-only inputs; the wrapper just carries them into the rayon closure.
unsafe impl<T> Send for Sp<T> {}
unsafe impl<T> Sync for Sp<T> {}

/// Rows `q[r]` (outputs `o[r]`, unnormalized, state `m[r]` / `l[r]`) against keys
/// `[t_begin, t_end)` of one kv head (`kb` / `vb` = its row 0); row r admits keys below
/// `lim[r]`. Key tile outer, row pairs inner, so a tile is read from cache by every row.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx,avx2,fma"))]
#[allow(clippy::too_many_arguments)]
unsafe fn core(
    q: &[*const f32],
    o: &[*mut f32],
    lim: &[usize],
    m: &mut [f32],
    l: &mut [f32],
    kb: *const f32,
    vb: *const f32,
    hd: usize,
    t_begin: usize,
    t_end: usize,
    scale: f32,
) {
    let nr = q.len();
    let mut s = [[0f32; SP]; 2];
    let mut p = [[0f32; SP]; 2];
    let mut dummy = [0f32; 512];
    let mut t0 = t_begin;
    while t0 < t_end {
        let t1 = (t0 + KT).min(t_end);
        let mut r = 0;
        while r < nr {
            let pair = r + 1 < nr;
            let r1 = if pair { r + 1 } else { r };
            let n0 = lim[r].min(t1).saturating_sub(t0);
            let n1 = if pair {
                lim[r1].min(t1).saturating_sub(t0)
            } else {
                0
            };
            let nmax = n0.max(n1);
            if nmax > 0 {
                simd::dots2(q[r], q[r1], kb.add(t0 * hd), hd, nmax, scale, &mut s);
                let [s0, s1] = &mut s;
                let [p0, p1] = &mut p;
                let a0 = simd::softmax_row(s0, p0, n0, nmax, &mut m[r], &mut l[r]);
                let (a1, o1) = if pair {
                    let a1 = simd::softmax_row(s1, p1, n1, nmax, &mut m[r1], &mut l[r1]);
                    (a1, o[r1])
                } else {
                    p1[..(nmax + 7) & !7].fill(0.0);
                    (1.0, dummy.as_mut_ptr())
                };
                simd::pv2(o[r], o1, a0, a1, p0, p1, vb.add(t0 * hd), hd, nmax);
            }
            r += 2;
        }
        t0 = t1;
    }
}

#[inline]
unsafe fn scale_row(o: *mut f32, hd: usize, f: f32) {
    for d in 0..hd {
        *o.add(d) *= f;
    }
}

fn run(ntask: usize, par: bool, f: impl Fn(usize) + Sync + Send) {
    if par {
        (0..ntask).into_par_iter().for_each(f);
    } else {
        (0..ntask).for_each(f);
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
    assert!(usable(head_dim));
    assert!(n_heads % n_kv_heads == 0 && kv_len_base + n_new <= max_ctx);
    assert!(q.len() >= n_new * n_heads * head_dim && out.len() >= n_new * n_heads * head_dim);
    assert!(k.len() >= n_kv_heads * max_ctx * head_dim);
    assert!(v.len() >= n_kv_heads * max_ctx * head_dim);
    if n_new == 0 {
        return;
    }
    let g = n_heads / n_kv_heads;
    let hd = head_dim;
    let scale = 1.0 / (hd as f32).sqrt();
    let threads = rayon::current_num_threads().max(1);
    let work = n_heads * n_new * (kv_len_base + n_new.div_ceil(2)) * hd;
    let par = threads > 1 && work >= PAR_MIN;
    let mut qb = (ROWS_TARGET / g).clamp(1, n_new);
    if par {
        // Two tasks a thread at least: the causal blocks differ in cost and stealing evens it.
        while qb > 1 && n_kv_heads * n_new.div_ceil(qb) < 2 * threads {
            qb = qb.div_ceil(2);
        }
    }
    let nqb = n_new.div_ceil(qb);
    let (qp, kp, vp, op) = (
        Sp(q.as_ptr()),
        Sp(k.as_ptr()),
        Sp(v.as_ptr()),
        Sp(out.as_mut_ptr()),
    );
    run(n_kv_heads * nqb, par, move |i| {
        let (qp, kp, vp, op) = (qp, kp, vp, op);
        // The latest query blocks (most keys) first.
        let b = nqb - 1 - i / n_kv_heads;
        let kvh = i % n_kv_heads;
        let qa = b * qb;
        let qe = (qa + qb).min(n_new);
        let rows = (qe - qa) * g;
        let mut qr = Vec::with_capacity(rows);
        let mut or = Vec::with_capacity(rows);
        let mut lim = Vec::with_capacity(rows);
        for qi in qa..qe {
            for gi in 0..g {
                let off = (qi * n_heads + kvh * g + gi) * hd;
                // SAFETY: in bounds by the asserts; this task's rows are its own.
                unsafe {
                    qr.push(qp.0.add(off));
                    let o = op.0.add(off);
                    std::ptr::write_bytes(o, 0, hd);
                    or.push(o);
                }
                lim.push(kv_len_base + qi + 1);
            }
        }
        let mut m = vec![f32::NEG_INFINITY; rows];
        let mut l = vec![0f32; rows];
        let base = kvh * max_ctx * hd;
        // SAFETY: usable() checked the CPU features; K / V rows below kv_len_base + qe exist.
        unsafe {
            core(
                &qr,
                &or,
                &lim,
                &mut m,
                &mut l,
                kp.0.add(base),
                vp.0.add(base),
                hd,
                0,
                kv_len_base + qe,
                scale,
            );
            for r in 0..rows {
                scale_row(or[r], hd, if l[r] > 0.0 { 1.0 / l[r] } else { 0.0 });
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
    assert!(usable(head_dim));
    assert!(n_heads % n_kv_heads == 0 && kv_len <= max_ctx);
    assert!(q.len() >= n_heads * head_dim && out.len() >= n_heads * head_dim);
    assert!(k.len() >= n_kv_heads * max_ctx * head_dim);
    assert!(v.len() >= n_kv_heads * max_ctx * head_dim);
    let hd = head_dim;
    if kv_len == 0 {
        out[..n_heads * hd].fill(0.0);
        return;
    }
    let g = n_heads / n_kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let threads = rayon::current_num_threads().max(1);
    let par = threads > 1 && n_heads * kv_len * hd >= PAR_MIN;
    let splits = if par {
        threads.div_ceil(n_kv_heads).min(kv_len.div_ceil(KT)).max(1)
    } else {
        1
    };
    let chunk = kv_len.div_ceil(splits);
    let splits = kv_len.div_ceil(chunk);
    let (qp, kp, vp) = (Sp(q.as_ptr()), Sp(k.as_ptr()), Sp(v.as_ptr()));
    if splits == 1 {
        let op = Sp(out.as_mut_ptr());
        run(n_kv_heads, par, move |kvh| {
            let (qp, kp, vp, op) = (qp, kp, vp, op);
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
            let mut m = vec![f32::NEG_INFINITY; g];
            let mut l = vec![0f32; g];
            let base = kvh * max_ctx * hd;
            // SAFETY: features checked by usable(); keys below kv_len exist.
            unsafe {
                core(
                    &qr,
                    &or,
                    &lim,
                    &mut m,
                    &mut l,
                    kp.0.add(base),
                    vp.0.add(base),
                    hd,
                    0,
                    kv_len,
                    scale,
                );
                for gi in 0..g {
                    scale_row(or[gi], hd, if l[gi] > 0.0 { 1.0 / l[gi] } else { 0.0 });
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
            let (qp, kp, vp, ap, mp, lp) = (qp, kp, vp, ap, mp, lp);
            let kvh = i / splits;
            let sidx = i % splits;
            let t0 = sidx * chunk;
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
            let mut m = vec![f32::NEG_INFINITY; g];
            let mut l = vec![0f32; g];
            let base = kvh * max_ctx * hd;
            // SAFETY: as above.
            unsafe {
                core(
                    &qr,
                    &or,
                    &lim,
                    &mut m,
                    &mut l,
                    kp.0.add(base),
                    vp.0.add(base),
                    hd,
                    t0,
                    t1,
                    scale,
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
        let inv = if lt > 0.0 { 1.0 / lt } else { 0.0 };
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
}
