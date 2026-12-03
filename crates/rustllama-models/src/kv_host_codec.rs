//! Packed host K/V slabs behind the CUDA device-resident paths.
//!
//! The device blocks attend over their own on-device K/V mirror; the host cache is
//! only where a token's K/V is written back to and what the mirror is rebuilt from
//! (a restored prefix, another model's turn, a fallback to the host attention path).
//! So the host slab's format is a STORAGE choice, and it can go below what the
//! device holds: these codecs keep a layer's host K (or V) as `Q8_0` rows or ggml
//! `block_q4_0` rows and hand the device rows in and out through
//! [`rustllama_kernels_cuda::HostKvCodec`].
//!
//! The bytes they write are exactly what the host attention arms for the same
//! [`crate::llama_arch::KvLayer`] variant write (same row quantizer; for Q4_0 the
//! same whitening and K mean-centering), so a sequence can move between the device
//! path and the host path at any token and both read one consistent cache.
//!
//! What the packing costs is paid only when the mirror is rebuilt from the host
//! copy: the rows come back as decoded here (8- or 4-bit accurate), not as the
//! device computed them.

use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;
use rustllama_kernels_cpu::hadamard::whiten_chunks_inplace;
use rustllama_kernels_cpu::q4_0_kv;
use rustllama_kernels_cuda::HostKvCodec;

use crate::llama_arch::{quantize_row_q8_0, KV_WHITEN_CHUNK};

/// Rows in one `store` call from which the encode fans out over the rayon pool. A
/// decode step stores one row per call and a prefill chunk a few hundred to a
/// couple of thousand per head — both in-line: a vectorized row costs well under
/// a microsecond, and waking the pool costs tens (a 64-token prefill went from 26
/// to 68 ms when every head's 64 rows were fanned out).
const PAR_MIN_ROWS: usize = 2048;

/// Smallest run of rows one pool task takes (encode above the threshold, and the
/// bulk decode of a mirror rebuild).
const PAR_TASK_ROWS: usize = 256;

/// Largest `head_dim` whose row scratch lives on the stack.
const STACK_ROW: usize = 256;

/// `RUSTLLAMA_HOST_KV_PACKED=0` keeps a `Q8_0` / `Q4_0` K/V cache on the host
/// attention path (attend over the packed rows themselves) instead of using it as
/// packed storage behind the device mirror.
pub fn packed_host_kv_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("RUSTLLAMA_HOST_KV_PACKED")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Row `i` of `src` (device rows as raw bytes, f16 or f32) into `out` (`head_dim`).
#[inline]
fn read_row(src: &[u8], src_f16: bool, i: usize, out: &mut [f32]) {
    let hd = out.len();
    if src_f16 {
        rustllama_kernels_cpu::kv_pack::f16_bytes_to_f32(&src[i * hd * 2..(i + 1) * hd * 2], out);
    } else {
        let b = &src[i * hd * 4..(i + 1) * hd * 4];
        for (o, c) in out.iter_mut().zip(b.chunks_exact(4)) {
            *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
    }
}

/// `vals` (one row) into `out` as the device takes it (f16 or f32 bytes).
#[inline]
fn write_row(vals: &[f32], dst_f16: bool, out: &mut [u8]) {
    if dst_f16 {
        // SAFETY: as in `read_row`.
        let (pre, mid, _) = unsafe { out.align_to_mut::<half::f16>() };
        if pre.is_empty() && mid.len() == vals.len() {
            mid.convert_from_f32_slice(vals);
        } else {
            for (c, &x) in out.chunks_exact_mut(2).zip(vals) {
                c.copy_from_slice(&half::f16::from_f32(x).to_le_bytes());
            }
        }
    } else {
        for (c, &x) in out.chunks_exact_mut(4).zip(vals) {
            c.copy_from_slice(&x.to_le_bytes());
        }
    }
}

/// Run `f` with a `head_dim`-long scratch row (on the stack for ordinary heads).
#[inline]
fn with_scratch<R>(hd: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    if hd <= STACK_ROW {
        let mut stack = [0f32; STACK_ROW];
        f(&mut stack[..hd])
    } else {
        let mut heap = vec![0f32; hd];
        f(&mut heap)
    }
}

/// One layer's host K (or V) as `Q8_0` rows: an `i8` slab `[n_kv_heads, max_ctx,
/// head_dim]` plus one f32 scale per row — [`crate::llama_arch::KvLayer::Q8_0`].
pub struct Q8HostCodec<'a> {
    pub q: &'a mut [i8],
    pub scales: &'a mut [f32],
    pub head_dim: usize,
}

impl HostKvCodec for Q8HostCodec<'_> {
    fn len(&self) -> usize {
        self.q.len()
    }
    fn addr(&self) -> usize {
        self.q.as_ptr() as usize
    }
    fn store(&mut self, at: usize, src: &[u8], src_f16: bool) {
        let hd = self.head_dim;
        let n_rows = src.len() / (hd * if src_f16 { 2 } else { 4 });
        let row0 = at / hd;
        let q = &mut self.q[at..at + n_rows * hd];
        let sc = &mut self.scales[row0..row0 + n_rows];
        if n_rows >= PAR_MIN_ROWS {
            q.par_chunks_mut(hd)
                .zip(sc.par_iter_mut())
                .enumerate()
                .with_min_len(PAR_TASK_ROWS)
                .for_each_init(
                    || vec![0f32; hd],
                    |tmp, (i, (qrow, s))| {
                        read_row(src, src_f16, i, tmp);
                        *s = quantize_row_q8_0(tmp, qrow);
                    },
                );
        } else {
            with_scratch(hd, |tmp| {
                for (i, (qrow, s)) in q.chunks_mut(hd).zip(sc.iter_mut()).enumerate() {
                    read_row(src, src_f16, i, tmp);
                    *s = quantize_row_q8_0(tmp, qrow);
                }
            });
        }
    }
    fn load(&self, at: usize, n: usize, dst_f16: bool) -> Vec<u8> {
        let hd = self.head_dim;
        let (n_rows, row0) = (n / hd, at / hd);
        let eb = if dst_f16 { 2 } else { 4 };
        let mut out = vec![0u8; n_rows * hd * eb];
        let q = &self.q[at..at + n_rows * hd];
        let sc = &self.scales[row0..row0 + n_rows];
        out.par_chunks_mut(hd * eb)
            .zip(q.par_chunks(hd))
            .zip(sc.par_iter())
            .with_min_len(PAR_TASK_ROWS)
            .for_each_init(
                || vec![0f32; hd],
                |tmp, ((o, qrow), &s)| {
                    for (t, &c) in tmp.iter_mut().zip(qrow) {
                        *t = c as f32 * s;
                    }
                    write_row(tmp, dst_f16, o);
                },
            );
        out
    }
}

/// One layer's host K (or V) as ggml `block_q4_0` rows (18 bytes per 32 elements,
/// the scale embedded) — [`crate::llama_arch::KvLayer::Q4_0`]. Rows are stored the
/// way that variant's host arms store them: Hadamard-whitened per
/// [`KV_WHITEN_CHUNK`] when `whiten`, and for K with the calibrated per-head mean
/// subtracted (`k_bias`, `[n_kv_heads * head_dim]`); `load` undoes both, so the
/// device mirror gets the rows back in its own (plain) basis.
pub struct Q4HostCodec<'a> {
    pub q: &'a mut [u8],
    pub head_dim: usize,
    /// Rows per head — a row's head (for the K bias) is `row / max_ctx`.
    pub max_ctx: usize,
    pub whiten: bool,
    pub k_bias: Option<&'a [f32]>,
}

impl Q4HostCodec<'_> {
    #[inline]
    fn bytes_per_row(&self) -> usize {
        self.head_dim / q4_0_kv::Q4_0_BLOCK_ELEMS * q4_0_kv::Q4_0_BLOCK_BYTES
    }
    /// The K mean-centering bias of row `row`'s head, if any.
    #[inline]
    fn bias_for(k_bias: Option<&[f32]>, row: usize, max_ctx: usize, hd: usize) -> Option<&[f32]> {
        let h = row / max_ctx.max(1);
        k_bias.and_then(|b| b.get(h * hd..(h + 1) * hd))
    }
}

impl HostKvCodec for Q4HostCodec<'_> {
    fn len(&self) -> usize {
        self.q.len() / self.bytes_per_row().max(1) * self.head_dim
    }
    fn addr(&self) -> usize {
        self.q.as_ptr() as usize
    }
    fn store(&mut self, at: usize, src: &[u8], src_f16: bool) {
        let hd = self.head_dim;
        let bpr = self.bytes_per_row();
        let n_rows = src.len() / (hd * if src_f16 { 2 } else { 4 });
        let row0 = at / hd;
        let (whiten, k_bias, max_ctx) = (self.whiten, self.k_bias, self.max_ctx);
        let q = &mut self.q[row0 * bpr..(row0 + n_rows) * bpr];
        let one = |i: usize, qrow: &mut [u8], tmp: &mut [f32]| {
            read_row(src, src_f16, i, tmp);
            if whiten {
                whiten_chunks_inplace(tmp, KV_WHITEN_CHUNK);
            }
            if let Some(b) = Self::bias_for(k_bias, row0 + i, max_ctx, hd) {
                for (x, bb) in tmp.iter_mut().zip(b) {
                    *x -= *bb;
                }
            }
            q4_0_kv::quantize_row(tmp, qrow);
        };
        if n_rows >= PAR_MIN_ROWS {
            q.par_chunks_mut(bpr)
                .enumerate()
                .with_min_len(PAR_TASK_ROWS)
                .for_each_init(|| vec![0f32; hd], |tmp, (i, qrow)| one(i, qrow, tmp));
        } else {
            with_scratch(hd, |tmp| {
                for (i, qrow) in q.chunks_mut(bpr).enumerate() {
                    one(i, qrow, tmp);
                }
            });
        }
    }
    fn load(&self, at: usize, n: usize, dst_f16: bool) -> Vec<u8> {
        let hd = self.head_dim;
        let bpr = self.bytes_per_row();
        let (n_rows, row0) = (n / hd, at / hd);
        let eb = if dst_f16 { 2 } else { 4 };
        let (whiten, k_bias, max_ctx) = (self.whiten, self.k_bias, self.max_ctx);
        let mut out = vec![0u8; n_rows * hd * eb];
        let q = &self.q[row0 * bpr..(row0 + n_rows) * bpr];
        out.par_chunks_mut(hd * eb)
            .zip(q.par_chunks(bpr))
            .enumerate()
            .with_min_len(PAR_TASK_ROWS)
            .for_each_init(
                || vec![0f32; hd],
                |tmp, (i, (o, qrow))| {
                    q4_0_kv::dequantize_row(qrow, tmp);
                    if let Some(b) = Self::bias_for(k_bias, row0 + i, max_ctx, hd) {
                        for (x, bb) in tmp.iter_mut().zip(b) {
                            *x += *bb;
                        }
                    }
                    if whiten {
                        // Self-inverse: the same normalized WHT un-rotates.
                        whiten_chunks_inplace(tmp, KV_WHITEN_CHUNK);
                    }
                    write_row(tmp, dst_f16, o);
                },
            );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HD: usize = 128;
    const MAX_CTX: usize = PAR_MIN_ROWS + 64;
    const HEADS: usize = 2;

    fn rows(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n * HD)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 6.0
            })
            .collect()
    }
    fn as_f16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    }
    fn as_f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|&x| x.to_le_bytes()).collect()
    }
    fn from_f16_bytes(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()
    }
    fn from_f32_bytes(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// The codec writes the bytes the host arm writes: per-row absmax scale + i8
    /// codes, at the head-major row the device addressed.
    #[test]
    fn q8_store_matches_the_host_arm_and_round_trips() {
        for n in [1usize, 5, PAR_MIN_ROWS + 3] {
            let x = rows(n, 7);
            let mut q = vec![0i8; HEADS * MAX_CTX * HD];
            let mut sc = vec![0f32; HEADS * MAX_CTX];
            let at = (MAX_CTX + 9) * HD; // head 1, position 9
            {
                let mut c = Q8HostCodec {
                    q: &mut q,
                    scales: &mut sc,
                    head_dim: HD,
                };
                assert_eq!(c.len(), HEADS * MAX_CTX * HD);
                c.store(at, &as_f32_bytes(&x), false);
                let back = from_f32_bytes(&c.load(at, n * HD, false));
                // 8-bit rows: within half a step of the row's scale (max |x| = 3).
                assert!(max_abs_err(&back, &x) <= 3.0 / 127.0 * 0.51);
            }
            for i in 0..n {
                let mut want_q = vec![0i8; HD];
                let want_s = quantize_row_q8_0(&x[i * HD..(i + 1) * HD], &mut want_q);
                assert_eq!(&q[at + i * HD..at + (i + 1) * HD], &want_q[..]);
                assert_eq!(sc[at / HD + i], want_s);
            }
            // Nothing outside the stored rows was touched.
            assert!(q[..at].iter().all(|&b| b == 0));
            assert!(q[at + n * HD..].iter().all(|&b| b == 0));
        }
    }

    /// f16 device rows encode from exactly the values the device holds, and decode
    /// back to f16 for an f16 mirror.
    #[test]
    fn q8_takes_and_gives_f16_rows() {
        let x = rows(3, 11);
        let x16 = from_f16_bytes(&as_f16_bytes(&x));
        let mut q = vec![0i8; HEADS * MAX_CTX * HD];
        let mut sc = vec![0f32; HEADS * MAX_CTX];
        let mut c = Q8HostCodec {
            q: &mut q,
            scales: &mut sc,
            head_dim: HD,
        };
        c.store(4 * HD, &as_f16_bytes(&x), true);
        let back = from_f16_bytes(&c.load(4 * HD, 3 * HD, true));
        assert!(max_abs_err(&back, &x16) <= 3.0 / 127.0 * 0.52);
    }

    /// Q4_0 with whitening and a K bias: the stored bytes are the host arm's
    /// (whiten, subtract the head's bias, quantize), and `load` returns the row in
    /// the plain basis — bias added back, rotation undone.
    #[test]
    fn q4_store_matches_the_host_arm_and_load_undoes_whitening_and_bias() {
        let bias: Vec<f32> = (0..HEADS * HD)
            .map(|i| (i % 7) as f32 * 0.05 - 0.1)
            .collect();
        for (whiten, with_bias) in [(true, true), (true, false), (false, true), (false, false)] {
            for n in [1usize, PAR_MIN_ROWS + 1] {
                let x = rows(n, 23);
                let bpr = HD / 32 * 18;
                let mut q = vec![0u8; HEADS * MAX_CTX * bpr];
                let row0 = MAX_CTX + 2; // head 1
                let at = row0 * HD;
                let mut c = Q4HostCodec {
                    q: &mut q,
                    head_dim: HD,
                    max_ctx: MAX_CTX,
                    whiten,
                    k_bias: with_bias.then_some(&bias[..]),
                };
                assert_eq!(c.len(), HEADS * MAX_CTX * HD);
                c.store(at, &as_f32_bytes(&x), false);
                let back = from_f32_bytes(&c.load(at, n * HD, false));
                // Reference: the host arm's steps, then their inverse.
                let mut want_bytes = vec![0u8; n * bpr];
                let mut want_back = vec![0f32; n * HD];
                for i in 0..n {
                    let mut r = x[i * HD..(i + 1) * HD].to_vec();
                    if whiten {
                        whiten_chunks_inplace(&mut r, KV_WHITEN_CHUNK);
                    }
                    if with_bias {
                        for (v, b) in r.iter_mut().zip(&bias[HD..2 * HD]) {
                            *v -= *b;
                        }
                    }
                    q4_0_kv::quantize_row(&r, &mut want_bytes[i * bpr..(i + 1) * bpr]);
                    let d = &mut want_back[i * HD..(i + 1) * HD];
                    q4_0_kv::dequantize_row(&want_bytes[i * bpr..(i + 1) * bpr], d);
                    if with_bias {
                        for (v, b) in d.iter_mut().zip(&bias[HD..2 * HD]) {
                            *v += *b;
                        }
                    }
                    if whiten {
                        whiten_chunks_inplace(d, KV_WHITEN_CHUNK);
                    }
                }
                drop(c);
                assert_eq!(&q[row0 * bpr..(row0 + n) * bpr], &want_bytes[..]);
                assert_eq!(back, want_back);
                // 4-bit rows are coarse but must still track the input.
                let err = max_abs_err(&back, &x);
                assert!(
                    err < 1.0,
                    "whiten={whiten} bias={with_bias} n={n} err={err}"
                );
            }
        }
    }
}
