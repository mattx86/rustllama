//! CPU kernels over the MA2 .. MA8 formats (Apple MLX affine, re-laid at load:
//! `rustllama_gguf::ma`): blocks of 64 weights of one row, an f16 scale `s` and bias `b`, then
//! the codes `q` in planes; a weight is `s q + b`.
//!
//! A block's dot with the activation is `s Σ q·x + b Σ x`: the activation's block sums are
//! taken once a call, so the bias costs one multiply-add a block. These are the f32-activation
//! kernels every MA tensor has — the reference the int8-activation (W8A8) forms are graded
//! against, and what runs where those are off.

use rustllama_gguf::ma::{block_bytes, header, unpack_codes, BLOCK};

/// The activation's sum over each 64-weight block (`k % 64 == 0`).
fn block_sums(x: &[f32]) -> Vec<f32> {
    x.as_chunks::<BLOCK>()
        .0
        .iter()
        .map(|c| c.iter().sum())
        .collect()
}

/// `out[i] = Σ_k W[i][k] · x[k]` over `m` rows of `bits`-bit MA blocks (`k % 64 == 0`).
pub fn matvec_ma_w_f32_a(
    bits: u32,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) {
    assert_eq!(k % BLOCK, 0, "MA{bits} matvec requires k % 64 == 0");
    let bb = block_bytes(bits);
    let nb = k / BLOCK;
    assert_eq!(w_bytes.len(), m * nb * bb, "MA{bits} matvec: weight bytes");
    assert_eq!(x.len(), k);
    assert_eq!(out.len(), m);
    let xsum = block_sums(x);
    let mut q = [0u8; BLOCK];
    for (o, row) in out.iter_mut().zip(w_bytes.chunks_exact(nb * bb)) {
        let mut acc = 0.0f32;
        for ((blk, xb), &xs) in row
            .chunks_exact(bb)
            .zip(x.as_chunks::<BLOCK>().0)
            .zip(&xsum)
        {
            let (s, b) = header(blk);
            unpack_codes(bits, &blk[4..], &mut q);
            // Eight partial sums: the loop vectorizes, and the order is fixed.
            let mut p = [0.0f32; 8];
            for (qc, xc) in q.as_chunks::<8>().0.iter().zip(xb.as_chunks::<8>().0) {
                for ((pl, &ql), &xl) in p.iter_mut().zip(qc).zip(xc) {
                    *pl += f32::from(ql) * xl;
                }
            }
            let dot = ((p[0] + p[4]) + (p[1] + p[5])) + ((p[2] + p[6]) + (p[3] + p[7]));
            acc += s * dot + b * xs;
        }
        *o = acc;
    }
}

macro_rules! ma_fns {
    ($($name:ident = $bits:literal),* $(,)?) => {$(
        #[doc = concat!("[`matvec_ma_w_f32_a`] for MA", stringify!($bits),
                        " (the dispatcher's row-parallel signature).")]
        pub fn $name(w_bytes: &[u8], x: &[f32], out: &mut [f32], m: usize, k: usize) {
            matvec_ma_w_f32_a($bits, w_bytes, x, out, m, k)
        }
    )*};
}

ma_fns!(
    matvec_ma2_w_f32_a = 2,
    matvec_ma3_w_f32_a = 3,
    matvec_ma4_w_f32_a = 4,
    matvec_ma5_w_f32_a = 5,
    matvec_ma6_w_f32_a = 6,
    matvec_ma8_w_f32_a = 8,
);

/// Rows `ids` of a `d`-wide MA table, dequantized into `out` (`ids.len() × d`).
pub fn embed_lookup_ma(bits: u32, table: &[u8], ids: &[i32], out: &mut [f32], d: usize) {
    assert_eq!(d % BLOCK, 0, "MA{bits} embedding requires d % 64 == 0");
    let row_bytes = d / BLOCK * block_bytes(bits);
    assert_eq!(out.len(), ids.len() * d);
    for (&id, o) in ids.iter().zip(out.chunks_exact_mut(d)) {
        let id = usize::try_from(id).expect("negative token id");
        let row = &table[id * row_bytes..(id + 1) * row_bytes];
        rustllama_gguf::ma::dequant_ma(bits, row, o);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(s: &mut u64) -> f32 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }

    /// The matvec equals an f64 dot over the reference dequant, and the embedding lookup
    /// the reference dequant's rows, for every code width.
    #[test]
    fn matvec_and_embed_match_reference() {
        let (m, k) = (19, 320);
        let mut s = 0x9E3779B97F4A7C15u64;
        let w: Vec<f32> = (0..m * k).map(|_| rng(&mut s)).collect();
        let x: Vec<f32> = (0..k).map(|_| rng(&mut s) * 3.0).collect();
        for bits in [2, 3, 4, 5, 6, 8] {
            let mut bytes = vec![0u8; m * k / BLOCK * block_bytes(bits)];
            rustllama_gguf::ma::encode_ma(bits, &w, &mut bytes);
            let mut deq = vec![0f32; m * k];
            rustllama_gguf::ma::dequant_ma(bits, &bytes, &mut deq);
            let mut out = vec![0f32; m];
            matvec_ma_w_f32_a(bits, &bytes, &x, &mut out, m, k);
            for i in 0..m {
                let want: f64 = (0..k)
                    .map(|j| f64::from(deq[i * k + j]) * f64::from(x[j]))
                    .sum();
                assert!(
                    (f64::from(out[i]) - want).abs() <= 1e-4 * (1.0 + want.abs()),
                    "MA{bits} row {i}: {} vs {want}",
                    out[i]
                );
            }
            let ids = [3, 0, 18, 3];
            let mut emb = vec![0f32; ids.len() * k];
            embed_lookup_ma(bits, &bytes, &ids, &mut emb, k);
            for (r, &id) in ids.iter().enumerate() {
                let id = id as usize;
                assert_eq!(&emb[r * k..(r + 1) * k], &deq[id * k..(id + 1) * k]);
            }
        }
    }
}
