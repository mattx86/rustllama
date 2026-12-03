// deliberate: needless_range_loop — explicit block/element indexing that spells out the
// ggml `block_q4_0` nibble layout in the bit-exact quantize/dequantize + flash paths.
#![allow(clippy::needless_range_loop)]

//! Q4_0 KV-cache blocks — exact ggml `block_q4_0` layout: 18 bytes
//! per 32 elements, a little-endian f16 scale embedded in the first
//! two bytes of every block.
//!
//! ## Block format
//!
//! ```text
//!   32 elements per block
//!   storage per block:
//!     d:  2 bytes   // f16 scale, little-endian
//!     qs: 16 bytes  // 32 × 4-bit codes; qs[j] low nibble = element j,
//!                   //                   qs[j] high nibble = element j+16
//!   total: 18 bytes per 32-element block
//! ```
//!
//! Dequant: `x[j] = ((qs[j] & 0xF) as i32 - 8) * d`, high nibble the
//! same with `j + 16`. Byte-identical to ggml so caches produced or
//! consumed here interoperate with the Prism fork's Q4_0 KV tooling
//! (their calibrated mean-centering bias sidecars quantize into the
//! same blocks).
//!
//! Quantization follows `quantize_row_q4_0_ref`: the divisor is the
//! signed max-magnitude element over −8 (NOT amax/8), which maps the
//! extreme element exactly onto code 0 or 15 and keeps the ggml
//! rounding behavior (`(int)(x·id + 8.5)`, clamped to 15).

use half::f16;

/// Elements per Q4_0 block.
pub const Q4_0_BLOCK_ELEMS: usize = 32;

/// Bytes per Q4_0 block: 2 (f16 scale) + 16 (packed nibbles).
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Quantize exactly 32 f32 elements into one 18-byte Q4_0 block.
/// Mirrors ggml's `quantize_row_q4_0_ref` bit-for-bit (same divisor
/// choice, same `+8.5` truncating round, same clamp).
///
/// On x86-64 with AVX2 the block is packed 8 values at a time; the bytes are the
/// scalar form's exactly (same max-magnitude element, same multiply-then-add, same
/// truncation), which the unit tests pin. A K/V cache writes one of these per 32
/// values of every new token, so the scalar form's serial max scan showed up as
/// ~7% of a decode token once the cache sat behind the GPU decode path.
pub fn quantize_block(elems: &[f32], out: &mut [u8]) {
    assert_eq!(elems.len(), Q4_0_BLOCK_ELEMS);
    assert_eq!(out.len(), Q4_0_BLOCK_BYTES);
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: AVX2 + F16C detected; both lengths asserted above.
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("f16c")
            && unsafe { quantize_block_avx2(elems, out) }
        {
            return;
        }
    }
    quantize_block_scalar(elems, out)
}

/// The reference form of [`quantize_block`].
fn quantize_block_scalar(elems: &[f32], out: &mut [u8]) {
    let mut amax = 0.0f32;
    let mut max = 0.0f32;
    for &v in elems {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };

    out[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
    for j in 0..16 {
        let x0 = elems[j] * id;
        let x1 = elems[j + 16] * id;
        // x·id ∈ [−8, 8] by construction, so +8.5 lands in [0.5, 16.5];
        // the truncating cast plus the 15-clamp reproduces ggml exactly.
        let xi0 = ((x0 + 8.5) as i32).min(15) as u8;
        let xi1 = ((x1 + 8.5) as i32).min(15) as u8;
        out[2 + j] = xi0 | (xi1 << 4);
    }
}

/// AVX2 [`quantize_block`]. Returns `false` (nothing written) when the block holds
/// a NaN, which the scalar form's comparisons skip — the caller then runs that.
///
/// # Safety
/// AVX2 and F16C must be available; `elems.len() == 32`, `out.len() == 18`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,f16c")]
unsafe fn quantize_block_avx2(elems: &[f32], out: &mut [u8]) -> bool {
    use std::arch::x86_64::*;
    let p = elems.as_ptr();
    let v = [
        _mm256_loadu_ps(p),
        _mm256_loadu_ps(p.add(8)),
        _mm256_loadu_ps(p.add(16)),
        _mm256_loadu_ps(p.add(24)),
    ];
    let sign = _mm256_set1_ps(-0.0);
    let a = [
        _mm256_andnot_ps(sign, v[0]),
        _mm256_andnot_ps(sign, v[1]),
        _mm256_andnot_ps(sign, v[2]),
        _mm256_andnot_ps(sign, v[3]),
    ];
    let m = _mm256_max_ps(_mm256_max_ps(a[0], a[1]), _mm256_max_ps(a[2], a[3]));
    let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    let amax = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1)));
    // The signed value of the FIRST element whose magnitude is the maximum — the
    // one the scalar scan (strict `>`) keeps. An all-zero block keeps +0.0.
    let max = if amax == 0.0 {
        0.0
    } else {
        let mv = _mm256_set1_ps(amax);
        let hit = |x: __m256| _mm256_movemask_ps(_mm256_cmp_ps(x, mv, _CMP_EQ_OQ)) as u32;
        let mask = hit(a[0]) | hit(a[1]) << 8 | hit(a[2]) << 16 | hit(a[3]) << 24;
        if mask == 0 {
            return false; // NaN in the block
        }
        *p.add(mask.trailing_zeros() as usize)
    };
    if amax.is_nan() {
        return false;
    }
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    // The f16 scale, round-to-nearest-even like `f16::from_f32`.
    let dh = _mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT);
    out[..2].copy_from_slice(&(_mm_cvtsi128_si32(dh) as u16).to_le_bytes());
    let (idv, bias, top) = (
        _mm256_set1_ps(id),
        _mm256_set1_ps(8.5),
        _mm256_set1_epi32(15),
    );
    // (int)(x*id + 8.5), clamped to 15: multiply THEN add, as the scalar form does
    // (no fused multiply-add — that would round once instead of twice).
    let code = |x: __m256| {
        _mm256_min_epi32(
            _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(x, idv), bias)),
            top,
        )
    };
    // 8 x i32 pairs -> 16 x i16 in element order (the pack interleaves 128-bit
    // lanes; the permute puts them back).
    let pack16 =
        |x: __m256i, y: __m256i| _mm256_permute4x64_epi64(_mm256_packs_epi32(x, y), 0b11_01_10_00);
    let lo = pack16(code(v[0]), code(v[1])); // elements 0..16
    let hi = pack16(code(v[2]), code(v[3])); // elements 16..32
    let b = _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0b11_01_10_00);
    let (lo8, hi8) = (_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
    // qs[j] = code[j] | code[j + 16] << 4. Codes are <= 15, so shifting the 16-bit
    // lanes moves each byte's nibble up without spilling into its neighbour.
    let qs = _mm_or_si128(lo8, _mm_slli_epi16(hi8, 4));
    _mm_storeu_si128(out.as_mut_ptr().add(2) as *mut __m128i, qs);
    true
}

/// Dequantize one 18-byte Q4_0 block into 32 f32 elements.
pub fn dequantize_block(packed: &[u8], out: &mut [f32]) {
    assert_eq!(packed.len(), Q4_0_BLOCK_BYTES);
    assert_eq!(out.len(), Q4_0_BLOCK_ELEMS);
    let d = f16::from_le_bytes([packed[0], packed[1]]).to_f32();
    let qs = &packed[2..18];
    for j in 0..16 {
        out[j] = ((qs[j] & 0x0F) as i32 - 8) as f32 * d;
        out[j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
    }
}

/// Quantize a whole KV row (`head_dim` elements, a multiple of 32)
/// into consecutive Q4_0 blocks.
pub fn quantize_row(row: &[f32], out: &mut [u8]) {
    assert_eq!(
        row.len() % Q4_0_BLOCK_ELEMS,
        0,
        "row length must be a multiple of 32"
    );
    let n_blocks = row.len() / Q4_0_BLOCK_ELEMS;
    assert_eq!(out.len(), n_blocks * Q4_0_BLOCK_BYTES);
    for b in 0..n_blocks {
        quantize_block(
            &row[b * Q4_0_BLOCK_ELEMS..(b + 1) * Q4_0_BLOCK_ELEMS],
            &mut out[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES],
        );
    }
}

/// Dequantize a whole KV row of consecutive Q4_0 blocks.
pub fn dequantize_row(packed: &[u8], out: &mut [f32]) {
    assert_eq!(packed.len() % Q4_0_BLOCK_BYTES, 0);
    let n_blocks = packed.len() / Q4_0_BLOCK_BYTES;
    assert_eq!(out.len(), n_blocks * Q4_0_BLOCK_ELEMS);
    for b in 0..n_blocks {
        dequantize_block(
            &packed[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES],
            &mut out[b * Q4_0_BLOCK_ELEMS..(b + 1) * Q4_0_BLOCK_ELEMS],
        );
    }
}

/// FlashAttention-decode for Q4_0 KV. Same structure as the NVFP4
/// flash kernel: dequantize one kv-head's live rows into an f32
/// scratch sized `kv_len × head_dim` (never the full `max_ctx` slab),
/// then run the shared SIMD-dispatched online-softmax inner loop for
/// each of the `n_gqa` Q heads sharing that KV head.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_flash_decode_q4_0(
    q: &[f32],
    k_packed: &[u8],
    v_packed: &[u8],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
) {
    // Thin wrapper: full-causal, no soft-cap. BIT-IDENTICAL to the pre-window
    // kernel (`_capped_windowed` routes `start == 0 && softcap == 0.0` through
    // the same SIMD online-softmax helper).
    gqa_attention_flash_decode_q4_0_capped_windowed(
        q, k_packed, v_packed, out, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, 0, 0.0,
    );
}

/// Sliding-window + Gemma2 soft-cap variant of [`gqa_attention_flash_decode_q4_0`].
/// `window == 0` attends `[0, kv_len)`; otherwise the DECODE window
/// `[kv_len-window, kv_len)`. `softcap > 0.0` applies `s = c*tanh(s/c)` after the
/// `1/sqrt(head_dim)` scale and before the online-softmax max/exp (Gemma2).
/// `window == 0 && softcap == 0.0` dispatches the same SIMD helper as the base
/// kernel — BIT-IDENTICAL for every non-SWA quant model.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_flash_decode_q4_0_capped_windowed(
    q: &[f32],
    k_packed: &[u8],
    v_packed: &[u8],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    window: usize,
    softcap: f32,
) {
    assert_eq!(
        head_dim % Q4_0_BLOCK_ELEMS,
        0,
        "head_dim must be a multiple of 32"
    );
    let blocks_per_row = head_dim / Q4_0_BLOCK_ELEMS;
    let bytes_per_row = blocks_per_row * Q4_0_BLOCK_BYTES;
    assert_eq!(q.len(), n_heads * head_dim);
    assert_eq!(out.len(), n_heads * head_dim);
    assert_eq!(k_packed.len(), n_kv_heads * max_ctx * bytes_per_row);
    assert_eq!(v_packed.len(), n_kv_heads * max_ctx * bytes_per_row);
    assert!(kv_len <= max_ctx);
    assert_eq!(
        n_heads % n_kv_heads,
        0,
        "GQA requires n_heads divisible by n_kv_heads"
    );
    if kv_len == 0 {
        for v in out.iter_mut() {
            *v = 0.0;
        }
        return;
    }

    let n_gqa = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    // Decode window lower bound (0 ⇒ full attention).
    let start = if window > 0 {
        kv_len.saturating_sub(window)
    } else {
        0
    };

    // Persistent per-thread dequant scratch, sized `n_kv_heads ×
    // kv_len × head_dim` per side. The previous shape allocated two
    // `kv_len × head_dim` buffers on EVERY call (16 attn layers ×
    // every decoded token = multi-MB allocator churn) and dequantized
    // + attended one kv-head at a time on one core. Now: one parallel
    // dequant pass over every (kv_head, position) row, then one
    // parallel attention pass over every Q head. Per-head arithmetic
    // (dequant order within a row, online-softmax over positions) is
    // unchanged — outputs are bitwise-identical to the serial kernel.
    DECODE_SCRATCH.with(|cell| {
        let (k_all, v_all) = &mut *cell.borrow_mut();
        let need = n_kv_heads * kv_len * head_dim;
        if k_all.len() < need {
            k_all.resize(need, 0.0);
            v_all.resize(need, 0.0);
        }
        let k_all = &mut k_all[..need];
        let v_all = &mut v_all[..need];

        use rayon::prelude::*;
        // Pass 1: dequant all live rows, parallel over (kv_h, t).
        k_all
            .par_chunks_mut(head_dim)
            .zip(v_all.par_chunks_mut(head_dim))
            .enumerate()
            .for_each(|(row, (k_dst, v_dst))| {
                let kv_h = row / kv_len;
                let t = row % kv_len;
                let p_off = (kv_h * max_ctx + t) * bytes_per_row;
                dequantize_row(&k_packed[p_off..p_off + bytes_per_row], k_dst);
                dequantize_row(&v_packed[p_off..p_off + bytes_per_row], v_dst);
            });
        // Pass 2: attention, parallel over Q heads (disjoint `out`
        // slabs; scratch is read-only here).
        let k_all = &k_all[..];
        let v_all = &v_all[..];
        out.par_chunks_mut(head_dim)
            .enumerate()
            .for_each(|(h, out_h)| {
                let kv_h = h / n_gqa;
                let q_h = &q[h * head_dim..(h + 1) * head_dim];
                let base = kv_h * kv_len * head_dim;
                crate::turboquant::online_softmax_attn_f32_scratch_capped_windowed(
                    q_h,
                    &k_all[base..base + kv_len * head_dim],
                    &v_all[base..base + kv_len * head_dim],
                    out_h,
                    head_dim,
                    kv_len,
                    scale,
                    start,
                    softcap,
                );
            });
    });
}

std::thread_local! {
    /// Grow-only dequant scratch for the Q4_0 flash kernels: `(K, V)`
    /// f32 buffers reused across calls on the same thread (the engine
    /// runs every forward on its dedicated worker thread, so after
    /// warmup this never allocates). Sized `n_kv_heads × live_len ×
    /// head_dim` — larger than the old per-kv-head scratch, but
    /// bounded (~32 MB at 4K ctx for the 27B) and amortized to zero
    /// allocations.
    static DECODE_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Multi-query FlashAttention prefill for Q4_0 KV. Query `i` attends
/// causally to `[0, kv_len_base + i + 1)`. Q/out layout:
/// `[n_new, n_heads, head_dim]`. Scratch is sized to the live window.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_flash_prefill_q4_0(
    q: &[f32],
    k_packed: &[u8],
    v_packed: &[u8],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
) {
    // Thin wrapper: full-causal, no soft-cap. BIT-IDENTICAL to the pre-window
    // kernel.
    gqa_attention_flash_prefill_q4_0_capped_windowed(
        q,
        k_packed,
        v_packed,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        kv_len_base,
        n_new,
        0,
        0.0,
    );
}

/// Sliding-window + Gemma2 soft-cap variant of [`gqa_attention_flash_prefill_q4_0`].
/// Query `i` (abs pos `kv_len_base + i`) attends `[start_i, kv_len_i)` where
/// `kv_len_i = kv_len_base + i + 1` and `start_i = kv_len_i.saturating_sub(window)`
/// (window 0 ⇒ `start_i = 0`). `softcap > 0.0` applies `s = c*tanh(s/c)` after the
/// scale and before the online-softmax max/exp. `window == 0 && softcap == 0.0`
/// dispatches the same SIMD helper as the base kernel — BIT-IDENTICAL for non-SWA
/// models.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_flash_prefill_q4_0_capped_windowed(
    q: &[f32],
    k_packed: &[u8],
    v_packed: &[u8],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    window: usize,
    softcap: f32,
) {
    assert_eq!(
        head_dim % Q4_0_BLOCK_ELEMS,
        0,
        "head_dim must be a multiple of 32"
    );
    let blocks_per_row = head_dim / Q4_0_BLOCK_ELEMS;
    let bytes_per_row = blocks_per_row * Q4_0_BLOCK_BYTES;
    assert_eq!(q.len(), n_new * n_heads * head_dim);
    assert_eq!(out.len(), n_new * n_heads * head_dim);
    assert_eq!(k_packed.len(), n_kv_heads * max_ctx * bytes_per_row);
    assert_eq!(v_packed.len(), n_kv_heads * max_ctx * bytes_per_row);
    assert!(kv_len_base + n_new <= max_ctx);
    assert_eq!(
        n_heads % n_kv_heads,
        0,
        "GQA requires n_heads divisible by n_kv_heads"
    );
    if n_new == 0 {
        return;
    }

    let n_gqa = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let total_positions = kv_len_base + n_new;

    // Same two-pass parallel structure as the decode kernel above:
    // dequant every (kv_head, position) row once in parallel, then
    // attend in parallel over every (query row, head) pair. Causal
    // masking is preserved by slicing each query's live window
    // `[..kv_len_i]` exactly as the serial loop did — bitwise-
    // identical outputs.
    DECODE_SCRATCH.with(|cell| {
        let (k_all, v_all) = &mut *cell.borrow_mut();
        let need = n_kv_heads * total_positions * head_dim;
        if k_all.len() < need {
            k_all.resize(need, 0.0);
            v_all.resize(need, 0.0);
        }
        let k_all = &mut k_all[..need];
        let v_all = &mut v_all[..need];

        use rayon::prelude::*;
        k_all
            .par_chunks_mut(head_dim)
            .zip(v_all.par_chunks_mut(head_dim))
            .enumerate()
            .for_each(|(row, (k_dst, v_dst))| {
                let kv_h = row / total_positions;
                let t = row % total_positions;
                let p_off = (kv_h * max_ctx + t) * bytes_per_row;
                dequantize_row(&k_packed[p_off..p_off + bytes_per_row], k_dst);
                dequantize_row(&v_packed[p_off..p_off + bytes_per_row], v_dst);
            });
        let k_all = &k_all[..];
        let v_all = &v_all[..];
        // `out` layout is `[n_new, n_heads, head_dim]` — chunk index
        // `idx = i * n_heads + h`.
        out.par_chunks_mut(head_dim)
            .enumerate()
            .for_each(|(idx, out_h)| {
                let i = idx / n_heads;
                let h = idx % n_heads;
                let kv_h = h / n_gqa;
                let kv_len_i = kv_len_base + i + 1;
                let start_i = if window > 0 {
                    kv_len_i.saturating_sub(window)
                } else {
                    0
                };
                let q_h = &q[idx * head_dim..(idx + 1) * head_dim];
                let base = kv_h * total_positions * head_dim;
                crate::turboquant::online_softmax_attn_f32_scratch_capped_windowed(
                    q_h,
                    &k_all[base..base + kv_len_i * head_dim],
                    &v_all[base..base + kv_len_i * head_dim],
                    out_h,
                    head_dim,
                    kv_len_i,
                    scale,
                    start_i,
                    softcap,
                );
            });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The vector packer writes the reference packer's bytes: random blocks, exact
    /// ties on the rounding boundary, a negative extreme, repeated extremes (the
    /// FIRST one's sign sets the scale), all zeros, negative zeros.
    #[test]
    fn quantize_block_matches_the_scalar_reference() {
        let mut seed = 0x1234_5678u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let mut blocks: Vec<[f32; 32]> = Vec::new();
        for scale in [1.0f32, 1e-3, 37.5, 1e4] {
            for _ in 0..200 {
                let mut b = [0f32; 32];
                for x in b.iter_mut() {
                    *x = rnd() * scale;
                }
                blocks.push(b);
            }
        }
        // Every value an exact multiple of max/16: lands on the .5 boundaries.
        let mut ties = [0f32; 32];
        for (i, x) in ties.iter_mut().enumerate() {
            *x = (i as f32 - 16.0) * 0.25;
        }
        blocks.push(ties);
        let mut neg = [0.5f32; 32];
        neg[7] = -4.0;
        blocks.push(neg);
        let mut twice = [0.25f32; 32];
        twice[3] = 2.0;
        twice[20] = -2.0;
        blocks.push(twice);
        twice[3] = -2.0;
        twice[20] = 2.0;
        blocks.push(twice);
        blocks.push([0.0; 32]);
        blocks.push([-0.0; 32]);
        for b in &blocks {
            let (mut got, mut want) = ([0xAAu8; 18], [0x55u8; 18]);
            quantize_block(b, &mut got);
            quantize_block_scalar(b, &mut want);
            assert_eq!(got, want, "block {b:?}");
        }
    }

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn quantize_block_matches_gguf_dequant_reference() {
        // Round-trip through our encoder must agree with the canonical
        // GGUF-side Q4_0 dequant (rustllama-gguf::dequant::dequant_q4_0
        // uses the identical byte convention). We can't call across
        // crates here (gguf depends on kernels-cpu), so re-derive the
        // reference decode inline: same math as dequant_q4_0.
        let mut elems = [0f32; 32];
        let mut state = 0x12345678u32;
        for e in elems.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *e = ((state >> 8) as f32 / (1u32 << 24) as f32) * 4.0 - 2.0;
        }
        let mut packed = [0u8; Q4_0_BLOCK_BYTES];
        quantize_block(&elems, &mut packed);

        let d = f16::from_le_bytes([packed[0], packed[1]]).to_f32();
        let qs = &packed[2..18];
        let mut reference = [0f32; 32];
        for j in 0..16 {
            reference[j] = ((qs[j] & 0x0F) as i32 - 8) as f32 * d;
            reference[j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
        }

        let mut ours = [0f32; 32];
        dequantize_block(&packed, &mut ours);
        assert_eq!(
            ours, reference,
            "dequantize_block must match the GGUF reference decode"
        );

        // Reconstruction error bound: half a quantization step.
        let amax = elems.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let step = amax / 8.0 + 1e-6;
        for (o, e) in ours.iter().zip(elems.iter()) {
            assert!(
                (o - e).abs() <= step * 0.75 + 1e-3,
                "reconstruction off: got {o}, want ~{e} (step {step})"
            );
        }
    }

    #[test]
    fn quantize_block_extreme_element_hits_code_boundary() {
        // ggml's divisor choice (max / -8) maps the max-magnitude
        // element exactly to code 0 (when positive) with zero error.
        let mut elems = [0.25f32; 32];
        elems[7] = 2.0; // strictly dominant positive max
        let mut packed = [0u8; Q4_0_BLOCK_BYTES];
        quantize_block(&elems, &mut packed);
        let mut back = [0f32; 32];
        dequantize_block(&packed, &mut back);
        assert!(
            approx_eq(back[7], 2.0, 1e-2),
            "max element must round-trip near-exactly, got {}",
            back[7]
        );
    }

    #[test]
    fn mean_centering_reduces_quantization_error() {
        // The K mean-centering bias exists because Q4_0's symmetric
        // uniform grid wastes range on a large common-mode offset:
        // rows = mean + small signal quantize far worse than the
        // centered signal alone. This pins the *mechanism* the
        // engine-side bias subtract relies on.
        let n = 128usize;
        let mut raw = vec![0f32; n];
        let mut state = 99u32;
        let mean = 5.0f32;
        for e in raw.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *e = mean + ((state >> 8) as f32 / (1u32 << 24) as f32) * 0.5 - 0.25;
        }
        let centered: Vec<f32> = raw.iter().map(|v| v - mean).collect();

        let err = |src: &[f32]| -> f64 {
            let bytes_per = src.len() / Q4_0_BLOCK_ELEMS * Q4_0_BLOCK_BYTES;
            let mut packed = vec![0u8; bytes_per];
            quantize_row(src, &mut packed);
            let mut back = vec![0f32; src.len()];
            dequantize_row(&packed, &mut back);
            src.iter()
                .zip(&back)
                .map(|(a, b)| ((a - b) as f64).powi(2))
                .sum::<f64>()
        };
        let raw_err = err(&raw);
        let centered_err = err(&centered);
        assert!(
            centered_err * 4.0 < raw_err,
            "centering must cut Q4_0 error by >4x on offset-dominated rows: \
             raw {raw_err:.6} vs centered {centered_err:.6}"
        );
    }

    #[test]
    fn zero_block_roundtrips_to_zero() {
        let elems = [0f32; 32];
        let mut packed = [0u8; Q4_0_BLOCK_BYTES];
        quantize_block(&elems, &mut packed);
        let mut back = [1f32; 32];
        dequantize_block(&packed, &mut back);
        assert_eq!(back, [0f32; 32]);
    }

    /// Reference: dequantize whole cache then run the plain scalar
    /// F32 attention loop (same math as `gqa_attention_one_step`).
    #[allow(clippy::too_many_arguments)]
    fn reference_attn_from_packed(
        q: &[f32],
        k_packed: &[u8],
        v_packed: &[u8],
        out: &mut [f32],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_ctx: usize,
        kv_len: usize,
    ) {
        let bytes_per_row = head_dim / Q4_0_BLOCK_ELEMS * Q4_0_BLOCK_BYTES;
        let n_gqa = n_heads / n_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut k_f32 = vec![0f32; n_kv_heads * max_ctx * head_dim];
        let mut v_f32 = vec![0f32; n_kv_heads * max_ctx * head_dim];
        for h in 0..n_kv_heads {
            for t in 0..kv_len {
                let row_idx = h * max_ctx + t;
                let p = row_idx * bytes_per_row;
                let o = row_idx * head_dim;
                dequantize_row(&k_packed[p..p + bytes_per_row], &mut k_f32[o..o + head_dim]);
                dequantize_row(&v_packed[p..p + bytes_per_row], &mut v_f32[o..o + head_dim]);
            }
        }
        for h in 0..n_heads {
            let kv_h = h / n_gqa;
            let q_h = &q[h * head_dim..(h + 1) * head_dim];
            let mut scores = vec![0f32; kv_len];
            for t in 0..kv_len {
                let off = (kv_h * max_ctx + t) * head_dim;
                let mut acc = 0f32;
                for d in 0..head_dim {
                    acc += q_h[d] * k_f32[off + d];
                }
                scores[t] = acc * scale;
            }
            let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - m).exp();
                sum += *s;
            }
            for s in scores.iter_mut() {
                *s /= sum;
            }
            let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
            for v in out_h.iter_mut() {
                *v = 0.0;
            }
            for t in 0..kv_len {
                let off = (kv_h * max_ctx + t) * head_dim;
                for d in 0..head_dim {
                    out_h[d] += scores[t] * v_f32[off + d];
                }
            }
        }
    }

    fn synth_packed_cache(
        n_kv_heads: usize,
        head_dim: usize,
        max_ctx: usize,
        kv_len: usize,
        seed: u32,
    ) -> Vec<u8> {
        let bytes_per_row = head_dim / Q4_0_BLOCK_ELEMS * Q4_0_BLOCK_BYTES;
        let mut packed = vec![0u8; n_kv_heads * max_ctx * bytes_per_row];
        let mut state = seed;
        let mut row = vec![0f32; head_dim];
        for h in 0..n_kv_heads {
            for t in 0..kv_len {
                for e in row.iter_mut() {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    *e = ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
                }
                let p = (h * max_ctx + t) * bytes_per_row;
                quantize_row(&row, &mut packed[p..p + bytes_per_row]);
            }
        }
        packed
    }

    #[test]
    fn flash_decode_q4_0_matches_dequant_then_f32_attn() {
        let n_heads = 4;
        let n_kv_heads = 2;
        let head_dim = 32;
        let max_ctx = 64;
        let kv_len = 40;

        let k_packed = synth_packed_cache(n_kv_heads, head_dim, max_ctx, kv_len, 11);
        let v_packed = synth_packed_cache(n_kv_heads, head_dim, max_ctx, kv_len, 23);
        let mut state = 77u32;
        let mut q = vec![0f32; n_heads * head_dim];
        for e in q.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *e = ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        }

        let mut flash_out = vec![0f32; n_heads * head_dim];
        gqa_attention_flash_decode_q4_0(
            &q,
            &k_packed,
            &v_packed,
            &mut flash_out,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            kv_len,
        );
        let mut ref_out = vec![0f32; n_heads * head_dim];
        reference_attn_from_packed(
            &q,
            &k_packed,
            &v_packed,
            &mut ref_out,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            kv_len,
        );
        for (f, r) in flash_out.iter().zip(ref_out.iter()) {
            assert!(approx_eq(*f, *r, 1e-4), "flash {f} vs reference {r}");
        }
    }

    #[test]
    fn flash_prefill_q4_0_matches_decode_loop() {
        let n_heads = 4;
        let n_kv_heads = 2;
        let head_dim = 32;
        let max_ctx = 64;
        let kv_len_base = 8;
        let n_new = 6;
        let total = kv_len_base + n_new;

        let k_packed = synth_packed_cache(n_kv_heads, head_dim, max_ctx, total, 5);
        let v_packed = synth_packed_cache(n_kv_heads, head_dim, max_ctx, total, 9);
        let mut state = 3u32;
        let mut q = vec![0f32; n_new * n_heads * head_dim];
        for e in q.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *e = ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        }

        let mut prefill_out = vec![0f32; n_new * n_heads * head_dim];
        gqa_attention_flash_prefill_q4_0(
            &q,
            &k_packed,
            &v_packed,
            &mut prefill_out,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            kv_len_base,
            n_new,
        );

        for i in 0..n_new {
            let kv_len_i = kv_len_base + i + 1;
            let q_i = &q[i * n_heads * head_dim..(i + 1) * n_heads * head_dim];
            let mut step_out = vec![0f32; n_heads * head_dim];
            gqa_attention_flash_decode_q4_0(
                q_i,
                &k_packed,
                &v_packed,
                &mut step_out,
                n_heads,
                n_kv_heads,
                head_dim,
                max_ctx,
                kv_len_i,
            );
            let got = &prefill_out[i * n_heads * head_dim..(i + 1) * n_heads * head_dim];
            for (g, s) in got.iter().zip(step_out.iter()) {
                assert!(approx_eq(*g, *s, 1e-4), "prefill row {i}: {g} vs {s}");
            }
        }
    }

    // ---- Sliding-window + Gemma2 soft-cap (`_capped_windowed`) tests ----

    /// Naive windowed + soft-capped decode-step reference over DEQUANTIZED
    /// Q4_0 K/V. `window == 0` ⇒ full causal, `softcap == 0.0` ⇒ no cap.
    #[allow(clippy::too_many_arguments)]
    fn naive_q4_0_decode_ref(
        q: &[f32],
        k_packed: &[u8],
        v_packed: &[u8],
        out: &mut [f32],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_ctx: usize,
        kv_len: usize,
        window: usize,
        softcap: f32,
    ) {
        let bytes_per_row = head_dim / Q4_0_BLOCK_ELEMS * Q4_0_BLOCK_BYTES;
        let n_gqa = n_heads / n_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let start = if window > 0 {
            kv_len.saturating_sub(window)
        } else {
            0
        };
        let mut kf = vec![0f32; n_kv_heads * kv_len * head_dim];
        let mut vf = vec![0f32; n_kv_heads * kv_len * head_dim];
        for kv_h in 0..n_kv_heads {
            for t in 0..kv_len {
                let p = (kv_h * max_ctx + t) * bytes_per_row;
                let o = (kv_h * kv_len + t) * head_dim;
                dequantize_row(&k_packed[p..p + bytes_per_row], &mut kf[o..o + head_dim]);
                dequantize_row(&v_packed[p..p + bytes_per_row], &mut vf[o..o + head_dim]);
            }
        }
        for h in 0..n_heads {
            let kv_h = h / n_gqa;
            let q_h = &q[h * head_dim..(h + 1) * head_dim];
            let mut scores = Vec::new();
            for t in start..kv_len {
                let o = (kv_h * kv_len + t) * head_dim;
                let mut acc = 0f32;
                for d in 0..head_dim {
                    acc += q_h[d] * kf[o + d];
                }
                let mut s = acc * scale;
                if softcap > 0.0 {
                    s = softcap * (s / softcap).tanh();
                }
                scores.push(s);
            }
            let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut denom = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - m).exp();
                denom += *s;
            }
            let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
            for v in out_h.iter_mut() {
                *v = 0.0;
            }
            for (i, t) in (start..kv_len).enumerate() {
                let w = if denom > 0.0 { scores[i] / denom } else { 0.0 };
                let o = (kv_h * kv_len + t) * head_dim;
                for d in 0..head_dim {
                    out_h[d] += w * vf[o + d];
                }
            }
        }
    }

    #[test]
    fn q4_0_capped_windowed_passthrough_bit_identical() {
        let n_heads = 4;
        let n_kv_heads = 2;
        let head_dim = 32;
        let max_ctx = 64;
        let kv_len = 20;
        let k_packed = synth_packed_cache(n_kv_heads, head_dim, max_ctx, kv_len, 11);
        let v_packed = synth_packed_cache(n_kv_heads, head_dim, max_ctx, kv_len, 23);
        let q: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| (i as f32 * 0.07).sin())
            .collect();

        // Decode passthrough.
        let mut base = vec![0f32; n_heads * head_dim];
        let mut cw = vec![0f32; n_heads * head_dim];
        gqa_attention_flash_decode_q4_0(
            &q, &k_packed, &v_packed, &mut base, n_heads, n_kv_heads, head_dim, max_ctx, kv_len,
        );
        gqa_attention_flash_decode_q4_0_capped_windowed(
            &q, &k_packed, &v_packed, &mut cw, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, 0,
            0.0,
        );
        assert_eq!(base, cw, "q4_0 flash-decode passthrough not bit-identical");

        // Prefill passthrough.
        let kv_len_base = 8;
        let n_new = 6;
        let total = kv_len_base + n_new;
        let kp = synth_packed_cache(n_kv_heads, head_dim, max_ctx, total, 5);
        let vp = synth_packed_cache(n_kv_heads, head_dim, max_ctx, total, 9);
        let qp: Vec<f32> = (0..n_new * n_heads * head_dim)
            .map(|i| (i as f32 * 0.05).cos())
            .collect();
        let mut base_pf = vec![0f32; n_new * n_heads * head_dim];
        let mut cw_pf = vec![0f32; n_new * n_heads * head_dim];
        gqa_attention_flash_prefill_q4_0(
            &qp,
            &kp,
            &vp,
            &mut base_pf,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            kv_len_base,
            n_new,
        );
        gqa_attention_flash_prefill_q4_0_capped_windowed(
            &qp,
            &kp,
            &vp,
            &mut cw_pf,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            kv_len_base,
            n_new,
            0,
            0.0,
        );
        assert_eq!(
            base_pf, cw_pf,
            "q4_0 flash-prefill passthrough not bit-identical"
        );
    }

    #[test]
    fn q4_0_windowed_and_softcap_match_naive() {
        let n_heads = 4;
        let n_kv_heads = 2;
        let head_dim = 32;
        let max_ctx = 64;
        let kv_len = 5;
        let k_packed = synth_packed_cache(n_kv_heads, head_dim, max_ctx, kv_len, 11);
        let v_packed = synth_packed_cache(n_kv_heads, head_dim, max_ctx, kv_len, 23);
        let q: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| (i as f32 * 0.07).sin())
            .collect();

        // (b) windowed: window=2, kv_len=5.
        let mut naive = vec![0f32; n_heads * head_dim];
        naive_q4_0_decode_ref(
            &q, &k_packed, &v_packed, &mut naive, n_heads, n_kv_heads, head_dim, max_ctx, kv_len,
            2, 0.0,
        );
        let mut got = vec![0f32; n_heads * head_dim];
        gqa_attention_flash_decode_q4_0_capped_windowed(
            &q, &k_packed, &v_packed, &mut got, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, 2,
            0.0,
        );
        for (g, n) in got.iter().zip(naive.iter()) {
            assert!((g - n).abs() < 1e-5, "q4_0 windowed {g} vs naive {n}");
        }

        // (c) soft-cap: softcap=50.0, full window.
        let mut naive_sc = vec![0f32; n_heads * head_dim];
        naive_q4_0_decode_ref(
            &q,
            &k_packed,
            &v_packed,
            &mut naive_sc,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            kv_len,
            0,
            50.0,
        );
        let mut got_sc = vec![0f32; n_heads * head_dim];
        gqa_attention_flash_decode_q4_0_capped_windowed(
            &q,
            &k_packed,
            &v_packed,
            &mut got_sc,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            kv_len,
            0,
            50.0,
        );
        for (g, n) in got_sc.iter().zip(naive_sc.iter()) {
            assert!((g - n).abs() < 1e-5, "q4_0 softcap {g} vs naive {n}");
        }
    }
}
