//! Row packers for quantized K/V caches that are written once per new token.
//!
//! A K/V cache stores every new token's K and V row for every layer and head, so
//! its row quantizer runs `2 * n_layers * n_kv_heads` times per decode token (576
//! on a 36-layer, 8-kv-head model). The scalar forms are dominated by a serial
//! max-magnitude scan and a libm `round` per value — about a microsecond a row,
//! which is several percent of a GPU decode token. The vector forms here write the
//! same bytes.

/// `src` (little-endian IEEE f16 values as raw bytes, any alignment) into `out`.
/// The device hands K/V rows back as f16; this is the first thing every packer
/// does with them, 8 values per instruction where the CPU has F16C.
pub fn f16_bytes_to_f32(src: &[u8], out: &mut [f32]) {
    assert_eq!(src.len(), out.len() * 2);
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx") {
            // SAFETY: features detected; `src` holds two bytes per output value.
            done = unsafe { f16_bytes_to_f32_f16c(src, out) };
        }
    }
    for (o, b) in out[done..]
        .iter_mut()
        .zip(src[done * 2..].as_chunks::<2>().0)
    {
        *o = half::f16::from_le_bytes(*b).to_f32();
    }
}

/// F16C body of [`f16_bytes_to_f32`]: converts whole groups of 8, returns how many
/// values it wrote.
///
/// # Safety
/// AVX + F16C must be available; `src.len() == out.len() * 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn f16_bytes_to_f32_f16c(src: &[u8], out: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let n = out.len() / 8 * 8;
    let (s, o) = (src.as_ptr(), out.as_mut_ptr());
    let mut i = 0;
    while i < n {
        let h = _mm_loadu_si128(s.add(i * 2) as *const __m128i);
        _mm256_storeu_ps(o.add(i), _mm256_cvtph_ps(h));
        i += 8;
    }
    n
}

/// Quantize one K/V row to `Q8_0`: per-row absmax scale, signed 8-bit codes
/// (`code = round(x / scale)`, `scale = max|x| / 127`). Returns the scale; the
/// dequant is `code as f32 * scale` — exact for the extreme value, within
/// `scale / 2` for every other. An all-zero row stores zeros and scale `1.0`.
pub fn quantize_row_q8_0(row: &[f32], out_q: &mut [i8]) -> f32 {
    assert_eq!(row.len(), out_q.len());
    #[cfg(target_arch = "x86_64")]
    {
        if !row.is_empty() && row.len() % 8 == 0 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected; equal lengths, a multiple of 8.
            if let Some(scale) = unsafe { quantize_row_q8_0_avx2(row, out_q) } {
                return scale;
            }
        }
    }
    quantize_row_q8_0_scalar(row, out_q)
}

/// The reference form of [`quantize_row_q8_0`].
fn quantize_row_q8_0_scalar(row: &[f32], out_q: &mut [i8]) -> f32 {
    let mut max_abs = 0f32;
    for &x in row {
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        for q in out_q.iter_mut() {
            *q = 0;
        }
        return 1.0;
    }
    let scale = max_abs / 127.0;
    let inv = 1.0 / scale;
    for (q, &x) in out_q.iter_mut().zip(row.iter()) {
        let r = (x * inv).round();
        *q = r.clamp(-128.0, 127.0) as i8;
    }
    scale
}

/// AVX2 [`quantize_row_q8_0`]: the scalar form's bytes and scale. `None` (nothing
/// meaningful written) when the row holds a non-finite value — the scalar form's
/// comparisons and casts define those cases, so the caller runs it instead.
///
/// # Safety
/// AVX2 must be available; `row.len() == out_q.len()`, a non-zero multiple of 8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
unsafe fn quantize_row_q8_0_avx2(row: &[f32], out_q: &mut [i8]) -> Option<f32> {
    use std::arch::x86_64::*;
    let n = row.len();
    let p = row.as_ptr();
    let sign = _mm256_set1_ps(-0.0);
    // Max magnitude, two accumulators (the max is a serial chain otherwise), and a
    // NaN flag — `max_ps` silently drops NaNs.
    let (mut m0, mut m1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut nan = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let (x0, x1) = (_mm256_loadu_ps(p.add(i)), _mm256_loadu_ps(p.add(i + 8)));
        nan = _mm256_or_ps(nan, _mm256_cmp_ps(x0, x1, _CMP_UNORD_Q));
        m0 = _mm256_max_ps(m0, _mm256_andnot_ps(sign, x0));
        m1 = _mm256_max_ps(m1, _mm256_andnot_ps(sign, x1));
        i += 16;
    }
    if i < n {
        let x = _mm256_loadu_ps(p.add(i));
        nan = _mm256_or_ps(nan, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
        m0 = _mm256_max_ps(m0, _mm256_andnot_ps(sign, x));
    }
    let m = _mm256_max_ps(m0, m1);
    let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    let max_abs = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1)));
    if _mm256_movemask_ps(nan) != 0 || !max_abs.is_finite() {
        return None;
    }
    if max_abs == 0.0 {
        out_q.fill(0);
        return Some(1.0);
    }
    let scale = max_abs / 127.0;
    let inv = 1.0 / scale;
    let invv = _mm256_set1_ps(inv);
    // round() = half away from zero: truncate(r + copysign(0.5 - ulp, r)). (Adding a
    // plain 0.5 would carry 0.49999997 up to 1.)
    let near_half = _mm256_set1_ps(f32::from_bits(0.5f32.to_bits() - 1));
    let (lo, hi) = (_mm256_set1_ps(-128.0), _mm256_set1_ps(127.0));
    let q = out_q.as_mut_ptr();
    let mut i = 0;
    while i < n {
        let r = _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), invv);
        let r = _mm256_round_ps(
            _mm256_add_ps(r, _mm256_or_ps(_mm256_and_ps(r, sign), near_half)),
            _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC,
        );
        let c = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(r, lo), hi));
        let c16 = _mm_packs_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1));
        _mm_storel_epi64(q.add(i) as *mut __m128i, _mm_packs_epi16(c16, c16));
        i += 8;
    }
    Some(scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The vector packer writes the reference packer's codes and scale: random rows
    /// at several magnitudes, values on the rounding boundary (k + 0.5 steps and the
    /// float just below one), a negative extreme, zeros, and a row length the vector
    /// form does not take.
    #[test]
    fn q8_0_row_matches_the_scalar_reference() {
        let mut seed = 0x9E37_79B9u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for n in [8usize, 64, 128, 256] {
            for scale in [1.0f32, 3e-4, 91.0, 2.5e5] {
                for _ in 0..50 {
                    rows.push((0..n).map(|_| rnd() * scale).collect());
                }
            }
        }
        // max = 127 => scale 1, inv 1: the values ARE the pre-round quotients.
        let mut ties: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) + 0.5).collect();
        ties[0] = 127.0;
        ties[1] = f32::from_bits(0.5f32.to_bits() - 1);
        ties[2] = -f32::from_bits(0.5f32.to_bits() - 1);
        ties[3] = f32::from_bits(1.5f32.to_bits() - 1);
        ties[4] = -126.5;
        rows.push(ties);
        let mut neg = vec![0.125f32; 64];
        neg[9] = -3.0;
        rows.push(neg);
        rows.push(vec![0.0; 128]);
        rows.push(vec![-0.0; 128]);
        rows.push((0..20).map(|i| i as f32 * 0.3 - 2.0).collect()); // not a multiple of 8
        for r in &rows {
            let (mut got, mut want) = (vec![7i8; r.len()], vec![-7i8; r.len()]);
            let gs = quantize_row_q8_0(r, &mut got);
            let ws = quantize_row_q8_0_scalar(r, &mut want);
            assert_eq!(gs.to_bits(), ws.to_bits());
            assert_eq!(got, want);
        }
    }

    /// The f16 row reader gives what `half` gives, for any length and alignment.
    #[test]
    fn f16_bytes_read_matches_half() {
        let vals: Vec<f32> = (0..77)
            .map(|i| ((i * 2654435761usize) % 4001) as f32 * 0.37 - 700.0)
            .chain([0.0, -0.0, 65504.0, -65504.0, 6e-8, f32::INFINITY])
            .collect();
        let mut bytes = vec![0u8]; // odd offset: unaligned on purpose
        for &v in &vals {
            bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        for n in [0usize, 1, 7, 8, 9, 64, vals.len()] {
            let mut got = vec![9.0f32; n];
            f16_bytes_to_f32(&bytes[1..1 + n * 2], &mut got);
            for (g, &v) in got.iter().zip(&vals) {
                assert_eq!(g.to_bits(), half::f16::from_f32(v).to_f32().to_bits());
            }
        }
    }

    /// Non-finite input takes the reference path (same result as calling it).
    #[test]
    fn q8_0_row_with_nan_or_inf_uses_the_reference() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut r = vec![0.5f32; 64];
            r[17] = bad;
            let (mut got, mut want) = (vec![1i8; 64], vec![2i8; 64]);
            let gs = quantize_row_q8_0(&r, &mut got);
            let ws = quantize_row_q8_0_scalar(&r, &mut want);
            assert_eq!(gs.to_bits(), ws.to_bits());
            assert_eq!(got, want);
        }
    }
}
