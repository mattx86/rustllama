//! Inkling (`inkling`, `inkling2`, `inkling2_loop`) forward against reference logits.
//!
//! `RUSTLLAMA_INKLING_FIXTURE` names one or more (comma-separated) fixture stems, each with
//! `<stem>.gguf`, `<stem>.ids` (space-separated token ids) and `<stem>.logits` (f32,
//! `[tokens][vocab]`: every position's next-token logits from a float64 reference forward,
//! `-inf` past the unpadded vocab). The model runs the ids as one prefill, again split into
//! a prefill, single decode steps and further chunks, and again in chunks of three (never
//! aligned with the sliding window or the block boundaries), and every chunk's last logits
//! must match. Skipped when unset (the fixtures are built out of tree).
//!
//! Tolerance: 5e-3 of the logits' scale. The reference rounds K / V to f16 as the runtime
//! caches them, and an f32 forward rounds some elements the other way; looped three times,
//! those flips grow: the reference alone, run in f32 against f64, moves the looped fixture's
//! logits by up to 1.3e-3 of their scale (this forward: 1.3e-3 too, at the same positions).
//! A fixture must also keep its MoE routing clear of near-ties: a top-k margin of 1e-4..6e-4
//! flips under that noise and moves a position's logits by ~0.5 (seen: a seed whose smallest
//! margins were 2.4e-4 / 1.4e-4 failed exactly at those rows; the generator prints them).

use rustllama_gguf::Gguf;
use rustllama_models::inkling_arch::InklingModel;

#[test]
fn inkling_forward_matches_reference_logits() {
    let Ok(stems) = std::env::var("RUSTLLAMA_INKLING_FIXTURE") else {
        eprintln!("RUSTLLAMA_INKLING_FIXTURE unset: skipped");
        return;
    };
    for stem in stems.split(',').filter(|s| !s.is_empty()) {
        let g = Gguf::open(format!("{stem}.gguf")).unwrap();
        let m = InklingModel::load(&g).unwrap();
        let ids: Vec<i32> = std::fs::read_to_string(format!("{stem}.ids"))
            .unwrap()
            .split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect();
        let want: Vec<f32> = std::fs::read(format!("{stem}.logits"))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let v = m.vocab;
        assert_eq!(want.len(), ids.len() * v, "{stem}: logits size");
        let n = ids.len();
        assert!(n > 15, "{stem}: needs more than 15 tokens");
        let threes: Vec<usize> = (0..n).step_by(3).map(|at| 3.min(n - at)).collect();
        let splits = [vec![n], vec![7, 1, 1, 6, n - 15], threes];
        for split in splits {
            let mut st = m.new_state();
            let mut logits = vec![0f32; v];
            let mut at = 0;
            for len in split {
                m.forward_tokens(&ids[at..at + len], &mut st, &mut logits);
                at += len;
                let w = &want[(at - 1) * v..at * v];
                let scale = w
                    .iter()
                    .filter(|x| x.is_finite())
                    .fold(0f32, |a, x| a.max(x.abs()));
                let mut err = 0f32;
                for (x, y) in logits.iter().zip(w) {
                    if y.is_finite() {
                        err = err.max((x - y).abs());
                    } else {
                        assert_eq!(x, y, "{stem}: position {}: a padded logit", at - 1);
                    }
                }
                eprintln!(
                    "{stem}: position {}: max err {err:.3e} (scale {scale:.3e})",
                    at - 1
                );
                assert!(
                    err <= 5e-3 * scale,
                    "{stem}: position {}: max err {err} vs logits up to {scale}",
                    at - 1
                );
            }
        }
    }
}
