//! DeepSeek V4 (`deepseek4`) and V4.1 (`deepseek41`) forward against reference logits.
//!
//! `RUSTLLAMA_DSV4_FIXTURE` names one or more (comma-separated) fixture stems, each with
//! `<stem>.gguf` (a deepseek4 or deepseek41 model), `<stem>.ids` (space-separated token ids) and
//! `<stem>.logits` (f32, `[tokens][vocab]`: every position's next-token logits from a
//! reference forward). The model runs the ids as one prefill, again split into a prefill,
//! single decode steps and further chunks, and again in chunks of three (never aligned
//! with a compression group or the window), and every chunk's last logits must match.
//! Skipped when unset (the fixtures are built out of tree).

use rustllama_gguf::Gguf;
use rustllama_models::dsv4_arch::DeepSeekV4Model;

#[test]
fn dsv4_forward_matches_reference_logits() {
    let Ok(stems) = std::env::var("RUSTLLAMA_DSV4_FIXTURE") else {
        eprintln!("RUSTLLAMA_DSV4_FIXTURE unset: skipped");
        return;
    };
    for stem in stems.split(',').filter(|s| !s.is_empty()) {
        let g = Gguf::open(format!("{stem}.gguf")).unwrap();
        let m = DeepSeekV4Model::load(&g).unwrap();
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
                let scale = w.iter().fold(0f32, |a, x| a.max(x.abs()));
                let err = logits
                    .iter()
                    .zip(w)
                    .fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!(
                    "{stem}: position {}: max err {err:.3e} (scale {scale:.3e})",
                    at - 1
                );
                assert!(
                    err <= 1e-3 * scale,
                    "{stem}: position {}: max err {err} vs logits up to {scale}",
                    at - 1
                );
            }
        }
    }
}
