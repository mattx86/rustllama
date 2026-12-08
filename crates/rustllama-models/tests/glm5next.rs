//! GLM-5.3-Flash (`glm5-next`) forward against reference logits.
//!
//! `RUSTLLAMA_GLM5NEXT_FIXTURE` names one or more (comma-separated) fixture stems, each
//! with `<stem>.gguf` (a glm5-next model), `<stem>.ids` (space-separated token ids) and
//! `<stem>.logits` (f32, `[tokens][vocab]`: every position's next-token logits from a
//! reference forward). The model runs the ids as one prefill and again split into a
//! prefill, single decode steps and further chunks, and every chunk's last logits must
//! match. Skipped when unset (the fixtures are built out of tree).

use rustllama_gguf::Gguf;
use rustllama_models::glm5next_arch::Glm5NextModel;

#[test]
fn glm5next_forward_matches_reference_logits() {
    let Ok(stems) = std::env::var("RUSTLLAMA_GLM5NEXT_FIXTURE") else {
        eprintln!("RUSTLLAMA_GLM5NEXT_FIXTURE unset: skipped");
        return;
    };
    for stem in stems.split(',').filter(|s| !s.is_empty()) {
        let g = Gguf::open(format!("{stem}.gguf")).unwrap();
        let m = Glm5NextModel::load(&g).unwrap();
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
        let splits = [vec![n], vec![7, 1, 1, 6, n - 15]];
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
