//! Qwen3-Next (`qwen3next`) loads onto the Qwen3.5 hybrid forward.
//!
//! Qwen3-Next GGUFs keep HF's layout: each DeltaNet layer's q / k / v / z in ONE
//! `ssm_in` (per key head: q | k | v | z) and b / a in ONE `ssm_ba` (per key head:
//! b | a), the value heads in GROUPED order (value head `j` reads key head
//! `j / (n_v / n_k)`), and no `full_attention_interval` key (every fourth layer is
//! attention). Qwen3.5's tensors are split and the value heads TILED (head `h` reads
//! key head `h % n_k`). The loader splits the fused rows into the Qwen3.5 tensors and
//! the forward maps value heads to key heads by the model's own order.
//!
//! The fixture writes ONE model's values in both layouts (`SynthHybridLayout`): the
//! Qwen3-Next file holds the tiled file's tensors with every value-head-indexed row,
//! channel and column moved to its grouped place. The two must give the same logits,
//! per token and through the batched prefill.

use rustllama_gguf::synth::{
    write_synthetic_llama_gguf, SynthHybrid, SynthHybridLayout, SynthLlama,
};
use rustllama_gguf::Gguf;
use rustllama_models::llama_arch::{DeltaNetCache, HybridLayer, KvCache, LlamaModel};

const N_LAYERS: u32 = 4;

fn write(layout: SynthHybridLayout, tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rustllama-qwen3next-{tag}-{}.gguf",
        std::process::id()
    ));
    let params = SynthLlama {
        n_layers: N_LAYERS,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 32,
        d_model: 64,
        d_ff: 128,
        vocab: 64,
        ctx: 64,
        seed: 7,
        hybrid: Some(SynthHybrid {
            full_attention_interval: 4,
            ssm_state_size: 32,
            ssm_conv_kernel: 4,
            // Two key heads, four value heads: r = 2, so grouped != tiled.
            ssm_group_count: 2,
            ssm_time_step_rank: 4,
            ssm_inner_size: 128,
            shared_expert_feed_forward_length: None,
            nextn_predict_layers: 0,
            layout,
        }),
        ..SynthLlama::default()
    };
    write_synthetic_llama_gguf(&path, &params);
    path
}

struct Pair {
    tiled: LlamaModel,
    grouped: LlamaModel,
    paths: [std::path::PathBuf; 2],
}

impl Drop for Pair {
    fn drop(&mut self) {
        for p in &self.paths {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn load_pair(tag: &str) -> Pair {
    let a = write(SynthHybridLayout::Qwen35, &format!("{tag}-tiled"));
    let b = write(SynthHybridLayout::Qwen3Next, &format!("{tag}-grouped"));
    let tiled = LlamaModel::load(&Gguf::open(&a).expect("open qwen35 gguf")).expect("qwen35 loads");
    let grouped =
        LlamaModel::load(&Gguf::open(&b).expect("open qwen3next gguf")).expect("qwen3next loads");
    Pair {
        tiled,
        grouped,
        paths: [a, b],
    }
}

fn assert_close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let scale = a.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let err = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    assert!(
        a.iter().chain(b).all(|v| v.is_finite()),
        "{what}: non-finite"
    );
    assert!(
        err <= 2e-3 * scale.max(1.0),
        "{what}: max |diff| {err} against logits of {scale}"
    );
}

#[test]
fn qwen3next_detects_grouped_heads_and_its_attention_layers() {
    let pair = load_pair("detect");
    let t = pair.tiled.cfg.hybrid.as_ref().expect("qwen35 is hybrid");
    let g = pair
        .grouped
        .cfg
        .hybrid
        .as_ref()
        .expect("qwen3next is hybrid");
    assert!(!t.v_grouped, "qwen35 value heads are tiled");
    assert!(g.v_grouped, "qwen3next value heads are grouped");
    assert_eq!(
        g.full_attention_interval, 4,
        "qwen3next: attention every fourth layer"
    );
    let layers = pair
        .grouped
        .weights
        .hybrid_layers
        .as_ref()
        .expect("hybrid layers");
    assert_eq!(layers.len(), N_LAYERS as usize);
    for (i, l) in layers.iter().enumerate() {
        let attn = matches!(l, HybridLayer::FullAttention(_));
        assert_eq!(
            attn,
            i == 3,
            "layer {i}: attention only on the fourth layer"
        );
    }
}

#[test]
fn qwen3next_layout_matches_qwen35_layout() {
    let pair = load_pair("fwd");
    let max_ctx = 32usize;
    let caches = |m: &LlamaModel| {
        let hyb = m.weights.hybrid_layers.as_ref().unwrap();
        (
            KvCache::new(&m.cfg, max_ctx),
            DeltaNetCache::new_for_hybrid(&m.cfg, hyb).expect("dn cache"),
        )
    };
    let prompt: [i32; 9] = [3, 1, 4, 1, 5, 9, 2, 6, 5];
    let vocab = pair.tiled.cfg.vocab_size;

    // Token by token: every position's logits.
    let (mut kv_t, mut dn_t) = caches(&pair.tiled);
    let (mut kv_g, mut dn_g) = caches(&pair.grouped);
    let (mut lt, mut lg) = (vec![0f32; vocab], vec![0f32; vocab]);
    for (pos, &tok) in prompt.iter().enumerate() {
        pair.tiled
            .forward_one_hybrid(tok, pos as u32, &mut kv_t, &mut dn_t, &mut lt);
        pair.grouped
            .forward_one_hybrid(tok, pos as u32, &mut kv_g, &mut dn_g, &mut lg);
        assert_close(&lt, &lg, &format!("decode position {pos}"));
    }

    // Batched prefill of the first six, then decode steps on top of it.
    let (mut kv_t, mut dn_t) = caches(&pair.tiled);
    let (mut kv_g, mut dn_g) = caches(&pair.grouped);
    let pt = pair
        .tiled
        .forward_prefill_hybrid(&prompt[..6], 0, &mut kv_t, &mut dn_t);
    let pg = pair
        .grouped
        .forward_prefill_hybrid(&prompt[..6], 0, &mut kv_g, &mut dn_g);
    assert_close(&pt, &pg, "prefill");
    for (pos, &tok) in prompt.iter().enumerate().skip(6) {
        pair.tiled
            .forward_one_hybrid(tok, pos as u32, &mut kv_t, &mut dn_t, &mut lt);
        pair.grouped
            .forward_one_hybrid(tok, pos as u32, &mut kv_g, &mut dn_g, &mut lg);
        assert_close(&lt, &lg, &format!("decode after prefill, position {pos}"));
    }
}
