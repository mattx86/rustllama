//! Synthetic safetensors directories, written here, opened as GGUFs.

use std::path::{Path, PathBuf};

use serde_json::json;

use super::relay::tests_support::pack;
use crate::{GgmlType, Gguf, MetadataValue};

/// One tensor of a synthetic checkpoint.
pub(crate) struct T {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<u64>,
    pub data: Vec<u8>,
}

pub(crate) fn f32_t(name: &str, shape: &[u64], v: &[f32]) -> T {
    T {
        name: name.into(),
        dtype: "F32",
        shape: shape.to_vec(),
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

pub(crate) fn bf16_t(name: &str, shape: &[u64], v: &[f32]) -> T {
    T {
        name: name.into(),
        dtype: "BF16",
        shape: shape.to_vec(),
        data: v
            .iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
            .collect(),
    }
}

/// An MLX affine-quantized matrix `[rows, k]` (`.weight` / `.scales` / `.biases`), and
/// the values it stands for.
pub(crate) fn affine(
    module: &str,
    rows: usize,
    k: usize,
    bits: u32,
    group: usize,
    seed: u64,
) -> (Vec<T>, Vec<f32>) {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let codes: Vec<u8> = (0..rows * k)
        .map(|_| (next() % (1 << bits)) as u8)
        .collect();
    let ng = rows * k / group;
    let sc: Vec<f32> = (0..ng).map(|_| (1 + next() % 64) as f32 / 1024.0).collect();
    let bi: Vec<f32> = (0..ng).map(|_| -((next() % 64) as f32) / 256.0).collect();
    let vals: Vec<f32> = (0..rows * k)
        .map(|i| sc[i / group] * codes[i] as f32 + bi[i / group])
        .collect();
    let packed = pack(&codes, bits);
    let t = vec![
        T {
            name: format!("{module}.weight"),
            dtype: "U32",
            shape: vec![rows as u64, (k as u64 * bits as u64) / 32],
            data: packed,
        },
        bf16_t(
            &format!("{module}.scales"),
            &[rows as u64, (k / group) as u64],
            &sc,
        ),
        bf16_t(
            &format!("{module}.biases"),
            &[rows as u64, (k / group) as u64],
            &bi,
        ),
    ];
    (t, vals)
}

pub(crate) fn write_safetensors(path: &Path, tensors: &[T]) {
    let mut header = serde_json::Map::new();
    let mut off = 0u64;
    for t in tensors {
        let n = t.data.len() as u64;
        header.insert(
            t.name.clone(),
            json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [off, off + n]}),
        );
        off += n;
    }
    let mut h = serde_json::to_vec(&header).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&h);
    for t in tensors {
        bytes.extend_from_slice(&t.data);
    }
    std::fs::write(path, bytes).unwrap();
}

/// A tiny byte-level BPE `tokenizer.json` with `n` tokens.
pub(crate) fn tokenizer_json(n: usize) -> serde_json::Value {
    let mut vocab = serde_json::Map::new();
    for i in 0..n - 1 {
        vocab.insert(format!("t{i}"), json!(i));
    }
    json!({
        "version": "1.0",
        "added_tokens": [{"id": n - 1, "content": "<|end|>", "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "vocab": vocab, "merges": ["t0 t1"]}
    })
}

/// A fresh directory under the target dir (removed first if it exists).
pub(crate) fn fresh_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustllama-mlx-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub(crate) fn write_dir(dir: &Path, config: serde_json::Value, tensors: &[T], vocab: usize) {
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tokenizer_json(vocab)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&json!({"eos_token": "<|end|>", "add_bos_token": false,
            "chat_template": "{{ messages }}"}))
        .unwrap(),
    )
    .unwrap();
    write_safetensors(&dir.join("model.safetensors"), tensors);
}

fn decode(g: &Gguf, name: &str) -> Vec<f32> {
    let info = g.tensor(name).unwrap_or_else(|| panic!("no {name}"));
    let bytes = g.tensor_bytes(name).unwrap();
    let mut out = vec![0f32; info.element_count() as usize];
    match info.dtype {
        GgmlType::F32 => {
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        }
        GgmlType::F16 => crate::dequant::dequant_f16(bytes, &mut out),
        GgmlType::Bf16 => crate::dequant::dequant_bf16(bytes, &mut out),
        GgmlType::Q4_1 => crate::dequant::dequant_q4_1(bytes, &mut out),
        GgmlType::Q5_1 => crate::dequant::dequant_q5_1(bytes, &mut out),
        t if crate::ma::bits_of(t).is_some() => {
            crate::ma::dequant_ma(crate::ma::bits_of(t).unwrap(), bytes, &mut out)
        }
        t => panic!("decode {t:?}"),
    }
    out
}

fn md_u32(g: &Gguf, k: &str) -> u32 {
    g.metadata_get(k)
        .and_then(|v| v.as_u32())
        .unwrap_or_else(|| panic!("no {k}"))
}

fn ramp(n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * scale)
        .collect()
}

/// A one-layer Qwen3 MLX checkpoint: 4-bit weights, a 3-bit and a 5-bit override,
/// bf16 norms, a tied embedding.
#[test]
fn qwen3_mlx_dir_opens_as_gguf() {
    let dir = fresh_dir("qwen3");
    let (d, hd, nh, nkv, ff, vocab) = (128usize, 64usize, 2usize, 1usize, 192usize, 16usize);
    let mut ts = Vec::new();
    let mut want = std::collections::HashMap::new();
    for (i, (module, rows, k, bits)) in [
        ("model.embed_tokens", vocab, d, 4),
        ("model.layers.0.self_attn.q_proj", nh * hd, d, 4),
        ("model.layers.0.self_attn.k_proj", nkv * hd, d, 4),
        ("model.layers.0.self_attn.v_proj", nkv * hd, d, 4),
        ("model.layers.0.self_attn.o_proj", d, nh * hd, 4),
        ("model.layers.0.mlp.gate_proj", ff, d, 4),
        ("model.layers.0.mlp.up_proj", ff, d, 5),
        ("model.layers.0.mlp.down_proj", d, ff, 3),
    ]
    .into_iter()
    .enumerate()
    {
        let (t, v) = affine(module, rows, k, bits, 64, 100 + i as u64);
        ts.extend(t);
        want.insert(module.to_string(), v);
    }
    for n in ["input_layernorm", "post_attention_layernorm"] {
        ts.push(bf16_t(
            &format!("model.layers.0.{n}.weight"),
            &[d as u64],
            &ramp(d, 0.01),
        ));
    }
    for n in ["q_norm", "k_norm"] {
        ts.push(bf16_t(
            &format!("model.layers.0.self_attn.{n}.weight"),
            &[hd as u64],
            &ramp(hd, 0.02),
        ));
    }
    ts.push(bf16_t("model.norm.weight", &[d as u64], &ramp(d, 0.03)));
    write_dir(
        &dir,
        json!({
            "model_type": "qwen3", "hidden_size": d, "num_hidden_layers": 1,
            "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd,
            "intermediate_size": ff, "vocab_size": vocab, "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0, "max_position_embeddings": 4096,
            "tie_word_embeddings": true,
            "quantization": {"group_size": 64, "bits": 4,
                "model.layers.0.mlp.down_proj": {"group_size": 64, "bits": 3},
                "model.layers.0.mlp.up_proj": {"group_size": 64, "bits": 5}}
        }),
        &ts,
        vocab,
    );
    assert!(super::is_mlx_dir(&dir));
    let g = Gguf::open(&dir).unwrap();
    assert_eq!(g.architecture(), Some("qwen3"));
    assert_eq!(md_u32(&g, "qwen3.block_count"), 1);
    assert_eq!(md_u32(&g, "qwen3.attention.key_length"), hd as u32);
    assert_eq!(md_u32(&g, "qwen3.feed_forward_length"), ff as u32);
    assert!(
        g.tensor("output.weight").is_none(),
        "tied: no output tensor"
    );
    let ty = |n: &str| g.tensor(n).unwrap().dtype;
    assert_eq!(ty("token_embd.weight"), GgmlType::Ma4);
    assert_eq!(ty("blk.0.ffn_up.weight"), GgmlType::Ma5);
    assert_eq!(ty("blk.0.ffn_down.weight"), GgmlType::Ma3);
    // One-dimensional weights are f32, as a GGUF holds them.
    assert_eq!(ty("blk.0.attn_norm.weight"), GgmlType::F32);
    assert_eq!(
        g.tensor("blk.0.attn_q.weight").unwrap().dims,
        vec![d as u64, (nh * hd) as u64]
    );
    assert_eq!(
        g.tensor("blk.0.ffn_down.weight").unwrap().dims,
        vec![ff as u64, d as u64]
    );
    for (gname, module) in [
        ("token_embd.weight", "model.embed_tokens"),
        ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj"),
        (
            "blk.0.attn_output.weight",
            "model.layers.0.self_attn.o_proj",
        ),
        ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj"),
        ("blk.0.ffn_up.weight", "model.layers.0.mlp.up_proj"),
    ] {
        assert_eq!(decode(&g, gname), want[module], "{gname}");
    }
    let down: Vec<f32> = want["model.layers.0.mlp.down_proj"]
        .iter()
        .map(|&v| half::f16::from_f32(v).to_f32())
        .collect();
    assert_eq!(decode(&g, "blk.0.ffn_down.weight"), down);
    // The bf16 norm, widened to f32, is written into the anonymous mapping.
    assert_eq!(
        g.tensor("blk.0.attn_norm.weight").unwrap().shard,
        g.mmaps.len()
    );
    // Tokenizer.
    assert!(matches!(
        g.metadata_get("tokenizer.huggingface.json"),
        Some(MetadataValue::String(_))
    ));
    assert_eq!(
        md_u32(&g, "tokenizer.ggml.eos_token_id"),
        (vocab - 1) as u32
    );
    assert!(matches!(
        g.metadata_get("tokenizer.ggml.tokens"),
        Some(MetadataValue::Array(a)) if a.len() == vocab
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Llama stores q / k for the interleaved rotation: each head's rows come out reordered
/// (and v, untouched, stays a view of the file).
#[test]
fn llama_qk_rows_are_interleaved_per_head() {
    let dir = fresh_dir("llama");
    let (d, hd, nh, nkv, ff, vocab) = (16usize, 8usize, 2usize, 1usize, 32usize, 8usize);
    let rows = |n: usize, k: usize, base: f32| -> Vec<f32> {
        (0..n * k)
            .map(|i| base + (i / k) as f32 + (i % k) as f32 / 100.0)
            .collect()
    };
    let q = rows(nh * hd, d, 0.0);
    let k = rows(nkv * hd, d, 100.0);
    let mut ts = vec![
        f32_t(
            "model.embed_tokens.weight",
            &[vocab as u64, d as u64],
            &rows(vocab, d, 0.5),
        ),
        f32_t(
            "model.layers.0.self_attn.q_proj.weight",
            &[(nh * hd) as u64, d as u64],
            &q,
        ),
        f32_t(
            "model.layers.0.self_attn.k_proj.weight",
            &[(nkv * hd) as u64, d as u64],
            &k,
        ),
        f32_t(
            "model.layers.0.self_attn.v_proj.weight",
            &[(nkv * hd) as u64, d as u64],
            &rows(nkv * hd, d, 200.0),
        ),
        f32_t(
            "model.layers.0.self_attn.o_proj.weight",
            &[d as u64, (nh * hd) as u64],
            &rows(d, nh * hd, 300.0),
        ),
        f32_t(
            "model.layers.0.mlp.gate_proj.weight",
            &[ff as u64, d as u64],
            &rows(ff, d, 1.0),
        ),
        f32_t(
            "model.layers.0.mlp.up_proj.weight",
            &[ff as u64, d as u64],
            &rows(ff, d, 2.0),
        ),
        f32_t(
            "model.layers.0.mlp.down_proj.weight",
            &[d as u64, ff as u64],
            &rows(d, ff, 3.0),
        ),
        f32_t(
            "lm_head.weight",
            &[vocab as u64, d as u64],
            &rows(vocab, d, 4.0),
        ),
    ];
    for n in ["input_layernorm", "post_attention_layernorm"] {
        ts.push(f32_t(
            &format!("model.layers.0.{n}.weight"),
            &[d as u64],
            &vec![1.0; d],
        ));
    }
    ts.push(f32_t("model.norm.weight", &[d as u64], &vec![1.0; d]));
    write_dir(
        &dir,
        json!({
            "model_type": "llama", "hidden_size": d, "num_hidden_layers": 1,
            "num_attention_heads": nh, "num_key_value_heads": nkv,
            "intermediate_size": ff, "vocab_size": vocab, "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0, "max_position_embeddings": 131072,
            "tie_word_embeddings": false,
            "rope_scaling": {"factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                "original_max_position_embeddings": 8192, "rope_type": "llama3"}
        }),
        &ts,
        vocab,
    );
    assert!(super::is_model_dir(&dir));
    assert!(!super::is_mlx_dir(&dir));
    let g = Gguf::open(&dir).unwrap();
    assert_eq!(g.architecture(), Some("llama"));
    let gq = decode(&g, "blk.0.attn_q.weight");
    let gk = decode(&g, "blk.0.attn_k.weight");
    for (src, got, heads) in [(&q, &gq, nh), (&k, &gk, nkv)] {
        for h in 0..heads {
            for i in 0..hd / 2 {
                for j in 0..2 {
                    let out_row = h * hd + 2 * i + j;
                    let in_row = h * hd + j * hd / 2 + i;
                    assert_eq!(
                        got[out_row * d..(out_row + 1) * d],
                        src[in_row * d..(in_row + 1) * d]
                    );
                }
            }
        }
    }
    // Untouched tensors are views of the file; the reordered ones are not.
    assert_eq!(g.tensor("blk.0.attn_v.weight").unwrap().shard, 0);
    assert_eq!(g.tensor("blk.0.attn_q.weight").unwrap().shard, 1);
    assert!(g.tensor("output.weight").is_some());
    // The llama3 smoothing as frequency divisors: 1 for the fast pairs, 32 for the slow.
    let f = decode(&g, "rope_freqs.weight");
    assert_eq!(f.len(), hd / 2);
    assert_eq!(f[0], 1.0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Gemma 3: `1 + w` norms (f32), the sandwich norm names, the sliding pattern; and HF's
/// per-expert matrices stacked / a fused gate-up split (Qwen-MoE / Phi-3 shapes).
#[test]
fn gemma_norms_and_sandwich_names() {
    let dir = fresh_dir("gemma3");
    let (d, hd, nh, ff, vocab) = (32usize, 16usize, 2usize, 64usize, 8usize);
    let z = |n: usize| vec![0.25f32; n];
    let mut ts = vec![
        bf16_t(
            "model.embed_tokens.weight",
            &[vocab as u64, d as u64],
            &z(vocab * d),
        ),
        bf16_t(
            "model.layers.0.self_attn.q_proj.weight",
            &[(nh * hd) as u64, d as u64],
            &z(nh * hd * d),
        ),
        bf16_t(
            "model.layers.0.self_attn.k_proj.weight",
            &[hd as u64, d as u64],
            &z(hd * d),
        ),
        bf16_t(
            "model.layers.0.self_attn.v_proj.weight",
            &[hd as u64, d as u64],
            &z(hd * d),
        ),
        bf16_t(
            "model.layers.0.self_attn.o_proj.weight",
            &[d as u64, (nh * hd) as u64],
            &z(d * nh * hd),
        ),
        bf16_t(
            "model.layers.0.mlp.gate_proj.weight",
            &[ff as u64, d as u64],
            &z(ff * d),
        ),
        bf16_t(
            "model.layers.0.mlp.up_proj.weight",
            &[ff as u64, d as u64],
            &z(ff * d),
        ),
        bf16_t(
            "model.layers.0.mlp.down_proj.weight",
            &[d as u64, ff as u64],
            &z(d * ff),
        ),
    ];
    for n in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ] {
        ts.push(bf16_t(
            &format!("model.layers.0.{n}.weight"),
            &[d as u64],
            &ramp(d, 0.01),
        ));
    }
    ts.push(bf16_t(
        "model.layers.0.self_attn.q_norm.weight",
        &[hd as u64],
        &ramp(hd, 0.01),
    ));
    ts.push(bf16_t(
        "model.layers.0.self_attn.k_norm.weight",
        &[hd as u64],
        &ramp(hd, 0.01),
    ));
    ts.push(bf16_t("model.norm.weight", &[d as u64], &ramp(d, 0.01)));
    write_dir(
        &dir,
        json!({
            "model_type": "gemma3_text", "hidden_size": d, "num_hidden_layers": 1,
            "num_attention_heads": nh, "num_key_value_heads": 1, "head_dim": hd,
            "intermediate_size": ff, "vocab_size": vocab, "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0, "rope_local_base_freq": 10000.0,
            "sliding_window": 512, "sliding_window_pattern": 6, "query_pre_attn_scalar": 256,
            "max_position_embeddings": 32768
        }),
        &ts,
        vocab,
    );
    let g = Gguf::open(&dir).unwrap();
    assert_eq!(g.architecture(), Some("gemma3"));
    for n in [
        "attn_norm",
        "post_attention_norm",
        "ffn_norm",
        "post_ffw_norm",
        "attn_q_norm",
    ] {
        let name = format!("blk.0.{n}.weight");
        assert_eq!(g.tensor(&name).unwrap().dtype, GgmlType::F32, "{name}");
        let got = decode(&g, &name);
        let len = got.len();
        let want: Vec<f32> = ramp(len, 0.01)
            .iter()
            .map(|&w| half::bf16::from_f32(w).to_f32() + 1.0)
            .collect();
        assert_eq!(got, want, "{name}");
    }
    assert_eq!(md_u32(&g, "gemma3.attention.sliding_window"), 512);
    assert_eq!(md_u32(&g, "gemma3.attention.sliding_window_pattern"), 6);
    assert!(g.tensor("output.weight").is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Qwen2-MoE with HF's per-expert matrices (stacked in expert order) and MLX's
/// `switch_mlp` stack (re-laid as one tensor); Phi-3's fused projections split by rows.
#[test]
fn experts_stack_and_fused_projections_split() {
    let dir = fresh_dir("moe");
    let (d, nh, hd, ff, ne, vocab) = (64usize, 2usize, 32usize, 64usize, 3usize, 8usize);
    let val = |n: usize, base: f32| -> Vec<f32> { (0..n).map(|i| base + i as f32).collect() };
    let mut ts = vec![
        f32_t(
            "model.embed_tokens.weight",
            &[vocab as u64, d as u64],
            &val(vocab * d, 0.0),
        ),
        f32_t("model.norm.weight", &[d as u64], &vec![1.0; d]),
        f32_t(
            "model.layers.0.input_layernorm.weight",
            &[d as u64],
            &vec![1.0; d],
        ),
        f32_t(
            "model.layers.0.post_attention_layernorm.weight",
            &[d as u64],
            &vec![1.0; d],
        ),
        f32_t(
            "model.layers.0.self_attn.q_proj.weight",
            &[(nh * hd) as u64, d as u64],
            &val(nh * hd * d, 0.0),
        ),
        f32_t(
            "model.layers.0.self_attn.k_proj.weight",
            &[(nh * hd) as u64, d as u64],
            &val(nh * hd * d, 0.0),
        ),
        f32_t(
            "model.layers.0.self_attn.v_proj.weight",
            &[(nh * hd) as u64, d as u64],
            &val(nh * hd * d, 0.0),
        ),
        f32_t(
            "model.layers.0.self_attn.o_proj.weight",
            &[d as u64, (nh * hd) as u64],
            &val(nh * hd * d, 0.0),
        ),
        f32_t(
            "model.layers.0.mlp.gate.weight",
            &[ne as u64, d as u64],
            &val(ne * d, 0.0),
        ),
    ];
    for e in 0..ne {
        for (m, rows, k) in [
            ("gate_proj", ff, d),
            ("up_proj", ff, d),
            ("down_proj", d, ff),
        ] {
            ts.push(f32_t(
                &format!("model.layers.0.mlp.experts.{e}.{m}.weight"),
                &[rows as u64, k as u64],
                &val(rows * k, 1000.0 * e as f32),
            ));
        }
    }
    // MLX's stacked form for layer 1 (4-bit).
    let mut want_stack = Vec::new();
    {
        let (t, v) = affine(
            "model.layers.1.mlp.switch_mlp.gate_proj",
            ne * ff,
            d,
            4,
            64,
            5,
        );
        // Re-shape the 2-D test matrix as the 3-D stack MLX writes.
        for mut x in t {
            let last = *x.shape.last().unwrap();
            x.shape = vec![ne as u64, ff as u64, last];
            ts.push(x);
        }
        want_stack.extend(v);
    }
    write_dir(
        &dir,
        json!({
            "model_type": "qwen2_moe", "hidden_size": d, "num_hidden_layers": 2,
            "num_attention_heads": nh, "num_key_value_heads": nh,
            "intermediate_size": 4 * ff, "moe_intermediate_size": ff, "num_experts": ne,
            "num_experts_per_tok": 2, "vocab_size": vocab, "tie_word_embeddings": true,
            "quantization": {"group_size": 64, "bits": 4}
        }),
        &ts,
        vocab,
    );
    let g = Gguf::open(&dir).unwrap();
    assert_eq!(g.architecture(), Some("qwen2moe"));
    assert_eq!(md_u32(&g, "qwen2moe.expert_count"), ne as u32);
    assert_eq!(md_u32(&g, "qwen2moe.expert_feed_forward_length"), ff as u32);
    let up = g.tensor("blk.0.ffn_up_exps.weight").unwrap();
    assert_eq!(up.dims, vec![d as u64, ff as u64, ne as u64]);
    let got = decode(&g, "blk.0.ffn_up_exps.weight");
    for e in 0..ne {
        assert_eq!(
            got[e * ff * d..(e + 1) * ff * d],
            val(ff * d, 1000.0 * e as f32)[..]
        );
    }
    assert!(g.tensor("blk.0.ffn_gate_inp.weight").is_some());
    let st = g.tensor("blk.1.ffn_gate_exps.weight").unwrap();
    assert_eq!(st.dims, vec![d as u64, ff as u64, ne as u64]);
    assert_eq!(decode(&g, "blk.1.ffn_gate_exps.weight"), want_stack);
    let _ = std::fs::remove_dir_all(&dir);

    // Phi-3: qkv_proj and gate_up_proj split by rows (each part a view of the file).
    let dir = fresh_dir("phi3");
    let (d, nh, hd, ff) = (32usize, 2usize, 16usize, 48usize);
    let ts = vec![
        f32_t(
            "model.embed_tokens.weight",
            &[vocab as u64, d as u64],
            &val(vocab * d, 0.0),
        ),
        f32_t("model.norm.weight", &[d as u64], &vec![1.0; d]),
        f32_t(
            "lm_head.weight",
            &[vocab as u64, d as u64],
            &val(vocab * d, 0.0),
        ),
        f32_t(
            "model.layers.0.input_layernorm.weight",
            &[d as u64],
            &vec![1.0; d],
        ),
        f32_t(
            "model.layers.0.post_attention_layernorm.weight",
            &[d as u64],
            &vec![1.0; d],
        ),
        f32_t(
            "model.layers.0.self_attn.qkv_proj.weight",
            &[(3 * nh * hd) as u64, d as u64],
            &val(3 * nh * hd * d, 0.0),
        ),
        f32_t(
            "model.layers.0.self_attn.o_proj.weight",
            &[d as u64, (nh * hd) as u64],
            &val(nh * hd * d, 0.0),
        ),
        f32_t(
            "model.layers.0.mlp.gate_up_proj.weight",
            &[(2 * ff) as u64, d as u64],
            &val(2 * ff * d, 0.0),
        ),
        f32_t(
            "model.layers.0.mlp.down_proj.weight",
            &[d as u64, ff as u64],
            &val(ff * d, 0.0),
        ),
    ];
    write_dir(
        &dir,
        json!({
            "model_type": "phi3", "hidden_size": d, "num_hidden_layers": 1,
            "num_attention_heads": nh, "num_key_value_heads": nh, "intermediate_size": ff,
            "vocab_size": vocab, "tie_word_embeddings": false
        }),
        &ts,
        vocab,
    );
    let g = Gguf::open(&dir).unwrap();
    let all = val(3 * nh * hd * d, 0.0);
    let n = nh * hd * d;
    assert_eq!(decode(&g, "blk.0.attn_q.weight"), all[..n]);
    assert_eq!(decode(&g, "blk.0.attn_k.weight"), all[n..2 * n]);
    assert_eq!(decode(&g, "blk.0.attn_v.weight"), all[2 * n..]);
    assert_eq!(g.tensor("blk.0.attn_v.weight").unwrap().shard, 0);
    let gu = val(2 * ff * d, 0.0);
    assert_eq!(decode(&g, "blk.0.ffn_gate.weight"), gu[..ff * d]);
    assert_eq!(decode(&g, "blk.0.ffn_up.weight"), gu[ff * d..]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Opens every model dir under `RUSTLLAMA_MLX_REAL` (a folder of downloaded MLX / HF
/// dirs) and prints what the import made of it; a no-op where the variable is unset.
/// A one-layer Qwen3.5 checkpoint with twice as many value heads as key heads: the
/// value-head tensors come out TILED (output head h = HF head (h % n_k) * 2 + h / n_k,
/// so heads [0, 2, 1, 3]), q / k rows stay, `A_log` becomes `-exp(A_log)`, the conv taps
/// [C, K] whichever way round the checkpoint holds them, and the norms gain `1 + w` only
/// in HF's layout (and never the DeltaNet output norm).
#[test]
fn qwen35_value_heads_tile() {
    let (d, n_k, n_v, dk, dv, ff, vocab) =
        (64usize, 2usize, 4usize, 16usize, 32usize, 64usize, 32usize);
    let qk = 2 * n_k * dk;
    let conv_dim = qk + n_v * dv;
    let order = [0usize, 2, 1, 3];
    for hf_layout in [false, true] {
        let l = "language_model.model.layers.0";
        let (out_t, out_v) = affine(&format!("{l}.linear_attn.out_proj"), d, n_v * dv, 4, 32, 7);
        let qkv = ramp(conv_dim * d, 0.01);
        let z = ramp(n_v * dv * d, 0.02);
        let conv = ramp(conv_dim * 4, 0.03);
        let a_log = [0.1f32, 0.2, 0.3, 0.4];
        let norm = ramp(d, 0.001);
        let mut ts = vec![
            f32_t(
                "language_model.model.embed_tokens.weight",
                &[vocab as u64, d as u64],
                &ramp(vocab * d, 0.01),
            ),
            f32_t("language_model.model.norm.weight", &[d as u64], &norm),
            f32_t(&format!("{l}.input_layernorm.weight"), &[d as u64], &norm),
            f32_t(
                &format!("{l}.post_attention_layernorm.weight"),
                &[d as u64],
                &norm,
            ),
            f32_t(
                &format!("{l}.linear_attn.in_proj_qkv.weight"),
                &[conv_dim as u64, d as u64],
                &qkv,
            ),
            f32_t(
                &format!("{l}.linear_attn.in_proj_z.weight"),
                &[(n_v * dv) as u64, d as u64],
                &z,
            ),
            f32_t(
                &format!("{l}.linear_attn.in_proj_a.weight"),
                &[n_v as u64, d as u64],
                &ramp(n_v * d, 0.04),
            ),
            f32_t(
                &format!("{l}.linear_attn.in_proj_b.weight"),
                &[n_v as u64, d as u64],
                &ramp(n_v * d, 0.05),
            ),
            f32_t(
                &format!("{l}.linear_attn.conv1d.weight"),
                &if hf_layout {
                    [conv_dim as u64, 1, 4]
                } else {
                    [conv_dim as u64, 4, 1]
                },
                &conv,
            ),
            f32_t(&format!("{l}.linear_attn.A_log"), &[n_v as u64], &a_log),
            f32_t(
                &format!("{l}.linear_attn.dt_bias"),
                &[n_v as u64],
                &[1.0, 2.0, 3.0, 4.0],
            ),
            f32_t(
                &format!("{l}.linear_attn.norm.weight"),
                &[dv as u64],
                &ramp(dv, 0.001),
            ),
            f32_t(
                &format!("{l}.mlp.gate_proj.weight"),
                &[ff as u64, d as u64],
                &ramp(ff * d, 0.01),
            ),
            f32_t(
                &format!("{l}.mlp.up_proj.weight"),
                &[ff as u64, d as u64],
                &ramp(ff * d, 0.01),
            ),
            f32_t(
                &format!("{l}.mlp.down_proj.weight"),
                &[d as u64, ff as u64],
                &ramp(ff * d, 0.01),
            ),
        ];
        ts.extend(out_t);
        let dir = fresh_dir(&format!("qwen35-{hf_layout}"));
        write_dir(
            &dir,
            json!({"model_type": "qwen3_5", "tie_word_embeddings": true,
                "quantization": {"group_size": 32, "bits": 4},
                "text_config": {"model_type": "qwen3_5_text", "hidden_size": d,
                "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
                "head_dim": 32, "intermediate_size": ff, "vocab_size": vocab,
                "full_attention_interval": 4, "layer_types": ["linear_attention"],
                "linear_num_key_heads": n_k, "linear_num_value_heads": n_v,
                "linear_key_head_dim": dk, "linear_value_head_dim": dv,
                "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6,
                "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25,
                    "mrope_section": [3, 3, 2], "rope_type": "default"}}}),
            &ts,
            vocab,
        );
        let g = Gguf::open(&dir).unwrap();
        assert_eq!(g.architecture(), Some("qwen35"));
        assert_eq!(md_u32(&g, "qwen35.ssm.group_count"), n_k as u32);
        assert_eq!(md_u32(&g, "qwen35.ssm.time_step_rank"), n_v as u32);
        assert_eq!(md_u32(&g, "qwen35.ssm.inner_size"), (n_v * dv) as u32);
        assert_eq!(md_u32(&g, "qwen35.ssm.state_size"), dk as u32);
        assert_eq!(md_u32(&g, "qwen35.rope.dimension_count"), 8);
        // Rows: q / k stay, then value heads of `dv` rows in tiled order.
        let qkv_g = decode(&g, "blk.0.attn_qkv.weight");
        assert_eq!(&qkv_g[..qk * d], &qkv[..qk * d]);
        for (h, &src) in order.iter().enumerate() {
            let at = |head: usize| (qk + head * dv) * d;
            assert_eq!(
                &qkv_g[at(h)..at(h) + dv * d],
                &qkv[at(src)..at(src) + dv * d],
                "qkv head {h}"
            );
            let zg = decode(&g, "blk.0.attn_gate.weight");
            assert_eq!(
                &zg[h * dv * d..(h + 1) * dv * d],
                &z[src * dv * d..(src + 1) * dv * d]
            );
            assert_eq!(decode(&g, "blk.0.ssm_a")[h], -a_log[src].exp());
            assert_eq!(decode(&g, "blk.0.ssm_dt.bias")[h], (src + 1) as f32);
        }
        // Conv taps: [C][K], channels past q / k in tiled head order.
        let c = g.tensor("blk.0.ssm_conv1d.weight").unwrap();
        assert_eq!(c.dims, vec![4, conv_dim as u64]);
        assert_eq!(c.dtype, GgmlType::F32);
        let cg = decode(&g, "blk.0.ssm_conv1d.weight");
        assert_eq!(&cg[..qk * 4], &conv[..qk * 4]);
        let ch = |head: usize| (qk + head * dv) * 4;
        assert_eq!(&cg[ch(1)..ch(1) + dv * 4], &conv[ch(2)..ch(2) + dv * 4]);
        // ssm_out's columns move a head (one group of 32) at a time; the codes, scales and
        // biases with them.
        let og = decode(&g, "blk.0.ssm_out.weight");
        assert_eq!(
            g.tensor("blk.0.ssm_out.weight").unwrap().dtype,
            GgmlType::Q4_1
        );
        for row in 0..d {
            for (h, &src) in order.iter().enumerate() {
                let o = row * n_v * dv;
                assert_eq!(
                    &og[o + h * dv..o + (h + 1) * dv],
                    &out_v[o + src * dv..o + (src + 1) * dv]
                );
            }
        }
        // Norms: `1 + w` in HF's layout only, the DeltaNet output norm as stored.
        let plus = if hf_layout { 1.0 } else { 0.0 };
        assert_eq!(decode(&g, "blk.0.attn_norm.weight")[3], norm[3] + plus);
        assert_eq!(decode(&g, "output_norm.weight")[5], norm[5] + plus);
        assert_eq!(
            decode(&g, "blk.0.post_attention_norm.weight")[0],
            norm[0] + plus
        );
        assert_eq!(decode(&g, "blk.0.ssm_norm.weight")[2], ramp(dv, 0.001)[2]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// BOS: `add_bos_token` where tokenizer_config.json has it, else whether the
/// tokenizer's post-processor starts a sequence with the BOS token — at the top level
/// or, as Llama 3's tokenizer.json has it, inside a `Sequence` after a ByteLevel step.
#[test]
fn bos_from_config_or_post_processor() {
    let bos_of = |name: &str, pp: serde_json::Value, flag: Option<bool>| -> bool {
        let dir = fresh_dir(name);
        let mut tj = tokenizer_json(8);
        tj["added_tokens"].as_array_mut().unwrap().push(
            json!({"id": 8, "content": "<|bos|>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true}),
        );
        tj["post_processor"] = pp;
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tj).unwrap()).unwrap();
        let mut tc = json!({"bos_token": "<|bos|>", "eos_token": "<|end|>"});
        if let Some(f) = flag {
            tc["add_bos_token"] = json!(f);
        }
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_vec(&tc).unwrap(),
        )
        .unwrap();
        let md = super::tok::metadata(&dir, &json!({}), 9).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        match md.iter().find(|(k, _)| k == "tokenizer.ggml.add_bos_token") {
            Some((_, MetadataValue::Bool(b))) => *b,
            v => panic!("add_bos_token {v:?}"),
        }
    };
    let template = |first: &str| {
        json!({"type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": first, "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [], "special_tokens": {}})
    };
    let byte_level = json!({"type": "ByteLevel", "add_prefix_space": true,
        "trim_offsets": false, "use_regex": true});
    assert!(bos_of("pp-top", template("<|bos|>"), None));
    assert!(bos_of(
        "pp-seq",
        json!({"type": "Sequence", "processors": [byte_level.clone(), template("<|bos|>")]}),
        None
    ));
    assert!(!bos_of(
        "pp-seq-other",
        json!({"type": "Sequence", "processors": [byte_level.clone(), template("<|end|>")]}),
        None
    ));
    assert!(!bos_of("pp-bytelevel", byte_level, None));
    assert!(!bos_of("pp-none", serde_json::Value::Null, None));
    // The config's flag wins either way.
    assert!(!bos_of("pp-flag-off", template("<|bos|>"), Some(false)));
    assert!(bos_of("pp-flag-on", serde_json::Value::Null, Some(true)));
}

/// A one-layer Qwen3 MLX checkpoint whose untied bf16 head lies at an odd offset (a
/// one-byte tensor before it): every kind of re-laid tensor — affine weights, widened
/// norms, a copied float matrix.
fn relay_cache_dir(dir: &Path) {
    let (d, hd, ff, vocab) = (128usize, 64usize, 192usize, 16usize);
    let mut ts = vec![T {
        name: "model.layers.0.self_attn.rotary_emb.inv_freq".into(),
        dtype: "U8",
        shape: vec![1],
        data: vec![7],
    }];
    ts.push(bf16_t(
        "lm_head.weight",
        &[vocab as u64, d as u64],
        &ramp(vocab * d, 0.001),
    ));
    for (i, (module, rows, k)) in [
        ("model.embed_tokens", vocab, d),
        ("model.layers.0.self_attn.q_proj", 2 * hd, d),
        ("model.layers.0.self_attn.k_proj", hd, d),
        ("model.layers.0.self_attn.v_proj", hd, d),
        ("model.layers.0.self_attn.o_proj", d, 2 * hd),
        ("model.layers.0.mlp.gate_proj", ff, d),
        ("model.layers.0.mlp.up_proj", ff, d),
        ("model.layers.0.mlp.down_proj", d, ff),
    ]
    .into_iter()
    .enumerate()
    {
        ts.extend(affine(module, rows, k, 4, 64, 300 + i as u64).0);
    }
    for n in ["input_layernorm", "post_attention_layernorm"] {
        ts.push(bf16_t(
            &format!("model.layers.0.{n}.weight"),
            &[d as u64],
            &ramp(d, 0.01),
        ));
    }
    ts.push(bf16_t("model.norm.weight", &[d as u64], &ramp(d, 0.03)));
    write_dir(
        dir,
        json!({
            "model_type": "qwen3", "hidden_size": d, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": hd,
            "intermediate_size": ff, "vocab_size": vocab, "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0, "max_position_embeddings": 4096,
            "tie_word_embeddings": false,
            "quantization": {"group_size": 64, "bits": 4}
        }),
        &ts,
        vocab,
    );
}

fn all_bytes(g: &Gguf) -> Vec<(String, Vec<u8>)> {
    g.tensors()
        .iter()
        .map(|t| (t.name.clone(), g.tensor_bytes(&t.name).unwrap().to_vec()))
        .collect()
}

fn files_in(dir: &Path, ext: &str) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.to_string_lossy().ends_with(ext))
        .collect()
}

/// The re-lay cache: written on the first data access, the bytes of an in-memory
/// re-lay; a later open maps it and re-lays nothing; a changed config, a broken header
/// or a short file is rewritten; two cold openers at once end with one file; an
/// unwritable cache area falls back to memory; deleting the model deletes the file.
#[test]
fn relay_cache_round_trip() {
    let dir = fresh_dir("relay-cache");
    let root = fresh_dir("relay-cache-root");
    relay_cache_dir(&dir);
    let want = all_bytes(&super::open_dir_in(&dir, None).unwrap());
    let file = super::cache::file_for(&root, &dir);

    // A peek writes nothing; the first data access writes the file.
    let g = super::open_dir_in(&dir, Some(root.clone())).unwrap();
    assert!(g.built.is_some());
    assert!(!file.exists(), "a peek wrote the cache");
    assert_eq!(all_bytes(&g), want);
    assert!(file.exists());
    // The unaligned head was copied, not viewed.
    assert_eq!(g.tensor("output.weight").unwrap().shard, g.mmaps.len());
    drop(g);

    // Warm: the cache file is mapped as a shard, nothing is built.
    let g = super::open_dir_in(&dir, Some(root.clone())).unwrap();
    assert!(g.built.is_none(), "a valid cache was not used");
    assert_eq!(g.tensor("output.weight").unwrap().shard, g.mmaps.len() - 1);
    assert_eq!(all_bytes(&g), want);
    drop(g);

    // A changed config.json is a new key: rewritten.
    let cfg = dir.join("config.json");
    let mut c: serde_json::Value = serde_json::from_slice(&std::fs::read(&cfg).unwrap()).unwrap();
    c["_comment"] = json!("changed");
    std::fs::write(&cfg, serde_json::to_vec_pretty(&c).unwrap()).unwrap();
    let g = super::open_dir_in(&dir, Some(root.clone())).unwrap();
    assert!(g.built.is_some(), "a stale cache was used");
    assert_eq!(all_bytes(&g), want);
    drop(g);
    assert!(super::open_dir_in(&dir, Some(root.clone()))
        .unwrap()
        .built
        .is_none());

    // A broken header, then a short file: rewritten.
    let mut bytes = std::fs::read(&file).unwrap();
    bytes[20] ^= 0xff;
    std::fs::write(&file, &bytes).unwrap();
    let g = super::open_dir_in(&dir, Some(root.clone())).unwrap();
    assert!(g.built.is_some());
    assert_eq!(all_bytes(&g), want);
    drop(g);
    let len = std::fs::metadata(&file).unwrap().len();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&file)
        .unwrap()
        .set_len(len - 64)
        .unwrap();
    let g = super::open_dir_in(&dir, Some(root.clone())).unwrap();
    assert!(g.built.is_some());
    assert_eq!(all_bytes(&g), want);
    drop(g);

    // Two cold openers at once.
    std::fs::remove_file(&file).unwrap();
    let a = super::open_dir_in(&dir, Some(root.clone())).unwrap();
    let b = super::open_dir_in(&dir, Some(root.clone())).unwrap();
    let (ba, bb) = std::thread::scope(|s| {
        let ha = s.spawn(|| all_bytes(&a));
        let hb = s.spawn(|| all_bytes(&b));
        (ha.join().unwrap(), hb.join().unwrap())
    });
    assert_eq!(ba, want);
    assert_eq!(bb, want);
    drop((a, b));
    assert_eq!(files_in(&root, ".rlc"), vec![file.clone()]);
    assert!(
        files_in(&root, ".tmp").is_empty(),
        "a temporary file was left"
    );

    // A cache area that cannot be created (a file in its way): re-laid into memory.
    let blocked = root.join("blocked");
    std::fs::write(&blocked, b"not a directory").unwrap();
    let g = super::open_dir_in(&dir, Some(blocked.join("sub"))).unwrap();
    assert_eq!(all_bytes(&g), want);
    drop(g);

    // Deleting the model deletes its cache file.
    assert_eq!(
        super::cache::remove_relay_cache_in(&root, &dir),
        Some(file.clone())
    );
    assert!(!file.exists());
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn real_dirs_open() {
    let Some(root) = std::env::var_os("RUSTLLAMA_MLX_REAL") else {
        return;
    };
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| super::is_model_dir(p))
        .collect();
    dirs.sort();
    for d in dirs {
        let name = d.file_name().unwrap().to_string_lossy().to_string();
        let t = std::time::Instant::now();
        match Gguf::open(&d) {
            Ok(g) => {
                let mut types = std::collections::BTreeMap::<String, usize>::new();
                for t in g.tensors() {
                    *types.entry(format!("{:?}", t.dtype)).or_default() += 1;
                }
                let arch = match g.metadata_get("general.architecture") {
                    Some(MetadataValue::String(s)) => s.clone(),
                    _ => "?".into(),
                };
                let views = g
                    .tensors()
                    .iter()
                    .filter(|t| t.shard < g.mmaps.len())
                    .count();
                let opened = t.elapsed().as_secs_f64() * 1e3;
                if let Some(b) = g.tensors().iter().find(|t| t.shard == g.mmaps.len()) {
                    let _ = g.tensor_bytes(&b.name.clone());
                }
                println!(
                    "{name}: {arch}, {} tensors ({views} views) {types:?}, open {opened:.0} ms, written {:.0} ms",
                    g.tensors().len(),
                    t.elapsed().as_secs_f64() * 1e3
                );
            }
            Err(e) => println!("{name}: ERROR {e}"),
        }
    }
}

/// `RUSTLLAMA_MLX_VS_GGUF="<dir>=<gguf>;..."`: each imported directory against a GGUF
/// converted from the same checkpoint. Prints the reference's metadata keys we lack or
/// hold differently, the tensors either side lacks, and for every shared tensor whether
/// it is the same bytes or, dequantized, how far apart sampled rows are (relative L2).
/// A transform that is wrong (a row order, a norm offset, a sign) shows as a relative
/// error near 1.4 (unrelated rows), two 4-bit quantizations of the same weights ~0.1.
#[test]
fn real_dir_vs_gguf() {
    let Ok(pairs) = std::env::var("RUSTLLAMA_MLX_VS_GGUF") else {
        return;
    };
    let rows_of = |g: &Gguf, t: &crate::TensorInfo, rows: &[usize]| -> Vec<Vec<f32>> {
        let ne0 = t.dims[0] as usize;
        let n_rows: usize = t.dims[1..].iter().product::<u64>().max(1) as usize;
        let rb = t.byte_size as usize / n_rows;
        let bytes = g.tensor_bytes(&t.name).unwrap();
        rows.iter()
            .map(|&r| {
                let mut out = vec![0f32; ne0];
                crate::quantize::dequant_tensor_to_f32(
                    t.dtype,
                    &bytes[r * rb..(r + 1) * rb],
                    &mut out,
                );
                out
            })
            .collect()
    };
    for pair in pairs.split(';').filter(|p| !p.is_empty()) {
        let (dir, gguf) = pair.split_once('=').expect("<dir>=<gguf>");
        let ours = Gguf::open(Path::new(dir)).unwrap();
        let refg = Gguf::open(Path::new(gguf)).unwrap();
        println!("== {dir}\n   vs {gguf}");
        let short = |v: &MetadataValue| {
            let s = format!("{v:?}");
            if s.len() > 120 {
                format!("{}...", &s[..120])
            } else {
                s
            }
        };
        for (k, v) in refg.metadata() {
            if k.starts_with("tokenizer.")
                || k.starts_with("general.")
                || k.starts_with("quantize.")
            {
                continue;
            }
            match ours.metadata_get(k) {
                None => println!("  meta MISSING {k} = {}", short(v)),
                Some(o) if format!("{o:?}") != format!("{v:?}") => {
                    println!("  meta DIFF {k}: ours {} ref {}", short(o), short(v))
                }
                _ => {}
            }
        }
        for (k, v) in ours.metadata() {
            if !k.starts_with("tokenizer.")
                && !k.starts_with("general.")
                && refg.metadata_get(k).is_none()
            {
                println!("  meta EXTRA {k} = {}", short(v));
            }
        }
        let (mut same, mut close, mut far) = (0, 0, 0);
        for t in refg.tensors() {
            let Some(o) = ours.tensors().iter().find(|o| o.name == t.name) else {
                println!("  tensor MISSING {} {:?} {:?}", t.name, t.dims, t.dtype);
                continue;
            };
            if o.dims != t.dims {
                println!(
                    "  tensor SHAPE {}: ours {:?} ref {:?}",
                    t.name, o.dims, t.dims
                );
                far += 1;
                continue;
            }
            if o.dtype == t.dtype
                && ours.tensor_bytes(&o.name).unwrap() == refg.tensor_bytes(&t.name).unwrap()
            {
                same += 1;
                continue;
            }
            let n_rows: usize = t.dims[1..].iter().product::<u64>().max(1) as usize;
            let mut rows: Vec<usize> = (0..16).map(|i| i * n_rows / 16).collect();
            rows.push(n_rows - 1);
            rows.dedup();
            let (a, b) = (rows_of(&ours, o, &rows), rows_of(&refg, t, &rows));
            let (mut num, mut den, mut max) = (0f64, 0f64, 0f32);
            for (x, y) in a.iter().zip(&b) {
                for (p, q) in x.iter().zip(y) {
                    num += ((p - q) as f64).powi(2);
                    den += (*q as f64).powi(2);
                    max = max.max((p - q).abs());
                }
            }
            let rel = (num / den.max(1e-30)).sqrt();
            if rel < 0.5 {
                close += 1;
            } else {
                far += 1;
            }
            println!(
                "  tensor {} {:?}: ours {:?} ref {:?}, rel {rel:.2e}, max {max:.3e}",
                if rel < 0.5 { "close" } else { "FAR" },
                t.name,
                o.dtype,
                t.dtype
            );
        }
        for o in ours.tensors() {
            if refg.tensors().iter().all(|t| t.name != o.name) {
                println!("  tensor EXTRA {} {:?} {:?}", o.name, o.dims, o.dtype);
            }
        }
        println!("  {same} byte-identical, {close} close, {far} far");
    }
}
