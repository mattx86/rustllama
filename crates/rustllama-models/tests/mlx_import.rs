//! Hugging Face / MLX safetensors directories opened as GGUFs (`rustllama_gguf::mlx`)
//! and run through the forward pass.
//!
//! - The q / k reorder the importer applies to the interleaved-RoPE families is the
//!   rotation HF's half-split weights stand for: one set of weights read as `llama`
//!   (rows reordered, rotated interleaved) and as `qwen2` (rows as stored, rotated
//!   half-split) gives the same logits.
//! - A directory reads as the GGUF file holding the same bytes: the virtual GGUF's
//!   tensors and metadata, written to a file and loaded from it, give bit-identical
//!   logits — MLX affine weights (re-laid to MA2..MA8, or at a group of 32 to Q4_1 /
//!   F16) and float weights alike.
//! - MA weights run as the values they stand for (`scale * q + bias`).

use std::path::{Path, PathBuf};

use rustllama_gguf::write::GgufWriter;
use rustllama_gguf::Gguf;
use rustllama_models::llama_arch::{KvCache, LlamaModel};
use serde_json::json;

const VOCAB: usize = 96;
const D: usize = 64;
const FF: usize = 128;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HD: usize = 16;
const LAYERS: usize = 2;

struct T {
    name: String,
    dtype: &'static str,
    shape: Vec<u64>,
    data: Vec<u8>,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    /// Uniform in [-a, a].
    fn sym(&mut self, a: f32) -> f32 {
        (self.next() as f32 / u32::MAX as f32 * 2.0 - 1.0) * a
    }
}

fn f32_t(name: &str, shape: &[u64], v: &[f32]) -> T {
    T {
        name: name.into(),
        dtype: "F32",
        shape: shape.to_vec(),
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

/// MLX's affine quantization of `w` (groups of `group` along each row): per group
/// `scale = (max - min) / (2^bits - 1)`, `bias = min` (both f16), and the codes.
fn affine_codes(w: &[f32], bits: u32, group: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let levels = ((1u32 << bits) - 1) as f32;
    let mut codes = Vec::with_capacity(w.len());
    let (mut sc, mut bi) = (Vec::new(), Vec::new());
    for g in w.chunks_exact(group) {
        let lo = g.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = g.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let s = half::f16::from_f32(((hi - lo) / levels).max(1e-6)).to_f32();
        let b = half::f16::from_f32(lo).to_f32();
        sc.push(s);
        bi.push(b);
        for &x in g {
            codes.push(((x - b) / s).round().clamp(0.0, levels) as u32);
        }
    }
    (codes, sc, bi)
}

/// The values MLX's affine weights stand for: `scale * q + bias`.
fn affine_values(w: &[f32], bits: u32, group: usize) -> Vec<f32> {
    let (codes, sc, bi) = affine_codes(w, bits, group);
    codes
        .iter()
        .enumerate()
        .map(|(i, &q)| sc[i / group] * q as f32 + bi[i / group])
        .collect()
}

/// MLX's affine quantization of `w` (`[rows, k]`): the codes packed LSB-first into u32
/// words, scales / biases f16.
fn mlx_affine(module: &str, w: &[f32], rows: usize, k: usize, bits: u32, group: usize) -> Vec<T> {
    let (codes, sc, bi) = affine_codes(w, bits, group);
    let mut words = vec![0u32; (codes.len() * bits as usize).div_ceil(32)];
    for (i, &c) in codes.iter().enumerate() {
        let bit = i * bits as usize;
        let (wi, sh) = (bit / 32, bit % 32);
        words[wi] |= c << sh;
        if sh + bits as usize > 32 {
            words[wi + 1] |= c >> (32 - sh);
        }
    }
    let f16s = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
            .collect()
    };
    let gs = [rows as u64, (k / group) as u64];
    vec![
        T {
            name: format!("{module}.weight"),
            dtype: "U32",
            shape: vec![rows as u64, k as u64 * bits as u64 / 32],
            data: words.iter().flat_map(|x| x.to_le_bytes()).collect(),
        },
        T {
            name: format!("{module}.scales"),
            dtype: "F16",
            shape: gs.to_vec(),
            data: f16s(&sc),
        },
        T {
            name: format!("{module}.biases"),
            dtype: "F16",
            shape: gs.to_vec(),
            data: f16s(&bi),
        },
    ]
}

/// How a checkpoint stores its linear layers.
#[derive(Clone, Copy, PartialEq)]
enum W {
    F32,
    /// MLX affine, `(bits, group)`.
    Mlx(u32, usize),
    /// f32 holding exactly the values `Mlx(bits, group)` stands for.
    Values(u32, usize),
}

impl W {
    fn quant(self) -> Option<(u32, usize)> {
        match self {
            W::Mlx(b, g) => Some((b, g)),
            _ => None,
        }
    }
}

/// A dense llama-shaped checkpoint (HF names, HF layouts); the linear layers as `w`.
fn checkpoint(w: W, seed: u64) -> Vec<T> {
    let mut r = Rng(seed);
    let mut out = Vec::new();
    let mut mat = |out: &mut Vec<T>, r: &mut Rng, name: &str, rows: usize, k: usize, a: f32| {
        let v: Vec<f32> = (0..rows * k).map(|_| r.sym(a)).collect();
        let dense = |v: &[f32]| f32_t(&format!("{name}.weight"), &[rows as u64, k as u64], v);
        // As mlx-lm's quantizer: a layer whose input width is not a multiple of the group
        // stays unquantized.
        match w {
            W::Mlx(b, g) if k.is_multiple_of(g) => out.extend(mlx_affine(name, &v, rows, k, b, g)),
            W::Values(b, g) if k.is_multiple_of(g) => out.push(dense(&affine_values(&v, b, g))),
            _ => out.push(dense(&v)),
        }
    };
    let norm = |r: &mut Rng| -> Vec<f32> { (0..D).map(|_| 1.0 + r.sym(0.1)).collect() };
    let emb: Vec<f32> = (0..VOCAB * D).map(|_| r.sym(0.5)).collect();
    out.push(f32_t(
        "model.embed_tokens.weight",
        &[VOCAB as u64, D as u64],
        &emb,
    ));
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        let n1 = norm(&mut r);
        out.push(f32_t(
            &format!("{p}.input_layernorm.weight"),
            &[D as u64],
            &n1,
        ));
        let n2 = norm(&mut r);
        out.push(f32_t(
            &format!("{p}.post_attention_layernorm.weight"),
            &[D as u64],
            &n2,
        ));
        mat(
            &mut out,
            &mut r,
            &format!("{p}.self_attn.q_proj"),
            HEADS * HD,
            D,
            0.25,
        );
        mat(
            &mut out,
            &mut r,
            &format!("{p}.self_attn.k_proj"),
            KV_HEADS * HD,
            D,
            0.25,
        );
        mat(
            &mut out,
            &mut r,
            &format!("{p}.self_attn.v_proj"),
            KV_HEADS * HD,
            D,
            0.25,
        );
        mat(
            &mut out,
            &mut r,
            &format!("{p}.self_attn.o_proj"),
            D,
            HEADS * HD,
            0.25,
        );
        mat(&mut out, &mut r, &format!("{p}.mlp.gate_proj"), FF, D, 0.25);
        mat(&mut out, &mut r, &format!("{p}.mlp.up_proj"), FF, D, 0.25);
        mat(&mut out, &mut r, &format!("{p}.mlp.down_proj"), D, FF, 0.2);
    }
    let nf = norm(&mut r);
    out.push(f32_t("model.norm.weight", &[D as u64], &nf));
    mat(&mut out, &mut r, "lm_head", VOCAB, D, 0.25);
    out
}

fn write_safetensors(path: &Path, tensors: &[T]) {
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
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&h);
    for t in tensors {
        bytes.extend_from_slice(&t.data);
    }
    std::fs::write(path, bytes).unwrap();
}

/// A byte-level BPE tokenizer.json over `VOCAB` single-piece tokens.
fn tokenizer_json() -> serde_json::Value {
    let mut vocab = serde_json::Map::new();
    for i in 0..VOCAB - 1 {
        vocab.insert(format!("t{i}"), json!(i));
    }
    json!({
        "version": "1.0",
        "added_tokens": [{"id": VOCAB - 1, "content": "<|end|>", "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true,
            "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true,
            "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false,
            "byte_fallback": false, "vocab": vocab, "merges": []}
    })
}

fn write_dir(name: &str, model_type: &str, q: Option<(u32, usize)>, tensors: &[T]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rustllama-mlx-import-{}-{name}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut cfg = json!({
        "model_type": model_type,
        "hidden_size": D,
        "intermediate_size": FF,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HD,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 256,
        "tie_word_embeddings": false,
    });
    if let Some((b, g)) = q {
        cfg["quantization"] = json!({"group_size": g, "bits": b});
    }
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tokenizer_json()).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&json!({"eos_token": "<|end|>", "add_bos_token": false})).unwrap(),
    )
    .unwrap();
    write_safetensors(&dir.join("model.safetensors"), tensors);
    dir
}

/// Prefill logits, then two decode steps' logits.
fn run(g: &Gguf) -> Vec<Vec<f32>> {
    let model = LlamaModel::load(g).expect("load");
    let mut kv = KvCache::new(&model.cfg, 32);
    let prompt = [3i32, 17, 42, 8, 61, 5, 90];
    let mut out = vec![model.forward_prefill(&prompt, 0, &mut kv)];
    let mut logits = vec![0f32; model.cfg.vocab_size];
    for (i, t) in [11i32, 77].into_iter().enumerate() {
        model.forward_one(t, (prompt.len() + i) as u32, &mut kv, &mut logits);
        out.push(logits.clone());
    }
    out
}

fn max_rel_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    let mut worst = 0f32;
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.len(), y.len());
        let scale = x.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let d = x.iter().zip(y).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
        worst = worst.max(d / scale);
    }
    worst
}

#[test]
fn interleaved_reorder_matches_half_split_rotation() {
    for (w, tag) in [
        (W::F32, "f32"),
        (W::Mlx(4, 32), "q4"),
        (W::Mlx(4, 64), "ma4"),
    ] {
        let ts = checkpoint(w, 7);
        let as_llama = write_dir(&format!("llama-{tag}"), "llama", w.quant(), &ts);
        let as_qwen2 = write_dir(&format!("qwen2-{tag}"), "qwen2", w.quant(), &ts);
        let gl = Gguf::open(&as_llama).unwrap();
        let gq = Gguf::open(&as_qwen2).unwrap();
        assert_eq!(gl.architecture(), Some("llama"));
        assert_eq!(gq.architecture(), Some("qwen2"));
        // The reorder happened: llama's attn_q rows differ from qwen2's (as stored).
        assert_ne!(
            gl.tensor_bytes("blk.0.attn_q.weight").unwrap(),
            gq.tensor_bytes("blk.0.attn_q.weight").unwrap()
        );
        let (l, q) = (run(&gl), run(&gq));
        let d = max_rel_diff(&l, &q);
        assert!(
            d < 2e-4,
            "{tag}: llama vs qwen2 logits differ by {d} of their scale"
        );
        let _ = std::fs::remove_dir_all(&as_llama);
        let _ = std::fs::remove_dir_all(&as_qwen2);
    }
}

/// Every tensor and metadata key of `g`, written as a GGUF file.
fn write_gguf(g: &Gguf, path: &Path) {
    let mut w = GgufWriter::create(path).unwrap();
    for (k, v) in g.metadata() {
        if k != "general.alignment" {
            w.add_metadata(k.clone(), v.clone()).unwrap();
        }
    }
    for t in g.tensors() {
        w.declare_tensor(t.name.clone(), t.dims.clone(), t.dtype)
            .unwrap();
    }
    w.finish_header().unwrap();
    for t in g.tensors() {
        w.write_tensor_data(&t.name, g.tensor_bytes(&t.name).unwrap())
            .unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn directory_reads_as_the_gguf_file_of_its_bytes() {
    use rustllama_gguf::GgmlType;
    for (w, tag, ty) in [
        (W::F32, "f32", GgmlType::F32),
        (W::Mlx(4, 32), "q4", GgmlType::Q4_1),
        (W::Mlx(3, 32), "q3", GgmlType::F16),
        (W::Mlx(4, 64), "ma4", GgmlType::Ma4),
        (W::Mlx(3, 64), "ma3", GgmlType::Ma3),
    ] {
        let ts = checkpoint(w, 11);
        let dir = write_dir(&format!("file-{tag}"), "llama", w.quant(), &ts);
        let gv = Gguf::open(&dir).unwrap();
        assert_eq!(gv.tensor("blk.0.ffn_up.weight").unwrap().dtype, ty, "{tag}");
        let file = dir.join("exported.gguf");
        write_gguf(&gv, &file);
        let gf = Gguf::open(&file).unwrap();
        let (v, f) = (run(&gv), run(&gf));
        assert_eq!(v, f, "{tag}: the directory and its GGUF file disagree");
        drop(gv);
        drop(gf);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// MLX affine weights re-laid as the MA block formats run as the values they stand for:
/// the forward over a directory of MLX codes equals the forward over f32 weights holding
/// `scale * q + bias` exactly, to float summation order — every code width, a group of
/// 64 and of 128 (two blocks under one header).
#[test]
fn ma_weights_run_as_their_values() {
    use rustllama_gguf::GgmlType;
    for (bits, group, ty) in [
        (2, 64, GgmlType::Ma2),
        (3, 64, GgmlType::Ma3),
        (4, 64, GgmlType::Ma4),
        (5, 64, GgmlType::Ma5),
        (6, 64, GgmlType::Ma6),
        (8, 64, GgmlType::Ma8),
        (4, 128, GgmlType::Ma4),
    ] {
        let tag = format!("ma{bits}g{group}");
        let quant = write_dir(
            &format!("q-{tag}"),
            "qwen2",
            Some((bits, group)),
            &checkpoint(W::Mlx(bits, group), 13),
        );
        let dense = write_dir(
            &format!("v-{tag}"),
            "qwen2",
            None,
            &checkpoint(W::Values(bits, group), 13),
        );
        let (gq, gd) = (Gguf::open(&quant).unwrap(), Gguf::open(&dense).unwrap());
        assert_eq!(gq.tensor("blk.1.ffn_down.weight").unwrap().dtype, ty);
        let d = max_rel_diff(&run(&gq), &run(&gd));
        assert!(
            d < 1e-4,
            "{tag}: MA vs its values differ by {d} of their scale"
        );
        drop(gq);
        drop(gd);
        let _ = std::fs::remove_dir_all(&quant);
        let _ = std::fs::remove_dir_all(&dense);
    }
}
