//! DeepSeek V4 (`deepseek4`; DeepSeek-V4-Flash / -Pro): a MoE with a FOUR-stream mHC
//! residual and one shared K = V head per layer, attended over a sliding window plus
//! COMPRESSED entries.
//!
//! The residual is the same mHC as GLM-5.3-Flash's ([`crate::glm5next_arch`]: `hc_pre`
//! / `hc_post`, Sinkhorn-normalized `comb`); the head reads the streams through its own
//! connection (`output_hc_{fn,base,scale}`: `pre = sigmoid(fn · (H / rms(H)) * scale +
//! base) + eps`, `x = sum_s pre[s] H[s]`), then `output_norm` and `output`.
//!
//! Attention (per layer, head width `hd` = 512, the last `rd` = 64 dims rotary, pairs
//! INTERLEAVED (2i, 2i + 1) as DeepSeek's `view_as_complex` reads them):
//!
//! ```text
//! qr   = RMSNorm_w(q_a · x)                     shared with the indexer
//! q_h  = RoPE(RMSNorm(q_b · qr)_h)              unweighted RMSNorm per head
//! kv   = RoPE(RMSNorm_w(kv · x))                ONE vector a position: key AND value
//! o_h  = softmax_sink(q_h · K / sqrt(hd)) · K   K = the window + compressed entries
//! o_h  = RoPE⁻¹(o_h)                            the conjugate rotation at the query's position
//! y    = o_b · concat_g(o_a[g] · o_g)           grouped low-rank output, `G` groups of heads
//! ```
//!
//! `softmax_sink` adds `exp(sink_h - max)` to the denominator (a learned per-head logit
//! that takes weight and returns nothing). The window is the last `sliding_window`
//! positions, the query's own included. A layer with `compress_ratios[l] = r > 0` also
//! pools every complete group of `r` positions into one entry: per channel `sum_j
//! softmax_j(score_j + ape[j]) * kv_j` with `kv = compressor_kv · x`, `score =
//! compressor_gate · x`, then the compressor's RMSNorm and RoPE at the group's first
//! position. `r = 4` OVERLAPS (projections of width `2 hd`): group g pools the previous
//! group's rows in their first `hd` channels together with its own rows in the second `hd`
//! (group 0 has no previous). A query sees groups `g < (p + 1) / r` — every one where `r`
//! is 128, the best `indexer.top_k` where `r` = 4: the lightning indexer keeps its own
//! overlapping compressor (width 128) and scores group g as `sum_h w_h relu(q_h · k_g)`,
//! `q = RoPE(indexer.attn_q_b · qr)` per head, `w = indexer.proj · x / sqrt(dim * heads)`
//! (ties to the lower group). Compressed layers rotate with `compress_rope_freq_base` and
//! YaRN (`rope.scaling.*`; DeepSeek's defaults where a GGUF lacks them), window-only
//! layers with `rope.freq_base` and no scaling.
//!
//! MoE: score `f(router · x)` with `f` = sqrt(softplus) (`expert_gating_func` 4), sigmoid
//! (2) or softmax (1); the first `hash_layer_count` layers route by the token id
//! (`ffn_gate_tid2eid`, one row of expert ids a token), the rest by top-k of score +
//! `exp_probs_b`; the weights are the picked scores (normalized unless softmax) times
//! `expert_weights_scale`. Experts and the shared expert are SwiGLU with `gate <= L`,
//! `|up| <= L` (`swiglu_clamp_{exp,shexp}`).
//!
//! Not applied: the FP8 / FP4 rounding DeepSeek simulates on the cached keys and the
//! indexer (quantization-aware training), and the indexer's Hadamard rotation (on q and
//! k alike: q · k unchanged). Not read: the MTP block.
//!
//! DeepSeek V4.1 (`deepseek41`, DeepSeek's V4.1 `model.py` / `engram.py`) runs here too:
//!
//! - no RMSNorm on the query heads;
//! - compressors without a position bias or overlap; a ratio-1 compressor has no gate
//!   (its entry is the projection alone). Only the `kv_source_layers` compress; every
//!   other layer with a ratio attends the latest source's entries;
//! - only the `indexer.source_layers` run an indexer; the others reuse the latest source's
//!   picks. An index source that is also a K/V source owns the index keys
//!   `k_norm(indexer.attn_k · latent)` — the compressor's entry before RoPE — RoPE'd at the
//!   group's first position. Every other index source scores the latest owner's keys;
//! - selection is two-level from `indexer.candidate_source_layer` on (`candidate_mask`):
//!   that layer groups its visible scores into blocks of `candidate_block_size`, keeps
//!   the `candidate_top_k_blocks` best by their best entry (the newest block always), and
//!   later index sources score only inside them;
//! - the mHC `pre` LAGS: a layer's attention reads its streams through the previous
//!   layer's FFN `pre` (layer 0: stream 0 alone), its FFN through its own attention's
//!   `pre`, and the head through the last FFN's — then `output_norm`, no head connection;
//! - Engram (`ple.layers`, before the layer): each position's 2- .. n-grams of
//!   `engram.token_map` ids (`pad_token_id`'s before the sequence) are hashed per layer —
//!   `t_s * layer_multipliers[s]` XORed over the look-back, each n-gram size and head
//!   `% head_vocab_sizes + head_offsets` — into rows of `per_layer_token_embd`. `engram_kv`
//!   maps the concatenated rows to a key per stream and one value, and each stream adds
//!   `sigmoid(ssqrt(sum(h * gate * key) / (rms(h) rms(key) sqrt(d)))) * value` (`gate` =
//!   DeepSeek's `q_weight * k_weight`, stored as the product; `ssqrt` the signed root,
//!   magnitude at least 1e-6). The table (type 43: [`GgmlType::Mxfp8Lead`], ~200 GB) is
//!   mapped and read a row at a time.
//!
//! Not read: the vision path (`exp_probs_b_vl`, the image token masks), the `dspark` draft
//! head.

use std::any::Any;
use std::sync::Arc;

use rayon::prelude::*;
use rustllama_gguf::{GgmlType, Gguf, MetadataValue};
use rustllama_kernels_cpu as k;
use rustllama_tensor::Tensor;

use crate::gen_arch::{
    md_bool, md_f32, md_f32_array, md_u32, missing, mm, trace, trace_on, SeqModel, PREFILL_ROWS,
};
use crate::glm5next_arch::{hc_collapse, hc_mix, hc_post, hc_pre, swiglu_clamped, Hc};
use crate::llama_arch::{load_norm, load_weight, LlamaLoadError};
use crate::qwen4_arch::{bad, rms_w, sigmoid, softplus, table_tensor, tensor_bytes};

/// One query row's indexer result: the picked groups (`None`: every visible one) and, on
/// V4.1's candidate layer, its block mask.
type Picks = (Option<Vec<usize>>, Option<Vec<bool>>);

/// A compressor: gated pooling of `ratio` positions into one entry of width `dim`.
struct Comp {
    /// `[coff * dim, d]`.
    kv: Tensor,
    /// `None`: V4.1's ratio 1 — a group of one position, the entry its projection.
    gate: Option<Tensor>,
    /// `[ratio][coff * dim]`; zeros in V4.1, which has none.
    ape: Vec<f32>,
    norm: Vec<f32>,
    ratio: usize,
    dim: usize,
    /// Pools the previous group's first `dim` channels with this group's second.
    overlap: bool,
}

impl Comp {
    /// `v41`: the position bias is absent and the gate optional where `ratio` is 1.
    fn load(
        gguf: &Gguf,
        p: &str,
        d: usize,
        ratio: usize,
        dim: usize,
        v41: bool,
    ) -> Result<Self, LlamaLoadError> {
        let kv = load_weight(gguf, &format!("{p}_kv.weight"))?;
        let gname = format!("{p}_gate.weight");
        let gate = if v41 && ratio == 1 && gguf.tensor(&gname).is_none() {
            None
        } else {
            Some(load_weight(gguf, &gname)?)
        };
        let norm = load_norm(gguf, &format!("{p}_norm.weight"))?;
        let width = kv.element_count() as usize / d.max(1);
        let overlap = !v41 && width == 2 * dim;
        let ape = if v41 {
            vec![0.0; ratio * width]
        } else {
            load_norm(gguf, &format!("{p}_ape.weight"))?
        };
        if (width != dim && !overlap)
            || gate
                .as_ref()
                .is_some_and(|g| g.element_count() != kv.element_count())
            || ape.len() != ratio * width
            || norm.len() != dim
        {
            return Err(bad(format!(
                "{p}: compressor of width {width} (entry {dim}, ratio {ratio}), ape {}, norm {}",
                ape.len(),
                norm.len()
            )));
        }
        Ok(Comp {
            kv,
            gate,
            ape,
            norm,
            ratio,
            dim,
            overlap,
        })
    }

    fn width(&self) -> usize {
        if self.overlap {
            2 * self.dim
        } else {
            self.dim
        }
    }

    fn bytes(&self) -> u64 {
        tensor_bytes(&self.kv) + self.gate.as_ref().map_or(0, tensor_bytes)
    }
}

/// The lightning indexer of a ratio-4 layer (V4) or of an index source (V4.1).
struct Indexer {
    /// `[heads * dim, q_lora]`.
    wq_b: Tensor,
    /// `[heads, d]`.
    proj: Tensor,
    /// V4: its own compressor of width `ix_dim`, the keys.
    comp: Option<Comp>,
    /// V4.1, on a layer that compresses its own K/V: `indexer.attn_k` `[ix_dim, hd]` and
    /// `indexer.k_norm`, making the keys from that compressor's entries.
    wk: Option<(Tensor, Vec<f32>)>,
}

struct Attn {
    q_a: Tensor,
    q_a_norm: Vec<f32>,
    q_b: Tensor,
    kv: Tensor,
    kv_norm: Vec<f32>,
    sinks: Vec<f32>,
    /// Per group `[o_lora, heads * hd / groups]`.
    o_a: Vec<Tensor>,
    o_b: Tensor,
    /// Compressed entries per group (0 = window only).
    ratio: usize,
    /// This layer's own compressor (V4: every compressed layer; V4.1: K/V sources).
    comp: Option<Comp>,
    indexer: Option<Indexer>,
}

/// V4.1's Engram n-gram table (`per_layer_token_embd`).
enum EngramTable {
    /// Scale-first MXFP8 (type 43) `[rows][dim]` at byte `off` of the mapping.
    Mx8 {
        map: Arc<dyn AsRef<[u8]> + Send + Sync>,
        off: usize,
    },
    /// Any other format, read through the embedding lookup.
    Tensor(Tensor),
}

/// What V4.1's Engram layers share.
struct Engram {
    table: EngramTable,
    /// Row width (`embedding_length_per_layer_input`).
    dim: usize,
    /// `ple.ngram_size`: the 2- .. n-grams ending at a position.
    ngram: usize,
    /// `ple.heads_per_ngram`.
    heads: usize,
    /// Token id -> compressed id (`engram.token_map`).
    token_map: Vec<u32>,
    /// The compressed id standing in before the sequence.
    pad: u64,
}

impl Engram {
    /// Rows fetched a position: one per (n-gram size, head).
    fn cols(&self) -> usize {
        (self.ngram - 1) * self.heads
    }

    /// A token's compressed id (the pad id for one outside the map).
    fn compressed(&self, t: i32) -> u32 {
        usize::try_from(t)
            .ok()
            .and_then(|i| self.token_map.get(i).copied())
            .unwrap_or(self.pad as u32)
    }

    /// Dequantize table `rows` into consecutive `dim`-wide slots of `out`.
    fn gather(&self, rows: &[u64], out: &mut [f32]) {
        let dim = self.dim;
        match &self.table {
            EngramTable::Mx8 { map, off } => {
                let rb = dim / 32 * 33;
                let bytes: &[u8] = AsRef::<[u8]>::as_ref(&**map);
                out.par_chunks_mut(dim)
                    .zip(rows.par_iter())
                    .for_each(|(o, &r)| {
                        let s = off + r as usize * rb;
                        rustllama_gguf::dequant::dequant_mxfp8_lead(&bytes[s..s + rb], o);
                    });
            }
            EngramTable::Tensor(t) => {
                let ids: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
                k::embed_lookup_tensor(t, &ids, out, dim);
            }
        }
    }
}

/// One Engram layer's own weights and hash constants.
struct EngramLayer {
    /// `ple.layer_multipliers` row: one per look-back (`ngram`).
    mult: Vec<u64>,
    /// Per column ((n-gram size - 2) * heads + head): its bucket count (a prime) and
    /// first row of the table.
    primes: Vec<u64>,
    offsets: Vec<u64>,
    /// `[(hc + 1) * d, cols * dim]`: a key per stream, then the value.
    kv: Tensor,
    /// `[hc][d]`.
    gate: Vec<f32>,
}

enum Route {
    /// Expert ids per token, `[vocab][width]`.
    Hash { table: Vec<i32>, width: usize },
    /// The selection bias (`exp_probs_b`).
    Bias(Vec<f32>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gating {
    Softmax,
    Sigmoid,
    SqrtSoftplus,
}

struct Moe {
    router: Tensor,
    route: Route,
    gate: Vec<Tensor>,
    up: Vec<Tensor>,
    down: Vec<Tensor>,
    shared: Option<(Tensor, Tensor, Tensor, usize)>,
    d_ff: usize,
    lim: f32,
    lim_sh: f32,
}

struct Layer {
    attn_hc: Hc,
    ffn_hc: Hc,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn: Attn,
    moe: Moe,
    engram: Option<EngramLayer>,
}

/// V4.1's first selection level.
#[derive(Clone, Copy)]
struct Cand {
    layer: usize,
    blocks: usize,
    block: usize,
}

pub struct DeepSeekV4Model {
    pub arch: String,
    pub vocab: usize,
    pub ctx_train: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    d: usize,
    hc: usize,
    eps: f32,
    hc_eps: f32,
    sinkhorn: usize,
    token_embd: Tensor,
    output: Tensor,
    output_norm: Vec<f32>,
    /// `[hc, hc * d]`, `[hc]`, one scale (V4; V4.1 has none).
    head_hc: Option<(Tensor, Vec<f32>, f32)>,
    layers: Vec<Layer>,
    /// DeepSeek V4.1 (`deepseek41`).
    v41: bool,
    /// Per layer: the layer whose compressed entries it attends.
    kv_src: Vec<Option<usize>>,
    /// Per layer with an indexer: the layer whose index keys it scores.
    key_src: Vec<Option<usize>>,
    /// Per layer: the layer whose picks it attends (`None`: every visible entry).
    pick_src: Vec<Option<usize>>,
    cand: Option<Cand>,
    engram: Option<Engram>,
    n_heads: usize,
    hd: usize,
    q_lora: usize,
    o_groups: usize,
    o_lora: usize,
    win: usize,
    ix_heads: usize,
    ix_dim: usize,
    ix_top: usize,
    top_k: usize,
    gating: Gating,
    w_norm: bool,
    w_scale: f32,
    /// Inverse frequencies (rd / 2) of the window-only layers and of the compressed ones.
    inv_plain: Vec<f64>,
    inv_comp: Vec<f64>,
    gpu_dense: u32,
    gpu_experts: u32,
    head_on_gpu: bool,
}

/// A compressor's per-request state.
#[derive(Default)]
struct CompState {
    /// The current group's rows so far, each `[kv | score + ape]` (`2 * width`).
    cur: Vec<f32>,
    /// The previous complete group's rows (overlapping compressors).
    prev: Vec<f32>,
    /// The compressed entries, `[groups][dim]`.
    out: Vec<f32>,
}

struct LayerState {
    /// The last `win` positions' K = V rows, position q at slot `q % win`.
    ring: Vec<f32>,
    comp: CompState,
    ix: CompState,
}

/// Per-request state of a [`DeepSeekV4Model`].
pub struct DeepSeekV4State {
    layers: Vec<LayerState>,
    len: usize,
    /// V4.1 Engram: the last `ngram - 1` positions' compressed ids.
    hist: Vec<u32>,
}

/// What one forward's layers hand down the stack (V4.1's shared selections).
struct Shared {
    /// Per layer: its indexer's picks for the chunk's rows.
    picks: Vec<Option<Vec<Option<Vec<usize>>>>>,
    /// Per row: the candidate layer's mask (`None`: every visible entry).
    cands: Option<Vec<Option<Vec<bool>>>>,
}

/// `true` when the engine should load `gguf` as a [`DeepSeekV4Model`].
pub fn detect(gguf: &Gguf) -> bool {
    matches!(gguf.architecture(), Some("deepseek4") | Some("deepseek41"))
}

fn md_u32_array(g: &Gguf, key: &str) -> Option<Vec<u32>> {
    match g.metadata_get(key)? {
        MetadataValue::Array(items) => items.iter().map(|v| v.as_u32()).collect(),
        other => other.as_u32().map(|v| vec![v]),
    }
}

/// A non-negative integer of any GGUF integer type (Engram's multipliers pass 2^32).
fn int_u64(v: &MetadataValue) -> Option<u64> {
    match *v {
        MetadataValue::U8(x) => Some(x as u64),
        MetadataValue::U16(x) => Some(x as u64),
        MetadataValue::U32(x) => Some(x as u64),
        MetadataValue::U64(x) => Some(x),
        MetadataValue::I8(x) => u64::try_from(x).ok(),
        MetadataValue::I16(x) => u64::try_from(x).ok(),
        MetadataValue::I32(x) => u64::try_from(x).ok(),
        MetadataValue::I64(x) => u64::try_from(x).ok(),
        _ => None,
    }
}

fn md_u64_array(g: &Gguf, key: &str) -> Option<Vec<u64>> {
    match g.metadata_get(key)? {
        MetadataValue::Array(items) => items.iter().map(int_u64).collect(),
        other => int_u64(other).map(|v| vec![v]),
    }
}

/// YaRN parameters of [`rope_inv_freq`].
struct Yarn {
    factor: f64,
    orig: f64,
    beta_fast: f64,
    beta_slow: f64,
}

/// DeepSeek's `precompute_freqs_cis` inverse frequencies (`rd / 2`), with its YaRN ramp
/// where `yarn` is given (no attention scaling: V4 applies none).
fn rope_inv_freq(rd: usize, base: f64, yarn: Option<&Yarn>) -> Vec<f64> {
    let mut f: Vec<f64> = (0..rd / 2)
        .map(|i| 1.0 / base.powf((2 * i) as f64 / rd as f64))
        .collect();
    if let Some(y) = yarn.filter(|y| y.orig > 0.0) {
        let corr = |rot: f64| {
            rd as f64 * (y.orig / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln())
        };
        let low = corr(y.beta_fast).floor().max(0.0);
        let mut high = corr(y.beta_slow).ceil().min(rd as f64 - 1.0);
        if low == high {
            high += 0.001;
        }
        for (i, v) in f.iter_mut().enumerate() {
            let smooth = 1.0 - ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            *v = *v / y.factor * (1.0 - smooth) + *v * smooth;
        }
    }
    f
}

/// Rotate the last `2 * inv.len()` dims of `x` by `pos` (interleaved pairs); `inverse`
/// turns them back (the conjugate).
fn rope_tail(x: &mut [f32], inv: &[f64], pos: usize, inverse: bool) {
    let rd = 2 * inv.len();
    let w = x.len();
    let t = &mut x[w - rd..];
    for (i, &f) in inv.iter().enumerate() {
        let (s, c) = (pos as f64 * f).sin_cos();
        let s = if inverse { -s } else { s };
        let (a, b) = (t[2 * i] as f64, t[2 * i + 1] as f64);
        t[2 * i] = (a * c - b * s) as f32;
        t[2 * i + 1] = (a * s + b * c) as f32;
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// The `k` best of `scores` (ties to the lower index), ascending.
fn top_groups(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    if k == 0 {
        return Vec::new();
    }
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
        });
        idx.truncate(k);
    }
    idx.sort_unstable();
    idx
}

/// V4.1's first selection level (DeepSeek's `select_candidate_blocks`) over one query's
/// visible index scores: blocks of `bs` entries, each scored by its best entry, the block
/// holding the newest entry always kept (it is still filling), and the best `blocks`
/// blocks kept (ties to the lower). The entries of the kept blocks; `None` when every
/// block is.
fn candidate_mask(scores: &[f32], blocks: usize, bs: usize) -> Option<Vec<bool>> {
    let nb = scores.len().div_ceil(bs);
    if nb <= blocks {
        return None;
    }
    let mut best: Vec<f32> = scores
        .chunks(bs)
        .map(|c| c.iter().copied().fold(f32::NEG_INFINITY, f32::max))
        .collect();
    best[nb - 1] = f32::INFINITY;
    let mut m = vec![false; scores.len()];
    for b in top_groups(&best, blocks) {
        m[b * bs..((b + 1) * bs).min(scores.len())].fill(true);
    }
    Some(m)
}

impl DeepSeekV4Model {
    pub fn load(gguf: &Gguf) -> Result<Self, LlamaLoadError> {
        let arch = gguf
            .architecture()
            .ok_or_else(|| missing("general.architecture".into()))?
            .to_string();
        let key = |s: &str| format!("{arch}.{s}");
        let req = |s: &str| md_u32(gguf, &key(s)).ok_or_else(|| missing(key(s)));
        let n_layers = req("block_count")? as usize;
        let d = req("embedding_length")? as usize;
        let n_heads = req("attention.head_count")? as usize;
        let hd = req("attention.key_length")? as usize;
        let rd = md_u32(gguf, &key("rope.dimension_count")).unwrap_or(64) as usize;
        if rd == 0 || !rd.is_multiple_of(2) || rd > hd {
            return Err(bad(format!("{arch}: rotary dims {rd} of a {hd}-wide head")));
        }
        let eps = md_f32(gguf, &key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
        let hc = md_u32(gguf, &key("hyper_connection.count")).unwrap_or(4) as usize;
        let sinkhorn =
            md_u32(gguf, &key("hyper_connection.sinkhorn_iterations")).unwrap_or(20) as usize;
        let hc_eps = md_f32(gguf, &key("hyper_connection.epsilon")).unwrap_or(1e-6);
        let ctx_train = md_u32(gguf, &key("context_length")).unwrap_or(1 << 20) as usize;
        let win = md_u32(gguf, &key("attention.sliding_window"))
            .unwrap_or(128)
            .max(1) as usize;
        let o_groups = md_u32(gguf, &key("attention.output_group_count"))
            .unwrap_or(8)
            .max(1) as usize;
        let ratios = md_u32_array(gguf, &key("attention.compress_ratios")).unwrap_or_default();
        let ix_heads = md_u32(gguf, &key("attention.indexer.head_count")).unwrap_or(64) as usize;
        let ix_dim = md_u32(gguf, &key("attention.indexer.key_length")).unwrap_or(128) as usize;
        let ix_top = md_u32(gguf, &key("attention.indexer.top_k"))
            .unwrap_or(512)
            .max(1) as usize;
        let hash_layers = md_u32(gguf, &key("hash_layer_count")).unwrap_or(0) as usize;
        let top_k = md_u32(gguf, &key("expert_used_count")).unwrap_or(6).max(1) as usize;
        let gating = match md_u32(gguf, &key("expert_gating_func")).unwrap_or(4) {
            1 => Gating::Softmax,
            2 => Gating::Sigmoid,
            4 => Gating::SqrtSoftplus,
            f => return Err(bad(format!("{arch}: expert gating function {f}"))),
        };
        let w_norm =
            gating != Gating::Softmax && md_bool(gguf, &key("expert_weights_norm")).unwrap_or(true);
        let w_scale = md_f32(gguf, &key("expert_weights_scale")).unwrap_or(1.0);
        // DeepSeek's `swiglu_limit` (10 in V4-Flash) — per layer in the GGUF; 0 = none.
        let lim_exp = md_f32_array(gguf, &key("swiglu_clamp_exp")).unwrap_or_default();
        let lim_sh = md_f32_array(gguf, &key("swiglu_clamp_shexp")).unwrap_or_default();
        let lim_at = |v: &[f32], i: usize| match v.get(i) {
            Some(&x) if x > 0.0 => x,
            Some(_) => f32::INFINITY,
            None => 10.0,
        };

        // RoPE: window-only layers at `freq_base`, compressed ones at the compressor base
        // with YaRN (DeepSeek's V4-Flash values where the GGUF has no scaling keys).
        let base = md_f32(gguf, &key("rope.freq_base")).unwrap_or(10000.0) as f64;
        let comp_base =
            md_f32(gguf, &key("attention.compress_rope_freq_base")).unwrap_or(160000.0) as f64;
        let yarn = Yarn {
            factor: md_f32(gguf, &key("rope.scaling.factor")).unwrap_or(16.0) as f64,
            orig: md_u32(gguf, &key("rope.scaling.original_context_length"))
                .map(f64::from)
                .or_else(|| {
                    md_f32(gguf, &key("rope.scaling.original_context_length")).map(f64::from)
                })
                .unwrap_or(65536.0),
            beta_fast: md_f32(gguf, &key("rope.scaling.yarn_beta_fast")).unwrap_or(32.0) as f64,
            beta_slow: md_f32(gguf, &key("rope.scaling.yarn_beta_slow")).unwrap_or(1.0) as f64,
        };
        let yarn_on = gguf
            .metadata_get(&key("rope.scaling.type"))
            .and_then(|v| match v {
                MetadataValue::String(s) => Some(s.as_str() != "none"),
                _ => None,
            })
            .unwrap_or(true);
        let inv_plain = rope_inv_freq(rd, base, None);
        let inv_comp = rope_inv_freq(rd, comp_base, yarn_on.then_some(&yarn));

        // V4.1: which layers compress, index and own index keys; the candidate level.
        let v41 = arch == "deepseek41";
        let list = |s: &str| -> Option<Vec<usize>> {
            md_u32_array(gguf, &key(s)).map(|v| v.into_iter().map(|x| x as usize).collect())
        };
        let kv_sources = list("attention.kv_source_layers");
        let ix_sources = list("attention.indexer.source_layers");
        let cand = match (
            md_u32(gguf, &key("attention.indexer.candidate_source_layer")),
            md_u32(gguf, &key("attention.indexer.candidate_top_k_blocks")),
            md_u32(gguf, &key("attention.indexer.candidate_block_size")),
        ) {
            (Some(l), Some(b), Some(bs)) if v41 && b > 0 && bs > 0 => Some(Cand {
                layer: l as usize,
                blocks: b as usize,
                block: bs as usize,
            }),
            _ => None,
        };
        let engram = if v41 {
            Self::load_engram(gguf, &key)?
        } else {
            None
        };
        let ple_layers = list("ple.layers").unwrap_or_default();

        let (mut q_lora, mut o_lora) = (0, 0);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("blk.{i}");
            let t = |s: &str| format!("{p}.{s}");
            let has = |s: &str| gguf.tensor(&t(s)).is_some();
            let w = |s: &str| load_weight(gguf, &t(s));
            let n = |s: &str| load_norm(gguf, &t(s));
            let rows = |x: &Tensor, cols: usize| x.element_count() as usize / cols.max(1);

            let q_a_norm = n("attn_q_a_norm.weight")?;
            q_lora = q_a_norm.len();
            let q_b = w("attn_q_b.weight")?;
            let kv = w("attn_kv.weight")?;
            let kv_norm = n("attn_kv_a_norm.weight")?;
            let sinks = n("attn_sinks.weight")?;
            if rows(&q_b, q_lora) != n_heads * hd
                || rows(&kv, d) != hd
                || kv_norm.len() != hd
                || sinks.len() != n_heads
            {
                return Err(bad(format!(
                    "{p}: attention of q {} / kv {} / sinks {} (heads {n_heads} x {hd})",
                    rows(&q_b, q_lora),
                    rows(&kv, d),
                    sinks.len()
                )));
            }
            let o_a_big = w("attn_output_a.weight")?;
            let in_g = n_heads * hd / o_groups;
            o_lora = rows(&o_a_big, in_g) / o_groups;
            if !(n_heads * hd).is_multiple_of(o_groups) || o_lora == 0 {
                return Err(bad(format!(
                    "{p}: output groups {o_groups} of {n_heads} heads"
                )));
            }
            let o_a = (0..o_groups)
                .map(|g| crate::moe::expert_view(&o_a_big, g, o_lora, in_g))
                .collect();
            let ratio = ratios.get(i).copied().unwrap_or(0) as usize;
            // V4: every compressed layer compresses and indexes where it has an indexer.
            // V4.1: the K/V and index sources (the metadata's lists, else the tensors).
            let listed = |l: &Option<Vec<usize>>, tensor: &str| match l {
                Some(v) => v.contains(&i),
                None => has(tensor),
            };
            let kv_source = ratio > 0 && (!v41 || listed(&kv_sources, "attn_compressor_kv.weight"));
            let ix_source = ratio > 0
                && if v41 {
                    listed(&ix_sources, "indexer.attn_q_b.weight")
                } else {
                    has("indexer.attn_q_b.weight")
                };
            let comp = if kv_source {
                Some(Comp::load(gguf, &t("attn_compressor"), d, ratio, hd, v41)?)
            } else {
                None
            };
            let indexer = if ix_source {
                let (comp, wk) = if v41 {
                    let wk = if kv_source {
                        let wk = w("indexer.attn_k.weight")?;
                        let kn = n("indexer.k_norm.weight")?;
                        if rows(&wk, hd) != ix_dim || kn.len() != ix_dim {
                            return Err(bad(format!(
                                "{p}: index keys of {} from {hd} (key width {ix_dim})",
                                rows(&wk, hd)
                            )));
                        }
                        Some((wk, kn))
                    } else {
                        None
                    };
                    (None, wk)
                } else {
                    let c = Comp::load(gguf, &t("indexer_compressor"), d, ratio, ix_dim, false)?;
                    (Some(c), None)
                };
                Some(Indexer {
                    wq_b: w("indexer.attn_q_b.weight")?,
                    proj: w("indexer.proj.weight")?,
                    comp,
                    wk,
                })
            } else {
                None
            };
            let attn = Attn {
                q_a: w("attn_q_a.weight")?,
                q_a_norm,
                q_b,
                kv,
                kv_norm,
                sinks,
                o_a,
                o_b: w("attn_output_b.weight")?,
                ratio,
                comp,
                indexer,
            };
            let engram_layer = match (&engram, ple_layers.iter().position(|&l| l == i)) {
                (Some(e), Some(k)) => Some(Self::load_engram_layer(gguf, &key, e, k, &p, hc, d)?),
                _ => None,
            };

            let router = w("ffn_gate_inp.weight")?;
            let ne = rows(&router, d);
            let gate_big = w("ffn_gate_exps.weight")?;
            let d_ff = gate_big.element_count() as usize / (ne * d).max(1);
            let views = |b: &Tensor, r: usize, c: usize| {
                (0..ne)
                    .map(|e| crate::moe::expert_view(b, e, r, c))
                    .collect::<Vec<_>>()
            };
            let route = if i < hash_layers && has("ffn_gate_tid2eid.weight") {
                let name = t("ffn_gate_tid2eid.weight");
                let info = gguf.tensor(&name).expect("checked above");
                let width = info.dims.first().copied().unwrap_or(0) as usize;
                let bytes = gguf
                    .tensor_bytes(&name)
                    .ok_or_else(|| bad(format!("{name}: no data")))?;
                let table: Vec<i32> = match info.dtype {
                    GgmlType::I32 => bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| i32::from_le_bytes(*c))
                        .collect(),
                    GgmlType::I64 => bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| i64::from_le_bytes(*c) as i32)
                        .collect(),
                    GgmlType::F32 => bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c) as i32)
                        .collect(),
                    other => {
                        return Err(bad(format!("{name}: expert ids as {}", other.as_str())));
                    }
                };
                if width == 0 || table.iter().any(|&e| e < 0 || e as usize >= ne) {
                    return Err(bad(format!("{name}: expert ids outside 0..{ne}")));
                }
                Route::Hash { table, width }
            } else if has("exp_probs_b.bias") {
                Route::Bias(n("exp_probs_b.bias")?)
            } else {
                Route::Bias(vec![0.0; ne])
            };
            let shared = if has("ffn_gate_shexp.weight") {
                let g = w("ffn_gate_shexp.weight")?;
                let ff = rows(&g, d);
                Some((
                    g,
                    w("ffn_up_shexp.weight")?,
                    w("ffn_down_shexp.weight")?,
                    ff,
                ))
            } else {
                None
            };
            let moe = Moe {
                gate: views(&gate_big, d_ff, d),
                up: views(&w("ffn_up_exps.weight")?, d_ff, d),
                down: views(&w("ffn_down_exps.weight")?, d, d_ff),
                router,
                route,
                shared,
                d_ff,
                lim: lim_at(&lim_exp, i),
                lim_sh: lim_at(&lim_sh, i),
            };
            layers.push(Layer {
                attn_hc: Hc::load(gguf, &t("hc_attn"), hc, d)?,
                ffn_hc: Hc::load(gguf, &t("hc_ffn"), hc, d)?,
                attn_norm: n("attn_norm.weight")?,
                ffn_norm: n("ffn_norm.weight")?,
                attn,
                moe,
                engram: engram_layer,
            });
        }

        // Who reads whose compressed entries, index keys and picks: in V4 each layer its
        // own; in V4.1 the latest source at or before it.
        let latest =
            |want: &dyn Fn(&Layer) -> bool, i: usize| (0..=i).rev().find(|&j| want(&layers[j]));
        let mut kv_src = vec![None; n_layers];
        let mut key_src = vec![None; n_layers];
        let mut pick_src = vec![None; n_layers];
        for (i, l) in layers.iter().enumerate() {
            let a = &l.attn;
            if a.ratio == 0 {
                continue;
            }
            kv_src[i] = latest(&|x: &Layer| x.attn.comp.is_some(), i);
            if kv_src[i].is_none() {
                return Err(bad(format!(
                    "{arch}: layer {i} attends compressed entries no layer before it makes"
                )));
            }
            let ratio_of = |j: usize| layers[j].attn.ratio;
            if kv_src[i].is_some_and(|j| ratio_of(j) != a.ratio) {
                return Err(bad(format!(
                    "{arch}: layer {i} shares entries of another ratio"
                )));
            }
            if a.indexer.is_some() {
                key_src[i] = if v41 {
                    latest(
                        &|x: &Layer| x.attn.indexer.as_ref().is_some_and(|ix| ix.wk.is_some()),
                        i,
                    )
                } else {
                    Some(i)
                };
                if key_src[i].is_none_or(|j| ratio_of(j) != a.ratio) {
                    return Err(bad(format!("{arch}: layer {i}'s indexer has no keys")));
                }
            }
            pick_src[i] = if v41 {
                latest(&|x: &Layer| x.attn.indexer.is_some(), i)
            } else {
                a.indexer.as_ref().map(|_| i)
            };
        }

        let token_embd = load_weight(gguf, "token_embd.weight")?;
        let vocab = token_embd.element_count() as usize / d;
        let output = if gguf.tensor("output.weight").is_some() {
            load_weight(gguf, "output.weight")?
        } else {
            token_embd.clone()
        };
        let head_hc = if v41 {
            None
        } else {
            let head_fn = load_weight(gguf, "output_hc_fn.weight")?;
            let head_base = load_norm(gguf, "output_hc_base.weight")?;
            let head_scale = load_norm(gguf, "output_hc_scale.weight")?;
            if head_fn.element_count() as usize != hc * hc * d
                || head_base.len() != hc
                || head_scale.is_empty()
            {
                return Err(bad(format!(
                    "{arch}: head hyper-connection of {} / {} / {} values",
                    head_fn.element_count(),
                    head_base.len(),
                    head_scale.len()
                )));
            }
            Some((head_fn, head_base, head_scale[0]))
        };
        let tok_id = |s: &str| md_u32(gguf, s);
        let mut m = DeepSeekV4Model {
            arch: arch.clone(),
            vocab,
            ctx_train,
            bos_token_id: tok_id("tokenizer.ggml.bos_token_id"),
            eos_token_id: tok_id("tokenizer.ggml.eos_token_id"),
            d,
            hc,
            eps,
            hc_eps,
            sinkhorn: sinkhorn.max(1),
            token_embd,
            output,
            output_norm: load_norm(gguf, "output_norm.weight")?,
            head_hc,
            layers,
            v41,
            kv_src,
            key_src,
            pick_src,
            cand,
            engram,
            n_heads,
            hd,
            q_lora,
            o_groups,
            o_lora,
            win,
            ix_heads,
            ix_dim,
            ix_top,
            top_k,
            gating,
            w_norm,
            w_scale,
            inv_plain,
            inv_comp,
            gpu_dense: 0,
            gpu_experts: 0,
            head_on_gpu: false,
        };
        m.plan_gpu();
        tracing::info!(
            arch = %arch,
            layers = n_layers,
            d_model = d,
            streams = hc,
            vocab,
            window = win,
            gpu_dense = m.gpu_dense,
            gpu_experts = m.gpu_experts,
            head_on_gpu = m.head_on_gpu,
            "DeepSeek V4 forward (dsv4_arch) loaded"
        );
        Ok(m)
    }

    /// V4.1's Engram hash constants and table (`None` where the GGUF has no `ple.layers`).
    fn load_engram(
        gguf: &Gguf,
        key: &dyn Fn(&str) -> String,
    ) -> Result<Option<Engram>, LlamaLoadError> {
        if md_u32_array(gguf, &key("ple.layers")).is_none_or(|v| v.is_empty()) {
            return Ok(None);
        }
        let req = |s: &str| md_u32(gguf, &key(s)).ok_or_else(|| missing(key(s)));
        let ngram = req("ple.ngram_size")? as usize;
        let heads = req("ple.heads_per_ngram")? as usize;
        let dim = req("embedding_length_per_layer_input")? as usize;
        let token_map = md_u32_array(gguf, &key("engram.token_map"))
            .ok_or_else(|| missing(key("engram.token_map")))?;
        let pad_tok = md_u32(gguf, &key("engram.pad_token_id")).unwrap_or(2) as usize;
        let name = "per_layer_token_embd.weight";
        let info = gguf.tensor(name).ok_or_else(|| missing(name.into()))?;
        if ngram < 2 || heads == 0 || dim == 0 || pad_tok >= token_map.len() {
            return Err(bad(format!(
                "Engram: n-grams to {ngram}, {heads} heads, rows of {dim}, pad {pad_tok} of {}",
                token_map.len()
            )));
        }
        let table = if info.dtype == GgmlType::Mxfp8Lead {
            if !dim.is_multiple_of(32) {
                return Err(bad(format!("{name}: MXFP8 rows of {dim}")));
            }
            EngramTable::Mx8 {
                map: gguf.mmap_backing(info),
                off: info.abs_offset as usize,
            }
        } else {
            EngramTable::Tensor(table_tensor(gguf, name)?)
        };
        Ok(Some(Engram {
            table,
            dim,
            ngram,
            heads,
            pad: token_map[pad_tok] as u64,
            token_map,
        }))
    }

    /// Engram layer `k` (its index in `ple.layers`): its hash constants and weights.
    fn load_engram_layer(
        gguf: &Gguf,
        key: &dyn Fn(&str) -> String,
        e: &Engram,
        k: usize,
        p: &str,
        hc: usize,
        d: usize,
    ) -> Result<EngramLayer, LlamaLoadError> {
        let cols = e.cols();
        let arr = |s: &str| md_u64_array(gguf, &key(s)).ok_or_else(|| missing(key(s)));
        let at = |v: Vec<u64>, w: usize, what: &str| -> Result<Vec<u64>, LlamaLoadError> {
            v.get(k * w..(k + 1) * w)
                .map(<[u64]>::to_vec)
                .ok_or_else(|| bad(format!("Engram: {what} of {} for layer {k}", v.len())))
        };
        let mult = at(arr("ple.layer_multipliers")?, e.ngram, "multipliers")?;
        let primes = at(arr("ple.head_vocab_sizes")?, cols, "bucket counts")?;
        let offsets = at(arr("ple.head_offsets")?, cols, "offsets")?;
        let info = gguf
            .tensor("per_layer_token_embd.weight")
            .expect("checked by load_engram");
        let rows = info.dims.get(1).copied().unwrap_or(0);
        if primes
            .iter()
            .zip(&offsets)
            .any(|(&pr, &o)| pr == 0 || o + pr > rows)
        {
            return Err(bad(format!(
                "Engram layer {k}: buckets past the table's {rows} rows"
            )));
        }
        let kv = load_weight(gguf, &format!("{p}.engram_kv.weight"))?;
        let gate = load_norm(gguf, &format!("{p}.engram_gate.weight"))?;
        if kv.element_count() as usize != (hc + 1) * d * cols * e.dim || gate.len() != hc * d {
            return Err(bad(format!(
                "{p}: Engram projection of {} values, gate of {}",
                kv.element_count(),
                gate.len()
            )));
        }
        Ok(EngramLayer {
            mult,
            primes,
            offsets,
            kv,
            gate,
        })
    }

    /// Size the GPU cutoffs to free VRAM as [`crate::glm5next_arch`] does: the LM head,
    /// then every layer's non-expert weights, then the experts layer by layer. Off CUDA
    /// every layer is offered to the dispatch.
    fn plan_gpu(&mut self) {
        let n = self.layers.len() as u32;
        if !crate::accel::cuda_active() {
            self.gpu_dense = u32::MAX;
            self.gpu_experts = u32::MAX;
            self.head_on_gpu = true;
            return;
        }
        let free = rustllama_kernels_cuda::device_free_bytes(0).unwrap_or(0);
        let mut budget = free.saturating_sub(3 << 29);
        let head = tensor_bytes(&self.output);
        self.head_on_gpu = head <= budget;
        if self.head_on_gpu {
            budget -= head;
        }
        let dense = |l: &Layer| -> u64 {
            let a = &l.attn;
            let hcb = tensor_bytes(&l.attn_hc.proj) + tensor_bytes(&l.ffn_hc.proj);
            let attn = [&a.q_a, &a.q_b, &a.kv, &a.o_b]
                .iter()
                .map(|t| tensor_bytes(t))
                .sum::<u64>()
                + a.o_a.iter().map(tensor_bytes).sum::<u64>()
                + a.comp.as_ref().map_or(0, Comp::bytes)
                + a.indexer.as_ref().map_or(0, |ix| {
                    tensor_bytes(&ix.wq_b)
                        + tensor_bytes(&ix.proj)
                        + ix.comp.as_ref().map_or(0, Comp::bytes)
                        + ix.wk.as_ref().map_or(0, |(wk, _)| tensor_bytes(wk))
                })
                + l.engram.as_ref().map_or(0, |e| tensor_bytes(&e.kv));
            let m = &l.moe;
            let ffn = tensor_bytes(&m.router)
                + m.shared.as_ref().map_or(0, |(g, u, dn, _)| {
                    tensor_bytes(g) + tensor_bytes(u) + tensor_bytes(dn)
                });
            hcb + attn + ffn
        };
        let mut nd = 0u32;
        for l in &self.layers {
            let b = dense(l);
            if b > budget {
                break;
            }
            budget -= b;
            nd += 1;
        }
        let mut ne = 0u32;
        if nd == n {
            for l in &self.layers {
                let m = &l.moe;
                let b: u64 = m
                    .gate
                    .iter()
                    .chain(&m.up)
                    .chain(&m.down)
                    .map(tensor_bytes)
                    .sum();
                if b > budget {
                    break;
                }
                budget -= b;
                ne += 1;
            }
        }
        self.gpu_dense = nd;
        self.gpu_experts = ne;
    }

    pub fn new_state(&self) -> DeepSeekV4State {
        let layers = self
            .layers
            .iter()
            .map(|_| LayerState {
                ring: vec![0.0; self.win * self.hd],
                comp: CompState::default(),
                ix: CompState::default(),
            })
            .collect();
        DeepSeekV4State {
            layers,
            len: 0,
            hist: Vec::new(),
        }
    }

    /// Run `ids` after everything `st` has seen; the last token's logits into `logits`.
    pub fn forward_tokens(&self, ids: &[i32], st: &mut DeepSeekV4State, logits: &mut [f32]) {
        if ids.is_empty() {
            return;
        }
        let prev = crate::accel::n_gpu_layers();
        let n_chunks = ids.len().div_ceil(PREFILL_ROWS);
        for (ci, chunk) in ids.chunks(PREFILL_ROWS).enumerate() {
            let last = ci + 1 == n_chunks;
            self.run_rows(chunk, st, last.then_some(&mut *logits));
        }
        crate::accel::set_n_gpu_layers(prev);
    }

    fn run_rows(&self, ids: &[i32], st: &mut DeepSeekV4State, logits: Option<&mut [f32]>) {
        let n = ids.len();
        let (d, hc) = (self.d, self.hc);
        let w = hc * d;
        let pos0 = st.len;
        let tr = trace_on();
        crate::accel::set_n_gpu_layers(self.gpu_dense);
        let mut e = vec![0f32; n * d];
        k::embed_lookup_tensor(&self.token_embd, ids, &mut e, d);
        let mut h = vec![0f32; n * w];
        h.par_chunks_mut(w)
            .zip(e.par_chunks(d))
            .for_each(|(hr, er)| {
                for s in 0..hc {
                    hr[s * d..(s + 1) * d].copy_from_slice(er);
                }
            });
        drop(e);
        let grams = self
            .engram
            .as_ref()
            .map(|en| Self::engram_grams_of(en, ids, &st.hist));
        let mut sh = Shared {
            picks: vec![None; self.layers.len()],
            cands: None,
        };
        // V4.1's lagged `pre`: layer 0's attention reads stream 0 alone.
        let mut pre_mix: Vec<f32> = (0..n * hc)
            .map(|i| if i % hc == 0 { 1.0 } else { 0.0 })
            .collect();
        for (li, l) in self.layers.iter().enumerate() {
            crate::accel::set_current_layer_idx(li as u32);
            let last = |v: &[f32], width: usize| v[(n - 1) * width..].to_vec();
            if let (Some(en), Some(el), Some(g)) = (&self.engram, &l.engram, &grams) {
                let rows = Self::engram_rows(en, el, g, n);
                self.engram(en, el, &mut h, &rows, n);
                if tr {
                    trace(&format!("layer {li} engram"), &h[(n - 1) * w..]);
                }
            }
            let (post, comb, mut x, attn_pre) = if self.v41 {
                let (pre, post, comb) = self.hc_mix(&l.attn_hc, &h, n);
                let x = hc_collapse(&h, &pre_mix, n, d, hc);
                (post, comb, x, pre)
            } else {
                let (post, comb, x) = self.hc_pre(&l.attn_hc, &h, n);
                (post, comb, x, Vec::new())
            };
            x.par_chunks_mut(d)
                .for_each(|r| rms_w(r, &l.attn_norm, self.eps));
            let y = self.attention(li, &l.attn, &mut st.layers, &x, n, pos0, &mut sh);
            if tr {
                trace(&format!("layer {li} attn out"), &last(&y, d));
            }
            hc_post(&mut h, &post, &comb, &y, d, hc);
            let (post, comb, mut x) = if self.v41 {
                let (pre, post, comb) = self.hc_mix(&l.ffn_hc, &h, n);
                let x = hc_collapse(&h, &attn_pre, n, d, hc);
                pre_mix = pre;
                (post, comb, x)
            } else {
                self.hc_pre(&l.ffn_hc, &h, n)
            };
            x.par_chunks_mut(d)
                .for_each(|r| rms_w(r, &l.ffn_norm, self.eps));
            let y = self.moe(li, &l.moe, &x, ids, n);
            if tr {
                trace(&format!("layer {li} ffn out"), &last(&y, d));
            }
            hc_post(&mut h, &post, &comb, &y, d, hc);
            if tr {
                trace(&format!("layer {li}"), &h[(n - 1) * w..]);
            }
        }
        st.len += n;
        if let Some(en) = &self.engram {
            let keep = en.ngram - 1;
            st.hist.extend(ids.iter().map(|&t| en.compressed(t)));
            let cut = st.hist.len().saturating_sub(keep);
            st.hist.drain(..cut);
        }
        let Some(logits) = logits else { return };
        let x = self.head_in(&h[(n - 1) * w..], &pre_mix[(n - 1) * hc..]);
        crate::accel::set_current_layer_idx(0);
        crate::accel::set_n_gpu_layers(if self.head_on_gpu { u32::MAX } else { 0 });
        crate::llama_arch::matvec_tensor_dispatch(
            &self.output,
            &x,
            &mut logits[..self.vocab],
            self.vocab,
            d,
        );
        crate::accel::set_n_gpu_layers(self.gpu_dense);
        if tr {
            trace("head in", &x);
            trace("logits", &logits[..self.vocab]);
        }
    }

    /// The head's read of one row of streams, then `output_norm`: V4 weights the streams
    /// through its own connection, V4.1 by the last FFN's `pre` (`pre_mix`).
    fn head_in(&self, hl: &[f32], pre_mix: &[f32]) -> Vec<f32> {
        let (d, hc) = (self.d, self.hc);
        let mut x = match &self.head_hc {
            Some((proj, base, scale)) => {
                let ss = hl.iter().map(|v| v * v).sum::<f32>() / hl.len() as f32;
                let inv = 1.0 / (ss + self.eps).sqrt();
                let hn: Vec<f32> = hl.iter().map(|v| v * inv).collect();
                let mut a = vec![0f32; hc];
                mm(proj, &hn, &mut a, hc, hc * d, 1);
                let pre: Vec<f32> = (0..hc)
                    .map(|s| sigmoid(a[s] * scale + base[s]) + self.hc_eps)
                    .collect();
                hc_collapse(hl, &pre, 1, d, hc)
            }
            None => hc_collapse(hl, pre_mix, 1, d, hc),
        };
        rms_w(&mut x, &self.output_norm, self.eps);
        x
    }

    fn hc_mix(&self, m: &Hc, h: &[f32], n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        hc_mix(
            m,
            h,
            n,
            self.d,
            self.hc,
            self.eps,
            self.hc_eps,
            self.sinkhorn,
        )
    }

    /// Each row's compressed ids at look-backs `0..ngram` (`[n][ngram]`; the pad id before
    /// the sequence).
    fn engram_grams_of(en: &Engram, ids: &[i32], hist: &[u32]) -> Vec<u64> {
        let back = en.ngram - 1;
        // Positions pos0 - back .. pos0 + n: the history's (padded in front), then the chunk's.
        let mut seq: Vec<u64> = vec![en.pad; back.saturating_sub(hist.len())];
        seq.extend(
            hist[hist.len().saturating_sub(back)..]
                .iter()
                .map(|&c| c as u64),
        );
        seq.extend(ids.iter().map(|&t| en.compressed(t) as u64));
        let mut out = Vec::with_capacity(ids.len() * en.ngram);
        for r in 0..ids.len() {
            out.extend((0..en.ngram).map(|s| seq[back + r - s]));
        }
        out
    }

    /// Each row's table rows for one Engram layer (`[n][cols]`): the look-backs' ids times
    /// the layer's multipliers, XORed in one at a time; after look-back `i` (the `i + 1`-gram)
    /// each head takes the running value modulo its bucket count, plus its offset.
    fn engram_rows(en: &Engram, el: &EngramLayer, grams: &[u64], n: usize) -> Vec<u64> {
        let (ng, heads) = (en.ngram, en.heads);
        let mut rows = Vec::with_capacity(n * en.cols());
        for g in grams.chunks_exact(ng).take(n) {
            let mut rolling = g[0].wrapping_mul(el.mult[0]);
            for i in 1..ng {
                rolling ^= g[i].wrapping_mul(el.mult[i]);
                for hd in 0..heads {
                    let c = (i - 1) * heads + hd;
                    rows.push(rolling % el.primes[c] + el.offsets[c]);
                }
            }
        }
        rows
    }

    /// V4.1's Engram: each row's table rows through `engram_kv` into a key per stream and
    /// one value; each stream adds the value gated by its normalized match with its key.
    fn engram(&self, en: &Engram, el: &EngramLayer, h: &mut [f32], rows: &[u64], n: usize) {
        let (d, hc) = (self.d, self.hc);
        let ew = en.cols() * en.dim;
        let mut emb = vec![0f32; n * ew];
        en.gather(rows, &mut emb);
        let kw = (hc + 1) * d;
        let mut kv = vec![0f32; n * kw];
        mm(&el.kv, &emb, &mut kv, kw, ew, n);
        drop(emb);
        let (eps, df) = (self.eps, d as f32);
        h.par_chunks_mut(hc * d)
            .zip(kv.par_chunks(kw))
            .for_each(|(hr, kr)| {
                let value = &kr[hc * d..];
                for s in 0..hc {
                    let hs = &mut hr[s * d..(s + 1) * d];
                    let ks = &kr[s * d..(s + 1) * d];
                    let gw = &el.gate[s * d..(s + 1) * d];
                    let (mut dt, mut hh, mut kk) = (0f32, 0f32, 0f32);
                    for ((a, g), b) in hs.iter().zip(gw).zip(ks) {
                        dt += a * g * b;
                        hh += a * a;
                        kk += b * b;
                    }
                    let dot = dt / ((hh / df + eps).sqrt() * (kk / df + eps).sqrt() * df.sqrt());
                    let gate = sigmoid(dot.abs().max(1e-6).sqrt().copysign(dot));
                    hs.iter_mut().zip(value).for_each(|(a, v)| *a += gate * v);
                }
            });
    }

    fn hc_pre(&self, m: &Hc, h: &[f32], n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        hc_pre(
            m,
            h,
            n,
            self.d,
            self.hc,
            self.eps,
            self.hc_eps,
            self.sinkhorn,
        )
    }

    /// Feed the chunk's rows to a compressor, appending an entry (normed, RoPE'd at its
    /// group's first position) for every group they complete. Returns those entries
    /// before RoPE (`[new groups][dim]`: V4.1 makes its index keys from them).
    fn compress(
        &self,
        c: &Comp,
        st: &mut CompState,
        x: &[f32],
        n: usize,
        pos0: usize,
        inv: &[f64],
    ) -> Vec<f32> {
        let (cw, dim, ratio) = (c.width(), c.dim, c.ratio);
        let mut kv = vec![0f32; n * cw];
        mm(&c.kv, x, &mut kv, cw, self.d, n);
        // No gate (a group of one): every score 0, the one weight exactly 1.
        let mut sc = vec![0f32; n * cw];
        if let Some(g) = &c.gate {
            mm(g, x, &mut sc, cw, self.d, n);
        }
        let rw = 2 * cw;
        let mut lat = Vec::new();
        for r in 0..n {
            let p = pos0 + r;
            let j = p % ratio;
            st.cur.extend_from_slice(&kv[r * cw..(r + 1) * cw]);
            st.cur.extend(
                sc[r * cw..(r + 1) * cw]
                    .iter()
                    .zip(&c.ape[j * cw..(j + 1) * cw])
                    .map(|(a, b)| a + b),
            );
            if !(p + 1).is_multiple_of(ratio) {
                continue;
            }
            // Per channel: the previous group's first half (overlap), then this group's
            // second half (overlap) or its only half.
            let off = if c.overlap { dim } else { 0 };
            let n_prev = if c.overlap { st.prev.len() / rw } else { 0 };
            let mut ent = vec![0f32; dim];
            let mut zs: Vec<(f32, f32)> = Vec::with_capacity(n_prev + ratio);
            for (ch, e) in ent.iter_mut().enumerate() {
                zs.clear();
                zs.extend((0..n_prev).map(|j| (st.prev[j * rw + ch], st.prev[j * rw + cw + ch])));
                zs.extend(
                    (0..ratio).map(|j| (st.cur[j * rw + off + ch], st.cur[j * rw + cw + off + ch])),
                );
                let mx = zs.iter().map(|z| z.1).fold(f32::NEG_INFINITY, f32::max);
                let (mut num, mut den) = (0f32, 0f32);
                for &(v, s) in &zs {
                    let wgt = (s - mx).exp();
                    num += wgt * v;
                    den += wgt;
                }
                *e = num / den;
            }
            rms_w(&mut ent, &c.norm, self.eps);
            lat.extend_from_slice(&ent);
            rope_tail(&mut ent, inv, p + 1 - ratio, false);
            st.out.extend_from_slice(&ent);
            if c.overlap {
                st.prev = std::mem::take(&mut st.cur);
            } else {
                st.cur.clear();
            }
        }
        lat
    }

    /// The indexer's picks: per row, the compressed entries it attends (`None` = every
    /// visible one), scored against `keys` (`[groups][ix_dim]`, entries of `ratio`).
    /// V4.1's candidate layer leaves each row's mask in `cands`; the index layers after
    /// it score only inside the mask.
    #[allow(clippy::too_many_arguments)]
    fn index_select(
        &self,
        li: usize,
        ix: &Indexer,
        keys: &[f32],
        x: &[f32],
        qr: &[f32],
        n: usize,
        pos0: usize,
        ratio: usize,
        inv: &[f64],
        cands: &mut Option<Vec<Option<Vec<bool>>>>,
    ) -> Vec<Option<Vec<usize>>> {
        let top = self.ix_top;
        let cand = self.cand.filter(|c| c.layer == li);
        let masks = match self.cand {
            Some(c) if c.layer < li => cands.as_ref(),
            _ => None,
        };
        if cand.is_none() && masks.is_none() && (pos0 + n) / ratio <= top {
            return vec![None; n];
        }
        let (ih, idim) = (self.ix_heads, self.ix_dim);
        let mut iq = vec![0f32; n * ih * idim];
        mm(&ix.wq_b, qr, &mut iq, ih * idim, self.q_lora, n);
        iq.par_chunks_mut(idim)
            .enumerate()
            .for_each(|(i, q)| rope_tail(q, inv, pos0 + i / ih, false));
        let mut wt = vec![0f32; n * ih];
        mm(&ix.proj, x, &mut wt, ih, self.d, n);
        let ws = 1.0 / ((idim * ih) as f32).sqrt();
        let res: Vec<Picks> = iq
            .par_chunks(ih * idim)
            .enumerate()
            .map(|(r, q)| {
                let visible = (pos0 + r + 1) / ratio;
                let mask = masks.and_then(|m| m[r].as_ref());
                if cand.is_none() && mask.is_none() && visible <= top {
                    return (None, None);
                }
                let w = &wt[r * ih..(r + 1) * ih];
                let scores: Vec<f32> = (0..visible)
                    .map(|g| {
                        if mask.is_some_and(|m| !m.get(g).copied().unwrap_or(false)) {
                            return f32::NEG_INFINITY;
                        }
                        let kg = &keys[g * idim..(g + 1) * idim];
                        q.chunks(idim)
                            .zip(w)
                            .map(|(qh, wh)| wh * ws * dot(qh, kg).max(0.0))
                            .sum()
                    })
                    .collect();
                let cmask = cand.and_then(|c| candidate_mask(&scores, c.blocks, c.block));
                if mask.is_none() && visible <= top {
                    return (None, cmask);
                }
                let mut picks = top_groups(&scores, top.min(visible));
                picks.retain(|&g| scores[g] > f32::NEG_INFINITY);
                (Some(picks), cmask)
            })
            .collect();
        if cand.is_some() {
            *cands = Some(res.iter().map(|r| r.1.clone()).collect());
        }
        res.into_iter().map(|r| r.0).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        li: usize,
        a: &Attn,
        states: &mut [LayerState],
        x: &[f32],
        n: usize,
        pos0: usize,
        sh: &mut Shared,
    ) -> Vec<f32> {
        let (d, nh, hd, ql, win) = (self.d, self.n_heads, self.hd, self.q_lora, self.win);
        let eps = self.eps;
        let ratio = a.ratio;
        let inv: &[f64] = if ratio > 0 {
            &self.inv_comp
        } else {
            &self.inv_plain
        };
        let mut qr = vec![0f32; n * ql];
        mm(&a.q_a, x, &mut qr, ql, d, n);
        qr.par_chunks_mut(ql)
            .for_each(|r| rms_w(r, &a.q_a_norm, eps));
        let mut q = vec![0f32; n * nh * hd];
        mm(&a.q_b, &qr, &mut q, nh * hd, ql, n);
        let q_norm = !self.v41;
        q.par_chunks_mut(hd).enumerate().for_each(|(i, qh)| {
            if q_norm {
                let ss = qh.iter().map(|v| v * v).sum::<f32>() / hd as f32;
                let s = 1.0 / (ss + eps).sqrt();
                qh.iter_mut().for_each(|v| *v *= s);
            }
            rope_tail(qh, inv, pos0 + i / nh, false);
        });
        let mut kv = vec![0f32; n * hd];
        mm(&a.kv, x, &mut kv, hd, d, n);
        kv.par_chunks_mut(hd).enumerate().for_each(|(r, v)| {
            rms_w(v, &a.kv_norm, eps);
            rope_tail(v, inv, pos0 + r, false);
        });
        // This layer's own compressor; V4.1's index keys from its new entries.
        let lat = match &a.comp {
            Some(c) => self.compress(c, &mut states[li].comp, x, n, pos0, inv),
            None => Vec::new(),
        };
        if let Some(ix) = &a.indexer {
            if let Some(c) = &ix.comp {
                self.compress(c, &mut states[li].ix, x, n, pos0, inv);
            }
            if let Some((wk, kn)) = &ix.wk {
                let (ng, idim) = (lat.len() / hd, self.ix_dim);
                let g0 = states[li].comp.out.len() / hd - ng;
                let mut kk = vec![0f32; ng * idim];
                mm(wk, &lat, &mut kk, idim, hd, ng);
                for (j, kr) in kk.chunks_mut(idim).enumerate() {
                    rms_w(kr, kn, eps);
                    rope_tail(kr, inv, (g0 + j) * ratio, false);
                }
                states[li].ix.out.extend_from_slice(&kk);
            }
            let src = self.key_src[li].expect("checked at load");
            let picks = self.index_select(
                li,
                ix,
                &states[src].ix.out,
                x,
                &qr,
                n,
                pos0,
                ratio,
                inv,
                &mut sh.cands,
            );
            sh.picks[li] = Some(picks);
        }
        drop(qr);
        // The window's keys: the positions before the chunk a row can still see, then
        // the chunk's own.
        let base = pos0.saturating_sub(win - 1);
        let mut wk = Vec::with_capacity((pos0 + n - base) * hd);
        let ring = &states[li].ring;
        for p in base..pos0 {
            let s = p % win;
            wk.extend_from_slice(&ring[s * hd..(s + 1) * hd]);
        }
        wk.extend_from_slice(&kv);
        let comp: &[f32] = self.kv_src[li].map_or(&[], |s| &states[s].comp.out);
        let picks = self.pick_src[li].and_then(|s| sh.picks[s].as_ref());
        let scale = 1.0 / (hd as f32).sqrt();
        let mut o = vec![0f32; n * nh * hd];
        o.par_chunks_mut(hd).enumerate().for_each(|(i, out)| {
            let (r, h) = (i / nh, i % nh);
            let p = pos0 + r;
            let qv = &q[i * hd..(i + 1) * hd];
            let lo = (p + 1).saturating_sub(win);
            let mut keys: Vec<&[f32]> = (lo..=p)
                .map(|t| &wk[(t - base) * hd..(t - base + 1) * hd])
                .collect();
            if let Some(visible) = (p + 1).checked_div(ratio) {
                let entry = |g: usize| &comp[g * hd..(g + 1) * hd];
                match picks.and_then(|v| v[r].as_ref()) {
                    Some(gs) => keys.extend(gs.iter().map(|&g| entry(g))),
                    None => keys.extend((0..visible).map(entry)),
                }
            }
            let sc: Vec<f32> = keys.iter().map(|kj| dot(qv, kj) * scale).collect();
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            out.fill(0.0);
            let mut den = (a.sinks[h] - mx).exp();
            for (kj, &s) in keys.iter().zip(&sc) {
                let wgt = (s - mx).exp();
                den += wgt;
                out.iter_mut().zip(*kj).for_each(|(o, v)| *o += wgt * v);
            }
            let inv_den = 1.0 / den;
            out.iter_mut().for_each(|v| *v *= inv_den);
            rope_tail(out, inv, p, true);
        });
        drop(q);
        let ring = &mut states[li].ring;
        for p in (pos0 + n).saturating_sub(win).max(pos0)..pos0 + n {
            let s = p % win;
            ring[s * hd..(s + 1) * hd].copy_from_slice(&kv[(p - pos0) * hd..(p - pos0 + 1) * hd]);
        }
        // Grouped output: group g's heads through its own low-rank map, then o_b.
        let (g, ol) = (self.o_groups, self.o_lora);
        let in_g = nh * hd / g;
        let mut z = vec![0f32; n * g * ol];
        let mut xg = vec![0f32; n * in_g];
        let mut zg = vec![0f32; n * ol];
        for (gi, oa) in a.o_a.iter().enumerate().take(g) {
            for r in 0..n {
                let src = r * nh * hd + gi * in_g;
                xg[r * in_g..(r + 1) * in_g].copy_from_slice(&o[src..src + in_g]);
            }
            mm(oa, &xg, &mut zg, ol, in_g, n);
            for r in 0..n {
                let dst = r * g * ol + gi * ol;
                z[dst..dst + ol].copy_from_slice(&zg[r * ol..(r + 1) * ol]);
            }
        }
        let mut y = vec![0f32; n * d];
        mm(&a.o_b, &z, &mut y, d, g * ol, n);
        y
    }

    fn moe(&self, li: usize, m: &Moe, x: &[f32], ids: &[i32], n: usize) -> Vec<f32> {
        let d = self.d;
        let ne = m.gate.len();
        let mut lg = vec![0f32; n * ne];
        mm(&m.router, x, &mut lg, ne, d, n);
        let mut rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        for r in 0..n {
            let z = &lg[r * ne..(r + 1) * ne];
            let sc: Vec<f32> = match self.gating {
                Gating::SqrtSoftplus => z.iter().map(|&v| softplus(v).sqrt()).collect(),
                Gating::Sigmoid => z.iter().map(|&v| sigmoid(v)).collect(),
                Gating::Softmax => {
                    let mx = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f32> = z.iter().map(|v| (v - mx).exp()).collect();
                    let s: f32 = e.iter().sum();
                    e.iter().map(|v| v / s).collect()
                }
            };
            let hashed = match &m.route {
                Route::Hash { table, width } => {
                    let id = ids[r].max(0) as usize;
                    table
                        .get(id * width..(id + 1) * width)
                        .map(|v| v.iter().map(|&e| e as usize).collect::<Vec<_>>())
                }
                Route::Bias(_) => None,
            };
            let idx = hashed.unwrap_or_else(|| {
                let choice: Vec<f32> = match &m.route {
                    Route::Bias(b) => sc.iter().zip(b).map(|(a, b)| a + b).collect(),
                    Route::Hash { .. } => sc.clone(),
                };
                let mut idx: Vec<usize> = (0..ne).collect();
                idx.sort_by(|&a, &b| choice[b].total_cmp(&choice[a]).then(a.cmp(&b)));
                idx.truncate(self.top_k.min(ne));
                idx
            });
            let t: f32 = if self.w_norm {
                idx.iter().map(|&e| sc[e]).sum()
            } else {
                1.0
            };
            for e in idx {
                rows[e].push((r, sc[e] / t * self.w_scale));
            }
        }
        let mut out = vec![0f32; n * d];
        crate::accel::set_n_gpu_layers(self.gpu_experts);
        crate::accel::set_current_layer_idx(li as u32);
        crate::gen_arch::run_routed(
            &rows,
            x,
            d,
            m.d_ff,
            false,
            &|e| (&m.gate[e], Some(&m.up[e]), &m.down[e]),
            &|_, g, u, a| {
                let lim = m.lim;
                a.iter_mut().zip(g.iter().zip(u)).for_each(|(a, (gv, uv))| {
                    *a = crate::qwen4_arch::silu(gv.min(lim)) * uv.clamp(-lim, lim)
                })
            },
            &|_| 1.0,
            &mut out,
        );
        crate::accel::set_n_gpu_layers(self.gpu_dense);
        if let Some((g, u, dn, ff)) = &m.shared {
            let y = swiglu_clamped(g, u, dn, x, n, d, *ff, m.lim_sh);
            out.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
        }
        out
    }
}

impl SeqModel for DeepSeekV4Model {
    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn new_state(&self) -> Box<dyn Any + Send> {
        Box::new(DeepSeekV4Model::new_state(self))
    }

    fn forward(&self, ids: &[i32], state: &mut (dyn Any + Send), logits: &mut [f32]) {
        let st = state
            .downcast_mut::<DeepSeekV4State>()
            .expect("DeepSeekV4Model::forward: state is not a DeepSeekV4State");
        self.forward_tokens(ids, st, logits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No YaRN: the plain RoPE frequencies; YaRN with a ramp entirely past the table:
    /// every frequency divided by the factor.
    #[test]
    fn rope_inv_freq_matches_its_formula() {
        let f = rope_inv_freq(8, 10000.0, None);
        for (i, v) in f.iter().enumerate() {
            let want = 1.0 / 10000f64.powf(2.0 * i as f64 / 8.0);
            assert!((v - want).abs() < 1e-15);
        }
        // orig tiny: correction dims are negative, low = high = 0 -> ramp 1 everywhere
        // past index 0, smooth 0: f / factor.
        let y = Yarn {
            factor: 4.0,
            orig: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        };
        let g = rope_inv_freq(8, 10000.0, Some(&y));
        for (i, (a, b)) in g.iter().zip(&f).enumerate().skip(1) {
            assert!((a - b / 4.0).abs() < 1e-15, "{i}: {a} vs {b}");
        }
    }

    /// The inverse rotation undoes the forward one, and pairs are interleaved.
    #[test]
    fn rope_tail_inverse_round_trips_interleaved_pairs() {
        let inv = rope_inv_freq(4, 10000.0, None);
        let x0 = vec![9.0f32, 1.0, 0.0, 0.0, 1.0];
        let mut x = x0.clone();
        rope_tail(&mut x, &inv, 7, false);
        assert_eq!(x[0], 9.0, "dims before the tail are untouched");
        // Pair (1, 2) = (1, 0) at angle 7 * inv[0] = 7: (cos 7, sin 7).
        assert!((x[1] - 7f32.cos()).abs() < 1e-6 && (x[2] - 7f32.sin()).abs() < 1e-6);
        rope_tail(&mut x, &inv, 7, true);
        for (a, b) in x.iter().zip(&x0) {
            assert!((a - b).abs() < 1e-6, "{x:?}");
        }
    }

    #[test]
    fn top_groups_keeps_the_best_and_ties_to_the_lower() {
        assert_eq!(top_groups(&[1.0, 3.0, 3.0, 2.0, 0.0], 2), vec![1, 2]);
        assert_eq!(top_groups(&[5.0, 1.0, 5.0, 5.0], 2), vec![0, 2]);
        assert_eq!(top_groups(&[1.0, 2.0], 5), vec![0, 1]);
    }

    /// Blocks of 2 over 7 scores: block 3 (the newest, one entry) is always kept, then the
    /// best other block by its best entry; every block fits in 4.
    #[test]
    fn candidate_mask_pins_the_newest_block() {
        let s = [0.1, 0.9, 0.5, 0.2, 0.3, 0.3, -1.0];
        let m = candidate_mask(&s, 2, 2).unwrap();
        assert_eq!(m, vec![true, true, false, false, false, false, true]);
        // Ties between blocks 1 and 2 (0.5 each) go to the lower.
        let s = [0.1, 0.0, 0.5, 0.2, 0.5, 0.3, -1.0];
        let m = candidate_mask(&s, 2, 2).unwrap();
        assert_eq!(m, vec![false, false, true, true, false, false, true]);
        assert!(candidate_mask(&s, 4, 2).is_none());
    }

    /// DeepSeek's `NgramHashState`, by hand: look-back ids times the multipliers, XORed in
    /// one at a time, each n-gram size's heads taking it modulo their bucket count.
    #[test]
    fn engram_rows_hash_like_deepseek() {
        let en = Engram {
            table: EngramTable::Tensor(Tensor::from_vec_f32("t", vec![32, 1], vec![0.0; 32])),
            dim: 32,
            ngram: 3,
            heads: 2,
            token_map: (0..10).map(|t| t * 3 + 1).collect(),
            pad: 2,
        };
        let el = EngramLayer {
            mult: vec![7, 11, 13],
            primes: vec![5, 7, 11, 13],
            offsets: vec![0, 5, 12, 23],
            kv: Tensor::from_vec_f32("kv", vec![1, 1], vec![0.0]),
            gate: Vec::new(),
        };
        let m = DeepSeekV4Model::engram_grams_of(&en, &[4, 9], &[]);
        // Position 0: (13, pad, pad); position 1: (28, 13, pad).
        assert_eq!(m, vec![13, 2, 2, 28, 13, 2]);
        let rows = DeepSeekV4Model::engram_rows(&en, &el, &m, 2);
        let want = |g: [u64; 3]| {
            let r2 = (g[0] * 7) ^ (g[1] * 11);
            let r3 = r2 ^ (g[2] * 13);
            vec![r2 % 5, r2 % 7 + 5, r3 % 11 + 12, r3 % 13 + 23]
        };
        let mut all = want([13, 2, 2]);
        all.extend(want([28, 13, 2]));
        assert_eq!(rows, all);
        // With history: the chunk after one token sees it as its first look-back.
        let m = DeepSeekV4Model::engram_grams_of(&en, &[9], &[13]);
        assert_eq!(m, vec![28, 13, 2]);
    }
}
