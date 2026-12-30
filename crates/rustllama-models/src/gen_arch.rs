//! Generic per-layer transformer forward ([`GenModel`]) for architectures whose layers
//! differ in ways the [`crate::llama_arch::LlamaModel`] fast paths do not carry:
//!
//! - per-layer RoPE / NoPE (Flint's `rope_pattern`, Llama 4's NoPE every 4th layer);
//! - sliding-window vs. full attention by a per-layer mask (Flint), chunked attention
//!   (Llama 4's 8192-token chunks on its RoPE layers);
//! - learned per-head attention SINKS (an extra logit in the softmax denominator);
//! - sandwich norms (a norm on the attention and FFN outputs before the residual add —
//!   Ouro, Gemma 2/3);
//! - LOOPED schedules: Ouro runs its whole layer stack `num_loops` times, each pass with
//!   its OWN K/V (one virtual layer per (pass, layer)) and the final norm applied after
//!   every pass;
//! - dense layers ahead of MoE layers, MoE routers that pick by `sigmoid + bias` (Flint)
//!   or scale the expert INPUT by the router score (Llama 4), shared experts;
//! - the Gemma family (`gemma`, `gemma2`, `gemma3`, `gemma4`): GeGLU, the embedding
//!   scaled by `bf16(sqrt(d_model))`, a local (sliding, theta 1e4) and a global RoPE
//!   table, Gemma 2's attention / final logit soft-caps and Gemma 1-3's
//!   `query_pre_attn_scalar`. Gemma 4 adds per-layer head widths (256 sliding / 512
//!   full), "proportional" RoPE on the full layers (the GGUF's `rope_freqs` table: 64
//!   rotating frequencies, the rest 1e30 — still), a weightless V norm, V = the raw K
//!   projection where a full layer has no `attn_v`, K/V SHARED by the last
//!   `shared_kv_layers` layers (each reads the last earlier layer of its own type), the
//!   per-layer input embeddings (PLE) of E2B / E4B, a per-layer `layer_output_scale` on
//!   the whole residual, and the 26B-A4B's dense + routed FFN. Gemma 3n carries FOUR
//!   residual streams (AltUp: a router-weighted mix of all four goes into each layer,
//!   whose output is propagated back to every stream — the PLE block adds to streams
//!   1..3 only), a low-rank LAuReL branch beside attention, a Gaussian top-k (keep
//!   what lies above `mean + 1.645 std`) on the gate of its first ten FFNs, and Gemma
//!   4's K/V sharing / PLE / V norm. The GGUF norms of Gemma 1-3 already hold `1 + w`
//!   and Gemma 3n / 4 store `w` for an `x * w` norm, so every norm here is the plain
//!   `x * w`.
//!
//! Host-first and deliberately plain: every projection goes through the same matvec
//! dispatch the main forward uses ([`matvec_tensor_dispatch`] /
//! [`matvec_tensor_batched_dispatch`]), so the GPU tiers (CUDA MMVQ / GEMMs, SYCL,
//! Metal) take the weights wherever they are enabled, under a layer cutoff sized to free
//! VRAM at load; norms, RoPE and attention run on the host over an f16 K/V cache. One
//! code path serves prefill (a chunk of rows) and decode (one row). The engine drives it
//! through [`SeqModel`], like the canonical Mamba forward. On CUDA, a model whose layers
//! are all plain dense ones that fit the GPU runs DEVICE-RESIDENT instead (`dev`: the
//! residual, K/V and attention on the GPU, a decode step one captured graph).
//!
//! `RUSTLLAMA_GEN_FORWARD=1` routes any plain dense GQA model (Qwen3, Llama, ...)
//! through this forward too — the check that it computes what the main path does.

use std::any::Any;

use half::f16;
use rayon::prelude::*;
use rustllama_gguf::{Gguf, MetadataValue};
use rustllama_kernels_cpu as k;
use rustllama_tensor::Tensor;

use crate::llama_arch::{
    load_norm, load_optional_norm, load_weight, matvec_tensor_batched_dispatch,
    matvec_tensor_dispatch, LlamaLoadError, QkUnpermuteScope,
};
use crate::llama_config::ConfigError;

mod blocks;
/// The CUDA device-resident form of [`GenModel`]'s forward.
mod dev;

/// A sequence model that brings its own forward + per-request state, driven by the
/// engine's generation loop in place of the transformer backend (its `LlamaModel` slot
/// holds a shell). Implemented by the canonical Mamba scan and by [`GenModel`].
pub trait SeqModel: Send + Sync {
    /// Logit count of [`Self::forward`].
    fn vocab_size(&self) -> usize;
    /// A fresh per-request state (recurrent state / K/V cache), empty.
    fn new_state(&self) -> Box<dyn Any + Send>;
    /// Run `ids` at the positions following everything `state` has seen, appending to
    /// it, and write the LAST token's next-token logits into `logits`.
    fn forward(&self, ids: &[i32], state: &mut (dyn Any + Send), logits: &mut [f32]);
    /// Drop every position of `state` from `len` on, so the next [`Self::forward`] runs
    /// at position `len` — how a request reuses the prefix it shares with the previous
    /// one. False (`state` unchanged) where the state cannot go back: a recurrent state
    /// (it holds only its last position's summary), a ring cache that no longer has the
    /// window `len` needs.
    fn truncate(&self, _state: &mut (dyn Any + Send), _len: usize) -> bool {
        false
    }
    /// Whether [`Self::checkpoint`] takes checkpoints: a model whose state cannot be cut
    /// back ([`Self::truncate`]) but can be copied at a position and put back there. The
    /// engine then takes one at the end of each prompt — the next turn of a chat shares
    /// the prompt, not the reply as it was generated.
    fn checkpoints(&self) -> bool {
        false
    }
    /// A copy of what [`Self::restore`] needs to put a state that has run more tokens back
    /// to where `state` is now (a recurrent model: its recurrent state, not the K/V rows
    /// it can drop). `None` where the model takes none.
    fn checkpoint(&self, _state: &(dyn Any + Send)) -> Option<Box<dyn Any + Send>> {
        None
    }
    /// Put `state` back to `ckpt`, taken from this sequence after fewer (or as many)
    /// tokens than `state` has run, those tokens its first ones. False (`state`
    /// unchanged) where it cannot.
    fn restore(&self, _state: &mut (dyn Any + Send), _ckpt: &(dyn Any + Send)) -> bool {
        false
    }
    /// The model's own placement over several GPUs, which the engine installs at load
    /// ([`crate::accel::set_multi_gpu_plan`]); `None` = no plan (one GPU at most).
    fn device_plan(&self) -> Option<std::sync::Arc<crate::accel::MultiGpuPlan>> {
        None
    }
}

/// Prefill rows per pass. A windowed layer's K/V ring holds `window + PREFILL_ROWS`
/// positions, so a chunk's later rows never overwrite keys its earlier rows still see.
pub(crate) const PREFILL_ROWS: usize = 512;

/// FFN activation of the gated MLP (`act(gate) * up`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    /// SwiGLU.
    Silu,
    /// GeGLU with the tanh approximation of GELU (Gemma).
    GeluTanh,
}

/// How a MoE layer's router turns logits into (expert, weight) picks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Router {
    /// Softmax over every expert, the top-k by probability; renormalized over the picks
    /// when `norm`.
    Softmax { norm: bool },
    /// Sigmoid scores; picked by score + the selection bias; weight = the score,
    /// divided by the picks' sum when `norm` (Flint, DeepSeek-V3-style).
    Sigmoid { norm: bool },
    /// Llama 4: the top-k by raw logit, `sigmoid(logit)` multiplies the expert's INPUT
    /// (its output is summed unweighted).
    SigmoidScalesInput,
}

/// A gated MLP `down(act(gate x) * up x)`.
pub struct GenMlp {
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    d_ff: usize,
}

/// A MoE FFN: routed experts (per-expert views of the stacked tensors) + optional
/// shared expert added unweighted.
pub struct GenMoe {
    router: Tensor,
    bias: Option<Vec<f32>>,
    gate: Vec<Tensor>,
    up: Vec<Tensor>,
    down: Vec<Tensor>,
    d_ff: usize,
    top_k: usize,
    kind: Router,
    scale: f32,
    shared: Option<GenMlp>,
}

/// Gemma 4 26B-A4B's FFN: a dense GeGLU branch plus 128 routed experts, each with its
/// own norms, summed and normed again by the layer's `post_ffw_norm`.
pub struct Gemma4Moe {
    dense: GenMlp,
    /// `post_ffw_norm_1` — the dense branch's output norm.
    post_dense: Vec<f32>,
    /// Router `[n_exp, d]` (F32) over `rms_noweight(r) * router_scale * d^-1/2`.
    router: Tensor,
    router_scale: Vec<f32>,
    /// Multiplies each pick's (renormalized) softmax weight.
    expert_scale: Vec<f32>,
    /// `pre_ffw_norm_2` — the experts' input norm (of the residual).
    pre_norm: Vec<f32>,
    /// `post_ffw_norm_2` — the expert sum's norm.
    post_experts: Vec<f32>,
    /// Per expert: gate rows `0..d_ff` then up rows `d_ff..2 d_ff`, `[2 d_ff, d]`.
    gate_up: Vec<Tensor>,
    down: Vec<Tensor>,
    d_ff: usize,
    top_k: usize,
}

// One value a layer: the variants' sizes do not matter.
#[allow(clippy::large_enum_variant)]
pub enum GenFfn {
    Dense(GenMlp),
    Moe(GenMoe),
    Gemma4Moe(Box<Gemma4Moe>),
}

/// A layer's per-layer-input (PLE) block (Gemma 4 E2B / E4B): after the FFN residual,
/// `h += post_norm(proj(gelu(inp_gate h) * ple_layer))`.
pub struct PleLayer {
    inp_gate: Tensor,
    proj: Tensor,
    post_norm: Vec<f32>,
}

/// The model-level PLE inputs: each token's `dim`-wide input for every layer, from
/// `per_layer_token_embd[id] * sqrt(dim)` and the scaled embedding projected by
/// `per_layer_model_proj * d^-1/2` and normed per layer, averaged (`* 2^-1/2`).
pub struct PleInput {
    tok: Option<Tensor>,
    proj: Tensor,
    norm: Vec<f32>,
    dim: usize,
}

/// One Gemma 3n layer's AltUp: a `tanh` router over `rmsnorm(stream 0) / d` picks the
/// coefficients that mix the streams before the layer (`predict`, `[n_in * n_in][n_in]`)
/// and that propagate its output back to each stream after it (`correct`,
/// `[n_in][n_in]`, plus one).
pub struct AltUpLayer {
    /// `[n_in][d]`, row-major (host: four rows).
    router: Vec<f32>,
    router_norm: Vec<f32>,
    predict: Vec<f32>,
    correct: Vec<f32>,
    /// Scales the corrected active stream into the PLE gate.
    correct_scale: Vec<f32>,
    n_in: usize,
}

/// Gemma 3n's LAuReL (learned augmented residual): `x + norm(r(l(x)))`, rank 64.
pub struct Laurel {
    l: Tensor,
    r: Tensor,
    post_norm: Vec<f32>,
    rank: usize,
}

/// Gemma 3n's model-level AltUp projections: stream `i > 0` starts as `proj[i-1]` of
/// the embedding and leaves through `unembd[i-1]`, each rescaled to stream 0's RMS.
pub struct AltUpModel {
    proj: Vec<Tensor>,
    unembd: Vec<Tensor>,
}

/// One physical layer.
pub struct GenLayer {
    attn_norm: Vec<f32>,
    wq: Tensor,
    /// `None` on a layer that reads another's K/V (Gemma 4's shared layers).
    wk: Option<Tensor>,
    /// `None` also where V is the raw K projection (Gemma 4's full layers).
    wv: Option<Tensor>,
    wo: Tensor,
    /// Head width (Gemma 4: 256 on sliding layers, 512 on full ones).
    hd: usize,
    /// Computes and stores its own K/V; `false` = reads its K/V slot's owner's.
    writes_kv: bool,
    /// Weightless per-head RMSNorm of V (Gemma 3n / 4).
    v_norm: bool,
    /// Multiplies the whole residual after the layer (Gemma 4 `layer_output_scale`).
    out_scale: Option<f32>,
    ple: Option<PleLayer>,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    n_heads: usize,
    n_kv: usize,
    /// Per-head weighted RMSNorm of q / k before RoPE (Qwen3, Flint, Gemma 3).
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    /// Weightless per-head RMSNorm of q and k AFTER RoPE (Llama 4 Scout's RoPE layers).
    qk_l2: bool,
    /// Index into [`GenModel::rope_tables`]; `None` = NoPE.
    rope: Option<usize>,
    /// Sliding window in keys, the current token included.
    window: Option<usize>,
    /// Chunked attention: a query sees only keys of its own `chunk`-aligned block.
    chunk: Option<usize>,
    /// Learned per-head sink logits.
    sinks: Option<Vec<f32>>,
    /// Llama 4 NoPE-layer query temperature `(attn_scale, floor_scale)`:
    /// `q *= 1 + attn_scale·ln(1 + floor((pos + 1) / floor_scale))`.
    nope_temp: Option<(f32, f32)>,
    post_attn_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Option<Vec<f32>>,
    ffn: GenFfn,
    /// Gemma 3n: the Gaussian top-k cutoff in standard deviations above the mean of
    /// each row's gate projection (`Phi^-1(0.95)`), on the layers that have one.
    sparsity: Option<f32>,
    altup: Option<AltUpLayer>,
    laurel: Option<Laurel>,
}

/// One step of the forward schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// Run physical layer `layer` with virtual K/V slot `kv`.
    Layer { layer: usize, kv: usize },
    /// RMSNorm the residual with the output norm (Ouro, between passes).
    Norm,
}

pub struct GenModel {
    pub arch: String,
    pub d_model: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub ctx_train: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    eps: f32,
    token_embd: Tensor,
    embd_scale: Option<f32>,
    output: Tensor,
    output_norm: Vec<f32>,
    layers: Vec<GenLayer>,
    steps: Vec<Step>,
    /// The K/V-sharing TAIL: the first step of the unbroken run of layers at the end that
    /// write no K/V (Gemma 3n / 4's last `shared_kv_layers`). Past it a row's states reach
    /// nothing but that row's own output — no K/V a later position reads — so a prefill
    /// chunk runs the tail for its last row alone, and not at all where no logits are
    /// wanted (`RUSTLLAMA_GEN_SHARED_TAIL=0`: every row through every layer).
    tail_from: Option<usize>,
    n_kv_slots: usize,
    rope_tables: Vec<Vec<f32>>,
    attn_scale: f32,
    attn_softcap: Option<f32>,
    final_softcap: Option<f32>,
    act: Act,
    ple: Option<PleInput>,
    altup: Option<AltUpModel>,
    /// Per K/V slot: (row width, ring size of a windowed layer).
    slots: Vec<(usize, Option<usize>)>,
    /// Layers below this index run their matvecs on the GPU (see [`Self::plan_gpu`]).
    gpu_layers: u32,
    head_on_gpu: bool,
    /// The CUDA device-resident forward's weights and scratch ([`dev`]), decided at the
    /// first forward: `None` where it does not apply.
    dev: std::sync::OnceLock<Option<dev::GenDev>>,
    /// What the device-block path needs ([`blocks`]), decided at its first use: `None`
    /// where a layer is outside its scope.
    blocks: std::sync::OnceLock<Option<blocks::BlockPlan>>,
    /// A BIDIRECTIONAL encoder (EmbeddingGemma, `gemma-embedding`): run only through
    /// [`Self::encode`], every query attending to the keys on both sides — a sliding
    /// layer's within its window, a full layer's all of them.
    encoder: bool,
}

/// One virtual layer's K/V: f16 rows of `n_kv * head_dim`, addressed by position — or,
/// on a windowed layer, by position modulo a ring of `window + PREFILL_ROWS` slots.
/// Each RoPE table's `(cos, sin)` rows for the positions of one forward call — `[n][2 ·
/// half]`, the interleaved slab [`k::rope_apply_cs`] rotates by — built on a table's first
/// use and shared by q and k and every layer on that table. The per-call kernel
/// (`rope_inplace_neox_invfreq`) recomputed a row's `half` sines and cosines for q and
/// again for k in every layer, one row at a time below [`PAR_MIN_ROWS`]: EmbeddingGemma
/// (head width 256) spent ~3 ms of a 27-token CPU encode there. The same expressions, so
/// the same bits.
struct RopeRows<'a> {
    tables: &'a [Vec<f32>],
    pos0: usize,
    n: usize,
    cs: Vec<std::sync::OnceLock<Vec<f32>>>,
}

impl<'a> RopeRows<'a> {
    fn new(tables: &'a [Vec<f32>], pos0: usize, n: usize) -> Self {
        RopeRows {
            tables,
            pos0,
            n,
            cs: (0..tables.len())
                .map(|_| std::sync::OnceLock::new())
                .collect(),
        }
    }

    /// Table `t`'s rows.
    fn rows(&self, t: usize) -> &[f32] {
        self.cs[t].get_or_init(|| {
            let inv = &self.tables[t];
            let half = inv.len();
            let mut v = vec![0f32; self.n * 2 * half];
            let fill = |(r, row): (usize, &mut [f32])| {
                let pos = (self.pos0 + r) as u32;
                for (i, &f) in inv.iter().enumerate() {
                    let p = pos as f32 * f;
                    row[2 * i] = p.cos();
                    row[2 * i + 1] = p.sin();
                }
            };
            if half > 0 {
                if self.n < PAR_MIN_ROWS {
                    v.chunks_exact_mut(2 * half).enumerate().for_each(fill);
                } else {
                    v.par_chunks_exact_mut(2 * half).enumerate().for_each(fill);
                }
            }
            v
        })
    }
}

struct KvStore {
    k: Vec<f16>,
    v: Vec<f16>,
    row: usize,
    ring: Option<usize>,
}

impl KvStore {
    #[inline]
    fn slot(&self, pos: usize) -> usize {
        self.ring.map_or(pos, |c| pos % c)
    }

    /// Room for every position `< end`.
    fn reserve(&mut self, end: usize) {
        let slots = self.ring.map_or(end, |c| c.min(end));
        let need = slots * self.row;
        if self.k.len() < need {
            self.k.resize(need, f16::ZERO);
            self.v.resize(need, f16::ZERO);
        }
    }

    /// The slice conversion picks F16C at run time (the same round-to-nearest-even bits);
    /// `f16::from_f32` a value is the software conversion unless the build targets F16C —
    /// ~2 ms of a 23-token EmbeddingGemma encode on the 10-core Broadwell.
    fn write(&mut self, pos: usize, k_row: &[f32], v_row: &[f32]) {
        use half::slice::HalfFloatSliceExt;
        let o = self.slot(pos) * self.row;
        self.k[o..o + self.row].convert_from_f32_slice(k_row);
        self.v[o..o + self.row].convert_from_f32_slice(v_row);
    }
}

/// Per-request state of a [`GenModel`]: one K/V store per virtual layer + the number of
/// positions already run.
pub struct GenState {
    kv: Vec<KvStore>,
    len: usize,
    /// The K/V on the CUDA device where the device-resident forward runs this request
    /// (`kv` stays empty then); `None` on the host path.
    dev: Option<crate::dev_seq::DevKv>,
    /// This sequence's identity for the device blocks' K/V mirrors ([`blocks`]), and how many
    /// leading positions those may hold for it: lowered by a truncation (the host may
    /// rewrite what follows), raised only when the device wrote every layer's rows.
    blk_tag: u64,
    blk_ok: usize,
}

impl GenState {
    /// Keep positions `< len` (see [`SeqModel::truncate`]). The device K/V holds every
    /// position; a host ring holds the last `window + PREFILL_ROWS`, so the window before
    /// `len` survives only where at most `PREFILL_ROWS` positions are dropped.
    fn truncate(&mut self, len: usize) -> bool {
        if len > self.len {
            return false;
        }
        if self.dev.is_none()
            && self.kv.iter().any(|s| s.ring.is_some())
            && self.len - len > PREFILL_ROWS
        {
            return false;
        }
        self.len = len;
        self.blk_ok = self.blk_ok.min(len);
        true
    }
}

// ---- metadata helpers ------------------------------------------------------------

pub(crate) fn md_u32(g: &Gguf, key: &str) -> Option<u32> {
    g.metadata_get(key).and_then(|v| v.as_u32())
}

pub(crate) fn md_f32(g: &Gguf, key: &str) -> Option<f32> {
    match g.metadata_get(key)? {
        MetadataValue::F32(v) => Some(*v),
        MetadataValue::F64(v) => Some(*v as f32),
        _ => None,
    }
}

pub(crate) fn md_bool(g: &Gguf, key: &str) -> Option<bool> {
    match g.metadata_get(key)? {
        MetadataValue::Bool(b) => Some(*b),
        _ => None,
    }
}

pub(crate) fn md_bool_array(g: &Gguf, key: &str) -> Option<Vec<bool>> {
    match g.metadata_get(key)? {
        MetadataValue::Array(items) => items
            .iter()
            .map(|v| match v {
                MetadataValue::Bool(b) => Some(*b),
                other => other.as_u32().map(|x| x != 0),
            })
            .collect(),
        _ => None,
    }
}

pub(crate) fn md_f32_array(g: &Gguf, key: &str) -> Option<Vec<f32>> {
    match g.metadata_get(key)? {
        MetadataValue::Array(items) => items
            .iter()
            .map(|v| match v {
                MetadataValue::F32(x) => Some(*x),
                MetadataValue::F64(x) => Some(*x as f32),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// A per-layer count stored either as one value or as an array (one per layer).
pub(crate) fn md_per_layer(g: &Gguf, key: &str, n_layers: usize) -> Option<Vec<usize>> {
    match g.metadata_get(key)? {
        MetadataValue::Array(items) => {
            let v: Option<Vec<usize>> = items
                .iter()
                .map(|x| x.as_u32().map(|u| u as usize))
                .collect();
            v.filter(|v| v.len() == n_layers)
        }
        other => other.as_u32().map(|u| vec![u as usize; n_layers]),
    }
}

pub(crate) fn missing(key: String) -> LlamaLoadError {
    LlamaLoadError::Config(ConfigError::Missing(Box::leak(key.into_boxed_str())))
}

/// A [`SeqModel`] the engine runs in place of the transformer backend, with what its
/// `LlamaModel` shell needs.
pub struct SeqLoaded {
    pub model: std::sync::Arc<dyn SeqModel>,
    pub arch: String,
    pub vocab: usize,
    pub ctx_train: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
}

/// The architecture of `gguf` when it runs as a [`SeqModel`] — Qwen4
/// ([`crate::qwen4_arch`]), GLM-5.3-Flash ([`crate::glm5next_arch`]), DeepSeek V4 / V4.1
/// ([`crate::dsv4_arch`]), Inkling ([`crate::inkling_arch`]) or a family of the generic
/// forward ([`detect`]).
pub fn seq_arch(gguf: &Gguf) -> Option<String> {
    if crate::qwen4_arch::detect(gguf)
        || crate::glm5next_arch::detect(gguf)
        || crate::dsv4_arch::detect(gguf)
        || crate::inkling_arch::detect(gguf)
    {
        return gguf.architecture().map(str::to_string);
    }
    detect(gguf)
}

/// Load `gguf` as the [`SeqModel`] [`seq_arch`] names.
pub fn load_seq_model(gguf: &Gguf) -> Result<SeqLoaded, LlamaLoadError> {
    load_seq_model_with_ple(gguf, None)
}

/// Load a sequence model with an optional external PLE GGUF.
/// Used for models like Strata's Compact Qwen4 that ship PLE separately.
pub fn load_seq_model_with_ple(
    gguf: &Gguf,
    ple_gguf: Option<&Gguf>,
) -> Result<SeqLoaded, LlamaLoadError> {
    load_seq_model_inner(gguf, ple_gguf, None)
}

/// Load with an external .strata container for Strata's Compact Qwen4 model.
/// When the GGUF export has placeholder expert tensors (256x1x256 shapes),
/// this provides the real MoE expert weights from Strata's proprietary binary format.
pub fn load_seq_model_with_ple_and_strata(
    gguf: &Gguf,
    ple_gguf: Option<&Gguf>,
    strata_path: Option<&std::path::Path>,
) -> Result<SeqLoaded, LlamaLoadError> {
    load_seq_model_inner(gguf, ple_gguf, strata_path)
}

fn load_seq_model_inner(
    gguf: &Gguf,
    ple_gguf: Option<&Gguf>,
    strata_path: Option<&std::path::Path>,
) -> Result<SeqLoaded, LlamaLoadError> {
    if crate::inkling_arch::detect(gguf) {
        let m = crate::inkling_arch::InklingModel::load(gguf)?;
        return Ok(SeqLoaded {
            arch: m.arch.clone(),
            vocab: m.vocab,
            ctx_train: m.ctx_train,
            bos_token_id: m.bos_token_id,
            eos_token_id: m.eos_token_id,
            model: std::sync::Arc::new(m),
        });
    }
    if crate::dsv4_arch::detect(gguf) {
        let m = crate::dsv4_arch::DeepSeekV4Model::load(gguf)?;
        return Ok(SeqLoaded {
            arch: m.arch.clone(),
            vocab: m.vocab,
            ctx_train: m.ctx_train,
            bos_token_id: m.bos_token_id,
            eos_token_id: m.eos_token_id,
            model: std::sync::Arc::new(m),
        });
    }
    if crate::glm5next_arch::detect(gguf) {
        let m = crate::glm5next_arch::Glm5NextModel::load(gguf)?;
        return Ok(SeqLoaded {
            arch: m.arch.clone(),
            vocab: m.vocab,
            ctx_train: m.ctx_train,
            bos_token_id: m.bos_token_id,
            eos_token_id: m.eos_token_id,
            model: std::sync::Arc::new(m),
        });
    }
    if crate::qwen4_arch::detect(gguf) {
        let m = match (ple_gguf, strata_path) {
            (Some(pg), Some(sp)) => crate::qwen4_arch::Qwen4Model::load_with_strata(gguf, Some(pg), Some(sp))?,
            (Some(pg), None) => crate::qwen4_arch::Qwen4Model::load_with_external_ple(gguf, pg)?,
            (None, Some(sp)) => crate::qwen4_arch::Qwen4Model::load_with_strata(gguf, None, Some(sp))?,
            (None, None) => crate::qwen4_arch::Qwen4Model::load(gguf)?,
        };
        return Ok(SeqLoaded {
            arch: m.arch.clone(),
            vocab: m.vocab,
            ctx_train: m.ctx_train,
            bos_token_id: m.bos_token_id,
            eos_token_id: m.eos_token_id,
            model: std::sync::Arc::new(m),
        });
    }
    let m = GenModel::load(gguf)?;
    Ok(SeqLoaded {
        arch: m.arch.clone(),
        vocab: m.vocab,
        ctx_train: m.ctx_train,
        bos_token_id: m.bos_token_id,
        eos_token_id: m.eos_token_id,
        model: std::sync::Arc::new(m),
    })
}

/// `true` when the engine should route `gguf` through [`GenModel`].
pub fn detect(gguf: &Gguf) -> Option<String> {
    let arch = gguf.architecture()?.to_string();
    if matches!(
        arch.as_str(),
        "ouro"
            | "flint"
            | "llama4"
            | "gemma"
            | "gemma2"
            | "gemma3"
            | "gemma3n"
            | "gemma4"
            // GLM-4 (0414) / GLM-4.6V-Flash: sandwich norms, a fused gate/up, partial
            // RoPE. GLM-4.5 / 4.6 / 4.7: dense leading layers, then sigmoid-routed MoE
            // with a shared expert, q/k/v biases + q/k head norms, partial RoPE.
            | "glm4"
            | "glm4moe"
    ) {
        return Some(arch);
    }
    // Validation route: any plain dense GQA model (no MLA latent, no SSM / hybrid
    // layers, no MoE) through the generic forward.
    let forced = std::env::var("RUSTLLAMA_GEN_FORWARD").is_ok_and(|v| v == "1");
    let plain = gguf.tensor("blk.0.attn_q.weight").is_some()
        && gguf.tensor("blk.0.ffn_gate.weight").is_some()
        && gguf.tensor("blk.0.ffn_gate_inp.weight").is_none()
        && gguf
            .metadata_get(&format!("{arch}.attention.kv_lora_rank"))
            .is_none()
        && gguf
            .metadata_get(&format!("{arch}.full_attention_interval"))
            .is_none();
    (forced && plain).then_some(arch)
}

impl GenModel {
    pub fn load(gguf: &Gguf) -> Result<Self, LlamaLoadError> {
        let arch = gguf
            .architecture()
            .ok_or_else(|| missing("general.architecture".into()))?
            .to_string();
        let key = |s: &str| format!("{arch}.{s}");
        let req = |s: &str| md_u32(gguf, &key(s)).ok_or_else(|| missing(key(s)));
        let n_blocks = req("block_count")? as usize;
        let d = req("embedding_length")? as usize;
        let heads = md_per_layer(gguf, &key("attention.head_count"), n_blocks)
            .ok_or_else(|| missing(key("attention.head_count")))?;
        let kv_heads =
            md_per_layer(gguf, &key("attention.head_count_kv"), n_blocks).unwrap_or(heads.clone());
        // Multi-token-prediction blocks counted in `block_count` (GLM-4.5+'s last one):
        // the draft head's, never a layer of the forward (`LlamaConfig::from_gguf`).
        let nextn = md_u32(gguf, &key("nextn_predict_layers")).unwrap_or(0) as usize;
        let is_mtp = |l: usize| {
            gguf.tensor(&format!("blk.{l}.nextn.eh_proj.weight"))
                .is_some()
                || gguf.tensor(&format!("blk.{l}.attn_norm.weight")).is_none()
        };
        let n_layers = n_blocks
            - (0..nextn.min(n_blocks.saturating_sub(1)))
                .take_while(|&i| is_mtp(n_blocks - 1 - i))
                .count();
        let hd = md_u32(gguf, &key("attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(d / heads[0].max(1));
        let eps = md_f32(gguf, &key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
        let theta = md_f32(gguf, &key("rope.freq_base")).unwrap_or(10_000.0);
        let rope_dim = md_u32(gguf, &key("rope.dimension_count")).map_or(hd, |v| v as usize);
        let ctx_train = md_u32(gguf, &key("context_length")).unwrap_or(4096) as usize;
        let tok_id = |s: &str| md_u32(gguf, s);
        let bos_token_id = tok_id("tokenizer.ggml.bos_token_id");
        let eos_token_id = tok_id("tokenizer.ggml.eos_token_id");

        // The RoPE tables (one per distinct base). Every rotation here is half-split;
        // families stored for the interleaved rotation get their q / k rows reordered as
        // they load (`QkUnpermuteScope`), exactly as the main loader does.
        let interleaved =
            crate::llama_arch::INTERLEAVED_ROPE_ARCHES.contains(&arch.as_str()) || arch == "llama4";
        let rotates = rope_dim > 0;
        // A PARTIAL rotation (GLM-4.x: the first 64 of 128 dims, half-split) folds into
        // the full one as the main loader does (`llama_config::partial_rotary`): the q / k
        // rows load reordered (`llama_arch::partial_rope_perm`) and the table turns the
        // pass-through pairs at frequency 0.
        let partial = rotates && rope_dim != hd;
        if partial && (interleaved || !crate::llama_config::partial_rotary(hd, rope_dim)) {
            return Err(LlamaLoadError::Config(ConfigError::BadType(format!(
                "{arch}: partial rotary ({rope_dim} of {hd}) of this layout is not carried by the generic forward"
            ))));
        }
        let scaling = crate::llama_config::parse_rope_scaling(gguf, &arch);
        // EmbeddingGemma is Gemma 3's layout run as an encoder: Gemma 3 wherever the family
        // decides something below (the metadata keys keep their own prefix).
        let encoder = arch == "gemma-embedding";
        let fam: &str = if encoder { "gemma3" } else { arch.as_str() };
        let gemma = arch.starts_with("gemma");
        let gemma4 = arch == "gemma4";
        let gemma3n = arch == "gemma3n";
        // Sliding layers of Gemma 3 / 4: their own (unscaled) table and, on Gemma 4,
        // their own head width; the global table keeps the file's scaling (Gemma 3 4B+:
        // linear 8) or, on Gemma 4, the `rope_freqs` divisors (full layers only).
        let hd_swa = md_u32(gguf, &key("attention.key_length_swa")).map_or(hd, |v| v as usize);
        let theta_swa = md_f32(gguf, &key("rope.freq_base_swa")).unwrap_or(10_000.0);
        let two_tables = matches!(fam, "gemma3" | "gemma3n" | "gemma4");
        let global_scaling = if partial {
            // Pair p < rope_dim/2 turns at the partial rotation's (scaled) frequency p,
            // the rest at 0 — the main path's fold.
            crate::llama_config::fold_partial_rope(gguf, scaling, hd, rope_dim, theta)
        } else if gemma4 {
            crate::llama_config::with_rope_freq_factors(gguf, None, hd, rope_dim)
        } else {
            crate::llama_config::with_rope_freq_factors(gguf, scaling, hd, rope_dim)
        };
        let mut rope_tables = vec![crate::accel::rope_inv_freq_table_scaled(
            hd,
            theta,
            global_scaling.as_ref(),
        )];
        if two_tables {
            rope_tables.push(crate::accel::rope_inv_freq_table_scaled(
                hd_swa, theta_swa, None,
            ));
        }
        let local_table = rope_tables.len() - 1;

        // Per-layer attention shape.
        // An encoder's sliding layers see |query - key| < w / 2 + 1 (HF's Gemma 3 with
        // bidirectional attention halves the configured window, an exclusive bound on
        // either side): stored here as that `w`, the keys after the query as `w - 1`.
        let window = md_u32(gguf, &key("attention.sliding_window"))
            .filter(|&w| w > 0)
            .map(|w| {
                if encoder {
                    w as usize / 2 + 1
                } else {
                    w as usize
                }
            });
        let swa_mask: Option<Vec<bool>> =
            md_bool_array(gguf, &key("attention.sliding_window_pattern")).or_else(|| {
                // A period p: every p-th layer global, the rest sliding (Gemma 2/3).
                md_u32(gguf, &key("attention.sliding_window_pattern"))
                    .filter(|&p| p > 0)
                    .map(|p| {
                        (0..n_layers)
                            .map(|i| !(i as u32 + 1).is_multiple_of(p))
                            .collect()
                    })
            });
        // Gemma 2: even layers slide; Gemma 3: every 6th layer is global (neither file
        // carries the pattern).
        let swa_mask = swa_mask.or_else(|| match fam {
            "gemma2" => Some((0..n_layers).map(|i| i % 2 == 0).collect()),
            "gemma3" => Some((0..n_layers).map(|i| (i + 1) % 6 != 0).collect()),
            _ => None,
        });
        let is_swa = |i: usize| {
            window.is_some()
                && swa_mask
                    .as_ref()
                    .is_none_or(|m| m.get(i).copied().unwrap_or(false))
        };
        // K/V sharing (Gemma 4 E2B / E4B): the last `shared_kv_layers` layers write no
        // K/V; each reads the last earlier layer of its own type (sliding / full).
        let shared_kv = md_u32(gguf, &key("attention.shared_kv_layers"))
            .map(|v| v as usize)
            .or_else(|| md_f32(gguf, &key("attention.shared_kv_layers")).map(|v| v as usize))
            .unwrap_or(0);
        let first_shared = n_layers.saturating_sub(shared_kv);
        let kv_src: Vec<usize> = (0..n_layers)
            .map(|i| {
                if i < first_shared {
                    i
                } else {
                    (0..first_shared)
                        .rev()
                        .find(|&j| is_swa(j) == is_swa(i))
                        .unwrap_or(i)
                }
            })
            .collect();
        let rope_mask: Option<Vec<bool>> = md_bool_array(gguf, &key("attention.rope_pattern"));
        let is_llama4 = arch == "llama4";
        // Llama 4 (HF config defaults, none of them in the GGUF): NoPE every 4th layer
        // with the query temperature, 8192-token chunked attention on the RoPE layers,
        // and a weightless q/k RMSNorm on the RoPE layers of the 16-expert Scout only
        // (`use_qk_norm`; Maverick, MoE every other layer, has none).
        let moe_step = md_u32(gguf, &key("interleave_moe_layer_step")).unwrap_or(1);
        let llama4_qk_norm = is_llama4 && moe_step == 1;
        // Gemma 3n: the cutoff per layer, -inf where the FFN is dense.
        let sparsity = md_f32_array(gguf, &key("activation_sparsity_scale"));
        let altup_n = md_u32(gguf, &key("altup.num_inputs")).unwrap_or(4) as usize;

        let gating_sigmoid = crate::llama_config::expert_gating_sigmoid(gguf, &arch);
        let weights_norm = md_bool(gguf, &key("expert_weights_norm"));
        let weights_scale = md_f32(gguf, &key("expert_weights_scale")).unwrap_or(1.0);
        let top_k = md_u32(gguf, &key("expert_used_count")).unwrap_or(0) as usize;
        let router_kind = if is_llama4 {
            Router::SigmoidScalesInput
        } else if gating_sigmoid {
            Router::Sigmoid {
                norm: weights_norm.unwrap_or(true),
            }
        } else {
            Router::Softmax {
                norm: weights_norm.unwrap_or(false),
            }
        };

        let _unpermute = if partial {
            Some(QkUnpermuteScope::set_partial(hd, rope_dim))
        } else {
            (interleaved
                && rotates
                && !crate::llama_arch::rope_interleaved_enabled()
                && hd.is_multiple_of(2))
            .then(|| QkUnpermuteScope::set(hd))
        };

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("blk.{i}");
            let t = |s: &str| format!("{p}.{s}");
            let w = |s: &str| load_weight(gguf, &t(s));
            let on = |s: &str| load_optional_norm(gguf, &t(s));
            let rope_on = if is_llama4 {
                (i + 1) % 4 != 0
            } else {
                rope_mask
                    .as_ref()
                    .map_or(rotates, |m| m.get(i).copied().unwrap_or(true))
            };
            let win = if is_swa(i) { window } else { None };
            let writes = kv_src[i] == i;
            let hd_i = if two_tables && is_swa(i) { hd_swa } else { hd };
            let ffn = if gguf.tensor(&t("ffn_gate_up_exps.weight")).is_some() {
                let g = w("ffn_gate.weight")?;
                let dense_ff = g.element_count() as usize / d;
                let dense = GenMlp {
                    gate: g,
                    up: w("ffn_up.weight")?,
                    down: w("ffn_down.weight")?,
                    d_ff: dense_ff,
                };
                let router = w("ffn_gate_inp.weight")?;
                let n_exp = router.element_count() as usize / d;
                let gu_big = w("ffn_gate_up_exps.weight")?;
                let d_ff2 = gu_big.element_count() as usize / (n_exp * d);
                let down_big = w("ffn_down_exps.weight")?;
                let gate_up = (0..n_exp)
                    .map(|e| crate::moe::expert_view(&gu_big, e, d_ff2, d))
                    .collect();
                let down = (0..n_exp)
                    .map(|e| crate::moe::expert_view(&down_big, e, d, d_ff2 / 2))
                    .collect();
                GenFfn::Gemma4Moe(Box::new(Gemma4Moe {
                    dense,
                    post_dense: load_norm(gguf, &t("post_ffw_norm_1.weight"))?,
                    router,
                    router_scale: load_norm(gguf, &t("ffn_gate_inp.scale"))?,
                    expert_scale: load_norm(gguf, &t("ffn_down_exps.scale"))?,
                    pre_norm: load_norm(gguf, &t("pre_ffw_norm_2.weight"))?,
                    post_experts: load_norm(gguf, &t("post_ffw_norm_2.weight"))?,
                    gate_up,
                    down,
                    d_ff: d_ff2 / 2,
                    top_k: top_k.clamp(1, n_exp),
                }))
            } else if gguf.tensor(&t("ffn_gate_inp.weight")).is_some() {
                let router = w("ffn_gate_inp.weight")?;
                let gate_big = w("ffn_gate_exps.weight")?;
                let up_big = w("ffn_up_exps.weight")?;
                let down_big = w("ffn_down_exps.weight")?;
                let n_exp = router.element_count() as usize / d;
                let d_ff = gate_big.element_count() as usize / (n_exp * d);
                let gate = (0..n_exp)
                    .map(|e| crate::moe::expert_view(&gate_big, e, d_ff, d))
                    .collect();
                let up = (0..n_exp)
                    .map(|e| crate::moe::expert_view(&up_big, e, d_ff, d))
                    .collect();
                let down = (0..n_exp)
                    .map(|e| crate::moe::expert_view(&down_big, e, d, d_ff))
                    .collect();
                let shared = if gguf.tensor(&t("ffn_gate_shexp.weight")).is_some() {
                    let g = w("ffn_gate_shexp.weight")?;
                    let d_ff = g.element_count() as usize / d;
                    Some(GenMlp {
                        gate: g,
                        up: w("ffn_up_shexp.weight")?,
                        down: w("ffn_down_shexp.weight")?,
                        d_ff,
                    })
                } else {
                    None
                };
                GenFfn::Moe(GenMoe {
                    router,
                    bias: on("exp_probs_b.bias"),
                    gate,
                    up,
                    down,
                    d_ff,
                    top_k: top_k.clamp(1, n_exp),
                    kind: router_kind,
                    scale: weights_scale,
                    shared,
                })
            } else if gguf.tensor(&t("ffn_gate.weight")).is_none() {
                // One fused projection, gate rows then up rows (GLM-4's `gate_up_proj`).
                let down = w("ffn_down.weight")?;
                let d_ff = down.element_count() as usize / d;
                let gu = w("ffn_up.weight")?;
                if gu.element_count() as usize != 2 * d_ff * d {
                    return Err(missing(t("ffn_gate.weight")));
                }
                GenFfn::Dense(GenMlp {
                    gate: crate::moe::expert_view(&gu, 0, d_ff, d),
                    up: crate::moe::expert_view(&gu, 1, d_ff, d),
                    down,
                    d_ff,
                })
            } else {
                let g = w("ffn_gate.weight")?;
                let d_ff = g.element_count() as usize / d;
                GenFfn::Dense(GenMlp {
                    gate: g,
                    up: w("ffn_up.weight")?,
                    down: w("ffn_down.weight")?,
                    d_ff,
                })
            };
            // The norm before the FFN. GLM-4.5+ files name it `post_attention_norm` (HF's
            // `post_attention_layernorm`, applied to the residual) and have no `ffn_norm`;
            // elsewhere `post_attention_norm` is the sandwich norm of the attention output
            // (Gemma 2+, GLM-4).
            let (post_attn_norm, ffn_norm) = match on("ffn_norm.weight") {
                Some(f) => (on("post_attention_norm.weight"), f),
                None => (None, load_norm(gguf, &t("post_attention_norm.weight"))?),
            };
            // V = the raw K projection where a Gemma 4 full layer has no `attn_v`.
            let wv = if !writes || (gemma4 && gguf.tensor(&t("attn_v.weight")).is_none()) {
                None
            } else {
                Some(w("attn_v.weight")?)
            };
            let ple = if gguf.tensor(&t("inp_gate.weight")).is_some() {
                Some(PleLayer {
                    inp_gate: w("inp_gate.weight")?,
                    proj: w("proj.weight")?,
                    post_norm: load_norm(gguf, &t("post_norm.weight"))?,
                })
            } else {
                None
            };
            let altup = if gguf.tensor(&t("altup_router.weight")).is_some() {
                Some(AltUpLayer {
                    router: load_norm(gguf, &t("altup_router.weight"))?,
                    router_norm: load_norm(gguf, &t("altup_router_norm.weight"))?,
                    predict: load_norm(gguf, &t("altup_predict_coef.weight"))?,
                    correct: load_norm(gguf, &t("altup_correct_coef.weight"))?,
                    correct_scale: load_norm(gguf, &t("altup_correct_scale.weight"))?,
                    n_in: altup_n,
                })
            } else {
                None
            };
            let laurel = if gguf.tensor(&t("laurel_l.weight")).is_some() {
                let l = w("laurel_l.weight")?;
                let rank = l.element_count() as usize / d;
                Some(Laurel {
                    l,
                    r: w("laurel_r.weight")?,
                    post_norm: load_norm(gguf, &t("laurel_post_norm.weight"))?,
                    rank,
                })
            } else {
                None
            };
            layers.push(GenLayer {
                attn_norm: load_norm(gguf, &t("attn_norm.weight"))?,
                wq: w("attn_q.weight")?,
                wk: if writes {
                    Some(w("attn_k.weight")?)
                } else {
                    None
                },
                wv,
                wo: w("attn_output.weight")?,
                hd: hd_i,
                writes_kv: writes,
                v_norm: gemma4 || gemma3n,
                out_scale: on("layer_output_scale.weight").and_then(|v| v.first().copied()),
                ple,
                bq: on("attn_q.bias"),
                bk: on("attn_k.bias"),
                bv: on("attn_v.bias"),
                n_heads: heads[i],
                n_kv: kv_heads[kv_src[i]].max(1),
                q_norm: on("attn_q_norm.weight"),
                k_norm: on("attn_k_norm.weight"),
                qk_l2: llama4_qk_norm && rope_on,
                rope: rope_on.then_some(if two_tables && is_swa(i) {
                    local_table
                } else {
                    0
                }),
                window: win,
                chunk: (is_llama4 && rope_on).then_some(8192),
                sinks: on("attn_sinks.weight"),
                nope_temp: (is_llama4 && !rope_on).then_some((0.1, 8192.0)),
                post_attn_norm,
                ffn_norm,
                post_ffn_norm: on("post_ffw_norm.weight"),
                ffn,
                sparsity: sparsity
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .filter(|z| z.is_finite()),
                altup,
                laurel,
            });
        }
        drop(_unpermute);

        let token_embd = load_weight(gguf, "token_embd.weight")?;
        let vocab = token_embd.element_count() as usize / d;
        let output = if gguf.tensor("output.weight").is_some() {
            load_weight(gguf, "output.weight")?
        } else {
            token_embd.clone()
        };
        let output_norm = load_norm(gguf, "output_norm.weight")?;

        // The schedule. Ouro: the whole stack `num_loops` times, each pass its own K/V
        // slots, the output norm after every pass but the last (the final norm before
        // the head is the last pass's) unless `skip_loop_final_norm`.
        let loops = md_u32(gguf, &key("num_loops")).unwrap_or(1).max(1) as usize;
        let loop_norm = !md_bool(gguf, &key("skip_loop_final_norm")).unwrap_or(false);
        let mut steps = Vec::with_capacity(loops * (n_layers + 1));
        let mut slots: Vec<(usize, Option<usize>)> = Vec::new();
        for pass in 0..loops {
            if pass > 0 && loop_norm {
                steps.push(Step::Norm);
            }
            let mut own = vec![usize::MAX; n_layers];
            for (layer, l) in layers.iter().enumerate() {
                let kv = if l.writes_kv {
                    // An encoder's queries read keys after them: no ring.
                    let ring = l.window.filter(|_| !encoder).map(|w| w + PREFILL_ROWS);
                    slots.push((l.n_kv * l.hd, ring));
                    own[layer] = slots.len() - 1;
                    slots.len() - 1
                } else {
                    own[kv_src[layer]]
                };
                steps.push(Step::Layer { layer, kv });
            }
        }
        let kv = slots.len();
        let tail_from = {
            let mut i = steps.len();
            while i > 0
                && matches!(steps[i - 1], Step::Layer { layer, .. } if !layers[layer].writes_kv)
            {
                i -= 1;
            }
            (i > 0 && i < steps.len() && shared_tail_on()).then_some(i)
        };
        let ple = if gguf.tensor("per_layer_model_proj.weight").is_some() {
            Some(PleInput {
                tok: if gguf.tensor("per_layer_token_embd.weight").is_some() {
                    Some(load_weight(gguf, "per_layer_token_embd.weight")?)
                } else {
                    None
                },
                proj: load_weight(gguf, "per_layer_model_proj.weight")?,
                norm: load_norm(gguf, "per_layer_proj_norm.weight")?,
                dim: md_u32(gguf, &key("embedding_length_per_layer_input")).unwrap_or(256) as usize,
            })
        } else {
            None
        };
        let altup = if gguf.tensor("altup_proj.weight").is_some() {
            let (p, u) = (
                load_weight(gguf, "altup_proj.weight")?,
                load_weight(gguf, "altup_unembd_proj.weight")?,
            );
            let views = |t: &Tensor| {
                (0..altup_n.saturating_sub(1))
                    .map(|e| crate::moe::expert_view(t, e, d, d))
                    .collect::<Vec<_>>()
            };
            Some(AltUpModel {
                proj: views(&p),
                unembd: views(&u),
            })
        } else {
            None
        };

        // Gemma 1-3: `query_pre_attn_scalar^-1/2` — 256, or d / n_head on the 128-wide
        // heads of the 27B models; Gemma 3n / 4 apply no scale (their q / k are normed).
        let attn_scale = md_f32(gguf, &key("attention.scale")).unwrap_or_else(|| match fam {
            "gemma3n" | "gemma4" => 1.0,
            "gemma" | "gemma2" | "gemma3" => {
                let qpas = if hd == 128 { d / heads[0].max(1) } else { 256 };
                1.0 / (qpas as f32).sqrt()
            }
            _ => 1.0 / (hd as f32).sqrt(),
        });
        let mut m = GenModel {
            arch: arch.clone(),
            d_model: d,
            head_dim: hd,
            vocab,
            ctx_train,
            bos_token_id,
            eos_token_id,
            eps,
            token_embd,
            // Gemma: `sqrt(d_model)` in the weights' dtype (bf16), as HF multiplies.
            embd_scale: md_f32(gguf, &key("embedding_scale"))
                .or_else(|| gemma.then(|| half::bf16::from_f32((d as f32).sqrt()).to_f32())),
            output,
            output_norm,
            layers,
            steps,
            tail_from,
            n_kv_slots: kv,
            rope_tables,
            attn_scale,
            attn_softcap: md_f32(gguf, &key("attn_logit_softcapping")).filter(|&c| c > 0.0),
            // Gemma 3n's 30 is in its HF config, not its GGUF.
            final_softcap: md_f32(gguf, &key("final_logit_softcapping"))
                .or(gemma3n.then_some(30.0))
                .filter(|&c| c > 0.0),
            act: if gemma { Act::GeluTanh } else { Act::Silu },
            ple,
            altup,
            slots,
            gpu_layers: 0,
            head_on_gpu: false,
            dev: std::sync::OnceLock::new(),
            blocks: std::sync::OnceLock::new(),
            encoder,
        };
        m.plan_gpu();
        tracing::info!(
            arch = %arch,
            layers = n_layers,
            loops,
            kv_slots = m.n_kv_slots,
            d_model = d,
            vocab,
            gpu_layers = m.gpu_layers,
            head_on_gpu = m.head_on_gpu,
            kv_shared = shared_kv,
            shared_tail = ?m.tail_from,
            ple = m.ple.is_some(),
            altup = m.altup.is_some(),
            "generic transformer forward (gen_arch) loaded"
        );
        Ok(m)
    }

    /// Size the GPU layer cutoff to free VRAM: the LM head first (it runs every token),
    /// then layers in order while their weights fit, ~1.5 GiB held back for the runtime
    /// and scratch. Off CUDA every layer is offered to the dispatch, which declines what
    /// its device cannot take.
    fn plan_gpu(&mut self) {
        if !crate::accel::cuda_active() {
            self.gpu_layers = u32::MAX;
            self.head_on_gpu = !self.encoder;
            return;
        }
        let bytes = |t: &Tensor| t.dtype.byte_size(t.element_count());
        let mlp = |m: &GenMlp| bytes(&m.gate) + bytes(&m.up) + bytes(&m.down);
        let free = rustllama_kernels_cuda::device_free_bytes(0).unwrap_or(0);
        let mut budget = free.saturating_sub(3 << 29);
        let head = bytes(&self.output);
        // An encoder has no LM head (its `output` is the embedding table's alias).
        self.head_on_gpu = !self.encoder && head <= budget;
        if self.head_on_gpu {
            budget -= head;
        }
        let mut n = 0u32;
        if let Some(p) = &self.ple {
            budget = budget.saturating_sub(bytes(&p.proj));
        }
        if let Some(a) = &self.altup {
            let b: u64 = a.proj.iter().chain(&a.unembd).map(bytes).sum();
            budget = budget.saturating_sub(b);
        }
        for l in &self.layers {
            let mut b = bytes(&l.wq) + bytes(&l.wo);
            b += l.wk.as_ref().map_or(0, bytes) + l.wv.as_ref().map_or(0, bytes);
            b += l.laurel.as_ref().map_or(0, |r| bytes(&r.l) + bytes(&r.r));
            b += l
                .ple
                .as_ref()
                .map_or(0, |p| bytes(&p.inp_gate) + bytes(&p.proj));
            b += match &l.ffn {
                GenFfn::Dense(m) => mlp(m),
                GenFfn::Moe(m) => {
                    bytes(&m.router)
                        + m.gate
                            .iter()
                            .chain(&m.up)
                            .chain(&m.down)
                            .map(bytes)
                            .sum::<u64>()
                        + m.shared.as_ref().map_or(0, mlp)
                }
                GenFfn::Gemma4Moe(m) => {
                    mlp(&m.dense)
                        + bytes(&m.router)
                        + m.gate_up.iter().chain(&m.down).map(bytes).sum::<u64>()
                }
            };
            if b > budget {
                break;
            }
            budget -= b;
            n += 1;
        }
        self.gpu_layers = n;
    }

    pub fn new_state(&self) -> GenState {
        let kv = self
            .slots
            .iter()
            .map(|&(row, ring)| KvStore {
                k: Vec::new(),
                v: Vec::new(),
                row,
                ring,
            })
            .collect();
        GenState {
            kv,
            len: 0,
            dev: None,
            blk_tag: blocks::next_tag(),
            blk_ok: 0,
        }
    }

    /// A bidirectional encoder (EmbeddingGemma): run it through [`Self::encode`].
    pub fn is_encoder(&self) -> bool {
        self.encoder
    }

    /// Keys after the query a layer's attention admits (`attn_tiled::Opts::future`):
    /// none in a causal model; in an encoder those within the window, else every one.
    fn future(&self, l: &GenLayer) -> usize {
        match (self.encoder, l.window) {
            (false, _) => 0,
            (true, Some(w)) => w - 1,
            (true, None) => usize::MAX,
        }
    }

    /// An encoder's hidden states (see [`Self::is_encoder`]): every row of `ids` through
    /// every layer at once (no K/V outlives the call), then the output norm — `[n][d]`.
    /// On the CUDA device where its forward applies (`encode_dev`), else on the host.
    pub fn encode(&self, ids: &[i32]) -> Vec<f32> {
        debug_assert!(self.encoder, "GenModel::encode on a causal model");
        if let Some(y) = self.encode_dev(ids) {
            return y;
        }
        let n = ids.len();
        let d = self.d_model;
        let mut h = vec![0f32; n * d];
        if n == 0 {
            return h;
        }
        let prof = hprof::begin();
        let mut st = self.new_state();
        k::embed_lookup_tensor(&self.token_embd, ids, &mut h, d);
        if let Some(s) = self.embd_scale {
            h.iter_mut().for_each(|x| *x *= s);
        }
        let prev = crate::accel::n_gpu_layers();
        crate::accel::set_n_gpu_layers(self.gpu_layers);
        let rope = RopeRows::new(&self.rope_tables, 0, n);
        for s in &self.steps {
            match *s {
                Step::Norm => rows_rmsnorm_inplace(&mut h, &self.output_norm, d, self.eps),
                Step::Layer { layer, kv } => {
                    self.layer(layer, &mut st.kv[kv], &mut h, n, &rope, None)
                }
            }
        }
        crate::accel::set_n_gpu_layers(prev);
        let mut y = vec![0f32; n * d];
        rows_rmsnorm(&h, &self.output_norm, &mut y, d, self.eps);
        hprof::print(&format!("host encode, {n} rows"), prof);
        y
    }

    /// Run `ids` after everything `st` has seen; the last token's logits into `logits`.
    pub fn forward_tokens(&self, ids: &[i32], st: &mut GenState, logits: &mut [f32]) {
        eprintln!("[DEBUG-FORWARD-TOKENS] Called with {} ids", ids.len());
        if ids.is_empty() {
            return;
        }
        // `model bench --no-head`: the layers run (the shared tail's last row too), the head
        // does not.
        let _nh = crate::accel::no_head_scope(ids.len());
        if crate::accel::head_skipped() {
            logits.fill(0.0);
        }
        // The device-resident forward takes what it can (all of it, or none where it does
        // not apply); a failure part-way has moved the K/V to the host, which goes on.
        let done = self.forward_dev(ids, st, logits);
        if done < ids.len() {
            self.forward_host(&ids[done..], st, logits);
        }
    }

    /// [`Self::forward_tokens`] on the host path.
    fn forward_host(&self, ids: &[i32], st: &mut GenState, logits: &mut [f32]) {
        eprintln!("[DEBUG-HOST-FWD] Running host forward on {} tokens", ids.len());
        let prev = crate::accel::n_gpu_layers();
        crate::accel::set_n_gpu_layers(self.gpu_layers);
        let n_chunks = ids.len().div_ceil(PREFILL_ROWS);
        for (ci, chunk) in ids.chunks(PREFILL_ROWS).enumerate() {
            let last = ci + 1 == n_chunks;
            eprintln!("[DEBUG-HOST-FWD] Chunk {}: running run_rows()", ci);
            self.run_rows(chunk, st, last.then_some(&mut *logits));
        }
        crate::accel::set_n_gpu_layers(prev);
        eprintln!("[DEBUG-HOST-FWD] Host forward complete");
    }

    fn run_rows(&self, ids: &[i32], st: &mut GenState, mut logits: Option<&mut [f32]>) {
        let n_all = ids.len();
        let mut n = n_all;
        let d = self.d_model;
        let mut pos0 = st.len;
        let mut h = vec![0f32; n * d];
        k::embed_lookup_tensor(&self.token_embd, ids, &mut h, d);
        if let Some(s) = self.embd_scale {
            h.iter_mut().for_each(|x| *x *= s);
        }
        let tr = trace_on();
        if tr {
            trace(&format!("embed rows {n} pos0 {pos0}"), &h[(n - 1) * d..]);
        }
        let mut ple_in = self.ple.as_ref().map(|p| self.ple_inputs(p, ids, &h, n));
        // Gemma 3n: the layers run over the AltUp streams; `h` is stream 0 going in and
        // the streams' average coming out.
        let mut streams = self.altup.as_ref().map(|a| self.altup_expand(a, &h, n));
        // The SYCL / Metal device blocks take the leading layers where they apply
        // ([`blocks`]); the host goes on from the first one they did not run. A one-row
        // step whose head runs on the GPU offers it the output norm and LM head too
        // (`head_done`: the logits written, before the final soft-cap).
        let (start, head_done) = if streams.is_none() && ple_in.is_none() {
            let head = logits
                .as_deref_mut()
                .filter(|_| n == 1 && self.head_on_gpu && !crate::accel::head_skipped())
                .map(|l| &mut l[..self.vocab]);
            self.block_rows(st, &mut h, n, pos0, head)
                .unwrap_or((0, false))
        } else {
            (0, false)
        };
        let mut rope = RopeRows::new(&self.rope_tables, pos0, n);
        for (i, s) in self.steps.iter().enumerate().skip(start) {
            if Some(i) == self.tail_from {
                // The K/V-sharing tail (see `tail_from`): nothing past here unless logits
                // are wanted, and then the last row alone.
                if logits.is_none() {
                    break;
                }
                if n > 1 {
                    h.drain(..(n - 1) * d);
                    if let Some(sv) = streams.as_mut() {
                        let nd = n * d;
                        *sv = sv
                            .chunks_exact(nd)
                            .flat_map(|c| c[(n - 1) * d..].iter().copied())
                            .collect();
                    }
                    if let Some(p) = ple_in.as_mut() {
                        let w = p.len() / n;
                        p.drain(..(n - 1) * w);
                    }
                    pos0 += n - 1;
                    n = 1;
                    rope = RopeRows::new(&self.rope_tables, pos0, n);
                }
            }
            match *s {
                Step::Norm => {
                    rows_rmsnorm_inplace(&mut h, &self.output_norm, d, self.eps);
                    if tr {
                        trace("loop norm", &h[(n - 1) * d..]);
                    }
                }
                Step::Layer { layer, kv } => {
                    let kv_s = &mut st.kv[kv];
                    let pin = ple_in.as_deref();
                    let last = match streams.as_mut() {
                        Some(sv) => {
                            self.layer_altup(layer, kv_s, sv, n, &rope, pin);
                            &sv[(n - 1) * d..n * d]
                        }
                        None => {
                            self.layer(layer, kv_s, &mut h, n, &rope, pin);
                            &h[(n - 1) * d..]
                        }
                    };
                    if tr && (layer < 3 || layer % 8 == 7 || layer + 1 == self.layers.len()) {
                        trace(&format!("slot {kv} (layer {layer})"), last);
                    }
                }
            }
        }
        st.len += n_all;
        let Some(logits) = logits.filter(|_| !crate::accel::head_skipped()) else {
            return;
        };
        if !head_done {
            if let (Some(a), Some(sv)) = (self.altup.as_ref(), streams.as_ref()) {
                self.altup_collapse(a, sv, &mut h, n);
            }
            let mut x = vec![0f32; d];
            k::rmsnorm_f32(&h[(n - 1) * d..], &self.output_norm, &mut x, self.eps);
            crate::accel::set_current_layer_idx(0);
            crate::accel::set_n_gpu_layers(if self.head_on_gpu { u32::MAX } else { 0 });
            matvec_tensor_dispatch(&self.output, &x, &mut logits[..self.vocab], self.vocab, d);
            crate::accel::set_n_gpu_layers(self.gpu_layers);
            if tr {
                trace("final norm", &x);
                trace("logits", &logits[..self.vocab]);
            }
        }
        if let Some(c) = self.final_softcap {
            logits[..self.vocab]
                .iter_mut()
                .for_each(|z| *z = c * (*z / c).tanh());
        }
    }

    /// The PLE inputs of `n` rows: row-major `[n][n_layers * dim]`.
    fn ple_inputs(&self, p: &PleInput, ids: &[i32], h: &[f32], n: usize) -> Vec<f32> {
        let d = self.d_model;
        let w = self.layers.len() * p.dim;
        crate::accel::set_current_layer_idx(0);
        let mut prj = vec![0f32; n * w];
        mm(&p.proj, h, &mut prj, w, d, n);
        let s = 1.0 / (d as f32).sqrt();
        prj.iter_mut().for_each(|x| *x *= s);
        rows_rmsnorm_inplace(&mut prj, &p.norm, p.dim, self.eps);
        if let Some(t) = &p.tok {
            // Ids past the table (image / audio placeholders) read row 0 (pad).
            let rows = t.element_count() as usize / w;
            let ids: Vec<i32> = ids
                .iter()
                .map(|&i| if (i as usize) < rows { i } else { 0 })
                .collect();
            let mut tok = vec![0f32; n * w];
            k::embed_lookup_tensor(t, &ids, &mut tok, w);
            let ts = (p.dim as f32).sqrt();
            let blend = std::f32::consts::FRAC_1_SQRT_2;
            prj.iter_mut()
                .zip(&tok)
                .for_each(|(a, b)| *a = (*a + b * ts) * blend);
        }
        prj
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        li: usize,
        kv: &mut KvStore,
        h: &mut [f32],
        n: usize,
        rope: &RopeRows,
        ple_in: Option<&[f32]>,
    ) {
        let l = &self.layers[li];
        crate::accel::set_current_layer_idx(li as u32);
        let d = self.d_model;
        let eps = self.eps;

        // Attention.
        let mut x = vec![0f32; n * d];
        rows_rmsnorm(h, &l.attn_norm, &mut x, d, eps);
        let mut o = self.attend(li, kv, &x, n, rope);
        if let Some(w) = &l.post_attn_norm {
            rows_rmsnorm_inplace(&mut o, w, d, eps);
        }
        h.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

        // FFN.
        rows_rmsnorm(h, &l.ffn_norm, &mut x, d, eps);
        let f = self.ffn(li, &x, h, n);
        h.iter_mut().zip(&f).for_each(|(a, b)| *a += b);

        // Per-layer input (Gemma 4 E2B / E4B).
        if let Some(e) = self.ple_block(li, h, n, ple_in) {
            h.iter_mut().zip(&e).for_each(|(a, b)| *a += b);
        }
        if let Some(s) = l.out_scale {
            h.iter_mut().for_each(|a| *a *= s);
        }
    }

    /// One Gemma 3n layer over the AltUp streams `s` (`n_in` blocks of `n * d`, stream
    /// 0 the active one): predict, the layer on the predicted stream 0 (attention and
    /// LAuReL side by side, their sum scaled by `2^-1/2`, then the FFN), correct, and
    /// the PLE block added to streams 1..
    #[allow(clippy::too_many_arguments)]
    fn layer_altup(
        &self,
        li: usize,
        kv: &mut KvStore,
        s: &mut [f32],
        n: usize,
        rope: &RopeRows,
        ple_in: Option<&[f32]>,
    ) {
        let l = &self.layers[li];
        let au = l
            .altup
            .as_ref()
            .expect("gemma3n layer without altup tensors");
        crate::accel::set_current_layer_idx(li as u32);
        let d = self.d_model;
        let nd = n * d;
        let ni = au.n_in;
        let eps = self.eps;

        // Predict: stream j += sum_i c[j][i] * stream i, c from the router on stream 0.
        let modal = self.altup_modalities(au, &s[..nd], n);
        let coef: Vec<f32> = modal
            .chunks(ni)
            .flat_map(|m| {
                (0..ni * ni)
                    .map(move |k| (0..ni).map(|t| au.predict[k * ni + t] * m[t]).sum::<f32>())
            })
            .collect();
        let mut pred = s.to_vec();
        for j in 0..ni {
            let src = &*s;
            pred[j * nd..(j + 1) * nd]
                .par_chunks_mut(d)
                .enumerate()
                .for_each(|(r, dst)| {
                    for i in 0..ni {
                        let w = coef[r * ni * ni + j * ni + i];
                        let x = &src[i * nd + r * d..i * nd + (r + 1) * d];
                        dst.iter_mut().zip(x).for_each(|(a, b)| *a += w * b);
                    }
                });
        }

        // The layer, on the predicted active stream.
        let mut h = pred[..nd].to_vec();
        let mut x = vec![0f32; nd];
        rows_rmsnorm(&h, &l.attn_norm, &mut x, d, eps);
        let lau = l.laurel.as_ref().map(|lr| {
            let mut t = vec![0f32; n * lr.rank];
            mm(&lr.l, &x, &mut t, lr.rank, d, n);
            let mut u = vec![0f32; nd];
            mm(&lr.r, &t, &mut u, d, lr.rank, n);
            rows_rmsnorm_inplace(&mut u, &lr.post_norm, d, eps);
            u.iter_mut().zip(&x).for_each(|(a, b)| *a += b);
            u
        });
        let mut o = self.attend(li, kv, &x, n, rope);
        if let Some(w) = &l.post_attn_norm {
            rows_rmsnorm_inplace(&mut o, w, d, eps);
        }
        h.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        if let Some(u) = lau {
            let c = std::f32::consts::FRAC_1_SQRT_2;
            h.iter_mut().zip(&u).for_each(|(a, b)| *a = (*a + b) * c);
        }
        rows_rmsnorm(&h, &l.ffn_norm, &mut x, d, eps);
        let f = self.ffn(li, &x, &h, n);
        h.iter_mut().zip(&f).for_each(|(a, b)| *a += b);

        // Correct: stream i = pred i + (h - pred 0) * (1 + c[i]), c from the router on h.
        let modal = self.altup_modalities(au, &h, n);
        let innov: Vec<f32> = h.iter().zip(&pred[..nd]).map(|(a, b)| a - b).collect();
        for i in 0..ni {
            s[i * nd..(i + 1) * nd]
                .par_chunks_mut(d)
                .zip(pred[i * nd..(i + 1) * nd].par_chunks(d))
                .enumerate()
                .for_each(|(r, (dst, p))| {
                    let m = &modal[r * ni..(r + 1) * ni];
                    let c = 1.0 + (0..ni).map(|t| au.correct[i * ni + t] * m[t]).sum::<f32>();
                    let inn = &innov[r * d..(r + 1) * d];
                    dst.iter_mut()
                        .zip(p)
                        .zip(inn)
                        .for_each(|((a, b), e)| *a = b + e * c);
                });
        }

        // PLE, gated by the scaled corrected stream 0, into the other streams.
        let mut first = s[..nd].to_vec();
        first.par_chunks_mut(d).for_each(|r| {
            r.iter_mut()
                .zip(&au.correct_scale)
                .for_each(|(a, b)| *a *= b)
        });
        if let Some(e) = self.ple_block(li, &first, n, ple_in) {
            for i in 1..ni {
                s[i * nd..(i + 1) * nd]
                    .iter_mut()
                    .zip(&e)
                    .for_each(|(a, b)| *a += b);
            }
        }
    }

    /// AltUp's router: `tanh(router · (rmsnorm(x) / d))`, `[n][n_in]`.
    fn altup_modalities(&self, au: &AltUpLayer, x: &[f32], n: usize) -> Vec<f32> {
        let d = self.d_model;
        let ni = au.n_in;
        let eps = self.eps;
        let mut out = vec![0f32; n * ni];
        out.par_chunks_mut(ni)
            .zip(x.par_chunks(d))
            .for_each(|(o, xr)| {
                let ss: f32 = xr.iter().map(|v| v * v).sum::<f32>() / d as f32;
                let s = 1.0 / (ss + eps).sqrt() / d as f32;
                for (e, oe) in o.iter_mut().enumerate() {
                    let w = &au.router[e * d..(e + 1) * d];
                    let dot: f32 = xr
                        .iter()
                        .zip(&au.router_norm)
                        .zip(w)
                        .map(|((a, b), c)| a * b * c)
                        .sum();
                    *oe = (dot * s).tanh();
                }
            });
        out
    }

    /// The AltUp streams of the embedding rows `h`: `h` itself, then each projection of
    /// it rescaled row by row to `h`'s RMS.
    fn altup_expand(&self, a: &AltUpModel, h: &[f32], n: usize) -> Vec<f32> {
        let d = self.d_model;
        let nd = n * d;
        let mut s = vec![0f32; (a.proj.len() + 1) * nd];
        s[..nd].copy_from_slice(h);
        let tgt = rows_rms(h, d);
        crate::accel::set_current_layer_idx(0);
        for (i, w) in a.proj.iter().enumerate() {
            let blk = &mut s[(i + 1) * nd..(i + 2) * nd];
            mm(w, h, blk, d, d, n);
            rescale_rows(blk, &tgt, d);
        }
        s
    }

    /// Back to one residual: the mean of stream 0 and each other stream's unembedding
    /// projection rescaled to stream 0's RMS.
    fn altup_collapse(&self, a: &AltUpModel, s: &[f32], h: &mut [f32], n: usize) {
        let d = self.d_model;
        let nd = n * d;
        h.copy_from_slice(&s[..nd]);
        let tgt = rows_rms(&s[..nd], d);
        crate::accel::set_current_layer_idx(0);
        let mut u = vec![0f32; nd];
        for (i, w) in a.unembd.iter().enumerate() {
            mm(w, &s[(i + 1) * nd..(i + 2) * nd], &mut u, d, d, n);
            rescale_rows(&mut u, &tgt, d);
            h.iter_mut().zip(&u).for_each(|(a, b)| *a += b);
        }
        let inv = 1.0 / (a.unembd.len() + 1) as f32;
        h.iter_mut().for_each(|a| *a *= inv);
    }

    /// Layer `li`'s FFN of its normed input `x` (`r` = the residual it was normed from,
    /// which Gemma 4's experts norm themselves), post-FFN norm included.
    fn ffn(&self, li: usize, x: &[f32], r: &[f32], n: usize) -> Vec<f32> {
        let l = &self.layers[li];
        let d = self.d_model;
        let mut f = vec![0f32; n * d];
        match &l.ffn {
            GenFfn::Dense(m) => self.mlp_sparse(m, x, n, &mut f, l.sparsity),
            GenFfn::Moe(m) => self.moe(m, x, n, &mut f),
            GenFfn::Gemma4Moe(m) => self.gemma4_moe(m, r, x, n, &mut f),
        }
        if trace_on() && li == 0 {
            trace("  l0 ffn_norm(h)", &x[(n - 1) * d..]);
            trace("  l0 ffn", &f[(n - 1) * d..]);
        }
        if let Some(w) = &l.post_ffn_norm {
            rows_rmsnorm_inplace(&mut f, w, d, self.eps);
        }
        f
    }

    /// Layer `li`'s PLE block of the rows `src`: `post_norm(proj(gelu(inp_gate src) *
    /// this layer's slice of the PLE inputs))` — `None` without one.
    fn ple_block(
        &self,
        li: usize,
        src: &[f32],
        n: usize,
        ple_in: Option<&[f32]>,
    ) -> Option<Vec<f32>> {
        let (p, pin, pl) = (self.layers[li].ple.as_ref()?, ple_in?, self.ple.as_ref()?);
        let d = self.d_model;
        let pd = pl.dim;
        let w = self.layers.len() * pd;
        let mut g = vec![0f32; n * pd];
        mm(&p.inp_gate, src, &mut g, pd, d, n);
        for r in 0..n {
            let x = &pin[r * w + li * pd..r * w + (li + 1) * pd];
            k::gelu_tanh_mul_inplace_f32(&mut g[r * pd..(r + 1) * pd], x);
        }
        let mut e = vec![0f32; n * d];
        mm(&p.proj, &g, &mut e, d, pd, n);
        rows_rmsnorm_inplace(&mut e, &p.post_norm, d, self.eps);
        Some(e)
    }

    /// Attention of layer `li` over its normed input `x`: q / k / v (k / v only where
    /// the layer writes its own K/V), the K/V write, scores over the visible keys, and
    /// the output projection — before any post-attention norm.
    fn attend(
        &self,
        li: usize,
        kv: &mut KvStore,
        x: &[f32],
        n: usize,
        rope: &RopeRows,
    ) -> Vec<f32> {
        let pos0 = rope.pos0;
        debug_assert_eq!(rope.n, n);
        let l = &self.layers[li];
        let d = self.d_model;
        let hd = l.hd;
        let (nh, nkv) = (l.n_heads, l.n_kv);
        let (nq, nk) = (nh * hd, nkv * hd);
        let eps = self.eps;
        let mut q = vec![0f32; n * nq];
        // q / k / v over one quantization of x (k / v only where the layer writes its own
        // K/V); V is Gemma 4's full layers' RAW K projection where it has no wv
        let kv_rows = match l.wk.as_ref().filter(|_| l.writes_kv) {
            Some(wk) => {
                let mut kk = vec![0f32; n * nk];
                match &l.wv {
                    Some(wv) => {
                        let mut v = vec![0f32; n * nk];
                        mm_multi(&[&l.wq, wk, wv], x, &mut [&mut q, &mut kk, &mut v], d, n);
                        Some((kk, v))
                    }
                    None => {
                        mm_multi(&[&l.wq, wk], x, &mut [&mut q, &mut kk], d, n);
                        let v = kk.clone();
                        Some((kk, v))
                    }
                }
            }
            None => {
                mm(&l.wq, x, &mut q, nq, d, n);
                None
            }
        };
        let tr = trace_on() && li == 0;
        if tr {
            trace("  l0 attn_norm(x)", &x[(n - 1) * d..]);
            trace("  l0 q", &q[(n - 1) * nq..]);
        }
        // this layer's table's (cos, sin) rows, shared by q and k and every layer on it
        let cs = l.rope.map(|t| (rope.rows(t), self.rope_tables[t].len()));
        let q_post = |(r, qr): (usize, &mut [f32])| {
            let pos = (pos0 + r) as u32;
            add_bias(qr, l.bq.as_deref());
            if let Some(w) = &l.q_norm {
                heads_rmsnorm(qr, Some(w), hd, eps);
            }
            if let Some((cs, half)) = cs {
                k::rope_apply_cs(qr, nh, hd, half, &cs[r * 2 * half..(r + 1) * 2 * half]);
            }
            if l.qk_l2 {
                heads_rmsnorm(qr, None, hd, eps);
            }
            if let Some((a, f)) = l.nope_temp {
                let t = 1.0 + a * (1.0 + ((pos as f32 + 1.0) / f).floor()).ln();
                qr.iter_mut().for_each(|z| *z *= t);
            }
        };
        if n < PAR_MIN_ROWS {
            q.chunks_mut(nq).enumerate().for_each(q_post);
        } else {
            q.par_chunks_mut(nq).enumerate().for_each(q_post);
        }
        if let Some((mut kk, mut v)) = kv_rows {
            if tr {
                trace("  l0 k", &kk[(n - 1) * nk..]);
                trace("  l0 v", &v[(n - 1) * nk..]);
            }
            let kv_post = |(r, (kr, vr)): (usize, (&mut [f32], &mut [f32]))| {
                add_bias(kr, l.bk.as_deref());
                add_bias(vr, l.bv.as_deref());
                if let Some(w) = &l.k_norm {
                    heads_rmsnorm(kr, Some(w), hd, eps);
                }
                if let Some((cs, half)) = cs {
                    k::rope_apply_cs(kr, nkv, hd, half, &cs[r * 2 * half..(r + 1) * 2 * half]);
                }
                if l.qk_l2 {
                    heads_rmsnorm(kr, None, hd, eps);
                }
                if l.v_norm {
                    heads_rmsnorm(vr, None, hd, eps);
                }
            };
            if n < PAR_MIN_ROWS {
                kk.chunks_mut(nk)
                    .zip(v.chunks_mut(nk))
                    .enumerate()
                    .for_each(kv_post);
            } else {
                kk.par_chunks_mut(nk)
                    .zip(v.par_chunks_mut(nk))
                    .enumerate()
                    .for_each(kv_post);
            }
            let t = hprof::begin();
            kv.reserve(pos0 + n);
            for r in 0..n {
                kv.write(
                    pos0 + r,
                    &kk[r * nk..(r + 1) * nk],
                    &v[r * nk..(r + 1) * nk],
                );
            }
            hprof::end(t, || "kv write".into());
        }
        let mut a = vec![0f32; n * nq];
        let t = hprof::begin();
        if !self.attend_tiled(li, kv, &q, &mut a, n, pos0) {
            self.attend_scalar(li, kv, &q, &mut a, n, pos0);
        }
        hprof::end(t, || "attn".into());
        let mut o = vec![0f32; n * d];
        mm(&l.wo, &a, &mut o, d, nq, n);
        if tr {
            trace("  l0 attn", &a[(n - 1) * nq..]);
            trace("  l0 o", &o[(n - 1) * d..]);
        }
        o
    }

    /// Attention of the `n` query rows `q` (positions `pos0..`) over layer `li`'s K/V into
    /// `a` on the shared tiled CPU kernels (`attn_tiled`: key tiles converted from f16 once,
    /// rows paired, spread over the pool), which take this forward's scale, soft-cap,
    /// window, chunk, sinks and ring cache. False where they do not run (no AVX2 / NEON, a
    /// head width they do not take, a query-head count no multiple of the kv heads').
    fn attend_tiled(
        &self,
        li: usize,
        kv: &KvStore,
        q: &[f32],
        a: &mut [f32],
        n: usize,
        pos0: usize,
    ) -> bool {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            use half::slice::HalfFloatSliceExt;
            use k::attn_tiled as at;
            let l = &self.layers[li];
            let (nh, nkv, hd) = (l.n_heads, l.n_kv, l.hd);
            if !at::usable(hd) || nkv == 0 || nh % nkv != 0 {
                return false;
            }
            let layout = at::Layout::position_major(nkv, hd, kv.ring.unwrap_or(0));
            let opts = at::Opts {
                scale: self.attn_scale,
                softcap: self.attn_softcap.unwrap_or(0.0),
                window: l.window.unwrap_or(0),
                chunk: l.chunk.unwrap_or(0),
                sinks: l.sinks.as_deref(),
                future: self.future(l),
            };
            let (kb, vb): (&[u16], &[u16]) = (kv.k.reinterpret_cast(), kv.v.reinterpret_cast());
            if n == 1 {
                at::decode_half_ex(q, kb, vb, false, a, nh, nkv, hd, layout, pos0 + 1, opts);
            } else {
                at::prefill_half_ex(q, kb, vb, false, a, nh, nkv, hd, layout, pos0, n, opts);
            }
            true
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = (li, kv, q, a, n, pos0);
            false
        }
    }

    /// [`Self::attend_tiled`]'s scalar form: one (row, head) a task, the keys one at a
    /// time.
    fn attend_scalar(
        &self,
        li: usize,
        kv: &KvStore,
        q: &[f32],
        a: &mut [f32],
        n: usize,
        pos0: usize,
    ) {
        let l = &self.layers[li];
        let hd = l.hd;
        let (nh, nkv) = (l.n_heads, l.n_kv);
        let nq = nh * hd;
        debug_assert_eq!(a.len(), n * nq);
        let group = (nh / nkv).max(1);
        let kv_ro = kv;
        a.par_chunks_mut(hd).enumerate().for_each(|(idx, out)| {
            let (r, head) = (idx / nh, idx % nh);
            let p = pos0 + r;
            let lo = l.window.map_or(0, |w| (p + 1).saturating_sub(w));
            let lo = l.chunk.map_or(lo, |c| lo.max(p / c * c));
            let hi = p.saturating_add(self.future(l)).min(pos0 + n - 1);
            let qv = &q[r * nq + head * hd..r * nq + (head + 1) * hd];
            let goff = (head / group).min(nkv - 1) * hd;
            let mut scores = Vec::with_capacity(hi + 1 - lo);
            let mut mx = f32::NEG_INFINITY;
            for j in lo..=hi {
                let o = kv_ro.slot(j) * kv_ro.row + goff;
                let kr = &kv_ro.k[o..o + hd];
                let mut dot = 0f32;
                for t in 0..hd {
                    dot += qv[t] * kr[t].to_f32();
                }
                let mut s = dot * self.attn_scale;
                if let Some(c) = self.attn_softcap {
                    s = c * (s / c).tanh();
                }
                mx = mx.max(s);
                scores.push(s);
            }
            let sink = l.sinks.as_ref().map(|s| s[head]);
            if let Some(sv) = sink {
                mx = mx.max(sv);
            }
            let mut denom = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - mx).exp();
                denom += *s;
            }
            if let Some(sv) = sink {
                denom += (sv - mx).exp();
            }
            out.fill(0.0);
            for (jj, &wgt) in scores.iter().enumerate() {
                let o = kv_ro.slot(lo + jj) * kv_ro.row + goff;
                let vr = &kv_ro.v[o..o + hd];
                for t in 0..hd {
                    out[t] += wgt * vr[t].to_f32();
                }
            }
            let inv_d = 1.0 / denom;
            out.iter_mut().for_each(|z| *z *= inv_d);
        });
    }

    /// Gemma 4 26B-A4B: the dense branch (on `x = ffn_norm(r)`) normed, plus the routed
    /// experts on `pre_norm(r)` — routed by a softmax over `rms(r) * router_scale *
    /// d^-1/2`, the top-k weights renormalized and scaled per expert — normed; the
    /// caller applies `post_ffw_norm` to the sum.
    fn gemma4_moe(&self, m: &Gemma4Moe, r: &[f32], x: &[f32], n: usize, out: &mut [f32]) {
        let d = self.d_model;
        let eps = self.eps;
        self.mlp(&m.dense, x, n, out);
        rows_rmsnorm_inplace(out, &m.post_dense, d, eps);
        let s = 1.0 / (d as f32).sqrt();
        let mut z = vec![0f32; n * d];
        z.par_chunks_mut(d)
            .zip(r.par_chunks(d))
            .for_each(|(zr, rr)| {
                let ss: f32 = rr.iter().map(|v| v * v).sum::<f32>() / d as f32;
                let inv = 1.0 / (ss + eps).sqrt();
                zr.iter_mut()
                    .zip(rr)
                    .zip(&m.router_scale)
                    .for_each(|((a, b), c)| *a = b * inv * c * s);
            });
        let ne = m.gate_up.len();
        let mut lg = vec![0f32; n * ne];
        mm(&m.router, &z, &mut lg, ne, d, n);
        let mut rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        for row in 0..n {
            let l = &lg[row * ne..(row + 1) * ne];
            let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = l.iter().map(|&v| (v - mx).exp()).collect();
            let idx = crate::moe::top_k_desc(&p, m.top_k);
            let t: f32 = idx.iter().map(|&e| p[e]).sum();
            for e in idx {
                rows[e].push((row, p[e] / t * m.expert_scale[e]));
            }
        }
        let mut u = vec![0f32; n * d];
        rows_rmsnorm(r, &m.pre_norm, &mut u, d, eps);
        let mut f2 = vec![0f32; n * d];
        run_routed(
            &rows,
            &u,
            d,
            m.d_ff,
            false,
            &|e| (&m.gate_up[e], None, &m.down[e]),
            &|_, gr, ur, a| {
                a.copy_from_slice(gr);
                k::gelu_tanh_mul_inplace_f32(a, ur);
            },
            &|_| 1.0,
            &mut f2,
        );
        rows_rmsnorm_inplace(&mut f2, &m.post_experts, d, eps);
        out.iter_mut().zip(&f2).for_each(|(a, b)| *a += b);
    }

    fn mlp(&self, m: &GenMlp, x: &[f32], n: usize, out: &mut [f32]) {
        self.mlp_sparse(m, x, n, out, None);
    }

    /// [`Self::mlp`], the gate projection first cut by Gemma 3n's Gaussian top-k where
    /// `sparsity` is set: each row keeps `relu(g - (mean + sparsity * std))` (population
    /// std), the values above that quantile of a normal fit to the row.
    fn mlp_sparse(&self, m: &GenMlp, x: &[f32], n: usize, out: &mut [f32], sparsity: Option<f32>) {
        let d = self.d_model;
        let mut g = vec![0f32; n * m.d_ff];
        let mut u = vec![0f32; n * m.d_ff];
        mm_multi(&[&m.gate, &m.up], x, &mut [&mut g, &mut u], d, n);
        if let Some(z) = sparsity {
            g.par_chunks_mut(m.d_ff).for_each(|r| {
                let k = r.len() as f32;
                let mean = r.iter().sum::<f32>() / k;
                let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / k;
                let cut = mean + var.sqrt() * z;
                r.iter_mut().for_each(|v| *v = (*v - cut).max(0.0));
            });
        }
        self.act_mul(&mut g, &u);
        mm(&m.down, &g, out, d, m.d_ff, n);
    }

    /// `g = act(g) * u`.
    fn act_mul(&self, g: &mut [f32], u: &[f32]) {
        // Over the pool in pieces: a prefill's `n * d_ff` products (3.5M a layer for a
        // 512-token Gemma 3 1B prefill) ran on one core between GEMMs that use them all.
        // A short input's few thousand go over the spin pool, still spinning from the GEMM
        // before. GeGLU runs the SIMD GELU (a `tanh` a product had cost ~20 ns).
        const PIECE: usize = 1 << 14;
        const SMALL_PIECE: usize = 1 << 11;
        let t = hprof::begin();
        let act = self.act;
        let f = move |(g, u): (&mut [f32], &[f32])| match act {
            Act::Silu => g
                .iter_mut()
                .zip(u)
                .for_each(|(a, b)| *a = *a / (1.0 + (-*a).exp()) * b),
            Act::GeluTanh => k::gelu_tanh_mul_inplace_f32(g, u),
        };
        let len = g.len();
        if len < 16 * PIECE {
            let gp = SyncPtr(g.as_mut_ptr());
            k::spin_pool::par_for(len.div_ceil(SMALL_PIECE), |i| {
                let lo = i * SMALL_PIECE;
                let hi = (lo + SMALL_PIECE).min(len);
                // SAFETY: piece `i` is `lo..hi` of `g`, disjoint from every other task's.
                let gs = unsafe { std::slice::from_raw_parts_mut(gp.get().add(lo), hi - lo) };
                f((gs, &u[lo..hi]));
            });
        } else {
            g.par_chunks_mut(PIECE).zip(u.par_chunks(PIECE)).for_each(f);
        }
        hprof::end(t, || "act".into());
    }

    fn moe(&self, m: &GenMoe, x: &[f32], n: usize, out: &mut [f32]) {
        let d = self.d_model;
        let ne = m.gate.len();
        let mut lg = vec![0f32; n * ne];
        mm(&m.router, x, &mut lg, ne, d, n);
        let mut rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        for r in 0..n {
            for (e, w) in route(m, &lg[r * ne..(r + 1) * ne]) {
                rows[e].push((r, w));
            }
        }
        out.fill(0.0);
        let scales_input = m.kind == Router::SigmoidScalesInput;
        run_routed(
            &rows,
            x,
            d,
            m.d_ff,
            scales_input,
            &|e| (&m.gate[e], Some(&m.up[e]), &m.down[e]),
            &|_, g, u, a| {
                a.copy_from_slice(g);
                self.act_mul(a, u);
            },
            &|_| 1.0,
            out,
        );
        if let Some(sh) = &m.shared {
            let mut y = vec![0f32; n * d];
            self.mlp(sh, x, n, &mut y);
            out.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
        }
    }
}

/// One row's router picks `(expert, weight)`; ties go to the lower index.
fn route(m: &GenMoe, lg: &[f32]) -> Vec<(usize, f32)> {
    let ne = lg.len();
    let pick = |key: &dyn Fn(usize) -> f32| crate::moe::top_k_by(ne, m.top_k, key);
    let sig = |z: f32| 1.0 / (1.0 + (-z).exp());
    let mut out: Vec<(usize, f32)> = match m.kind {
        Router::Softmax { norm } => {
            let mx = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = lg.iter().map(|&z| (z - mx).exp()).collect();
            let s: f32 = p.iter().sum();
            let idx = pick(&|e| p[e]);
            let mut w: Vec<(usize, f32)> = idx.iter().map(|&e| (e, p[e] / s)).collect();
            if norm {
                let t: f32 = w.iter().map(|x| x.1).sum();
                w.iter_mut().for_each(|x| x.1 /= t);
            }
            w
        }
        Router::Sigmoid { norm } => {
            let s: Vec<f32> = lg.iter().map(|&z| sig(z)).collect();
            let b = m.bias.as_deref();
            let idx = pick(&|e| s[e] + b.map_or(0.0, |b| b[e]));
            let mut w: Vec<(usize, f32)> = idx.iter().map(|&e| (e, s[e])).collect();
            if norm {
                let t: f32 = w.iter().map(|x| x.1).sum::<f32>() + 1e-20;
                w.iter_mut().for_each(|x| x.1 /= t);
            }
            w
        }
        Router::SigmoidScalesInput => pick(&|e| lg[e])
            .into_iter()
            .map(|e| (e, sig(lg[e])))
            .collect(),
    };
    if m.scale != 1.0 && m.kind != Router::SigmoidScalesInput {
        out.iter_mut().for_each(|x| x.1 *= m.scale);
    }
    out
}

/// A routed expert's activation of one row: `(expert, gate, up, out)`, `ff` each.
pub(crate) type ExpertAct<'f> = dyn Fn(usize, &[f32], &[f32], &mut [f32]) + 'f;

/// One routed expert for [`experts_one_row`]: `gate` is the fused `[2 ff, d]` gate | up
/// (gate rows first) where `up` is `None`; `x` its input row.
pub(crate) struct ExpertRef<'a> {
    pub gate: &'a Tensor,
    pub up: Option<&'a Tensor>,
    pub down: &'a Tensor,
    pub x: &'a [f32],
}

/// A routed FFN's picked experts over ONE row each (decode): every gate / up in as few
/// dispatch calls as take them (eight matrices, eight inputs a call — each input
/// quantized once, every matrix's rows in one parallel call), `act(i, gate, up, out)`
/// writing expert i's activation (`ff` each), then the downs over their own activations
/// the same way — two or three pool joins a layer where each expert took two or three.
/// Every output has the bits of its own [`mm`]. Returns the experts' outputs, `d` each, in
/// order.
pub(crate) fn experts_one_row(es: &[ExpertRef], d: usize, ff: usize, act: &ExpertAct) -> Vec<f32> {
    let k = es.len();
    let mut gu = vec![0f32; k * 2 * ff];
    let mut a = vec![0f32; k * ff];
    let mut y = vec![0f32; k * d];
    if mm_check().is_some() {
        // the per-matrix path, which grades each projection
        for (i, e) in es.iter().enumerate() {
            let o = &mut gu[i * 2 * ff..(i + 1) * 2 * ff];
            match e.up {
                None => mm(e.gate, e.x, o, 2 * ff, d, 1),
                Some(u) => {
                    let (og, ou) = o.split_at_mut(ff);
                    mm(e.gate, e.x, og, ff, d, 1);
                    mm(u, e.x, ou, ff, d, 1);
                }
            }
            let (g, u) = gu[i * 2 * ff..(i + 1) * 2 * ff].split_at(ff);
            act(i, g, u, &mut a[i * ff..(i + 1) * ff]);
            mm(
                e.down,
                &a[i * ff..(i + 1) * ff],
                &mut y[i * d..(i + 1) * d],
                d,
                ff,
                1,
            );
        }
        return y;
    }
    let mut xs: Vec<&[f32]> = Vec::new();
    let mut ws: Vec<&Tensor> = Vec::new();
    let mut xi: Vec<usize> = Vec::new();
    let mut ms: Vec<usize> = Vec::new();
    let mut outs: Vec<&mut [f32]> = Vec::new();
    for (e, o) in es.iter().zip(gu.chunks_mut(2 * ff)) {
        let j = match xs.iter().position(|x| std::ptr::eq(*x, e.x)) {
            Some(j) => j,
            None => {
                xs.push(e.x);
                xs.len() - 1
            }
        };
        match e.up {
            None => {
                ws.push(e.gate);
                xi.push(j);
                ms.push(2 * ff);
                outs.push(o);
            }
            Some(u) => {
                let (og, ou) = o.split_at_mut(ff);
                ws.extend([e.gate, u]);
                xi.extend([j, j]);
                ms.extend([ff, ff]);
                outs.extend([og, ou]);
            }
        }
    }
    mm_rows(&ws, &xs, &xi, &mut outs, &ms, d);
    drop(outs);
    for (i, (g, u)) in gu.chunks(2 * ff).map(|r| r.split_at(ff)).enumerate() {
        act(i, g, u, &mut a[i * ff..(i + 1) * ff]);
    }
    let ws: Vec<&Tensor> = es.iter().map(|e| e.down).collect();
    let xs: Vec<&[f32]> = a.chunks(ff).collect();
    let xi: Vec<usize> = (0..k).collect();
    let mut outs: Vec<&mut [f32]> = y.chunks_mut(d).collect();
    mm_rows(&ws, &xs, &xi, &mut outs, &vec![d; k], ff);
    drop(outs);
    y
}

/// One routed expert's matrices: gate — the fused `[2 ff, d]` gate | up (gate rows first)
/// where up is `None` — up, down.
pub(crate) type ExpertMats<'a> = (&'a Tensor, Option<&'a Tensor>, &'a Tensor);

/// Like [`run_routed`], but accepts an optional expert cache for on-demand decoding.
/// When `cache` is `Some`, experts are decoded from the cache (which may decode from
/// a .strata file on first access) and passed as owned Tensors. When `None`, uses
/// the pre-loaded borrowed-reference path identical to [`run_routed`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_routed_with_cache<'a>(
    rows: &[Vec<(usize, f32)>],
    x: &[f32],
    d: usize,
    ff: usize,
    weight_input: bool,
    cache: Option<&crate::expert_cache::ExpertCache>,
    layer_idx: usize,
    mats_preloaded: &'a dyn Fn(usize) -> ExpertMats<'a>,
    act: &ExpertAct,
    out_scale: &dyn Fn(usize) -> f32,
    out: &mut [f32],
) {
    let picked: Vec<usize> = (0..rows.len()).filter(|&e| !rows[e].is_empty()).collect();
    if picked.is_empty() {
        return;
    }

    // If cache is present, decode experts on-demand into a temporary buffer.
    // Otherwise, use the pre-loaded path (identical to run_routed).
    let owned_tensors: Vec<(Tensor, Option<Tensor>, Tensor)> = if let Some(cache) = cache {
        picked
            .iter()
            .map(|&e| {
                cache
                    .get_expert(layer_idx, e)
                    .unwrap_or_else(|err| {
                        panic!("expert cache decode failed for layer {layer_idx} expert {e}: {err}")
                    })
            })
            .collect()
    } else {
        // Pre-loaded path: borrow from the provided closure.
        // We need to collect them into owned form for uniform handling below.
        picked
            .iter()
            .map(|&e| {
                let (gate, up, down) = mats_preloaded(e);
                // Clone to own — this is the fallback when no cache is present.
                // In practice, the pre-loaded path should use run_routed directly.
                (gate.clone(), up.cloned(), down.clone())
            })
            .collect()
    };

    let add = |out: &mut [f32], y: &mut [f32], e: usize, wgt: f32| {
        let s = out_scale(e);
        if s != 1.0 {
            y.iter_mut().for_each(|a| *a *= s);
        }
        let wgt = if weight_input { 1.0 } else { wgt };
        out.iter_mut()
            .zip(y.iter())
            .for_each(|(a, b)| *a += wgt * b);
    };

    if x.len() == d {
        let scaled: Vec<Vec<f32>> = if weight_input {
            picked
                .iter()
                .map(|&e| x.iter().map(|&b| b * rows[e][0].1).collect())
                .collect()
        } else {
            Vec::new()
        };
        let refs: Vec<ExpertRef> = picked
            .iter()
            .enumerate()
            .map(|(i, &e)| {
                let (gate, up, down) = &owned_tensors[i];
                let x = if weight_input { &scaled[i][..] } else { x };
                ExpertRef {
                    gate: gate,
                    up: up.as_ref(),
                    down: down,
                    x,
                }
            })
            .collect();
        let mut y = experts_one_row(&refs, d, ff, &|i, g, u, a| act(picked[i], g, u, a));
        for (i, &e) in picked.iter().enumerate() {
            add(&mut out[..d], &mut y[i * d..(i + 1) * d], e, rows[e][0].1);
        }
        return;
    }

    for (i, &e) in picked.iter().enumerate() {
        let picks = &rows[e];
        let c = picks.len();
        let mut xin = vec![0f32; c * d];
        for (j, &(r, w)) in picks.iter().enumerate() {
            let src = &x[r * d..(r + 1) * d];
            let dst = &mut xin[j * d..(j + 1) * d];
            if weight_input {
                dst.iter_mut().zip(src).for_each(|(a, b)| *a = b * w);
            } else {
                dst.copy_from_slice(src);
            }
        }
        let (gw, uw, dw) = &owned_tensors[i];
        let mut a = vec![0f32; c * ff];
        match uw {
            None => {
                let mut gu = vec![0f32; c * 2 * ff];
                mm(gw, &xin, &mut gu, 2 * ff, d, c);
                for (j, r) in gu.chunks(2 * ff).enumerate() {
                    let (g, u) = r.split_at(ff);
                    act(e, g, u, &mut a[j * ff..(j + 1) * ff]);
                }
            }
            Some(uw) => {
                let mut g = vec![0f32; c * ff];
                let mut u = vec![0f32; c * ff];
                mm(gw, &xin, &mut g, ff, d, c);
                mm(uw, &xin, &mut u, ff, d, c);
                for (j, (g, u)) in g.chunks(ff).zip(u.chunks(ff)).enumerate() {
                    act(e, g, u, &mut a[j * ff..(j + 1) * ff]);
                }
            }
        }
        let mut y = vec![0f32; c * d];
        mm(dw, &a, &mut y, d, ff, c);
        for (j, &(r, w)) in picks.iter().enumerate() {
            add(
                &mut out[r * d..(r + 1) * d],
                &mut y[j * d..(j + 1) * d],
                e,
                w,
            );
        }
    }
}

/// A routed FFN's experts over `x` (`[n][d]`), added into `out`: `rows[e]` = expert e's
/// (row, weight) picks, run in expert order; `mats(e)` its matrices; `act(e, gate, up,
/// out)` its activation of one row (`ff` each); `out_scale(e)` multiplies its output rows
/// where it is not 1, before the pick's weight does. `weight_input`: the weight scales the
/// expert's INPUT row instead, and not its output. One row (decode) runs every picked
/// expert as a few multi-matrix calls ([`experts_one_row`]); more, each expert's rows as
/// one batched GEMM. The same bits as one [`mm`] a matrix.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_routed<'a>(
    rows: &[Vec<(usize, f32)>],
    x: &[f32],
    d: usize,
    ff: usize,
    weight_input: bool,
    mats: &dyn Fn(usize) -> ExpertMats<'a>,
    act: &ExpertAct,
    out_scale: &dyn Fn(usize) -> f32,
    out: &mut [f32],
) {
    let picked: Vec<usize> = (0..rows.len()).filter(|&e| !rows[e].is_empty()).collect();
    if picked.is_empty() {
        return;
    }
    let add = |out: &mut [f32], y: &mut [f32], e: usize, wgt: f32| {
        let s = out_scale(e);
        if s != 1.0 {
            y.iter_mut().for_each(|a| *a *= s);
        }
        let wgt = if weight_input { 1.0 } else { wgt };
        out.iter_mut()
            .zip(y.iter())
            .for_each(|(a, b)| *a += wgt * b);
    };
    if x.len() == d {
        let scaled: Vec<Vec<f32>> = if weight_input {
            picked
                .iter()
                .map(|&e| x.iter().map(|&b| b * rows[e][0].1).collect())
                .collect()
        } else {
            Vec::new()
        };
        let refs: Vec<ExpertRef> = picked
            .iter()
            .enumerate()
            .map(|(i, &e)| {
                let (gate, up, down) = mats(e);
                let x = if weight_input { &scaled[i][..] } else { x };
                ExpertRef { gate, up, down, x }
            })
            .collect();
        let mut y = experts_one_row(&refs, d, ff, &|i, g, u, a| act(picked[i], g, u, a));
        for (i, &e) in picked.iter().enumerate() {
            add(&mut out[..d], &mut y[i * d..(i + 1) * d], e, rows[e][0].1);
        }
        return;
    }
    for &e in &picked {
        let picks = &rows[e];
        let c = picks.len();
        let mut xin = vec![0f32; c * d];
        for (i, &(r, w)) in picks.iter().enumerate() {
            let src = &x[r * d..(r + 1) * d];
            let dst = &mut xin[i * d..(i + 1) * d];
            if weight_input {
                dst.iter_mut().zip(src).for_each(|(a, b)| *a = b * w);
            } else {
                dst.copy_from_slice(src);
            }
        }
        let (gw, uw, dw) = mats(e);
        let mut a = vec![0f32; c * ff];
        match uw {
            None => {
                let mut gu = vec![0f32; c * 2 * ff];
                mm(gw, &xin, &mut gu, 2 * ff, d, c);
                for (i, r) in gu.chunks(2 * ff).enumerate() {
                    let (g, u) = r.split_at(ff);
                    act(e, g, u, &mut a[i * ff..(i + 1) * ff]);
                }
            }
            Some(uw) => {
                let mut g = vec![0f32; c * ff];
                let mut u = vec![0f32; c * ff];
                mm(gw, &xin, &mut g, ff, d, c);
                mm(uw, &xin, &mut u, ff, d, c);
                for (i, (g, u)) in g.chunks(ff).zip(u.chunks(ff)).enumerate() {
                    act(e, g, u, &mut a[i * ff..(i + 1) * ff]);
                }
            }
        }
        let mut y = vec![0f32; c * d];
        mm(dw, &a, &mut y, d, ff, c);
        for (i, &(r, w)) in picks.iter().enumerate() {
            add(
                &mut out[r * d..(r + 1) * d],
                &mut y[i * d..(i + 1) * d],
                e,
                w,
            );
        }
    }
}

/// `ws[i] · xs[xi[i]]` into `outs[i]` (`ms[i]` rows of `kd`), one row each, in groups of
/// at most eight matrices over at most eight inputs
/// ([`crate::llama_arch::matvec_tensor_dispatch_multi_x`]).
fn mm_rows(
    ws: &[&Tensor],
    xs: &[&[f32]],
    xi: &[usize],
    outs: &mut [&mut [f32]],
    ms: &[usize],
    kd: usize,
) {
    let mut i = 0;
    while i < ws.len() {
        let mut loc: Vec<usize> = Vec::new();
        let mut j = i;
        while j < ws.len() && j - i < 8 {
            if !loc.contains(&xi[j]) {
                if loc.len() == 8 {
                    break;
                }
                loc.push(xi[j]);
            }
            j += 1;
        }
        let gx: Vec<&[f32]> = loc.iter().map(|&g| xs[g]).collect();
        let gi: Vec<usize> = xi[i..j]
            .iter()
            .map(|g| loc.iter().position(|l| l == g).unwrap_or(0))
            .collect();
        crate::llama_arch::matvec_tensor_dispatch_multi_x(
            &ws[i..j],
            &gx,
            &gi,
            &mut outs[i..j],
            &ms[i..j],
            kd,
        );
        i = j;
    }
}

#[inline]
pub(crate) fn mm(w: &Tensor, x: &[f32], out: &mut [f32], m: usize, kd: usize, n: usize) {
    let t = hprof::begin();
    if n == 1 {
        matvec_tensor_dispatch(w, x, out, m, kd);
    } else {
        matvec_tensor_batched_dispatch(w, x, out, m, kd, n);
    }
    hprof::end(t, || format!("mm {m}x{kd}"));
    if let Some(thr) = mm_check() {
        mm_check_one(w, x, out, m, kd, n, thr);
    }
}

/// [`mm`] of several matrices over the same input rows `x` (`outs[i]` `[n][rows_i]`): one
/// row as one multi-matrix call, a batch through `matvec_tensors_batched_dispatch` — either
/// way the input quantized once for the CPU share, the same bits as a call a matrix.
pub(crate) fn mm_multi(ws: &[&Tensor], x: &[f32], outs: &mut [&mut [f32]], kd: usize, n: usize) {
    let ms: Vec<usize> = outs.iter().map(|o| o.len() / n).collect();
    let t = hprof::begin();
    if n == 1 {
        crate::llama_arch::matvec_tensor_dispatch_multi(ws, x, outs, &ms, kd);
    } else {
        crate::llama_arch::matvec_tensors_batched_dispatch(ws, x, outs, &ms, kd, n);
    }
    hprof::end(t, || {
        let rows: Vec<String> = ms.iter().map(|m| m.to_string()).collect();
        format!("mm {}x{kd}", rows.join("+"))
    });
    if let Some(thr) = mm_check() {
        for ((w, o), &m) in ws.iter().zip(outs.iter()).zip(&ms) {
            mm_check_one(w, x, o, m, kd, n, thr);
        }
    }
}

/// A projection a GGUF stores whole or split into parts whose outputs are its rows, in
/// order. One export fuses DeltaNet's q|k|v and z as `attn_qkv_gate`, beta and alpha as
/// `ssm_beta_alpha` and a hyper-connection's mix and injection rows as `hc_*_down_inject`;
/// unsloth's Qwen3.8-Flash-Next keeps each pair apart (`attn_qkv` + `attn_gate`, ...), with
/// the same rows. The model splits it into its row runs once, at load (`qwen4_arch`'s
/// `row_split`: views of the file's tensors), and runs those.
pub(crate) struct CatProj(Vec<Tensor>);

impl CatProj {
    /// `fused` where the file has it, else each of `parts`.
    pub(crate) fn load(gguf: &Gguf, fused: &str, parts: &[&str]) -> Result<Self, LlamaLoadError> {
        if gguf.tensor(fused).is_some() || parts.iter().any(|p| gguf.tensor(p).is_none()) {
            return Ok(CatProj(vec![load_weight(gguf, fused)?]));
        }
        parts
            .iter()
            .map(|p| load_weight(gguf, p))
            .collect::<Result<_, _>>()
            .map(CatProj)
    }

    #[cfg(test)]
    pub(crate) fn new(parts: Vec<Tensor>) -> Self {
        assert!(!parts.is_empty());
        CatProj(parts)
    }

    pub(crate) fn tensors(&self) -> &[Tensor] {
        &self.0
    }

    /// Output rows over an input of `kd`.
    pub(crate) fn rows(&self, kd: usize) -> usize {
        self.0.iter().map(|w| w.element_count() as usize / kd).sum()
    }
}

/// `RUSTLLAMA_MM_CHECK=<rel>`: recompute every projection of the per-layer forwards
/// (`GenModel`, Qwen4, GLM-5.3) in f64 from the dequantized weight and print (stderr) each
/// whose output is more than `rel` off in relative L2 — with the input's max |x| / rms, the
/// outlier ratio that decides what an int8 activation keeps. Finds the one matrix a lossy
/// kernel (int8 activations, a GPU path) gets wrong in a real model.
fn mm_check() -> Option<f64> {
    static C: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("RUSTLLAMA_MM_CHECK")
            .ok()
            .and_then(|v| v.parse().ok())
    })
}

#[cold]
fn mm_check_one(w: &Tensor, x: &[f32], out: &[f32], m: usize, kd: usize, n: usize, thr: f64) {
    use rustllama_gguf::dequant as dq;
    use rustllama_tensor::Dtype;
    let bytes = rustllama_tensor::as_bytes(w);
    let rb = bytes.len() / m.max(1);
    let deq: fn(&[u8], &mut [f32]) = match w.dtype {
        Dtype::F32 => |b, o| {
            o.iter_mut()
                .zip(b.as_chunks::<4>().0)
                .for_each(|(v, c)| *v = f32::from_le_bytes(*c))
        },
        Dtype::F16 => dq::dequant_f16,
        Dtype::Bf16 | Dtype::Bf16Raw => dq::dequant_bf16,
        Dtype::Q8_0Raw => dq::dequant_q8_0,
        Dtype::Q4_KRaw => dq::dequant_q4_k,
        Dtype::Q5_KRaw => dq::dequant_q5_k,
        Dtype::Q6_KRaw => dq::dequant_q6_k,
        _ => return,
    };
    if bytes.len() != rb * m {
        return;
    }
    let mut row = vec![0f32; kd];
    let (mut e2, mut r2) = (0f64, 0f64);
    for i in 0..m {
        deq(&bytes[i * rb..(i + 1) * rb], &mut row);
        for t in 0..n {
            let xr = &x[t * kd..(t + 1) * kd];
            let r: f64 = row.iter().zip(xr).map(|(a, b)| *a as f64 * *b as f64).sum();
            let d = out[t * m + i] as f64 - r;
            e2 += d * d;
            r2 += r * r;
        }
    }
    let rel = (e2 / r2.max(1e-300)).sqrt();
    if rel > thr {
        let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt();
        eprintln!(
            "[mm-check] {} {:?} {m}x{kd} n={n}: rel err {rel:.3e}, input max/rms {:.1}",
            w.name,
            w.dtype,
            amax / rms.max(1e-30)
        );
    }
}

fn add_bias(x: &mut [f32], b: Option<&[f32]>) {
    if let Some(b) = b {
        x.iter_mut().zip(b).for_each(|(a, c)| *a += c);
    }
}

/// The K/V-sharing tail's last-row prefill ([`GenModel`]'s `tail_from`): on unless
/// `RUSTLLAMA_GEN_SHARED_TAIL=0`.
fn shared_tail_on() -> bool {
    !std::env::var("RUSTLLAMA_GEN_SHARED_TAIL").is_ok_and(|v| v == "0")
}

/// `RUSTLLAMA_GEN_TRACE=1`: print each step's hidden-state RMS and non-finite count
/// (stderr) — a first look at a new family's numerics without a reference.
pub(crate) fn trace_on() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("RUSTLLAMA_GEN_TRACE").is_ok_and(|v| v == "1"))
}

pub(crate) fn trace(tag: &str, v: &[f32]) {
    let n = v.len().max(1);
    let bad = v.iter().filter(|x| !x.is_finite()).count();
    let ss: f64 = v
        .iter()
        .filter(|x| x.is_finite())
        .map(|&x| (x as f64) * (x as f64))
        .sum();
    let (mn, mx) = v
        .iter()
        .filter(|x| x.is_finite())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    eprintln!(
        "[gen-trace] {tag}: rms {:.4e} min {mn:.3e} max {mx:.3e} nonfinite {bad}/{n}",
        (ss / n as f64).sqrt()
    );
}

/// Each row's RMS, `sqrt(mean(x^2))` (no epsilon).
fn rows_rms(x: &[f32], d: usize) -> Vec<f32> {
    x.par_chunks(d)
        .map(|r| (r.iter().map(|v| v * v).sum::<f32>() / d as f32).sqrt())
        .collect()
}

/// Scale each row to the RMS `tgt[row]`; a row's own RMS is floored at `sqrt(1e-5)`.
fn rescale_rows(x: &mut [f32], tgt: &[f32], d: usize) {
    x.par_chunks_mut(d).zip(tgt).for_each(|(r, &t)| {
        let ms = (r.iter().map(|v| v * v).sum::<f32>() / d as f32).max(1e-5);
        let s = t / ms.sqrt();
        r.iter_mut().for_each(|v| *v *= s);
    });
}

/// `RUSTLLAMA_PHASE_PROFILE=1` on the host forwards: projections (by shape), attention and
/// the row stages timed on the calling thread and summed by label; an encoder prints its
/// table to stderr after every input (the device forwards have their own, `dev_seq::prof`).
mod hprof {
    use std::cell::RefCell;
    use std::time::Instant;

    thread_local! {
        static ACC: RefCell<Vec<(String, f64, u32)>> = const { RefCell::new(Vec::new()) };
    }

    pub(super) fn begin() -> Option<Instant> {
        rustllama_kernels_cuda::phase_prof::enabled().then(Instant::now)
    }

    pub(super) fn end(t: Option<Instant>, label: impl FnOnce() -> String) {
        let Some(t) = t else {
            return;
        };
        let us = t.elapsed().as_secs_f64() * 1e6;
        let label = label();
        ACC.with(|a| {
            let mut a = a.borrow_mut();
            match a.iter_mut().find(|o| o.0 == label) {
                Some(o) => {
                    o.1 += us;
                    o.2 += 1;
                }
                None => a.push((label, us, 1)),
            }
        });
    }

    /// Print (and clear) the table for a forward [`begin`] started at `t`.
    pub(super) fn print(tag: &str, t: Option<Instant>) {
        let Some(t) = t else {
            return;
        };
        let total = t.elapsed().as_secs_f64() * 1e6;
        let mut ops = ACC.with(|a| std::mem::take(&mut *a.borrow_mut()));
        ops.sort_by(|a, b| b.1.total_cmp(&a.1));
        let covered: f64 = ops.iter().map(|o| o.1).sum();
        eprintln!("[host-prof] {tag}: {total:.0} us");
        for (l, us, c) in &ops {
            eprintln!("[host-prof]   {l:<24} {us:>9.0} us  {c:>5}x");
        }
        eprintln!(
            "[host-prof]   {:<24} {:>9.0} us",
            "(other)",
            total - covered
        );
    }
}

/// A raw pointer the spin pool's tasks write disjoint pieces through.
#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
// SAFETY: each task writes only its own piece.
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}
impl SyncPtr {
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// Rows from which a per-row stage of these forwards fans out over the rayon pool; fewer
/// run on the calling thread. Each fan-out from outside the pool is an injection, worker
/// wake-ups and a blocking join, and a layer has about eight such stages around its GEMMs:
/// a short input spent more there than in the rows (EmbeddingGemma-300M, 8 tokens on the
/// 10-core Broadwell, ~17 ms a request of fixed cost with 20 threads, ~3 with one).
const PAR_MIN_ROWS: usize = 32;

fn rows_rmsnorm(x: &[f32], w: &[f32], y: &mut [f32], d: usize, eps: f32) {
    let t = hprof::begin();
    let f = |(yr, xr): (&mut [f32], &[f32])| k::rmsnorm_f32(xr, w, yr, eps);
    if x.len() < PAR_MIN_ROWS * d {
        y.chunks_mut(d).zip(x.chunks(d)).for_each(f);
    } else {
        y.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(f);
    }
    hprof::end(t, || "norm".into());
}

/// Σ v² in 8 lanes, so it vectorizes: a serial `f32` sum does not reassociate (~4 cycles an
/// element; a 768-wide row's norm was ~2 µs).
fn sum_sq8(v: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ch, rem) = v.as_chunks::<8>();
    for c in ch {
        for i in 0..8 {
            acc[i] += c[i] * c[i];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for &v in rem {
        s += v * v;
    }
    s
}

fn rows_rmsnorm_inplace(x: &mut [f32], w: &[f32], d: usize, eps: f32) {
    let t = hprof::begin();
    let f = |r: &mut [f32]| {
        let ss: f32 = sum_sq8(r) / d as f32;
        let s = 1.0 / (ss + eps).sqrt();
        r.iter_mut().zip(w).for_each(|(a, b)| *a = *a * s * b);
    };
    if x.len() < PAR_MIN_ROWS * d {
        x.chunks_mut(d).for_each(f);
    } else {
        x.par_chunks_mut(d).for_each(f);
    }
    hprof::end(t, || "norm".into());
}

/// RMSNorm each `hd`-wide head of `x` in place, by `w` (shared by every head) or
/// weightless.
fn heads_rmsnorm(x: &mut [f32], w: Option<&Vec<f32>>, hd: usize, eps: f32) {
    for head in x.chunks_mut(hd) {
        let ss: f32 = sum_sq8(head) / hd as f32;
        let s = 1.0 / (ss + eps).sqrt();
        match w {
            Some(w) => head.iter_mut().zip(w).for_each(|(a, b)| *a = *a * s * b),
            None => head.iter_mut().for_each(|a| *a *= s),
        }
    }
}

impl SeqModel for GenModel {
    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn new_state(&self) -> Box<dyn Any + Send> {
        Box::new(GenModel::new_state(self))
    }

    fn truncate(&self, state: &mut (dyn Any + Send), len: usize) -> bool {
        state
            .downcast_mut::<GenState>()
            .is_some_and(|st| st.truncate(len))
    }

    fn forward(&self, ids: &[i32], state: &mut (dyn Any + Send), logits: &mut [f32]) {
        let st = state
            .downcast_mut::<GenState>()
            .expect("GenModel::forward: state is not a GenState");
        self.forward_tokens(ids, st, logits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moe_stub(kind: Router, top_k: usize, bias: Option<Vec<f32>>) -> GenMoe {
        let z = || Tensor::zeros_cpu(rustllama_tensor::Dtype::F32, vec![1, 1]);
        GenMoe {
            router: z(),
            bias,
            gate: Vec::new(),
            up: Vec::new(),
            down: Vec::new(),
            d_ff: 1,
            top_k,
            kind,
            scale: 1.0,
            shared: None,
        }
    }

    #[test]
    fn sigmoid_router_selects_by_bias_weights_by_score() {
        // Expert 2 has the lowest score but a large selection bias: picked, weighted by
        // its own score (not score + bias), renormalized over the picks.
        let m = moe_stub(
            Router::Sigmoid { norm: true },
            2,
            Some(vec![0.0, 0.0, 5.0, 0.0]),
        );
        let lg = [2.0f32, 1.0, -1.0, 0.5];
        let p = route(&m, &lg);
        let s = |z: f32| 1.0 / (1.0 + (-z).exp());
        assert_eq!(p.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2, 0]);
        let t = s(-1.0) + s(2.0);
        assert!((p[0].1 - s(-1.0) / t).abs() < 1e-6);
        assert!((p[1].1 - s(2.0) / t).abs() < 1e-6);
    }

    #[test]
    fn llama4_router_takes_top_logit_and_its_sigmoid() {
        let m = moe_stub(Router::SigmoidScalesInput, 1, None);
        let p = route(&m, &[0.1f32, 3.0, -2.0]);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].0, 1);
        assert!((p[0].1 - 1.0 / (1.0 + (-3.0f32).exp())).abs() < 1e-6);
    }

    #[test]
    fn softmax_router_ties_go_to_lower_index() {
        let m = moe_stub(Router::Softmax { norm: true }, 2, None);
        let p = route(&m, &[1.0f32, 1.0, 1.0]);
        assert_eq!(p.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 1]);
        assert!((p[0].1 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn ring_store_keeps_window_plus_chunk() {
        let mut s = KvStore {
            k: Vec::new(),
            v: Vec::new(),
            row: 2,
            ring: Some(4),
        };
        s.reserve(3);
        assert_eq!(s.k.len(), 6);
        s.reserve(100);
        assert_eq!(s.k.len(), 8);
        s.write(5, &[1.0, 2.0], &[3.0, 4.0]);
        assert_eq!(s.slot(5), 1);
        assert_eq!(s.k[2].to_f32(), 1.0);
        assert_eq!(s.v[3].to_f32(), 4.0);
    }
}
