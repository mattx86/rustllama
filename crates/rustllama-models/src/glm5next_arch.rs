//! GLM-5.3-Flash (`glm5-next`; HF `glm5_next`): a hybrid MoE with a FOUR-stream residual.
//!
//! Three of every four layers are Kimi Delta Attention (KDA, a gated delta rule whose
//! decay is per KEY CHANNEL, not per head), the fourth DeepSeek-style MLA with no RoPE
//! at all (`qk_rope_head_dim = 0`) whose keys past `indexer.top_k` are picked by a DSA
//! indexer over compressed keys. The first `leading_dense_block_count` layers have a
//! dense FFN, the rest a sigmoid-routed MoE (selection bias, `expert_weights_scale`)
//! plus an unweighted shared expert; every SwiGLU clamps `gate <= L` and `|up| <= L`.
//!
//! The residual is mHC (manifold-constrained hyper-connections, HF
//! `Glm5NextTextHyperConnection`): `hc` streams `[hc][d]` (four copies of the embedding
//! to start). Before each block:
//!
//! ```text
//! a      = fn · (H / rms(H))                  H flattened to hc*d, unweighted RMSNorm
//! pre    = sigmoid(a[0..hc] * scale0 + base) + eps
//! post   = 2 sigmoid(a[hc..2hc] * scale1 + base)
//! comb   = softmax_row(a[2hc..] * scale2 + base) + eps, then Sinkhorn: column-normalize,
//!          then (iters - 1) x (row-, column-normalize) — ~doubly stochastic, [hc][hc]
//! x      = sum_s pre[s] H[s]                   the block reads norm(x)
//! H'[t]  = post[t] * block(norm(x)) + sum_s comb[s][t] H[s]
//! ```
//!
//! The head reads the MEAN of the streams through `output_norm`.
//!
//! KDA (per head h of 64, dims 128): q, k, v each their own projection and causal
//! depthwise conv (kernel 4) + SiLU; q, k L2-normalized, q scaled by 1/sqrt(128); the
//! log-decay `g = lb * sigmoid(-ssm_a[h] * (f_b(f_a(x)) + dt_bias))` per channel (`lb` =
//! `kda.gate_lower_bound`, -5; `ssm_a` holds `-exp(A_log)` as Qwen's files do — every
//! value of GLM-5.3-Flash's is negative); `beta = sigmoid(ssm_beta · x)` per head;
//! `S = S * exp(g)[k]; S += k ⊗ beta (v - Sᵀk); o = Sᵀq`; the output RMSNormed per head and
//! gated by `sigmoid(g_b(g_a(x)))`.
//!
//! MLA runs ABSORBED: the K/V cache is the normed latent `c = norm(kv_a · x)` (512 per
//! position, f16), each head's query is carried into latent space by its `attn_k_b`
//! (`[lora][nope]`), scored against `c`, and the weighted latent sum leaves through its
//! `attn_v_b` (`[v][lora]`) — the same values as expanding every position's keys and
//! values. The indexer: per position a raw key `LayerNorm(attn_k · x)` and a gate
//! `compressor_gate · x`; each complete group of `kpool` (4) positions compressed to one
//! key `sum_j softmax_j(gate[j] + ape[j]) * key[j]` (per channel); a query scores group g
//! as `sum_h w[h] / sqrt(heads) * relu(q_h · k_g / sqrt(128))` with `q = attn_q_b(q_lora)`
//! and `w = proj · x` (signed); the top `top_k / kpool` groups plus the query's own
//! incomplete group (`kpool_select_tail`). While a query has at most that many complete
//! groups behind it every group is picked: dense causal attention.

use std::any::Any;

use half::f16;
use rayon::prelude::*;
use rustllama_gguf::Gguf;
use rustllama_kernels_cpu as k;
use rustllama_tensor::Tensor;

use crate::gen_arch::{
    md_bool, md_bool_array, md_f32, md_f32_array, md_u32, missing, mm, trace, trace_on, SeqModel,
    PREFILL_ROWS,
};
use crate::llama_arch::{load_norm, load_weight, LlamaLoadError};
use crate::qwen4_arch::{bad, rms_w, select_positions, sigmoid, silu, softplus, tensor_bytes};

/// One mHC connection's weights (also DeepSeek V4's, [`crate::dsv4_arch`]).
pub(crate) struct Hc {
    /// `[(2 + hc) * hc, hc * d]`: pre, post, then comb rows.
    pub(crate) proj: Tensor,
    base: Vec<f32>,
    /// pre, post, comb.
    scale: Vec<f32>,
}

impl Hc {
    pub(crate) fn load(gguf: &Gguf, p: &str, hc: usize, d: usize) -> Result<Self, LlamaLoadError> {
        let proj = load_weight(gguf, &format!("{p}_fn.weight"))?;
        let base = load_norm(gguf, &format!("{p}_base.weight"))?;
        let scale = load_norm(gguf, &format!("{p}_scale.weight"))?;
        let m = (2 + hc) * hc;
        if proj.element_count() as usize != m * hc * d || base.len() != m || scale.len() != 3 {
            return Err(bad(format!(
                "{p}: hyper-connection of {} / {} / {} values",
                proj.element_count(),
                base.len(),
                scale.len()
            )));
        }
        Ok(Hc { proj, base, scale })
    }
}

/// A KDA layer's weights.
struct Kda {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    /// Depthwise conv taps of the q | k | v channels, `[3 * heads * hd][kernel]`.
    conv: Vec<f32>,
    /// `[rank, d]` then `[heads * hd, rank]`: the forget gate's low-rank projection.
    f_a: Tensor,
    f_b: Tensor,
    dt_bias: Vec<f32>,
    /// `exp(A_log)` per head (`-ssm_a`).
    decay: Vec<f32>,
    /// `[heads, d]`.
    beta: Tensor,
    /// The output gate's low-rank projection.
    g_a: Tensor,
    g_b: Tensor,
    /// The per-head output norm's weight.
    norm: Vec<f32>,
    out: Tensor,
}

/// The DSA indexer of an MLA layer.
struct Dsa {
    /// `[heads * dim, q_lora]`.
    wq_b: Tensor,
    /// `[dim, d]`.
    wk: Tensor,
    k_norm_w: Vec<f32>,
    k_norm_b: Vec<f32>,
    /// `[heads, d]`: the per-head score weights.
    proj: Tensor,
    /// `[kpool][dim]`.
    ape: Vec<f32>,
    /// `[dim, d]`.
    gate: Tensor,
}

/// An MLA layer's weights (no RoPE).
struct Mla {
    q_a: Tensor,
    q_a_norm: Vec<f32>,
    q_b: Tensor,
    kv_a: Tensor,
    kv_a_norm: Vec<f32>,
    /// Per head `[lora][nope]`: the query into latent space.
    k_b: Vec<Tensor>,
    /// Per head `[v][lora]`: the latent sum out to the head's value dims.
    v_b: Vec<Tensor>,
    wo: Tensor,
    indexer: Option<Dsa>,
}

enum Mixer {
    Kda(Kda),
    Mla(Mla),
}

/// Sigmoid-routed experts with a selection bias, plus an unweighted shared expert.
struct Moe {
    router: Tensor,
    bias: Vec<f32>,
    gate: Vec<Tensor>,
    up: Vec<Tensor>,
    down: Vec<Tensor>,
    shared: Option<(Tensor, Tensor, Tensor, usize)>,
    d_ff: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    norm: bool,
    scale: f32,
    lim: f32,
    lim_sh: f32,
}

// One value a layer: the variants' sizes do not matter.
#[allow(clippy::large_enum_variant)]
enum Ffn {
    Dense {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        ff: usize,
        lim: f32,
    },
    Moe(Moe),
}

struct Layer {
    attn_hc: Hc,
    ffn_hc: Hc,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    mixer: Mixer,
    /// An MLA layer without its own indexer that reuses the previous one's picks
    /// (`indexer.types` false).
    shares_picks: bool,
    ffn: Ffn,
}

pub struct Glm5NextModel {
    pub arch: String,
    pub vocab: usize,
    pub ctx_train: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    d: usize,
    hc: usize,
    eps: f32,
    ln_eps: f32,
    hc_eps: f32,
    sinkhorn: usize,
    token_embd: Tensor,
    output: Tensor,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    kda_heads: usize,
    kda_hd: usize,
    conv_k: usize,
    /// `None`: `-decay * softplus` instead of the bounded sigmoid.
    lower_bound: Option<f32>,
    n_heads: usize,
    q_lora: usize,
    lora: usize,
    nope: usize,
    v_hd: usize,
    ix_heads: usize,
    ix_dim: usize,
    kpool: usize,
    /// Groups a query picks (`top_k / kpool`).
    ix_groups: usize,
    ix_tail: bool,
    gpu_dense: u32,
    gpu_experts: u32,
    head_on_gpu: bool,
}

/// One MLA layer's per-request state.
struct MlaState {
    /// The normed latents, `[positions][lora]`.
    lat: Vec<f16>,
    /// The incomplete index group's rows, each `[key | gate]` (`2 * dim`).
    pend: Vec<f32>,
    /// The complete groups' compressed keys, `[groups][dim]`.
    comp: Vec<f32>,
}

enum LayerState {
    Kda { conv: Vec<f32>, s: Vec<f32> },
    Mla(MlaState),
}

/// Per-request state of a [`Glm5NextModel`].
pub struct Glm5NextState {
    layers: Vec<LayerState>,
    len: usize,
}

/// Per-row key positions an MLA layer attends: `None` = every position up to the row's.
type Picks = Vec<Option<Vec<usize>>>;

/// `true` when the engine should load `gguf` as a [`Glm5NextModel`].
pub fn detect(gguf: &Gguf) -> bool {
    gguf.architecture() == Some("glm5-next")
}

/// `down(silu(min(gate x, lim)) * clamp(up x, -lim, lim))` over `n` rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn swiglu_clamped(
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
    x: &[f32],
    n: usize,
    d: usize,
    ff: usize,
    lim: f32,
) -> Vec<f32> {
    let mut g = vec![0f32; n * ff];
    let mut u = vec![0f32; n * ff];
    mm(gate, x, &mut g, ff, d, n);
    mm(up, x, &mut u, ff, d, n);
    g.iter_mut()
        .zip(&u)
        .for_each(|(a, b)| *a = silu(a.min(lim)) * b.clamp(-lim, lim));
    let mut y = vec![0f32; n * d];
    mm(down, &g, &mut y, d, ff, n);
    y
}

impl Glm5NextModel {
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
        let eps = md_f32(gguf, &key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5);
        let ln_eps = md_f32(gguf, &key("attention.layer_norm_epsilon")).unwrap_or(1e-6);
        let hc = md_u32(gguf, &key("hyper_connection.count")).unwrap_or(4) as usize;
        let sinkhorn =
            md_u32(gguf, &key("hyper_connection.sinkhorn_iterations")).unwrap_or(20) as usize;
        let hc_eps = md_f32(gguf, &key("hyper_connection.epsilon")).unwrap_or(1e-6);
        let ctx_train = md_u32(gguf, &key("context_length")).unwrap_or(1 << 20) as usize;
        if md_u32(gguf, &key("rope.dimension_count")).unwrap_or(0) != 0 {
            return Err(bad(format!(
                "{arch}: a rotary MLA slice (rope.dimension_count > 0) is not supported"
            )));
        }
        let kda_hd = md_u32(gguf, &key("kda.head_dim")).unwrap_or(128) as usize;
        let lower_bound = md_f32(gguf, &key("kda.gate_lower_bound"));
        let conv_k = md_u32(gguf, &key("ssm.conv_kernel")).unwrap_or(4) as usize;
        let ix_heads = md_u32(gguf, &key("attention.indexer.head_count")).unwrap_or(32) as usize;
        let ix_dim = md_u32(gguf, &key("attention.indexer.key_length")).unwrap_or(128) as usize;
        let ix_top = md_u32(gguf, &key("attention.indexer.top_k")).unwrap_or(2048) as usize;
        let kpool = md_u32(gguf, &key("attention.indexer.kpool"))
            .unwrap_or(4)
            .max(1) as usize;
        let ix_tail = md_bool(gguf, &key("attention.indexer.kpool_select_tail")).unwrap_or(true);
        let ix_types = md_bool_array(gguf, &key("attention.indexer.types"));
        let top_k = md_u32(gguf, &key("expert_used_count")).unwrap_or(8) as usize;
        let n_group = md_u32(gguf, &key("expert_group_count")).unwrap_or(1).max(1) as usize;
        let topk_group = md_u32(gguf, &key("expert_group_used_count"))
            .unwrap_or(1)
            .max(1) as usize;
        let w_scale = md_f32(gguf, &key("expert_weights_scale")).unwrap_or(1.0);
        let w_norm = md_bool(gguf, &key("expert_weights_norm")).unwrap_or(true);
        if md_u32(gguf, &key("expert_gating_func")).is_some_and(|f| f != 2) {
            return Err(bad(format!(
                "{arch}: only sigmoid expert gating is supported"
            )));
        }
        // HF `swiglu_limit` (default 10) — per layer in the GGUF.
        let lim_exp = md_f32_array(gguf, &key("swiglu_clamp_exp")).unwrap_or_default();
        let lim_sh = md_f32_array(gguf, &key("swiglu_clamp_shexp")).unwrap_or_default();
        let lim_at = |v: &[f32], i: usize| match v.get(i) {
            Some(&x) if x > 0.0 => x,
            _ => 10.0,
        };

        let (mut q_lora, mut lora, mut nope, mut v_hd, mut kda_heads) = (0, 0, 0, 0, 0);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("blk.{i}");
            let t = |s: &str| format!("{p}.{s}");
            let has = |s: &str| gguf.tensor(&t(s)).is_some();
            let w = |s: &str| load_weight(gguf, &t(s));
            let n = |s: &str| load_norm(gguf, &t(s));
            let rows = |x: &Tensor, cols: usize| x.element_count() as usize / cols.max(1);
            let mut shares_picks = false;
            let mixer = if has("attn_kv_a_mqa.weight") {
                let q_a = w("attn_q_a.weight")?;
                let q_a_norm = n("attn_q_a_norm.weight")?;
                let kv_a_norm = n("attn_kv_a_norm.weight")?;
                q_lora = q_a_norm.len();
                lora = kv_a_norm.len();
                let q_b = w("attn_q_b.weight")?;
                let qk = rows(&q_b, q_lora) / n_heads.max(1);
                let kb = w("attn_k_b.weight")?;
                let vb = w("attn_v_b.weight")?;
                nope = kb.element_count() as usize / (n_heads * lora).max(1);
                v_hd = vb.element_count() as usize / (n_heads * lora).max(1);
                if qk != nope || nope == 0 || v_hd == 0 {
                    return Err(bad(format!(
                        "{p}: MLA query width {qk} vs keys {nope}, values {v_hd}"
                    )));
                }
                let heads = |b: &Tensor, r: usize, c: usize| {
                    (0..n_heads)
                        .map(|h| crate::moe::expert_view(b, h, r, c))
                        .collect::<Vec<_>>()
                };
                let indexer = if has("indexer.attn_k.weight") {
                    let ape = n("indexer_compressor_ape.weight")?;
                    if ape.len() != kpool * ix_dim {
                        return Err(bad(format!("{p}: indexer ape of {} values", ape.len())));
                    }
                    Some(Dsa {
                        wq_b: w("indexer.attn_q_b.weight")?,
                        wk: w("indexer.attn_k.weight")?,
                        k_norm_w: n("indexer.k_norm.weight")?,
                        k_norm_b: n("indexer.k_norm.bias")?,
                        proj: w("indexer.proj.weight")?,
                        ape,
                        gate: w("indexer_compressor_gate.weight")?,
                    })
                } else {
                    shares_picks = ix_types.as_ref().and_then(|v| v.get(i)) == Some(&false);
                    None
                };
                Mixer::Mla(Mla {
                    q_a,
                    q_a_norm,
                    q_b,
                    kv_a: w("attn_kv_a_mqa.weight")?,
                    kv_a_norm,
                    k_b: heads(&kb, lora, nope),
                    v_b: heads(&vb, v_hd, lora),
                    wo: w("attn_output.weight")?,
                    indexer,
                })
            } else {
                let decay: Vec<f32> = n("ssm_a")?.iter().map(|a| -a).collect();
                kda_heads = decay.len();
                let qkv = kda_heads * kda_hd;
                let conv = if has("ssm_conv1d.weight") {
                    n("ssm_conv1d.weight")?
                } else {
                    let mut c = n("ssm_conv1d_q.weight")?;
                    c.extend(n("ssm_conv1d_k.weight")?);
                    c.extend(n("ssm_conv1d_v.weight")?);
                    c
                };
                if conv.len() != 3 * qkv * conv_k || conv_k < 2 {
                    return Err(bad(format!("{p}: KDA conv of {} taps", conv.len())));
                }
                let norm = n("ssm_norm.weight")?;
                if norm.len() != kda_hd {
                    return Err(bad(format!("{p}: KDA norm of {}", norm.len())));
                }
                Mixer::Kda(Kda {
                    wq: w("attn_q.weight")?,
                    wk: w("attn_k.weight")?,
                    wv: w("attn_v.weight")?,
                    conv,
                    f_a: w("ssm_f_a.weight")?,
                    f_b: w("ssm_f_b.weight")?,
                    dt_bias: n("ssm_dt.bias")?,
                    decay,
                    beta: w("ssm_beta.weight")?,
                    g_a: w("ssm_g_a.weight")?,
                    g_b: w("ssm_g_b.weight")?,
                    norm,
                    out: w("attn_output.weight")?,
                })
            };
            let ffn = if has("ffn_gate_inp.weight") {
                let router = w("ffn_gate_inp.weight")?;
                let ne = rows(&router, d);
                let gate_big = w("ffn_gate_exps.weight")?;
                let d_ff = gate_big.element_count() as usize / (ne * d).max(1);
                let views = |b: &Tensor, r: usize, c: usize| {
                    (0..ne)
                        .map(|e| crate::moe::expert_view(b, e, r, c))
                        .collect::<Vec<_>>()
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
                let bias = if has("exp_probs_b.bias") {
                    n("exp_probs_b.bias")?
                } else {
                    vec![0.0; ne]
                };
                Ffn::Moe(Moe {
                    gate: views(&gate_big, d_ff, d),
                    up: views(&w("ffn_up_exps.weight")?, d_ff, d),
                    down: views(&w("ffn_down_exps.weight")?, d, d_ff),
                    router,
                    bias,
                    shared,
                    d_ff,
                    top_k: top_k.clamp(1, ne),
                    n_group: if ne % n_group == 0 { n_group } else { 1 },
                    topk_group,
                    norm: w_norm,
                    scale: w_scale,
                    lim: lim_at(&lim_exp, i),
                    lim_sh: lim_at(&lim_sh, i),
                })
            } else {
                let gate = w("ffn_gate.weight")?;
                let ff = rows(&gate, d);
                Ffn::Dense {
                    gate,
                    up: w("ffn_up.weight")?,
                    down: w("ffn_down.weight")?,
                    ff,
                    lim: lim_at(&lim_exp, i),
                }
            };
            layers.push(Layer {
                attn_hc: Hc::load(gguf, &t("hc_attn"), hc, d)?,
                ffn_hc: Hc::load(gguf, &t("hc_ffn"), hc, d)?,
                attn_norm: n("attn_norm.weight")?,
                ffn_norm: n("ffn_norm.weight")?,
                mixer,
                shares_picks,
                ffn,
            });
        }

        let token_embd = load_weight(gguf, "token_embd.weight")?;
        let vocab = token_embd.element_count() as usize / d;
        let output = if gguf.tensor("output.weight").is_some() {
            load_weight(gguf, "output.weight")?
        } else {
            token_embd.clone()
        };
        let tok_id = |s: &str| md_u32(gguf, s);
        let mut m = Glm5NextModel {
            arch: arch.clone(),
            vocab,
            ctx_train,
            bos_token_id: tok_id("tokenizer.ggml.bos_token_id"),
            eos_token_id: tok_id("tokenizer.ggml.eos_token_id"),
            d,
            hc,
            eps,
            ln_eps,
            hc_eps,
            sinkhorn: sinkhorn.max(1),
            token_embd,
            output,
            output_norm: load_norm(gguf, "output_norm.weight")?,
            layers,
            kda_heads,
            kda_hd,
            conv_k,
            lower_bound,
            n_heads,
            q_lora,
            lora,
            nope,
            v_hd,
            ix_heads,
            ix_dim,
            kpool,
            ix_groups: (ix_top / kpool).max(1),
            ix_tail,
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
            gpu_dense = m.gpu_dense,
            gpu_experts = m.gpu_experts,
            head_on_gpu = m.head_on_gpu,
            "GLM-5.3-Flash forward (glm5next_arch) loaded"
        );
        Ok(m)
    }

    /// Size the GPU cutoffs to free VRAM: the LM head first, then every layer's
    /// non-expert weights, then the routed experts layer by layer, ~1.5 GiB held back.
    /// Off CUDA every layer is offered to the dispatch.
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
            let hcb = tensor_bytes(&l.attn_hc.proj) + tensor_bytes(&l.ffn_hc.proj);
            let mix = match &l.mixer {
                Mixer::Kda(x) => {
                    [&x.wq, &x.wk, &x.wv, &x.f_a, &x.f_b, &x.beta, &x.g_a, &x.g_b]
                        .iter()
                        .map(|t| tensor_bytes(t))
                        .sum::<u64>()
                        + tensor_bytes(&x.out)
                }
                Mixer::Mla(x) => {
                    [&x.q_a, &x.q_b, &x.kv_a, &x.wo]
                        .iter()
                        .map(|t| tensor_bytes(t))
                        .sum::<u64>()
                        + x.k_b.iter().chain(&x.v_b).map(tensor_bytes).sum::<u64>()
                        + x.indexer.as_ref().map_or(0, |i| {
                            tensor_bytes(&i.wq_b)
                                + tensor_bytes(&i.wk)
                                + tensor_bytes(&i.proj)
                                + tensor_bytes(&i.gate)
                        })
                }
            };
            let ffn = match &l.ffn {
                Ffn::Dense { gate, up, down, .. } => {
                    tensor_bytes(gate) + tensor_bytes(up) + tensor_bytes(down)
                }
                Ffn::Moe(m) => {
                    tensor_bytes(&m.router)
                        + m.shared.as_ref().map_or(0, |(g, u, dn, _)| {
                            tensor_bytes(g) + tensor_bytes(u) + tensor_bytes(dn)
                        })
                }
            };
            hcb + mix + ffn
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
                let b: u64 = match &l.ffn {
                    Ffn::Moe(m) => m
                        .gate
                        .iter()
                        .chain(&m.up)
                        .chain(&m.down)
                        .map(tensor_bytes)
                        .sum(),
                    Ffn::Dense { .. } => 0,
                };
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

    pub fn new_state(&self) -> Glm5NextState {
        let layers = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                Mixer::Kda(_) => {
                    let qkv = self.kda_heads * self.kda_hd;
                    LayerState::Kda {
                        conv: vec![0.0; (self.conv_k - 1) * 3 * qkv],
                        s: vec![0.0; self.kda_heads * self.kda_hd * self.kda_hd],
                    }
                }
                Mixer::Mla(_) => LayerState::Mla(MlaState {
                    lat: Vec::new(),
                    pend: Vec::new(),
                    comp: Vec::new(),
                }),
            })
            .collect();
        Glm5NextState { layers, len: 0 }
    }

    /// Run `ids` after everything `st` has seen; the last token's logits into `logits`.
    pub fn forward_tokens(&self, ids: &[i32], st: &mut Glm5NextState, logits: &mut [f32]) {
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

    fn run_rows(&self, ids: &[i32], st: &mut Glm5NextState, logits: Option<&mut [f32]>) {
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
        let mut picks: Option<Picks> = None;
        for (li, l) in self.layers.iter().enumerate() {
            crate::accel::set_current_layer_idx(li as u32);
            let trl = tr;
            let last = |v: &[f32], width: usize| v[(n - 1) * width..].to_vec();
            let (post, comb, mut x) = self.hc_pre(&l.attn_hc, &h, n);
            x.par_chunks_mut(d)
                .for_each(|r| rms_w(r, &l.attn_norm, self.eps));
            if trl {
                trace(&format!("layer {li} attn in"), &last(&x, d));
            }
            // A shared layer reads the picks of the layer right before it (HF passes
            // them one layer on, and only from an indexer layer).
            let prev = picks.take();
            let y = match (&l.mixer, &mut st.layers[li]) {
                (Mixer::Kda(m), LayerState::Kda { conv, s }) => self.kda(m, conv, s, &x, n),
                (Mixer::Mla(m), LayerState::Mla(a)) => {
                    if let Some(ix) = &m.indexer {
                        picks = Some(self.dsa_select(m, ix, a, &x, n, pos0));
                    }
                    let use_picks = if m.indexer.is_some() {
                        picks.as_ref()
                    } else if l.shares_picks {
                        prev.as_ref()
                    } else {
                        None
                    };
                    self.mla(m, a, &x, n, pos0, use_picks)
                }
                _ => unreachable!("Glm5NextState built for another model"),
            };
            if trl {
                trace(&format!("layer {li} mixer out"), &last(&y, d));
            }
            hc_post(&mut h, &post, &comb, &y, d, hc);
            let (post, comb, mut x) = self.hc_pre(&l.ffn_hc, &h, n);
            x.par_chunks_mut(d)
                .for_each(|r| rms_w(r, &l.ffn_norm, self.eps));
            let y = match &l.ffn {
                Ffn::Dense {
                    gate,
                    up,
                    down,
                    ff,
                    lim,
                } => swiglu_clamped(gate, up, down, &x, n, d, *ff, *lim),
                Ffn::Moe(m) => self.moe(li, m, &x, n),
            };
            if trl {
                trace(&format!("layer {li} ffn out"), &last(&y, d));
            }
            hc_post(&mut h, &post, &comb, &y, d, hc);
            if tr {
                trace(&format!("layer {li}"), &h[(n - 1) * w..]);
            }
        }
        st.len += n;
        let Some(logits) = logits.filter(|_| !crate::accel::head_skipped()) else {
            return;
        };
        let hl = &h[(n - 1) * w..];
        let mut x = vec![0f32; d];
        for s in 0..hc {
            x.iter_mut()
                .zip(&hl[s * d..(s + 1) * d])
                .for_each(|(a, b)| *a += b);
        }
        x.iter_mut().for_each(|a| *a /= hc as f32);
        rms_w(&mut x, &self.output_norm, self.eps);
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

    fn kda(&self, l: &Kda, conv: &mut [f32], s: &mut [f32], x: &[f32], n: usize) -> Vec<f32> {
        let d = self.d;
        let (nh, hd) = (self.kda_heads, self.kda_hd);
        let qkv = nh * hd;
        let ch = 3 * qkv;
        let mut p = vec![0f32; n * ch];
        let mut tmp = vec![0f32; n * qkv];
        for (i, wt) in [&l.wq, &l.wk, &l.wv].into_iter().enumerate() {
            mm(wt, x, &mut tmp, qkv, d, n);
            for r in 0..n {
                p[r * ch + i * qkv..r * ch + (i + 1) * qkv]
                    .copy_from_slice(&tmp[r * qkv..(r + 1) * qkv]);
            }
        }
        drop(tmp);
        let mut c = vec![0f32; n * ch];
        for r in 0..n {
            k::delta_net::conv1d_depthwise_step_f32(
                &p[r * ch..(r + 1) * ch],
                &l.conv,
                conv,
                &mut c[r * ch..(r + 1) * ch],
                ch,
                self.conv_k,
            );
        }
        drop(p);
        k::delta_net::silu_f32_inplace(&mut c);
        // The per-channel log decay.
        let fr = l.f_a.element_count() as usize / d;
        let mut fa = vec![0f32; n * fr];
        mm(&l.f_a, x, &mut fa, fr, d, n);
        let mut g = vec![0f32; n * qkv];
        mm(&l.f_b, &fa, &mut g, qkv, fr, n);
        let lb = self.lower_bound;
        g.par_chunks_mut(qkv).for_each(|row| {
            for (i, v) in row.iter_mut().enumerate() {
                let a = l.decay[i / hd];
                let z = *v + l.dt_bias[i];
                *v = match lb {
                    Some(lb) => lb * sigmoid(a * z),
                    None => -a * softplus(z),
                };
            }
        });
        let mut beta = vec![0f32; n * nh];
        mm(&l.beta, x, &mut beta, nh, d, n);
        let gr = l.g_a.element_count() as usize / d;
        let mut ga = vec![0f32; n * gr];
        mm(&l.g_a, x, &mut ga, gr, d, n);
        let mut gate = vec![0f32; n * qkv];
        mm(&l.g_b, &ga, &mut gate, qkv, gr, n);
        let (eps, qs) = (self.eps, 1.0 / (hd as f32).sqrt());
        let per_head: Vec<Vec<f32>> = s
            .par_chunks_mut(hd * hd)
            .enumerate()
            .map(|(h, sh)| {
                let mut out = vec![0f32; n * hd];
                let mut q = vec![0f32; hd];
                let mut kk = vec![0f32; hd];
                let mut dl = vec![0f32; hd];
                for r in 0..n {
                    let cr = &c[r * ch..(r + 1) * ch];
                    q.copy_from_slice(&cr[h * hd..(h + 1) * hd]);
                    kk.copy_from_slice(&cr[qkv + h * hd..qkv + (h + 1) * hd]);
                    let v = &cr[2 * qkv + h * hd..2 * qkv + (h + 1) * hd];
                    k::delta_net::l2norm_f32_inplace(&mut q, 1e-6);
                    k::delta_net::l2norm_f32_inplace(&mut kk, 1e-6);
                    q.iter_mut().for_each(|z| *z *= qs);
                    let b = sigmoid(beta[r * nh + h]);
                    let gv = &g[r * qkv + h * hd..r * qkv + (h + 1) * hd];
                    // Decay each key row, reading the decayed state back along k.
                    dl.fill(0.0);
                    for (i, row) in sh.chunks_mut(hd).enumerate() {
                        let e = gv[i].exp();
                        let ki = kk[i];
                        for (z, m) in row.iter_mut().zip(dl.iter_mut()) {
                            *z *= e;
                            *m += *z * ki;
                        }
                    }
                    dl.iter_mut().zip(v).for_each(|(m, vv)| *m = (vv - *m) * b);
                    let o = &mut out[r * hd..(r + 1) * hd];
                    for (i, row) in sh.chunks_mut(hd).enumerate() {
                        let (ki, qi) = (kk[i], q[i]);
                        for ((z, m), oo) in row.iter_mut().zip(&dl).zip(o.iter_mut()) {
                            *z += ki * m;
                            *oo += qi * *z;
                        }
                    }
                    let ss = o.iter().map(|v| v * v).sum::<f32>() / hd as f32;
                    let inv = 1.0 / (ss + eps).sqrt();
                    let gt = &gate[r * qkv + h * hd..r * qkv + (h + 1) * hd];
                    for ((a, wn), z) in o.iter_mut().zip(&l.norm).zip(gt) {
                        *a = *a * inv * wn * sigmoid(*z);
                    }
                }
                out
            })
            .collect();
        let mut core = vec![0f32; n * qkv];
        for (h, out) in per_head.iter().enumerate() {
            for r in 0..n {
                core[r * qkv + h * hd..r * qkv + (h + 1) * hd]
                    .copy_from_slice(&out[r * hd..(r + 1) * hd]);
            }
        }
        let mut y = vec![0f32; n * d];
        mm(&l.out, &core, &mut y, d, qkv, n);
        y
    }

    /// `q_lora` rows: the normed query latent, shared by the query and the indexer.
    fn q_resid(&self, l: &Mla, x: &[f32], n: usize) -> Vec<f32> {
        let ql = self.q_lora;
        let mut qr = vec![0f32; n * ql];
        mm(&l.q_a, x, &mut qr, ql, self.d, n);
        qr.par_chunks_mut(ql)
            .for_each(|r| rms_w(r, &l.q_a_norm, self.eps));
        qr
    }

    fn mla(
        &self,
        l: &Mla,
        st: &mut MlaState,
        x: &[f32],
        n: usize,
        pos0: usize,
        picks: Option<&Picks>,
    ) -> Vec<f32> {
        let d = self.d;
        let (nh, lora, nope, vd) = (self.n_heads, self.lora, self.nope, self.v_hd);
        let qr = self.q_resid(l, x, n);
        let mut q = vec![0f32; n * nh * nope];
        mm(&l.q_b, &qr, &mut q, nh * nope, self.q_lora, n);
        let kvw = l.kv_a.element_count() as usize / d;
        let mut kv = vec![0f32; n * kvw];
        mm(&l.kv_a, x, &mut kv, kvw, d, n);
        for r in 0..n {
            let c = &mut kv[r * kvw..r * kvw + lora];
            rms_w(c, &l.kv_a_norm, self.eps);
            st.lat.extend(c.iter().map(|&z| f16::from_f32(z)));
        }
        // Each head's query in latent space, `[heads][n][lora]`.
        let mut ql = vec![0f32; nh * n * lora];
        let mut qh = vec![0f32; n * nope];
        for h in 0..nh {
            for r in 0..n {
                qh[r * nope..(r + 1) * nope]
                    .copy_from_slice(&q[r * nh * nope + h * nope..r * nh * nope + (h + 1) * nope]);
            }
            mm(
                &l.k_b[h],
                &qh,
                &mut ql[h * n * lora..(h + 1) * n * lora],
                lora,
                nope,
                n,
            );
        }
        drop(q);
        let scale = 1.0 / (nope as f32).sqrt();
        let lat = &st.lat;
        let mut ol = vec![0f32; nh * n * lora];
        ol.par_chunks_mut(lora).enumerate().for_each(|(idx, o)| {
            let (h, r) = (idx / n, idx % n);
            let p = pos0 + r;
            let qv = &ql[(h * n + r) * lora..(h * n + r + 1) * lora];
            let mut picked;
            let mut dense;
            let keys: &mut dyn Iterator<Item = usize> = match picks.and_then(|v| v[r].as_ref()) {
                Some(v) => {
                    picked = v.iter().copied();
                    &mut picked
                }
                None => {
                    dense = 0..p + 1;
                    &mut dense
                }
            };
            let mut scores: Vec<(usize, f32)> = Vec::with_capacity(p + 1);
            let mut mx = f32::NEG_INFINITY;
            for j in keys {
                let cj = &lat[j * lora..(j + 1) * lora];
                let dot: f32 = qv.iter().zip(cj).map(|(a, b)| a * b.to_f32()).sum();
                let sc = dot * scale;
                mx = mx.max(sc);
                scores.push((j, sc));
            }
            let mut den = 0f32;
            for sc in scores.iter_mut() {
                sc.1 = (sc.1 - mx).exp();
                den += sc.1;
            }
            o.fill(0.0);
            for &(j, wgt) in &scores {
                let cj = &lat[j * lora..(j + 1) * lora];
                o.iter_mut()
                    .zip(cj)
                    .for_each(|(a, b)| *a += wgt * b.to_f32());
            }
            if den > 0.0 {
                let inv = 1.0 / den;
                o.iter_mut().for_each(|a| *a *= inv);
            }
        });
        drop(ql);
        let mut a = vec![0f32; n * nh * vd];
        let mut oh = vec![0f32; n * vd];
        for h in 0..nh {
            mm(
                &l.v_b[h],
                &ol[h * n * lora..(h + 1) * n * lora],
                &mut oh,
                vd,
                lora,
                n,
            );
            for r in 0..n {
                a[r * nh * vd + h * vd..r * nh * vd + (h + 1) * vd]
                    .copy_from_slice(&oh[r * vd..(r + 1) * vd]);
            }
        }
        let mut y = vec![0f32; n * d];
        mm(&l.wo, &a, &mut y, d, nh * vd, n);
        y
    }

    /// Extend the layer's index keys by the chunk's rows and pick, per row, the key
    /// positions its query attends (see the module docs).
    fn dsa_select(
        &self,
        l: &Mla,
        ix: &Dsa,
        st: &mut MlaState,
        x: &[f32],
        n: usize,
        pos0: usize,
    ) -> Picks {
        let d = self.d;
        let (ih, idim, kp, budget) = (self.ix_heads, self.ix_dim, self.kpool, self.ix_groups);
        let mut kr = vec![0f32; n * idim];
        mm(&ix.wk, x, &mut kr, idim, d, n);
        let ln_eps = self.ln_eps;
        kr.par_chunks_mut(idim).for_each(|r| {
            let mean = r.iter().sum::<f32>() / idim as f32;
            let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / idim as f32;
            let inv = 1.0 / (var + ln_eps).sqrt();
            for ((v, w), b) in r.iter_mut().zip(&ix.k_norm_w).zip(&ix.k_norm_b) {
                *v = (*v - mean) * inv * w + b;
            }
        });
        let mut gt = vec![0f32; n * idim];
        mm(&ix.gate, x, &mut gt, idim, d, n);
        for r in 0..n {
            st.pend.extend_from_slice(&kr[r * idim..(r + 1) * idim]);
            st.pend.extend_from_slice(&gt[r * idim..(r + 1) * idim]);
            if (pos0 + r + 1).is_multiple_of(kp) {
                let mut kc = vec![0f32; idim];
                for (c, out) in kc.iter_mut().enumerate() {
                    let z: Vec<f32> = (0..kp)
                        .map(|j| st.pend[j * 2 * idim + idim + c] + ix.ape[j * idim + c])
                        .collect();
                    let mx = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f32> = z.iter().map(|v| (v - mx).exp()).collect();
                    let sum: f32 = e.iter().sum();
                    *out = (0..kp)
                        .map(|j| e[j] / sum * st.pend[j * 2 * idim + c])
                        .sum();
                }
                st.comp.extend_from_slice(&kc);
                st.pend.clear();
            }
        }
        if self.ix_tail && (pos0 + n) / kp <= budget {
            return vec![None; n];
        }
        let qr = self.q_resid(l, x, n);
        let mut iq = vec![0f32; n * ih * idim];
        mm(&ix.wq_b, &qr, &mut iq, ih * idim, self.q_lora, n);
        let mut wt = vec![0f32; n * ih];
        mm(&ix.proj, x, &mut wt, ih, d, n);
        let comp = &st.comp;
        let (scale, wscale, tail) = (
            1.0 / (idim as f32).sqrt(),
            1.0 / (ih as f32).sqrt(),
            self.ix_tail,
        );
        iq.par_chunks(ih * idim)
            .enumerate()
            .map(|(r, q)| {
                let p = pos0 + r;
                let complete = (p + 1) / kp;
                if tail && complete <= budget {
                    return None;
                }
                let w = &wt[r * ih..(r + 1) * ih];
                let scores: Vec<f32> = (0..complete)
                    .map(|g| {
                        let kc = &comp[g * idim..(g + 1) * idim];
                        q.chunks(idim)
                            .zip(w)
                            .map(|(qh, wh)| {
                                let dot: f32 = qh.iter().zip(kc).map(|(a, b)| a * b).sum();
                                wh * wscale * (dot * scale).max(0.0)
                            })
                            .sum()
                    })
                    .collect();
                let mut pos = select_positions(&scores, budget, kp, p);
                if !tail {
                    pos.retain(|&j| j < complete * kp);
                }
                Some(pos)
            })
            .collect()
    }

    fn moe(&self, li: usize, m: &Moe, x: &[f32], n: usize) -> Vec<f32> {
        let d = self.d;
        let ne = m.gate.len();
        let mut lg = vec![0f32; n * ne];
        mm(&m.router, x, &mut lg, ne, d, n);
        let mut rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        let per_group = ne / m.n_group;
        for r in 0..n {
            let sc: Vec<f32> = lg[r * ne..(r + 1) * ne]
                .iter()
                .map(|&z| sigmoid(z))
                .collect();
            let mut choice: Vec<f32> = sc.iter().zip(&m.bias).map(|(a, b)| a + b).collect();
            if m.n_group > 1 && m.topk_group < m.n_group {
                // A group's score: the sum of its two best choices; keep the best groups.
                let gs: Vec<f32> = choice
                    .chunks(per_group)
                    .map(|g| {
                        let mut v = g.to_vec();
                        v.sort_by(|a, b| b.total_cmp(a));
                        v.iter().take(2).sum()
                    })
                    .collect();
                let keep = crate::moe::top_k_desc(&gs, m.topk_group);
                for g in (0..m.n_group).filter(|g| !keep.contains(g)) {
                    choice[g * per_group..(g + 1) * per_group].fill(f32::NEG_INFINITY);
                }
            }
            let idx = crate::moe::top_k_desc(&choice, m.top_k);
            let t: f32 = if m.norm {
                idx.iter().map(|&e| sc[e]).sum::<f32>() + 1e-20
            } else {
                1.0
            };
            for e in idx {
                rows[e].push((r, sc[e] / t * m.scale));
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
                a.iter_mut()
                    .zip(g.iter().zip(u))
                    .for_each(|(a, (gv, uv))| *a = silu(gv.min(lim)) * uv.clamp(-lim, lim))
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

/// The mHC coefficients of each row of streams `h` (`[n][hc * d]`): `pre` `[n][hc]`
/// (`sigmoid + eps`), `post` `[n][hc]` (`2 sigmoid`) and `comb` `[n][hc][hc]` (a row
/// softmax plus eps, then Sinkhorn), all from one projection of the RMS-normed flattened
/// streams.
/// `eps` is that unweighted RMSNorm's (over the whole `hc * d` row), `hc_eps` the
/// hyper-connection's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_mix(
    m: &Hc,
    h: &[f32],
    n: usize,
    d: usize,
    hc: usize,
    eps: f32,
    hc_eps: f32,
    iters: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let w = hc * d;
    let mw = (2 + hc) * hc;
    let mut hn = h.to_vec();
    hn.par_chunks_mut(w).for_each(|r| {
        let ss = r.iter().map(|v| v * v).sum::<f32>() / w as f32;
        let s = 1.0 / (ss + eps).sqrt();
        r.iter_mut().for_each(|v| *v *= s);
    });
    let mut a = vec![0f32; n * mw];
    mm(&m.proj, &hn, &mut a, mw, w, n);
    drop(hn);
    let mut pre = vec![0f32; n * hc];
    let mut post = vec![0f32; n * hc];
    let mut comb = vec![0f32; n * hc * hc];
    let (heps, iters) = (hc_eps, iters.max(1));
    pre.par_chunks_mut(hc)
        .zip(post.par_chunks_mut(hc))
        .zip(comb.par_chunks_mut(hc * hc))
        .enumerate()
        .for_each(|(r, ((qr, pr), cr))| {
            let ar = &a[r * mw..(r + 1) * mw];
            let (b, sc) = (&m.base, &m.scale);
            for s in 0..hc {
                qr[s] = sigmoid(ar[s] * sc[0] + b[s]) + heps;
                pr[s] = 2.0 * sigmoid(ar[hc + s] * sc[1] + b[hc + s]);
            }
            for i in 0..hc {
                let row = &mut cr[i * hc..(i + 1) * hc];
                for (j, c) in row.iter_mut().enumerate() {
                    let z = 2 * hc + i * hc + j;
                    *c = ar[z] * sc[2] + b[z];
                }
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                row.iter_mut().for_each(|c| {
                    *c = (*c - mx).exp();
                    sum += *c;
                });
                row.iter_mut().for_each(|c| *c = *c / sum + heps);
            }
            let col_norm = |cr: &mut [f32]| {
                for j in 0..hc {
                    let s: f32 = (0..hc).map(|i| cr[i * hc + j]).sum();
                    (0..hc).for_each(|i| cr[i * hc + j] /= s + heps);
                }
            };
            col_norm(cr);
            for _ in 1..iters {
                for i in 0..hc {
                    let row = &mut cr[i * hc..(i + 1) * hc];
                    let s: f32 = row.iter().sum();
                    row.iter_mut().for_each(|c| *c /= s + heps);
                }
                col_norm(cr);
            }
        });
    (pre, post, comb)
}

/// Collapse each row's streams into one `[d]` input: `x = sum_s pre[s] H[s]`.
pub(crate) fn hc_collapse(h: &[f32], pre: &[f32], n: usize, d: usize, hc: usize) -> Vec<f32> {
    let mut x = vec![0f32; n * d];
    x.par_chunks_mut(d).enumerate().for_each(|(r, xr)| {
        let hr = &h[r * hc * d..(r + 1) * hc * d];
        for s in 0..hc {
            let p = pre[r * hc + s];
            xr.iter_mut()
                .zip(&hr[s * d..(s + 1) * d])
                .for_each(|(o, v)| *o += p * v);
        }
    });
    x
}

/// [`hc_mix`] then [`hc_collapse`] by the same row's `pre`: `(post, comb, x)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_pre(
    m: &Hc,
    h: &[f32],
    n: usize,
    d: usize,
    hc: usize,
    eps: f32,
    hc_eps: f32,
    iters: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (pre, post, comb) = hc_mix(m, h, n, d, hc, eps, hc_eps, iters);
    let x = hc_collapse(h, &pre, n, d, hc);
    (post, comb, x)
}

/// The mHC write-back: `h[t] = post[t] * y + sum_s comb[s][t] * h[s]` per row.
pub(crate) fn hc_post(h: &mut [f32], post: &[f32], comb: &[f32], y: &[f32], d: usize, hc: usize) {
    h.par_chunks_mut(hc * d).enumerate().for_each(|(r, hr)| {
        let old = hr.to_vec();
        let yr = &y[r * d..(r + 1) * d];
        let cr = &comb[r * hc * hc..(r + 1) * hc * hc];
        for t in 0..hc {
            let o = &mut hr[t * d..(t + 1) * d];
            let pt = post[r * hc + t];
            o.iter_mut().zip(yr).for_each(|(a, b)| *a = pt * b);
            for s in 0..hc {
                let c = cr[s * hc + t];
                o.iter_mut()
                    .zip(&old[s * d..(s + 1) * d])
                    .for_each(|(a, b)| *a += c * b);
            }
        }
    });
}

impl SeqModel for Glm5NextModel {
    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn new_state(&self) -> Box<dyn Any + Send> {
        Box::new(Glm5NextModel::new_state(self))
    }

    fn forward(&self, ids: &[i32], state: &mut (dyn Any + Send), logits: &mut [f32]) {
        let _nh = crate::accel::no_head_scope(ids.len());
        if crate::accel::head_skipped() {
            logits.fill(0.0);
        }
        let st = state
            .downcast_mut::<Glm5NextState>()
            .expect("Glm5NextModel::forward: state is not a Glm5NextState");
        self.forward_tokens(ids, st, logits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mHC write-back against its formula on a small case.
    #[test]
    fn hc_post_mixes_streams_by_the_transposed_comb() {
        let (d, hc) = (3usize, 2usize);
        let mut h = vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
        let post = vec![0.5, 2.0];
        // comb[s][t]
        let comb = vec![0.9, 0.1, 0.2, 0.8];
        let y = vec![1.0, -1.0, 0.0];
        hc_post(&mut h, &post, &comb, &y, d, hc);
        // t = 0: 0.5 y + 0.9 h0 + 0.2 h1; t = 1: 2 y + 0.1 h0 + 0.8 h1.
        let want = [
            0.5 + 0.9 + 2.0,
            -0.5 + 1.8 + 4.0,
            2.7 + 6.0,
            2.0 + 0.1 + 8.0,
            -2.0 + 0.2 + 16.0,
            0.3 + 24.0,
        ];
        for (a, b) in h.iter().zip(want) {
            assert!((a - b).abs() < 1e-5, "{h:?} vs {want:?}");
        }
    }
}
