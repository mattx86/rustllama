//! Inkling (Thinking Machines) as a [`SeqModel`]: `inkling` (v1: Inkling, Inkling-Small;
//! HF `InklingForCausalLM`), `inkling2` and `inkling2_loop` (Inkling 2 / Inkling-2-Mini;
//! HF `Inkling2ForCausalLM` / `Inkling2LoopForCausalLM`). No RoPE anywhere: position
//! enters through short causal convolutions and a learned relative-position bias.
//!
//! v1, per layer (`h` the residual):
//!
//! ```text
//! h += conv_a(attn(rmsnorm(h)))           conv(x) = depthwise causal conv(x) + x
//! h += conv_m(ffn(rmsnorm(h)))
//! ```
//!
//! Attention: q / k per-head RMSNorm (weighted), k and v each through a short conv of their
//! projection first; scale `1 / head_dim`; a bias per (head, backward distance) =
//! `r_h · P[dist]` (`r = W_r x`, `P` the layer's `[extent][d_rel]` bank, zero past the
//! extent); full layers multiply q and the bias by `tau(p) = 1 + alpha ln(max((p + 1) /
//! n_floor, 1))`. Sliding layers see `window` keys (own included) and their own extent.
//! FFN: two dense SwiGLU layers scaled by `ffn_gscale`, then sigmoid-routed experts whose
//! router also scores the shared experts: top-k on `sigmoid + bias`, every picked and
//! shared expert weighted `sigmoid(l) / sum(sigmoid over picked + shared)` times
//! `route_scale * gscale`. The head divides the normed state by `logit_scale_denom`.
//!
//! v2 replaces the residual stream with BLOCK ATTENTION RESIDUALS: the layer inputs are
//! attention mixes over the states at the last block boundaries (every `block_size`
//! layers) plus the running partial state — `out = sum_i softmax_i(q · e_i / sqrt(d)) e_i`
//! over the unweighted-RMS-normed entries `e_i`, one learned query per input (three for a
//! full layer: its q, k and v inputs each have one). A layer:
//!
//! ```text
//! x    = mix(blocks + [h], q_attn)             (layer 0: h)
//! a    = conv_a(attn(norm(x)))                 conv(x) = (conv(x) + x) / sqrt(K + 1)
//! r    = boundary ? a : h + a                  (boundary: h joins the blocks)
//! out  = r + conv_m(moe(norm(mix(blocks + [r], q_ffn))))
//! ```
//!
//! Attention v2: q scaled per (head, dim) then L2-clipped to `qk_clip`, k L2-clipped, v
//! RMS-normed per head (no weight); full layers' k / v convs are DYNAMIC (each kv head's
//! taps plus a per-token projection of the conv's input, `/ sqrt(2K + 1)`) and full layers
//! scale q and the relative states by tau; the relative states are scaled then clipped to
//! `relative_clip`; scale `1 / sqrt(head_dim)`; a per-head SINK logit (`attn_sink_proj ·
//! x`, value zero) in every softmax; the output gated by `sigmoid(attn_gate · x)`. Experts:
//! `softcap(g, 4) sigmoid(g) softcap(u, 25)` (`softcap(x, c) = c tanh(x / c)`), weights the
//! picked sigmoid scores renormalized times `route_scale`. The head mixes the blocks once
//! more, norms, and soft-caps the logits at 30.
//!
//! `inkling2_loop` runs layers `[loop.start, loop.end)` `loop.count` times. Every pass
//! after the first restarts from the pre-loop state, with its own K/V and conv states, and
//! each loop layer receives four MESSAGES from the previous pass — mixes (as above, four
//! queries) of that pass's later block states plus its final state — gated into its q, k
//! and v inputs (before their norms) and its FFN input: `(1 - tanh(W_f z)) x + tanh(W_g z)
//! m`, `z = W_down [rms(x); rms(m)]`.
//!
//! GGUF layouts, read off ggml-org's BF16 Inkling-2-Mini against the HF checkpoint: convs
//! `[channels][K]` with the last tap on the current row (the dynamic convs' static taps
//! too — HF stores those by distance); the dynamic tap rows `head * K + distance`; the v2
//! bias bank `[extent][d_rel]` (v1 stores `[d_rel][extent]`); fused expert gate_up rows
//! gates first; `loop_msg_query` rows q, k, v, ffn. Expert tensors may carry a per-expert
//! `<name>.scale` multiplier, applied here to the expert's outputs: the type-40 NVFP4 ones
//! (NVIDIA's second-level scale), and unsloth's re-quantizations of them in any type (IQ1_S,
//! IQ2_*, type 42 — the blocks were quantized without it). Logits past
//! the unpadded vocab are `-inf`. Everything runs on the host except the projections,
//! which go through the matvec dispatch (the GPU for the layers [`InklingModel::plan_gpu`]
//! sizes).

use std::any::Any;

use half::f16;
use rayon::prelude::*;
use rustllama_gguf::Gguf;
use rustllama_kernels_cpu as k;
use rustllama_tensor::Tensor;

use crate::gen_arch::{
    md_bool, md_bool_array, md_f32, md_per_layer, md_u32, missing, mm, trace, trace_on, SeqModel,
    PREFILL_ROWS,
};
use crate::llama_arch::{load_norm, load_weight, LlamaLoadError};
use crate::qwen4_arch::{bad, rms_w, sigmoid, silu, tensor_bytes};

/// The block attention residuals' RMSNorm epsilon (HF `UnweightedRMSNorm()`'s default).
const RES_EPS: f32 = 1e-6;

/// `true` when the engine should load `gguf` as an [`InklingModel`].
pub fn detect(gguf: &Gguf) -> bool {
    matches!(
        gguf.architecture(),
        Some("inkling" | "inkling2" | "inkling2_loop")
    )
}

#[inline]
fn softcap(x: f32, c: f32) -> f32 {
    (x / c).tanh() * c
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `y = x / rms(x)` (no weight).
#[inline]
fn rms_plain(x: &[f32], y: &mut [f32], eps: f32) {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ss + eps).sqrt();
    y.iter_mut().zip(x).for_each(|(a, b)| *a = b * s);
}

/// Scale `v` down to L2 norm `thr` where it is longer (HF `L2Clip`).
#[inline]
fn l2_clip(v: &mut [f32], thr: f32) {
    let n = v.iter().map(|a| a * a).sum::<f32>().sqrt();
    let f = (thr / (n + 1e-6)).min(1.0);
    v.iter_mut().for_each(|a| *a *= f);
}

/// Every `d`-wide row of `x` RMS-normed by `w`.
fn rms_rows(x: &[f32], w: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    y.par_chunks_mut(d)
        .zip(x.par_chunks(d))
        .for_each(|(yr, xr)| k::rmsnorm_f32(xr, w, yr, eps));
    y
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Causal depthwise convolution of `x` (`[n][ch]`) by `w` (`[ch][kk]`, tap `kk - 1` on
/// the current row), plus `x`, times `scale`. `hist` holds the `kk - 1` rows before the
/// chunk (oldest first, zeros before the sequence) and is advanced past it.
fn short_conv(
    hist: &mut Vec<f32>,
    x: &[f32],
    w: &[f32],
    ch: usize,
    kk: usize,
    scale: f32,
) -> Vec<f32> {
    let n = x.len() / ch;
    let mut win = std::mem::take(hist);
    win.extend_from_slice(x);
    let mut out = vec![0f32; n * ch];
    out.par_chunks_mut(ch).enumerate().for_each(|(t, o)| {
        for (c, oc) in o.iter_mut().enumerate() {
            let mut acc = 0f32;
            for j in 0..kk {
                acc += w[c * kk + j] * win[(t + j) * ch + c];
            }
            *oc = (acc + x[t * ch + c]) * scale;
        }
    });
    let total = win.len() / ch;
    *hist = win[(total - (kk - 1)) * ch..].to_vec();
    out
}

/// The full layers' DYNAMIC short convolution (HF `DynamicShortConvolution`): channel `c`
/// of head `c / (ch / heads)` takes, at distance `lag`, the static tap `w[c][kk - 1 - lag]`
/// plus the row's own `dynw[head * kk + lag]`; `(conv + x) / sqrt(2 kk + 1)`.
fn dyn_conv(
    hist: &mut Vec<f32>,
    x: &[f32],
    w: &[f32],
    dynw: &[f32],
    ch: usize,
    kk: usize,
    heads: usize,
) -> Vec<f32> {
    let n = x.len() / ch;
    let hdim = ch / heads;
    let scale = 1.0 / ((2 * kk + 1) as f32).sqrt();
    let mut win = std::mem::take(hist);
    win.extend_from_slice(x);
    let mut out = vec![0f32; n * ch];
    out.par_chunks_mut(ch).enumerate().for_each(|(t, o)| {
        let dr = &dynw[t * heads * kk..(t + 1) * heads * kk];
        for (c, oc) in o.iter_mut().enumerate() {
            let hh = c / hdim;
            let mut acc = 0f32;
            for lag in 0..kk {
                let tap = w[c * kk + kk - 1 - lag] + dr[hh * kk + lag];
                acc += win[(t + kk - 1 - lag) * ch + c] * tap;
            }
            *oc = (acc + x[t * ch + c]) * scale;
        }
    });
    let total = win.len() / ch;
    *hist = win[(total - (kk - 1)) * ch..].to_vec();
    out
}

/// HF `BlockAttentionResidual` over `n` rows: each of the `nq` queries (`[nq][d]`) attends
/// over the RMS-normed entries (`entries`, then `partial`, each `[n][d]`) with weights
/// `softmax(q · e / sqrt(d))`, and returns the weighted sum of the NORMED entries.
/// `[n][nq][d]`.
fn attn_res(
    entries: &[&[f32]],
    partial: &[f32],
    q: &[f32],
    nq: usize,
    d: usize,
    n: usize,
) -> Vec<f32> {
    let ne = entries.len() + 1;
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0f32; n * nq * d];
    out.par_chunks_mut(nq * d).enumerate().for_each(|(r, o)| {
        let mut normed = vec![0f32; ne * d];
        for (i, e) in entries.iter().chain(std::iter::once(&partial)).enumerate() {
            rms_plain(
                &e[r * d..(r + 1) * d],
                &mut normed[i * d..(i + 1) * d],
                RES_EPS,
            );
        }
        let mut wt = vec![0f32; ne];
        for (qi, oq) in o.chunks_mut(d).enumerate() {
            let qv = &q[qi * d..(qi + 1) * d];
            for (i, w) in wt.iter_mut().enumerate() {
                *w = dot(qv, &normed[i * d..(i + 1) * d]) * scale;
            }
            let mx = wt.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut den = 0f32;
            wt.iter_mut().for_each(|w| {
                *w = (*w - mx).exp();
                den += *w;
            });
            oq.fill(0.0);
            for (i, &w) in wt.iter().enumerate() {
                let w = w / den;
                oq.iter_mut()
                    .zip(&normed[i * d..(i + 1) * d])
                    .for_each(|(a, b)| *a += w * b);
            }
        }
    });
    out
}

/// Query `qi`'s rows of an [`attn_res`] output.
fn query_rows(o: &[f32], qi: usize, nq: usize, d: usize) -> Vec<f32> {
    o.chunks(nq * d)
        .flat_map(|r| r[qi * d..(qi + 1) * d].iter().copied())
        .collect()
}

/// A tensor's per-expert output multipliers (type-40 NVFP4's `<name>.scale`): empty when
/// the GGUF has none (1), one value for every expert or one per expert.
fn opt_scale(gguf: &Gguf, name: &str) -> Result<Vec<f32>, LlamaLoadError> {
    if gguf.tensor(name).is_some() {
        load_norm(gguf, name)
    } else {
        Ok(Vec::new())
    }
}

#[inline]
fn scale_of(v: &[f32], e: usize) -> f32 {
    match v.len() {
        0 => 1.0,
        1 => v[0],
        _ => v[e],
    }
}

/// The expert activation: v1 SwiGLU, v2 `softcap(g, cg) sigmoid(g) softcap(u, cu)`.
#[derive(Clone, Copy)]
enum Act {
    Silu,
    Capped { g: f32, u: f32 },
}

impl Act {
    #[inline]
    fn apply(self, g: f32, u: f32) -> f32 {
        match self {
            Act::Silu => silu(g) * u,
            Act::Capped { g: cg, u: cu } => softcap(g, cg) * sigmoid(g) * softcap(u, cu),
        }
    }
}

/// A set of experts (routed or shared), each a gated FFN.
struct Experts {
    /// Gate and up as one `[2 ff, d]` matrix per expert (gate rows first), or apart.
    fused: bool,
    /// Per expert: the fused `[2 ff, d]` or the gate `[ff, d]`.
    gu: Vec<Tensor>,
    /// Per expert (split only): up `[ff, d]`.
    up: Vec<Tensor>,
    down: Vec<Tensor>,
    s_gu: Vec<f32>,
    s_up: Vec<f32>,
    s_down: Vec<f32>,
    ff: usize,
}

impl Experts {
    /// `blk.N.ffn_{gate_up | gate, up, down}_{kind}` with their `.scale`s; `None` without
    /// a down projection.
    fn load(gguf: &Gguf, p: &str, kind: &str, d: usize) -> Result<Option<Self>, LlamaLoadError> {
        let name = |s: &str| format!("{p}.ffn_{s}_{kind}.weight");
        let scale = |s: &str| opt_scale(gguf, &format!("{p}.ffn_{s}_{kind}.scale"));
        let Some(info) = gguf.tensor(&name("down")) else {
            return Ok(None);
        };
        let ff = info.dims[0] as usize;
        let n = info.dims.get(2).copied().unwrap_or(1) as usize;
        if info.dims.get(1).copied() != Some(d as u64) || ff == 0 || n == 0 {
            return Err(bad(format!("{}: dims {:?}", name("down"), info.dims)));
        }
        let views = |b: &Tensor, r: usize, c: usize| -> Vec<Tensor> {
            (0..n)
                .map(|e| crate::moe::expert_view(b, e, r, c))
                .collect()
        };
        let down = load_weight(gguf, &name("down"))?;
        let (fused, gu, up, s_gu, s_up) = if gguf.tensor(&name("gate_up")).is_some() {
            let b = load_weight(gguf, &name("gate_up"))?;
            (
                true,
                views(&b, 2 * ff, d),
                Vec::new(),
                scale("gate_up")?,
                Vec::new(),
            )
        } else {
            let g = load_weight(gguf, &name("gate"))?;
            let u = load_weight(gguf, &name("up"))?;
            (
                false,
                views(&g, ff, d),
                views(&u, ff, d),
                scale("gate")?,
                scale("up")?,
            )
        };
        let s_down = scale("down")?;
        for s in [&s_gu, &s_up, &s_down] {
            if s.len() > 1 && s.len() != n {
                return Err(bad(format!("{p}.ffn_*_{kind}.scale: {} values", s.len())));
            }
        }
        Ok(Some(Experts {
            fused,
            gu,
            up,
            down: views(&down, d, ff),
            s_gu,
            s_up,
            s_down,
            ff,
        }))
    }

    fn len(&self) -> usize {
        self.gu.len()
    }

    fn bytes(&self) -> u64 {
        self.tensors().map(tensor_bytes).sum()
    }

    /// Every matrix (empty `up` where fused).
    fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.gu.iter().chain(&self.up).chain(&self.down)
    }

    /// The experts over their picks `rows` of `x` (`[n][d]`), added into `out`, each
    /// as [`Self::run`] computes it ([`crate::gen_arch::run_routed`]).
    fn run_routed(
        &self,
        rows: &[Vec<(usize, f32)>],
        x: &[f32],
        d: usize,
        act: Act,
        out: &mut [f32],
    ) {
        let scales = |e: usize| {
            if self.fused {
                let s = scale_of(&self.s_gu, e);
                (s, s)
            } else {
                (scale_of(&self.s_gu, e), scale_of(&self.s_up, e))
            }
        };
        crate::gen_arch::run_routed(
            rows,
            x,
            d,
            self.ff,
            false,
            &|e| {
                let up = (!self.fused).then(|| &self.up[e]);
                (&self.gu[e], up, &self.down[e])
            },
            &|e, g, u, a| {
                let (sg, su) = scales(e);
                a.iter_mut()
                    .zip(g.iter().zip(u))
                    .for_each(|(a, (gv, uv))| *a = act.apply(gv * sg, uv * su))
            },
            &|e| scale_of(&self.s_down, e),
            out,
        );
    }

    /// Expert `e` over `c` rows of `x`.
    fn run(&self, e: usize, x: &[f32], c: usize, d: usize, act: Act) -> Vec<f32> {
        let ff = self.ff;
        let mut g = vec![0f32; c * ff];
        let mut u = vec![0f32; c * ff];
        let (sg, su) = if self.fused {
            let mut gu = vec![0f32; c * 2 * ff];
            mm(&self.gu[e], x, &mut gu, 2 * ff, d, c);
            for (r, row) in gu.chunks(2 * ff).enumerate() {
                g[r * ff..(r + 1) * ff].copy_from_slice(&row[..ff]);
                u[r * ff..(r + 1) * ff].copy_from_slice(&row[ff..]);
            }
            let s = scale_of(&self.s_gu, e);
            (s, s)
        } else {
            mm(&self.gu[e], x, &mut g, ff, d, c);
            mm(&self.up[e], x, &mut u, ff, d, c);
            (scale_of(&self.s_gu, e), scale_of(&self.s_up, e))
        };
        g.iter_mut()
            .zip(&u)
            .for_each(|(a, b)| *a = act.apply(*a * sg, *b * su));
        let mut y = vec![0f32; c * d];
        mm(&self.down[e], &g, &mut y, d, ff, c);
        let sd = scale_of(&self.s_down, e);
        if sd != 1.0 {
            y.iter_mut().for_each(|a| *a *= sd);
        }
        y
    }
}

struct Moe {
    /// `[n_exp + n_shared, d]`: the routed experts' logits, then (v1) the shared experts'.
    router: Tensor,
    /// Selection bias per routed expert (`exp_probs_b`).
    bias: Vec<f32>,
    experts: Experts,
    shared: Option<Experts>,
    /// v1: the router's `global_scale` (`ffn_gscale`).
    gscale: f32,
    top_k: usize,
}

enum Ffn {
    /// v1's leading dense layers: `down(silu(gate x) * up x) * gscale`.
    Dense {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        ff: usize,
        gscale: f32,
    },
    Moe(Moe),
}

struct Attn {
    sliding: bool,
    nh: usize,
    nkv: usize,
    hd: usize,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    /// The relative states, `[nh * d_rel, d]` (`attn_r` / `attn_rel`).
    wr: Tensor,
    /// `[extent][d_rel]`: one row of the bias bank per backward distance.
    rel: Vec<f32>,
    extent: usize,
    /// k / v short-conv taps, `[nkv * hd][K]`.
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    /// v1: the per-head q / k norms' weights (`[hd]`).
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// v2: the scales ahead of the q / relative-state clips (`[nh][hd]`, `[nh][d_rel]`).
    q_scale: Vec<f32>,
    r_scale: Vec<f32>,
    /// v2: sink logits (`[nh, d]`), output gate (`[nh * hd, d]`).
    sink: Option<Tensor>,
    gate: Option<Tensor>,
    /// v2 full layers: the dynamic conv taps (`[nkv * K, d]`).
    k_dyn: Option<Tensor>,
    v_dyn: Option<Tensor>,
}

impl Attn {
    fn bytes(&self) -> u64 {
        [&self.wq, &self.wk, &self.wv, &self.wo, &self.wr]
            .into_iter()
            .chain(self.sink.iter())
            .chain(self.gate.iter())
            .chain(self.k_dyn.iter())
            .chain(self.v_dyn.iter())
            .map(tensor_bytes)
            .sum()
    }
}

/// One message gate (HF `MessageGate`): `[rank, 2 d]`, `[d, rank]`, `[d, rank]`.
struct Gate {
    down: Tensor,
    forget: Tensor,
    gain: Tensor,
    rank: usize,
}

struct LoopCtl {
    /// `[4][d]`: the message queries for q, k, v and the FFN.
    msg_q: Vec<f32>,
    /// q, k, v, FFN.
    gates: [Gate; 4],
}

struct Layer {
    attn: Attn,
    /// v1 every layer, v2 the sliding layers.
    attn_norm: Vec<f32>,
    /// v2 full layers: the q / k / v input norms.
    qkv_norm: Option<[Vec<f32>; 3]>,
    ffn_norm: Vec<f32>,
    /// `[d][K]`.
    post_attn_conv: Vec<f32>,
    post_ffn_conv: Vec<f32>,
    /// v2: the attention inputs' residual queries (`[1 or 3][d]`; empty on layer 0).
    attn_res_q: Vec<f32>,
    ffn_res_q: Vec<f32>,
    ffn: Ffn,
    loop_ctl: Option<LoopCtl>,
}

impl Layer {
    /// Bytes of the weights read for every token (all but the routed experts).
    fn dense_bytes(&self) -> u64 {
        let ffn = match &self.ffn {
            Ffn::Dense { gate, up, down, .. } => {
                tensor_bytes(gate) + tensor_bytes(up) + tensor_bytes(down)
            }
            Ffn::Moe(m) => tensor_bytes(&m.router) + m.shared.as_ref().map_or(0, Experts::bytes),
        };
        let gates = self.loop_ctl.as_ref().map_or(0, |c| {
            c.gates
                .iter()
                .map(|g| tensor_bytes(&g.down) + tensor_bytes(&g.forget) + tensor_bytes(&g.gain))
                .sum::<u64>()
        });
        self.attn.bytes() + ffn + gates
    }

    fn expert_bytes(&self) -> u64 {
        match &self.ffn {
            Ffn::Moe(m) => m.experts.bytes(),
            Ffn::Dense { .. } => 0,
        }
    }
}

pub struct InklingModel {
    pub arch: String,
    pub vocab: usize,
    pub ctx_train: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    v2: bool,
    d: usize,
    eps: f32,
    /// Short-conv kernel size.
    kconv: usize,
    d_rel: usize,
    window: usize,
    /// Full layers' log scaling: `n_floor` (none: tau = 1) and alpha.
    n_floor: Option<f32>,
    alpha: f32,
    qk_clip: f32,
    rel_clip: f32,
    /// v1: the head's input divisor (`logit_scale_denom`).
    logit_div: f32,
    /// v2: the final logit soft-cap (0: none).
    final_cap: f32,
    unpadded: usize,
    route_scale: f32,
    act: Act,
    /// v2: layers per attention-residual block.
    block_size: usize,
    token_embd: Tensor,
    embd_norm: Vec<f32>,
    output: Tensor,
    output_norm: Vec<f32>,
    out_res_q: Vec<f32>,
    layers: Vec<Layer>,
    /// `[start, end)` of the looped layers (`(n, n)`: none) and the passes over them.
    loop_range: (usize, usize),
    passes: usize,
    gpu_dense: u32,
    gpu_experts: u32,
    head_on_gpu: bool,
}

/// One virtual layer's K/V: f16 rows of `nkv * hd`, by position — or, on a sliding layer,
/// by position modulo a ring of `window + PREFILL_ROWS` slots.
struct KvRing {
    k: Vec<f16>,
    v: Vec<f16>,
    row: usize,
    ring: Option<usize>,
}

impl KvRing {
    #[inline]
    fn slot(&self, pos: usize) -> usize {
        self.ring.map_or(pos, |c| pos % c)
    }

    fn reserve(&mut self, end: usize) {
        let slots = self.ring.map_or(end, |c| c.min(end));
        let need = slots * self.row;
        if self.k.len() < need {
            self.k.resize(need, f16::ZERO);
            self.v.resize(need, f16::ZERO);
        }
    }

    fn write(&mut self, pos: usize, k_row: &[f32], v_row: &[f32]) {
        let o = self.slot(pos) * self.row;
        for (a, b) in self.k[o..o + self.row].iter_mut().zip(k_row) {
            *a = f16::from_f32(*b);
        }
        for (a, b) in self.v[o..o + self.row].iter_mut().zip(v_row) {
            *a = f16::from_f32(*b);
        }
    }
}

/// Per virtual layer (layer, loop pass): K/V and the four short convs' input histories
/// (`[K - 1][channels]`, oldest first).
struct VLayer {
    kv: KvRing,
    k_hist: Vec<f32>,
    v_hist: Vec<f32>,
    a_hist: Vec<f32>,
    f_hist: Vec<f32>,
}

/// Per-request state of an [`InklingModel`].
pub struct InklingState {
    layers: Vec<VLayer>,
    len: usize,
}

impl InklingModel {
    pub fn load(gguf: &Gguf) -> Result<Self, LlamaLoadError> {
        let arch = gguf
            .architecture()
            .ok_or_else(|| missing("general.architecture".into()))?
            .to_string();
        let v2 = arch != "inkling";
        let key = |s: &str| format!("{arch}.{s}");
        let req = |s: &str| md_u32(gguf, &key(s)).ok_or_else(|| missing(key(s)));
        let f32_or = |s: &str, dflt: f32| {
            md_f32(gguf, &key(s))
                .or_else(|| md_u32(gguf, &key(s)).map(|v| v as f32))
                .unwrap_or(dflt)
        };
        // v1 and v2 spell the same knob differently.
        let pick = |a: &str, b: &str| if v2 { key(a) } else { key(b) };
        let n_layers = req("block_count")? as usize;
        let d = req("embedding_length")? as usize;
        let heads = md_per_layer(gguf, &key("attention.head_count"), n_layers)
            .ok_or_else(|| missing(key("attention.head_count")))?;
        let kv_heads = md_per_layer(gguf, &key("attention.head_count_kv"), n_layers)
            .unwrap_or_else(|| heads.clone());
        let hd_full = md_u32(gguf, &key("attention.key_length")).unwrap_or(128) as usize;
        let hd_swa = md_u32(gguf, &key("attention.key_length_swa")).map_or(hd_full, |v| v as usize);
        let eps = f32_or("attention.layer_norm_rms_epsilon", 1e-6);
        let sliding = md_bool_array(gguf, &key("attention.sliding_window_pattern"))
            .ok_or_else(|| missing(key("attention.sliding_window_pattern")))?;
        if sliding.len() != n_layers {
            return Err(bad(format!(
                "{arch}: sliding_window_pattern of {} for {n_layers} layers",
                sliding.len()
            )));
        }
        let window =
            md_u32(gguf, &key("attention.sliding_window")).unwrap_or(if v2 { 1024 } else { 512 })
                as usize;
        let d_rel =
            md_u32(gguf, &pick("attention.relative_length", "d_rel")).unwrap_or(16) as usize;
        let kconv =
            md_u32(gguf, &pick("shortconv.l_cache", "shortconv_kernel")).unwrap_or(4) as usize;
        let floor_key = pick("attention.log_scale_floor", "log_scaling_n_floor");
        let n_floor = md_f32(gguf, &floor_key)
            .or_else(|| md_u32(gguf, &floor_key).map(|v| v as f32))
            .filter(|&f| f > 0.0);
        let alpha = md_f32(
            gguf,
            &pick("attention.log_scale_alpha", "log_scaling_alpha"),
        )
        .unwrap_or(0.1);
        let qk_clip = f32_or("attention.qk_clip", 22.627_417);
        let rel_clip = f32_or("attention.relative_clip", 8.0);
        let route_scale = f32_or("expert_weights_scale", 8.0);
        let top_k = md_u32(gguf, &key("expert_used_count")).unwrap_or(8) as usize;
        let n_shared = md_u32(gguf, &key("expert_shared_count")).unwrap_or(0) as usize;
        let block_size = if v2 {
            md_u32(gguf, &key("attn_res.block_size"))
                .unwrap_or(6)
                .max(1) as usize
        } else {
            0
        };
        let act = if v2 {
            Act::Capped {
                g: f32_or("activation.situ_beta", 4.0),
                u: f32_or("activation.situ_linear_beta", 25.0),
            }
        } else {
            Act::Silu
        };
        if kconv < 2 || d_rel == 0 {
            return Err(bad(format!("{arch}: conv kernel {kconv}, d_rel {d_rel}")));
        }
        let loop_range = match (
            md_u32(gguf, &key("loop.start")),
            md_u32(gguf, &key("loop.end")),
        ) {
            (Some(s), Some(e)) if s < e && (e as usize) <= n_layers && s > 0 => {
                (s as usize, e as usize)
            }
            (None, None) => (n_layers, n_layers),
            (s, e) => return Err(bad(format!("{arch}: loop range {s:?}..{e:?}"))),
        };
        let looped = loop_range.0 < loop_range.1;
        let passes = if looped {
            md_u32(gguf, &key("loop.count")).unwrap_or(1).max(1) as usize
        } else {
            1
        };
        if md_bool(gguf, &key("loop.varying")) == Some(true) {
            return Err(bad(format!(
                "{arch}: a varying-loop (varloop) model is not supported"
            )));
        }

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("blk.{i}");
            let t = |s: &str| format!("{p}.{s}");
            let w = |s: &str| load_weight(gguf, &t(s));
            let nrm = |s: &str| load_norm(gguf, &t(s));
            let has = |s: &str| gguf.tensor(&t(s)).is_some();
            let sl = sliding[i];
            let (nh, nkv) = (heads[i], kv_heads[i].max(1));
            let hd = if sl { hd_swa } else { hd_full };
            if nh == 0 || !nh.is_multiple_of(nkv) {
                return Err(bad(format!("{p}: {nh} heads, {nkv} kv heads")));
            }
            let nk = nkv * hd;
            let check = |name: &str, v: &[f32], want: usize| {
                if v.len() == want {
                    Ok(())
                } else {
                    Err(bad(format!("{}: {} values, want {want}", t(name), v.len())))
                }
            };

            let rel_name = if v2 {
                "attn_rel_bias.weight"
            } else {
                "attn_rel_proj.weight"
            };
            let rel_info = gguf
                .tensor(&t(rel_name))
                .ok_or_else(|| missing(t(rel_name)))?;
            let raw = nrm(rel_name)?;
            let extent = raw.len() / d_rel;
            if extent == 0 || raw.len() != extent * d_rel {
                return Err(bad(format!("{}: {} values", t(rel_name), raw.len())));
            }
            // `[extent][d_rel]` where the stored rows are d_rel wide, else transposed.
            let rel = if rel_info.dims.first() == Some(&(d_rel as u64)) {
                raw
            } else {
                let mut r = vec![0f32; raw.len()];
                for (j, row) in raw.chunks(extent).enumerate() {
                    for (e, &v) in row.iter().enumerate() {
                        r[e * d_rel + j] = v;
                    }
                }
                r
            };
            let (kc_name, vc_name, ac_name, fc_name) = if v2 {
                (
                    "attn_k_conv.weight",
                    "attn_v_conv.weight",
                    "attn_post_conv.weight",
                    "ffn_post_conv.weight",
                )
            } else {
                (
                    "shortconv_k.weight",
                    "shortconv_v.weight",
                    "shortconv_attn.weight",
                    "shortconv_mlp.weight",
                )
            };
            let k_conv = nrm(kc_name)?;
            check(kc_name, &k_conv, nk * kconv)?;
            let v_conv = nrm(vc_name)?;
            check(vc_name, &v_conv, nk * kconv)?;
            let post_attn_conv = nrm(ac_name)?;
            check(ac_name, &post_attn_conv, d * kconv)?;
            let post_ffn_conv = nrm(fc_name)?;
            check(fc_name, &post_ffn_conv, d * kconv)?;

            let dynamic = v2 && !sl;
            let opt_w = |s: &str| -> Result<Option<Tensor>, LlamaLoadError> {
                if has(s) {
                    w(s).map(Some)
                } else {
                    Ok(None)
                }
            };
            let attn = Attn {
                sliding: sl,
                nh,
                nkv,
                hd,
                wq: w("attn_q.weight")?,
                wk: w("attn_k.weight")?,
                wv: w("attn_v.weight")?,
                wo: w("attn_output.weight")?,
                wr: w(if v2 {
                    "attn_rel.weight"
                } else {
                    "attn_r.weight"
                })?,
                rel,
                extent,
                k_conv,
                v_conv,
                q_norm: if v2 {
                    Vec::new()
                } else {
                    nrm("attn_q_norm.weight")?
                },
                k_norm: if v2 {
                    Vec::new()
                } else {
                    nrm("attn_k_norm.weight")?
                },
                q_scale: if v2 {
                    nrm("attn_q_clip.weight")?
                } else {
                    Vec::new()
                },
                r_scale: if v2 {
                    nrm("attn_rel_clip.weight")?
                } else {
                    Vec::new()
                },
                sink: if v2 {
                    opt_w("attn_sink_proj.weight")?
                } else {
                    None
                },
                gate: if v2 { opt_w("attn_gate.weight")? } else { None },
                k_dyn: if dynamic {
                    Some(w("attn_k_conv_proj.weight")?)
                } else {
                    None
                },
                v_dyn: if dynamic {
                    Some(w("attn_v_conv_proj.weight")?)
                } else {
                    None
                },
            };
            if v2 {
                check("attn_q_clip.weight", &attn.q_scale, nh * hd)?;
                check("attn_rel_clip.weight", &attn.r_scale, nh * d_rel)?;
            } else {
                check("attn_q_norm.weight", &attn.q_norm, hd)?;
                check("attn_k_norm.weight", &attn.k_norm, hd)?;
            }

            let (attn_norm, qkv_norm) = if v2 && !sl {
                (
                    Vec::new(),
                    Some([
                        nrm("attn_q_inp_norm.weight")?,
                        nrm("attn_k_inp_norm.weight")?,
                        nrm("attn_v_inp_norm.weight")?,
                    ]),
                )
            } else {
                (nrm("attn_norm.weight")?, None)
            };
            let (attn_res_q, ffn_res_q) = if v2 {
                let a = if has("attn_res_query.weight") {
                    nrm("attn_res_query.weight")?
                } else {
                    Vec::new()
                };
                let want = if sl { d } else { 3 * d };
                if !a.is_empty() && a.len() != want {
                    return Err(bad(format!(
                        "{}: {} values",
                        t("attn_res_query.weight"),
                        a.len()
                    )));
                }
                if a.is_empty() && i > 0 {
                    return Err(missing(t("attn_res_query.weight")));
                }
                let f = nrm("ffn_res_query.weight")?;
                check("ffn_res_query.weight", &f, d)?;
                (a, f)
            } else {
                (Vec::new(), Vec::new())
            };

            let gscale = if has("ffn_gscale.weight") {
                nrm("ffn_gscale.weight")?.first().copied().unwrap_or(1.0)
            } else {
                1.0
            };
            let ffn = if has("ffn_gate.weight") {
                let gate = w("ffn_gate.weight")?;
                let ff = gate.element_count() as usize / d;
                Ffn::Dense {
                    gate,
                    up: w("ffn_up.weight")?,
                    down: w("ffn_down.weight")?,
                    ff,
                    gscale,
                }
            } else {
                let experts = Experts::load(gguf, &p, "exps", d)?
                    .ok_or_else(|| missing(t("ffn_down_exps.weight")))?;
                let shared = if v2 {
                    None
                } else {
                    Experts::load(gguf, &p, "shexp", d)?
                };
                let ns = shared.as_ref().map_or(0, Experts::len);
                if !v2 && ns != n_shared {
                    return Err(bad(format!(
                        "{p}: {ns} shared experts, metadata {n_shared}"
                    )));
                }
                let router = w("ffn_gate_inp.weight")?;
                let ne = experts.len();
                if router.element_count() as usize != (ne + ns) * d {
                    return Err(bad(format!(
                        "{}: {} rows for {ne} + {ns} experts",
                        t("ffn_gate_inp.weight"),
                        router.element_count() as usize / d
                    )));
                }
                let bias = if has("exp_probs_b.bias") {
                    nrm("exp_probs_b.bias")?
                } else {
                    vec![0.0; ne]
                };
                check("exp_probs_b.bias", &bias, ne)?;
                Ffn::Moe(Moe {
                    router,
                    bias,
                    experts,
                    shared,
                    gscale,
                    top_k: top_k.clamp(1, ne),
                })
            };

            let loop_ctl = if looped && (loop_range.0..loop_range.1).contains(&i) {
                let gate = |x: &str| -> Result<Gate, LlamaLoadError> {
                    let down = w(&format!("loop_{x}_ctrl_down.weight"))?;
                    let rank = down.element_count() as usize / (2 * d);
                    Ok(Gate {
                        down,
                        forget: w(&format!("loop_{x}_ctrl_forget.weight"))?,
                        gain: w(&format!("loop_{x}_ctrl_gain.weight"))?,
                        rank,
                    })
                };
                let msg_q = nrm("loop_msg_query.weight")?;
                check("loop_msg_query.weight", &msg_q, 4 * d)?;
                Some(LoopCtl {
                    msg_q,
                    gates: [gate("q")?, gate("k")?, gate("v")?, gate("ffn")?],
                })
            } else {
                None
            };

            layers.push(Layer {
                attn,
                attn_norm,
                qkv_norm,
                ffn_norm: nrm("ffn_norm.weight")?,
                post_attn_conv,
                post_ffn_conv,
                attn_res_q,
                ffn_res_q,
                ffn,
                loop_ctl,
            });
        }

        let token_embd = load_weight(gguf, "token_embd.weight")?;
        let output = if gguf.tensor("output.weight").is_some() {
            load_weight(gguf, "output.weight")?
        } else {
            token_embd.clone()
        };
        let vocab = output.element_count() as usize / d;
        let unpadded = md_u32(gguf, &pick("vocab_size_unpadded", "unpadded_vocab_size"))
            .map_or(vocab, |v| (v as usize).min(vocab));
        let out_res_q = if v2 {
            load_norm(gguf, "output_res_query.weight")?
        } else {
            Vec::new()
        };
        let tok_id = |s: &str| md_u32(gguf, s);
        let mut m = InklingModel {
            arch: arch.clone(),
            vocab,
            ctx_train: md_u32(gguf, &key("context_length")).unwrap_or(1 << 20) as usize,
            bos_token_id: tok_id("tokenizer.ggml.bos_token_id"),
            eos_token_id: tok_id("tokenizer.ggml.eos_token_id"),
            v2,
            d,
            eps,
            kconv,
            d_rel,
            window: window.max(1),
            n_floor,
            alpha,
            qk_clip,
            rel_clip,
            logit_div: if v2 {
                1.0
            } else {
                f32_or("logit_scale_denom", 1.0)
            },
            final_cap: if v2 {
                f32_or("final_logit_softcapping", 0.0)
            } else {
                0.0
            },
            unpadded,
            route_scale,
            act,
            block_size,
            embd_norm: load_norm(gguf, "token_embd_norm.weight")?,
            token_embd,
            output,
            output_norm: load_norm(gguf, "output_norm.weight")?,
            out_res_q,
            layers,
            loop_range,
            passes,
            gpu_dense: 0,
            gpu_experts: 0,
            head_on_gpu: false,
        };
        m.plan_gpu();
        tracing::info!(
            arch = %arch,
            layers = n_layers,
            d_model = d,
            vocab,
            loop_layers = loop_range.1 - loop_range.0,
            passes,
            gpu_dense = m.gpu_dense,
            gpu_experts = m.gpu_experts,
            head_on_gpu = m.head_on_gpu,
            "Inkling forward (inkling_arch) loaded"
        );
        Ok(m)
    }

    /// Size the GPU cutoffs to free VRAM: the LM head first, then every layer's
    /// non-expert weights (each read every token), then the routed experts layer by
    /// layer, ~1.5 GiB held back. Off CUDA every layer is offered to the dispatch.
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
        let mut nd = 0u32;
        for l in &self.layers {
            let b = l.dense_bytes();
            if b > budget {
                break;
            }
            budget -= b;
            nd += 1;
        }
        let mut ne = 0u32;
        if nd == n {
            for l in &self.layers {
                let b = l.expert_bytes();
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

    /// The virtual layers: every layer, then one copy of the loop layers per extra pass.
    fn n_virtual(&self) -> usize {
        let (s, e) = self.loop_range;
        self.layers.len() + (self.passes - 1) * (e - s)
    }

    pub fn new_state(&self) -> InklingState {
        let nl = self.layers.len();
        let (s, e) = self.loop_range;
        let hr = self.kconv - 1;
        let layers = (0..self.n_virtual())
            .map(|vi| {
                let li = if vi < nl { vi } else { s + (vi - nl) % (e - s) };
                let a = &self.layers[li].attn;
                let nk = a.nkv * a.hd;
                VLayer {
                    kv: KvRing {
                        k: Vec::new(),
                        v: Vec::new(),
                        row: nk,
                        ring: a.sliding.then_some(self.window + PREFILL_ROWS),
                    },
                    k_hist: vec![0.0; hr * nk],
                    v_hist: vec![0.0; hr * nk],
                    a_hist: vec![0.0; hr * self.d],
                    f_hist: vec![0.0; hr * self.d],
                }
            })
            .collect();
        InklingState { layers, len: 0 }
    }

    /// Run `ids` after everything `st` has seen; the last token's logits into `logits`.
    pub fn forward_tokens(&self, ids: &[i32], st: &mut InklingState, logits: &mut [f32]) {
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

    fn run_rows(&self, ids: &[i32], st: &mut InklingState, logits: Option<&mut [f32]>) {
        let n = ids.len();
        let d = self.d;
        let pos0 = st.len;
        let tr = trace_on();
        crate::accel::set_n_gpu_layers(self.gpu_dense);
        let mut e = vec![0f32; n * d];
        k::embed_lookup_tensor(&self.token_embd, ids, &mut e, d);
        let mut h = rms_rows(&e, &self.embd_norm, d, self.eps);
        drop(e);
        if tr {
            trace("embed", &h[(n - 1) * d..]);
        }
        let nl = self.layers.len();
        let (ls, le) = self.loop_range;
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut run =
            |li: usize, vi: usize, h: &[f32], blocks: &mut Vec<Vec<f32>>, msgs: Option<&[f32]>| {
                let out = self.layer(li, &mut st.layers[vi], h, blocks, msgs, n, pos0);
                if tr && (li < 2 || li + 1 == nl || vi >= nl) {
                    trace(&format!("layer {li} (virtual {vi})"), &out[(n - 1) * d..]);
                }
                out
            };
        for li in 0..ls {
            h = run(li, li, &h, &mut blocks, None);
        }
        if ls < le {
            let (pre_h, pre_b) = (h.clone(), blocks.clone());
            let num_pre = blocks.len();
            for li in ls..le {
                h = run(li, li, &h, &mut blocks, None);
            }
            for pass in 1..self.passes {
                // HF skips the block the first loop layer appended (the pre-loop state, the
                // same in every pass).
                let prev_b: Vec<Vec<f32>> = blocks
                    .get(num_pre + 1..)
                    .map_or_else(Vec::new, <[_]>::to_vec);
                let prev_h = std::mem::replace(&mut h, pre_h.clone());
                blocks = pre_b.clone();
                let ent: Vec<&[f32]> = prev_b.iter().map(Vec::as_slice).collect();
                for (j, li) in (ls..le).enumerate() {
                    let ctl = self.layers[li].loop_ctl.as_ref().expect("loop layer");
                    let msgs = attn_res(&ent, &prev_h, &ctl.msg_q, 4, d, n);
                    let vi = nl + (pass - 1) * (le - ls) + j;
                    h = run(li, vi, &h, &mut blocks, Some(&msgs));
                }
            }
            for li in le..nl {
                h = run(li, li, &h, &mut blocks, None);
            }
        }
        st.len += n;
        let Some(logits) = logits.filter(|_| !crate::accel::head_skipped()) else {
            return;
        };
        let last = &h[(n - 1) * d..];
        let mut x = if self.v2 {
            let ent: Vec<&[f32]> = blocks.iter().map(|b| &b[(n - 1) * d..]).collect();
            attn_res(&ent, last, &self.out_res_q, 1, d, 1)
        } else {
            last.to_vec()
        };
        rms_w(&mut x, &self.output_norm, self.eps);
        if self.logit_div != 1.0 {
            let inv = 1.0 / self.logit_div;
            x.iter_mut().for_each(|a| *a *= inv);
        }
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
        if self.final_cap > 0.0 {
            let c = self.final_cap;
            logits[..self.unpadded]
                .iter_mut()
                .for_each(|a| *a = softcap(*a, c));
        }
        logits[self.unpadded..self.vocab].fill(f32::NEG_INFINITY);
        if tr {
            trace("head in", &x);
            trace("logits", &logits[..self.unpadded]);
        }
    }

    /// One layer over `n` rows: v1's plain residual, or v2's block residuals (`blocks`
    /// gains `h` at a boundary) with the loop messages (`[n][4][d]`) where given.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        li: usize,
        vs: &mut VLayer,
        h: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        msgs: Option<&[f32]>,
        n: usize,
        pos0: usize,
    ) -> Vec<f32> {
        let l = &self.layers[li];
        let (d, eps, kk) = (self.d, self.eps, self.kconv);
        crate::accel::set_current_layer_idx(li as u32);
        if !self.v2 {
            let x = rms_rows(h, &l.attn_norm, d, eps);
            let a = self.attention(&l.attn, vs, &x, &x, &x, n, pos0);
            let a = short_conv(&mut vs.a_hist, &a, &l.post_attn_conv, d, kk, 1.0);
            let h = add(h, &a);
            let x = rms_rows(&h, &l.ffn_norm, d, eps);
            let m = self.ffn(li, &l.ffn, &x, n);
            let m = short_conv(&mut vs.f_hist, &m, &l.post_ffn_conv, d, kk, 1.0);
            return add(&h, &m);
        }
        let cs = 1.0 / ((kk + 1) as f32).sqrt();
        let gated = |g: usize, x: Vec<f32>| -> Vec<f32> {
            match (msgs, &l.loop_ctl) {
                (Some(m), Some(c)) => self.msg_gate(&c.gates[g], &x, &query_rows(m, g, 4, d), n),
                _ => x,
            }
        };
        let ent: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
        let (qin, kin, vin) = match &l.qkv_norm {
            None => {
                let x = if l.attn_res_q.is_empty() {
                    h.to_vec()
                } else {
                    attn_res(&ent, h, &l.attn_res_q, 1, d, n)
                };
                if msgs.is_some() {
                    let q = rms_rows(&gated(0, x.clone()), &l.attn_norm, d, eps);
                    let k = rms_rows(&gated(1, x.clone()), &l.attn_norm, d, eps);
                    let v = rms_rows(&gated(2, x), &l.attn_norm, d, eps);
                    (q, Some(k), Some(v))
                } else {
                    (rms_rows(&x, &l.attn_norm, d, eps), None, None)
                }
            }
            Some([nq, nk, nv]) => {
                let (xq, xk, xv) = if l.attn_res_q.is_empty() {
                    (h.to_vec(), h.to_vec(), h.to_vec())
                } else {
                    let o = attn_res(&ent, h, &l.attn_res_q, 3, d, n);
                    (
                        query_rows(&o, 0, 3, d),
                        query_rows(&o, 1, 3, d),
                        query_rows(&o, 2, 3, d),
                    )
                };
                (
                    rms_rows(&gated(0, xq), nq, d, eps),
                    Some(rms_rows(&gated(1, xk), nk, d, eps)),
                    Some(rms_rows(&gated(2, xv), nv, d, eps)),
                )
            }
        };
        drop(ent);
        let a = self.attention(
            &l.attn,
            vs,
            &qin,
            kin.as_deref().unwrap_or(&qin),
            vin.as_deref().unwrap_or(&qin),
            n,
            pos0,
        );
        let a = short_conv(&mut vs.a_hist, &a, &l.post_attn_conv, d, kk, cs);
        let boundary = li.is_multiple_of(self.block_size);
        let r = if boundary { a } else { add(h, &a) };
        let mut ent: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
        if boundary {
            ent.push(h);
        }
        let m_in = gated(3, attn_res(&ent, &r, &l.ffn_res_q, 1, d, n));
        drop(ent);
        let x = rms_rows(&m_in, &l.ffn_norm, d, eps);
        let m = self.ffn(li, &l.ffn, &x, n);
        let m = short_conv(&mut vs.f_hist, &m, &l.post_ffn_conv, d, kk, cs);
        if boundary {
            blocks.push(h.to_vec());
        }
        add(&r, &m)
    }

    /// HF `MessageGate`: `(1 - tanh(W_f z)) x + tanh(W_g z) m`, `z = W_down [rms(x); rms(m)]`.
    fn msg_gate(&self, g: &Gate, x: &[f32], m: &[f32], n: usize) -> Vec<f32> {
        let d = self.d;
        let eps = self.eps;
        let mut cat = vec![0f32; n * 2 * d];
        cat.par_chunks_mut(2 * d).enumerate().for_each(|(r, c)| {
            let (a, b) = c.split_at_mut(d);
            rms_plain(&x[r * d..(r + 1) * d], a, eps);
            rms_plain(&m[r * d..(r + 1) * d], b, eps);
        });
        let mut z = vec![0f32; n * g.rank];
        mm(&g.down, &cat, &mut z, g.rank, 2 * d, n);
        let mut f = vec![0f32; n * d];
        mm(&g.forget, &z, &mut f, d, g.rank, n);
        let mut gn = vec![0f32; n * d];
        mm(&g.gain, &z, &mut gn, d, g.rank, n);
        x.iter()
            .zip(m)
            .zip(f.iter().zip(&gn))
            .map(|((&xv, &mv), (&fv, &gv))| (1.0 - fv.tanh()) * xv + gv.tanh() * mv)
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        a: &Attn,
        vs: &mut VLayer,
        qin: &[f32],
        kin: &[f32],
        vin: &[f32],
        n: usize,
        pos0: usize,
    ) -> Vec<f32> {
        let d = self.d;
        let (nh, nkv, hd, dr, kk) = (a.nh, a.nkv, a.hd, self.d_rel, self.kconv);
        let (nq, nk) = (nh * hd, nkv * hd);
        let eps = self.eps;
        let mut q = vec![0f32; n * nq];
        mm(&a.wq, qin, &mut q, nq, d, n);
        let mut kx = vec![0f32; n * nk];
        mm(&a.wk, kin, &mut kx, nk, d, n);
        let mut vx = vec![0f32; n * nk];
        mm(&a.wv, vin, &mut vx, nk, d, n);
        let mut r = vec![0f32; n * nh * dr];
        mm(&a.wr, qin, &mut r, nh * dr, d, n);
        let (mut kc, mut vc) = match (&a.k_dyn, &a.v_dyn) {
            (Some(kd), Some(vd)) => {
                let mut dk = vec![0f32; n * nkv * kk];
                mm(kd, kin, &mut dk, nkv * kk, d, n);
                let mut dv = vec![0f32; n * nkv * kk];
                mm(vd, vin, &mut dv, nkv * kk, d, n);
                (
                    dyn_conv(&mut vs.k_hist, &kx, &a.k_conv, &dk, nk, kk, nkv),
                    dyn_conv(&mut vs.v_hist, &vx, &a.v_conv, &dv, nk, kk, nkv),
                )
            }
            _ => {
                let cs = if self.v2 {
                    1.0 / ((kk + 1) as f32).sqrt()
                } else {
                    1.0
                };
                (
                    short_conv(&mut vs.k_hist, &kx, &a.k_conv, nk, kk, cs),
                    short_conv(&mut vs.v_hist, &vx, &a.v_conv, nk, kk, cs),
                )
            }
        };
        drop((kx, vx));
        let full = !a.sliding;
        let tau = |p: usize| match self.n_floor {
            Some(f) if full => 1.0 + self.alpha * ((p + 1) as f32 / f).max(1.0).ln(),
            _ => 1.0,
        };
        if self.v2 {
            q.par_chunks_mut(nq).enumerate().for_each(|(row, qr)| {
                let t = tau(pos0 + row);
                for (hh, qh) in qr.chunks_mut(hd).enumerate() {
                    qh.iter_mut()
                        .zip(&a.q_scale[hh * hd..(hh + 1) * hd])
                        .for_each(|(x, s)| *x *= s);
                    l2_clip(qh, self.qk_clip);
                    qh.iter_mut().for_each(|x| *x *= t);
                }
            });
            r.par_chunks_mut(nh * dr).enumerate().for_each(|(row, rr)| {
                let t = tau(pos0 + row);
                for (hh, rh) in rr.chunks_mut(dr).enumerate() {
                    rh.iter_mut()
                        .zip(&a.r_scale[hh * dr..(hh + 1) * dr])
                        .for_each(|(x, s)| *x *= s);
                    l2_clip(rh, self.rel_clip);
                    rh.iter_mut().for_each(|x| *x *= t);
                }
            });
            kc.par_chunks_mut(hd)
                .for_each(|kh| l2_clip(kh, self.qk_clip));
            vc.par_chunks_mut(hd).for_each(|vh| {
                let src = vh.to_vec();
                rms_plain(&src, vh, eps);
            });
        } else {
            q.par_chunks_mut(nq).enumerate().for_each(|(row, qr)| {
                let t = tau(pos0 + row);
                for qh in qr.chunks_mut(hd) {
                    rms_w(qh, &a.q_norm, eps);
                    qh.iter_mut().for_each(|x| *x *= t);
                }
            });
            // The bias is linear in the relative states: scaling them by tau is HF's
            // scaling of the bias.
            r.par_chunks_mut(nh * dr).enumerate().for_each(|(row, rr)| {
                let t = tau(pos0 + row);
                rr.iter_mut().for_each(|x| *x *= t);
            });
            kc.par_chunks_mut(hd)
                .for_each(|kh| rms_w(kh, &a.k_norm, eps));
        }
        vs.kv.reserve(pos0 + n);
        for row in 0..n {
            vs.kv.write(
                pos0 + row,
                &kc[row * nk..(row + 1) * nk],
                &vc[row * nk..(row + 1) * nk],
            );
        }
        drop((kc, vc));
        let sinks = a.sink.as_ref().map(|t| {
            let mut s = vec![0f32; n * nh];
            mm(t, qin, &mut s, nh, d, n);
            s
        });
        let gates = a.gate.as_ref().map(|t| {
            let mut g = vec![0f32; n * nq];
            mm(t, qin, &mut g, nq, d, n);
            g
        });
        let group = nh / nkv;
        let scale = if self.v2 {
            1.0 / (hd as f32).sqrt()
        } else {
            1.0 / hd as f32
        };
        let win = (!full).then_some(self.window);
        let kv = &vs.kv;
        let mut out = vec![0f32; n * nq];
        out.par_chunks_mut(hd).enumerate().for_each(|(idx, o)| {
            let (row, hh) = (idx / nh, idx % nh);
            let p = pos0 + row;
            let lo = win.map_or(0, |w| (p + 1).saturating_sub(w));
            let qh = &q[row * nq + hh * hd..row * nq + (hh + 1) * hd];
            let rh = &r[(row * nh + hh) * dr..(row * nh + hh + 1) * dr];
            let goff = (hh / group) * hd;
            let sink = sinks.as_ref().map(|s| s[row * nh + hh]);
            let mut sc: Vec<f32> = Vec::with_capacity(p + 1 - lo);
            let mut mx = sink.unwrap_or(f32::NEG_INFINITY);
            for j in lo..=p {
                let ko = kv.slot(j) * nk + goff;
                let kr = &kv.k[ko..ko + hd];
                let mut s = qh.iter().zip(kr).map(|(a, b)| a * b.to_f32()).sum::<f32>() * scale;
                let dist = p - j;
                if dist < a.extent {
                    s += dot(rh, &a.rel[dist * dr..(dist + 1) * dr]);
                }
                mx = mx.max(s);
                sc.push(s);
            }
            let mut den = sink.map_or(0.0, |s| (s - mx).exp());
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                den += *s;
            }
            o.fill(0.0);
            for (i, j) in (lo..=p).enumerate() {
                let vo = kv.slot(j) * nk + goff;
                let w = sc[i];
                for (ot, vt) in o.iter_mut().zip(&kv.v[vo..vo + hd]) {
                    *ot += w * vt.to_f32();
                }
            }
            let inv = 1.0 / den;
            match &gates {
                Some(g) => {
                    let gr = &g[row * nq + hh * hd..row * nq + (hh + 1) * hd];
                    for (ot, gt) in o.iter_mut().zip(gr) {
                        *ot *= inv * sigmoid(*gt);
                    }
                }
                None => o.iter_mut().for_each(|ot| *ot *= inv),
            }
        });
        let mut y = vec![0f32; n * d];
        mm(&a.wo, &out, &mut y, d, nq, n);
        y
    }

    fn ffn(&self, li: usize, f: &Ffn, x: &[f32], n: usize) -> Vec<f32> {
        let d = self.d;
        match f {
            Ffn::Dense {
                gate,
                up,
                down,
                ff,
                gscale,
            } => {
                let ff = *ff;
                let mut g = vec![0f32; n * ff];
                let mut u = vec![0f32; n * ff];
                mm(gate, x, &mut g, ff, d, n);
                mm(up, x, &mut u, ff, d, n);
                g.iter_mut().zip(&u).for_each(|(a, b)| *a = silu(*a) * b);
                let mut y = vec![0f32; n * d];
                mm(down, &g, &mut y, d, ff, n);
                if *gscale != 1.0 {
                    y.iter_mut().for_each(|a| *a *= gscale);
                }
                y
            }
            Ffn::Moe(m) => self.moe(li, m, x, n),
        }
    }

    fn moe(&self, li: usize, m: &Moe, x: &[f32], n: usize) -> Vec<f32> {
        let d = self.d;
        let ne = m.experts.len();
        let ns = m.shared.as_ref().map_or(0, Experts::len);
        let nr = ne + ns;
        let mut lg = vec![0f32; n * nr];
        mm(&m.router, x, &mut lg, nr, d, n);
        let mut rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        let mut sh_w = vec![0f32; n * ns];
        for r in 0..n {
            let l = &lg[r * nr..(r + 1) * nr];
            let s: Vec<f32> = l[..ne].iter().map(|&z| sigmoid(z)).collect();
            let choice: Vec<f32> = s.iter().zip(&m.bias).map(|(a, b)| a + b).collect();
            let idx = crate::moe::top_k_desc(&choice, m.top_k);
            if self.v2 {
                let t = idx.iter().map(|&e| s[e]).sum::<f32>() + 1e-20;
                for e in idx {
                    rows[e].push((r, s[e] / t * self.route_scale));
                }
            } else {
                // softmax over logsigmoid of the picked + shared logits.
                let sh: Vec<f32> = l[ne..].iter().map(|&z| sigmoid(z)).collect();
                let t = idx.iter().map(|&e| s[e]).sum::<f32>() + sh.iter().sum::<f32>();
                let kf = self.route_scale * m.gscale / t;
                for e in idx {
                    rows[e].push((r, s[e] * kf));
                }
                for (j, v) in sh.iter().enumerate() {
                    sh_w[r * ns + j] = v * kf;
                }
            }
        }
        let mut out = vec![0f32; n * d];
        crate::accel::set_n_gpu_layers(self.gpu_experts);
        crate::accel::set_current_layer_idx(li as u32);
        m.experts.run_routed(&rows, x, d, self.act, &mut out);
        crate::accel::set_n_gpu_layers(self.gpu_dense);
        if let Some(sh) = &m.shared {
            for j in 0..ns {
                let y = sh.run(j, x, n, d, Act::Silu);
                out.par_chunks_mut(d)
                    .zip(y.par_chunks(d))
                    .enumerate()
                    .for_each(|(r, (o, yr))| {
                        let g = sh_w[r * ns + j];
                        o.iter_mut().zip(yr).for_each(|(a, b)| *a += g * b);
                    });
            }
        }
        out
    }
}

impl SeqModel for InklingModel {
    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn new_state(&self) -> Box<dyn Any + Send> {
        Box::new(InklingModel::new_state(self))
    }

    fn forward(&self, ids: &[i32], state: &mut (dyn Any + Send), logits: &mut [f32]) {
        let _nh = crate::accel::no_head_scope(ids.len());
        if crate::accel::head_skipped() {
            logits.fill(0.0);
        }
        let st = state
            .downcast_mut::<InklingState>()
            .expect("InklingModel::forward: state is not an InklingState");
        self.forward_tokens(ids, st, logits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    /// Both convolutions give the same rows whether the sequence comes whole or in
    /// pieces (the history carries across).
    #[test]
    fn convolutions_stream_like_the_whole_sequence() {
        let (ch, kk, heads, n) = (6, 4, 2, 11);
        let x = rand(n * ch, 1);
        let w = rand(ch * kk, 2);
        let dynw = rand(n * heads * kk, 3);
        let whole_s = short_conv(&mut vec![0.0; (kk - 1) * ch], &x, &w, ch, kk, 0.5);
        let whole_d = dyn_conv(&mut vec![0.0; (kk - 1) * ch], &x, &w, &dynw, ch, kk, heads);
        let (mut hs, mut hd) = (vec![0.0; (kk - 1) * ch], vec![0.0; (kk - 1) * ch]);
        let (mut ps, mut pd) = (Vec::new(), Vec::new());
        let mut at = 0;
        for len in [1, 5, 2, 3] {
            let xs = &x[at * ch..(at + len) * ch];
            ps.extend(short_conv(&mut hs, xs, &w, ch, kk, 0.5));
            let dw = &dynw[at * heads * kk..(at + len) * heads * kk];
            pd.extend(dyn_conv(&mut hd, xs, &w, dw, ch, kk, heads));
            at += len;
        }
        assert_eq!(whole_s, ps);
        assert_eq!(whole_d, pd);
        // Row 0 sees only itself: the last tap (short) / distance 0 (dynamic).
        for c in 0..ch {
            let want = (w[c * kk + kk - 1] * x[c] + x[c]) * 0.5;
            assert!((whole_s[c] - want).abs() < 1e-6);
            let tap = w[c * kk + kk - 1] + dynw[(c / (ch / heads)) * kk];
            let want = (tap * x[c] + x[c]) / ((2 * kk + 1) as f32).sqrt();
            assert!((whole_d[c] - want).abs() < 1e-6);
        }
    }

    /// The block residual mix is a convex combination of the normed entries; a query
    /// orthogonal to everything weighs them equally.
    #[test]
    fn attn_res_mixes_the_normed_entries() {
        let (d, n) = (8, 3);
        let a = rand(n * d, 4);
        let b = rand(n * d, 5);
        let zero = vec![0f32; d];
        let o = attn_res(&[&a], &b, &zero, 1, d, n);
        for r in 0..n {
            let mut na = vec![0f32; d];
            let mut nb = vec![0f32; d];
            rms_plain(&a[r * d..(r + 1) * d], &mut na, RES_EPS);
            rms_plain(&b[r * d..(r + 1) * d], &mut nb, RES_EPS);
            for c in 0..d {
                assert!((o[r * d + c] - 0.5 * (na[c] + nb[c])).abs() < 1e-5);
            }
        }
    }
}
