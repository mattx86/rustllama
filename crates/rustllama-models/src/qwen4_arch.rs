//! Qwen4 (`qwen4exp`; HF `qwen4_moe`): a hybrid MoE whose residual is FOUR streams.
//!
//! Every layer is Gated DeltaNet (three in four) or gated full attention with a QSA
//! token indexer (every fourth), followed by a 256-expert softmax MoE with a
//! sigmoid-gated shared expert. Neither sub-block has an input norm: each reads a
//! hyper-connection MIX of the four residual streams and writes its output back into
//! every stream with its own weight (HF `GatedResidual`):
//!
//! ```text
//! hn   = rmsnorm(H[s]) * w[s]                      each stream s of the 4 (w: 1 + folded)
//! mix  = mean_s( sigmoid(W_up · silu(W_down · hn / 4))[s] * hn[s] )
//! y    = block(mix)
//! H[s] = H[s] + 2 sigmoid(W_inj · hn / 4)[s] * y   (H un-normed)
//! ```
//!
//! The streams start as four copies of the embedding; the head reads one more mix of
//! them (no injection, no final norm). Layer 1 (`ple.layers`) first adds a hashed
//! n-gram embedding (PLE): the token and its one / two predecessors hashed into 16
//! table rows, projected to a value and a key per stream, the value gated per stream by
//! the key's agreement with the normed stream, plus a dilated causal convolution of it.
//!
//! The GGUF (ggml-org's conversion) stores every `1 + w` RMSNorm weight with the 1
//! folded in, `blk.N.hc_*_down_inject` as the 256 mix rows then the 4 injection rows,
//! `attn_qkv_gate` as DeltaNet's q|k|v then z, `ssm_beta_alpha` as beta then alpha, and
//! the 32 DeltaNet value heads in the tiled order of Qwen3.5's files (value head h reads
//! key head `h % 16`) — read off the file against `Qwen/Qwen4-35B-A3B`'s safetensors.
//!
//! Attention: `attn_q` rows are, per head, the 256 query dims then 256 output-gate dims;
//! q / k per-head RMSNorm, then RoPE on the first 64 dims of each head (half-split within
//! the 64, theta 1e7; text positions make the model's mRoPE a plain one); the output is
//! multiplied by `sigmoid(gate)` before `attn_output`. The indexer picks which keys a
//! query sees: past keys in groups of 4, each group's index key the RMSNorm of the
//! group's mean raw key RoPE'd at its first position, scored by `sum over 4 heads of
//! relu(q·k) / sqrt(128)`; the top `top_k / 4` groups plus the query's own incomplete
//! group. While a query has at most `top_k / 4` complete groups behind it every group is
//! picked — dense causal attention, exactly what this computes without scoring.
//!
//! On CUDA a prefill chunk runs device-resident (`dev.rs`: the streams on the GPU through
//! every layer). Decode, and every host without CUDA, runs the host forward here: the
//! projections through the normal matvec dispatch (the GPU for the layers
//! [`Qwen4Model::plan_gpu`] sizes), attention through the tiled CPU kernels
//! (`attn_tiled`; a restricted query over its picked positions alone,
//! `decode_half_keys`), the rest on the host. The engine drives it as a [`SeqModel`] with
//! a fresh state per request (the DeltaNet and PLE states are recurrent).

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use half::f16;
use rayon::prelude::*;
use rustllama_gguf::{Gguf, MetadataValue};
use rustllama_kernels_cpu as k;
use rustllama_tensor::{Dtype, Tensor, Device, Storage, DimOrder, contiguous_strides};

use crate::gen_arch::{
    md_bool, md_bool_array, md_f32, md_u32, missing, mm, mm_multi, trace, trace_on, CatProj,
    SeqModel,
};
use crate::llama_arch::{load_norm, load_weight, LlamaLoadError};
use crate::llama_config::ConfigError;

mod dev;

use dev::{DevSt, Q4Dev};

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `ln(1 + e^x)`, without overflow.
#[inline]
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// RMSNorm `x` in place by `w`.
#[inline]
pub(crate) fn rms_w(x: &mut [f32], w: &[f32], eps: f32) {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ss + eps).sqrt();
    x.iter_mut().zip(w).for_each(|(a, b)| *a = *a * s * b);
}

/// RMSNorm every `d`-wide group of `x` (rows of `g * d`) by its slice of `w` (`g * d`).
fn groups_rmsnorm(x: &[f32], w: &[f32], y: &mut [f32], d: usize, eps: f32) {
    let g = w.len() / d;
    y.par_chunks_mut(d)
        .zip(x.par_chunks(d))
        .enumerate()
        .for_each(|(i, (yr, xr))| {
            let s = i % g;
            k::rmsnorm_f32(xr, &w[s * d..(s + 1) * d], yr, eps);
        });
}

fn md_u64_array(g: &Gguf, key: &str) -> Option<Vec<u64>> {
    match g.metadata_get(key)? {
        MetadataValue::Array(items) => items
            .iter()
            .map(|v| match v {
                MetadataValue::U64(x) => Some(*x),
                MetadataValue::I64(x) if *x >= 0 => Some(*x as u64),
                other => other.as_u32().map(u64::from),
            })
            .collect(),
        _ => None,
    }
}

pub(crate) fn bad(msg: String) -> LlamaLoadError {
    LlamaLoadError::Config(ConfigError::BadType(msg))
}

/// A tensor read a few rows at a time (the PLE n-gram table, 11.5 GB at IQ4_NL): always
/// borrowed from the mapping in its stored format, never copied.
pub(crate) fn table_tensor(gguf: &Gguf, name: &str) -> Result<Tensor, LlamaLoadError> {
    const RAW: [Dtype; 18] = [
        Dtype::Q8_0Raw,
        Dtype::Q4_0Raw,
        Dtype::Q5_0Raw,
        Dtype::Q4_1Raw,
        Dtype::Q5_1Raw,
        Dtype::Q2_KRaw,
        Dtype::Q3_KRaw,
        Dtype::Q4_KRaw,
        Dtype::Q5_KRaw,
        Dtype::Q6_KRaw,
        Dtype::Bf16Raw,
        Dtype::IQ4_XSRaw,
        Dtype::IQ4_NLRaw,
        Dtype::IQ3_SRaw,
        Dtype::IQ3_XXSRaw,
        Dtype::IQ2_XXSRaw,
        Dtype::IQ2_XSRaw,
        Dtype::IQ2_SRaw,
    ];
    let info = gguf.tensor(name).ok_or_else(|| missing(name.into()))?;
    match RAW
        .iter()
        .find(|t| rustllama_tensor::raw_passthrough_source(**t) == Some(info.dtype))
    {
        Some(&t) => Ok(Tensor::from_gguf_borrowed(gguf, name, t)?),
        None => load_weight(gguf, name),
    }
}

/// `m` rows of `t` (`[rows][kd]`, row-major blocks) from row `r0`: the tensor itself where
/// that is all of it, else a view of its storage (no copy). A fused projection is split
/// into its parts this way once, at load, and every path — host dispatch and device forward
/// alike — runs the parts: the CUDA cache keys a weight by its host address, so the fused
/// tensor and a part starting at the same byte must never both be uploaded.
fn row_view(t: &Tensor, r0: usize, m: usize, kd: usize) -> Tensor {
    if r0 == 0 && (m * kd) as u64 == t.element_count() {
        return t.clone();
    }
    let rb = t.dtype.byte_size(kd as u64) as usize;
    Tensor {
        device: t.device.clone(),
        dtype: t.dtype,
        shape: vec![m as u64, kd as u64],
        strides: vec![kd as i64, 1],
        storage: t.storage.slice(r0 * rb, m * rb),
        name: format!("{}.rows{r0}", t.name),
        dim_order: rustllama_tensor::DimOrder::RowMajor,
    }
}

/// The parts of `p` (`kd` wide) as `rows` row runs, in order: each a part of the file's or a
/// [`row_view`] of a fused one. An error where a run would cross two of the file's tensors
/// or the counts do not add up.
fn row_split<const N: usize>(
    p: &CatProj,
    kd: usize,
    rows: [usize; N],
    what: &str,
) -> Result<[Tensor; N], LlamaLoadError> {
    let parts = p.tensors();
    let mut out = Vec::with_capacity(N);
    let (mut pi, mut r0) = (0usize, 0usize);
    for m in rows {
        let t = parts
            .get(pi)
            .ok_or_else(|| bad(format!("{what}: fewer rows than {rows:?}")))?;
        let have = t.element_count() as usize / kd;
        // A row of whole blocks (every row-wise kernel's premise).
        let whole = t.dtype.byte_size((m * kd) as u64) == m as u64 * t.dtype.byte_size(kd as u64);
        if m == 0 || r0 + m > have || !whole {
            return Err(bad(format!(
                "{what}: rows {rows:?} do not split its tensors"
            )));
        }
        out.push(row_view(t, r0, m, kd));
        r0 += m;
        if r0 == have {
            pi += 1;
            r0 = 0;
        }
    }
    if pi != parts.len() {
        return Err(bad(format!("{what}: more rows than {rows:?}")));
    }
    out.try_into()
        .map_err(|_| bad(format!("{what}: {N} parts")))
}

/// One hyper-connection mix (HF `GatedResidual`).
pub struct HcMix {
    /// Per-stream RMSNorm weight `[hc * d]` (the `1 +` folded in).
    norm: Vec<f32>,
    /// `[rank, hc * d]`: the mix's down-projection.
    down: Tensor,
    /// `[hc, hc * d]`: the injection weights, where the mix injects. The file stores them
    /// after the down rows (`{p}_down_inject`) or apart (`{p}_down` + `{p}_inject`).
    inj: Option<Tensor>,
    /// `[hc * d, rank]`.
    up: Tensor,
    rank: usize,
}

impl HcMix {
    fn load(
        gguf: &Gguf,
        p: &str,
        hc: usize,
        d: usize,
        inject: bool,
    ) -> Result<Self, LlamaLoadError> {
        let down_name = if inject {
            format!("{p}_down_inject.weight")
        } else {
            format!("{p}_down.weight")
        };
        let down = if inject {
            CatProj::load(
                gguf,
                &down_name,
                &[&format!("{p}_down.weight"), &format!("{p}_inject.weight")],
            )?
        } else {
            CatProj::load(gguf, &down_name, &[])?
        };
        Self::new(
            load_norm(gguf, &format!("{p}_norm.weight"))?,
            &down,
            load_weight(gguf, &format!("{p}_up.weight"))?,
            hc,
            d,
            inject,
            &down_name,
        )
    }

    fn new(
        norm: Vec<f32>,
        down: &CatProj,
        up: Tensor,
        hc: usize,
        d: usize,
        inject: bool,
        what: &str,
    ) -> Result<Self, LlamaLoadError> {
        let w = hc * d;
        let rows = down.rows(w);
        let rank = rows
            .checked_sub(if inject { hc } else { 0 })
            .filter(|&r| r > 0)
            .ok_or_else(|| bad(format!("{what}: {rows} rows")))?;
        let (down, inj) = if inject {
            let [a, b] = row_split(down, w, [rank, hc], what)?;
            (a, Some(b))
        } else {
            let [a] = row_split(down, w, [rank], what)?;
            (a, None)
        };
        Ok(HcMix {
            norm,
            down,
            inj,
            up,
            rank,
        })
    }

    fn bytes(&self) -> u64 {
        tensor_bytes(&self.down)
            + self.inj.as_ref().map_or(0, tensor_bytes)
            + tensor_bytes(&self.up)
    }
}

/// The mix of `n` rows of `hc` streams `h` (`[n][hc * d]`): `(mix [n][d], injection
/// weights [n][hc])` — the latter empty where `m` does not inject.
fn hc_mix(m: &HcMix, h: &[f32], n: usize, d: usize, hc: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let w = hc * d;
    let mut hn = vec![0f32; n * w];
    hprof::tm("hc mix: stream norms", || {
        groups_rmsnorm(h, &m.norm, &mut hn, d, eps)
    });
    // The down rows and the injection rows over one quantization of `hn`.
    let mut lo = vec![0f32; n * m.rank];
    let mut ij = vec![0f32; if m.inj.is_some() { n * hc } else { 0 }];
    hprof::tm("hc mix: down proj", || match &m.inj {
        Some(wi) => mm_multi(&[&m.down, wi], &hn, &mut [&mut lo, &mut ij], w, n),
        None => mm(&m.down, &hn, &mut lo, m.rank, w, n),
    });
    let inv_hc = 1.0 / hc as f32;
    lo.iter_mut().for_each(|b| *b = silu(*b * inv_hc));
    let mut up = vec![0f32; n * w];
    hprof::tm("hc mix: up proj", || mm(&m.up, &lo, &mut up, w, m.rank, n));
    let mut mix = vec![0f32; n * d];
    hprof::tm("hc mix: combine", || {
        mix.par_chunks_mut(d).enumerate().for_each(|(r, o)| {
            for s in 0..hc {
                let b = r * w + s * d;
                for ((a, u), x) in o.iter_mut().zip(&up[b..b + d]).zip(&hn[b..b + d]) {
                    *a += sigmoid(*u) * x;
                }
            }
            o.iter_mut().for_each(|v| *v *= inv_hc);
        })
    });
    ij.iter_mut().for_each(|b| *b = 2.0 * sigmoid(*b * inv_hc));
    (mix, ij)
}

/// `h[r][s] += inj[r][s] * y[r]` for each of the `hc` streams.
fn inject(h: &mut [f32], inj: &[f32], y: &[f32], d: usize, hc: usize) {
    h.par_chunks_mut(hc * d).enumerate().for_each(|(r, hr)| {
        let yr = &y[r * d..(r + 1) * d];
        for s in 0..hc {
            let a = inj[r * hc + s];
            hr[s * d..(s + 1) * d]
                .iter_mut()
                .zip(yr)
                .for_each(|(x, v)| *x += a * v);
        }
    });
}

/// `RUSTLLAMA_PHASE_PROFILE=1` for the host forward: its stages timed by wall clock (the
/// GPU projections in them are host round trips, so they are inside) and summed over a
/// chunk, the table printed to stderr after each multi-row chunk.
mod hprof {
    use std::cell::RefCell;
    use std::time::Instant;

    thread_local! {
        static ACC: RefCell<Vec<(&'static str, f64, u32)>> = const { RefCell::new(Vec::new()) };
    }

    pub(super) fn on() -> bool {
        crate::dev_seq::prof::on()
    }

    /// `f`, timed under `label` when on.
    pub(super) fn tm<R>(label: &'static str, f: impl FnOnce() -> R) -> R {
        if !on() {
            return f();
        }
        let t = Instant::now();
        let r = f();
        add(label, t);
        r
    }

    /// The time since `t` under `label` (when on).
    pub(super) fn add(label: &'static str, t: Instant) {
        if !on() {
            return;
        }
        let us = t.elapsed().as_secs_f64() * 1e6;
        ACC.with(|a| {
            let mut a = a.borrow_mut();
            match a.iter_mut().find(|e| e.0 == label) {
                Some(e) => {
                    e.1 += us;
                    e.2 += 1;
                }
                None => a.push((label, us, 1)),
            }
        });
    }

    /// Print (and clear) the stages of a chunk of `rows` rows that took `total` us.
    pub(super) fn print(tag: &str, rows: usize, total: f64) {
        let mut ops = ACC.with(|a| std::mem::take(&mut *a.borrow_mut()));
        if rows < 2 || !on() {
            return;
        }
        let covered: f64 = ops.iter().map(|o| o.1).sum();
        eprintln!(
            "[{tag} profile] {rows} rows: {total:.0} us, {:.0} us outside the stages below",
            total - covered
        );
        ops.sort_by(|x, y| y.1.total_cmp(&x.1));
        for (l, us, c) in ops {
            eprintln!(
                "  {us:12.0} us {:5.1}% {c:6}  {l}",
                100.0 * us / total.max(1e-9)
            );
        }
    }
}

pub(crate) fn tensor_bytes(t: &Tensor) -> u64 {
    t.dtype.byte_size(t.element_count())
}

/// A Gated DeltaNet layer's weights.
pub struct DnLayer {
    /// `[2 qk + vd, d]`: q | k | v, the convolved channels; then `[vd, d]`, the output
    /// gate z. The file fuses them (`attn_qkv_gate`) or not (`attn_qkv` + `attn_gate`).
    qkv: Tensor,
    z: Tensor,
    /// `[n_v, d]` each (`ssm_beta_alpha`, beta's rows first, or `ssm_beta` + `ssm_alpha`).
    beta: Tensor,
    alpha: Tensor,
    /// Depthwise conv taps, `[channels][kernel]`.
    conv: Vec<f32>,
    /// `-exp(A_log)` per value head.
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    /// The output norm's weight (shared by every value head).
    norm: Vec<f32>,
    out: Tensor,
}

/// The QSA indexer of an attention layer.
pub struct Indexer {
    wq: Tensor,
    wk: Tensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

pub struct AttnLayer {
    /// Per head: the query's `hd` rows, then its output gate's `hd`.
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    indexer: Option<Indexer>,
}

// One value a layer: the variants' sizes do not matter.
#[allow(clippy::large_enum_variant)]
pub enum Mixer {
    Dn(DnLayer),
    Attn(AttnLayer),
}

/// Softmax top-k routed experts plus a shared expert scaled by `sigmoid(sh_gate · x)`.
pub struct Moe {
    router: Tensor,
    gate: Vec<Tensor>,
    up: Vec<Tensor>,
    down: Vec<Tensor>,
    /// The whole `[n_exp, ..]` expert tensors `gate` / `up` / `down` are views of: the
    /// GPU prefill takes a layer's experts as these ([`Qwen4Model::moe_dev`]).
    /// None when using on-demand .strata cache (no big packed tensors).
    gate_exps: Option<Tensor>,
    up_exps: Option<Tensor>,
    down_exps: Option<Tensor>,
    sh_gate: Tensor,
    sh_up: Tensor,
    sh_down: Tensor,
    sh_scale: Vec<f32>,
    /// `sh_scale` as the GGUF's f32 tensor (the device router computes the gate).
    sh_scale_t: Tensor,
    d_ff: usize,
    d_ff_sh: usize,
    top_k: usize,
    norm: bool,
    /// On-demand expert cache for .strata loading (None when experts pre-loaded from GGUF).
    /// When present, gate/up/down vectors are empty and tensors are fetched via cache.
    cache: Option<Arc<crate::expert_cache::ExpertCache>>,
    /// Number of experts (from router tensor shape). Needed when gate vector is empty (cache mode).
    n_exp: usize,
    /// Actual d_ff for expert FFN (512 for Compact Qwen4). Used when cache is active.
    cached_d_ff: usize,
}

pub struct Layer {
    attn_hc: HcMix,
    ffn_hc: HcMix,
    mixer: Mixer,
    moe: Moe,
}

/// The n-gram hashing of the PLE block (HF `NGramEmbedding`).
pub struct NGramHash {
    /// One per n-gram position (`ngram` of them).
    mult: Vec<u64>,
    /// Per head: its slice of the table.
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    eos: u64,
    ngram: usize,
    heads_per_ngram: usize,
}

impl NGramHash {
    fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// The table rows of token `t` whose predecessors are `prev` (oldest first,
    /// `ngram - 1` of them; the eos id before the sequence's start). A predecessor at
    /// distance `s` counts only if no eos lies at distance `1..=s` (HF
    /// `_shift_right_ignore_eos`: a document boundary cuts the n-gram) — else it is
    /// the eos id.
    fn ids(&self, prev: &[u64], t: u64, out: &mut [i32]) {
        let c = self.ngram - 1;
        let mut shifted = [0u64; 8];
        shifted[0] = t;
        let mut cut = false;
        for s in 1..self.ngram {
            let tok = prev[c - s];
            cut |= tok == self.eos;
            shifted[s] = if cut { self.eos } else { tok };
        }
        for n in 2..=self.ngram {
            let mut mixed = 0u64;
            for (p, &sh) in shifted[..n].iter().enumerate() {
                mixed ^= sh.wrapping_mul(self.mult[p]);
            }
            let h0 = (n - 2) * self.heads_per_ngram;
            for h in h0..h0 + self.heads_per_ngram {
                out[h] = (mixed % self.sizes[h] + self.offsets[h]) as i32;
            }
        }
    }
}

/// The PLE block of one layer.
pub struct Ple {
    layer: usize,
    hash: NGramHash,
    /// `[rows][dim]`, mapped.
    table: Tensor,
    dim: usize,
    /// `[hc * d, heads * dim]` / `[d, heads * dim]`.
    key: Tensor,
    value: Tensor,
    norm_query: Vec<f32>,
    norm_key: Vec<f32>,
    norm_conv: Vec<f32>,
    /// `[hc * d][kernel]`.
    conv: Vec<f32>,
    kernel: usize,
    dilation: usize,
}

/// DeltaNet dims.
#[derive(Clone, Copy)]
struct DnDims {
    n_k: usize,
    n_v: usize,
    dk: usize,
    dv: usize,
    conv_k: usize,
}

pub struct Qwen4Model {
    /// The prefill staging buffer's claim for host-expert layers. FIRST, so it is dropped
    /// (every staging copy waited out) before the host experts those copies read.
    stage: Option<StageClaim>,
    pub arch: String,
    pub vocab: usize,
    pub ctx_train: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    d: usize,
    hc: usize,
    eps: f32,
    token_embd: Tensor,
    output: Tensor,
    out_mix: HcMix,
    layers: Vec<Layer>,
    ple: Option<Ple>,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    rope_dim: usize,
    /// `rope_dim / 2` inverse frequencies.
    inv_freq: Vec<f32>,
    dn: DnDims,
    ix_heads: usize,
    ix_dim: usize,
    /// Keys per index group.
    ix_ratio: usize,
    /// Groups a query picks (`top_k / ratio`).
    ix_groups: usize,
    /// Layers below these run their non-expert / expert matvecs on the GPU.
    gpu_dense: u32,
    gpu_experts: u32,
    head_on_gpu: bool,
    /// Per layer: its routed experts stay in host memory ([`Self::plan_gpu`]).
    host_experts: Vec<bool>,
    /// The split over several GPUs, if the load made one ([`SeqModel::device_plan`]).
    plan: Option<Arc<crate::accel::MultiGpuPlan>>,
    /// The host experts, registered by address: the dispatch keeps them on the CPU.
    _host_reg: Option<crate::accel::MoeHostExperts>,
    /// The CUDA device-resident prefill's per-GPU state, built on its first use
    /// (`None`: it does not apply to this model here).
    dev: std::sync::OnceLock<Option<dev::Q4Dev>>,
    /// Dynamic expert cache for on-demand .strata loading (when d_ff==0 and strata_path provided).
    /// Holds decoded Q8_0 tensors with LRU eviction; None when experts are pre-loaded from GGUF.
    expert_cache: Option<Arc<crate::expert_cache::ExpertCache>>,
    /// Expert cache for GGUF-loaded models: keeps frequently-used experts resident in RAM
    /// to avoid repeated CPU matvec operations. Tracks routing patterns for LRU eviction.
    gguf_expert_cache: Option<Arc<crate::gguf_expert_cache::GgufExpertCache>>,
    /// Strata-style heat tier for host-expert layers: tracks routing usage per expert,
    /// promotes hot experts to GPU VRAM slots, demotes cold ones back to host.
    /// None when no host experts exist or the tier is disabled.
    heat_tier: Option<crate::expert_heat::HeatTierState>,
}

/// A model's claim on the MoE prefill staging buffer ([`crate::accel::cuda_claim_moe_stage`]);
/// dropping it first waits until no staging copy reads the host experts any more.
struct StageClaim(#[allow(dead_code)] crate::accel::MoeStageClaim);

impl Drop for StageClaim {
    fn drop(&mut self) {
        crate::accel::cuda_moe_stage_quiesce();
    }
}

/// Prefill rows per pass. Larger than the generic forward's: a host-expert layer streams
/// its experts to the GPU once a chunk (432 MiB a layer on Qwen4-35B-A3B).
const PREFILL_ROWS: usize = 2048;

/// VRAM each GPU keeps free beyond the weights: the CUDA scratch of a prefill chunk
/// (the MoE slab, the batched projections' in / out) and the weight arena's slack.
/// Reduced from 1.5 GB to 0.75 GB: the MoE slab is ~390 MiB at 2048 rows, but decode
/// uses n=1 (much smaller scratch), and the staging buffer for host experts is counted
/// separately in plan_multi(). This allows more expert layers to fit on GPU.
const GPU_RESERVE: u64 = 3 << 28; // 0.75 GB instead of 1.5 GB

/// The recurrent part of a [`Qwen4State`] after `len` tokens ([`SeqModel::checkpoint`]):
/// every DeltaNet layer's conv and recurrent state, the attention layers' incomplete index
/// group and the PLE contexts. K/V and complete index groups are cut back instead.
struct Qwen4Ckpt {
    len: usize,
    layers: Vec<CkptLayer>,
    ple_prev: Vec<u64>,
    ple_hist: Vec<f32>,
}

enum CkptLayer {
    Dn { conv: Vec<f32>, s: Vec<f32> },
    Attn { raw: Vec<f32> },
}

/// One attention layer's per-request state.
struct AttnState {
    k: Vec<f16>,
    v: Vec<f16>,
    /// Raw index keys of the incomplete group.
    raw: Vec<f32>,
    /// Index keys of the complete groups, `[groups][ix_dim]`.
    comp: Vec<f32>,
}

enum LayerState {
    Dn { conv: Vec<f32>, s: Vec<f32> },
    Attn(AttnState),
}

/// Per-request state of a [`Qwen4Model`].
pub struct Qwen4State {
    layers: Vec<LayerState>,
    len: usize,
    /// The PLE n-gram context: the last `ngram - 1` tokens, oldest first.
    ple_prev: Vec<u64>,
    /// The PLE convolution's input history: the last `(kernel - 1) * dilation` rows.
    ple_hist: Vec<f32>,
    /// The device prefill's K/V mirrors of this request (`dev.rs`); the host K/V above
    /// stays the truth.
    dev: Option<Box<dev::DevSt>>,
}

/// `true` when the engine should load `gguf` as a [`Qwen4Model`].
pub fn detect(gguf: &Gguf) -> bool {
    gguf.architecture() == Some("qwen4exp")
}

impl Qwen4Model {
    pub fn load(gguf: &Gguf) -> Result<Self, LlamaLoadError> {
        Self::load_inner(gguf, None, None)
    }

    /// Load with an external PLE GGUF (for models like Strata's Compact Qwen4
    /// that ship the per-layer embedding table separately). The `ple_gguf`
    /// should contain the `per_layer_token_embd.weight` tensor.
    pub fn load_with_external_ple(gguf: &Gguf, ple_gguf: &Gguf) -> Result<Self, LlamaLoadError> {
        Self::load_inner(gguf, Some(ple_gguf), None)
    }

    /// Load with an external .strata container for real MoE expert weights.
    /// This is needed when the GGUF export has placeholder tensors (256x1x256 shapes)
    /// but the actual weights are in Strata's proprietary binary format.
    pub fn load_with_strata(
        gguf: &Gguf,
        ple_gguf: Option<&Gguf>,
        strata_path: Option<&std::path::Path>,
    ) -> Result<Self, LlamaLoadError> {
        Self::load_inner(gguf, ple_gguf, strata_path)
    }

    fn load_inner(
        gguf: &Gguf,
        ple_gguf: Option<&Gguf>,
        strata_path: Option<&std::path::Path>,
    ) -> Result<Self, LlamaLoadError> {
        let arch = gguf
            .architecture()
            .ok_or_else(|| missing("general.architecture".into()))?
            .to_string();
        let key = |s: &str| format!("{arch}.{s}");
        let req = |s: &str| md_u32(gguf, &key(s)).ok_or_else(|| missing(key(s)));
        let n_layers = req("block_count")? as usize;
        let d = req("embedding_length")? as usize;
        let n_heads = req("attention.head_count")? as usize;
        let n_kv = md_u32(gguf, &key("attention.head_count_kv")).map_or(n_heads, |v| v as usize);
        let hd = md_u32(gguf, &key("attention.key_length")).map_or(d / n_heads, |v| v as usize);
        let rope_dim = md_u32(gguf, &key("rope.dimension_count")).map_or(hd, |v| v as usize);
        let theta = md_f32(gguf, &key("rope.freq_base")).unwrap_or(10_000_000.0);
        let eps = md_f32(gguf, &key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
        let hc = md_u32(gguf, &key("hyper_connection.count")).unwrap_or(4) as usize;
        let ctx_train = md_u32(gguf, &key("context_length")).unwrap_or(262_144) as usize;
        let top_k = md_u32(gguf, &key("expert_used_count")).unwrap_or(8) as usize;
        let ix_heads = md_u32(gguf, &key("attention.indexer.head_count")).unwrap_or(4) as usize;
        let ix_dim = md_u32(gguf, &key("attention.indexer.key_length")).unwrap_or(128) as usize;
        let ix_top = md_u32(gguf, &key("attention.indexer.top_k")).unwrap_or(2048) as usize;
        let ratios = md_u64_array(gguf, &key("attention.compress_ratios"));
        let ix_ratio = ratios
            .as_ref()
            .and_then(|r| r.iter().copied().find(|&v| v > 0))
            .unwrap_or(4) as usize;
        if rope_dim == 0 || rope_dim > hd || !rope_dim.is_multiple_of(2) || rope_dim > ix_dim {
            return Err(bad(format!(
                "{arch}: rope dims {rope_dim} of {hd} / {ix_dim}"
            )));
        }
        let recurrent =
            md_bool_array(gguf, &key("attention.recurrent_layers")).unwrap_or_else(|| {
                let fai = md_u32(gguf, &key("full_attention_interval")).unwrap_or(4) as usize;
                (0..n_layers).map(|i| (i + 1) % fai.max(1) != 0).collect()
            });
        let n_k = req("ssm.group_count")? as usize;
        let n_v = req("ssm.time_step_rank")? as usize;
        let dk = req("ssm.state_size")? as usize;
        let inner = req("ssm.inner_size")? as usize;
        let dv = inner / n_v.max(1);
        let conv_k = req("ssm.conv_kernel")? as usize;
        if n_k == 0 || !n_v.is_multiple_of(n_k) || dv == 0 || conv_k < 2 {
            return Err(bad(format!(
                "{arch}: DeltaNet heads {n_k} / {n_v}, value dim {dv}, conv {conv_k}"
            )));
        }
        let dn = DnDims {
            n_k,
            n_v,
            dk,
            dv,
            conv_k,
        };
        let qk = n_k * dk;
        let ch = 2 * qk + inner;

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("blk.{i}");
            let t = |s: &str| format!("{p}.{s}");
            let w = |s: &str| load_weight(gguf, &t(s));
            let n = |s: &str| load_norm(gguf, &t(s));
            let mixer = if recurrent.get(i).copied().unwrap_or(true) {
                let conv = n("ssm_conv1d.weight")?;
                if conv.len() != ch * conv_k {
                    return Err(bad(format!(
                        "{}: {} taps",
                        t("ssm_conv1d.weight"),
                        conv.len()
                    )));
                }
                let qkv_z = CatProj::load(
                    gguf,
                    &t("attn_qkv_gate.weight"),
                    &[&t("attn_qkv.weight"), &t("attn_gate.weight")],
                )?;
                let [qkv, z] = row_split(&qkv_z, d, [ch, inner], &t("attn_qkv_gate.weight"))?;
                let beta_alpha = CatProj::load(
                    gguf,
                    &t("ssm_beta_alpha.weight"),
                    &[&t("ssm_beta.weight"), &t("ssm_alpha.weight")],
                )?;
                let [beta, alpha] =
                    row_split(&beta_alpha, d, [n_v, n_v], &t("ssm_beta_alpha.weight"))?;
                Mixer::Dn(DnLayer {
                    qkv,
                    z,
                    beta,
                    alpha,
                    conv,
                    a: n("ssm_a")?,
                    dt_bias: n("ssm_dt.bias")?,
                    norm: n("ssm_norm.weight")?,
                    out: w("ssm_out.weight")?,
                })
            } else {
                let indexer = if gguf.tensor(&t("indexer.q_proj.weight")).is_some() {
                    Some(Indexer {
                        wq: w("indexer.q_proj.weight")?,
                        wk: w("indexer.k_proj.weight")?,
                        q_norm: n("indexer.q_norm.weight")?,
                        k_norm: n("indexer.k_norm.weight")?,
                    })
                } else {
                    None
                };
                Mixer::Attn(AttnLayer {
                    wq: w("attn_q.weight")?,
                    wk: w("attn_k.weight")?,
                    wv: w("attn_v.weight")?,
                    wo: w("attn_output.weight")?,
                    q_norm: n("attn_q_norm.weight")?,
                    k_norm: n("attn_k_norm.weight")?,
                    indexer,
                })
            };
            let router = w("ffn_gate_inp.weight")?;
            let n_exp = router.element_count() as usize / d;
            let gate_big = w("ffn_gate_exps.weight")?;
            let up_big = w("ffn_up_exps.weight")?;
            let down_big = w("ffn_down_exps.weight")?;
            let d_ff = gate_big.element_count() as usize / (n_exp * d);
            
            // If we have a .strata path and the GGUF has placeholder experts,
            // use on-demand expert cache instead of loading all upfront.
            let (gate_views, up_views, down_views, expert_cache) = if d_ff == 0 {
                if let Some(strata_path) = strata_path {
                    // Create expert cache for on-demand decoding from .strata.
                    // Budget: ~18 GB for Q8_0 cached experts (fits in 30 GB RAM with overhead).
                    // Each expert is ~6 MB (gate+up+down as Q8_0), so ~3,000 experts cached.
                    let cache_budget = 18 * 1024 * 1024 * 1024; // 18 GB
                    
                    let mut cache = crate::expert_cache::ExpertCache::open(
                        strata_path.to_str().ok_or_else(|| bad("invalid .strata path".to_string()))?,
                        d,
                        512, // d_ff for Compact Qwen4
                        n_exp,
                        cache_budget,
                    ).map_err(|e| bad(format!("qwen4exp: failed to create expert cache: {}", e)))?;
                    
                    eprintln!(
                        "qwen4exp: initializing on-demand expert cache ({} experts, {} GB budget)",
                        n_layers * n_exp,
                        cache_budget / (1024 * 1024 * 1024)
                    );
                    
                    // Preload a subset of experts to avoid cold-start latency during generation.
                    // Strategy: preload the first 8 experts from each layer (320 total).
                    // This covers common routing patterns without excessive startup time.
                    let preload_count = std::cmp::min(8, n_exp);
                    eprintln!(
                        "qwen4exp: preloading {} experts per layer ({} total) in parallel...",
                        preload_count,
                        n_layers * preload_count
                    );
                    
                    // Build the list of (layer, expert_idx) pairs to preload
                    let preload_indices: Vec<(usize, usize)> = (0..n_layers)
                        .flat_map(|layer| (0..preload_count).map(move |expert_idx| (layer, expert_idx)))
                        .collect();
                    
                    // Preload all experts in parallel using rayon
                    let start = std::time::Instant::now();
                    cache.preload_parallel(&preload_indices)
                        .map_err(|e| bad(format!("qwen4exp: preload failed: {}", e)))?;
                    eprintln!(
                        "qwen4exp: preloaded {} experts in {:.2}s",
                        preload_indices.len(),
                        start.elapsed().as_secs_f64()
                    );
                    
                    // Return empty views + the cache.
                    // The MoE forward pass will use cache.get_expert() when cache is present.
                    (Vec::new(), Vec::new(), Vec::new(), Some(Arc::new(cache)))
                } else {
                    return Err(bad(format!(
                        "qwen4exp: invalid MoE expert dimensions: d_ff=0 (gate tensor has {} elements, expected at least {} for n_exp={} experts with d={}). Provide a .strata path to load real weights.",
                        gate_big.element_count(),
                        n_exp * 512 * d,
                        n_exp,
                        d
                    )));
                }
            } else {
                // Normal path: load from GGUF with real expert weights (pre-loaded)
                let views = |b: &Tensor, r: usize, c: usize| {
                    (0..n_exp)
                        .map(|e| crate::moe::expert_view(b, e, r, c))
                        .collect::<Vec<_>>()
                };
                (
                    views(&gate_big, d_ff, d),
                    views(&up_big, d_ff, d),
                    views(&down_big, d, d_ff),
                    None, // No cache when experts pre-loaded from GGUF
                )
            };
            let sh_gate = w("ffn_gate_shexp.weight")?;
            let d_ff_sh = sh_gate.element_count() as usize / d;
            let moe = Moe {
                gate: gate_views,
                up: up_views,
                down: down_views,
                // Pass the big tensors (may be placeholders when using cache).
                // GPU prefill code checks for cache presence and skips these when on-demand.
                gate_exps: Some(gate_big),
                up_exps: Some(up_big),
                down_exps: Some(down_big),
                router,
                sh_gate,
                sh_up: w("ffn_up_shexp.weight")?,
                sh_down: w("ffn_down_shexp.weight")?,
                sh_scale: n("ffn_gate_inp_shexp.weight")?,
                sh_scale_t: w("ffn_gate_inp_shexp.weight")?,
                d_ff,
                d_ff_sh,
                top_k: top_k.clamp(1, n_exp),
                // HF `norm_topk_prob` (default true; no GGUF key).
                norm: md_bool(gguf, &key("expert_weights_norm")).unwrap_or(true),
                cache: expert_cache,
                n_exp,
                cached_d_ff: if d_ff == 0 { 512 } else { d_ff }, // Use 512 for Compact Qwen4 when cache is active
            };
            layers.push(Layer {
                attn_hc: HcMix::load(gguf, &t("hc_attn"), hc, d, true)?,
                ffn_hc: HcMix::load(gguf, &t("hc_ffn"), hc, d, true)?,
                mixer,
                moe,
            });
        }

        let ple_layers = md_u64_array(gguf, &key("ple.layers")).unwrap_or_default();
        let ple = match ple_layers.as_slice() {
            [] => None,
            [l] => {
                let l = *l as usize;
                let t = |s: &str| format!("blk.{l}.{s}");
                let ngram = md_u32(gguf, &key("ple.ngram_size")).unwrap_or(3) as usize;
                let hpn = md_u32(gguf, &key("ple.heads_per_ngram")).unwrap_or(8) as usize;
                let arr = |s: &str| md_u64_array(gguf, &key(s)).ok_or_else(|| missing(key(s)));
                let hash = NGramHash {
                    mult: arr("ple.layer_multipliers")?,
                    sizes: arr("ple.head_vocab_sizes")?,
                    offsets: arr("ple.head_offsets")?,
                    eos: md_u32(gguf, &key("ple.eos_token_id")).unwrap_or(248_044) as u64,
                    ngram,
                    heads_per_ngram: hpn,
                };
                if !(2..=8).contains(&ngram)
                    || hash.mult.len() != ngram
                    || hash.sizes.len() != hash.heads()
                    || hash.offsets.len() != hash.heads()
                    || hash.sizes.contains(&0)
                {
                    return Err(bad(format!("{arch}: PLE n-gram metadata")));
                }
                // Use external PLE GGUF if provided, else fall back to main GGUF.
                let table = match ple_gguf {
                    Some(pg) => table_tensor(pg, "per_layer_token_embd.weight")?,
                    None => table_tensor(gguf, "per_layer_token_embd.weight")?,
                };
                let dim =
                    md_u32(gguf, &key("embedding_length_per_layer_input")).unwrap_or(128) as usize;
                let rows = table.element_count() as usize / dim.max(1);
                if hash
                    .sizes
                    .iter()
                    .zip(&hash.offsets)
                    .any(|(s, o)| (s + o) as usize > rows)
                    || rows > i32::MAX as usize
                {
                    return Err(bad(format!("{arch}: PLE table of {rows} rows")));
                }
                let kernel = md_u32(gguf, &key("ple.conv_kernel")).unwrap_or(4) as usize;
                let conv = load_norm(gguf, &t("ple_conv1d.weight"))?;
                if conv.len() != hc * d * kernel || kernel < 2 {
                    return Err(bad(format!(
                        "{}: {} taps",
                        t("ple_conv1d.weight"),
                        conv.len()
                    )));
                }
                Some(Ple {
                    layer: l,
                    hash,
                    table,
                    dim,
                    key: load_weight(gguf, &t("ple_key.weight"))?,
                    value: load_weight(gguf, &t("ple_value.weight"))?,
                    norm_query: load_norm(gguf, &t("ple_norm_query.weight"))?,
                    norm_key: load_norm(gguf, &t("ple_norm_key.weight"))?,
                    norm_conv: load_norm(gguf, &t("ple_norm_conv.weight"))?,
                    conv,
                    kernel,
                    // HF: the convolution's dilation is the n-gram size.
                    dilation: ngram,
                })
            }
            _ => return Err(bad(format!("{arch}: more than one PLE layer"))),
        };

        let token_embd = load_weight(gguf, "token_embd.weight")?;
        let vocab = token_embd.element_count() as usize / d;
        let output = if gguf.tensor("output.weight").is_some() {
            load_weight(gguf, "output.weight")?
        } else {
            token_embd.clone()
        };
        let inv_freq = crate::accel::rope_inv_freq_table(rope_dim, theta);
        let tok_id = |s: &str| md_u32(gguf, s);
        let mut m = Qwen4Model {
            stage: None,
            arch: arch.clone(),
            vocab,
            ctx_train,
            bos_token_id: tok_id("tokenizer.ggml.bos_token_id"),
            eos_token_id: tok_id("tokenizer.ggml.eos_token_id"),
            d,
            hc,
            eps,
            token_embd,
            output,
            out_mix: HcMix::load(gguf, "output_hc", hc, d, false)?,
            layers,
            ple,
            n_heads,
            n_kv: n_kv.max(1),
            hd,
            rope_dim,
            inv_freq,
            dn,
            ix_heads,
            ix_dim,
            ix_ratio: ix_ratio.max(1),
            ix_groups: (ix_top / ix_ratio.max(1)).max(1),
            gpu_dense: 0,
            gpu_experts: 0,
            head_on_gpu: false,
            host_experts: vec![false; n_layers],
            plan: None,
            _host_reg: None,
            dev: std::sync::OnceLock::new(),
            expert_cache: None,
            gguf_expert_cache: None, // Will be initialized after plan_gpu() if needed
            heat_tier: None, // Will be initialized after plan_gpu() if CUDA is active and host experts exist
        };
        m.plan_gpu();
        
        // Initialize GGUF expert cache for host-expert layers to keep hot experts resident in RAM.
        // Budget: ~4 GB (roughly 600 experts at ~6 MB each), enough to cache the hottest experts
        // across all host-expert layers with LRU eviction.
        // RUSTLLAMA_QWEN4_EXPERT_CACHE=0 disables it (diagnostic A/B against direct tensor access).
        let host_layer_count = m.host_experts.iter().filter(|&&h| h).count();
        let cache_disabled = std::env::var("RUSTLLAMA_QWEN4_EXPERT_CACHE").map(|v| v == "0").unwrap_or(false);
        if host_layer_count > 0 && !cache_disabled {
            let cache_budget = 4 * 1024 * 1024 * 1024; // 4 GB
            m.gguf_expert_cache = Some(Arc::new(crate::gguf_expert_cache::GgufExpertCache::new(
                d,
                m.layers[0].moe.d_ff, // Use first layer's d_ff as representative
                cache_budget,
            )));
            eprintln!(
                "qwen4exp: initialized GGUF expert cache ({} host layers, {} GB budget)",
                host_layer_count,
                cache_budget / (1024 * 1024 * 1024)
            );
        }
        
        // Initialize the Strata-style heat tier for host-expert layers.
        // Tracks routing usage per expert and promotes hot ones to GPU VRAM slots.
        // RUSTLLAMA_QWEN4_HEAT_TIER=0 disables it (diagnostic A/B).
        let heat_tier_disabled = std::env::var("RUSTLLAMA_QWEN4_HEAT_TIER").map(|v| v == "0").unwrap_or(false);
        if host_layer_count > 0 && !heat_tier_disabled && crate::accel::cuda_active() {
            // Build the per-layer device map from the plan (for multi-GPU promotion).
            let layer_devices: Vec<Option<u32>> = match &m.plan {
                Some(p) => (0..n_layers).map(|li| p.layer_device(li).map(|t| t.device_index)).collect(),
                None => vec![None; n_layers], // Single GPU or no plan -> default to device 0
            };
            let cfg = crate::expert_heat::HeatTierCfg::default();
            m.heat_tier = Some(crate::expert_heat::HeatTierState::new(
                n_layers,
                &m.host_experts,
                cfg,
                4, // Run a round every 4 tokens (Strata's adapt_every)
                layer_devices,
            ));
            eprintln!(
                "qwen4exp: initialized heat tier ({} host layers, {} slots/layer)",
                host_layer_count,
                16
            );
            eprintln!("qwen4exp: heat_tier is now Some({:p})", &m.heat_tier);
        }
        
        let host_layers = m.host_experts.iter().filter(|&&h| h).count();
        let stages: Vec<String> = match &m.plan {
            Some(p) => {
                let mut v: Vec<(u32, usize)> = Vec::new();
                for li in 0..n_layers {
                    let dev = p.layer_device(li).map_or(u32::MAX, |t| t.device_index);
                    match v.last_mut() {
                        Some((d, c)) if *d == dev => *c += 1,
                        _ => v.push((dev, 1)),
                    }
                }
                v.iter().map(|(d, c)| format!("cuda:{d} x{c}")).collect()
            }
            None => Vec::new(),
        };
        tracing::info!(
            arch = %arch,
            layers = n_layers,
            d_model = d,
            streams = hc,
            vocab,
            ple = m.ple.is_some(),
            gpu_dense = m.gpu_dense,
            gpu_experts = m.gpu_experts,
            head_on_gpu = m.head_on_gpu,
            host_expert_layers = host_layers,
            stages = %stages.join(", "),
            staging = m.stage.is_some(),
            "Qwen4 forward (qwen4_arch) loaded"
        );
        Ok(m)
    }

    /// A layer's non-expert weights' bytes (each read every token).
    fn dense_bytes(l: &Layer) -> u64 {
        let m = &l.moe;
        l.attn_hc.bytes()
            + l.ffn_hc.bytes()
            + tensor_bytes(&m.router)
            + tensor_bytes(&m.sh_gate)
            + tensor_bytes(&m.sh_up)
            + tensor_bytes(&m.sh_down)
            + match &l.mixer {
                Mixer::Dn(x) => [&x.qkv, &x.z, &x.beta, &x.alpha, &x.out]
                    .into_iter()
                    .map(tensor_bytes)
                    .sum::<u64>(),
                Mixer::Attn(x) => {
                    tensor_bytes(&x.wq)
                        + tensor_bytes(&x.wk)
                        + tensor_bytes(&x.wv)
                        + tensor_bytes(&x.wo)
                        + x.indexer
                            .as_ref()
                            .map_or(0, |i| tensor_bytes(&i.wq) + tensor_bytes(&i.wk))
                }
            }
    }

    /// A layer's routed experts' bytes.
    fn expert_bytes(l: &Layer) -> u64 {
        let m = &l.moe;
        // When using on-demand cache, gate_exps/up_exps/down_exps may be None or placeholders.
        // Only count them if present (they're Some(gate_big) etc. even in cache mode).
        let gate_bytes = m.gate_exps.as_ref().map_or(0, |t| tensor_bytes(t));
        let up_bytes = m.up_exps.as_ref().map_or(0, |t| tensor_bytes(t));
        let down_bytes = m.down_exps.as_ref().map_or(0, |t| tensor_bytes(t));
        gate_bytes + up_bytes + down_bytes
    }

    /// The staging buffer a host-expert layer's GPU prefill streams its experts through.
    fn stage_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| {
                let m = &l.moe;
                // Handle Optional gate_exps/up_exps/down_exps (None when using on-demand cache).
                let gate_size = m.gate_exps.as_ref().map_or(0, |t| t.storage.as_bytes().len());
                let up_size = m.up_exps.as_ref().map_or(0, |t| t.storage.as_bytes().len());
                let down_size = m.down_exps.as_ref().map_or(0, |t| t.storage.as_bytes().len());
                
                rustllama_kernels_cuda::moe_stage_need(
                    [
                        gate_size,
                        up_size,
                        down_size,
                    ],
                    m.gate.len(),
                ) as u64
            })
            .max()
            .unwrap_or(0)
    }

    /// Byte split for the MoE VRAM-budget projection: `(expert_bytes, non_expert_bytes)`.
    /// Mirrors [`LlamaModel::vram_byte_breakdown`] so the engine's tiered-expert promotion
    /// path works for Qwen4 as well.
    pub fn vram_byte_breakdown(&self) -> (u64, u64) {
        let mut expert = 0u64;
        let mut non_expert = tensor_bytes(&self.token_embd);
        // output is always present (not Optional), so just add its bytes directly.
        non_expert += tensor_bytes(&self.output);
        // Output mix and PLE projections are non-expert.
        non_expert += self.out_mix.bytes();
        if let Some(p) = &self.ple {
            non_expert += tensor_bytes(&p.key) + tensor_bytes(&p.value);
        }
        for l in &self.layers {
            non_expert += Self::dense_bytes(l);
            expert += Self::expert_bytes(l);
        }
        (expert, non_expert)
    }

    /// Place the weights over free VRAM: the LM head, the output mix and the PLE
    /// projections on the first GPU, then every layer's non-expert weights (each read
    /// every token), then the routed experts layer by layer, [`GPU_RESERVE`] held back a
    /// GPU (and the staging buffer where some experts stay in host memory). Over several
    /// GPUs (`multi_gpu` auto or `pp`, [`Self::plan_multi`]) the layers split into
    /// contiguous stages; on one, the cutoffs `gpu_dense` / `gpu_experts`. The experts that
    /// do not fit stay in host memory: their decode runs on the CPU, their prefill streams
    /// them to the GPU ([`Self::moe_dev`]). Off CUDA every layer is offered to the dispatch.
    fn plan_gpu(&mut self) {
        let n = self.layers.len();
        self.host_experts = vec![false; n];
        if !crate::accel::cuda_active() {
            self.gpu_dense = u32::MAX;
            self.gpu_experts = u32::MAX;
            self.head_on_gpu = true;
            return;
        }
        let devs = crate::accel::usable_cuda_device_indices();
        let split_ok = devs.len() >= 2
            && devs[0] == 0
            && (crate::accel::multi_gpu_mode_is_pipeline()
                || crate::accel::multi_gpu_mode_is_auto())
            && std::env::var("RUSTLLAMA_MOE_DEVICE_PLAN").map_or(true, |v| v.trim() != "0");
        if !(split_ok && self.plan_multi(&devs)) {
            self.plan_single();
        }
        // The host experts: CPU tensors for the dispatch, and the staging buffer their
        // prefill streams them through, on the GPU of their stage (the first).
        let host: Vec<(usize, usize)> = self
            .layers
            .iter()
            .zip(&self.host_experts)
            .filter(|(_, &h)| h)
            .flat_map(|(l, _)| {
                let m = &l.moe;
                // Handle Optional gate_exps/up_exps/down_exps (None when using on-demand cache).
                let tensors: Vec<Option<&Tensor>> = vec![
                    m.gate_exps.as_ref(),
                    m.up_exps.as_ref(),
                    m.down_exps.as_ref(),
                ];
                tensors.into_iter().filter_map(|t| {
                    let b = t?.storage.as_bytes();
                    Some((b.as_ptr() as usize, b.len()))
                })
            })
            .collect();
        if !host.is_empty() {
            self._host_reg = Some(crate::accel::MoeHostExperts::register(&host));
            let dev = self
                .plan
                .as_ref()
                .and_then(|p| {
                    let li = self.host_experts.iter().position(|&h| h)?;
                    p.layer_device(li).map(|t| t.device_index)
                })
                .unwrap_or(0);
            self.stage =
                crate::accel::cuda_claim_moe_stage(self.stage_bytes() as usize, false, &[dev])
                    .map(StageClaim);
        }
    }

    /// The one-GPU placement: the head, then the layers' dense weights in order, then
    /// their experts in order once every layer's dense weights fit.
    fn plan_single(&mut self) {
        let n = self.layers.len();
        let free = rustllama_kernels_cuda::device_free_bytes(0).unwrap_or(0);
        let mut budget = free.saturating_sub(GPU_RESERVE);
        let head = tensor_bytes(&self.output);
        self.head_on_gpu = head <= budget;
        if self.head_on_gpu {
            budget -= head;
        }
        budget = budget.saturating_sub(self.out_mix.bytes());
        if let Some(p) = &self.ple {
            budget = budget.saturating_sub(tensor_bytes(&p.key) + tensor_bytes(&p.value));
        }
        let mut nd = 0usize;
        for l in &self.layers {
            let b = Self::dense_bytes(l);
            if b > budget {
                break;
            }
            budget -= b;
            nd += 1;
        }
        let mut ne = 0usize;
        if nd == n {
            let all: u64 = self.layers.iter().map(Self::expert_bytes).sum();
            if all <= budget {
                ne = n;
            } else {
                // Some stay on the host: their prefill needs the staging buffer.
                budget = budget.saturating_sub(self.stage_bytes());
                for l in &self.layers {
                    let b = Self::expert_bytes(l);
                    if b > budget {
                        break;
                    }
                    budget -= b;
                    ne += 1;
                }
            }
        }
        self.gpu_dense = nd as u32;
        self.gpu_experts = ne as u32;
        for (li, h) in self.host_experts.iter_mut().enumerate() {
            *h = li >= ne;
        }
    }

    /// The placement over the GPUs `devs` (the first the default device): the last GPU
    /// takes the trailing layers whole (non-expert weights and experts) while they fit,
    /// the one before it the layers before those, and so on; the first GPU holds the
    /// head, the output mix, the PLE projections and the leading layers' non-expert
    /// weights, then the experts of as many of its trailing layers as fit — the rest stay
    /// in host memory (decoded on the CPU, prefilled through the staging buffer). Under
    /// `multi_gpu` auto only where one GPU would leave experts on the host. False = no
    /// split (one GPU suffices, or the first cannot hold its share): [`Self::plan_single`].
    fn plan_multi(&mut self, devs: &[u32]) -> bool {
        use crate::accel::{DeviceTarget, GpuBackend, MultiGpuPlan};
        let n = self.layers.len();
        let dense: Vec<u64> = self.layers.iter().map(Self::dense_bytes).collect();
        let experts: Vec<u64> = self.layers.iter().map(Self::expert_bytes).collect();
        let budgets: Vec<u64> = devs
            .iter()
            .map(|&d| {
                rustllama_kernels_cuda::device_free_bytes(d)
                    .unwrap_or(0)
                    .saturating_sub(GPU_RESERVE)
            })
            .collect();
        let head = tensor_bytes(&self.output);
        let fixed = self.out_mix.bytes()
            + self
                .ple
                .as_ref()
                .map_or(0, |p| tensor_bytes(&p.key) + tensor_bytes(&p.value));
        let whole = head + fixed + dense.iter().sum::<u64>() + experts.iter().sum::<u64>();
        if crate::accel::multi_gpu_mode_is_auto() && whole <= budgets[0] {
            return false;
        }
        let mut b0 = budgets[0];
        let head_on_gpu = head <= b0;
        if head_on_gpu {
            b0 -= head;
        }
        b0 = b0.saturating_sub(fixed);
        // Stages from the last GPU back: whole layers from the end.
        let mut dev_of = vec![0usize; n];
        let mut end = n;
        for di in (1..devs.len()).rev() {
            let mut b = budgets[di];
            while end > 0 && dense[end - 1] + experts[end - 1] <= b {
                b -= dense[end - 1] + experts[end - 1];
                end -= 1;
                dev_of[end] = di;
            }
        }
        // The first GPU: the leading layers' dense weights, then its trailing layers'
        // experts (the staging buffer held back while any stay on the host).
        let dense0: u64 = dense[..end].iter().sum();
        if dense0 > b0 || end == n {
            return false;
        }
        b0 -= dense0;
        let first_gpu = if experts[..end].iter().sum::<u64>() > b0 {
            let mut b = b0.saturating_sub(self.stage_bytes());
            let mut f = end;
            while f > 0 && experts[f - 1] <= b {
                b -= experts[f - 1];
                f -= 1;
            }
            f
        } else {
            0
        };
        let by_layer: Vec<DeviceTarget> = dev_of
            .iter()
            .map(|&di| DeviceTarget {
                backend: GpuBackend::Cuda,
                device_index: devs[di],
            })
            .collect();
        let plan = MultiGpuPlan::new(
            std::collections::HashMap::new(),
            Some(DeviceTarget {
                backend: GpuBackend::Cuda,
                device_index: devs[0],
            }),
        )
        .with_by_layer(by_layer);
        if plan.distinct_gpu_count() < 2 {
            return false;
        }
        self.plan = Some(Arc::new(plan));
        self.head_on_gpu = head_on_gpu;
        // The plan routes every layer; host experts are told apart by address.
        self.gpu_dense = u32::MAX;
        self.gpu_experts = u32::MAX;
        for (li, h) in self.host_experts.iter_mut().enumerate() {
            *h = li < first_gpu;
        }
        true
    }

    pub fn new_state(&self) -> Qwen4State {
        let qk = self.dn.n_k * self.dn.dk;
        let ch = 2 * qk + self.dn.n_v * self.dn.dv;
        let layers = self
            .layers
            .iter()
            .map(|l| match l.mixer {
                Mixer::Dn(_) => LayerState::Dn {
                    conv: vec![0.0; (self.dn.conv_k - 1) * ch],
                    s: vec![0.0; self.dn.n_v * self.dn.dk * self.dn.dv],
                },
                Mixer::Attn(_) => LayerState::Attn(AttnState {
                    k: Vec::new(),
                    v: Vec::new(),
                    raw: Vec::new(),
                    comp: Vec::new(),
                }),
            })
            .collect();
        let (ple_prev, ple_hist) = match &self.ple {
            Some(p) => (
                vec![p.hash.eos; p.hash.ngram - 1],
                vec![0.0; (p.kernel - 1) * p.dilation * self.hc * self.d],
            ),
            None => (Vec::new(), Vec::new()),
        };
        Qwen4State {
            layers,
            len: 0,
            ple_prev,
            ple_hist,
            dev: None,
        }
    }

    /// Run `ids` after everything `st` has seen; the last token's logits into `logits`.
    pub fn forward_tokens(&self, ids: &[i32], st: &mut Qwen4State, logits: &mut [f32]) {
        eprintln!("qwen4exp: forward_tokens ENTERED n={}", ids.len());
        if ids.is_empty() {
            return;
        }
        let prev = crate::accel::n_gpu_layers();

        // Try device decode for single tokens (the common case during generation).
        // The device prefill now handles n=1 directly (min_rows defaults to 1).
        // RUSTLLAMA_QWEN4_FORCE_HOST=1 skips the device path entirely (diagnostic:
        // isolates a device-prefill bug from the host forward).
        let force_host = std::env::var("RUSTLLAMA_QWEN4_FORCE_HOST").map_or(false, |v| v == "1");

        let n_chunks = ids.len().div_ceil(PREFILL_ROWS);
        for (ci, chunk) in ids.chunks(PREFILL_ROWS).enumerate() {
            let last = ci + 1 == n_chunks;
            // Try the device path unless forced to host; run_rows_dev returns false
            // when it declines or fails, so the host forward takes the chunk. The
            // force_host diagnostic must run the HOST path, not skip compute entirely.
            let ran_dev = !force_host && self.run_rows_dev(chunk, st, last.then_some(&mut *logits));
            if !ran_dev {
                self.run_rows(chunk, st, last.then_some(&mut *logits));
            }
        }
        
        // Tick the heat tier after all chunks are processed (once per forward_tokens call).
        // This ensures the heat tier advances regardless of which path ran.
        if let Some(ref ht) = self.heat_tier {
            eprintln!("qwen4exp: heat tier tick in forward_tokens, n_ids={}", ids.len());
            ht.tick();
            
            if ids.len() == 1 && std::env::var("RUSTLLAMA_QWEN4_HEAT_DEBUG").is_ok() {
                eprintln!(
                    "qwen4exp: heat tier tick, token_count={}, should_round={}",
                    ht.token_count(),
                    ht.should_round()
                );
            }
            
            if ht.should_round() {
                let swaps = ht.round();
                
                if std::env::var("RUSTLLAMA_QWEN4_HEAT_DEBUG").is_ok() {
                    eprintln!("qwen4exp: heat tier round produced {} swaps", swaps.len());
                }
                
                // Execute the planned swaps: promote hot experts to GPU, demote cold ones.
                for (li, swap) in swaps {
                    let dev = ht.layer_device(li);
                    
                    if std::env::var("RUSTLLAMA_QWEN4_HEAT_DEBUG").is_ok() {
                        eprintln!(
                            "qwen4exp: processing swap layer={} in_key={} out_key={}",
                            li, swap.in_key, swap.out_key
                        );
                    }
                    
                    if swap.out_key != usize::MAX {
                        // Demote: remove the device storage for the evicted expert.
                        ht.remove_promoted(li, swap.out_key);
                    }
                    if swap.in_key != usize::MAX {
                        // Promote: upload the hot expert's tensors to device.
                        let l = &self.layers[li];
                        let m = &l.moe;
                        
                        // Get the big packed tensors for this layer.
                        if let (Some(gate_exps), Some(up_exps), Some(down_exps)) = 
                            (&m.gate_exps, &m.up_exps, &m.down_exps) 
                        {
                            let bytes_per_expert = gate_exps.storage.len_bytes() / m.n_exp;
                            let e = swap.in_key;
                            let gate_off = e * bytes_per_expert;
                            let up_off = e * bytes_per_expert;
                            let down_off = e * bytes_per_expert;
                            
                            // Upload each tensor's bytes to device.
                            let gate_bytes = &gate_exps.storage.as_bytes()
                                [gate_off..gate_off + bytes_per_expert];
                            let up_bytes = &up_exps.storage.as_bytes()
                                [up_off..up_off + bytes_per_expert];
                            let down_bytes = &down_exps.storage.as_bytes()
                                [down_off..down_off + bytes_per_expert];
                            
                            if std::env::var("RUSTLLAMA_QWEN4_HEAT_DEBUG").is_ok() {
                                eprintln!(
                                    "qwen4exp: attempting promotion layer={} expert={} gate_bytes={} up_bytes={} down_bytes={}",
                                    li, e, gate_bytes.len(), up_bytes.len(), down_bytes.len()
                                );
                            }
                            
                            if let Some(gate_storage) =
                                crate::accel::upload_bytes_to_device_on(gate_bytes, dev)
                            {
                                if let Some(up_storage) =
                                    crate::accel::upload_bytes_to_device_on(up_bytes, dev)
                                {
                                    if let Some(down_storage) =
                                        crate::accel::upload_bytes_to_device_on(
                                            down_bytes, dev,
                                        )
                                    {
                                        // Construct Tensors with device storage, same shape/dtype as host views.
                                        // gate/up are [d_ff, d], down is [d, d_ff].
                                        let d_ff = m.d_ff;
                                        let d_model = self.d;
                                        
                                        let gate_tensor = rustllama_tensor::Tensor {
                                            device: rustllama_tensor::Device::Sycl(dev),
                                            dtype: gate_exps.dtype,
                                            shape: vec![d_ff as u64, d_model as u64],
                                            strides: contiguous_strides(&[
                                                d_ff as u64,
                                                d_model as u64,
                                            ]),
                                            storage: gate_storage,
                                            name: format!(
                                                "blk.{}.ffn_gate_exps.weight[{}]",
                                                li, e
                                            ),
                                            dim_order: rustllama_tensor::DimOrder::GgmlNe,
                                        };
                                        
                                        let up_tensor = rustllama_tensor::Tensor {
                                            device: rustllama_tensor::Device::Sycl(dev),
                                            dtype: up_exps.dtype,
                                            shape: vec![d_ff as u64, d_model as u64],
                                            strides: contiguous_strides(&[
                                                d_ff as u64,
                                                d_model as u64,
                                            ]),
                                            storage: up_storage,
                                            name: format!(
                                                "blk.{}.ffn_up_exps.weight[{}]",
                                                li, e
                                            ),
                                            dim_order: rustllama_tensor::DimOrder::GgmlNe,
                                        };
                                        
                                        let down_tensor = rustllama_tensor::Tensor {
                                            device: rustllama_tensor::Device::Sycl(dev),
                                            dtype: down_exps.dtype,
                                            shape: vec![d_model as u64, d_ff as u64],
                                            strides: contiguous_strides(&[
                                                d_model as u64,
                                                d_ff as u64,
                                            ]),
                                            storage: down_storage,
                                            name: format!(
                                                "blk.{}.ffn_down_exps.weight[{}]",
                                                li, e
                                            ),
                                            dim_order: rustllama_tensor::DimOrder::GgmlNe,
                                        };
                                        
                                        ht.set_promoted(
                                            li,
                                            e,
                                            gate_tensor,
                                            Some(up_tensor),
                                            down_tensor,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        
        crate::accel::set_n_gpu_layers(prev);
    }
    
    fn run_rows(&self, ids: &[i32], st: &mut Qwen4State, logits: Option<&mut [f32]>) {
        let n = ids.len();
        let (d, hc) = (self.d, self.hc);
        let w = hc * d;
        let pos0 = st.len;
        let tr = trace_on();
        crate::accel::set_n_gpu_layers(self.gpu_dense);
        let t_all = std::time::Instant::now();
        let mut e = vec![0f32; n * d];
        hprof::tm("embed", || {
            k::embed_lookup_tensor(&self.token_embd, ids, &mut e, d)
        });
        let mut h = vec![0f32; n * w];
        h.par_chunks_mut(w)
            .zip(e.par_chunks(d))
            .for_each(|(hr, er)| {
                for s in 0..hc {
                    hr[s * d..(s + 1) * d].copy_from_slice(er);
                }
            });
        drop(e);
        if tr {
            trace("embed", &h[(n - 1) * w..]);
        }
        for (li, l) in self.layers.iter().enumerate() {
            crate::accel::set_current_layer_idx(li as u32);
            // Each step of the first two layers too (the per-layer line below for more).
            let trl = tr && li < 2;
            let last = |v: &[f32], width: usize| v[(n - 1) * width..].to_vec();
            if let Some(p) = self.ple.as_ref().filter(|p| p.layer == li) {
                let before = if trl { last(&h, w) } else { Vec::new() };
                hprof::tm("ple", || self.ple_block(p, st, ids, &mut h, n));
                if trl {
                    let added: Vec<f32> = h[(n - 1) * w..]
                        .iter()
                        .zip(&before)
                        .map(|(a, b)| a - b)
                        .collect();
                    trace(&format!("layer {li} ple"), &added);
                }
                dev::check_point(|| dev::ck_tag(li, "ple"), &h, n, w);
            }
            let (x, inj) = hc_mix(&l.attn_hc, &h, n, d, hc, self.eps);
            dev::check_point(|| dev::ck_tag(li, "mix"), &x, n, d);
            if trl {
                trace(&format!("layer {li} attn mix"), &last(&x, d));
                // Trace injection weight magnitudes (diagnostic: echo behavior suggests inj near-zero).
                let inj_rms = (inj.iter().map(|v| v * v).sum::<f32>() / inj.len().max(1) as f32).sqrt();
                eprintln!("qwen4 trace: layer {li} attn inj rms={inj_rms:.4} n={}", inj.len());
            }
            let y = match (&l.mixer, &mut st.layers[li]) {
                (Mixer::Dn(m), LayerState::Dn { conv, s }) => self.delta_net(m, conv, s, &x, n),
                (Mixer::Attn(m), LayerState::Attn(a)) => self.attention(m, a, &x, n, pos0),
                _ => unreachable!("Qwen4State built for another model"),
            };
            if trl {
                trace(&format!("layer {li} mixer out"), &last(&y, d));
            }
            let kind = if matches!(l.mixer, Mixer::Dn(_)) {
                "dn"
            } else {
                "attn"
            };
            dev::check_point(|| dev::ck_tag(li, &format!("{kind} out")), &y, n, d);
            hprof::tm("inject", || inject(&mut h, &inj, &y, d, hc));
            dev::check_point(|| dev::ck_tag(li, kind), &h, n, w);
            let (x, inj) = hc_mix(&l.ffn_hc, &h, n, d, hc, self.eps);
            dev::check_point(|| dev::ck_tag(li, "ffn mix"), &x, n, d);
            if trl {
                // Trace FFN injection weight magnitudes.
                let inj_rms = (inj.iter().map(|v| v * v).sum::<f32>() / inj.len().max(1) as f32).sqrt();
                eprintln!("qwen4 trace: layer {li} ffn inj rms={inj_rms:.4} n={}", inj.len());
            }
            let y = hprof::tm("moe", || self.moe(li, &l.moe, &x, n));
            if trl {
                trace(&format!("layer {li} moe out"), &last(&y, d));
            }
            dev::check_point(|| dev::ck_tag(li, "ffn out"), &y, n, d);
            hprof::tm("inject", || inject(&mut h, &inj, &y, d, hc));
            dev::check_point(|| dev::ck_tag(li, "ffn"), &h, n, w);
            if tr && (li < 4 || li % 8 == 7 || li + 1 == self.layers.len()) {
                trace(&format!("layer {li}"), &h[(n - 1) * w..]);
            }
        }
        st.len += n;
        self.head(&h[(n - 1) * w..], logits);
        
        // Tick the heat tier token counter and run a swap round if needed.
        // Rounds happen between tokens (never inside one), so the expert layout
        // is stable for the duration of a forward pass.
        if let Some(ref ht) = self.heat_tier {
            eprintln!("qwen4exp: heat tier tick called, n={}", n);
            ht.tick();
            
            // Diagnostic: log when we check for rounds.
            if n == 1 && std::env::var("RUSTLLAMA_QWEN4_HEAT_DEBUG").is_ok() {
                eprintln!("qwen4exp: heat tier tick, token_count={}, should_round={}", 
                          ht.token_count(), ht.should_round());
            }
            
            if ht.should_round() {
                let swaps = ht.round();
                
                // Diagnostic: log the swap decisions.
                if std::env::var("RUSTLLAMA_QWEN4_HEAT_DEBUG").is_ok() {
                    eprintln!("qwen4exp: heat tier round produced {} swaps", swaps.len());
                }
                // Execute the planned swaps: promote hot experts to GPU, demote cold ones.
                for (li, swap) in swaps {
                    let dev = ht.layer_device(li);
                    if swap.out_key != usize::MAX {
                        // Demote: remove the device storage for the evicted expert.
                        ht.remove_promoted(li, swap.out_key);
                    }
                    if swap.in_key != usize::MAX {
                        // Promote: upload the expert's tensors to GPU VRAM.
                        let l = &self.layers[li];
                        let m = &l.moe;
                        let e = swap.in_key;
                        // Upload gate, up, down as separate device allocations.
                        if let Some(ref gate_exps) = m.gate_exps {
                            if let Some(ref up_exps) = m.up_exps {
                                if let Some(ref down_exps) = m.down_exps {
                                    let bytes_per_expert = gate_exps.storage.len_bytes() / m.n_exp;
                                    let gate_off = e * bytes_per_expert;
                                    let up_off = e * bytes_per_expert;
                                    let down_off = e * bytes_per_expert;
                                    
                                    // Upload each tensor's bytes to device.
                                    let gate_bytes = &gate_exps.storage.as_bytes()[gate_off..gate_off + bytes_per_expert];
                                    let up_bytes = &up_exps.storage.as_bytes()[up_off..up_off + bytes_per_expert];
                                    let down_bytes = &down_exps.storage.as_bytes()[down_off..down_off + bytes_per_expert];
                                    
                                    if let Some(gate_storage) = crate::accel::upload_bytes_to_device_on(gate_bytes, dev) {
                                        if let Some(up_storage) = crate::accel::upload_bytes_to_device_on(up_bytes, dev) {
                                            if let Some(down_storage) = crate::accel::upload_bytes_to_device_on(down_bytes, dev) {
                                                // Construct Tensors with device storage, same shape/dtype as host views.
                                                // gate/up are [d_ff, d], down is [d, d_ff].
                                                let d_ff = m.d_ff;
                                                let d_model = self.d;
                                                
                                                let gate_tensor = rustllama_tensor::Tensor {
                                                    device: rustllama_tensor::Device::Sycl(dev),
                                                    dtype: gate_exps.dtype,
                                                    shape: vec![d_ff as u64, d_model as u64],
                                                    strides: contiguous_strides(&[d_ff as u64, d_model as u64]),
                                                    storage: gate_storage,
                                                    name: format!("blk.{}.ffn_gate_exps.weight[{}]", li, e),
                                                    dim_order: rustllama_tensor::DimOrder::GgmlNe,
                                                };
                                                
                                                let up_tensor = rustllama_tensor::Tensor {
                                                    device: rustllama_tensor::Device::Sycl(dev),
                                                    dtype: up_exps.dtype,
                                                    shape: vec![d_ff as u64, d_model as u64],
                                                    strides: contiguous_strides(&[d_ff as u64, d_model as u64]),
                                                    storage: up_storage,
                                                    name: format!("blk.{}.ffn_up_exps.weight[{}]", li, e),
                                                    dim_order: rustllama_tensor::DimOrder::GgmlNe,
                                                };
                                                
                                                let down_tensor = rustllama_tensor::Tensor {
                                                    device: rustllama_tensor::Device::Sycl(dev),
                                                    dtype: down_exps.dtype,
                                                    shape: vec![d_model as u64, d_ff as u64],
                                                    strides: contiguous_strides(&[d_model as u64, d_ff as u64]),
                                                    storage: down_storage,
                                                    name: format!("blk.{}.ffn_down_exps.weight[{}]", li, e),
                                                    dim_order: rustllama_tensor::DimOrder::GgmlNe,
                                                };
                                                
                                                ht.set_promoted(li, e, gate_tensor, Some(up_tensor), down_tensor);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        
        hprof::print("qwen4 host", n, t_all.elapsed().as_secs_f64() * 1e6);
    }

    /// The head over the last row's streams `hrow` (`[hc][d]`): its mix, then the LM head
    /// into `logits` (none where the caller wants none, or the bench skips it).
    fn head(&self, hrow: &[f32], logits: Option<&mut [f32]>) {
        let Some(logits) = logits.filter(|_| !crate::accel::head_skipped()) else {
            return;
        };
        let d = self.d;
        let (x, _) = hc_mix(&self.out_mix, hrow, 1, d, self.hc, self.eps);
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
        if trace_on() {
            trace("head mix", &x);
            trace("logits", &logits[..self.vocab]);
        }
    }

    /// The PLE table rows of `ids` (`heads` a token) after the context in `st`, which they
    /// advance.
    fn ple_ids(&self, p: &Ple, st: &mut Qwen4State, ids: &[i32]) -> Vec<i32> {
        let heads = p.hash.heads();
        let mut rows = vec![0i32; ids.len() * heads];
        for (r, &t) in ids.iter().enumerate() {
            let t = t.max(0) as u64;
            p.hash
                .ids(&st.ple_prev, t, &mut rows[r * heads..(r + 1) * heads]);
            st.ple_prev.rotate_left(1);
            if let Some(last) = st.ple_prev.last_mut() {
                *last = t;
            }
        }
        rows
    }

    /// The PLE block: `h += gv + silu(conv(norm_conv(gv)))`, `gv[s] = sigmoid(gate_s) *
    /// value` with `gate_s` the signed square root of `key_s · norm_query(h)_s / sqrt(d)`.
    fn ple_block(&self, p: &Ple, st: &mut Qwen4State, ids: &[i32], h: &mut [f32], n: usize) {
        let (d, hc, eps) = (self.d, self.hc, self.eps);
        let w = hc * d;
        let rows = self.ple_ids(p, st, ids);
        let ed = p.hash.heads() * p.dim;
        let mut emb = vec![0f32; n * ed];
        k::embed_lookup_tensor(&p.table, &rows, &mut emb, p.dim);
        let mut key = vec![0f32; n * w];
        mm(&p.key, &emb, &mut key, w, ed, n);
        let mut value = vec![0f32; n * d];
        mm(&p.value, &emb, &mut value, d, ed, n);
        drop(emb);
        let mut kn = vec![0f32; n * w];
        groups_rmsnorm(&key, &p.norm_key, &mut kn, d, eps);
        let mut qn = key;
        groups_rmsnorm(h, &p.norm_query, &mut qn, d, eps);
        let scale = 1.0 / (d as f32).sqrt();
        let mut gv = vec![0f32; n * w];
        gv.par_chunks_mut(d).enumerate().for_each(|(i, o)| {
            let r = i / hc;
            let b = i * d;
            let dot: f32 = kn[b..b + d]
                .iter()
                .zip(&qn[b..b + d])
                .map(|(a, c)| a * c)
                .sum();
            let g = dot * scale;
            let g = if g == 0.0 {
                0.0
            } else {
                g.abs().max(1e-6).sqrt().copysign(g)
            };
            let sg = sigmoid(g);
            o.iter_mut()
                .zip(&value[r * d..(r + 1) * d])
                .for_each(|(a, v)| *a = sg * v);
        });
        let mut gvn = vec![0f32; n * w];
        groups_rmsnorm(&gv, &p.norm_conv, &mut gvn, d, eps);
        let c = dilated_conv_silu(&mut st.ple_hist, &gvn, &p.conv, w, p.kernel, p.dilation);
        h.par_iter_mut()
            .zip(gv.par_iter().zip(c.par_iter()))
            .for_each(|(a, (g, cv))| *a += g + cv);
    }

    fn delta_net(
        &self,
        l: &DnLayer,
        conv: &mut [f32],
        s: &mut [f32],
        x: &[f32],
        n: usize,
    ) -> Vec<f32> {
        let d = self.d;
        let DnDims {
            n_k,
            n_v,
            dk,
            dv,
            conv_k,
        } = self.dn;
        let qk = n_k * dk;
        let vd = n_v * dv;
        let ch = 2 * qk + vd;
        let mut p = vec![0f32; n * ch];
        let mut zb = vec![0f32; n * vd];
        let mut be = vec![0f32; n * n_v];
        let mut al = vec![0f32; n * n_v];
        // The four in-projections over one quantization of `x`.
        hprof::tm("deltanet: in proj", || {
            mm_multi(
                &[&l.qkv, &l.z, &l.beta, &l.alpha],
                x,
                &mut [&mut p, &mut zb, &mut be, &mut al],
                d,
                n,
            )
        });
        // The causal conv over the q|k|v channels, token by token, then SiLU.
        let mut c = vec![0f32; n * ch];
        hprof::tm("deltanet: conv", || {
            for r in 0..n {
                k::delta_net::conv1d_depthwise_step_f32(
                    &p[r * ch..(r + 1) * ch],
                    &l.conv,
                    conv,
                    &mut c[r * ch..(r + 1) * ch],
                    ch,
                    conv_k,
                );
            }
            k::delta_net::silu_f32_inplace(&mut c);
        });
        // Each value head's recurrence over the rows (heads in parallel); its output
        // RMSNormed and gated by sigmoid(z).
        let eps = self.eps;
        let qs = 1.0 / (dk as f32).sqrt();
        let t_rule = std::time::Instant::now();
        let per_head: Vec<Vec<f32>> = s
            .par_chunks_mut(dk * dv)
            .enumerate()
            .map(|(h, sh)| {
                let kh = h % n_k;
                let mut out = vec![0f32; n * dv];
                let mut q = vec![0f32; dk];
                let mut kk = vec![0f32; dk];
                let mut vt = vec![0f32; dv];
                for r in 0..n {
                    let cr = &c[r * ch..(r + 1) * ch];
                    q.copy_from_slice(&cr[kh * dk..(kh + 1) * dk]);
                    kk.copy_from_slice(&cr[qk + kh * dk..qk + (kh + 1) * dk]);
                    let v = &cr[2 * qk + h * dv..2 * qk + (h + 1) * dv];
                    k::delta_net::l2norm_f32_inplace(&mut q, 1e-6);
                    k::delta_net::l2norm_f32_inplace(&mut kk, 1e-6);
                    q.iter_mut().for_each(|z| *z *= qs);
                    let beta = sigmoid(be[r * n_v + h]);
                    let g = l.a[h] * softplus(al[r * n_v + h] + l.dt_bias[h]);
                    let o = &mut out[r * dv..(r + 1) * dv];
                    k::delta_net::delta_rule_step_f32_with_scratch(
                        &q, &kk, v, g, beta, sh, o, dk, dv, &mut vt,
                    );
                    let z = &zb[r * vd + h * dv..r * vd + (h + 1) * dv];
                    let ss = o.iter().map(|v| v * v).sum::<f32>() / dv as f32;
                    let inv = 1.0 / (ss + eps).sqrt();
                    for ((a, wn), zv) in o.iter_mut().zip(&l.norm).zip(z) {
                        *a = *a * inv * wn * sigmoid(*zv);
                    }
                }
                out
            })
            .collect();
        let mut core = vec![0f32; n * vd];
        for (h, out) in per_head.iter().enumerate() {
            for r in 0..n {
                core[r * vd + h * dv..r * vd + (h + 1) * dv]
                    .copy_from_slice(&out[r * dv..(r + 1) * dv]);
            }
        }
        hprof::add("deltanet: delta rule + gated norm", t_rule);
        let mut y = vec![0f32; n * d];
        hprof::tm("deltanet: out proj", || mm(&l.out, &core, &mut y, d, vd, n));
        y
    }

    /// RoPE the first `rope_dim` dims of each `width`-wide head of `x` at `pos`.
    fn rope_heads(&self, x: &mut [f32], width: usize, pos: usize) {
        for head in x.chunks_mut(width) {
            k::rope_inplace_neox_invfreq(
                &mut head[..self.rope_dim],
                1,
                self.rope_dim,
                pos as u32,
                &self.inv_freq,
            );
        }
    }

    /// The first row of a chunk at `pos0` (`n` rows) whose query the indexer restricts: a
    /// query at `p` has `(p + 1) / ratio` complete groups behind it, and sees all of them
    /// (dense causal attention) while that is at most its budget. `n` where no row is.
    fn sparse_from(&self, pos0: usize, n: usize) -> usize {
        // RUSTLLAMA_QWEN4_FORCE_DENSE=1 forces all rows to use dense causal attention
        // (bypasses the sparse indexer entirely). Diagnostic: isolates an indexer/sparse bug.
        let force_dense = std::env::var("RUSTLLAMA_QWEN4_FORCE_DENSE").map_or(false, |v| v == "1");
        if force_dense {
            return n;
        }
        ((self.ix_groups + 1) * self.ix_ratio - 1)
            .saturating_sub(pos0)
            .min(n)
    }

    fn attention(
        &self,
        l: &AttnLayer,
        st: &mut AttnState,
        x: &[f32],
        n: usize,
        pos0: usize,
    ) -> Vec<f32> {
        let d = self.d;
        let (nh, nkv, hd) = (self.n_heads, self.n_kv, self.hd);
        let nq2 = nh * 2 * hd;
        let nk = nkv * hd;
        let eps = self.eps;
        let idim = self.ix_dim;
        let mut qg = vec![0f32; n * nq2];
        let mut kk = vec![0f32; n * nk];
        let mut v = vec![0f32; n * nk];
        let mut ik = vec![0f32; if l.indexer.is_some() { n * idim } else { 0 }];
        // q | gate, k, v and the raw index keys over one quantization of `x`.
        hprof::tm("attn: q/k/v proj", || match &l.indexer {
            Some(ix) => mm_multi(
                &[&l.wq, &l.wk, &l.wv, &ix.wk],
                x,
                &mut [&mut qg, &mut kk, &mut v, &mut ik],
                d,
                n,
            ),
            None => mm_multi(
                &[&l.wq, &l.wk, &l.wv],
                x,
                &mut [&mut qg, &mut kk, &mut v],
                d,
                n,
            ),
        });
        // The queries apart from their gates, head-normed and rotated: `[n][nh][hd]`.
        let mut q = vec![0f32; n * nh * hd];
        q.par_chunks_mut(nh * hd)
            .zip(qg.par_chunks(nq2))
            .enumerate()
            .for_each(|(r, (qr, row))| {
                for (qh, head) in qr.chunks_mut(hd).zip(row.chunks(2 * hd)) {
                    qh.copy_from_slice(&head[..hd]);
                    rms_w(qh, &l.q_norm, eps);
                    self.rope_heads(qh, hd, pos0 + r);
                }
            });
        kk.par_chunks_mut(nk).enumerate().for_each(|(r, row)| {
            for head in row.chunks_mut(hd) {
                rms_w(head, &l.k_norm, eps);
            }
            self.rope_heads(row, hd, pos0 + r);
        });
        st.k.extend(kk.iter().map(|&z| f16::from_f32(z)));
        st.v.extend(v.iter().map(|&z| f16::from_f32(z)));
        let (s0, picks) = hprof::tm("attn: indexer", || match &l.indexer {
            Some(ix) => {
                self.index_extend(ix, st, &ik, n, pos0);
                let s0 = self.sparse_from(pos0, n);
                let picks = if s0 < n {
                    let w = self.ix_heads * idim;
                    let mut iq = vec![0f32; (n - s0) * w];
                    mm(&ix.wq, &x[s0 * d..], &mut iq, w, d, n - s0);
                    self.index_pick(ix, &st.comp, &mut iq, s0, pos0)
                } else {
                    Vec::new()
                };
                (s0, picks)
            }
            None => (n, Vec::new()),
        });
        let mut a = vec![0f32; n * nh * hd];
        hprof::tm("attn: scores + softmax + PV (host)", || {
            self.attend_host(st, &q, &mut a, pos0, s0, &picks)
        });
        // The output gate, sigmoid of each head's second half of `qg`.
        a.par_chunks_mut(nh * hd)
            .zip(qg.par_chunks(nq2))
            .for_each(|(ar, row)| {
                for (ah, head) in ar.chunks_mut(hd).zip(row.chunks(2 * hd)) {
                    ah.iter_mut()
                        .zip(&head[hd..])
                        .for_each(|(o, g)| *o *= sigmoid(*g));
                }
            });
        let mut o = vec![0f32; n * d];
        hprof::tm("attn: o proj", || mm(&l.wo, &a, &mut o, d, nh * hd, n));
        o
    }

    /// `a` (`[n][nh][hd]`) = the attention of the chunk's queries `q` (rows at `pos0..`) over
    /// the layer's f16 K/V (every position through the chunk's last): a row before `s0`
    /// causally over every key, row `s0 + i` over the positions `picks[i]` alone. The tiled
    /// CPU kernels where they run (`attn_tiled`: rows sharing each key tile, scores and
    /// softmax in registers, spread over the pool), else one (row, head) a task.
    fn attend_host(
        &self,
        st: &AttnState,
        q: &[f32],
        a: &mut [f32],
        pos0: usize,
        s0: usize,
        picks: &[Vec<u32>],
    ) {
        let (nh, nkv, hd) = (self.n_heads, self.n_kv, self.hd);
        let w = nh * hd;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            use half::slice::HalfFloatSliceExt;
            use k::attn_tiled as at;
            // RUSTLLAMA_QWEN4_FORCE_SCALAR=1 skips the tiled kernel path (diagnostic:
            // isolates a tiled-kernel bug from the indexer/hc/PLE logic).
            let force_scalar = std::env::var("RUSTLLAMA_QWEN4_FORCE_SCALAR").map_or(false, |v| v == "1");
            if !force_scalar && at::usable(hd) && nh.is_multiple_of(nkv) {
                let layout = at::Layout::position_major(nkv, hd, 0);
                let (kb, vb): (&[u16], &[u16]) = (st.k.reinterpret_cast(), st.v.reinterpret_cast());
                let (ad, asp) = a.split_at_mut(s0 * w);
                if s0 == 1 {
                    at::decode_half_ex(
                        &q[..w],
                        kb,
                        vb,
                        false,
                        ad,
                        nh,
                        nkv,
                        hd,
                        layout,
                        pos0 + 1,
                        at::Opts::plain(hd),
                    );
                } else if s0 > 1 {
                    at::prefill_half_ex(
                        &q[..s0 * w],
                        kb,
                        vb,
                        false,
                        ad,
                        nh,
                        nkv,
                        hd,
                        layout,
                        pos0,
                        s0,
                        at::Opts::plain(hd),
                    );
                }
                asp.par_chunks_mut(w)
                    .zip(q[s0 * w..].par_chunks(w))
                    .zip(picks.par_iter())
                    .for_each(|((ar, qr), keys)| {
                        at::decode_half_keys(
                            qr,
                            kb,
                            vb,
                            false,
                            ar,
                            nh,
                            nkv,
                            hd,
                            layout,
                            keys,
                            at::Opts::plain(hd),
                        )
                    });
                return;
            }
        }
        let group = (nh / nkv).max(1);
        let scale = 1.0 / (hd as f32).sqrt();
        let nk = nkv * hd;
        let (ks, vs) = (&st.k, &st.v);
        a.par_chunks_mut(hd).enumerate().for_each(|(idx, out)| {
            let (r, head) = (idx / nh, idx % nh);
            let p = pos0 + r;
            let qh = &q[r * w + head * hd..r * w + (head + 1) * hd];
            let goff = (head / group).min(nkv - 1) * hd;
            let mut picked;
            let mut dense;
            let keys: &mut dyn Iterator<Item = usize> = if r < s0 {
                dense = 0..p + 1;
                &mut dense
            } else {
                picked = picks[r - s0].iter().map(|&t| t as usize);
                &mut picked
            };
            let mut scores: Vec<(usize, f32)> = Vec::new();
            let mut mx = f32::NEG_INFINITY;
            for j in keys {
                let kr = &ks[j * nk + goff..j * nk + goff + hd];
                let dot: f32 = qh.iter().zip(kr).map(|(a, b)| a * b.to_f32()).sum();
                let s = dot * scale;
                mx = mx.max(s);
                scores.push((j, s));
            }
            let mut denom = 0f32;
            for s in scores.iter_mut() {
                s.1 = (s.1 - mx).exp();
                denom += s.1;
            }
            out.fill(0.0);
            for &(j, wgt) in &scores {
                let vr = &vs[j * nk + goff..j * nk + goff + hd];
                out.iter_mut()
                    .zip(vr)
                    .for_each(|(o, v)| *o += wgt * v.to_f32());
            }
            let inv = 1.0 / denom;
            out.iter_mut().for_each(|o| *o *= inv);
        });
    }

    /// Extend the layer's index keys by the chunk's raw ones `ik` (`[n][ix_dim]`, rows at
    /// `pos0..`): each group of `ratio` positions completed, its mean RMSNormed and rotated
    /// at the group's first position.
    fn index_extend(&self, ix: &Indexer, st: &mut AttnState, ik: &[f32], n: usize, pos0: usize) {
        let (idim, ratio) = (self.ix_dim, self.ix_ratio);
        for r in 0..n {
            let p = pos0 + r;
            st.raw.extend_from_slice(&ik[r * idim..(r + 1) * idim]);
            if (p + 1).is_multiple_of(ratio) {
                let mut kc = vec![0f32; idim];
                for g in st.raw.chunks(idim) {
                    kc.iter_mut().zip(g).for_each(|(a, b)| *a += b);
                }
                let inv = 1.0 / (st.raw.len() / idim) as f32;
                kc.iter_mut().for_each(|a| *a *= inv);
                rms_w(&mut kc, &ix.k_norm, self.eps);
                self.rope_heads(&mut kc, idim, p + 1 - ratio);
                st.comp.extend_from_slice(&kc);
                st.raw.clear();
            }
        }
    }

    /// The key positions each row `s0..` of a chunk at `pos0` attends, its index query in
    /// `iq` (`[rows][ix_heads * ix_dim]`, head-normed and rotated here): the `ix_groups`
    /// best-scored complete groups of `comp`, ascending, then the row's own incomplete group.
    /// Every row here has more complete groups than that ([`Self::sparse_from`]).
    fn index_pick(
        &self,
        ix: &Indexer,
        comp: &[f32],
        iq: &mut [f32],
        s0: usize,
        pos0: usize,
    ) -> Vec<Vec<u32>> {
        let (ih, idim, ratio, budget) = (self.ix_heads, self.ix_dim, self.ix_ratio, self.ix_groups);
        let eps = self.eps;
        let scale = 1.0 / (idim as f32).sqrt();
        iq.par_chunks_mut(ih * idim)
            .enumerate()
            .map(|(i, q)| {
                let p = pos0 + s0 + i;
                let complete = (p + 1) / ratio;
                for head in q.chunks_mut(idim) {
                    rms_w(head, &ix.q_norm, eps);
                }
                self.rope_heads(q, idim, p);
                let scores: Vec<f32> = (0..complete)
                    .map(|g| {
                        let kc = &comp[g * idim..(g + 1) * idim];
                        q.chunks(idim)
                            .map(|qh| qh.iter().zip(kc).map(|(a, b)| a * b).sum::<f32>().max(0.0))
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                select_positions(&scores, budget, ratio, p)
                    .into_iter()
                    .map(|t| t as u32)
                    .collect()
            })
            .collect()
    }

    /// A MoE layer's FFN over `n >= 2` rows on the GPU
    /// ([`crate::accel::cuda_moe_prefill_rows`]: router, sort and the grouped expert GEMMs
    /// on the layer's device — its host-memory experts streamed there), `None` where it
    /// does not run. The host path ran a GEMM per picked expert and matrix, each with its
    /// own host round trip — or, for the host experts, the CPU.
    fn moe_dev(&self, li: usize, m: &Moe, x: &[f32], n: usize) -> Option<Vec<f32>> {
        // Skip GPU acceleration when using on-demand .strata cache (CPU-only mode).
        if m.cache.is_some() {
            return None;
        }
        
        if n == 0 || li as u32 >= self.gpu_dense || !crate::accel::cuda_active() {
            return None;
        }
        
        // Try device-resident MoE for this layer. The S_K verdict check was placeholder
        // code that blocked ALL GPU MoE for standard GGUF models; removed it so the
        // regular Q4_K/Q8_0 paths can run on GPU where the experts are placed.
        let d = self.d;
        let spec = crate::moe::RouterSpec {
            norm_topk: m.norm,
            ..Default::default()
        };
        let sm = crate::accel::make_step_moe(
            &m.router,
            &spec,
            None,
            m.gate_exps.as_ref().unwrap(),
            m.up_exps.as_ref().unwrap(),
            m.down_exps.as_ref().unwrap(),
            m.gate.len(),
            m.top_k,
            m.d_ff,
            Some((&m.sh_gate, &m.sh_up, &m.sh_down)),
            Some(&m.sh_scale_t),
            d,
            self.host_experts
                .get(li)
                .copied()
                .unwrap_or(true)
                .then_some(li as u32),
        )?;
        let mut out = vec![0f32; n * d];
        crate::accel::set_current_layer_idx(li as u32);
        crate::accel::cuda_moe_prefill_rows(&sm, x, &mut out, n, d, li).then_some(out)
    }

    fn moe(&self, li: usize, m: &Moe, x: &[f32], n: usize) -> Vec<f32> {
        if let Some(y) = hprof::tm("moe: on the GPU (of moe)", || self.moe_dev(li, m, x, n)) {
            return y;
        }
        let d = self.d;
        // Use n_exp from struct (works even when gate vector is empty in cache mode).
        let ne = m.n_exp;
        let mut lg = vec![0f32; n * ne];
        mm(&m.router, x, &mut lg, ne, d, n);
        let mut rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        for r in 0..n {
            let l = &lg[r * ne..(r + 1) * ne];
            let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let pr: Vec<f32> = l.iter().map(|&z| (z - mx).exp()).collect();
            let sum: f32 = pr.iter().sum();
            let idx = crate::moe::top_k_desc(&pr, m.top_k);
            let t: f32 = if m.norm {
                idx.iter().map(|&e| pr[e]).sum()
            } else {
                sum
            };
            for e in idx {
                rows[e].push((r, pr[e] / t));
            }
        }
        
        // Record routing patterns if cache is present (for future hot-expert preloading).
        if let Some(cache) = &m.cache {
            for e in 0..ne {
                let picks = &rows[e];
                for &(row_idx, _) in picks {
                    cache.record_routing(li, e);
                }
            }
        }
        
        // Record routing patterns for the heat tier (Strata-style expert promotion).
        if let Some(ref ht) = self.heat_tier {
            for e in 0..ne {
                let picks = &rows[e];
                for &(row_idx, _) in picks {
                    ht.add_use(li, e);
                }
            }
        }
        
        let mut out = vec![0f32; n * d];
        crate::accel::set_n_gpu_layers(self.gpu_experts);
        crate::accel::set_current_layer_idx(li as u32);
        
        // Use cache-aware path if expert cache is present (on-demand .strata decoding).
        // Otherwise, use the pre-loaded borrowed-reference path.
        if let Some(cache) = &m.cache {
            crate::gen_arch::run_routed_with_cache(
                &rows,
                x,
                d,
                m.cached_d_ff, // Use cached_d_ff (512) instead of d_ff (0) when cache is active
                false,
                Some(cache),
                li,
                &|_e| panic!("preloaded path should not be used when cache is present"),
                &|_, g, u, a| {
                    a.iter_mut()
                        .zip(g.iter().zip(u))
                        .for_each(|(a, (gv, uv))| *a = silu(*gv) * uv)
                },
                &|_| 1.0,
                &mut out,
            );
        } else {
            // Use GGUF expert cache if available, otherwise fall back to direct tensor access.
            // The cache keeps frequently-used experts resident in RAM to avoid repeated CPU matvec.
            if let Some(gguf_cache) = &self.gguf_expert_cache {
                // Record routing patterns for LRU tracking (iterate over experts, not rows).
                for (expert_idx, picks) in rows.iter().enumerate() {
                    if !picks.is_empty() {
                        gguf_cache.record_routing(li, expert_idx);
                    }
                }
                
                // Fetch cached tensors (or cache them on first access).
                // Build a map of expert_idx -> (gate, up, down) for this layer.
                let mut expert_tensors: HashMap<usize, (Tensor, Option<Tensor>, Tensor)> = HashMap::new();
                
                // Also check heat tier for promoted experts and add them to the map.
                if let Some(ref ht) = self.heat_tier {
                    for (expert_idx, picks) in rows.iter().enumerate() {
                        if !picks.is_empty() && !expert_tensors.contains_key(&expert_idx) {
                            if let Some((gate, up, down)) = ht.get_promoted(li, expert_idx) {
                                // Clone the device tensors into our local map.
                                expert_tensors.insert(expert_idx, (gate, up, down));
                                // Diagnostic: log when a promoted tensor is used.
                                if std::env::var("RUSTLLAMA_QWEN4_HEAT_DEBUG").is_ok() {
                                    eprintln!(
                                        "qwen4exp: using promoted tensor for layer={} expert={}",
                                        li, expert_idx
                                    );
                                }
                            }
                        }
                    }
                }
                
                for (expert_idx, picks) in rows.iter().enumerate() {
                    if !picks.is_empty() && !expert_tensors.contains_key(&expert_idx) {
                        let (gate, up, down) = gguf_cache.get_or_cache(
                            li,
                            expert_idx,
                            &m.gate[expert_idx],
                            Some(&m.up[expert_idx]),
                            &m.down[expert_idx],
                        );
                        expert_tensors.insert(expert_idx, (gate, up, down));
                    }
                }
                
                // Use the cached tensors in run_routed.
                // The expert_tensors map keeps them alive for the duration of this call.
                crate::gen_arch::run_routed(
                    &rows,
                    x,
                    d,
                    m.d_ff,
                    false,
                    &|e| {
                        // Return references from our local cache (which includes promoted experts),
                        // or fall back to model tensors.
                        if let Some((g, u, d)) = expert_tensors.get(&e) {
                            (g, u.as_ref(), d)
                        } else {
                            (&m.gate[e], Some(&m.up[e]), &m.down[e])
                        }
                    },
                    &|_, g, u, a| {
                        a.iter_mut()
                            .zip(g.iter().zip(u))
                            .for_each(|(a, (gv, uv))| *a = silu(*gv) * uv)
                    },
                    &|_| 1.0,
                    &mut out,
                );
            } else {
                // No cache: use direct tensor access as before.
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
                        a.iter_mut()
                            .zip(g.iter().zip(u))
                            .for_each(|(a, (gv, uv))| *a = silu(*gv) * uv)
                    },
                    &|_| 1.0,
                    &mut out,
                );
            }
        }
        
        crate::accel::set_n_gpu_layers(self.gpu_dense);
        let y = swiglu(&m.sh_gate, &m.sh_up, &m.sh_down, x, n, d, m.d_ff_sh);
        out.par_chunks_mut(d)
            .zip(x.par_chunks(d))
            .zip(y.par_chunks(d))
            .for_each(|((o, xr), yr)| {
                let g = sigmoid(xr.iter().zip(&m.sh_scale).map(|(a, b)| a * b).sum());
                o.iter_mut().zip(yr).for_each(|(a, b)| *a += g * b);
            });
        out
    }
}

/// `down(silu(gate x) * up x)` over `n` rows.
fn swiglu(
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
    x: &[f32],
    n: usize,
    d: usize,
    ff: usize,
) -> Vec<f32> {
    let mut g = vec![0f32; n * ff];
    let mut u = vec![0f32; n * ff];
    mm(gate, x, &mut g, ff, d, n);
    mm(up, x, &mut u, ff, d, n);
    g.iter_mut().zip(&u).for_each(|(a, b)| *a = silu(*a) * b);
    let mut y = vec![0f32; n * d];
    mm(down, &g, &mut y, d, ff, n);
    y
}

/// The key positions of the `budget` best-scored groups (`scores[g]`, ties to the
/// lower group), ascending, then the positions of the query's own incomplete group
/// (`complete * ratio ..= p`).
pub(crate) fn select_positions(
    scores: &[f32],
    budget: usize,
    ratio: usize,
    p: usize,
) -> Vec<usize> {
    let complete = scores.len();
    let k = budget.min(complete);
    let idx = crate::moe::top_k_ascending(scores, k);
    let mut pos: Vec<usize> = Vec::with_capacity(k * ratio + ratio);
    for g in idx {
        pos.extend(g * ratio..(g + 1) * ratio);
    }
    pos.extend(complete * ratio..=p);
    pos
}

/// `silu` of a causal depthwise convolution with dilation `dil` over `x` (`[n][ch]`):
/// `out[t][c] = silu(sum_j w[c][j] * x[t - (kernel - 1 - j) * dil][c])`, the rows
/// before the chunk read from `hist` (the last `(kernel - 1) * dil` rows, oldest first,
/// zeros before the sequence's start), which is advanced past the chunk.
fn dilated_conv_silu(
    hist: &mut Vec<f32>,
    x: &[f32],
    w: &[f32],
    ch: usize,
    kernel: usize,
    dil: usize,
) -> Vec<f32> {
    let n = x.len() / ch;
    let hrows = (kernel - 1) * dil;
    debug_assert_eq!(hist.len(), hrows * ch);
    let mut win = std::mem::take(hist);
    win.extend_from_slice(x);
    let mut out = vec![0f32; n * ch];
    out.par_chunks_mut(ch).enumerate().for_each(|(r, o)| {
        let t = hrows + r;
        for (c, oc) in o.iter_mut().enumerate() {
            let mut acc = 0f32;
            for j in 0..kernel {
                acc += w[c * kernel + j] * win[(t - (kernel - 1 - j) * dil) * ch + c];
            }
            *oc = silu(acc);
        }
    });
    let total = win.len() / ch;
    *hist = win[(total - hrows) * ch..].to_vec();
    out
}

impl SeqModel for Qwen4Model {
    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn new_state(&self) -> Box<dyn Any + Send> {
        Box::new(Qwen4Model::new_state(self))
    }

    fn forward(&self, ids: &[i32], state: &mut (dyn Any + Send), logits: &mut [f32]) {
        let _nh = crate::accel::no_head_scope(ids.len());
        if crate::accel::head_skipped() {
            logits.fill(0.0);
        }
        let st = state
            .downcast_mut::<Qwen4State>()
            .expect("Qwen4Model::forward: state is not a Qwen4State");
        self.forward_tokens(ids, st, logits);
    }

    fn checkpoints(&self) -> bool {
        true
    }

    fn checkpoint(&self, state: &(dyn Any + Send)) -> Option<Box<dyn Any + Send>> {
        let st = state.downcast_ref::<Qwen4State>()?;
        let layers = st
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Dn { conv, s } => CkptLayer::Dn {
                    conv: conv.clone(),
                    s: s.clone(),
                },
                LayerState::Attn(a) => CkptLayer::Attn { raw: a.raw.clone() },
            })
            .collect();
        Some(Box::new(Qwen4Ckpt {
            len: st.len,
            layers,
            ple_prev: st.ple_prev.clone(),
            ple_hist: st.ple_hist.clone(),
        }))
    }

    fn restore(&self, state: &mut (dyn Any + Send), ckpt: &(dyn Any + Send)) -> bool {
        let (Some(st), Some(c)) = (
            state.downcast_mut::<Qwen4State>(),
            ckpt.downcast_ref::<Qwen4Ckpt>(),
        ) else {
            return false;
        };
        let kv = c.len * self.n_kv * self.hd;
        let groups = (c.len / self.ix_ratio) * self.ix_dim;
        let fits = c.len <= st.len
            && c.layers.len() == st.layers.len()
            && st.layers.iter().zip(&c.layers).all(|(l, k)| match (l, k) {
                (LayerState::Dn { conv, s }, CkptLayer::Dn { conv: kc, s: ks }) => {
                    conv.len() == kc.len() && s.len() == ks.len()
                }
                (LayerState::Attn(a), CkptLayer::Attn { .. }) => a.k.len() >= kv && a.v.len() >= kv,
                _ => false,
            });
        if !fits {
            return false;
        }
        for (l, k) in st.layers.iter_mut().zip(&c.layers) {
            match (l, k) {
                (LayerState::Dn { conv, s }, CkptLayer::Dn { conv: kc, s: ks }) => {
                    conv.copy_from_slice(kc);
                    s.copy_from_slice(ks);
                }
                (LayerState::Attn(a), CkptLayer::Attn { raw }) => {
                    a.k.truncate(kv);
                    a.v.truncate(kv);
                    a.comp.truncate(groups);
                    a.raw.clone_from(raw);
                }
                _ => unreachable!("checked above"),
            }
        }
        st.ple_prev.clone_from(&c.ple_prev);
        st.ple_hist.clone_from(&c.ple_hist);
        st.len = c.len;
        if let Some(d) = st.dev.as_mut() {
            d.kv_len = d.kv_len.min(c.len);
        }
        true
    }

    fn device_plan(&self) -> Option<Arc<crate::accel::MultiGpuPlan>> {
        self.plan.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// HF `_shift_right_ignore_eos` + the n-gram hash, over a whole history at once:
    /// the reference the streaming [`NGramHash::ids`] must match.
    fn ngram_ids_reference(h: &NGramHash, tokens: &[u64]) -> Vec<Vec<i32>> {
        let c = h.ngram - 1;
        let hist: Vec<u64> = std::iter::repeat_n(h.eos, c)
            .chain(tokens.iter().copied())
            .collect();
        let len = hist.len();
        // The last eos strictly before each position.
        let mut prev_eos = vec![-1i64; len];
        let mut last = -1i64;
        for t in 0..len {
            prev_eos[t] = last;
            if hist[t] == h.eos {
                last = t as i64;
            }
        }
        let shifted = |s: usize, t: usize| -> u64 {
            let in_seg = t as i64 - (prev_eos[t] + 1);
            if in_seg >= s as i64 && t >= s {
                hist[t - s]
            } else {
                h.eos
            }
        };
        (c..len)
            .map(|t| {
                let mut out = vec![0i32; h.heads()];
                for n in 2..=h.ngram {
                    let mut mixed = 0u64;
                    for (p, &m) in h.mult.iter().enumerate().take(n) {
                        mixed ^= shifted(p, t) * m;
                    }
                    for j in 0..h.heads_per_ngram {
                        let hh = (n - 2) * h.heads_per_ngram + j;
                        out[hh] = (mixed % h.sizes[hh] + h.offsets[hh]) as i32;
                    }
                }
                out
            })
            .collect()
    }

    #[test]
    fn ngram_ids_match_the_whole_history_reference() {
        // Qwen4-35B-A3B's metadata.
        let sizes: Vec<u64> = vec![
            10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
            10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
        ];
        let mut offsets = vec![0u64; 16];
        for i in 1..16 {
            offsets[i] = offsets[i - 1] + sizes[i - 1];
        }
        assert_eq!(offsets[15], 150002747);
        let h = NGramHash {
            mult: vec![23703573157769, 20109073645365, 8052911324071],
            sizes,
            offsets,
            eos: 248044,
            ngram: 3,
            heads_per_ngram: 8,
        };
        let toks: Vec<u64> = vec![
            9707, 11, 248044, 1879, 248044, 248044, 3555, 77, 248319, 0, 12, 248044, 5, 6, 7,
        ];
        let want = ngram_ids_reference(&h, &toks);
        let mut prev = vec![h.eos; 2];
        for (t, w) in toks.iter().zip(&want) {
            let mut got = vec![0i32; 16];
            h.ids(&prev, *t, &mut got);
            assert_eq!(&got, w, "token {t}");
            prev.rotate_left(1);
            prev[1] = *t;
        }
    }

    fn f32_tensor(name: &str, out: usize, inp: usize, seed: u32) -> Tensor {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(12345);
        let v: Vec<f32> = (0..out * inp)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.6
            })
            .collect();
        Tensor::from_vec_f32(name.to_string(), vec![out as u64, inp as u64], v)
    }

    #[test]
    fn hc_mix_matches_the_gated_residual_formula() {
        let (d, hc, rank, n) = (8usize, 4usize, 5usize, 3usize);
        let w = hc * d;
        let down = f32_tensor("down", rank + hc, w, 1);
        let dw = rustllama_tensor::as_slice_f32(&down).to_vec();
        let norm: Vec<f32> = (0..w).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        // A fused down | inject tensor, split into row views at load.
        let m = HcMix::new(
            norm.clone(),
            &CatProj::new(vec![down]),
            f32_tensor("up", w, rank, 2),
            hc,
            d,
            true,
            "down",
        )
        .unwrap();
        assert_eq!(m.rank, rank);
        let h: Vec<f32> = (0..n * w)
            .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.13)
            .collect();
        let (mix, inj) = hc_mix(&m, &h, n, d, hc, 1e-6);
        let uw = rustllama_tensor::as_slice_f32(&m.up);
        // The same mix with the down and injection rows as two tensors (unsloth's
        // Qwen3.8-Flash-Next): batched, and one row at a time (the multi-matrix call).
        let part = |name: &str, r0: usize, r1: usize| {
            Tensor::from_vec_f32(
                name,
                vec![(r1 - r0) as u64, w as u64],
                dw[r0 * w..r1 * w].to_vec(),
            )
        };
        let split = HcMix::new(
            norm,
            &CatProj::new(vec![part("down", 0, rank), part("inject", rank, rank + hc)]),
            f32_tensor("up", w, rank, 2),
            hc,
            d,
            true,
            "down",
        )
        .unwrap();
        let (mix2, inj2) = hc_mix(&split, &h, n, d, hc, 1e-6);
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);
        assert!(close(&mix, &mix2) && close(&inj, &inj2), "split, batched");
        for r in 0..n {
            let (m1, i1) = hc_mix(&split, &h[r * w..(r + 1) * w], 1, d, hc, 1e-6);
            assert!(close(&m1, &mix[r * d..(r + 1) * d]), "split, row {r}");
            assert!(
                close(&i1, &inj[r * hc..(r + 1) * hc]),
                "split inject, row {r}"
            );
        }
        for r in 0..n {
            let hr = &h[r * w..(r + 1) * w];
            let mut hn = vec![0f32; w];
            for s in 0..hc {
                let x = &hr[s * d..(s + 1) * d];
                let ms = x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / d as f64;
                let k = 1.0 / (ms + 1e-6).sqrt();
                for c in 0..d {
                    hn[s * d + c] = (x[c] as f64 * k) as f32 * m.norm[s * d + c];
                }
            }
            let lin = |row: &[f32]| {
                row.iter()
                    .zip(&hn)
                    .map(|(a, b)| (*a as f64) * (*b as f64))
                    .sum::<f64>()
            };
            let lo: Vec<f64> = (0..rank)
                .map(|j| {
                    let z = lin(&dw[j * w..(j + 1) * w]) / hc as f64;
                    z / (1.0 + (-z).exp())
                })
                .collect();
            for c in 0..d {
                let mut acc = 0f64;
                for s in 0..hc {
                    let i = s * d + c;
                    let u: f64 = (0..rank).map(|j| uw[i * rank + j] as f64 * lo[j]).sum();
                    acc += hn[i] as f64 / (1.0 + (-u).exp());
                }
                let want = acc / hc as f64;
                assert!((mix[r * d + c] as f64 - want).abs() < 1e-4, "mix {r} {c}");
            }
            for s in 0..hc {
                let z = lin(&dw[(rank + s) * w..(rank + s + 1) * w]) / hc as f64;
                let want = 2.0 / (1.0 + (-z).exp());
                assert!((inj[r * hc + s] as f64 - want).abs() < 1e-4, "inj {r} {s}");
            }
        }
    }

    #[test]
    fn index_selection_takes_the_best_groups_and_the_open_tail() {
        // 6 complete groups of 4, query at position 25 (its group 6 holds 24, 25).
        let scores = [0.5, 2.0, 0.1, 2.0, 3.0, 0.0];
        let pos = select_positions(&scores, 3, 4, 25);
        // Groups 4 (3.0), 1 and 3 (2.0 each), ascending.
        let want: Vec<usize> = (4..8).chain(12..16).chain(16..20).chain(24..26).collect();
        assert_eq!(pos, want);
        // A tie at the cut goes to the lower group.
        let pos = select_positions(&scores, 2, 4, 23);
        let want: Vec<usize> = (4..8).chain(16..20).collect();
        assert_eq!(pos, want);
        // Every group picked = dense.
        let pos = select_positions(&scores, 6, 4, 26);
        assert_eq!(pos, (0..27).collect::<Vec<_>>());
    }

    #[test]
    fn dilated_conv_streams_like_the_whole_sequence() {
        let (ch, kernel, dil, n) = (3usize, 4usize, 3usize, 17usize);
        let w: Vec<f32> = (0..ch * kernel).map(|i| (i as f32 - 5.0) * 0.21).collect();
        let x: Vec<f32> = (0..n * ch)
            .map(|i| ((i * 13 % 11) as f32 - 5.0) * 0.3)
            .collect();
        let want: Vec<f32> = (0..n * ch)
            .map(|i| {
                let (t, c) = (i / ch, i % ch);
                let mut acc = 0f32;
                for j in 0..kernel {
                    let back = (kernel - 1 - j) * dil;
                    if t >= back {
                        acc += w[c * kernel + j] * x[(t - back) * ch + c];
                    }
                }
                silu(acc)
            })
            .collect();
        let mut hist = vec![0f32; (kernel - 1) * dil * ch];
        let mut got = Vec::new();
        for part in [&x[..5 * ch], &x[5 * ch..6 * ch], &x[6 * ch..]] {
            got.extend(dilated_conv_silu(&mut hist, part, &w, ch, kernel, dil));
        }
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
