//! Mixture-of-experts forward-pass primitives.
//!
//! This is MoE phase 2-B-1: the routing math + per-expert SwiGLU FFN
//! as standalone helpers. Phase 2-B-2 wires these into
//! [`crate::llama_arch::LlamaModel::forward_one`] so MoE models can
//! actually generate tokens.
//!
//! ## Routing
//!
//! [`route_topk`] projects the hidden state through the router matrix
//! `[n_experts, d_model]` and selects the top-K experts. The policy is
//! carried by a [`RouterSpec`] (D4+M4), read from per-arch GGUF metadata:
//! softmax gating + renormalized weights (the canonical Mixtral /
//! Qwen3-MoE recipe, and the [`Default`]) OR sigmoid gating with
//! group-limited top-K, a routed selection bias (`exp_probs_b`), and a
//! `weights_scale` (DeepSeek-V3 / R1). qwen2moe additionally ships
//! renormalization OFF. [`route_topk`] / [`route_topk_into`] use the
//! default (softmax + renorm) policy; [`route_topk_into_spec`] is the
//! policy-driven form the forward path calls.
//!
//! ## Per-expert FFN
//!
//! [`moe_ffn_one`] runs the full MoE FFN for one token position:
//!   1. Route through top-K experts (above).
//!   2. For each selected expert, slice its `[d_ff, d_model]` matrix
//!      out of the 3D `w_*_exps` tensor, run the standard SwiGLU
//!      FFN (`silu(gate) * up → down`), and accumulate into the
//!      output with the router weight as the scaling factor.
//!   3. If shared-expert tensors are present (DeepSeek-V3 family),
//!      run the shared FFN unconditionally and add to the output
//!      with weight 1.0 (the shared expert is always-active, not
//!      weighted by the router).
//!
//! ## Performance
//!
//! Scalar-only for phase 2-B-1. Per-expert slicing allocates a fresh
//! `Vec<u8>` per matvec call (copy the expert's bytes out of the 3D
//! tensor); a follow-up turn caches per-expert `Tensor` handles at
//! load time so the call-site reuses pre-sliced views. The F16 fast
//! path runs at roughly 1/4 the throughput of a same-size dense
//! model in this scalar mode — adequate for correctness validation
//! but not production inference.

use rustllama_kernels_cpu as k;
use rustllama_tensor::Tensor;

use crate::llama_arch::LlamaMoeBlockWeights;

/// The ranking every top-k pick of this crate uses — MoE routers (every forward's) and the
/// sparse-attention indexers alike: higher score first, ties to the LOWER index, a NaN
/// ranked as `-inf` and `-0.0` equal to `+0.0` — the device routers' strict `>` (a NaN is
/// never greater, so never preferred). `total_cmp` had put a positive NaN above every
/// number, and `partial_cmp(..).unwrap_or(Equal)` left the order of a NaN unspecified.
#[inline]
pub fn rank_desc(score_a: f32, a: usize, score_b: f32, b: usize) -> std::cmp::Ordering {
    let key = |s: f32| if s.is_nan() { f32::NEG_INFINITY } else { s };
    key(score_b)
        .partial_cmp(&key(score_a))
        .unwrap_or(std::cmp::Ordering::Equal)
        .then(a.cmp(&b))
}

/// The indices of the `k` best of `score(0..n)` by [`rank_desc`], BEST FIRST — the order a
/// full sort gives, so a weight sum taken over them is the same float sum. A partial
/// select, then a sort of the `k` (O(n + k log k), not a sort of all n).
pub fn top_k_by(n: usize, k: usize, score: impl Fn(usize) -> f32) -> Vec<usize> {
    let k = k.min(n);
    if k == 0 {
        return Vec::new();
    }
    let cmp = |a: &usize, b: &usize| rank_desc(score(*a), *a, score(*b), *b);
    let mut idx: Vec<usize> = (0..n).collect();
    if k < n {
        idx.select_nth_unstable_by(k - 1, cmp);
        idx.truncate(k);
    }
    idx.sort_unstable_by(cmp);
    idx
}

/// [`top_k_by`] over a slice of scores.
pub fn top_k_desc(scores: &[f32], k: usize) -> Vec<usize> {
    top_k_by(scores.len(), k, |i| scores[i])
}

/// [`top_k_desc`] in ascending INDEX order (an indexer's kept positions / groups).
pub fn top_k_ascending(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx = top_k_desc(scores, k);
    idx.sort_unstable();
    idx
}

// Cached hot-path env levers. These are consulted 40+ times per
// decoded token (once per MoE layer); the previous per-call
// `std::env::var` reads took the process-wide env lock each time.
// All are "set before the first forward" A/B debug levers. (The former
// `RUSTLLAMA_NO_NORM_TOPK_PROB` override is GONE — top-k renormalization
// is now driven by per-arch routing metadata via [`RouterSpec`], D4+M4.)

fn debug_router_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("RUSTLLAMA_DEBUG_ROUTER").is_ok())
}

fn debug_moe_split_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("RUSTLLAMA_DEBUG_MOE_SPLIT").is_ok())
}

fn no_shared_expert() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("RUSTLLAMA_NO_SHARED_EXPERT").is_ok())
}

/// Shared-expert FFN width = the gate weight's OUTPUT dim. A gate weight
/// `[out, in]` is stored in GGUF as dims `[in = d_model, out = width]`
/// (`ne[0]` is the contraction/input dim — the same order the routed +
/// dense matvecs assume, e.g. `matvec_tensor(w, x, out, m = d_ff,
/// k = d_model)`), so `shape.first()` is `d_model`, NOT the width. Derive
/// it from `element_count / d_model`: correct regardless of dim order, and
/// for both DeepSeek-V3 (width == d_ff) and Qwen2-MoE / Qwen3.5-MoE (a
/// wider or `shared_expert_feed_forward_length`-sized shared FFN, which
/// then takes the per-call-buffer branch). See the fix in commit 648a068
/// (`moe_ffn_one_into`) — this hoists it so the `_parts` / chunk siblings
/// use the same derivation instead of the routed-expert `d_ff`.
#[inline]
pub(crate) fn shared_expert_width(w_gate: &Tensor, d_model: usize) -> usize {
    (w_gate.element_count() / (d_model as u64).max(1)).max(1) as usize
}

/// How the router turns expert logits into routing scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatingFunc {
    /// Mixtral / Qwen-MoE: softmax over all experts, then top-K.
    Softmax,
    /// DeepSeek-V3 / R1: independent sigmoid per expert (no cross-expert
    /// normalization); selection + weighting use the sigmoid value.
    Sigmoid,
}

/// Per-arch MoE routing policy, read from `{arch}.expert_*` GGUF metadata
/// (D4+M4). [`Default`] is the Mixtral / Qwen3-MoE recipe (softmax →
/// top-K → renormalize, no groups, scale 1.0), which is byte-identical to
/// the pre-D4 hardcoded path — so the common case is unchanged.
#[derive(Debug, Clone)]
pub struct RouterSpec {
    pub gating: GatingFunc,
    /// Renormalize the selected top-K weights to sum to 1.0. qwen2moe
    /// ships this `false`; Mixtral / Qwen3-MoE / DeepSeek-V3 `true`.
    pub norm_topk: bool,
    /// Final multiplier on the routed weights (`routed_scaling_factor` /
    /// `expert_weights_scale`; DeepSeek-V3 uses 2.5). 1.0 elsewhere.
    pub weights_scale: f32,
    /// Group-limited top-K (DeepSeek-V3): number of expert groups. 0/1
    /// disables grouping (the experts form a single group).
    pub n_group: usize,
    /// Number of groups kept before the within-group top-K. 0 disables
    /// grouping.
    pub topk_group: usize,
}

impl Default for RouterSpec {
    fn default() -> Self {
        Self {
            gating: GatingFunc::Softmax,
            norm_topk: true,
            weights_scale: 1.0,
            n_group: 0,
            topk_group: 0,
        }
    }
}

impl From<&crate::llama_config::MoeConfig> for RouterSpec {
    fn from(m: &crate::llama_config::MoeConfig) -> Self {
        Self {
            gating: if m.gating_sigmoid {
                GatingFunc::Sigmoid
            } else {
                GatingFunc::Softmax
            },
            norm_topk: m.norm_topk,
            weights_scale: m.weights_scale,
            n_group: m.n_group as usize,
            topk_group: m.topk_group as usize,
        }
    }
}

/// Build the active [`RouterSpec`] from a model config — the config's
/// [`MoeConfig`](crate::llama_config::MoeConfig) when present, else the
/// default (softmax + renorm) policy. Used by the hybrid MoE forward
/// paths, which route loose tensors rather than a `LlamaMoeBlockWeights`.
pub fn router_spec_for(cfg: &crate::llama_config::LlamaConfig) -> RouterSpec {
    cfg.moe.as_ref().map(RouterSpec::from).unwrap_or_default()
}

/// Result of routing one token through the MoE router.
#[derive(Debug, Clone)]
pub struct RoutedExperts {
    /// `(expert_idx, weight)` for each of the K selected experts,
    /// ordered by descending weight. Weights are renormalized so
    /// they sum to 1.0 (over the K picks, not over all N experts).
    pub picks: Vec<(usize, f32)>,
}

/// Project `hidden` through the router, softmax over all experts,
/// pick the top-K, renormalize. Allocates a fresh `RoutedExperts`
/// per call — convenient for tests / one-shot callers. The
/// production forward path uses [`route_topk_into`] which writes
/// into caller-provided scratch.
pub fn route_topk(
    hidden: &[f32],
    router: &Tensor,
    n_experts: usize,
    top_k: usize,
) -> RoutedExperts {
    let mut expert_logits = vec![0f32; n_experts];
    let mut picks: Vec<(usize, f32)> = Vec::with_capacity(top_k);
    route_topk_into(
        hidden,
        router,
        n_experts,
        top_k,
        &mut expert_logits,
        &mut picks,
    );
    RoutedExperts { picks }
}

/// Same routing as [`route_topk`] but writes into caller-provided
/// scratch buffers — zero allocations in steady state. Used by
/// [`moe_ffn_one_into`] which gets its scratch from
/// [`crate::accel::ForwardScratch`].
///
/// - `expert_logits`: must be sized `n_experts` on entry; receives
///   the softmax probabilities (over all experts, before top-K
///   selection).
/// - `picks`: cleared on entry and refilled with the top-K
///   `(expert_idx, weight)` pairs (renormalized so weights sum to
///   1.0). Caller's `Vec::capacity` is preserved across calls so
///   re-fills don't allocate.
pub fn route_topk_into(
    hidden: &[f32],
    router: &Tensor,
    n_experts: usize,
    top_k: usize,
    expert_logits: &mut [f32],
    picks: &mut Vec<(usize, f32)>,
) {
    // Default policy = softmax → top-K → renormalize (the Mixtral /
    // Qwen3-MoE recipe). Byte-identical to the pre-D4 hardcoded path.
    route_topk_into_spec(
        hidden,
        router,
        n_experts,
        top_k,
        &RouterSpec::default(),
        None,
        expert_logits,
        picks,
    );
}

/// [`route_topk_into`] generalized by a [`RouterSpec`] (D4+M4): softmax OR
/// sigmoid gating; an optional routed bias (`exp_probs_b`) that shifts
/// SELECTION only, never the final weight; group-limited top-K; optional
/// renormalization; and a final `weights_scale`. The default spec +
/// `None` bias reproduces the softmax/renorm path bit-for-bit.
///
/// Weighting contract: the final weight of each selected expert is its
/// own routing score (softmax prob or sigmoid value) — NOT the biased
/// selection score — optionally renormalized over the top-K and scaled.
#[allow(clippy::too_many_arguments)]
pub fn route_topk_into_spec(
    hidden: &[f32],
    router: &Tensor,
    n_experts: usize,
    top_k: usize,
    spec: &RouterSpec,
    routed_bias: Option<&[f32]>,
    expert_logits: &mut [f32],
    picks: &mut Vec<(usize, f32)>,
) {
    debug_assert!(top_k > 0, "top_k must be at least 1");
    debug_assert!(
        top_k <= n_experts,
        "top_k ({top_k}) cannot exceed n_experts ({n_experts})"
    );
    debug_assert_eq!(expert_logits.len(), n_experts);
    let debug_router = debug_router_enabled();
    let d_model = hidden.len();

    // Step 1: router @ hidden → logits (stored in `expert_logits`), on f32 activations: the
    // logits pick experts, and int8 activation noise moves near-tie picks.
    k::matvec_tensor_f32_act(router, hidden, expert_logits, n_experts, d_model);

    // Step 2: gating → per-expert routing SCORE, written back in place.
    match spec.gating {
        GatingFunc::Softmax => {
            // Softmax over all experts (subtract max for stability).
            let max = expert_logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut exp_sum = 0f32;
            for v in expert_logits.iter_mut() {
                *v = (*v - max).exp();
                exp_sum += *v;
            }
            if exp_sum > 0.0 {
                let inv = 1.0 / exp_sum;
                for v in expert_logits.iter_mut() {
                    *v *= inv;
                }
            }
        }
        GatingFunc::Sigmoid => {
            // DeepSeek-V3: independent sigmoid per expert, no cross-expert
            // normalization. Selection + weighting use this value.
            for v in expert_logits.iter_mut() {
                *v = 1.0 / (1.0 + (-*v).exp());
            }
        }
    }

    // Selection score = routing score (+ routed bias, when present). The
    // bias (DeepSeek-V3 `exp_probs_b`) steers which experts win, not how
    // much they weigh. With no bias this equals the score, so the picks +
    // ordering below are byte-identical to the pre-D4 path.
    let sel = |i: usize| -> f32 { expert_logits[i] + routed_bias.map(|b| b[i]).unwrap_or(0.0) };

    let cmp = |a: &(usize, f32), b: &(usize, f32)| rank_desc(a.1, a.0, b.1, b.0);

    // Step 3 (DeepSeek-V3 only): group-limited top-K. Partition the
    // experts into `n_group` contiguous groups, score each group by the
    // sum of its top-2 selection scores, keep `topk_group` groups, and
    // make experts outside them ineligible. Never engaged (no alloc) on
    // the default path (`n_group <= 1`).
    let use_groups = spec.n_group > 1
        && spec.topk_group >= 1
        && spec.topk_group < spec.n_group
        && n_experts % spec.n_group == 0;
    let eligible: Option<Vec<bool>> = if use_groups {
        let per = n_experts / spec.n_group;
        let mut group_scores: Vec<(usize, f32)> = (0..spec.n_group)
            .map(|grp| {
                let base = grp * per;
                let (mut m1, mut m2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                for i in base..base + per {
                    let s = sel(i);
                    if s > m1 {
                        m2 = m1;
                        m1 = s;
                    } else if s > m2 {
                        m2 = s;
                    }
                }
                (grp, if per >= 2 { m1 + m2 } else { m1 })
            })
            .collect();
        group_scores.select_nth_unstable_by(spec.topk_group - 1, cmp);
        let mut mask = vec![false; n_experts];
        for &(grp, _) in &group_scores[..spec.topk_group] {
            let base = grp * per;
            for m in mask.iter_mut().skip(base).take(per) {
                *m = true;
            }
        }
        Some(mask)
    } else {
        None
    };

    // Step 4: top-K by selection score. `picks` carries (idx, sel) during
    // ranking; the final weight is rewritten below. Preallocated capacity
    // means clear+push doesn't realloc.
    picks.clear();
    for i in 0..n_experts {
        if let Some(mask) = &eligible {
            if !mask[i] {
                continue;
            }
        }
        picks.push((i, sel(i)));
    }
    if top_k < picks.len() {
        picks.select_nth_unstable_by(top_k - 1, cmp);
        picks.truncate(top_k);
    }
    picks.sort_by(cmp);

    // Step 5: the final weight of a selected expert is its routing SCORE
    // (softmax/sigmoid value), not the biased selection score.
    for (idx, w) in picks.iter_mut() {
        *w = expert_logits[*idx];
    }

    if debug_router {
        let top_max = picks.first().map(|p| p.1).unwrap_or(0.0);
        let top_sum: f32 = picks.iter().map(|(_, w)| *w).sum();
        let renorm_factor = if top_sum > 0.0 { 1.0 / top_sum } else { 0.0 };
        let hidden_rms =
            (hidden.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / hidden.len() as f64).sqrt();
        eprintln!(
            "  router: hidden_rms={:.3e} top_max={:.4} top_sum={:.4} renorm_factor={:.2}× picks=[{}]",
            hidden_rms,
            top_max,
            top_sum,
            renorm_factor,
            picks
                .iter()
                .take(3)
                .map(|(i, w)| format!("({i}, {w:.4})"))
                .collect::<Vec<_>>()
                .join(", "),
        );
    }

    // Step 6: renormalize the selected weights to sum to 1.0 (iff
    // `norm_topk`; qwen2moe ships this false, Mixtral/Qwen3-MoE/DeepSeek-V3
    // true — renorm vs no-renorm bakes a constant factor into the down
    // projection, so the two aren't drop-in compatible), then apply the
    // global `weights_scale` (DeepSeek-V3's `routed_scaling_factor`).
    if spec.norm_topk {
        let topk_sum: f32 = picks.iter().map(|(_, w)| *w).sum();
        if topk_sum > 0.0 {
            let inv = 1.0 / topk_sum;
            for (_, w) in picks.iter_mut() {
                *w *= inv;
            }
        }
    }
    if spec.weights_scale != 1.0 {
        for (_, w) in picks.iter_mut() {
            *w *= spec.weights_scale;
        }
    }
}

/// Full MoE FFN for one token. Allocates an output `Vec<f32>` per
/// call — kept as a convenience for tests / one-shot callers. The
/// production forward path uses [`moe_ffn_one_into`] which writes
/// into a caller-provided buffer and uses pre-allocated scratch.
/// MoE disk-spill read-redirect (completes the opt-in spill feature #5).
///
/// When the disk-spill store is armed (`accel::moe_spill_enabled()`) and
/// the routed expert whose gate weight is `w_gate_e` was evicted — and
/// therefore spilled — reconstruct its three weight parts from the
/// secondary store and hand back owned CPU [`Tensor`]s to matvec against,
/// instead of re-faulting the weight pages from the GGUF mmap.
///
/// Returns `None` (caller then uses the mmap tensors, byte-identically)
/// when the expert has no spill record (never evicted) or its gate weight
/// isn't file-backed (`mmap_borrowed_ptr_len` is `None`, so it was never
/// spill-eligible).
///
/// For an already-quantized expert (the common case) the spill is native, so
/// the reconstructed bytes are bit-identical to the mmap and matvec output is
/// unchanged; a high-precision (F16/F32) expert is re-encoded to GGUF Q8_0 on
/// spill (near-lossless) — see `accel::spill_store_dtype_for`.
///
/// The caller MUST gate this behind `accel::moe_spill_enabled()` so the
/// default (feature-off) path never allocates or touches the store.
///
/// PERF: reconstruction reads the spill file + rebuilds tensors, so the
/// caller gates it on a true residency MISS — it samples
/// `accel::expert_resident_by_gate` BEFORE `expert_pin_touch` pins the
/// expert and only redirects when the expert was non-resident (cold /
/// evicted). A resident (hot) expert keeps its RAM-locked mmap pages, so
/// it skips reconstruction entirely.
fn moe_spill_redirect_expert(
    w_gate_e: &Tensor,
    w_up_e: &Tensor,
    w_down_e: &Tensor,
) -> Option<(Tensor, Tensor, Tensor)> {
    // Key = the gate weight's mmap start address (the exact key the pin
    // cache + spill store use). Non-mmap experts are never spilled.
    let gate_key = w_gate_e.storage.mmap_borrowed_ptr_len()?.0 as usize;
    let spilled = crate::accel::moe_spill_reconstruct(gate_key)?;
    // Parts are (gate, up, down) in that order (see `SpilledExpert`).
    let mut parts = spilled.parts.into_iter();
    let g = spill_part_to_tensor(parts.next()?, w_gate_e)?;
    let u = spill_part_to_tensor(parts.next()?, w_up_e)?;
    let d = spill_part_to_tensor(parts.next()?, w_down_e)?;
    Some((g, u, d))
}

/// Turn one reconstructed [`crate::accel::SpilledPart`] into an owned CPU
/// [`Tensor`] shaped like `orig` (the mmap tensor it stands in for).
fn spill_part_to_tensor(part: crate::accel::SpilledPart, orig: &Tensor) -> Option<Tensor> {
    match part {
        // Verbatim native bytes: reuse the ORIGINAL dtype + shape (the
        // record's own `dtype` is a placeholder for native spill). Bytes
        // equal the mmap bytes, so matvec output is unchanged.
        crate::accel::SpilledPart::Native { bytes, .. } => {
            if bytes.len() != orig.storage.len_bytes() {
                return None;
            }
            Some(Tensor {
                device: orig.device.clone(),
                dtype: orig.dtype,
                shape: orig.shape.clone(),
                strides: orig.strides.clone(),
                storage: rustllama_tensor::Storage::CpuOwned(bytes.into()),
                name: orig.name.clone(),
                // Reconstructs the original expert tensor → inherit its order.
                dim_order: orig.dim_order,
            })
        }
        // Low-bit spill decoded back to f32 (lossy vs the source): build
        // an F32 tensor with the original shape.
        crate::accel::SpilledPart::Dequant { values, .. } => {
            if values.len() as u64 != orig.element_count() {
                return None;
            }
            Some(Tensor::from_vec_f32(
                orig.name.clone(),
                orig.shape.clone(),
                values,
            ))
        }
    }
}

pub fn moe_ffn_one(
    hidden: &[f32],
    block: &LlamaMoeBlockWeights,
    d_model: usize,
    d_ff: usize,
    n_experts: usize,
    top_k: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; d_model];
    let mut gate_buf = vec![0f32; d_ff];
    let mut up_buf = vec![0f32; d_ff];
    let mut ff_buf = vec![0f32; d_ff];
    let mut down_buf = vec![0f32; d_model];
    let mut expert_logits = vec![0f32; n_experts];
    let mut picks: Vec<(usize, f32)> = Vec::with_capacity(top_k);
    moe_ffn_one_into(
        hidden,
        block,
        d_model,
        d_ff,
        n_experts,
        top_k,
        &mut out,
        &mut gate_buf,
        &mut up_buf,
        &mut ff_buf,
        &mut down_buf,
        &mut expert_logits,
        &mut picks,
    );
    out
}

/// Allocation-free MoE FFN: writes into caller-provided output +
/// scratch buffers. Wired by `LlamaModel::forward_one` from
/// [`crate::accel::ForwardScratch`] so the per-layer call reuses
/// pre-allocated buffers across all tokens.
///
/// Buffer sizing contract:
/// - `out`, `down_buf`: `[d_model]`
/// - `gate_buf`, `up_buf`, `ff_buf`: `[d_ff]`
/// - `expert_logits`: `[n_experts]`
/// - `picks`: capacity ≥ `top_k` (cleared on entry, refilled)
///
/// `out` is zeroed at the top — caller doesn't need to pre-clear.
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_one_into(
    hidden: &[f32],
    block: &LlamaMoeBlockWeights,
    d_model: usize,
    d_ff: usize,
    n_experts: usize,
    top_k: usize,
    out: &mut [f32],
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    ff_buf: &mut [f32],
    down_buf: &mut [f32],
    expert_logits: &mut [f32],
    picks: &mut Vec<(usize, f32)>,
) {
    debug_assert_eq!(out.len(), d_model);
    debug_assert_eq!(gate_buf.len(), d_ff);
    debug_assert_eq!(up_buf.len(), d_ff);
    debug_assert_eq!(ff_buf.len(), d_ff);
    debug_assert_eq!(down_buf.len(), d_model);

    // Zero the output: subsequent expert loops accumulate into it.
    for v in out.iter_mut() {
        *v = 0.0;
    }

    // D4+M4: route with the block's per-arch policy + routed bias
    // (DeepSeek-V3 `exp_probs_b`). Default-spec blocks (Mixtral / Qwen3-MoE)
    // reduce to the softmax→top-K→renorm path, byte-identical to before.
    route_topk_into_spec(
        hidden,
        &block.router,
        n_experts,
        top_k,
        &block.router_spec,
        block.exp_probs_b.as_deref(),
        expert_logits,
        picks,
    );
    // Hint the readahead thread before the first expert matvec: the
    // remaining picks (and the same indices on the next layers) start
    // faulting in from disk while pick 1 computes.
    crate::accel::note_routed_experts(picks);
    // Learn routed-expert usage for the tiered-expert engine's hottest-first
    // promotion. No-op unless the tier is active + the LRU pin-cache is off (the
    // one path that otherwise records nothing → `ranked=0`); this is the decode
    // path (one token), so the counter's lock is uncontended.
    crate::accel::record_routed_usage(picks);

    // MoE tiered-expert grouped FFN (decode fast path): when every routed
    // expert is a promoted, device-resident buffer of one warp-cooperative quant
    // (Q4_K/Q8_0/Q6_K), run the whole top-k FFN in one on-device pass (no
    // per-expert host↔device round-trip / CPU silu migration). Verdict + fallback
    // gated; on success `out` holds the routed-expert sum and the shared expert
    // (below) still adds in. A miss (not all promoted, unsupported dtype, verdict
    // off) falls through unchanged.
    // EP (expert parallelism): when `multi_gpu = "ep"` with ≥2 CUDA GPUs, dispatch
    // this token's routed experts to the device that OWNS each (expert e → device
    // e / ceil(n_experts/N)), run a per-device grouped FFN over the device's subset,
    // and sum the partials — splitting the expert weight memory across the GPUs. A
    // decline (EP off / <2 GPUs / an expert not promoted) resets `out` and falls
    // through to the single-device grouped / per-expert paths unchanged.
    if crate::accel::multi_gpu_mode_is_expert()
        && crate::accel::try_moe_ffn_ep(
            hidden,
            &block.gate_per_expert,
            &block.up_per_expert,
            &block.down_per_expert,
            picks,
            n_experts,
            d_model,
            d_ff,
            out,
        )
    {
        // EP: routed experts summed across the GPUs. Shared expert below adds in.
    } else if crate::accel::try_moe_ffn_grouped_dev_resident(
        hidden,
        &block.gate_per_expert,
        &block.up_per_expert,
        &block.down_per_expert,
        picks,
        d_model,
        d_ff,
        out,
    ) {
        // Routed experts done on-device. Fall through to the shared-expert
        // block, which accumulates into `out` exactly as in the CPU path.
    } else {
        // q★ co-execution (tuner-resolved): with a nonzero split on a
        // GPU-active layer, part of the picks dispatch to the GPU while
        // the rest run CPU-concurrently. Pointless when experts are
        // pinned to CPU anyway (the split would race two CPU branches
        // over the same cores the inner matvecs already parallelize).
        let split = crate::accel::moe_gpu_split_permille();
        if split > 0
            && picks.len() >= 2
            && !crate::accel::moe_experts_cpu_enabled()
            && crate::accel::gpu_active_for_current_layer()
        {
            moe_ffn_routed_split_exec(
                hidden,
                &block.gate_per_expert,
                &block.up_per_expert,
                &block.down_per_expert,
                picks,
                d_model,
                d_ff,
                out,
                gate_buf,
                up_buf,
                ff_buf,
                down_buf,
                split,
            );
        } else {
            for (expert_idx, weight) in picks.iter() {
                // Per-expert views are pre-computed at load time
                // (`LlamaWeights::from_gguf` MoE branch) and share storage
                // with the parent 3D tensor via Storage::CpuOwnedSlice.
                let w_gate_e = &block.gate_per_expert[*expert_idx];
                let w_up_e = &block.up_per_expert[*expert_idx];
                let w_down_e = &block.down_per_expert[*expert_idx];

                // AirLLM Phase 5: tag this routed expert so the CUDA streaming
                // LRU treats it as its own eviction group (upload only routed
                // experts; evict cold ones). Overrides the per-layer dense tag
                // for the duration of this expert's matvecs. No-op off streaming.
                if crate::accel::stream_window() > 0 {
                    crate::accel::cuda_set_layer_tag(crate::accel::encode_expert_tag(
                        crate::accel::current_layer_idx(),
                        *expert_idx as u32,
                    ));
                }

                // Residency-aware spill gate: sample the pin cache BEFORE the
                // touch below pins this expert (→ makes it resident). A hot
                // (resident) expert keeps its pages RAM-locked, so serving it
                // from the spill store would be pure overhead — reconstruct
                // only on a true residency MISS. Default-OFF no-op.
                let spill_miss = crate::accel::moe_spill_enabled()
                    && !crate::accel::expert_resident_by_gate(w_gate_e);

                // MoE LRU expert-pin cache: VirtualLock this hot expert's
                // weight pages in RAM (when the cache is active + weights are
                // zero-copy file-backed) so they stop re-faulting from disk.
                // No-op when RUSTLLAMA_MOE_EXPERT_CACHE_MB=0. Released after
                // the matvecs so eviction can reclaim it once cold.
                let pin = crate::accel::expert_pin_touch(*expert_idx, w_gate_e, w_up_e, w_down_e);

                // MoE disk-spill read-redirect (feature #5, opt-in). Default-
                // OFF: `moe_spill_enabled()` is false → this whole block is
                // skipped and the mmap path below runs byte-identically. When
                // armed, an evicted+spilled expert (residency miss) is served
                // from the secondary store instead of re-faulting its GGUF
                // pages; a resident expert uses its hot mmap pages.
                let spilled = if spill_miss {
                    moe_spill_redirect_expert(w_gate_e, w_up_e, w_down_e)
                } else {
                    None
                };
                if let Some((sg, su, sd)) = spilled.as_ref() {
                    // Reconstructed tensors are freshly-allocated CPU buffers
                    // whose address changes per token; routing them through
                    // the USM dispatch (host-pointer-keyed weight cache) could
                    // serve a stale upload, so run the CPU kernels directly.
                    k::matvec_tensor(sg, hidden, gate_buf, d_ff, d_model);
                    k::matvec_tensor(su, hidden, up_buf, d_ff, d_model);
                    k::silu_mul_f32(gate_buf, up_buf, ff_buf);
                    k::matvec_tensor(sd, ff_buf, down_buf, d_model, d_ff);
                } else {
                    // H4: fused gate+up matvec when the dtype has a fused
                    // kernel (currently Q4_K, Q8_0); otherwise falls back to
                    // two dispatches inside the helper. Saves one Level-Zero
                    // dispatch + activation re-load per expert.
                    crate::llama_arch::matvec_tensor_gate_up_fused_dispatch(
                        w_gate_e, w_up_e, hidden, gate_buf, up_buf, d_ff, d_model,
                    );
                    k::silu_mul_f32(gate_buf, up_buf, ff_buf);
                    crate::llama_arch::matvec_tensor_dispatch(
                        w_down_e, ff_buf, down_buf, d_model, d_ff,
                    );
                }

                for j in 0..d_model {
                    out[j] += weight * down_buf[j];
                }
                crate::accel::expert_pin_release(pin);
            }
        }
    } // end grouped-FFN fallback (per-expert / split path)

    shared_expert_add(
        hidden, block, d_model, d_ff, out, gate_buf, up_buf, ff_buf, down_buf,
    );
}

/// The shared expert's routing weight for one token: `sigmoid(shared_router · hidden)`
/// where the block has a shared router (Qwen2-MoE), else 1 (DeepSeek-V3).
fn shared_expert_weight(hidden: &[f32], block: &LlamaMoeBlockWeights, d_model: usize) -> f32 {
    match block.shared_router.as_ref() {
        Some(sr) => {
            let mut s = [0.0f32; 1];
            k::matvec_tensor_f32_act(sr, hidden, &mut s, 1, d_model);
            // Numerically stable sigmoid (matches moe_ffn_one_into_parts).
            if s[0] >= 0.0 {
                1.0 / (1.0 + (-s[0]).exp())
            } else {
                let e = s[0].exp();
                e / (1.0 + e)
            }
        }
        None => 1.0,
    }
}

/// Add the block's shared expert (when it has one), times its weight, into `out`.
#[allow(clippy::too_many_arguments)]
fn shared_expert_add(
    hidden: &[f32],
    block: &LlamaMoeBlockWeights,
    d_model: usize,
    d_ff: usize,
    out: &mut [f32],
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    ff_buf: &mut [f32],
    down_buf: &mut [f32],
) {
    // Shared expert. DeepSeek-V3 runs it always-on at the routed-
    // expert width (`d_ff`); Qwen2-MoE (Qwen1.5-MoE) runs a WIDER
    // shared FFN (`shared_expert_intermediate_size` != d_ff) scaled
    // per token by `sigmoid(shared_router @ hidden)`. The shared
    // width is read from the tensor itself, and the sigmoid gate is
    // applied only when `block.shared_router` is present (None →
    // weight 1.0, the DeepSeek-V3 path, byte-identical to before).
    if let (Some(w_g), Some(w_u), Some(w_d)) = (
        &block.w_gate_shared,
        &block.w_up_shared,
        &block.w_down_shared,
    ) {
        let shared_weight = shared_expert_weight(hidden, block, d_model);
        // Shared FFN width = the gate weight's OUTPUT dim (see
        // `shared_expert_width`). DeepSeek-V3 == d_ff; Qwen2-MoE wider.
        let shared_d_ff = shared_expert_width(w_g, d_model);
        if shared_d_ff <= d_ff {
            crate::llama_arch::matvec_tensor_gate_up_fused_dispatch(
                w_g,
                w_u,
                hidden,
                &mut gate_buf[..shared_d_ff],
                &mut up_buf[..shared_d_ff],
                shared_d_ff,
                d_model,
            );
            k::silu_mul_f32(
                &gate_buf[..shared_d_ff],
                &up_buf[..shared_d_ff],
                &mut ff_buf[..shared_d_ff],
            );
            crate::llama_arch::matvec_tensor_dispatch(
                w_d,
                &ff_buf[..shared_d_ff],
                down_buf,
                d_model,
                shared_d_ff,
            );
        } else {
            let mut sg = vec![0.0f32; shared_d_ff];
            let mut su = vec![0.0f32; shared_d_ff];
            let mut sf = vec![0.0f32; shared_d_ff];
            crate::llama_arch::matvec_tensor_gate_up_fused_dispatch(
                w_g,
                w_u,
                hidden,
                &mut sg,
                &mut su,
                shared_d_ff,
                d_model,
            );
            k::silu_mul_f32(&sg, &su, &mut sf);
            crate::llama_arch::matvec_tensor_dispatch(w_d, &sf, down_buf, d_model, shared_d_ff);
        }
        for j in 0..d_model {
            out[j] += shared_weight * down_buf[j];
        }
    }
}

/// A MoE layer's decode FFN ROUTED ON THE METAL DEVICE ([`crate::accel::DevMoeRouted`],
/// run by the decode block, `try_decode_attn_block_mlx_f32`), where nothing needs the picks
/// on the host and the routing is what the device router does: no group-limited top-k, no
/// expert-parallel split, spill, expert cache / readahead or MoE-tier usage learning, no
/// router debugging. `None`: the host routes (the picked experts may still run on the
/// device, [`try_moe_ffn_dev_decode`]).
pub fn mlx_routed_args(
    block: &LlamaMoeBlockWeights,
    d_model: usize,
    d_ff: usize,
    top_k: usize,
) -> Option<crate::accel::DevMoeRouted<'_>> {
    if !crate::accel::mlx_moe_route_enabled() {
        return None;
    }
    routed_args(block, d_model, d_ff, top_k)
}

/// A MoE layer's PREFILL routed and sorted on the Metal device
/// ([`crate::accel::try_moe_prefill_routed_mlx`]), on the same conditions as the decode's
/// ([`mlx_routed_args`]) under its own verdict, and not with the shared expert switched off
/// for debugging (the device would still run it). `None`: the host routes the chunk.
pub fn mlx_prefill_routed_args(
    block: &LlamaMoeBlockWeights,
    d_model: usize,
    d_ff: usize,
    top_k: usize,
) -> Option<crate::accel::DevMoeRouted<'_>> {
    if !crate::accel::mlx_moe_prefill_route_enabled() || no_shared_expert() {
        return None;
    }
    routed_args(block, d_model, d_ff, top_k)
}

/// [`mlx_routed_args`] / [`mlx_prefill_routed_args`] past their gates.
fn routed_args(
    block: &LlamaMoeBlockWeights,
    d_model: usize,
    d_ff: usize,
    top_k: usize,
) -> Option<crate::accel::DevMoeRouted<'_>> {
    let spec = &block.router_spec;
    let grouped = spec.n_group > 1 && spec.topk_group >= 1 && spec.topk_group < spec.n_group;
    if grouped
        || crate::accel::multi_gpu_mode_is_expert()
        || crate::accel::moe_spill_enabled()
        || crate::accel::moe_host_picks_needed()
        || debug_router_enabled()
    {
        return None;
    }
    let shared = match (
        &block.w_gate_shared,
        &block.w_up_shared,
        &block.w_down_shared,
    ) {
        (Some(g), Some(u), Some(dn)) => Some((g, u, dn, shared_expert_width(g, d_model))),
        (None, None, None) => None,
        _ => return None,
    };
    Some(crate::accel::DevMoeRouted {
        router: &block.router,
        sel_bias: block.exp_probs_b.as_deref(),
        sigmoid: matches!(spec.gating, GatingFunc::Sigmoid),
        norm_topk: spec.norm_topk,
        scale: spec.weights_scale,
        top_k,
        d_ff,
        gate: &block.gate_per_expert,
        up: &block.up_per_expert,
        down: &block.down_per_expert,
        shared,
        shared_gate: if shared.is_some() {
            block.shared_router.as_ref()
        } else {
            None
        },
    })
}

/// A MoE layer's decode FFN on a GPU ([`crate::accel::try_moe_ffn_sycl`] /
/// [`crate::accel::try_moe_ffn_mlx`]), for a layer whose attention that device's decode
/// block just ran alone (SYCL: the post-attention residual is in its slab; Metal: it is
/// `hidden`, read back; `x` is the FFN input it returned). Routes here on the host exactly
/// as [`moe_ffn_one_into`] does, then queues the picked experts and the shared expert on the
/// device, the residual left there. `None`: not taken — nothing was queued and the host FFN
/// must run (it routes again). `Some(true)`: the FFN ran and the residual stays on the
/// device, chained. `Some(false)`: it ran but the residual came back to `hidden` (the shared
/// expert was added on the host after a device decline).
#[allow(clippy::too_many_arguments)]
pub fn try_moe_ffn_dev_decode(
    dev: crate::accel::DevMoe,
    x: &[f32],
    block: &LlamaMoeBlockWeights,
    d_model: usize,
    d_ff: usize,
    n_experts: usize,
    top_k: usize,
    hidden: &mut [f32],
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    ff_buf: &mut [f32],
    down_buf: &mut [f32],
    expert_logits: &mut [f32],
    picks: &mut Vec<(usize, f32)>,
) -> Option<bool> {
    use crate::accel::{DevMoe, DevMoeExperts, DevMoeOutcome};
    let (g0, d0) = (
        block.gate_per_expert.first()?,
        block.down_per_expert.first()?,
    );
    let shared = match (
        &block.w_gate_shared,
        &block.w_up_shared,
        &block.w_down_shared,
    ) {
        (Some(g), Some(u), Some(dn)) => Some((g, u, dn, shared_expert_width(g, d_model))),
        (None, None, None) => None,
        _ => return None,
    };
    // Everything that can decline before the token is routed (routing records usage):
    // the EP path and the spill / pin features keep the host FFN.
    let shared_fmt = shared.map(|(g, _, dn, w)| (g.dtype, dn.dtype, w));
    let ready = match dev {
        DevMoe::Sycl => {
            crate::accel::sycl_moe_ffn_ready(g0.dtype, d0.dtype, d_model, d_ff, top_k, shared_fmt)
        }
        DevMoe::Mlx => {
            crate::accel::mlx_moe_ffn_ready(g0.dtype, d0.dtype, d_model, d_ff, top_k, shared_fmt)
        }
    };
    if crate::accel::multi_gpu_mode_is_expert() || crate::accel::moe_spill_enabled() || !ready {
        return None;
    }
    route_topk_into_spec(
        x,
        &block.router,
        n_experts,
        top_k,
        &block.router_spec,
        block.exp_probs_b.as_deref(),
        expert_logits,
        picks,
    );
    crate::accel::note_routed_experts(picks);
    crate::accel::record_routed_usage(picks);
    let mut gate = Vec::with_capacity(picks.len());
    let mut up = Vec::with_capacity(picks.len());
    let mut down = Vec::with_capacity(picks.len());
    let mut weights = Vec::with_capacity(picks.len());
    for &(e, w) in picks.iter() {
        gate.push(&block.gate_per_expert[e]);
        up.push(&block.up_per_expert[e]);
        down.push(&block.down_per_expert[e]);
        weights.push(w);
    }
    let routed = DevMoeExperts {
        gate: &gate,
        up: &up,
        down: &down,
        weights: &weights,
        d_ff,
    };
    let shared_w = [shared.map_or(1.0, |_| shared_expert_weight(x, block, d_model))];
    let shared_t = shared.map(|(g, u, dn, _)| ([g], [u], [dn]));
    let shared_e = match (&shared_t, shared) {
        (Some((g, u, dn)), Some((_, _, _, w))) => Some(DevMoeExperts {
            gate: g,
            up: u,
            down: dn,
            weights: &shared_w,
            d_ff: w,
        }),
        _ => None,
    };
    let outcome = match dev {
        DevMoe::Sycl => crate::accel::try_moe_ffn_sycl(x, d_model, &routed, shared_e.as_ref()),
        DevMoe::Mlx => {
            crate::accel::try_moe_ffn_mlx(x, hidden, d_model, &routed, shared_e.as_ref())
        }
    };
    match outcome {
        DevMoeOutcome::Declined => None,
        DevMoeOutcome::Chained => Some(true),
        DevMoeOutcome::RoutedOnly => {
            // The residual is on the device without the shared expert: fetch it, add the
            // shared expert here.
            let back = match dev {
                DevMoe::Sycl => crate::accel::sycl_decode_chain_drain(Some(hidden)),
                DevMoe::Mlx => crate::accel::mlx_decode_chain_drain(Some(hidden)),
            };
            if !back {
                tracing::warn!("device MoE FFN: the residual could not be read back");
            }
            let mut add = vec![0.0f32; d_model];
            shared_expert_add(
                x, block, d_model, d_ff, &mut add, gate_buf, up_buf, ff_buf, down_buf,
            );
            k::add_inplace_f32(hidden, &add);
            Some(false)
        }
    }
}

/// Generalized variant of [`moe_ffn_one_into`] that takes tensor
/// references directly instead of a `&LlamaMoeBlockWeights`. Lets
/// the hybrid-model forward (Phase 3.7b) reuse the MoE FFN logic
/// for `SsmBlockWeights` and `HybridAttnBlockWeights`, which carry
/// the same FFN tensor layout but live in different block types.
///
/// Hybrid models can optionally pass a `shared_router` tensor; when
/// `Some`, the shared expert contribution is sigmoid-gated by the
/// per-token scalar `sigmoid(shared_router @ hidden)` (qwen35moe
/// convention). When `None`, the shared expert is always-on
/// (DeepSeek-V3 convention) — matches the existing
/// [`moe_ffn_one_into`] behavior.
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_one_into_parts(
    hidden: &[f32],
    router: &Tensor,
    spec: &RouterSpec,
    // M1-tail: DeepSeek-V3 routed-expert selection bias (`exp_probs_b`, aka
    // `e_score_correction_bias`). Added to the router scores for expert
    // SELECTION only — it ranks which experts win, and is NOT added to the
    // routing WEIGHTS that scale the chosen experts' outputs. `None` for
    // DeepSeek-V2-Lite / qwen35moe / any arch without the tensor, which
    // reproduces the pre-M1-tail behaviour byte-for-byte.
    exp_probs_b: Option<&[f32]>,
    gate_per_expert: &[Tensor],
    up_per_expert: &[Tensor],
    down_per_expert: &[Tensor],
    w_gate_shared: Option<&Tensor>,
    w_up_shared: Option<&Tensor>,
    w_down_shared: Option<&Tensor>,
    shared_router: Option<&Tensor>,
    d_model: usize,
    d_ff: usize,
    n_experts: usize,
    top_k: usize,
    out: &mut [f32],
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    ff_buf: &mut [f32],
    down_buf: &mut [f32],
    expert_logits: &mut [f32],
    picks: &mut Vec<(usize, f32)>,
) {
    debug_assert_eq!(out.len(), d_model);
    debug_assert_eq!(gate_buf.len(), d_ff);
    debug_assert_eq!(up_buf.len(), d_ff);
    debug_assert_eq!(ff_buf.len(), d_ff);
    debug_assert_eq!(down_buf.len(), d_model);

    for v in out.iter_mut() {
        *v = 0.0;
    }
    // D4+M4: hybrid MoE routing honours the arch's RouterSpec. M1-tail:
    // the routed selection bias is now threaded in by the caller — the MLA
    // forward (DeepSeek-V3) passes `blk.N.exp_probs_b`; qwen35moe / V2-Lite
    // carry no such tensor and pass `None`, so their routing is unchanged.
    route_topk_into_spec(
        hidden,
        router,
        n_experts,
        top_k,
        spec,
        exp_probs_b,
        expert_logits,
        picks,
    );
    // Readahead hint — see moe_ffn_one_into.
    crate::accel::note_routed_experts(picks);

    // q★ co-execution gate — see moe_ffn_one_into.
    let split = crate::accel::moe_gpu_split_permille();
    if split > 0
        && picks.len() >= 2
        && !crate::accel::moe_experts_cpu_enabled()
        && crate::accel::gpu_active_for_current_layer()
    {
        moe_ffn_routed_split_exec(
            hidden,
            gate_per_expert,
            up_per_expert,
            down_per_expert,
            picks,
            d_model,
            d_ff,
            out,
            gate_buf,
            up_buf,
            ff_buf,
            down_buf,
            split,
        );
    } else {
        for (expert_idx, weight) in picks.iter() {
            let w_gate_e = &gate_per_expert[*expert_idx];
            let w_up_e = &up_per_expert[*expert_idx];
            let w_down_e = &down_per_expert[*expert_idx];

            // Residency-aware spill gate: sample BEFORE the touch pins the
            // expert (see moe_ffn_one_into). Reconstruct only on a miss.
            let spill_miss = crate::accel::moe_spill_enabled()
                && !crate::accel::expert_resident_by_gate(w_gate_e);

            // MoE LRU expert-pin cache (see moe_ffn_one_into). No-op when
            // RUSTLLAMA_MOE_EXPERT_CACHE_MB=0 or weights aren't file-backed.
            let pin = crate::accel::expert_pin_touch(*expert_idx, w_gate_e, w_up_e, w_down_e);

            // MoE disk-spill read-redirect (feature #5, opt-in). Default-
            // OFF (`moe_spill_enabled()` == false) → the mmap path below
            // runs byte-identically. See `moe_ffn_one_into` for the full
            // rationale (CPU-only kernels avoid the USM stale-upload race).
            let spilled = if spill_miss {
                moe_spill_redirect_expert(w_gate_e, w_up_e, w_down_e)
            } else {
                None
            };
            if let Some((sg, su, sd)) = spilled.as_ref() {
                k::matvec_tensor(sg, hidden, gate_buf, d_ff, d_model);
                k::matvec_tensor(su, hidden, up_buf, d_ff, d_model);
                k::silu_mul_f32(gate_buf, up_buf, ff_buf);
                k::matvec_tensor(sd, ff_buf, down_buf, d_model, d_ff);
            } else {
                crate::llama_arch::matvec_tensor_gate_up_fused_dispatch(
                    w_gate_e, w_up_e, hidden, gate_buf, up_buf, d_ff, d_model,
                );
                k::silu_mul_f32(gate_buf, up_buf, ff_buf);
                crate::llama_arch::matvec_tensor_dispatch(
                    w_down_e, ff_buf, down_buf, d_model, d_ff,
                );
            }

            for j in 0..d_model {
                out[j] += weight * down_buf[j];
            }
            crate::accel::expert_pin_release(pin);
        }
    }

    // RUSTLLAMA_DEBUG_MOE_SPLIT: log routed-only vs total separately
    // so we can isolate routed-expert magnitude from shared-expert
    // magnitude. Critical for diagnosing the layer-3 MoE explosion.
    if debug_moe_split_enabled() {
        let routed_rms =
            (out.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / out.len() as f64).sqrt();
        let routed_min = out.iter().cloned().fold(f32::INFINITY, f32::min);
        let routed_max = out.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        eprintln!(
            "  moe-split routed: rms={:.3e} min={:+.2e} max={:+.2e}",
            routed_rms, routed_min, routed_max
        );
    }
    // RUSTLLAMA_NO_SHARED_EXPERT: skip shared expert entirely so we
    // can see whether the explosion comes from routed or shared.
    let skip_shared = no_shared_expert();
    // Shared expert. Optionally router-gated (qwen35moe) — when
    // `shared_router` is present, multiply the shared expert's
    // contribution by sigmoid(shared_router @ hidden). The router
    // is shape [1, d_model], yielding a single scalar per token.
    if !skip_shared {
        if let (Some(w_g), Some(w_u), Some(w_d)) = (w_gate_shared, w_up_shared, w_down_shared) {
            let shared_weight = if let Some(sr) = shared_router {
                let mut s = [0.0f32; 1];
                k::matvec_tensor_f32_act(sr, hidden, &mut s, 1, d_model);
                // Numerically stable sigmoid.
                if s[0] >= 0.0 {
                    1.0 / (1.0 + (-s[0]).exp())
                } else {
                    let e = s[0].exp();
                    e / (1.0 + e)
                }
            } else {
                1.0
            };
            // Shared-expert width may differ from the routed `d_ff`
            // (Qwen3.5-MoE `shared_expert_feed_forward_length`); sizing the
            // matvecs to `d_ff` silently truncated gate/up and gave the down
            // matvec the wrong row stride in release. Derive the real width.
            let shared_d_ff = shared_expert_width(w_g, d_model);
            if shared_d_ff <= d_ff {
                crate::llama_arch::matvec_tensor_gate_up_fused_dispatch(
                    w_g,
                    w_u,
                    hidden,
                    &mut gate_buf[..shared_d_ff],
                    &mut up_buf[..shared_d_ff],
                    shared_d_ff,
                    d_model,
                );
                k::silu_mul_f32(
                    &gate_buf[..shared_d_ff],
                    &up_buf[..shared_d_ff],
                    &mut ff_buf[..shared_d_ff],
                );
                crate::llama_arch::matvec_tensor_dispatch(
                    w_d,
                    &ff_buf[..shared_d_ff],
                    down_buf,
                    d_model,
                    shared_d_ff,
                );
            } else {
                // Wider shared FFN than the routed scratch — allocate per call.
                let mut sg = vec![0.0f32; shared_d_ff];
                let mut su = vec![0.0f32; shared_d_ff];
                let mut sf = vec![0.0f32; shared_d_ff];
                crate::llama_arch::matvec_tensor_gate_up_fused_dispatch(
                    w_g,
                    w_u,
                    hidden,
                    &mut sg,
                    &mut su,
                    shared_d_ff,
                    d_model,
                );
                k::silu_mul_f32(&sg, &su, &mut sf);
                crate::llama_arch::matvec_tensor_dispatch(w_d, &sf, down_buf, d_model, shared_d_ff);
            }
            for j in 0..d_model {
                out[j] += shared_weight * down_buf[j];
            }
        }
    }
}

/// Chunk-level MoE FFN with **grouped-expert execution** — the core
/// of the batched hybrid prefill (roadmap Phase 4, FreeToken's
/// prefill-streaming insight): route every token of the chunk first,
/// group the (token, pick) pairs by expert, then run **one pass per
/// unique expert** over all of its assigned tokens via the batched
/// matvec dispatch. At chunk=64 on a 256-expert model, each selected
/// expert's weights are read once per chunk instead of up to 64× —
/// on a streaming (bigger-than-RAM) model that cuts prefill expert
/// I/O by an order of magnitude, and on a resident model it turns 64
/// weight re-reads into one cache-warm pass.
///
/// Semantics match `n_tokens` sequential [`moe_ffn_one_into_parts`]
/// calls up to fp reduction order: per-(token, expert) products are
/// computed by the same kernels; only the accumulation order into a
/// token's output row changes (ascending expert index instead of
/// router-weight order). Experts execute in ascending index order —
/// deterministic run to run.
///
/// `hidden_rows` / `out_rows` are row-major `[n_tokens][d_model]`;
/// `out_rows` is zeroed here. Scratch is allocated per call — the
/// chunk path runs once per layer per chunk, so allocation cost is
/// noise next to the expert matvecs (pooling is a follow-up with the
/// batched-prefill scratch story).
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_chunk_into_parts(
    hidden_rows: &[f32],
    n_tokens: usize,
    router: &Tensor,
    spec: &RouterSpec,
    routed_bias: Option<&[f32]>,
    gate_per_expert: &[Tensor],
    up_per_expert: &[Tensor],
    down_per_expert: &[Tensor],
    w_gate_shared: Option<&Tensor>,
    w_up_shared: Option<&Tensor>,
    w_down_shared: Option<&Tensor>,
    shared_router: Option<&Tensor>,
    d_model: usize,
    d_ff: usize,
    n_experts: usize,
    top_k: usize,
    out_rows: &mut [f32],
) {
    debug_assert_eq!(hidden_rows.len(), n_tokens * d_model);
    debug_assert_eq!(out_rows.len(), n_tokens * d_model);
    for v in out_rows.iter_mut() {
        *v = 0.0;
    }
    if n_tokens == 0 {
        return;
    }

    // 1. Route every token. Same math as the per-token path — the
    //    routing itself stays per token (tiny matvec).
    let ChunkAssignments {
        assignments,
        max_group,
        full_picks,
    } = route_chunk(
        hidden_rows,
        n_tokens,
        d_model,
        router,
        spec,
        routed_bias,
        n_experts,
        top_k,
    );

    // 2a. Device-resident: the rows go up once, every routed expert's GEMMs and the
    //     shared expert run back to back on the GPU, one combine (each token's picks
    //     in pick order, then the shared expert), one download. Falls back to the
    //     per-expert host loop below when it does not apply.
    if full_picks {
        let ChunkRouting {
            perm,
            combine,
            wts,
            groups,
        } = sort_chunk_by_expert(&assignments, n_tokens, top_k);
        let shared = match (w_gate_shared, w_up_shared, w_down_shared) {
            (Some(g), Some(u), Some(d)) if !no_shared_expert() => Some((g, u, d)),
            _ => None,
        };
        let shared_scale: Option<Vec<f32>> =
            shared.map(|_| chunk_shared_scale(hidden_rows, n_tokens, d_model, shared_router));
        if crate::accel::try_moe_ffn_prefill_cuda(
            hidden_rows,
            n_tokens,
            d_model,
            d_ff,
            top_k,
            &perm,
            &combine,
            &wts,
            &groups,
            gate_per_expert,
            up_per_expert,
            down_per_expert,
            shared,
            shared_scale.as_deref(),
            out_rows,
        ) {
            return;
        }
    }

    // 2. One pass per unique expert over its assigned tokens.
    let mut x_gather = vec![0.0f32; max_group * d_model];
    let mut gate_rows = vec![0.0f32; max_group * d_ff];
    let mut up_rows = vec![0.0f32; max_group * d_ff];
    let mut ff_rows = vec![0.0f32; max_group * d_ff];
    let mut down_rows = vec![0.0f32; max_group * d_model];
    for (e, assigned) in assignments.iter().enumerate() {
        if assigned.is_empty() {
            continue;
        }
        let g = assigned.len();
        let w_gate_e = &gate_per_expert[e];
        let w_up_e = &up_per_expert[e];
        let w_down_e = &down_per_expert[e];
        // One pin-cache access per (expert, chunk) — that's one real
        // read of the expert's weights, which is what the learning
        // cache should count.
        let pin = crate::accel::expert_pin_touch(e, w_gate_e, w_up_e, w_down_e);
        for (i, (t, _, _)) in assigned.iter().enumerate() {
            x_gather[i * d_model..(i + 1) * d_model]
                .copy_from_slice(&hidden_rows[t * d_model..(t + 1) * d_model]);
        }
        crate::llama_arch::matvec_tensor_batched_dispatch(
            w_gate_e,
            &x_gather[..g * d_model],
            &mut gate_rows[..g * d_ff],
            d_ff,
            d_model,
            g,
        );
        crate::llama_arch::matvec_tensor_batched_dispatch(
            w_up_e,
            &x_gather[..g * d_model],
            &mut up_rows[..g * d_ff],
            d_ff,
            d_model,
            g,
        );
        for i in 0..g {
            k::silu_mul_f32(
                &gate_rows[i * d_ff..(i + 1) * d_ff],
                &up_rows[i * d_ff..(i + 1) * d_ff],
                &mut ff_rows[i * d_ff..(i + 1) * d_ff],
            );
        }
        crate::llama_arch::matvec_tensor_batched_dispatch(
            w_down_e,
            &ff_rows[..g * d_ff],
            &mut down_rows[..g * d_model],
            d_model,
            d_ff,
            g,
        );
        for (i, (t, w, _)) in assigned.iter().enumerate() {
            let dst = &mut out_rows[t * d_model..(t + 1) * d_model];
            let src = &down_rows[i * d_model..(i + 1) * d_model];
            for j in 0..d_model {
                dst[j] += w * src[j];
            }
        }
        crate::accel::expert_pin_release(pin);
    }

    // 3. Shared expert — batched over the whole chunk, optionally
    //    sigmoid-gated per token by the shared router (qwen35moe
    //    convention; always-on when absent — DeepSeek-V3 convention).
    //    Honors the same RUSTLLAMA_NO_SHARED_EXPERT A/B lever as the
    //    per-token path.
    if no_shared_expert() {
        return;
    }
    if let (Some(w_g), Some(w_u), Some(w_d)) = (w_gate_shared, w_up_shared, w_down_shared) {
        // Shared-expert width may differ from the routed `d_ff`
        // (Qwen3.5-MoE `shared_expert_feed_forward_length`); size the
        // gate/up/ff scratch to the real width so the batched matvecs don't
        // truncate the activation or mis-stride the down projection.
        let shared_d_ff = shared_expert_width(w_g, d_model);
        let mut sh_gate = vec![0.0f32; n_tokens * shared_d_ff];
        let mut sh_up = vec![0.0f32; n_tokens * shared_d_ff];
        let mut sh_ff = vec![0.0f32; n_tokens * shared_d_ff];
        let mut sh_down = vec![0.0f32; n_tokens * d_model];
        crate::llama_arch::matvec_tensor_batched_dispatch(
            w_g,
            hidden_rows,
            &mut sh_gate,
            shared_d_ff,
            d_model,
            n_tokens,
        );
        crate::llama_arch::matvec_tensor_batched_dispatch(
            w_u,
            hidden_rows,
            &mut sh_up,
            shared_d_ff,
            d_model,
            n_tokens,
        );
        for i in 0..n_tokens {
            k::silu_mul_f32(
                &sh_gate[i * shared_d_ff..(i + 1) * shared_d_ff],
                &sh_up[i * shared_d_ff..(i + 1) * shared_d_ff],
                &mut sh_ff[i * shared_d_ff..(i + 1) * shared_d_ff],
            );
        }
        crate::llama_arch::matvec_tensor_batched_dispatch(
            w_d,
            &sh_ff,
            &mut sh_down,
            d_model,
            shared_d_ff,
            n_tokens,
        );
        for t in 0..n_tokens {
            let shared_weight = if let Some(sr) = shared_router {
                let mut s = [0.0f32; 1];
                k::matvec_tensor_f32_act(
                    sr,
                    &hidden_rows[t * d_model..(t + 1) * d_model],
                    &mut s,
                    1,
                    d_model,
                );
                // Numerically stable sigmoid (same branch as the
                // per-token path).
                if s[0] >= 0.0 {
                    1.0 / (1.0 + (-s[0]).exp())
                } else {
                    let e = s[0].exp();
                    e / (1.0 + e)
                }
            } else {
                1.0
            };
            let dst = &mut out_rows[t * d_model..(t + 1) * d_model];
            let src = &sh_down[t * d_model..(t + 1) * d_model];
            for j in 0..d_model {
                dst[j] += shared_weight * src[j];
            }
        }
    }
}

/// A chunk's routing per expert ([`route_chunk`]): `assignments[e]` = (token, weight,
/// the pick's slot in the token's pick order) of every pick of expert `e`.
struct ChunkAssignments {
    assignments: Vec<Vec<(usize, f32, usize)>>,
    /// The most tokens any expert was picked by.
    max_group: usize,
    /// Every token got `top_k` picks (the grouped device paths need it).
    full_picks: bool,
}

/// Route every token of a chunk with the per-token router (usage recorded, as the
/// per-token path does) and collect each expert's picks.
#[allow(clippy::too_many_arguments)]
fn route_chunk(
    hidden_rows: &[f32],
    n_tokens: usize,
    d_model: usize,
    router: &Tensor,
    spec: &RouterSpec,
    routed_bias: Option<&[f32]>,
    n_experts: usize,
    top_k: usize,
) -> ChunkAssignments {
    use rayon::prelude::*;
    // Each token's routing is independent (the router matvec + gating + top-k, the
    // same per-token call as the decode path), so a chunk's tokens are routed across
    // the pool, a run of tokens a task; the picks are then collected in token order,
    // so the assignments and the usage counts are what the serial loop produced. It
    // ran on one core between device launches: a 512-token chunk of a 40-expert
    // model ~1.2 ms a layer.
    const ROUTE_RUN: usize = 16;
    let all_picks: Vec<Vec<(usize, f32)>> = (0..n_tokens.div_ceil(ROUTE_RUN))
        .into_par_iter()
        .flat_map_iter(|c| {
            let mut expert_logits = vec![0.0f32; n_experts];
            let lo = c * ROUTE_RUN;
            let hi = (lo + ROUTE_RUN).min(n_tokens);
            (lo..hi)
                .map(|t| {
                    let mut picks: Vec<(usize, f32)> = Vec::with_capacity(top_k);
                    // D4+M4: per-arch routing policy + routed bias (DeepSeek-V3
                    // `exp_probs_b`; hybrid GGUFs carry none).
                    route_topk_into_spec(
                        &hidden_rows[t * d_model..(t + 1) * d_model],
                        router,
                        n_experts,
                        top_k,
                        spec,
                        routed_bias,
                        &mut expert_logits,
                        &mut picks,
                    );
                    picks
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut assignments: Vec<Vec<(usize, f32, usize)>> = vec![Vec::new(); n_experts];
    let mut max_group = 0usize;
    let mut full_picks = true;
    for (t, picks) in all_picks.iter().enumerate() {
        // Same usage learning as the per-token path (tier sidecar ranking).
        crate::accel::record_routed_usage(picks);
        full_picks &= picks.len() == top_k;
        for (j, (e, w)) in picks.iter().enumerate() {
            assignments[*e].push((t, *w, j));
            max_group = max_group.max(assignments[*e].len());
        }
    }
    ChunkAssignments {
        assignments,
        max_group,
        full_picks,
    }
}

/// A chunk's `n · top_k` (token, pick) rows sorted by expert, for the grouped device
/// paths: sorted row `i` is token `perm[i]`; `groups` = (first row, rows, expert) in
/// expert order; `combine[t · top_k + j]` = the sorted row of token `t`'s pick `j`, `wts`
/// its routing weight.
struct ChunkRouting {
    perm: Vec<i32>,
    combine: Vec<i32>,
    wts: Vec<f32>,
    groups: Vec<(usize, usize, usize)>,
}

/// Sort a fully-picked chunk's assignments ([`route_chunk`]) by expert.
fn sort_chunk_by_expert(
    assignments: &[Vec<(usize, f32, usize)>],
    n_tokens: usize,
    top_k: usize,
) -> ChunkRouting {
    let nk = n_tokens * top_k;
    let mut perm: Vec<i32> = Vec::with_capacity(nk);
    let mut combine = vec![0i32; nk];
    let mut wts = vec![0f32; nk];
    let mut groups: Vec<(usize, usize, usize)> = Vec::new();
    for (e, assigned) in assignments.iter().enumerate() {
        if assigned.is_empty() {
            continue;
        }
        groups.push((perm.len(), assigned.len(), e));
        for &(t, w, j) in assigned {
            combine[t * top_k + j] = perm.len() as i32;
            wts[t * top_k + j] = w;
            perm.push(t as i32);
        }
    }
    ChunkRouting {
        perm,
        combine,
        wts,
        groups,
    }
}

/// Each token's shared-expert gate: the shared router's sigmoid (Qwen2-MoE), else 1.
fn chunk_shared_scale(
    hidden_rows: &[f32],
    n_tokens: usize,
    d_model: usize,
    shared_router: Option<&Tensor>,
) -> Vec<f32> {
    (0..n_tokens)
        .map(|t| match shared_router {
            Some(sr) => {
                let mut s = [0.0f32; 1];
                k::matvec_tensor_f32_act(
                    sr,
                    &hidden_rows[t * d_model..(t + 1) * d_model],
                    &mut s,
                    1,
                    d_model,
                );
                // Numerically stable sigmoid (as the host path).
                if s[0] >= 0.0 {
                    1.0 / (1.0 + (-s[0]).exp())
                } else {
                    let e = s[0].exp();
                    e / (1.0 + e)
                }
            }
            None => 1.0,
        })
        .collect()
}

/// Whether a MoE layer's prefill can run on `dev` ([`moe_ffn_chunk_dev`]): checked before
/// that device's prefill block runs the layer's attention alone.
pub fn moe_chunk_dev_ready(
    dev: crate::accel::DevMoe,
    block: &LlamaMoeBlockWeights,
    d_model: usize,
    d_ff: usize,
) -> bool {
    let (Some(g), Some(dn)) = (block.gate_per_expert.first(), block.down_per_expert.first()) else {
        return false;
    };
    let shared = match (&block.w_gate_shared, &block.w_down_shared) {
        (Some(sg), Some(sd)) if !no_shared_expert() => {
            Some((sg.dtype, sd.dtype, shared_expert_width(sg, d_model)))
        }
        _ => None,
    };
    moe_chunk_prefill_applies(block)
        && match dev {
            crate::accel::DevMoe::Sycl => {
                crate::accel::sycl_moe_prefill_ready(g.dtype, dn.dtype, d_model, d_ff, shared)
            }
            crate::accel::DevMoe::Mlx => {
                crate::accel::mlx_moe_prefill_ready(g.dtype, dn.dtype, d_model, d_ff, shared)
            }
        }
}

/// A MoE layer's FFN over an `n_tokens`-token prefill chunk on `dev` (SYCL or Metal), after
/// that device's prefill block ran the layer's attention alone: `hidden_rows` is the FFN
/// input that block left (fetched for the router). The chunk is routed here and the experts
/// run on the device ([`crate::accel::try_moe_prefill_sycl`] /
/// [`crate::accel::try_moe_prefill_mlx`]) adding into the residual the block kept there.
/// `false` = nothing ran (a partial pick list, or the device declined): run the host FFN
/// over `hidden_rows` and add it into the fetched residual.
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_chunk_dev(
    dev: crate::accel::DevMoe,
    hidden_rows: &[f32],
    n_tokens: usize,
    block: &LlamaMoeBlockWeights,
    d_model: usize,
    d_ff: usize,
    n_experts: usize,
    top_k: usize,
) -> bool {
    let routing = route_chunk(
        hidden_rows,
        n_tokens,
        d_model,
        &block.router,
        &block.router_spec,
        block.exp_probs_b.as_deref(),
        n_experts,
        top_k,
    );
    if !routing.full_picks {
        return false;
    }
    let ChunkRouting {
        perm,
        combine,
        wts,
        groups,
    } = sort_chunk_by_expert(&routing.assignments, n_tokens, top_k);
    let shared = match (
        block.w_gate_shared.as_ref(),
        block.w_up_shared.as_ref(),
        block.w_down_shared.as_ref(),
    ) {
        (Some(g), Some(u), Some(d)) if !no_shared_expert() => Some((g, u, d)),
        _ => None,
    };
    let shared_scale: Option<Vec<f32>> = shared
        .map(|_| chunk_shared_scale(hidden_rows, n_tokens, d_model, block.shared_router.as_ref()));
    type Run = fn(
        usize,
        usize,
        usize,
        usize,
        &[i32],
        &[i32],
        &[f32],
        &[(usize, usize, usize)],
        &[Tensor],
        &[Tensor],
        &[Tensor],
        Option<(&Tensor, &Tensor, &Tensor)>,
        Option<&[f32]>,
    ) -> bool;
    let run: Run = match dev {
        crate::accel::DevMoe::Sycl => crate::accel::try_moe_prefill_sycl,
        crate::accel::DevMoe::Mlx => crate::accel::try_moe_prefill_mlx,
    };
    run(
        n_tokens,
        d_model,
        d_ff,
        top_k,
        &perm,
        &combine,
        &wts,
        &groups,
        &block.gate_per_expert,
        &block.up_per_expert,
        &block.down_per_expert,
        shared,
        shared_scale.as_deref(),
    )
}

/// [`moe_ffn_chunk_into_parts`] over a dense-attention model's MoE block: the
/// batched-prefill FFN for a chunk of `n_tokens` rows — route every token, then ONE
/// batched pass per routed expert over all of its tokens (the prefill GEMMs), instead
/// of `n_tokens` single-token [`moe_ffn_one_into`] calls (a top-4 model ran
/// 4 x 3 single-row matvecs per token per layer: 49K host round-trips for a 512-token
/// prompt on a 24-layer model). Same values up to fp summation order (experts add
/// into a row in index order, not pick order).
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_chunk_into(
    hidden_rows: &[f32],
    n_tokens: usize,
    block: &LlamaMoeBlockWeights,
    d_model: usize,
    d_ff: usize,
    n_experts: usize,
    top_k: usize,
    out_rows: &mut [f32],
) {
    moe_ffn_chunk_into_parts(
        hidden_rows,
        n_tokens,
        &block.router,
        &block.router_spec,
        block.exp_probs_b.as_deref(),
        &block.gate_per_expert,
        &block.up_per_expert,
        &block.down_per_expert,
        block.w_gate_shared.as_ref(),
        block.w_up_shared.as_ref(),
        block.w_down_shared.as_ref(),
        block.shared_router.as_ref(),
        d_model,
        d_ff,
        n_experts,
        top_k,
        out_rows,
    );
}

thread_local! {
    /// [`moe_routed_host`]'s gate / up / product / down scratch (the CUDA callback
    /// thread's own).
    static HOST_EXPERT_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}

/// One token's routed experts on the CPU: `y = sum_j wts[j] * expert_ids[j](x)` in pick
/// order — the decode step graph's host hook for a layer whose experts stay in host
/// memory (a MoE model larger than the GPU;
/// [`crate::llama_arch::LlamaModel::moe_host_expert_layer`]). The router ran on the device. Pure CPU kernels (it runs on a CUDA driver thread,
/// which must not call into CUDA): each pair of experts' gate + up is one four-matrix
/// call over one quantized `x` where the W·A8 kernels take them. `false` on a bad pick.
pub fn moe_routed_host(
    block: &LlamaMoeBlockWeights,
    x: &[f32],
    ids: &[i32],
    wts: &[f32],
    d_model: usize,
    d_ff: usize,
    y: &mut [f32],
) -> bool {
    let n_exp = block
        .gate_per_expert
        .len()
        .min(block.up_per_expert.len())
        .min(block.down_per_expert.len());
    let top_k = ids.len();
    if x.len() != d_model
        || y.len() != d_model
        || wts.len() != top_k
        || ids.iter().any(|&e| e < 0 || e as usize >= n_exp)
    {
        return false;
    }
    HOST_EXPERT_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        let (gate, up, act, down) = &mut *s;
        gate.resize(top_k * d_ff, 0.0);
        up.resize(top_k * d_ff, 0.0);
        act.resize(top_k * d_ff, 0.0);
        down.resize(top_k * d_model, 0.0);
        // gate / up of up to four experts (eight matrices over the same x) a call: the
        // matrices' row chunks share one parallel call, so a token's expert FFN is two
        // calls, not one per expert pair and one per down (each a pool join, and the
        // short ones each left threads waiting on the slowest chunk).
        let mut j = 0;
        while j < top_k {
            let n = (top_k - j).min(4);
            let mut ws: Vec<&Tensor> = Vec::with_capacity(2 * n);
            for &e in &ids[j..j + n] {
                ws.push(&block.gate_per_expert[e as usize]);
                ws.push(&block.up_per_expert[e as usize]);
            }
            let mut outs: Vec<&mut [f32]> = gate[j * d_ff..(j + n) * d_ff]
                .chunks_mut(d_ff)
                .zip(up[j * d_ff..(j + n) * d_ff].chunks_mut(d_ff))
                .flat_map(|(g, u)| [g, u])
                .collect();
            if !k::matvec_tensors_multi(&ws, x, &mut outs, &vec![d_ff; 2 * n], d_model) {
                for (w, o) in ws.iter().zip(outs.iter_mut()) {
                    k::matvec_tensor(w, x, o, d_ff, d_model);
                }
            }
            j += n;
        }
        k::silu_mul_f32(gate, up, act);
        // The downs, each over its own expert's activation, up to eight a call.
        let mut j = 0;
        while j < top_k {
            let n = (top_k - j).min(8);
            let ws: Vec<&Tensor> = ids[j..j + n]
                .iter()
                .map(|&e| &block.down_per_expert[e as usize])
                .collect();
            let xs: Vec<&[f32]> = act[j * d_ff..(j + n) * d_ff].chunks(d_ff).collect();
            let xi: Vec<usize> = (0..n).collect();
            let mut outs: Vec<&mut [f32]> = down[j * d_model..(j + n) * d_model]
                .chunks_mut(d_model)
                .collect();
            if !k::matvec_tensors_multi_x(&ws, &xs, &xi, &mut outs, &vec![d_model; n], d_ff) {
                for ((w, a), o) in ws.iter().zip(&xs).zip(outs.iter_mut()) {
                    k::matvec_tensor(w, a, o, d_model, d_ff);
                }
            }
            j += n;
        }
        // y = Σ wts[j] · down_j, in pick order (as the one-down-at-a-time loop summed).
        y.fill(0.0);
        for (w, d) in wts.iter().zip(down.chunks(d_model)) {
            for (o, v) in y.iter_mut().zip(d) {
                *o += w * v;
            }
        }
    });
    true
}

/// Whether a batched prefill takes [`moe_ffn_chunk_into`] for `block`: the experts
/// are host tensors the batched dispatch can upload (not promoted into the VRAM
/// tier, whose grouped device path is per token; not EP-owned), and neither layer
/// streaming nor the disk-spill redirect (both per-expert, per-token) is armed.
/// `RUSTLLAMA_MOE_PREFILL_GROUPED=0` keeps the per-token loop.
pub fn moe_chunk_prefill_applies(block: &LlamaMoeBlockWeights) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON
        .get_or_init(|| std::env::var("RUSTLLAMA_MOE_PREFILL_GROUPED").map_or(true, |v| v != "0"));
    on && !crate::accel::multi_gpu_mode_is_expert()
        && crate::accel::stream_window() == 0
        && !crate::accel::moe_spill_enabled()
        && block.gate_per_expert.first().map_or(false, |t| {
            t.storage.residency() == rustllama_tensor::DeviceBackend::Cpu
        })
}

thread_local! {
    /// Scratch for the CPU branch of the split-exec path. Lives in
    /// the *executing* thread's TLS (a rayon worker), so repeated
    /// layer calls reuse the same heap storage without contending
    /// with the engine thread's `ForwardScratch`.
    static SPLIT_CPU_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
    /// Engine-thread-side accumulator handed to the CPU branch; taken
    /// out (mem::take) for the duration of the join so the borrow can
    /// cross into the spawned closure.
    static SPLIT_CPU_OUT: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// q★-style CPU/GPU co-execution over the routed-expert loop
/// (FreeToken's bandwidth-adaptive execution, tuner-resolved): the
/// first `⌈K·split‰⌉` picks dispatch through the (GPU-eligible)
/// matvec helpers on the calling engine thread while the remaining
/// picks run pure-CPU kernels on a rayon worker concurrently. Each
/// branch accumulates into its own buffer and the buffers combine in
/// a fixed order, so the result is deterministic regardless of thread
/// timing (both branches preserve pick order; only the final add is
/// reordered vs. the serial loop — same fp-tolerance class as the
/// batched prefill paths).
///
/// Callers gate on: split > 0, ≥2 picks, experts not forced to CPU,
/// and the current layer being GPU-active — otherwise the serial loop
/// is strictly better (no join overhead).
#[allow(clippy::too_many_arguments)]
fn moe_ffn_routed_split_exec(
    hidden: &[f32],
    gate_per_expert: &[Tensor],
    up_per_expert: &[Tensor],
    down_per_expert: &[Tensor],
    picks: &[(usize, f32)],
    d_model: usize,
    d_ff: usize,
    out: &mut [f32],
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    ff_buf: &mut [f32],
    down_buf: &mut [f32],
    split_permille: u32,
) {
    debug_assert!(picks.len() >= 2);
    let n_gpu = ((picks.len() as u32 * split_permille + 500) / 1000)
        .clamp(1, picks.len() as u32 - 1) as usize;
    let (gpu_picks, cpu_picks) = picks.split_at(n_gpu);

    let mut cpu_out = SPLIT_CPU_OUT.with(|c| std::mem::take(&mut *c.borrow_mut()));
    cpu_out.clear();
    cpu_out.resize(d_model, 0.0);

    // `join(a, b)`: `a` is guaranteed to run on the calling thread —
    // that's the GPU branch, which needs this thread's SYCL stream
    // TLS. `b` (the CPU branch) is stolen by a pool worker; its
    // kernels never consult dispatch TLS, so any thread is fine.
    rayon::join(
        || {
            for (expert_idx, weight) in gpu_picks.iter() {
                let w_gate_e = &gate_per_expert[*expert_idx];
                let w_up_e = &up_per_expert[*expert_idx];
                let w_down_e = &down_per_expert[*expert_idx];
                let pin = crate::accel::expert_pin_touch(*expert_idx, w_gate_e, w_up_e, w_down_e);
                crate::llama_arch::matvec_tensor_gate_up_fused_dispatch(
                    w_gate_e, w_up_e, hidden, gate_buf, up_buf, d_ff, d_model,
                );
                k::silu_mul_f32(gate_buf, up_buf, ff_buf);
                crate::llama_arch::matvec_tensor_dispatch(
                    w_down_e, ff_buf, down_buf, d_model, d_ff,
                );
                for j in 0..d_model {
                    out[j] += weight * down_buf[j];
                }
                crate::accel::expert_pin_release(pin);
            }
        },
        || {
            SPLIT_CPU_SCRATCH.with(|cell| {
                let mut s = cell.borrow_mut();
                let (gate_s, up_s, ff_s, down_s) = &mut *s;
                gate_s.resize(d_ff, 0.0);
                up_s.resize(d_ff, 0.0);
                ff_s.resize(d_ff, 0.0);
                down_s.resize(d_model, 0.0);
                for (expert_idx, weight) in cpu_picks.iter() {
                    let w_gate_e = &gate_per_expert[*expert_idx];
                    let w_up_e = &up_per_expert[*expert_idx];
                    let w_down_e = &down_per_expert[*expert_idx];
                    let pin =
                        crate::accel::expert_pin_touch(*expert_idx, w_gate_e, w_up_e, w_down_e);
                    // Direct CPU kernels — no dispatch, so this branch
                    // is device-deterministic on any thread. Pinned to
                    // the fully-serial variants: this closure already
                    // occupies a rayon worker, and stealing more pool
                    // threads here would oversubscribe against the
                    // concurrent GPU branch.
                    k::matvec_tensor_serial(w_gate_e, hidden, gate_s, d_ff, d_model);
                    k::matvec_tensor_serial(w_up_e, hidden, up_s, d_ff, d_model);
                    k::silu_mul_f32(gate_s, up_s, ff_s);
                    k::matvec_tensor_serial(w_down_e, ff_s, down_s, d_model, d_ff);
                    for j in 0..d_model {
                        cpu_out[j] += weight * down_s[j];
                    }
                    crate::accel::expert_pin_release(pin);
                }
            });
        },
    );

    for j in 0..d_model {
        out[j] += cpu_out[j];
    }
    SPLIT_CPU_OUT.with(|c| *c.borrow_mut() = cpu_out);
}

/// Carve a per-expert view out of a 3D MoE expert tensor.
///
/// Real-world MoE GGUFs store the per-expert weights as a single
/// 3D tensor with dims `[d_in, d_out, n_experts]` (GGUF column-
/// major, so the rightmost dim varies fastest in memory). Expert
/// `e` occupies the byte range computed from
/// [`Dtype::byte_size`] applied to `d_out * d_in` — which handles
/// both flat dtypes (F16/F32/BF16: simple multiplication) AND
/// block-quantized formats (Q4_K_M: `(d_out*d_in/256) * 144`,
/// IQ4_XS: `(d_out*d_in/256) * 136`, etc.). The expert slice
/// forms a row-major `[d_out, d_in]` matrix that
/// `matvec_tensor_dispatch` consumes via the appropriate per-
/// dtype kernel.
///
/// Storage is shared with the parent via [`Storage::slice`] — no
/// byte copy, just an Arc clone + offset. The returned `Tensor`
/// keeps the parent Arc alive through the slice variant.
///
/// Panics if `d_out * d_in` isn't aligned to the dtype's block
/// size (real GGUFs always are; the panic surfaces a configuration
/// error rather than letting the slice produce garbage).
pub fn expert_view(big: &Tensor, expert_idx: usize, d_out: usize, d_in: usize) -> Tensor {
    // byte_size handles all supported dtypes (F16/F32/BF16 +
    // every Raw quant variant). Per-expert byte count = byte
    // count for one `[d_out, d_in]` matrix of this dtype.
    let bytes_per_expert = big.dtype.byte_size((d_out * d_in) as u64) as usize;
    let offset = expert_idx * bytes_per_expert;
    Tensor {
        device: big.device.clone(),
        dtype: big.dtype,
        shape: vec![d_out as u64, d_in as u64],
        strides: vec![d_in as i64, 1],
        storage: big.storage.slice(offset, bytes_per_expert),
        name: format!("{}.e{expert_idx}", big.name),
        // The carved per-expert matrix is physical row-major `[out, in]`.
        dim_order: rustllama_tensor::DimOrder::RowMajor,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    use rustllama_tensor::{Device, DimOrder, Dtype, Storage as TStorage};

    /// Best first, ties to the lower index, a NaN never picked over a number, -0 = +0.
    #[test]
    fn top_k_ranks_like_the_device_routers() {
        assert_eq!(top_k_desc(&[1.0, 3.0, 3.0, 2.0, 0.0], 3), vec![1, 2, 3]);
        assert_eq!(top_k_desc(&[f32::NAN, 0.5, f32::NAN, 0.25], 2), vec![1, 3]);
        assert_eq!(top_k_desc(&[f32::NAN, f32::NEG_INFINITY], 1), vec![0]);
        assert_eq!(top_k_desc(&[0.0, -0.0], 2), vec![0, 1]);
        assert_eq!(top_k_desc(&[-0.0, 0.0], 1), vec![0]);
        assert_eq!(top_k_desc(&[2.0, 1.0], 5), vec![0, 1]);
        assert!(top_k_desc(&[2.0, 1.0], 0).is_empty());
        assert_eq!(top_k_ascending(&[5.0, 1.0, 5.0, 5.0], 2), vec![0, 2]);
        // A select + sort of k is the full sort's prefix.
        let s: Vec<f32> = (0..97).map(|i| ((i * 37) % 11) as f32 * 0.5).collect();
        let mut full: Vec<usize> = (0..s.len()).collect();
        full.sort_by(|&a, &b| rank_desc(s[a], a, s[b], b));
        for k in [1, 8, 11, 50, 97] {
            assert_eq!(top_k_desc(&s, k), full[..k].to_vec());
        }
    }

    /// q★ split-exec parity: the concurrent CPU/GPU-partitioned loop
    /// must match the serial routed loop within fp-association
    /// tolerance (the two branches accumulate separately, so the
    /// final add re-associates the sum — same class of difference as
    /// the batched prefill paths). Calls the helper directly with an
    /// explicit split so no process-global knob is touched (tests run
    /// in parallel).
    #[test]
    fn split_exec_matches_serial_routed_loop() {
        let d_model = 8usize;
        let d_ff = 4usize;
        let n_experts = 3usize;
        // Distinct per-expert weights: expert e's matrix entry (r, c)
        // = small deterministic value varying by (e, r, c).
        let mk = |e: usize, rows: usize, cols: usize, tag: &str| {
            let vals: Vec<f32> = (0..rows * cols)
                .map(|i| ((e * 31 + i * 7) % 13) as f32 * 0.05 - 0.3)
                .collect();
            tensor_f16_from_rowmajor(&vals, rows, cols, &format!("{tag}.e{e}"))
        };
        let gates: Vec<Tensor> = (0..n_experts).map(|e| mk(e, d_ff, d_model, "g")).collect();
        let ups: Vec<Tensor> = (0..n_experts).map(|e| mk(e, d_ff, d_model, "u")).collect();
        let downs: Vec<Tensor> = (0..n_experts).map(|e| mk(e, d_model, d_ff, "d")).collect();
        let hidden: Vec<f32> = (0..d_model).map(|i| (i as f32 * 0.17) - 0.5).collect();
        let picks: Vec<(usize, f32)> = vec![(0, 0.5), (1, 0.3), (2, 0.2)];

        // Serial reference with direct CPU kernels.
        let mut expect = vec![0.0f32; d_model];
        let mut g = vec![0.0f32; d_ff];
        let mut u = vec![0.0f32; d_ff];
        let mut f = vec![0.0f32; d_ff];
        let mut d = vec![0.0f32; d_model];
        for (e, w) in &picks {
            k::matvec_tensor(&gates[*e], &hidden, &mut g, d_ff, d_model);
            k::matvec_tensor(&ups[*e], &hidden, &mut u, d_ff, d_model);
            k::silu_mul_f32(&g, &u, &mut f);
            k::matvec_tensor(&downs[*e], &f, &mut d, d_model, d_ff);
            for j in 0..d_model {
                expect[j] += w * d[j];
            }
        }

        // Split path: 334‰ of 3 picks → 1 pick on the "GPU" branch
        // (which falls back to the same CPU kernels here), 2 on the
        // CPU branch.
        let mut out = vec![0.0f32; d_model];
        let mut gate_buf = vec![0.0f32; d_ff];
        let mut up_buf = vec![0.0f32; d_ff];
        let mut ff_buf = vec![0.0f32; d_ff];
        let mut down_buf = vec![0.0f32; d_model];
        moe_ffn_routed_split_exec(
            &hidden,
            &gates,
            &ups,
            &downs,
            &picks,
            d_model,
            d_ff,
            &mut out,
            &mut gate_buf,
            &mut up_buf,
            &mut ff_buf,
            &mut down_buf,
            334,
        );

        for j in 0..d_model {
            assert!(
                (out[j] - expect[j]).abs() <= 1e-4 * (1.0 + expect[j].abs()),
                "lane {j}: split {} vs serial {}",
                out[j],
                expect[j]
            );
        }
    }

    /// Grouped-expert chunk FFN parity: `moe_ffn_chunk_into_parts`
    /// must match `n_tokens` sequential `moe_ffn_one_into_parts`
    /// calls within fp-association tolerance (same kernels; only the
    /// per-token accumulation order over experts changes). Exercises
    /// routing, grouping, the batched dispatch fallback, shared
    /// expert, and the sigmoid shared-router gate.
    #[test]
    fn chunk_ffn_matches_per_token_loop() {
        let d_model = 8usize;
        let d_ff = 4usize;
        let n_experts = 4usize;
        let top_k = 2usize;
        let n_tokens = 5usize;
        let mk = |e: usize, rows: usize, cols: usize, tag: &str| {
            let vals: Vec<f32> = (0..rows * cols)
                .map(|i| ((e * 17 + i * 5) % 11) as f32 * 0.07 - 0.35)
                .collect();
            tensor_f16_from_rowmajor(&vals, rows, cols, &format!("{tag}.e{e}"))
        };
        let router_vals: Vec<f32> = (0..n_experts * d_model)
            .map(|i| ((i * 13) % 7) as f32 * 0.11 - 0.3)
            .collect();
        let router = tensor_f16_from_rowmajor(&router_vals, n_experts, d_model, "router");
        let gates: Vec<Tensor> = (0..n_experts).map(|e| mk(e, d_ff, d_model, "g")).collect();
        let ups: Vec<Tensor> = (0..n_experts).map(|e| mk(e, d_ff, d_model, "u")).collect();
        let downs: Vec<Tensor> = (0..n_experts).map(|e| mk(e, d_model, d_ff, "d")).collect();
        let sh_gate = mk(9, d_ff, d_model, "shg");
        let sh_up = mk(10, d_ff, d_model, "shu");
        let sh_down = mk(11, d_model, d_ff, "shd");
        let sh_router = tensor_f16_from_rowmajor(
            &(0..d_model)
                .map(|i| (i as f32) * 0.03 - 0.1)
                .collect::<Vec<_>>(),
            1,
            d_model,
            "shr",
        );

        let hidden_rows: Vec<f32> = (0..n_tokens * d_model)
            .map(|i| ((i * 23) % 19) as f32 * 0.04 - 0.35)
            .collect();

        // Serial reference: per-token moe_ffn_one_into_parts.
        let mut expect = vec![0.0f32; n_tokens * d_model];
        let mut out = vec![0.0f32; d_model];
        let mut gate_buf = vec![0.0f32; d_ff];
        let mut up_buf = vec![0.0f32; d_ff];
        let mut ff_buf = vec![0.0f32; d_ff];
        let mut down_buf = vec![0.0f32; d_model];
        let mut logits = vec![0.0f32; n_experts];
        let mut picks: Vec<(usize, f32)> = Vec::with_capacity(top_k);
        for t in 0..n_tokens {
            moe_ffn_one_into_parts(
                &hidden_rows[t * d_model..(t + 1) * d_model],
                &router,
                &RouterSpec::default(),
                None, // exp_probs_b: no routed bias in this fixture
                &gates,
                &ups,
                &downs,
                Some(&sh_gate),
                Some(&sh_up),
                Some(&sh_down),
                Some(&sh_router),
                d_model,
                d_ff,
                n_experts,
                top_k,
                &mut out,
                &mut gate_buf,
                &mut up_buf,
                &mut ff_buf,
                &mut down_buf,
                &mut logits,
                &mut picks,
            );
            expect[t * d_model..(t + 1) * d_model].copy_from_slice(&out);
        }

        // Chunked path.
        let mut got = vec![0.0f32; n_tokens * d_model];
        moe_ffn_chunk_into_parts(
            &hidden_rows,
            n_tokens,
            &router,
            &RouterSpec::default(),
            None,
            &gates,
            &ups,
            &downs,
            Some(&sh_gate),
            Some(&sh_up),
            Some(&sh_down),
            Some(&sh_router),
            d_model,
            d_ff,
            n_experts,
            top_k,
            &mut got,
        );

        for i in 0..n_tokens * d_model {
            assert!(
                (got[i] - expect[i]).abs() <= 1e-4 * (1.0 + expect[i].abs()),
                "elem {i}: chunk {} vs serial {}",
                got[i],
                expect[i]
            );
        }
    }

    /// The split's GPU-set sizing clamps to leave at least one pick
    /// on each branch for every legal permille value.
    #[test]
    fn split_exec_gpu_set_sizing_clamps() {
        for (len, split, expect_gpu) in [
            (2usize, 1u32, 1usize), // rounds to 0 → clamped up
            (2, 999, 1),            // rounds to 2 → clamped down
            (8, 250, 2),
            (8, 500, 4),
            (3, 334, 1),
        ] {
            let n_gpu = ((len as u32 * split + 500) / 1000).clamp(1, len as u32 - 1) as usize;
            assert_eq!(n_gpu, expect_gpu, "len={len} split={split}");
        }
    }

    /// Build a small F16 `[m, k]` Tensor from explicit row-major f32 values.
    fn tensor_f16_from_rowmajor(values: &[f32], m: usize, k: usize, name: &str) -> Tensor {
        assert_eq!(values.len(), m * k);
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for v in values {
            bytes.extend_from_slice(&f16::from_f32(*v).to_le_bytes());
        }
        Tensor {
            device: Device::Cpu,
            dtype: Dtype::F16,
            shape: vec![m as u64, k as u64],
            strides: vec![k as i64, 1],
            storage: TStorage::CpuOwned(bytes.into()),
            name: name.into(),
            // Built from explicit row-major `[out=m, in=k]` values.
            dim_order: DimOrder::RowMajor,
        }
    }

    // ----- route_topk -----------------------------------------------------

    #[test]
    fn route_topk_uniform_logits_yields_uniform_weights() {
        // 4 experts, router is all-zeros → all logits = 0 → softmax = 0.25
        // each → top-2 renormalize → 0.5 each.
        let router = tensor_f16_from_rowmajor(&vec![0.0; 4 * 3], 4, 3, "router");
        let hidden = vec![1.0, 2.0, 3.0];
        let routed = route_topk(&hidden, &router, 4, 2);
        assert_eq!(routed.picks.len(), 2);
        for (_, w) in &routed.picks {
            assert!(
                (*w - 0.5).abs() < 1e-2,
                "uniform → 0.5 each after renorm, got {w}"
            );
        }
        // Sum to 1.0.
        let sum: f32 = routed.picks.iter().map(|(_, w)| *w).sum();
        assert!((sum - 1.0).abs() < 1e-4, "top-K weights must sum to 1.0");
    }

    #[test]
    fn route_topk_picks_highest_router_logit_expert_first() {
        // Build a router where expert 2 has all-1.0 weights, others
        // are all-0.0. With hidden = [1, 1, 1] → logits = [0, 0, 3, 0].
        // softmax → expert 2 dominates → picked first.
        let mut router_vals = vec![0.0f32; 4 * 3];
        for j in 0..3 {
            router_vals[2 * 3 + j] = 1.0;
        }
        let router = tensor_f16_from_rowmajor(&router_vals, 4, 3, "router");
        let hidden = vec![1.0, 1.0, 1.0];
        let routed = route_topk(&hidden, &router, 4, 2);
        assert_eq!(routed.picks[0].0, 2, "highest-logit expert picked first");
        // First pick's weight must be the larger of the two.
        assert!(
            routed.picks[0].1 > routed.picks[1].1,
            "ordering must be descending"
        );
    }

    #[test]
    fn route_topk_top1_yields_single_weight_one() {
        let router = tensor_f16_from_rowmajor(&vec![0.0; 4 * 3], 4, 3, "router");
        let hidden = vec![1.0, 2.0, 3.0];
        let routed = route_topk(&hidden, &router, 4, 1);
        assert_eq!(routed.picks.len(), 1);
        assert!(
            (routed.picks[0].1 - 1.0).abs() < 1e-4,
            "top-1 renormalizes to 1.0"
        );
    }

    #[test]
    fn route_topk_full_k_equals_full_softmax() {
        // top_k = n_experts → the renormalized weights equal the
        // original softmax probabilities.
        let mut router_vals = vec![0.0f32; 3 * 2];
        router_vals[1 * 2] = 1.0; // expert 1 gets a boost
        let router = tensor_f16_from_rowmajor(&router_vals, 3, 2, "router");
        let hidden = vec![1.0, 1.0];
        let routed = route_topk(&hidden, &router, 3, 3);
        assert_eq!(routed.picks.len(), 3);
        let sum: f32 = routed.picks.iter().map(|(_, w)| *w).sum();
        assert!((sum - 1.0).abs() < 1e-4);
    }

    // ----- D4+M4: RouterSpec-driven routing -------------------------------

    /// n×n identity router so `logits == hidden` exactly (1.0/0.0 are
    /// exact in f16), letting tests feed logits directly as `hidden`.
    fn identity_router(n: usize) -> Tensor {
        let mut vals = vec![0.0f32; n * n];
        for i in 0..n {
            vals[i * n + i] = 1.0;
        }
        tensor_f16_from_rowmajor(&vals, n, n, "router_id")
    }

    fn run_spec(
        logits: &[f32],
        top_k: usize,
        spec: &RouterSpec,
        bias: Option<&[f32]>,
    ) -> Vec<(usize, f32)> {
        let n = logits.len();
        let router = identity_router(n);
        let mut el = vec![0.0f32; n];
        let mut picks = Vec::with_capacity(top_k);
        route_topk_into_spec(logits, &router, n, top_k, spec, bias, &mut el, &mut picks);
        picks
    }

    #[test]
    fn spec_default_is_byte_identical_to_route_topk() {
        // The default RouterSpec must reproduce `route_topk_into` exactly.
        let logits = vec![1.0, 3.0, 2.0, 0.0];
        let router = identity_router(4);
        let mut el_a = vec![0.0f32; 4];
        let mut picks_a = Vec::new();
        route_topk_into(&logits, &router, 4, 2, &mut el_a, &mut picks_a);
        let picks_b = run_spec(&logits, 2, &RouterSpec::default(), None);
        assert_eq!(picks_a, picks_b, "default spec == route_topk_into");
    }

    #[test]
    fn spec_no_renorm_keeps_raw_softmax_weights() {
        // qwen2moe: norm_topk=false → the top-K weights stay the raw
        // softmax probabilities (they do NOT sum to 1).
        let logits = vec![1.0, 3.0, 2.0, 0.0];
        let spec = RouterSpec {
            norm_topk: false,
            ..Default::default()
        };
        let picks = run_spec(&logits, 2, &spec, None);
        // softmax([1,3,2,0]) ≈ [0.0871, 0.6439, 0.2369, 0.0321]; top-2 = 1,2.
        assert_eq!(picks[0].0, 1);
        assert_eq!(picks[1].0, 2);
        assert!(
            (picks[0].1 - 0.6439).abs() < 1e-3,
            "raw prob, got {}",
            picks[0].1
        );
        assert!(
            (picks[1].1 - 0.2369).abs() < 1e-3,
            "raw prob, got {}",
            picks[1].1
        );
        let sum: f32 = picks.iter().map(|(_, w)| *w).sum();
        assert!((sum - 0.8808).abs() < 1e-3, "no-renorm sum < 1, got {sum}");
    }

    #[test]
    fn spec_sigmoid_gating_uses_sigmoid_scores() {
        // DeepSeek-V3: sigmoid gating, per-expert, no cross-expert norm.
        let logits = vec![1.0, 3.0, 2.0, 0.0];
        let spec = RouterSpec {
            gating: GatingFunc::Sigmoid,
            norm_topk: false,
            ..Default::default()
        };
        let picks = run_spec(&logits, 2, &spec, None);
        // sigmoid ≈ [0.7311, 0.9526, 0.8808, 0.5]; top-2 = 1, 2.
        assert_eq!(picks[0].0, 1);
        assert_eq!(picks[1].0, 2);
        assert!(
            (picks[0].1 - 0.9526).abs() < 1e-3,
            "sigmoid weight, got {}",
            picks[0].1
        );
        assert!(
            (picks[1].1 - 0.8808).abs() < 1e-3,
            "sigmoid weight, got {}",
            picks[1].1
        );
    }

    #[test]
    fn spec_weights_scale_multiplies_final_weights() {
        // routed_scaling_factor: renormalized weights × 2.5 → sum 2.5.
        let logits = vec![1.0, 3.0, 2.0, 0.0];
        let spec = RouterSpec {
            weights_scale: 2.5,
            ..Default::default()
        };
        let picks = run_spec(&logits, 2, &spec, None);
        let sum: f32 = picks.iter().map(|(_, w)| *w).sum();
        assert!((sum - 2.5).abs() < 1e-3, "sum == weights_scale, got {sum}");
        // w0 = (0.6439/0.8808) * 2.5 ≈ 1.8276.
        assert!(
            (picks[0].1 - 1.8276).abs() < 2e-3,
            "scaled weight, got {}",
            picks[0].1
        );
    }

    #[test]
    fn spec_routed_bias_shifts_selection_not_weight() {
        // Bias picks a DIFFERENT expert than the raw scores would, but the
        // stored weight is the UN-biased routing score.
        let logits = vec![0.0, 1.0, 0.0, 0.0];
        // Without bias, top-1 would be expert 1 (highest logit). The bias
        // on expert 0 flips the selection to expert 0.
        let bias = vec![10.0, 0.0, 0.0, 0.0];
        let spec = RouterSpec {
            norm_topk: false,
            ..Default::default()
        };
        let picks = run_spec(&logits, 1, &spec, Some(&bias));
        // softmax([0,1,0,0]) ≈ [0.1749, 0.4753, 0.1749, 0.1749].
        assert_eq!(picks[0].0, 0, "bias flips the selection to expert 0");
        assert!(
            (picks[0].1 - 0.1749).abs() < 1e-3,
            "weight is expert 0's own score (not 10.17, not 0.4753), got {}",
            picks[0].1
        );
    }

    /// M1-tail ANCHOR: the routed selection bias (`exp_probs_b`) is now
    /// threaded through `moe_ffn_one_into_parts` — the FFN helper the MLA
    /// (DeepSeek-V3) forward calls. With an identity router (logits ==
    /// hidden), a hand-picked bias flips which expert is SELECTED (and thus
    /// which expert's FFN output lands in `out`), while the stored routing
    /// WEIGHT stays each selected expert's own UN-biased softmax score.
    /// `None` reproduces the pre-tail selection exactly (V2-Lite / qwen35moe).
    #[test]
    fn parts_exp_probs_b_shifts_selection_not_weight() {
        let n_experts = 4usize;
        let d_model = 4usize; // == n_experts for the identity router
        let d_ff = 2usize;
        let top_k = 1usize;
        // Distinct per-expert weights so a different pick ⇒ a different `out`.
        let mk = |e: usize, rows: usize, cols: usize, tag: &str| {
            let vals: Vec<f32> = (0..rows * cols)
                .map(|i| ((e * 31 + i * 7) % 13) as f32 * 0.05 - 0.3)
                .collect();
            tensor_f16_from_rowmajor(&vals, rows, cols, &format!("{tag}.e{e}"))
        };
        let router = identity_router(n_experts);
        let gates: Vec<Tensor> = (0..n_experts).map(|e| mk(e, d_ff, d_model, "g")).collect();
        let ups: Vec<Tensor> = (0..n_experts).map(|e| mk(e, d_ff, d_model, "u")).collect();
        let downs: Vec<Tensor> = (0..n_experts).map(|e| mk(e, d_model, d_ff, "d")).collect();
        // logits == hidden (identity router). Raw top-1 = expert 1 (score 2).
        let hidden = vec![0.0f32, 2.0, 0.0, 1.0];
        // Raw-softmax weights (norm_topk=false) so the stored weight is the
        // expert's own score, not a renormalized 1.0.
        let spec = RouterSpec {
            norm_topk: false,
            ..Default::default()
        };

        let run = |bias: Option<&[f32]>| -> (Vec<(usize, f32)>, Vec<f32>) {
            let mut out = vec![0.0f32; d_model];
            let mut gate_buf = vec![0.0f32; d_ff];
            let mut up_buf = vec![0.0f32; d_ff];
            let mut ff_buf = vec![0.0f32; d_ff];
            let mut down_buf = vec![0.0f32; d_model];
            let mut el = vec![0.0f32; n_experts];
            let mut picks: Vec<(usize, f32)> = Vec::with_capacity(top_k);
            moe_ffn_one_into_parts(
                &hidden,
                &router,
                &spec,
                bias,
                &gates,
                &ups,
                &downs,
                None,
                None,
                None,
                None,
                d_model,
                d_ff,
                n_experts,
                top_k,
                &mut out,
                &mut gate_buf,
                &mut up_buf,
                &mut ff_buf,
                &mut down_buf,
                &mut el,
                &mut picks,
            );
            (picks, out)
        };

        // softmax([0,2,0,1]) ≈ [0.0826, 0.6104, 0.0826, 0.2245].
        let (picks_none, out_none) = run(None);
        assert_eq!(picks_none[0].0, 1, "no bias ⇒ raw top-1 is expert 1");
        assert!(
            (picks_none[0].1 - 0.6104).abs() < 1e-3,
            "no bias ⇒ expert 1's own softmax weight, got {}",
            picks_none[0].1
        );

        // A large bias on expert 3 flips the SELECTION to expert 3.
        let bias = [0.0f32, 0.0, 0.0, 10.0];
        let (picks_biased, out_biased) = run(Some(&bias));
        assert_eq!(
            picks_biased[0].0, 3,
            "exp_probs_b must flip selection to expert 3"
        );
        // ...but the stored weight is expert 3's UN-biased score (0.2245),
        // NOT softmax of the biased score (which would be ~1.0).
        assert!(
            (picks_biased[0].1 - 0.2245).abs() < 1e-3,
            "weight is the un-biased score of the selected expert, got {}",
            picks_biased[0].1
        );
        // A different expert ran ⇒ a different FFN output.
        let max_diff = out_none
            .iter()
            .zip(out_biased.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "biased selection must change the FFN output, max|Δ|={max_diff}"
        );
    }

    #[test]
    fn spec_group_limited_topk_excludes_unselected_groups() {
        // DeepSeek-V3 group routing: 2 groups {0,1},{2,3}, keep 1 group.
        // Group score = sum of the group's top-2 selection scores.
        let logits = vec![0.0, 2.0, 3.0, 1.0];
        let spec = RouterSpec {
            norm_topk: false,
            n_group: 2,
            topk_group: 1,
            ..Default::default()
        };
        let picks = run_spec(&logits, 2, &spec, None);
        // softmax ≈ [0.0321, 0.2369, 0.6439, 0.0871].
        // group0 top-2 sum ≈ 0.2690; group1 top-2 sum ≈ 0.7310 → keep g1.
        // top-2 within {2,3} → experts 2 then 3. Expert 1 (score 0.2369 >
        // expert 3's 0.0871) is EXCLUDED because its group lost.
        let idxs: Vec<usize> = picks.iter().map(|p| p.0).collect();
        assert_eq!(idxs, vec![2, 3], "only the kept group's experts selected");
        assert!(
            !idxs.contains(&1),
            "a higher-score expert in a dropped group is excluded"
        );
    }

    // ----- expert_view ----------------------------------------------------

    #[test]
    fn expert_view_q4k_uses_block_geometry_for_offset() {
        // Q4_K_M is the most common Mixtral quant. Per-expert byte
        // count = (d_out * d_in / 256) * 144. Construct a fake
        // [n_experts=2, d_out=8, d_in=256] tensor (so each expert
        // is 8*256/256 * 144 = 8 * 144 = 1152 bytes) and verify
        // expert 0 / expert 1 slices land at the correct offsets.
        let n_experts = 2usize;
        let d_out = 8usize;
        let d_in = 256usize;
        let bytes_per_expert = Dtype::Q4_KRaw.byte_size((d_out * d_in) as u64) as usize;
        assert_eq!(bytes_per_expert, 1152);

        // Build bytes where expert 0's first byte is 0x42, expert
        // 1's first byte is 0x99 — lets us pin the slice math by
        // checking the first byte of each view.
        let total = n_experts * bytes_per_expert;
        let mut bytes = vec![0u8; total];
        bytes[0] = 0x42;
        bytes[bytes_per_expert] = 0x99;
        let big = Tensor {
            device: Device::Cpu,
            dtype: Dtype::Q4_KRaw,
            shape: vec![d_in as u64, d_out as u64, n_experts as u64],
            strides: vec![(d_out * d_in) as i64, d_in as i64, 1],
            storage: TStorage::CpuOwned(bytes.into()),
            name: "q4k_exps".into(),
            // 3-D GGUF-order stack; expert_view re-tags each slice RowMajor.
            dim_order: DimOrder::GgmlNe,
        };

        let e0 = expert_view(&big, 0, d_out, d_in);
        assert_eq!(e0.dtype, Dtype::Q4_KRaw);
        assert_eq!(e0.shape, vec![d_out as u64, d_in as u64]);
        assert_eq!(e0.storage.len_bytes(), bytes_per_expert);
        assert_eq!(e0.storage.as_bytes()[0], 0x42);

        let e1 = expert_view(&big, 1, d_out, d_in);
        assert_eq!(e1.storage.len_bytes(), bytes_per_expert);
        assert_eq!(e1.storage.as_bytes()[0], 0x99);
    }

    #[test]
    fn expert_view_iq4_xs_uses_block_geometry_for_offset() {
        // IQ4_XS: 256-element block, 136 bytes per block. A
        // [4 experts, 4 out, 256 in] tensor has bytes_per_expert =
        // (4*256/256) * 136 = 4*136 = 544.
        let n_experts = 4usize;
        let d_out = 4usize;
        let d_in = 256usize;
        let bytes_per_expert = Dtype::IQ4_XSRaw.byte_size((d_out * d_in) as u64) as usize;
        assert_eq!(bytes_per_expert, 544);
        let mut bytes = vec![0u8; n_experts * bytes_per_expert];
        for (e, marker) in [(0, 0x11u8), (1, 0x22), (2, 0x33), (3, 0x44)] {
            bytes[e * bytes_per_expert] = marker;
        }
        let big = Tensor {
            device: Device::Cpu,
            dtype: Dtype::IQ4_XSRaw,
            shape: vec![d_in as u64, d_out as u64, n_experts as u64],
            strides: vec![(d_out * d_in) as i64, d_in as i64, 1],
            storage: TStorage::CpuOwned(bytes.into()),
            name: "iq4xs_exps".into(),
            dim_order: DimOrder::GgmlNe,
        };
        for (e, marker) in [(0, 0x11u8), (1, 0x22), (2, 0x33), (3, 0x44)] {
            let v = expert_view(&big, e, d_out, d_in);
            assert_eq!(
                v.storage.as_bytes()[0],
                marker,
                "expert {e} sliced to wrong offset"
            );
        }
    }

    #[test]
    fn expert_view_slices_correct_bytes() {
        // 3D tensor with 2 experts × 2×2 each. Bytes:
        //   expert 0: [a, b, c, d]
        //   expert 1: [e, f, g, h]
        let vals = vec![
            1.0, 2.0, 3.0, 4.0, // expert 0
            5.0, 6.0, 7.0, 8.0, // expert 1
        ];
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for v in &vals {
            bytes.extend_from_slice(&f16::from_f32(*v).to_le_bytes());
        }
        let big = Tensor {
            device: Device::Cpu,
            dtype: Dtype::F16,
            shape: vec![2, 2, 2],
            strides: vec![4, 2, 1],
            storage: TStorage::CpuOwned(bytes.into()),
            name: "exps".into(),
            dim_order: DimOrder::GgmlNe,
        };
        let e0 = expert_view(&big, 0, 2, 2);
        let e0_slice = e0.storage.cast_slice::<u8>();
        // First 8 bytes (4 × f16 = 8 bytes) match expert 0.
        let expected_0: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_le_bytes())
            .collect();
        assert_eq!(e0_slice, expected_0.as_slice());

        let e1 = expert_view(&big, 1, 2, 2);
        let e1_slice = e1.storage.cast_slice::<u8>();
        let expected_1: Vec<u8> = [5.0f32, 6.0, 7.0, 8.0]
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_le_bytes())
            .collect();
        assert_eq!(e1_slice, expected_1.as_slice());
    }

    // ----- moe_ffn_one ----------------------------------------------------

    /// Build a complete MoE block from explicit weight values. Per-
    /// expert FFNs are constructed by concatenating expert 0's bytes
    /// then expert 1's bytes (etc.) in the same layout as
    /// [`expert_view`] expects.
    fn build_synth_moe_block(
        d_model: usize,
        d_ff: usize,
        n_experts: usize,
        router_vals: Vec<f32>,
        gate_per_expert: Vec<Vec<f32>>,
        up_per_expert: Vec<Vec<f32>>,
        down_per_expert: Vec<Vec<f32>>,
    ) -> LlamaMoeBlockWeights {
        assert_eq!(router_vals.len(), n_experts * d_model);
        assert_eq!(gate_per_expert.len(), n_experts);
        assert_eq!(up_per_expert.len(), n_experts);
        assert_eq!(down_per_expert.len(), n_experts);

        // Concatenate per-expert F16 bytes for w_gate_exps:
        // expert 0 (d_ff × d_model) then expert 1, etc.
        let make_exps =
            |per_expert: &Vec<Vec<f32>>, d_out: usize, d_in: usize, name: &str| -> Tensor {
                let mut bytes = Vec::with_capacity(n_experts * d_out * d_in * 2);
                for e in per_expert {
                    assert_eq!(e.len(), d_out * d_in);
                    for v in e {
                        bytes.extend_from_slice(&f16::from_f32(*v).to_le_bytes());
                    }
                }
                Tensor {
                    device: Device::Cpu,
                    dtype: Dtype::F16,
                    shape: vec![d_in as u64, d_out as u64, n_experts as u64],
                    strides: vec![(d_out * d_in) as i64, d_in as i64, 1],
                    storage: TStorage::CpuOwned(bytes.into()),
                    name: name.into(),
                    // 3-D GGUF-order stack; sliced per-expert via expert_view.
                    dim_order: DimOrder::GgmlNe,
                }
            };

        // Construct with empty per-expert vecs first, then slice
        // them from the 3D parents — field initializers can't see
        // each other so this two-step is unavoidable. Mirrors the
        // load-time wiring in `LlamaWeights::from_gguf`.
        let mut block = LlamaMoeBlockWeights {
            attn_norm: vec![1.0; d_model],
            w_q: tensor_f16_from_rowmajor(&vec![0.0; d_model * d_model], d_model, d_model, "wq"),
            w_k: tensor_f16_from_rowmajor(&vec![0.0; d_model * d_model], d_model, d_model, "wk"),
            w_v: tensor_f16_from_rowmajor(&vec![0.0; d_model * d_model], d_model, d_model, "wv"),
            w_o: tensor_f16_from_rowmajor(&vec![0.0; d_model * d_model], d_model, d_model, "wo"),
            b_q: None,
            b_k: None,
            b_v: None,
            q_norm: None,
            k_norm: None,
            ffn_norm: vec![1.0; d_model],
            router: tensor_f16_from_rowmajor(&router_vals, n_experts, d_model, "router"),
            router_spec: RouterSpec::default(),
            exp_probs_b: None,
            w_gate_exps: make_exps(&gate_per_expert, d_ff, d_model, "gate_exps"),
            w_up_exps: make_exps(&up_per_expert, d_ff, d_model, "up_exps"),
            w_down_exps: make_exps(&down_per_expert, d_model, d_ff, "down_exps"),
            w_gate_shared: None,
            w_up_shared: None,
            w_down_shared: None,
            shared_router: None,
            gate_per_expert: Vec::new(),
            up_per_expert: Vec::new(),
            down_per_expert: Vec::new(),
        };
        block.gate_per_expert = (0..n_experts)
            .map(|e| crate::moe::expert_view(&block.w_gate_exps, e, d_ff, d_model))
            .collect();
        block.up_per_expert = (0..n_experts)
            .map(|e| crate::moe::expert_view(&block.w_up_exps, e, d_ff, d_model))
            .collect();
        block.down_per_expert = (0..n_experts)
            .map(|e| crate::moe::expert_view(&block.w_down_exps, e, d_model, d_ff))
            .collect();
        block
    }

    /// Reference implementation of one expert's SwiGLU FFN —
    /// gate @ h → silu → * up @ h → down @ . Matches the
    /// canonical Llama-family FFN.
    fn ref_swiglu(
        hidden: &[f32],
        gate: &[f32],
        up: &[f32],
        down: &[f32],
        d_model: usize,
        d_ff: usize,
    ) -> Vec<f32> {
        let mut gate_out = vec![0f32; d_ff];
        let mut up_out = vec![0f32; d_ff];
        for i in 0..d_ff {
            for j in 0..d_model {
                gate_out[i] += gate[i * d_model + j] * hidden[j];
                up_out[i] += up[i * d_model + j] * hidden[j];
            }
        }
        // SiLU: x * sigmoid(x) = x / (1 + e^-x)
        let mut ff = vec![0f32; d_ff];
        for i in 0..d_ff {
            let s = gate_out[i] / (1.0 + (-gate_out[i]).exp());
            ff[i] = s * up_out[i];
        }
        let mut out = vec![0f32; d_model];
        for i in 0..d_model {
            for j in 0..d_ff {
                out[i] += down[i * d_ff + j] * ff[j];
            }
        }
        out
    }

    #[test]
    fn moe_ffn_one_top1_matches_single_expert_reference() {
        // 2 experts, top-1. Build the router so expert 1 wins
        // decisively. moe_ffn_one's output should equal a direct
        // single-expert SwiGLU on expert 1's weights.
        let d_model = 4;
        let d_ff = 3;
        let n_experts = 2;
        // Router: expert 0 zeros, expert 1 large positive → expert 1 wins.
        let mut router_vals = vec![0f32; n_experts * d_model];
        for j in 0..d_model {
            router_vals[1 * d_model + j] = 5.0;
        }
        // Per-expert weights (small distinct values so we can spot drift).
        let gate0: Vec<f32> = (0..d_ff * d_model).map(|i| 0.01 * i as f32).collect();
        let gate1: Vec<f32> = (0..d_ff * d_model).map(|i| 0.02 * i as f32 + 0.1).collect();
        let up0: Vec<f32> = (0..d_ff * d_model).map(|i| 0.005 * i as f32).collect();
        let up1: Vec<f32> = (0..d_ff * d_model)
            .map(|i| 0.015 * i as f32 + 0.05)
            .collect();
        let down0: Vec<f32> = (0..d_model * d_ff).map(|i| 0.001 * i as f32).collect();
        let down1: Vec<f32> = (0..d_model * d_ff)
            .map(|i| 0.003 * i as f32 + 0.02)
            .collect();
        let block = build_synth_moe_block(
            d_model,
            d_ff,
            n_experts,
            router_vals,
            vec![gate0, gate1.clone()],
            vec![up0, up1.clone()],
            vec![down0, down1.clone()],
        );

        let hidden = vec![0.1, 0.2, 0.3, 0.4];
        let got = moe_ffn_one(&hidden, &block, d_model, d_ff, n_experts, 1);
        // top-1 + renorm → weight 1.0 on expert 1 → output = ref_swiglu(expert 1).
        let expected = ref_swiglu(&hidden, &gate1, &up1, &down1, d_model, d_ff);

        // F16 round-trip + scalar f32 accumulation: tolerance ~1e-2.
        for i in 0..d_model {
            assert!(
                (got[i] - expected[i]).abs() < 1e-2,
                "out[{i}]: got {} vs expected {}",
                got[i],
                expected[i]
            );
        }
    }

    #[test]
    fn moe_ffn_one_top2_yields_weighted_sum_of_experts() {
        // 2 experts, top-2, uniform router → both weights = 0.5
        // → output = 0.5 * expert0_swiglu + 0.5 * expert1_swiglu.
        let d_model = 2;
        let d_ff = 2;
        let n_experts = 2;
        let router_vals = vec![0f32; n_experts * d_model]; // uniform
        let gate0 = vec![1.0, 0.0, 0.0, 1.0]; // identity-ish
        let gate1 = vec![0.5, 0.5, 0.5, 0.5];
        let up0 = vec![1.0, 1.0, 1.0, 1.0];
        let up1 = vec![2.0, 0.0, 0.0, 2.0];
        let down0 = vec![1.0, 0.0, 0.0, 1.0];
        let down1 = vec![0.5, 0.5, 0.5, 0.5];
        let block = build_synth_moe_block(
            d_model,
            d_ff,
            n_experts,
            router_vals,
            vec![gate0.clone(), gate1.clone()],
            vec![up0.clone(), up1.clone()],
            vec![down0.clone(), down1.clone()],
        );
        let hidden = vec![0.5, 0.5];

        let got = moe_ffn_one(&hidden, &block, d_model, d_ff, n_experts, 2);
        let ref0 = ref_swiglu(&hidden, &gate0, &up0, &down0, d_model, d_ff);
        let ref1 = ref_swiglu(&hidden, &gate1, &up1, &down1, d_model, d_ff);
        // Uniform router → 0.5/0.5 split.
        for i in 0..d_model {
            let expected = 0.5 * ref0[i] + 0.5 * ref1[i];
            assert!(
                (got[i] - expected).abs() < 5e-2,
                "out[{i}]: got {} vs 0.5*({} + {}) = {}",
                got[i],
                ref0[i],
                ref1[i],
                expected
            );
        }
    }

    #[test]
    fn moe_ffn_one_into_matches_allocating_variant() {
        // Parity: `moe_ffn_one_into` writing into caller scratch
        // must produce bit-identical output to `moe_ffn_one`.
        // Pins the allocation-free path against the convenience
        // wrapper that tests + one-shot callers use.
        let d_model = 4;
        let d_ff = 6;
        let n_experts = 4;
        let top_k = 2;
        let mut router_vals = vec![0f32; n_experts * d_model];
        for j in 0..d_model {
            router_vals[1 * d_model + j] = 0.7;
            router_vals[3 * d_model + j] = 0.3;
        }
        let per_expert =
            |seed: f32, n: usize| -> Vec<f32> { (0..n).map(|i| seed + i as f32 * 0.01).collect() };
        let block = build_synth_moe_block(
            d_model,
            d_ff,
            n_experts,
            router_vals,
            vec![
                per_expert(0.1, d_ff * d_model),
                per_expert(0.2, d_ff * d_model),
                per_expert(0.3, d_ff * d_model),
                per_expert(0.4, d_ff * d_model),
            ],
            vec![
                per_expert(0.05, d_ff * d_model),
                per_expert(0.15, d_ff * d_model),
                per_expert(0.25, d_ff * d_model),
                per_expert(0.35, d_ff * d_model),
            ],
            vec![
                per_expert(0.02, d_model * d_ff),
                per_expert(0.12, d_model * d_ff),
                per_expert(0.22, d_model * d_ff),
                per_expert(0.32, d_model * d_ff),
            ],
        );
        let hidden = vec![0.1, 0.2, 0.3, 0.4];

        let allocating = moe_ffn_one(&hidden, &block, d_model, d_ff, n_experts, top_k);

        let mut into_out = vec![0f32; d_model];
        let mut gate = vec![0f32; d_ff];
        let mut up = vec![0f32; d_ff];
        let mut ff = vec![0f32; d_ff];
        let mut down = vec![0f32; d_model];
        let mut logits = vec![0f32; n_experts];
        let mut picks: Vec<(usize, f32)> = Vec::with_capacity(top_k);
        moe_ffn_one_into(
            &hidden,
            &block,
            d_model,
            d_ff,
            n_experts,
            top_k,
            &mut into_out,
            &mut gate,
            &mut up,
            &mut ff,
            &mut down,
            &mut logits,
            &mut picks,
        );

        for i in 0..d_model {
            assert!(
                (allocating[i] - into_out[i]).abs() < 1e-6,
                "out[{i}]: allocating={} into={}",
                allocating[i],
                into_out[i]
            );
        }
    }

    #[test]
    fn moe_ffn_one_into_reuse_across_calls_is_deterministic() {
        // Calling _into multiple times with the same scratch must
        // produce identical results — i.e. the scratch zero-init
        // at the top of the function actually wipes stale values
        // from the previous call. Pin via two back-to-back calls
        // with the same inputs.
        let d_model = 2;
        let d_ff = 2;
        let n_experts = 2;
        let top_k = 2;
        let router_vals = vec![0f32; n_experts * d_model];
        let block = build_synth_moe_block(
            d_model,
            d_ff,
            n_experts,
            router_vals,
            vec![vec![1.0, 0.0, 0.0, 1.0], vec![0.5, 0.5, 0.5, 0.5]],
            vec![vec![1.0, 1.0, 1.0, 1.0], vec![2.0, 0.0, 0.0, 2.0]],
            vec![vec![1.0, 0.0, 0.0, 1.0], vec![0.5, 0.5, 0.5, 0.5]],
        );
        let hidden = vec![0.5, 0.5];

        let mut out_a = vec![0f32; d_model];
        let mut gate = vec![0f32; d_ff];
        let mut up = vec![0f32; d_ff];
        let mut ff = vec![0f32; d_ff];
        let mut down = vec![0f32; d_model];
        let mut logits = vec![0f32; n_experts];
        let mut picks: Vec<(usize, f32)> = Vec::with_capacity(top_k);
        // Pre-poison the output to verify the zero-init at the top
        // of _into actually fires (otherwise stale values would
        // leak into the result).
        out_a[0] = 999.0;
        out_a[1] = -999.0;
        moe_ffn_one_into(
            &hidden,
            &block,
            d_model,
            d_ff,
            n_experts,
            top_k,
            &mut out_a,
            &mut gate,
            &mut up,
            &mut ff,
            &mut down,
            &mut logits,
            &mut picks,
        );

        let mut out_b = vec![0f32; d_model];
        moe_ffn_one_into(
            &hidden,
            &block,
            d_model,
            d_ff,
            n_experts,
            top_k,
            &mut out_b,
            &mut gate,
            &mut up,
            &mut ff,
            &mut down,
            &mut logits,
            &mut picks,
        );

        assert_eq!(
            out_a, out_b,
            "scratch reuse must produce deterministic output"
        );
        // Sanity: not the poisoned values.
        assert!(out_a[0].abs() < 100.0);
    }

    #[test]
    fn moe_ffn_one_with_shared_expert_adds_unweighted_contribution() {
        // 2 experts, top-1 → expert 1 selected with weight 1.0.
        // Add a shared expert. Output = ref_swiglu(expert 1) +
        // ref_swiglu(shared).
        let d_model = 2;
        let d_ff = 2;
        let n_experts = 2;
        let mut router_vals = vec![0f32; n_experts * d_model];
        for j in 0..d_model {
            router_vals[1 * d_model + j] = 5.0;
        }
        let gate_picked = vec![1.0, 0.0, 0.0, 1.0];
        let up_picked = vec![1.0, 1.0, 1.0, 1.0];
        let down_picked = vec![1.0, 0.0, 0.0, 1.0];
        let mut block = build_synth_moe_block(
            d_model,
            d_ff,
            n_experts,
            router_vals,
            vec![vec![0.0; d_ff * d_model], gate_picked.clone()],
            vec![vec![0.0; d_ff * d_model], up_picked.clone()],
            vec![vec![0.0; d_model * d_ff], down_picked.clone()],
        );

        let gate_shared = vec![0.5, 0.5, 0.5, 0.5];
        let up_shared = vec![1.0, 1.0, 1.0, 1.0];
        let down_shared = vec![0.5, 0.5, 0.5, 0.5];
        block.w_gate_shared = Some(tensor_f16_from_rowmajor(
            &gate_shared,
            d_ff,
            d_model,
            "g_sh",
        ));
        block.w_up_shared = Some(tensor_f16_from_rowmajor(&up_shared, d_ff, d_model, "u_sh"));
        block.w_down_shared = Some(tensor_f16_from_rowmajor(
            &down_shared,
            d_model,
            d_ff,
            "d_sh",
        ));

        let hidden = vec![0.5, 0.5];
        let got = moe_ffn_one(&hidden, &block, d_model, d_ff, n_experts, 1);

        let ref_routed = ref_swiglu(
            &hidden,
            &gate_picked,
            &up_picked,
            &down_picked,
            d_model,
            d_ff,
        );
        let ref_shared = ref_swiglu(
            &hidden,
            &gate_shared,
            &up_shared,
            &down_shared,
            d_model,
            d_ff,
        );
        for i in 0..d_model {
            let expected = ref_routed[i] + ref_shared[i];
            assert!(
                (got[i] - expected).abs() < 5e-2,
                "out[{i}]: got {} vs expected {} (routed {} + shared {})",
                got[i],
                expected,
                ref_routed[i],
                ref_shared[i]
            );
        }
    }
}
