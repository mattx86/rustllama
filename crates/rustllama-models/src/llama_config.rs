//! Parse Llama-family hyperparameters from a GGUF file's metadata.
//!
//! All models in the "Llama family" (Llama / Mistral / Qwen2 / Qwen2.5 /
//! DeepSeek / Phi3 / Yi) share the same metadata key shape; only the prefix
//! differs (it equals the architecture name). This module reads keys with
//! the appropriate prefix.

use rustllama_gguf::{Gguf, MetadataValue};

#[derive(Debug, Clone, Default)]
pub struct LlamaConfig {
    pub arch: String,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub vocab_size: usize,
    pub ctx_train: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub tie_word_embeddings: bool,
    /// Number of Multi-Token Prediction (MTP) heads on this model.
    /// DeepSeek-V3 ships with extra transformer-block-shaped modules
    /// at the tail of the network that predict the +1, +2, …, +N
    /// tokens from the final hidden state. When > 0, the loader binds
    /// the `mtp.{i}.*` tensors into `LlamaWeights::mtp_heads`. Default
    /// 0 (no MTP), in which case the model loads and runs through the
    /// unchanged single-head path.
    pub n_mtp_heads: u32,
    /// MoE (mixture-of-experts) configuration. `Some` when the GGUF
    /// declares `{arch}.expert_count > 0` (Qwen3-MoE, Mixtral,
    /// DeepSeek-V3 family); `None` for dense models. The loader uses
    /// the presence of this field to decide between binding dense
    /// FFN tensors (`ffn_gate.weight`/`ffn_up.weight`/`ffn_down.weight`)
    /// and MoE expert tensors (`ffn_gate_inp.weight` router +
    /// `ffn_gate_exps.weight`/`ffn_up_exps.weight`/`ffn_down_exps.weight`).
    /// MoE models load and run through the regular `LlamaModel::load`
    /// entry point: routed-expert gating + per-expert FFN (optionally
    /// with shared experts) execute the forward pass directly.
    pub moe: Option<MoeConfig>,
    /// Multi-head Latent Attention (MLA) configuration for
    /// DeepSeek-V2/V3 (`deepseek2` arch). `Some` when the GGUF declares
    /// `{arch}.attention.kv_lora_rank` (the compressed-KV latent width)
    /// — the signal that this model replaces plain GQA attention with
    /// the low-rank Q/KV projections + decoupled RoPE + compressed-latent
    /// KV cache described in the DeepSeek-V2 paper. `None` on every
    /// non-MLA model. The loader uses the presence of this field to
    /// bind the `attn_kv_a_mqa`/`attn_kv_b`/`attn_q_a`/… tensor set into
    /// an `MlaBlock` and route the forward through `forward_one_mla`
    /// instead of the dense/GQA path (which would die at the missing
    /// `attn_k.weight`). The MoE FFN side (when `moe` is also `Some`)
    /// is unchanged — DeepSeek-V2/V3 are MLA attention + MoE FFN.
    pub mla: Option<MlaConfig>,
    /// Hybrid transformer+SSM (Mamba-style) configuration.
    /// `Some` when the GGUF declares `{arch}.full_attention_interval`
    /// AND the `{arch}.ssm.*` family of metadata keys. Models that
    /// match: Qwen3.5-MoE-Hybrid (`qwen35moe`) and any future
    /// llama.cpp ports of Jamba / Zamba / Hymba.
    ///
    /// On a hybrid model, layer `i` is a full-attention layer when
    /// `(i + 1) % full_attention_interval == 0`; otherwise it's an
    /// SSM block with a gated attention side-channel. The Phase-2
    /// loader binds the right tensor set per layer; the Phase-3
    /// forward dispatches to the right kernel per layer.
    pub hybrid: Option<HybridConfig>,
    /// PrismML Hadamard rotation metadata (`prism.hadamard.*`).
    /// `Some` on Bonsai-family ternary GGUFs; the forward pass MUST
    /// apply the activation transform when present (enforced at
    /// weight-load time — a model with this metadata refuses to run
    /// on a forward path that hasn't wired the transform).
    pub hadamard: Option<HadamardConfig>,
    /// RoPE context-extension scaling (`{arch}.rope.scaling.*`). `None` =
    /// no scaling (the common case) → positions use the baked `rope_theta`.
    /// `Some` for models that ship a scaling scheme (Qwen2.5-128k YaRN,
    /// Llama-3.1, CodeLlama linear, Phi-3-128k longrope): the loader builds
    /// a scaled inverse-frequency table so inference past
    /// `rope.scaling.original_context_length` stays coherent instead of
    /// degrading. See [`RopeScaling`].
    pub rope_scaling: Option<RopeScaling>,
    /// Gemma2 attention-score logit soft-cap (`{arch}.attn_logit_softcapping`).
    /// When `Some(c)`, each attention score is `c * tanh(score / c)` before
    /// softmax. Gemma2 output is numerically wrong without it. `None` on
    /// every other model → no capping.
    pub attn_logit_softcapping: Option<f32>,
    /// Gemma2 final-logit soft-cap (`{arch}.final_logit_softcapping`). When
    /// `Some(c)`, LM-head logits are `c * tanh(logits / c)` before sampling.
    pub final_logit_softcapping: Option<f32>,
    /// Final-logit multiplier (`{arch}.logit_scale`), Cohere Command-R/R+.
    /// When `Some(s)`, LM-head logits are multiplied by `s`. `None` = 1.0.
    /// Granite's key is a DIVISOR; its reciprocal is stored here.
    pub logit_scale: Option<f32>,
    /// Token-embedding multiplier (`{arch}.embedding_scale`, Granite / MiniCPM):
    /// every row entering the layer stack is scaled by it
    /// (`LlamaModel::scale_embed_rows`). For Granite it is also divided by the
    /// folded residual scale (see `from_gguf`).
    pub embedding_scale: Option<f32>,
    /// Attention-score scale override (`{arch}.attention.scale`). When `Some`,
    /// replaces the default `1/√head_dim` QK scale: MLA reads it, every other
    /// forward has it folded into the queries at load (`attn_q_row_scale`).
    pub attention_scale: Option<f32>,
    /// Sliding-window attention span (`{arch}.attention.sliding_window`),
    /// Mistral / Gemma2 / gpt-oss. When `Some(w)`, SWA layers attend only the
    /// last `w` tokens — a KV-memory + speed win and a masking-correctness fix.
    /// Applied in the forward via the windowed attention kernels; see
    /// [`Self::swa_window`].
    pub sliding_window: Option<u32>,
    /// Sliding-window LAYER pattern (`{arch}.attention.sliding_window_pattern`).
    /// `None` ⇒ every layer is SWA (Mistral-style, all-SWA). `Some(p)` ⇒ the
    /// Gemma2/gpt-oss alternation where one global (full-attention) layer recurs
    /// every `p` layers; the rest are SWA. See [`Self::is_swa_layer`].
    pub sliding_window_pattern: Option<u32>,
    /// M5: multimodal RoPE (M-RoPE) dimension sections
    /// (`{arch}.rope.dimension_sections`), Qwen2-VL / Qwen2.5-VL. The number
    /// of head-dim PAIRS assigned to each positional axis `[t, h, w]`
    /// (temporal / height / width), e.g. `[16, 24, 24]` for a 128-wide head
    /// (`head_dim/2 = 64` pairs). `None` on every text-only / non-mRoPE model
    /// → RoPE stays plain 1-D. Trailing zero sections (ggml pads the array to
    /// 4) are stripped at parse. When present, the TEXT model applies
    /// [`rustllama_kernels_cpu::rope_inplace_neox_sectioned`]: each token
    /// carries a 3-D `(t,h,w)` position, text tokens use `(p,p,p)` (byte-
    /// identical to 1-D RoPE), image tokens use their patch-grid coordinates,
    /// and the text position after an image jumps to `max(grid)+1`.
    pub rope_dimension_sections: Option<Vec<u32>>,
    /// Query temperature by position, `(beta, len)` (`{arch}.attention.temperature_scale`
    /// / `.temperature_length`, the length defaulting to the YaRN original context):
    /// after RoPE each query is multiplied by `1 + beta·ln(1 + floor(pos / len))` —
    /// Ministral 3 / Devstral Small 2 / Mistral Large 3. Exactly 1 below `len`.
    pub attn_temperature: Option<(f32, u32)>,
    /// The q / k rows of an interleaved-RoPE family (`llama_arch::INTERLEAVED_ROPE_ARCHES`)
    /// stay as stored and every RoPE site rotates pairs (2i, 2i + 1) — instead of the
    /// load-time reorder to half-split, which keeps a second copy of both projections
    /// (Llama-3.2-3B: 187 MiB). Set by `LlamaModel::load` where every backend that may run
    /// the model rotates interleaved natively (`llama_arch::rope_native_interleaved`); the
    /// weight loader (`qk_unpermute_head_dim`), LoRA alignment and the forward all read it
    /// from the one config, so they agree. Never set by `from_gguf` itself.
    pub rope_interleaved: bool,
}

impl LlamaConfig {
    /// The query multiplier of [`Self::attn_temperature`] at position `pos` (1 off it).
    #[inline]
    pub fn attn_temperature_at(&self, pos: u32) -> f32 {
        match self.attn_temperature {
            Some((beta, len)) if len > 0 && pos >= len => {
                1.0 + beta * (1.0 + (pos / len) as f32).ln()
            }
            _ => 1.0,
        }
    }

    /// Whether the query temperature is exactly 1 at every position up to `max_pos`.
    #[inline]
    pub fn attn_temperature_is_one_upto(&self, max_pos: usize) -> bool {
        match self.attn_temperature {
            Some((beta, len)) if beta != 0.0 && len > 0 => max_pos < len as usize,
            _ => true,
        }
    }

    /// Whether layer `idx` uses sliding-window attention. `false` when the model
    /// declares no `sliding_window`. All layers when there's no pattern
    /// (Mistral). With a pattern `p` (Gemma2/gpt-oss), every `p`-th layer is a
    /// GLOBAL (full-attention) layer and the rest are SWA — the common
    /// convention `(idx + 1) % p == 0 ⇒ global`.
    pub fn is_swa_layer(&self, idx: usize) -> bool {
        if self.sliding_window.is_none() {
            return false;
        }
        match self.sliding_window_pattern {
            None => true,
            Some(0) | Some(1) => true,
            Some(p) => ((idx as u32) + 1) % p != 0,
        }
    }

    /// The attention window to pass the windowed kernels for layer `idx`: the
    /// `sliding_window` span on an SWA layer, else `0` (no window ⇒ the full-
    /// attention kernel path, bit-identical to a non-SWA model).
    pub fn swa_window(&self, idx: usize) -> usize {
        if self.is_swa_layer(idx) {
            self.sliding_window.map(|w| w as usize).unwrap_or(0)
        } else {
            0
        }
    }
}

/// RoPE context-extension scaling parameters (`{arch}.rope.scaling.*`).
#[derive(Debug, Clone)]
pub struct RopeScaling {
    pub kind: RopeScalingKind,
    /// `rope.scaling.factor` — the context-extension factor (new_ctx / orig_ctx).
    pub factor: f32,
    /// `rope.scaling.original_context_length` — the ctx the model was trained at
    /// before extension (0 ⇒ fall back to `ctx_train`).
    pub orig_ctx: u32,
    /// `rope.scaling.attn_factor` — YaRN attention-temperature `mscale` input
    /// (default 1.0).
    pub attn_factor: f32,
    /// YaRN `mscale_all_dim` (GGUF `rope.scaling.yarn_log_multiplier` outside the
    /// DeepSeek family): the attention factor becomes
    /// `get_mscale(f, 1) / get_mscale(f, m)` with `get_mscale(f, m) = 1 + 0.1·m·ln f`
    /// — exactly 1 at `m == 1` (Ministral 3, Devstral Small 2: no scaling) and
    /// `1 + 0.1·ln f` at `m == 0` (Mistral Medium 3.5). `None` keeps the classic
    /// `1 + 0.1·ln f`. The DeepSeek GGUFs store `0.1·mscale_all_dim` under the same
    /// key for their softmax scale; the MLA path keeps its own reading of it.
    pub mscale_all_dim: Option<f32>,
    /// `rope.scaling.beta_fast` / `beta_slow` — YaRN interpolation ramp bounds
    /// (defaults 32.0 / 1.0).
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// Llama-3.1 `rope.scaling.low_freq_factor` / `high_freq_factor` — the
    /// piecewise frequency-smoothing bounds for [`RopeScalingKind::Llama3`]
    /// (defaults 1.0 / 4.0 per Meta's reference). Ignored by every other kind.
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
    /// A per-frequency DIVISOR table (GGUF `rope_freqs.weight`, `head_dim / 2`
    /// entries): frequency i rotates at `base_i / freq_factors[i]`. Where present it
    /// IS the scaling — it replaces the formula of `kind` (a Llama-3.1+ GGUF carries
    /// its llama3 smoothing precomputed this way, with no `rope.scaling.*` keys).
    pub freq_factors: Option<Vec<f32>>,
}

/// Which RoPE scaling scheme a model declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RopeScalingKind {
    #[default]
    None,
    /// Position-interpolation: inv-freqs divided by `factor` (CodeLlama).
    Linear,
    /// NTK-aware: base `theta` rescaled by `factor^(d/(d-2))` (dynamic variants
    /// recompute per current length past `orig_ctx`).
    Ntk,
    /// YaRN: per-dimension interpolation/extrapolation ramp (beta_fast/slow) +
    /// an attention `mscale` (Qwen2.5-128k, Llama-3.1-style).
    Yarn,
    /// Phi-3 LongRoPE (per-dim short/long factor arrays).
    LongRope,
    /// Llama-3.1 piecewise frequency smoothing: low-frequency dims interpolate
    /// (÷`factor`), high-frequency dims extrapolate (unchanged), and the band in
    /// between blends by `low_freq_factor`/`high_freq_factor` over
    /// `original_context_length`.
    Llama3,
}

#[derive(Debug, Clone)]
pub struct HybridConfig {
    /// Layer-stride at which a full-attention layer appears.
    /// Layer `i` is full-attention iff `(i + 1) % full_attention_interval == 0`.
    /// For `qwen35moe`'s 41 layers with interval 4 that's layers
    /// 3, 7, 11, …, 39 — 10 full-attention layers (the model dump
    /// shows 11 because layer 40, the final layer, also lands in
    /// the full-attention slot under the same modulo rule).
    pub full_attention_interval: u32,
    /// SSM hidden state size (`d_state` in the Mamba paper).
    /// Sourced from `{arch}.ssm.state_size`. `qwen35moe`: 128.
    pub ssm_state_size: u32,
    /// SSM 1D-conv kernel width. Sourced from `{arch}.ssm.conv_kernel`.
    /// `qwen35moe`: 4.
    pub ssm_conv_kernel: u32,
    /// SSM group count (groupwise norm). Sourced from
    /// `{arch}.ssm.group_count`. `qwen35moe`: 16.
    pub ssm_group_count: u32,
    /// Selective-scan dt projection rank. Sourced from
    /// `{arch}.ssm.time_step_rank`. `qwen35moe`: 32.
    pub ssm_time_step_rank: u32,
    /// Inner expanded dim of the SSM block (input projection
    /// width). Sourced from `{arch}.ssm.inner_size`.
    /// `qwen35moe`: 4096 (= 2 × d_model).
    pub ssm_inner_size: u32,
    /// Per-expert FFN width for the shared expert. Pure-MoE
    /// models with a router-gated shared expert (Qwen3.5-MoE)
    /// declare this separately from the main expert d_ff
    /// because the shared expert's FFN can be a different size.
    /// `None` when the model doesn't ship a shared expert.
    pub shared_expert_feed_forward_length: Option<u32>,
    /// Number of MTP heads (typically 1 on `qwen35moe`).
    /// Sourced from `{arch}.nextn_predict_layers`. This is the
    /// *hybrid-arch* MTP key; pure DeepSeek-V3 uses
    /// `{arch}.mtp.head_count`. The loader checks both.
    pub nextn_predict_layers: u32,
    /// Value head `h` reads key head `h / (n_v / n_k)` (HF's GROUPED order, kept by
    /// Qwen3-Next's GGUFs: fused `ssm_in` / `ssm_ba`) instead of `h % n_k` (the TILED
    /// order Qwen3.5 / 3.6 / 3.8 conversions reorder to). Set by the loader.
    pub v_grouped: bool,
}

/// PrismML Hadamard rotation metadata (`prism.hadamard.*`) — present
/// on Bonsai-family ternary GGUFs whose weights are stored in a
/// rotated basis. The runtime MUST apply the matching activation
/// transform (see `rustllama_kernels_cpu::hadamard`) or the model
/// produces garbage; every validation here is a hard error for the
/// same reason the reference implementation refuses to run: wrong
/// rotation math silently destroys the model.
#[derive(Clone)]
pub struct HadamardConfig {
    /// Rotation block size (1024 on Bonsai 2). Power of two.
    pub block_size: usize,
    /// Tensor names whose INPUT activations get the forward
    /// rotation before their matmul (weights are folded `W·Rᵀ`).
    pub weight_names: Vec<String>,
    /// Tensor names whose OUTPUT gets the inverse rotation — only
    /// `token_embd.weight` is legal (rotated embedding rows).
    pub inverse_weight_names: Vec<String>,
    /// Per-full-input-width ±1.0 sign vectors, keyed by width.
    /// Empty map ⇔ `sign_mode = "identity"`. A weight of input
    /// width `w` uses `signs_by_width[&w]` across its whole width
    /// (each block consumes its own slice).
    pub signs_by_width: std::collections::HashMap<usize, std::sync::Arc<Vec<f32>>>,
    /// When true, `ssm_out`'s input activation needs the tiled→
    /// grouped V-head permutation before rotation (the fold was
    /// done in HF's grouped head order while the GDN runtime
    /// produces tiled order). Mirrors the fork's `gdn_v_grouped`.
    pub gdn_v_grouped: bool,
}

impl std::fmt::Debug for HadamardConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Sign vectors run to hundreds of KB — summarize.
        f.debug_struct("HadamardConfig")
            .field("block_size", &self.block_size)
            .field("weight_names", &self.weight_names.len())
            .field("inverse_weight_names", &self.inverse_weight_names)
            .field(
                "sign_widths",
                &self.signs_by_width.keys().collect::<Vec<_>>(),
            )
            .field("gdn_v_grouped", &self.gdn_v_grouped)
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct MoeConfig {
    /// Number of experts per MoE layer. Sourced from
    /// `{arch}.expert_count`. Mixtral-8x7B: 8; Qwen3-MoE-A30B: 64;
    /// DeepSeek-V3: 256 (with additional `expert_shared_count`
    /// shared experts).
    pub n_experts: u32,
    /// Number of experts routed to per token (top-K). Sourced from
    /// `{arch}.expert_used_count`. Mixtral: 2; Qwen3-MoE: 8;
    /// DeepSeek-V3: 8.
    pub n_experts_used: u32,
    /// Number of "shared" experts that are always active (in
    /// addition to the top-K routed experts). DeepSeek-V3 uses
    /// shared experts to capture common patterns; Mixtral / Qwen3-MoE
    /// have 0. Sourced from `{arch}.expert_shared_count` (defaults
    /// to 0 when the key is absent).
    pub n_experts_shared: u32,
    // ---- D4+M4: routing policy (per-arch gating metadata) ----
    /// Router gating function. `false` = softmax (Mixtral / Qwen-MoE),
    /// `true` = sigmoid (DeepSeek-V3 / R1). From `{arch}.expert_gating_func`
    /// (ggml enum: 1 = softmax, 2 = sigmoid); defaults to softmax.
    pub gating_sigmoid: bool,
    /// Renormalize the selected top-K weights to sum to 1.0. From
    /// `{arch}.expert_weights_norm`; default per arch — qwen2moe = false,
    /// everything else = true (the Mixtral / Qwen3-MoE / DeepSeek-V3 norm).
    pub norm_topk: bool,
    /// Final scale on the routed weights (`{arch}.expert_weights_scale`;
    /// DeepSeek-V3's `routed_scaling_factor` = 2.5). Defaults to 1.0.
    pub weights_scale: f32,
    /// Expert group count for DeepSeek-V3 group-limited routing
    /// (`{arch}.expert_group_count`). 0 = no grouping.
    pub n_group: u32,
    /// Groups kept before the within-group top-K
    /// (`{arch}.expert_group_used_count`). 0 = no grouping.
    pub topk_group: u32,
}

/// Multi-head Latent Attention (MLA) hyperparameters (DeepSeek-V2/V3).
///
/// MLA factors attention through two low-rank latents (public DeepSeek-V2
/// paper + the GGUF `deepseek2` tensor layout):
///   - **Q**: `hidden → attn_q_a → RMSNorm → attn_q_b` to per-head
///     `[qk_nope_head_dim + qk_rope_head_dim]` (or a single direct
///     `attn_q` when `q_lora_rank` is absent — DeepSeek-V2-Lite).
///   - **KV**: `hidden → attn_kv_a_mqa` splits into a compressed latent
///     `[kv_lora_rank]` (RMSNorm'd by `attn_kv_a_norm`) + a single
///     decoupled-RoPE key `[qk_rope_head_dim]` shared across heads
///     (MQA-style). `attn_kv_b` up-projects the latent to the per-head
///     non-rotary K and V `[qk_nope_head_dim + v_head_dim]`.
///
/// Only the `qk_rope_head_dim` slice of Q and the single decoupled key
/// are rotated (decoupled RoPE); the `qk_nope` slice is not. The KV
/// cache stores ONLY the compressed latent + the decoupled rope key per
/// token — the memory win.
#[derive(Debug, Clone)]
pub struct MlaConfig {
    /// Low-rank Q compression rank (`{arch}.attention.q_lora_rank`).
    /// `None` / 0 on small variants (DeepSeek-V2-Lite) that project Q
    /// directly from the hidden state with a single `attn_q.weight`;
    /// `Some(r)` on V2 / V3 which factor Q through
    /// `attn_q_a` → `attn_q_a_norm` → `attn_q_b`.
    pub q_lora_rank: Option<usize>,
    /// Compressed KV latent width (`{arch}.attention.kv_lora_rank`). The
    /// per-token KV cache stores THIS many f32 (+ the decoupled rope
    /// key) instead of the full per-head K/V — the MLA memory win.
    pub kv_lora_rank: usize,
    /// Non-rotary per-head Q/K width. Read from `{arch}.attention.key_length`,
    /// but DERIVED from the `attn_kv_b` output width when possible
    /// (`out/n_heads − v_head_dim`), since some converters set
    /// `key_length` to the COMBINED `nope + rope` width.
    pub qk_nope_head_dim: usize,
    /// Rotary (decoupled-RoPE) width — both the per-head Q rope slice and
    /// the single shared decoupled-RoPE key (`{arch}.rope.dimension_count`).
    /// Must be even (it is rotated).
    pub qk_rope_head_dim: usize,
    /// Per-head V width (= the attention-output per-head width),
    /// `{arch}.attention.value_length`.
    pub v_head_dim: usize,
    /// The DeepSeek Sparse Attention lightning indexer (GLM-5.x `glm-dsa`), where the
    /// GGUF declares one (`{arch}.attention.indexer.*`): past `top_k` positions each
    /// query attends only to the `top_k` its layer's indexer scores highest.
    pub indexer: Option<MlaIndexerConfig>,
}

/// [`MlaConfig::indexer`]: `heads` query heads of `dim` (its first `qk_rope_head_dim`
/// rotated), one shared key of `dim` per position.
#[derive(Debug, Clone)]
pub struct MlaIndexerConfig {
    /// `{arch}.attention.indexer.head_count`.
    pub heads: usize,
    /// `{arch}.attention.indexer.key_length`.
    pub dim: usize,
    /// `{arch}.attention.indexer.top_k`: the positions a query keeps.
    pub top_k: usize,
    /// `{arch}.attention.indexer.types`, one per layer: `false` = the layer has no
    /// indexer and reuses the selection of the last layer that ran one (GLM-5.3's
    /// "shared" layers). Empty = every layer with indexer tensors runs its own.
    pub types: Vec<bool>,
}

impl MlaConfig {
    /// Combined per-head Q/K width that the attention score runs over
    /// (and whose reciprocal-sqrt is the default QK scale):
    /// `qk_nope_head_dim + qk_rope_head_dim`.
    #[inline]
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }
}

impl Default for MoeConfig {
    /// Mixtral / Qwen3-MoE routing: softmax + renormalize, no groups,
    /// scale 1.0. Non-GGUF construction sites (safetensors / Ollama) use
    /// `..Default::default()` for the routing fields, which preserves the
    /// pre-D4 behaviour (softmax → top-K → renorm).
    fn default() -> Self {
        Self {
            n_experts: 0,
            n_experts_used: 0,
            n_experts_shared: 0,
            gating_sigmoid: false,
            norm_topk: true,
            weights_scale: 1.0,
            n_group: 0,
            topk_group: 0,
        }
    }
}

/// Derive the routed-expert FFN width from the combined `blk.0.ffn_gate_exps`
/// tensor, for MoE GGUFs that omit `{arch}.expert_feed_forward_length` (some
/// Qwen1.5/Qwen2-MoE converters do, and some store it under a non-`u32` int the
/// metadata lookup misses). The tensor holds `n_experts` matrices of
/// `[expert_ff, d_model]`, so `expert_ff = element_count / (n_experts *
/// d_model)` — authoritative, and robust to GGUF dim ordering since it uses the
/// total element count. Without this the dense `feed_forward_length` fallback
/// (which is several× larger on models with asymmetric routed/shared FFN) makes
/// every per-expert slice offset overflow its backing (`Storage::slice` panic).
/// Returns `None` when the tensor is absent or the count doesn't divide evenly
/// — never forces a wrong width (the caller then falls back to the dense key).
fn derive_expert_ff_from_gate_exps(gguf: &Gguf, n_experts: usize, d_model: usize) -> Option<usize> {
    if n_experts == 0 || d_model == 0 {
        return None;
    }
    let total = gguf.tensor("blk.0.ffn_gate_exps.weight")?.element_count() as usize;
    let denom = n_experts * d_model;
    if denom == 0 || total == 0 || total % denom != 0 {
        return None;
    }
    Some(total / denom)
}

impl LlamaConfig {
    pub fn from_gguf(gguf: &Gguf) -> Result<Self, ConfigError> {
        let arch = gguf
            .architecture()
            .ok_or(ConfigError::Missing("general.architecture"))?
            .to_string();

        let key = |name: &str| format!("{arch}.{name}");

        let n_layers = u32_required(gguf, &key("block_count"))? as usize;
        let d_model = u32_required(gguf, &key("embedding_length"))? as usize;
        // MoE-aware `d_ff` resolution. The dense `feed_forward_length`
        // key exists on some MoE GGUFs as a legacy/info field even
        // though the model has no dense FFN path; preferring it over
        // `expert_feed_forward_length` reads the WRONG width and
        // makes the per-expert tensor slicing offset garbage. So
        // prefer the MoE-specific key when ANY expert metadata is
        // present, and fall through to dense otherwise.
        let n_experts_meta = u32_optional(gguf, &key("expert_count")).unwrap_or(0) as usize;
        let has_moe_meta = n_experts_meta > 0;
        let d_ff = if has_moe_meta {
            // Prefer the explicit MoE key; if it's absent (or a non-u32 int the
            // lookup misses), DERIVE the routed-expert FFN width from the actual
            // ffn_gate_exps tensor — the dense `feed_forward_length` is the WRONG
            // (larger) width on asymmetric MoE models and overflows the slices.
            u32_optional(gguf, &key("expert_feed_forward_length"))
                .map(|v| v as usize)
                .or_else(|| derive_expert_ff_from_gate_exps(gguf, n_experts_meta, d_model))
                .or_else(|| u32_optional(gguf, &key("feed_forward_length")).map(|v| v as usize))
                .ok_or(ConfigError::Missing("expert_feed_forward_length"))?
        } else {
            u32_optional(gguf, &key("feed_forward_length"))
                .or_else(|| u32_optional(gguf, &key("expert_feed_forward_length")))
                .ok_or(ConfigError::Missing("feed_forward_length"))? as usize
        };
        let n_heads = u32_required(gguf, &key("attention.head_count"))? as usize;
        let n_kv_heads =
            u32_optional(gguf, &key("attention.head_count_kv")).unwrap_or(n_heads as u32) as usize;
        let rms_eps = f32_optional(gguf, &key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5);
        let head_dim = u32_optional(gguf, &key("attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or_else(|| d_model / n_heads);
        let rope_dim = u32_optional(gguf, &key("rope.dimension_count"))
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let rope_theta = f32_optional(gguf, &key("rope.freq_base")).unwrap_or(10000.0);
        let ctx_train = u32_optional(gguf, &key("context_length")).unwrap_or(2048) as usize;

        let vocab_size = match gguf.metadata_get("tokenizer.ggml.tokens") {
            Some(MetadataValue::Array(v)) => v.len(),
            _ => u32_optional(gguf, &key("vocab_size")).unwrap_or(0) as usize,
        };
        if vocab_size == 0 {
            return Err(ConfigError::Missing(
                "tokenizer.ggml.tokens or *.vocab_size",
            ));
        }

        let bos_token_id = u32_optional(gguf, "tokenizer.ggml.bos_token_id");
        let eos_token_id = u32_optional(gguf, "tokenizer.ggml.eos_token_id");

        // Many Llama-family models tie input and output embeddings. The GGUF
        // convention is to *omit* `output.weight` when this is the case.
        let tie_word_embeddings = gguf.tensor("output.weight").is_none();

        // MoE detection. Real Qwen3-MoE / Mixtral / DeepSeek-V3 GGUFs
        // declare `{arch}.expert_count > 0`. Dense models either omit
        // the key entirely or set it to 0. When MoE is detected,
        // `expert_used_count` is the top-K and `expert_shared_count`
        // defaults to 0 (DeepSeek's shared-expert design is the
        // exception that does set it).
        // MTP detection. DeepSeek-V3-MTP GGUFs carry
        // `{arch}.mtp.head_count` and store the head as
        // separate `mtp.{i}.*` transformer blocks. Hybrid Qwen-MoE
        // models declare `{arch}.nextn_predict_layers` instead and
        // store the head as `blk.{N}.nextn.*` tensors — that path
        // is routed via [`HybridConfig::nextn_predict_layers`] +
        // [`LlamaWeights::nextn_head`], NOT `n_mtp_heads`. We
        // therefore only honor the DeepSeek key here; the hybrid
        // key is intentionally ignored to keep the two MTP
        // conventions on disjoint code paths.
        let n_mtp_heads = u32_optional(gguf, &key("mtp.head_count")).unwrap_or(0);

        let moe = match u32_optional(gguf, &key("expert_count")) {
            Some(n) if n > 0 => {
                let n_experts_used = u32_optional(gguf, &key("expert_used_count")).unwrap_or(1);
                // C4: validate the routing shape at LOAD, not deep in the hot
                // path. `route_topk_into` indexes `n_experts_used` of the
                // `n_experts` experts; `used > total` reads past the expert
                // table and `used == 0` means a MoE layer that routes to
                // nothing (NaN logits). A corrupt / mislabeled GGUF must fail
                // loud here so `moe.rs`'s `top_k <= n_experts` / `top_k > 0`
                // invariants can stay cheap `debug_assert`s on the per-token
                // path.
                if n_experts_used == 0 {
                    return Err(ConfigError::Invalid(format!(
                        "{}.expert_used_count is 0 — a MoE layer must route to \
                         at least one expert",
                        arch
                    )));
                }
                if n_experts_used > n {
                    return Err(ConfigError::Invalid(format!(
                        "{}.expert_used_count ({}) exceeds expert_count ({})",
                        arch, n_experts_used, n
                    )));
                }
                // D4+M4: per-arch routing policy (`expert_gating_sigmoid`).
                // `expert_weights_norm` defaults per arch — qwen2moe omits it
                // and means false; every other MoE arch means true.
                let gating_sigmoid = expert_gating_sigmoid(gguf, &arch);
                let norm_topk_default = arch != "qwen2moe";
                let norm_topk =
                    bool_optional(gguf, &key("expert_weights_norm")).unwrap_or(norm_topk_default);
                let weights_scale = f32_optional(gguf, &key("expert_weights_scale")).unwrap_or(1.0);
                let n_group = u32_optional(gguf, &key("expert_group_count")).unwrap_or(0);
                let topk_group = u32_optional(gguf, &key("expert_group_used_count")).unwrap_or(0);
                Some(MoeConfig {
                    n_experts: n,
                    n_experts_used,
                    n_experts_shared: u32_optional(gguf, &key("expert_shared_count")).unwrap_or(0),
                    gating_sigmoid,
                    norm_topk,
                    weights_scale,
                    n_group,
                    topk_group,
                })
            }
            _ => None,
        };

        // Hybrid transformer+SSM detection. Triggered by the presence
        // of `{arch}.full_attention_interval` AND
        // `{arch}.ssm.state_size`. We require both so a pure-transformer
        // model that happens to declare `full_attention_interval` for
        // some other reason can't accidentally route to the SSM path.
        // Qwen3-Next (`qwen3next`) has no `full_attention_interval` key: every fourth
        // layer is attention (the loader also trusts `attn_q` presence per layer).
        let next_interval = matches!(arch.as_str(), "qwen3next" | "qwen3_next").then_some(4);
        let hybrid = match (
            u32_optional(gguf, &key("full_attention_interval")).or(next_interval),
            u32_optional(gguf, &key("ssm.state_size")),
        ) {
            (Some(interval), Some(state_size)) if interval > 0 => Some(HybridConfig {
                full_attention_interval: interval,
                ssm_state_size: state_size,
                ssm_conv_kernel: u32_optional(gguf, &key("ssm.conv_kernel")).unwrap_or(4),
                ssm_group_count: u32_optional(gguf, &key("ssm.group_count")).unwrap_or(1),
                ssm_time_step_rank: u32_optional(gguf, &key("ssm.time_step_rank"))
                    .unwrap_or(state_size / 4),
                ssm_inner_size: u32_optional(gguf, &key("ssm.inner_size"))
                    .unwrap_or((d_model * 2) as u32),
                shared_expert_feed_forward_length: u32_optional(
                    gguf,
                    &key("expert_shared_feed_forward_length"),
                ),
                nextn_predict_layers: u32_optional(gguf, &key("nextn_predict_layers")).unwrap_or(0),
                // Qwen3-Next's fused `ssm_in` keeps HF's grouped value heads (read off
                // the official GGUF against `Qwen/Qwen3-Next-80B-A3B-Instruct`: every row
                // of ssm_in / ssm_ba, the conv channels, ssm_a and dt_bias in HF order).
                v_grouped: (0..n_layers)
                    .any(|i| gguf.tensor(&format!("blk.{i}.ssm_in.weight")).is_some()),
            }),
            _ => None,
        };

        // MLA detection (DeepSeek-V2/V3). The presence of
        // `{arch}.attention.kv_lora_rank` (> 0) is the signal: a
        // `deepseek2`-arch model with a compressed-KV latent uses MLA
        // attention, which carries an entirely different tensor set
        // (`attn_kv_a_mqa`/`attn_kv_b`/`attn_q_a`/…) than the GQA path.
        let mla = match u32_optional(gguf, &key("attention.kv_lora_rank")) {
            Some(kvr) if kvr > 0 => {
                let kv_lora_rank = kvr as usize;
                // The rotary width is the single decoupled-RoPE key / Q-rope
                // slice (`rope.dimension_count`); fall back to the dense
                // `head_dim` if the key is absent.
                let qk_rope_head_dim = u32_optional(gguf, &key("rope.dimension_count"))
                    .map(|v| v as usize)
                    .unwrap_or(head_dim);
                // Current converters (DeepSeek V3 / R1 re-converts, GLM-4.7-Flash,
                // GigaChat3, Kimi) split `attn_kv_b` per head into `attn_k_b`
                // `[qk_nope, kvr, n_heads]` + `attn_v_b` `[kvr, v, n_heads]` and
                // write the ABSORBED widths in `key_length` / `value_length` (`kvr
                // + rope`, `kvr`: attention as MQA over the latent), the per-head
                // ones in `key_length_mla` / `value_length_mla`. The tensors'
                // shapes are authoritative, the `_mla` keys next.
                let k_b_dims = gguf.tensor("blk.0.attn_k_b.weight").map(|t| t.dims.clone());
                let v_b_dims = gguf.tensor("blk.0.attn_v_b.weight").map(|t| t.dims.clone());
                let key_length_mla =
                    u32_optional(gguf, &key("attention.key_length_mla")).map(|v| v as usize);
                // Per-head V width. `value_length` on the older deepseek2 GGUFs.
                let v_head_dim = v_b_dims
                    .as_ref()
                    .filter(|d| d.len() == 3 && d[0] as usize == kv_lora_rank)
                    .map(|d| d[1] as usize)
                    .or_else(|| {
                        u32_optional(gguf, &key("attention.value_length_mla")).map(|v| v as usize)
                    })
                    .or_else(|| {
                        u32_optional(gguf, &key("attention.value_length")).map(|v| v as usize)
                    })
                    .unwrap_or(head_dim);
                // qk_nope_head_dim: prefer DERIVING it from the actual
                // `attn_kv_b` output width — `out = n_heads * (qk_nope +
                // v_head_dim)` — since that is authoritative and robust to
                // the `key_length` convention (some converters store the
                // COMBINED nope+rope width there). Fall back to the
                // `key_length` metadata, then the dense head_dim.
                let qk_nope_from_tensor = gguf
                    .tensor("blk.0.attn_kv_b.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|out| out as usize)
                    .filter(|&out| n_heads > 0 && out % n_heads == 0)
                    .map(|out| out / n_heads)
                    .filter(|&per_head| per_head > v_head_dim)
                    .map(|per_head| per_head - v_head_dim);
                let qk_nope_from_split = k_b_dims
                    .as_ref()
                    .filter(|d| d.len() == 3 && d[1] as usize == kv_lora_rank)
                    .map(|d| d[0] as usize);
                let qk_nope_head_dim = qk_nope_from_split
                    .or(qk_nope_from_tensor)
                    .or_else(|| {
                        key_length_mla
                            .filter(|&l| l > qk_rope_head_dim)
                            .map(|l| l - qk_rope_head_dim)
                    })
                    .or_else(|| {
                        u32_optional(gguf, &key("attention.key_length")).map(|v| v as usize)
                    })
                    .unwrap_or(head_dim);
                // q_lora_rank is optional: absent / 0 ⇒ Q is a direct
                // `attn_q.weight` projection (DeepSeek-V2-Lite).
                let q_lora_rank = u32_optional(gguf, &key("attention.q_lora_rank"))
                    .filter(|&r| r > 0)
                    .map(|r| r as usize);
                let indexer = u32_optional(gguf, &key("attention.indexer.head_count"))
                    .filter(|&h| h > 0)
                    .zip(u32_optional(gguf, &key("attention.indexer.key_length")))
                    .zip(u32_optional(gguf, &key("attention.indexer.top_k")))
                    .filter(|((_, dim), top_k)| *top_k > 0 && (*dim as usize) >= qk_rope_head_dim)
                    .map(|((heads, dim), top_k)| MlaIndexerConfig {
                        heads: heads as usize,
                        dim: dim as usize,
                        top_k: top_k as usize,
                        types: crate::gen_arch::md_bool_array(
                            gguf,
                            &key("attention.indexer.types"),
                        )
                        .unwrap_or_default(),
                    });
                Some(MlaConfig {
                    q_lora_rank,
                    kv_lora_rank,
                    qk_nope_head_dim,
                    qk_rope_head_dim,
                    v_head_dim,
                    indexer,
                })
            }
            _ => None,
        };

        // Converters count a model's multi-token-prediction blocks in `block_count`
        // (`nextn_predict_layers`, the last blocks: GLM-5's blk.78 of 79, GLM-4.5 /
        // 4.6 / 4.7's blk.92 of 93, GLM-4.7-Flash's, re-converted DeepSeek V3's). Each
        // is a whole transformer block plus the draft head's projection, for
        // speculative decoding only — run as a main layer it adds one more block to the
        // residual stream. A trailing block counts as one where it carries the head
        // (`nextn.eh_proj`) or is not in the file at all (GLM-5.3-Flash ships it in an
        // `mtp-*.gguf` of its own); a declared count whose blocks are ordinary layers
        // keeps them. Hybrid models skip theirs in the forward
        // (`HybridConfig::nextn_predict_layers`).
        let n_layers = if hybrid.is_none() {
            let nextn = u32_optional(gguf, &key("nextn_predict_layers")).unwrap_or(0) as usize;
            let is_mtp = |l: usize| {
                gguf.tensor(&format!("blk.{l}.nextn.eh_proj.weight"))
                    .is_some()
                    || gguf.tensor(&format!("blk.{l}.attn_norm.weight")).is_none()
            };
            let mtp = (0..nextn.min(n_layers.saturating_sub(1)))
                .take_while(|&i| is_mtp(n_layers - 1 - i))
                .count();
            n_layers - mtp
        } else {
            n_layers
        };

        let hadamard = parse_hadamard(gguf)?;

        // RoPE context-extension scaling (`{arch}.rope.scaling.*`). Absent on
        // most models → `None` (positions use the baked `rope_theta`).
        let rope_scaling = parse_rope_scaling(gguf, &arch);
        let rope_scaling =
            if hybrid.is_none() && mla.is_none() && partial_rotary(head_dim, rope_dim) {
                fold_partial_rope(gguf, rope_scaling, head_dim, rope_dim, rope_theta)
            } else {
                with_rope_freq_factors(gguf, rope_scaling, head_dim, rope_dim)
            };
        // Gemma2 logit soft-capping + per-family scaling factors. Each is
        // `None` on models that don't declare it → no behavior change.
        let attn_logit_softcapping = f32_optional(gguf, &key("attn_logit_softcapping"));
        let final_logit_softcapping = f32_optional(gguf, &key("final_logit_softcapping"));
        let mut logit_scale = f32_optional(gguf, &key("logit_scale"));
        let mut embedding_scale = f32_optional(gguf, &key("embedding_scale"));
        let attention_scale = f32_optional(gguf, &key("attention.scale"));
        // Granite 3.x (dense / MoE; HF `GraniteForCausalLM` / `GraniteMoeForCausalLM`):
        // `residual_multiplier` scales each block's output before it is added
        // (`x += r · block(x)`), `logits_scaling` DIVIDES the logits (Cohere's
        // `logit_scale` multiplies), `embedding_multiplier` scales the embedding and
        // `attention_multiplier` replaces 1/√head_dim (folded into W_q at load,
        // `LlamaWeights::fold_attention_scale`). The residual scale is folded so that no
        // forward or device block carries it: the stream is held as x / r. Every block
        // reads the stream only through an RMSNorm (Granite has no q / k head norms), and
        // RMSNorm(x / r, eps / r²) = RMSNorm(x, eps), so the embedding enters as
        // embedding_scale / r and every norm takes eps / r²; each block's output then
        // adds unscaled. (MiniCPM writes the same keys with other meanings; not folded.)
        let mut rms_eps = rms_eps;
        if matches!(arch.as_str(), "granite" | "granitemoe" | "granitemoeshared") {
            logit_scale = logit_scale.filter(|&s| s > 0.0).map(|s| 1.0 / s);
            if let Some(r) = f32_optional(gguf, &key("residual_scale"))
                .filter(|&r| r.is_finite() && r > 0.0 && r != 1.0)
            {
                rms_eps /= r * r;
                embedding_scale = Some(embedding_scale.unwrap_or(1.0) / r);
            }
        }
        // Sliding-window attention span (Mistral/Gemma2/gpt-oss). `0` ⇒ none.
        let sliding_window =
            u32_optional(gguf, &key("attention.sliding_window")).filter(|&w| w > 0);
        // Layer alternation pattern (Gemma2/gpt-oss); absent ⇒ all-SWA (Mistral).
        let sliding_window_pattern =
            u32_optional(gguf, &key("attention.sliding_window_pattern")).filter(|&p| p > 0);
        // M5: multimodal RoPE dimension sections `[t, h, w]` (Qwen2-VL /
        // Qwen2.5-VL). Absent on text-only models → `None` (plain 1-D RoPE).
        // ggml pads the array to 4 with a trailing 0; strip trailing zeros.
        let rope_dimension_sections = u32_array_optional(gguf, &key("rope.dimension_sections"))
            .and_then(|v| normalize_rope_sections(&v));
        // Query temperature (Mistral 3 family): beta 0 or absent ⇒ none.
        let attn_temperature = f32_optional(gguf, &key("attention.temperature_scale"))
            .filter(|&b| b != 0.0 && b.is_finite())
            .and_then(|beta| {
                let len = u32_optional(gguf, &key("attention.temperature_length"))
                    .filter(|&l| l > 0)
                    .or_else(|| rope_scaling.as_ref().map(|s| s.orig_ctx).filter(|&l| l > 0))?;
                Some((beta, len))
            });

        let cfg = Self {
            arch,
            n_layers,
            n_heads,
            n_kv_heads,
            d_model,
            d_ff,
            head_dim,
            rope_dim,
            rope_theta,
            rms_eps,
            vocab_size,
            ctx_train,
            bos_token_id,
            eos_token_id,
            tie_word_embeddings,
            n_mtp_heads,
            moe,
            mla,
            hybrid,
            hadamard,
            rope_scaling,
            attn_logit_softcapping,
            final_logit_softcapping,
            logit_scale,
            embedding_scale,
            attention_scale,
            sliding_window,
            sliding_window_pattern,
            rope_dimension_sections,
            attn_temperature,
            // The model loader decides (`rope_native_interleaved`): it depends on the
            // backends, not on the file.
            rope_interleaved: false,
        };
        // Diagnostic: log key config values at load time so hybrid
        // model bugs can be quickly localized to a wrong-loaded constant.
        // (A log line, not stderr: the chat clients' built-in server prints
        // its load to the console the prompt then takes over.)
        tracing::debug!(
            "[CFG DUMP] arch={} n_layers={} d_model={} n_heads={} n_kv_heads={} \
             head_dim={} rope_dim={} rope_theta={} d_ff={} vocab={} moe={:?} mla={:?} hybrid={:?}",
            cfg.arch,
            cfg.n_layers,
            cfg.d_model,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.rope_dim,
            cfg.rope_theta,
            cfg.d_ff,
            cfg.vocab_size,
            cfg.moe,
            cfg.mla,
            cfg.hybrid,
        );
        Ok(cfg)
    }

    pub fn n_gqa(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("missing required GGUF metadata key: {0}")]
    Missing(&'static str),
    #[error("metadata key {0} has unexpected type")]
    BadType(String),
    #[error("invalid GGUF metadata: {0}")]
    Invalid(String),
}

/// Tensor-name suffixes whose input activations may legally be
/// Hadamard-folded (mirror of the reference implementation's
/// whitelist). A `prism.hadamard.weight_names` entry outside this
/// set means a rotation convention we haven't wired — hard error.
const HADAMARD_FOLDABLE_SUFFIXES: &[&str] = &[
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_qkv.weight",
    "attn_gate.weight",
    "attn_output.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
    "ssm_out.weight",
];

/// Parse + hard-validate `prism.hadamard.*`. Returns `Ok(None)` when
/// the version key is absent (non-Prism model). Every violation is a
/// hard error: the reference implementation refuses to run wrong
/// rotation math and so do we — a lenient fallback here would mean
/// silently garbled output.
fn parse_hadamard(gguf: &Gguf) -> Result<Option<HadamardConfig>, ConfigError> {
    let version = match u32_optional(gguf, "prism.hadamard.version") {
        None => return Ok(None),
        Some(v) => v,
    };
    let bad = |msg: String| ConfigError::Invalid(msg);
    if version != 1 {
        return Err(bad(format!(
            "unsupported prism.hadamard.version: {version}"
        )));
    }
    let block_size = u32_required(gguf, "prism.hadamard.block_size")? as usize;
    if block_size < 2 || !block_size.is_power_of_two() {
        return Err(bad(format!(
            "invalid prism.hadamard.block_size: {block_size}"
        )));
    }
    let transform = str_required(gguf, "prism.hadamard.transform")?;
    if transform != "normalized-sylvester-walsh-hadamard" {
        return Err(bad(format!(
            "unsupported prism.hadamard.transform: {transform}"
        )));
    }
    let axis = str_required(gguf, "prism.hadamard.axis")?;
    if axis != "input-last-dimension" {
        return Err(bad(format!("unsupported prism.hadamard.axis: {axis}")));
    }
    let sign_mode = str_required(gguf, "prism.hadamard.sign_mode")?;
    if sign_mode != "identity" && sign_mode != "explicit" {
        return Err(bad(format!(
            "unsupported prism.hadamard.sign_mode: {sign_mode}"
        )));
    }

    let weight_names = str_array(gguf, "prism.hadamard.weight_names")?;
    if weight_names.is_empty() {
        return Err(bad("prism.hadamard.weight_names is empty".into()));
    }
    let mut seen = std::collections::HashSet::new();
    for name in &weight_names {
        let ok = name == "output.weight"
            || HADAMARD_FOLDABLE_SUFFIXES
                .iter()
                .any(|suf| name.starts_with("blk.") && name.ends_with(suf));
        if !ok {
            return Err(bad(format!(
                "prism.hadamard.weight_names entry not on the foldable whitelist: {name}"
            )));
        }
        if !seen.insert(name.clone()) {
            return Err(bad(format!(
                "duplicate prism.hadamard.weight_names entry: {name}"
            )));
        }
    }
    // C2: gate/up foldedness must be PAIRED. The fused gate+up dispatch
    // (`matvec_tensor_gate_up_fused_dispatch`) feeds ONE activation to both
    // projections, so the Hadamard pre-rotation is applied (or not) to both
    // together — a model that folded only `ffn_gate` but not the sibling
    // `ffn_up` (or vice versa) would silently rotate one matmul's input and
    // not the other's → garbage output. The forward path only `debug_assert`s
    // this (`llama_arch.rs:336`); validate it at LOAD so a release build
    // refuses such a GGUF instead of mis-serving it. The substring swap covers
    // all three gate/up pairs (`ffn_gate.weight`↔`ffn_up.weight`,
    // `ffn_gate_exps`↔`ffn_up_exps`, `ffn_gate_shexp`↔`ffn_up_shexp`).
    for name in &weight_names {
        if name.contains("ffn_gate") {
            let sibling = name.replace("ffn_gate", "ffn_up");
            if !seen.contains(&sibling) {
                return Err(bad(format!(
                    "prism.hadamard.weight_names folds {name} but not its fused \
                     sibling {sibling} — gate/up foldedness must be paired"
                )));
            }
        } else if name.contains("ffn_up") {
            let sibling = name.replace("ffn_up", "ffn_gate");
            if !seen.contains(&sibling) {
                return Err(bad(format!(
                    "prism.hadamard.weight_names folds {name} but not its fused \
                     sibling {sibling} — gate/up foldedness must be paired"
                )));
            }
        }
    }
    let inverse_weight_names =
        str_array(gguf, "prism.hadamard.inverse_weight_names").unwrap_or_default();
    for name in &inverse_weight_names {
        if name != "token_embd.weight" {
            return Err(bad(format!(
                "prism.hadamard.inverse_weight_names supports only token_embd.weight, got {name}"
            )));
        }
    }

    let mut signs_by_width = std::collections::HashMap::new();
    if sign_mode == "explicit" {
        let widths = i32_array(gguf, "prism.hadamard.sign_widths")?;
        let values = i32_array(gguf, "prism.hadamard.sign_values")?;
        if widths.is_empty() {
            return Err(bad(
                "prism.hadamard.sign_mode is explicit but sign_widths is empty".into(),
            ));
        }
        let mut off = 0usize;
        for &w in &widths {
            if w <= 0 || (w as usize) % block_size != 0 {
                return Err(bad(format!("invalid prism.hadamard sign width: {w}")));
            }
            let w = w as usize;
            if off + w > values.len() {
                return Err(bad(format!(
                    "prism.hadamard.sign_values too short: need {} have {}",
                    off + w,
                    values.len()
                )));
            }
            let mut signs = Vec::with_capacity(w);
            for &v in &values[off..off + w] {
                match v {
                    1 => signs.push(1.0f32),
                    -1 => signs.push(-1.0f32),
                    other => {
                        return Err(bad(format!(
                            "prism.hadamard.sign_values entry must be ±1, got {other}"
                        )))
                    }
                }
            }
            if signs_by_width
                .insert(w, std::sync::Arc::new(signs))
                .is_some()
            {
                return Err(bad(format!("duplicate prism.hadamard sign width: {w}")));
            }
            off += w;
        }
        if off != values.len() {
            return Err(bad(format!(
                "prism.hadamard.sign_values length {} does not match sum of widths {}",
                values.len(),
                off
            )));
        }
    }

    let gdn_v_grouped = bool_optional(gguf, "prism.hadamard.gdn_v_grouped").unwrap_or(false);

    Ok(Some(HadamardConfig {
        block_size,
        weight_names,
        inverse_weight_names,
        signs_by_width,
        gdn_v_grouped,
    }))
}

fn str_required(gguf: &Gguf, key: &str) -> Result<String, ConfigError> {
    match gguf.metadata_get(key) {
        Some(MetadataValue::String(s)) => Ok(s.clone()),
        Some(_) => Err(ConfigError::BadType(key.to_string())),
        None => Err(ConfigError::Missing(Box::leak(
            key.to_string().into_boxed_str(),
        ))),
    }
}

fn str_array(gguf: &Gguf, key: &str) -> Result<Vec<String>, ConfigError> {
    match gguf.metadata_get(key) {
        Some(MetadataValue::Array(items)) => items
            .iter()
            .map(|v| match v {
                MetadataValue::String(s) => Ok(s.clone()),
                _ => Err(ConfigError::BadType(key.to_string())),
            })
            .collect(),
        Some(_) => Err(ConfigError::BadType(key.to_string())),
        None => Err(ConfigError::Missing(Box::leak(
            key.to_string().into_boxed_str(),
        ))),
    }
}

fn i32_array(gguf: &Gguf, key: &str) -> Result<Vec<i32>, ConfigError> {
    match gguf.metadata_get(key) {
        Some(MetadataValue::Array(items)) => items
            .iter()
            .map(|v| match v {
                MetadataValue::I32(x) => Ok(*x),
                MetadataValue::I64(x) if *x >= i32::MIN as i64 && *x <= i32::MAX as i64 => {
                    Ok(*x as i32)
                }
                MetadataValue::U32(x) if *x <= i32::MAX as u32 => Ok(*x as i32),
                _ => Err(ConfigError::BadType(key.to_string())),
            })
            .collect(),
        Some(_) => Err(ConfigError::BadType(key.to_string())),
        None => Err(ConfigError::Missing(Box::leak(
            key.to_string().into_boxed_str(),
        ))),
    }
}

/// Read a numeric array metadata value as `Vec<u32>`. Accepts the integer
/// element types a GGUF array can hold (U32/I32/U64/I64, non-negative and in
/// range). `None` when the key is absent or not an array; an element of the
/// wrong type is skipped (defensive — a malformed section array degrades to a
/// shorter one rather than failing the whole load). Used by M5 for
/// `{arch}.rope.dimension_sections`.
fn u32_array_optional(gguf: &Gguf, key: &str) -> Option<Vec<u32>> {
    match gguf.metadata_get(key)? {
        MetadataValue::Array(items) => Some(
            items
                .iter()
                .filter_map(|v| match v {
                    MetadataValue::U32(x) => Some(*x),
                    MetadataValue::I32(x) if *x >= 0 => Some(*x as u32),
                    MetadataValue::U64(x) if *x <= u32::MAX as u64 => Some(*x as u32),
                    MetadataValue::I64(x) if *x >= 0 && *x <= u32::MAX as i64 => Some(*x as u32),
                    _ => None,
                })
                .collect(),
        ),
        _ => None,
    }
}

/// M5: normalize a raw `rope.dimension_sections` array into the active axis
/// widths. ggml stores 4 entries `[t, h, w, e]` with the unused tail padded
/// to `0`; strip trailing zeros. Returns `None` when the array is empty or
/// all-zero (treat as "no M-RoPE" → plain 1-D RoPE). Pure, so the parse
/// contract is unit-tested host-agnostically.
fn normalize_rope_sections(raw: &[u32]) -> Option<Vec<u32>> {
    let mut end = raw.len();
    while end > 0 && raw[end - 1] == 0 {
        end -= 1;
    }
    if end == 0 {
        None
    } else {
        Some(raw[..end].to_vec())
    }
}

fn bool_optional(gguf: &Gguf, key: &str) -> Option<bool> {
    match gguf.metadata_get(key)? {
        MetadataValue::Bool(b) => Some(*b),
        _ => None,
    }
}

fn u32_required(gguf: &Gguf, key: &str) -> Result<u32, ConfigError> {
    match gguf.metadata_get(key) {
        Some(MetadataValue::U32(v)) => Ok(*v),
        Some(MetadataValue::U64(v)) if *v <= u32::MAX as u64 => Ok(*v as u32),
        Some(MetadataValue::I32(v)) if *v >= 0 => Ok(*v as u32),
        Some(MetadataValue::I64(v)) if *v >= 0 && *v <= u32::MAX as i64 => Ok(*v as u32),
        Some(_) => Err(ConfigError::BadType(key.to_string())),
        None => Err(ConfigError::Missing(Box::leak(
            key.to_string().into_boxed_str(),
        ))),
    }
}

/// The router's gating function: `{arch}.expert_gating_func` (ggml enum: 1 = softmax,
/// 2 = sigmoid). Without the key, sigmoid where the GGUF carries a routed selection bias
/// (`blk.N.exp_probs_b`) — that bias only exists beside sigmoid scores (DeepSeek-V3's
/// router: V3 / R1, Kimi K2, GLM-4.5+; ggml-org's GLM-4.7-Flash GGUF, a `deepseek2`, has
/// the bias and no key) — else softmax (DeepSeek-V2, Mixtral, Qwen-MoE).
pub(crate) fn expert_gating_sigmoid(gguf: &Gguf, arch: &str) -> bool {
    match u32_optional(gguf, &format!("{arch}.expert_gating_func")) {
        Some(f) => f == 2,
        None => gguf.tensors().iter().any(|t| {
            t.name.ends_with(".exp_probs_b.bias") || t.name.ends_with(".exp_probs_b.weight")
        }),
    }
}

fn u32_optional(gguf: &Gguf, key: &str) -> Option<u32> {
    u32_required(gguf, key).ok()
}

fn f32_optional(gguf: &Gguf, key: &str) -> Option<f32> {
    match gguf.metadata_get(key)? {
        MetadataValue::F32(v) => Some(*v),
        MetadataValue::F64(v) => Some(*v as f32),
        _ => None,
    }
}

fn str_optional(gguf: &Gguf, key: &str) -> Option<String> {
    match gguf.metadata_get(key)? {
        MetadataValue::String(s) => Some(s.clone()),
        _ => None,
    }
}

/// Parse `{arch}.rope.scaling.*` into a [`RopeScaling`], or `None` when the
/// model declares no scaling scheme (`type` absent / `"none"` / unknown).
pub(crate) fn parse_rope_scaling(gguf: &Gguf, arch: &str) -> Option<RopeScaling> {
    let key = |s: &str| format!("{arch}.{s}");
    let kind = match str_optional(gguf, &key("rope.scaling.type"))?.as_str() {
        "linear" => RopeScalingKind::Linear,
        "yarn" => RopeScalingKind::Yarn,
        "longrope" => RopeScalingKind::LongRope,
        // llama.cpp emits "none" for unscaled; "dynamic"/"ntk" for NTK-aware;
        // "llama3" for the Llama-3.1 piecewise frequency smoothing.
        "dynamic" | "ntk" => RopeScalingKind::Ntk,
        "llama3" => RopeScalingKind::Llama3,
        _ => return None,
    };
    Some(RopeScaling {
        kind,
        factor: f32_optional(gguf, &key("rope.scaling.factor")).unwrap_or(1.0),
        orig_ctx: u32_optional(gguf, &key("rope.scaling.original_context_length")).unwrap_or(0),
        attn_factor: f32_optional(gguf, &key("rope.scaling.attn_factor")).unwrap_or(1.0),
        mscale_all_dim: (!arch.starts_with("deepseek"))
            .then(|| f32_optional(gguf, &key("rope.scaling.yarn_log_multiplier")))
            .flatten(),
        // Newer GGUFs name the ramp bounds `yarn_beta_fast` / `yarn_beta_slow`.
        beta_fast: f32_optional(gguf, &key("rope.scaling.beta_fast"))
            .or_else(|| f32_optional(gguf, &key("rope.scaling.yarn_beta_fast")))
            .unwrap_or(32.0),
        beta_slow: f32_optional(gguf, &key("rope.scaling.beta_slow"))
            .or_else(|| f32_optional(gguf, &key("rope.scaling.yarn_beta_slow")))
            .unwrap_or(1.0),
        low_freq_factor: f32_optional(gguf, &key("rope.scaling.low_freq_factor")).unwrap_or(1.0),
        high_freq_factor: f32_optional(gguf, &key("rope.scaling.high_freq_factor")).unwrap_or(4.0),
        freq_factors: None,
    })
}

/// A PARTIAL rotation: only the first `rope_dim` of each head's `head_dim` dims are
/// rotated (half-split pairs `(i, i + rope_dim/2)`), the rest pass through — GLM-4.5 /
/// 4.6 / 4.7 (64 of 128). Every attention path of a dense / MoE model here rotates
/// the full head, so such a model is FOLDED into a full rotation at load: each head's
/// q / k rows (+ biases, head norms) are reordered so a rotated pair sits at a full
/// pair `(i, i + head_dim/2)` and the pass-through dims fill the other pairs
/// (`llama_arch::partial_rope_perm`), and those other pairs turn at frequency 0
/// ([`fold_partial_rope`]'s factor table). q and k move alike, so q·k is the partial
/// rotation's exactly; V and O are untouched. (Hybrid models rotate partially in their
/// own forward; MLA's rope slice is a head of its own.)
pub(crate) fn partial_rotary(head_dim: usize, rope_dim: usize) -> bool {
    rope_dim > 0 && rope_dim < head_dim && rope_dim % 2 == 0 && head_dim % 2 == 0
}

/// The RoPE scaling of a [`partial_rotary`] model folded into a full rotation: a
/// per-frequency divisor table (`RopeScaling::freq_factors`, which every backend's
/// inverse-frequency table takes) under which full-width pair `p` turns at the
/// partial rotation's frequency `p` — its own scaling applied over `rope_dim`, and a
/// `rope_freqs.weight` table of `rope_dim / 2` factors too — and every pair past
/// `rope_dim / 2` at 0 (an infinite divisor: cos 1, sin 0).
pub(crate) fn fold_partial_rope(
    gguf: &Gguf,
    scaling: Option<RopeScaling>,
    head_dim: usize,
    rope_dim: usize,
    rope_theta: f32,
) -> Option<RopeScaling> {
    // The partial rotation's own scaling (+ a `rope_freqs` table sized for it).
    let part = with_rope_freq_factors(gguf, scaling, rope_dim, rope_dim);
    Some(fold_partial_scaling(part, head_dim, rope_dim, rope_theta))
}

/// [`fold_partial_rope`] past the GGUF read: `part` is the partial rotation's own
/// scaling, over `rope_dim`.
pub(crate) fn fold_partial_scaling(
    part: Option<RopeScaling>,
    head_dim: usize,
    rope_dim: usize,
    rope_theta: f32,
) -> RopeScaling {
    let rh = rope_dim / 2;
    let want = crate::accel::rope_inv_freq_table_scaled(rope_dim, rope_theta, part.as_ref());
    let base = crate::accel::rope_inv_freq_table(head_dim, rope_theta);
    let factors: Vec<f32> = base
        .iter()
        .enumerate()
        .map(|(p, &b)| match want.get(p) {
            Some(&w) if p < rh && w > 0.0 => (b as f64 / w as f64) as f32,
            _ => f32::INFINITY,
        })
        .collect();
    let mut s = part.unwrap_or(RopeScaling {
        kind: RopeScalingKind::None,
        factor: 1.0,
        orig_ctx: 0,
        attn_factor: 1.0,
        mscale_all_dim: None,
        beta_fast: 32.0,
        beta_slow: 1.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        freq_factors: None,
    });
    s.freq_factors = Some(factors);
    s
}

/// Attach the GGUF `rope_freqs.weight` table to the model's RoPE scaling: frequency
/// i rotates at `base_i / factor_i`. Llama-3.1 / 3.2 / 3.3 GGUFs store their llama3
/// frequency smoothing this way — precomputed, with no `rope.scaling.*` metadata —
/// and a load that ignored it rotated the low-frequency dims up to `factor` (32 on
/// Llama-3.2) times too fast. Ignored (with a note) unless it has one entry per
/// frequency of a full-width rotation (`rope_dim == head_dim`, `head_dim / 2`
/// entries), every one finite and positive; an all-ones table changes nothing.
pub(crate) fn with_rope_freq_factors(
    gguf: &Gguf,
    scaling: Option<RopeScaling>,
    head_dim: usize,
    rope_dim: usize,
) -> Option<RopeScaling> {
    const NAME: &str = "rope_freqs.weight";
    // No table: the scaling stands as parsed. (A `?` here returned `None` and dropped
    // every YaRN / linear / NTK scaling of a file without `rope_freqs` — Ministral 3,
    // Qwen YaRN, Gemma 3's linear 8 — rotating them unscaled.)
    let Some(info) = gguf.tensor(NAME) else {
        return scaling;
    };
    let n = info.element_count() as usize;
    if rope_dim != head_dim || n * 2 != head_dim {
        eprintln!(
            "[rope] {NAME}: {n} factors for head_dim {head_dim} / rope_dim {rope_dim} — not \
             one per frequency of a full rotation; ignored"
        );
        return scaling;
    }
    let t = match rustllama_tensor::Tensor::from_gguf(gguf, NAME, rustllama_tensor::Dtype::F32) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("[rope] {NAME}: unreadable ({e}); ignored");
            return scaling;
        }
    };
    let f = rustllama_tensor::as_slice_f32(&t).to_vec();
    if f.iter().any(|&x| !(x.is_finite() && x > 0.0)) {
        eprintln!("[rope] {NAME}: a non-finite or non-positive factor; ignored");
        return scaling;
    }
    if f.iter().all(|&x| x == 1.0) {
        return scaling;
    }
    let mut s = scaling.unwrap_or(RopeScaling {
        kind: RopeScalingKind::None,
        factor: 1.0,
        orig_ctx: 0,
        attn_factor: 1.0,
        mscale_all_dim: None,
        beta_fast: 32.0,
        beta_slow: 1.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        freq_factors: None,
    });
    s.freq_factors = Some(f);
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::normalize_rope_sections;

    /// M5: the `rope.dimension_sections` parse contract. ggml pads the array
    /// to 4 with trailing zeros; those are stripped, and an empty / all-zero
    /// array degrades to `None` (no M-RoPE → plain 1-D RoPE).
    #[test]
    fn rope_dimension_sections_normalization() {
        // Qwen2-VL / Qwen2.5-VL: [t, h, w, 0] → [t, h, w].
        assert_eq!(
            normalize_rope_sections(&[16, 24, 24, 0]),
            Some(vec![16, 24, 24])
        );
        // Already-tight 3-element form is preserved verbatim.
        assert_eq!(
            normalize_rope_sections(&[16, 24, 24]),
            Some(vec![16, 24, 24])
        );
        // Multiple trailing zeros all stripped.
        assert_eq!(normalize_rope_sections(&[8, 8, 0, 0]), Some(vec![8, 8]));
        // Empty / all-zero → None.
        assert_eq!(normalize_rope_sections(&[]), None);
        assert_eq!(normalize_rope_sections(&[0, 0, 0, 0]), None);
        // Interior zero is NOT stripped (only the trailing run is).
        assert_eq!(
            normalize_rope_sections(&[16, 0, 24, 0]),
            Some(vec![16, 0, 24])
        );
    }
}
