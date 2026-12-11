//! A HF `config.json` as the GGUF metadata the loaders read.
//!
//! Each supported `model_type` names the GGUF architecture whose forward runs it and
//! writes the `{arch}.*` keys that architecture's GGUF carries, from the HF semantics of
//! the config fields (the transformers modeling code is the reference for what a field
//! means; nothing here comes from another converter).

use serde_json::Value;

use crate::MetadataValue;

use super::{err_msg, MlxResult};

/// How a family names a layer's norms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NormStyle {
    /// `input_layernorm` before attention, `post_attention_layernorm` before the FFN.
    Pre,
    /// Gemma 2 / 3: norms before AND after each of attention and the FFN.
    GemmaSandwich,
    /// GLM-4: `post_self_attn_layernorm` / `post_mlp_layernorm` after them,
    /// `post_attention_layernorm` before the FFN.
    GlmSandwich,
}

/// What the importer needs to know about the model, beyond its metadata.
#[derive(Debug, Clone)]
pub(crate) struct Plan {
    pub arch: String,
    pub meta: Vec<(String, MetadataValue)>,
    /// The GGUF architecture stores q / k for the INTERLEAVED rotation (HF stores
    /// them half-split): each head's rows are reordered at import.
    pub interleave_qk: bool,
    /// Gemma 1-3's RMSNorm multiplies by `1 + w`; the GGUF holds `1 + w`.
    pub norm_plus_one: bool,
    pub norms: NormStyle,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub n_experts: usize,
    pub tie_embeddings: bool,
    /// Llama-3.1+ / LongRoPE: the per-frequency divisors, as the GGUF's
    /// `rope_freqs.weight` (f32, one per rotation pair).
    pub rope_freqs: Option<Vec<f32>>,
    /// The vocabulary size the embedding has.
    pub vocab_size: usize,
    /// Gated DeltaNet layers (Qwen3.5, Qwen3-Next): their head geometry.
    pub hybrid: Option<Hybrid>,
}

/// The linear-attention (Gated DeltaNet) geometry of a hybrid model.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Hybrid {
    /// Key heads (q and k share them).
    pub n_k: usize,
    /// Value heads, a multiple of `n_k`.
    pub n_v: usize,
    pub dk: usize,
    pub dv: usize,
}

/// The `config.json` of the text model: a multimodal checkpoint's `text_config`, with the
/// top level's keys where the text config lacks them.
pub(crate) fn text_config(root: &Value) -> Value {
    match root.get("text_config").filter(|t| t.is_object()) {
        Some(t) => {
            let mut merged = t.clone();
            if let (Some(m), Some(r)) = (merged.as_object_mut(), root.as_object()) {
                for (k, v) in r {
                    if k != "text_config" && !m.contains_key(k) {
                        m.insert(k.clone(), v.clone());
                    }
                }
            }
            merged
        }
        None => root.clone(),
    }
}

struct C<'a>(&'a Value);

impl C<'_> {
    fn u(&self, k: &str) -> Option<u64> {
        let v = self.0.get(k)?;
        v.as_u64().or_else(|| {
            v.as_f64()
                .filter(|f| f.fract() == 0.0 && *f >= 0.0)
                .map(|f| f as u64)
        })
    }
    fn f(&self, k: &str) -> Option<f64> {
        self.0.get(k)?.as_f64()
    }
    fn b(&self, k: &str) -> Option<bool> {
        self.0.get(k)?.as_bool()
    }
    fn s(&self, k: &str) -> Option<&str> {
        self.0.get(k)?.as_str()
    }
    fn req(&self, k: &str) -> MlxResult<u64> {
        self.u(k)
            .ok_or_else(|| err_msg(format!("config.json: no integer `{k}`")))
    }
    /// A rope parameter: the top-level key, or the newer `rope_parameters` block's.
    fn rope(&self, k: &str) -> Option<f64> {
        self.f(k)
            .or_else(|| self.0.get("rope_parameters")?.get(k)?.as_f64())
    }
    fn rope_scaling(&self) -> Option<&Value> {
        self.0
            .get("rope_scaling")
            .filter(|v| v.is_object())
            .or_else(|| self.0.get("rope_parameters").filter(|v| v.is_object()))
    }
}

/// The `model_type` of the text model.
pub(crate) fn model_type(cfg: &Value) -> Option<String> {
    cfg.get("model_type")
        .and_then(|v| v.as_str())
        .map(str::to_string)
}

/// Build the plan for `cfg` (the text config).
pub(crate) fn plan(cfg: &Value, name: &str) -> MlxResult<Plan> {
    let c = C(cfg);
    let mt = model_type(cfg).ok_or_else(|| err_msg("config.json: no model_type".into()))?;
    let (arch, interleave_qk, norms, norm_plus_one) = match mt.as_str() {
        "llama" | "mistral" | "mixtral" => ("llama", true, NormStyle::Pre, false),
        "granite" => ("granite", true, NormStyle::Pre, false),
        "granitemoe" => ("granitemoe", true, NormStyle::Pre, false),
        "smollm3" => ("smollm3", true, NormStyle::Pre, false),
        "qwen2" => ("qwen2", false, NormStyle::Pre, false),
        "qwen3" => ("qwen3", false, NormStyle::Pre, false),
        "qwen2_moe" => ("qwen2moe", false, NormStyle::Pre, false),
        "qwen3_moe" => ("qwen3moe", false, NormStyle::Pre, false),
        "phi3" => ("phi3", false, NormStyle::Pre, false),
        "gemma" => ("gemma", false, NormStyle::Pre, true),
        "gemma2" => ("gemma2", false, NormStyle::GemmaSandwich, true),
        "gemma3" | "gemma3_text" => ("gemma3", false, NormStyle::GemmaSandwich, true),
        "glm4" => ("glm4", false, NormStyle::GlmSandwich, false),
        "deepseek_v2" | "deepseek_v3" => ("deepseek2", false, NormStyle::Pre, false),
        // Qwen3.5 / Qwen3-Next: three Gated DeltaNet layers, then one of gated
        // attention. Their RMSNorms multiply by `1 + w` in HF's checkpoints, which a
        // checkpoint MLX converted already holds (`norm_plus_one` is decided per
        // directory, from the conv1d layout: see `open_dir`).
        "qwen3_5" | "qwen3_5_text" => ("qwen35", false, NormStyle::Pre, false),
        "qwen3_5_moe" | "qwen3_5_moe_text" => ("qwen35moe", false, NormStyle::Pre, false),
        "qwen3_next" => ("qwen3next", false, NormStyle::Pre, false),
        other => {
            return Err(err_msg(format!(
                "model_type `{other}` is not supported by the safetensors importer"
            )))
        }
    };
    // SmolLM3 leaves RoPE out of every fourth layer (`no_rope_layers[l] == 0`), which
    // no forward here does: refuse rather than rotate those layers.
    if mt == "smollm3"
        && cfg
            .get("no_rope_layers")
            .and_then(|v| v.as_array())
            .is_some_and(|l| l.iter().any(|x| x.as_u64() == Some(0)))
    {
        return Err(err_msg(
            "SmolLM3's NoPE layers (`no_rope_layers`) are not supported by this runtime".into(),
        ));
    }
    let a = |k: &str| format!("{arch}.{k}");
    let mut meta: Vec<(String, MetadataValue)> = Vec::new();
    let mut put = |k: String, v: MetadataValue| meta.push((k, v));
    let u32v = |v: u64| MetadataValue::U32(v as u32);
    let f32v = |v: f64| MetadataValue::F32(v as f32);

    put(
        "general.architecture".into(),
        MetadataValue::String(arch.into()),
    );
    put("general.name".into(), MetadataValue::String(name.into()));
    put(
        "general.file_type".into(),
        MetadataValue::String("safetensors".into()),
    );

    let n_layers = c.req("num_hidden_layers")? as usize;
    let d = c.req("hidden_size")? as usize;
    let n_heads = c.req("num_attention_heads")? as usize;
    let n_kv_heads = c.u("num_key_value_heads").unwrap_or(n_heads as u64) as usize;
    let head_dim = c.u("head_dim").map_or(d / n_heads.max(1), |v| v as usize);
    let vocab_size = c.req("vocab_size")? as usize;
    let ctx = c.u("max_position_embeddings").unwrap_or(4096);
    let mut d_ff = c.u("intermediate_size").unwrap_or(0) as usize;

    put(a("block_count"), u32v(n_layers as u64));
    put(a("embedding_length"), u32v(d as u64));
    put(a("attention.head_count"), u32v(n_heads as u64));
    put(a("attention.head_count_kv"), u32v(n_kv_heads as u64));
    put(a("attention.key_length"), u32v(head_dim as u64));
    put(a("attention.value_length"), u32v(head_dim as u64));
    put(a("vocab_size"), u32v(vocab_size as u64));
    let eps = c
        .f("rms_norm_eps")
        .or_else(|| c.f("layer_norm_epsilon"))
        .or_else(|| c.f("layer_norm_eps"))
        .unwrap_or(1e-6);
    put(a("attention.layer_norm_rms_epsilon"), f32v(eps));
    let theta = c.rope("rope_theta").unwrap_or(10_000.0);
    put(a("rope.freq_base"), f32v(theta));

    // Partial rotation (GLM-4: half of each head; Phi-4-mini: 3/4).
    let rope_dim = match c.rope("partial_rotary_factor") {
        Some(p) if p > 0.0 && p < 1.0 => ((head_dim as f64 * p).round() as usize) & !1,
        _ => head_dim,
    };
    put(a("rope.dimension_count"), u32v(rope_dim as u64));
    // Multimodal RoPE's [t, h, w] sections (rotation pairs per position axis). A text
    // position advances all three alike, so they only matter for image tokens.
    let sections = c
        .rope_scaling()
        .and_then(|r| r.get("mrope_section"))
        .and_then(|v| v.as_array())
        .map(|v| v.iter().filter_map(|x| x.as_i64()).collect::<Vec<_>>());
    if let Some(mut s) = sections.filter(|s| !s.is_empty() && s.len() <= 4) {
        s.resize(4, 0);
        put(
            a("rope.dimension_sections"),
            MetadataValue::Array(
                s.into_iter()
                    .map(|x| MetadataValue::I32(x as i32))
                    .collect(),
            ),
        );
    }

    let tie_embeddings = c
        .b("tie_word_embeddings")
        .unwrap_or(matches!(arch, "gemma" | "gemma2" | "gemma3"));

    // RoPE scaling.
    let mut rope_freqs = None;
    let mut ctx_out = ctx;
    if let Some(rs) = c.rope_scaling() {
        let rc = C(rs);
        let kind = rc
            .s("rope_type")
            .or_else(|| rc.s("type"))
            .unwrap_or("default");
        let factor = rc.f("factor").unwrap_or(1.0);
        let orig = rc
            .u("original_max_position_embeddings")
            .or_else(|| c.u("original_max_position_embeddings"));
        match kind {
            "default" => {}
            "linear" => {
                put(
                    a("rope.scaling.type"),
                    MetadataValue::String("linear".into()),
                );
                put(a("rope.scaling.factor"), f32v(factor));
            }
            "llama3" => {
                // The llama3 smoothing as per-frequency divisors: a frequency whose
                // wavelength is short keeps its speed, a long one turns `factor` times
                // slower, the band between blends (transformers'
                // `_compute_llama3_parameters`: f' = (1 - s) f / factor + s f).
                let low = rc.f("low_freq_factor").unwrap_or(1.0);
                let high = rc.f("high_freq_factor").unwrap_or(4.0);
                let old = orig.unwrap_or(8192) as f64;
                let (low_wl, high_wl) = (old / low, old / high);
                let factors = (0..rope_dim / 2)
                    .map(|i| {
                        let freq = 1.0 / theta.powf(2.0 * i as f64 / rope_dim as f64);
                        let wl = 2.0 * std::f64::consts::PI / freq;
                        let div = if wl < high_wl {
                            1.0
                        } else if wl > low_wl {
                            factor
                        } else {
                            let s = (old / wl - low) / (high - low);
                            1.0 / ((1.0 - s) / factor + s)
                        };
                        div as f32
                    })
                    .collect();
                rope_freqs = Some(factors);
            }
            "yarn" => {
                put(a("rope.scaling.type"), MetadataValue::String("yarn".into()));
                put(a("rope.scaling.factor"), f32v(factor));
                if let Some(o) = orig {
                    put(a("rope.scaling.original_context_length"), u32v(o));
                }
                if let Some(v) = rc.f("beta_fast") {
                    put(a("rope.scaling.yarn_beta_fast"), f32v(v));
                }
                if let Some(v) = rc.f("beta_slow") {
                    put(a("rope.scaling.yarn_beta_slow"), f32v(v));
                }
                if let Some(v) = rc.f("attention_factor") {
                    put(a("rope.scaling.attn_factor"), f32v(v));
                }
                if arch == "deepseek2" {
                    // DeepSeek's mscale: `0.1 * mscale_all_dim` multiplies ln(factor).
                    if let Some(m) = rc.f("mscale_all_dim") {
                        put(a("rope.scaling.yarn_log_multiplier"), f32v(0.1 * m));
                    }
                } else if let Some(m) = rc.f("mscale_all_dim") {
                    put(a("rope.scaling.yarn_log_multiplier"), f32v(m));
                }
            }
            "longrope" | "su" => {
                // Phi-3's LongRoPE: per-frequency divisors (`short_factor` up to the
                // original window, `long_factor` past it) and cos / sin scaled by
                // sqrt(1 + ln(L / L0) / ln(L0)). The short factors are the ones that
                // hold up to the original window, which bounds the trained context
                // offered here.
                let o = orig.unwrap_or(4096);
                let short: Vec<f32> = rs
                    .get("short_factor")
                    .and_then(|v| v.as_array())
                    .map(|v| {
                        v.iter()
                            .filter_map(|x| x.as_f64())
                            .map(|x| x as f32)
                            .collect()
                    })
                    .unwrap_or_default();
                if short.len() * 2 == rope_dim {
                    rope_freqs = Some(short);
                }
                let scale = ctx as f64 / o as f64;
                if scale > 1.0 {
                    let af = (1.0 + scale.ln() / (o as f64).ln()).sqrt();
                    put(
                        a("rope.scaling.type"),
                        MetadataValue::String("longrope".into()),
                    );
                    put(a("rope.scaling.factor"), f32v(scale));
                    put(a("rope.scaling.original_context_length"), u32v(o));
                    put(a("rope.scaling.attn_factor"), f32v(af));
                    put(a("rope.scaling.yarn_log_multiplier"), f32v(1.0));
                }
                ctx_out = ctx.min(o);
            }
            "dynamic" => {}
            other => {
                return Err(err_msg(format!(
                    "rope_scaling type `{other}` is not supported by the safetensors importer"
                )))
            }
        }
    }
    put(a("context_length"), u32v(ctx_out));

    // Mixture of experts.
    let n_experts = c
        .u("num_experts")
        .or_else(|| c.u("num_local_experts"))
        .or_else(|| c.u("n_routed_experts"))
        .unwrap_or(0) as usize;
    if n_experts > 0 {
        put(a("expert_count"), u32v(n_experts as u64));
        put(
            a("expert_used_count"),
            u32v(c.u("num_experts_per_tok").unwrap_or(2)),
        );
        let eff = c.u("moe_intermediate_size").unwrap_or(d_ff as u64);
        put(a("expert_feed_forward_length"), u32v(eff));
        if let Some(sh) = c.u("shared_expert_intermediate_size") {
            put(a("expert_shared_feed_forward_length"), u32v(sh));
        }
        if let Some(n) = c.u("n_shared_experts") {
            put(a("expert_shared_count"), u32v(n));
        }
        if let Some(b) = c.b("norm_topk_prob") {
            put(a("expert_weights_norm"), MetadataValue::Bool(b));
        }
        if let Some(s) = c.f("routed_scaling_factor") {
            put(a("expert_weights_scale"), f32v(s));
        }
        match c.s("scoring_func") {
            Some("sigmoid") => put(a("expert_gating_func"), u32v(2)),
            Some("softmax") => put(a("expert_gating_func"), u32v(1)),
            _ => {}
        }
        if let Some(g) = c.u("n_group") {
            put(a("expert_group_count"), u32v(g));
        }
        if let Some(g) = c.u("topk_group") {
            put(a("expert_group_used_count"), u32v(g));
        }
        if let Some(k) = c.u("first_k_dense_replace") {
            put(a("leading_dense_block_count"), u32v(k));
        }
        // Qwen-MoE's every-layer routing; a sparse step or MLP-only layers would need a
        // per-layer FFN plan the importer does not write.
        let step = c.u("decoder_sparse_step").unwrap_or(1);
        let mlp_only = cfg
            .get("mlp_only_layers")
            .and_then(|v| v.as_array())
            .is_some_and(|v| !v.is_empty());
        if step != 1 || mlp_only {
            return Err(err_msg(
                "MoE with decoder_sparse_step != 1 or mlp_only_layers is not supported".into(),
            ));
        }
        if d_ff == 0 {
            d_ff = eff as usize;
        }
    }
    put(a("feed_forward_length"), u32v(d_ff as u64));

    // Multi-head latent attention (DeepSeek V2 / V3).
    if arch == "deepseek2" {
        let kvr = c.req("kv_lora_rank")?;
        put(a("attention.kv_lora_rank"), u32v(kvr));
        if let Some(q) = c.u("q_lora_rank") {
            put(a("attention.q_lora_rank"), u32v(q));
        }
        let nope = c.req("qk_nope_head_dim")?;
        let rope = c.req("qk_rope_head_dim")?;
        let v = c.req("v_head_dim")?;
        // Replace the GQA widths written above.
        meta_set(&mut meta, &a("attention.key_length"), u32v(nope + rope));
        meta_set(&mut meta, &a("attention.value_length"), u32v(v));
        meta_set(&mut meta, &a("rope.dimension_count"), u32v(rope));
    }

    // Family extras.
    match arch {
        "gemma2" | "gemma3" => {
            if let Some(w) = c.u("sliding_window") {
                meta.push((a("attention.sliding_window"), u32v(w)));
            }
            if let Some(types) = cfg.get("layer_types").and_then(|v| v.as_array()) {
                let sliding: Vec<MetadataValue> = types
                    .iter()
                    .map(|t| MetadataValue::Bool(t.as_str() == Some("sliding_attention")))
                    .collect();
                if sliding.len() == n_layers {
                    meta.push((
                        a("attention.sliding_window_pattern"),
                        MetadataValue::Array(sliding),
                    ));
                }
            } else if let Some(p) = c.u("sliding_window_pattern") {
                meta.push((a("attention.sliding_window_pattern"), u32v(p)));
            }
            if let Some(f) = c.f("rope_local_base_freq") {
                meta.push((a("rope.freq_base_swa"), f32v(f)));
            }
            if let Some(q) = c.f("query_pre_attn_scalar") {
                meta.push((
                    a("attention.scale"),
                    MetadataValue::F32(1.0 / (q as f32).sqrt()),
                ));
            }
            for k in ["attn_logit_softcapping", "final_logit_softcapping"] {
                if let Some(v) = c.f(k) {
                    meta.push((a(k), f32v(v)));
                }
            }
        }
        "granite" | "granitemoe" => {
            for (hf, key) in [
                ("embedding_multiplier", "embedding_scale"),
                ("residual_multiplier", "residual_scale"),
                ("attention_multiplier", "attention.scale"),
                ("logits_scaling", "logit_scale"),
            ] {
                if let Some(v) = c.f(hf) {
                    meta.push((a(key), f32v(v)));
                }
            }
        }
        _ => {}
    }

    // Gated DeltaNet geometry. Key heads are q / k's, value heads v / z / a / b's; the
    // state of a value head is `dk x dv`.
    let mut hybrid = None;
    if matches!(arch, "qwen35" | "qwen35moe" | "qwen3next") {
        let n_k = c.req("linear_num_key_heads")? as usize;
        let n_v = c.req("linear_num_value_heads")? as usize;
        let dk = c.req("linear_key_head_dim")? as usize;
        let dv = c.req("linear_value_head_dim")? as usize;
        if n_k == 0 || !n_v.is_multiple_of(n_k) {
            return Err(err_msg(format!(
                "config.json: {n_v} linear value heads over {n_k} key heads"
            )));
        }
        // Every `interval`-th layer is full attention; `layer_types` spells it out.
        let interval = c.u("full_attention_interval").unwrap_or(4);
        if let Some(types) = cfg.get("layer_types").and_then(|v| v.as_array()) {
            let off = types.iter().enumerate().any(|(l, t)| {
                (t.as_str() == Some("full_attention")) != (l as u64 + 1).is_multiple_of(interval)
            });
            if off {
                return Err(err_msg(format!(
                    "config.json: layer_types do not follow full_attention_interval {interval}"
                )));
            }
        }
        meta.push((a("full_attention_interval"), u32v(interval)));
        meta.push((a("ssm.state_size"), u32v(dk as u64)));
        meta.push((
            a("ssm.conv_kernel"),
            u32v(c.u("linear_conv_kernel_dim").unwrap_or(4)),
        ));
        meta.push((a("ssm.group_count"), u32v(n_k as u64)));
        meta.push((a("ssm.time_step_rank"), u32v(n_v as u64)));
        meta.push((a("ssm.inner_size"), u32v((n_v * dv) as u64)));
        hybrid = Some(Hybrid { n_k, n_v, dk, dv });
    }

    Ok(Plan {
        arch: arch.into(),
        meta,
        interleave_qk,
        norm_plus_one,
        norms,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        d_ff,
        n_experts,
        tie_embeddings,
        rope_freqs,
        vocab_size,
        hybrid,
    })
}

fn meta_set(meta: &mut Vec<(String, MetadataValue)>, k: &str, v: MetadataValue) {
    match meta.iter_mut().find(|(n, _)| n == k) {
        Some(e) => e.1 = v,
        None => meta.push((k.to_string(), v)),
    }
}
