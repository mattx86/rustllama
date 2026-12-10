//! HF tensor names → GGUF tensor names.

use super::config::{NormStyle, Plan};

/// Where a source tensor goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Dest {
    /// One GGUF tensor.
    One(String),
    /// A fused projection: consecutive row ranges, each a GGUF tensor of its own.
    Split(Vec<(String, u64)>),
    /// One expert's matrix of a GGUF expert stack (`ffn_*_exps`).
    Expert { name: String, expert: usize },
}

/// The checkpoint's name with a multimodal wrapper's prefix taken off: `model.X` /
/// `lm_head.X` for the text model, `None` for the tensors of a vision / audio tower or a
/// projector (not read) and for buffers (`rotary_emb.inv_freq`).
pub(crate) fn canonical(name: &str) -> Option<String> {
    for skip in [
        "vision_tower.",
        "vision_model.",
        "multi_modal_projector.",
        "model.vision_tower.",
        "model.vision_model.",
        "model.multi_modal_projector.",
        "audio_tower.",
        "model.audio_tower.",
        "visual.",
        "model.visual.",
    ] {
        if name.starts_with(skip) {
            return None;
        }
    }
    if name.ends_with("rotary_emb.inv_freq") {
        return None;
    }
    let n = if let Some(r) = name.strip_prefix("language_model.model.") {
        format!("model.{r}")
    } else if let Some(r) = name.strip_prefix("model.language_model.") {
        format!("model.{r}")
    } else if let Some(r) = name.strip_prefix("language_model.lm_head.") {
        format!("lm_head.{r}")
    } else if let Some(r) = name.strip_prefix("language_model.") {
        if r.starts_with("layers.") || r.starts_with("embed_tokens.") || r.starts_with("norm.") {
            format!("model.{r}")
        } else {
            r.to_string()
        }
    } else {
        name.to_string()
    };
    Some(n)
}

/// The GGUF destination of the canonical tensor `name` (`.weight` / `.bias` /
/// `.e_score_correction_bias`), or `None` where the importer does not read it.
pub(crate) fn map(p: &Plan, name: &str) -> Option<Dest> {
    let one = |s: String| Some(Dest::One(s));
    match name {
        "model.embed_tokens.weight" => return one("token_embd.weight".into()),
        "model.norm.weight" => return one("output_norm.weight".into()),
        "lm_head.weight" => {
            return (!p.tie_embeddings).then(|| Dest::One("output.weight".into()));
        }
        _ => {}
    }
    let rest = name.strip_prefix("model.layers.")?;
    let (idx, rest) = rest.split_once('.')?;
    let l: usize = idx.parse().ok()?;
    if l >= p.n_layers {
        // Multi-token-prediction layers past the stack (DeepSeek V3's).
        return None;
    }
    let (stem, suffix) = rest.rsplit_once('.')?;
    let blk = |g: &str| format!("blk.{l}.{g}.{suffix}");
    let g = |g: &str| Some(Dest::One(blk(g)));

    // Gated DeltaNet layers (Qwen3.5 / Qwen3-Next). Qwen3-Next's checkpoints fuse q / k /
    // v / z and b / a per key head (`ssm_in` / `ssm_ba`), which the hybrid loader splits.
    if p.hybrid.is_some() {
        match (stem, suffix) {
            ("linear_attn", "A_log") => return Some(Dest::One(format!("blk.{l}.ssm_a"))),
            ("linear_attn", "dt_bias") => return Some(Dest::One(format!("blk.{l}.ssm_dt.bias"))),
            ("post_attention_layernorm", _) => return g("post_attention_norm"),
            _ => {}
        }
        if let Some(s) = stem.strip_prefix("linear_attn.") {
            return match s {
                "in_proj_qkv" => g("attn_qkv"),
                "in_proj_z" => g("attn_gate"),
                "in_proj_a" => g("ssm_alpha"),
                "in_proj_b" => g("ssm_beta"),
                "in_proj_qkvz" => g("ssm_in"),
                "in_proj_ba" => g("ssm_ba"),
                "conv1d" => g("ssm_conv1d"),
                "norm" => g("ssm_norm"),
                "out_proj" => g("ssm_out"),
                _ => None,
            };
        }
    }

    // Norms.
    let norm = match (p.norms, stem) {
        (_, "input_layernorm") => Some("attn_norm"),
        (NormStyle::Pre, "post_attention_layernorm") => Some("ffn_norm"),
        (NormStyle::GemmaSandwich, "post_attention_layernorm") => Some("post_attention_norm"),
        (NormStyle::GemmaSandwich, "pre_feedforward_layernorm") => Some("ffn_norm"),
        (NormStyle::GemmaSandwich, "post_feedforward_layernorm") => Some("post_ffw_norm"),
        (NormStyle::GlmSandwich, "post_self_attn_layernorm") => Some("post_attention_norm"),
        (NormStyle::GlmSandwich, "post_attention_layernorm") => Some("ffn_norm"),
        (NormStyle::GlmSandwich, "post_mlp_layernorm") => Some("post_ffw_norm"),
        _ => None,
    };
    if let Some(n) = norm {
        return g(n);
    }

    let attn = |s: &str| -> Option<&'static str> {
        Some(match s {
            "q_proj" => "attn_q",
            "k_proj" => "attn_k",
            "v_proj" => "attn_v",
            "o_proj" => "attn_output",
            "q_norm" => "attn_q_norm",
            "k_norm" => "attn_k_norm",
            // Multi-head latent attention.
            "q_a_proj" => "attn_q_a",
            "q_a_layernorm" => "attn_q_a_norm",
            "q_b_proj" => "attn_q_b",
            "kv_a_proj_with_mqa" => "attn_kv_a_mqa",
            "kv_a_layernorm" => "attn_kv_a_norm",
            "kv_b_proj" => "attn_kv_b",
            _ => return None,
        })
    };
    if let Some(s) = stem.strip_prefix("self_attn.") {
        if s == "qkv_proj" {
            let q = (p.n_heads * p.head_dim) as u64;
            let kv = (p.n_kv_heads * p.head_dim) as u64;
            return Some(Dest::Split(vec![
                (blk("attn_q"), q),
                (blk("attn_k"), kv),
                (blk("attn_v"), kv),
            ]));
        }
        return attn(s).and_then(g);
    }

    let mlp = |s: &str| -> Option<&'static str> {
        Some(match s {
            "gate_proj" | "w1" => "ffn_gate",
            "up_proj" | "w3" => "ffn_up",
            "down_proj" | "w2" => "ffn_down",
            _ => return None,
        })
    };
    let (block, s) = stem
        .strip_prefix("mlp.")
        .map(|s| ("mlp", s))
        .or_else(|| stem.strip_prefix("block_sparse_moe.").map(|s| ("moe", s)))?;
    let _ = block;
    if s == "gate_up_proj" {
        let ff = p.d_ff as u64;
        return Some(Dest::Split(vec![
            (blk("ffn_gate"), ff),
            (blk("ffn_up"), ff),
        ]));
    }
    if p.n_experts > 0 {
        if s == "gate" && suffix == "weight" {
            return g("ffn_gate_inp");
        }
        if s == "gate" && suffix == "e_score_correction_bias" {
            return Some(Dest::One(format!("blk.{l}.exp_probs_b.bias")));
        }
        if s == "shared_expert_gate" {
            return g("ffn_gate_inp_shexp");
        }
        if let Some(m) = s.strip_prefix("switch_mlp.") {
            return mlp(m).and_then(|t| g(&format!("{t}_exps")));
        }
        if let Some(m) = s
            .strip_prefix("shared_expert.")
            .or_else(|| s.strip_prefix("shared_experts."))
        {
            return mlp(m).and_then(|t| g(&format!("{t}_shexp")));
        }
        if let Some(e) = s.strip_prefix("experts.") {
            let (e, m) = e.split_once('.')?;
            let e: usize = e.parse().ok()?;
            let t = mlp(m)?;
            return Some(Dest::Expert {
                name: blk(&format!("{t}_exps")),
                expert: e,
            });
        }
    }
    mlp(s).and_then(g)
}

/// Whether the GGUF tensor `name` holds rows of the q or k heads (the rows an
/// interleaved-RoPE architecture stores reordered), and how many rows a head has.
pub(crate) fn qk_head_rows(p: &Plan, gguf_name: &str) -> Option<usize> {
    let rest = gguf_name.strip_prefix("blk.")?;
    let (_, t) = rest.split_once('.')?;
    match t {
        "attn_q.weight" | "attn_k.weight" | "attn_q.bias" | "attn_k.bias" => Some(p.head_dim),
        "attn_q_norm.weight" | "attn_k_norm.weight" => Some(p.head_dim),
        _ => None,
    }
}

/// Whether the GGUF tensor is an RMSNorm weight the checkpoint stores as an offset from 1
/// (Gemma 1-3; HF's Qwen3.5 / Qwen3-Next, but for the DeltaNet output norm).
pub(crate) fn plus_one(p: &Plan, gguf_name: &str) -> bool {
    p.norm_plus_one
        && gguf_name.ends_with("norm.weight")
        && !gguf_name.ends_with(".ssm_norm.weight")
}

/// A DeltaNet layer's decay parameter: the checkpoint holds `A_log`, the GGUF `-exp(A_log)`.
pub(crate) fn is_ssm_a(gguf_name: &str) -> bool {
    gguf_name.ends_with(".ssm_a")
}

/// The value heads of a `qwen35` DeltaNet tensor that the import reorders from HF's
/// grouped order to the tiled one: `(first row, rows a head)`. q / k rows (the first
/// `2 n_k dk` of the fused projection and of the conv taps) stay. Nothing moves where
/// there are as many value heads as key heads, nor for Qwen3-Next, whose fused `ssm_in`
/// / `ssm_ba` the hybrid loader reads in HF's order.
pub(crate) fn v_head_rows(p: &Plan, gguf_name: &str) -> Option<(u64, u64)> {
    let h = p
        .hybrid
        .filter(|h| h.n_v != h.n_k && matches!(p.arch.as_str(), "qwen35" | "qwen35moe"))?;
    let (_, t) = gguf_name.strip_prefix("blk.")?.split_once('.')?;
    let qk = (2 * h.n_k * h.dk) as u64;
    match t {
        "attn_qkv.weight" | "ssm_conv1d.weight" => Some((qk, h.dv as u64)),
        "attn_gate.weight" => Some((0, h.dv as u64)),
        "ssm_alpha.weight" | "ssm_beta.weight" | "ssm_a" | "ssm_dt.bias" => Some((0, 1)),
        _ => None,
    }
}

/// Columns a value head of `ssm_out` spans (its input is the value heads' outputs), where
/// [`v_head_rows`] reorders the heads.
pub(crate) fn v_head_cols(p: &Plan, gguf_name: &str) -> Option<u64> {
    let h = p
        .hybrid
        .filter(|h| h.n_v != h.n_k && matches!(p.arch.as_str(), "qwen35" | "qwen35moe"))?;
    gguf_name
        .ends_with(".ssm_out.weight")
        .then_some(h.dv as u64)
}
