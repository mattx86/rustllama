//! Generation engine.
//!
//! Production inference is served by [`ContiguousEngine`] (and the SYCL/CUDA
//! accelerated paths layered on top). [`MockEngine`] is a lightweight
//! test-only fixture — a canned token stream that lets `rustllama-server`
//! exercise its HTTP/API layer without loading a real model; it is never
//! used to serve real requests. The [`Engine`] trait shape here is what
//! `rustllama-server` and the CLI's `chat` REPL depend on, so keep it
//! stable.

use std::pin::Pin;

use futures::Stream;
use serde::{Deserialize, Serialize};

pub mod batch_scheduler;
pub mod beam;
pub mod expert_cache;
pub mod gbnf;
pub mod grammar;
pub mod inference;
pub mod kv_backend;
pub mod kv_persist;
pub mod load_options;
pub mod measurement;
pub mod memory_budget;
pub mod multi_gpu;
pub mod paged_batch;
pub mod pagelock;
pub mod placement_auto;
pub mod prefix_cache;
pub mod reasoning_budget;
pub mod sampler_gpu;
pub mod sampling;
pub mod speculative;
pub mod sycl_resources;
pub mod tool_grammar;
pub mod tuner_apply;

pub use beam::{BeamHypothesis, BeamParams};
pub use inference::{set_ignore_eos, ContiguousEngine, ContiguousEngineError};
pub use load_options::{LoadOptions, LoadOptionsInput};
// T3: re-export the typed load-option setters/getters so the CLI + server
// (which don't depend on `rustllama-models` directly) can drive them at the
// few non-`promote_memory` sites (calibration tooling, serve/HTTP cache
// winners, the kv-dtype sweep) instead of a process-global `set_var`.
pub use rustllama_models::accel::moe_dev_resident_hits;
/// P19: install the adaptive per-kv_len-bucket flash-attn-v3 KV_TILE winners so
/// the CLI/server (no direct `rustllama-models` dep) can apply the tuner-cache
/// winners at load. Forwards to `accel::set_flash_v3_kv_tiles`.
pub use rustllama_models::accel::set_flash_v3_kv_tiles;
/// P5b: force the default-off GPU fusions OFF (imatrix recording needs every
/// tensor to route through the base `matvec_tensor_dispatch` hook).
pub use rustllama_models::accel::set_fusions_disabled;
pub use rustllama_models::accel::set_synthetic_run;
/// P6 `kv:usm` banking probe HW gate (cli `gpu_parity::collect_kv_usm_verdict`):
/// a dedicated SYCL GPU's VRAM proxy — `Some` only on Arc/PVC, `None` on an
/// integrated iGPU (Iris Xe) / non-SYCL host. USM-resident KV only helps where
/// this is `Some` (host-backed USM on an iGPU gains nothing).
pub use rustllama_models::accel::sycl_dedicated_vram_bytes;
pub use rustllama_models::accel::{amd_npu_perf_probe, npu_perf_probe};
pub use rustllama_models::accel::{
    set_hybrid_kv_any, set_prefill_batched_hybrid, set_ssm_prefill_chunked, set_zerocopy_weights,
};
pub use rustllama_models::accel::{sycl_tier_self_check, SyclTierCheck};
pub use rustllama_models::imatrix_collect;
pub use rustllama_models::kv_bias;
pub use rustllama_models::llama_arch::kv_whitening_active_for;
pub use rustllama_models::llama_arch::KvDtype;
pub use rustllama_models::vision_arch::PlaceholderMode;
/// Release the memory dropped model weights still pin through the tensor-dedup table
/// (see `rustllama_tensor::dedup_sweep`); call once a model has been dropped.
pub use rustllama_tensor::dedup_sweep;

/// Hand the C heap's free pages back to the OS (glibc `malloc_trim`; a no-op elsewhere).
/// glibc keeps what a thread frees in that thread's arena, and an allocation under the
/// (dynamic, up to 32 MiB) mmap threshold comes from there too, so a load's and a
/// request's transient buffers — per-layer host staging, prefill rows, tokenizer
/// scratch — stay resident after they are freed (Qwen3-4B after two 677-token
/// requests: host anon 624 -> 366 MB). Called after a load, after an unload, and once a
/// server's requests have finished and none finished for two seconds since.
/// `RUSTLLAMA_HEAP_TRIM=0` turns it off.
pub fn trim_host_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ON.get_or_init(|| std::env::var("RUSTLLAMA_HEAP_TRIM").map_or(true, |v| v != "0")) {
            // SAFETY: glibc call with no preconditions; it locks each arena itself.
            unsafe {
                libc::malloc_trim(0);
            }
        }
    }
}
pub use sycl_resources::{SyclEngineResources, SyclResourcesError, UsmRawBuffer};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// Image payloads attached to this message, in the order the wire
    /// protocol presented them. Each `Vec<u8>` is raw image bytes
    /// (PNG or JPEG) — the decoder layer (`rustllama-server::image_url`)
    /// produced these from `data:image/...;base64,...` URIs.
    ///
    /// Empty for the common text-only path. The server attaches images
    /// only when the wire content was a multimodal block array
    /// containing one or more `image_url` blocks; the corresponding
    /// `content` string still holds the placeholder markers so a
    /// vision-aware engine knows where to splice the projected
    /// features in. Text-only engines reject any message where this
    /// is non-empty via [`EngineError::VisionNotSupported`].
    ///
    /// Default empty so serde-deserialized messages from older
    /// clients (no `images` field) still parse cleanly.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<Vec<u8>>,
}

impl ChatMessage {
    /// Construct a plain text-only message. Convenience for the
    /// many call sites (tests, CLI, anthropic adapter, etc.) that
    /// pre-date the multimodal `images` field.
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            images: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    /// "Locally Typical" sampling (Meister et al. 2022): keep the
    /// smallest set of tokens whose log-prob is closest to the
    /// distribution's entropy and whose cumulative probability ≥
    /// `typical_p`. `1.0` (default) disables — full vocab kept;
    /// `0.0` disables as well (sampler gate; not "keep one token",
    /// for consistency with [`top_p`]).
    ///
    /// Often used in combination with high temperature: typical-p
    /// truncates by "naturalness" rather than "popularity", which
    /// keeps coherence while letting creative completions surface.
    #[serde(default = "default_typical_p")]
    pub typical_p: f32,
    /// Multiplicative repetition penalty (llama.cpp / vLLM convention).
    /// `1.0` = disabled; typical 1.1.
    pub repeat_penalty: f32,
    /// OpenAI-style additive frequency penalty: each token's logit is
    /// reduced by `frequency_penalty × count(token in history)`.
    /// `0.0` = disabled.
    pub frequency_penalty: f32,
    /// OpenAI-style additive presence penalty: each token that appears in
    /// the history has its logit reduced by `presence_penalty` (once,
    /// regardless of count). `0.0` = disabled.
    pub presence_penalty: f32,
    pub max_tokens: u32,
    pub stop: Vec<String>,
    pub seed: u64,
    /// Number of top alternative logprobs to capture per generated token.
    /// `None` = skip logprob computation entirely (fast path).
    /// `Some(0)` = only the chosen token's logprob (no alternatives).
    /// `Some(N)` = chosen + top-N alternatives.
    pub logprobs: Option<u32>,
    /// Grammar that constrains the output. `None` = unconstrained
    /// (default). `Some(GrammarKind::Json)` = the sampler masks out any
    /// token that would break JSON validity at the current parser
    /// state. Wires up to the OpenAI `response_format: json_object`
    /// request field.
    #[serde(default)]
    pub grammar: Option<GrammarKind>,
    /// Mirostat adaptive-temperature sampler. `0` = disabled (the
    /// classic temperature + top-k + top-p stack runs). `1` = v1
    /// (Zipfian-exponent-driven dynamic top-k), `2` = v2 (surprise-
    /// threshold pruning — what Ollama / llama.cpp default to).
    /// Mirostat aims to keep generation perplexity stable across long
    /// outputs by adjusting its own truncation per token; when set,
    /// `top_k` and `top_p` are bypassed since Mirostat IS the
    /// truncation strategy.
    #[serde(default)]
    pub mirostat: u32,
    /// Mirostat target surprise (cross-entropy in nats per token, for
    /// both v1 and v2). Higher values allow more entropy; lower
    /// values produce more conservative output. Typical: 5.0.
    /// Ignored when `mirostat == 0`.
    #[serde(default = "default_mirostat_tau")]
    pub mirostat_tau: f32,
    /// Mirostat learning rate. Larger values let `mu` track changes
    /// in observed surprise more aggressively; smaller values smooth
    /// the trajectory. Typical: 0.1. Ignored when `mirostat == 0`.
    #[serde(default = "default_mirostat_eta")]
    pub mirostat_eta: f32,
    /// Minimum-probability sampling (min-p). After the temperature
    /// softmax, keep only tokens whose probability is at least
    /// `min_p * p_max` (where `p_max` is the most-probable token's
    /// probability), zero the rest, renormalize. Applied BEFORE
    /// top-k / top-p — the canonical min-p position in llama.cpp's
    /// default sampler chain. `0.0` (default) disables. Typical 0.05.
    #[serde(default)]
    pub min_p: f32,
    /// OpenAI `logit_bias`: an additive bias applied to each listed
    /// token's LOGIT *first*, before any penalty / temperature /
    /// filtering. `(token_id, bias)` pairs; bias is in `[-100, 100]`
    /// per the OpenAI contract (a large negative value effectively
    /// bans the token; a large positive one forces it). Empty
    /// (default) disables.
    #[serde(default)]
    pub logit_bias: Vec<(u32, f32)>,
    /// DRY ("Don't Repeat Yourself") sequence-repetition penalty
    /// multiplier (p-e-w / llama.cpp `llama_sampler_dry`). `0.0`
    /// (default) disables. When > 0, a token that would extend a
    /// repeated n-gram from the context is penalized in logit space
    /// by `dry_multiplier * dry_base^(match_len - dry_allowed_length)`.
    /// See [`sampling`]'s `apply_dry`.
    #[serde(default)]
    pub dry_multiplier: f32,
    /// DRY penalty base — exponential growth per extra repeated token.
    /// Ignored when `dry_multiplier == 0`. Typical 1.75.
    #[serde(default = "default_dry_base")]
    pub dry_base: f32,
    /// DRY: repeats whose matched length is below this are not
    /// penalized. Ignored when `dry_multiplier == 0`. Typical 2.
    #[serde(default = "default_dry_allowed_length")]
    pub dry_allowed_length: u32,
    /// DRY sequence breakers: token ids at which repetition matching
    /// resets (e.g. newline / punctuation). A penalized repeat may not
    /// span one of these. Empty (default) = no breakers (match across
    /// the whole context). Ignored when `dry_multiplier == 0`.
    #[serde(default)]
    pub dry_sequence_breakers: Vec<u32>,
    /// XTC ("eXclude Top Choices") probability (p-e-w / llama.cpp
    /// `llama_sampler_xtc`). With this probability *per token*, remove
    /// all but the least-probable of the tokens whose probability is
    /// at least `xtc_threshold` — dropping the most-probable choices to
    /// keep generation diverse. `0.0` (default) disables **and consumes
    /// no RNG**, so seed streams stay byte-identical to the pre-XTC
    /// sampler. Typical 0.5.
    #[serde(default)]
    pub xtc_probability: f32,
    /// XTC threshold: only tokens with probability ≥ this are eligible
    /// for XTC removal. Ignored when `xtc_probability == 0`. Typical 0.1.
    #[serde(default = "default_xtc_threshold")]
    pub xtc_threshold: f32,
    /// Dynamic-temperature range (dynatemp — entropy-scaled temperature,
    /// llama.cpp `temp_ext`). When > 0, the effective temperature varies
    /// per token within `[temperature - range, temperature + range]` by
    /// the distribution's normalized entropy (flat/uncertain → hotter,
    /// peaked/confident → cooler). `0.0` (default) disables — the
    /// temperature step is byte-identical to the fixed-temperature path.
    #[serde(default)]
    pub dynatemp_range: f32,
    /// Dynatemp exponent shaping the normalized-entropy → temperature
    /// map (`norm_entropy^exponent`). Ignored when `dynatemp_range == 0`.
    /// Typical 1.0 (linear).
    #[serde(default = "default_dynatemp_exponent")]
    pub dynatemp_exponent: f32,
    /// P10a — speculative TYPICAL acceptance (EAGLE / Medusa, Cai et al.
    /// 2024). `false` (default) keeps the standard Chen et al. rejection
    /// sampling in the draft-model / n-gram speculative verify, so behavior
    /// is byte-identical to the pre-P10a path. When `true`, a drafted token
    /// is accepted whenever the TARGET assigns it at least a per-position
    /// *typical* probability (see [`speculative::accept_reject_typical`]) —
    /// which accepts more aggressively (higher throughput) at the cost of a
    /// small distributional bias, so it is opt-in. Only consulted on the
    /// stochastic speculative path (temperature > 0); greedy decode is
    /// already the argmax limit and ignores this flag. Seed-deterministic
    /// either way.
    #[serde(default)]
    pub spec_typical_accept: bool,
    /// Typical-acceptance `epsilon`: the hard upper bound on the per-position
    /// acceptance threshold `min(epsilon, delta·exp(-H))`. Ignored when
    /// `spec_typical_accept == false`. Medusa's default is 0.09.
    #[serde(default = "default_spec_typical_epsilon")]
    pub spec_typical_epsilon: f32,
    /// Typical-acceptance `delta`: scales the entropy-driven term of the
    /// threshold. Ignored when `spec_typical_accept == false`. Medusa's
    /// default is 0.3.
    #[serde(default = "default_spec_typical_delta")]
    pub spec_typical_delta: f32,
    /// P11 (multi-LoRA): the name of a resident LoRA adapter to apply for this
    /// request. `None` (default) = the un-adapted base model, which keeps every
    /// forward byte-identical to the pre-LoRA path. When `Some(name)`, the
    /// engine resolves `name` against its resident [`crate::lora`] registry and
    /// applies that adapter's low-rank delta around the base matvecs
    /// (per-request on `ContiguousEngine`, per-slot on `PagedBatchEngine`). An unknown
    /// name is rejected by the server (4xx) before the request reaches the
    /// engine; a name the engine can't resolve fails the request rather than
    /// silently serving the base. Not part of the sampler state — it selects
    /// WEIGHTS, so it is carried here only because this struct already threads
    /// per-request options through every generation path.
    #[serde(default)]
    pub lora_adapter: Option<String>,
    /// Extra chat-template variables for this request's prompt — the OpenAI servers'
    /// `chat_template_kwargs` (`enable_thinking`, `reasoning_effort`, …), set by the
    /// server from the request's reasoning fields. Read where `chat` renders the
    /// messages; `None` renders exactly as before. Like `lora_adapter`, not sampler
    /// state: it rides here because this struct reaches every generation path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<rustllama_tokenizer::TemplateKwargs>,
    /// Thinking budget: at most this many tokens inside a reasoning span before the
    /// close tag is forced ([`crate::reasoning_budget`]). `None` = unbounded. A
    /// budgeted request skips the speculative paths.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_budget: Option<u32>,
}

fn default_mirostat_tau() -> f32 {
    5.0
}

fn default_mirostat_eta() -> f32 {
    0.1
}

fn default_typical_p() -> f32 {
    1.0
}

fn default_dry_base() -> f32 {
    1.75
}

fn default_dry_allowed_length() -> u32 {
    2
}

fn default_xtc_threshold() -> f32 {
    0.1
}

fn default_dynatemp_exponent() -> f32 {
    1.0
}

fn default_spec_typical_epsilon() -> f32 {
    0.09
}

fn default_spec_typical_delta() -> f32 {
    0.3
}

/// P14: per-request scheduling options for the continuous-batching
/// (`PagedBatchEngine`) admission path. Carries the request's admission
/// **priority** (higher runs sooner when the driver's waiting queue is
/// contended) and an optional per-request **deadline** (an absolute
/// [`std::time::Instant`]; when it elapses the driver flips the request's
/// cancel flag so the slot ends cleanly with a `DeadlineExceeded` terminal).
///
/// Consumed by [`crate::paged_batch::PagedBatchEngine::submit_streaming_with_opts`].
/// Defaults are behaviour-preserving: `Priority::DEFAULT`, no deadline, no
/// cancel flag — a request submitted with [`Self::default`] admits in FIFO
/// arrival order exactly as before this feature landed, which is what the
/// plain `submit_streaming` / `Engine::{chat,generate}` path passes.
#[derive(Clone, Default)]
pub struct SubmitOpts {
    /// Admission priority. Higher admits sooner from the driver's waiting
    /// heap; ties break FIFO by arrival order. Defaults to
    /// `Priority::DEFAULT`.
    pub priority: crate::batch_scheduler::Priority,
    /// Optional absolute deadline. When `Some(t)` and `Instant::now() >= t`,
    /// the driver flips [`Self::cancel_flag`] (if set), ends the slot, and
    /// emits [`EngineError::DeadlineExceeded`] as the stream terminal.
    pub deadline: Option<std::time::Instant>,
    /// Optional cancel flag to flip on deadline expiry. The server passes its
    /// `CancelGuard.flag` here so the existing stream-watch loop observes the
    /// cancellation and the slot ends via the same mechanism as `/v1/cancel`.
    pub cancel_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

/// Grammar kinds the sampler understands. Add new variants here as
/// new constraints land (regex, code-syntax, …).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum GrammarKind {
    /// JSON top-level value (object, array, string, number, bool, null).
    Json,
    /// JSON value that also conforms to a JSON Schema. The schema is
    /// not validated at construction time — unsupported keywords are
    /// silently ignored (over-permissive). See [`grammar::Schema`].
    JsonSchema { schema: grammar::Schema },
    /// Free text + recognized `<tool_call>...</tool_call>` blocks. The
    /// inner body is constrained to
    /// `{"name": "<known>", "arguments": <schema-for-name>}`. The
    /// argument schema is dispatched by the resolved name from the
    /// supplied map.
    ToolCallStream {
        schemas_by_name: std::collections::BTreeMap<String, grammar::Schema>,
        /// Lower bound on the number of complete tool-call bodies before
        /// EOS is allowed. `0` (the default) imposes no floor; the
        /// server sets `1` for OpenAI `tool_choice: "required"` and for
        /// a forced specific function. Defaulted for backward-compatible
        /// deserialization of configs written before this field existed.
        #[serde(default)]
        min_completed: u32,
    },
    /// Code-syntax constraint. v1 enforces bracket balance with
    /// quote-aware string tracking; `language` is accepted from the
    /// wire but not yet used (per-language parsers slot in as
    /// follow-up variants without breaking the existing dispatch).
    /// Wires up to the OpenAI `response_format: {"type": "code",
    /// "language": "python"}` extension.
    Code {
        #[serde(default)]
        language: String,
    },
    /// Regex-constrained output. Anchored at start of generation;
    /// the model must emit bytes that, taken from position 0,
    /// match `pattern`. Wires up to a `response_format: {"type":
    /// "regex", "pattern": "..."}` extension. See
    /// [`grammar::RegexGrammarParser`] for the byte-DFA stepping.
    Regex { pattern: String },
    /// GBNF (GGML BNF) grammar-constrained output. Carries the GBNF grammar
    /// TEXT (llama.cpp's public grammar format); compiled to a pushdown
    /// automaton so recursive / context-free grammars are enforced. Wires up
    /// to the llama.cpp-server-style top-level `grammar` request field and a
    /// `response_format: {"type": "gbnf", "grammar": "..."}` extension. See
    /// [`gbnf`] for the compiler + stack machine.
    Gbnf { grammar: String },
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 40,
            typical_p: default_typical_p(),
            repeat_penalty: 1.1,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            max_tokens: 512,
            stop: Vec::new(),
            seed: 0,
            logprobs: None,
            grammar: None,
            mirostat: 0,
            mirostat_tau: default_mirostat_tau(),
            mirostat_eta: default_mirostat_eta(),
            min_p: 0.0,
            logit_bias: Vec::new(),
            dry_multiplier: 0.0,
            dry_base: default_dry_base(),
            dry_allowed_length: default_dry_allowed_length(),
            dry_sequence_breakers: Vec::new(),
            xtc_probability: 0.0,
            xtc_threshold: default_xtc_threshold(),
            dynatemp_range: 0.0,
            dynatemp_exponent: default_dynatemp_exponent(),
            spec_typical_accept: false,
            spec_typical_epsilon: default_spec_typical_epsilon(),
            spec_typical_delta: default_spec_typical_delta(),
            lora_adapter: None,
            chat_template_kwargs: None,
            reasoning_budget: None,
        }
    }
}

/// Per-MODEL recommended sampling defaults, resolved once at model load.
///
/// Today `build_sampling` on the server starts from the generic
/// [`SamplingParams::default`] (temp 0.7 / top_p 0.95 / top_k 40 /
/// repeat 1.1) and overlays the request. For several model families that
/// generic default is a poor fit — most visibly **Qwen3**, which
/// published a non-thinking sampling recipe (top_p 0.8 / top_k 20 /
/// presence 1.0 / repeat 1.0) precisely to curb the run-on repetition,
/// emoji spam and English→Chinese code-switching the generic settings
/// provoke. This resolves a per-model BASE profile the server uses instead
/// of the bare default (the request still overlays on top, so an explicit
/// request field always wins).
///
/// Priority:
///   1. a `generation_config.json` sidecar next to the GGUF (authoritative
///      — the model author's own published values),
///   2. else the built-in per-architecture table ([`recommended_sampling_for_arch`]),
///   3. else `None` → the caller keeps the generic [`SamplingParams::default`].
///
/// `arch` is the GGUF `general.architecture` string; `model_path` is the
/// on-disk GGUF path (its parent directory is searched for the sidecar).
pub fn recommended_sampling(arch: &str, model_path: &std::path::Path) -> Option<SamplingParams> {
    recommended_sampling_from_generation_config(model_path)
        .or_else(|| recommended_sampling_for_arch(arch))
        .or_else(|| recommended_sampling_from_gguf(model_path))
}

/// The sampling a GGUF records under `general.sampling.*` — a converter's copy of
/// the model's `generation_config` (ggml-org's Qwen4 files carry `temp`, `top_k`,
/// `top_p`) — over the generic default. Below the architecture table in
/// [`recommended_sampling`]: the table's Qwen3 / 3.5 entries are the non-thinking
/// recipe on purpose, where the files carry the thinking one. `None` when the file
/// records none of them (or `model_path` is not a GGUF).
pub fn recommended_sampling_from_gguf(model_path: &std::path::Path) -> Option<SamplingParams> {
    // A model directory has no `general.sampling.*` (its generation_config.json is
    // the tier above), and opening one again would re-read its tokenizer.
    if model_path.is_dir() {
        return None;
    }
    let g = rustllama_gguf::Gguf::open(model_path).ok()?;
    let num = |k: &str| match g.metadata_get(&format!("general.sampling.{k}"))? {
        rustllama_gguf::MetadataValue::F32(v) => Some(*v),
        rustllama_gguf::MetadataValue::F64(v) => Some(*v as f32),
        other => other.as_u32().map(|u| u as f32),
    };
    let (temp, top_k, top_p, min_p) = (num("temp"), num("top_k"), num("top_p"), num("min_p"));
    if temp.is_none() && top_k.is_none() && top_p.is_none() && min_p.is_none() {
        return None;
    }
    let mut s = SamplingParams::default();
    if let Some(t) = temp.filter(|t| t.is_finite() && *t >= 0.0) {
        s.temperature = t;
    }
    if let Some(k) = top_k.filter(|k| *k >= 0.0) {
        s.top_k = k as u32;
    }
    if let Some(p) = top_p.filter(|p| (0.0..=1.0).contains(p)) {
        s.top_p = p;
    }
    if let Some(p) = min_p.filter(|p| (0.0..=1.0).contains(p)) {
        s.min_p = p;
    }
    Some(s)
}

/// Sane ceiling for AUTO context-size resolution. A model trained for a huge
/// window (128K / 1M) would otherwise reserve a giant KV cache by surprise on
/// a zero-config load; cap the auto-derived window here. A user who wants more
/// sets `[inference].ctx_size` explicitly (honored as-is, even above this).
pub const CTX_AUTO_CAP: u32 = 32768;

/// Resolve an AUTO context window from a model's trained `context_length`.
///
/// The load paths pass `max_ctx == 0` (the `[inference].ctx_size` AUTO
/// sentinel) straight through to the engine, which calls this: open the
/// model's own trained window, capped at [`CTX_AUTO_CAP`], falling back to
/// 8192 when the model declares no usable `context_length` (`ctx_train == 0`).
/// A model trained for LESS than the cap gets exactly its trained window
/// (smaller ⇒ less KV memory). Callers that need the resolved value BEFORE a
/// full engine load (the placement sweep's KV pricing) peek the GGUF
/// `context_length` and call this directly.
pub fn auto_ctx_from_train(ctx_train: u32) -> u32 {
    let train = if ctx_train == 0 { 8192 } else { ctx_train };
    train.min(CTX_AUTO_CAP)
}

/// Whether a MoE model loaded now takes the MoE expert placement (every layer on a CUDA
/// GPU, the routed experts that do not fit in host memory — see `ContiguousEngine`'s
/// load): a CUDA GPU, not the expert-parallel mode, and not switched off
/// (`RUSTLLAMA_MOE_DEVICE_PLAN=0`). Over every usable GPU where
/// [`moe_pipeline_placement_may_apply`]. The AUTO context fit reads it too: under it the
/// routed experts do not bound the window.
pub fn moe_expert_placement_applies() -> bool {
    use rustllama_models::accel;
    accel::cuda_active()
        && !accel::multi_gpu_mode_is_expert()
        && std::env::var("RUSTLLAMA_MOE_DEVICE_PLAN").map_or(true, |v| v != "0")
}

/// Whether the MoE expert placement may spread a model over EVERY usable CUDA GPU as a
/// pipeline split (each GPU a contiguous run of layers, the experts that fit none of them
/// in host memory): >= 2 usable GPUs (`[inference].disabled_gpus` /
/// `RUSTLLAMA_DISABLED_GPUS` leave them), and the multi-GPU mode `pp`, or left on auto —
/// where a model that fits one GPU stays on it.
pub fn moe_pipeline_placement_may_apply() -> bool {
    use rustllama_models::accel;
    moe_expert_placement_applies()
        && accel::usable_cuda_device_count() >= 2
        && (accel::multi_gpu_mode_is_pipeline() || accel::multi_gpu_mode_is_auto())
}

/// Built-in per-architecture recommended sampling profile, keyed on the
/// GGUF `general.architecture` string. Returns a full [`SamplingParams`]
/// (the generic default with only the fields a published recommendation
/// pins overridden), or `None` for an architecture we have no recommendation
/// for (the caller then keeps the generic default — no behavior change).
///
/// Sources for the pinned values:
///   - `qwen3` / `qwen3moe` / `qwen35` / `qwen35moe`: Qwen3 (and the Qwen3.5
///     Gated-DeltaNet hybrid) published **non-thinking** sampling rec
///     (temp 0.7, top_p 0.8, top_k 20, presence_penalty 1.0, repeat 1.0) —
///     the recipe Qwen ships specifically to curb repetition + language
///     mixing on these models.
///   - `qwen2` / `qwen2moe`: Qwen2/2.5's recommended temp 0.7, top_p 0.8,
///     top_k 20, repetition 1.05.
///   - `llama`: Llama 3.x Instruct's published defaults (temp 0.6, top_p 0.9).
///     Conservative — leaves top_k / repeat at the generic default.
///   - `gemma2` / `gemma3`: Gemma 2/3's HF `generation_config` defaults
///     (temp 1.0, top_p 0.95, top_k 64).
///   - `qwen4exp`: Qwen4's `generation_config` (temp 1.0, top_p 0.95, top_k 20;
///     no repetition penalty).
pub fn recommended_sampling_for_arch(arch: &str) -> Option<SamplingParams> {
    let mut s = SamplingParams::default();
    match arch.trim().to_ascii_lowercase().as_str() {
        // Qwen3 AND Qwen3.5 (`qwen35` / `qwen35moe`, the Gated-DeltaNet hybrid,
        // e.g. the Ornith fine-tunes): same family, same published non-thinking
        // recipe. Without this, a `qwen35` GGUF that ships no `generation_config`
        // (common on community quants) falls to the generic default and spirals
        // into run-on repetition + emoji spam mid-reasoning — the exact failure
        // this recipe exists to prevent.
        "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe" | "qwen3next" => {
            s.temperature = 0.7;
            s.top_p = 0.8;
            s.top_k = 20;
            s.presence_penalty = 1.0;
            s.repeat_penalty = 1.0;
        }
        "qwen4exp" => {
            s.temperature = 1.0;
            s.top_p = 0.95;
            s.top_k = 20;
            s.repeat_penalty = 1.0;
        }
        "qwen2" | "qwen2moe" => {
            s.temperature = 0.7;
            s.top_p = 0.8;
            s.top_k = 20;
            s.repeat_penalty = 1.05;
        }
        "llama" => {
            // Llama 3.x Instruct published rec. Applied to the `llama` arch
            // broadly (llama.cpp labels Llama 2 + 3.x alike); kept light so
            // it is a safe nudge on either.
            s.temperature = 0.6;
            s.top_p = 0.9;
        }
        // Every Gemma generation's published recommendation (Gemma 4's
        // generation_config included).
        "gemma" | "gemma2" | "gemma3" | "gemma3n" | "gemma4" => {
            s.temperature = 1.0;
            s.top_p = 0.95;
            s.top_k = 64;
        }
        _ => return None,
    }
    Some(s)
}

/// Read a `generation_config.json` sidecar from the GGUF's directory and,
/// if it pins any sampling field, return a [`SamplingParams`] built from
/// the generic default with those fields overridden. `None` when the file
/// is absent / unreadable / unparseable, or carries no sampling fields (so
/// the caller falls back to the per-arch table). Best-effort: a malformed
/// sidecar never fails a load.
pub fn recommended_sampling_from_generation_config(
    model_path: &std::path::Path,
) -> Option<SamplingParams> {
    // Beside a model file, or inside a model directory.
    let dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent()?
    };
    let text = std::fs::read_to_string(dir.join("generation_config.json")).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    sampling_from_generation_config_value(&value)
}

/// Pure half of [`recommended_sampling_from_generation_config`]: map a parsed
/// `generation_config.json` object onto a [`SamplingParams`]. Reads
/// `temperature`, `top_p`, `top_k`, `repetition_penalty` (→ `repeat_penalty`),
/// `presence_penalty` and `min_p` when present. Returns `None` if NONE of
/// those keys are present (so the caller can fall back to the arch table).
fn sampling_from_generation_config_value(value: &serde_json::Value) -> Option<SamplingParams> {
    let obj = value.as_object()?;
    let mut s = SamplingParams::default();
    let mut any = false;
    if let Some(t) = obj.get("temperature").and_then(|v| v.as_f64()) {
        s.temperature = t as f32;
        any = true;
    }
    if let Some(p) = obj.get("top_p").and_then(|v| v.as_f64()) {
        s.top_p = p as f32;
        any = true;
    }
    if let Some(k) = obj.get("top_k").and_then(|v| v.as_u64()) {
        s.top_k = k as u32;
        any = true;
    }
    if let Some(rp) = obj.get("repetition_penalty").and_then(|v| v.as_f64()) {
        s.repeat_penalty = rp as f32;
        any = true;
    }
    if let Some(pp) = obj.get("presence_penalty").and_then(|v| v.as_f64()) {
        s.presence_penalty = pp as f32;
        any = true;
    }
    if let Some(mp) = obj.get("min_p").and_then(|v| v.as_f64()) {
        s.min_p = mp as f32;
        any = true;
    }
    any.then_some(s)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Metrics {
    pub tokens_per_second: f32,
    pub context_used: u32,
    pub vram_estimate_mb: u64,
    pub ram_estimate_mb: u64,
    /// Paged-KV pool: total pages allocated to the engine at load.
    /// `0` when the engine uses the contiguous KV layout (the
    /// default) — the GUI Status page hides the paged-pool panel
    /// in that case.
    #[serde(default)]
    pub paged_total_pages: u32,
    /// Paged-KV pool: pages currently on the free list. Drops as
    /// slots prefill and grows back as slots complete and call
    /// `release_shared`. `paged_total_pages - paged_free_pages`
    /// is the live in-use count.
    #[serde(default)]
    pub paged_free_pages: u32,
    /// Active slots in the engine's fused-decode loop. `0` on
    /// `ContiguousEngine` (which is single-flight at the engine layer —
    /// concurrency comes from forks); meaningful on
    /// `PagedBatchEngine` where the driver thread tracks
    /// in-flight slots.
    #[serde(default)]
    pub paged_active_slots: u32,
}

/// Per-request performance + cache-hit stats, captured at the end of
/// each generation. Read via [`crate::inference::ContiguousEngine::last_request_stats`]
/// while the request's server-gate permit is still held — the
/// serial-by-default Semaphore(1) per model means no other request
/// can clobber the snapshot between handler reading it and writing it
/// to the OpenAI `usage` block.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RequestStats {
    /// Wall-clock time spent running prefill forward passes (ms).
    pub prefill_ms: f64,
    /// Wall-clock time spent running decode forward passes (ms).
    pub decode_ms: f64,
    /// Number of prompt-position forwards that actually ran during
    /// prefill (after subtracting any positions skipped via the prefix
    /// cache). Plus [`Self::cache_hit_tokens`], this is the prompt length
    /// when the prefill took the last prompt token too
    /// ([`Self::first_token_from_prefill`]), else the prompt length minus one
    /// (the last prompt token then drives the first decode forward).
    pub tokens_prefilled: u32,
    /// Number of prompt positions whose K/V state was reused from the
    /// prefix cache (live `last_ids` LCP + multi-snapshot pool restore
    /// + extended-LCP after restore). Higher is better — it's the part
    /// of the prefill the engine got to skip.
    pub cache_hit_tokens: u32,
    /// Number of completion tokens emitted (before any stop-string truncation).
    pub tokens_generated: u32,
    /// `true` when the first completion token was sampled from the PREFILL's logits
    /// (the batched prefill ran the whole prompt, last token included) rather than
    /// from a decode forward of the last prompt token. Then there was one decode
    /// forward fewer than tokens emitted — see [`Self::decode_forwards`].
    #[serde(default)]
    pub first_token_from_prefill: bool,
    /// `true` if the tool-call streaming grammar's `max_tool_iterations`
    /// cap was hit mid-generation (i.e., the model tried to open
    /// another `<tool_call>` after reaching the cap, and the grammar
    /// rejected the opener byte). When `true`, the server surfaces
    /// `finish_reason: "tool_call_iteration_limit"` on the response.
    pub tool_call_limit_hit: bool,
}

impl RequestStats {
    /// Decode forwards that ran (what `decode_ms` timed): one per emitted token, less
    /// the first when it came from the prefill's logits. The denominator of a decode
    /// rate.
    pub fn decode_forwards(&self) -> u32 {
        self.tokens_generated
            .saturating_sub(self.first_token_from_prefill as u32)
    }
}

/// Cumulative request stats across the engine's lifetime. Read via
/// [`Engine::cumulative_stats_snapshot`] and surfaced on the metrics
/// endpoint so operators can answer "is the prefix cache paying off?"
/// without scraping per-request logs.
///
/// The atomic counters live on the engine so a single
/// [`RequestStats`] commit at the end of each generation is enough
/// to keep them in sync — no separate accounting bookkeeping is
/// required at the call sites.
#[derive(Debug, Default)]
pub struct CumulativeStats {
    /// Number of successfully-committed requests (each
    /// `commit_request_stats` call increments this once).
    pub total_requests: std::sync::atomic::AtomicU64,
    /// Sum of `tokens_prefilled` across every request — i.e., the
    /// total prompt-token forwards that actually ran (cache misses).
    pub total_tokens_prefilled: std::sync::atomic::AtomicU64,
    /// Sum of `cache_hit_tokens` across every request — i.e., the
    /// total prompt tokens skipped via the prefix cache.
    pub total_cache_hit_tokens: std::sync::atomic::AtomicU64,
    /// Sum of `tokens_generated` across every request.
    pub total_tokens_generated: std::sync::atomic::AtomicU64,
    /// Sum of `prefill_ms` across every request, stored in
    /// microseconds so the counter stays a clean integer
    /// (`AtomicF64` doesn't exist on stable). Read back as ms by
    /// dividing by 1000.0.
    pub total_prefill_us: std::sync::atomic::AtomicU64,
    /// Sum of `decode_ms` across every request, also in
    /// microseconds.
    pub total_decode_us: std::sync::atomic::AtomicU64,
    /// Number of speculation verify rounds that proposed at least
    /// one draft token (rounds with an empty draft carry no
    /// acceptance information and are not counted).
    pub total_spec_rounds: std::sync::atomic::AtomicU64,
    /// Total draft tokens proposed across all speculation rounds
    /// (n-gram and draft-model paths both feed this).
    pub total_spec_drafted: std::sync::atomic::AtomicU64,
    /// Total draft tokens accepted by the target across all rounds.
    /// `total_spec_accepted / total_spec_drafted` is the aggregate
    /// acceptance rate.
    pub total_spec_accepted: std::sync::atomic::AtomicU64,
}

impl CumulativeStats {
    /// Bump every counter by the contents of one finished request.
    /// `Ordering::Relaxed` is fine — the only invariant is
    /// monotonicity, which `fetch_add` provides regardless of
    /// ordering. The snapshot read is a separate concern.
    pub fn add(&self, stats: &RequestStats) {
        use std::sync::atomic::Ordering;
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.total_tokens_prefilled
            .fetch_add(stats.tokens_prefilled as u64, Ordering::Relaxed);
        self.total_cache_hit_tokens
            .fetch_add(stats.cache_hit_tokens as u64, Ordering::Relaxed);
        self.total_tokens_generated
            .fetch_add(stats.tokens_generated as u64, Ordering::Relaxed);
        // Convert ms (f64) → us (u64). Round to nearest; clamp
        // negatives to 0 so a clock skew bug doesn't poison the
        // counter.
        self.total_prefill_us.fetch_add(
            (stats.prefill_ms * 1000.0).max(0.0).round() as u64,
            Ordering::Relaxed,
        );
        self.total_decode_us.fetch_add(
            (stats.decode_ms * 1000.0).max(0.0).round() as u64,
            Ordering::Relaxed,
        );
    }

    /// Record one speculation verify round: `drafted` tokens were
    /// proposed, `accepted` of them survived `accept_reject`. Called
    /// per round from the n-gram and draft-model speculation loops
    /// (not from `commit_request_stats` — rounds resolve mid-stream).
    /// A round with `drafted == 0` is a no-op: it carries no
    /// acceptance signal and would dilute the per-round average.
    pub fn add_speculation(&self, drafted: u64, accepted: u64) {
        use std::sync::atomic::Ordering;
        if drafted == 0 {
            return;
        }
        self.total_spec_rounds.fetch_add(1, Ordering::Relaxed);
        self.total_spec_drafted
            .fetch_add(drafted, Ordering::Relaxed);
        self.total_spec_accepted
            .fetch_add(accepted.min(drafted), Ordering::Relaxed);
    }

    /// Atomic-snapshot read suitable for serializing to the metrics
    /// endpoint. Each counter is loaded independently (no global
    /// barrier) — adjacent reads can race against a concurrent
    /// `add`, but the worst case is a sub-microsecond inconsistency
    /// in derived ratios. Acceptable for a polling-interval
    /// snapshot.
    pub fn snapshot(&self) -> CumulativeStatsSnapshot {
        use std::sync::atomic::Ordering;
        let total_requests = self.total_requests.load(Ordering::Relaxed);
        let total_tokens_prefilled = self.total_tokens_prefilled.load(Ordering::Relaxed);
        let total_cache_hit_tokens = self.total_cache_hit_tokens.load(Ordering::Relaxed);
        let total_tokens_generated = self.total_tokens_generated.load(Ordering::Relaxed);
        let total_prefill_ms = self.total_prefill_us.load(Ordering::Relaxed) as f64 / 1000.0;
        let total_decode_ms = self.total_decode_us.load(Ordering::Relaxed) as f64 / 1000.0;
        // Prefix-cache hit rate = hits / (hits + misses). Computed
        // here so every downstream consumer sees the same number,
        // and 0/0 returns 0.0 instead of NaN.
        let total_prompt_tokens = total_cache_hit_tokens + total_tokens_prefilled;
        let prefix_cache_hit_rate = if total_prompt_tokens == 0 {
            0.0
        } else {
            total_cache_hit_tokens as f64 / total_prompt_tokens as f64
        };
        let total_spec_rounds = self.total_spec_rounds.load(Ordering::Relaxed);
        let total_spec_drafted = self.total_spec_drafted.load(Ordering::Relaxed);
        let total_spec_accepted = self.total_spec_accepted.load(Ordering::Relaxed);
        let spec_acceptance_rate = if total_spec_drafted == 0 {
            0.0
        } else {
            total_spec_accepted as f64 / total_spec_drafted as f64
        };
        CumulativeStatsSnapshot {
            total_requests,
            total_tokens_prefilled,
            total_cache_hit_tokens,
            total_tokens_generated,
            total_prefill_ms,
            total_decode_ms,
            prefix_cache_hit_rate,
            total_spec_rounds,
            total_spec_drafted,
            total_spec_accepted,
            spec_acceptance_rate,
        }
    }
}

/// JSON-serializable point-in-time read of [`CumulativeStats`].
/// Exposed via [`Engine::cumulative_stats_snapshot`] and surfaced on
/// the `/metrics` endpoint.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CumulativeStatsSnapshot {
    pub total_requests: u64,
    pub total_tokens_prefilled: u64,
    pub total_cache_hit_tokens: u64,
    pub total_tokens_generated: u64,
    pub total_prefill_ms: f64,
    pub total_decode_ms: f64,
    /// Ratio of prompt tokens served from the prefix cache
    /// (`total_cache_hit_tokens / (total_cache_hit_tokens +
    /// total_tokens_prefilled)`). `0.0` when no requests have
    /// completed yet. Closer to 1.0 = the cache is doing more work.
    pub prefix_cache_hit_rate: f64,
    /// Speculation verify rounds that proposed ≥1 draft token.
    /// `#[serde(default)]` keeps snapshots from older builds
    /// deserializable.
    #[serde(default)]
    pub total_spec_rounds: u64,
    /// Total draft tokens proposed (n-gram + draft-model paths).
    #[serde(default)]
    pub total_spec_drafted: u64,
    /// Total draft tokens the target accepted.
    #[serde(default)]
    pub total_spec_accepted: u64,
    /// `total_spec_accepted / total_spec_drafted`; `0.0` before any
    /// speculation has run. Operators read this as "how much of the
    /// speculative work is paying off" — at temp 0 with the n-gram
    /// drafter on repetitive text it should sit well above 0.5.
    #[serde(default)]
    pub spec_acceptance_rate: f64,
}

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("engine not yet implemented: {0}")]
    Unimplemented(&'static str),
    #[error("engine: {0}")]
    Engine(String),
    #[error("gguf: {0}")]
    Gguf(#[from] rustllama_gguf::GgufError),
    #[error("tokenizer: {0}")]
    Tokenizer(#[from] rustllama_tokenizer::TokenizerError),
    #[error("model: {0}")]
    Model(#[from] rustllama_models::ModelError),
    #[error(
        "speculative decoding not supported on this Engine impl — \
         use ContiguousEngine (or wait for a SYCL build with target-side \
         distribution extraction)"
    )]
    SpeculationUnsupported,
    /// A chat request carried `image_url` blocks (decoded to bytes
    /// and attached to [`ChatMessage::images`]), but the active
    /// engine is text-only. Maps to HTTP 400 in the server with a
    /// clear "this model doesn't support vision" message rather than
    /// silently dropping the image and giving the user a confusing
    /// text-only response.
    ///
    /// A future `VlmEngine` (loads an mmproj alongside the text
    /// decoder) overrides [`Engine::supports_vision`] to return
    /// `true` and consumes the bytes through the V-3 / V-5 pipeline.
    #[error(
        "this model does not support image inputs — the active engine \
         is text-only; load a model with a paired mmproj GGUF to enable \
         vision"
    )]
    VisionNotSupported,
    /// P14: the request's per-request deadline elapsed before generation
    /// finished. The scheduler flips the request's cancel flag and ends the
    /// slot cleanly, emitting this as the terminal stream item so the caller
    /// can report a `"timeout"` finish reason (distinct from a user-initiated
    /// `/v1/cancel`, which just drops the stream).
    #[error("request deadline exceeded")]
    DeadlineExceeded,
}

pub type Result<T> = std::result::Result<T, EngineError>;

/// If any message in `msgs` carries attached images, return
/// [`EngineError::VisionNotSupported`]; otherwise `Ok(())`. The
/// canonical gate for text-only [`Engine::chat`] impls — call this
/// before tokenizing so the user gets a clean 400 instead of a
/// silent "the model just ignored my image" outcome.
///
/// Lives free-standing rather than on the trait so a future
/// `VlmEngine` can call its own per-message validation (e.g.
/// "max 4 images per message") without going through this gate.
pub fn reject_if_has_images(msgs: &[ChatMessage]) -> Result<()> {
    if msgs.iter().any(|m| !m.images.is_empty()) {
        return Err(EngineError::VisionNotSupported);
    }
    Ok(())
}

/// One emitted token from a generation stream.
#[derive(Debug, Clone)]
pub struct Token {
    pub id: u32,
    pub text: String,
    /// Per-token logprob info, if [`SamplingParams::logprobs`] was set.
    /// `None` means logprobs were not requested.
    pub logprobs: Option<TokenLogprobs>,
}

/// Logprob of the chosen token plus optional top-K alternatives. Token
/// strings are not included here — callers can detokenize ids themselves
/// (the engine doesn't have the tokenizer at this layer).
#[derive(Debug, Clone)]
pub struct TokenLogprobs {
    /// log P(chosen token | context). `0.0` => certain; `-inf` => never.
    pub logprob: f32,
    /// Top-K alternatives (sorted descending by logprob). The chosen token
    /// is also included here if it ranked within the top K.
    pub top: Vec<TopLogprob>,
}

#[derive(Debug, Clone)]
pub struct TopLogprob {
    pub id: u32,
    pub logprob: f32,
}

pub type TokenStream = Pin<Box<dyn Stream<Item = Result<Token>> + Send>>;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_path: std::path::PathBuf,
    pub n_gpu_layers: u32,
    pub ctx_size: u32,
    pub batch_size: u32,
    pub threads: u32,
    pub device: rustllama_tensor::Device,
}

/// The engine surface that callers (server, CLI, GUI) talk to.
/// Production implementor: `ContiguousEngine` (Rust scalar / SIMD, with the
/// SYCL + CUDA accelerated kernel paths layered on). [`MockEngine`] is a
/// test-only fixture (see its docs).
pub trait Engine: Send + Sync {
    fn metrics(&self) -> Metrics;
    fn n_ctx(&self) -> u32;
    fn vocab_size(&self) -> usize;
    fn tokenize(&self, text: &str) -> Result<Vec<u32>>;
    fn chat(&self, msgs: &[ChatMessage], s: &SamplingParams) -> Result<TokenStream>;
    fn generate(&self, prompt: &str, s: &SamplingParams) -> Result<TokenStream>;

    /// P14-http: like [`Self::chat`] but carries per-request scheduling
    /// [`SubmitOpts`] (admission `priority` + optional `deadline`) from the HTTP
    /// layer down to the continuous-batching admission heap. The DEFAULT impl
    /// IGNORES `opts` and defers to [`Self::chat`], so every engine that does
    /// not own a priority-ordered driver (`ContiguousEngine`, `MockEngine`, the test
    /// fixtures) is byte-identical to the plain `chat` path — the opts only have
    /// an effect on [`crate::paged_batch::PagedBatchEngine`], which overrides
    /// this to thread them into its driver's heap + deadline enforcement.
    fn chat_scheduled(
        &self,
        msgs: &[ChatMessage],
        s: &SamplingParams,
        opts: SubmitOpts,
    ) -> Result<TokenStream> {
        let _ = opts;
        self.chat(msgs, s)
    }

    /// P14-http: [`Self::generate`] counterpart of [`Self::chat_scheduled`].
    /// DEFAULT impl ignores `opts` and defers to [`Self::generate`] (byte-
    /// identical); overridden by the paged engine to carry the opts to its
    /// admission heap.
    fn generate_scheduled(
        &self,
        prompt: &str,
        s: &SamplingParams,
        opts: SubmitOpts,
    ) -> Result<TokenStream> {
        let _ = opts;
        self.generate(prompt, s)
    }

    /// Whether this engine consumes image bytes attached to a
    /// [`ChatMessage::images`]. Default `false`: text-only engines
    /// (the v1 default) reject image-bearing requests with
    /// [`EngineError::VisionNotSupported`] via [`reject_if_has_images`]
    /// so the server can return a clean HTTP 400. A future
    /// `VlmEngine` overrides this to `true` and routes images
    /// through the V-3 vision pipeline + V-5 splice helper.
    fn supports_vision(&self) -> bool {
        false
    }

    /// Speculative-decoding driver. `self` is the **target** model;
    /// `draft` is a smaller / faster engine that proposes `k` tokens
    /// per round. The accept/reject loop from
    /// [`crate::speculative::accept_reject`] decides which prefix of
    /// the proposed tokens to commit.
    ///
    /// Default impl returns
    /// [`EngineError::SpeculationUnsupported`] — the trait method is
    /// here so [`ContiguousEngine`] (and future GPU engines) can override it
    /// without callers having to feature-detect.
    ///
    /// Returns a [`TokenStream`] that yields the committed tokens.
    /// The stream finishes after one round of speculation in this
    /// scaffold; multi-round speculation needs KV-rewind on reject,
    /// which lands alongside the paged-KV continuous-batching path.
    fn speculate(
        &self,
        _prompt: &str,
        _draft: std::sync::Arc<dyn Engine>,
        _k: u32,
        _s: &SamplingParams,
    ) -> Result<TokenStream> {
        Err(EngineError::SpeculationUnsupported)
    }

    /// Last-completed-request timing + token-count stats, or
    /// `None` if no request has yet completed (or this engine
    /// doesn't track per-request stats — e.g. `MockEngine`).
    ///
    /// Distinct name from `ContiguousEngine::last_request_stats` (which
    /// is an inherent method returning `RequestStats` directly)
    /// to avoid the inherent-vs-trait method-resolution clash —
    /// callers with a typed `ContiguousEngine` use the inherent; callers
    /// with `&dyn Engine` (the server's metrics handler) use this.
    ///
    /// Surfaces the `Last request: prefill X ms, decode Y ms,
    /// cache hits Z, generated N` row on the GUI Status page.
    /// Default returns `None` so engine impls without tracking
    /// don't need to opt in.
    fn last_request_stats_snapshot(&self) -> Option<RequestStats> {
        None
    }

    /// Cumulative-since-startup counters: total requests, total
    /// prefill / cache-hit / generated tokens, total prefill +
    /// decode time, derived prefix-cache hit rate. Surfaced on
    /// `/metrics` so operators can see at a glance whether the
    /// prefix cache is paying off. Default returns `None` for
    /// engines that don't track aggregate counters (e.g.
    /// `MockEngine`); `ContiguousEngine` overrides to return its live
    /// [`CumulativeStats`] snapshot.
    fn cumulative_stats_snapshot(&self) -> Option<CumulativeStatsSnapshot> {
        None
    }

    /// Tool-calling support — an OWNED handle to this engine's tokenizer,
    /// or `None` when the engine has no tokenizer (the test [`MockEngine`],
    /// or a model loaded without one). The server's tool/function-calling
    /// handlers render the chat prompt + build the tool-call grammar
    /// SERVER-SIDE, which needs the tokenizer BEFORE the per-model gate
    /// `.await`; returning an owned `Arc` (not a borrow) lets the handler
    /// hold it across that await without a borrow-vs-await clash. Both
    /// [`ContiguousEngine`] and [`crate::paged_batch::PagedBatchEngine`] override
    /// this — the tools path then runs identically on either engine, since
    /// the tool-call grammar is applied per-slot in both drivers.
    fn tokenizer_arc(&self) -> Option<std::sync::Arc<rustllama_tokenizer::Tokenizer>> {
        None
    }

    /// Tool-calling support — the engine's context window in tokens, used
    /// by the server to clamp the generation budget on the tools path (the
    /// generic counterpart of the inherent `max_ctx()` accessors on the
    /// concrete engines). The default derives it from the required
    /// [`Self::n_ctx`] so every engine has a sane value; `ContiguousEngine` /
    /// `PagedBatchEngine` override to return their stored `max_ctx` directly.
    fn max_ctx(&self) -> usize {
        self.n_ctx() as usize
    }

    /// P11 — attach (load, UNMERGED) a resident LoRA adapter under `name`,
    /// returning its adapted-tensor count. A later request selects it via
    /// [`SamplingParams::lora_adapter`]. Default: unsupported (every engine
    /// without a resident registry — `MockEngine`, test fixtures). `ContiguousEngine`
    /// and `PagedBatchEngine` override it.
    fn attach_lora_adapter(&self, _name: &str, _path: &std::path::Path) -> Result<usize> {
        Err(EngineError::Unimplemented(
            "this engine does not support LoRA adapters",
        ))
    }

    /// P11 — names of the resident LoRA adapters (empty when unsupported).
    fn lora_adapter_names(&self) -> Vec<String> {
        Vec::new()
    }

    /// P11 — whether a resident adapter named `name` exists. The server checks
    /// this to reject an unknown adapter selection with a clean 4xx before
    /// generation (never a silent base serve).
    fn has_lora_adapter(&self, _name: &str) -> bool {
        false
    }

    /// Per-MODEL recommended sampling defaults (see [`recommended_sampling`]),
    /// resolved once at load from a `generation_config.json` sidecar or the
    /// built-in per-architecture table. The server's `build_sampling` uses this
    /// as the BASE profile (request fields overlay on top, so an explicit
    /// request field always wins). Default `None` → the server keeps the
    /// generic [`SamplingParams::default`], so engines without a recommendation
    /// (`MockEngine`, test fixtures) are byte-identical to before. `ContiguousEngine`
    /// and [`crate::paged_batch::PagedBatchEngine`] override this to return the
    /// profile they computed at load.
    fn recommended_sampling(&self) -> Option<SamplingParams> {
        None
    }
}

/// Test-only fixture engine. Returns the prompt back tokenized as ASCII
/// bytes / a canned stream, so `rustllama-server`'s integration tests can
/// verify HTTP/API wiring without loading a real model. Never serves real
/// requests in production (that's [`ContiguousEngine`] and the GPU-accelerated
/// paths).
pub struct MockEngine;

impl Engine for MockEngine {
    fn metrics(&self) -> Metrics {
        Metrics {
            tokens_per_second: 0.0,
            context_used: 0,
            vram_estimate_mb: 0,
            ram_estimate_mb: 0,
            paged_total_pages: 0,
            paged_free_pages: 0,
            paged_active_slots: 0,
        }
    }
    fn n_ctx(&self) -> u32 {
        2048
    }
    fn vocab_size(&self) -> usize {
        256
    }
    fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        Ok(text.bytes().map(|b| b as u32).collect())
    }
    fn chat(&self, msgs: &[ChatMessage], _s: &SamplingParams) -> Result<TokenStream> {
        reject_if_has_images(msgs)?;
        let payload = msgs
            .iter()
            .map(|m| format!("[{}] {}", m.role, m.content))
            .collect::<Vec<_>>()
            .join(" / ");
        mock_stream(format!("(mock) you said: {payload}"))
    }
    fn generate(&self, prompt: &str, _s: &SamplingParams) -> Result<TokenStream> {
        mock_stream(format!("(mock) {prompt}"))
    }
}

fn mock_stream(s: String) -> Result<TokenStream> {
    let words: Vec<String> = s.split_whitespace().map(String::from).collect();
    let stream = async_stream::stream! {
        for (i, w) in words.into_iter().enumerate() {
            yield Ok(Token { id: i as u32, text: format!("{w} "), logprobs: None });
        }
    };
    Ok(Box::pin(stream))
}

#[cfg(test)]
mod recommended_sampling_tests {
    use super::*;

    #[test]
    fn qwen3_arch_pins_the_published_non_thinking_rec() {
        let s = recommended_sampling_for_arch("qwen3").expect("qwen3 has a rec");
        assert_eq!(s.top_k, 20);
        assert!((s.top_p - 0.8).abs() < 1e-6);
        assert!((s.temperature - 0.7).abs() < 1e-6);
        assert!((s.presence_penalty - 1.0).abs() < 1e-6);
        assert!((s.repeat_penalty - 1.0).abs() < 1e-6);
        // The MoE variant and a mixed-case arch string resolve identically.
        let moe = recommended_sampling_for_arch("Qwen3MoE").expect("qwen3moe has a rec");
        assert_eq!(moe.top_k, 20);
        // Qwen3.5 (the Gated-DeltaNet hybrid, e.g. Ornith) is the same family
        // and MUST pin the same recipe — without it, a `qwen35` GGUF with no
        // generation_config spirals into emoji/run-on repetition.
        for a in ["qwen35", "qwen35moe", "Qwen35"] {
            let q = recommended_sampling_for_arch(a).unwrap_or_else(|| panic!("{a} has a rec"));
            assert_eq!(q.top_k, 20, "{a}");
            assert!((q.top_p - 0.8).abs() < 1e-6, "{a}");
            assert!((q.presence_penalty - 1.0).abs() < 1e-6, "{a}");
        }
    }

    #[test]
    fn qwen2_arch_pins_its_rec() {
        let s = recommended_sampling_for_arch("qwen2").expect("qwen2 has a rec");
        assert_eq!(s.top_k, 20);
        assert!((s.top_p - 0.8).abs() < 1e-6);
        assert!((s.repeat_penalty - 1.05).abs() < 1e-6);
    }

    #[test]
    fn unknown_arch_has_no_rec_so_caller_keeps_the_generic_default() {
        assert!(recommended_sampling_for_arch("bert").is_none());
        assert!(recommended_sampling_for_arch("some-future-arch").is_none());
    }

    #[test]
    fn gguf_sampling_keys_apply_where_the_table_has_no_entry() {
        use rustllama_gguf::{write::GgufWriter, MetadataValue};
        let dir = std::env::temp_dir().join(format!("rl-gguf-sampling-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        let mut w = GgufWriter::create(&path).unwrap();
        for (k, v) in [
            (
                "general.architecture",
                MetadataValue::String("future".into()),
            ),
            ("general.sampling.temp", MetadataValue::F32(0.3)),
            ("general.sampling.top_k", MetadataValue::I32(7)),
            ("general.sampling.top_p", MetadataValue::F32(0.5)),
        ] {
            w.add_metadata(k, v).unwrap();
        }
        w.finish_header().unwrap();
        w.finish().unwrap();
        let s = recommended_sampling("future", &path).expect("the file's keys");
        assert!((s.temperature - 0.3).abs() < 1e-6);
        assert_eq!(s.top_k, 7);
        assert!((s.top_p - 0.5).abs() < 1e-6);
        // The curated table still wins where it has an entry.
        let q = recommended_sampling("qwen3", &path).unwrap();
        assert_eq!(q.top_k, 20);
        assert!((q.top_p - 0.8).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn generation_config_sidecar_overrides_only_present_fields() {
        let v = serde_json::json!({
            "temperature": 0.5,
            "top_p": 0.7,
            "repetition_penalty": 1.3,
            "do_sample": true
        });
        let s = sampling_from_generation_config_value(&v).expect("has sampling fields");
        assert!((s.temperature - 0.5).abs() < 1e-6);
        assert!((s.top_p - 0.7).abs() < 1e-6);
        assert!((s.repeat_penalty - 1.3).abs() < 1e-6);
        // Unspecified fields keep the generic default.
        let d = SamplingParams::default();
        assert_eq!(s.top_k, d.top_k);
        assert_eq!(s.presence_penalty, d.presence_penalty);
    }

    #[test]
    fn generation_config_without_sampling_fields_yields_none() {
        let v = serde_json::json!({ "bos_token_id": 1, "eos_token_id": 2 });
        assert!(sampling_from_generation_config_value(&v).is_none());
    }
}

#[cfg(test)]
mod vision_tests {
    use super::*;

    fn user(text: &str) -> ChatMessage {
        ChatMessage::text("user", text)
    }

    fn user_with_image(text: &str, image: Vec<u8>) -> ChatMessage {
        ChatMessage {
            role: "user".into(),
            content: text.into(),
            images: vec![image],
        }
    }

    /// Text-only message — gate passes.
    #[test]
    fn reject_if_has_images_passes_text_only() {
        let msgs = [user("hello"), user("world")];
        assert!(reject_if_has_images(&msgs).is_ok());
    }

    /// Empty `images` vec on every message — gate still passes
    /// (the gate looks at `is_empty`, not the presence of the field).
    #[test]
    fn reject_if_has_images_passes_when_images_vec_is_empty() {
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            images: Vec::new(),
        }];
        assert!(reject_if_has_images(&msgs).is_ok());
    }

    /// Any one message with attached images trips the gate.
    #[test]
    fn reject_if_has_images_errors_when_one_message_has_images() {
        let msgs = [
            user("describe: "),
            user_with_image("[image: data:...]", vec![0x89, 0x50, 0x4e, 0x47]),
        ];
        match reject_if_has_images(&msgs) {
            Err(EngineError::VisionNotSupported) => {}
            other => panic!("expected VisionNotSupported, got {other:?}"),
        }
    }

    /// `MockEngine::chat` rejects via the same gate. End-to-end pin.
    #[tokio::test]
    async fn mock_engine_chat_rejects_image_bearing_messages() {
        let engine = MockEngine;
        let sampling = SamplingParams::default();
        let msgs = vec![user_with_image("[image: ...]", vec![0xff, 0xd8, 0xff])];
        match engine.chat(&msgs, &sampling) {
            Err(EngineError::VisionNotSupported) => {}
            Ok(_) => panic!("MockEngine should reject image-bearing messages"),
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }

    /// `supports_vision` default is false; impls must opt in.
    #[test]
    fn supports_vision_default_is_false() {
        let engine = MockEngine;
        assert!(!engine.supports_vision());
    }

    /// `ChatMessage::text` builds a message with empty images.
    #[test]
    fn chat_message_text_constructor_leaves_images_empty() {
        let m = ChatMessage::text("user", "hello");
        assert_eq!(m.role, "user");
        assert_eq!(m.content, "hello");
        assert!(m.images.is_empty());
    }

    /// Serde round-trip: a JSON ChatMessage without `images` field
    /// deserializes cleanly with an empty `images` (so older callers
    /// and stored conversations still load).
    #[test]
    fn chat_message_deserializes_without_images_field() {
        let json = r#"{"role":"user","content":"hi"}"#;
        let m: ChatMessage = serde_json::from_str(json).unwrap();
        assert!(m.images.is_empty());
    }

    /// Serialization omits `images` when empty (so the on-wire shape
    /// stays compact for the text-only common case).
    #[test]
    fn chat_message_omits_empty_images_in_json() {
        let m = ChatMessage::text("user", "hi");
        let json = serde_json::to_string(&m).unwrap();
        assert!(!json.contains("images"), "json: {json}");
    }

    /// And conversely: when `images` is non-empty it serializes.
    #[test]
    fn chat_message_serializes_non_empty_images() {
        let m = ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            images: vec![vec![1, 2, 3]],
        };
        let json = serde_json::to_string(&m).unwrap();
        assert!(json.contains("images"), "json: {json}");
    }
}

#[cfg(test)]
mod cumulative_stats_tests {
    use super::*;

    fn req(
        prefill_ms: f64,
        decode_ms: f64,
        prefilled: u32,
        hits: u32,
        generated: u32,
    ) -> RequestStats {
        RequestStats {
            prefill_ms,
            decode_ms,
            tokens_prefilled: prefilled,
            cache_hit_tokens: hits,
            tokens_generated: generated,
            first_token_from_prefill: false,
            tool_call_limit_hit: false,
        }
    }

    #[test]
    fn snapshot_of_fresh_counters_is_zero_with_zero_hit_rate() {
        let c = CumulativeStats::default();
        let s = c.snapshot();
        assert_eq!(s.total_requests, 0);
        assert_eq!(s.total_tokens_prefilled, 0);
        assert_eq!(s.total_cache_hit_tokens, 0);
        assert_eq!(s.total_tokens_generated, 0);
        assert_eq!(s.total_prefill_ms, 0.0);
        assert_eq!(s.total_decode_ms, 0.0);
        assert_eq!(
            s.prefix_cache_hit_rate, 0.0,
            "zero requests must report 0.0, not NaN"
        );
    }

    #[test]
    fn add_speculation_accumulates_and_derives_acceptance_rate() {
        let c = CumulativeStats::default();
        // Fresh: no speculation → rate 0.0, not NaN.
        assert_eq!(c.snapshot().spec_acceptance_rate, 0.0);
        c.add_speculation(8, 6);
        c.add_speculation(8, 2);
        // Empty round: no acceptance signal, must not count.
        c.add_speculation(0, 0);
        // Defensive clamp: accepted can never exceed drafted.
        c.add_speculation(4, 9);
        let s = c.snapshot();
        assert_eq!(s.total_spec_rounds, 3, "0-draft round not counted");
        assert_eq!(s.total_spec_drafted, 20, "8 + 8 + 4");
        assert_eq!(s.total_spec_accepted, 12, "6 + 2 + 4 (clamped)");
        assert!(
            (s.spec_acceptance_rate - 0.6).abs() < 1e-9,
            "12 / 20; got {}",
            s.spec_acceptance_rate
        );
    }

    #[test]
    fn add_sums_counters_and_computes_hit_rate() {
        let c = CumulativeStats::default();
        c.add(&req(10.0, 100.0, 80, 20, 50));
        c.add(&req(5.0, 200.0, 40, 60, 100));
        let s = c.snapshot();
        assert_eq!(s.total_requests, 2);
        assert_eq!(s.total_tokens_prefilled, 120, "80 + 40");
        assert_eq!(s.total_cache_hit_tokens, 80, "20 + 60");
        assert_eq!(s.total_tokens_generated, 150, "50 + 100");
        assert!((s.total_prefill_ms - 15.0).abs() < 1e-6);
        assert!((s.total_decode_ms - 300.0).abs() < 1e-6);
        // Hit rate = 80 / (80 + 120) = 0.4
        assert!(
            (s.prefix_cache_hit_rate - 0.4).abs() < 1e-9,
            "got {}",
            s.prefix_cache_hit_rate
        );
    }

    #[test]
    fn add_zero_prompt_request_does_not_break_hit_rate() {
        // A "decode-only" request (e.g. a generation that hit
        // the cache 100% and had no prefill forwards) must not
        // produce NaN.
        let c = CumulativeStats::default();
        c.add(&req(0.0, 50.0, 0, 0, 20));
        let s = c.snapshot();
        assert_eq!(s.prefix_cache_hit_rate, 0.0);
    }

    #[test]
    fn add_full_hit_request_reports_hit_rate_one() {
        let c = CumulativeStats::default();
        c.add(&req(0.0, 50.0, 0, 100, 20));
        let s = c.snapshot();
        assert!(
            (s.prefix_cache_hit_rate - 1.0).abs() < 1e-9,
            "100% cache hit must be 1.0; got {}",
            s.prefix_cache_hit_rate
        );
    }

    #[test]
    fn add_negative_ms_floors_to_zero() {
        // Clock-skew defense: a negative `prefill_ms` (shouldn't
        // happen, but Instant::elapsed has been seen to return
        // 0 across thread migrations) must not wrap the u64
        // counter or appear as a huge positive value.
        let c = CumulativeStats::default();
        c.add(&req(-1.0, -1.0, 10, 0, 10));
        let s = c.snapshot();
        assert_eq!(s.total_prefill_ms, 0.0);
        assert_eq!(s.total_decode_ms, 0.0);
    }
}
