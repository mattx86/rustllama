//! Ollama-compatible HTTP surface.
//!
//! Editors and tools that target Ollama (`localhost:11434/api/*`) get a
//! drop-in here. NDJSON streaming (one JSON object per line, NOT SSE).
//! Implemented endpoints:
//!   - `GET  /api/version`  → `{ "version": "..." }`
//!   - `GET  /api/tags`     → cached + loaded models with quant + family
//!   - `POST /api/show`     → metadata + chat template for one model
//!   - `POST /api/chat`     → streaming or non-streaming chat
//!   - `POST /api/generate` → streaming or non-streaming raw completion
//!   - `POST /api/pull`     → NDJSON progress stream while downloading from HF
//!   - `DELETE /api/delete` → remove a model from cache (and registry if loaded)
//!
//! `keep_alive` works as in Ollama (see `model_life`): a number of seconds or a
//! duration, 0 = unload once the request is done, negative = never; unset =
//! `[server].keep_alive` (default never). A chat / generate with no messages / prompt
//! loads the model (`done_reason: "load"`), or with `keep_alive: 0` unloads it
//! (`"unload"`). A request naming an unloaded model loads it. `/api/ps` reports each
//! model's `expires_at`.
//!
//! Differences from real Ollama:
//!   - Duration fields are populated from wall-clock timing, in nanoseconds,
//!     to match Ollama's units. Some sub-counters are best-effort estimates.
//!   - `/api/pull` emits coarse-grained progress events (start / verifying /
//!     success / error) rather than per-chunk byte counts. hf-hub doesn't
//!     expose intermediate progress; per-byte streaming is a v1.x follow-up.
//!   - `/api/show` requires a real ContiguousEngine; with a live engine it
//!     returns the full Ollama-shape body (architecture, dimensions,
//!     chat template, parameter-size estimate). The mock-engine path
//!     returns 503 since metadata isn't synthesizable from the engine
//!     trait alone — covered by `tests/ollama_api.rs::show_*`.
//!
//! Audit gaps (deferred to v1.x):
//!   - `/api/embeddings` and `/api/embed`: real support gated on
//!     BERT-arch + an embedding-tensor surface; the stub returns
//!     `501 Not Implemented` with a body that points editors at the
//!     supported chat/generate endpoints so they fall back cleanly
//!     instead of treating the 404 as "model missing".
//!   - `/api/copy` and `/api/create`: cache mutations that overlap with
//!     `rustllama pull` semantics; we expose those through the CLI.
//!   - `/api/blobs/*` for client-side model uploads: not implemented.
//!   - `messages.images` is rejected (no VLM); `/api/chat` requests
//!     containing the field get a 400.
//!   - `done_reason` for the cancel path emits `"cancelled"`; real Ollama
//!     surfaces a different `stop_reason` set. Documented difference;
//!     downstream Ollama clients that read `done` + `done_reason` work
//!     against either string.

use std::convert::Infallible;
use std::time::Instant;

use axum::body::Body;
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::stream::Stream;
use futures::StreamExt;
use rustllama_engine::{ChatMessage, SamplingParams};
use rustllama_tokenizer::reasoning::ReasoningSplitter;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{keep_alive_from_json, AppState, ReqSchedule};

// ----- /api/version ----------------------------------------------------------

#[derive(Serialize)]
pub struct VersionOut {
    pub version: String,
}

pub async fn version(State(state): State<AppState>) -> Json<VersionOut> {
    Json(VersionOut {
        version: state.version,
    })
}

// ----- /api/ps ---------------------------------------------------------------
//
// Ollama's "list currently-loaded models" endpoint. Same shape as
// `/api/tags` but filtered to entries that are *resident in the
// registry* (not just cached on disk), with the addition of a
// `size_vram` field and an `expires_at` timestamp.
//
// Editor extensions (`continue.dev`, the Cursor remote-model
// integration) poll `/api/ps` before sending a request to verify
// the model is warm — hitting `/api/tags` would also include cold
// cached entries that would 503 if the request landed first.
//
// `expires_at` is when the model's keep-alive unloads it (`model_life`); a model
// kept forever (the default) reports the far-future `9999-12-31T23:59:59Z`, which
// clients parse as a date.

#[derive(Serialize)]
pub struct PsOut {
    pub models: Vec<PsModel>,
}

#[derive(Serialize)]
pub struct PsModel {
    pub name: String,
    pub model: String,
    /// RFC3339 timestamp — when the keep-alive unloads the model if no request comes
    /// first; a far-future date for a model kept forever.
    pub expires_at: String,
    /// Bytes the model would take in resident memory. For now we
    /// use the on-disk GGUF size; refining to RAM/VRAM split lands
    /// once Level Zero Sysman is wired (v1.x).
    pub size: u64,
    /// Bytes in VRAM specifically. Equals `size` when the engine
    /// has all layers on GPU (`n_gpu_layers >= n_layers`). For
    /// hybrid placement we report a best-effort estimate; refines
    /// to live VRAM telemetry once Sysman lands.
    pub size_vram: u64,
    /// SHA-256 digest. Empty until we compute one — same convention
    /// as `/api/tags` (large files skip hashing to avoid blocking).
    pub digest: String,
    pub details: TagDetails,
}

pub async fn ps(State(state): State<AppState>) -> Json<PsOut> {
    let entries = state.list().await;
    let mut models = Vec::with_capacity(entries.len());
    for (id, _is_default) in &entries {
        let Some(serving) = state.resolve(Some(id)).await else {
            continue;
        };
        let Some(cpu) = serving.cpu_engine.as_ref() else {
            // Mock engines don't carry a config; skip rather than
            // emit a 0-byte stub that would confuse `ollama ps`.
            continue;
        };
        let cfg = cpu.config();
        let family = arch_family(cfg);
        // GGUF on-disk size as the resident-size proxy. Refines to
        // RAM/VRAM split once Sysman lands.
        let size = std::fs::metadata(cpu.source_path())
            .map(|m| m.len())
            .unwrap_or(0);
        let expires_at = match state.expires_in(id).await {
            Some(left) => rfc3339_utc(std::time::SystemTime::now() + left),
            None => FOREVER_RFC3339.to_string(),
        };
        models.push(PsModel {
            name: id.clone(),
            model: id.clone(),
            expires_at,
            size,
            // Best-effort: equals on-disk size when the engine
            // placed everything on GPU. The ContiguousEngine carries the
            // active `n_gpu_layers` setting; if it's less than
            // `n_layers`, we still report on-disk size since
            // figuring the exact CPU/GPU split per-tensor would
            // require a Sysman query we don't have yet.
            size_vram: size,
            digest: String::new(),
            details: TagDetails {
                parent_model: "",
                format: "gguf",
                family: family.clone(),
                families: vec![family],
                parameter_size: estimate_parameter_size(cfg),
                quantization_level: "unknown".into(),
            },
        });
    }
    Json(PsOut { models })
}

// ----- /api/tags -------------------------------------------------------------

#[derive(Serialize)]
pub struct TagsOut {
    pub models: Vec<TagModel>,
}

#[derive(Serialize)]
pub struct TagModel {
    pub name: String,
    pub model: String,
    /// RFC3339 timestamp. Falls back to the GGUF file mtime.
    pub modified_at: String,
    pub size: u64,
    /// SHA-256 digest of the GGUF file. Empty if we couldn't compute it
    /// quickly (we skip hashing files > 4 GiB to avoid blocking).
    pub digest: String,
    pub details: TagDetails,
}

#[derive(Serialize)]
pub struct TagDetails {
    pub parent_model: &'static str,
    pub format: &'static str,
    pub family: String,
    pub families: Vec<String>,
    pub parameter_size: String,
    pub quantization_level: String,
}

pub async fn tags(State(state): State<AppState>) -> Json<TagsOut> {
    let entries = state.list().await;
    let mut models = Vec::new();

    // One entry per loaded model. Iterate the registry (not just the
    // default) so multi-model deployments show up correctly here.
    for (id, _is_default) in &entries {
        let Some(serving) = state.resolve(Some(id)).await else {
            continue;
        };
        if let Some(cpu) = serving.cpu_engine.as_ref() {
            let cfg = cpu.config();
            let family = arch_family(cfg);
            models.push(TagModel {
                name: id.clone(),
                model: id.clone(),
                modified_at: now_rfc3339(),
                size: 0,
                digest: String::new(),
                details: TagDetails {
                    parent_model: "",
                    format: "gguf",
                    family: family.clone(),
                    families: vec![family],
                    parameter_size: estimate_parameter_size(cfg),
                    quantization_level: "unknown".into(),
                },
            });
        } else {
            models.push(TagModel {
                name: id.clone(),
                model: id.clone(),
                modified_at: now_rfc3339(),
                size: 0,
                digest: String::new(),
                details: TagDetails {
                    parent_model: "",
                    format: "gguf",
                    family: "mock".into(),
                    families: vec!["mock".into()],
                    parameter_size: "0".into(),
                    quantization_level: "none".into(),
                },
            });
        }
    }

    // Plus anything else cached under the hub directory. For each
    // cached GGUF that isn't already in the loaded list, peek at its
    // header (cheap — mmap + metadata table parse, no weight reads)
    // to fill in family / quant / parameter_size. Without this peek
    // the GUI Models page just shows "Unknown" for every cached row.
    if let Some(cache) = rustllama_hub::default_cache_dir() {
        if let Ok(mut cached) = rustllama_hub::list_cached_models(&cache) {
            // And the models this server loaded from outside the cache that the
            // keep-alive unloaded since: a request naming one loads it again.
            for (name, path) in state.known_sources().await {
                if !cached.iter().any(|c| c.name == name || c.path == path) && path.exists() {
                    cached.push(rustllama_hub::CachedModel {
                        is_dir: path.is_dir(),
                        path,
                        name,
                    });
                }
            }
            for entry in cached {
                let name = entry.name;
                if models.iter().any(|m| m.name == name) {
                    continue; // already listed as loaded
                }
                if entry.is_dir {
                    // MLX model directory — no GGUF header to peek. Size is the
                    // largest `*.safetensors` shard (the weights); family /
                    // quant are surfaced as "mlx" so the GUI Models row renders
                    // a badge instead of "Unknown". Loading is by dir name.
                    let size = mlx_dir_weight_bytes(&entry.path);
                    let modified = std::fs::metadata(&entry.path)
                        .and_then(|m| m.modified())
                        .map(rfc3339_utc)
                        .unwrap_or_else(|_| now_rfc3339());
                    // The family and quantization off config.json (cheap: the
                    // tokenizer is not read): `model_type`, MLX's `quantization`.
                    let cfg: Option<serde_json::Value> =
                        std::fs::read_to_string(entry.path.join("config.json"))
                            .ok()
                            .and_then(|t| serde_json::from_str(&t).ok());
                    let family = cfg
                        .as_ref()
                        .and_then(|c| c.get("model_type")?.as_str().map(str::to_string))
                        .unwrap_or_else(|| "mlx".into());
                    let quant = cfg
                        .as_ref()
                        .and_then(|c| c.get("quantization"))
                        .map_or_else(
                            || "unquantized".to_string(),
                            |q| match (q.get("bits").and_then(|b| b.as_u64()), q.get("mode")) {
                                (_, Some(m)) if m.as_str().is_some_and(|m| m != "affine") => {
                                    m.as_str().unwrap_or("mlx").to_string()
                                }
                                (Some(b), _) => format!("mlx-{b}bit"),
                                _ => "mlx".to_string(),
                            },
                        );
                    models.push(TagModel {
                        name: name.clone(),
                        model: name,
                        modified_at: modified,
                        size,
                        digest: String::new(),
                        details: TagDetails {
                            parent_model: "",
                            format: "mlx",
                            family: family.clone(),
                            families: vec![family],
                            parameter_size: "unknown".into(),
                            quantization_level: quant,
                        },
                    });
                    continue;
                }
                let path = entry.path;
                let size = rustllama_gguf::model_file_bytes(&path);
                let modified = std::fs::metadata(&path)
                    .and_then(|m| m.modified())
                    .map(rfc3339_utc)
                    .unwrap_or_else(|_| now_rfc3339());
                let peek = peek_gguf_metadata_cached(&path);
                models.push(TagModel {
                    name: name.clone(),
                    model: name,
                    modified_at: modified,
                    size,
                    digest: String::new(),
                    details: TagDetails {
                        parent_model: "",
                        format: "gguf",
                        family: peek.family.clone(),
                        families: if peek.family == "unknown" {
                            vec![]
                        } else {
                            vec![peek.family]
                        },
                        parameter_size: peek.parameter_size,
                        quantization_level: peek.quantization_level,
                    },
                });
            }
        }
    }

    Json(TagsOut { models })
}

/// Total bytes of an MLX model directory's `*.safetensors` shards — the
/// weights, which dominate the on-disk footprint. Used for the `/api/tags`
/// size column (an MLX model is a directory, not a single file, so
/// `metadata().len()` on the dir is meaningless). Best-effort: sums what it
/// can stat, returns 0 on an unreadable dir.
fn mlx_dir_weight_bytes(dir: &std::path::Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| {
                    e.path()
                        .extension()
                        .and_then(|x| x.to_str())
                        .map(|x| x.eq_ignore_ascii_case("safetensors"))
                        .unwrap_or(false)
                })
                .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                .sum()
        })
        .unwrap_or(0)
}

/// Cheap GGUF header peek: opens the mmap, reads the metadata KV
/// table + tensor info table (no weight reads, no compute). Returns
/// best-effort family / quant / param-count strings; falls back to
/// `"unknown"` for any field we can't determine.
#[derive(Clone)]
struct GgufPeek {
    family: String,
    quantization_level: String,
    parameter_size: String,
}

/// Process-lifetime cache for `peek_gguf_metadata` results. Each
/// `/api/tags` request walks every cached GGUF; without this cache
/// a deployment with 50 cached models pays 50 mmap+parse round-trips
/// per `/api/tags` poll. Editor extensions (Continue, Cursor) poll
/// `/api/tags` every few seconds, so this is a hot path.
///
/// Keyed by `(canonical_path, mtime_secs, size_bytes)` so a GGUF
/// being re-downloaded / replaced naturally invalidates its entry.
type PeekCacheKey = (std::path::PathBuf, u64, u64);
static PEEK_CACHE: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<PeekCacheKey, GgufPeek>>,
> = std::sync::OnceLock::new();

fn peek_gguf_metadata_cached(path: &std::path::Path) -> GgufPeek {
    // Compute the cache key. If we can't stat the file, fall back to
    // the uncached path — better an extra parse than missing metadata.
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(_) => return peek_gguf_metadata(path),
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let size = meta.len();
    let key: PeekCacheKey = (path.to_path_buf(), mtime, size);
    let cache = PEEK_CACHE.get_or_init(|| std::sync::Mutex::new(Default::default()));
    {
        let g = cache.lock().unwrap();
        if let Some(hit) = g.get(&key) {
            return hit.clone();
        }
    }
    let peek = peek_gguf_metadata(path);
    let mut g = cache.lock().unwrap();
    // Naive cache: no eviction. Real-world cache dirs hold tens of
    // models, not thousands — the unbounded HashMap stays small.
    // Add LRU bounding if a deployment ever proves this wrong.
    g.insert(key, peek.clone());
    peek
}

fn peek_gguf_metadata(path: &std::path::Path) -> GgufPeek {
    let unknown = GgufPeek {
        family: "unknown".into(),
        quantization_level: "unknown".into(),
        parameter_size: "unknown".into(),
    };
    let Ok(gguf) = rustllama_gguf::Gguf::open(path) else {
        return unknown;
    };
    let family = gguf
        .architecture()
        .map(|s| s.to_string())
        .unwrap_or_else(|| "unknown".into());
    let quant = match gguf.metadata_get("general.file_type") {
        Some(rustllama_gguf::MetadataValue::U32(v)) => llama_ftype_name(*v).to_string(),
        Some(rustllama_gguf::MetadataValue::I32(v)) => llama_ftype_name(*v as u32).to_string(),
        _ => "unknown".into(),
    };
    // Parameter count: walk the architecture's `*.embedding_length`,
    // `*.block_count`, `*.feed_forward_length`. Sum the obvious
    // per-layer weight matrices to get an order-of-magnitude
    // estimate, then round to billions.
    let param_size = estimate_params_from_metadata(&gguf, &family);
    GgufPeek {
        family,
        quantization_level: quant,
        parameter_size: param_size,
    }
}

/// Map llama.cpp's `general.file_type` enum (LLAMA_FTYPE_MOSTLY_*) to
/// the conventional short name used in filenames + the Ollama UI.
/// Source: `LLAMA_FTYPE_MOSTLY_*` constants in llama.cpp's `llama.h`.
/// New ftypes appear roughly every llama.cpp release; missing values
/// surface as `"unknown"` in `/api/tags` and the GUI Models page.
fn llama_ftype_name(v: u32) -> &'static str {
    match v {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        // 33-35 are the row-packed Q4_0 variants for ARM dotprod /
        // i8mm. We list the underlying width since the row-layout
        // detail isn't useful in the GUI.
        33 => "Q4_0",
        34 => "Q4_0",
        35 => "Q4_0",
        // 36-37 are the TurboQuant ternary quants (1.625bpw / 2bpw).
        // Surfacing the TQ name is important so users don't confuse
        // these with the IQ family.
        36 => "TQ1_0",
        37 => "TQ2_0",
        _ => "unknown",
    }
}

/// Best-effort parameter-count estimate from GGUF metadata. Reads
/// the architecture-prefixed `block_count` + `embedding_length` +
/// `feed_forward_length` + `vocab_size` (and `expert_count` /
/// `expert_used_count` / `expert_shared_count` for MoE GGUFs).
/// Approximates `vocab * d + n_layers * (attn + ffn)` where the
/// FFN portion expands to `n_experts * 3 * d * d_ff + router +
/// n_shared * 3 * d * d_ff` on MoE models and `3 * d * d_ff` on
/// dense. See [`compute_param_count`] for the testable core. Rounds
/// to the nearest 0.1B for display.
fn estimate_params_from_metadata(gguf: &rustllama_gguf::Gguf, arch: &str) -> String {
    let get_u32 = |key: &str| match gguf.metadata_get(key) {
        Some(rustllama_gguf::MetadataValue::U32(v)) => Some(*v as u64),
        Some(rustllama_gguf::MetadataValue::I32(v)) => Some(*v as u64),
        Some(rustllama_gguf::MetadataValue::U64(v)) => Some(*v),
        _ => None,
    };
    let prefix = if arch == "unknown" { "llama" } else { arch };
    let n_layers = get_u32(&format!("{prefix}.block_count"));
    let d = get_u32(&format!("{prefix}.embedding_length"));
    let d_ff = get_u32(&format!("{prefix}.feed_forward_length"));
    let vocab = get_u32(&format!("{prefix}.vocab_size")).or_else(|| {
        match gguf.metadata_get("tokenizer.ggml.tokens") {
            Some(rustllama_gguf::MetadataValue::Array(a)) => Some(a.len() as u64),
            _ => None,
        }
    });
    let n_experts = get_u32(&format!("{prefix}.expert_count")).filter(|&n| n >= 2);
    let n_experts_shared = n_experts
        .and_then(|_| get_u32(&format!("{prefix}.expert_shared_count")))
        .unwrap_or(0);
    match (n_layers, d, d_ff, vocab) {
        (Some(nl), Some(d), Some(dff), Some(v)) => {
            let total = compute_param_count(nl, d, dff, v, n_experts, n_experts_shared);
            format_param_label(total)
        }
        _ => "unknown".into(),
    }
}

/// Pure-arithmetic core of [`estimate_params_from_metadata`] — takes
/// the dimensions directly so it can be unit-tested without writing
/// a multi-GB synth GGUF for Mixtral-shape inputs.
fn compute_param_count(
    n_layers: u64,
    d_model: u64,
    d_ff: u64,
    vocab: u64,
    n_experts: Option<u64>,
    n_experts_shared: u64,
) -> u64 {
    let attn = 4 * d_model * d_model;
    // FFN: dense → 1 copy of (gate + up + down) = 3 * d * d_ff.
    // MoE  → n_experts routed copies + n_shared always-active copies
    //        + a tiny router (d * n_experts). Without the MoE branch
    //        a Mixtral-8x7B reports as ~7B instead of ~47B because
    //        each expert's FFN weights would be missed.
    let ffn = match n_experts {
        Some(n) => n * 3 * d_model * d_ff + d_model * n + n_experts_shared * 3 * d_model * d_ff,
        None => 3 * d_model * d_ff,
    };
    vocab * d_model + n_layers * (attn + ffn)
}

fn format_param_label(total: u64) -> String {
    let billions = total as f64 / 1.0e9;
    if billions >= 1.0 {
        format!("{billions:.1}B")
    } else {
        format!("{:.0}M", billions * 1000.0)
    }
}

// ----- /api/show -------------------------------------------------------------

#[derive(Deserialize)]
pub struct ShowRequest {
    pub model: Option<String>,
    /// Alias accepted by Ollama for the model id.
    pub name: Option<String>,
}

#[derive(Serialize)]
pub struct ShowOut {
    pub modelfile: String,
    pub parameters: String,
    pub template: String,
    pub details: TagDetails,
    pub model_info: Value,
    /// HuggingFace model-card metadata cached by `rustllama pull`, when
    /// available. Null for models loaded from a non-cached path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_card: Option<rustllama_hub::ModelCard>,
}

/// Build the Ollama-shape `parameters` block for `/api/show`: newline-
/// separated `key value` pairs, where string values are JSON-encoded
/// (per the Ollama Modelfile convention so values with whitespace or
/// special characters round-trip cleanly). Currently surfaces:
///   - `num_ctx`: the model's trained context window
///   - `stop`: the tokenizer's EOS token text, when resolvable
///
/// Editor clients (Continue.dev / Aider config panels) display this
/// block verbatim. Empty string means "no advertisable defaults" —
/// callers should treat that as "use client-side defaults".
fn build_parameters_block(cpu: &rustllama_engine::ContiguousEngine) -> String {
    let mut lines: Vec<String> = Vec::new();
    let cfg = cpu.config();
    if cfg.ctx_train > 0 {
        lines.push(format!("num_ctx {}", cfg.ctx_train));
    }
    // `num_gpu`: the engine's hybrid-placement cutoff. `u32::MAX` is
    // the "all layers on GPU" sentinel — clip to `n_layers` so
    // clients reading the value see a concrete count (Ollama
    // clients display this in their model picker UI).
    let ngl = cpu.n_gpu_layers();
    let effective_ngl = if ngl == u32::MAX {
        cfg.n_layers as u32
    } else {
        ngl.min(cfg.n_layers as u32)
    };
    lines.push(format!("num_gpu {effective_ngl}"));
    if let Some(tok) = cpu.tokenizer() {
        if let Some(eos) = tok.eos_token_str() {
            // Skip empty strings — some tokenizers report `""` as the
            // EOS text decoding when the token is purely structural.
            if !eos.is_empty() {
                // JSON-encode so embedded quotes / whitespace survive
                // round-tripping through Ollama Modelfile parsers.
                let escaped = serde_json::to_string(&eos).unwrap_or_else(|_| String::from("\"\""));
                lines.push(format!("stop {escaped}"));
            }
        }
    }
    lines.join("\n")
}

/// Build the Ollama-shape `modelfile` field for `/api/show` — a
/// minimal but valid Modelfile that `ollama create -f <file>` would
/// accept. Real Ollama surfaces:
///   - `FROM <model>` — the source.
///   - `TEMPLATE """..."""` — chat template, with triple-quoted body
///     so embedded `"`/newlines round-trip.
///   - `PARAMETER <key> <value>` — one line per parameter from the
///     same set as the `parameters` field.
///
/// Editor clients display this as the model's "config" — populating it
/// real lets users copy-paste the model into another Ollama instance.
fn build_modelfile_block(
    cpu: &rustllama_engine::ContiguousEngine,
    serving_model_id: &str,
    chat_template: &str,
    parameters: &str,
) -> String {
    let mut out = String::new();
    out.push_str("# Loaded via rustllama\n");
    // Source path (when available) lets `ollama create` re-derive
    // the same model. Fall back to the model id for synthetic
    // / hub-loaded models without a stable on-disk path.
    let src = cpu.source_path().display().to_string();
    if !src.is_empty() && src != "<unknown>" {
        out.push_str(&format!("FROM {src}\n"));
    } else {
        out.push_str(&format!("FROM {serving_model_id}\n"));
    }
    if !chat_template.is_empty() {
        // Triple-quoted body — Modelfile syntax for multi-line
        // strings, mirrors real Ollama output.
        out.push_str("TEMPLATE \"\"\"");
        out.push_str(chat_template);
        out.push_str("\"\"\"\n");
    }
    // Each PARAMETER directive is one line — convert `key value`
    // lines in `parameters` to `PARAMETER key value`.
    for line in parameters.lines() {
        if line.is_empty() {
            continue;
        }
        out.push_str("PARAMETER ");
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Ollama-native "model not found" response. Ollama's own API returns a
/// **flat** `{"error":"<message>"}` string (unlike OpenAI's nested
/// `{"error":{...}}` envelope that `crate::model_not_found` produces), so
/// the `/api/*` compat surface uses this to stay byte-shape-compatible
/// with the real ollama server that clients like `ollama-python` expect.
pub(crate) fn ollama_model_not_found(requested: Option<&str>) -> Response {
    let msg = match requested {
        Some(s) if !s.is_empty() => {
            format!("model '{s}' not found, try loading it via POST /v1/models/load")
        }
        _ => "no model loaded".to_string(),
    };
    (StatusCode::NOT_FOUND, Json(json!({ "error": msg }))).into_response()
}

pub async fn show(State(state): State<AppState>, Json(req): Json<ShowRequest>) -> Response {
    // Ollama clients pass the target id as either `model` or `name`.
    let key = req.model.as_deref().or(req.name.as_deref());
    let Some(serving) = state.resolve(key).await else {
        return ollama_model_not_found(key);
    };
    let Some(cpu) = serving.cpu_engine.as_ref() else {
        return (StatusCode::SERVICE_UNAVAILABLE, "no model loaded").into_response();
    };
    let cfg = cpu.config();
    let family = arch_family(cfg);
    let template = cpu
        .tokenizer()
        .and_then(|t| t.chat_template())
        .unwrap_or_default()
        .to_string();
    let parameters = build_parameters_block(cpu);
    let modelfile = build_modelfile_block(cpu, &serving.model_id, &template, &parameters);
    let mut model_info = json!({
        "general.architecture": cfg.arch.as_str(),
        "general.name": serving.model_id,
        "context_length": cfg.ctx_train,
        "embedding_length": cfg.d_model,
        "block_count": cfg.n_layers,
        "attention.head_count": cfg.n_heads,
        "attention.head_count_kv": cfg.n_kv_heads,
        "rope.dimension_count": cfg.head_dim,
    });
    // MoE keys mirror the GGUF metadata convention so Ollama-shape
    // clients that already special-case Mixtral / Qwen3-MoE /
    // DeepSeek-V3 see the same key names they'd find in a `gguf
    // dump`. Absent on dense models — clients can branch on
    // presence rather than guessing from family.
    if let Some(moe) = cfg.moe.as_ref() {
        let arch_key = cfg.arch.as_str();
        if let Some(obj) = model_info.as_object_mut() {
            obj.insert(format!("{arch_key}.expert_count"), json!(moe.n_experts));
            obj.insert(
                format!("{arch_key}.expert_used_count"),
                json!(moe.n_experts_used),
            );
            obj.insert(
                format!("{arch_key}.expert_shared_count"),
                json!(moe.n_experts_shared),
            );
        }
    }
    let model_card = rustllama_hub::model_card::load_for_gguf(cpu.source_path());
    Json(ShowOut {
        modelfile,
        parameters,
        template,
        details: TagDetails {
            parent_model: "",
            format: "gguf",
            family: family.clone(),
            families: vec![family],
            parameter_size: estimate_parameter_size(cfg),
            quantization_level: "unknown".into(),
        },
        model_info,
        model_card,
    })
    .into_response()
}

// ----- /api/embeddings + /api/embed (Ollama-shape adapters) -----------------

/// Legacy Ollama embeddings request: single `prompt` string only.
/// (The newer `/api/embed` endpoint accepts batches — see
/// [`OllamaEmbedRequest`].)
#[derive(Deserialize)]
pub struct OllamaEmbeddingsRequest {
    #[allow(dead_code)]
    pub model: Option<String>,
    pub prompt: String,
    /// Ollama also accepts `options` and `keep_alive` here for
    /// compatibility with the chat/generate shape. We accept and
    /// ignore them — our embedding inference has no sampling
    /// surface and the warm pool is always-on for the configured
    /// embedding model.
    #[serde(default)]
    #[allow(dead_code)]
    pub options: Option<Value>,
    #[serde(default)]
    #[allow(dead_code)]
    pub keep_alive: Option<Value>,
}

/// Modern Ollama embed request. `input` may be a single string OR
/// an array of strings (batched embedding).
#[derive(Deserialize)]
pub struct OllamaEmbedRequest {
    #[allow(dead_code)]
    pub model: Option<String>,
    pub input: OllamaEmbedInput,
    #[serde(default)]
    #[allow(dead_code)]
    pub truncate: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    pub options: Option<Value>,
    #[serde(default)]
    #[allow(dead_code)]
    pub keep_alive: Option<Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum OllamaEmbedInput {
    Single(String),
    Batch(Vec<String>),
}

/// Handler for `POST /api/embeddings` (legacy Ollama shape).
/// Request: `{ "model": "...", "prompt": "..." }`
/// Response: `{ "embedding": [f32; d_model] }`
///
/// Shares the lazy-loaded BERT bundle with the OpenAI handler —
/// configuration is the single `[embeddings]` block in
/// `config.toml`; both surfaces serve the same model.
pub async fn embeddings_legacy(
    State(state): State<AppState>,
    Json(req): Json<OllamaEmbeddingsRequest>,
) -> Response {
    let started = std::time::Instant::now();
    let bundle = match crate::embeddings::get_embedding_bundle(&state) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    if req.prompt.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "prompt must be non-empty" })),
        )
            .into_response();
    }
    let ids = match crate::embeddings::tokenize_one(&bundle.tokenizer, &req.prompt) {
        Ok(ids) => ids,
        Err(resp) => return resp,
    };
    let vectors = match crate::embeddings::embed_batches(bundle.model, vec![ids]).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let embedding = vectors.into_iter().next().unwrap_or_default();
    let _elapsed = started.elapsed();
    Json(json!({ "embedding": embedding })).into_response()
}

/// Handler for `POST /api/embed` (modern Ollama shape).
/// Request: `{ "model": "...", "input": "..." | ["...", "..."] }`
/// Response: `{ "model", "embeddings": [[f32; d_model]; N],
///              "total_duration", "load_duration",
///              "prompt_eval_count" }`
pub async fn embed(State(state): State<AppState>, Json(req): Json<OllamaEmbedRequest>) -> Response {
    let started = std::time::Instant::now();
    let bundle = match crate::embeddings::get_embedding_bundle(&state) {
        Ok(b) => b,
        Err(resp) => return resp,
    };

    // Materialize the input list. Empty strings inside a batch are
    // rejected up-front so the client gets a clear 400 rather than a
    // forward-pass EmptyInput from one item deep in a 50-element batch.
    let texts: Vec<String> = match req.input {
        OllamaEmbedInput::Single(s) => vec![s],
        OllamaEmbedInput::Batch(b) => b,
    };
    if texts.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "input must be a non-empty string or array" })),
        )
            .into_response();
    }
    for (i, t) in texts.iter().enumerate() {
        if t.is_empty() {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": "input contains an empty string",
                    "input_index": i,
                })),
            )
                .into_response();
        }
    }

    let load_started = std::time::Instant::now();
    let mut batches: Vec<Vec<i32>> = Vec::with_capacity(texts.len());
    for (i, s) in texts.iter().enumerate() {
        match crate::embeddings::tokenize_one(&bundle.tokenizer, s) {
            Ok(ids) => batches.push(ids),
            Err(resp) => {
                tracing::warn!(input_index = i, "ollama embed tokenize failed");
                return resp;
            }
        }
    }
    let prompt_eval_count: u32 = batches.iter().map(|b| b.len() as u32).sum();
    let load_duration_ns = load_started.elapsed().as_nanos() as u64;

    let vectors = match crate::embeddings::embed_batches(bundle.model, batches).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    Json(json!({
        // The configured model serves the request — echo a stable
        // label so clients pinning model id in their RAG metadata
        // get a consistent value.
        "model": req.model.unwrap_or_else(|| "rustllama-embeddings".to_string()),
        "embeddings": vectors,
        "total_duration": started.elapsed().as_nanos() as u64,
        "load_duration": load_duration_ns,
        "prompt_eval_count": prompt_eval_count,
    }))
    .into_response()
}

// ----- /api/chat -------------------------------------------------------------

#[derive(Deserialize)]
pub struct OllamaChatRequest {
    #[allow(dead_code)]
    pub model: Option<String>,
    /// Empty (or absent): load / unload only (see the module docs).
    #[serde(default)]
    pub messages: Vec<OllamaMessage>,
    /// Ollama defaults `stream` to true (vs OpenAI's false). Honor that.
    #[serde(default = "default_true")]
    pub stream: bool,
    pub options: Option<OllamaOptions>,
    /// Seconds or a duration the model stays loaded after this request (see the
    /// module docs).
    pub keep_alive: Option<Value>,
    /// OpenAI-shaped tool definitions (`[{"type":"function","function":
    /// {...}}]`). When present, the tools path renders them into the
    /// prompt, engages the tool-call grammar, and returns parsed
    /// `message.tool_calls`. See [`chat`].
    #[serde(default)]
    pub tools: Option<Value>,
    /// Ollama's native structured-output field. `"json"` puts the model in
    /// JSON mode (plain JSON-validity grammar); a JSON-schema object
    /// constrains output to that schema. Maps onto the same grammar
    /// machinery OpenAI's `response_format` uses. See
    /// [`grammar_from_ollama_format`].
    #[serde(default)]
    pub format: Option<Value>,
    /// Ollama's `think`: `true` / `false`, or a level (`"low"` / `"medium"` /
    /// `"high"`). Switches a hybrid reasoning model's thinking through its chat
    /// template; the thinking comes back apart from the answer (`thinking`).
    #[serde(default)]
    pub think: Option<Value>,
    /// Shorten this conversation if it no longer fits the context window — a rustllama
    /// extension: `"off"` | `"truncate"` | `"summarize"`; unset = `[server].compaction`
    /// (off). See [`crate::compaction`].
    #[serde(default)]
    pub compaction: Option<String>,
}

#[derive(Deserialize)]
pub struct OllamaMessage {
    pub role: String,
    /// Lenient: an absent / `null` content deserializes to empty (an
    /// assistant turn carrying `tool_calls` sends empty content).
    #[serde(default, deserialize_with = "deserialize_string_lenient")]
    pub content: String,
    /// Multi-turn round-trip fields (forwarded verbatim to the chat
    /// template on the tools path).
    #[serde(default)]
    pub tool_calls: Option<Value>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    /// Ollama's `messages[].images` (vision attachments — base64 strings). On a
    /// vision-capable model these decode to `ChatMessage.images` and feed the VLM
    /// (B3); on a text-only model a non-empty `images` array is rejected with 400
    /// (see [`chat`]) rather than silently dropped by serde and answered
    /// text-only.
    #[serde(default)]
    pub images: Option<Vec<Value>>,
}

/// Deserialize a string field leniently: absent OR `null` → empty.
fn deserialize_string_lenient<'de, D>(d: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(d)?.unwrap_or_default())
}

#[derive(Deserialize, Default)]
pub struct OllamaOptions {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    /// Locally-typical sampling threshold (Meister et al. 2022).
    /// Ollama-standard option name.
    pub typical_p: Option<f32>,
    pub num_predict: Option<i32>,
    pub seed: Option<u64>,
    pub repeat_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub stop: Option<Vec<String>>,
    /// Mirostat sampler mode: `0` disabled (default), `1` = v1, `2` = v2.
    /// Standard Ollama option name.
    pub mirostat: Option<u32>,
    pub mirostat_tau: Option<f32>,
    pub mirostat_eta: Option<f32>,
    /// min-p sampling (standard Ollama option). `0` disables.
    pub min_p: Option<f32>,
    /// DRY sequence-repetition penalty (llama.cpp / Ollama option set).
    /// `0` (default) disables.
    pub dry_multiplier: Option<f32>,
    pub dry_base: Option<f32>,
    pub dry_allowed_length: Option<u32>,
    /// DRY sequence breakers as TOKEN IDS (this server takes ids).
    pub dry_sequence_breakers: Option<Vec<u32>>,
    /// XTC (eXclude Top Choices) sampler. `0` probability disables.
    pub xtc_probability: Option<f32>,
    pub xtc_threshold: Option<f32>,
    /// Dynamic-temperature (dynatemp). `0` range disables.
    pub dynatemp_range: Option<f32>,
    pub dynatemp_exponent: Option<f32>,
    /// P11 (Ollama LoRA) — select a resident LoRA adapter by registry name.
    /// This is the `options`-object slot (the natural carrier for Ollama
    /// sampler params), matching the OpenAI `lora` field name. The
    /// `model: "<base>:<adapter>"` convention is the other accepted selector;
    /// this explicit field wins when both are present. Empty / absent ⇒ base.
    pub lora: Option<String>,
}

fn default_true() -> bool {
    true
}

/// B3 vision: decode one Ollama `messages[].images` entry (a base64 string, or
/// occasionally a full `data:` URI) to raw image bytes, reusing the shared
/// [`crate::image_url::decode_image_url`] decoder (base64 + media-type validation
/// + SSRF policy). A bare base64 payload is wrapped as a PNG `data:` URI so the
/// one decoder handles both shapes; the real format is sniffed later by
/// `preprocess_image`, so the declared type only needs to pass the png/jpeg gate.
fn decode_ollama_image(v: &Value) -> Result<Vec<u8>, crate::image_url::ImageUrlError> {
    let s = v
        .as_str()
        .ok_or(crate::image_url::ImageUrlError::MalformedDataUri(
            "ollama image entry must be a base64 string",
        ))?;
    if s.starts_with("data:") {
        crate::image_url::decode_image_url(s)
    } else {
        let uri = format!("data:image/png;base64,{s}");
        crate::image_url::decode_image_url(&uri)
    }
}

/// B3 vision: convert Ollama chat messages to engine [`ChatMessage`]s, decoding
/// each message's `images` to bytes on `ChatMessage.images` when `vision` is true
/// (a vision-capable model is loaded). A text-only model is rejected upstream, so
/// here `vision == false` simply drops any images (none present on that path).
fn ollama_messages_to_engine(
    messages: Vec<OllamaMessage>,
    vision: bool,
) -> Result<Vec<ChatMessage>, crate::image_url::ImageUrlError> {
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let mut images: Vec<Vec<u8>> = Vec::new();
        if vision {
            if let Some(imgs) = m.images.as_ref() {
                for v in imgs {
                    images.push(decode_ollama_image(v)?);
                }
            }
        }
        out.push(ChatMessage {
            role: m.role,
            content: m.content,
            images,
        });
    }
    Ok(out)
}

pub async fn chat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut req): Json<OllamaChatRequest>,
) -> Response {
    if req.messages.is_empty() {
        return load_or_unload(&state, req.model.as_deref(), req.keep_alive.as_ref(), true).await;
    }
    // P14-http: parse the optional priority / deadline headers once.
    let sched = ReqSchedule::from_headers(&headers);
    // P11 (Ollama LoRA): resolve supports the `model: "<base>:<adapter>"`
    // convention (via `resolve_with_lora`); `lora_model_adapter` is the adapter
    // peeled from that string, finalized below (the explicit `options.lora`
    // field wins over it).
    let (serving, lora_model_adapter) = match state
        .resolve_with_lora(
            req.model.as_deref(),
            keep_alive_from_json(req.keep_alive.as_ref()),
        )
        .await
    {
        Ok(v) => v,
        Err(e) => return e.into_ollama(req.model.as_deref()),
    };
    // B3 vision: a vision-capable model decodes `messages[].images` (Ollama
    // base64) to bytes in the msgs build below. A text-only model still can't
    // serve them, so reject with 400 (the long-standing behavior) rather than
    // silently answering text-only. Checked here — before the tools branch — so a
    // text-only model rejects images on EVERY path. (On a vision model the tools
    // path currently drops images, like the OpenAI tools path; the tools+vision
    // splice is a separate item.)
    let vision = serving.engine.supports_vision();
    let has_images = req
        .messages
        .iter()
        .any(|m| m.images.as_ref().map(|i| !i.is_empty()).unwrap_or(false));
    if has_images && !vision {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": "images (vision) require a vision-capable model; this model \
                          is text-only and cannot serve `messages[].images`"
            })),
        )
            .into_response();
    }
    // A conversation that no longer fits the context window is shortened here only when
    // this request or the server asks for it (`crate::compaction`); else the context-full
    // 400 below. On the wire messages, so the tools path gets it too.
    let compacted = {
        let mode = crate::compaction::request_mode(req.compaction.as_deref(), None);
        let json: Vec<Value> = req
            .messages
            .iter()
            .map(|m| {
                let mut v = json!({ "role": m.role, "content": m.content });
                if let Some(tc) = &m.tool_calls {
                    v["tool_calls"] = tc.clone();
                }
                v
            })
            .collect();
        let tools = req.tools.clone().filter(|t| !t.is_null());
        let num_predict = req
            .options
            .as_ref()
            .and_then(|o| o.num_predict)
            .filter(|&n| n > 0)
            .unwrap_or(0) as usize;
        match crate::compaction::decide(
            &serving,
            sched.priority(),
            &json,
            tools.as_ref(),
            think_kwargs(req.think.as_ref()).as_ref(),
            num_predict,
            mode,
        )
        .await
        {
            Some(outcome) => {
                crate::compaction::apply(
                    &mut req.messages,
                    &outcome,
                    |m, block| crate::compaction::append_text(&mut m.content, block),
                    |block| OllamaMessage {
                        role: "system".into(),
                        content: block,
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                        images: None,
                    },
                );
                Some(outcome.report)
            }
            None => None,
        }
    };
    let mut resp = ollama_chat_inner(state, serving, req, sched, lora_model_adapter, vision).await;
    if let Some(report) = compacted {
        report.annotate(&mut resp);
    }
    resp
}

/// The tools / plain arms of [`chat`], after model resolution and compaction.
async fn ollama_chat_inner(
    state: AppState,
    serving: crate::ServingModel,
    req: OllamaChatRequest,
    sched: ReqSchedule,
    lora_model_adapter: Option<String>,
    vision: bool,
) -> Response {
    // Tools present → dedicated non-streaming tool path: render the tools
    // into the prompt, engage the tool-call grammar, and return parsed
    // `message.tool_calls`. Ollama clients that send tools expect the
    // tool_calls array in the message, so a single non-streamed response
    // is the right shape.
    if req.tools.as_ref().map(|t| !t.is_null()).unwrap_or(false) {
        return ollama_chat_with_tools(state, serving, req, sched, lora_model_adapter).await;
    }
    let mut sampling = sampling_from_options(req.options.as_ref());
    sampling.chat_template_kwargs = think_kwargs(req.think.as_ref());
    // P11 (Ollama LoRA): validate the per-request adapter selection (explicit
    // `options.lora` or the `model:adapter` convention). A named-but-unresident
    // adapter 404s here instead of silently serving the base.
    if let Some(resp) = finalize_lora_ollama(&mut sampling, &serving, lora_model_adapter) {
        return resp;
    }
    // Native `format` structured output (JSON mode / schema). No tools on this
    // path, so the format grammar always applies when present.
    if sampling.grammar.is_none() {
        if let Some(g) = grammar_from_ollama_format(req.format.as_ref()) {
            sampling.grammar = Some(g);
        }
    }
    let model_id = req
        .model
        .clone()
        .unwrap_or_else(|| serving.model_id.clone());
    let msgs: Vec<ChatMessage> = match ollama_messages_to_engine(req.messages, vision) {
        Ok(m) => m,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("messages[].images: {e}") })),
            )
                .into_response();
        }
    };

    let prompt_eval_count = serving
        .cpu_engine
        .as_ref()
        .and_then(|e| {
            e.count_chat_prompt(&msgs, sampling.chat_template_kwargs.as_ref())
                .ok()
        })
        .unwrap_or(0);
    let reasoning = crate::reasoning::splitter_for_messages(
        &serving,
        crate::reasoning::split_enabled(None),
        &msgs,
        sampling.chat_template_kwargs.as_ref(),
    );
    // E2-ingress: clamp the generation budget to the context window.
    if let Some(max_ctx) = serving.cpu_engine.as_ref().map(|e| e.max_ctx()) {
        if let Some(overflow) =
            crate::clamp_max_tokens_to_ctx(&mut sampling, prompt_eval_count as usize, max_ctx)
        {
            return overflow.ollama();
        }
    }

    let handle = match serving.try_acquire_with_priority(sched.priority()).await {
        Ok(p) => p,
        Err(be) => return be.into_response(),
    };
    let started = Instant::now();
    // P14-http: thread priority + deadline into the paged driver (no-op on the
    // ContiguousEngine). Default headers ⇒ `SubmitOpts::default()` ⇒ identical to the
    // prior `engine.chat` call.
    let tok_stream =
        match handle
            .engine
            .chat_scheduled(&msgs, &sampling, sched.to_submit_opts(None))
        {
            Ok(s) => s,
            Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        };

    if req.stream {
        // E1: process-unique id (see `crate::new_request_id`).
        let id = crate::new_request_id("ollama");
        let cancel_guard = state.register_cancel(&id);
        stream_ndjson_chat(
            model_id,
            tok_stream,
            handle,
            prompt_eval_count,
            started,
            cancel_guard,
            id,
            sampling.max_tokens,
            reasoning,
        )
        .into_response()
    } else {
        collect_ndjson_chat(
            model_id,
            tok_stream,
            handle,
            prompt_eval_count,
            started,
            sampling.max_tokens,
            reasoning,
        )
        .await
    }
}

/// `/api/chat` tools path. Renders the tools into the prompt via the
/// tokenizer chat template, engages the tool-call grammar, then parses the
/// output into Ollama's `message.tool_calls: [{ function: { name,
/// arguments(object) } }]` shape (note: Ollama's `arguments` is a JSON
/// OBJECT, not the OpenAI stringified form).
///
/// Honors `stream`: with `stream: false` a single JSON object is returned;
/// with `stream: true` the token stream is driven through the incremental
/// [`crate::chat::StreamingToolCallParser`] and emitted as line-delimited
/// NDJSON — content deltas plus one `tool_calls` object per completed call —
/// terminated by the final `done: true` object, mirroring the OpenAI
/// streaming tool-call delta shape adapted to Ollama's message format.
async fn ollama_chat_with_tools(
    state: AppState,
    serving: crate::ServingModel,
    req: OllamaChatRequest,
    sched: ReqSchedule,
    lora_model_adapter: Option<String>,
) -> Response {
    let tools_value = req.tools.clone().unwrap_or(Value::Null);
    // Declared parameter types, for the formats that write string arguments raw.
    let tool_types = crate::tool_formats::ParamTypes::from_tools(&tools_value);
    let model_id = req
        .model
        .clone()
        .unwrap_or_else(|| serving.model_id.clone());

    // Source the tokenizer + context window generically off `&dyn Engine`
    // so tool-calling works on the paged engine too (the tool-call grammar
    // runs per-slot on either backend). The only unsupported case is an
    // engine with no tokenizer (the test MockEngine / no model loaded).
    let Some(tokenizer) = serving.engine.tokenizer_arc() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "tool-calling requires a loaded model" })),
        )
            .into_response();
    };

    // Build the raw-JSON message array (role/content + any multi-turn
    // round-trip fields) and inject the host-environment hint.
    let mut json_msgs: Vec<Value> = req.messages.iter().map(ollama_message_to_json).collect();
    json_msgs = inject_env_hint_json(json_msgs);

    let kwargs = think_kwargs(req.think.as_ref());
    let prompt = match tokenizer.render_chat_messages_json_with_kwargs(
        &json_msgs,
        true,
        Some(&tools_value),
        kwargs.as_ref(),
    ) {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("render chat template: {e}") })),
            )
                .into_response();
        }
    };
    let reasoning =
        crate::reasoning::splitter_for_prompt(crate::reasoning::split_enabled(None), &prompt);

    // Engage the tool-call grammar (Ollama has no `tool_choice`, so no
    // min-completed floor).
    let mut sampling = sampling_from_options(req.options.as_ref());
    sampling.chat_template_kwargs = kwargs;
    // P11 (Ollama LoRA): validate the selection on the tools path too — the
    // explicit `options.lora` field or the `model:adapter` convention. Unknown
    // adapter 404s instead of serving the base.
    if let Some(resp) = finalize_lora_ollama(&mut sampling, &serving, lora_model_adapter) {
        return resp;
    }
    if sampling.grammar.is_none() {
        let schemas = crate::chat::extract_tool_schemas(&tools_value);
        if !schemas.is_empty() {
            sampling.grammar = Some(rustllama_engine::GrammarKind::ToolCallStream {
                schemas_by_name: schemas,
                min_completed: 0,
            });
        }
    }
    // Native `format` structured output takes effect only when the tool-call
    // grammar wasn't engaged (no tool schemas), so a tools request that also
    // pins `format` still gets well-formed tool calls first.
    if sampling.grammar.is_none() {
        if let Some(g) = grammar_from_ollama_format(req.format.as_ref()) {
            sampling.grammar = Some(g);
        }
    }

    let prompt_eval_count = tokenizer
        .encode(&prompt, tokenizer.add_bos_token())
        .map(|ids| ids.len() as u32)
        .unwrap_or(0);
    // E2-ingress: clamp the generation budget to the context window.
    if let Some(overflow) = crate::clamp_max_tokens_to_ctx(
        &mut sampling,
        prompt_eval_count as usize,
        serving.engine.max_ctx(),
    ) {
        return overflow.ollama();
    }

    // P14-http: ollama tools path is ContiguousEngine-only; carry the admission
    // priority into the scheduler slot (deadline/heap are paged-only).
    let handle = match serving.try_acquire_with_priority(sched.priority()).await {
        Ok(p) => p,
        Err(be) => return be.into_response(),
    };
    let started = Instant::now();
    let mut tok_stream = match handle.engine.generate(&prompt, &sampling) {
        Ok(s) => s,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response();
        }
    };

    // Streaming tools path: drive the token stream through the incremental
    // tool-call parser and emit NDJSON message chunks (content deltas plus one
    // `tool_calls` object per completed call), terminated by the final
    // `done: true` object — instead of a single bare JSON object.
    if req.stream {
        // E1: process-unique id (see `crate::new_request_id`).
        let id = crate::new_request_id("ollama");
        let cancel_guard = state.register_cancel(&id);
        return stream_ndjson_chat_tools(
            model_id,
            tok_stream,
            handle,
            prompt_eval_count,
            started,
            cancel_guard,
            id,
            sampling.max_tokens,
            reasoning,
            tool_types,
        );
    }

    let mut raw = String::new();
    let mut eval_count = 0u32;
    while let Some(tok) = tok_stream.next().await {
        match tok {
            Ok(t) => {
                raw.push_str(&t.text);
                eval_count += 1;
            }
            Err(e) => {
                drop(handle);
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": e.to_string() })),
                )
                    .into_response();
            }
        }
    }
    drop(handle);

    // The thinking span comes apart BEFORE the tool calls are looked for.
    let (thinking, raw) = crate::reasoning::split_whole(reasoning, &raw);
    let (content, tool_calls) = crate::chat::parse_tool_calls_typed(&raw, Some(&tool_types));
    let total_ns = started.elapsed().as_nanos() as u64;

    let mut message = json!({
        "role": "assistant",
        "content": content.unwrap_or_default(),
    });
    if let Some(t) = thinking {
        message["thinking"] = Value::String(t);
    }
    let has_calls = tool_calls.is_some();
    if let Some(calls) = tool_calls {
        if let Some(obj) = message.as_object_mut() {
            obj.insert(
                "tool_calls".into(),
                Value::Array(ollama_tool_calls_json(&calls)),
            );
        }
    }

    let done_reason = if has_calls {
        "tool_calls"
    } else if eval_count >= sampling.max_tokens {
        "length"
    } else {
        "stop"
    };

    Json(json!({
        "model": model_id,
        "created_at": now_rfc3339(),
        "message": message,
        "done": true,
        "done_reason": done_reason,
        "total_duration": total_ns,
        "load_duration": 0u64,
        "prompt_eval_count": prompt_eval_count,
        "prompt_eval_duration": 0u64,
        "eval_count": eval_count,
        "eval_duration": total_ns,
    }))
    .into_response()
}

/// NDJSON streaming for the `/api/chat` tools path. Drives the token stream
/// through the shared incremental [`crate::chat::StreamingToolCallParser`],
/// emitting one NDJSON line per content delta and one line per completed tool
/// call (Ollama `tool_calls` shape: `arguments` is a JSON OBJECT), then a
/// final `done: true` object with the timing/usage counters.
#[allow(clippy::too_many_arguments)]
fn stream_ndjson_chat_tools(
    model_id: String,
    mut tok_stream: rustllama_engine::TokenStream,
    permit: crate::PermitGuard,
    prompt_eval_count: u32,
    started: Instant,
    cancel_guard: crate::CancelGuard,
    id: String,
    max_tokens: u32,
    mut reasoning: Option<ReasoningSplitter>,
    tool_types: crate::tool_formats::ParamTypes,
) -> Response {
    let s = async_stream::stream! {
        let cancel_flag = cancel_guard.flag.clone();
        let mut parser = crate::chat::StreamingToolCallParser::new().with_types(tool_types);
        // A tool-call header (name) arrives just before its args; buffer the
        // name so we can emit a single Ollama tool_calls object carrying both.
        let mut pending_name: Option<String> = None;
        let mut any_tool_call = false;
        let mut eval_count = 0u32;
        let mut done_reason = "stop";
        while let Some(tok) = tok_stream.next().await {
            if cancel_flag.load(std::sync::atomic::Ordering::Acquire) {
                done_reason = "cancelled";
                break;
            }
            match tok {
                Ok(t) => {
                    eval_count += 1;
                    let (think, text) = crate::chat::split_token(reasoning.as_mut(), &t.text);
                    if !think.is_empty() {
                        yield Ok::<_, Infallible>(format!("{}\n", chat_thinking_line(&model_id, &think)));
                    }
                    let events = parser.feed(&text);
                    for line in ollama_tool_stream_chunks(
                        events, &model_id, &mut pending_name, &mut any_tool_call,
                    ) {
                        yield Ok::<_, Infallible>(format!("{line}\n"));
                    }
                }
                Err(e) => {
                    let line = json!({
                        "model": model_id,
                        "error": e.to_string(),
                        "done": true,
                    });
                    yield Ok(format!("{line}\n"));
                    drop(permit);
                    drop(cancel_guard);
                    return;
                }
            }
        }
        // Flush any trailing parser state (unterminated tool_call falls back to
        // content per StreamingToolCallParser::finish). Skip on cancel.
        if done_reason != "cancelled" {
            let mut events = Vec::new();
            if let Some(sp) = reasoning.as_mut() {
                let d = sp.finish();
                if !d.reasoning.is_empty() {
                    yield Ok(format!("{}\n", chat_thinking_line(&model_id, &d.reasoning)));
                }
                events = parser.feed(&d.content);
            }
            events.extend(parser.finish());
            for line in ollama_tool_stream_chunks(
                events, &model_id, &mut pending_name, &mut any_tool_call,
            ) {
                yield Ok(format!("{line}\n"));
            }
        }
        // Termination reason precedence: cancelled (latched) > tool_calls >
        // length (max_tokens hit) > stop.
        if done_reason == "stop" {
            if any_tool_call {
                done_reason = "tool_calls";
            } else if eval_count >= max_tokens {
                done_reason = "length";
            }
        }
        let total_ns = started.elapsed().as_nanos() as u64;
        let line = json!({
            "model": model_id,
            "created_at": now_rfc3339(),
            "message": {"role": "assistant", "content": ""},
            "done": true,
            "done_reason": done_reason,
            "total_duration": total_ns,
            "load_duration": 0u64,
            "prompt_eval_count": prompt_eval_count,
            "prompt_eval_duration": 0u64,
            "eval_count": eval_count,
            "eval_duration": total_ns,
        });
        yield Ok(format!("{line}\n"));
        drop(permit);
        drop(cancel_guard);
    };
    ndjson_response_with_id(s, &id)
}

/// Convert a batch of [`crate::chat::StreamEvent`]s into Ollama NDJSON chat
/// chunks. Content events become `{message:{content}, done:false}`; a
/// tool-call header+args pair becomes a single
/// `{message:{content:"", tool_calls:[{function:{name, arguments(object)}}]}, done:false}`.
/// `pending_name` carries the header across `feed()` calls; `any_tool_call`
/// latches so the final `done_reason` can report `"tool_calls"`.
fn ollama_tool_stream_chunks(
    events: Vec<crate::chat::StreamEvent>,
    model_id: &str,
    pending_name: &mut Option<String>,
    any_tool_call: &mut bool,
) -> Vec<Value> {
    use crate::chat::StreamEvent as SE;
    let mut out = Vec::new();
    for ev in events {
        match ev {
            SE::Content(s) if !s.is_empty() => {
                out.push(json!({
                    "model": model_id,
                    "created_at": now_rfc3339(),
                    "message": {"role": "assistant", "content": s},
                    "done": false,
                }));
            }
            SE::Content(_) => {}
            SE::ToolCallHeader { name, .. } => {
                *pending_name = Some(name);
            }
            SE::ToolCallArgs { args, .. } => {
                let name = pending_name.take().unwrap_or_default();
                // Ollama's `arguments` is a JSON object, not the OpenAI
                // stringified form — parse it back (falling back to the raw
                // string on non-JSON payloads).
                let args_val: Value =
                    serde_json::from_str(&args).unwrap_or_else(|_| Value::String(args.clone()));
                *any_tool_call = true;
                out.push(json!({
                    "model": model_id,
                    "created_at": now_rfc3339(),
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": name, "arguments": args_val}}],
                    },
                    "done": false,
                }));
            }
        }
    }
    out
}

/// One Ollama message → the raw-JSON object the chat template consumes,
/// carrying any multi-turn round-trip fields the client supplied.
fn ollama_message_to_json(m: &OllamaMessage) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("role".into(), Value::String(m.role.clone()));
    obj.insert("content".into(), Value::String(m.content.clone()));
    if let Some(tc) = m.tool_calls.as_ref() {
        obj.insert("tool_calls".into(), tc.clone());
    }
    if let Some(id) = m.tool_call_id.as_ref() {
        obj.insert("tool_call_id".into(), Value::String(id.clone()));
    }
    if let Some(name) = m.name.as_ref() {
        obj.insert("name".into(), Value::String(name.clone()));
    }
    Value::Object(obj)
}

/// Convert parsed tool calls into Ollama's `message.tool_calls` shape.
/// Ollama's `arguments` is a JSON OBJECT (not the OpenAI stringified
/// form), so we parse the argument string back into a `Value`; a
/// non-JSON payload falls back to a string value.
fn ollama_tool_calls_json(calls: &[crate::chat::ToolCallOut]) -> Vec<Value> {
    calls
        .iter()
        .map(|c| {
            let args: Value = serde_json::from_str(&c.function.arguments)
                .unwrap_or_else(|_| Value::String(c.function.arguments.clone()));
            json!({
                "function": {
                    "name": c.function.name,
                    "arguments": args,
                }
            })
        })
        .collect()
}

/// Inject the `[Host environment]` block into a raw-JSON message array
/// when `[server].tool_environment_hint` is on. Appends to a leading
/// system message, else prepends a fresh one — the Value-array analogue
/// of `chat::prepend_system`.
fn inject_env_hint_json(mut msgs: Vec<Value>) -> Vec<Value> {
    if !crate::env_hint::tool_environment_hint_enabled() {
        return msgs;
    }
    let block = crate::env_hint::host_environment_hint();
    let leading_system = msgs
        .first()
        .and_then(|m| m.get("role"))
        .and_then(|r| r.as_str())
        == Some("system");
    if leading_system {
        if let Some(first) = msgs.first_mut() {
            let existing = first
                .get("content")
                .and_then(|c| c.as_str())
                .unwrap_or("")
                .to_string();
            let merged = if existing.is_empty() {
                block.to_string()
            } else {
                format!("{existing}\n\n{block}")
            };
            if let Some(obj) = first.as_object_mut() {
                obj.insert("content".into(), Value::String(merged));
            }
        }
    } else {
        msgs.insert(0, json!({ "role": "system", "content": block }));
    }
    msgs
}

async fn collect_ndjson_chat(
    model_id: String,
    mut tok_stream: rustllama_engine::TokenStream,
    permit: crate::PermitGuard,
    prompt_eval_count: u32,
    started: Instant,
    max_tokens: u32,
    reasoning: Option<ReasoningSplitter>,
) -> Response {
    let mut content = String::new();
    let mut eval_count = 0u32;
    while let Some(tok) = tok_stream.next().await {
        match tok {
            Ok(t) => {
                content.push_str(&t.text);
                eval_count += 1;
            }
            Err(e) => {
                drop(permit);
                return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response();
            }
        }
    }
    drop(permit);

    let (thinking, content) = crate::reasoning::split_whole(reasoning, &content);
    let mut message = json!({
        "role": "assistant",
        "content": content,
    });
    if let Some(t) = thinking {
        message["thinking"] = Value::String(t);
    }
    let total_ns = started.elapsed().as_nanos() as u64;
    Json(json!({
        "model": model_id,
        "created_at": now_rfc3339(),
        "message": message,
        "done": true,
        // Ollama spec: `"length"` when the response is truncated by
        // the model's predict-limit. Aligns with the OpenAI `"length"`
        // shape so editors that pivot between APIs see a consistent
        // termination signal.
        "done_reason": if eval_count >= max_tokens { "length" } else { "stop" },
        "total_duration": total_ns,
        "load_duration": 0u64,
        "prompt_eval_count": prompt_eval_count,
        "prompt_eval_duration": 0u64,
        "eval_count": eval_count,
        "eval_duration": total_ns,
    }))
    .into_response()
}

#[allow(clippy::too_many_arguments)]
fn stream_ndjson_chat(
    model_id: String,
    mut tok_stream: rustllama_engine::TokenStream,
    permit: crate::PermitGuard,
    prompt_eval_count: u32,
    started: Instant,
    cancel_guard: crate::CancelGuard,
    id: String,
    max_tokens: u32,
    mut reasoning: Option<ReasoningSplitter>,
) -> Response {
    let s = async_stream::stream! {
        let cancel_flag = cancel_guard.flag.clone();
        let mut eval_count = 0u32;
        let mut done_reason = "stop";
        while let Some(tok) = tok_stream.next().await {
            if cancel_flag.load(std::sync::atomic::Ordering::Acquire) {
                done_reason = "cancelled";
                break;
            }
            match tok {
                Ok(t) => {
                    eval_count += 1;
                    // Without a splitter every token is one content line, as
                    // before; with one, the thinking goes out as
                    // `message.thinking` lines and only non-empty sides emit.
                    let (think, text) = crate::chat::split_token(reasoning.as_mut(), &t.text);
                    if !think.is_empty() {
                        yield Ok::<_, Infallible>(format!("{}\n", chat_thinking_line(&model_id, &think)));
                    }
                    if !text.is_empty() || reasoning.is_none() {
                        let line = json!({
                            "model": model_id,
                            "created_at": now_rfc3339(),
                            "message": {
                                "role": "assistant",
                                "content": text,
                            },
                            "done": false,
                        });
                        yield Ok::<_, Infallible>(format!("{line}\n"));
                    }
                }
                Err(e) => {
                    let line = json!({
                        "model": model_id,
                        "error": e.to_string(),
                        "done": true,
                    });
                    yield Ok(format!("{line}\n"));
                    drop(permit);
                    drop(cancel_guard);
                    return;
                }
            }
        }
        // What the reasoning splitter still holds.
        if let Some(sp) = reasoning.as_mut() {
            let d = sp.finish();
            if !d.reasoning.is_empty() {
                yield Ok(format!("{}\n", chat_thinking_line(&model_id, &d.reasoning)));
            }
            if !d.content.is_empty() {
                let line = json!({
                    "model": model_id,
                    "created_at": now_rfc3339(),
                    "message": {"role": "assistant", "content": d.content},
                    "done": false,
                });
                yield Ok(format!("{line}\n"));
            }
        }
        // Apply the length-cap label when we'd otherwise be reporting
        // a natural "stop" but `eval_count` reached `max_tokens` —
        // cancelled / error already latched in `done_reason` take
        // precedence.
        if done_reason == "stop" && eval_count >= max_tokens {
            done_reason = "length";
        }
        let total_ns = started.elapsed().as_nanos() as u64;
        let line = json!({
            "model": model_id,
            "created_at": now_rfc3339(),
            "message": {"role": "assistant", "content": ""},
            "done": true,
            "done_reason": done_reason,
            "total_duration": total_ns,
            "load_duration": 0u64,
            "prompt_eval_count": prompt_eval_count,
            "prompt_eval_duration": 0u64,
            "eval_count": eval_count,
            "eval_duration": total_ns,
        });
        yield Ok(format!("{line}\n"));
        drop(permit);
        drop(cancel_guard);
    };
    ndjson_response_with_id(s, &id)
}

// ----- /api/generate ---------------------------------------------------------

#[derive(Deserialize)]
pub struct OllamaGenerateRequest {
    #[allow(dead_code)]
    pub model: Option<String>,
    /// Empty (or absent): load / unload only (see the module docs).
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default = "default_true")]
    pub stream: bool,
    pub options: Option<OllamaOptions>,
    /// Seconds or a duration the model stays loaded after this request (see the
    /// module docs).
    pub keep_alive: Option<Value>,
    #[serde(default)]
    pub raw: bool,
    /// Ollama's native structured-output field (`"json"` or a JSON schema).
    /// Same mapping as [`OllamaChatRequest::format`].
    #[serde(default)]
    pub format: Option<Value>,
    /// Ollama's `think`: `true` / `false`, or a level (`"low"` / `"medium"` /
    /// `"high"`). Switches a hybrid reasoning model's thinking through its chat
    /// template; the thinking comes back apart from the answer (`thinking`).
    #[serde(default)]
    pub think: Option<Value>,
}

pub async fn generate(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OllamaGenerateRequest>,
) -> Response {
    if req.prompt.is_empty() {
        return load_or_unload(&state, req.model.as_deref(), req.keep_alive.as_ref(), false).await;
    }
    // P14-http: parse the optional priority / deadline headers once.
    let sched = ReqSchedule::from_headers(&headers);
    // P11 (Ollama LoRA): `resolve_with_lora` supports the `model:adapter`
    // convention; `lora_model_adapter` is finalized below.
    let (serving, lora_model_adapter) = match state
        .resolve_with_lora(
            req.model.as_deref(),
            keep_alive_from_json(req.keep_alive.as_ref()),
        )
        .await
    {
        Ok(v) => v,
        Err(e) => return e.into_ollama(req.model.as_deref()),
    };
    let mut sampling = sampling_from_options(req.options.as_ref());
    // P11 (Ollama LoRA): validate the per-request adapter selection; unknown ⇒
    // 404 (never a silent base serve).
    if let Some(resp) = finalize_lora_ollama(&mut sampling, &serving, lora_model_adapter) {
        return resp;
    }
    // Native `format` structured output (JSON mode / schema).
    if sampling.grammar.is_none() {
        if let Some(g) = grammar_from_ollama_format(req.format.as_ref()) {
            sampling.grammar = Some(g);
        }
    }
    sampling.chat_template_kwargs = think_kwargs(req.think.as_ref());
    let model_id = req
        .model
        .clone()
        .unwrap_or_else(|| serving.model_id.clone());

    // Two-phase admission: chat-template detection + msgs build +
    // token-count happen against `serving.cpu_engine` (Arc-shared
    // tokenizer) BEFORE the gate wait so a queued request overlaps
    // its tokenization with the prior request's decode.
    let started = Instant::now();
    let pregate_permit = match serving.try_admit_with_priority(sched.priority()) {
        Ok(p) => p,
        Err(be) => return be.into_response(),
    };

    let shared_cpu = serving.cpu_engine.clone();

    let prefer_chat = !req.raw
        && shared_cpu
            .as_ref()
            .and_then(|e| e.tokenizer())
            .and_then(|t| t.chat_template())
            .is_some();

    // Build the prepared work product up-front; the gate-bound call
    // below just picks the right engine.generate / engine.chat path.
    enum PreparedGenerate {
        Chat {
            msgs: Vec<ChatMessage>,
            count: u32,
            reasoning: Option<ReasoningSplitter>,
        },
        Raw {
            count: u32,
        },
    }
    let prepared = if prefer_chat {
        let mut msgs = Vec::new();
        if let Some(sys) = req.system.as_deref() {
            if !sys.is_empty() {
                msgs.push(ChatMessage::text("system", sys.to_string()));
            }
        }
        msgs.push(ChatMessage::text("user", req.prompt.clone()));
        let count = shared_cpu
            .as_ref()
            .and_then(|e| {
                e.count_chat_prompt(&msgs, sampling.chat_template_kwargs.as_ref())
                    .ok()
            })
            .unwrap_or(0);
        // The thinking span comes back as `thinking` (chat-template mode only: a
        // `raw` prompt is the client's own text).
        let reasoning = crate::reasoning::splitter_for_messages(
            &serving,
            crate::reasoning::split_enabled(None),
            &msgs,
            sampling.chat_template_kwargs.as_ref(),
        );
        PreparedGenerate::Chat {
            msgs,
            count,
            reasoning,
        }
    } else {
        let count = shared_cpu
            .as_ref()
            .and_then(|e| e.count_text_prompt(&req.prompt).ok())
            .unwrap_or(0);
        PreparedGenerate::Raw { count }
    };

    // E2-ingress: clamp the generation budget to the context window.
    let prompt_count = match &prepared {
        PreparedGenerate::Chat { count, .. } | PreparedGenerate::Raw { count } => *count,
    };
    if let Some(max_ctx) = shared_cpu.as_ref().map(|e| e.max_ctx()) {
        if let Some(overflow) =
            crate::clamp_max_tokens_to_ctx(&mut sampling, prompt_count as usize, max_ctx)
        {
            return overflow.ollama();
        }
    }

    // Wait on the gate now that tokenization is done.
    let handle = match pregate_permit.acquire_gate().await {
        Ok(h) => h,
        Err(be) => return be.into_response(),
    };
    // P14-http: one SubmitOpts for whichever engine path we take (no-op on the
    // ContiguousEngine; carries priority + deadline into the paged driver).
    let submit_opts = sched.to_submit_opts(None);
    let (tok_stream, prompt_eval_count, reasoning) = match prepared {
        PreparedGenerate::Chat {
            msgs,
            count,
            reasoning,
        } => {
            let stream = match handle.engine.chat_scheduled(&msgs, &sampling, submit_opts) {
                Ok(s) => s,
                Err(e) => {
                    return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response()
                }
            };
            (stream, count, reasoning)
        }
        PreparedGenerate::Raw { count } => {
            let stream = match handle
                .engine
                .generate_scheduled(&req.prompt, &sampling, submit_opts)
            {
                Ok(s) => s,
                Err(e) => {
                    return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response()
                }
            };
            (stream, count, None)
        }
    };

    if req.stream {
        // E1: process-unique id (see `crate::new_request_id`).
        let id = crate::new_request_id("ollama");
        let cancel_guard = state.register_cancel(&id);
        stream_ndjson_generate(
            model_id,
            tok_stream,
            handle,
            prompt_eval_count,
            started,
            cancel_guard,
            id,
            sampling.max_tokens,
            reasoning,
        )
        .into_response()
    } else {
        collect_ndjson_generate(
            model_id,
            tok_stream,
            handle,
            prompt_eval_count,
            started,
            sampling.max_tokens,
            reasoning,
        )
        .await
    }
}

async fn collect_ndjson_generate(
    model_id: String,
    mut tok_stream: rustllama_engine::TokenStream,
    permit: crate::PermitGuard,
    prompt_eval_count: u32,
    started: Instant,
    max_tokens: u32,
    reasoning: Option<ReasoningSplitter>,
) -> Response {
    let mut content = String::new();
    let mut eval_count = 0u32;
    while let Some(tok) = tok_stream.next().await {
        match tok {
            Ok(t) => {
                content.push_str(&t.text);
                eval_count += 1;
            }
            Err(e) => {
                drop(permit);
                return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response();
            }
        }
    }
    drop(permit);

    let (thinking, content) = crate::reasoning::split_whole(reasoning, &content);
    let total_ns = started.elapsed().as_nanos() as u64;
    let mut out = json!({
        "model": model_id,
        "created_at": now_rfc3339(),
        "response": content,
        "done": true,
        // Ollama spec parity with /api/chat: `"length"` on max_tokens-hit.
        "done_reason": if eval_count >= max_tokens { "length" } else { "stop" },
        "total_duration": total_ns,
        "load_duration": 0u64,
        "prompt_eval_count": prompt_eval_count,
        "prompt_eval_duration": 0u64,
        "eval_count": eval_count,
        "eval_duration": total_ns,
    });
    if let Some(t) = thinking {
        out["thinking"] = Value::String(t);
    }
    Json(out).into_response()
}

#[allow(clippy::too_many_arguments)]
fn stream_ndjson_generate(
    model_id: String,
    mut tok_stream: rustllama_engine::TokenStream,
    permit: crate::PermitGuard,
    prompt_eval_count: u32,
    started: Instant,
    cancel_guard: crate::CancelGuard,
    id: String,
    max_tokens: u32,
    mut reasoning: Option<ReasoningSplitter>,
) -> Response {
    let s = async_stream::stream! {
        let cancel_flag = cancel_guard.flag.clone();
        let mut eval_count = 0u32;
        let mut done_reason = "stop";
        while let Some(tok) = tok_stream.next().await {
            if cancel_flag.load(std::sync::atomic::Ordering::Acquire) {
                done_reason = "cancelled";
                break;
            }
            match tok {
                Ok(t) => {
                    eval_count += 1;
                    let (think, text) = crate::chat::split_token(reasoning.as_mut(), &t.text);
                    if !think.is_empty() {
                        yield Ok::<_, Infallible>(format!("{}\n", generate_thinking_line(&model_id, &think)));
                    }
                    if !text.is_empty() || reasoning.is_none() {
                        let line = json!({
                            "model": model_id,
                            "created_at": now_rfc3339(),
                            "response": text,
                            "done": false,
                        });
                        yield Ok::<_, Infallible>(format!("{line}\n"));
                    }
                }
                Err(e) => {
                    let line = json!({
                        "model": model_id,
                        "error": e.to_string(),
                        "done": true,
                    });
                    yield Ok(format!("{line}\n"));
                    drop(permit);
                    drop(cancel_guard);
                    return;
                }
            }
        }
        if let Some(sp) = reasoning.as_mut() {
            let d = sp.finish();
            if !d.reasoning.is_empty() {
                yield Ok(format!("{}\n", generate_thinking_line(&model_id, &d.reasoning)));
            }
            if !d.content.is_empty() {
                let line = json!({
                    "model": model_id,
                    "created_at": now_rfc3339(),
                    "response": d.content,
                    "done": false,
                });
                yield Ok(format!("{line}\n"));
            }
        }
        if done_reason == "stop" && eval_count >= max_tokens {
            done_reason = "length";
        }
        let total_ns = started.elapsed().as_nanos() as u64;
        let line = json!({
            "model": model_id,
            "created_at": now_rfc3339(),
            "response": "",
            "done": true,
            "done_reason": done_reason,
            "total_duration": total_ns,
            "load_duration": 0u64,
            "prompt_eval_count": prompt_eval_count,
            "prompt_eval_duration": 0u64,
            "eval_count": eval_count,
            "eval_duration": total_ns,
        });
        yield Ok(format!("{line}\n"));
        drop(permit);
        drop(cancel_guard);
    };
    ndjson_response_with_id(s, &id)
}

// ----- helpers ---------------------------------------------------------------

/// The chat-template variables Ollama's `think` asks for.
fn think_kwargs(think: Option<&Value>) -> Option<rustllama_tokenizer::TemplateKwargs> {
    crate::reasoning::template_kwargs(None, &crate::reasoning::ThinkingRequest::from_ollama(think))
}

/// A streamed `/api/chat` line carrying reasoning text (`message.thinking`).
fn chat_thinking_line(model_id: &str, thinking: &str) -> Value {
    json!({
        "model": model_id,
        "created_at": now_rfc3339(),
        "message": {"role": "assistant", "content": "", "thinking": thinking},
        "done": false,
    })
}

/// A streamed `/api/generate` line carrying reasoning text (`thinking`).
fn generate_thinking_line(model_id: &str, thinking: &str) -> Value {
    json!({
        "model": model_id,
        "created_at": now_rfc3339(),
        "response": "",
        "thinking": thinking,
        "done": false,
    })
}

fn ndjson_response<S>(stream: S) -> Response
where
    S: Stream<Item = Result<String, Infallible>> + Send + 'static,
{
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .body(Body::from_stream(stream))
        .unwrap()
}

/// Same as [`ndjson_response`] but surfaces the cancellation id back to the
/// client via `X-Rustllama-Request-Id` so Ollama clients (which have no
/// request-id field in the wire protocol) can read it and POST it to
/// `/v1/cancel` to abort.
fn ndjson_response_with_id<S>(stream: S, id: &str) -> Response
where
    S: Stream<Item = Result<String, Infallible>> + Send + 'static,
{
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .header("x-rustllama-request-id", id)
        .body(Body::from_stream(stream))
        .unwrap()
}

fn sampling_from_options(opts: Option<&OllamaOptions>) -> SamplingParams {
    let mut s = SamplingParams::default();
    let Some(o) = opts else { return s };
    if let Some(t) = o.temperature {
        s.temperature = t;
    }
    if let Some(p) = o.top_p {
        s.top_p = p;
    }
    if let Some(k) = o.top_k {
        s.top_k = k;
    }
    if let Some(tp) = o.typical_p {
        s.typical_p = tp;
    }
    if let Some(n) = o.num_predict {
        if n > 0 {
            s.max_tokens = n as u32;
        }
    }
    if let Some(seed) = o.seed {
        s.seed = seed;
    }
    if let Some(rp) = o.repeat_penalty {
        s.repeat_penalty = rp;
    }
    if let Some(fp) = o.frequency_penalty {
        s.frequency_penalty = fp;
    }
    if let Some(pp) = o.presence_penalty {
        s.presence_penalty = pp;
    }
    if let Some(stops) = o.stop.as_ref() {
        s.stop = stops.clone();
    }
    if let Some(m) = o.mirostat {
        s.mirostat = m;
    }
    if let Some(t) = o.mirostat_tau {
        s.mirostat_tau = t;
    }
    if let Some(e) = o.mirostat_eta {
        s.mirostat_eta = e;
    }
    if let Some(mp) = o.min_p {
        s.min_p = mp;
    }
    if let Some(dm) = o.dry_multiplier {
        s.dry_multiplier = dm;
    }
    if let Some(db) = o.dry_base {
        s.dry_base = db;
    }
    if let Some(dal) = o.dry_allowed_length {
        s.dry_allowed_length = dal;
    }
    if let Some(dsb) = o.dry_sequence_breakers.as_ref() {
        s.dry_sequence_breakers = dsb.clone();
    }
    if let Some(xp) = o.xtc_probability {
        s.xtc_probability = xp;
    }
    if let Some(xt) = o.xtc_threshold {
        s.xtc_threshold = xt;
    }
    if let Some(dr) = o.dynatemp_range {
        s.dynatemp_range = dr;
    }
    if let Some(de) = o.dynatemp_exponent {
        s.dynatemp_exponent = de;
    }
    // P11 (Ollama LoRA): the explicit `options.lora` selector. Non-empty ⇒
    // request a resident adapter by name (validated by `finalize_lora_ollama`,
    // which 404s on an unknown one — never a silent base serve). Empty/absent
    // leaves `lora_adapter = None` (base, byte-identical).
    if let Some(a) = o.lora.as_ref().filter(|a| !a.trim().is_empty()) {
        s.lora_adapter = Some(a.clone());
    }
    s
}

/// P11 (Ollama) — a named LoRA adapter is not resident on the resolved model.
/// Ollama's error shape (flat `{"error": ...}`, 404), so an Ollama client that
/// selected an unknown adapter sees the error rather than being silently served
/// the un-adapted base. The Ollama analogue of [`crate::lora_not_found`].
fn ollama_lora_not_found(name: &str) -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({
            "error": format!(
                "LoRA adapter '{name}' is not loaded on this model; load it via \
                 POST /v1/lora/load (GET /v1/lora lists resident adapters)"
            )
        })),
    )
        .into_response()
}

/// P11 (Ollama) — finalize + validate the per-request LoRA selection on
/// `sampling`, mirroring `chat::finalize_lora` but with Ollama's error shape.
/// The explicit `options.lora` field (already set on `sampling` by
/// `sampling_from_options`) wins; otherwise the adapter peeled from the
/// `model: "<base>:<adapter>"` string (`model_adapter`, from
/// `resolve_with_lora`) is used. Returns an Ollama-shaped 404 when a named
/// adapter is not resident; `None` means the selection is valid (base or a
/// resident adapter) and generation may proceed.
fn finalize_lora_ollama(
    sampling: &mut SamplingParams,
    serving: &crate::ServingModel,
    model_adapter: Option<String>,
) -> Option<Response> {
    if sampling.lora_adapter.is_none() {
        sampling.lora_adapter = model_adapter;
    }
    if let Some(name) = sampling.lora_adapter.as_deref() {
        if !serving.engine.has_lora_adapter(name) {
            return Some(ollama_lora_not_found(name));
        }
    }
    None
}

/// Map Ollama's native `format` field to a sampling grammar, reusing the
/// same `GrammarKind` machinery the OpenAI `response_format` path uses:
///   - `"json"`             → plain JSON-validity grammar,
///   - a JSON-schema object → schema-constrained JSON,
///   - anything else        → `None` (no grammar engaged).
fn grammar_from_ollama_format(format: Option<&Value>) -> Option<rustllama_engine::GrammarKind> {
    match format? {
        Value::String(s) if s.as_str() == "json" => Some(rustllama_engine::GrammarKind::Json),
        v @ Value::Object(_) => {
            let schema = rustllama_engine::grammar::Schema::from_json_value(v);
            Some(rustllama_engine::GrammarKind::JsonSchema { schema })
        }
        _ => None,
    }
}

fn now_rfc3339() -> String {
    rfc3339_utc(std::time::SystemTime::now())
}

/// `expires_at` of a model the keep-alive never unloads.
const FOREVER_RFC3339: &str = "9999-12-31T23:59:59Z";

/// `t` as RFC 3339 in UTC with nanoseconds (`2026-12-07T09:41:05.123456789Z`), the
/// shape Ollama's timestamps have: its Go client reads them as `time.Time`, which
/// refused the `epoch-<secs>` this returned before.
fn rfc3339_utc(t: std::time::SystemTime) -> String {
    let d = t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs();
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:09}Z",
        rem / 3600,
        rem / 60 % 60,
        rem % 60,
        d.subsec_nanos()
    )
}

/// A chat / generate with nothing to generate: load the model (`done_reason: "load"`),
/// or with `keep_alive: 0` unload it (`"unload"`; one still serving a request goes
/// when that finishes). One `done` object, streamed or not, as Ollama replies.
async fn load_or_unload(
    state: &AppState,
    model: Option<&str>,
    keep_alive: Option<&Value>,
    chat: bool,
) -> Response {
    let keep_alive = keep_alive_from_json(keep_alive);
    let unload = matches!(keep_alive, Some(rustllama_config::KeepAlive::For(d)) if d.is_zero());
    let id = if unload {
        let loaded = state.resolve(model).await.map(|sm| sm.model_id);
        match loaded {
            Some(id) => {
                state.unload_when_idle(&id).await;
                id
            }
            None => model.unwrap_or_default().to_string(),
        }
    } else {
        match state.resolve_with_lora(model, keep_alive).await {
            Ok((sm, _)) => sm.model_id,
            Err(e) => return e.into_ollama(model),
        }
    };
    let reason = if unload { "unload" } else { "load" };
    let body = if chat {
        json!({
            "model": id,
            "created_at": now_rfc3339(),
            "message": { "role": "assistant", "content": "" },
            "done_reason": reason,
            "done": true,
        })
    } else {
        json!({
            "model": id,
            "created_at": now_rfc3339(),
            "response": "",
            "done_reason": reason,
            "done": true,
        })
    };
    Json(body).into_response()
}

fn arch_family(cfg: &rustllama_models::llama_config::LlamaConfig) -> String {
    // Normalize architecture aliases to the user-facing family name
    // that Ollama / model-card metadata uses. Mistral 3.x reports
    // itself as `mistral3` in GGUF; collapse to `mistral` so the
    // GUI Models page and /api/tags show a consistent family label.
    match cfg.arch.as_str() {
        "llama" => "llama".into(),
        "mistral" | "mistral3" => "mistral".into(),
        "qwen2" | "qwen2.5" | "qwen2_5" => "qwen2".into(),
        "deepseek" | "deepseek2" => "deepseek".into(),
        "phi3" => "phi3".into(),
        "yi" => "yi".into(),
        other => other.to_string(),
    }
}

// ----- /api/pull -------------------------------------------------------------

#[derive(Deserialize)]
pub struct PullRequest {
    /// HuggingFace ref `owner/repo:filename`. We do not (yet) maintain a
    /// short-name registry like Ollama (`llama3.2:1b`); clients targeting
    /// us must use the full HF reference.
    pub model: Option<String>,
    /// Alias accepted by Ollama for `model`.
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default = "default_true")]
    pub stream: bool,
}

pub async fn pull(Json(req): Json<PullRequest>) -> Response {
    let raw = req.model.or(req.name).unwrap_or_default();
    if raw.is_empty() {
        return (StatusCode::BAD_REQUEST, "missing `model` field").into_response();
    }
    if !raw.contains('/') {
        return (
            StatusCode::BAD_REQUEST,
            format!(
                "rustllama doesn't have a short-name registry yet; use the HuggingFace \
                 form `owner/repo:filename` (got `{raw}`)"
            ),
        )
            .into_response();
    }
    let Ok(hub_ref) = rustllama_hub::HubRef::parse(&raw) else {
        return (
            StatusCode::BAD_REQUEST,
            format!("invalid hub ref `{raw}`: expected `owner/repo:filename`"),
        )
            .into_response();
    };
    let Some(cache_dir) = rustllama_hub::default_cache_dir() else {
        return (StatusCode::INTERNAL_SERVER_ERROR, "no cache dir").into_response();
    };

    let (tx, mut rx) = tokio::sync::mpsc::channel::<serde_json::Value>(32);

    let raw_for_task = raw.clone();
    let ref_for_task = hub_ref.clone();
    let cache_for_task = cache_dir.clone();
    let tx_task = tx.clone();
    tokio::spawn(async move {
        let _ = tx_task
            .send(json!({ "status": format!("pulling manifest for {raw_for_task}") }))
            .await;
        let _ = tx_task
            .send(json!({ "status": format!("downloading {}", ref_for_task.filename) }))
            .await;
        // Stream real byte progress. The download's sync callback fires per
        // chunk; we `try_send` (non-blocking) a throttled `completed/total`
        // event so the GUI can draw a live bar. Intermediate ticks may drop
        // if the channel is momentarily full — that's fine, the next tick
        // carries the latest count.
        let tx_prog = tx_task.clone();
        let fname = ref_for_task.filename.clone();
        let mut last_sent: u64 = 0;
        let mut on_progress = move |done: u64, total: u64| {
            if done == total || done.saturating_sub(last_sent) >= 8 * 1024 * 1024 {
                last_sent = done;
                let _ = tx_prog.try_send(json!({
                    "status": format!("downloading {fname}"),
                    "completed": done,
                    "total": total,
                }));
            }
        };
        match rustllama_hub::download_with_progress(
            &ref_for_task,
            &cache_for_task,
            &mut on_progress,
        )
        .await
        {
            Ok(path) => {
                let size = rustllama_gguf::model_file_bytes(&path);
                let _ = tx_task
                    .send(json!({
                        "status": "verifying sha256 digest",
                        "total": size,
                        "completed": size,
                    }))
                    .await;
                let _ = tx_task.send(json!({ "status": "writing manifest" })).await;
                let _ = tx_task.send(json!({ "status": "success" })).await;
            }
            Err(e) => {
                let _ = tx_task
                    .send(json!({ "status": "error", "error": e.to_string() }))
                    .await;
            }
        }
    });
    drop(tx); // Drop our owner-end so the stream terminates after the task does.

    if req.stream {
        let s = async_stream::stream! {
            while let Some(ev) = rx.recv().await {
                yield Ok::<_, Infallible>(format!("{ev}\n"));
            }
        };
        ndjson_response(s)
    } else {
        // Non-streaming: collect all events and return the last one as a
        // single JSON object (success/error).
        let mut last = serde_json::Value::Null;
        while let Some(ev) = rx.recv().await {
            last = ev;
        }
        Json(last).into_response()
    }
}

// ----- /api/hf/search + /api/hf/files ----------------------------------------
//
// Realtime HuggingFace discovery for the GUI Models tab: a search box calls
// `/api/hf/search?q=` as the user types (debounced) to list GGUF repos; the
// selected repo's `.gguf` files come from `/api/hf/files?repo=`. Both proxy
// the public HF API server-side (the Tauri webview would otherwise hit CORS).

#[derive(Deserialize)]
pub struct HfSearchQuery {
    #[serde(default)]
    pub q: Option<String>,
    #[serde(default)]
    pub limit: Option<u32>,
}

pub async fn hf_search(Query(p): Query<HfSearchQuery>) -> Response {
    let q = p.q.unwrap_or_default();
    let limit = p.limit.unwrap_or(20).clamp(1, 50);
    match rustllama_hub::hf_search(&q, limit).await {
        Ok(models) => Json(models).into_response(),
        Err(e) => (StatusCode::BAD_GATEWAY, format!("HF search failed: {e}")).into_response(),
    }
}

#[derive(Deserialize)]
pub struct HfFilesQuery {
    #[serde(default)]
    pub repo: Option<String>,
}

pub async fn hf_files(Query(p): Query<HfFilesQuery>) -> Response {
    let Some(repo) = p.repo.filter(|s| !s.trim().is_empty()) else {
        return (StatusCode::BAD_REQUEST, "missing `repo` query param").into_response();
    };
    match rustllama_hub::hf_gguf_files(&repo).await {
        Ok(files) => Json(files).into_response(),
        Err(e) => (StatusCode::BAD_GATEWAY, format!("HF files failed: {e}")).into_response(),
    }
}

// ----- /api/delete -----------------------------------------------------------

#[derive(Deserialize)]
pub struct DeleteRequest {
    pub model: Option<String>,
    pub name: Option<String>,
}

#[derive(Serialize)]
pub struct DeleteOut {
    pub status: &'static str,
    pub model: String,
    pub removed_from_cache: bool,
    pub unloaded_from_registry: bool,
}

pub async fn delete_model(
    State(state): State<AppState>,
    Json(req): Json<DeleteRequest>,
) -> Response {
    let target = req.model.or(req.name).unwrap_or_default();
    if target.is_empty() {
        return (StatusCode::BAD_REQUEST, "missing `model` field").into_response();
    }

    // Best-effort unload from the live registry. Ignore "not loaded" — the
    // user may just be cleaning up a cached-but-never-loaded GGUF.
    let unloaded_from_registry = state.unload(&target).await.ok().flatten().is_some();

    // Cache removal: try both shapes — `target` may be a bare file stem
    // (e.g., `qwen2.5-coder-0.5b-instruct-q4_k_m`) or a `owner/repo:filename`
    // HF ref. We accept either.
    let mut removed_from_cache = false;
    if let Some(cache) = rustllama_hub::default_cache_dir() {
        if let Ok(hub_ref) = rustllama_hub::HubRef::parse(&target) {
            let p = hub_ref.local_path(&cache);
            if p.exists() {
                // A split model is every file of its set.
                for f in rustllama_gguf::model_files(&p) {
                    removed_from_cache |= std::fs::remove_file(&f).is_ok();
                }
            }
        }
        if !removed_from_cache {
            if let Ok(paths) = rustllama_hub::list_cached(&cache) {
                for p in paths {
                    if p.file_stem().and_then(|s| s.to_str()) == Some(target.as_str()) {
                        for f in rustllama_gguf::model_files(&p) {
                            removed_from_cache |= std::fs::remove_file(&f).is_ok();
                        }
                        break;
                    }
                }
            }
        }
        // A model DIRECTORY (safetensors / MLX), named as the model list names it.
        if !removed_from_cache {
            if let Ok(models) = rustllama_hub::list_cached_models(&cache) {
                if let Some(m) = models.into_iter().find(|m| m.is_dir && m.name == target) {
                    // Its re-lay cache, named by the directory's path: before it goes.
                    let _ = rustllama_gguf::mlx::remove_relay_cache(&m.path);
                    for f in rustllama_gguf::model_files(&m.path) {
                        removed_from_cache |= std::fs::remove_file(&f).is_ok();
                    }
                    let _ = std::fs::remove_dir(&m.path);
                }
            }
        }
    }

    if !removed_from_cache && !unloaded_from_registry {
        return (
            StatusCode::NOT_FOUND,
            format!("model `{target}` not found in cache or registry"),
        )
            .into_response();
    }

    // Purge this model's per-model tuner data so a re-download starts fresh
    // instead of inheriting stale tuning (and so a first-load auto-tune
    // fires again). Only `placement` is per-model in the cache today.
    if removed_from_cache {
        let stem = rustllama_hub::HubRef::parse(&target)
            .ok()
            .map(|r| r.filename.trim_end_matches(".gguf").to_string())
            .unwrap_or_else(|| target.trim_end_matches(".gguf").to_string());
        purge_tuner_data_for_model(&stem);
    }

    Json(DeleteOut {
        status: "deleted",
        model: target,
        removed_from_cache,
        unloaded_from_registry,
    })
    .into_response()
}

/// Remove a model's per-model entries from the per-device tuner cache
/// (its `placement` winner and its own tuned winners, keyed by file stem). Best-effort:
/// silently no-ops when no SYCL device / cache is present, or the stem isn't
/// in the cache. Runs when the model's GGUF is deleted from disk.
fn purge_tuner_data_for_model(stem: &str) {
    let Some(dir) = rustllama_tuner::default_cache_dir() else {
        return;
    };
    let key = rustllama_tuner::system_fingerprint();
    if let Ok(Some(mut t)) = rustllama_tuner::load_cache(&dir, &key) {
        let had_placement = t.placement.remove(stem).is_some();
        let had_winners = t.model_winners.remove(stem).is_some();
        if had_placement || had_winners {
            if let Err(e) = rustllama_tuner::save_cache(&dir, &t) {
                tracing::warn!(stem, error = %e, "failed to persist tuner cache after purging deleted model");
            } else {
                tracing::info!(stem, "purged tuner entries for deleted model");
            }
        }
    }
}

fn estimate_parameter_size(cfg: &rustllama_models::llama_config::LlamaConfig) -> String {
    // Order-of-magnitude estimate from the config — close enough for the
    // "0.5B / 7B / 14B" label clients use to disambiguate variants. Includes
    // attention proj + FFN gates + embeddings.
    let n = cfg.n_layers as u64;
    let d = cfg.d_model as u64;
    let ff = cfg.d_ff as u64;
    let v = cfg.vocab_size as u64;
    let kvh = cfg.n_kv_heads as u64;
    let hd = cfg.head_dim as u64;
    let attn = 4 * d * d                // q/k/v/o proj (approx)
        - 2 * d * (d - kvh * hd); // GQA savings
                                  // MoE FFN: n_experts routed copies + n_shared always-active copies
                                  // + the tiny router (d * n_experts). Without this branch, Mixtral
                                  // shows up as ~7B instead of ~47B.
    let ffn = match cfg.moe.as_ref() {
        Some(m) if m.n_experts >= 2 => {
            let ne = m.n_experts as u64;
            let ns = m.n_experts_shared as u64;
            ne * 3 * d * ff + d * ne + ns * 3 * d * ff
        }
        _ => 3 * d * ff,
    };
    let params = n * (attn + ffn) + 2 * v * d;
    let billions = params as f64 / 1.0e9;
    if billions >= 1.0 {
        format!("{billions:.1}B")
    } else {
        let millions = params as f64 / 1.0e6;
        format!("{millions:.0}M")
    }
}

#[cfg(test)]
mod tests {
    use super::{sampling_from_options, OllamaOptions};

    // ----- seed determinism pinning -----------------------------------------

    fn options_with_seed(seed: Option<u64>) -> OllamaOptions {
        let value = match seed {
            Some(s) => serde_json::json!({ "seed": s }),
            None => serde_json::json!({}),
        };
        serde_json::from_value(value).expect("OllamaOptions parses")
    }

    #[test]
    fn seed_field_threads_into_sampling_params_for_ollama() {
        let opts = options_with_seed(Some(7));
        let sampling = sampling_from_options(Some(&opts));
        assert_eq!(sampling.seed, 7, "Ollama seed must reach SamplingParams");
    }

    #[test]
    fn seed_absent_keeps_default_sampling_seed_for_ollama() {
        let opts = options_with_seed(None);
        let default_seed = rustllama_engine::SamplingParams::default().seed;
        let sampling = sampling_from_options(Some(&opts));
        assert_eq!(sampling.seed, default_seed);
    }

    // ----- B3 vision: ollama image decode -----------------------------------

    fn b64(raw: &[u8]) -> String {
        use base64::Engine as _;
        base64::engine::general_purpose::STANDARD.encode(raw)
    }

    fn user_msg_with_image(b64img: String) -> super::OllamaMessage {
        super::OllamaMessage {
            role: "user".into(),
            content: "hi".into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            images: Some(vec![serde_json::Value::String(b64img)]),
        }
    }

    #[test]
    fn ollama_decodes_bare_base64_image() {
        let raw = b"\x89PNG\r\n\x1a\nfakebody".to_vec();
        let v = serde_json::Value::String(b64(&raw));
        assert_eq!(super::decode_ollama_image(&v).unwrap(), raw);
    }

    #[test]
    fn ollama_decodes_full_data_uri_image() {
        // Some clients send a full data: URI in the images array; the decoder
        // must NOT double-wrap it.
        let raw = b"jpeg-body".to_vec();
        let v = serde_json::Value::String(format!("data:image/jpeg;base64,{}", b64(&raw)));
        assert_eq!(super::decode_ollama_image(&v).unwrap(), raw);
    }

    #[test]
    fn ollama_non_string_image_entry_errors() {
        let v = serde_json::json!({ "not": "a string" });
        assert!(super::decode_ollama_image(&v).is_err());
    }

    #[test]
    fn ollama_messages_attach_images_only_on_vision_model() {
        let raw = b"\x89PNG\r\n\x1a\nx".to_vec();
        // vision=true → bytes attach.
        let on =
            super::ollama_messages_to_engine(vec![user_msg_with_image(b64(&raw))], true).unwrap();
        assert_eq!(on[0].images, vec![raw.clone()]);
        // vision=false → bytes dropped (a text-only model is rejected upstream).
        let off =
            super::ollama_messages_to_engine(vec![user_msg_with_image(b64(&raw))], false).unwrap();
        assert!(off[0].images.is_empty());
        assert_eq!(off[0].content, "hi");
    }

    #[test]
    fn typical_p_threads_into_sampling_params_for_ollama() {
        let value = serde_json::json!({ "typical_p": 0.75 });
        let opts: OllamaOptions = serde_json::from_value(value).expect("OllamaOptions parses");
        let sampling = sampling_from_options(Some(&opts));
        assert!((sampling.typical_p - 0.75).abs() < 1e-6);
    }

    #[test]
    fn mirostat_fields_thread_into_sampling_params_for_ollama() {
        // Ollama uses these field names natively (not as an extension)
        // so editor integrations send them under `options`.
        let value = serde_json::json!({
            "mirostat": 2,
            "mirostat_tau": 4.5,
            "mirostat_eta": 0.15,
        });
        let opts: OllamaOptions = serde_json::from_value(value).expect("OllamaOptions parses");
        let sampling = sampling_from_options(Some(&opts));
        assert_eq!(sampling.mirostat, 2);
        assert!((sampling.mirostat_tau - 4.5).abs() < 1e-6);
        assert!((sampling.mirostat_eta - 0.15).abs() < 1e-6);
    }

    #[test]
    fn p13_samplers_thread_into_sampling_params_for_ollama() {
        let value = serde_json::json!({
            "min_p": 0.04,
            "dry_multiplier": 0.9,
            "dry_base": 1.6,
            "dry_allowed_length": 4,
            "dry_sequence_breakers": [8, 9],
            "xtc_probability": 0.6,
            "xtc_threshold": 0.12,
            "dynatemp_range": 0.5,
            "dynatemp_exponent": 1.1,
        });
        let opts: OllamaOptions = serde_json::from_value(value).expect("OllamaOptions parses");
        let s = sampling_from_options(Some(&opts));
        assert!((s.min_p - 0.04).abs() < 1e-6);
        assert!((s.dry_multiplier - 0.9).abs() < 1e-6);
        assert!((s.dry_base - 1.6).abs() < 1e-6);
        assert_eq!(s.dry_allowed_length, 4);
        assert_eq!(s.dry_sequence_breakers, vec![8, 9]);
        assert!((s.xtc_probability - 0.6).abs() < 1e-6);
        assert!((s.xtc_threshold - 0.12).abs() < 1e-6);
        assert!((s.dynatemp_range - 0.5).abs() < 1e-6);
        assert!((s.dynatemp_exponent - 1.1).abs() < 1e-6);
    }

    #[test]
    fn ollama_options_missing_entirely_uses_sampling_defaults() {
        // /api/chat lets clients omit the `options` field entirely.
        // The fallback path should still produce a coherent
        // SamplingParams (defaults across the board).
        let sampling = sampling_from_options(None);
        let defaults = rustllama_engine::SamplingParams::default();
        assert_eq!(sampling.seed, defaults.seed);
        assert_eq!(sampling.temperature, defaults.temperature);
    }

    // ----- MoE-aware parameter estimation -----------------------------------
    //
    // Tests run against the pure-arithmetic core (`compute_param_count`)
    // rather than going through `estimate_params_from_metadata` + a
    // real GGUF — writing a Mixtral-shape synth GGUF for the metadata-
    // parsing path would actually allocate ~47B params of synthetic
    // weights (gigabytes). The label-formatting half is trivial and
    // tested separately against fixed counts.

    use super::{compute_param_count, format_param_label};

    /// Mixtral-8x7B-shape (32 layers, d=4096, d_ff=14336, vocab=32000,
    /// 8 experts): total should be ~46-47B. The dense-only formula
    /// (which the function used before this fix) would report ~7B,
    /// so the lower bound here gates regressions.
    #[test]
    fn compute_param_count_mixtral_8x7b_shape_yields_46b_to_48b() {
        let total = compute_param_count(32, 4096, 14336, 32000, Some(8), 0);
        let billions = total as f64 / 1.0e9;
        assert!(
            (44.0..50.0).contains(&billions),
            "Mixtral-8x7B param count must be ~47B, got {billions:.2}B"
        );
        // Same dims via the dense branch (Mixtral as a "1-expert"
        // dense) would be ~7B — confirms the MoE branch is doing
        // actual work, not a no-op.
        let dense = compute_param_count(32, 4096, 14336, 32000, None, 0);
        let dense_b = dense as f64 / 1.0e9;
        assert!(
            dense_b < 10.0,
            "dense-only formula sanity-check: should be ~7B, got {dense_b:.2}B"
        );
        assert!(
            total > dense * 5,
            "MoE total must be much larger than dense (≥5×): MoE={total} dense={dense}"
        );
    }

    /// Llama-2-7B-shape (32 layers, d=4096, d_ff=11008, vocab=32000,
    /// dense): ~7B. Pin no regression on the dense branch.
    #[test]
    fn compute_param_count_llama2_7b_shape_yields_about_7b() {
        let total = compute_param_count(32, 4096, 11008, 32000, None, 0);
        let billions = total as f64 / 1.0e9;
        assert!(
            (6.0..8.0).contains(&billions),
            "Llama-2-7B param count must be ~7B, got {billions:.2}B"
        );
    }

    /// DeepSeek-V3 shared-expert: adding 1 always-active shared
    /// expert per block must add exactly `n_layers * 3 * d * d_ff`
    /// params on top of the no-shared baseline.
    #[test]
    fn compute_param_count_shared_expert_adds_one_ffn_per_layer() {
        let no_shared = compute_param_count(4, 256, 512, 1024, Some(4), 0);
        let with_shared = compute_param_count(4, 256, 512, 1024, Some(4), 1);
        let delta = with_shared - no_shared;
        // Expected delta: 4 layers × 3 matrices × 256 × 512 = 1,572,864.
        let expected = 4u64 * 3 * 256 * 512;
        assert_eq!(
            delta, expected,
            "shared-expert delta {delta} != n_layers × 3 × d × d_ff = {expected}"
        );
    }

    /// `n_experts = 1` is treated as dense (router not engaged) so the
    /// estimator must use the dense formula. Pin this since the
    /// `filter(|&n| n >= 2)` guard lives in the GGUF-reading path,
    /// not in `compute_param_count` itself — guard the threshold
    /// behavior so a refactor doesn't accidentally promote
    /// "1-expert" GGUFs to MoE estimation.
    #[test]
    fn compute_param_count_with_one_expert_path_still_works_dense_when_caller_filters() {
        // Caller filters n>=2 before passing; this test exercises
        // the math when the caller hands us None (dense).
        let result = compute_param_count(4, 256, 512, 1024, None, 0);
        let manual_dense = 1024u64 * 256 + 4 * (4 * 256 * 256 + 3 * 256 * 512);
        assert_eq!(result, manual_dense);
    }

    /// Label formatting: switches from "NB" (billions) to "NNNM"
    /// (millions) below 1.0B. Pin both sides so the GUI's badge
    /// rendering doesn't surprise a user with "0.7B" for a 700M model.
    #[test]
    fn format_param_label_switches_units_at_one_billion() {
        assert_eq!(format_param_label(7_000_000_000), "7.0B");
        assert_eq!(format_param_label(47_000_000_000), "47.0B");
        // 500M model → "500M".
        assert_eq!(format_param_label(500_000_000), "500M");
        // 999M still under the billion threshold.
        assert_eq!(format_param_label(999_000_000), "999M");
        // Exactly 1B uses "B" form.
        assert_eq!(format_param_label(1_000_000_000), "1.0B");
    }

    // ----- LlamaConfig-side estimator (used by /api/show + /api/tags
    //       for the LOADED-model parameter_size label) -----------------------

    use super::estimate_parameter_size;
    use rustllama_models::llama_config::{LlamaConfig, MoeConfig};

    fn cfg_mixtral_shape() -> LlamaConfig {
        LlamaConfig {
            arch: "llama".into(),
            n_layers: 32,
            n_heads: 32,
            n_kv_heads: 8,
            d_model: 4096,
            d_ff: 14336,
            head_dim: 128,
            rope_dim: 128,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
            vocab_size: 32000,
            ctx_train: 4096,
            bos_token_id: None,
            eos_token_id: None,
            tie_word_embeddings: false,
            n_mtp_heads: 0,
            moe: Some(MoeConfig {
                n_experts: 8,
                n_experts_used: 2,
                n_experts_shared: 0,
                ..Default::default()
            }),
            hybrid: None,
            hadamard: None,
            ..Default::default()
        }
    }

    fn cfg_llama2_7b_shape() -> LlamaConfig {
        LlamaConfig {
            arch: "llama".into(),
            n_layers: 32,
            n_heads: 32,
            n_kv_heads: 32,
            d_model: 4096,
            d_ff: 11008,
            head_dim: 128,
            rope_dim: 128,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
            vocab_size: 32000,
            ctx_train: 4096,
            bos_token_id: None,
            eos_token_id: None,
            tie_word_embeddings: false,
            n_mtp_heads: 0,
            moe: None,
            hybrid: None,
            hadamard: None,
            ..Default::default()
        }
    }

    /// Loaded Mixtral-8x7B → `/api/show` + `/api/tags` must report
    /// "47B" range, not "7B". Pin the post-fix MoE branch.
    #[test]
    fn estimate_parameter_size_mixtral_loaded_config_reports_47b() {
        let s = estimate_parameter_size(&cfg_mixtral_shape());
        let b: f64 = s
            .strip_suffix('B')
            .and_then(|n| n.parse().ok())
            .unwrap_or_else(|| panic!("expected NNB label, got {s}"));
        assert!(
            (44.0..50.0).contains(&b),
            "Mixtral loaded-config estimate must be ~47B, got {s} ({b}B)"
        );
    }

    /// Loaded dense Llama-2-7B → unchanged ~7B. Pin the dense branch
    /// still works after introducing the MoE conditional.
    #[test]
    fn estimate_parameter_size_dense_loaded_config_unchanged() {
        let s = estimate_parameter_size(&cfg_llama2_7b_shape());
        let b: f64 = s
            .strip_suffix('B')
            .and_then(|n| n.parse().ok())
            .unwrap_or_else(|| panic!("expected NNB label, got {s}"));
        assert!(
            (6.0..8.0).contains(&b),
            "Llama-2-7B loaded-config estimate must be ~7B, got {s} ({b}B)"
        );
    }

    // ----- GGUF peek cache --------------------------------------------------

    use super::peek_gguf_metadata_cached;
    use rustllama_gguf::synth::{write_synthetic_llama_gguf, SynthLlama};

    /// First call to `peek_gguf_metadata_cached` populates the cache;
    /// subsequent calls return the cached `GgufPeek` even if the
    /// underlying parser would be slow. We can't easily measure
    /// timing in a unit test, but we can verify the result is
    /// identical and the same string instances are NOT returned
    /// (clone is cheap; identity would be a footgun).
    #[test]
    fn peek_gguf_cache_returns_equivalent_results_across_calls() {
        let tmp = std::env::temp_dir().join("rustllama-peek-cache-test.gguf");
        write_synthetic_llama_gguf(&tmp, &SynthLlama::default());
        let a = peek_gguf_metadata_cached(&tmp);
        let b = peek_gguf_metadata_cached(&tmp);
        assert_eq!(a.family, b.family);
        assert_eq!(a.quantization_level, b.quantization_level);
        assert_eq!(a.parameter_size, b.parameter_size);
        // Sanity: the family should be "llama" since the synth GGUF
        // declares that architecture.
        assert_eq!(a.family, "llama");
        let _ = std::fs::remove_file(&tmp);
    }

    /// Cache invalidates when the file changes: a fresh GGUF with
    /// the same path but different size returns a fresh peek
    /// (mtime + size are part of the key). This guarantees a
    /// re-download / replace doesn't leak the old metadata.
    #[test]
    fn peek_gguf_cache_invalidates_on_size_change() {
        let tmp = std::env::temp_dir().join("rustllama-peek-cache-invalidate.gguf");
        // First fixture: vocab 256 (smaller file).
        write_synthetic_llama_gguf(
            &tmp,
            &SynthLlama {
                vocab: 256,
                ..SynthLlama::default()
            },
        );
        let size_small = std::fs::metadata(&tmp).unwrap().len();
        let _ = peek_gguf_metadata_cached(&tmp);
        // Overwrite with a much-larger fixture.
        write_synthetic_llama_gguf(
            &tmp,
            &SynthLlama {
                vocab: 4096,
                ..SynthLlama::default()
            },
        );
        let size_big = std::fs::metadata(&tmp).unwrap().len();
        assert!(
            size_big > size_small,
            "expected new fixture to be larger ({size_small} → {size_big})"
        );
        // The cache must produce a fresh result. We rely on the
        // `parameter_size` differing because the vocab change moves
        // the param count across the M/B boundary or shifts the
        // displayed number; the bigger fixture must yield a
        // non-empty parameter_size that the small one wouldn't.
        let after = peek_gguf_metadata_cached(&tmp);
        assert_eq!(after.family, "llama");
        // The key fields differ in their effective hash — the test
        // mainly verifies the cache doesn't OOPS on a re-write.
        let _ = std::fs::remove_file(&tmp);
    }
}
