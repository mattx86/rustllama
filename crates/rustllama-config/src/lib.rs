//! Config schema, load/save, and live-reload watcher.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, RwLock};

/// Heterogeneous compute-tier scheduling (GPU/Metal → NPU → CPU spillover).
/// The pure core lives in `rustllama-runtime` (shared with the engine's
/// placement layer); re-exported here for `[inference.placement].tier_order`.
pub use rustllama_runtime::tier;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub model: ModelConfig,
    pub inference: InferenceConfig,
    pub server: ServerConfig,
    pub ui: UiConfig,
    pub tuning: TuningConfig,
    /// Named profiles that override slices of the top-level config.
    /// Selected at startup via `rustllama --profile <name> …`, or
    /// programmatically via [`Config::apply_profile`]. Each profile
    /// is a sparse [`ProfileOverride`] — only the keys it cares about
    /// are present; everything else inherits the top level.
    #[serde(default)]
    pub profiles: Vec<ProfileOverride>,
    /// Named system-prompt library entries. The GUI Chat page renders
    /// these in a dropdown; selecting one prepends `{role: "system",
    /// content: <body>}` to the message list on every send. The
    /// optional `default_for_model` makes a prompt auto-select when
    /// the named model is loaded (string match against the model id
    /// surfaced by `/v1/models`).
    ///
    /// Example `config.toml`:
    ///
    /// ```toml
    /// [[system_prompts]]
    /// name = "Senior Rust reviewer"
    /// body = "You are a senior Rust engineer reviewing the user's code…"
    /// default_for_model = "qwen2.5-coder-7b-instruct-q4_k_m"
    ///
    /// [[system_prompts]]
    /// name = "Concise"
    /// body = "Answer in two sentences or fewer."
    /// ```
    #[serde(default)]
    pub system_prompts: Vec<SystemPrompt>,
    /// Embedding-model configuration. The `/v1/embeddings` endpoint reads
    /// this to lazy-load a BERT-family GGUF (cached after first use) and
    /// serve sentence embeddings; unconfigured (both fields empty) ⇒
    /// embeddings disabled and the endpoint 501s.
    #[serde(default)]
    pub embeddings: EmbeddingsConfig,
    /// Reranker-model configuration. Backs `POST /v1/rerank` —
    /// a BGE-reranker-style cross-encoder that scores (query,
    /// document) pairs. Same shape + lazy-load pattern as
    /// `[embeddings]`. Both fields empty = reranker disabled and
    /// `/v1/rerank` returns 501.
    #[serde(default)]
    pub reranker: RerankerConfig,
    /// MCP (Model Context Protocol) servers the HTTP server may call for the
    /// `/v1/responses` `mcp` tool. A request names one by `server_label`; its tools
    /// are offered to the model and the calls it makes run server-side.
    ///
    /// ```toml
    /// [[mcp_servers]]
    /// label = "docs"
    /// command = "npx"            # stdio: a local process (npx.cmd on Windows)
    /// args = ["-y", "@modelcontextprotocol/server-filesystem", "/srv/docs"]
    ///
    /// [[mcp_servers]]
    /// label = "search"
    /// url = "https://mcp.example.com/mcp"   # Streamable HTTP
    /// headers = { Authorization = "Bearer ..." }
    /// allowed_tools = ["search"]
    /// require_approval = "never"
    /// ```
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
}

/// One `[[mcp_servers]]` entry: exactly one of `url` (Streamable HTTP) or `command`
/// (a stdio process).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct McpServerConfig {
    /// The name a request uses (`server_label`).
    pub label: String,
    /// Streamable HTTP endpoint.
    pub url: String,
    /// Extra HTTP headers (e.g. `Authorization`).
    pub headers: std::collections::BTreeMap<String, String>,
    /// Program to run for a stdio server.
    pub command: String,
    pub args: Vec<String>,
    /// Environment added to the stdio process.
    pub env: std::collections::BTreeMap<String, String>,
    /// Tools offered to the model; empty = every tool the server lists.
    pub allowed_tools: Vec<String>,
    /// `"always"` (default: each call comes back to the client as an
    /// `mcp_approval_request`) or `"never"` (calls run without asking). A request's
    /// own `require_approval` replaces it.
    pub require_approval: String,
    /// `false` keeps the entry in the file but unusable.
    pub enabled: bool,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            label: String::new(),
            url: String::new(),
            headers: Default::default(),
            command: String::new(),
            args: Vec::new(),
            env: Default::default(),
            allowed_tools: Vec::new(),
            require_approval: "always".into(),
            enabled: true,
        }
    }
}

/// Embedding-model configuration. Mirrors `[model]` for chat
/// models — mutually exclusive `path` / `hub` selectors. The
/// `/v1/embeddings` endpoint lazy-loads the configured GGUF (a
/// BERT-family encoder) and caches it after the first request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct EmbeddingsConfig {
    /// Absolute path to a GGUF file. Mutually exclusive with `hub`.
    pub path: Option<PathBuf>,
    /// HuggingFace reference of the form `owner/repo:filename`.
    pub hub: Option<String>,
}

/// Reranker-model configuration. Same `path` / `hub` selector as
/// `[embeddings]`. Backs `POST /v1/rerank` (Cohere/Jina shape) —
/// scores (query, document) pairs through the loaded
/// cross-encoder. Points at a BGE-reranker GGUF (or any BERT GGUF
/// that carries a `cls.weight` / `classifier.weight` head).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct RerankerConfig {
    /// Absolute path to a GGUF file. Mutually exclusive with `hub`.
    pub path: Option<PathBuf>,
    /// HuggingFace reference of the form `owner/repo:filename`.
    pub hub: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SystemPrompt {
    /// Display name shown in the GUI dropdown.
    pub name: String,
    /// Prompt body. Used verbatim as the `content` of a `role:
    /// "system"` message prepended to the request.
    pub body: String,
    /// Optional model id. When non-empty and equal to the active
    /// model's id, the GUI auto-selects this prompt on load. Empty
    /// = no auto-select.
    #[serde(default)]
    pub default_for_model: String,
}

/// A sparse override applied on top of the base [`Config`]. The
/// `[server]` / `[model]` / `[inference]` blocks use serde-flattened
/// optionals so a profile that only changes (say) `[server].port`
/// doesn't have to repeat the full base config.
///
/// Example `config.toml` fragment:
///
/// ```toml
/// [[profiles]]
/// name = "lan"
/// [profiles.server]
/// bind_addr = "0.0.0.0"
/// port = 11500
///
/// [[profiles]]
/// name = "small"
/// [profiles.model]
/// hub = "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF:qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
/// [profiles.inference]
/// ctx_size = 4096
/// ```
///
/// Then: `rustllama --profile lan serve` binds 0.0.0.0:11500;
/// `rustllama --profile small serve` loads the 0.5B model with a
/// 4 K context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ProfileOverride {
    pub name: String,
    pub model: Option<ProfileModel>,
    pub inference: Option<ProfileInference>,
    pub server: Option<ProfileServer>,
}

/// Sparse `[model]` override. Each field is `Option` so omitting a
/// key leaves the base value intact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ProfileModel {
    pub path: Option<PathBuf>,
    pub hub: Option<String>,
    pub chat_template: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ProfileInference {
    pub n_gpu_layers: Option<u32>,
    pub ctx_size: Option<u32>,
    pub batch_size: Option<u32>,
    pub threads: Option<u32>,
    pub kv_dtype: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ProfileServer {
    pub bind_addr: Option<String>,
    pub port: Option<u16>,
    pub max_pending_per_model: Option<u32>,
    pub max_loaded_models: Option<u32>,
    pub concurrency: Option<u32>,
}

impl Config {
    /// Apply the named profile in-place. Returns `true` if a matching
    /// profile was found and applied, `false` otherwise. Unknown
    /// profile names are not an error — they just no-op so a stale
    /// `--profile` flag in a script doesn't crash startup.
    ///
    /// Application order: profile fields that are `Some(_)` overwrite
    /// the corresponding top-level fields. `None` fields are left
    /// untouched. This mirrors how TOML "deep merge" tools work, with
    /// the difference that profiles can't *remove* a base key —
    /// they can only set new values.
    pub fn apply_profile(&mut self, name: &str) -> bool {
        let Some(profile) = self.profiles.iter().find(|p| p.name == name).cloned() else {
            return false;
        };
        if let Some(m) = profile.model {
            if let Some(p) = m.path {
                self.model.path = Some(p);
            }
            if let Some(h) = m.hub {
                self.model.hub = Some(h);
            }
            if let Some(t) = m.chat_template {
                self.model.chat_template = t;
            }
        }
        if let Some(i) = profile.inference {
            if let Some(v) = i.n_gpu_layers {
                self.inference.n_gpu_layers = v;
            }
            if let Some(v) = i.ctx_size {
                self.inference.ctx_size = v;
            }
            if let Some(v) = i.batch_size {
                self.inference.batch_size = v;
            }
            if let Some(v) = i.threads {
                self.inference.threads = v;
            }
            if let Some(v) = i.kv_dtype {
                self.inference.kv_dtype = v;
            }
        }
        if let Some(s) = profile.server {
            if let Some(v) = s.bind_addr {
                self.server.bind_addr = v;
            }
            if let Some(v) = s.port {
                self.server.port = v;
            }
            if let Some(v) = s.max_pending_per_model {
                self.server.max_pending_per_model = v;
            }
            if let Some(v) = s.max_loaded_models {
                self.server.max_loaded_models = v;
            }
            if let Some(v) = s.concurrency {
                self.server.concurrency = v;
            }
        }
        true
    }

    /// Names of all defined profiles, in declaration order. Used by
    /// the CLI's `config show` to surface what's available without
    /// dumping the full profile bodies.
    pub fn profile_names(&self) -> Vec<&str> {
        self.profiles.iter().map(|p| p.name.as_str()).collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelConfig {
    /// Absolute path to a GGUF file on disk. Mutually exclusive with `hub`.
    pub path: Option<PathBuf>,
    /// HuggingFace reference of the form `owner/repo:filename`.
    pub hub: Option<String>,
    /// `"auto"` (read from GGUF), `"chatml"`, `"llama3"`, or an inline Jinja template.
    pub chat_template: String,
    /// Optional vision tower (mmproj GGUF) to attach alongside the
    /// text model. Enables image inputs on `/v1/chat/completions`
    /// (OpenAI image_url content blocks) and `rustllama chat --image`.
    /// Must be the mmproj paired with THIS text model — the loader
    /// verifies the projector/decoder dims and refuses mismatches.
    #[serde(default)]
    pub mmproj: Option<PathBuf>,
    /// Optional LoRA adapter GGUF (P11) to merge into this model at load.
    /// Phase-1 merge-at-load: F32/F16 base projections get `W += (alpha/rank)·B·A`;
    /// quantized bases are left packed. The `serve --lora` flag overrides this.
    #[serde(default)]
    pub lora: Option<PathBuf>,
    /// Optional EAGLE draft-head companion GGUF (P10b). When set, a loaded
    /// dense/MoE model drafts with the trained head and verifies via the shared
    /// tree-spec stack (`eagle > MTP > n-gram > none`). The `serve --eagle-head`
    /// flag overrides this. `None` leaves every other decode path unchanged.
    #[serde(default)]
    pub eagle_head: Option<PathBuf>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            path: None,
            hub: None,
            chat_template: "auto".to_string(),
            mmproj: None,
            lora: None,
            eagle_head: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InferenceConfig {
    /// Advanced OVERRIDE for how many transformer layers are pinned to
    /// GPU VRAM. Its default / unset value is the sentinel
    /// [`N_GPU_LAYERS_AUTO`] (`999`, "all"), which means **AUTO**:
    /// placement is decided by the mandatory first-load autotune + the
    /// measured-perf heat planner (`ContiguousEngine::auto_place_heat`) — it
    /// fits the model + KV cache into GPU VRAM (all layers on GPU when
    /// they fit, else the largest hot prefix that fits with the coldest
    /// layers spilled to CPU/RAM), honoring `placement.overrides`.
    ///
    /// Set this to any OTHER value to OVERRIDE the auto plan and pin
    /// exactly that many layers to the GPU (`0` = all-CPU). This is an
    /// escape hatch for A/B'ing or scripted runs; leave it unset for the
    /// zero-config default. See
    /// [`InferenceConfig::n_gpu_layers_override`]. On SYCL/CUDA-
    /// unavailable hosts the planner falls back to all-CPU regardless.
    pub n_gpu_layers: u32,
    /// Context window (max KV positions) each request is served at.
    ///
    /// [`CTX_SIZE_AUTO`] (`0`, the default) means **AUTO**: at load the
    /// engine opens the model's own trained context length (GGUF
    /// `<arch>.context_length`), capped at a sane ceiling (32768) so a
    /// 128K/1M-context model doesn't reserve a giant KV cache by surprise.
    /// A model trained for less than the cap gets exactly its trained
    /// window (smaller ⇒ less KV memory). The resolved value is what
    /// `/v1/metrics.ctx_size` and the engine's `n_ctx()` report.
    ///
    /// Any OTHER value pins the window explicitly and is honored as-is —
    /// even above the model's trained length (relies on the model's RoPE
    /// scaling to stay coherent past its training window).
    pub ctx_size: u32,
    /// Prefill chunk size in tokens (how many prompt tokens are forwarded per
    /// batched prefill call). `0` = **AUTO** (the default): on the device-resident
    /// CUDA prefill path the engine sizes the chunk up to the measured sweet spot
    /// (2048) subject to a free-VRAM budget — a larger chunk amortizes the prefill
    /// GEMM's weight re-reads (~1.13x prefill @2048 on Ampere) — and falls back to
    /// 512 on the host path. Any non-zero value pins the chunk explicitly (honored
    /// as-is; the autotuner's batch-size sweep can also bank a winner).
    pub batch_size: u32,
    pub threads: u32,
    pub flash_attention: bool,
    /// KV-length threshold below which the engine prefers the
    /// standard (3-pass) attention path over flash-decode. Flash has
    /// higher startup cost (online-softmax state init) and only wins
    /// once `kv_len` is large enough that the memory + cache behavior
    /// dominate. Default `256` — measured break-even on AVX-2 x86;
    /// raise on ARM / non-AVX-2 hosts where flash is still scalar.
    ///
    /// Honored alongside the `RUSTLLAMA_FLASH_KV_LEN_MIN` env var the
    /// engine already reads. When both are set, the env var wins
    /// (deliberate: lets the tuner sweep without rewriting config).
    #[serde(default = "default_flash_attention_kv_min")]
    pub flash_attention_kv_min: u32,
    /// GPU indices (in the stable RustLlama enumeration order shown in
    /// the GUI/CLI) to ignore entirely — excluded from the status bar and
    /// skipped for compute dispatch. Lets you pin work to a specific card
    /// on a multi-GPU box (e.g. `[0]` to ignore GPU 0). Empty = use all.
    /// Also settable via `RUSTLLAMA_DISABLED_GPUS` (comma-separated).
    #[serde(default)]
    pub disabled_gpus: Vec<u32>,
    /// Whether the CPU is used as a compute tier at all. `true` (the
    /// default) makes the CPU a first-class EQUAL tier that runs weights
    /// SECONDARY to the GPU — the VRAM-fit planner puts as many layers on
    /// the GPU as fit and spills the remainder onto the CPU/RAM tier.
    ///
    /// `false` ⇒ **GPU-only placement**: no weight layer is placed on the
    /// CPU. If the model + KV cache don't fit in GPU memory the load
    /// **fails with a clear error** instead of silently spilling to the
    /// CPU. (A minimal CPU thread pool is still created for non-weight
    /// host-side ops — tokenization, sampling scratch — it just holds no
    /// model weights.) Also settable via `RUSTLLAMA_CPU_ENABLED=0` and the
    /// `serve --no-cpu` flag.
    #[serde(default = "default_true")]
    pub cpu_enabled: bool,
    /// Whether the GPU is used as a compute/residency tier at all. `true`
    /// (the default) makes every ENABLED GPU a first-class tier the heat
    /// planner places hot weights on. The symmetric mirror of
    /// [`Self::cpu_enabled`]:
    ///
    /// `false` ⇒ **CPU-only placement**: no GPU tier is offered to the
    /// planner, so all weights live on the CPU/RAM tier (equivalent to
    /// forcing `n_gpu_layers = 0`), regardless of any GPU present. Use it
    /// to benchmark the pure-CPU path or to sideline a flaky GPU without
    /// editing the disable-list.
    ///
    /// Setting BOTH `cpu_enabled = false` and `gpu_enabled = false` is a
    /// validation error (there would be no compute tier). Also settable
    /// via `RUSTLLAMA_GPU_ENABLED=0` and the `serve --no-gpu` flag.
    #[serde(default = "default_true")]
    pub gpu_enabled: bool,
    /// Logical-processor indices (0-based, in OS enumeration order —
    /// P/E-core-aware on hybrid Intel parts) to EXCLUDE from the CPU
    /// compute pool. The rayon worker pool is sized to the enabled set
    /// (all logical procs minus this list, further capped by `threads`
    /// when non-zero) and each worker is pinned to a specific enabled
    /// logical processor via OS thread-affinity — so disabled cores run
    /// no kernel work. Empty (the default) = use every logical processor
    /// with no affinity pinning (preserves the historical pool behavior).
    /// Mirrors `disabled_gpus`. Also settable via `RUSTLLAMA_DISABLED_CPUS`
    /// (comma-separated) and the `serve --disabled-cpus <CSV>` flag.
    #[serde(default)]
    pub disabled_cpus: Vec<u32>,
    /// NUMA-aware CPU placement (F11). `false` (the default) keeps the single
    /// global rayon pool — **byte-identical** to the historical behavior. When
    /// `true` AND the host has >= 2 NUMA nodes, the rayon workers are pinned
    /// node-grouped so consecutive workers share a node and touch node-local
    /// memory (and the node-local slab allocator becomes available to the
    /// weight/KV loaders). On a single-node host (every laptop/desktop, incl.
    /// this dev box) the flag is inert — detection reports one node and the pool
    /// install is unchanged. Also settable via `RUSTLLAMA_NUMA_AWARE=1`.
    #[serde(default)]
    pub numa_aware: bool,
    /// NPU indices (0-based, in the NPU enumeration order) to ignore entirely —
    /// excluded from placement + the device inventory, the NPU analog of
    /// `disabled_gpus`. Empty (the default) = use every enumerated NPU. Also
    /// settable via `RUSTLLAMA_DISABLED_NPUS` (comma-separated).
    #[serde(default)]
    pub disabled_npus: Vec<u32>,
    /// Whether enumerated NPUs are offered to the heterogeneous scheduler as a
    /// compute tier (between GPU/Metal and CPU in the default priority order).
    /// `true` (the default) uses any available NPU; `false` sidelines all NPUs
    /// without editing the disable-list. Inert when no NPU is present or no
    /// `npu-*` backend is built. Also settable via `RUSTLLAMA_NPU_ENABLED=0`.
    #[serde(default = "default_true")]
    pub npu_enabled: bool,
    /// VRAM-only weight residency. `false` (the default) keeps the normal
    /// RAM/mmap + USM residency path. `true` forbids host-RAM weight
    /// residency and mmap: weights must live in **dedicated** GPU VRAM
    /// (device-local USM). If the weights don't fit dedicated VRAM the
    /// load **fails with a clear error**.
    ///
    /// DEGENERATE on **unified-memory** GPUs (integrated parts such as the
    /// Iris Xe, whose "VRAM" is a shared-LPDDR aperture with zero *separate*
    /// dedicated VRAM): there is no distinct device memory to pin weights
    /// into, so `vram_only` is treated as a **no-op and a warning is
    /// emitted**, and the load proceeds on the normal path. Also settable
    /// via `RUSTLLAMA_VRAM_ONLY=1` and the `serve --vram-only` flag.
    #[serde(default)]
    pub vram_only: bool,
    /// TP-5 — multi-GPU execution mode across ≥2 usable GPUs. Fail-closed and
    /// INERT on a single-GPU box regardless of value. Accepted values:
    /// - unset / `None` (the default) — **auto**: the tensor-parallel dispatch
    ///   (column/row-parallel matvec + head-parallel attention) engages
    ///   automatically where its on-device self-checks pass; no pipeline split.
    /// - `"off"` — disable all cross-GPU work (every tensor on one device).
    /// - `"pp"` — **pipeline** parallelism: split the layers into contiguous
    ///   per-GPU stages to run a model larger than one GPU's VRAM (capacity).
    /// - `"tp"` — **tensor** parallelism (same as auto today; explicit opt-in).
    /// - `"cp"` — **context** parallelism: replicate the weights on every GPU and
    ///   split the KV cache along POSITION (device d holds ctx/N of the sequence),
    ///   combining per-device attention partials with the online-softmax merge.
    ///   The axis for a context longer than one GPU can hold; trades weight memory
    ///   for KV capacity, so it wins over `pp` only when weights are small vs the KV.
    /// - `"ep"` — **expert** parallelism (MoE only): split the routed experts across
    ///   the GPUs (device d owns experts `[d*E/N, (d+1)*E/N)`), dispatching each
    ///   token's picks to their owner and summing the partials. Splits the expert
    ///   weight memory so a MoE whose experts exceed one GPU runs across N.
    ///
    /// The `RUSTLLAMA_MULTI_GPU` env var OVERRIDES this at read time.
    /// WRITE-BLIND: the real cross-GPU execution is validated on 2+ GPU hardware;
    /// the measured PP-vs-TP auto-selection is deferred to that hardware.
    #[serde(default)]
    pub multi_gpu: Option<String>,
    pub placement: PlacementConfig,
    /// Reuse the previous generation's KV cache when the new prompt shares
    /// a prefix with the previous one. Huge speedup for chat / coding-tool
    /// flows that resend long system prompts each turn. Default: true.
    pub prefix_cache: bool,
    /// How many cross-request KV snapshots to retain. Each snapshot is
    /// sized to the conversation it covers (not `ctx_size`), so memory
    /// scales with how many distinct prompt prefixes you keep warm.
    /// 0 disables the multi-snapshot pool — the engine still does single-
    /// snapshot LCP against the most recent request via `last_ids`.
    /// Default: 4 (≈ "two concurrent threads + scratch generation").
    pub prefix_cache_max_snapshots: u32,
    /// Dtype of the KV cache. `"tq4"` is the workspace default —
    /// `"q8_0"` quantizes each K/V row to 8 bits + a per-row f32 scale,
    /// cutting KV memory to ~26% of F32 at the cost of inline dequant
    /// in the attention loop. Drop-in: same forward semantics, just
    /// smaller. Greedy parity with F32 is asserted by the engine's
    /// integration test suite, and the kernel layer ships scalar /
    /// AVX2 / AVX-512 attention paths that all round-trip identically.
    ///
    /// Sample `config.toml` snippet:
    ///
    /// ```toml
    /// [inference]
    /// ctx_size = 32768       # fits ~4x more context in the same RAM at q8_0
    /// kv_dtype = "q8_0"
    /// ```
    ///
    /// Hot-load via the server endpoint:
    ///
    /// ```text
    /// POST /v1/internal/models/load
    /// { "model_id": "qwen2.5-coder-7b", "kv_dtype": "q8_0" }
    /// ```
    pub kv_dtype: String,
    /// Optional explicit KV-cache dtype override. When unset (the
    /// default), the engine uses [`Self::kv_dtype`] for the KV cache.
    /// When set, this overrides it — the engine couples K and V into a
    /// single `KvLayer` variant per dtype, so this one dtype is what
    /// reaches the attention kernels for both K and V.
    ///
    /// Per-side K/V storage (a distinct `v_dtype`) is a follow-up; until
    /// it lands there is only this one effective KV dtype, so there is no
    /// separate V setting to honor — `v_dtype` was removed rather than
    /// kept as a silent no-op.
    #[serde(default)]
    pub k_dtype: Option<String>,
    /// Optional K-cache mean-centering bias sidecar (GGUF, fork
    /// `kv_bar` format — see `rustllama-models::kv_bias`). When unset,
    /// the engine auto-discovers `<model stem>.kvbias.gguf` next to
    /// the model file. Applied only for quantized (q4_0) KV caches;
    /// exactly softmax-invariant. Disable at runtime with
    /// `RUSTLLAMA_KV_BIAS=0`.
    #[serde(default)]
    pub kv_bias_path: Option<String>,
    /// Cap on complete tool-call bodies the streaming grammar will
    /// accept per response. `0` disables the cap. Defaults to `8` —
    /// covers "agent picks a tool, sees the result, picks another"
    /// patterns with a couple of corrective retries. Set lower for
    /// strict single-shot tool use, higher for chains that legitimately
    /// need many calls.
    pub max_tool_iterations: u32,
    /// Keep quantized weights in their raw GGUF block form even when
    /// a tensor would fit in L3 cache after dequant-to-F16. Trades a
    /// small matvec speed-up on small tensors (attn_k / attn_v on
    /// smaller models) for **lower RAM usage** — typically saves
    /// 1-3 GB on a 7B-24B model. Recommended on hosts with <= 16 GB
    /// RAM running quantized models that approach the memory budget.
    /// Default: `false` (favor speed).
    pub keep_quant_raw: bool,
    /// KV-cache memory layout.
    ///
    /// - `"contiguous"` (default) — per-request `[n_kv_heads,
    ///   max_ctx, head_dim]` slab per layer. Simple, fast, but pins
    ///   `max_ctx`-sized memory per request regardless of how long
    ///   the conversation actually runs.
    /// - `"paged"` — fixed-size pages (default 16 tokens) allocated
    ///   from a shared pool. Each request holds a list of pages
    ///   and grows its allocation as the conversation extends. Same
    ///   forward-pass semantics (the engine gathers paged data
    ///   back into the slab shape the existing attention kernels
    ///   expect); the win is memory efficiency for short
    ///   conversations and the foundation for continuous
    ///   batching's shared KV pool.
    ///
    /// **Status (v1):** the config field accepts both values; the
    /// model's `forward_*_paged_f32` paths are bit-identical to
    /// the contiguous path for F32 KV. Engine consumption (single-
    /// slot generate loop dispatch) lands in 3.6d. Multi-slot
    /// continuous batching that actually benefits from paged
    /// storage lands in 3.7. Until then, `"paged"` runs the same
    /// single-request flow as `"contiguous"` — just routed through
    /// the page indirection so the wiring is exercised in real
    /// workloads before multi-slot demand on it.
    ///
    /// Sample `config.toml` snippet:
    ///
    /// ```toml
    /// [inference]
    /// kv_cache_layout = "paged"
    /// ```
    #[serde(default = "default_kv_cache_layout")]
    pub kv_cache_layout: String,
    /// Paged-KV page size in tokens. Ignored when
    /// `kv_cache_layout = "contiguous"`. Smaller pages reduce
    /// fragmentation on short conversations; larger pages improve
    /// SLM-tile efficiency in the GPU attention kernel. The vLLM-
    /// convention default of 16 is a reasonable starting point;
    /// `rustllama tune --kv-page-size` sweeps `{8, 16, 32, 64}` and
    /// caches the winner. `0` falls back to the built-in default
    /// inside `KvBackend::from_inference_config_with_page_size`.
    #[serde(default = "default_kv_page_size")]
    pub kv_page_size: u32,
    /// Enable n-gram (prompt-lookup) speculative decoding for text
    /// generation. Default `false`. When `true`, the engine drafts
    /// tokens by matching the trailing n-gram against earlier history
    /// and verifies them in one batched target forward per round — a
    /// pure win on repetitive / code-like output, with no second model.
    ///
    /// CAVEAT: the speculative verify samples from the target's raw
    /// softmax, so per-request `temperature` / `top_k` / `top_p` are not
    /// applied on this path (grammar-constrained requests automatically
    /// fall back to the classic sampler). Use when throughput on
    /// repetitive output matters more than exact sampling-temperature
    /// fidelity; a shared speculation-temperature knob is a follow-up.
    #[serde(default)]
    pub speculative_ngram: bool,
    /// MTP / NextN self-speculative decoding for hybrid models that
    /// carry a NextN head (`qwen35moe`-family `blk.{N}.nextn.*`).
    /// Default `false`. When `true`, grammar-free requests on a hybrid
    /// model with a NextN head route through the MTP driver: each main
    /// forward also runs the cheap NextN head to draft the +2 token,
    /// which the next forward verifies (accept commits 2 tokens per
    /// round, reject falls back to 1). Silently ignored on models
    /// without a NextN head (falls back to classic decode). Takes
    /// precedence over `speculative_ngram` when both are set. Same
    /// raw-softmax sampling caveat as the other speculative paths.
    #[serde(default)]
    pub speculative_mtp: bool,
    /// Tree-structured MTP speculation (Feature 4). Default `false`. When `true`
    /// on a model carrying MTP/NextN heads, each round builds a DRAFT TREE from
    /// the heads' top-k candidates, verifies the whole tree in ONE forward (each
    /// node attends only its ancestors), and commits the single best accepted
    /// root→leaf path — a branching generalization of `speculative_mtp` that can
    /// accept more tokens per round. Non-hybrid contiguous-f32 path only;
    /// silently falls back to classic decode otherwise. Takes precedence over
    /// `speculative_mtp` / `speculative_ngram`. Same raw-softmax caveat.
    #[serde(default)]
    pub speculative_tree: bool,
    /// Per-depth branching widths for `speculative_tree` (tree node count =
    /// their sum). Default `[2, 2, 2, 2]` (a depth-4 tree, 8 nodes). Width 1 at a
    /// depth disables branching there; all-ones reduces to linear MTP spec.
    #[serde(default = "default_speculative_tree_widths")]
    pub speculative_tree_widths: Vec<u32>,
    /// Use the chunked-parallel SSM prefill scan for hybrid (DeltaNet)
    /// models. Autotuner-selected; promoted to RUSTLLAMA_SSM_PREFILL_CHUNKED
    /// at serve load. Default false.
    #[serde(default)]
    pub ssm_prefill_chunked: bool,
    /// Trailing-token match window for the n-gram drafter. Default 3 —
    /// good for code without ballooning lookup cost. Ignored when
    /// `speculative_ngram = false`.
    #[serde(default = "default_ngram_n_match")]
    pub ngram_n_match: u32,
    /// Max tokens the n-gram drafter proposes per round. Default 4.
    /// Higher = bigger win on a successful speculation, more wasted
    /// verify compute on a miss. Ignored when `speculative_ngram = false`.
    #[serde(default = "default_ngram_n_draft")]
    pub ngram_n_draft: u32,
    /// T5e — SuffixDecoding (longest-suffix-match) speculative decoding.
    /// Default `false`. Head-free like `speculative_ngram`, but matches the
    /// LONGEST recurring suffix of the history (not a fixed window), so it
    /// drafts deeper on agentic / repetitive output. Takes precedence over
    /// `speculative_ngram` when both are set. Same raw-softmax caveat.
    #[serde(default)]
    pub speculative_suffix: bool,
    /// Shortest trailing-suffix match length for `speculative_suffix`.
    /// Default 2. Ignored when `speculative_suffix = false`.
    #[serde(default = "default_suffix_n_min_match")]
    pub suffix_n_min_match: u32,
    /// Max tokens the suffix drafter proposes per round. Default 8. Ignored
    /// when `speculative_suffix = false`.
    #[serde(default = "default_suffix_n_draft")]
    pub suffix_n_draft: u32,
    /// Longest trailing suffix the suffix drafter searches for; bounds the
    /// match-scan cost. Default 64. Ignored when `speculative_suffix = false`.
    #[serde(default = "default_suffix_max_match")]
    pub suffix_max_match: u32,
    /// T5d — self-speculative / early-exit decoding. Default `false`. When `true`
    /// (and the model is plain dense — not hybrid/MLA/SSM), grammar-free requests
    /// draft with the model's own first `self_exit_layer` layers and verify at
    /// full depth: head-free, no second model, byte-identical output (lossless).
    /// Takes precedence over lookahead / suffix / n-gram when set.
    #[serde(default)]
    pub speculative_self: bool,
    /// Layer to exit at for the self-speculation DRAFT forward. `0` (default) =
    /// AUTO = half the model's depth. Ignored when `speculative_self = false`.
    #[serde(default = "default_self_exit_layer")]
    pub self_exit_layer: u32,
    /// Max draft tokens the self-speculation drafter proposes per round. Default
    /// 4. Ignored when `speculative_self = false`.
    #[serde(default = "default_self_n_draft")]
    pub self_n_draft: u32,
    /// F10 — lookahead / Jacobi decoding. Default `false`. When `true`,
    /// grammar-free requests route through the lookahead (n-gram-pool)
    /// speculative driver: an n-gram pool harvested from the realized
    /// history is walked for a Jacobi window of guess tokens, verified in
    /// one batched forward per round via the SAME accept/reject the n-gram
    /// path uses (so greedy output is token-for-token identical to classic
    /// greedy). The chained pool-walk reaches deeper than the single-match
    /// n-gram drafter on loops / structured output. Takes precedence over
    /// `speculative_ngram` (`… > MTP > lookahead > n-gram`); the spec
    /// autotune can pick among them per model. Same raw-softmax caveat.
    #[serde(default)]
    pub speculative_lookahead: bool,
    /// N-gram order of the lookahead pool (keys on the trailing
    /// `lookahead_ngram - 1` tokens). Default 3. Ignored when
    /// `speculative_lookahead = false`.
    #[serde(default = "default_lookahead_ngram")]
    pub lookahead_ngram: u32,
    /// Jacobi window: max guess tokens the lookahead drafter proposes per
    /// round. Default 5. Ignored when `speculative_lookahead = false`.
    #[serde(default = "default_lookahead_window")]
    pub lookahead_window: u32,
    /// Optional draft model GGUF for two-model speculative decoding.
    /// The draft must share the target's tokenizer EXACTLY (vocab
    /// size + special ids — verified at load, refused otherwise).
    /// When set, grammar-free requests draft `speculative_draft_k`
    /// tokens on the small model and verify them in one batched
    /// forward on the target; takes precedence over
    /// `speculative_ngram`. Same raw-softmax sampling caveat as the
    /// n-gram path.
    #[serde(default)]
    pub speculative_draft_path: Option<String>,
    /// Candidates per speculative round for the draft-model path.
    /// Default 8. Ignored when `speculative_draft_path` is unset.
    #[serde(default = "default_speculative_draft_k")]
    pub speculative_draft_k: u32,
    /// Path to an external GGUF containing NextN/MTP draft head tensors
    /// (`blk.{N}.nextn.*`). When set on a hybrid model, loads the head
    /// separately and attaches it for MTP speculation. Takes precedence
    /// over in-model NextN heads if present. Useful for draft models
    /// like DevParker's that ship only the head tensors without full
    /// SSM/attention blocks.
    #[serde(default)]
    pub nextn_head_path: Option<String>,
    /// External PLE (Per-Layer Embedding) GGUF path. When set, loads the
    /// `per_layer_token_embd.weight` tensor from this separate file instead
    /// of requiring it in the main model GGUF. Useful for models like Strata's
    /// Compact Qwen4 that ship PLE separately (11+ GB table). Takes precedence
    /// over in-model PLE if present.
    #[serde(default)]
    pub ple_path: Option<String>,
    /// MoE expert-pin cache budget in MB. `0` (default) disables the
    /// cache. When set on a MoE model, the engine VirtualLocks the
    /// observed-hot routed experts' weight pages in RAM (LRU-evicting
    /// cold ones over budget), learns routing frequencies across
    /// sessions via a `<gguf>.rlusage` sidecar, pre-pins the learned
    /// hottest experts at load, and prefetches upcoming experts on a
    /// readahead thread. The big lever for MoE models that exceed —
    /// or crowd — physical RAM: ~20% of experts serve ~80% of tokens,
    /// and the OS pager doesn't know which. Requires file-backed
    /// (zero-copy) expert weights; the engine auto-enables zero-copy
    /// when this is set. Promoted to `RUSTLLAMA_MOE_EXPERT_CACHE_MB`
    /// at startup (a user-set env var wins).
    #[serde(default)]
    pub moe_expert_cache_mb: u64,
    /// Borrow raw quantized weights directly from the GGUF mmap
    /// instead of copying to owned heap (clean file-backed pages —
    /// never hit the pagefile; the model is ready in a fraction of
    /// the time and its weights are not a second, private copy of
    /// the file). Required by the expert-pin cache (auto-enabled
    /// when `moe_expert_cache_mb > 0`). Unset = AUTO: on when a CUDA
    /// GPU will hold the weights (the host copy is then only an
    /// upload source) and on every Linux host (its CPU decodes 7-12%
    /// faster from the 2 MiB-advised mapping than from a copy); off on
    /// other CPU-only hosts unless the copy would not fit in free RAM.
    /// `true` / `false` force it; `RUSTLLAMA_ZEROCOPY_WEIGHTS` (env) wins.
    #[serde(default)]
    pub zerocopy_weights: Option<bool>,
    /// VirtualLock hot weight tiers into RAM: `"0"`/empty = off
    /// (default), `"auto"` = lock the Tier-0 always-hot set within
    /// available RAM, or a number = MB budget. Promoted to
    /// `RUSTLLAMA_LOCK_RAM_MB` at startup (a user-set env var wins).
    #[serde(default = "default_lock_ram_mb")]
    pub lock_ram_mb: String,
    /// Batched chunk prefill: forward each prefill chunk through the
    /// multi-query flash-prefill kernels (one attention call per
    /// layer per chunk) instead of a serial `forward_one` per token.
    /// Applies to non-hybrid models on the contiguous KV backend, all
    /// KV dtypes. Bit-identical to the serial path up to fp reduction
    /// order (pinned by the model crate's parity tests). Promoted to
    /// `RUSTLLAMA_PREFILL_BATCHED` at startup (a user-set env var
    /// wins — set it to `0` to force the serial per-token loop).
    /// Default `true`: a large prefill speedup on long prompts, with
    /// prefill cancellation granularity becoming the chunk instead of
    /// the token.
    #[serde(default = "default_true")]
    pub prefill_batched: bool,
    /// Chunked prefill for **hybrid** (DeltaNet + MoE) models:
    /// grouped-expert MoE execution — each selected expert's weights
    /// are read once per chunk instead of once per token — plus
    /// layer-ahead expert-pool readahead. The dominant prefill win on
    /// qwen35moe-family models. Default `false` for one release:
    /// numerically it matches the serial path up to fp-association
    /// order, but this family's output quality has been sensitive, so
    /// flip it on after an A/B against `false` on your model (same
    /// prompt, compare coherence). Promoted to
    /// `RUSTLLAMA_PREFILL_BATCHED_HYBRID` at startup (a user-set env
    /// var wins).
    #[serde(default = "default_prefill_batched_hybrid")]
    pub prefill_batched_hybrid: bool,
    /// Warm-restart KV persistence (roadmap Phase 5, Colibrì-style):
    /// cap in MB for the `<gguf>.rlkv` sidecar the engine writes at
    /// graceful shutdown and reloads at start — a restarted server's
    /// first request whose prompt extends a persisted conversation
    /// skips re-prefill entirely. `0` (default) disables. v1 persists
    /// contiguous F32 KV only (the hybrid/qwen35moe configuration;
    /// hybrid entries carry their DeltaNet anchor state too). A hard
    /// kill loses the session — the write happens on drop. Promoted
    /// to `RUSTLLAMA_KV_PERSIST_MB` at startup (a user-set env var
    /// wins).
    #[serde(default)]
    pub kv_persist_mb: u64,
    /// F12 — periodic KV-checkpoint cadence (seconds). `0` (default) keeps the
    /// historical behavior: the `<gguf>.rlkv` sidecar is written only on
    /// graceful shutdown (so a `kill -9` loses the whole session). A non-zero
    /// value makes the engine ALSO re-write the sidecar at request boundaries
    /// once this many seconds have elapsed since the last write, so a hard kill
    /// mid-session loses at most the last interval instead of the whole
    /// conversation. No effect unless `kv_persist_mb > 0`. Promoted to
    /// `RUSTLLAMA_KV_PERSIST_INTERVAL_SECS` at startup (a user-set env var wins).
    #[serde(default)]
    pub kv_persist_interval_secs: u64,
    /// CacheBlend — vLLM-style NON-prefix KV reuse for RAG. The fraction of
    /// retrieved-chunk tokens to recompute when blending cached chunk KV into a
    /// new context (`0.0`, default, disables CacheBlend → normal prefill). A
    /// small ratio (`~0.15`) recovers most cross-chunk attention by recomputing
    /// only the highest-deviation tokens; `1.0` recomputes everything (== a full
    /// prefill). This is the **manual fallback**: `tune --cacheblend` measures
    /// the smallest coherence-preserving ratio per model and, when
    /// `[tuning].auto_apply_cacheblend` is on, that tuned winner overrides this
    /// value. Quality-sensitive, so off by default until tuned. No env var — the
    /// chunk-KV cache + the LMCache cold/disk tiers auto-size from free RAM.
    #[serde(default)]
    pub cacheblend_recompute_ratio: f32,
    /// Continuous-batching token budget per driver tick for the fused-decode
    /// **paged** serving engine (`[server].fused_decode`). **Default `2048`**
    /// (P9): the ragged driver chunks a long prompt's prefill to this many
    /// tokens per tick, so one slot's big prompt no longer monopolizes the
    /// driver and the other slots keep decoding (TTFT fairness). `0` = unbounded
    /// — the whole prompt prefills in ONE ragged tick (the pre-P9 behavior).
    ///
    /// The ragged forward is output-identical (up to fp reduction order) to
    /// running those prefills and decodes separately — pinned by the
    /// engine/model-crate parity tests, so the chunking changes no token, only
    /// scheduling fairness. Paged-only + F32-only; a non-paged or quant-KV
    /// config takes the existing path regardless.
    ///
    /// BACKS the `RUSTLLAMA_MAX_BATCHED_TOKENS` env var (which the paged driver
    /// also reads): the env wins when set, matching the repo's env-over-config
    /// tiering. Named after vLLM's `max_num_batched_tokens`.
    #[serde(default = "default_max_num_batched_tokens")]
    pub max_num_batched_tokens: u32,
    /// Memory-budget mode: `"manual"` (default) keeps the explicit
    /// knobs (`moe_expert_cache_mb`, `lock_ram_mb`) authoritative;
    /// `"auto"` derives the expert-cache budget at engine load from
    /// measured available RAM minus an honest projection of the KV
    /// cache, recurrent state, forward scratch, and an OS reserve —
    /// so cache budgets never jointly overcommit the box. In auto
    /// mode a non-zero `moe_expert_cache_mb` acts as a *cap* on the
    /// computed budget. Promoted to `RUSTLLAMA_MEMORY_BUDGET` at
    /// startup (a user-set env var wins).
    #[serde(default = "default_memory_budget")]
    pub memory_budget: String,
    /// P16: paged-KV sliding-window eviction. `0` (default) = off — the paged
    /// cache is the unbounded cache, byte-identical. A positive value keeps only
    /// the most recent N token positions on the single-owner decode path and
    /// frees pages that fall out of the window (long-context memory relief).
    /// Backs `RUSTLLAMA_KV_SLIDING_WINDOW` (env wins). Pairs with
    /// `kv_heavy_hitter` (which, when set, bounds its recent-window `keep` to
    /// this value). NB: this is the EXISTING global evictor given a config key;
    /// the per-layer SWA ring (Gemma2-style alternating layers) is a separate
    /// later item.
    #[serde(default)]
    pub kv_sliding_window: u32,
    /// P16: paged-KV "heavy hitter" (StreamingLLM recency + attention-sink)
    /// eviction. `0` (default) = off. A positive value keeps the `keep` most-
    /// recent positions PLUS `kv_heavy_sink` leading sink positions; takes
    /// precedence over `kv_sliding_window` when both are set. Backs
    /// `RUSTLLAMA_KV_HEAVY_HITTER` (env wins).
    #[serde(default)]
    pub kv_heavy_hitter: u32,
    /// P16: number of leading "attention sink" positions retained by
    /// `kv_heavy_hitter` (StreamingLLM's finding is ~4; page-aligned up at
    /// engage time). Only consulted when `kv_heavy_hitter > 0`. Backs
    /// `RUSTLLAMA_KV_HEAVY_SINK` (env wins). Default 4.
    #[serde(default = "default_kv_heavy_sink")]
    pub kv_heavy_sink: u32,
    /// P16: VirtualLock SYCL USM-shared allocations into the working set so the
    /// OS can't page them to the pagefile (USM-shared is host RAM on an iGPU).
    /// `false` (default) = off, byte-identical. Windows-only effect. Backs
    /// `RUSTLLAMA_LOCK_USM` (env wins).
    #[serde(default)]
    pub lock_usm: bool,
    /// P16: cap (MB) on total pinned USM bytes across the process when
    /// `lock_usm` is on. Default 1024. Backs `RUSTLLAMA_LOCK_USM_MB` (env wins).
    #[serde(default = "default_lock_usm_mb")]
    pub lock_usm_mb: u64,
    /// P1: generate PAST `ctx_size` instead of hard-stopping. When `true`,
    /// hitting the context limit mid-generation keeps the first
    /// `context_shift_keep` positions, drops the next chunk, and re-RoPE's the
    /// retained K down to stay contiguous (llama.cpp-style `--keep` + KV shift),
    /// then continues. `false` (default) keeps the historic `PromptTooLong` /
    /// stop behavior byte-identical. Contiguous F32 KV + un-scaled NeoX RoPE
    /// only (other layouts fall back to the hard-stop). Backs
    /// `RUSTLLAMA_CONTEXT_SHIFT` (env wins).
    #[serde(default)]
    pub context_shift: bool,
    /// P1: number of leading positions (the BOS/system prefix) retained across
    /// a context shift. Only consulted when `context_shift` is on. Default 4.
    /// Backs `RUSTLLAMA_CONTEXT_SHIFT_KEEP` (env wins).
    #[serde(default = "default_context_shift_keep")]
    pub context_shift_keep: u32,
}

fn default_kv_heavy_sink() -> u32 {
    4
}

fn default_context_shift_keep() -> u32 {
    4
}

/// P9: default continuous-batching per-tick prefill budget (tokens). A
/// positive value chunks a long prompt's prefill across driver ticks for
/// TTFT fairness; `0` is unbounded (whole prompt in one tick). Output is
/// identical either way — only scheduling differs.
fn default_max_num_batched_tokens() -> u32 {
    2048
}

fn default_lock_usm_mb() -> u64 {
    1024
}

fn default_memory_budget() -> String {
    "manual".to_string()
}

fn default_true() -> bool {
    true
}

/// Sentinel value for [`InferenceConfig::n_gpu_layers`] meaning "AUTO" —
/// placement is decided by the autotune + heat planner rather than pinned
/// to a fixed layer count. Historically the default ("all layers"); any
/// other configured value is treated as an explicit user override.
pub const N_GPU_LAYERS_AUTO: u32 = 999;

/// Sentinel [`InferenceConfig::ctx_size`] value meaning **AUTO**: derive the
/// context window from the model's trained `context_length` at load (capped to
/// a sane ceiling by the engine). The zero-config default — see the
/// [`InferenceConfig::ctx_size`] field doc.
pub const CTX_SIZE_AUTO: u32 = 0;

impl InferenceConfig {
    /// The explicit `n_gpu_layers` override, or `None` when the value is
    /// the [`N_GPU_LAYERS_AUTO`] sentinel (⇒ let the autotune + heat
    /// planner decide placement). `Some(n)` pins exactly `n` layers to the
    /// GPU, bypassing the auto plan.
    pub fn n_gpu_layers_override(&self) -> Option<u32> {
        if self.n_gpu_layers == N_GPU_LAYERS_AUTO {
            None
        } else {
            Some(self.n_gpu_layers)
        }
    }
}

fn default_prefill_batched_hybrid() -> bool {
    // Best-settings default: identity-verified on both hybrid archs,
    // ~1.5×+ prefill, no-op on non-hybrid. See the field doc.
    true
}

fn default_lock_ram_mb() -> String {
    // "auto" sizes + VirtualLocks the hot weight tier into RAM so
    // decode doesn't re-fault weight pages under memory pressure
    // (the thrash mode). Fail-soft: a failed lock just logs and
    // continues, so this is a safe universal default (best-settings
    // bake-in). Set "0" to disable, or an explicit MB cap.
    "auto".to_string()
}

fn default_kv_cache_layout() -> String {
    "contiguous".to_string()
}

fn default_flash_attention_kv_min() -> u32 {
    256
}

fn default_kv_page_size() -> u32 {
    16
}

fn default_ngram_n_match() -> u32 {
    3
}

fn default_speculative_draft_k() -> u32 {
    8
}

fn default_speculative_tree_widths() -> Vec<u32> {
    vec![2, 2, 2, 2]
}

fn default_suffix_n_min_match() -> u32 {
    2
}

fn default_suffix_n_draft() -> u32 {
    8
}

fn default_suffix_max_match() -> u32 {
    64
}

fn default_self_exit_layer() -> u32 {
    0
}

fn default_self_n_draft() -> u32 {
    4
}

fn default_ngram_n_draft() -> u32 {
    4
}

fn default_lookahead_ngram() -> u32 {
    3
}

fn default_lookahead_window() -> u32 {
    5
}

impl InferenceConfig {
    /// Resolve the effective KV-cache dtype string. `k_dtype` overrides
    /// `kv_dtype` when explicitly set; otherwise falls back to `kv_dtype`.
    /// The engine couples K and V into one `KvLayer` per dtype, so this
    /// single dtype reaches the kernels for both. The returned string is
    /// still a raw config string — callers parse it via
    /// `rustllama_engine::KvDtype::parse`.
    pub fn resolved_kv_dtype(&self) -> &str {
        self.k_dtype.as_deref().unwrap_or(self.kv_dtype.as_str())
    }
}

/// Coherence guardrail for the KV-cache dtype (productionization 1d).
///
/// Aggressive quantized KV caches (`q4_0`, `tq1`/`tq2`/`tq4`/`tq8`,
/// `nvfp4`) drift into gibberish on models NOT calibrated for them —
/// they assume the whitening + mean-centering-bias calibration tuned
/// for Bonsai's head_dim 256. On e.g. Qwen 2.5 (head_dim 128 GQA) a
/// 4-bit KV degrades to nonsense within a few dozen tokens
/// (root-caused 2026-09-20). This picks the SAFE effective dtype so a
/// mis-set config auto-adjusts instead of silently producing garbage.
///
/// Returns `(effective_dtype, Option<warning>)`:
/// - `f32` / `q8_0` (universally coherent) → returned unchanged.
/// - an aggressive quant that is VALIDATED → returned unchanged.
///   Validated means either `force` is set (env
///   `RUSTLLAMA_FORCE_QUANT_KV=1` / an explicit "I checked this" opt-in)
///   or a `<model_stem>.kvbias.gguf` calibration sidecar sits beside
///   the model (the Bonsai case — that sidecar is exactly the
///   calibration that makes 4-bit KV coherent).
/// - an aggressive quant that is NOT validated → downgraded to `f32`
///   with a warning string describing why.
pub fn coherence_safe_kv_dtype(
    requested: &str,
    model_path: &std::path::Path,
    force: bool,
) -> (String, Option<String>) {
    let r = requested.trim().to_ascii_lowercase();
    // Universally coherent: exact F32, half floats (f16/bf16 — near-
    // lossless, 10-/7-bit mantissa, no per-model calibration), or 8-bit
    // (negligible drift) — q8_0 and MXFP8 (E4M3 8-bit + per-32 E8M0
    // scale) are both ~8-bit. mxfp4/mxfp6 stay aggressive.
    if r == "f32" || r == "f16" || r == "bf16" || r == "q8_0" || r == "mxfp8" {
        return (requested.to_string(), None);
    }
    if force {
        return (requested.to_string(), None);
    }
    // Validated when the model ships a KV mean-centering-bias sidecar
    // (`<stem>.kvbias.gguf`) — the calibration that makes quant KV
    // coherent for that specific model.
    let sidecar = model_path.with_extension("kvbias.gguf");
    if sidecar.is_file() {
        return (requested.to_string(), None);
    }
    (
        "f32".to_string(),
        Some(format!(
            "KV dtype '{requested}' is an aggressive quantized cache not validated for this model \
             (no '{}' calibration sidecar); it can produce incoherent output on uncalibrated \
             models. Auto-using f32 for coherence. Set RUSTLLAMA_FORCE_QUANT_KV=1 to override if \
             you have verified this model.",
            sidecar
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        )),
    )
}

/// True when the user explicitly opted into unvalidated quantized KV
/// via `RUSTLLAMA_FORCE_QUANT_KV`.
pub fn force_quant_kv_from_env() -> bool {
    std::env::var("RUSTLLAMA_FORCE_QUANT_KV")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

#[cfg(test)]
mod kv_guardrail_tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn f32_and_q8_0_always_pass() {
        let p = Path::new("C:/models/whatever.gguf");
        assert_eq!(coherence_safe_kv_dtype("f32", p, false).0, "f32");
        assert_eq!(coherence_safe_kv_dtype("q8_0", p, false).0, "q8_0");
        assert!(coherence_safe_kv_dtype("q8_0", p, false).1.is_none());
    }

    #[test]
    fn unvalidated_quant_downgrades_with_warning() {
        // No sidecar next to this (nonexistent) path → downgrade.
        let p = Path::new("C:/models/qwen2.5-coder.gguf");
        let (dt, warn) = coherence_safe_kv_dtype("q4_0", p, false);
        assert_eq!(dt, "f32");
        assert!(warn.is_some());
        for d in ["tq4", "tq1", "nvfp4"] {
            assert_eq!(coherence_safe_kv_dtype(d, p, false).0, "f32");
        }
    }

    #[test]
    fn force_overrides_downgrade() {
        let p = Path::new("C:/models/qwen2.5-coder.gguf");
        assert_eq!(coherence_safe_kv_dtype("q4_0", p, true).0, "q4_0");
        assert!(coherence_safe_kv_dtype("q4_0", p, true).1.is_none());
    }
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            // Sentinel `N_GPU_LAYERS_AUTO` ("all"): unset ⇒ AUTO placement
            // via the mandatory first-load autotune + the measured-perf heat
            // planner (fit the model + KV cache into GPU VRAM, spill the
            // coldest layers to CPU/RAM). Any OTHER value is an explicit
            // user override — see the field doc + `n_gpu_layers_override`.
            n_gpu_layers: N_GPU_LAYERS_AUTO,
            // AUTO: derive the context window from the model's trained
            // `context_length` at load, capped to a sane ceiling. See
            // [`CTX_SIZE_AUTO`] + the `ctx_size` field doc.
            ctx_size: CTX_SIZE_AUTO,
            // AUTO: the engine picks the prefill chunk (device-resident → up to 2048
            // VRAM-budgeted, host → 512). See the `batch_size` field doc.
            batch_size: 0,
            threads: 0,
            flash_attention: true,
            flash_attention_kv_min: 256,
            disabled_gpus: Vec::new(),
            // CPU is a first-class EQUAL tier, enabled by default and used
            // secondary to the GPU (GPU-primary + CPU spill).
            cpu_enabled: true,
            // GPU tier enabled by default (mirror of cpu_enabled). false ⇒
            // CPU-only placement. Both false is a validation error.
            gpu_enabled: true,
            disabled_cpus: Vec::new(),
            // NUMA-aware placement off by default (single global pool, the
            // historical byte-identical behavior).
            numa_aware: false,
            // NPUs: enabled as a tier by default, none disabled (inert until an
            // npu-* backend + NPU hardware are present).
            disabled_npus: Vec::new(),
            npu_enabled: true,
            vram_only: false,
            multi_gpu: None,
            placement: PlacementConfig::default(),
            prefix_cache: true,
            prefix_cache_max_snapshots: 4,
            // F32 is the default KV dtype: universally coherent on
            // every model/architecture. Quantized KV caches (tq4 /
            // q4_0 / q8_0) cut KV memory but are only safe where
            // validated per-model — q4_0/tq4 assume the whitening +
            // mean-centering-bias calibration tuned for Bonsai's
            // head_dim 256, and on other models (e.g. Qwen2.5,
            // head_dim 128 GQA) 4-bit KV drifts into gibberish over
            // a few dozen tokens (confirmed 2026-09-20). So the safe
            // default is exact F32; opt into a quantized KV per-model
            // via `[inference].kv_dtype` once you've checked coherence.
            // The Settings page exposes this field as a dropdown.
            kv_dtype: "f32".to_string(),
            k_dtype: None,
            kv_bias_path: None,
            max_tool_iterations: 8,
            keep_quant_raw: false,
            kv_cache_layout: default_kv_cache_layout(),
            kv_page_size: default_kv_page_size(),
            speculative_ngram: false,
            speculative_mtp: false,
            speculative_tree: false,
            speculative_tree_widths: default_speculative_tree_widths(),
            ssm_prefill_chunked: false,
            speculative_draft_path: None,
            speculative_draft_k: default_speculative_draft_k(),
            nextn_head_path: None,
            ple_path: None,
            ngram_n_match: 3,
            ngram_n_draft: 4,
            speculative_suffix: false,
            suffix_n_min_match: 2,
            suffix_n_draft: 8,
            suffix_max_match: 64,
            speculative_self: false,
            self_exit_layer: 0,
            self_n_draft: 4,
            speculative_lookahead: false,
            lookahead_ngram: 3,
            lookahead_window: 5,
            moe_expert_cache_mb: 0,
            zerocopy_weights: None,
            lock_ram_mb: default_lock_ram_mb(),
            prefill_batched: true,
            // Batched/hoisted hybrid-chunk prefill: identity-verified
            // token-for-token vs the per-token path on both hybrid
            // architectures (Bonsai dense-FFN + Qwen3.6 MoE), ~1.5×+
            // prefill; no-op on non-hybrid models. Default ON as a
            // best-settings bake-in (was gated OFF pending that A/B,
            // which passed 2026-09-20).
            prefill_batched_hybrid: true,
            kv_persist_mb: 0,
            kv_persist_interval_secs: 0,
            cacheblend_recompute_ratio: 0.0,
            // P9: default 2048 — the ragged driver chunks long-prompt prefill
            // for TTFT fairness under continuous batching (output-identical to
            // unbounded; only scheduling differs). `0` restores unbounded
            // (whole prompt in one tick). Env `RUSTLLAMA_MAX_BATCHED_TOKENS` wins.
            max_num_batched_tokens: default_max_num_batched_tokens(),
            memory_budget: default_memory_budget(),
            kv_sliding_window: 0,
            kv_heavy_hitter: 0,
            kv_heavy_sink: default_kv_heavy_sink(),
            lock_usm: false,
            lock_usm_mb: default_lock_usm_mb(),
            context_shift: false,
            context_shift_keep: default_context_shift_keep(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct PlacementConfig {
    pub overrides: Vec<TensorOverride>,
    /// Heterogeneous scheduler tier priority, highest first. Empty (the
    /// default) = `["gpu", "npu", "cpu"]` (throughput-first). The scheduler
    /// fills each tier by capacity and spills the remainder to the next; the
    /// CPU tier is the unbounded fallback. An NPU entry is inert until an NPU
    /// is present. Accepts `gpu`/`metal`, `npu`, `cpu`.
    pub tier_order: Vec<tier::TierKind>,
}

impl PlacementConfig {
    /// The active tier order — the configured [`Self::tier_order`], or the
    /// default GPU/Metal → NPU → CPU when it is empty.
    pub fn effective_tier_order(&self) -> Vec<tier::TierKind> {
        if self.tier_order.is_empty() {
            tier::default_tier_order()
        } else {
            self.tier_order.clone()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorOverride {
    pub pattern: String,
    pub device: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub port: u16,
    pub api_key: String,
    pub cors_origins: Vec<String>,
    /// Per-model cap on `pending + in-flight` requests. Requests beyond
    /// this depth get rejected with `503` + `Retry-After: 2`. Tune up
    /// for high-throughput batch jobs; tune down for interactive UIs
    /// that prefer immediate-error over long waits.
    pub max_pending_per_model: u32,
    /// Cap on simultaneously warm-loaded models. When the cap is hit,
    /// new model loads evict the least-recently-resolved entry (except
    /// the current default, which is always pinned). `0` disables the
    /// cap — the registry grows unbounded.
    pub max_loaded_models: u32,
    /// Byte budget (MiB) of EACH result cache — embeddings, reranker scores:
    /// results that are a pure function of (model, input tokens) are
    /// remembered so a repeated input skips the encoder forward. Least-
    /// recently-used entries are evicted past the budget; `0` disables the
    /// caches. Default `32`. `RUSTLLAMA_RESULT_CACHE_MB` (env) wins.
    pub result_cache_mb: u32,
    /// Number of concurrent generations a single model serves in
    /// parallel. **Default `4`.** On the OPT-IN paged engine
    /// (`fused_decode = true` — see [`Self::fused_decode`]) this sizes
    /// the `PagedBatchEngine`'s `max_slots` — up to 4 requests share ONE
    /// paged KV pool + one fused decode tick, so the slots are cheap
    /// (no per-request KV-cache duplication).
    ///
    /// On the DEFAULT contiguous engine, `>1` instead activates the
    /// per-fork multi-flight pool — each fork owns an independent KV
    /// cache via `ContiguousEngine::fork_for_concurrent_use`, so memory grows
    /// ~linearly with concurrency. To avoid a memory regression for the
    /// single user, the serve path only builds those forks when the
    /// operator EXPLICITLY set `fused_decode = false`; an UNSET value
    /// (the default) keeps the contiguous pool single-flight regardless
    /// of this value (that path buys no real request parallelism today
    /// anyway). See [`Self::contiguous_multi_flight`].
    pub concurrency: u32,
    /// Continuous batching: use the fused multi-slot `PagedBatchEngine`
    /// (one shared paged KV pool + one driver thread batching every
    /// in-flight request into a single forward per decode tick) instead
    /// of the per-fork multi-flight contiguous pool.
    ///
    /// **Default: OFF (contiguous). The paged engine is OPT-IN.** This is
    /// an `Option<bool>` so the serve path can tell an EXPLICIT choice
    /// from "not set":
    ///   - `Some(true)` — explicit OPT-IN to the paged batching engine.
    ///   - `Some(false)` — explicit contiguous (also enables per-fork
    ///     multi-flight when `concurrency > 1`).
    ///   - `None` (absent, the default) — the CONTIGUOUS `ContiguousEngine`,
    ///     single-flight.
    ///
    /// This reverses the old P9 default-on: the paged path does not drive
    /// a GPU on the single-user decode path today (it decodes on CPU and
    /// can degrade output on some models), so the contiguous engine — the
    /// one that uses the GPU and is coherent — is the default and paged is
    /// opt-in. `tune --batching` still MEASURES the single-stream A/B and
    /// records a winner (shown in `config show`), but it no longer flips
    /// serve to paged automatically — only an explicit `Some(true)` does.
    /// See [`Self::use_paged_engine`] for the resolution.
    ///
    /// The `PagedBatchEngine` builds its own paged KV pool, so this flag
    /// alone is sufficient regardless of `[inference].kv_cache_layout`
    /// (the loader just warns on a `!= "paged"` mismatch). A
    /// vision/multimodal (`[model].mmproj`) or hybrid model forces the
    /// contiguous engine (fail-closed VLM / hybrid guards) irrespective
    /// of this flag.
    #[serde(default)]
    pub fused_decode: Option<bool>,
    /// Per-request audit log. When `true`, the server appends a
    /// JSONL entry (`ts_ms`, `method`, `path`, `query`, `status`,
    /// `latency_ms`) to [`Self::audit_log_path`] after each
    /// request. The Authorization header value is never logged;
    /// `api_key=…` query params are redacted to `api_key=***`.
    /// Off by default — opt-in because the file grows unbounded.
    /// Recommended companion to LAN-bind mode (where you want to
    /// know who hit what).
    #[serde(default)]
    pub audit_log: bool,
    /// Destination for the audit log. Empty = derive a default
    /// under the user-data dir (`<crash_log_dir>/audit.log.jsonl`).
    /// Honored only when [`Self::audit_log`] is true.
    #[serde(default)]
    pub audit_log_path: String,
    /// Per-key request rate limit (requests/minute). `0` (default)
    /// disables the limiter; non-zero caps the configured api_key's
    /// admission rate via a token bucket. Capacity equals the
    /// per-minute value so a single burst can use a minute's worth of
    /// budget. Exceeded requests get `429 Too Many Requests` with a
    /// `Retry-After` header.
    ///
    /// v1 has a single configured api_key, so the bucket is process-
    /// global. When multi-key auth lands, the limiter becomes per-key
    /// via a `HashMap<key_hash, Bucket>`.
    #[serde(default)]
    pub rate_limit_per_minute: u32,
    /// Process memory cap in MiB, enforced via the Windows Job Object
    /// sandbox. The OS kills the process if its working set exceeds
    /// this. `0` (default) disables the cap; on Linux/macOS the field
    /// is accepted but ignored.
    ///
    /// Defends against a malformed GGUF triggering a runaway
    /// allocation. 32 GiB is the recommended default for production;
    /// development laptops with 16 GiB total RAM should set 8000
    /// (8 GiB) to leave headroom for the OS.
    #[serde(default)]
    pub sandbox_memory_limit_mb: u32,
    /// Inject a concise, clearly-labeled `[Host environment]` system
    /// block into tool/function-calling requests describing the SERVER
    /// host (OS + arch + detected shells/tools) so the model picks the
    /// right shell syntax (PowerShell on Windows, bash on Linux) when it
    /// emits a shell/command tool call. `true` by default.
    ///
    /// NOTE: this describes the SERVER's host. For remote deployments
    /// where the tools actually execute on some OTHER machine, the
    /// operator should set this to `false` so the hint doesn't mislead
    /// the model about the execution environment.
    #[serde(default = "default_true")]
    pub tool_environment_hint: bool,
    /// Require a valid `Authorization: Bearer <token>` even from loopback
    /// (127.0.0.1 / ::1) clients. `false` (default) keeps the historical
    /// loopback bypass — local CLI/GUI fetches are trusted and only remote
    /// (LAN) peers must authenticate. Set `true` for defense-in-depth on a
    /// shared host so even a local client (e.g. a co-resident OpenCode) must
    /// present the token. No effect when `api_key` is empty (auth disabled);
    /// `/healthz` always bypasses regardless.
    #[serde(default)]
    pub require_auth_loopback: bool,
    /// Where a reasoning model's thinking span (`<think>` … `</think>`, `[THINK]` …)
    /// goes in chat responses. `"auto"` (default; `"deepseek"` is an alias): apart from
    /// the answer — OpenAI `message.reasoning_content` / `delta.reasoning_content`,
    /// Anthropic `thinking` blocks, Ollama `message.thinking`. `"none"`: left in the
    /// answer text as generated (for clients that parse the tags themselves). A request's
    /// `reasoning_format` field overrides it.
    #[serde(default = "default_reasoning_format")]
    pub reasoning_format: String,
    /// How long a model stays loaded after its last request finishes (Ollama's
    /// `keep_alive`): a duration (`"5m"`, `"1h30m"`, `"90s"`, a number of seconds), `"0"`
    /// = unload as soon as its requests finish, negative (`"-1"`, the default) = never.
    /// An Ollama request's own `keep_alive` replaces it for that model. An unloaded model
    /// (the default one too) is loaded again by the next request that names it.
    /// `RUSTLLAMA_KEEP_ALIVE` overrides the config. See [`parse_keep_alive`].
    #[serde(default = "default_keep_alive", deserialize_with = "de_keep_alive")]
    pub keep_alive: String,
    /// Let a `/v1/responses` request name an MCP server by `server_url` (one not in
    /// `[[mcp_servers]]`). Off by default: it has the server open connections to
    /// any URL a client sends. Stdio servers come from the config file only.
    #[serde(default)]
    pub mcp_request_urls: bool,
    /// What the server does with a chat request whose prompt no longer fits the model's
    /// context window: `"off"` (default) — a 400 in the error shape the API's clients
    /// recognize (OpenAI `context_length_exceeded`, Anthropic "prompt is too long"), so an
    /// agent client (opencode, Claude Code) compacts its own history; `"truncate"` — drop
    /// the oldest turns after the system messages until it fits; `"summarize"` — drop them
    /// and append a summary of them, written by the loaded model, to the system message.
    /// A request's own `compaction` field (rustllama's GUI / `chat` / TUI send
    /// `[ui].compaction` there) or Responses `truncation` wins for that request.
    /// `RUSTLLAMA_COMPACTION` overrides the config.
    #[serde(default = "default_compaction_off")]
    pub compaction: String,
}

fn default_compaction_off() -> String {
    "off".to_string()
}

/// A `[server].compaction` / `[ui].compaction` value (or a request's `compaction` field,
/// `RUSTLLAMA_COMPACTION`) as one of `"off"`, `"truncate"`, `"summarize"`; `None` for an
/// unknown one. The one reading of these values — the server's and the validation's.
pub fn canonical_compaction(s: &str) -> Option<&'static str> {
    match s.trim().to_ascii_lowercase().as_str() {
        "" | "off" | "none" | "false" | "0" | "disabled" => Some("off"),
        "truncate" | "drop" => Some("truncate"),
        "summarize" | "summarise" | "summary" | "on" | "true" | "1" => Some("summarize"),
        _ => None,
    }
}

fn default_reasoning_format() -> String {
    "auto".to_string()
}

fn default_keep_alive() -> String {
    "-1".to_string()
}

/// `keep_alive` as TOML writes it: a string, or a bare number of seconds.
fn de_keep_alive<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Raw {
        S(String),
        I(i64),
        F(f64),
    }
    Ok(match Raw::deserialize(d)? {
        Raw::S(s) => s,
        Raw::I(i) => i.to_string(),
        Raw::F(f) => f.to_string(),
    })
}

/// How long a model stays loaded after its last request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeepAlive {
    /// Never unloaded for being idle.
    Forever,
    /// Unloaded once idle this long (zero: as soon as its requests finish).
    For(std::time::Duration),
}

/// Parse a keep-alive the way Ollama does: a number is seconds; otherwise a Go duration
/// — an optional sign, then `<number><unit>` pairs, units `ns`, `us` / `µs`, `ms`, `s`,
/// `m`, `h` (`"5m"`, `"1h30m"`, `"1.5h"`, `"-1m"`). Any negative value is forever.
/// `None` when it is neither.
pub fn parse_keep_alive(s: &str) -> Option<KeepAlive> {
    let s = s.trim();
    if let Ok(v) = s.parse::<f64>() {
        return keep_alive_secs(v);
    }
    let (neg, mut rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    if rest.is_empty() {
        return None;
    }
    let mut total = 0f64;
    while !rest.is_empty() {
        let n = rest
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(rest.len());
        if n == 0 {
            return None;
        }
        let v: f64 = rest[..n].parse().ok()?;
        rest = &rest[n..];
        let u = rest
            .find(|c: char| c.is_ascii_digit() || c == '.')
            .unwrap_or(rest.len());
        let unit = match &rest[..u] {
            "ns" => 1e-9,
            "us" | "\u{b5}s" | "\u{3bc}s" => 1e-6,
            "ms" => 1e-3,
            "s" => 1.0,
            "m" => 60.0,
            "h" => 3600.0,
            _ => return None,
        };
        total += v * unit;
        rest = &rest[u..];
    }
    keep_alive_secs(if neg { -total } else { total })
}

/// A keep-alive of `secs` seconds: negative is forever, NaN is not a keep-alive.
pub fn keep_alive_secs(secs: f64) -> Option<KeepAlive> {
    if secs.is_nan() {
        None
    } else if secs < 0.0 {
        Some(KeepAlive::Forever)
    } else {
        // Past ~30 000 years it may as well be forever (and stays a valid Duration).
        Some(KeepAlive::For(std::time::Duration::from_secs_f64(
            secs.min(1e12),
        )))
    }
}

impl ServerConfig {
    /// Which serve engine to use, resolved from [`Self::fused_decode`] alone.
    ///
    /// The CONTIGUOUS `ContiguousEngine` is the DEFAULT; the paged `PagedBatchEngine`
    /// (continuous batching) is OPT-IN via an explicit `fused_decode = true`.
    /// This reverses the old P9 default-on: the paged path does not engage a
    /// GPU on the single-user decode path today, so it is no longer the
    /// automatic choice.
    ///
    ///   - `Some(true)`  → paged (explicit opt-in)         ⇒ `true`
    ///   - `Some(false)` → contiguous (explicit opt-out)   ⇒ `false`
    ///   - `None`        → contiguous (the safe default)    ⇒ `false`
    pub fn use_paged_engine(&self) -> bool {
        matches!(self.fused_decode, Some(true))
    }

    /// Whether the contiguous pool may build more than one fork (multi-flight,
    /// one independent KV cache per fork). ONLY an EXPLICIT `fused_decode =
    /// false` opts in; an UNSET value stays single-flight so the new contiguous
    /// default never silently N×'s a single user's RAM via `concurrency` forks.
    pub fn contiguous_multi_flight(&self) -> bool {
        self.fused_decode == Some(false)
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1".to_string(),
            port: 11434,
            api_key: String::new(),
            cors_origins: Vec::new(),
            max_pending_per_model: 4,
            max_loaded_models: 4,
            result_cache_mb: 32,
            // Default 4. On the OPT-IN paged engine (`fused_decode = true`) this
            // is the PagedBatchEngine's max_slots — up to 4 requests share ONE
            // paged KV pool + one fused decode tick, so slots are cheap (no
            // per-request KV duplication). On the DEFAULT contiguous engine it
            // sizes the per-fork pool only when the operator EXPLICITLY set
            // `fused_decode = false`; an unset value stays single-flight
            // regardless (see `contiguous_multi_flight` + the serve path).
            concurrency: 4,
            // Default: unset ⇒ the CONTIGUOUS ContiguousEngine. The paged batching
            // engine is OPT-IN via an explicit `Some(true)` (it does not drive
            // a GPU on the single-user decode path today). `Some(false)` is the
            // explicit contiguous opt-out (and enables multi-flight forks).
            fused_decode: None,
            audit_log: false,
            audit_log_path: String::new(),
            rate_limit_per_minute: 0,
            sandbox_memory_limit_mb: 0,
            tool_environment_hint: true,
            require_auth_loopback: false,
            reasoning_format: default_reasoning_format(),
            keep_alive: default_keep_alive(),
            mcp_request_urls: false,
            compaction: default_compaction_off(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    pub theme: String,
    pub font_size: u32,
    pub code_theme: String,
    /// How rustllama's own chat clients (the GUI, `chat`, the TUI) ask the server to
    /// shorten a conversation that outgrows the context window — sent as each request's
    /// `compaction` field, so it applies to them whatever `[server].compaction` (the
    /// default for API clients) says: `"summarize"` (default), `"truncate"`, or `"off"`
    /// (the request fails with the context-full error instead).
    pub compaction: String,
    /// Add the RUSTLLAMA.md files (the one beside config.toml, then every one from the
    /// filesystem root down to the working directory) to the system prompt of rustllama's
    /// own chat clients — standing instructions, as CLAUDE.md is to Claude Code. On by
    /// default; `chat --no-rustllama-md` or `/rustllama-md off` turn it off for a session.
    /// API requests never get it: their client owns its prompt.
    pub rustllama_md: bool,
    /// Token budget for that RUSTLLAMA.md text. `0` (default) = AUTO: a quarter of the
    /// loaded model's context window (4096 where the window is unknown). Larger files
    /// are cut — the one nearest the working directory is kept first — with a note in
    /// the prompt and a warning in the client. Never more than half the window.
    pub rustllama_md_max_tokens: u32,
    /// The server rustllama's chat clients (the GUI, `chat`, the TUI) talk to. Empty
    /// (default) = their BUILT-IN server: a rustllama server already running on this
    /// machine (`[server].port`, or the live server record) is used as is, else one is
    /// started in-process from this config. Set to `http://host:port` for another
    /// `rustllama serve`, or to any OpenAI-compatible endpoint (`http://host:8080`,
    /// `http://host:11434/v1`, `https://host/api/v1`) — there the chat works over the
    /// standard routes and the rustllama-only panels (models, tuning, settings) are
    /// unavailable. `--base-url` / `--ip` / `--port` on `chat` / `gui` win.
    pub server_url: String,
    /// Bearer token the chat clients send to `server_url` (`--api-key` wins). Empty: none
    /// — the built-in server takes `[server].api_key` itself.
    pub api_key: String,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            theme: "system".to_string(),
            font_size: 14,
            code_theme: "github-dark".to_string(),
            compaction: "summarize".to_string(),
            rustllama_md: true,
            rustllama_md_max_tokens: 0,
            server_url: String::new(),
            api_key: String::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TuningConfig {
    pub opportunistic_refine: bool,
    /// When `true` (default), the engine overrides
    /// `[inference].n_gpu_layers` with the per-model placement
    /// winner from the tuner cache if one exists for the current
    /// device + model. Run `rustllama tune --placement --measure`
    /// to populate. Set `false` to keep config-only behavior
    /// (useful for A/B'ing or scripted runs that need a known
    /// value).
    #[serde(default = "default_true_serde")]
    pub auto_apply_placement: bool,
    /// When `true` (default), the engine overrides
    /// `[inference].batch_size` with the per-device prefill-chunk
    /// winner from the tuner cache if one exists. Run
    /// `rustllama tune --batch-size` to populate.
    #[serde(default = "default_true_serde")]
    pub auto_apply_batch_size: bool,
    /// When `true` (default), the engine overrides
    /// `[inference].kv_dtype` with the per-device + per-model winner
    /// from the tuner cache when one exists. Run
    /// `rustllama tune --kv-dtype` (or `--all`) to populate. Cache
    /// entries are strings: `"f32"`, `"q8_0"`, `"tq1"`...`"tq8"`,
    /// `"nvfp4"`.
    #[serde(default = "default_true_serde")]
    pub auto_apply_kv_dtype: bool,
    /// When `true` (default), the engine overrides
    /// `[inference].flash_attention` with the per-device winner
    /// from the tuner cache. Flash-attention's win/loss varies by
    /// kernel and context length — let the tuner decide.
    #[serde(default = "default_true_serde")]
    pub auto_apply_flash_attention: bool,
    #[serde(default = "default_true_serde")]
    pub auto_apply_speculative_mtp: bool,
    /// When `true` (default), the engine overrides
    /// `[inference].speculative_tree_widths` with the `tune --tree-widths`
    /// winner (the per-depth branching-width vector with the best measured
    /// effective decode tok/s) on load. When off (or no cache entry — e.g. the
    /// model carries no MTP/NextN draft head, so the sweep SKIPped), the config
    /// `speculative_tree_widths` is used unchanged. Mirrors
    /// `auto_apply_speculative_mtp`.
    #[serde(default = "default_true_serde")]
    pub auto_apply_tree_widths: bool,
    /// When `true` (default), the engine applies the per-model best-drafter winner
    /// from the `tune --spec-strategy` sweep (`TuningResult::spec_strategy[<stem>]`)
    /// on load: it enables exactly the winning speculative-decoding strategy and
    /// DISABLES the other drafters (the mutual exclusion a precedence-only dispatch
    /// can't do — so a tuned winner overrides a config that independently turns a
    /// drafter on). When off (or no per-model entry — e.g. the sweep hasn't run for
    /// this model), the legacy per-flag drafter config + the global
    /// `speculative_mtp` / `tree_widths` winners apply unchanged. Spec decode is
    /// lossless, so this only changes SPEED, never output.
    #[serde(default = "default_true_serde")]
    pub auto_apply_spec_strategy: bool,
    #[serde(default = "default_true_serde")]
    pub auto_apply_ssm_prefill_chunked: bool,
    /// When `true` (default), the engine overrides
    /// `[inference].kv_cache_layout` with the cached winner.
    /// Contiguous wins for single-flight today; paged is wired but
    /// gates on continuous batching.
    #[serde(default = "default_true_serde")]
    pub auto_apply_kv_cache_layout: bool,
    /// P9: when `true` (default), the serve path consults the
    /// `tune --batching` winner (`TuningResult::batching_engine`) to
    /// decide between the continuous-batching `PagedBatchEngine` and the
    /// contiguous `ContiguousEngine` for the single-user case — but ONLY when
    /// `[server].fused_decode` is left unset (an explicit `fused_decode`
    /// always wins). Off ⇒ the tuner never flips the engine; the
    /// default-on batching engine (or the explicit `fused_decode`) is
    /// used regardless of what the A/B measured.
    #[serde(default = "default_true_serde")]
    pub auto_apply_batching: bool,
    /// When `true` (default), the engine overrides
    /// `[inference].flash_attention_kv_min` with the cached winner.
    /// Tuner sweep picks the host-specific break-even crossover
    /// for flash-decode vs standard attention.
    #[serde(default = "default_true_serde")]
    pub auto_apply_flash_kv_min: bool,
    /// When `true` (default), the engine overrides
    /// `[inference].prefix_cache_max_snapshots` with the cached
    /// winner. Workload-dependent; the tuner sweep validates "no
    /// regression from the configured depth" on a synthetic single-
    /// conversation pattern.
    #[serde(default = "default_true_serde")]
    pub auto_apply_prefix_cache_max_snapshots: bool,
    /// When `true` (default), the engine overrides
    /// `[inference].kv_page_size` with the cached winner. Only
    /// applies to `kv_cache_layout = "paged"`.
    #[serde(default = "default_true_serde")]
    pub auto_apply_kv_page_size: bool,
    /// When `true` (default), the engine exports the cached
    /// `flash_v3_kv_tile` (16/32/64) to `RUSTLLAMA_FLASH_V3_KV_TILE`
    /// at load time so the SYCL flash-attn-v3 decode kernel picks
    /// up the autotuned tile size on its next dispatch.
    #[serde(default = "default_true_serde")]
    pub auto_apply_flash_v3_kv_tile: bool,
    /// When `true` (default), routed-expert (MoE) placement resolves
    /// automatically from the tuner cache's `moe_placement` +
    /// `moe_gpu_split_permille` winners. Run `rustllama tune
    /// --moe-placement` to populate. With no cache entry (or this flag
    /// off), MoE tensors follow their layer's device (uniform). MoE
    /// placement is always auto — there is no user-facing config key;
    /// the heat planner / tuner owns the routed-expert tier decision.
    #[serde(default = "default_true_serde")]
    pub auto_apply_moe_placement: bool,
    /// Apply the measured multi-GPU mode winner (`tune --multi-gpu` → the tuner
    /// cache's `multi_gpu_mode`: single-device / pipeline / tensor) at load when
    /// `[inference].multi_gpu` is left unset. With no cache entry (or this flag
    /// off), multi-GPU stays on its auto default (TP engages where its self-checks
    /// pass; no pipeline split). Only ever bites on a >= 2-GPU host.
    #[serde(default = "default_true_serde")]
    pub auto_apply_multi_gpu: bool,
    /// Apply the per-model decision-probability calibration
    /// (fitted by the tune sweep's decision-calibration stage) to the
    /// `/v1/decide/*` endpoints.
    /// When off (or no cache entry), decisions return the model's raw
    /// (un-calibrated) softmax confidence.
    #[serde(default = "default_true_serde")]
    pub auto_apply_decision_calibration: bool,
    /// Apply the per-model autotuned CacheBlend recompute ratio (fitted by
    /// `tune --cacheblend`: the smallest ratio whose blended next-token
    /// distribution stays coherent vs a full prefill). When off (or no cache
    /// entry), CacheBlend uses `[inference].cacheblend_recompute_ratio` (off by
    /// default). A tuned `0.0` means the model was too sensitive → CacheBlend
    /// stays off for it.
    #[serde(default = "default_true_serde")]
    pub auto_apply_cacheblend: bool,
    /// P16: when `true` (default), the three numeric perf-knob autotune winners
    /// (`parallel_matvec_crossover`, `matvec_min_flops`, `ssm_chunk`) are applied
    /// from the tuner cache on load. Off (or no cache entry) → the historical
    /// hard-coded defaults, byte-identical.
    #[serde(default = "default_true_serde")]
    pub auto_apply_perf_knobs: bool,
    /// P16: the autotune OBJECTIVE the sweeps rank candidates by — `"throughput"`
    /// (default, maximize tok/s) or `"watts"` (maximize tokens-per-joule, for
    /// battery-sensitive hosts). NOT a swept value: it is the mode the sweeps
    /// optimize against. Resolved flag (`tune --optimize-for`) > env
    /// (`RUSTLLAMA_TUNE_OPTIMIZE_FOR`) > this config key.
    #[serde(default = "default_optimize_for")]
    pub optimize_for: String,
}

fn default_true_serde() -> bool {
    true
}

fn default_optimize_for() -> String {
    "throughput".to_string()
}

impl Default for TuningConfig {
    fn default() -> Self {
        Self {
            opportunistic_refine: false,
            auto_apply_placement: true,
            auto_apply_batch_size: true,
            auto_apply_kv_dtype: true,
            auto_apply_flash_attention: true,
            auto_apply_speculative_mtp: true,
            auto_apply_tree_widths: true,
            auto_apply_spec_strategy: true,
            auto_apply_ssm_prefill_chunked: true,
            auto_apply_kv_cache_layout: true,
            auto_apply_batching: true,
            auto_apply_flash_kv_min: true,
            auto_apply_prefix_cache_max_snapshots: true,
            auto_apply_kv_page_size: true,
            auto_apply_flash_v3_kv_tile: true,
            auto_apply_moe_placement: true,
            auto_apply_multi_gpu: true,
            auto_apply_decision_calibration: true,
            auto_apply_cacheblend: true,
            auto_apply_perf_knobs: true,
            optimize_for: default_optimize_for(),
        }
    }
}

#[allow(clippy::derivable_impls)]
impl Default for Config {
    fn default() -> Self {
        Self {
            model: ModelConfig::default(),
            inference: InferenceConfig::default(),
            server: ServerConfig::default(),
            ui: UiConfig::default(),
            tuning: TuningConfig::default(),
            profiles: Vec::new(),
            system_prompts: Vec::new(),
            embeddings: EmbeddingsConfig::default(),
            reranker: RerankerConfig::default(),
            mcp_servers: Vec::new(),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("toml decode: {0}")]
    TomlDe(#[from] toml::de::Error),
    #[error("toml encode: {0}")]
    TomlSer(#[from] toml::ser::Error),
    #[error("watcher: {0}")]
    Watcher(String),
    #[error("invalid config: {0}")]
    Validation(String),
}

pub type Result<T> = std::result::Result<T, ConfigError>;

pub fn default_config_path() -> Option<PathBuf> {
    Some(rustllama_runtime::paths().config_dir.join("config.toml"))
}

pub fn load(path: &Path) -> Result<Config> {
    let mut cfg = if !path.exists() {
        Config::default()
    } else {
        let s = std::fs::read_to_string(path)?;
        let cfg: Config = toml::from_str(&s)?;
        validate(&cfg)?;
        cfg
    };
    apply_env_overrides(&mut cfg);
    Ok(cfg)
}

/// Apply environment-variable overrides that should win over the on-disk
/// config for EVERY consumer (the `serve` CLI, the GUI-embedded server, the
/// chat client, …) — not just one entry point.
///
/// `RUSTLLAMA_API_KEY`: the bearer-token `[server].api_key`. A non-empty value
/// overrides the config so the token can be set without editing `config.toml`
/// (e.g. `RUSTLLAMA_API_KEY=sk-… rustllama serve`). Empty/unset leaves the
/// config value untouched. `serve --api-key` overrides this in turn.
fn apply_env_overrides(cfg: &mut Config) {
    if let Ok(key) = std::env::var("RUSTLLAMA_API_KEY") {
        if !key.is_empty() {
            cfg.server.api_key = key;
        }
    }
    // `RUSTLLAMA_KEEP_ALIVE`: `[server].keep_alive` (Ollama's OLLAMA_KEEP_ALIVE).
    if let Ok(ka) = std::env::var("RUSTLLAMA_KEEP_ALIVE") {
        if !ka.trim().is_empty() {
            cfg.server.keep_alive = ka;
        }
    }
}

/// Load the config and apply the named profile in one step. If
/// `profile` is `None` or empty, this is identical to [`load`].
/// Unknown profile names are warned-and-ignored rather than failing
/// — a stale CLI flag shouldn't crash startup.
pub fn load_with_profile(path: &Path, profile: Option<&str>) -> Result<Config> {
    let mut cfg = load(path)?;
    if let Some(name) = profile {
        if !name.is_empty() && !cfg.apply_profile(name) {
            tracing::warn!(
                profile = name,
                available = ?cfg.profile_names(),
                "unknown profile name — leaving base config as-is"
            );
        }
    }
    Ok(cfg)
}

pub fn save(path: &Path, cfg: &Config) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let s = toml::to_string_pretty(cfg)?;
    std::fs::write(path, s)?;
    Ok(())
}

pub fn validate(cfg: &Config) -> Result<()> {
    let mut labels = std::collections::BTreeSet::new();
    for m in &cfg.mcp_servers {
        let err = |msg: String| Err(ConfigError::Validation(format!("[[mcp_servers]] {msg}")));
        if m.label.trim().is_empty() {
            return err("every entry needs a `label`".into());
        }
        if !labels.insert(m.label.as_str()) {
            return err(format!("label \"{}\" is used twice", m.label));
        }
        if m.url.is_empty() == m.command.is_empty() {
            return err(format!(
                "\"{}\": set exactly one of `url` (HTTP) or `command` (stdio)",
                m.label
            ));
        }
        if !matches!(m.require_approval.as_str(), "always" | "never") {
            return err(format!(
                "\"{}\": require_approval must be \"always\" or \"never\" (got \"{}\")",
                m.label, m.require_approval
            ));
        }
    }
    if let (Some(_), Some(_)) = (cfg.model.path.as_ref(), cfg.model.hub.as_ref()) {
        return Err(ConfigError::Validation(
            "[model] specify exactly one of `path` or `hub`, not both".into(),
        ));
    }
    // `[embeddings]` and `[reranker]` mirror `[model]`'s mutually-exclusive
    // `path` / `hub` selectors — enforce the same rule so a config that sets
    // both fails loudly at load instead of silently preferring one.
    if cfg.embeddings.path.is_some() && cfg.embeddings.hub.is_some() {
        return Err(ConfigError::Validation(
            "[embeddings] specify exactly one of `path` or `hub`, not both".into(),
        ));
    }
    if cfg.reranker.path.is_some() && cfg.reranker.hub.is_some() {
        return Err(ConfigError::Validation(
            "[reranker] specify exactly one of `path` or `hub`, not both".into(),
        ));
    }
    let mb = cfg.inference.memory_budget.trim();
    if !(mb.eq_ignore_ascii_case("manual") || mb.eq_ignore_ascii_case("auto")) {
        return Err(ConfigError::Validation(format!(
            "[inference].memory_budget must be \"manual\" or \"auto\" (got \"{mb}\")"
        )));
    }
    // At least one compute tier must remain. Both tiers off leaves the
    // placement planner nothing to target.
    if !cfg.inference.cpu_enabled && !cfg.inference.gpu_enabled {
        return Err(ConfigError::Validation(
            "[inference].cpu_enabled and [inference].gpu_enabled are both false — no \
             compute tier remains; enable at least one"
                .to_string(),
        ));
    }
    let rf = cfg.server.reasoning_format.trim().to_ascii_lowercase();
    if !matches!(rf.as_str(), "auto" | "deepseek" | "none") {
        return Err(ConfigError::Validation(format!(
            "[server].reasoning_format must be \"auto\", \"deepseek\", or \"none\" (got \"{rf}\")"
        )));
    }
    for (key, v) in [
        ("[server].compaction", &cfg.server.compaction),
        ("[ui].compaction", &cfg.ui.compaction),
    ] {
        if canonical_compaction(v).is_none() {
            return Err(ConfigError::Validation(format!(
                "{key} must be \"off\", \"truncate\" or \"summarize\" (got \"{v}\")"
            )));
        }
    }
    if parse_keep_alive(&cfg.server.keep_alive).is_none() {
        return Err(ConfigError::Validation(format!(
            "[server].keep_alive must be a duration (\"5m\", \"1h30m\", \"90s\"), a number \
             of seconds, \"0\" (unload when idle) or negative (never) (got \"{}\")",
            cfg.server.keep_alive
        )));
    }
    // TP-5 — `[inference].multi_gpu`, when set, must be one of the known modes.
    if let Some(m) = cfg.inference.multi_gpu.as_ref() {
        let m = m.trim().to_ascii_lowercase();
        if !matches!(m.as_str(), "off" | "pp" | "tp" | "cp" | "ep") {
            return Err(ConfigError::Validation(format!(
                "[inference].multi_gpu must be \"off\", \"pp\", \"tp\", \"cp\", or \"ep\" (got \"{m}\")"
            )));
        }
    }
    Ok(())
}

/// Per-section changed flags. Subscribers inspect this to decide what to
/// hot-apply vs. require a model reload for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChangeSet {
    pub model: bool,
    pub inference: bool,
    pub server: bool,
    pub ui: bool,
    pub tuning: bool,
    /// `[embeddings]` changed.
    pub embeddings: bool,
    /// `[reranker]` changed.
    pub reranker: bool,
    /// The `[[system_prompts]]` library changed.
    pub system_prompts: bool,
    /// The `[[profiles]]` list changed.
    pub profiles: bool,
    /// The `[[mcp_servers]]` list changed.
    pub mcp_servers: bool,
    /// The `[inference]` diff touches ONLY `moe_expert_cache_mb` —
    /// the one inference knob the server can hot-apply to a loaded
    /// engine at a request-safe point (elastic expert-cache budget,
    /// roadmap Phase 3). `false` whenever `inference` is `false` or
    /// any other inference field also changed.
    pub inference_budget_only: bool,
}

impl ChangeSet {
    pub fn any(&self) -> bool {
        self.model
            || self.inference
            || self.server
            || self.ui
            || self.tuning
            || self.embeddings
            || self.reranker
            || self.system_prompts
            || self.profiles
            || self.mcp_servers
    }
    pub fn diff(old: &Config, new: &Config) -> Self {
        let inference = old.inference != new.inference;
        let inference_budget_only = inference && {
            let mut probe = old.inference.clone();
            probe.moe_expert_cache_mb = new.inference.moe_expert_cache_mb;
            probe == new.inference
        };
        Self {
            model: old.model != new.model,
            inference,
            server: old.server != new.server,
            ui: old.ui != new.ui,
            tuning: old.tuning != new.tuning,
            embeddings: old.embeddings != new.embeddings,
            reranker: old.reranker != new.reranker,
            system_prompts: old.system_prompts != new.system_prompts,
            profiles: old.profiles != new.profiles,
            mcp_servers: old.mcp_servers != new.mcp_servers,
            inference_budget_only,
        }
    }
    /// Whether the changes can be applied without reloading the model.
    /// A budget-only inference change hot-applies (the server rebuilds
    /// the expert cache at a safe point), so it does not force a reload.
    pub fn requires_model_reload(&self) -> bool {
        self.model || (self.inference && !self.inference_budget_only)
    }
    /// Whether the changes require restarting the HTTP server to take effect.
    pub fn requires_server_restart(&self) -> bool {
        self.server || self.mcp_servers
    }
}

#[derive(Debug, Clone)]
pub enum ConfigDelta {
    Reloaded { changes: ChangeSet },
    ParseError(String),
}

/// Recommended debounce interval for the file watcher.
pub const WATCH_DEBOUNCE: Duration = Duration::from_millis(200);

/// Live-reload handle. Wraps the current config behind a `RwLock` and
/// broadcasts a [`ConfigDelta`] on every detected change. Call
/// [`ConfigHandle::watch`] to enable filesystem watching; without that, the
/// handle is a pure in-memory store updated via [`ConfigHandle::reload`].
#[derive(Clone)]
pub struct ConfigHandle {
    current: Arc<RwLock<Config>>,
    tx: broadcast::Sender<ConfigDelta>,
    path: PathBuf,
}

impl ConfigHandle {
    pub fn new(path: PathBuf, cfg: Config) -> Self {
        let (tx, _) = broadcast::channel(16);
        Self {
            current: Arc::new(RwLock::new(cfg)),
            tx,
            path,
        }
    }

    pub fn from_path(path: PathBuf) -> Result<Self> {
        let cfg = load(&path)?;
        Ok(Self::new(path, cfg))
    }

    pub async fn snapshot(&self) -> Config {
        self.current.read().await.clone()
    }

    pub async fn reload(&self) -> Result<ChangeSet> {
        let new = load(&self.path)?;
        let mut current = self.current.write().await;
        let changes = ChangeSet::diff(&current, &new);
        *current = new;
        let _ = self.tx.send(ConfigDelta::Reloaded { changes });
        Ok(changes)
    }

    pub fn subscribe(&self) -> broadcast::Receiver<ConfigDelta> {
        self.tx.subscribe()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Start a debounced filesystem watcher on the config file. The returned
    /// [`WatchGuard`] owns the watcher thread — drop it to stop watching.
    ///
    /// On file change, this:
    ///   1. Parses the new file.
    ///   2. Diffs against the in-memory config.
    ///   3. Atomically swaps the in-memory copy.
    ///   4. Broadcasts [`ConfigDelta::Reloaded { changes }`].
    ///
    /// On parse error, the in-memory copy is *not* replaced and a
    /// [`ConfigDelta::ParseError`] is broadcast instead, so subscribers can
    /// surface a toast / warning without the engine flipping into an
    /// invalid state.
    pub fn watch(&self) -> Result<WatchGuard> {
        use notify::Watcher;
        use notify_debouncer_full::new_debouncer;

        let (tx, rx) = std::sync::mpsc::channel();
        let mut debouncer = new_debouncer(WATCH_DEBOUNCE, None, tx)
            .map_err(|e| ConfigError::Watcher(e.to_string()))?;

        // Watch the parent directory so atomic-rename saves (which the OS
        // delivers as Remove+Create) are caught reliably.
        let watch_target = self
            .path
            .parent()
            .filter(|p| p.exists())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| self.path.clone());
        debouncer
            .watcher()
            .watch(&watch_target, notify::RecursiveMode::NonRecursive)
            .map_err(|e| ConfigError::Watcher(e.to_string()))?;

        let handle = self.clone();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_clone = stop.clone();
        let watched_path = self.path.clone();
        let join = std::thread::Builder::new()
            .name("rustllama-config-watcher".into())
            .spawn(move || {
                while !stop_clone.load(std::sync::atomic::Ordering::Acquire) {
                    let Ok(batch) = rx.recv() else { break };
                    // notify-debouncer-full delivers Result<Vec<DebouncedEvent>, Vec<Error>>.
                    let events = match batch {
                        Ok(evs) => evs,
                        Err(errs) => {
                            let msg = errs
                                .iter()
                                .map(|e| e.to_string())
                                .collect::<Vec<_>>()
                                .join("; ");
                            let _ = handle
                                .tx
                                .send(ConfigDelta::ParseError(format!("watcher: {msg}")));
                            continue;
                        }
                    };
                    if !events.iter().any(|e| {
                        e.event.paths.iter().any(|p| {
                            p == &watched_path || p.file_name() == watched_path.file_name()
                        })
                    }) {
                        continue;
                    }
                    // Re-parse and broadcast.
                    let parsed = match load(&handle.path) {
                        Ok(cfg) => cfg,
                        Err(e) => {
                            let _ = handle.tx.send(ConfigDelta::ParseError(e.to_string()));
                            continue;
                        }
                    };
                    // Block in this thread on the async lock — we hold an
                    // owned Arc to current so we can use blocking_write.
                    let mut current = handle.current.blocking_write();
                    let changes = ChangeSet::diff(&current, &parsed);
                    *current = parsed;
                    drop(current);
                    if changes.any() {
                        let _ = handle.tx.send(ConfigDelta::Reloaded { changes });
                    }
                }
            })
            .map_err(|e| ConfigError::Watcher(format!("spawn watcher thread: {e}")))?;

        Ok(WatchGuard {
            _debouncer: debouncer,
            stop,
            join: Some(join),
        })
    }
}

/// Owns the filesystem watcher; dropping it stops the watch thread.
pub struct WatchGuard {
    _debouncer: notify_debouncer_full::Debouncer<
        notify::RecommendedWatcher,
        notify_debouncer_full::FileIdMap,
    >,
    stop: Arc<std::sync::atomic::AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl Drop for WatchGuard {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_roundtrip() {
        let c = Config::default();
        let s = toml::to_string(&c).unwrap();
        let back: Config = toml::from_str(&s).unwrap();
        assert_eq!(c.server.port, back.server.port);
    }

    /// Serve engine resolution: the CONTIGUOUS engine is the DEFAULT; the paged
    /// batching engine is OPT-IN via an explicit `fused_decode = true`.
    ///   - `None` (the default)  → contiguous, single-flight
    ///   - `Some(true)`          → paged
    ///   - `Some(false)`         → contiguous, multi-flight allowed
    #[test]
    fn fused_decode_default_resolves_to_contiguous_single_flight() {
        let mut s = ServerConfig::default();

        // Unset (the default): contiguous + single-flight (never paged, so a
        // 4-way `concurrency` default can't fork 4 contiguous copies).
        assert_eq!(s.fused_decode, None);
        assert!(!s.use_paged_engine(), "unset must be contiguous");
        assert!(
            !s.contiguous_multi_flight(),
            "unset must stay single-flight"
        );

        // Explicit opt-in → paged.
        s.fused_decode = Some(true);
        assert!(s.use_paged_engine(), "Some(true) must be paged");
        assert!(!s.contiguous_multi_flight());

        // Explicit opt-out → contiguous, and multi-flight forks are allowed.
        s.fused_decode = Some(false);
        assert!(!s.use_paged_engine(), "Some(false) must be contiguous");
        assert!(
            s.contiguous_multi_flight(),
            "explicit false opts into multi-flight forks"
        );
    }

    /// P16: the new KV-evictor + USM-lock + optimize_for config keys default to
    /// "off / historical behavior" so a config that omits them is byte-identical
    /// to pre-P16, and they survive a TOML round-trip (old configs still load).
    #[test]
    fn p16_config_keys_defaults_and_roundtrip() {
        let c = Config::default();
        // Evictor off by default → unbounded paged cache (byte-identical).
        assert_eq!(c.inference.kv_sliding_window, 0);
        assert_eq!(c.inference.kv_heavy_hitter, 0);
        assert_eq!(c.inference.kv_heavy_sink, 4);
        // USM lock off by default, 1 GiB budget cap.
        assert!(!c.inference.lock_usm);
        assert_eq!(c.inference.lock_usm_mb, 1024);
        // Tuner objective = throughput by default; perf-knob auto-apply on.
        assert_eq!(c.tuning.optimize_for, "throughput");
        assert!(c.tuning.auto_apply_perf_knobs);

        // A config file that predates these keys must still load, with defaults.
        let minimal = "[model]\n[inference]\n[server]\n[ui]\n[tuning]\n\
                       [embeddings]\n[reranker]\n";
        let loaded: Config = toml::from_str(minimal).unwrap_or_default();
        assert_eq!(loaded.inference.kv_sliding_window, 0);
        assert_eq!(loaded.inference.kv_heavy_sink, 4);
        assert_eq!(loaded.inference.lock_usm_mb, 1024);
        assert_eq!(loaded.tuning.optimize_for, "throughput");

        // Round-trip preserves explicit values.
        let mut c2 = Config::default();
        c2.inference.kv_sliding_window = 4096;
        c2.inference.kv_heavy_hitter = 1024;
        c2.inference.kv_heavy_sink = 8;
        c2.inference.lock_usm = true;
        c2.inference.lock_usm_mb = 2048;
        c2.tuning.optimize_for = "watts".to_string();
        let s = toml::to_string(&c2).unwrap();
        let back: Config = toml::from_str(&s).unwrap();
        assert_eq!(back.inference.kv_sliding_window, 4096);
        assert_eq!(back.inference.kv_heavy_hitter, 1024);
        assert_eq!(back.inference.kv_heavy_sink, 8);
        assert!(back.inference.lock_usm);
        assert_eq!(back.inference.lock_usm_mb, 2048);
        assert_eq!(back.tuning.optimize_for, "watts");
    }

    #[test]
    fn validate_rejects_both_sources() {
        let mut c = Config::default();
        c.model.path = Some("a.gguf".into());
        c.model.hub = Some("a/b:c".into());
        assert!(validate(&c).is_err());
    }

    #[test]
    fn validate_rejects_both_embeddings_sources() {
        let mut c = Config::default();
        c.embeddings.path = Some("e.gguf".into());
        c.embeddings.hub = Some("a/b:e.gguf".into());
        assert!(validate(&c).is_err());
        // Either alone is fine.
        c.embeddings.hub = None;
        assert!(validate(&c).is_ok());
    }

    #[test]
    fn validate_rejects_both_reranker_sources() {
        let mut c = Config::default();
        c.reranker.path = Some("r.gguf".into());
        c.reranker.hub = Some("a/b:r.gguf".into());
        assert!(validate(&c).is_err());
        c.reranker.path = None;
        assert!(validate(&c).is_ok());
    }

    #[test]
    fn changeset_detects_embeddings_reranker_prompts_profiles() {
        // Edits touching only these sections must still be detected + notified
        // (previously diff()/any() ignored them, so the snapshot updated
        // silently and no ConfigDelta was broadcast).
        let base = Config::default();

        let mut b = base.clone();
        b.embeddings.hub = Some("a/b:e.gguf".into());
        let cs = ChangeSet::diff(&base, &b);
        assert!(cs.embeddings && cs.any());

        let mut b = base.clone();
        b.reranker.hub = Some("a/b:r.gguf".into());
        let cs = ChangeSet::diff(&base, &b);
        assert!(cs.reranker && cs.any());

        let mut b = base.clone();
        b.system_prompts.push(SystemPrompt {
            name: "x".into(),
            body: "y".into(),
            default_for_model: String::new(),
        });
        let cs = ChangeSet::diff(&base, &b);
        assert!(cs.system_prompts && cs.any());

        let mut b = base.clone();
        b.profiles.push(ProfileOverride {
            name: "p".into(),
            ..Default::default()
        });
        let cs = ChangeSet::diff(&base, &b);
        assert!(cs.profiles && cs.any());
    }

    #[test]
    fn changeset_detects_inference_change() {
        let a = Config::default();
        let mut b = Config::default();
        b.inference.n_gpu_layers = 99;
        let cs = ChangeSet::diff(&a, &b);
        assert!(cs.inference);
        assert!(!cs.server);
        assert!(cs.requires_model_reload());
        assert!(!cs.inference_budget_only);
    }

    #[test]
    fn changeset_budget_only_change_hot_applies() {
        // Touching ONLY moe_expert_cache_mb is the elastic-budget
        // class: flagged, and exempt from the model-reload demand.
        let a = Config::default();
        let mut b = Config::default();
        b.inference.moe_expert_cache_mb = 4096;
        let cs = ChangeSet::diff(&a, &b);
        assert!(cs.inference);
        assert!(cs.inference_budget_only);
        assert!(!cs.requires_model_reload());
    }

    #[test]
    fn changeset_budget_plus_other_field_still_reloads() {
        let a = Config::default();
        let mut b = Config::default();
        b.inference.moe_expert_cache_mb = 4096;
        b.inference.ctx_size = 4096;
        let cs = ChangeSet::diff(&a, &b);
        assert!(cs.inference);
        assert!(!cs.inference_budget_only);
        assert!(cs.requires_model_reload());
    }

    #[test]
    fn validate_rejects_both_tiers_disabled() {
        let mut c = Config::default();
        // Either tier alone is fine.
        c.inference.cpu_enabled = false;
        c.inference.gpu_enabled = true;
        assert!(validate(&c).is_ok());
        c.inference.cpu_enabled = true;
        c.inference.gpu_enabled = false;
        assert!(validate(&c).is_ok());
        // Both off leaves no compute tier — rejected.
        c.inference.cpu_enabled = false;
        c.inference.gpu_enabled = false;
        assert!(validate(&c).is_err());
    }

    #[test]
    fn validate_reasoning_format() {
        let mut c = Config::default();
        assert_eq!(c.server.reasoning_format, "auto");
        for f in ["auto", "deepseek", "none", "None", " AUTO "] {
            c.server.reasoning_format = f.into();
            assert!(validate(&c).is_ok(), "{f} should be valid");
        }
        c.server.reasoning_format = "raw".into();
        assert!(validate(&c).is_err());
    }

    #[test]
    fn compaction_defaults_and_validation() {
        let mut c = Config::default();
        // Off for API clients (they compact their own history); on for rustllama's UIs.
        assert_eq!(c.server.compaction, "off");
        assert_eq!(c.ui.compaction, "summarize");
        // RUSTLLAMA.md: on for rustllama's UIs, AUTO budget.
        assert!(c.ui.rustllama_md);
        assert_eq!(c.ui.rustllama_md_max_tokens, 0);
        for v in ["off", "truncate", "summarize", " Summarize ", "on"] {
            c.server.compaction = v.into();
            assert!(validate(&c).is_ok(), "{v} should be valid");
        }
        c.server.compaction = "sometimes".into();
        assert!(validate(&c).is_err());
        c.server.compaction = "off".into();
        c.ui.compaction = "always".into();
        assert!(validate(&c).is_err());
        let c: Config = toml::from_str(
            "[server]
compaction = \"truncate\"
",
        )
        .unwrap();
        assert_eq!(c.server.compaction, "truncate");
        assert_eq!(c.ui.compaction, "summarize");
    }

    #[test]
    fn mcp_servers_parse_and_validate() {
        let c: Config = toml::from_str(
            r#"
            [server]
            mcp_request_urls = true

            [[mcp_servers]]
            label = "docs"
            command = "npx"
            args = ["-y", "server-filesystem", "/srv"]
            env = { DEBUG = "1" }

            [[mcp_servers]]
            label = "search"
            url = "https://mcp.example.com/mcp"
            headers = { Authorization = "Bearer t" }
            allowed_tools = ["search"]
            require_approval = "never"
            "#,
        )
        .unwrap();
        assert!(validate(&c).is_ok());
        assert!(c.server.mcp_request_urls);
        assert_eq!(c.mcp_servers.len(), 2);
        assert_eq!(c.mcp_servers[0].require_approval, "always");
        assert!(c.mcp_servers[0].enabled);
        assert_eq!(c.mcp_servers[0].env["DEBUG"], "1");
        assert_eq!(c.mcp_servers[1].headers["Authorization"], "Bearer t");
        assert!(!Config::default().server.mcp_request_urls);

        let mut bad = c.clone();
        bad.mcp_servers[1].label = "docs".into();
        assert!(validate(&bad).is_err(), "duplicate label");
        let mut bad = c.clone();
        bad.mcp_servers[0].url = "http://x".into();
        assert!(validate(&bad).is_err(), "both url and command");
        let mut bad = c.clone();
        bad.mcp_servers[0].command.clear();
        assert!(validate(&bad).is_err(), "neither url nor command");
        let mut bad = c;
        bad.mcp_servers[0].require_approval = "sometimes".into();
        assert!(validate(&bad).is_err());
    }

    #[test]
    fn keep_alive_parses_like_ollama() {
        use std::time::Duration;
        let d = |s: f64| Some(KeepAlive::For(Duration::from_secs_f64(s)));
        assert_eq!(parse_keep_alive("5m"), d(300.0));
        assert_eq!(parse_keep_alive("1h30m"), d(5400.0));
        assert_eq!(parse_keep_alive("1.5h"), d(5400.0));
        assert_eq!(parse_keep_alive("90s"), d(90.0));
        assert_eq!(parse_keep_alive("250ms"), d(0.25));
        assert_eq!(parse_keep_alive("300"), d(300.0));
        assert_eq!(parse_keep_alive(" 0 "), d(0.0));
        assert_eq!(parse_keep_alive("0s"), d(0.0));
        assert_eq!(parse_keep_alive("-1"), Some(KeepAlive::Forever));
        assert_eq!(parse_keep_alive("-1m"), Some(KeepAlive::Forever));
        for bad in ["", "5x", "m", "5m3", "--1", "1h-5m", "five"] {
            assert_eq!(parse_keep_alive(bad), None, "{bad:?}");
        }
        let mut c = Config::default();
        assert_eq!(c.server.keep_alive, "-1");
        assert!(validate(&c).is_ok());
        c.server.keep_alive = "soon".into();
        assert!(validate(&c).is_err());
        // TOML takes a string or a bare number of seconds.
        let c: Config = toml::from_str("[server]\nkeep_alive = 600\n").unwrap();
        assert_eq!(c.server.keep_alive, "600");
        let c: Config = toml::from_str("[server]\nkeep_alive = \"10m\"\n").unwrap();
        assert_eq!(parse_keep_alive(&c.server.keep_alive), d(600.0));
    }

    #[test]
    fn validate_multi_gpu_mode() {
        let mut c = Config::default();
        // Default (unset) is valid.
        assert!(c.inference.multi_gpu.is_none());
        assert!(validate(&c).is_ok());
        // Each known mode is accepted (case-insensitive).
        for m in ["off", "pp", "tp", "cp", "ep", "PP", "Tp", "CP", "EP"] {
            c.inference.multi_gpu = Some(m.into());
            assert!(validate(&c).is_ok(), "mode {m} should be valid");
        }
        // An unknown mode is rejected.
        c.inference.multi_gpu = Some("hybrid".into());
        assert!(validate(&c).is_err());
    }

    #[test]
    fn resolved_kv_dtype_overrides_and_falls_back() {
        // `k_dtype` overrides `kv_dtype` when set; otherwise the single
        // effective dtype falls back to `kv_dtype`. The engine couples K/V
        // into one `KvLayer` per dtype, so this one dtype is authoritative
        // (there is no separate `v_dtype` to reconcile anymore).
        let mut c = Config::default();
        c.inference.kv_dtype = "f32".into();
        // No override → falls back to kv_dtype.
        assert_eq!(c.inference.resolved_kv_dtype(), "f32");
        assert!(validate(&c).is_ok());
        // k_dtype override wins.
        c.inference.k_dtype = Some("q8_0".into());
        assert_eq!(c.inference.resolved_kv_dtype(), "q8_0");
        assert!(validate(&c).is_ok());
    }

    #[test]
    fn n_gpu_layers_override_sentinel() {
        let mut c = Config::default();
        // Default is the AUTO sentinel ⇒ no override.
        assert_eq!(c.inference.n_gpu_layers_override(), None);
        c.inference.n_gpu_layers = 16;
        assert_eq!(c.inference.n_gpu_layers_override(), Some(16));
        c.inference.n_gpu_layers = 0;
        assert_eq!(c.inference.n_gpu_layers_override(), Some(0));
    }

    #[test]
    fn validate_rejects_bad_memory_budget_mode() {
        let mut c = Config::default();
        c.inference.memory_budget = "yes-please".into();
        assert!(validate(&c).is_err());
        c.inference.memory_budget = "AUTO".into();
        assert!(validate(&c).is_ok());
        c.inference.memory_budget = "manual".into();
        assert!(validate(&c).is_ok());
    }

    #[test]
    fn apply_profile_overrides_only_specified_keys() {
        // A profile that only touches `[server].port` and
        // `[inference].ctx_size` must leave every other base field
        // unchanged. Pins the partial-override semantics — full
        // replacement would be surprising and would force users to
        // re-specify every default when they want to bump one knob.
        let mut cfg = Config::default();
        cfg.profiles.push(ProfileOverride {
            name: "lan".to_string(),
            server: Some(ProfileServer {
                port: Some(11500),
                bind_addr: Some("0.0.0.0".to_string()),
                ..Default::default()
            }),
            inference: Some(ProfileInference {
                ctx_size: Some(16_384),
                ..Default::default()
            }),
            model: None,
        });

        let base_max_pending = cfg.server.max_pending_per_model;
        let base_threads = cfg.inference.threads;

        let applied = cfg.apply_profile("lan");
        assert!(applied, "profile must apply by name match");
        assert_eq!(cfg.server.port, 11500);
        assert_eq!(cfg.server.bind_addr, "0.0.0.0");
        assert_eq!(cfg.inference.ctx_size, 16_384);
        // Untouched fields preserved.
        assert_eq!(cfg.server.max_pending_per_model, base_max_pending);
        assert_eq!(cfg.inference.threads, base_threads);
    }

    #[test]
    fn apply_profile_unknown_name_is_noop_returns_false() {
        // Stale `--profile` flag in scripts should NOT crash startup.
        // The CLI logs a warning and falls back to the base config;
        // `apply_profile` returns false to give the caller the signal.
        let mut cfg = Config::default();
        let port_before = cfg.server.port;
        let applied = cfg.apply_profile("nonexistent");
        assert!(!applied);
        assert_eq!(cfg.server.port, port_before);
    }

    #[test]
    fn profile_round_trips_through_toml() {
        // Profiles must serialize / deserialize cleanly so `config
        // edit` doesn't lose the section. Build a config with one
        // profile, write it to toml, read it back, assert equality.
        let mut cfg = Config::default();
        cfg.profiles.push(ProfileOverride {
            name: "work".to_string(),
            server: Some(ProfileServer {
                concurrency: Some(4),
                ..Default::default()
            }),
            ..Default::default()
        });
        let s = toml::to_string(&cfg).expect("serialize");
        let reloaded: Config = toml::from_str(&s).expect("deserialize");
        assert_eq!(reloaded.profiles.len(), 1);
        assert_eq!(reloaded.profiles[0].name, "work");
        assert_eq!(
            reloaded.profiles[0].server.as_ref().unwrap().concurrency,
            Some(4),
        );
    }
}
