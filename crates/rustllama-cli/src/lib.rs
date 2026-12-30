//! rustllama CLI subcommand dispatcher.

use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand};

mod gpu_parity;
mod session;
#[cfg(feature = "tui")]
mod tui_chat;

#[derive(Parser, Debug)]
#[command(
    name = "rustllama",
    version,
    about = "Local LLM runtime — Intel (SYCL) + NVIDIA (CUDA) GPU + CPU, OpenAI-compatible server, CLI, and GUI"
)]
pub struct Cli {
    /// Path to config file. Defaults to %APPDATA%\rustllama\config.toml.
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,

    /// Activate a named profile from the loaded config. Profiles live
    /// under `[[profiles]]` in the config file; each one overrides
    /// any subset of the top-level keys (model.path, inference.*,
    /// server.*, etc.). Useful for switching between "work" and
    /// "personal" model setups without juggling separate files.
    /// Falls back to no profile (= top-level config as-is) when unset
    /// or when the named profile doesn't exist (logs a warning).
    #[arg(long, global = true)]
    pub profile: Option<String>,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Print runtime diagnostics (oneAPI, SYCL devices, paths, config validity).
    Doctor {
        /// Run an end-to-end SYCL kernel smoke test (RMSNorm against
        /// a known input) on a host with a real Intel GPU + Level Zero /
        /// OpenCL runtime. Reports PASS/FAIL/SKIPPED so the user can
        /// verify GPU dispatch works before plumbing it into a model
        /// load. SKIPPED when no SYCL device is present (SYCL is always
        /// compiled in — there is no build flag to toggle).
        #[arg(long, default_value_t = false)]
        sycl_smoke: bool,
        /// Run the SYCL kernel parity + stability harness: every SYCL
        /// kernel family (packed matvecs, fused gate_up, the flash-
        /// attention chains) against its CPU reference on identical
        /// inputs, each probe in its own subprocess so a kernel that
        /// crashes or hangs the device (observed: DEVICE_LOST on
        /// Level Zero for IQ2/IQ3 matvecs) only takes its child down.
        /// Prints a per-kernel OK / MISCOMPUTE / KERNEL_ERR / CRASH /
        /// HANG matrix for the backend the launch PATH selects.
        #[arg(long, default_value_t = false)]
        sycl_parity: bool,
        /// Internal: run a single named parity probe in-process and
        /// print its machine-readable result line. Spawned by
        /// `--sycl-parity`; not for direct use.
        #[arg(long, hide = true)]
        sycl_parity_probe: Option<String>,
        /// Run the native CUDA kernel parity harness: every CUDA kernel
        /// (packed matvecs PTQ1_0/Q8_0/Q4_K/Q6_K, dense matvec, rmsnorm,
        /// rope, swiglu, embedding, flash-attn decode/prefill, argmax)
        /// against its CPU reference on identical inputs. In-process
        /// (NVIDIA target); SKIPs cleanly when no CUDA device is present.
        #[arg(long, default_value_t = false)]
        cuda_parity: bool,
        /// Run the CPU kernel self-parity harness: the CPU matvec SIMD
        /// (AVX-512 / AVX2 / NEON) and rayon-parallel paths against a
        /// naive scalar reference on this host's actual CPU (f32, f16,
        /// and the PTQ1_0 ternary fastdot/batched paths). In-process
        /// (no device to lose). The scalar-only quant matvecs are the
        /// reference themselves and are covered by the SYCL/CUDA modes.
        #[arg(long, default_value_t = false)]
        cpu_parity: bool,
        /// Run the native Metal (MLX) kernel parity harness: the Apple-Metal
        /// packed-quant matvecs (all K-quants, IQ grids, IQ4, MXFP, PTQ1_0) +
        /// dense matvec + rmsnorm against their CPU reference on identical
        /// inputs. In-process (Apple-Silicon target); SKIPs cleanly off Apple
        /// Silicon (no Metal device). These kernels were authored write-blind
        /// on a non-Apple host, so this is their first real validation.
        #[arg(long, default_value_t = false)]
        metal_parity: bool,
        /// Validate the MoE tiered-expert PROMOTION path on a dedicated SYCL
        /// GPU (Intel Arc / PVC): synthesize a Q4_K expert, promote it to
        /// device USM exactly as the tier does, run the real device-resident
        /// matvec dispatch, and grade vs a CPU reference. SKIPs cleanly off
        /// dedicated-SYCL hardware (CUDA / integrated / MLX-unified / CPU),
        /// where the tier is a no-op. WRITE-BLIND: no dedicated-SYCL hardware
        /// on the author's box, so this is its first real validation.
        #[arg(long, default_value_t = false)]
        sycl_tier_parity: bool,
        /// Validate Intel NPU COMPUTE offload (Phase 5): compile a MatMul to the
        /// NPU via OpenVINO and grade it vs the CPU reference. SKIPs cleanly off
        /// NPU hardware (or without the bundled OpenVINO runtime). WRITE-BLIND:
        /// no NPU on the author's box, so this is the offload path's first real
        /// numeric validation.
        #[arg(long, default_value_t = false)]
        npu_parity: bool,
        /// Kernel benchmark: every weight format's decode matvec (one token) and
        /// prefill GEMM (`--tokens`) on synthetic 4096x4096 weights through the
        /// forward pass's own dispatch, plus the CPU attention kernels — µs, GB/s,
        /// GOPS. `--backend` picks the device (default: what `serve` would use).
        #[arg(long, default_value_t = false)]
        kernel_bench: bool,
        /// Backend for `--kernel-bench` (auto, cpu, cuda, sycl, metal, npu).
        #[arg(long, value_enum, default_value_t = BenchBackend::Auto)]
        backend: BenchBackend,
        /// Formats for `--kernel-bench`, comma-separated (default: all).
        #[arg(long, value_delimiter = ',')]
        formats: Vec<String>,
        /// Tokens in `--kernel-bench`'s prefill GEMM.
        #[arg(long, default_value_t = 512)]
        tokens: usize,
        /// Weight rows (output width) of `--kernel-bench`'s synthetic matrix — a model's
        /// own projection shape, e.g. an embedding model's 768 x 768.
        #[arg(long, default_value_t = 4096)]
        rows: usize,
        /// Weight columns (input width) of `--kernel-bench`'s matrix (a multiple of 32; a
        /// format whose blocks do not tile it is skipped).
        #[arg(long, default_value_t = 4096)]
        cols: usize,
        /// CPU worker threads for `--kernel-bench` (default: `[inference].threads`).
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Print the rustllama version.
    Version,
    /// Start the OpenAI-compatible HTTP server in the foreground.
    Serve {
        /// Model(s) to load + auto-tune at startup — path(s) to `.gguf`
        /// file(s). Repeat `--model` to load several; the FIRST becomes
        /// the server default. Overrides `[model].path` from the config.
        /// When omitted, the configured model loads (or the server starts
        /// empty and you load a model via the GUI / `POST /v1/models/load`).
        #[arg(long, value_name = "GGUF")]
        model: Vec<std::path::PathBuf>,
        /// LoRA adapter GGUF (P11) to merge into the startup model at load
        /// (Phase-1 merge-at-load: `W += (alpha/rank)·B·A` for F32/F16 base
        /// projections). Overrides `[model].lora`. Applied to the FIRST
        /// `--model` (the server default).
        #[arg(long, value_name = "GGUF")]
        lora: Option<std::path::PathBuf>,
        /// EAGLE draft-head companion GGUF (P10b) to attach to the startup
        /// model for self-speculative decoding (`eagle > MTP > n-gram > none`).
        /// Overrides `[model].eagle_head`. Applied to the FIRST `--model` (the
        /// server default) on the contiguous-KV engine (not the fused-decode
        /// paged path).
        #[arg(long, value_name = "GGUF")]
        eagle_head: Option<std::path::PathBuf>,
        /// Native .strata container for Strata's Compact Qwen4 model. When the
        /// GGUF export has placeholder expert tensors (256x1x256 shapes), this
        /// provides the real MoE expert weights from Strata's proprietary binary
        /// format. Applied to the FIRST `--model` (the server default).
        #[arg(long, value_name = "STRATA")]
        strata: Option<std::path::PathBuf>,
        /// Bind address — overrides `[server].bind_addr`. Accepts an
        /// IPv4/IPv6 literal or hostname (IPv6 needs no brackets here,
        /// e.g. `--ip ::1`). Bind `0.0.0.0` (or `::`) to expose the
        /// server on the LAN; the startup banner and `/healthz` then
        /// surface reachable URLs.
        #[arg(long)]
        ip: Option<String>,
        /// Listen port — overrides `[server].port`.
        #[arg(long)]
        port: Option<u16>,
        /// Bearer-token API key clients must present as
        /// `Authorization: Bearer <token>`. Overrides `[server].api_key`
        /// and the `RUSTLLAMA_API_KEY` env var (flag > env > config).
        /// Remote (non-loopback) requests without a valid token get 401;
        /// loopback + `/healthz` always bypass. Empty/unset = open access.
        /// Set this to use token-auth clients (e.g. OpenCode) against the
        /// server — pair it with `--ip 0.0.0.0` to expose + require it on
        /// the LAN.
        #[arg(long, value_name = "TOKEN")]
        api_key: Option<String>,
        /// Disable the CPU compute tier (GPU-only placement). Overrides
        /// `[inference].cpu_enabled`. The load FAILS with a clear error if
        /// the model + KV cache don't fit GPU memory (no silent CPU spill).
        #[arg(long, default_value_t = false)]
        no_cpu: bool,
        /// Disable the GPU compute tier (CPU-only placement). Overrides
        /// `[inference].gpu_enabled`. All weights run on the CPU/RAM tier
        /// regardless of any GPU present — the mirror of `--no-cpu`.
        /// Passing both `--no-cpu` and `--no-gpu` is an error.
        #[arg(long, default_value_t = false)]
        no_gpu: bool,
        /// Comma-separated LOGICAL-PROCESSOR indices to exclude from the CPU
        /// pool, e.g. `--disabled-cpus 8,9,10,11` to keep work off the
        /// E-cores. Overrides `[inference].disabled_cpus`. Rayon workers are
        /// pinned off these cores.
        #[arg(long, value_name = "CSV")]
        disabled_cpus: Option<String>,
        /// Require weights to live in DEDICATED GPU VRAM only (no host-RAM
        /// residency / mmap); load FAILS if they don't fit. Overrides
        /// `[inference].vram_only`. No-op + warning on unified-memory GPUs.
        #[arg(long, default_value_t = false)]
        vram_only: bool,
    },
    /// Interactive chat against a running rustllama server (line REPL, or
    /// a full-screen ncurses-style TUI with `--tui`) — OR manage saved
    /// chat history via a subcommand (`chat list` / `show` / `export` /
    /// `delete` / `search`). With no subcommand, starts the interactive
    /// chat; the flags below apply only to that interactive mode.
    Chat {
        /// Manage saved chat history instead of chatting. When present,
        /// the interactive-mode flags below are ignored.
        #[command(subcommand)]
        history: Option<ChatCmd>,
        #[arg(long)]
        system: Option<String>,
        #[arg(long)]
        model: Option<String>,
        /// Resume a saved chat: seed the interactive session with its
        /// transcript so you can keep going. A numeric value resolves to
        /// a GUI conversation id; anything else to a saved-session name
        /// (see `chat list`). The saved model is used unless `--model`
        /// overrides it.
        #[arg(long, value_name = "ID_OR_NAME")]
        resume: Option<String>,
        /// Server to chat with: another `rustllama serve` or any OpenAI-compatible
        /// endpoint (`http://host:8080`, `http://host:11434/v1`). Takes precedence over
        /// `--ip`/`--port` and `[ui].server_url`. Default: the built-in server (a
        /// rustllama server already running here, else one started in this process).
        #[arg(long)]
        base_url: Option<String>,
        /// Server IP/host to connect to. Pairs with `--port`; the missing
        /// half defaults to the live server record, else config. Ignored
        /// when `--base-url` is given.
        #[arg(long)]
        ip: Option<String>,
        /// Server port to connect to. Pairs with `--ip`. Ignored when
        /// `--base-url` is given.
        #[arg(long)]
        port: Option<u16>,
        /// Bearer token for the server (`[ui].api_key`; the built-in server
        /// takes `[server].api_key`).
        #[arg(long)]
        api_key: Option<String>,
        /// Launch the full-screen ncurses-style TUI (scrollable transcript
        /// pane + input box + status bar) instead of the line REPL.
        /// Requires a real terminal; falls back to the REPL when stdout
        /// isn't a TTY. (Built only with the `tui` feature — on by default.)
        #[arg(long, default_value_t = false)]
        tui: bool,
        /// Leave the RUSTLLAMA.md files out of this session's system prompt
        /// (`[ui].rustllama_md`, on by default; `/rustllama-md on` turns it back on).
        #[arg(long, default_value_t = false)]
        no_rustllama_md: bool,
        /// Initial sampling overrides. UNSET (the default) means the field is
        /// OMITTED from the request, so the server applies its per-model
        /// recommended sampling (e.g. Qwen3/Qwen3.5's run-on-curbing recipe) —
        /// do NOT set these just to "use defaults". When set, each is the
        /// session's starting value, still adjustable live via the `/temp`,
        /// `/top_p`, `/top_k`, `/repeat_penalty`, `/presence_penalty` commands.
        #[arg(long)]
        temperature: Option<f32>,
        #[arg(long)]
        top_p: Option<f32>,
        #[arg(long)]
        top_k: Option<u32>,
        #[arg(long)]
        repeat_penalty: Option<f32>,
        /// Presence penalty (OpenAI). The most effective knob against a
        /// reasoning model's run-on / emoji spiral. Unset ⇒ server default
        /// (Qwen3/Qwen3.5 recommend `1.0`).
        #[arg(long)]
        presence_penalty: Option<f32>,
    },
    /// One-shot embedding. Sends `input` to `POST /v1/embeddings`
    /// and prints the resulting vector. Useful for `rustllama embed
    /// "text" | tee vec.json` shell pipelines and quick smoke-test
    /// of the embedding model.
    Embed {
        /// Input text. Required unless `--stdin` is set.
        #[arg(default_value = "")]
        input: String,
        /// Read input from stdin (appended to `input` arg if both supplied).
        #[arg(long)]
        stdin: bool,
        /// Embedding model id. Defaults to the server's configured
        /// `[embeddings]` slot — `rustllama-embeddings` in practice.
        #[arg(long)]
        model: Option<String>,
        /// MRL-truncate the result vector to the first N dimensions
        /// (model must be MRL-trained for the truncated vector to be
        /// semantically valid).
        #[arg(long)]
        dimensions: Option<u32>,
        /// Emit the full EmbeddingsResponse JSON instead of just the
        /// vector. Pairs with shell pipelines: `... --json | jq .data[0].embedding`.
        #[arg(long)]
        json: bool,
        /// Print every vector element. Default: print dim + first/last 8
        /// elements + L2 norm (avoids spamming the terminal with 4096
        /// floats by default).
        #[arg(long)]
        full: bool,
        /// Override server URL (default: discover via runtime record / config).
        #[arg(long)]
        base_url: Option<String>,
    },
    /// One-shot text completion. Sends a single prompt to
    /// `POST /v1/completions` (no chat template, no REPL) and
    /// prints the generated text. Designed for scripts / CI / quick
    /// smoke tests where the interactive REPL is overhead.
    Generate {
        /// Prompt text. Required unless `--stdin` is set.
        #[arg(default_value = "")]
        prompt: String,
        /// Read the prompt from stdin (appended to `prompt` arg if both supplied).
        #[arg(long)]
        stdin: bool,
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value_t = 256)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        /// Top-p (nucleus sampling). `0.0` or `1.0` disables — keeps
        /// the full distribution. Defaults to the OpenAI baseline.
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// Top-k. `0` disables — keeps the full vocab in the
        /// candidate set. Helpful for coding models where rare
        /// tokens matter (set to 0 or a high number).
        #[arg(long, default_value_t = 0)]
        top_k: u32,
        /// Repeat penalty. `1.0` disables. Typical values are
        /// `1.05`-`1.2`; higher discourages echoing the prompt /
        /// looping on a token.
        #[arg(long, default_value_t = 1.0)]
        repeat_penalty: f32,
        #[arg(long)]
        seed: Option<u64>,
        /// FIM suffix. When set, the request becomes a fill-in-the-middle
        /// completion (server wraps prefix+suffix in the model's FIM
        /// special tokens). Requires a model with FIM tokenizer support.
        #[arg(long)]
        suffix: Option<String>,
        /// Stream tokens to stdout as they arrive (long outputs aren't
        /// a silent wait). Mutually exclusive with `--json`.
        #[arg(long)]
        stream: bool,
        /// Emit the full CompletionResponse JSON instead of just text.
        /// Pairs with shell pipelines: `rustllama generate ... --json | jq .usage`.
        #[arg(long)]
        json: bool,
        /// Override server URL (default: discover via runtime record / config).
        #[arg(long)]
        base_url: Option<String>,
    },
    /// Manage models: cache (list/rm/inspect/pull), the running server's
    /// loaded set (load/unload/default), the config default (use), and
    /// benchmarking (bench).
    #[command(subcommand)]
    Model(ModelCmd),
    /// Manage the on-disk config.
    #[command(subcommand)]
    Config(ConfigCmd),
    /// Run the autotuner for the active device + model. `tune --show`
    /// prints the current tuner-cache state (the former `tuning show`).
    Tune {
        #[arg(long)]
        device: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        thorough: bool,
        #[arg(long)]
        clear: bool,
        /// Print the current tuner-cache state for the active device
        /// (device fingerprint, cache path, per-model winners, and the
        /// live `[tuning].auto_apply_*` flags) instead of running a
        /// sweep — the former `tuning show`. Mutually exclusive with the
        /// sweep-mode flags.
        #[arg(long)]
        show: bool,
        /// Synthetic prompt length (tokens) shared by every measured
        /// sweep's prefill phase. Bigger = longer prefill, more
        /// representative of real workloads. Default 64. (The
        /// batch-size sweep uses its own fixed long prompt regardless,
        /// since it measures prefill throughput specifically.)
        #[arg(long, default_value_t = 64)]
        prompt_tokens: u32,
        /// Decode tokens per measurement run, shared by every measured
        /// sweep. Quick by default (16) — decode tok/s stabilizes within
        /// a few tokens, so 16 ranks candidates reliably; `--thorough`
        /// bumps this to 32. Pass a bigger value to override upward.
        #[arg(long, default_value_t = 16)]
        decode_tokens: u32,
        /// Repeats per candidate, shared by every measured sweep; the
        /// median score of these runs picks the winner. Quick by default
        /// (3); `--thorough` bumps this to 7. Pass a bigger value to
        /// override upward.
        #[arg(long, default_value_t = 3)]
        repeats: u32,
        /// After the kernel-LWS sweep completes and the cache is
        /// written, load the engine and run a synthetic decode pass
        /// to measure **end-to-end tok/s** with the populated cache.
        /// Reports the headline number the plan calls for as the win
        /// metric — closer to user-experienced throughput than the
        /// per-shape kernel µs the acceptance gate uses.
        ///
        /// The check loads the configured model once + runs 1 untimed
        /// warmup + `--repeats` timed generations of `--decode-tokens`
        /// each. Adds ~30 s on a 7B model; default off.
        #[arg(long)]
        measure_tok_s: bool,
        /// Static placement-sweep analyzer: enumerates `n_gpu_layers`
        /// candidates that fit a given VRAM budget for the configured
        /// model, prints estimated VRAM cost per candidate and the
        /// recommended setting. Doesn't measure tok/s yet — that's a
        /// follow-up. Useful answer to "what should I set
        /// `[inference].n_gpu_layers` to for my hardware?" without
        /// guessing.
        #[arg(long)]
        placement: bool,
        /// VRAM budget in MiB for the placement sweep. Defaults to
        /// `0` = AUTO-DETECT the dispatch GPU's VRAM (CUDA → SYCL),
        /// so the sweep budgets against the REAL card. The old fixed
        /// 4 GiB default silently capped placement on any larger GPU —
        /// e.g. only ~20 of 28 layers on a 16 GiB card, leaving the
        /// rest on CPU in the decode critical path. Pass an explicit
        /// value to override (e.g. to reserve headroom on a shared
        /// box). Honored only with `--placement`.
        #[arg(long, default_value_t = 0)]
        vram_mb: u64,
        /// VRAM headroom in MiB kept free after the placement sweep
        /// fits weights + KV cache. Defaults to 256 MiB. Honored only
        /// with `--placement`.
        #[arg(long, default_value_t = 256)]
        vram_headroom_mb: u64,
        /// Context window assumed when sizing the KV-cache cost in
        /// the placement sweep. Defaults to the loaded config's
        /// `[inference].ctx_size`. Honored only with `--placement`.
        #[arg(long)]
        placement_ctx: Option<u32>,
        /// Run the dynamic measurement half of the placement sweep:
        /// load the model once, vary `n_gpu_layers` per candidate
        /// that fits the budget, time decode tok/s, pick the winner
        /// by measured throughput (not just "most-GPU that fits"
        /// — which can be slower on shared-LPDDR integrated GPUs).
        /// Slow: loads the full model + runs N candidates × `--repeats`
        /// decode runs. Honored only with `--placement`.
        #[arg(long)]
        measure: bool,
        /// Batch-size sweep: vary `[inference].batch_size` (the
        /// prefill chunk in tokens) across the candidate list and
        /// pick the value that maximizes prefill throughput on a
        /// synthetic long prompt. Mutually exclusive with the
        /// kernel-LWS sweep + `--placement`.
        #[arg(long)]
        batch_size: bool,
        /// Candidate batch sizes for the sweep, comma-separated.
        /// Defaults match the plan's prescribed grid. Honored only
        /// with `--batch-size`.
        #[arg(long, default_value = "128,256,512,1024,2048")]
        batch_candidates: String,
        /// CPU threads sweep: vary `[inference].threads` across a
        /// candidate grid and pick the value that maximizes decode
        /// tok/s. Mutually exclusive with `--placement` /
        /// `--batch-size` / the default kernel-LWS sweep.
        ///
        /// The CPU kernel layer's parallel matvec (rayon-backed) is
        /// opt-in per-call-site today (`matvec_f16_w_f32_a_parallel`).
        /// Until every hot matvec is flipped to the parallel
        /// variant, the sweep mostly measures rayon pool-init
        /// overhead — useful as a smoke test but not the full perf
        /// picture. See `install_thread_pool` in `rustllama-kernels-cpu`.
        #[arg(long)]
        threads: bool,
        /// Candidate thread counts for the sweep, comma-separated.
        /// When empty, derives the plan's grid `{1, 2, 4, ncores/2,
        /// ncores, 2*ncores}` from the host's CPU count.
        #[arg(long, default_value = "")]
        threads_candidates: String,
        /// KV-dtype sweep: try `f32 / q8_0 / tq1 / tq2 / tq4 / tq8 /
        /// nvfp4` (or a subset via `--kv-dtype-candidates`) and pick
        /// the kv_dtype that maximizes decode tok/s. Reloads the model
        /// per candidate — KV cache shape changes per dtype so a hot
        /// swap is not possible. Writes the winner to the tuner cache
        /// under `kv_dtype`; engine auto-applies on next load when
        /// `[tuning].auto_apply_kv_dtype = true`.
        #[arg(long)]
        kv_dtype: bool,
        /// KV-dtype candidates (comma-separated). Default covers every
        /// v1-supported value. Honored only with `--kv-dtype`.
        #[arg(long, default_value = KV_DTYPE_FULL_GRID)]
        kv_dtype_candidates: String,
        /// Flash-attention on/off sweep. Reuses one loaded engine
        /// (flash is a hot toggle). Writes the winner under
        /// `flash_attention`.
        #[arg(long)]
        flash_attention: bool,
        /// KV-cache layout sweep (`contiguous` vs `paged`). Reloads
        /// per candidate (cache shape changes). Paged today only
        /// supports `kv_dtype = f32`; non-F32 paged falls through as
        /// a failed candidate.
        #[arg(long)]
        kv_layout: bool,
        /// KV-layout candidates (comma-separated). Default
        /// `"contiguous,paged"`. Honored only with `--kv-layout`.
        #[arg(long, default_value = "contiguous,paged")]
        kv_layout_candidates: String,
        /// E2: sweep the flash-attention KV-length threshold to find
        /// the host-specific break-even between flash-decode and
        /// standard attention. Persists winner under `flash_kv_min`.
        /// (Decode length is clamped to 2× the largest candidate at
        /// run-time so the threshold actually affects dispatch.)
        #[arg(long)]
        flash_kv_min: bool,
        #[arg(long, default_value = "64,128,256,512,1024")]
        flash_kv_min_candidates: String,
        /// E2: sweep the prefix-cache snapshot pool depth. Persists
        /// winner under `prefix_cache_max_snapshots`.
        #[arg(long)]
        prefix_snapshots: bool,
        #[arg(long, default_value = "1,2,4,8")]
        prefix_snapshots_candidates: String,
        /// E2: sweep the paged-KV page size (token-count per page).
        /// Only meaningful when `[inference].kv_cache_layout = "paged"`.
        /// Persists winner under `kv_page_size`.
        #[arg(long)]
        kv_page_size: bool,
        #[arg(long, default_value = "8,16,32,64")]
        kv_page_size_candidates: String,
        /// E2: sweep KV_TILE for the SYCL flash-attn-v3 decode kernel.
        /// Persists winner under `flash_v3_kv_tile`. Only meaningful when
        /// a SYCL device is present; with none, every candidate measures
        /// the same CPU path.
        #[arg(long)]
        flash_v3_kv_tile: bool,
        #[arg(long, default_value = "16,32,64")]
        flash_v3_kv_tile_candidates: String,
        /// P19: criterion-free FlashAttention bench. Reports PREFILL tok/s +
        /// FLASH-DECODE tok/s for the FA-v3 and FA-v2 generations (reuses
        /// `measurement.rs` timing). Does not persist anything — a reporting
        /// aid for the FA-v3 KV-tile stage; pair with `--flash-v3-kv-tile`.
        #[arg(long)]
        flash_bench: bool,
        /// MoE placement + q★ co-execution sweep: A/B `uniform`,
        /// `experts_cpu`, and CPU/GPU expert-split candidates by
        /// measured decode tok/s (MoE models only). A non-uniform
        /// winner must beat uniform by ≥5% median. Persists winner
        /// under `moe_placement` + `moe_gpu_split_permille`; applied
        /// automatically on the next load (gated by
        /// `[tuning].auto_apply_moe_placement`).
        #[arg(long)]
        moe_placement: bool,
        /// Multi-GPU mode sweep: A/B single-device (`off`), pipeline (`pp`), and
        /// tensor (`tp`) parallelism by measured decode tok/s and persist the
        /// fastest under `multi_gpu_mode`; auto-applied on next load when
        /// `[inference].multi_gpu` is unset and `[tuning].auto_apply_multi_gpu`.
        /// SKIPs on a single-GPU host (no multi-GPU choice to make).
        #[arg(long)]
        multi_gpu: bool,
        /// MTP / NextN self-speculation A/B sweep: measure decode tok/s
        /// with MTP self-speculative decode off vs on and pick the
        /// faster arm. Hybrid + NextN-head models only; a non-capable
        /// model records `false` (nothing to tune). Persists winner
        /// under `speculative_mtp`; auto-applied on next load when
        /// `[tuning].auto_apply_speculative_mtp = true`.
        #[arg(long)]
        speculative_mtp: bool,
        /// Repeats per arm for the MTP sweep (median picks the winner).
        #[arg(long, default_value_t = 3)]
        speculative_mtp_repeats: u32,
        /// Tree-WIDTH sweep: for a model carrying MTP/NextN draft heads, measure
        /// tree-structured speculation decode tok/s across a small set of
        /// per-depth branching-width vectors (`[2]`, `[2,2]`, `[2,2,2]`, `[4,2]`,
        /// `[2,2,2,2]`, `[4,4,2]`, + the configured default) and persist the
        /// vector with the best effective tok/s under `winner_tree_widths`.
        /// Auto-applied to `[inference].speculative_tree_widths` on next load
        /// when `[tuning].auto_apply_tree_widths = true`. A model with no draft
        /// head SKIPs (nothing to tune) — the write-blind reality on public
        /// models today, so the sweep degrades to SKIP cleanly.
        #[arg(long)]
        tree_widths: bool,
        /// Repeats per candidate for the tree-width sweep (median picks the
        /// winner).
        #[arg(long, default_value_t = 3)]
        tree_widths_repeats: u32,
        /// Best-DRAFTER sweep (Magnitude parity): measure decode tok/s for every
        /// self-contained speculative-decoding strategy AVAILABLE on the model —
        /// classic (no drafter), n-gram, lookahead, plus MTP + tree when the model
        /// carries a NextN head — and pick the FASTEST. Spec decoding is lossless
        /// (every draft is target-verified ⇒ byte-identical output), so the winner
        /// is a pure speed argmax, no coherence gate. Subsumes `--speculative-mtp`
        /// (its on/off arms are the MTP/None candidates). Persists PER MODEL under
        /// `spec_strategy[<stem>]` (unlike the global MTP/tree winners), so two
        /// models on one host keep distinct winners. Auto-applied on next load when
        /// `[tuning].auto_apply_spec_strategy = true` (enables the winner, disables
        /// the other drafters). The Tree candidate uses the tuned tree-width winner,
        /// so run `--tree-widths` first (that is `tune --all`'s order).
        #[arg(long)]
        spec_strategy: bool,
        /// Repeats per candidate for the best-drafter sweep (median picks the
        /// winner).
        #[arg(long, default_value_t = 3)]
        spec_strategy_repeats: u32,
        /// Chunked-parallel SSM (DeltaNet) prefill A/B sweep: measure
        /// prefill tok/s with the chunked path off vs on and pick the
        /// faster arm. Hybrid models only; a non-hybrid model records
        /// `false` (nothing to tune). Persists winner under
        /// `ssm_prefill_chunked`; auto-applied on next load when
        /// `[tuning].auto_apply_ssm_prefill_chunked = true`.
        #[arg(long)]
        ssm_prefill_chunked: bool,
        /// Repeats per arm for the chunked-SSM-prefill sweep.
        #[arg(long, default_value_t = 3)]
        ssm_prefill_chunked_repeats: u32,
        /// P16: sweep the CPU parallel-matvec crossover (M rows) — the
        /// row-count above which a quant/f16 matvec goes rayon-parallel.
        /// Measures decode tok/s per candidate and persists the winner under
        /// `parallel_matvec_crossover` (applied on next load when
        /// `[tuning].auto_apply_perf_knobs = true`). No winner → the historical
        /// 256 default (byte-identical).
        #[arg(long)]
        parallel_matvec_crossover: bool,
        #[arg(long, default_value = "64,128,256,512,1024")]
        parallel_matvec_crossover_candidates: String,
        /// P16: sweep the GPU-vs-CPU matvec FLOP crossover — a matvec below this
        /// FLOP count stays on CPU. Measures decode tok/s per candidate and
        /// persists the winner under `matvec_min_flops`. No winner → `0` (no
        /// threshold — every matvec GPU-eligible, byte-identical).
        #[arg(long)]
        matvec_min_flops: bool,
        #[arg(long, default_value = "0,1048576,4194304,16777216,67108864")]
        matvec_min_flops_candidates: String,
        /// P16: sweep the DeltaNet prefill chunk LENGTH (the tuner previously
        /// only toggled the chunked path on/off). Hybrid models only; measures
        /// prefill tok/s per candidate and persists the winner under `ssm_chunk`.
        /// No winner → the historical 64 default (byte-identical).
        #[arg(long)]
        ssm_chunk: bool,
        #[arg(long, default_value = "32,64,128,256")]
        ssm_chunk_candidates: String,
        /// Repeats per candidate for the P16 numeric perf-knob sweeps.
        #[arg(long, default_value_t = 3)]
        perf_knob_repeats: u32,
        /// P16: the autotune OBJECTIVE the sweeps rank candidates by —
        /// `throughput` (default, maximize tok/s) or `watts` (maximize
        /// tokens-per-joule). NOT a swept value; it selects the mode the sweeps
        /// optimize against. Overrides `RUSTLLAMA_TUNE_OPTIMIZE_FOR` /
        /// `[tuning].optimize_for` for this run (and reaches `--all` sub-stages).
        #[arg(long)]
        optimize_for: Option<String>,
        /// Decision-calibration (temperature scaling for typed
        /// decisions). Loads the model, fits a calibration temperature
        /// over the labeled decision set, and persists it to the tuner
        /// cache. Primarily exists so `tune --all` can run this stage
        /// as an isolated subprocess (fresh SYCL/USM state); rarely
        /// invoked directly.
        #[arg(long)]
        decision_calibrate: bool,
        /// Per-device perf measurement (each GPU + the CPU tier's short-
        /// synthetic decode tok/s), persisted under `per_device_perf` to
        /// feed the heat placement planner. Primarily exists so `tune --all`
        /// can run this model-reloading stage as an isolated subprocess
        /// (fresh SYCL/USM state — see Stage 1b); rarely invoked directly.
        /// Honors the shared `--prompt-tokens` / `--decode-tokens` /
        /// `--repeats` sizing.
        #[arg(long)]
        per_device_perf: bool,
        /// On-device GPU-kernel validation: run the parity probes (CUDA
        /// tensor-core GEMM, SYCL XMX) and persist a pass/fail verdict per
        /// kernel under `kernel_verdicts`, which the dispatch layer reads to
        /// AUTO-ENABLE each specialized path only where it matches the CPU
        /// reference on this machine. Primarily a `tune --all` sub-stage
        /// (Stage 1c); replaces the removed `RUSTLLAMA_FP4_TC` /
        /// `_FP8_WGMMA` / `_SYCL_XMX` env gates.
        #[arg(long)]
        validate_kernels: bool,
        /// #2 on-device activation-residency attention A/B: force the device
        /// block off then on on one f32-KV load, measure DECODE tok/s, and
        /// persist a PERF verdict (`attn:dev_resident_block`) that auto-enables
        /// the block only where it's measured faster than the host path on this
        /// device+model. CUDA-only; a `tune --all` sub-stage (Stage 1d). The
        /// block is bit-exact, so this gates on speed, not correctness.
        #[arg(long)]
        dev_attn: bool,
        /// Device-resident PREFILL block A/B (the prefill twin of `--dev-attn`):
        /// force the block off then on on one f32-KV load, measure PREFILL tok/s,
        /// and persist a PERF verdict (`prefill:dev_resident_block`) that
        /// auto-enables the block only where it's measured faster than the host
        /// prefill path on this device+model. CUDA-only; a `tune --all` sub-stage
        /// (Stage 1e). The block is bit-exact, so this gates on speed, not
        /// correctness.
        #[arg(long)]
        dev_prefill: bool,
        /// Whole-prefill-step CUDA graph A/B (the orchestration twin of
        /// `--dev-prefill`): with the device-resident block forced ON, measure
        /// PREFILL tok/s with the captured whole-step cudaGraph off then on, and
        /// persist the PERF verdict `prefill:step_cuda_graph_faster` that — ANDed
        /// with the `prefill:step_cuda_graph` parity verdict from
        /// `--validate-kernels` — auto-enables the graph only where its one-launch /
        /// one-sync replay beats the eager per-layer chain on this device+model. The
        /// graph is bit-exact to that chain, so this gates on speed, not correctness.
        /// CUDA-only; a `tune --all` sub-stage (Stage 1e-c).
        #[arg(long)]
        prefill_step_graph: bool,
        /// Software-pipelined decode-flash A/B: with the whole-decode step graph forced
        /// ON, measure DECODE tok/s with the base kernel then the pipe kernel (prefetch
        /// the next K/V to overlap load latency), reloading per arm, and persist the
        /// PERF verdict `attn:decode_pipeline_faster` that — ANDed with the
        /// `attn:decode_pipeline` parity verdict from `--validate-kernels` — auto-enables
        /// the pipe kernel only where it beats the base at decode on this device+model.
        /// The pipe kernel is bit-exact, so this gates on speed. CUDA-only; a `tune
        /// --all` sub-stage (Stage 1e-d).
        #[arg(long)]
        decode_pipeline: bool,
        /// Split-KV FUSED decode-flash A/B: with the whole-decode step graph forced ON,
        /// measure DECODE tok/s with the pipe kernel then the split-fused kernel
        /// (n_heads×n_splits blocks, one-node last-block-combine — fills a grid-starved
        /// slice), reloading per arm, and persist the PERF verdict
        /// `attn:decode_split_fused_faster` that — ANDed with the `attn:decode_splitfused`
        /// parity verdict from `--validate-kernels` — auto-enables the split kernel only
        /// where it beats the pipe baseline at decode on this device+model (split takes
        /// precedence over pipe when it wins). CUDA-only; a `tune --all` sub-stage
        /// (Stage 1e-e).
        #[arg(long)]
        decode_split_fused: bool,
        /// Fused direct-Q4_K MMQ vs int8-repack MMQ A/B: measure PREFILL ms with each
        /// (fresh load per arm, so the repack arm re-incurs its ~3.3GB reclaim-thrash) and
        /// persist the PERF verdict `gemm:q4_k_direct_faster`. Direct is the DEFAULT, so this
        /// only flips to the repack MMQ where repack is >3% faster end-to-end (a VRAM-rich
        /// card that never thrashes). CUDA-only; a first-load sub-stage (Stage 1e-g).
        #[arg(long)]
        q4k_direct: bool,
        /// Pipelined vs synchronous decode A/B (`rustllama_models::pipe_decode`: the sampled
        /// token stays on the device and step t + 1 is submitted before token t is read): one
        /// `model bench` child per arm, `RUSTLLAMA_PIPE_DECODE=1/0` greedy and
        /// `RUSTLLAMA_PIPE_DECODE_SAMPLED=1/0` sampled, and the PERF verdicts
        /// `decode:pipelined` / `decode:pipelined_sampled` = the SAME tokens AND faster
        /// decode. Metal only (the backend that implements it); a `tune --all` sub-stage
        /// (Stage 1e-h).
        #[arg(long)]
        pipe_decode: bool,
        /// FLOAT4 + depth-2-prefetch decode-flash A/B (`pipe4`): with the whole-decode
        /// step graph forced ON, measure DECODE tok/s with the split-fused kernel then
        /// pipe4 (vectorized K/V loads + register prefetch that hide the ~87%
        /// load-latency the per-position loop spends on K/V), reloading per arm, and
        /// persist the PERF verdict `attn:decode_flash_pipe4_faster` that — ANDed with
        /// the `attn:decode_flash_pipe4` parity verdict from `--validate-kernels` —
        /// auto-enables pipe4 only where it beats the split-fused baseline at decode on
        /// this device+model (pipe4 takes precedence over split-fused when it wins; the
        /// win grows with context). CUDA-only, head_dim % 128 == 0; a `tune --all`
        /// sub-stage (Stage 1e-f).
        #[arg(long)]
        decode_flash_pipe4: bool,
        /// Whole-mirror f16 KV decode A/B (ships the built-but-inert
        /// `attn:kv_mirror_f16` mirror where it wins): force the shared attention KV
        /// mirror f32 then f16 on one f32-KV-storage load, measure DECODE tok/s, and
        /// persist the PERF verdict `attn:kv_mirror_f16_faster` that (with the
        /// correctness verdict) auto-enables the f16 mirror only where it's measured
        /// faster — i.e. where the attention is grid-starved and halving the KV
        /// byte-stream speeds decode. CUDA-only; a `tune --all` sub-stage
        /// (Stage 1e-b). The accepted prefill cost is not measured here.
        #[arg(long)]
        kv_mirror_f16: bool,
        /// Whole-mirror Q8_0 KV decode A/B (the `attn:kv_mirror_q8` mirror): force the
        /// shared attention KV mirror f16 then Q8 on one f32-KV-storage load, measure
        /// DECODE tok/s, and persist the PERF verdict `attn:kv_mirror_q8_faster` that
        /// (with the correctness verdict) auto-enables the Q8 mirror only where it's
        /// measured faster. The Q8 decode flash dequantizes codes+scales per K/V read, so
        /// at a short (L2-resident) mirror it is compute-bound and SLOWER than f16; it can
        /// win only where the mirror is DRAM-bandwidth-bound (long context), so this A/Bs
        /// decode at a representative depth. CUDA-only; fail-closed.
        #[arg(long)]
        kv_mirror_q8: bool,
        /// Sweep the MoE tiered-expert VRAM margin (the headroom reserved below
        /// free VRAM when projecting the expert-promotion budget) and persist the
        /// per-model margin with the best decode tok/s. A smaller margin promotes
        /// more experts to GPU device memory (faster) until paging thrash; the
        /// sweep reloads per margin and keeps the sweet spot. CUDA / dedicated-
        /// SYCL MoE only; a `tune --all` sub-stage (Stage 5b).
        #[arg(long)]
        moe_vram_margin: bool,
        /// Autotune the CacheBlend recompute ratio: measure the SMALLEST ratio
        /// whose blended next-token distribution stays coherent (cosine vs a
        /// full prefill) on synthetic multi-chunk contexts, and persist it per
        /// model under `cacheblend_recompute_ratio`. The serve path applies it
        /// to RAG `documents` requests when `[tuning].auto_apply_cacheblend` is
        /// on. A `tune --all` sub-stage (Stage 2b). Dense F32-KV models only.
        #[arg(long)]
        cacheblend: bool,
        /// Continuous-batching A/B: measure SINGLE-STREAM (one request, no
        /// concurrency) prefill+decode tok/s on the continuous-batching
        /// `PagedBatchEngine` vs the contiguous `ContiguousEngine`, and persist the
        /// faster-for-single-stream engine under `batching_engine`. ADVISORY:
        /// the contiguous engine is the serve DEFAULT and the paged engine is
        /// opt-in via an explicit `[server].fused_decode = true`, so this A/B no
        /// longer flips serve to paged automatically — it is surfaced in
        /// `config show` as the measured recommendation. A `tune --all`
        /// sub-stage (Stage 4b).
        #[arg(long)]
        batching: bool,
        /// **Comprehensive autotune**: run every sweep in coordinate-
        /// descent order — kernel LWS → kv_dtype → flash_attention →
        /// kv_cache_layout → placement → batch_size → threads — and
        /// persist every winner to the cache. Earlier winners feed the
        /// next stage's measurement config so the chosen value is
        /// best-given-prior-stages (greedy; not joint-optimal but
        /// converges fast on a quiet host). Total runtime ~5–30 min
        /// per model depending on `--thorough`.
        #[arg(long)]
        all: bool,
        /// With `--all`: skip stages whose winner is already cached
        /// for this `(device, model)`. Re-running `tune --all` after
        /// a previous successful run becomes near-instant — only
        /// stages that didn't complete (or whose cache entry was
        /// invalidated by a driver/device change) actually run.
        /// Defaults to `false` for backward compatibility. Pass
        /// `--skip-cached` to enable. Use `--force` to invalidate
        /// and re-run everything.
        #[arg(long)]
        skip_cached: bool,
        /// With `--all --skip-cached`: invalidate cached winners
        /// for the current `(device, model)` and re-run every stage
        /// from scratch. Useful after a driver upgrade if you
        /// suspect the cached values are stale.
        #[arg(long)]
        force: bool,
    },
    /// Re-quantize a GGUF model file to a smaller target dtype.
    /// Reads any of the 26 supported quant formats; writes any of
    /// the encoder-supported targets (Q4_0/1, Q5_0/1, Q8_0/1, Q2/3/4/5/6/8_K,
    /// TQ1_0, TQ2_0, IQ4_NL, IQ4_XS, IQ1/IQ2/IQ3, MXFP4/6/8, FP8, Q2_0, F32, F16, BF16).
    ///
    /// Single-pass streaming: each tensor dequants → re-encodes →
    /// writes one at a time. Peak memory is one tensor's
    /// worth, not the whole model. 1D "norm"-style tensors are
    /// passed through at source dtype automatically (override via
    /// `--no-passthrough` if you really want to re-encode them).
    ///
    /// With `--to-mlx`, the output is instead an **Apple MLX** model
    /// *directory* (mlx-lm affine format): each 2-D weight is
    /// group-affine quantized (`--mlx-bits` / `--mlx-group-size`) into
    /// the `<name>.weight`/`.scales`/`.biases` triple, 1-D tensors pass
    /// through, and a `config.json` (with the `quantization` block) +
    /// copied `tokenizer.json` are written beside `model.safetensors`.
    /// `--target`/`--recipe`/`--apex`/`--imatrix` are ignored in this
    /// mode.
    Quantize {
        /// Source GGUF file.
        #[arg(long)]
        input: String,
        /// Destination. A GGUF file by default (created/truncated); with
        /// `--to-mlx` this is an MLX model **directory** (created).
        #[arg(long)]
        output: String,
        /// Write an Apple MLX affine model directory instead of a GGUF
        /// file. Changes `--output` semantics to a directory.
        #[arg(long, default_value_t = false)]
        to_mlx: bool,
        /// MLX affine bits per weight (`--to-mlx` only). One of
        /// 2,3,4,5,6,8. Default 4 (the mlx-lm default).
        #[arg(long, default_value_t = 4)]
        mlx_bits: u32,
        /// MLX affine group size (`--to-mlx` only) — elements per
        /// (scale, bias) group along the input dim. One of 32,64,128.
        /// Default 64 (the mlx-lm default).
        #[arg(long, default_value_t = 64)]
        mlx_group_size: usize,
        /// Default target dtype for all quantizable weight tensors
        /// that no recipe or APEX rule matches. Accepts canonical
        /// ggml names (case-insensitive): q4_0, q4_1, q5_0, q5_1,
        /// q8_0, q8_1, q2_k, q3_k, q4_k, q5_k, q6_k, q8_k, tq1_0,
        /// tq2_0, iq4_nl, iq4_xs, iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s,
        /// iq3_xxs, iq3_s, mxfp4 (ours), mxfp4g (GGUF type 39, gpt-oss's),
        /// mxfp6, mxfp8, fp8, q2_0 (GGUF type 42), f32, f16, bf16. Required
        /// for the GGUF→GGUF path; ignored (and optional) with `--to-mlx`.
        #[arg(long)]
        target: Option<String>,
        /// Disable the 1D-tensor passthrough heuristic. Without
        /// this, norms / biases stay at source dtype.
        #[arg(long, default_value_t = false)]
        no_passthrough: bool,
        /// Keep the LM head (`output.weight` / `lm_head.weight` /
        /// `head.weight`) at its source dtype. Mirrors llama.cpp's
        /// `--leave-output-tensor` and the `_M` variant convention.
        #[arg(long, default_value_t = false)]
        keep_output: bool,
        /// Path to a recipe file: one rule per line as
        /// `<pattern> <dtype>` where `<pattern>` is a tensor name
        /// (exact) or a glob with `*` wildcards. Walked top-to-
        /// bottom; first matching rule per tensor wins. Comments
        /// start with `#`. Stacks with `--apex` (APEX rules are
        /// installed first, user rules override).
        #[arg(long)]
        recipe: Option<String>,
        /// Apply a built-in APEX (Adaptive Precision for EXpert
        /// models) profile. Valid tiers, in decreasing size order:
        /// `i-quality`, `quality`, `balanced`, `mini`, `nano`.
        /// Generates per-tensor + per-layer rules based on the
        /// source model's layer count. Pairs with `--target` —
        /// tensors that no APEX rule matches fall back to
        /// `--target`.
        #[arg(long)]
        apex: Option<String>,
        /// Path to an importance-matrix (`.rlim`) file produced by the
        /// `imatrix` subcommand. When set, Q2_K/Q4_K/Q5_K/IQ1_S tensors
        /// are encoded with per-input-column importance weighting,
        /// which is essential for usable ≤2-bpw quants (e.g. IQ1_S).
        /// With `RUSTLLAMA_IQ_GPU=1` the IQ1_S weighting runs on the GPU
        /// (weighted grid-search kernel); K-quants weight on CPU. Without
        /// the GPU opt-in it uses the AVX2/scalar CPU weighted encode.
        #[arg(long)]
        imatrix: Option<String>,
    },
    /// Generate an importance matrix (`.rlim`) by running a calibration
    /// corpus through a model and accumulating per-input-column
    /// mean-squared activation per weight tensor. Feed the result to
    /// `quantize --imatrix` for usable low-bpw quants (IQ1_S/Q2_K),
    /// which are incoherent without importance weighting.
    Imatrix {
        /// Model to calibrate against. Any dtype works; a
        /// higher-precision source yields a cleaner imatrix.
        #[arg(long)]
        model: String,
        /// Calibration text file (UTF-8). Tokenized, then run through
        /// prefill in `--ctx-size` windows.
        #[arg(long)]
        calibration: String,
        /// Output `.rlim` path.
        #[arg(long)]
        output: String,
        /// Max calibration tokens to process. Default 4096; enough to
        /// stabilize column statistics without a long run.
        #[arg(long, default_value_t = 4096)]
        max_tokens: u32,
        /// Prefill window size (tokens per forward chunk). Default 2048.
        #[arg(long, default_value_t = 2048)]
        ctx_size: usize,
    },
    /// Calibrate a K-cache mean-centering bias sidecar (PrismML
    /// `kv_bar` GGUF format). Runs a prompt set through the model
    /// with q4_0 KV, accumulates per-(layer, kv-head, channel) K
    /// means at cache-write time — in the whitened basis when KV
    /// whitening is active — and writes `<model stem>.kvbias.gguf`.
    /// The serve path auto-discovers that sidecar on the next load.
    /// Subtraction is exactly softmax-invariant; the win is lower
    /// q4_0 quantization error on K channels with a large mean.
    KvCalibrate {
        /// Model GGUF path. Defaults to the configured `[model].path`.
        #[arg(long)]
        model: Option<std::path::PathBuf>,
        /// Prompt file, one prompt per line (UTF-8). Defaults to a
        /// small built-in mixed-domain corpus.
        #[arg(long)]
        prompts: Option<std::path::PathBuf>,
        /// Output sidecar path. Defaults to `<model stem>.kvbias.gguf`
        /// beside the model.
        #[arg(long)]
        output: Option<std::path::PathBuf>,
        /// Context window for the calibration engine. Default 4096.
        #[arg(long, default_value_t = 4096)]
        ctx_size: usize,
    },
    /// Launch the native GUI. By default it talks to its built-in server (a rustllama
    /// server already running here, else one started in-process from this config);
    /// `--base-url` / `--ip` / `--port` or `[ui].server_url` point it at another
    /// `rustllama serve` or any OpenAI-compatible server instead.
    Gui {
        /// Server URL (`http://host:port`, `http://host:11434/v1`, ...).
        #[arg(long)]
        base_url: Option<String>,
        /// Server IP/host; pairs with `--port`.
        #[arg(long)]
        ip: Option<String>,
        /// Server port; pairs with `--ip`.
        #[arg(long)]
        port: Option<u16>,
        /// Bearer token for the server (`[ui].api_key`).
        #[arg(long)]
        api_key: Option<String>,
    },
    /// Run as a Language Server Protocol bridge over stdio. Editors
    /// that target this binary (Helix, Zed, Neovim with built-in LSP)
    /// get AI inline completion via the existing FIM endpoint. Point
    /// `--base-url` at a running `rustllama serve` instance.
    Lsp {
        /// Base URL of the rustllama HTTP server.
        #[arg(long, default_value = "http://127.0.0.1:11434")]
        base_url: String,
        /// Model id sent in the `model` field of `/v1/completions`. Empty
        /// means "use server default".
        #[arg(long, default_value = "")]
        model: String,
        /// Max tokens per inline completion. Editors typically want a
        /// few hundred at most.
        #[arg(long, default_value_t = 128)]
        max_tokens: u32,
        /// Sampling temperature. 0.0 (default) is greedy / deterministic
        /// — the right call for code.
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
    },
}

#[derive(Subcommand, Debug)]
pub enum ModelCmd {
    /// List cached models.
    List,
    /// Download a GGUF, or a whole safetensors / MLX model directory, from
    /// HuggingFace into the local cache.
    Pull {
        /// `owner/repo:filename` (a GGUF), or `owner/repo` (a model directory:
        /// mlx-community checkpoints, unquantized HF models).
        hub_ref: String,
    },
    /// Remove a cached model file from disk.
    Rm { hub_ref_or_path: String },
    /// Set the active model in the config (`[model].path`).
    Use { hub_ref_or_path: String },
    /// Print GGUF metadata for a model file: architecture, quantization,
    /// context length, layer count, vocab, tensor stats. Use `--tensors`
    /// to dump the full tensor table.
    Inspect {
        /// Local `.gguf` path. (Not a hub ref — use `model pull` first.)
        path: std::path::PathBuf,
        /// Print every tensor name, shape, and dtype.
        #[arg(long)]
        tensors: bool,
        /// Emit machine-readable JSON instead of the human-readable
        /// summary. Handy for the future GUI's model card.
        #[arg(long)]
        json: bool,
    },
    /// Load a model into the running server WITHOUT making it the
    /// default (`POST /v1/models/load`). Route to it explicitly via the
    /// `model` field on requests, or promote it later with
    /// `model default`. The target is a HuggingFace ref
    /// (`owner/repo:filename`, cached — `model pull` first) or an
    /// absolute `.gguf` path.
    Load {
        /// Hub ref `owner/repo:filename` or absolute path to a `.gguf`.
        target: String,
        /// Override server URL (default: discover via runtime record / config).
        #[arg(long)]
        base_url: Option<String>,
        /// Context length for the freshly-loaded model.
        #[arg(long)]
        ctx_size: Option<usize>,
        /// KV-cache dtype: `f32` (default) or `q8_0`.
        #[arg(long)]
        kv_dtype: Option<String>,
    },
    /// Unload a model from the running server, freeing its RAM/VRAM. The
    /// current default model can't be unloaded — promote another with
    /// `model default <id>` first.
    Unload {
        /// The loaded model's id (see `model list` / `model default`).
        id: String,
        /// Override server URL (default: discover via runtime record / config).
        #[arg(long)]
        base_url: Option<String>,
    },
    /// Change the running server's default model, loading it first if
    /// needed (`POST /v1/models/load` then `POST /v1/models/default`).
    /// In-flight requests against the old default finish normally. The
    /// target is a HuggingFace ref (`owner/repo:filename`, cached) or an
    /// absolute `.gguf` path.
    Default {
        /// Hub ref `owner/repo:filename` or absolute path to a `.gguf`.
        target: String,
        /// Override server URL (default: discover via runtime record / config).
        #[arg(long)]
        base_url: Option<String>,
        /// Context length for the freshly-loaded model.
        #[arg(long)]
        ctx_size: Option<usize>,
        /// KV-cache dtype: `f32` (default) or `q8_0`.
        #[arg(long)]
        kv_dtype: Option<String>,
    },
    /// Synthetic prefill + decode benchmark against the configured
    /// model. Reports prefill latency, decode tok/s, and total wall
    /// time so the user can empirically check whether perf knobs
    /// (`flash_attention`, `kv_dtype`, SYCL dispatch) actually help.
    Bench {
        /// Override `[model].path` for this run only — bench a specific
        /// cached GGUF without editing config.toml. Composes with the
        /// flash/kv_dtype/ctx_size overrides.
        #[arg(long)]
        model: Option<String>,
        /// Toggle flash-attention for this run; defaults to the
        /// config value.
        #[arg(long)]
        flash: Option<bool>,
        /// Override `[inference].kv_dtype`. Useful for A/B'ing
        /// memory + speed across f32 / q8_0 / tq* / nvfp4 without
        /// editing the config.
        #[arg(long)]
        kv_dtype: Option<String>,
        /// Context window for the benchmark. Defaults to
        /// `[inference].ctx_size`.
        #[arg(long)]
        ctx_size: Option<usize>,
        /// Number of synthetic prompt tokens to prefill. Default 512.
        #[arg(long, default_value_t = 512)]
        prompt_tokens: u32,
        /// Number of tokens to decode. Default 64.
        #[arg(long, default_value_t = 64)]
        decode_tokens: u32,
        /// Number of repeats; reports min/median/max of each stage.
        /// Default 3.
        #[arg(long, default_value_t = 3)]
        repeats: u32,
        /// Compute backend to measure. `auto` runs what `serve` would; any other
        /// value switches the remaining backends' dispatch off for this run and
        /// fails if the requested one is not present (never silently measures a
        /// different device).
        #[arg(long, value_enum, default_value_t = BenchBackend::Auto)]
        backend: BenchBackend,
        /// CPU worker threads for this run (default: `[inference].threads`, 0 =
        /// one per logical processor).
        #[arg(long)]
        threads: Option<usize>,
        /// Time the prefill as llama-bench's ppN does: no LM head for the last
        /// prompt token (its logits come back zero and the decode starts from
        /// token 0). By default the prefill includes it — serving samples the first
        /// completion token from that row.
        #[arg(long)]
        no_head: bool,
        /// Decode with this sampler instead of the plain argmax (each defaults to off:
        /// temperature 0, no top-k / top-p / min-p, no penalty, seed 0).
        #[arg(long)]
        temperature: Option<f32>,
        #[arg(long)]
        top_k: Option<u32>,
        #[arg(long)]
        top_p: Option<f32>,
        #[arg(long)]
        min_p: Option<f32>,
        #[arg(long)]
        repeat_penalty: Option<f32>,
        #[arg(long)]
        presence_penalty: Option<f32>,
        #[arg(long)]
        frequency_penalty: Option<f32>,
        #[arg(long)]
        seed: Option<u64>,
        /// Native .strata container for Strata's Compact Qwen4 model. When the
        /// GGUF export has placeholder expert tensors (256x1x256 shapes), this
        /// provides the real MoE expert weights from Strata's proprietary binary
        /// format.
        #[arg(long, value_name = "STRATA")]
        strata: Option<std::path::PathBuf>,
    },
}

/// The compute backend `model bench` measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum BenchBackend {
    /// What `serve` would use: CUDA, else SYCL, else Metal, else the CPU (the NPU
    /// where its verdicts enable it).
    Auto,
    /// The CPU kernels alone (x86_64 AVX2 / AVX-512, aarch64 NEON): every GPU and
    /// NPU dispatch off.
    Cpu,
    /// NVIDIA CUDA (SYCL, Metal and the NPU off).
    Cuda,
    /// An Intel SYCL GPU (CUDA, Metal and the NPU off).
    Sycl,
    /// Apple Metal / MLX (CUDA, SYCL and the NPU off).
    Metal,
    /// The CPU with the prefill GEMMs on the NPU (Intel OpenVINO / AMD Ryzen AI)
    /// wherever its correctness verdict passed; GPUs off.
    Npu,
}

/// Subcommands for `rustllama chat` that manage saved chat history —
/// a unified view over BOTH stores: REPL-saved sessions (created via
/// `/save_session`, keyed by name) and the GUI's sqlite conversations
/// (the `/api/conversations` store, keyed by numeric id). Commands that
/// take an identifier resolve a purely-numeric value to a conversation
/// id and anything else to a session name. (Conversation access needs
/// the `history` feature; on a slim build those paths report so.)
#[derive(Subcommand, Debug)]
pub enum ChatCmd {
    /// List saved chat history — both saved sessions and conversations,
    /// newest first.
    List {
        /// Emit machine-readable JSON instead of the tabular view.
        #[arg(long)]
        json: bool,
    },
    /// Print one chat's transcript. A numeric ID is a conversation; any
    /// other value is a saved-session name.
    Show {
        /// Conversation id (numeric) or saved-session name.
        id: String,
        /// Render as plain text (default) or markdown.
        #[arg(long, value_parser = ["text", "markdown"], default_value = "text")]
        format: String,
    },
    /// Search saved sessions for a substring (case-insensitive). Prints
    /// every (session, message) hit so users can grep their chat history.
    Search {
        query: String,
        /// Limit to sessions whose name contains this substring.
        #[arg(long)]
        name: Option<String>,
        /// Match case-sensitively. Default is case-insensitive.
        #[arg(long)]
        case_sensitive: bool,
    },
    /// Delete a chat. A numeric ID is a conversation; any other value is
    /// a saved-session name. Pass the exact identifier to avoid accidents.
    Delete {
        /// Conversation id (numeric) or saved-session name.
        id: String,
    },
    /// Export one chat to a file. A numeric ID is a conversation; any
    /// other value is a saved-session name. Markdown is the friendly
    /// transcript; JSON is the raw on-disk shape.
    Export {
        /// Conversation id (numeric) or saved-session name.
        id: String,
        #[arg(long, value_parser = ["markdown", "md", "json"], default_value = "markdown")]
        format: String,
        /// Output path. If omitted, writes to stdout.
        #[arg(long)]
        out: Option<std::path::PathBuf>,
    },
}

#[derive(Subcommand, Debug)]
pub enum ConfigCmd {
    /// Print the resolved config.
    Show,
    /// Get a value at a dotted path (e.g. `inference.n_gpu_layers`).
    Get { key: String },
    /// Set a value at a dotted path.
    Set { key: String, value: String },
    /// Open the config in `$EDITOR` (falls back to notepad on Windows).
    Edit,
    /// Print the resolved config-file path.
    Path,
    /// Validate the config without starting the server. Surfaces
    /// profile-name typos, model-path mutual-exclusion errors, and
    /// other schema mismatches before they bite at startup.
    Validate {
        /// Optional profile name to apply on top of the base config
        /// before validating (matches the global `--profile` flag).
        #[arg(long)]
        profile: Option<String>,
    },
}

/// Where derived model data lives: an MLX / safetensors directory's re-lay cache
/// (`rustllama_gguf::mlx::set_relay_cache_dir`) goes beside the models, in
/// `models/.mlx-relay` — never inside the model directory, which may be read-only or a
/// Hugging Face cache. Idempotent.
pub fn init_model_caches() {
    rustllama_gguf::mlx::set_relay_cache_dir(
        rustllama_runtime::paths().cache_dir.join(".mlx-relay"),
    );
}

pub async fn run(cli: Cli) -> anyhow::Result<()> {
    // Register GPU-runtime DLL search paths first, before any SYCL
    // symbol binds (delay-loaded). Lets the CLI serve path find the
    // oneAPI DLLs without run-sycl.bat. No-op off-Windows / no toolkit.
    rustllama_runtime::ensure_gpu_dll_search_paths();
    if matches!(&cli.command, Command::Chat { history: None, .. }) {
        init_tracing_to_file("chat-server.log");
    } else {
        init_tracing();
    }
    init_model_caches();

    // GPU path wants PACKED (Raw) weights: the USM pre-upload + the fast packed
    // matvec kernel only cover `*Raw` tensors, so when a GPU is present we keep
    // weights raw process-wide (unless the user already set the env). Set here
    // at the CLI ENTRY — before `serve` spawns the mandatory-autotune
    // `tune --all` subprocess — so the SUBPROCESS inherits it too; otherwise its
    // measurement loads dequant to F16 and hybrid (DeltaNet) decode crawls on
    // CPU. CPU-only hosts keep the F16 default (faster on CPU). See
    // project-hybrid-forward-perf.
    if std::env::var_os("RUSTLLAMA_KEEP_QUANT_RAW").is_none() {
        // F18: count an MLX/Metal device (Apple Silicon) as "GPU present"
        // too — its matvec dispatch also runs the packed `*Raw` path, so a
        // dequant-to-F16 default would force it off the fast kernel. Mirrors
        // the SYCL + CUDA checks.
        let gpu_present = rustllama_kernels_sycl::device_count()
            .map(|n| n > 0)
            .unwrap_or(false)
            || rustllama_kernels_cuda::device_count() > 0
            || rustllama_kernels_mlx::device_count() > 0;
        if gpu_present {
            std::env::set_var("RUSTLLAMA_KEEP_QUANT_RAW", "1");
        }
    }

    // First thing: resolve paths (auto-detects portable mode from env
    // var or sibling `portable.flag`). Doing this before any path
    // consumer kicks in ensures everyone sees the same roots.
    let paths = rustllama_runtime::paths();
    if paths.portable {
        tracing::info!(
            data_root = %paths.cache_dir.parent().map(|p| p.display().to_string()).unwrap_or_default(),
            "portable mode active"
        );
    }

    // Install the crash-log panic hook. Tagged with the subcommand name
    // so post-mortem inspectors can tell `serve` panics from `lsp` ones.
    let tag = match &cli.command {
        Command::Version => "version",
        Command::Doctor { .. } => "doctor",
        Command::Serve { .. } => "serve",
        Command::Chat { .. } => "chat",
        Command::Generate { .. } => "generate",
        Command::Embed { .. } => "embed",
        Command::Model(_) => "model",
        Command::Config(_) => "config",
        Command::Tune { .. } => "tune",
        Command::Quantize { .. } => "quantize",
        Command::Imatrix { .. } => "imatrix",
        Command::KvCalibrate { .. } => "kv-calibrate",
        Command::Gui { .. } => "gui",
        Command::Lsp { .. } => "lsp",
    };
    rustllama_runtime::crash::install_panic_hook(env!("CARGO_PKG_VERSION"), tag);

    let config_path = cli
        .config
        .clone()
        .or_else(rustllama_config::default_config_path)
        .ok_or_else(|| anyhow::anyhow!("cannot resolve config path"))?;

    match cli.command {
        Command::Version => {
            println!("rustllama {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Command::Doctor {
            sycl_smoke,
            sycl_parity,
            sycl_parity_probe,
            cuda_parity,
            cpu_parity,
            metal_parity,
            sycl_tier_parity,
            npu_parity,
            kernel_bench,
            backend,
            formats,
            tokens,
            rows,
            cols,
            threads,
        } => {
            if kernel_bench {
                run_kernel_bench(
                    &config_path,
                    backend,
                    formats,
                    (rows, cols, tokens),
                    threads,
                )
            } else if let Some(probe) = sycl_parity_probe {
                crate::gpu_parity::run_probe(&probe)
            } else if sycl_parity {
                crate::gpu_parity::run_parent()
            } else if cuda_parity {
                crate::gpu_parity::run_cuda_parity()
            } else if cpu_parity {
                crate::gpu_parity::run_cpu_parity()
            } else if metal_parity {
                crate::gpu_parity::run_metal_parity()
            } else if sycl_tier_parity {
                crate::gpu_parity::run_sycl_tier_parity()
            } else if npu_parity {
                crate::gpu_parity::run_npu_parity()
            } else {
                doctor(&config_path, sycl_smoke).await
            }
        }
        Command::Serve {
            model,
            lora,
            eagle_head,
            strata,
            ip,
            port,
            api_key,
            no_cpu,
            no_gpu,
            disabled_cpus,
            vram_only,
        } => {
            serve(
                &config_path,
                model,
                lora,
                eagle_head,
                strata,
                ip,
                port,
                api_key,
                no_cpu,
                no_gpu,
                disabled_cpus,
                vram_only,
                cli.profile.as_deref(),
            )
            .await
        }
        Command::Chat {
            history,
            system,
            model,
            resume,
            base_url,
            ip,
            port,
            api_key,
            tui,
            no_rustllama_md,
            temperature,
            top_p,
            top_k,
            repeat_penalty,
            presence_penalty,
        } => {
            let sampling = ChatSampling {
                temperature,
                top_p,
                top_k,
                repeat_penalty,
                presence_penalty,
            };
            // A history subcommand (`chat list` / `show` / …) manages
            // saved chats instead of starting the interactive session.
            if let Some(cmd) = history {
                return run_chat_history(cmd);
            }
            // `--resume` seeds the interactive session with a saved chat's
            // transcript; the saved model fills in when `--model` is unset.
            let (initial, model) = match resume {
                Some(id_or_name) => {
                    let (msgs, model_hint) = load_resumable_chat(&id_or_name)?;
                    println!("resumed `{id_or_name}` ({} messages)", msgs.len());
                    (msgs, model.or(model_hint))
                }
                None => (Vec::new(), model),
            };
            // The server: `--base-url` / `--ip` / `--port`, `[ui].server_url`, else the
            // built-in one (running here already, or started by `connect`).
            let target = resolve_chat_target(
                &config_path,
                base_url,
                ip,
                port,
                api_key,
                cli.profile.clone(),
            );
            if tui {
                // TUI needs a real terminal; fall back to the REPL when
                // stdout is piped/redirected.
                use std::io::IsTerminal as _;
                let is_tty = std::io::stdout().is_terminal() && std::io::stdin().is_terminal();
                #[cfg(feature = "tui")]
                {
                    if is_tty {
                        return crate::tui_chat::run(
                            &config_path,
                            system,
                            model,
                            target,
                            initial,
                            sampling,
                            !no_rustllama_md,
                        )
                        .await;
                    }
                    eprintln!(
                        "chat --tui: stdout/stdin is not a TTY; falling back to the line REPL."
                    );
                }
                #[cfg(not(feature = "tui"))]
                {
                    let _ = is_tty;
                    eprintln!(
                        "chat --tui: this binary was built without the `tui` feature; \
                         using the line REPL."
                    );
                }
            }
            chat_repl(
                &config_path,
                system,
                model,
                target,
                initial,
                sampling,
                !no_rustllama_md,
            )
            .await
        }
        Command::Generate {
            prompt,
            stdin,
            model,
            max_tokens,
            temperature,
            top_p,
            top_k,
            repeat_penalty,
            seed,
            suffix,
            stream,
            json,
            base_url,
        } => {
            generate_oneshot(
                &config_path,
                prompt,
                stdin,
                model,
                max_tokens,
                temperature,
                top_p,
                top_k,
                repeat_penalty,
                seed,
                suffix,
                stream,
                json,
                base_url,
            )
            .await
        }
        Command::Embed {
            input,
            stdin,
            model,
            dimensions,
            json,
            full,
            base_url,
        } => {
            embed_oneshot(
                &config_path,
                input,
                stdin,
                model,
                dimensions,
                json,
                full,
                base_url,
            )
            .await
        }
        Command::Model(ModelCmd::List) => models_list(),
        Command::Model(ModelCmd::Pull { hub_ref }) => pull(&hub_ref).await,
        Command::Model(ModelCmd::Rm { hub_ref_or_path }) => models_rm(&hub_ref_or_path),
        Command::Model(ModelCmd::Use { hub_ref_or_path }) => {
            models_use(&config_path, &hub_ref_or_path)
        }
        Command::Model(ModelCmd::Inspect {
            path,
            tensors,
            json,
        }) => models_inspect(&path, tensors, json),
        Command::Model(ModelCmd::Load {
            target,
            base_url,
            ctx_size,
            kv_dtype,
        }) => {
            // `load` = register on the server without promoting to default.
            swap_model(
                &config_path,
                &target,
                base_url.as_deref(),
                ctx_size,
                kv_dtype.as_deref(),
                true, // no_default
            )
            .await
        }
        Command::Model(ModelCmd::Default {
            target,
            base_url,
            ctx_size,
            kv_dtype,
        }) => {
            // `default` = load (if needed) then promote to the server default.
            swap_model(
                &config_path,
                &target,
                base_url.as_deref(),
                ctx_size,
                kv_dtype.as_deref(),
                false, // promote to default
            )
            .await
        }
        Command::Model(ModelCmd::Unload { id, base_url }) => {
            unload_model(&config_path, &id, base_url.as_deref()).await
        }
        Command::Model(ModelCmd::Bench {
            model,
            flash,
            kv_dtype,
            ctx_size,
            prompt_tokens,
            decode_tokens,
            repeats,
            backend,
            threads,
            no_head,
            temperature,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            presence_penalty,
            frequency_penalty,
            seed,
            strata,
        }) => {
            let samp = BenchSampling {
                temperature,
                top_k,
                top_p,
                min_p,
                repeat_penalty,
                presence_penalty,
                frequency_penalty,
                seed,
            };
            rustllama_models::accel::set_bench_prefill_no_head(no_head);
            // `bench` drives synthetic decode — don't let it train the MoE
            // routed-expert usage sidecar (see the `tune` arm) — and, like llama-bench's
            // tg, decodes all `decode_tokens` whatever the model samples.
            rustllama_engine::set_synthetic_run(true);
            rustllama_engine::set_ignore_eos(true);
            bench(
                &config_path,
                cli.profile.as_deref(),
                model.as_deref(),
                flash,
                kv_dtype.as_deref(),
                ctx_size,
                prompt_tokens,
                decode_tokens,
                repeats,
                backend,
                threads,
                samp,
                strata.as_deref(),
            )
        }
        Command::Config(ConfigCmd::Show) => config_show(&config_path),
        Command::Config(ConfigCmd::Path) => {
            println!("{}", config_path.display());
            Ok(())
        }
        Command::Config(ConfigCmd::Get { key }) => config_get(&config_path, &key),
        Command::Config(ConfigCmd::Set { key, value }) => config_set(&config_path, &key, &value),
        Command::Config(ConfigCmd::Edit) => config_edit(&config_path),
        Command::Config(ConfigCmd::Validate { profile }) => {
            config_validate(&config_path, profile.as_deref().or(cli.profile.as_deref()))
        }
        Command::Tune {
            device,
            model,
            thorough,
            clear,
            show,
            prompt_tokens,
            decode_tokens,
            repeats,
            measure_tok_s,
            placement,
            vram_mb,
            vram_headroom_mb,
            placement_ctx,
            measure,
            batch_size,
            batch_candidates,
            threads,
            threads_candidates,
            kv_dtype,
            kv_dtype_candidates,
            flash_attention,
            kv_layout,
            kv_layout_candidates,
            flash_kv_min,
            flash_kv_min_candidates,
            prefix_snapshots,
            prefix_snapshots_candidates,
            kv_page_size,
            kv_page_size_candidates,
            flash_v3_kv_tile,
            flash_v3_kv_tile_candidates,
            flash_bench,
            moe_placement,
            multi_gpu,
            speculative_mtp,
            speculative_mtp_repeats,
            tree_widths,
            tree_widths_repeats,
            spec_strategy,
            spec_strategy_repeats,
            ssm_prefill_chunked,
            ssm_prefill_chunked_repeats,
            parallel_matvec_crossover,
            parallel_matvec_crossover_candidates,
            matvec_min_flops,
            matvec_min_flops_candidates,
            ssm_chunk,
            ssm_chunk_candidates,
            perf_knob_repeats,
            optimize_for,
            decision_calibrate,
            per_device_perf,
            validate_kernels,
            dev_attn,
            dev_prefill,
            prefill_step_graph,
            decode_pipeline,
            decode_split_fused,
            decode_flash_pipe4,
            q4k_direct,
            pipe_decode,
            kv_mirror_f16,
            kv_mirror_q8,
            moe_vram_margin,
            cacheblend,
            batching,
            all,
            skip_cached,
            force,
        } => {
            // Tune sweeps drive SYNTHETIC decode (fixed pseudo-token prompts).
            // Mark the process so the MoE routed-expert usage learner skips
            // this process's routing — otherwise the benchmark's non-
            // representative routing would poison the real-usage sidecar that
            // ranks which experts get promoted to the device tier.
            rustllama_engine::set_synthetic_run(true);
            // P16: the `--optimize-for` flag selects the autotune objective.
            // Promote it to the env the measurement + `resolve_optimize_for`
            // read (and that the `tune --all` subprocess stages inherit), so the
            // flag wins over config for this whole run. A user-set env is left
            // alone only when the flag is absent.
            if let Some(of) = optimize_for.as_deref() {
                match rustllama_tuner::OptimizeFor::parse(of) {
                    Some(o) => std::env::set_var("RUSTLLAMA_TUNE_OPTIMIZE_FOR", o.as_str()),
                    None => anyhow::bail!(
                        "tune --optimize-for: unrecognized objective {of:?} (expected \
                         'throughput' or 'watts')"
                    ),
                }
            }
            // `tune --show` just prints the tuner-cache state (the former
            // `tuning show`) and runs no sweep.
            if show {
                return cmd_tuning_show(&config_path);
            }
            // Name the model this run tunes, so each winner it banks is kept under
            // that model as well as system-wide — a later tune of another model then
            // leaves this one's settings alone. (An unresolvable model is left
            // unnamed; the stage that needs it reports the error.)
            {
                let cfg = rustllama_config::load(&config_path).unwrap_or_default();
                if let Ok(p) = effective_model_path(model.clone(), &cfg, &config_path) {
                    rustllama_tuner::set_tune_model(&rustllama_tuner::model_key(&p));
                }
                // Every stage prefills its synthetic prompt the way `serve` does. The
                // process cells default OFF and only `serve` / `model bench` promote the
                // config into them, so each decode A/B prefilled its 512-token prompt one
                // token at a time: a kv-mirror-f16 arm took ~4.7 s for ~1.1 s of decode
                // (Qwen3-4B, RTX 3070 Ti). The env vars still win, as in `LoadOptions`.
                if std::env::var_os("RUSTLLAMA_PREFILL_BATCHED").is_none() {
                    rustllama_models::accel::set_prefill_batched(cfg.inference.prefill_batched);
                }
                if std::env::var_os("RUSTLLAMA_PREFILL_BATCHED_HYBRID").is_none() {
                    rustllama_models::accel::set_prefill_batched_hybrid(
                        cfg.inference.prefill_batched_hybrid,
                    );
                }
            }
            // The batch-size sweep measures prefill throughput, so it uses a long
            // synthetic prompt rather than the shared `--prompt-tokens` (sized for
            // decode). Prefill chunk size is size-DEPENDENT on the device-resident
            // path (a larger chunk amortizes the prefill GEMM's weight re-reads,
            // ~1.13x pp2048 on Ampere), so a 256-token prompt would cap every
            // candidate to one chunk and hide the difference. Use the 2048-token
            // prompt in BOTH modes — the sweep now engages the batched device-
            // resident prefill, so it's ~1s/candidate here, not the old slow path.
            const BATCH_SWEEP_PROMPT_TOKENS: u32 = 2048;
            let batch_prompt_tokens = BATCH_SWEEP_PROMPT_TOKENS;
            // Quick-by-default measurement sizing for the decode sweeps.
            // `--thorough` restores the old exhaustive decode-tokens (32)
            // and repeats (7). `.max()` keeps any user override that goes
            // UPWARD (e.g. `--decode-tokens 64` / `--repeats 7`), so the
            // flags still let a user tune more precisely on demand. The
            // mandatory first-load autotune no longer passes `--thorough`,
            // so it runs quick. (The shared `--prompt-tokens` is already
            // small — it only sizes the excluded prefill + KV footprint of
            // the decode sweeps — so it needs no quick/thorough split.)
            let eff_decode_tokens = if thorough {
                decode_tokens.max(32)
            } else {
                decode_tokens
            };
            let eff_repeats = if thorough { repeats.max(7) } else { repeats };
            // Quick-by-default batch-size candidate grid. With the 2048-token prefill
            // and the device-resident path engaged, quick keeps the chunk sizes that
            // matter on that path: 512 (the shipped floor) through 2048. `--thorough`
            // runs the full user-supplied grid (default 128..=2048).
            let eff_batch_candidates: &str = if thorough {
                batch_candidates.as_str()
            } else {
                "512,1024,2048"
            };
            let exclusive = [
                placement,
                batch_size,
                threads,
                kv_dtype,
                flash_attention,
                kv_layout,
                flash_kv_min,
                prefix_snapshots,
                kv_page_size,
                flash_v3_kv_tile,
                flash_bench,
                moe_placement,
                multi_gpu,
                speculative_mtp,
                tree_widths,
                spec_strategy,
                ssm_prefill_chunked,
                parallel_matvec_crossover,
                matvec_min_flops,
                ssm_chunk,
                decision_calibrate,
                per_device_perf,
                validate_kernels,
                dev_attn,
                dev_prefill,
                prefill_step_graph,
                decode_pipeline,
                decode_split_fused,
                kv_mirror_f16,
                kv_mirror_q8,
                moe_vram_margin,
                cacheblend,
                batching,
                all,
            ]
            .iter()
            .filter(|x| **x)
            .count();
            if exclusive > 1 {
                anyhow::bail!(
                    "tune: --placement / --batch-size / --threads / --kv-dtype / \
                     --flash-attention / --kv-layout / --flash-kv-min / \
                     --prefix-snapshots / --kv-page-size / --flash-v3-kv-tile / \
                     --flash-bench / \
                     --moe-placement / --multi-gpu / --speculative-mtp / --tree-widths / \
                     --spec-strategy / \
                     --ssm-prefill-chunked / --parallel-matvec-crossover / \
                     --matvec-min-flops / --ssm-chunk / \
                     --decision-calibrate / --per-device-perf / --validate-kernels / \
                     --dev-attn / --dev-prefill / --prefill-step-graph / \
                     --decode-pipeline / --decode-split-fused / \
                     --moe-vram-margin / --cacheblend / \
                     --batching / --all \
                     are exclusive; pick at most one"
                );
            }
            if all {
                return cmd_tune_all(
                    &config_path,
                    device,
                    model,
                    thorough,
                    clear,
                    vram_mb,
                    vram_headroom_mb,
                    placement_ctx,
                    prompt_tokens,
                    eff_decode_tokens,
                    eff_repeats,
                    eff_batch_candidates,
                    batch_prompt_tokens,
                    eff_repeats,
                    &threads_candidates,
                    eff_decode_tokens,
                    eff_repeats,
                    &kv_dtype_candidates,
                    prompt_tokens,
                    eff_decode_tokens,
                    eff_repeats,
                    prompt_tokens,
                    eff_decode_tokens,
                    eff_repeats,
                    &kv_layout_candidates,
                    prompt_tokens,
                    eff_decode_tokens,
                    eff_repeats,
                    skip_cached,
                    force,
                );
            }
            if kv_dtype {
                return cmd_tune_kv_dtype(
                    &config_path,
                    model,
                    &kv_dtype_candidates,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if flash_attention {
                return cmd_tune_flash_attention(
                    &config_path,
                    model,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if kv_layout {
                return cmd_tune_kv_layout(
                    &config_path,
                    model,
                    &kv_layout_candidates,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if flash_kv_min {
                return cmd_tune_flash_kv_min(
                    &config_path,
                    model,
                    &flash_kv_min_candidates,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if prefix_snapshots {
                return cmd_tune_prefix_snapshots(
                    &config_path,
                    model,
                    &prefix_snapshots_candidates,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if kv_page_size {
                return cmd_tune_kv_page_size(
                    &config_path,
                    model,
                    &kv_page_size_candidates,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if moe_placement {
                return cmd_tune_moe_placement(
                    &config_path,
                    model,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if multi_gpu {
                return cmd_tune_multi_gpu(
                    &config_path,
                    model,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if flash_v3_kv_tile {
                return cmd_tune_flash_v3_kv_tile(
                    &config_path,
                    model,
                    &flash_v3_kv_tile_candidates,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if flash_bench {
                return cmd_tune_flash_bench(
                    &config_path,
                    model,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if speculative_mtp {
                return cmd_tune_speculative_mtp(&config_path, model, speculative_mtp_repeats);
            }
            if tree_widths {
                return cmd_tune_tree_widths(&config_path, model, tree_widths_repeats);
            }
            if spec_strategy {
                return cmd_tune_spec_strategy(&config_path, model, spec_strategy_repeats);
            }
            if ssm_prefill_chunked {
                return cmd_tune_ssm_prefill_chunked(
                    &config_path,
                    model,
                    ssm_prefill_chunked_repeats,
                );
            }
            if parallel_matvec_crossover {
                return cmd_tune_parallel_matvec_crossover(
                    &config_path,
                    model,
                    &parallel_matvec_crossover_candidates,
                    prompt_tokens,
                    eff_decode_tokens,
                    perf_knob_repeats,
                );
            }
            if matvec_min_flops {
                return cmd_tune_matvec_min_flops(
                    &config_path,
                    model,
                    &matvec_min_flops_candidates,
                    prompt_tokens,
                    eff_decode_tokens,
                    perf_knob_repeats,
                );
            }
            if ssm_chunk {
                return cmd_tune_ssm_chunk(
                    &config_path,
                    model,
                    &ssm_chunk_candidates,
                    prompt_tokens,
                    perf_knob_repeats,
                );
            }
            if decision_calibrate {
                return cmd_decision_calibrate(&config_path, model);
            }
            if per_device_perf {
                return cmd_tune_per_device_perf(
                    &config_path,
                    model,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if validate_kernels {
                return cmd_tune_validate_kernels();
            }
            if dev_attn {
                return cmd_tune_dev_attn(
                    &config_path,
                    model,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if dev_prefill {
                return cmd_tune_dev_prefill(&config_path, model, repeats);
            }
            if prefill_step_graph {
                return cmd_tune_prefill_step_graph(&config_path, model, repeats);
            }
            if decode_pipeline {
                return cmd_tune_decode_pipeline(&config_path, model, repeats);
            }
            if decode_split_fused {
                return cmd_tune_decode_split_fused(&config_path, model, repeats);
            }
            if decode_flash_pipe4 {
                return cmd_tune_decode_flash_pipe4(&config_path, model, repeats);
            }
            if q4k_direct {
                return cmd_tune_q4k_direct(&config_path, model, repeats);
            }
            if pipe_decode {
                return cmd_tune_pipe_decode(&config_path, model, repeats);
            }
            if kv_mirror_f16 {
                return cmd_tune_kv_mirror_f16(&config_path, model, repeats);
            }
            if kv_mirror_q8 {
                return cmd_tune_kv_mirror_q8(&config_path, model, repeats);
            }
            if moe_vram_margin {
                return cmd_tune_moe_vram_margin(
                    &config_path,
                    model,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                );
            }
            if cacheblend {
                return cmd_tune_cacheblend(&config_path, model);
            }
            if batching {
                return cmd_tune_batching(
                    &config_path,
                    model,
                    prompt_tokens,
                    eff_decode_tokens,
                    eff_repeats,
                );
            }
            if threads {
                return cmd_tune_threads(
                    &config_path,
                    model,
                    &threads_candidates,
                    decode_tokens,
                    repeats,
                );
            }
            if batch_size {
                cmd_tune_batch_size(
                    &config_path,
                    model,
                    eff_batch_candidates,
                    batch_prompt_tokens,
                    eff_repeats,
                )
            } else if placement {
                cmd_tune_placement(
                    &config_path,
                    model,
                    vram_mb,
                    vram_headroom_mb,
                    placement_ctx,
                    measure,
                    prompt_tokens,
                    decode_tokens,
                    repeats,
                )
            } else {
                cmd_tune(
                    &config_path,
                    device,
                    model,
                    thorough,
                    clear,
                    measure_tok_s,
                    decode_tokens,
                    repeats,
                )
            }
        }
        #[cfg(feature = "encoder")]
        Command::Quantize {
            input,
            output,
            to_mlx,
            mlx_bits,
            mlx_group_size,
            target,
            no_passthrough,
            keep_output,
            recipe,
            apex,
            imatrix,
        } => cmd_quantize(
            &input,
            &output,
            to_mlx,
            mlx_bits,
            mlx_group_size,
            target.as_deref(),
            no_passthrough,
            keep_output,
            recipe.as_deref(),
            apex.as_deref(),
            imatrix.as_deref(),
        ),
        #[cfg(not(feature = "encoder"))]
        Command::Quantize { .. } => anyhow::bail!(
            "this build was compiled without the `encoder` feature — \
             `rustllama quantize` is unavailable (use a default-features build)"
        ),
        #[cfg(feature = "encoder")]
        Command::KvCalibrate {
            model,
            prompts,
            output,
            ctx_size,
        } => cmd_kv_calibrate(&config_path, model, prompts, output, ctx_size),
        #[cfg(not(feature = "encoder"))]
        Command::KvCalibrate { .. } => anyhow::bail!(
            "this build was compiled without the `encoder` feature — \
             `rustllama kv-calibrate` is unavailable (use a default-features build)"
        ),
        Command::Imatrix {
            model,
            calibration,
            output,
            max_tokens,
            ctx_size,
        } => cmd_imatrix(&model, &calibration, &output, max_tokens, ctx_size),
        Command::Gui { .. } => {
            // The GUI is served by the desktop host binary (built with
            // `--features gui`), which intercepts `gui` before delegating
            // here. Reaching this arm means we're the headless build.
            anyhow::bail!(
                "this is a headless build with no GUI; install/run the \
                 desktop (GUI) build of rustllama to use `gui`"
            );
        }
        Command::Lsp {
            base_url,
            model,
            max_tokens,
            temperature,
        } => run_lsp(base_url, model, max_tokens, temperature),
    }
}

#[cfg(feature = "encoder")]
#[allow(clippy::too_many_arguments)]
fn cmd_quantize(
    input: &str,
    output: &str,
    to_mlx: bool,
    mlx_bits: u32,
    mlx_group_size: usize,
    target_name: Option<&str>,
    no_passthrough: bool,
    keep_output: bool,
    recipe_path: Option<&str>,
    apex_tier: Option<&str>,
    imatrix_path: Option<&str>,
) -> anyhow::Result<()> {
    use rustllama_gguf::{
        apex::{build_apex_rules, ApexTier},
        imatrix::Imatrix,
        quantize::QuantizePlan,
        recipe::parse_recipe_file,
        GgmlType, Gguf, MetadataValue,
    };

    // `--to-mlx` writes an Apple MLX affine model directory instead of a
    // GGUF file — an entirely separate produce path (GGUF dequant → MLX
    // group-affine quant → safetensors/config writer). The GGUF→GGUF
    // levers (`--target`/recipe/apex/imatrix) don't apply.
    if to_mlx {
        if target_name.is_some()
            || recipe_path.is_some()
            || apex_tier.is_some()
            || imatrix_path.is_some()
        {
            eprintln!(
                "quantize: --to-mlx ignores --target/--recipe/--apex/--imatrix \
                 (MLX uses --mlx-bits / --mlx-group-size)"
            );
        }
        return cmd_quantize_to_mlx(input, output, mlx_bits, mlx_group_size);
    }

    // GGUF → GGUF path. `--target` is required here.
    let target_name = target_name.ok_or_else(|| {
        anyhow::anyhow!(
            "quantize: --target is required for the GGUF→GGUF path \
             (or pass --to-mlx to write an MLX directory)"
        )
    })?;
    let target = parse_target_dtype(target_name)?;
    let src = Gguf::open(input)
        .map_err(|e| anyhow::anyhow!("failed to open source GGUF {input:?}: {e}"))?;

    let mut plan = QuantizePlan::uniform(target);

    // Pull layer count from source metadata for APEX. Try the
    // common architecture-prefixed key (`{arch}.block_count`); if
    // the source doesn't have one, fall back to the per-layer tensor
    // count via name pattern scan. APEX rules without a real layer
    // count gracefully no-op the layer-position gradient.
    let n_layers = infer_n_layers_from_gguf(&src);

    if let Some(tier_name) = apex_tier {
        let tier = ApexTier::parse(tier_name).ok_or_else(|| {
            anyhow::anyhow!(
                "unknown APEX tier {tier_name:?}. Valid: i-quality, quality, balanced, mini, nano"
            )
        })?;
        plan.add_rules(build_apex_rules(tier, n_layers));
        println!(
            "quantize: {} profile applied ({} blocks → {} APEX rules)",
            tier.label(),
            n_layers,
            plan.rules.len()
        );
    }

    if let Some(path) = recipe_path {
        let rules =
            parse_recipe_file(path).map_err(|e| anyhow::anyhow!("recipe parse failed: {e}"))?;
        let added = rules.len();
        plan.add_rules(rules);
        println!("quantize: loaded {added} rule(s) from recipe {path}");
    }

    // Optional importance matrix. When present, the encode runs on the
    // CPU path with per-column weighting (the GPU IQ encoder has no
    // weighted variant yet).
    let imatrix = match imatrix_path {
        Some(path) => {
            let im = Imatrix::load(path)
                .map_err(|e| anyhow::anyhow!("imatrix load failed ({path}): {e}"))?;
            println!(
                "quantize: loaded imatrix with {} tensor entr(ies) from {path} \
                 — Q2_K/Q4_K/Q5_K/IQ1_S tensors will be importance-weighted",
                im.len()
            );
            Some(im)
        }
        None => None,
    };

    // 1-D tensors (norms, biases) stay at their source dtype unless
    // `--no-passthrough` asks for them too.
    plan.keep_1d = !no_passthrough;
    if keep_output {
        plan.passthrough_prefixes.push("output.".into());
        plan.passthrough_prefixes.push("lm_head.".into());
        plan.passthrough_prefixes.push("head.".into());
    }

    let start = std::time::Instant::now();
    // Use the mmap-backed pipeline so encoded bytes flow straight
    // into the output file via memory-mapped pages — eliminates the
    // per-tensor heap-allocated `enc_buf` that the Vec-backed
    // `quantize_gguf` would otherwise hold. Peak per-tensor RAM
    // becomes whatever the OS chooses to keep resident from the
    // mapped region; on memory-tight hosts that's a few MB rather
    // than the full encoded tensor.
    //
    // `RUSTLLAMA_IQ_GPU=1` opts into the experimental SYCL GPU path
    // for IQ1_S codebook search. The encoder uploads the IQ1_S grid
    // to USM once and dispatches one batched call per delta-sign
    // per tensor. Other tensor dtypes use the existing rayon CPU
    // path. If the GPU encoder fails to initialize (no Intel SYCL
    // device, oneAPI not on PATH), we fall back to the CPU pipeline
    // automatically with a warning. **Hardware-validation pending**
    // — opt-in only.
    let stats = if let Some(im) = imatrix.as_ref() {
        // imatrix path. With RUSTLLAMA_IQ_GPU=1 we use the GPU
        // importance-weighted encoder (IQ1_S on GPU; Q2_K/Q4_K/Q5_K
        // fall to the CPU weighted encoder inside the pipeline). Without
        // the GPU opt-in (or if the encoder fails to init) we use the
        // CPU weighted pipeline.
        let use_gpu = std::env::var("RUSTLLAMA_IQ_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let gpu_encoder = if use_gpu {
            match rustllama_kernels_sycl::iq_encoder::SyclIqEncoder::new(0) {
                Ok(encoder) => {
                    println!(
                        "quantize: imatrix + IQ GPU encoder enabled (IQ1_S weighted on GPU; \
                         K-quants weighted on CPU)"
                    );
                    Some(encoder)
                }
                Err(e) => {
                    eprintln!(
                        "quantize: RUSTLLAMA_IQ_GPU=1 set but encoder unavailable ({e}); \
                         using the CPU weighted encode"
                    );
                    None
                }
            }
        } else {
            None
        };
        // P5b: GPU dequant of K-quant sources during the IQ encode is gated by
        // the on-device `dequant:gpu` verdict (fail-closed OFF), replacing the
        // removed `RUSTLLAMA_GPU_DEQUANT` env var. Read from the tuner cache
        // here (cli can't link `rustllama-models`) and passed into the
        // toolchain-free gguf pipeline.
        let gpu_dequant =
            rustllama_tuner::cached_kernel_verdict(rustllama_tuner::VERDICT_DEQUANT_GPU);
        if let Some(encoder) = gpu_encoder.as_ref() {
            rustllama_gguf::quantize::quantize_gguf_to_path_with_encoder_imatrix(
                &src,
                output,
                &plan,
                encoder,
                Some(im),
                gpu_dequant,
            )
            .map_err(|e| anyhow::anyhow!("quantize pipeline failed: {e}"))?
        } else {
            rustllama_gguf::quantize::quantize_gguf_to_path_with_imatrix(
                &src,
                output,
                &plan,
                Some(im),
            )
            .map_err(|e| anyhow::anyhow!("quantize pipeline failed: {e}"))?
        }
    } else {
        let use_gpu = std::env::var("RUSTLLAMA_IQ_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        // P5b: `dequant:gpu` verdict (fail-closed OFF) replaces RUSTLLAMA_GPU_DEQUANT.
        let gpu_dequant =
            rustllama_tuner::cached_kernel_verdict(rustllama_tuner::VERDICT_DEQUANT_GPU);
        if use_gpu {
            match rustllama_kernels_sycl::iq_encoder::SyclIqEncoder::new(0) {
                Ok(encoder) => {
                    println!("quantize: IQ GPU encoder enabled (experimental — needs hardware validation)");
                    rustllama_gguf::quantize::quantize_gguf_to_path_with_encoder(
                        &src,
                        output,
                        &plan,
                        &encoder,
                        gpu_dequant,
                    )
                    .map_err(|e| anyhow::anyhow!("quantize pipeline failed: {e}"))?
                }
                Err(e) => {
                    eprintln!(
                        "quantize: RUSTLLAMA_IQ_GPU=1 set but encoder unavailable ({e}); falling back to CPU"
                    );
                    rustllama_gguf::quantize::quantize_gguf_to_path(&src, output, &plan)
                        .map_err(|e| anyhow::anyhow!("quantize pipeline failed: {e}"))?
                }
            }
        } else {
            rustllama_gguf::quantize::quantize_gguf_to_path(&src, output, &plan)
                .map_err(|e| anyhow::anyhow!("quantize pipeline failed: {e}"))?
        }
    };
    let elapsed = start.elapsed();

    let mb_in = stats.bytes_in as f64 / (1024.0 * 1024.0);
    let mb_out = stats.bytes_out as f64 / (1024.0 * 1024.0);
    let ratio = if stats.bytes_in > 0 {
        stats.bytes_out as f64 / stats.bytes_in as f64
    } else {
        1.0
    };
    println!(
        "quantize: {} tensor(s) re-encoded, {} passthrough ({} total)",
        stats.tensors_requantized, stats.tensors_passthrough, stats.tensors_total,
    );
    println!(
        "          {:.1} MiB → {:.1} MiB ({:.1}% of original) in {:.2}s",
        mb_in,
        mb_out,
        ratio * 100.0,
        elapsed.as_secs_f64()
    );
    println!("          default target dtype: {}", target.as_str());
    let _ = GgmlType::F32;
    let _ = MetadataValue::U32(0);

    Ok(())
}

/// `rustllama quantize --to-mlx`: convert a GGUF model into an Apple
/// **MLX affine** model directory (mlx-lm / mlx-community layout). Each
/// 2-D weight whose input dim is a multiple of `group_size` is
/// group-affine quantized into the MLX `<name>.weight`/`.scales`/
/// `.biases` triple; 1-D tensors (and any 2-D weight whose input dim
/// doesn't divide `group_size`) pass through full precision. GGUF tensor
/// names are preserved, so the Phase-A MLX loader
/// (`rustllama_safetensors::load_mlx_dir`) reads them straight back.
///
/// # Caveats
///
/// - **Name fidelity.** Names are kept verbatim (`blk.0.attn_q.*`), NOT
///   rewritten to mlx-lm's HF module paths (`model.layers.0...`). The
///   file round-trips through rustllama's own loader (which keys on the
///   `.scales`/`.biases` siblings, not fixed names), but is not a
///   drop-in for upstream mlx-lm tooling until a name remap lands.
/// - **Dims > 2** (e.g. stacked MoE expert tensors) pass through as f32
///   rather than being quantized — correct but large; MoE→MLX is a
///   later slice.
/// - **Single shard.** Always one `model.safetensors`; no sharding.
/// - **Affine only.** Emits `mode="affine"`; the MXFP/NVFP4 MLX modes
///   are out of scope (the loader rejects them on read too).
#[cfg(feature = "encoder")]
fn cmd_quantize_to_mlx(
    input: &str,
    output: &str,
    bits: u32,
    group_size: usize,
) -> anyhow::Result<()> {
    use rustllama_gguf::{quantize::dequant_tensor_to_f32, Gguf};
    use rustllama_kernels_cpu::mlx_affine::quantize_mlx_affine;
    use rustllama_safetensors::{map_gguf_to_hf, write_mlx_dir, MlxFullDtype, MlxWriteTensor};

    // Geometry guards mirror the MLX affine format + the loader's
    // validate(): bits ∈ {2,3,4,5,6,8}, group_size ∈ {32,64,128}.
    if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
        anyhow::bail!("--mlx-bits {bits} invalid (want one of 2,3,4,5,6,8)");
    }
    if !matches!(group_size, 32 | 64 | 128) {
        anyhow::bail!("--mlx-group-size {group_size} invalid (want one of 32,64,128)");
    }

    let src = Gguf::open(input)
        .map_err(|e| anyhow::anyhow!("failed to open source GGUF {input:?}: {e}"))?;
    let out_dir = std::path::Path::new(output);

    let start = std::time::Instant::now();
    let mut tensors: Vec<MlxWriteTensor> = Vec::with_capacity(src.tensors().len());
    let mut n_quant = 0usize;
    let mut n_full = 0usize;
    let mut bytes_in = 0u64;

    for t in src.tensors() {
        let n = t.element_count() as usize;
        let src_bytes = src
            .tensor_bytes(&t.name)
            .ok_or_else(|| anyhow::anyhow!("source tensor {:?} has no data region", t.name))?;
        bytes_in += src_bytes.len() as u64;

        // Dequant the whole tensor to f32. GGUF data is row-major with
        // the inner (input) dim contiguous — exactly the axis MLX groups
        // along, so no transpose is needed.
        let mut f32_buf = vec![0f32; n];
        dequant_tensor_to_f32(t.dtype, src_bytes, &mut f32_buf);

        // Translate the GGUF tensor name to its mlx-lm / HF counterpart so
        // the written checkpoint is a drop-in for upstream mlx-lm tooling
        // (`model.layers.0.self_attn.q_proj.weight`, not `blk.0.attn_q.weight`).
        let hf_name = map_gguf_to_hf(&t.name);

        // GGUF dims are [n_in (contiguous), n_out, ...]; a 2-D weight is
        // [n_in, n_out]. MLX's logical shape is [out_features,
        // in_features] = [n_out, n_in], with groups along n_in.
        let is_2d = t.dims.len() == 2;
        let in_features = t.dims.first().copied().unwrap_or(0);
        if is_2d && in_features > 0 && in_features % group_size as u64 == 0 {
            let out_features = t.dims[1];
            // A quantized linear with no clean HF inverse would produce a
            // checkpoint upstream can't load — bail rather than emit a
            // wrong name. (The standard Llama/Qwen2 set always maps.)
            let hf_full = hf_name.ok_or_else(|| {
                anyhow::anyhow!(
                    "cannot map GGUF tensor {:?} to an mlx-lm / HF module name — \
                     quantize --to-mlx supports the standard dense Llama/Qwen2 tensor \
                     set; a fused or architecture-specific weight has no clean HF inverse",
                    t.name
                )
            })?;
            let (packed, scales, biases) = quantize_mlx_affine(&f32_buf, group_size, bits);
            // Module path = HF name minus the `.weight` suffix; the writer
            // re-appends `.weight`/`.scales`/`.biases`.
            let module = hf_full
                .strip_suffix(".weight")
                .unwrap_or(&hf_full)
                .to_string();
            tensors.push(MlxWriteTensor::Quant {
                name: module,
                packed,
                scales,
                biases,
                group_size,
                bits,
                shape: vec![out_features, in_features],
            });
            n_quant += 1;
        } else {
            // 1-D norms/biases, a group-misaligned 2-D weight, or a
            // >2-D tensor: carry through full precision (f32, lossless).
            // Map the name when we can; an unmapped passthrough (aux tensor
            // outside the standard set) keeps its GGUF name with a warning
            // rather than aborting the whole conversion.
            if is_2d {
                eprintln!(
                    "quantize: {} [{}x{}] input dim not a multiple of group_size {} \
                     — passing through full precision",
                    t.name, in_features, t.dims[1], group_size
                );
            }
            let name = match hf_name {
                Some(h) => h,
                None => {
                    eprintln!(
                        "quantize: GGUF tensor {:?} has no mlx-lm / HF name mapping — \
                         writing it under its original name (mlx-lm may ignore it)",
                        t.name
                    );
                    t.name.clone()
                }
            };
            let bytes: Vec<u8> = f32_buf.iter().flat_map(|v| v.to_le_bytes()).collect();
            tensors.push(MlxWriteTensor::Full {
                name,
                dtype: MlxFullDtype::F32,
                shape: t.dims.clone(),
                bytes,
            });
            n_full += 1;
        }
    }

    // Minimal, honest config.json provenance beyond the `quantization`
    // block the writer adds (the MLX loader needs only `quantization`).
    let mut extra = serde_json::Map::new();
    if let Some(arch) = src.architecture() {
        extra.insert("architectures".into(), serde_json::json!([arch]));
        extra.insert("model_type".into(), serde_json::json!(arch));
    }
    extra.insert("quantized_by".into(), serde_json::json!("rustllama"));

    // Copy a sibling `tokenizer.json` if the source GGUF has one beside
    // it (GGUF embeds its tokenizer in metadata, but a directory export
    // may also ship the HF tokenizer.json). The writer copies only when
    // the path exists.
    let tok_src = std::path::Path::new(input)
        .parent()
        .map(|p| p.join("tokenizer.json"));
    let tok_src_ref = tok_src.as_deref().filter(|p| p.exists());

    write_mlx_dir(out_dir, &tensors, group_size, bits, extra, tok_src_ref)
        .map_err(|e| anyhow::anyhow!("MLX write failed: {e}"))?;

    let elapsed = start.elapsed();
    println!(
        "quantize --to-mlx: {} tensor(s) — {} quantized (affine {}-bit, g={}), {} passthrough",
        tensors.len(),
        n_quant,
        bits,
        group_size,
        n_full,
    );
    println!(
        "          source {:.1} MiB -> MLX directory {} in {:.2}s",
        bytes_in as f64 / (1024.0 * 1024.0),
        out_dir.display(),
        elapsed.as_secs_f64(),
    );
    if tok_src_ref.is_some() {
        println!("          copied tokenizer.json");
    }
    Ok(())
}

/// `rustllama tune --moe-placement`: A/B the MoE placement modes and
/// q★ co-execution splits by measured decode throughput, persist the
/// winner to the tuner cache. See
/// `measurement::measure_moe_placement_candidates` for the candidate
/// set and the ≥5%-win gate.
fn cmd_tune_moe_placement(
    config_path: &std::path::Path,
    model_override: Option<String>,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_moe_placement_candidates, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--moe-placement-repeats must be >= 1");
    }
    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    let ctx_size =
        (prompt_tokens as usize + decode_tokens as usize + 8).max(cfg.inference.ctx_size as usize);

    println!("rustllama tune --moe-placement");
    println!("  model         = {}", model_path.display());
    println!("  ctx_size      = {ctx_size}");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per candidate)");
    println!();

    let report = measure_moe_placement_candidates(
        &model_path,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )?;
    println!("  model loaded in {:.1} ms", report.load_ms);
    println!();
    println!(
        "  {:>12}  {:>7}  {:>9}  {:>11}  {:>11}  notes",
        "candidate", "split\u{2030}", "warmup", "median tps", "p100 tps"
    );
    for c in &report.candidates {
        match c.median_tps {
            Some(m) => println!(
                "  {:>12}  {:>7}  {:>7.0}ms  {:>11.2}  {:>11.2}",
                c.label,
                c.gpu_split_permille,
                c.warmup_ms,
                m,
                c.max_tps.unwrap_or(0.0),
            ),
            None => println!(
                "  {:>12}  {:>7}  {:>7.0}ms  {:>11}  {:>11}  {}",
                c.label,
                c.gpu_split_permille,
                c.warmup_ms,
                "-",
                "-",
                c.error.as_deref().unwrap_or("failed"),
            ),
        }
    }
    println!();
    match &report.winner {
        Some((placement, split)) => {
            println!(
                "  winner: {placement} (split {split}\u{2030}) at {:.2} tok/s \
                 (uniform baseline {:.2} tok/s)",
                report.winner_tps, report.baseline_tps
            );
            persist_moe_placement_winner(placement, *split)?;
            println!(
                "  applied automatically on next load when \
                 [tuning].auto_apply_moe_placement = true"
            );
        }
        None => println!("  no candidate produced a successful run; nothing persisted"),
    }
    Ok(())
}

/// Promote the typed `[inference]` memory knobs to the process env
/// vars the models/engine crates read at load time. A user-set env
/// var always wins (lets the tuner or a power user sweep a knob
/// without rewriting config). Called by `serve` and `bench` before
/// the engine loads — the accessors behind these vars cache on first
/// read, so promotion must precede `ContiguousEngine::load*`.
/// Promote the compute-tier knobs (`disabled_cpus`, `cpu_enabled`,
/// `gpu_enabled`, `vram_only`) into the env the runtime/engine/server read.
/// The CPU
/// analog of the `disabled_gpus` promotion. Only sets a var when the
/// setting is non-default and the user hasn't already set the env var
/// (a user-set env var wins). Idempotent — safe to call more than once.
fn promote_cpu_tier_env_from_config(inference: &rustllama_config::InferenceConfig) {
    // CPU disable-list: read by the thread-pool affinity pinning + the
    // tuner's CPU-config-aware fingerprint (mirror of the GPU disable-list).
    if !inference.disabled_cpus.is_empty() && std::env::var_os("RUSTLLAMA_DISABLED_CPUS").is_none()
    {
        let list = inference
            .disabled_cpus
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");
        std::env::set_var("RUSTLLAMA_DISABLED_CPUS", &list);
        tracing::info!(disabled_cpus = %list, "CPU disable-list applied from config");
    }
    // CPU tier on/off + VRAM-only mode: promote so the server inventory
    // (`/v1/capabilities`, `/v1/tuning_summary`) and any child process
    // reflect them.
    if !inference.cpu_enabled && std::env::var_os("RUSTLLAMA_CPU_ENABLED").is_none() {
        std::env::set_var("RUSTLLAMA_CPU_ENABLED", "0");
        tracing::info!("cpu_enabled=false: GPU-only placement (no CPU weight tier)");
    }
    // GPU tier on/off (mirror of cpu_enabled). Promote so the server
    // inventory + any child process see a CPU-only placement.
    if !inference.gpu_enabled && std::env::var_os("RUSTLLAMA_GPU_ENABLED").is_none() {
        std::env::set_var("RUSTLLAMA_GPU_ENABLED", "0");
        tracing::info!("gpu_enabled=false: CPU-only placement (no GPU weight tier)");
    }
    // NPU tier on/off (mirror of gpu_enabled). Promote so the scheduler +
    // device inventory sideline NPUs. Inert when no NPU/backend is present.
    if !inference.npu_enabled && std::env::var_os("RUSTLLAMA_NPU_ENABLED").is_none() {
        std::env::set_var("RUSTLLAMA_NPU_ENABLED", "0");
        tracing::info!("npu_enabled=false: NPU tier disabled");
    }
    if inference.vram_only && std::env::var_os("RUSTLLAMA_VRAM_ONLY").is_none() {
        std::env::set_var("RUSTLLAMA_VRAM_ONLY", "1");
        tracing::info!("vram_only=true: weights required in dedicated VRAM only");
    }
}

fn promote_memory_env_from_config(
    inference: &rustllama_config::InferenceConfig,
    tuning: &rustllama_config::TuningConfig,
    model: &str,
) {
    // --- Device-tier disable-lists: KEPT as env (justified) ---------------
    // These are read by multiple crates (`rustllama-runtime`,
    // `rustllama-npu`, the engine placement / `multi_gpu`, `accel`'s SYCL +
    // CUDA selection, the server inventory) BEFORE any model load, and are
    // inherited by the `tune --all` autotune subprocess. They are
    // process-global DEVICE SELECTION, not a per-load config mirror, so they
    // stay env (the justified-remainder class, alongside `keep_quant_raw` and
    // the C++-`getenv` flash-v3 KV tile). T3 migrated the per-load
    // feature/sizing knobs below to the typed `LoadOptions`.
    if !inference.disabled_gpus.is_empty() && std::env::var_os("RUSTLLAMA_DISABLED_GPUS").is_none()
    {
        let list = inference
            .disabled_gpus
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");
        std::env::set_var("RUSTLLAMA_DISABLED_GPUS", &list);
        tracing::info!(disabled_gpus = %list, "GPU disable-list applied from config");
    }
    if !inference.disabled_npus.is_empty() && std::env::var_os("RUSTLLAMA_DISABLED_NPUS").is_none()
    {
        let list = inference
            .disabled_npus
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");
        std::env::set_var("RUSTLLAMA_DISABLED_NPUS", &list);
        tracing::info!(disabled_npus = %list, "NPU disable-list applied from config");
    }
    // TP-5 — multi-GPU mode (off | pp | tp). Process-global DEVICE SELECTION, read
    // by the planner (`accel::multi_gpu_mode_is_pipeline`) + the TP dispatch arms
    // (`accel::multi_gpu_tp_allowed`) and inherited by the tune subprocess — so it
    // stays env like the disable-lists. Already validated to a known mode by
    // `rustllama_config::validate`; env wins so a sweep can override config.
    if let Some(mode) = inference.multi_gpu.as_ref() {
        if std::env::var_os("RUSTLLAMA_MULTI_GPU").is_none() {
            let m = mode.trim().to_ascii_lowercase();
            std::env::set_var("RUSTLLAMA_MULTI_GPU", &m);
            tracing::info!(multi_gpu = %m, "multi-GPU mode applied from config");
        }
    } else if tuning.auto_apply_multi_gpu && std::env::var_os("RUSTLLAMA_MULTI_GPU").is_none() {
        // Measured autotune: config left it unset, so apply the `tune --multi-gpu`
        // winner from the tuner cache (if any). Only ever present on a >= 2-GPU host.
        if let Some(m) = multi_gpu_mode_from_cache(model) {
            std::env::set_var("RUSTLLAMA_MULTI_GPU", &m);
            tracing::info!(multi_gpu = %m, "multi-GPU mode applied from tuner cache (measured autotune)");
        }
    }
    // CPU compute tier (disable-list + on/off + VRAM-only mode) — also env.
    promote_cpu_tier_env_from_config(inference);

    // --- Feature / sizing knobs: typed `LoadOptions` (T3) -----------------
    // MoE routed-expert placement is fully AUTO: the tuner-cache winner
    // (gated by `[tuning].auto_apply_moe_placement`) decides it — no cache
    // entry (or auto-apply off) ⇒ uniform (a no-op).
    let (experts_cpu, gpu_split) =
        match moe_placement_from_cache_or_default(tuning.auto_apply_moe_placement, model) {
            Some((mode, split)) => {
                tracing::info!(
                    placement = %mode,
                    gpu_split_permille = split,
                    "moe placement (auto): applied tuner-cache winner"
                );
                (mode == "experts_cpu", split)
            }
            None => (false, 0),
        };
    // Chunked-parallel SSM (DeltaNet) prefill: the config flag OR a `true`
    // tuner winner (the config→env promotion + the serve-side cache override
    // used to be two separate `set_var`s; folded here into the one knob).
    let ssm_prefill_chunked = inference.ssm_prefill_chunked
        || ssm_prefill_chunked_from_cache_or_default(tuning.auto_apply_ssm_prefill_chunked, model)
            == Some(true);

    // P16: the three numeric perf-knob winners (host-wide) from the tuner cache,
    // gated by `[tuning].auto_apply_perf_knobs`. `None` ⇒ the engine keeps the
    // kernel's historical default (byte-identical). The evictor + USM-lock come
    // straight from the `[inference]` config keys (env still wins in `from_input`).
    let (pmc_winner, mmf_winner, ssm_chunk_winner) =
        perf_knob_winners_from_cache(tuning.auto_apply_perf_knobs, model);

    // Build ONCE, resolve env-overrides-win inside `from_input`, apply to the
    // process-local accel cells (no `set_var`). `hybrid_kv_any` is set
    // separately by the serve load from the coherence-validated kv-dtype
    // winner (and by the kv-dtype sweep itself).
    let opts = rustllama_engine::LoadOptions::from_input(&rustllama_engine::LoadOptionsInput {
        zerocopy_weights: inference.zerocopy_weights,
        lock_ram_mb: inference.lock_ram_mb.clone(),
        prefill_batched: inference.prefill_batched,
        prefill_batched_hybrid: inference.prefill_batched_hybrid,
        memory_budget: inference.memory_budget.clone(),
        ssm_prefill_chunked,
        kv_persist_mb: inference.kv_persist_mb,
        kv_persist_interval_secs: inference.kv_persist_interval_secs,
        moe_expert_cache_mb: inference.moe_expert_cache_mb,
        moe_experts_cpu: experts_cpu,
        moe_gpu_split_permille: gpu_split,
        hybrid_kv_any: false,
        parallel_matvec_crossover: pmc_winner,
        matvec_min_flops: mmf_winner,
        ssm_chunk: ssm_chunk_winner,
        kv_sliding_window: (inference.kv_sliding_window > 0).then_some(inference.kv_sliding_window),
        kv_heavy_hitter: (inference.kv_heavy_hitter > 0).then_some(inference.kv_heavy_hitter),
        kv_heavy_sink: inference.kv_heavy_sink,
        lock_usm: inference.lock_usm,
        lock_usm_mb: inference.lock_usm_mb,
        context_shift: inference.context_shift,
        context_shift_keep: inference.context_shift_keep,
    });
    opts.apply();
    if opts.moe_expert_cache_mb > 0 {
        tracing::info!(
            budget_mb = opts.moe_expert_cache_mb,
            "moe_expert_cache_mb: expert-pin cache enabled"
        );
    }
    if opts.prefill_batched {
        tracing::info!(
            "prefill_batched: chunked prefill routes through the batched flash-prefill path"
        );
    }
    if opts.ssm_prefill_chunked {
        tracing::info!("ssm_prefill_chunked: chunked-parallel SSM (DeltaNet) prefill path enabled");
    }
    // LMCache cold/disk tiers + the CacheBlend chunk-KV cache auto-size from
    // free RAM at load. The CacheBlend recompute ratio is applied separately
    // via `cpu.set_cacheblend(...)` from the tuner winner / config fallback.
}

/// Generate an importance matrix by running calibration text through
/// the model's forward pass with the activation collector active.
fn cmd_imatrix(
    model_path: &str,
    calibration_path: &str,
    output_path: &str,
    max_tokens: u32,
    ctx_size: usize,
) -> anyhow::Result<()> {
    use rustllama_engine::{imatrix_collect, ContiguousEngine, SamplingParams};
    use rustllama_gguf::imatrix::Imatrix;

    // Disable the forward-pass fusions that COMBINE or BYPASS the base
    // `matvec_tensor_dispatch` hook, so every quantizable tensor is recorded
    // exactly once. P5b: these gates now read on-device verdicts (not env vars),
    // so force them off via the process-wide override before load.
    // (H3 QKV concat is no longer an env gate; it is built at load but
    // consumed only by the MTP-head forward, not the base `forward_one`
    // recording path, so it needs no disabling here.)
    rustllama_engine::set_fusions_disabled(true);

    let ctx = ctx_size.max(1);
    let kv_dtype = parse_kv_dtype("f32")?;
    println!("imatrix: loading {model_path} (ctx {ctx})");
    let mut cpu = ContiguousEngine::load_with_options_and_layout(
        std::path::Path::new(model_path),
        ctx,
        true, // with tokenizer (needed to tokenize the calibration text)
        kv_dtype,
        "contiguous",
    )
    .map_err(|e| anyhow::anyhow!("load failed: {e}"))?;
    cpu.set_prefix_cache(false);

    let text = std::fs::read_to_string(calibration_path)
        .map_err(|e| anyhow::anyhow!("read calibration {calibration_path}: {e}"))?;
    let mut ids = cpu
        .tokenize_chunks([text], true)
        .map_err(|e| anyhow::anyhow!("tokenize failed: {e}"))?;
    if max_tokens > 0 && ids.len() > max_tokens as usize {
        ids.truncate(max_tokens as usize);
    }
    if ids.is_empty() {
        anyhow::bail!("imatrix: calibration produced 0 tokens");
    }
    println!(
        "imatrix: {} calibration tokens, prefill window {ctx}",
        ids.len()
    );

    // Greedy, single-token decode — we discard outputs; only the
    // prefill forward (which fires every matvec) matters.
    let sampling = SamplingParams {
        temperature: 0.0,
        max_tokens: 1,
        ..SamplingParams::default()
    };

    imatrix_collect::begin();
    let t = std::time::Instant::now();
    let n_chunks = ids.len().div_ceil(ctx);
    for (i, chunk) in ids.chunks(ctx).enumerate() {
        cpu.generate_token_ids(chunk, 1, &sampling)
            .map_err(|e| anyhow::anyhow!("calibration forward failed: {e}"))?;
        println!(
            "  calibrated chunk {}/{n_chunks} ({} tokens)",
            i + 1,
            chunk.len()
        );
    }
    let importance = imatrix_collect::finish();
    let secs = t.elapsed().as_secs_f64();

    if importance.is_empty() {
        anyhow::bail!(
            "imatrix: collector recorded 0 tensors — the forward path did not route \
             through matvec_tensor_dispatch (check model arch support)"
        );
    }
    let mut im = Imatrix::new();
    for (name, v) in importance {
        im.insert(name, v);
    }
    im.save(output_path)
        .map_err(|e| anyhow::anyhow!("write imatrix {output_path}: {e}"))?;
    println!(
        "imatrix: wrote {} tensor entr(ies) to {output_path} in {secs:.1}s",
        im.len()
    );
    println!("          feed to: quantize --imatrix {output_path} --recipe <recipe> --target f32");
    Ok(())
}

/// Built-in mixed-domain calibration prompts for `kv-calibrate` when
/// the user provides no `--prompts` file. Small on purpose: K-channel
/// means stabilize quickly (they are first moments, not tail
/// statistics), and each prompt runs a full prefill on what may be a
/// 27B-class model.
#[cfg(feature = "encoder")]
const KV_CALIB_BUILTIN_PROMPTS: &[&str] = &[
    "The three primary colors of light are red, green, and blue, while subtractive \
     pigments use cyan, magenta, and yellow. Color perception arises from the \
     differential stimulation of cone cells in the retina.",
    "fn quicksort<T: Ord>(v: &mut [T]) { if v.len() <= 1 { return; } let p = \
     partition(v); let (lo, hi) = v.split_at_mut(p); quicksort(lo); \
     quicksort(&mut hi[1..]); }",
    "In 1905, Albert Einstein published four papers that reshaped physics: the \
     photoelectric effect, Brownian motion, special relativity, and mass-energy \
     equivalence. Each addressed a standing puzzle of classical theory.",
    "Dear team, following up on yesterday's incident review: the root cause was a \
     stale cache entry that survived the deploy. Action items are listed below, \
     with owners and due dates. Please confirm by Friday.",
    "SELECT customer_id, SUM(total) AS revenue FROM orders WHERE placed_at >= \
     '2026-01-01' GROUP BY customer_id HAVING SUM(total) > 1000 ORDER BY revenue \
     DESC LIMIT 50;",
    "The recipe serves four: dice two onions and soften them in olive oil over \
     medium heat, add crushed garlic and cumin, then the lentils and stock. \
     Simmer twenty-five minutes and finish with lemon.",
    "El aprendizaje automático permite a los sistemas mejorar su rendimiento con \
     la experiencia. Los modelos de lenguaje se entrenan con grandes corpus de \
     texto y luego se ajustan para tareas específicas.",
    "Quarterly results exceeded guidance, with revenue up 14% year over year and \
     operating margin expanding 220 basis points. Management raised the full-year \
     outlook, citing strong demand and easing input costs.",
];

/// `rustllama kv-calibrate` — see the `Command::KvCalibrate` docs.
/// Runs prompts through a q4_0-KV engine with the calibration
/// accumulator armed, then writes the fork-format `kv_bar` sidecar.
#[cfg(feature = "encoder")]
/// Labeled decision items for decision-calibration. Each is a framed
/// context, a candidate option set, and the ground-truth index. Mixed
/// difficulty (easy → less-obvious) so the temperature fit sees a spread of
/// confidences. Options carry a leading space to match byte-level-BPE
/// continuations. Override with `--items <file.jsonl>` for a custom corpus.
struct DecisionCalibItem {
    context: &'static str,
    options: &'static [&'static str],
    correct: usize,
}

const YESNO: &[&str] = &[" yes", " no"];

const DECISION_CALIB_BUILTIN_ITEMS: &[DecisionCalibItem] = &[
    DecisionCalibItem { context: "Question: Is water wet?\nAnswer:", options: YESNO, correct: 0 },
    DecisionCalibItem { context: "Question: Is the sun cold?\nAnswer:", options: YESNO, correct: 1 },
    DecisionCalibItem { context: "Question: Is Paris the capital of France?\nAnswer:", options: YESNO, correct: 0 },
    DecisionCalibItem { context: "Question: Is 7 an even number?\nAnswer:", options: YESNO, correct: 1 },
    DecisionCalibItem { context: "Question: Do fish breathe air with lungs?\nAnswer:", options: YESNO, correct: 1 },
    DecisionCalibItem { context: "Question: Is ice frozen water?\nAnswer:", options: YESNO, correct: 0 },
    DecisionCalibItem { context: "Question: Is the Earth flat?\nAnswer:", options: YESNO, correct: 1 },
    DecisionCalibItem { context: "Question: Can humans breathe underwater without equipment?\nAnswer:", options: YESNO, correct: 1 },
    DecisionCalibItem { context: "Question: Is 100 greater than 10?\nAnswer:", options: YESNO, correct: 0 },
    DecisionCalibItem { context: "Question: Is a tomato a type of animal?\nAnswer:", options: YESNO, correct: 1 },
    DecisionCalibItem { context: "Question: Does the moon orbit the Earth?\nAnswer:", options: YESNO, correct: 0 },
    DecisionCalibItem { context: "Question: Is fire cold to the touch?\nAnswer:", options: YESNO, correct: 1 },
    DecisionCalibItem { context: "Question: Are there 12 months in a year?\nAnswer:", options: YESNO, correct: 0 },
    DecisionCalibItem { context: "Question: Is the ocean made of fresh water?\nAnswer:", options: YESNO, correct: 1 },
    DecisionCalibItem { context: "Question: Do plants produce oxygen?\nAnswer:", options: YESNO, correct: 0 },
    DecisionCalibItem { context: "Question: Is a decade 100 years?\nAnswer:", options: YESNO, correct: 1 },
    // Sentiment classification (Choice).
    DecisionCalibItem { context: "Classify the sentiment.\nReview: \"I absolutely love this, best purchase ever!\"\nSentiment:", options: &[" positive", " negative", " neutral"], correct: 0 },
    DecisionCalibItem { context: "Classify the sentiment.\nReview: \"Terrible quality, broke on day one.\"\nSentiment:", options: &[" positive", " negative", " neutral"], correct: 1 },
    DecisionCalibItem { context: "Classify the sentiment.\nReview: \"It arrived on time and works as described.\"\nSentiment:", options: &[" positive", " negative", " neutral"], correct: 2 },
    DecisionCalibItem { context: "Classify the sentiment.\nReview: \"Waste of money, would not recommend.\"\nSentiment:", options: &[" positive", " negative", " neutral"], correct: 1 },
    // Topic / intent classification (Choice).
    DecisionCalibItem { context: "Which topic?\nText: \"The quarterly earnings beat analyst expectations.\"\nTopic:", options: &[" finance", " sports", " cooking"], correct: 0 },
    DecisionCalibItem { context: "Which topic?\nText: \"He scored a hat-trick in the final minutes.\"\nTopic:", options: &[" finance", " sports", " cooking"], correct: 1 },
    DecisionCalibItem { context: "Which topic?\nText: \"Simmer the sauce for twenty minutes, stirring often.\"\nTopic:", options: &[" finance", " sports", " cooking"], correct: 2 },
];

/// Fit the temperature `T` that minimizes mean NLL of the correct option
/// under `softmax(z / T)`, via golden-section search over `[0.25, 5]`.
/// Returns `(T, nll_before@1.0, nll_after@T)`.
fn fit_decision_temperature(items: &[(Vec<f32>, usize)]) -> (f32, f32, f32) {
    let nll = |t: f32| -> f32 {
        let n = items.len().max(1) as f64;
        let mut sum = 0.0f64;
        for (z, correct) in items {
            let scaled: Vec<f32> = z.iter().map(|v| v / t).collect();
            let max = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = max + scaled.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
            sum += (lse - scaled[*correct]) as f64;
        }
        (sum / n) as f32
    };
    let nll_before = nll(1.0);
    let (mut lo, mut hi) = (0.25f32, 5.0f32);
    let gr = 0.618_034f32;
    let mut c = hi - gr * (hi - lo);
    let mut d = lo + gr * (hi - lo);
    let (mut fc, mut fd) = (nll(c), nll(d));
    for _ in 0..48 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - gr * (hi - lo);
            fc = nll(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + gr * (hi - lo);
            fd = nll(d);
        }
    }
    let t = 0.5 * (lo + hi);
    (t, nll_before, nll(t))
}

/// Fit split-conformal nonconformity quantiles at each requested `coverage`
/// from the temperature-calibrated decision logits. For each item the
/// nonconformity score is `1 − softmax(z / T)[correct]`. The returned map
/// is keyed by `"{:.2}"`-formatted coverage; the value `q` is the empirical
/// quantile at rank `⌈(n+1)·coverage⌉` (clamped into `[1, n]`). A downstream
/// prediction set = every option with calibrated prob ≥ `1 − q` then has the
/// standard marginal coverage guarantee. Returns an empty map when there are
/// no items.
fn fit_conformal_quantiles(
    items: &[(Vec<f32>, usize)],
    temperature: f32,
    coverages: &[f32],
) -> std::collections::HashMap<String, f32> {
    let mut out = std::collections::HashMap::new();
    let n = items.len();
    if n == 0 {
        return out;
    }
    let t = if temperature > 0.0 { temperature } else { 1.0 };
    // Nonconformity per item: 1 − calibrated P(true label).
    let mut scores: Vec<f32> = items
        .iter()
        .map(|(z, correct)| {
            let scaled: Vec<f32> = z.iter().map(|v| v / t).collect();
            let max = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scaled.iter().map(|v| (v - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let p_true = if sum > 0.0 { exps[*correct] / sum } else { 0.0 };
            1.0 - p_true
        })
        .collect();
    scores.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    for &cov in coverages {
        let rank = (((n + 1) as f32) * cov).ceil() as usize;
        let idx = rank.clamp(1, n) - 1;
        out.insert(format!("{cov:.2}"), scores[idx]);
    }
    out
}

/// Decision-calibration (a stage of `tune --all`): load the model, score
/// each labeled decision item via `score_continuations`, fit the decision-
/// probability temperature, and persist it per-model in the tuner cache.
fn cmd_decision_calibrate(
    config_path: &std::path::Path,
    model: Option<String>,
) -> anyhow::Result<()> {
    use rustllama_engine::ContiguousEngine;

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path: std::path::PathBuf = effective_model_path(model, &cfg, config_path)?;
    let model_key = rustllama_tuner::model_key(&model_path);

    // `keep_quant_raw` stays env (not migrated — process-global, re-derived
    // at each process entry; justified remainder). The migrated knobs use the
    // typed accel setters (T3); an explicit `PREFILL_BATCHED_HYBRID` env var
    // still wins (checked here).
    std::env::set_var("RUSTLLAMA_KEEP_QUANT_RAW", "1");
    rustllama_engine::set_zerocopy_weights(true);
    if std::env::var_os("RUSTLLAMA_PREFILL_BATCHED_HYBRID").is_none() {
        rustllama_engine::set_prefill_batched_hybrid(true);
    }

    println!(
        "decision-calibrate: loading {} (f32 KV, {} items)",
        model_path.display(),
        DECISION_CALIB_BUILTIN_ITEMS.len()
    );
    let mut cpu = ContiguousEngine::load_with_options_and_layout(
        &model_path,
        2048,
        true,
        rustllama_engine::KvDtype::F32,
        "contiguous",
    )
    .map_err(|e| anyhow::anyhow!("load failed: {e}"))?;
    cpu.set_prefix_cache(false);

    let tokenizer = cpu
        .tokenizer()
        .ok_or_else(|| anyhow::anyhow!("model has no tokenizer"))?;

    let mut items: Vec<(Vec<f32>, usize)> = Vec::new();
    for it in DECISION_CALIB_BUILTIN_ITEMS {
        let ctx_ids: Vec<i32> = tokenizer
            .encode(it.context, tokenizer.add_bos_token())
            .map_err(|e| anyhow::anyhow!("encode context: {e}"))?
            .into_iter()
            .map(|t| t as i32)
            .collect();
        let opt_toks: Vec<Vec<u32>> = it
            .options
            .iter()
            .map(|o| tokenizer.encode(o, false).unwrap_or_default())
            .collect();
        if opt_toks.iter().any(|o| o.is_empty()) {
            continue;
        }
        // Length-normalized (mean) per-option logprob = the decision logit.
        let raw = cpu
            .score_continuations(&ctx_ids, &opt_toks)
            .map_err(|e| anyhow::anyhow!("score: {e}"))?;
        let z: Vec<f32> = raw
            .iter()
            .zip(opt_toks.iter())
            .map(|(s, t)| {
                if t.is_empty() {
                    *s
                } else {
                    *s / t.len() as f32
                }
            })
            .collect();
        items.push((z, it.correct));
    }
    if items.is_empty() {
        anyhow::bail!("decision-calibrate: no scorable items");
    }

    let (temperature, nll_before, nll_after) = fit_decision_temperature(&items);
    // Split-conformal calibration: on the SAME labeled corpus, using the
    // fitted temperature, the nonconformity score of each item is
    // `1 − calibrated P(true label)`. For each target coverage the
    // quantile `q = sorted[⌈(n+1)·coverage⌉ − 1]` (clamped to the corpus)
    // is the split-conformal threshold — every option with calibrated
    // prob ≥ `1 − q` enters the prediction set. Serialized per coverage so
    // the `/v1/decide/choice?coverage=` endpoint can build guaranteed sets.
    let conformal_q = fit_conformal_quantiles(&items, temperature, &[0.80, 0.90, 0.95]);
    // Accuracy at T=1 for a human-readable sanity line.
    let acc = items
        .iter()
        .filter(|(z, c)| {
            z.iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i == *c)
                .unwrap_or(false)
        })
        .count();
    println!(
        "decision-calibrate: T={temperature:.3}  NLL {nll_before:.3} -> {nll_after:.3}  \
         (argmax accuracy {acc}/{} on the corpus)",
        items.len()
    );

    let calib = rustllama_tuner::DecisionCalibration {
        temperature,
        nll_before,
        nll_after,
        n_items: items.len() as u32,
        conformal_q,
    };
    match persist_decision_calibration(&model_key, calib) {
        Ok(Some(path)) => println!("decision-calibrate: persisted to {}", path.display()),
        Ok(None) => {
            println!("decision-calibrate: no SYCL device — calibration not cached (measured only)")
        }
        Err(e) => tracing::warn!(error = %e, "decision-calibrate: cache write failed"),
    }
    Ok(())
}

/// Persist a decision calibration into the per-device tuner cache under
/// `model_key`. Returns the cache path, or `None` when no device fingerprint
/// is available (mock / no-GPU build).
fn persist_decision_calibration(
    model_key: &str,
    calib: rustllama_tuner::DecisionCalibration,
) -> anyhow::Result<Option<std::path::PathBuf>> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        return Ok(None);
    };
    let (key, device) = rustllama_tuner::cache_context();
    let mut t = rustllama_tuner::load_cache(&cache_dir, &key)
        .ok()
        .flatten()
        .unwrap_or_else(|| rustllama_tuner::TuningResult::empty(key.clone(), device));
    t.decision_calibration.insert(model_key.to_string(), calib);
    rustllama_tuner::save_cache(&cache_dir, &t)?;
    Ok(Some(rustllama_tuner::cache_path_for(&cache_dir, &key)))
}

fn cmd_kv_calibrate(
    config_path: &std::path::Path,
    model: Option<std::path::PathBuf>,
    prompts: Option<std::path::PathBuf>,
    output: Option<std::path::PathBuf>,
    ctx_size: usize,
) -> anyhow::Result<()> {
    use rustllama_engine::{kv_bias, ContiguousEngine, SamplingParams};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(
        model.map(|p| p.to_string_lossy().into_owned()),
        &cfg,
        config_path,
    )?;
    let output_path = output.unwrap_or_else(|| model_path.with_extension("kvbias.gguf"));

    let prompt_texts: Vec<String> = match &prompts {
        Some(p) => std::fs::read_to_string(p)
            .map_err(|e| anyhow::anyhow!("read prompts {}: {e}", p.display()))?
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect(),
        None => KV_CALIB_BUILTIN_PROMPTS
            .iter()
            .map(|s| s.to_string())
            .collect(),
    };
    if prompt_texts.is_empty() {
        anyhow::bail!("kv-calibrate: prompt file contains no non-empty lines");
    }

    // Load the way the serve path loads big ternary models: raw quant
    // blocks + zero-copy mmap (an owned copy of a 27B-class model
    // would double RAM), and the chunk-batched hybrid prefill so 8
    // prompts don't take half an hour at serial per-token speed. Set
    // before load — the accessors cache on first read. `keep_quant_raw`
    // stays env (justified remainder); the migrated knobs use the typed
    // accel setters (T3), with an explicit env var still winning.
    std::env::set_var("RUSTLLAMA_KEEP_QUANT_RAW", "1");
    rustllama_engine::set_zerocopy_weights(true);
    if std::env::var_os("RUSTLLAMA_PREFILL_BATCHED_HYBRID").is_none() {
        rustllama_engine::set_prefill_batched_hybrid(true);
    }

    let ctx = ctx_size.max(64);
    println!(
        "kv-calibrate: loading {} (ctx {ctx}, kv q4_0, {} prompt(s))",
        model_path.display(),
        prompt_texts.len()
    );
    let mut cpu = ContiguousEngine::load_with_options_and_layout(
        &model_path,
        ctx,
        true,
        rustllama_engine::KvDtype::Q4_0,
        "contiguous",
    )
    .map_err(|e| anyhow::anyhow!("load failed: {e}"))?;
    // Prefix-cache reuse would skip KV writes for shared prefixes and
    // starve the accumulator; calibration wants every row observed.
    cpu.set_prefix_cache(false);

    let mcfg = cpu.config();
    let (n_layers, head_dim, n_kv_heads) = (mcfg.n_layers, mcfg.head_dim, mcfg.n_kv_heads);
    let whitening =
        rustllama_engine::kv_whitening_active_for(rustllama_engine::KvDtype::Q4_0, head_dim);
    println!(
        "kv-calibrate: whitening basis {} (recorded in the sidecar)",
        if whitening { "ACTIVE" } else { "inactive" }
    );

    let sampling = SamplingParams {
        temperature: 0.0,
        max_tokens: 1,
        ..SamplingParams::default()
    };

    kv_bias::calib_begin(n_layers);
    let t = std::time::Instant::now();
    for (i, text) in prompt_texts.iter().enumerate() {
        let mut ids = cpu
            .tokenize_chunks([text.clone()], true)
            .map_err(|e| anyhow::anyhow!("tokenize failed: {e}"))?;
        if ids.len() > ctx.saturating_sub(1) {
            ids.truncate(ctx - 1);
        }
        if ids.is_empty() {
            continue;
        }
        cpu.generate_token_ids(&ids, 1, &sampling)
            .map_err(|e| anyhow::anyhow!("calibration forward failed: {e}"))?;
        println!(
            "  prompt {}/{} calibrated ({} tokens)",
            i + 1,
            prompt_texts.len(),
            ids.len()
        );
    }
    let acc = kv_bias::calib_take()
        .ok_or_else(|| anyhow::anyhow!("kv-calibrate: accumulator vanished mid-run"))?;
    let bias = acc.into_bias(whitening);
    let n_centered = bias.n_centered();
    if n_centered == 0 {
        anyhow::bail!(
            "kv-calibrate: no K rows were observed — the forward path did not hit \
             the Q4_0 KV write arms (is this model's attention path supported?)"
        );
    }
    bias.save_with_geometry(&output_path, head_dim, n_kv_heads)
        .map_err(|e| anyhow::anyhow!(e))?;
    println!(
        "kv-calibrate: wrote {} centered layer(s) to {} in {:.1}s",
        n_centered,
        output_path.display(),
        t.elapsed().as_secs_f64()
    );
    println!(
        "               serve auto-discovers it beside the model when kv q4_0 is active; \
         disable with RUSTLLAMA_KV_BIAS=0"
    );
    Ok(())
}

/// Look up the source model's transformer block count by checking
/// `{arch}.block_count` metadata; falls back to scanning tensor
/// names for the highest `blk.{i}.*` index. Returns 0 if neither
/// signal is present — APEX layer-position gradient then no-ops.
fn infer_n_layers_from_gguf(src: &rustllama_gguf::Gguf) -> usize {
    use rustllama_gguf::MetadataValue;
    if let Some(arch) = src.architecture() {
        let key = format!("{arch}.block_count");
        if let Some(value) = src.metadata_get(&key) {
            if let Some(n) = match value {
                MetadataValue::U32(v) => Some(*v as usize),
                MetadataValue::U64(v) => Some(*v as usize),
                MetadataValue::I32(v) if *v >= 0 => Some(*v as usize),
                MetadataValue::I64(v) if *v >= 0 => Some(*v as usize),
                _ => None,
            } {
                return n;
            }
        }
    }
    // Fallback: scan tensor names for the highest `blk.N.*` index.
    let mut max_idx: Option<usize> = None;
    for t in src.tensors() {
        if let Some(rest) = t.name.strip_prefix("blk.") {
            if let Some(dot) = rest.find('.') {
                if let Ok(idx) = rest[..dot].parse::<usize>() {
                    max_idx = Some(max_idx.map_or(idx, |m| m.max(idx)));
                }
            }
        }
    }
    max_idx.map_or(0, |i| i + 1)
}

/// True when the GGUF declares a hybrid transformer+SSM architecture — the
/// same trigger `LlamaConfig::from_gguf` uses (`{arch}.full_attention_interval`
/// AND `{arch}.ssm.state_size` both present). Used by the kv_dtype sweep, which
/// MEASURES the full candidate grid on hybrids (qwen35 / qwen35moe / Ornith) and
/// lets its coherence gate decide which quant KV (if any) is honored — so the
/// autotune, not a manual `RUSTLLAMA_HYBRID_KV_ANY`, is the authority on quant
/// hybrid KV. See [`cmd_tune_kv_dtype`].
fn gguf_is_hybrid(model_path: &std::path::Path) -> bool {
    let Ok(g) = rustllama_gguf::Gguf::open(model_path) else {
        return false;
    };
    let Some(arch) = g.architecture() else {
        return false;
    };
    g.metadata_get(&format!("{arch}.full_attention_interval"))
        .is_some()
        && g.metadata_get(&format!("{arch}.ssm.state_size")).is_some()
}

/// True when the GGUF declares a Mixture-of-Experts model — the same
/// `{arch}.expert_count >= 2` trigger `LlamaConfig::from_gguf` uses to build the
/// MoE config (a single "expert" is a dense FFN). Used by `tune --all` to skip
/// the MoE-only VRAM-margin stage on a dense model (which would otherwise load
/// the WHOLE model into a subprocess just to self-skip + persist nothing).
fn gguf_is_moe(model_path: &std::path::Path) -> bool {
    let Ok(g) = rustllama_gguf::Gguf::open(model_path) else {
        return false;
    };
    let Some(arch) = g.architecture() else {
        return false;
    };
    g.metadata_get(&format!("{arch}.expert_count"))
        .and_then(rustllama_gguf::MetadataValue::as_u32)
        .map(|n| n >= 2)
        .unwrap_or(false)
}

/// True when the GGUF carries any SSM/selective-scan layers — `{arch}.ssm.state_size`
/// present. This is a SUPERSET of [`gguf_is_hybrid`]: it holds for BOTH hybrid
/// transformer+SSM models (qwen35 / Ornith) AND pure-SSM models (mamba / mamba2 /
/// falcon-mamba), which `gguf_is_hybrid` excludes (no `full_attention_interval`).
/// Used by `tune --all` to skip the SSM-prefill stages ONLY on fully dense models
/// (where the SSM-prefill toggle is a forward-pass no-op) without ever
/// wrongly-skipping a pure-Mamba model that genuinely benefits.
fn gguf_has_ssm(model_path: &std::path::Path) -> bool {
    let Ok(g) = rustllama_gguf::Gguf::open(model_path) else {
        return false;
    };
    let Some(arch) = g.architecture() else {
        return false;
    };
    g.metadata_get(&format!("{arch}.ssm.state_size")).is_some()
}

/// True when the GGUF declares a hybrid model that ALSO carries a NextN (MTP)
/// head — `{arch}.nextn_predict_layers > 0`. This mirrors the engine's
/// `model_supports_mtp()` (`is_hybrid() && nextn_head.is_some()`), whose
/// `nextn_head` is `Some` iff `nextn_predict_layers > 0`. Used by `tune --all` to
/// skip the MTP self-speculation stage on a model that can't do MTP (otherwise it
/// loads the whole model just to report "not capable"). Delegates the hybrid
/// check to [`gguf_is_hybrid`] so the two share one source of truth.
/// True when the GGUF loads as a per-layer [`rustllama_models::gen_arch::SeqModel`]
/// (Gemma, GLM 4.x, Qwen4, GLM-5.3-Flash, DeepSeek V4, Inkling, ...): its forward keeps
/// its own f16 K/V and GPU plan and reads none of the engine-level knobs `tune --all`
/// sweeps on a model (K/V dtype / layout, flash, batching, multi-GPU mode, the CUDA
/// device-block A/Bs, speculative decoding) — so those stages measure nothing there, and
/// the build-stamped CUDA perf verdicts would be banked from a model that never runs
/// those blocks.
fn gguf_is_seq_model(model_path: &std::path::Path) -> bool {
    rustllama_gguf::Gguf::open(model_path)
        .ok()
        .is_some_and(|g| rustllama_models::gen_arch::seq_arch(&g).is_some())
}

/// The model's attention head width: `{arch}.attention.key_length`, else
/// `embedding_length / head_count`. `None` where the GGUF says neither.
fn gguf_head_dim(model_path: &std::path::Path) -> Option<usize> {
    let g = rustllama_gguf::Gguf::open(model_path).ok()?;
    let arch = g.architecture()?;
    let get = |k: &str| {
        g.metadata_get(&format!("{arch}.{k}"))
            .and_then(rustllama_gguf::MetadataValue::as_u32)
            .map(|v| v as usize)
    };
    get("attention.key_length").or_else(|| {
        let d = get("embedding_length")?;
        let h = get("attention.head_count").filter(|&h| h > 0)?;
        Some(d / h)
    })
}

/// Whether this model's device attention runs over the f16 K/V mirror by the verdicts
/// cached right now (`accel::kv_mirror_f16_active`'s decision, read from the cache file:
/// this process's own gates were decided before the stages that bank them ran). The
/// f32-mirror decode-flash kernels (pipe / split-fused / pipe4) then never run for it.
fn f16_kv_mirror_on(
    cache_dir: Option<&std::path::Path>,
    cache_key: &str,
    model_path: Option<&std::path::Path>,
) -> bool {
    let env = |k: &str| match std::env::var(k).ok().as_deref() {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    };
    let Some(hd) = model_path.and_then(gguf_head_dim) else {
        return false;
    };
    let Some(t) = cache_dir.and_then(|d| rustllama_tuner::load_cache(d, cache_key).ok().flatten())
    else {
        return false;
    };
    let v = |k: &str| t.kernel_verdicts.get(k).copied().unwrap_or(false);
    let mirror = env("RUSTLLAMA_KV_MIRROR_F16").unwrap_or_else(|| {
        v(rustllama_tuner::VERDICT_ATTN_KV_MIRROR_F16)
            && v(rustllama_tuner::VERDICT_ATTN_KV_MIRROR_F16_FASTER)
    });
    let tc = env("RUSTLLAMA_FLASH_PREFILL_TC")
        .unwrap_or_else(|| v(rustllama_tuner::VERDICT_ATTN_PREFILL_TC));
    mirror && tc && hd % 16 == 0
}

/// The CUDA perf A/Bs `tune --all` banks by rule instead of measuring (unless
/// `--thorough`), read off the verdicts Stage 1c just banked: `None` off CUDA (the CUDA
/// parity harness alone banks `attn:kv_mirror_f16`), else whether that parity passed.
/// Each of those A/Bs could only confirm what the GPU's arithmetic decides — the
/// device-resident prefill block runs the host path's kernels without its round trips;
/// an f16 K/V mirror halves the bytes every decode step reads (Qwen3-4B 145 vs 160
/// tok/s on an RTX 3070 Ti); the direct Q4_K GEMM keeps no int8 copy of the weights
/// (VRAM), where the repack's only case was a card with room to spare — and each
/// loaded the model twice: ~25 s of a cold `tune --all`. The decode-graph A/Bs (Stage
/// 1d, 1e-c) stay measured: the whole-step graph LOST on an sm_120 MIG slice.
fn cuda_rule_verdicts(cache_dir: Option<&std::path::Path>, cache_key: &str) -> Option<bool> {
    let t = cache_dir.and_then(|d| rustllama_tuner::load_cache(d, cache_key).ok().flatten())?;
    t.kernel_verdicts
        .get(rustllama_tuner::VERDICT_ATTN_KV_MIRROR_F16)
        .copied()
}

/// Whether the GGUF is an MLA model (DeepSeek V2 / V3, GLM-5.x, Kimi K2): its attention
/// runs on the MLA path, not in the device decode blocks.
fn gguf_is_mla(model_path: &std::path::Path) -> bool {
    let Ok(g) = rustllama_gguf::Gguf::open(model_path) else {
        return false;
    };
    let Some(arch) = g.architecture() else {
        return false;
    };
    g.metadata_get(&format!("{arch}.attention.kv_lora_rank"))
        .is_some()
}

/// Whether this system's decode attention runs in a GPU device block — the CUDA step graph
/// or per-layer block, the SYCL or Metal block — by the verdicts in the tuner cache (`tune
/// --all` reads it after its stages 1c..1e banked them). The paged K/V layout and the paged
/// engine attend on the HOST, so where one of these is on they cannot win single-stream.
fn device_decode_attention_on(cache_dir: Option<&std::path::Path>, cache_key: &str) -> bool {
    let Some(t) = cache_dir.and_then(|d| rustllama_tuner::load_cache(d, cache_key).ok().flatten())
    else {
        return false;
    };
    let v = |k: &str| t.kernel_verdicts.get(k).copied().unwrap_or(false);
    (v(rustllama_tuner::VERDICT_STEP_DEV_RESIDENT_CUDA_GRAPH)
        && v(rustllama_tuner::VERDICT_STEP_DEV_RESIDENT_CUDA_GRAPH_FASTER))
        || v(rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK)
        || v(rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_CUDA_GRAPH)
        || v(rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_SYCL)
        || v(rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_MLX)
}

/// The GGUF's `{arch}.block_count`.
fn gguf_block_count(model_path: &std::path::Path) -> Option<usize> {
    let g = rustllama_gguf::Gguf::open(model_path).ok()?;
    let arch = g.architecture()?;
    g.metadata_get(&format!("{arch}.block_count"))
        .and_then(rustllama_gguf::MetadataValue::as_u32)
        .map(|v| v as usize)
}

/// Whether this model decodes WHOLE on the CUDA whole-step graph: the step graph's
/// verdicts are on, the placement this tune banked for it puts every layer on the GPU
/// (`n_gpu_layers` >= the GGUF's `block_count`) and the config pins no fewer. A decode
/// token is then one graph launch, and the host-side knobs `tune --all` would sweep next
/// either lose to it or are not read: a drafter's verify forwards (Qwen3-4B Q4_K_M, RTX
/// 3070 Ti: no drafter 155 tok/s, n-gram 113, lookahead 113) and the host matvec
/// crossovers (every candidate within 0.2%: the decode never runs a host matvec).
fn cuda_step_decodes_whole_model(
    cache_dir: Option<&std::path::Path>,
    cache_key: &str,
    model_path: Option<&std::path::Path>,
    model_key: Option<&str>,
    pinned_gpu_layers: Option<u32>,
) -> bool {
    let (Some(path), Some(key)) = (model_path, model_key) else {
        return false;
    };
    let Some(t) = cache_dir.and_then(|d| rustllama_tuner::load_cache(d, cache_key).ok().flatten())
    else {
        return false;
    };
    let v = |k: &str| t.kernel_verdicts.get(k).copied().unwrap_or(false);
    if !(v(rustllama_tuner::VERDICT_STEP_DEV_RESIDENT_CUDA_GRAPH)
        && v(rustllama_tuner::VERDICT_STEP_DEV_RESIDENT_CUDA_GRAPH_FASTER))
    {
        return false;
    }
    let Some(blocks) = gguf_block_count(path) else {
        return false;
    };
    let banked = t.placement.get(key).map(|p| p.n_gpu_layers as usize);
    let n_gpu = match pinned_gpu_layers {
        Some(n) => Some(n as usize),
        None => banked,
    };
    n_gpu.is_some_and(|n| n >= blocks)
}

/// The Metal device blocks' verdicts as Stage 1c banked them (all false off Apple Silicon,
/// where nothing banks them): the decode block, the prefill block, the MoE decode FFN.
#[derive(Clone, Copy, Default)]
struct MlxRules {
    decode_block: bool,
    prefill_block: bool,
    moe_ffn: bool,
}

/// Read [`MlxRules`] off the tuner cache. `tune --all` banks by rule from them what its
/// Metal sweeps could only confirm (`--thorough` measures): on Apple Silicon the blocks
/// attend over the host K/V IN PLACE (`RUSTLLAMA_MLX_UNIFIED_KV`), f32 or f16 — the packed
/// types fall to the host attention path (Granite 3.1 3B-A800M on an M4: f32 128.2 / f16
/// 127.5 / q8_0 17.7 / q4_0 12.1 tok/s, f16 100% top-1 vs f32) — so the K/V sweep (36 s) can
/// only pick f16, llama.cpp's default; the prefill block's AUTO chunk is sized to free
/// memory (the sweep's own pick, 2048 — `resolve_prefill_chunk`); and a model the decode
/// chain runs whole leaves a drafter nothing to win (no drafter 126.6 tok/s, n-gram 67.7,
/// lookahead 62.7) and runs no host matvec to cross over.
fn mlx_rules(cache_dir: Option<&std::path::Path>, cache_key: &str) -> MlxRules {
    let Some(t) = cache_dir.and_then(|d| rustllama_tuner::load_cache(d, cache_key).ok().flatten())
    else {
        return MlxRules::default();
    };
    let v = |k: &str| t.kernel_verdicts.get(k).copied().unwrap_or(false);
    MlxRules {
        decode_block: v(rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_MLX),
        prefill_block: v(rustllama_tuner::VERDICT_ATTN_DEV_PREFILL_BLOCK_MLX),
        moe_ffn: v(rustllama_tuner::VERDICT_MOE_DEV_FFN_MLX),
    }
}

/// Whether this model decodes WHOLE in the Metal decode chain: the decode block's verdict
/// (and, for a MoE model, the device MoE FFN's), not MLA (its attention is not a block),
/// and the placement this tune banked (or the config's pin) puts every layer on the GPU.
fn mlx_chain_decodes_whole_model(
    rules: MlxRules,
    cache_dir: Option<&std::path::Path>,
    cache_key: &str,
    model_path: Option<&std::path::Path>,
    model_key: Option<&str>,
    pinned_gpu_layers: Option<u32>,
    moe: bool,
) -> bool {
    let (Some(path), Some(key)) = (model_path, model_key) else {
        return false;
    };
    if !rules.decode_block || (moe && !rules.moe_ffn) || gguf_is_mla(path) {
        return false;
    }
    let Some(blocks) = gguf_block_count(path) else {
        return false;
    };
    let banked = cache_dir
        .and_then(|d| rustllama_tuner::load_cache(d, cache_key).ok().flatten())
        .and_then(|t| t.placement.get(key).map(|p| p.n_gpu_layers as usize));
    pinned_gpu_layers
        .map(|n| n as usize)
        .or(banked)
        .is_some_and(|n| n >= blocks)
}

fn gguf_supports_mtp(model_path: &std::path::Path) -> bool {
    if !gguf_is_hybrid(model_path) {
        return false;
    }
    let Ok(g) = rustllama_gguf::Gguf::open(model_path) else {
        return false;
    };
    let Some(arch) = g.architecture() else {
        return false;
    };
    g.metadata_get(&format!("{arch}.nextn_predict_layers"))
        .and_then(rustllama_gguf::MetadataValue::as_u32)
        .map(|n| n > 0)
        .unwrap_or(false)
}

/// Parse the user's `--target <name>` string into a [`GgmlType`]: the one name table
/// recipes and the GUI read (`recipe::parse_dtype_name`, case-insensitive) — this kept a
/// copy of its own, which never learned the MX / FP8 / type-39 / Q2_0 names.
#[cfg(feature = "encoder")]
fn parse_target_dtype(name: &str) -> anyhow::Result<rustllama_gguf::GgmlType> {
    rustllama_gguf::recipe::parse_dtype_name(name).ok_or_else(|| {
        anyhow::anyhow!(
            "unknown target dtype {name:?}. Supported: f32, f16, bf16, q4_0, q4_1, q5_0,              q5_1, q8_0, q8_1, q2_k, q3_k, q4_k, q5_k, q6_k, q8_k, tq1_0, tq2_0, iq1_s,              iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq4_nl, iq4_xs, mxfp4, mxfp4g,              mxfp6, mxfp8, fp8, q2_0"
        )
    })
}

fn run_lsp(
    base_url: String,
    model: String,
    max_tokens: u32,
    temperature: f32,
) -> anyhow::Result<()> {
    let cfg = rustllama_lsp::LspConfig {
        base_url,
        model,
        max_tokens,
        temperature,
        ..rustllama_lsp::LspConfig::default()
    };
    let session = rustllama_lsp::Session::new(cfg)?;
    // Take exclusive locks on stdin/stdout — LSP needs raw byte I/O,
    // and any other writer to stdout would corrupt the framed responses.
    let stdin = std::io::stdin().lock();
    let stdout = std::io::stdout().lock();
    session
        .run(stdin, stdout)
        .map_err(|e| anyhow::anyhow!("LSP session error: {e}"))?;
    Ok(())
}

fn init_tracing() {
    use tracing_subscriber::{fmt, EnvFilter};
    let _ = fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .try_init();
}

// ----- doctor -----

async fn doctor(config_path: &std::path::Path, sycl_smoke: bool) -> anyhow::Result<()> {
    println!("rustllama {} doctor", env!("CARGO_PKG_VERSION"));
    println!();

    let paths = rustllama_runtime::paths();
    println!("install:");
    println!(
        "  mode     = {}",
        if paths.portable { "portable" } else { "system" }
    );
    if let Ok(exe) = std::env::current_exe() {
        println!("  exe      = {}", exe.display());
    }

    println!();
    println!("config:");
    println!("  path     = {}", config_path.display());
    match rustllama_config::load(config_path) {
        Ok(_) => println!("  status   = ok"),
        Err(e) => println!("  status   = ERROR: {e}"),
    }

    println!();
    println!("runtime paths:");
    match rustllama_runtime::runtime_dir() {
        Ok(p) => println!("  runtime  = {}", p.display()),
        Err(e) => println!("  runtime  = ERROR: {e}"),
    }
    if let Some(d) = rustllama_hub::default_cache_dir() {
        println!("  models   = {}", d.display());
    }
    if let Some(d) = rustllama_tuner::default_cache_dir() {
        println!("  tuning   = {}", d.display());
    }
    println!("  sessions = {}", paths.sessions_dir.display());
    println!("  crashes  = {}", paths.crash_log_dir.display());

    println!();
    println!("server discovery:");
    match rustllama_runtime::read_alive_record() {
        Ok(Some(rec)) => println!(
            "  running on {}:{} (pid {}, owner {})",
            rec.bind_addr, rec.port, rec.pid, rec.owner
        ),
        Ok(None) => println!("  none running"),
        Err(e) => println!("  ERROR: {e}"),
    }

    println!();
    println!("toolchains:");
    // Diagnostic only. The default install root is platform-specific: Windows
    // ships under Program Files (x86); Linux defaults to /opt/intel/oneapi
    // (matching `rustllama-kernels-sycl/build.rs`); macOS has no oneAPI (SYCL
    // compiles to an inert stub there), so the probe is skipped entirely.
    #[cfg(target_os = "macos")]
    {
        println!("  oneAPI   = n/a (no oneAPI on macOS; SYCL is an inert stub)");
    }
    #[cfg(not(target_os = "macos"))]
    {
        #[cfg(windows)]
        let default_root = "C:\\Program Files (x86)\\Intel\\oneAPI";
        #[cfg(not(windows))]
        let default_root = "/opt/intel/oneapi";
        let oneapi = std::env::var("ONEAPI_ROOT")
            .ok()
            .filter(|p| std::path::Path::new(p).exists())
            .or_else(|| {
                std::path::Path::new(default_root)
                    .exists()
                    .then(|| default_root.to_string())
            });
        match oneapi {
            Some(p) => println!("  oneAPI   = found at {p}"),
            None => println!("  oneAPI   = NOT FOUND (install Base Toolkit 2025.0+ for GPU build)"),
        }
    }

    println!();
    println!("sycl:");
    match rustllama_kernels_sycl::device_count() {
        Ok(0) => {
            println!("  feature  = compiled in");
            println!("  devices  = 0 (no Intel GPU visible — check drivers / run `sycl-ls`)");
        }
        Ok(n) => {
            println!("  feature  = compiled in");
            println!(
                "  devices  = {n} (oneAPI sees {n} Intel GPU{})",
                if n == 1 { "" } else { "s" }
            );
        }
        Err(rustllama_kernels_sycl::SyclError::Unavailable) => {
            // Real-only build: SYCL is always compiled in, so Unavailable
            // means the SYCL/oneAPI runtime DLLs couldn't be loaded (not a
            // build variant).
            println!("  feature  = compiled in (SYCL runtime not loadable)");
            println!(
                "  devices  = n/a — Intel oneAPI runtime not found; install oneAPI or fix PATH"
            );
        }
        Err(e) => {
            println!("  feature  = compiled in");
            println!("  devices  = ERROR: {e}");
        }
    }

    // CUDA is a first-class peer of SYCL: the native compute kernels are
    // always compiled in, and NVIDIA GPUs are inventoried here exactly like
    // Intel GPUs above. The CUDA *driver* (dlopen, no toolkit) enumerates the
    // GPUs; `kernels_cuda::device_count()` reports how many the CUDA *runtime*
    // can actually launch kernels on ("compute-ready"). On a non-NVIDIA host
    // this prints `devices = 0`, mirroring the `sycl:` section on non-Intel.
    println!();
    println!("cuda:");
    let nvidia = rustllama_runtime::gpu_detect::detect_nvidia();
    let cuda_compute = rustllama_kernels_cuda::device_count();
    match nvidia.as_ref().filter(|i| !i.gpus.is_empty()) {
        Some(info) => {
            let n = info.gpus.len();
            println!("  feature  = compiled in");
            println!(
                "  devices  = {n} (CUDA driver sees {n} NVIDIA GPU{}; {cuda_compute} compute-ready)",
                if n == 1 { "" } else { "s" }
            );
            println!("  driver   = {}", info.driver_version_str());
            for g in &info.gpus {
                println!(
                    "    [{}] {} — {} MiB, compute {}.{}",
                    g.index,
                    g.name,
                    g.total_mem_bytes / (1024 * 1024),
                    g.compute_capability.0,
                    g.compute_capability.1
                );
            }
            if cuda_compute == 0 {
                println!(
                    "  note     = GPUs visible to the driver but the CUDA runtime could \
                     not launch kernels (driver/runtime mismatch?) — CUDA compute disabled"
                );
            }
        }
        None => {
            println!("  feature  = compiled in");
            println!("  devices  = 0 (no NVIDIA GPU visible to the CUDA driver)");
        }
    }

    if sycl_smoke {
        println!();
        println!("sycl smoke (RMSNorm parity vs CPU reference):");
        match run_sycl_rmsnorm_smoke() {
            SmokeResult::Pass { max_abs_err } => {
                println!("  result   = PASS  (max |gpu - cpu| = {max_abs_err:.4e})")
            }
            SmokeResult::Fail { reason } => println!("  result   = FAIL: {reason}"),
            SmokeResult::Skipped { reason } => println!("  result   = SKIPPED ({reason})"),
        }
    }

    Ok(())
}

enum SmokeResult {
    Pass { max_abs_err: f32 },
    Fail { reason: String },
    Skipped { reason: String },
}

/// End-to-end SYCL kernel sanity check. Runs `rsl_rmsnorm` against a
/// pure-Rust f32 reference for a small fixed input and compares the
/// outputs within f16 round-trip tolerance. Used by `rustllama doctor
/// --sycl-smoke` so the user can verify that their oneAPI build can
/// dispatch a GPU kernel end-to-end before plumbing it into a model
/// load. Mirrors the `sycl_rmsnorm_matches_cpu_reference` integration
/// test in `rustllama-kernels-sycl` but is callable from production
/// code, not just `#[test]`.
fn run_sycl_rmsnorm_smoke() -> SmokeResult {
    let count = match rustllama_kernels_sycl::device_count() {
        Ok(c) => c,
        Err(e) => {
            return SmokeResult::Skipped {
                reason: e.to_string(),
            }
        }
    };
    if count == 0 {
        return SmokeResult::Skipped {
            reason: "no SYCL GPUs visible".to_string(),
        };
    }
    let mut stream = match rustllama_kernels_sycl::create_stream(0) {
        Ok(s) => s,
        Err(e) => {
            return SmokeResult::Fail {
                reason: format!("create_stream: {e}"),
            }
        }
    };

    let n_rows: u32 = 2;
    let d: u32 = 64;
    let eps: f32 = 1e-5;

    let mut x = vec![0f32; (n_rows * d) as usize];
    for i in 0..d as usize {
        x[i] = (i as f32) * 0.05;
        x[d as usize + i] = if i % 2 == 0 { 0.3 } else { -0.3 };
    }
    let mut w = vec![0f32; d as usize];
    for i in 0..d as usize {
        w[i] = 0.5 + 0.5 * (i as f32 * 0.1).sin();
    }

    let x_f16: Vec<u16> = x
        .iter()
        .map(|v| half::f16::from_f32(*v).to_bits())
        .collect();
    let w_f16: Vec<u16> = w
        .iter()
        .map(|v| half::f16::from_f32(*v).to_bits())
        .collect();
    let x_round: Vec<f32> = x_f16
        .iter()
        .map(|b| half::f16::from_bits(*b).to_f32())
        .collect();
    let w_round: Vec<f32> = w_f16
        .iter()
        .map(|b| half::f16::from_bits(*b).to_f32())
        .collect();

    let mut y_ref = vec![0f32; (n_rows * d) as usize];
    for r in 0..n_rows as usize {
        let base = r * d as usize;
        let mut sum_sq = 0.0f32;
        for i in 0..d as usize {
            let v = x_round[base + i];
            sum_sq += v * v;
        }
        let scale = 1.0f32 / (sum_sq / d as f32 + eps).sqrt();
        for i in 0..d as usize {
            y_ref[base + i] = x_round[base + i] * scale * w_round[i];
        }
    }

    let mut y_gpu_bits = vec![0u16; (n_rows * d) as usize];
    if let Err(e) = rustllama_kernels_sycl::rmsnorm(
        &mut stream,
        &x_f16,
        &w_f16,
        &mut y_gpu_bits,
        n_rows,
        d,
        eps,
    ) {
        return SmokeResult::Fail {
            reason: format!("rmsnorm dispatch: {e}"),
        };
    }

    let mut max_abs_err = 0.0f32;
    for i in 0..(n_rows * d) as usize {
        let gpu = half::f16::from_bits(y_gpu_bits[i]).to_f32();
        let diff = (gpu - y_ref[i]).abs();
        if diff > max_abs_err {
            max_abs_err = diff;
        }
    }
    // 1e-2 absolute matches the parity test tolerance — f16 round-trip
    // alone costs ~2-3 decimal digits, so anything noticeably tighter
    // is going to false-fail on legitimate rounding.
    const TOL: f32 = 1e-2;
    if max_abs_err > TOL {
        SmokeResult::Fail {
            reason: format!("max |gpu - cpu| = {max_abs_err:.4e} exceeds tolerance {TOL:.0e}"),
        }
    } else {
        SmokeResult::Pass { max_abs_err }
    }
}

// ----- serve -----

/// One-time startup probe: detect and log which compute backend the
/// runtime will use, and make CPU fallback explicit in the logs. This is
/// the operator-facing answer to "is my GPU actually being used?" — a
/// driver problem, a missing oneAPI runtime, or a GPU-less container all
/// surface here as a clean "using CPU" line rather than a silent fallback.
///
/// Detection is failure-safe: `device_count()` returns `Err(Unavailable)`
/// on a mock (CPU-only) build, `Ok(0)` when the SYCL runtime is compiled
/// in but enumerates no usable device (no driver, no GPU passthrough in
/// Docker, broken oneAPI install — the delay-load guard turns all of
/// these into `Ok(0)` instead of an abort), and `Ok(n)` on success. The
/// engine's per-kernel dispatch already falls back to CPU on its own; this
/// only reports the decision and lists the devices a multi-GPU box exposes.
fn log_backend_selection() {
    // Multi-vendor GPU inventory. NVIDIA GPUs come from the CUDA driver
    // (runtime dlopen — no CUDA toolkit needed to *detect* them); Intel
    // GPUs from the SYCL / Level-Zero layer. Today Intel GPUs are
    // dispatched via the SYCL backend and NVIDIA GPUs are inventory-only
    // (the native CUDA compute backend, rustllama-kernels-cuda, is a
    // roadmap item). Auto-selection + Intel/NVIDIA mix-and-match key off
    // this full set.

    // ---- NVIDIA (CUDA driver + native compute crate) ----
    // Driver inventory (dlopen, no toolkit) enumerates the GPUs; the
    // native compute crate (rustllama-kernels-cuda, nvcc-built) reports
    // whether the CUDA *runtime* can actually create a stream + launch
    // kernels on them. Both non-zero ⇒ the CUDA backend is usable.
    let nvidia = rustllama_runtime::gpu_detect::detect_nvidia();
    let cuda_compute_devices = rustllama_kernels_cuda::device_count();
    if let Some(info) = &nvidia {
        for g in &info.gpus {
            tracing::info!(
                vendor = "nvidia",
                device = g.index,
                name = %g.name,
                vram_mb = g.total_mem_bytes / (1024 * 1024),
                compute_cap = %format!("{}.{}", g.compute_capability.0, g.compute_capability.1),
                cuda_driver = %info.driver_version_str(),
                cuda_compute = cuda_compute_devices > 0,
                "GPU detected (NVIDIA/CUDA — native compute kernels available; \
                 verify with `doctor --cuda-parity`)"
            );
        }
    }
    let nvidia_count = nvidia.as_ref().map(|i| i.gpus.len()).unwrap_or(0);

    // ---- Intel (SYCL / Level Zero) ----
    // `device_count()` counts SYCL device *enumerations*, not physical
    // GPUs: one Iris Xe is exposed TWICE — once via Level Zero, once via
    // OpenCL (same name + VRAM, different driver). Dedup by physical
    // identity (name, vendor, VRAM) so the inventory reports GPUs, not
    // backend views. A GPU seen via multiple *different* backends
    // collapses to one; two identical GPUs on the *same* backend stay
    // distinct (their shared backend name repeats within the group).
    let intel_count = match rustllama_kernels_sycl::device_count() {
        Ok(n) if n > 0 => {
            use std::collections::BTreeMap;
            // physical key -> list of (device_idx, driver, backend, xmx_capable)
            let mut groups: BTreeMap<(String, u32, u64), Vec<(u32, String, &'static str, bool)>> =
                BTreeMap::new();
            for idx in 0..n {
                match rustllama_kernels_sycl::device_info(idx) {
                    Ok(info) => {
                        let backend =
                            rustllama_kernels_sycl::current_backend_name(idx).unwrap_or("unknown");
                        groups
                            .entry((info.name.clone(), info.vendor_id, info.vram_mb()))
                            .or_default()
                            .push((idx, info.driver_version.clone(), backend, info.xmx_capable));
                    }
                    Err(e) => tracing::info!(
                        vendor = "intel",
                        device = idx,
                        error = %e,
                        "Intel GPU present but device-info query failed"
                    ),
                }
            }
            let mut physical_total = 0usize;
            for ((name, _vendor, vram_mb), entries) in &groups {
                // Physical count = the most times any single backend
                // appears in this group (identical GPUs on one backend
                // → N; one GPU via L0+OpenCL → both appear once → 1).
                let mut per_backend: BTreeMap<&str, usize> = BTreeMap::new();
                for (_, _, b, _) in entries {
                    *per_backend.entry(*b).or_default() += 1;
                }
                let physical = per_backend.values().copied().max().unwrap_or(1);
                physical_total += physical;
                let backends: Vec<&str> = per_backend.keys().copied().collect();
                let indices: Vec<u32> = entries.iter().map(|(i, _, _, _)| *i).collect();
                // bf16 XMX/DPAS capable (Arc Xe-HPG / PVC); same across identical
                // devices in a group. Informational — the XMX GEMM is opt-in.
                let xmx_capable = entries.iter().any(|(_, _, _, x)| *x);
                // Active backend = the one dispatch actually uses: Level
                // Zero if available, else OpenCL, else whatever's present
                // (matches `first_enabled_sycl_device_index`).
                let active_backend = if per_backend.contains_key("level_zero") {
                    "level_zero"
                } else if per_backend.contains_key("opencl") {
                    "opencl"
                } else {
                    backends.first().copied().unwrap_or("unknown")
                };
                tracing::info!(
                    vendor = "intel",
                    name = %name,
                    vram_mb = vram_mb,
                    physical_gpus = physical,
                    device_indices = ?indices,
                    backends = %backends.join(", "),
                    active_backend = active_backend,
                    xmx_capable = xmx_capable,
                    "GPU detected (Intel/SYCL{})",
                    if entries.len() > physical {
                        " — one physical GPU exposed via Level Zero + OpenCL; \
                         dispatching via Level Zero"
                    } else {
                        ""
                    }
                );
            }
            physical_total
        }
        // Ok(0) = SYCL compiled in but no device; Err(Unavailable) =
        // CPU-only (mock) build; Err(other) = probe failure. All → no
        // usable Intel GPU via SYCL.
        _ => 0,
    };

    // ---- Effective backend summary ----
    // Apple Metal: inert (0) off Apple. A Mac had logged "compute backend = CPU" here.
    let metal_count = rustllama_kernels_mlx::device_count();
    if intel_count + nvidia_count == 0 && metal_count > 0 {
        tracing::info!(
            metal_gpus = metal_count,
            "compute backend = Metal (Apple GPU, unified memory). Validate its kernels with \
             `doctor --metal-parity`; per-model CPU/GPU placement is chosen by the \
             memory-fit planner / tuner."
        );
    } else if intel_count + nvidia_count == 0 {
        tracing::info!(
            "compute backend = CPU: no usable GPU detected (no SYCL/CUDA/Metal GPU, \
             or the GPU runtime failed to load); all inference runs on CPU"
        );
    } else {
        tracing::info!(
            intel_gpus = intel_count,
            nvidia_gpus = nvidia_count,
            cuda_compute_devices,
            "GPU inventory: {intel_count} Intel (SYCL) + {nvidia_count} NVIDIA (CUDA, \
             {cuda_compute_devices} compute-ready). Intel GPUs dispatch via the SYCL \
             backend; the native CUDA kernels are built in — validate them with \
             `doctor --cuda-parity`. Per-model CPU/GPU placement is chosen by the \
             VRAM-fit planner / tuner."
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
async fn serve(
    config_path: &std::path::Path,
    models: Vec<std::path::PathBuf>,
    lora: Option<std::path::PathBuf>,
    eagle_head: Option<std::path::PathBuf>,
    strata: Option<std::path::PathBuf>,
    ip: Option<String>,
    port: Option<u16>,
    api_key: Option<String>,
    no_cpu: bool,
    no_gpu: bool,
    disabled_cpus: Option<String>,
    vram_only: bool,
    profile: Option<&str>,
) -> anyhow::Result<()> {
    use rustllama_server::{AppState, ServingModel};
    use std::net::SocketAddr;

    let mut cfg = rustllama_config::load_with_profile(config_path, profile).unwrap_or_default();
    if let Some(name) = profile {
        if !name.is_empty() {
            println!("rustllama: profile `{name}` active");
        }
    }

    // `--api-key` overrides `[server].api_key` (and the RUSTLLAMA_API_KEY env
    // override already folded in by config load) — flag > env > config. This
    // is the bearer token remote clients must present as
    // `Authorization: Bearer <token>`; empty keeps open access.
    if let Some(key) = api_key {
        cfg.server.api_key = key;
    }

    // `--lora` overrides `[model].lora` (P11 merge-at-load for the startup
    // default model).
    if let Some(lp) = lora {
        cfg.model.lora = Some(lp);
    }

    // `--eagle-head` overrides `[model].eagle_head` (P10b EAGLE draft head for
    // the startup default model).
    if let Some(ep) = eagle_head {
        cfg.model.eagle_head = Some(ep);
    }

    // Device / memory-tier CLI flags override the corresponding
    // `[inference]` config keys, exactly like `--ip`/`--port` override
    // `[server]`. These then flow to the engine + server via config +
    // `promote_memory_env_from_config` (the env vars runtime/engine read).
    if no_cpu {
        cfg.inference.cpu_enabled = false;
    }
    if no_gpu {
        cfg.inference.gpu_enabled = false;
    }
    // Both tiers off leaves the placement planner nothing to target. Config
    // `validate()` catches this at load, but the CLI flags override cfg AFTER
    // load, so re-check here.
    if !cfg.inference.cpu_enabled && !cfg.inference.gpu_enabled {
        anyhow::bail!(
            "--no-cpu and --no-gpu (or [inference].cpu_enabled/gpu_enabled) are both \
             disabled — no compute tier remains; enable at least one"
        );
    }
    if vram_only {
        cfg.inference.vram_only = true;
    }
    if let Some(csv) = disabled_cpus.as_deref() {
        cfg.inference.disabled_cpus = csv
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter_map(|t| t.trim().parse::<u32>().ok())
            .collect();
    }
    // Promote the CPU-tier settings to env EARLY (before the server binds),
    // so the inventory surfaces (`/v1/capabilities`, `/v1/tuning_summary`)
    // reflect them even when the server starts with no model loaded. The
    // per-model `promote_memory_env_from_config` below is idempotent (a set
    // env var wins), so this doesn't double-apply.
    promote_cpu_tier_env_from_config(&cfg.inference);

    // Single-instance guard: take the advisory `runtime/server.lock`
    // and hold it for the whole process lifetime. A second server
    // (CLI or the GUI's embedded serve) against the same runtime dir
    // then fails fast here instead of racing on the bind port + the
    // `runtime/server.json` discovery record. The guard drops when
    // `serve` returns (or the process exits), releasing the lock. A
    // stale lock from a crashed server is auto-released by the OS
    // (advisory lock tied to the file handle), so this never blocks on
    // a dead predecessor. A filesystem error is non-fatal — we log and
    // serve without the guard rather than refuse to start.
    let _server_lock: Option<rustllama_runtime::ServerLock> =
        match rustllama_runtime::acquire_server_lock() {
            Ok(Some(guard)) => Some(guard),
            Ok(None) => anyhow::bail!(
                "another rustllama server is already running against this runtime \
                 directory (runtime/server.lock is held). Stop it first, or point \
                 this instance at a separate install/data directory."
            ),
            Err(e) => {
                tracing::warn!(error = %e, "could not acquire runtime/server.lock; \
                    starting without the single-instance guard");
                None
            }
        };

    // Install the Job Object sandbox before any heavy allocation
    // (model load, engine spawn). The memory cap acts on every
    // subsequent malloc, so attaching here catches a malformed-GGUF
    // runaway alloc cleanly. Non-zero `sandbox_memory_limit_mb`
    // engages the limiter; `0` keeps the legacy unlimited path.
    if cfg.server.sandbox_memory_limit_mb > 0 {
        let bytes = (cfg.server.sandbox_memory_limit_mb as u64) * 1024 * 1024;
        match rustllama_runtime::sandbox::install(rustllama_runtime::sandbox::SandboxConfig {
            memory_limit_bytes: bytes,
            kill_on_close: true,
        }) {
            Ok(()) => tracing::info!(
                memory_limit_mb = cfg.server.sandbox_memory_limit_mb,
                "process sandbox engaged"
            ),
            Err(e) => tracing::warn!(
                error = %e,
                "sandbox install failed — continuing without sandboxing"
            ),
        }
    }

    // Detect and log the compute backend up-front so a CPU fallback
    // (missing driver, GPU-less container, broken oneAPI) is visible in
    // the startup log rather than inferred from performance.
    log_backend_selection();

    let bind_addr = ip.unwrap_or_else(|| cfg.server.bind_addr.clone());
    let port = port.unwrap_or(cfg.server.port);
    let addr: SocketAddr = format!("{}:{}", authority_host(&bind_addr), port)
        .parse()
        .map_err(|e| anyhow::anyhow!("invalid --ip {bind_addr} / --port {port}: {e}"))?;

    let max_pending = cfg.server.max_pending_per_model as usize;
    let concurrency = cfg.server.concurrency.max(1) as usize;
    // Host-environment hint for tool/function-calling: server-wide,
    // computed once, injected into tools requests so the model picks the
    // right shell dialect. Mirror `[server].tool_environment_hint` into
    // the server's process-global toggle (default true).
    rustllama_server::env_hint::set_tool_environment_hint_enabled(cfg.server.tool_environment_hint);
    // Where a reasoning model's thinking span goes in chat responses (default: apart
    // from the answer — `reasoning_content` / `thinking` blocks / `message.thinking`).
    rustllama_server::reasoning::set_reasoning_format(&cfg.server.reasoning_format);
    // What the server does with a conversation longer than the context window (default
    // off: API clients compact their own history; rustllama's UIs ask per request).
    rustllama_server::compaction::set_compaction(&cfg.server.compaction);
    // Engine selection: the CONTIGUOUS `ContiguousEngine` is the DEFAULT; the paged
    // `PagedBatchEngine` (continuous batching) is OPT-IN via an explicit
    // `[server].fused_decode = true`. This reverses the old P9 default-on: the
    // paged path does not drive a GPU on the single-user decode path today (it
    // decodes on CPU and can degrade output on some models), while the
    // contiguous engine uses the GPU and is coherent — so it is the default and
    // paged is opt-in. `tune --batching` still measures the single-stream A/B
    // and records a winner (surfaced in `config show`), but it no longer flips
    // serve to paged automatically — only an explicit `Some(true)` does.
    // Resolution policy lives in `ServerConfig::use_paged_engine` /
    // `contiguous_multi_flight` (unit-tested there); replicated here as the
    // same one-liners over the copied `fused_decode` because `cfg.server` is
    // already partially moved (bind_addr) and can't be borrowed as `&self`.
    let configured_fused: Option<bool> = cfg.server.fused_decode;
    let mut use_fused_decode = matches!(configured_fused, Some(true));
    let fused_source = match configured_fused {
        Some(true) => "explicit [server].fused_decode = true (paged, opt-in)",
        Some(false) => "explicit [server].fused_decode = false (contiguous)",
        None => "unset \u{21d2} contiguous default (paged is opt-in via fused_decode = true)",
    };
    tracing::info!(
        use_fused_decode,
        source = fused_source,
        "serve engine selection (contiguous default; paged batching opt-in)"
    );
    // Contiguous fork count. The per-fork multi-flight pool duplicates the KV
    // cache per fork and (today) buys no real request parallelism, so we only
    // build >1 fork when the operator EXPLICITLY asked for the contiguous
    // engine (`fused_decode = false`). An UNSET value (the contiguous default)
    // stays single-flight so the default never silently 4×'s a single user's
    // RAM via the `concurrency` default. Same policy as
    // `ServerConfig::contiguous_multi_flight` (inlined — `cfg.server` is
    // partially moved above, so the `&self` method can't be called here).
    let fork_concurrency = if configured_fused == Some(false) {
        concurrency
    } else {
        1
    };
    // F6-A: fail-closed VLM guard (primary site). A vision/multimodal model is
    // served as a text-decoder GGUF + a separate `[model].mmproj` companion that
    // only the contiguous `ContiguousEngine` knows how to `attach_mmproj`. The
    // `PagedBatchEngine` has no image-embed row source yet (F6-B), so loading a
    // VLM there would silently drop every image → text-only output. The mmproj
    // companion is known HERE (not at `PagedBatchEngine::load`, which sees only
    // the text GGUF), so force the contiguous engine when one is configured.
    if use_fused_decode && cfg.model.mmproj.is_some() {
        tracing::warn!(
            "fused_decode requested but [model].mmproj (vision/VLM) is configured; \
             falling back to the contiguous ContiguousEngine (continuous batching has no \
             image-embed path yet). Unset [model].mmproj or disable fused_decode to \
             silence this."
        );
        use_fused_decode = false;
    }
    if use_fused_decode && cfg.inference.kv_cache_layout != "paged" {
        tracing::warn!(
            kv_cache_layout = %cfg.inference.kv_cache_layout,
            "fused_decode is enabled; PagedBatchEngine uses its own paged KV pool \
             regardless of [inference].kv_cache_layout"
        );
    }

    // Optional engine: when `[model].path` is configured we load it
    // up-front and seed the registry with it. When it's empty (fresh
    // install, or the user wants to load models exclusively via the
    // GUI / `POST /v1/models/load`) the server starts with an empty
    // registry. No mock fallback — that was a footgun where every
    // chat emitted canned tokens against a "live"-looking server.
    //
    // Two backends (`use_fused_decode` was resolved above — contiguous is the
    // DEFAULT, paged is opt-in via `fused_decode = true`):
    //   - **Fused decode** (opt-in, `fused_decode = true`): load
    //     [`PagedBatchEngine`]. One shared paged KV pool + driver thread
    //     arbitrates fused multi-slot decode across up to `concurrency`
    //     HTTP requests.
    //   - **ContiguousEngine + multi-flight** (the default; `fork_concurrency` > 1
    //     only on an explicit `fused_decode = false`, else single-flight):
    //     `fork_concurrency` independent forks via `with_concurrency`.
    // Startup model list. Explicit `--model` paths win over `[model].path`;
    // the FIRST entry becomes the server default (the rest are registered
    // alongside it and reachable by id / via `swap`). Empty → start with an
    // empty registry (load later via the GUI / `POST /v1/models/load`).
    let startup_models: Vec<std::path::PathBuf> = if !models.is_empty() {
        models
    } else {
        cfg.model.path.clone().into_iter().collect()
    };
    // Resolve each `--model` entry the same way `model use`/`rm` do: an
    // existing path (absolute or CWD-relative) is kept verbatim, otherwise
    // the string is treated as a hub ref / cached id and mapped to its
    // location under `models/<org>__<repo>/<file>`. Without this,
    // `serve --model <the exact ref you pulled>` failed with "not found"
    // even though the file sat in the cache — the user had to spell out the
    // full nested path. An entry that resolves to nothing is left as typed
    // so the existence check below reports it against the user's spelling.
    let startup_models: Vec<std::path::PathBuf> = startup_models
        .iter()
        .map(|m| resolve_model_path(&m.to_string_lossy()).unwrap_or_else(|_| m.clone()))
        .collect();
    for m in &startup_models {
        if !m.exists() {
            anyhow::bail!(
                "--model {}: not found (pass a `.gguf` file, a `.safetensors` \
                 AWQ/GPTQ checkpoint, an MLX model directory, or a hub ref / \
                 cached id like `org/repo:file.gguf` you've `pull`ed)",
                m.display()
            );
        }
    }

    // Load (and, on first sight, auto-tune) each startup model. Autotune is
    // now MANDATORY before a model is served: the one-time full sweep runs
    // (progress echoed to this console) whenever the model has never been
    // tuned on this device, populating the tuner-cache winners the load below
    // reads (kv_dtype / placement / per-device perf + the coherence
    // guardrail). An already-cached model is an INSTANT no-op; a failed sweep
    // is non-fatal (the load falls back to config + guardrail defaults).
    //
    // This runs for the GUI's embedded server too (`RUSTLLAMA_GUI_EMBEDDED`):
    // a startup model configured via `[model].path` is NOT marked ready until
    // its tune completes — the server binds its port only after the model is
    // tuned + loaded, so the health/ready signal flips true only post-tune.
    // (The GUI's on-demand loads go through POST /v1/models/load, which runs
    // the same mandatory tune behind its progress modal.)
    let mut loaded_startup: Vec<(ServingModel, String)> = Vec::new();
    // P11: the `[model].lora` / `--lora` adapter merges into the FIRST
    // (default) startup model only. Cloned out of `cfg` so the per-model
    // borrow below doesn't conflict with the loop's other `cfg` reads.
    let startup_lora_path = cfg.model.lora.clone();
    // P10b: the `[model].eagle_head` / `--eagle-head` companion attaches to the
    // FIRST (default) startup model only. Cloned out of `cfg` like the LoRA path.
    let startup_eagle_path = cfg.model.eagle_head.clone();
    // Strata's native .strata container for Compact Qwen4 expert weights.
    // Applied to the FIRST (default) startup model only.
    let startup_strata_path = strata.clone();
    // Everything the per-model load reads besides the model: kept by the server's
    // on-demand loader (below), so a model loaded later comes back as at startup.
    let load_env = ServeLoadEnv {
        cfg: cfg.clone(),
        use_fused_decode,
        concurrency,
        fork_concurrency,
        max_pending,
    };
    for (model_idx, path) in startup_models.iter().enumerate() {
        let startup_lora: Option<&std::path::Path> = if model_idx == 0 {
            startup_lora_path.as_deref()
        } else {
            None
        };
        let startup_eagle: Option<&std::path::Path> = if model_idx == 0 {
            startup_eagle_path.as_deref()
        } else {
            None
        };
        let startup_strata: Option<&std::path::Path> = if model_idx == 0 {
            startup_strata_path.as_deref()
        } else {
            None
        };
        let loaded_one = load_serve_model(&load_env, path, startup_lora, startup_eagle, startup_strata).await?;
        loaded_startup.push(loaded_one);
    }
    if startup_models.is_empty() {
        tracing::info!(
            "no model configured; starting with empty registry — load a model \
             via the GUI Models page or `POST /v1/models/load`"
        );
    }

    // Seed the registry: the first startup model is the default; register
    // any remaining ones alongside it. The loaded cap is bumped so none of
    // the explicitly-requested startup models is immediately LRU-evicted
    // (0 keeps the "unlimited registry" semantics).
    // Byte budget of the embedding / rerank result caches (0 disables them).
    rustllama_server::set_result_cache_mb(cfg.server.result_cache_mb);
    // Where each startup model came from: an idle-expired one is loaded from here again.
    let startup_sources: Vec<(String, std::path::PathBuf)> = loaded_startup
        .iter()
        .zip(startup_models.iter())
        .map(|((_, id), path)| (id.clone(), path.clone()))
        .collect();
    let (state, model_id_for_record): (AppState, Option<String>) = if loaded_startup.is_empty() {
        (
            AppState::empty(
                env!("CARGO_PKG_VERSION").to_string(),
                cfg.server.max_loaded_models as usize,
                max_pending,
            )
            .with_config_path(config_path.to_path_buf()),
            None,
        )
    } else {
        let cfg_cap = cfg.server.max_loaded_models as usize;
        let cap = if cfg_cap == 0 {
            0
        } else {
            cfg_cap.max(loaded_startup.len())
        };
        let mut it = loaded_startup.into_iter();
        let (first_serving, first_id) = it.next().unwrap();
        let record_id = first_id.clone();
        let state =
            AppState::with_max_loaded(first_serving, env!("CARGO_PKG_VERSION").to_string(), cap)
                .with_config_path(config_path.to_path_buf());
        for (serving, model_id) in it {
            tracing::info!(model = %model_id, "registering additional startup model");
            state.upsert(serving).await;
        }
        (state, Some(record_id))
    };
    let state = state.with_mcp_servers(&cfg.mcp_servers, cfg.server.mcp_request_urls);
    for s in cfg.mcp_servers.iter().filter(|s| s.enabled) {
        tracing::info!(
            server = %s.label,
            transport = if s.url.is_empty() { "stdio" } else { "http" },
            require_approval = %s.require_approval,
            "MCP server configured for /v1/responses mcp tools"
        );
    }
    // On-demand loading and keep-alive (Ollama's `keep_alive`): a request naming a model
    // that is not loaded — any cached one, or one the keep-alive unloaded, the default
    // included — loads it through the startup load above; `[server].keep_alive` (default
    // never) and each request's own unload idle models.
    let state = state.with_model_loader(serve_model_loader(
        load_env.clone(),
        startup_models.first().cloned(),
        startup_lora_path.clone(),
        startup_eagle_path.clone(),
        startup_strata_path.clone(),
    ));
    for (id, path) in startup_sources {
        state.note_source(&id, path).await;
    }
    if let Some(ka) = rustllama_config::parse_keep_alive(&cfg.server.keep_alive) {
        state.set_default_keep_alive(ka).await;
    }
    state.spawn_keep_alive_reaper();
    // Open the sqlite-backed conversations store so `/api/conversations`
    // becomes functional and the CLI's `conv` subcommands have data to
    // read. Failures here are non-fatal — the server still serves chats
    // even without history persistence; the user just loses the
    // sidebar / `conv` flow. Slim builds (`--no-default-features`)
    // compile the whole block out; /api/conversations 501s.
    #[cfg(feature = "history")]
    let state = match conv_db_path() {
        Some(path) => match rustllama_server::history::HistoryStore::open(path.clone()) {
            Ok(store) => {
                tracing::info!(path = %path.display(), "conversation history store ready");
                state.with_history(Arc::new(store))
            }
            Err(e) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %e,
                    "failed to open conversation history store — /api/conversations will 501"
                );
                state
            }
        },
        None => state,
    };

    // Enable the lazy embedding-model slot when [embeddings] is
    // configured. The slot itself is empty until the first
    // /v1/embeddings request triggers the load — eager-load at
    // startup would hold ~200MB-2GB of weights for a feature
    // most servers never invoke.
    let state = if cfg.embeddings.path.is_some() || cfg.embeddings.hub.is_some() {
        tracing::info!("[embeddings] configured — lazy-load slot enabled");
        state.with_embedding_slot()
    } else {
        state
    };
    // Same lazy-load story for [reranker] — backs POST /v1/rerank
    // when configured, otherwise the endpoint 501s with the
    // "no model configured" diagnostic.
    let state = if cfg.reranker.path.is_some() || cfg.reranker.hub.is_some() {
        tracing::info!("[reranker] configured — lazy-load slot enabled");
        state.with_reranker_slot()
    } else {
        state
    };

    // Attach bearer-token auth when [server].api_key is non-empty.
    // The middleware bypasses /healthz and loopback connections so
    // the GUI's own fetches and local CLI clients keep working
    // without a header; LAN clients must present `Authorization:
    // Bearer <key>`. Empty key keeps the legacy open-access path.
    // Install the CPU thread pool early — rayon's global pool can
    // only be built once per process, and any later attempt is a
    // no-op. `0` (default) lets rayon's heuristic pick.
    //
    // When any logical processor is disabled (config `disabled_cpus` +/or
    // `RUSTLLAMA_DISABLED_CPUS`), build a pool sized to — and thread-
    // affinity-pinned onto — the ENABLED set so disabled cores run no
    // kernel work. With no disabled cores this is exactly the historical
    // path (no pinning), preserving current perf.
    {
        let disabled: std::collections::HashSet<u32> = cfg
            .inference
            .disabled_cpus
            .iter()
            .copied()
            .chain(rustllama_runtime::disabled_cpu_indices())
            .collect();
        // F11: NUMA-aware placement is opt-in (config `numa_aware` OR
        // `RUSTLLAMA_NUMA_AWARE=1`) AND only engages when the host is genuinely
        // multi-node. On a single-node host (every laptop/desktop, incl. this
        // box) `numa_multi` is false and the paths below are byte-identical to
        // before.
        let numa_opt_in = cfg.inference.numa_aware
            || std::env::var("RUSTLLAMA_NUMA_AWARE")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
        let numa_topo = numa_opt_in.then(rustllama_kernels_cpu::numa::detect);
        let numa_multi = numa_topo
            .as_ref()
            .map(|t| t.is_multi_node())
            .unwrap_or(false);
        if disabled.is_empty() && !numa_multi {
            rustllama_kernels_cpu::install_thread_pool(cfg.inference.threads as usize);
        } else {
            let total = std::thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(1);
            let enabled: Vec<u32> = (0..total).filter(|i| !disabled.contains(i)).collect();
            let mut dl: Vec<u32> = disabled.iter().copied().collect();
            dl.sort_unstable();
            tracing::info!(
                disabled_cpus = ?dl,
                enabled_cores = enabled.len(),
                total_cores = total,
                "CPU affinity: pinning rayon workers to enabled logical processors"
            );
            if numa_multi {
                // Node-grouped pinning (reorder only — never drops a worker).
                let topo = numa_topo.as_ref().unwrap();
                rustllama_kernels_cpu::install_thread_pool_numa(
                    enabled,
                    cfg.inference.threads as usize,
                    topo,
                );
            } else {
                rustllama_kernels_cpu::install_thread_pool_pinned(
                    enabled,
                    cfg.inference.threads as usize,
                );
            }
        }
    }

    // Opportunistic-refine background task. Spawn before the server
    // starts taking requests so its first idle window doesn't miss
    // any. Idle threshold is 5 minutes (300s) per the plan's
    // "v1.1 — refine in idle time" description. No-op when the
    // config flag is off.
    if cfg.tuning.opportunistic_refine {
        let _ = rustllama_server::spawn_opportunistic_refine_task(state.clone(), 300);
        tracing::info!("opportunistic-refine task spawned (idle threshold = 5 min)");
    }

    let state = match rustllama_server::AuthState::new_with_rate_limit(
        &cfg.server.api_key,
        cfg.server.rate_limit_per_minute,
    ) {
        Some(auth) => {
            tracing::info!(
                rate_limit_per_minute = cfg.server.rate_limit_per_minute,
                require_auth_loopback = cfg.server.require_auth_loopback,
                "bearer-token auth enabled — {} still bypass",
                if cfg.server.require_auth_loopback {
                    "/healthz only"
                } else {
                    "loopback connections + /healthz"
                }
            );
            state.with_auth(auth.require_loopback_auth(cfg.server.require_auth_loopback))
        }
        None => state,
    };

    // Open the audit-log sink when [server].audit_log = true. Path
    // default is `<crash_log_dir>/audit.log.jsonl` so it lives
    // alongside crash dumps in the user-data layout (and gets
    // redirected the same way under portable mode). An open failure
    // is non-fatal — log a warning and keep serving without audit.
    let state = if cfg.server.audit_log {
        let resolved_path = if cfg.server.audit_log_path.is_empty() {
            rustllama_runtime::paths()
                .crash_log_dir
                .join("audit.log.jsonl")
        } else {
            std::path::PathBuf::from(&cfg.server.audit_log_path)
        };
        match rustllama_server::AuditSink::try_open(resolved_path.clone()) {
            Ok(sink) => {
                tracing::info!(path = %resolved_path.display(), "audit log enabled");
                state.with_audit_sink(sink)
            }
            Err(e) => {
                tracing::warn!(
                    path = %resolved_path.display(),
                    error = %e,
                    "failed to open audit log — continuing without"
                );
                state
            }
        }
    } else {
        state
    };

    let record = rustllama_runtime::ServerRecord {
        pid: std::process::id(),
        port,
        bind_addr: bind_addr.clone(),
        started_at: chrono_lite_now(),
        model_id: model_id_for_record,
        version: state.version.clone(),
        owner: "serve".to_string(),
    };
    rustllama_runtime::write_record(&record)?;

    // Compute + surface LAN URLs when the bind covers external
    // interfaces (0.0.0.0). Skip for localhost-only binds — the URL
    // list would just echo back the loopback and confuse users.
    if matches!(bind_addr.as_str(), "0.0.0.0" | "::") {
        let lan_urls = enumerate_lan_urls(port);
        if lan_urls.is_empty() {
            println!("listening on 0.0.0.0:{port} (no non-loopback IPv4 interfaces found)");
        } else {
            println!("rustllama listening on:");
            for url in &lan_urls {
                println!("  {url}");
            }
        }
        rustllama_server::set_lan_urls(lan_urls);
    } else {
        println!(
            "rustllama listening on http://{}:{port}",
            authority_host(&bind_addr)
        );
    }

    // When `serve` is invoked by the embedded GUI process (signalled
    // via the `RUSTLLAMA_GUI_EMBEDDED` env var that `run_gui` sets
    // before spawning us), and the user hasn't already configured
    // `[server].cors_origins`, default to wildcard so the webview's
    // `http://tauri.localhost` origin can read responses. Without
    // this every fetch from the GUI reports the server as "offline"
    // — the request reaches the server, but the browser blocks JS
    // from reading the response under same-origin-policy.
    //
    // Standalone `rustllama serve` keeps the existing empty default
    // (no CORS headers) so the server stays locked down by default.
    // Users running an external `rustllama serve` plus the GUI need
    // to set `[server].cors_origins = ["*"]` (or the specific Tauri
    // origin) in their config.
    let mut cors_origins = cfg.server.cors_origins.clone();
    let embedded = std::env::var("RUSTLLAMA_GUI_EMBEDDED").is_ok();
    if embedded && cors_origins.is_empty() {
        tracing::info!("embedded-GUI mode detected; defaulting cors_origins = [\"*\"]");
        cors_origins = vec!["*".to_string()];
    }
    // Always allow the Tauri webview origins so a separately-launched
    // `rustllama gui` can talk to a pre-existing `rustllama serve`
    // without the operator having to set CORS in config. The Tauri
    // 2 webview's `fetch()` carries `Origin: http://tauri.localhost`
    // on Windows (and the https variant on some platforms); adding
    // those is a no-op for non-GUI clients and doesn't expose the
    // server to web browsers (the schemes aren't reachable from
    // arbitrary pages).
    if !cors_origins.iter().any(|o| o == "*") {
        for origin in ["http://tauri.localhost", "https://tauri.localhost"] {
            if !cors_origins.iter().any(|o| o == origin) {
                cors_origins.push(origin.to_string());
            }
        }
    }
    let result = rustllama_server::run_with_cors(state, addr, &cors_origins).await;
    let _ = rustllama_runtime::remove_record();
    result?;
    Ok(())
}

/// Format a host for use in a URL / socket authority: bracket a bare
/// IPv6 literal (`::1` → `[::1]`), pass IPv4 / hostnames / already-
/// bracketed forms through unchanged.
/// What `serve`'s per-model load reads besides the model itself. The server's on-demand
/// loader keeps a copy, so a model loaded after startup — by a request naming it, after
/// the keep-alive unloaded it, or through `POST /v1/models/load` — is loaded exactly as a
/// startup model is (that endpoint had its own load path, which took a model's whole
/// trained window: 32K and 7 GB of an 8 GB card for a 4B model).
#[derive(Clone)]
struct ServeLoadEnv {
    cfg: rustllama_config::Config,
    use_fused_decode: bool,
    concurrency: usize,
    fork_concurrency: usize,
    max_pending: usize,
}

/// Load one model the way `serve` does at startup: the first-load autotune, the
/// GPU-residency env, then the paged or contiguous engine with every config and tuner
/// knob applied. `startup_lora` / `startup_eagle`: the default model's merge-at-load
/// adapter and EAGLE head. `startup_strata`: Strata's native container for Compact Qwen4
/// expert weights (when the GGUF has placeholder tensors).
async fn load_serve_model(
    env: &ServeLoadEnv,
    path: &std::path::PathBuf,
    startup_lora: Option<&std::path::Path>,
    startup_eagle: Option<&std::path::Path>,
    startup_strata: Option<&std::path::Path>,
) -> anyhow::Result<(rustllama_server::ServingModel, String)> {
    use rustllama_engine::paged_batch::PagedBatchEngine;
    use rustllama_engine::{ContiguousEngine, Engine};
    use rustllama_server::ServingModel;
    use std::sync::Arc;
    let cfg = &env.cfg;
    let (use_fused_decode, concurrency, fork_concurrency, max_pending) = (
        env.use_fused_decode,
        env.concurrency,
        env.fork_concurrency,
        env.max_pending,
    );
    // This model's own tuner winners (over the system-wide ones).
    let tuned_key = rustllama_tuner::model_key(path);
    // A directory model the GGUF importer does not read has no GGUF to merge
    // into (warn + skip below).
    if startup_lora.is_some() && rustllama_gguf::is_non_gguf_dir(&path) {
        tracing::warn!(
            model = %path.display(),
            "--lora / [model].lora ignored: LoRA merge is GGUF-only (this is a model directory)"
        );
    }
    // P10b — the EAGLE head attaches on the contiguous-KV ContiguousEngine only.
    // Warn (then skip) when the first model routes through the fused-decode
    // paged engine or is a model directory.
    if startup_eagle.is_some() && (use_fused_decode || rustllama_gguf::is_non_gguf_dir(&path)) {
        tracing::warn!(
            model = %path.display(),
            "--eagle-head / [model].eagle_head ignored: EAGLE speculation \
             attaches on the contiguous-KV engine (not the fused-decode paged \
             path / a model directory)"
        );
    }
    // Mandatory first-load auto-tune for THIS model, before it loads.
    // The tune subprocess loads via the GGUF path, so a model DIRECTORY the
    // GGUF importer does not read (AWQ / GPTQ export) has no GGUF to tune — skip;
    // it loads with engine defaults (F32 contiguous KV).
    if !rustllama_gguf::is_non_gguf_dir(&path) {
        let path = path.clone();
        let _ = tokio::task::spawn_blocking(move || {
            rustllama_server::maybe_first_load_autotune(&path, true)
        })
        .await;
    }
    // GPU-residency setup for BOTH engines (contiguous + paged). Must run
    // BEFORE either engine's `LlamaModel::load` (it sets process env read at
    // load): force `keep_quant_raw` on when a GPU is present so quantized
    // tensors stay PACKED (the USM/CUDA pre-upload only covers `*Raw`
    // tensors, and packed matvec is the fast GPU kernel). Without it, sub-L3
    // tensors dequant to F16 — which has NO CUDA kind — and fall to the CPU
    // ladder: that was the paged (fused-decode) engine's "GPU idle / CPU-
    // bound ~15 tok/s" bug (the contiguous branch set this, the paged one
    // never did). CPU-only serving keeps the config default (F16 is faster
    // on CPU). `promote_memory_env_from_config` applies the typed
    // `LoadOptions` (zerocopy / lock-ram / prefill-batched(_hybrid) /
    // memory-budget / kv-persist / moe-* / ssm) to the accel cells for both.
    {
        let gpu_present = rustllama_kernels_sycl::device_count()
            .map(|n| n > 0)
            .unwrap_or(false)
            || rustllama_kernels_cuda::device_count() > 0;
        if cfg.inference.keep_quant_raw || gpu_present {
            std::env::set_var("RUSTLLAMA_KEEP_QUANT_RAW", "1");
            tracing::info!(
                gpu_present,
                "keep_quant_raw enabled: quantized tensors stay in raw GGUF form \
                 (packed USM pre-upload + packed GPU matvec; skips F16 dequant)"
            );
        }
        promote_memory_env_from_config(&cfg.inference, &cfg.tuning, &tuned_key);
    }
    let loaded_one: (ServingModel, String) = if use_fused_decode {
        let max_ctx = resolve_config_ctx(cfg.inference.ctx_size, path) as usize;
        tracing::info!(
            model = %path.display(),
            max_ctx,
            max_slots = concurrency,
            "loading PagedBatchEngine (fused-decode CB mode)"
        );
        // Feature 3b: thread `[inference].max_num_batched_tokens` into the
        // paged driver. `0` (default) keeps the inline-prefill + separate
        // batched-decode path; a positive budget turns on the ragged mixed
        // prefill+decode forward. `RUSTLLAMA_MAX_BATCHED_TOKENS` still wins
        // (env-over-config) — resolved inside the engine.
        // #1: honor the EXPLICIT placement config on the paged driver — the
        // `[inference].n_gpu_layers` override (AUTO/999 ⇒ all-GPU `u32::MAX`;
        // the MEASURED auto-heat placement is contiguous-engine-only) and the
        // `[inference].placement.overrides` CPU-force patterns. These install
        // on the driver thread at `driver_loop` start.
        let paged_n_gpu_layers = cfg.inference.n_gpu_layers_override().unwrap_or(u32::MAX);
        let paged_cpu_force: Vec<String> = cfg
            .inference
            .placement
            .overrides
            .iter()
            .filter(|o| o.device.eq_ignore_ascii_case("cpu"))
            .map(|o| o.pattern.clone())
            .collect();
        let paged = PagedBatchEngine::load_with_batched_tokens_and_lora(
            path,
            max_ctx,
            concurrency as u32,
            cfg.inference.max_num_batched_tokens as usize,
            startup_lora.filter(|_| !rustllama_gguf::is_non_gguf_dir(&path)),
            paged_n_gpu_layers,
            paged_cpu_force,
        )
        .map_err(|e| {
            anyhow::anyhow!("failed to load fused-decode model {}: {e}", path.display())
        })?;
        let model_id = paged.model_id().to_string();
        let paged = Arc::new(paged);
        let serving =
            ServingModel::new_fused_decode_paged(paged, model_id.clone(), max_pending, concurrency);
        (serving, model_id)
    } else {
        let max_ctx = resolve_config_ctx(cfg.inference.ctx_size, path) as usize;
        // Cap an AUTO context to what the single GPU (and host RAM) can hold. The
        // decode KV mirror covers all layers and scales with ctx, so an uncapped 32K
        // auto window OOMs an 8 GB GPU (the whole mirror lands on one device). Only
        // bites when ctx_size is the AUTO sentinel (0) — an explicit ctx is
        // honored as-is — and only on a single active CUDA GPU.
        let max_ctx = if cfg.inference.ctx_size == 0 {
            // Host K/V size for the RAM side of the fit, in bytes per 32 elements:
            // f32 128, f16/bf16 64, Q8_0 33 (a byte per value + a 4-byte scale per
            // 128-wide row), Q4_0 18 (one ggml block). Any other type is sized as
            // f32 (conservative).
            let host_kv_elem = {
                let dt = kv_dtype_from_cache_or_default(cfg.tuning.auto_apply_kv_dtype, &tuned_key)
                    .unwrap_or_else(|| cfg.inference.resolved_kv_dtype().to_string());
                host_kv_bytes_per_32(&dt)
            };
            let (capped, note) = vram_capped_auto_ctx(max_ctx as u32, path, host_kv_elem);
            if let Some(note) = note {
                tracing::warn!(model = %path.display(), "{note}");
            }
            capped as usize
        } else {
            max_ctx
        };
        tracing::info!(model = %path.display(), max_ctx, "loading CPU engine");
        // (keep_quant_raw + promote_memory_env were hoisted above the engine
        // branch so the paged engine gets them too — see the block before
        // `let loaded_one`.)
        // Export the autotuned flash-attn-v3 KV_TILE to the env var the
        // SYCL kernel reads at dispatch time. KEPT as env (justified): the
        // C++ kernel reads it via `std::getenv` (rsl_kernels.cpp), so it
        // cannot be threaded through the typed `LoadOptions` without a
        // kernel-signature change. Only set when the cache holds an entry
        // AND the user hasn't already set it (user override wins). Missing
        // cache → leave unset → kernel defaults to 32.
        if std::env::var_os("RUSTLLAMA_FLASH_V3_KV_TILE").is_none() {
            if let Some(t) = flash_v3_kv_tile_from_cache_or_default(
                cfg.tuning.auto_apply_flash_v3_kv_tile,
                &tuned_key,
            ) {
                tracing::info!(applied = t, "tuner cache: applied flash_v3_kv_tile winner");
                std::env::set_var("RUSTLLAMA_FLASH_V3_KV_TILE", t.to_string());
            }
        }
        // P19: the ADAPTIVE per-kv_len-bucket KV_TILE winners are read via
        // the accel globals (NOT the env var — the env carries one value;
        // the per-bucket tiles are passed to the kernel as the `tile_size`
        // param). `fa_v3_tile_for(kv_len)` returns the bucket's tile at
        // dispatch; `[0,0,0]` / no cache ⇒ the kernel's built-in heuristic,
        // byte-identical. A user-set env var still wins (tile_size 0 ⇒ env).
        if std::env::var_os("RUSTLLAMA_FLASH_V3_KV_TILE").is_none() {
            if let Some(b) = flash_v3_kv_tile_by_bucket_from_cache(
                cfg.tuning.auto_apply_flash_v3_kv_tile,
                &tuned_key,
            ) {
                tracing::info!(
                    short = b[0],
                    mid = b[1],
                    long = b[2],
                    "tuner cache: applied flash_v3_kv_tile_by_bucket winners"
                );
                rustllama_engine::set_flash_v3_kv_tiles(b[0], b[1], b[2]);
            }
        }
        // Promote the typed `[inference].flash_attention_kv_min` to the
        // env var the kernel-dispatch site reads. KEPT as env (justified):
        // the reader (`llama_arch::flash_kv_len_min`) caches it in a
        // `OnceLock`, and the tuner's flash-kv-min sweep toggles the env
        // var per candidate; migrating it to a settable accel cell would
        // change that measurement semantics, so it stays env for a
        // behavior-preserving T3. Precedence:
        //   1. User-set env var (lets the tuner sweep without
        //      rewriting config).
        //   2. Tuner cache winner (auto-apply via
        //      `flash_kv_min_from_cache_or_default`).
        //   3. The typed config value.
        if std::env::var_os("RUSTLLAMA_FLASH_KV_LEN_MIN").is_none() {
            let applied = flash_kv_min_from_cache_or_default(
                cfg.inference.flash_attention_kv_min,
                cfg.tuning.auto_apply_flash_kv_min,
                &tuned_key,
            );
            if applied != cfg.inference.flash_attention_kv_min {
                tracing::info!(
                    configured = cfg.inference.flash_attention_kv_min,
                    applied = applied,
                    "tuner cache: applied flash_attention_kv_min winner"
                );
            }
            std::env::set_var("RUSTLLAMA_FLASH_KV_LEN_MIN", applied.to_string());
        }
        // Resolve the effective KV dtype from config. If
        // [inference].k_dtype is set it overrides [inference].kv_dtype;
        // otherwise it falls back to the homogeneous value. Engine
        // storage today is a coupled `KvLayer` enum that pairs K and V
        // into one variant per dtype, so this single dtype reaches the
        // kernel for both.
        let k_str = cfg.inference.resolved_kv_dtype();
        // Tuner-cache override for kv_dtype + kv_cache_layout:
        // when the user has the corresponding auto_apply flag
        // on (default) AND a cached winner exists, use that
        // instead of the config value. Both fall back to the
        // config string on cache miss / no-SYCL builds, so
        // fresh installs behave identically to the legacy path.
        let configured_kv_dtype = k_str.to_string();
        let cache_kv = kv_dtype_from_cache_or_default(cfg.tuning.auto_apply_kv_dtype, &tuned_key);
        let from_cache = cache_kv.is_some();
        let applied_kv_dtype_str = cache_kv.unwrap_or_else(|| configured_kv_dtype.clone());
        if applied_kv_dtype_str != configured_kv_dtype {
            tracing::info!(
                configured = %configured_kv_dtype,
                applied = %applied_kv_dtype_str,
                "tuner cache: applied kv_dtype winner"
            );
        }
        // Coherence guardrail (1d): auto-downgrade an aggressive
        // quantized KV cache to f32 when the model isn't
        // validated for it (no kvbias calibration sidecar) —
        // prevents the Qwen 2.5 gibberish class silently. When the
        // dtype came from the tuner CACHE, trust it (force=true): the
        // tuner already validated the winner via its 0.90 coherence
        // gate, so a coherent q4_0 winner isn't second-guessed back
        // to f32. A user-CONFIGURED (non-cache) dtype keeps the strict
        // guard (force only when RUSTLLAMA_FORCE_QUANT_KV is set).
        let (safe_kv_dtype_str, kv_guard_warn) = rustllama_config::coherence_safe_kv_dtype(
            &applied_kv_dtype_str,
            path,
            from_cache || rustllama_config::force_quant_kv_from_env(),
        );
        if let Some(w) = kv_guard_warn {
            tracing::warn!("{w}");
        }
        // A tuner-cache kv_dtype winner is coherence-gated by the sweep —
        // now including hybrids (the sweep measures the full grid on them).
        // Signal the engine's load-time hybrid-KV coercion to honor the
        // validated dtype verbatim, so the autotune — not a manual env var
        // — is the authority on quant hybrid KV. Scoped to a non-f32 winner
        // (nothing to lift otherwise); harmless on non-hybrids, where the
        // coercion never fires.
        if from_cache && !safe_kv_dtype_str.eq_ignore_ascii_case("f32") {
            // T3: typed accel knob (was `set_var("RUSTLLAMA_HYBRID_KV_ANY")`);
            // read in-process by the engine's load-time hybrid-KV coercion.
            rustllama_engine::set_hybrid_kv_any(true);
        }
        let kv_dtype = parse_kv_dtype(&safe_kv_dtype_str)?;

        let configured_layout = cfg.inference.kv_cache_layout.clone();
        let applied_layout = kv_cache_layout_from_cache_or_default(
            cfg.tuning.auto_apply_kv_cache_layout,
            &tuned_key,
        )
        .unwrap_or_else(|| configured_layout.clone());
        if applied_layout != configured_layout {
            tracing::info!(
                configured = %configured_layout,
                applied = %applied_layout,
                "tuner cache: applied kv_cache_layout winner"
            );
        }

        let applied_page_size = kv_page_size_from_cache_or_default(
            cfg.inference.kv_page_size,
            cfg.tuning.auto_apply_kv_page_size,
            &tuned_key,
        );
        if applied_page_size != cfg.inference.kv_page_size {
            tracing::info!(
                configured = cfg.inference.kv_page_size,
                applied = applied_page_size,
                "tuner cache: applied kv_page_size winner"
            );
        }
        let mut cpu = if rustllama_gguf::is_non_gguf_dir(&path) {
            // A model DIRECTORY the GGUF importer does not read: route through the
            // format-detecting loader (`load_auto`). It fixes
            // F32 contiguous KV, so the GGUF-oriented kv_dtype / layout /
            // page-size winners resolved above don't apply here.
            tracing::info!(
                model = %path.display(),
                "loading model directory via load_auto (MLX / safetensors)"
            );
            ContiguousEngine::load_auto(path, max_ctx)
                .map_err(|e| anyhow::anyhow!("failed to load model {}: {e}", path.display()))?
        } else {
            // Check if external PLE is configured (for models like Strata's Compact Qwen4).
            let ple_path = cfg.inference.ple_path.as_deref().map(std::path::Path::new);
            
            ContiguousEngine::load_with_options_layout_page_size_lora_ple_and_strata(
                path,
                max_ctx,
                true,
                kv_dtype,
                &applied_layout,
                applied_page_size,
                startup_lora,
                ple_path,
                startup_strata,
            )
            .map_err(|e| anyhow::anyhow!("failed to load model {}: {e}", path.display()))?
        };
        
        // External NextN/MTP draft head (for hybrid models like Qwen4).
        // MUST be attached immediately after engine creation, before any
        // other setup code that might clone the model Arc. The attach uses
        // Arc::get_mut which requires exclusive ownership.
        if let Some(nextn_path) = cfg.inference.nextn_head_path.as_deref() {
            let nextn_path = std::path::Path::new(nextn_path);
            
            cpu.attach_external_nextn_head(nextn_path)
                .map_err(|e| anyhow::anyhow!(
                    "failed to attach external NextN head {}: {e}",
                    nextn_path.display()
                ))?;
            
            tracing::info!(
                path = %nextn_path.display(),
                "external NextN/MTP draft head attached — MTP speculation enabled"
            );
        }
        
        // K-cache mean-centering bias sidecar (explicit path
        // from config, else auto-discovery beside the model).
        // A malformed / basis-mismatched sidecar fails the
        // load loudly — a silent skip would quietly degrade
        // quantized-KV quality instead.
        cpu.attach_kv_bias(
            cfg.inference
                .kv_bias_path
                .as_deref()
                .map(std::path::Path::new),
        )
        .map_err(|e| anyhow::anyhow!("kv-bias attach failed: {e}"))?;
        // Vision tower ([model].mmproj): attach post-load so it
        // composes with the real KV dtype/layout the serve path
        // chose (the legacy load_with_mmproj entry hardcoded
        // F32). Placeholder default is the Qwen-VL pad token;
        // the engine derives the vision start/end wrapper from
        // the mmproj's projector family.
        if let Some(mmproj) = cfg.model.mmproj.as_ref() {
            cpu.attach_mmproj(
                mmproj,
                "<|image_pad|>",
                rustllama_engine::PlaceholderMode::OnePerImage,
            )
            .map_err(|e| anyhow::anyhow!("mmproj attach failed: {e}"))?;
        }
        cpu.set_prefix_cache(cfg.inference.prefix_cache);
        let applied_snapshots = prefix_snapshots_from_cache_or_default(
            cfg.inference.prefix_cache_max_snapshots,
            cfg.tuning.auto_apply_prefix_cache_max_snapshots,
            &tuned_key,
        );
        if applied_snapshots != cfg.inference.prefix_cache_max_snapshots {
            tracing::info!(
                configured = cfg.inference.prefix_cache_max_snapshots,
                applied = applied_snapshots,
                "tuner cache: applied prefix_cache_max_snapshots winner"
            );
        }
        cpu.set_prefix_cache_max_snapshots(applied_snapshots as usize);
        // Consumer-side hooks for the tuner cache: when
        // `[tuning].auto_apply_*` is true (default) AND the
        // cache holds an entry for this device + model, the
        // cached winner overrides the config default. Both
        // hooks fall back to the config value on cache miss
        // or no-SYCL builds — backward compat for fresh
        // installs and mock-mode tests.
        let model_key = rustllama_tuner::model_key(&path);
        let applied_batch_size = batch_size_from_cache_or_default(
            cfg.inference.batch_size,
            cfg.tuning.auto_apply_batch_size,
            &tuned_key,
        );
        if applied_batch_size != cfg.inference.batch_size {
            tracing::info!(
                configured = cfg.inference.batch_size,
                applied = applied_batch_size,
                "tuner cache: applied batch_size winner"
            );
        }
        cpu.set_prefill_chunk_size(applied_batch_size as usize);
        cpu.set_max_tool_iterations(cfg.inference.max_tool_iterations);
        // X1+D5: collect the speculative / CacheBlend winners and apply
        // them through the ONE `TunerWinners::apply_to` (shared with the
        // HTTP model-load path) rather than scattered `cpu.set_*` calls.
        let mut spec_draft_winner: Option<(std::sync::Arc<dyn rustllama_engine::Engine>, u32)> =
            None;
        let mut spec_ngram_winner: Option<rustllama_engine::speculative::NgramDrafterConfig> = None;
        // F10 — lookahead (Jacobi n-gram-pool) spec winner (takes dispatch
        // precedence over plain n-gram). Off unless the config enables it.
        let spec_lookahead_winner: Option<rustllama_engine::speculative::LookaheadDrafterConfig> =
            if cfg.inference.speculative_lookahead {
                tracing::info!(
                    ngram = cfg.inference.lookahead_ngram,
                    window = cfg.inference.lookahead_window,
                    "lookahead / Jacobi speculative decoding enabled (raw-softmax \
                 sampling; grammar requests fall back to the classic sampler)"
                );
                Some(rustllama_engine::speculative::LookaheadDrafterConfig {
                    ngram: cfg.inference.lookahead_ngram as usize,
                    window: cfg.inference.lookahead_window as usize,
                    ..Default::default()
                })
            } else {
                None
            };
        if let Some(draft_path) = cfg.inference.speculative_draft_path.as_deref() {
            // Two-model speculative decoding. The draft loads
            // with F32 KV (it's small; exactness helps
            // acceptance) and shares nothing with the target
            // except the tokenizer — which is verified, not
            // assumed: accept/reject compares token IDs.
            let draft_path = std::path::Path::new(draft_path);
            let draft = ContiguousEngine::load_with_options_and_layout(
                draft_path,
                max_ctx,
                true,
                rustllama_engine::KvDtype::F32,
                "contiguous",
            )
            .map_err(|e| {
                anyhow::anyhow!(
                    "failed to load speculative draft model {}: {e}",
                    draft_path.display()
                )
            })?;
            cpu.draft_compatible_with(&draft)
                .map_err(|e| anyhow::anyhow!("speculative draft model rejected: {e}"))?;
            let k = cfg.inference.speculative_draft_k.max(1);
            spec_draft_winner = Some((
                std::sync::Arc::new(draft) as std::sync::Arc<dyn rustllama_engine::Engine>,
                k,
            ));
            tracing::info!(
                draft = %draft_path.display(),
                k,
                "draft-model speculative decoding enabled (raw-softmax \
                 sampling; grammar requests fall back to the classic sampler)"
            );
        }
        
        // NOTE: External NextN/MTP head attachment was moved to immediately
        // after engine creation (see above) to avoid Arc::get_mut failures
        // when other code has already cloned the model Arc.
        
        if cfg.inference.speculative_ngram {
            spec_ngram_winner = Some(rustllama_engine::speculative::NgramDrafterConfig {
                n_match: cfg.inference.ngram_n_match as usize,
                n_draft: cfg.inference.ngram_n_draft as usize,
                ..Default::default()
            });
            tracing::info!(
                n_match = cfg.inference.ngram_n_match,
                n_draft = cfg.inference.ngram_n_draft,
                "n-gram speculative decoding enabled (raw-softmax sampling; \
                     grammar requests fall back to the classic sampler)"
            );
        }
        // MTP / NextN self-speculation (hybrid + NextN-head models
        // only; a silent no-op otherwise). Takes precedence over
        // n-gram at dispatch time when both are enabled. Tuner-cache
        // winner (gated by auto_apply_speculative_mtp) overrides the
        // config default; falls back to config on cache miss.
        let applied_mtp = speculative_mtp_from_cache_or_default(
            cfg.tuning.auto_apply_speculative_mtp,
            &tuned_key,
        )
        .unwrap_or(cfg.inference.speculative_mtp);
        if applied_mtp != cfg.inference.speculative_mtp {
            tracing::info!(
                configured = cfg.inference.speculative_mtp,
                applied = applied_mtp,
                "tuner cache: applied speculative_mtp winner"
            );
        }
        if applied_mtp {
            tracing::info!(
                "MTP / NextN self-speculative decoding enabled (raw-softmax \
                     sampling; used only on hybrid models with a NextN head; \
                     grammar requests fall back to the classic sampler)"
            );
        }
        let applied_flash = flash_attention_from_cache_or_default(
            cfg.tuning.auto_apply_flash_attention,
            &tuned_key,
        )
        .unwrap_or(cfg.inference.flash_attention);
        if applied_flash != cfg.inference.flash_attention {
            tracing::info!(
                configured = cfg.inference.flash_attention,
                applied = applied_flash,
                "tuner cache: applied flash_attention winner"
            );
        }
        cpu.set_flash_attention(applied_flash);
        // CacheBlend recompute ratio for RAG `documents` requests. Tuner
        // winner (gated by auto_apply_cacheblend) overrides the config
        // fallback; a tuned 0.0 means the model was too sensitive → off.
        let applied_cacheblend =
            cacheblend_ratio_from_cache_or_default(cfg.tuning.auto_apply_cacheblend, &model_key)
                .unwrap_or(cfg.inference.cacheblend_recompute_ratio);
        if applied_cacheblend > 0.0 {
            tracing::info!(
                ratio = applied_cacheblend,
                "CacheBlend enabled (non-prefix RAG KV reuse on `documents` requests)"
            );
        }
        // Tree-structured MTP speculation widths (resurrects
        // `tree_widths_from_cache_or_default`): honor the `tune
        // --tree-widths` winner (gated by auto_apply_tree_widths) over the
        // config default. A model with no MTP head ignores it at dispatch.
        let spec_tree_winner = if cfg.inference.speculative_tree {
            Some(
                tree_widths_from_cache_or_default(cfg.tuning.auto_apply_tree_widths, &tuned_key)
                    .unwrap_or_else(|| cfg.inference.speculative_tree_widths.clone()),
            )
        } else {
            None
        };
        // Per-model best-drafter winner (Magnitude parity): when the
        // `tune --spec-strategy` sweep has run for THIS model (keyed by stem)
        // and auto_apply_spec_strategy is on, it drives the mutual-exclusion
        // apply (enable the winner, disable the other self-contained drafters).
        // `None` ⇒ the legacy per-field behavior below is used unchanged.
        let spec_strategy_winner =
            spec_strategy_from_cache_or_default(cfg.tuning.auto_apply_spec_strategy, &model_key);
        // X1+D5: apply every speculative / CacheBlend winner through the one
        // shared function. (flash_attention / n_gpu_layers / prefix_cache
        // are NOT speculative winners and stay as their own direct calls.)
        rustllama_engine::tuner_apply::TunerWinners {
            draft: spec_draft_winner,
            ngram: spec_ngram_winner,
            lookahead: spec_lookahead_winner,
            mtp: applied_mtp,
            tree_widths: spec_tree_winner,
            spec_strategy: spec_strategy_winner,
            cacheblend_ratio: Some(applied_cacheblend),
        }
        .apply_to(&mut cpu);
        // T5e — SuffixDecoding (head-free longest-suffix drafter), applied
        // from the config flag. TODO(T5e follow-up): add SpecStrategy::Suffix
        // + clear suffix_spec in TunerWinners mutual-exclusion so the per-model
        // auto-selector can own it; until then it's an independent opt-in flag
        // (default off), applied here after the winner set.
        if cfg.inference.speculative_suffix {
            cpu.set_suffix_speculative(Some(rustllama_engine::speculative::SuffixDrafterConfig {
                n_min_match: cfg.inference.suffix_n_min_match as usize,
                n_draft: cfg.inference.suffix_n_draft as usize,
                max_match: cfg.inference.suffix_max_match as usize,
                q: 0.5,
            }));
        }
        // T5d — self-speculative / early-exit (head-free, dense-only). Engages
        // only on a plain dense model (the engine gates on supports_self_spec).
        // TODO(T5d follow-up): SpecStrategy::SelfSpec + TunerWinners
        // mutual-exclusion; hybrid/MLA early-exit.
        if cfg.inference.speculative_self {
            cpu.set_self_speculative(Some(rustllama_engine::speculative::SelfSpecConfig {
                exit_layer: cfg.inference.self_exit_layer as usize,
                n_draft: cfg.inference.self_n_draft as usize,
            }));
        }
        // P10b — attach the EAGLE draft head (companion GGUF) to the FIRST
        // startup model. Load-time validated against the base; a malformed
        // head fails the load loudly (fail-closed). Takes precedence over
        // MTP/NextN + n-gram at dispatch. GGUF-only (a model directory has
        // no base to match), and gated to dense/MoE at dispatch time.
        if let Some(ep) = startup_eagle {
            cpu.attach_eagle_head(ep).map_err(|e| {
                anyhow::anyhow!("failed to attach EAGLE head {}: {e}", ep.display())
            })?;
            tracing::info!(
                eagle_head = %ep.display(),
                "EAGLE trained draft-head speculative decoding enabled \
                 (eagle > MTP > n-gram; grammar requests fall back to the \
                 classic sampler)"
            );
        }
        // Pull CPU-force patterns from
        // `[inference].placement.overrides` FIRST — the placement
        // decision below (VRAM-fit planner + first-load probe)
        // must exclude pinned tensors from its per-layer byte
        // counts and its timing. V1 ignores any non-"cpu" device
        // targets (multi-GPU routing is a later milestone).
        let cpu_patterns: Vec<String> = cfg
            .inference
            .placement
            .overrides
            .iter()
            .filter(|o| o.device.eq_ignore_ascii_case("cpu"))
            .map(|o| o.pattern.clone())
            .collect();
        if !cpu_patterns.is_empty() {
            tracing::info!(
                n_patterns = cpu_patterns.len(),
                "placement.overrides: pinning {} pattern(s) to CPU",
                cpu_patterns.len(),
            );
        }
        cpu.set_cpu_force_patterns(cpu_patterns);
        // CPU/GPU placement, chosen by precedence:
        //   1. HARD device-tier guardrail (`cpu_enabled=false` /
        //      `vram_only`): measured-perf heat placement (VRAM-fit
        //      fallback pre-tune) that REFUSES the load on overflow;
        //   2. else an explicit `[inference].n_gpu_layers` override
        //      (any value other than the AUTO sentinel), honored only
        //      when the GPU tier is enabled;
        //   3. else a flat placement winner cached for this
        //      (device, model) from `rustllama tune --placement`;
        //   4. else AUTO: measured-perf heat placement, which subsumes
        //      the flat layer cutoff + the MoE experts→CPU split and
        //      falls back to the VRAM-fit planner before the tune has
        //      measured this device.
        let cached_placement = cfg
            .tuning
            .auto_apply_placement
            .then(|| placement_cache_lookup(&model_key))
            .flatten();
        // An explicit user override is honored only while the GPU tier is
        // enabled; `gpu_enabled=false` forces the all-CPU auto path.
        let override_n = if cfg.inference.gpu_enabled {
            cfg.inference.n_gpu_layers_override()
        } else {
            None
        };
        // Device-tier options for the placement planner. `cpu_enabled` /
        // `gpu_enabled` / `vram_only` come from config (already overridden
        // by the `serve --no-cpu` / `--no-gpu` / `--vram-only` flags above).
        let placement_opts = rustllama_engine::placement_auto::AutoPlacementOpts {
            cpu_enabled: cfg.inference.cpu_enabled,
            gpu_enabled: cfg.inference.gpu_enabled,
            vram_only: cfg.inference.vram_only,
            ..Default::default()
        };
        // `cpu_enabled = false` (GPU-only) and `vram_only` are HARD
        // device-tier constraints: run the planner and REFUSE the load
        // when the model doesn't satisfy them, instead of silently
        // spilling weights to the CPU / host RAM.
        let force_gpu_fit = !cfg.inference.cpu_enabled || cfg.inference.vram_only;
        let applied_n_gpu_layers = if rustllama_models::accel::multi_gpu_mode_is_pipeline()
            || cpu.moe_pipeline()
            || cpu.has_own_forward()
        {
            // (A per-layer forward places its own weights: auto_place_heat installs
            // nothing for it and clears a stale plan.)
            // Phase B: pipeline parallelism explicitly requested (or the MoE expert
            // placement split the model over every usable GPU at load). Run the heat
            // planner, whose pp branch splits the layers (and their per-stage KV
            // mirror) into contiguous per-GPU stages and installs the MultiGpuPlan.
            // This takes PRECEDENCE over a cached per-tensor n_gpu_layers winner
            // (which bypasses auto_place_heat and left the stage plan uninstalled —
            // the bug that kept GPU1 idle): pp makes every layer GPU-resident across
            // stages. On <2 GPUs the pp branch finds no stage plan and falls through
            // inside auto_place_heat to the single-device planner, so this is a safe
            // no-op on one GPU.
            let decision = cpu.auto_place_heat(&placement_opts);
            if let Some(err) = &decision.placement_error {
                anyhow::bail!("pipeline placement failed for {}: {err}", path.display());
            }
            tracing::info!(
                model = %model_key,
                n_gpu_layers = decision.n_gpu_layers,
                total_layers = decision.total_layers,
                pipeline = rustllama_models::accel::multi_gpu_plan_active(),
                reason = %decision.reason,
                "multi-GPU pipeline placement",
            );
            decision.n_gpu_layers
        } else if force_gpu_fit {
            let decision = cpu.auto_place_heat(&placement_opts);
            if decision.vram_only_noop {
                tracing::warn!(
                    "vram_only requested but this host has no separate dedicated VRAM \
                     (unified-memory GPU / CPU-only) — vram_only is a no-op; weights use \
                     the normal RAM/USM residency path"
                );
            }
            if let Some(err) = &decision.placement_error {
                anyhow::bail!("model placement failed for {}: {err}", path.display());
            }
            tracing::info!(
                n_gpu_layers = decision.n_gpu_layers,
                total_layers = decision.total_layers,
                cpu_enabled = cfg.inference.cpu_enabled,
                vram_only = cfg.inference.vram_only,
                reason = %decision.reason,
                "device-tier placement (cpu_enabled/vram_only guardrail)",
            );
            decision.n_gpu_layers
        } else if let Some(n) = override_n {
            tracing::info!(
                model = %model_key,
                applied = n,
                "explicit [inference].n_gpu_layers override (bypassing auto placement)"
            );
            n
        } else if let Some(n_host) = cpu.moe_expert_placement() {
            // The engine placed this MoE model's experts on the GPU (the layers that fit)
            // and the host (the rest): every layer and the LM head run on the GPU.
            let n = cpu.n_layers() as u32 + 1;
            tracing::info!(
                model = %model_key,
                applied = n,
                host_expert_layers = n_host,
                "moe expert placement: every layer on the GPU"
            );
            n
        } else if let Some(n) = cached_placement {
            tracing::info!(
                model = %model_key,
                applied = n,
                "tuner cache: applied n_gpu_layers winner"
            );
            n
        } else {
            // AUTO (the zero-config default): measured-perf heat placement.
            // Installs a per-tensor device plan when the tune has measured
            // this device; otherwise falls back to the VRAM-fit planner
            // (fit the model + KV cache into GPU VRAM, spill the coldest
            // layers to CPU/RAM). GPU VRAM is real added capacity
            // (integrated GPUs included).
            let decision = cpu.auto_place_heat(&placement_opts);
            tracing::info!(
                n_gpu_layers = decision.n_gpu_layers,
                total_layers = decision.total_layers,
                device_global_mem_bytes = decision.device_global_mem_bytes,
                effective_budget_bytes = decision.effective_budget_bytes,
                gpu_resident_bytes = decision.gpu_resident_bytes,
                reason = %decision.reason,
                "auto placement: measured-perf heat plan (VRAM-fit fallback pre-tune)",
            );
            decision.n_gpu_layers
        };
        cpu.set_n_gpu_layers(applied_n_gpu_layers);
        let id = cpu.model_id().to_string();
        let cpu = Arc::new(cpu);
        // Pre-upload packed-quant weights to USM on a blocking-
        // pool thread so the first chat doesn't pay the lazy
        // weight-cache miss cost. No-op when SYCL is disabled or
        // no GPU is visible — won't block startup on CPU-only.
        cpu.warmup_for_sycl_async().await;
        let serving = ServingModel {
            engine: cpu.clone() as Arc<dyn Engine>,
            cpu_engine: Some(cpu),
            model_id: id.clone(),
            gate: ServingModel::new_gate(),
            scheduler: ServingModel::new_scheduler(),
            pending: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            max_pending,
            last_used: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            multi: None,
        }
        // P9: `fork_concurrency` (not the raw `concurrency`) — an automatic
        // fallback to contiguous stays single-flight so the default-on flip
        // never regresses the single user's memory.
        .with_concurrency(fork_concurrency);
        (serving, id)
    };
    Ok(loaded_one)
}

/// The server's on-demand loader over [`load_serve_model`]: `POST /v1/models/load`'s
/// overrides go on top of the startup config (a request's `kv_dtype` / `batch_size` over
/// the tuner winners too, as that endpoint always did), and the startup default model
/// gets its LoRA / EAGLE head back when it is loaded again.
fn serve_model_loader(
    env: ServeLoadEnv,
    default_path: Option<std::path::PathBuf>,
    lora: Option<std::path::PathBuf>,
    eagle: Option<std::path::PathBuf>,
    strata: Option<std::path::PathBuf>,
) -> rustllama_server::ModelLoader {
    let env = std::sync::Arc::new(env);
    let same_file = |a: &std::path::Path, b: &std::path::Path| {
        a == b
            || matches!(
                (std::fs::canonicalize(a), std::fs::canonicalize(b)),
                (Ok(x), Ok(y)) if x == y
            )
    };
    std::sync::Arc::new(move |req: rustllama_server::ModelLoadRequest| {
        let mut env = (*env).clone();
        if let Some(c) = req.ctx_size {
            env.cfg.inference.ctx_size = c.min(u32::MAX as usize) as u32;
        }
        if let Some(b) = req.batch_size {
            env.cfg.inference.batch_size = b;
            env.cfg.tuning.auto_apply_batch_size = false;
        }
        if let Some(k) = req.kv_dtype.clone() {
            env.cfg.inference.kv_dtype = k;
            env.cfg.inference.k_dtype = None;
            env.cfg.tuning.auto_apply_kv_dtype = false;
        }
        let is_default = default_path
            .as_deref()
            .is_some_and(|d| same_file(d, &req.path));
        let lora = lora.clone().filter(|_| is_default);
        let eagle = eagle.clone().filter(|_| is_default);
        let strata_path = strata.clone().filter(|_| is_default);
        Box::pin(async move {
            load_serve_model(&env, &req.path, lora.as_deref(), eagle.as_deref(), strata_path.as_deref())
                .await
                .map(|(serving, _)| serving)
                .map_err(|e| format!("{e:#}"))
        })
    })
}

fn authority_host(host: &str) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    }
}

/// Resolve the effective `chat` server URL from the mutually-layered
/// `--base-url` / `--ip` / `--port` flags:
///   - `--base-url` wins outright when present.
///   - otherwise, if either `--ip` or `--port` is given, build
///     `http://ip:port`, defaulting the missing half from the live
///     server record (else `[server]` config).
///   - if none are given, return `None` so the caller falls through to
///     the usual `resolve_base_url` discovery.
fn resolve_chat_base_url(
    config_path: &std::path::Path,
    base_url: Option<String>,
    ip: Option<String>,
    port: Option<u16>,
) -> Option<String> {
    if base_url.is_some() {
        return base_url;
    }
    if ip.is_none() && port.is_none() {
        return None;
    }
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let (rec_host, rec_port) = match rustllama_runtime::read_alive_record() {
        Ok(Some(rec)) => (rec.bind_addr, rec.port),
        _ => (cfg.server.bind_addr.clone(), cfg.server.port),
    };
    // A server bound to any-interface isn't a usable client target;
    // dial loopback instead.
    let host = ip.unwrap_or_else(|| match rec_host.as_str() {
        "0.0.0.0" | "::" => "127.0.0.1".to_string(),
        _ => rec_host,
    });
    let port = port.unwrap_or(rec_port);
    Some(format!("http://{}:{}", authority_host(&host), port))
}

/// Where a chat client — the `chat` REPL, the TUI, the GUI — sends its requests.
/// [`resolve_chat_target`] picks it; [`ChatTarget::connect`] reaches it (starting the
/// built-in server where that is what it names).
#[derive(Debug, Clone)]
pub struct ChatTarget {
    /// Base URL of the server (`http://127.0.0.1:11434`, `https://host/api/v1`).
    pub url: String,
    /// Bearer token sent with every request.
    pub api_key: Option<String>,
    /// The built-in server (`[ui].server_url` empty, no `--base-url` / `--ip` / `--port`):
    /// found running on this machine or started here.
    pub builtin: bool,
    /// Nothing answered at the built-in server's address: start it in-process.
    pub start_builtin: bool,
    /// config.toml (and `--profile`) the built-in server starts from.
    pub config_path: std::path::PathBuf,
    pub profile: Option<String>,
}

/// The chat clients' server, in order: `--base-url` / `--ip` / `--port`; `[ui].server_url`
/// (another `rustllama serve`, or any OpenAI-compatible endpoint); else the BUILT-IN
/// server — the live server record's (a `serve` or another client's built-in one already
/// running here: one model in memory, not two), else whatever listens on `[server].port`,
/// else one this client starts ([`ChatTarget::start_builtin`]). The API key: `--api-key`,
/// `[ui].api_key`, and for the built-in server `[server].api_key` (`RUSTLLAMA_API_KEY`) —
/// a local server's key is never sent anywhere else.
pub fn resolve_chat_target(
    config_path: &std::path::Path,
    base_url: Option<String>,
    ip: Option<String>,
    port: Option<u16>,
    api_key: Option<String>,
    profile: Option<String>,
) -> ChatTarget {
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let nonempty = |s: String| Some(s.trim().to_string()).filter(|s| !s.is_empty());
    let key = api_key
        .and_then(nonempty)
        .or_else(|| nonempty(cfg.ui.api_key.clone()));
    let remote = resolve_chat_base_url(config_path, base_url, ip, port)
        .or_else(|| nonempty(cfg.ui.server_url.clone()));
    let mut t = ChatTarget {
        url: String::new(),
        api_key: key,
        builtin: remote.is_none(),
        start_builtin: false,
        config_path: config_path.to_path_buf(),
        profile,
    };
    if let Some(url) = remote {
        t.url = normalize_server_url(&url);
        return t;
    }
    t.api_key = t
        .api_key
        .take()
        .or_else(|| nonempty(cfg.server.api_key.clone()));
    if let Ok(Some(rec)) = rustllama_runtime::read_alive_record() {
        t.url = format!(
            "http://{}:{}",
            authority_host(&client_host(&rec.bind_addr)),
            rec.port
        );
        return t;
    }
    let host = client_host(&cfg.server.bind_addr);
    t.url = format!("http://{}:{}", authority_host(&host), cfg.server.port);
    let listening = format!("{}:{}", authority_host(&host), cfg.server.port)
        .parse::<std::net::SocketAddr>()
        .ok()
        .is_some_and(|a| {
            std::net::TcpStream::connect_timeout(&a, std::time::Duration::from_millis(500)).is_ok()
        });
    t.start_builtin = !listening;
    t
}

/// The address a client dials for a server bound to `bind`: loopback for an
/// any-interface (or loopback / unset) bind, else the bound address itself.
fn client_host(bind: &str) -> String {
    match bind.trim() {
        "" | "0.0.0.0" | "::" | "[::]" | "localhost" => "127.0.0.1".to_string(),
        b => b.trim_start_matches('[').trim_end_matches(']').to_string(),
    }
}

/// `host:port` -> `http://host:port`; a URL with a scheme is kept (trailing `/` dropped).
fn normalize_server_url(u: &str) -> String {
    let u = u.trim().trim_end_matches('/');
    if u.contains("://") {
        u.to_string()
    } else {
        format!("http://{u}")
    }
}

/// The built-in server started by a chat client: `serve` on a thread of its own with
/// its own tokio runtime (so a blocking model load never stalls the client), alive for
/// the life of the process. `stopped` holds why it ended, if it has (a port in use, a
/// model that failed to load).
pub struct BuiltinServer {
    stopped: std::sync::Arc<std::sync::OnceLock<String>>,
}

impl BuiltinServer {
    pub fn stopped(&self) -> Option<&str> {
        self.stopped.get().map(String::as_str)
    }
}

/// Start the built-in server from `config_path` (`[server]` bind / port, `[model]`, the
/// whole `serve` path). `gui`: the GUI's — its first-load autotune runs as a subprocess
/// with a progress modal instead of blocking the start (`RUSTLLAMA_GUI_EMBEDDED`).
pub fn start_builtin_server(
    config_path: std::path::PathBuf,
    profile: Option<String>,
    gui: bool,
) -> anyhow::Result<BuiltinServer> {
    if gui {
        std::env::set_var("RUSTLLAMA_GUI_EMBEDDED", "1");
    }
    init_model_caches();
    let stopped = std::sync::Arc::new(std::sync::OnceLock::new());
    let flag = stopped.clone();
    std::thread::Builder::new()
        .name("rustllama-builtin-server".to_string())
        .spawn(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .enable_all()
                    .build()?;
                rt.block_on(serve(
                    &config_path,
                    Vec::new(),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    false,
                    false,
                    None,
                    false,
                    profile.as_deref(),
                ))
            }));
            let why = match res {
                Ok(Ok(())) => "it exited".to_string(),
                Ok(Err(e)) => format!("{e:#}"),
                Err(p) => p
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| p.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "it panicked".to_string()),
            };
            tracing::error!(reason = %why, "built-in server stopped");
            let _ = flag.set(why);
        })
        .map_err(|e| anyhow::anyhow!("spawn the built-in server thread: {e}"))?;
    Ok(BuiltinServer { stopped })
}

impl ChatTarget {
    /// A client for this target, reached: the built-in server started first where nothing
    /// answered (waiting through its model load and first-load autotune, which print their
    /// progress here), then probed. `note` prints the client's status lines.
    pub async fn connect(
        &self,
        note: impl Fn(&str),
    ) -> anyhow::Result<(rustllama_client::Client, rustllama_client::ServerInfo)> {
        let client =
            rustllama_client::Client::with_api_key(self.url.as_str(), self.api_key.as_deref())?;
        if self.start_builtin {
            let log = rustllama_runtime::paths()
                .crash_log_dir
                .join("chat-server.log");
            note(&format!(
                "starting the built-in server on {} (log: {}) ...",
                self.url,
                log.display()
            ));
            let srv = start_builtin_server(self.config_path.clone(), self.profile.clone(), false)?;
            loop {
                if let Some(why) = srv.stopped() {
                    anyhow::bail!("the built-in server did not start: {why}");
                }
                if let Ok(info) = client.probe().await {
                    // Its startup output is done; later on-demand loads must not print
                    // over the chat.
                    rustllama_server::quiet_console();
                    return Ok((client, info));
                }
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            }
        }
        match client.probe().await {
            Ok(info) => Ok((client, info)),
            Err(e) => anyhow::bail!(
                "no server reachable at {}: {e}\n\
                 `--base-url` / `--ip` / `--port` or `[ui].server_url` name the server; \
                 leave them unset to use the built-in one.",
                self.url
            ),
        }
    }
}

/// Logging for the interactive chat (REPL / TUI): to `<logs>/chat-server.log`, not the
/// terminal — the built-in server logs every request, and a line on stdout would land in
/// the middle of the conversation (or the TUI's screen).
fn init_tracing_to_file(name: &str) {
    use tracing_subscriber::fmt::writer::MakeWriterExt;
    use tracing_subscriber::{fmt, EnvFilter};
    let dir = &rustllama_runtime::paths().crash_log_dir;
    let _ = std::fs::create_dir_all(dir);
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(name))
    {
        Ok(f) => {
            let _ = fmt()
                .with_env_filter(
                    EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
                )
                .with_writer(std::sync::Mutex::new(f).with_max_level(tracing::Level::TRACE))
                .with_ansi(false)
                .try_init();
        }
        Err(_) => init_tracing(),
    }
}

/// Enumerate non-loopback IPv4 addresses we can advertise as LAN URLs.
/// Uses tokio's `lookup_host`-friendly UDP-bind trick to find the
/// default outbound address, plus a scan of the interfaces table via
/// `sysinfo`. Returns a deduplicated, stable-ordered list.
fn enumerate_lan_urls(port: u16) -> Vec<String> {
    use std::net::UdpSocket;
    let mut out: Vec<String> = Vec::new();

    // Trick: connecting a UDP socket to a public-ish address picks the
    // route's source IP without sending any packets. Most users have
    // exactly one outbound interface; surfacing that one is the 99%
    // case.
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
        // 8.8.8.8 is just a routing hint; no packets are sent.
        if sock.connect("8.8.8.8:53").is_ok() {
            if let Ok(local) = sock.local_addr() {
                if let std::net::IpAddr::V4(v4) = local.ip() {
                    if !v4.is_loopback() && !v4.is_unspecified() {
                        out.push(format!("http://{v4}:{port}"));
                    }
                }
            }
        }
    }

    // Always include localhost so the user can copy-paste even on a
    // machine with no LAN.
    out.push(format!("http://127.0.0.1:{port}"));

    // De-dupe while preserving insertion order (route-source IP first).
    let mut seen = std::collections::HashSet::new();
    out.retain(|u| seen.insert(u.clone()));
    out
}

fn chrono_lite_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("epoch-{secs}")
}

// ----- swap -----

/// Classify a `--target` argument as either a HuggingFace ref or a
/// local filesystem path. Hub refs contain `/` AND `:`; absolute paths
/// don't. (`C:\foo\bar.gguf` has a `:` but no `/`, so this still works
/// on Windows.)
fn classify_swap_target(target: &str) -> SwapTarget {
    let looks_like_hub = target.contains('/')
        && target.contains(':')
        && !target.starts_with(['/', '\\'])
        && !looks_like_windows_path(target);
    if looks_like_hub {
        SwapTarget::Hub(target.to_string())
    } else {
        SwapTarget::Path(std::path::PathBuf::from(target))
    }
}

fn looks_like_windows_path(s: &str) -> bool {
    let mut chars = s.chars();
    let (Some(c0), Some(c1)) = (chars.next(), chars.next()) else {
        return false;
    };
    c0.is_ascii_alphabetic() && c1 == ':'
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SwapTarget {
    Hub(String),
    Path(std::path::PathBuf),
}

fn resolve_base_url(cfg: &rustllama_config::Config, override_url: Option<&str>) -> String {
    if let Some(u) = override_url {
        return u.to_string();
    }
    if let Ok(Some(rec)) = rustllama_runtime::read_alive_record() {
        return format!("http://{}:{}", rec.bind_addr, rec.port);
    }
    format!("http://{}:{}", cfg.server.bind_addr, cfg.server.port)
}

async fn swap_model(
    config_path: &std::path::Path,
    target: &str,
    base_url: Option<&str>,
    ctx_size: Option<usize>,
    kv_dtype: Option<&str>,
    no_default: bool,
) -> anyhow::Result<()> {
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let server_url = resolve_base_url(&cfg, base_url);
    let client = rustllama_client::Client::new(server_url.as_str())?;

    // Make sure a server is up before we send anything.
    if let Err(e) = client.healthz().await {
        anyhow::bail!(
            "no rustllama server reachable at {server_url}: {e}\n\
             run `rustllama serve` in another terminal first."
        );
    }

    let mut params = rustllama_client::LoadModelParams {
        ctx_size,
        kv_dtype: kv_dtype.map(|s| s.to_string()),
        ..rustllama_client::LoadModelParams::default()
    };
    match classify_swap_target(target) {
        SwapTarget::Hub(h) => params.hub = Some(h),
        SwapTarget::Path(p) => params.path = Some(p),
    }

    println!("loading model on {server_url}...");
    let load_resp = client.load_model(&params).await?;
    let model_id = load_resp
        .get("model_id")
        .and_then(|s| s.as_str())
        .unwrap_or("?")
        .to_string();
    let prev = load_resp.get("previous_model_id").and_then(|s| s.as_str());
    if let Some(prev) = prev {
        println!("loaded `{model_id}` (replaced `{prev}`)");
    } else {
        println!("loaded `{model_id}`");
    }

    if !no_default {
        client.set_default_model(&model_id).await?;
        println!("set `{model_id}` as default");
    }
    Ok(())
}

/// `model unload <id>` — free a loaded model's RAM/VRAM on the running
/// server. Refuses to unload the current default model (promote another
/// with `model default <id>` first), so the server always keeps a
/// resolvable default while other models come and go.
async fn unload_model(
    config_path: &std::path::Path,
    id: &str,
    base_url: Option<&str>,
) -> anyhow::Result<()> {
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let server_url = resolve_base_url(&cfg, base_url);
    let client = rustllama_client::Client::new(server_url.as_str())?;

    // Fail fast if no server is reachable, and learn the current default
    // in the same probe (`/healthz` reports the default model's id).
    let default_id = match client.healthz().await {
        Ok(v) => v
            .get("model_id")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_string(),
        Err(e) => anyhow::bail!(
            "no rustllama server reachable at {server_url}: {e}\n\
             run `rustllama serve` in another terminal first."
        ),
    };
    if id == default_id {
        anyhow::bail!(
            "`{id}` is the current default model and can't be unloaded; \
             promote another first with `rustllama model default <id>`"
        );
    }

    client.unload_model(id).await?;
    println!("unloaded `{id}` from {server_url}");
    Ok(())
}

// ----- pull -----

async fn pull(hub_ref_str: &str) -> anyhow::Result<()> {
    use indicatif::{ProgressBar, ProgressStyle};
    use std::time::Duration;

    // `owner/repo` with no `:filename`: a Hugging Face / mlx-community model
    // DIRECTORY (safetensors + config + tokenizer), which opens as a GGUF.
    if !hub_ref_str.contains(':') {
        return pull_model_dir(hub_ref_str).await;
    }
    let hub_ref = rustllama_hub::HubRef::parse(hub_ref_str)?;
    let cache_dir = rustllama_hub::default_cache_dir()
        .ok_or_else(|| anyhow::anyhow!("could not resolve cache dir"))?;
    std::fs::create_dir_all(&cache_dir)?;

    // A single visible byte-progress bar. `download()` streams straight into
    // `models/` (no hf-hub bar to fight anymore — the flicker is gone) and
    // drives this bar's length (once Content-Length is known) + position per
    // chunk; the spinner animates during connect via the steady tick.
    let dl_bar = |msg: String| -> ProgressBar {
        let pb = ProgressBar::new(0);
        pb.enable_steady_tick(Duration::from_millis(120));
        pb.set_style(
            ProgressStyle::default_bar()
                .template(
                    "{spinner:.green} {msg} [{wide_bar:.cyan/blue}] \
                     {bytes}/{total_bytes} ({bytes_per_sec}, eta {eta})",
                )
                .unwrap_or_else(|_| ProgressStyle::default_bar()),
        );
        pb.set_message(msg);
        pb
    };

    let pb = dl_bar(format!("downloading {}", hub_ref.filename));
    let dst = rustllama_hub::download(&hub_ref, &cache_dir, Some(&pb)).await?;
    pb.finish_and_clear();
    println!("✓ {}", dst.display());

    // Companion sidecars that live in the same repo: the `<stem>.kvbias.gguf`
    // KV-calibration file (its presence next to the GGUF is exactly what unlocks
    // a quantized KV cache for this model — see `coherence_safe_kv_dtype`) and an
    // mmproj vision projector for multimodal models. Fetch them too so a pulled
    // model lands complete; the single GGUF silently loses quant-KV coherence +
    // vision. Best-effort: listing the repo or any one companion failing never
    // fails the pull (the GGUF is already down).
    match rustllama_hub::hf_repo_files(&hub_ref.repo_id()).await {
        Ok(files) => {
            for comp in rustllama_hub::companion_sidecars(&hub_ref.filename, &files) {
                let cpb = dl_bar(format!("companion {comp}"));
                let comp_ref = rustllama_hub::HubRef {
                    owner: hub_ref.owner.clone(),
                    repo: hub_ref.repo.clone(),
                    filename: comp.clone(),
                };
                match rustllama_hub::download(&comp_ref, &cache_dir, Some(&cpb)).await {
                    Ok(p) => {
                        cpb.finish_and_clear();
                        println!("✓ companion → {}", p.display());
                    }
                    Err(e) => {
                        cpb.finish_and_clear();
                        tracing::warn!(error = %e, companion = %comp, "companion sidecar download failed (continuing)");
                    }
                }
            }

            // `generation_config.json` sidecar: the model author's published
            // sampling recipe (temperature / top_p / top_k / repetition_penalty
            // / presence_penalty / min_p). Fetched NEXT TO the GGUF so the engine
            // can read it at load (`rustllama_engine::recommended_sampling`) and
            // use it as the per-model sampling base — this is what gives e.g. a
            // pulled Qwen3 its repetition/language-mixing-curbing defaults
            // automatically. Prefer one in the GGUF's own repo directory, else
            // the repo root. It is NOT a GGUF, so `companion_sidecars` (GGUF-only)
            // never returns it — hence this separate, best-effort fetch.
            let dir_prefix = hub_ref
                .filename
                .rsplit_once('/')
                .map(|(d, _)| format!("{d}/"))
                .unwrap_or_default();
            let gen_cfg = files.iter().find(|f| {
                f.rfilename == format!("{dir_prefix}generation_config.json")
                    || f.rfilename == "generation_config.json"
            });
            if let Some(f) = gen_cfg {
                let gpb = dl_bar("generation_config.json".to_string());
                let gen_ref = rustllama_hub::HubRef {
                    owner: hub_ref.owner.clone(),
                    repo: hub_ref.repo.clone(),
                    filename: f.rfilename.clone(),
                };
                match rustllama_hub::download(&gen_ref, &cache_dir, Some(&gpb)).await {
                    Ok(p) => {
                        gpb.finish_and_clear();
                        println!("✓ generation_config → {}", p.display());
                    }
                    Err(e) => {
                        gpb.finish_and_clear();
                        tracing::warn!(error = %e, "generation_config.json download failed (continuing)");
                    }
                }
            }
        }
        Err(e) => {
            tracing::warn!(error = %e, "could not list repo files for companion sidecars (continuing)");
        }
    }

    // Fetch the HF model card README.md so `models inspect` / `/api/show`
    // can surface license, tags, base_model, etc. Best-effort: a missing
    // README, network hiccup, or 404 doesn't fail the pull — the GGUF is
    // already there.
    match rustllama_hub::model_card::fetch(&hub_ref).await {
        Ok(Some(card)) => match rustllama_hub::model_card::save(&card, &hub_ref, &cache_dir) {
            Ok(p) => println!("✓ model card → {}", p.display()),
            Err(e) => tracing::warn!(error = %e, "model card save failed"),
        },
        Ok(None) => tracing::info!("no README.md at HuggingFace for {hub_ref_str}"),
        Err(e) => tracing::warn!(error = %e, "model card fetch failed (continuing)"),
    }

    Ok(())
}

/// `model pull owner/repo`: every file of a Hugging Face / mlx-community model
/// directory ([`rustllama_hub::model_dir_files`]) into `<cache>/<owner>__<repo>/`,
/// one byte-progress bar over the whole set. The directory then lists, loads and
/// tunes as a model of its own (it opens as a GGUF: `rustllama_gguf::mlx`).
async fn pull_model_dir(repo_id: &str) -> anyhow::Result<()> {
    use indicatif::{ProgressBar, ProgressStyle};
    use std::time::Duration;

    let (owner, repo) = repo_id
        .trim()
        .split_once('/')
        .filter(|(o, r)| !o.is_empty() && !r.is_empty() && !r.contains('/'))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "expected `owner/repo` (a model directory) or `owner/repo:file.gguf`, got `{repo_id}`"
            )
        })?;
    let cache_dir = rustllama_hub::default_cache_dir()
        .ok_or_else(|| anyhow::anyhow!("could not resolve cache dir"))?;
    std::fs::create_dir_all(&cache_dir)?;
    let listing = rustllama_hub::hf_repo_files(&format!("{owner}/{repo}")).await?;
    let wanted = rustllama_hub::model_dir_files(&listing);
    if !wanted
        .iter()
        .any(|f| f.to_ascii_lowercase().ends_with(".safetensors"))
    {
        anyhow::bail!(
            "{owner}/{repo} has no top-level .safetensors files: pull a GGUF from it \
             with `owner/repo:file.gguf`"
        );
    }
    if !wanted.iter().any(|f| f == "config.json") || !wanted.iter().any(|f| f == "tokenizer.json") {
        anyhow::bail!("{owner}/{repo} has no config.json / tokenizer.json at its top level");
    }
    let total: u64 = listing
        .iter()
        .filter(|f| wanted.contains(&f.rfilename))
        .map(|f| f.size)
        .sum();
    let pb = ProgressBar::new(total);
    pb.enable_steady_tick(Duration::from_millis(120));
    pb.set_style(
        ProgressStyle::default_bar()
            .template(
                "{spinner:.green} {msg} [{wide_bar:.cyan/blue}] \
                 {bytes}/{total_bytes} ({bytes_per_sec}, eta {eta})",
            )
            .unwrap_or_else(|_| ProgressStyle::default_bar()),
    );
    let mut dir = None;
    let mut done = 0u64;
    for f in &wanted {
        pb.set_message(format!("{owner}/{repo}: {f}"));
        let href = rustllama_hub::HubRef {
            owner: owner.to_string(),
            repo: repo.to_string(),
            filename: f.clone(),
        };
        let base = done;
        let bar = pb.clone();
        let mut on_progress = move |got: u64, _len: u64| bar.set_position(base + got);
        let p = rustllama_hub::download_with_progress(&href, &cache_dir, &mut on_progress).await?;
        done += std::fs::metadata(&p).map_or(0, |m| m.len());
        pb.set_position(done);
        dir = p.parent().map(|d| d.to_path_buf());
    }
    pb.finish_and_clear();
    let dir = dir.ok_or_else(|| anyhow::anyhow!("nothing downloaded"))?;
    println!("✓ {} ({} files)", dir.display(), wanted.len());
    if !rustllama_gguf::mlx::is_model_dir(&dir) {
        tracing::warn!(
            dir = %dir.display(),
            "the downloaded directory is not one the GGUF importer reads"
        );
    }
    Ok(())
}

/// Synthetic prefill + decode benchmark. Loads the configured model
/// once, runs `repeats` rounds of (prefill of `prompt_tokens` tokens
/// + decode of `decode_tokens` tokens), and reports min / median /
/// max for each stage. Useful for empirically checking whether perf
/// knobs (`flash_attention`, `kv_dtype`) help on the local hardware.
///
/// `flash` / `kv_dtype` / `ctx_size` override the matching config
/// `rustllama tune` — autotuner CLI driver. Sweeps the candidate
/// local work-group sizes for the Q4_K packed USM matvec at each
/// distinct `(M, K)` shape the model uses, picks the winner per
/// shape, and writes the result to
/// `%LOCALAPPDATA%\rustllama\tuning\<device_fingerprint>.toml`.
/// The engine consumes this cache on next load via
/// [`rustllama_models::accel::tuned_q4k_lws`].
///
/// Defaults:
///   - `--device` = `sycl:0`
///   - `--model` = `[model].path` from the active config
///   - `--thorough` extends each sweep from the quick-default 3 timed
///     runs → 21 and disables the early-stop heuristic, slower but with
///     tighter confidence intervals. Without it (the default, incl. the
///     mandatory first-load autotune) the kernel LWS sweep runs the
///     quick 1-warmup/3-timed cadence.
///   - `--clear` deletes any existing cache for this device before
///     sweeping; without it, existing entries for shapes NOT in this
///     model are preserved (you can tune two models for the same
///     device into one cache file).
///
/// The SYCL runtime DLL search paths are set up in-process at CLI
/// startup (`rustllama_runtime::ensure_gpu_dll_search_paths`), so this
/// runs from a bare shell — no `run-sycl.bat` needed.
fn cmd_tune(
    config_path: &std::path::Path,
    device_spec: Option<String>,
    model_override: Option<String>,
    thorough: bool,
    clear: bool,
    measure_tok_s: bool,
    measure_tok_s_tokens: u32,
    measure_tok_s_repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_gguf::{GgmlType, Gguf, TensorInfo};
    use rustllama_kernels_sycl as sk;
    use rustllama_tuner::{
        cache_path_for, default_cache_dir, fingerprint_device, load_cache, save_cache,
        set_tuned_lws_for, sweep, SweepConfig, TuningResult, KERNEL_PTQ1_0_PACKED_USM,
        PACKED_USM_LWS_CANDIDATES,
    };

    // Describe one tunable packed-quant single-row matvec kernel. Only the
    // kernels that READ a local work-group size belong here: the GGUF block
    // formats (Q4_K, Q8_0, Q6_K and the generic lanes) run fixed-geometry MMVQ
    // launches that ignore it, and sweeping them only timed the same launch
    // eight times a shape.
    struct PackedKernel {
        kernel: &'static str,
        ggml_type: GgmlType,
        /// Bytes per output row for a given K. Validates the GGUF
        /// tensor size + sets the USM allocation size.
        row_bytes: fn(usize) -> usize,
        /// K alignment requirement (32 for Q8_0 single-block; 256
        /// for the K-quants' super-block size). Tensors whose K
        /// doesn't divide are skipped.
        k_align: usize,
    }

    // SAFETY for the dispatch closures below: all USM buffers
    // (w_buf, x_buf, out_buf) live for the duration of the closure
    // (enclosing scope), the stream outlives every call, and each
    // kernel `.wait()`s before returning.
    let kernels: &[PackedKernel] = &[PackedKernel {
        kernel: KERNEL_PTQ1_0_PACKED_USM,
        ggml_type: GgmlType::PTQ1_0,
        row_bytes: |k| (k / 128) * 28,
        k_align: 128,
    }];

    // 1. Resolve device + model.
    let device_idx: u32 = match device_spec.as_deref() {
        None => 0,
        Some(s) => {
            let trimmed = s.strip_prefix("sycl:").unwrap_or(s);
            trimmed
                .parse::<u32>()
                .map_err(|e| anyhow::anyhow!("invalid --device {s:?}: {e}"))?
        }
    };
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    // A model DIRECTORY the GGUF importer does not read has no GGUF tensor
    // table, and here it runs on CPU (load_auto → load_mlx; no GPU
    // kernel dispatch), so this per-shape SYCL kernel-LWS sweep has nothing to
    // tune. Detect the directory and skip cleanly — returning Ok so the
    // `tune --all` orchestrator treats Stage 1 as a no-op rather than a failure
    // (opening a directory as a GGUF file would otherwise error at `Gguf::open`
    // below). Bails before even opening a SYCL device, so it is correct on a
    // CPU-only host too.
    if rustllama_gguf::is_non_gguf_dir(&model_path) {
        println!("  model       = {}", model_path.display());
        println!(
            "MLX / non-GGUF model directory — skipping GPU kernel-LWS sweep \
             (no packed-quant GGUF tensors; MLX runs on CPU)."
        );
        return Ok(());
    }

    // The kernel-LWS sweep tunes SYCL local-work-group sizes for the packed
    // matvec — it is SYCL-ONLY. On a host with no usable SYCL device (an
    // NVIDIA-only box / the DGX Spark, where SYCL is a no-op stub), opening
    // sycl:0 fails with "device index out of range" — not an error, the sweep
    // simply doesn't apply (CUDA/CPU use fixed launch geometry). Skip cleanly so
    // `tune --all` doesn't log a scary "stage 1 (kernel LWS) failed".
    if rustllama_kernels_sycl::device_count().unwrap_or(0) == 0 {
        println!(
            "  kernel LWS sweep: no SYCL device present — skipping \
             (SYCL-only; CUDA/CPU use fixed launch geometry)."
        );
        return Ok(());
    }

    // 2. Open SYCL device + fingerprint.
    let stream = sk::create_stream(device_idx)
        .map_err(|e| anyhow::anyhow!("create_stream(sycl:{device_idx}): {e}"))?;
    let fp = fingerprint_device(device_idx).ok_or_else(|| {
        anyhow::anyhow!(
            "could not fingerprint device sycl:{device_idx} — is an Intel GPU \
             present with its Level Zero / OpenCL runtime installed?"
        )
    })?;

    let cache_dir = default_cache_dir()
        .ok_or_else(|| anyhow::anyhow!("could not resolve default tuner cache dir"))?;
    std::fs::create_dir_all(&cache_dir)?;
    // The cache FILE is keyed by the whole-system fingerprint (works on
    // SYCL / CUDA / CPU hosts). `fp` remains the SYCL device we swept the
    // kernel LWS on — displayed below + stamped into the result's `device`.
    let key = rustllama_tuner::system_fingerprint();
    let cache_path = cache_path_for(&cache_dir, &key);

    println!("rustllama tune");
    println!("  device      = sycl:{device_idx} ({})", fp.name);
    println!("  driver      = {}", fp.driver_ver);
    println!("  fingerprint = {}", fp.slug());
    println!("  model       = {}", model_path.display());
    println!(
        "  mode        = {}",
        if thorough { "thorough" } else { "quick" }
    );
    println!("  cache path  = {}", cache_path.display());
    println!();

    if clear && cache_path.exists() {
        std::fs::remove_file(&cache_path)?;
        println!("cleared existing cache");
    }
    let mut tuning = load_cache(&cache_dir, &key)?
        .unwrap_or_else(|| TuningResult::empty(key.clone(), fp.clone()));

    // 3. Enumerate distinct shapes per kernel, dedup across the
    //    typical Q/O / K/V / gate-up / down sets.
    let gguf = Gguf::open(&model_path)?;
    type ShapeMap<'a> = std::collections::BTreeMap<(usize, usize), Vec<&'a TensorInfo>>;
    let mut per_kernel_shapes: std::collections::BTreeMap<&'static str, ShapeMap<'_>> =
        std::collections::BTreeMap::new();
    for k_def in kernels {
        let mut sm: ShapeMap<'_> = std::collections::BTreeMap::new();
        for info in gguf.tensors() {
            if info.dtype != k_def.ggml_type || info.dims.len() < 2 {
                continue;
            }
            // A2: key the sweep by (m = OUT, k = IN) — the SAME order the
            // runtime `tuned_lws_for(kernel, m=out, k=in)` looks up (the
            // matvec dispatch passes m=output-rows, k=contraction). GGUF `ne`
            // stores dims as [in, out] (ne[0] = contraction, block-aligned),
            // so out = dims[1], in = dims[0]. The prior `m=dims[0], k=dims[1]`
            // keyed (in, out) — a miss for every non-square shape at runtime —
            // and aligned on the OUTPUT dim, filtering out e.g. an LM head
            // whose output (vocab) isn't 256-aligned though its real
            // contraction dim is. Aligning on `k` = the contraction dim is
            // the correct block-size gate, and the sweep now benches the
            // kernel at its true (out-rows, in-cols) geometry.
            let m = info.dims[1] as usize;
            let k = info.dims[0] as usize;
            if m == 0 || k == 0 || k % k_def.k_align != 0 {
                continue;
            }
            sm.entry((m, k)).or_default().push(info);
        }
        if !sm.is_empty() {
            per_kernel_shapes.insert(k_def.kernel, sm);
        }
    }

    if per_kernel_shapes.is_empty() {
        println!(
            "no tunable packed-quant tensors in {} — nothing to tune",
            model_path.display()
        );
        return Ok(());
    }

    let total_shapes: usize = per_kernel_shapes.values().map(|m| m.len()).sum();
    let total_tensors: usize = per_kernel_shapes
        .values()
        .flat_map(|m| m.values().map(|v| v.len()))
        .sum();
    println!(
        "found {} distinct shape(s) across {} tensor(s), spanning {} kernel(s):",
        total_shapes,
        total_tensors,
        per_kernel_shapes.len()
    );
    for (kname, shapes) in &per_kernel_shapes {
        println!("  [{kname}]");
        for (&(m, k), tensors) in shapes {
            let n = tensors.len();
            println!(
                "    M={m:5} K={k:5}  ({} tensor{})",
                n,
                if n == 1 { "" } else { "s" }
            );
        }
    }
    println!();

    let sweep_cfg = if thorough {
        SweepConfig {
            warmup_runs: 3,
            timed_runs: 21,
            early_stop_ratio: 0.0,
        }
    } else {
        SweepConfig::default()
    };

    let pb = indicatif::ProgressBar::new(total_shapes as u64);
    pb.set_style(
        indicatif::ProgressStyle::default_bar()
            .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} {msg}")
            .unwrap()
            .progress_chars("=> "),
    );

    let mut winners_total: usize = 0;
    let mut failed_total: usize = 0;
    // Per-shape (baseline_median_us, tuned_median_us) records collected
    // across every kernel. After the sweep we report the aggregate
    // speedup (sum_baseline / sum_tuned) — the plan's Phase 5 acceptance
    // gate is ≥1.5×. The geomean is reported alongside so a single
    // slow kernel doesn't dominate the headline number.
    //
    // Baseline = LWS=0 (driver default), the value the engine uses on
    // a cache miss. Tuned = the sweep's winning LWS for the shape.
    let mut speedup_records: Vec<(f64, f64)> = Vec::new();

    // 4. Per-kernel sweep loop. Each kernel reuses one sweep loop
    //    with a different FFI dispatch closure.
    for k_def in kernels {
        let shapes = match per_kernel_shapes.get(k_def.kernel) {
            Some(s) => s,
            None => continue,
        };
        pb.println(format!("== {} ==", k_def.kernel));
        for (&(m, k), tensors) in shapes {
            pb.set_message(format!("[{}] M={m} K={k}", k_def.kernel));
            let bytes_needed = (k_def.row_bytes)(k) * m;
            let rep = tensors[0];
            let mut w_buf: sk::SyclSharedBuffer<u8> =
                sk::SyclSharedBuffer::alloc(&stream, bytes_needed)?;
            match gguf.tensor_bytes(&rep.name) {
                Some(src) => {
                    let n = src.len().min(bytes_needed);
                    w_buf.as_mut_slice()[..n].copy_from_slice(&src[..n]);
                    if n < bytes_needed {
                        for b in w_buf.as_mut_slice()[n..].iter_mut() {
                            *b = 0;
                        }
                    }
                }
                None => {
                    for (i, b) in w_buf.as_mut_slice().iter_mut().enumerate() {
                        *b = ((i * 31 + 7) & 0xff) as u8;
                    }
                }
            }
            let mut x_buf: sk::SyclSharedBuffer<f32> = sk::SyclSharedBuffer::alloc(&stream, k)?;
            for (i, v) in x_buf.as_mut_slice().iter_mut().enumerate() {
                *v = (((i % 17) as f32) - 8.0) * 0.05;
            }
            let mut out_buf: sk::SyclSharedBuffer<f32> = sk::SyclSharedBuffer::alloc(&stream, m)?;

            let m_u32 = m as u32;
            let k_u32 = k as u32;
            let w_ptr = w_buf.as_ptr();
            let x_ptr = x_buf.as_ptr();
            let out_ptr = out_buf.as_mut_ptr();
            let kname = k_def.kernel;

            let result = sweep(PACKED_USM_LWS_CANDIDATES, sweep_cfg, |lws| {
                let r = unsafe {
                    match kname {
                        n if n == KERNEL_PTQ1_0_PACKED_USM => sk::matvec_ptq1_0_packed_f32_usm_raw(
                            &stream, w_ptr, x_ptr, out_ptr, m_u32, k_u32, lws,
                        ),
                        other => Err(sk::SyclError::InvalidShape(format!(
                            "unknown packed-quant kernel: {other}"
                        ))),
                    }
                };
                r.map_err(|e| e.to_string())
            });

            match result.winner_pair() {
                Some((lws, median)) => {
                    set_tuned_lws_for(&mut tuning, k_def.kernel, m, k, lws);
                    winners_total += 1;
                    // Baseline measurement at LWS=0 (driver default,
                    // engine fallback on cache miss). One extra
                    // sweep call against a single-element candidate
                    // list reuses the same warmup/median harness.
                    let baseline = sweep(&[0u32], sweep_cfg, |lws| {
                        let r = unsafe {
                            match kname {
                                n if n == KERNEL_PTQ1_0_PACKED_USM => {
                                    sk::matvec_ptq1_0_packed_f32_usm_raw(
                                        &stream, w_ptr, x_ptr, out_ptr, m_u32, k_u32, lws,
                                    )
                                }
                                other => Err(sk::SyclError::InvalidShape(format!(
                                    "unknown packed-quant kernel: {other}"
                                ))),
                            }
                        };
                        r.map_err(|e| e.to_string())
                    });
                    let baseline_us = baseline.winner_pair().map(|(_, m)| m.as_secs_f64() * 1e6);
                    let tuned_us = median.as_secs_f64() * 1e6;
                    if let Some(b) = baseline_us {
                        speedup_records.push((b, tuned_us));
                    }
                    let mut detail = String::new();
                    for c in &result.results {
                        if c.ok {
                            detail.push_str(&format!(
                                "  {}={:.1}us",
                                c.value,
                                c.median.as_secs_f64() * 1e6
                            ));
                        } else {
                            detail.push_str(&format!("  {}=FAIL", c.value));
                        }
                    }
                    let speedup_tag = match baseline_us {
                        Some(b) if tuned_us > 0.0 => {
                            format!("  (baseline LWS=0 {:.1} us → {:.2}x)", b, b / tuned_us)
                        }
                        _ => String::new(),
                    };
                    pb.println(format!(
                        "  M={m:5} K={k:5}  →  LWS={lws:3}  (median {:.1} us){detail}{speedup_tag}",
                        median.as_secs_f64() * 1e6,
                    ));
                }
                None => {
                    failed_total += 1;
                    pb.println(format!(
                        "  M={m:5} K={k:5}  →  all candidates failed; cache entry skipped"
                    ));
                }
            }
            pb.inc(1);
        }
    }
    pb.finish_with_message("done");

    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(&cache_dir, &tuning)?;

    println!();
    println!("wrote cache to {}", cache_path.display());
    println!(
        "tuned {} shape(s); {} failed; engine picks up the cache on next load",
        winners_total, failed_total
    );

    // Phase 5 acceptance gate: aggregate per-shape speedup vs the
    // engine's cache-miss fallback (LWS=0). The plan target is
    // ≥1.5×; below that we WARN so the user knows the cache may
    // not be worth keeping on this device. Above, we PASS. Either
    // way the cache is written — the gate is informational, not
    // a hard reject (a user re-running on a different shape mix
    // may still benefit even if the synthetic-shape geomean is
    // below threshold).
    if !speedup_records.is_empty() {
        let sum_baseline: f64 = speedup_records.iter().map(|(b, _)| b).sum();
        let sum_tuned: f64 = speedup_records.iter().map(|(_, t)| t).sum();
        let aggregate = if sum_tuned > 0.0 {
            sum_baseline / sum_tuned
        } else {
            0.0
        };
        // Geometric mean of per-shape speedups. Bias-robust against a
        // single huge shape dominating the headline number.
        let geomean = {
            let log_sum: f64 = speedup_records
                .iter()
                .filter(|(_, t)| *t > 0.0)
                .map(|(b, t)| (b / t).ln())
                .sum();
            (log_sum / speedup_records.len() as f64).exp()
        };
        println!();
        println!("acceptance gate (Phase 5):");
        println!(
            "  aggregate speedup: {:.2}x  (sum baseline {:.0} us / sum tuned {:.0} us)",
            aggregate, sum_baseline, sum_tuned
        );
        println!(
            "  per-shape geomean: {:.2}x  (across {} shapes)",
            geomean,
            speedup_records.len()
        );
        if aggregate >= 1.5 {
            println!("  PASS  ≥1.5x target met — the cache will be a real win at runtime.");
        } else if aggregate >= 1.1 {
            println!(
                "  MARGINAL  below 1.5x target. Cache still written; engine will use it, \
                 but the win at runtime will be modest."
            );
        } else {
            println!(
                "  WEAK  near-baseline speedup. The cached LWS is barely better than the \
                 driver default on this device — consider re-running with `--thorough` if \
                 you didn't, or accept that this device's quant matvec is already near-optimal."
            );
        }
    } else {
        println!();
        println!("acceptance gate (Phase 5): no baseline records collected — skipped");
    }

    // End-to-end tok/s probe. Optional (`--measure-tok-s`) so callers
    // who just want the kernel-LWS sweep + cache write don't pay the
    // model-load + generation cost. When enabled: load the model
    // once with the freshly-written cache in place, run one warmup
    // + `--measure-tok-s-repeats` timed generations of
    // `--measure-tok-s-tokens` each, and report the median tok/s.
    // This is the plan's "end-to-end win metric" — the per-kernel
    // µs aggregate above is a proxy that doesn't reflect data-
    // movement / kernel-launch / sampling overhead.
    if measure_tok_s {
        println!();
        println!("end-to-end tok/s probe (with tuned cache):");
        match measure_end_to_end_tok_s(&model_path, measure_tok_s_tokens, measure_tok_s_repeats) {
            Ok(median) => println!("  median decode: {median:.2} tok/s"),
            Err(e) => println!("  probe failed: {e}"),
        }
    }

    Ok(())
}

/// CPU threads sweep. Loads the model once per candidate (rayon's
/// global pool can only be built per-process, so we exec each
/// candidate in a fresh child via re-invoking the bench loop within
/// this process — sized via `RAYON_NUM_THREADS` env var as a proxy
/// for `install_thread_pool` whose effect is one-shot).
///
/// Wall-time cost: `candidates × (model_load + repeats × decode)`.
/// For a 7B Q4_K_M with 6 candidates × 3 repeats × 32 decode tokens
/// that's a few minutes — well above the kernel-LWS sweep budget,
/// in line with the placement sweep.
fn cmd_tune_threads(
    config_path: &std::path::Path,
    model_override: Option<String>,
    candidates_csv: &str,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_placement_candidates, MeasurementConfig};
    use rustllama_engine::KvDtype;
    use rustllama_tuner::PlacementPlan;

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    // Derive candidate thread counts. Empty CSV → plan grid:
    //   {1, 2, 4, ncores/2, ncores, 2*ncores}
    // ncores from std::thread::available_parallelism (physical
    // cores when the OS exposes them; logical otherwise).
    let candidates: Vec<usize> = if candidates_csv.trim().is_empty() {
        let ncores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let mut grid = vec![1, 2, 4, (ncores / 2).max(1), ncores, ncores * 2];
        grid.sort_unstable();
        grid.dedup();
        grid
    } else {
        candidates_csv
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<usize>()
                    .map_err(|e| anyhow::anyhow!("invalid thread candidate {s:?}: {e}"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?
    };
    if candidates.is_empty() {
        anyhow::bail!("--threads-candidates produced an empty list");
    }

    // Keep this baseline cheap: the stage persists no winner (it's a tok/s
    // reference, not a tuned value), so a handful of decode tokens is plenty
    // — and an unbounded decode of a large model here can grind for minutes.
    let decode_tokens = decode_tokens.min(8);

    println!("rustllama tune --threads");
    println!("  model         = {}", model_path.display());
    println!(
        "  candidates    = {}",
        candidates
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per candidate)");
    println!();
    println!("note: rayon's global pool is built once per process; this command");
    println!("measures ONE representative thread count (an explicit single");
    println!("--threads-candidates, else the host's core count). To benchmark");
    println!("other counts cleanly, re-invoke with RAYON_NUM_THREADS=<n> per run");
    println!("and compare. The model is loaded once and the baseline tok/s is");
    println!("recorded as a perf reference (this stage persists no winner).");
    println!();

    // Use measure_placement_candidates with a single placement as the
    // timing harness — one candidate, but the existing load + warmup +
    // median-of-runs machinery is identical to what we want.
    //
    // Measure the ALL-CPU placement (n_gpu_layers = 0), NOT all-GPU:
    // this stage installs the rayon CPU thread pool, so the thing whose
    // effect we are trying to observe (thread count) only moves the
    // needle on the CPU decode path. Measuring with everything on the
    // GPU would drown the CPU-thread signal AND route through the
    // per-thread `UsmAttnContext` — and on hybrid (attn+DeltaNet) models
    // the all-GPU + `contiguous`-layout combination crashes USM K/V
    // allocation with an access violation (0xC0000005), which aborts the
    // whole `tune --all` process (a hard fault, not a catchable Err) and
    // silently skips the later stages (decision calibration, MTP,
    // chunked SSM). All-CPU + `paged` mirrors the safe, representative
    // path the engine actually runs for a CPU-placed model.
    let cand_plans = [PlacementPlan {
        n_gpu_layers: 0,
        overrides: Vec::new(),
    }];
    let m_cfg = MeasurementConfig {
        kv_dtype: KvDtype::F32,
        kv_cache_layout: "paged".to_string(),
        flash_attention: true,
        n_gpu_layers: 0,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    let prompt_tokens = 32u32;
    let ctx_size = (prompt_tokens as usize + decode_tokens as usize + 8).max(128);

    // Pick the thread count to actually measure at. rayon's global pool is
    // built ONCE per process, so this stage can only time a SINGLE count,
    // and it persists no winner (a baseline reference, per the note above).
    // Measure at the host's REPRESENTATIVE thread count — an explicit
    // single-candidate override if given, else the host's natural
    // parallelism (what serve uses by default). NOT the grid minimum: the
    // smallest auto candidate is 1, and a 1-thread all-CPU decode of a
    // large/hybrid model (e.g. a 27B DeltaNet) is pathologically slow and,
    // with no timeout, effectively hangs `tune --all` on this stage.
    let ncores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let explicit_single = !candidates_csv.trim().is_empty() && candidates.len() == 1;
    let measured = if explicit_single {
        candidates[0]
    } else {
        ncores
    };
    rustllama_kernels_cpu::install_thread_pool(measured);

    let report = measure_placement_candidates(
        &model_path,
        &cand_plans,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )
    .map_err(|e| anyhow::anyhow!("measure failed: {e}"))?;
    let cand = report
        .candidates
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("no candidate result"))?;
    match cand.median_tps {
        Some(median) => println!(
            "  threads={measured:3}: median {median:.2} tok/s (warmup {:.0}ms)",
            cand.warmup_ms
        ),
        None => println!(
            "  threads={measured:3}: measurement failed: {}",
            cand.error.unwrap_or_default()
        ),
    }
    for &c in &candidates {
        if c == measured {
            continue;
        }
        println!("  threads={c:3}: skipped (re-invoke with RAYON_NUM_THREADS={c} to measure)");
    }
    Ok(())
}

/// Helper for the `--measure-tok-s` probe. Loads the engine with the
/// configured context size, runs `repeats + 1` decodes (first is
/// warmup, remaining are timed), returns the median tok/s.
fn measure_end_to_end_tok_s(
    model_path: &std::path::Path,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<f64> {
    use rustllama_engine::measurement::{measure_placement_candidates, MeasurementConfig};
    use rustllama_engine::KvDtype;
    use rustllama_tuner::PlacementPlan;

    // Single placement candidate: keep whatever `n_gpu_layers` the
    // engine's own cache lookup will pick. Passing `u32::MAX` means
    // "all layers on GPU when the device has capacity"; the engine
    // overrides via the tuner cache if a per-model placement winner
    // is stored.
    let candidates = [PlacementPlan {
        n_gpu_layers: u32::MAX,
        overrides: Vec::new(),
    }];
    // Synthetic prompt of 32 tokens — small enough that prefill
    // doesn't dominate the measurement.
    let prompt_tokens = 32u32;
    let ctx_size = (prompt_tokens as usize + decode_tokens as usize + 8).max(128);
    let cfg = MeasurementConfig {
        kv_dtype: KvDtype::F32,
        kv_cache_layout: "contiguous".to_string(),
        flash_attention: true,
        n_gpu_layers: u32::MAX,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    let report = measure_placement_candidates(
        model_path,
        &candidates,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &cfg,
    )
    .map_err(|e| anyhow::anyhow!("measure_placement_candidates: {e}"))?;
    let cand = report
        .candidates
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("no candidate result"))?;
    cand.median_tps
        .ok_or_else(|| anyhow::anyhow!("no median_tps (warmup/runs failed)"))
}

/// Auto-detect the VRAM (in MiB) of the GPU the engine would dispatch on,
/// mirroring the matvec-dispatch precedence (CUDA → SYCL). Returns `None` on a
/// CPU-only host. Used by the placement sweep when `--vram-mb 0` (the default)
/// so it budgets against the REAL card, not a fixed 4 GiB guess that silently
/// capped placement on any larger GPU.
fn detect_dispatch_gpu_vram_mb() -> Option<u64> {
    if rustllama_kernels_cuda::device_count() > 0 {
        if let Some(info) = rustllama_runtime::gpu_detect::detect_nvidia() {
            if let Some(g) = info.gpus.iter().max_by_key(|g| g.total_mem_bytes) {
                return Some(g.total_mem_bytes / (1024 * 1024));
            }
        }
    }
    if let Ok(info) = rustllama_kernels_sycl::device_info(0) {
        let mb = info.vram_mb();
        if mb > 0 {
            return Some(mb);
        }
    }
    // Apple Metal: the unified pool the GPU may keep resident
    // (`recommendedMaxWorkingSetSize`). Without it a Mac priced every model against the
    // 4 GiB nominal budget below — Llama-3.2-3B's 32K f16 K/V alone is 3.5 GiB, so it
    // banked a handful of GPU layers and decoded the rest on the CPU.
    if rustllama_kernels_mlx::device_count() > 0 {
        if let Ok(info) = rustllama_kernels_mlx::device_info(0) {
            let mb = info.total_mem_bytes / (1024 * 1024);
            if mb > 0 {
                return Some(mb);
            }
        }
    }
    None
}

/// True when the dispatch GPU has DEDICATED VRAM (discrete NVIDIA/SYCL card) or
/// is a high-bandwidth unified GPU (Apple Metal) — i.e. NOT a weak integrated
/// GPU sharing system LPDDR. On such a GPU the most-GPU-that-fits placement is
/// always fastest for single-stream decode, so the per-candidate decode
/// micro-benchmark (which only disambiguates the shared-LPDDR CPU-vs-iGPU case)
/// is skipped — it mis-picked 20 of 28 layers on an RTX 2000 Ada where all-GPU
/// is 1.5x faster. Mirrors `multi_gpu::host_has_dedicated_vram`.
fn dispatch_gpu_has_dedicated_vram() -> bool {
    rustllama_kernels_cuda::device_count() > 0
        || rustllama_kernels_mlx::device_count() > 0
        || rustllama_kernels_sycl::device_info(0)
            .map(|i| !i.is_integrated)
            .unwrap_or(false)
}

/// Static placement-sweep analyzer. Given the configured model, the
/// supplied VRAM budget, and the context window, enumerates the
/// `n_gpu_layers` candidates that fit and prints a per-candidate
/// VRAM-cost breakdown. The top row is the recommended setting —
/// the most-GPU candidate that fits the budget after subtracting
/// headroom.
///
/// This is the static half of the placement sweep: pure GGUF
/// metadata + arithmetic, no model load, no measurement. The
/// dynamic measurement half (actually time generation tok/s per
/// candidate) is the next-up follow-up; with measurement absent,
/// the recommendation defaults to "most GPU that fits", which is
/// the right answer on dedicated VRAM. On Iris Xe's shared LPDDR,
/// the right answer can be lower because GPU + CPU compete for
/// bandwidth — pin a smaller `--vram-mb` to reflect that.
#[allow(clippy::too_many_arguments)]
fn cmd_tune_placement(
    config_path: &std::path::Path,
    model_override: Option<String>,
    vram_mb: u64,
    vram_headroom_mb: u64,
    placement_ctx_override: Option<u32>,
    measure: bool,
    measure_prompt_tokens: u32,
    measure_decode_tokens: u32,
    measure_repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_tuner::placement::{
        block_vram_bytes, candidate_placements, embedding_vram_bytes, kv_cache_vram_bytes,
        lm_head_vram_bytes, DEFAULT_SWEEP_STEP,
    };

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    let max_ctx = placement_ctx_override
        .unwrap_or_else(|| resolve_config_ctx(cfg.inference.ctx_size, &model_path));

    // MLX / non-GGUF model directory: there is no GGUF tensor table to price a
    // VRAM-fit table from, and an MLX affine checkpoint loads + runs on CPU
    // here (load_auto → load_mlx, which ignores n_gpu_layers), so the only
    // placement is all-CPU (n_gpu_layers = 0). Persist that CPU placement
    // winner keyed by the model stem — the exact key the first-load autotune
    // gate (`server::autotune::is_untuned`) checks — so `tune --all` on an MLX
    // dir records a real, applicable placement instead of erroring on
    // `read_dims_and_quant_from_gguf` (`Gguf::open`) below. No per-candidate
    // measurement is needed (there is only one placement), which also keeps
    // this robust even when the MLX load is slow/heavy.
    if rustllama_gguf::is_non_gguf_dir(&model_path) {
        println!("rustllama tune --placement");
        println!(
            "  model       = {} (MLX / non-GGUF directory → CPU placement)",
            model_path.display()
        );
        println!("  ctx_size    = {max_ctx}");
        println!();
        let model_key = rustllama_tuner::model_key(&model_path);
        // n_gpu_layers = 0 → all-CPU; MLX affine runs on CPU regardless, so
        // this is both correct and the value the engine honors on reload.
        match persist_placement_winner(&model_key, 0) {
            Ok(()) => {
                println!("  → placement: n_gpu_layers = 0 (CPU; MLX affine runs on CPU here)")
            }
            Err(e) => {
                tracing::warn!(error = %e, "failed to persist MLX placement winner to tuner cache")
            }
        }
        return Ok(());
    }

    let (dims, quant) = read_dims_and_quant_from_gguf(&model_path)?;

    // AUTO VRAM (`--vram-mb 0`, the default): budget against the real dispatch
    // GPU instead of the old fixed 4 GiB, which capped placement on any larger
    // card (only ~20/28 layers on a 16 GiB GPU → the rest stranded on CPU).
    let vram_mb = if vram_mb == 0 {
        match detect_dispatch_gpu_vram_mb() {
            Some(mb) => {
                println!("  (auto-detected dispatch GPU VRAM: {mb} MiB)");
                mb
            }
            None => {
                println!("  (no GPU detected → all-CPU placement; 4096 MiB nominal budget)");
                4096
            }
        }
    } else {
        vram_mb
    };

    let vram_bytes = vram_mb * 1024 * 1024;
    let headroom_bytes = vram_headroom_mb * 1024 * 1024;
    let candidates = candidate_placements(
        dims,
        quant,
        vram_bytes,
        headroom_bytes,
        max_ctx,
        DEFAULT_SWEEP_STEP,
    );

    println!("rustllama tune --placement");
    println!("  model       = {}", model_path.display());
    println!(
        "  dims        = {} layers, d_model={}, d_ff={}, heads={}/{} kv, head_dim={}, vocab={}",
        dims.n_layers,
        dims.d_model,
        dims.d_ff,
        dims.n_heads,
        dims.n_kv_heads,
        dims.head_dim,
        dims.vocab_size
    );
    println!("  quant       = {:?}", quant);
    println!(
        "  vram budget = {} MiB (with {} MiB headroom; effective {} MiB)",
        vram_mb,
        vram_headroom_mb,
        vram_mb.saturating_sub(vram_headroom_mb),
    );
    println!("  ctx_size    = {} (KV cost scales with this)", max_ctx);
    println!();

    let block_cost = block_vram_bytes(dims, quant);
    let head_cost = lm_head_vram_bytes(dims, quant);
    let embed_cost = embedding_vram_bytes(dims, quant);
    let kv_cost = kv_cache_vram_bytes(dims, max_ctx);
    let mib = |b: u64| (b as f64) / (1024.0 * 1024.0);
    println!("  per-component cost:");
    println!("    block        = {:>8.1} MiB", mib(block_cost));
    println!("    lm_head      = {:>8.1} MiB", mib(head_cost));
    println!("    embed_table  = {:>8.1} MiB", mib(embed_cost));
    println!(
        "    kv_cache@{:>5} = {:>8.1} MiB (always device-resident)",
        max_ctx,
        mib(kv_cost)
    );
    println!();

    if candidates.is_empty() {
        println!(
            "no candidate fits — even the all-CPU baseline (just the KV cache) exceeds \
             the budget. Raise --vram-mb, lower --placement-ctx, or accept that this \
             model + context combo won't fit your GPU."
        );
        return Ok(());
    }

    println!("candidates that fit (most-GPU first; top row is the recommendation):");
    println!(
        "  {:>4}  {:>10}  {:>10}  {:>10}  notes",
        "n_gpu", "weights", "total", "vs budget"
    );
    for (i, plan) in candidates.iter().enumerate() {
        let n = plan.n_gpu_layers;
        let blocks_on_gpu = n.min(dims.n_layers) as u64;
        let weight_cost = blocks_on_gpu * block_cost
            + if n > dims.n_layers {
                head_cost + embed_cost
            } else {
                0
            };
        let total = weight_cost + kv_cost;
        let budget = vram_bytes.saturating_sub(headroom_bytes);
        let pct = if budget > 0 {
            100.0 * (total as f64) / (budget as f64)
        } else {
            0.0
        };
        let notes = if i == 0 {
            "  ← recommended"
        } else if n == 0 {
            "  (full CPU fallback)"
        } else if n > dims.n_layers {
            "  (+ LM head + embeddings)"
        } else {
            ""
        };
        println!(
            "  {:>4}  {:>7.1} MiB  {:>7.1} MiB  {:>7.1}%   {}",
            n,
            mib(weight_cost),
            mib(total),
            pct,
            notes
        );
    }
    println!();
    // On a dedicated-VRAM GPU the most-GPU-that-fits candidate (row 0) is always
    // fastest for single-stream decode; the per-candidate decode sweep only
    // disambiguates the weak shared-LPDDR integrated-GPU case, and its short
    // micro-benchmark otherwise just adds noise (it mis-picked 20/28 on a
    // discrete RTX 2000 Ada). Skip it there and take the recommendation.
    let dedicated = dispatch_gpu_has_dedicated_vram();
    let measure = measure && !dedicated;
    if dedicated {
        println!(
            "  (dedicated-VRAM GPU: taking the most-GPU-that-fits candidate; \
             skipping the per-candidate decode sweep — it only helps weak \
             integrated GPUs)"
        );
    }
    // Dynamic measurement half: optionally run each candidate
    // through the real engine and pick the winner by measured tok/s.
    let (winner_n_gpu, measured_winner) = if measure {
        let cfg_for_measure = rustllama_config::load(config_path).unwrap_or_default();
        let winner = measure_placement_candidates(
            &model_path,
            &candidates,
            max_ctx as usize,
            measure_prompt_tokens,
            measure_decode_tokens,
            measure_repeats,
            &cfg_for_measure,
        )?;
        (winner.unwrap_or(candidates[0].n_gpu_layers), winner)
    } else {
        (candidates[0].n_gpu_layers, None)
    };

    // Persist the chosen placement to the tuner cache so a future consumer-side
    // hook — and the first-load autotune gate (`server::autotune::is_untuned`,
    // keyed on this same per-model stem) — can read it back without re-running
    // the sweep. Fires when EITHER measurement produced a winner, OR the GPU has
    // dedicated VRAM, where the static most-GPU-that-fits pick (row 0) is always
    // the right answer (the per-candidate micro-bench is skipped there precisely
    // because it adds no information). On a shared-LPDDR INTEGRATED GPU without
    // `--measure` we still decline to cache — the static recommendation isn't
    // trustworthy there (it needs the decode sweep). Best-effort: a cache
    // failure is warned and doesn't fail the command.
    //
    // This is the fix for the dedicated-VRAM friction: previously `measure` was
    // forced off on a dedicated GPU, so `measured_winner` was always `None` and
    // nothing was persisted — `is_untuned` stayed true forever and `serve`
    // re-ran the full first-load sweep on EVERY load. Now a single fast
    // `tune --placement` (and the Stage-5 sub-stage of `tune --all`, which calls
    // this) persists the pick and `serve` skips the sweep thereafter.
    let persist_n = measured_winner.or(if dedicated { Some(winner_n_gpu) } else { None });
    if let Some(n) = persist_n {
        let model_key = rustllama_tuner::model_key(&model_path);
        if let Err(e) = persist_placement_winner(&model_key, n) {
            tracing::warn!(error = %e, "failed to persist placement winner to tuner cache");
        }
    }

    println!(
        "to apply: set `[inference].n_gpu_layers = {}` in {} (the GUI Settings page \
         has the field; or edit config.toml directly + the watcher will pick up the \
         change at next model reload).",
        winner_n_gpu,
        config_path.display()
    );
    if !measure && !dedicated {
        println!();
        println!(
            "tip: pass `--measure` to actually time each candidate — the static \
             recommendation is 'most-GPU that fits', which on shared-LPDDR \
             integrated GPUs can be slower than fewer layers on GPU."
        );
    }
    Ok(())
}

/// Drive the engine once per candidate placement, time decode tok/s,
/// pick the winner. Loads the model exactly once — `set_n_gpu_layers`
/// reconfigures the per-thread dispatch cutoff between runs so we
/// don't pay model-load latency per candidate.
///
/// Returns `Some(n_gpu_layers)` of the highest-throughput run, or
/// `None` if every candidate failed (unloadable model, generate
/// errored, etc.) — caller falls back to the static-analyzer pick.
///
/// `pub` so integration tests can exercise the measurement loop end-
/// to-end against synth GGUF fixtures.
pub fn measure_placement_candidates(
    model_path: &std::path::Path,
    candidates: &[rustllama_tuner::PlacementPlan],
    ctx_size: usize,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
    cfg: &rustllama_config::Config,
) -> anyhow::Result<Option<u32>> {
    use rustllama_engine::measurement::{
        measure_placement_candidates as engine_measure_placement, MeasurementConfig,
    };

    let k = cfg.inference.resolved_kv_dtype();
    let kv_dtype = parse_kv_dtype(k)?;
    let m_cfg = MeasurementConfig {
        kv_dtype,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: resolve_optimize_for(cfg),
    };

    println!();
    println!("=== dynamic measurement ===");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per candidate)");
    println!();

    let report = engine_measure_placement(
        model_path,
        candidates,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )?;

    println!("  model loaded in {:.1} ms", report.load_ms);
    println!();
    println!(
        "  {:>5}  {:>9}  {:>11}  {:>11}  notes",
        "n_gpu", "warmup", "median tps", "p100 tps"
    );
    for c in &report.candidates {
        match (c.median_tps, c.max_tps, c.error.as_ref()) {
            (Some(med), Some(max), _) => {
                let star = if report.winner == Some(c.n_gpu_layers) && med >= report.winner_tps {
                    "  ★ best"
                } else {
                    ""
                };
                println!(
                    "  {:>5}  {:>7.0} ms  {med:>7.2} tps  {max:>7.2} tps {star}",
                    c.n_gpu_layers, c.warmup_ms,
                );
            }
            (_, _, Some(err)) => {
                println!(
                    "  {:>5}  {:>7.0} ms  {:>11}  {:>11}  {err}",
                    c.n_gpu_layers, c.warmup_ms, "—", "—"
                );
            }
            _ => {}
        }
    }
    println!();
    match report.winner {
        Some(n) => println!(
            "  → measured winner: n_gpu_layers = {n} at {:.2} tok/s median",
            report.winner_tps
        ),
        None => println!("  → no candidate completed; recommendation falls back to static pick"),
    }
    Ok(report.winner)
}

/// Sweep `[inference].batch_size` (the prefill chunk size in tokens)
/// across a candidate list, drive a long synthetic prompt through
/// each, and pick the candidate that maximizes prefill throughput.
///
/// Decode tokens are pinned to 1 so the measurement isolates the
/// prefill path — decode is what the placement sweep covers.
/// Returns Ok(()) regardless of which candidate wins; the
/// recommendation is printed inline (no automatic config edit).
fn cmd_tune_batch_size(
    config_path: &std::path::Path,
    model_override: Option<String>,
    candidates_csv: &str,
    prompt_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    let candidates: Vec<usize> = candidates_csv
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .map_err(|e| anyhow::anyhow!("invalid batch candidate {s:?}: {e}"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    if candidates.is_empty() {
        anyhow::bail!("--batch-candidates produced an empty list");
    }
    if repeats == 0 {
        anyhow::bail!("--batch-repeats must be >= 1");
    }

    println!("rustllama tune --batch-size");
    println!("  model         = {}", model_path.display());
    println!(
        "  candidates    = {}",
        candidates
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  repeats       = {repeats} (median per candidate)");
    println!();

    let winner =
        measure_batch_size_candidates(&model_path, &candidates, prompt_tokens, repeats, &cfg)?;

    if let Some(b) = winner {
        if let Err(e) = persist_batch_size_winner(b as u32) {
            tracing::warn!(error = %e, "failed to persist batch_size winner to tuner cache");
        }
    }

    println!();
    match winner {
        Some(b) => println!(
            "to apply: set `[inference].batch_size = {b}` in {} (the GUI Settings page \
             has the field; or edit config.toml directly + the watcher will pick up \
             the change at next model reload).",
            config_path.display()
        ),
        None => println!(
            "no candidate completed — model may be too small for a meaningful prefill \
             measurement, or all candidates errored. Try a longer --batch-prompt-tokens \
             or check the trace logs."
        ),
    }
    Ok(())
}

/// Sweep `[inference].kv_dtype` across the candidate set and pick
/// the value that maximizes decode tok/s. Persists the winner to the
/// tuner cache under `kv_dtype`. Model is reloaded per candidate
/// (cache shape changes per dtype).
/// Phase 3: measure per-device (each GPU + the CPU tier) short-synthetic-
/// decode tok/s and persist it under `TuningResult.per_device_perf`, so the
/// Phase 5 heat placement planner can rank tiers by MEASURED throughput. A
/// mandatory stage of `tune --all`; also runnable standalone.
fn cmd_tune_per_device_perf(
    config_path: &std::path::Path,
    model_override: Option<String>,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_per_device_perf, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--repeats must be >= 1");
    }
    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    let ctx_size =
        (prompt_tokens as usize + decode_tokens as usize + 8).max(cfg.inference.ctx_size as usize);

    println!("rustllama tune --per-device-perf");
    println!("  model         = {}", model_path.display());
    println!("  ctx_size      = {ctx_size}");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per tier)");
    println!();

    let report = measure_per_device_perf(
        &model_path,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )?;
    println!("  total load time {:.1} ms", report.load_ms);
    println!();
    for tier in &report.tiers {
        match (tier.median_tps, tier.error.as_ref()) {
            (Some(tps), _) => {
                println!("  {:<28} {tps:>8.2} tps   [{}]", tier.label, tier.slug)
            }
            (None, Some(err)) => {
                println!("  {:<28} {:>8}   [{}]  {err}", tier.label, "—", tier.slug)
            }
            _ => {}
        }
    }
    println!();
    if report.scores.is_empty() {
        println!("  → no tier produced a measurement; nothing persisted");
    } else {
        match persist_per_device_perf(&report.scores) {
            Ok(()) => println!("  → persisted {} device score(s)", report.scores.len()),
            Err(e) => {
                tracing::warn!(error = %e, "failed to persist per-device perf to tuner cache")
            }
        }
    }
    Ok(())
}

/// Merge the measured per-device tok/s scores into the tuner cache's
/// `per_device_perf` map. Graceful no-op when no cache dir resolves.
pub fn persist_per_device_perf(
    scores: &std::collections::HashMap<String, f32>,
) -> anyhow::Result<()> {
    use rustllama_tuner::{load_cache, save_cache, TuningResult};
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping per-device perf persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    std::fs::create_dir_all(&cache_dir)?;
    let mut tuning = load_cache(&cache_dir, &key)?
        .unwrap_or_else(|| TuningResult::empty(key.clone(), device.clone()));
    for (slug, tps) in scores {
        tuning.per_device_perf.insert(slug.clone(), *tps);
    }
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(&cache_dir, &tuning)?;
    Ok(())
}

/// Run the on-device GPU-kernel parity probes (CUDA tensor-core GEMM +
/// SYCL XMX) and persist a pass/fail verdict per kernel under
/// `TuningResult.kernel_verdicts`. The dispatch layer reads these to
/// AUTO-ENABLE each specialized path only where it matches the CPU
/// reference on this machine — replacing the removed `RUSTLLAMA_FP4_TC` /
/// `_FP8_WGMMA` / `_SYCL_XMX` env gates. A `tune --all` sub-stage (Stage
/// 1c); also runnable standalone. Model-independent (hardware only). Safe
/// on non-GPU hosts: every probe SKIPs → no verdict → nothing persisted.
fn cmd_tune_validate_kernels() -> anyhow::Result<()> {
    println!("rustllama tune --validate-kernels");
    println!(
        "  running GPU/NPU kernel parity probes (CUDA tensor-core GEMM, SYCL XMX, Metal/MLX, NPU MatMul)…"
    );
    println!();

    let mut verdicts: Vec<(String, Option<bool>)> = Vec::new();
    match crate::gpu_parity::collect_cuda_verdicts() {
        Ok(mut v) => verdicts.append(&mut v),
        Err(e) => tracing::warn!(error = %e, "CUDA kernel validation probe failed"),
    }
    verdicts.extend(crate::gpu_parity::collect_xmx_verdict());
    verdicts.extend(crate::gpu_parity::collect_npu_verdict());
    // The CPU int8-activation (W·A8) matvec and prefill GEMM per weight format, graded
    // separately: correct vs the fair W8A8 reference AND faster than the f32 path here ⇒ ON
    // (`q8act::set_formats` / `set_gemm_formats` at load).
    verdicts.extend(crate::gpu_parity::collect_cpu_verdicts());
    // P5a: bank the SYCL parity harness verdicts (`fused:*` / `matvec:*` /
    // `matvecb:*` / `attn:*`) — previously the SYCL harness
    // printed these but nothing persisted them, so the P5b fusion gates (e.g.
    // `moe_gate_up_fused` per-dtype `fused:<dtype>`) had no verdict to read. On a
    // host with no SYCL device every probe SKIPs fast (child create_stream Err),
    // so this is cheap off-SYCL.
    match crate::gpu_parity::collect_sycl_verdicts() {
        Ok(mut v) => verdicts.append(&mut v),
        Err(e) => tracing::warn!(error = %e, "SYCL kernel validation probes failed"),
    }
    // Metal (MLX) parity verdicts (e.g. `attn:paged_decode_mlx`, `matvec:*`).
    // Previously the metal harness ran only under `doctor --metal-parity` and
    // persisted nothing, so metal CORRECTNESS verdicts never auto-enabled their
    // dispatch gates. Off Apple every probe SKIPs (no Metal device) → no verdict
    // → nothing persisted, so this is cheap + inert on non-Apple hosts.
    match crate::gpu_parity::collect_metal_verdicts() {
        Ok(mut v) => verdicts.append(&mut v),
        Err(e) => tracing::warn!(error = %e, "Metal kernel validation probes failed"),
    }
    // S_K quantized expert kernels (Strata format): fused decode+matvec for MoE experts.
    // Tests S4_K/S8_K codecs and FWHT-128 transform against CPU reference on each backend.
    verdicts.extend(crate::gpu_parity::collect_sk_verdicts());
    // P5b: in-process correctness+perf collector for the GPU sampler chain (the
    // verdict replacement for the removed RUSTLLAMA_SAMPLER_GPU env gate). SKIPs
    // → None off SYCL.
    verdicts.extend(crate::gpu_parity::collect_sampler_gpu_verdict());
    // P6: the `kv:usm` decode A/B (was RUSTLLAMA_USM_KV). Persistent USM-
    // resident KV vs per-call host re-staging of the SAME flash-decode kernel —
    // correct AND faster ⇒ ON. HW-gated to a DEDICATED SYCL GPU (Arc/PVC);
    // SKIPs → None on an integrated iGPU / CUDA / Apple / no-SYCL (USM is host-
    // backed there, so there's no per-decode H2D to avoid). This replaces the
    // deferred micro-bench — the A/B captures the real GPU-side-KV-access win a
    // CPU-side bandwidth probe would have mis-read.
    verdicts.extend(crate::gpu_parity::collect_kv_usm_verdict());

    // Keep only decided verdicts (OK / MISCOMPUTE); SKIP (capability
    // absent) carries no information and is left unset.
    let decided: Vec<(String, bool)> = verdicts
        .into_iter()
        .filter_map(|(name, v)| v.map(|pass| (name, pass)))
        .collect();

    println!();
    if decided.is_empty() {
        println!("  → no GPU kernel produced a verdict (no capable device)");
    } else {
        let pass = decided.iter().filter(|(_, p)| *p).count();
        let fail = decided.len() - pass;
        println!("  → {} verdict(s): {pass} pass, {fail} fail", decided.len());
    }
    // Always persist — even with no verdicts it stamps `rustllama_version`,
    // so the first-load self-heal re-runs this once per build (on a version
    // change) instead of on every load on a GPU-less host.
    match persist_kernel_verdicts(&decided) {
        Ok(()) if !decided.is_empty() => {
            println!("  → persisted to tuner cache (auto-enables the passing paths)")
        }
        Ok(()) => {}
        Err(e) => tracing::warn!(error = %e, "failed to persist kernel verdicts to tuner cache"),
    }
    Ok(())
}

/// Merge GPU-kernel validation verdicts into the tuner cache's
/// `kernel_verdicts` map and stamp `rustllama_version`, so a later build
/// (whose kernels may differ) re-validates instead of trusting a stale
/// verdict. Graceful no-op when no cache dir resolves.
pub fn persist_kernel_verdicts(verdicts: &[(String, bool)]) -> anyhow::Result<()> {
    use rustllama_tuner::{load_cache, save_cache, set_verdict, TuningResult};
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping kernel-verdict persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    std::fs::create_dir_all(&cache_dir)?;
    let mut tuning = load_cache(&cache_dir, &key)?
        .unwrap_or_else(|| TuningResult::empty(key.clone(), device.clone()));
    for (name, pass) in verdicts {
        set_verdict(&mut tuning, name, *pass);
    }
    tuning.rustllama_version = env!("CARGO_PKG_VERSION").to_string();
    // T4: stamp the kernel-source build id so the first-load self-heal
    // re-validates when a kernel source changed WITHIN this crate version (not
    // only on a version bump).
    tuning.kernel_build_id = rustllama_tuner::kernel_build_id();
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(&cache_dir, &tuning)?;
    Ok(())
}

/// `tune --dev-attn` (Stage 1d): A/B the #2 on-device activation-residency
/// attention block and persist the PERF verdict `attn:dev_resident_block`, which
/// `accel::dev_attn_enabled` reads to auto-enable the block only where it beats
/// the host path on this device+model. The block is bit-exact (coherence
/// validated separately), so this gates on SPEED, not correctness. CUDA-only +
/// f32-KV (the block's constraints); on any other host it prints "skipped" and
/// persists nothing, so the path stays off (fail-closed).
fn cmd_tune_dev_attn(
    config_path: &std::path::Path,
    model_override: Option<String>,
    _prompt_tokens: u32,
    _decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_dev_attn, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    println!("rustllama tune --dev-attn");
    println!("  model = {}", model_path.display());

    // CUDA-only + the engagement check happen inside `measure_dev_attn` (it
    // returns BEFORE loading the model off CUDA), so there's no cli-side gate
    // here — `rustllama-cli` doesn't link `rustllama-models` anyway.
    // The block is F32-KV-only; `measure_dev_attn` forces f32 regardless of this
    // field. We still pass the config's layout / flash / placement so the A/B
    // runs on the same decode path serve would.
    let m_cfg = MeasurementConfig {
        kv_dtype: rustllama_engine::KvDtype::F32,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    let report = measure_dev_attn(&model_path, &m_cfg, repeats.max(3) as usize)
        .map_err(|e| anyhow::anyhow!(e))?;

    match (report.capable, report.off_tps, report.on_tps, report.winner) {
        (true, Some(off), Some(on), Some(win)) => {
            println!("  host attn (OFF) = {off:.2} tok/s");
            println!(
                "  dev  attn (ON)  = {on:.2} tok/s  ({:+.1}%)",
                (on / off - 1.0) * 100.0
            );
            println!(
                "  → {}",
                if win {
                    "ENABLE — device-resident attention is faster here"
                } else {
                    "keep host path — device-resident attention is not a win here"
                }
            );
            // The A/B drove whichever device-resident block this host runs — the
            // CUDA #2 block, the Feature-1a SYCL block on a USM GPU with no CUDA,
            // or the Feature-1c MLX block on an Apple GPU. Persist the matching
            // (disjoint) verdict key so the right dispatch gate reads it.
            // `report.is_mlx` / `is_sycl` carry the backend since `rustllama-cli`
            // can't query `rustllama-models` itself.
            let verdict_name = if report.is_mlx {
                rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_MLX
            } else if report.is_sycl {
                rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_SYCL
            } else {
                rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK
            };
            persist_kernel_verdicts(&[(verdict_name.to_string(), win)])?;
            println!("  → persisted verdict {verdict_name} = {win}");
            // Feature 1b (CUDA only): the graph arm A/Bs the CUDA-graph block
            // against the EAGER device block. Persist its disjoint verdict only
            // when it engaged + measured faster (`graph_winner = Some(true)`);
            // Some(false) persists off (measured, not a win); None leaves it
            // unset (never measured — not CUDA / never engaged). The graph path
            // is correctness-checked separately by `doctor --cuda-parity`.
            if let (Some(graph), Some(gwin)) = (report.graph_tps, report.graph_winner) {
                let on = report.on_tps.unwrap_or(0.0);
                println!(
                    "  graph attn     = {graph:.2} tok/s  ({:+.1}% vs eager dev)",
                    if on > 0.0 {
                        (graph / on - 1.0) * 100.0
                    } else {
                        0.0
                    }
                );
                let gname = rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_CUDA_GRAPH;
                persist_kernel_verdicts(&[(gname.to_string(), gwin)])?;
                println!(
                    "  → {} (persisted verdict {gname} = {gwin})",
                    if gwin {
                        "ENABLE — CUDA-graph attention is faster than the eager block here"
                    } else {
                        "keep eager block — CUDA-graph attention is not a win here"
                    }
                );
            }
            // Whole-step graph (CUDA only): the step arm A/Bs it against the BEST
            // per-layer path. Persist step:dev_resident_cuda_graph_faster only when
            // it engaged + beat the per-layer path (step_winner = Some(true)); else
            // off / unset. It was a +34% decode REGRESSION on sm_120 MIG, so it stays
            // off unless it actually wins per (system,model).
            if let (Some(step), Some(swin)) = (report.step_tps, report.step_winner) {
                let bpl = report
                    .graph_tps
                    .into_iter()
                    .chain(report.on_tps)
                    .fold(0.0_f64, f64::max);
                println!(
                    "  whole-step gr  = {step:.2} tok/s  ({:+.1}% vs best per-layer)",
                    if bpl > 0.0 {
                        (step / bpl - 1.0) * 100.0
                    } else {
                        0.0
                    }
                );
                let sname = rustllama_tuner::VERDICT_STEP_DEV_RESIDENT_CUDA_GRAPH_FASTER;
                persist_kernel_verdicts(&[(sname.to_string(), swin)])?;
                println!(
                    "  → {} (persisted verdict {sname} = {swin})",
                    if swin {
                        "ENABLE — the whole-step graph is faster than the per-layer path here"
                    } else {
                        "keep per-layer path — the whole-step graph is not a win here"
                    }
                );
            }
        }
        _ => {
            println!(
                "  → not measured ({}); verdict left unset — path stays off",
                report
                    .error
                    .unwrap_or_else(|| "device-resident block did not engage".into())
            );
        }
    }
    Ok(())
}

/// `tune --dev-prefill` (Stage 1e): A/B the device-resident PREFILL block and
/// persist the PERF verdict `prefill:dev_resident_block`, which
/// `accel::dev_prefill_enabled` reads to auto-enable the block only where it beats
/// the host prefill path on this device+model. The block is bit-exact (coherence
/// validated separately), so this gates on SPEED, not correctness. On a SYCL GPU with
/// no CUDA it A/Bs the SYCL prefill block instead and banks
/// `prefill:dev_resident_block_sycl` (its dispatch also needs the
/// `attn:dev_prefill_block_sycl` parity verdict). On any other host
/// `measure_dev_prefill` returns BEFORE loading, so it prints
/// "skipped" and persists nothing — the path stays off (fail-closed). Before this
/// stage existed the verdict had NO writer, so device-resident prefill defaulted
/// off on every box unless `RUSTLLAMA_DEV_PREFILL=1` was set by hand.
fn cmd_tune_dev_prefill(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_dev_prefill, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    println!("rustllama tune --dev-prefill");
    println!("  model = {}", model_path.display());

    // The block is F32-KV-only; `measure_dev_prefill` forces f32 regardless. Pass
    // the config's layout / flash / placement so the A/B runs on the same prefill
    // path serve would. CUDA-only + the engagement check happen inside the
    // measurement (it returns BEFORE loading off CUDA).
    let m_cfg = MeasurementConfig {
        kv_dtype: rustllama_engine::KvDtype::F32,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    let report = measure_dev_prefill(&model_path, &m_cfg, repeats.max(3) as usize)
        .map_err(|e| anyhow::anyhow!(e))?;

    match (report.capable, report.off_tps, report.on_tps, report.winner) {
        (true, Some(off), Some(on), Some(win)) => {
            println!("  host prefill (OFF) = {off:.1} tok/s");
            println!(
                "  dev  prefill (ON)  = {on:.1} tok/s  ({:+.1}%)",
                (on / off - 1.0) * 100.0
            );
            println!(
                "  → {}",
                if win {
                    "ENABLE — device-resident prefill is faster here"
                } else {
                    "keep host path — device-resident prefill is not a win here"
                }
            );
            // The CUDA block or, with no CUDA GPU, the SYCL one — each its own key.
            let name = if report.is_sycl {
                rustllama_tuner::VERDICT_PREFILL_DEV_RESIDENT_BLOCK_SYCL
            } else {
                rustllama_tuner::VERDICT_PREFILL_DEV_RESIDENT_BLOCK
            };
            persist_kernel_verdicts(&[(name.to_string(), win)])?;
            println!("  → persisted verdict {name} = {win}");
        }
        _ => {
            println!(
                "  → not measured ({}); verdict left unset — path stays off",
                report
                    .error
                    .unwrap_or_else(|| "device-resident prefill did not engage".into())
            );
        }
    }
    Ok(())
}

/// `tune --prefill-step-graph` (Stage 1e-c): A/B the whole-prefill-step CUDA graph
/// against the eager device-resident prefill block and persist the PERF verdict
/// `prefill:step_cuda_graph_faster`, which — ANDed with the `prefill:step_cuda_graph`
/// parity verdict from `--validate-kernels` — `accel::prefill_step_cuda_graph_enabled`
/// reads to auto-enable the graph only where its one-launch/one-sync replay beats the
/// eager per-layer chain on this device+model. The graph is bit-exact to that chain
/// (coherence + `doctor --cuda-parity` establish correctness), so this gates on
/// SPEED. CUDA-only; on any other host `measure_prefill_step_graph` returns BEFORE
/// loading, so it prints "skipped" and persists nothing — the path stays force-gated
/// only (fail-closed). Before this stage existed the perf verdict had NO writer, so
/// the step graph was reachable only via `RUSTLLAMA_PREFILL_STEP_GRAPH=1`.
fn cmd_tune_prefill_step_graph(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_prefill_step_graph, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    println!("rustllama tune --prefill-step-graph");
    println!("  model = {}", model_path.display());

    // The graph is F32-KV-only; `measure_prefill_step_graph` forces f32 regardless.
    // Pass the config's layout / flash / placement so the A/B runs on the same prefill
    // path serve would. CUDA-only + the engagement check happen inside the measurement
    // (it returns BEFORE loading off CUDA).
    let m_cfg = MeasurementConfig {
        kv_dtype: rustllama_engine::KvDtype::F32,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    let report = measure_prefill_step_graph(&model_path, &m_cfg, repeats.max(3) as usize)
        .map_err(|e| anyhow::anyhow!(e))?;

    match (report.capable, report.off_tps, report.on_tps, report.faster) {
        (true, Some(off), Some(on), Some(fast)) => {
            println!("  eager block (OFF) = {off:.1} tok/s");
            println!(
                "  step graph  (ON)  = {on:.1} tok/s  ({:+.1}%)",
                (on / off - 1.0) * 100.0
            );
            println!(
                "  → {}",
                if fast {
                    "ENABLE — the whole-prefill-step graph is faster here"
                } else {
                    "keep eager block — the step graph is not a win here"
                }
            );
            let name = rustllama_tuner::VERDICT_PREFILL_STEP_CUDA_GRAPH_FASTER;
            persist_kernel_verdicts(&[(name.to_string(), fast)])?;
            println!("  → persisted verdict {name} = {fast}");
        }
        _ => {
            println!(
                "  → not measured ({}); verdict left unset — path stays off",
                report
                    .error
                    .unwrap_or_else(|| "prefill step graph did not engage".into())
            );
        }
    }
    Ok(())
}

/// `tune --decode-pipeline` (Stage 1e-d): A/B the software-pipelined decode flash
/// (prefetch the next position's K/V to overlap load latency) against the base decode
/// kernel and persist the PERF verdict `attn:decode_pipeline_faster`, which — ANDed
/// with the `attn:decode_pipeline` parity verdict from `--validate-kernels` —
/// `accel::decode_attn_pipeline_enabled` reads to auto-enable the pipe kernel only where
/// it beats the base at DECODE on this device+model. The pipe kernel is BIT-EXACT (the
/// parity probe establishes correctness), so this gates on SPEED. The A/B is
/// WHOLE-DECODE (step graph forced on, model reloaded per arm): an isolated-kernel A/B
/// measures the WRONG signal because it keeps K/V warm in L2, where the prefetch can't
/// help. CUDA-only; on any other host `measure_decode_pipeline` returns BEFORE loading,
/// so it prints "skipped" and persists nothing — the path stays force-gated only
/// (fail-closed). Before this stage existed the perf verdict had NO writer, so the pipe
/// kernel was reachable only via `RUSTLLAMA_DECODE_ATTN_PIPELINE=1`.
fn cmd_tune_decode_pipeline(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_decode_pipeline, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    println!("rustllama tune --decode-pipeline");
    println!("  model = {}", model_path.display());

    // The pipe kernel is an F32-KV decode-flash; `measure_decode_pipeline` forces f32 +
    // forces the whole-decode step graph on (the win is in-graph only). Pass the
    // config's layout / flash / placement so the A/B runs on the same decode path serve
    // would. CUDA-only + the engagement check happen inside the measurement (it returns
    // BEFORE loading off CUDA).
    let m_cfg = MeasurementConfig {
        kv_dtype: rustllama_engine::KvDtype::F32,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    let report = measure_decode_pipeline(&model_path, &m_cfg, repeats.max(3) as usize)
        .map_err(|e| anyhow::anyhow!(e))?;

    match (report.capable, report.off_tps, report.on_tps, report.faster) {
        (true, Some(off), Some(on), Some(fast)) => {
            println!("  base kernel (OFF) = {off:.1} tok/s");
            println!(
                "  pipe kernel (ON)  = {on:.1} tok/s  ({:+.1}%)",
                (on / off - 1.0) * 100.0
            );
            println!(
                "  → {}",
                if fast {
                    "ENABLE — the pipelined decode flash is faster here"
                } else {
                    "keep base kernel — the pipe kernel is not a win here"
                }
            );
            let name = rustllama_tuner::VERDICT_DECODE_ATTN_PIPELINE_FASTER;
            persist_kernel_verdicts(&[(name.to_string(), fast)])?;
            println!("  → persisted verdict {name} = {fast}");
        }
        _ => {
            println!(
                "  → not measured ({}); verdict left unset — path stays off",
                report
                    .error
                    .unwrap_or_else(|| "decode pipeline A/B did not engage".into())
            );
        }
    }
    Ok(())
}

/// `tune --decode-split-fused` (Stage 1e-e): A/B the split-KV FUSED decode flash (fill a
/// grid-starved slice with n_heads×n_splits blocks, one-node last-block-combine) against
/// the PIPE kernel baseline and persist the PERF verdict `attn:decode_split_fused_faster`,
/// which — ANDed with the `attn:decode_splitfused` parity verdict from
/// `--validate-kernels` — `accel::decode_attn_split_fused_enabled` reads to auto-enable
/// the split kernel only where it beats pipe at DECODE on this device+model (split takes
/// precedence over pipe when it wins). Split's rescale is the exact flash merge (parity
/// probe establishes correctness), so this gates on SPEED. The A/B is WHOLE-DECODE (step
/// graph forced on, model reloaded per arm): an isolated-kernel A/B keeps K/V warm in L2,
/// hiding the starvation the fill fixes. CUDA-only; on any other host
/// `measure_decode_split_fused` returns BEFORE loading, so it prints "skipped" and
/// persists nothing — the path stays force-gated only (fail-closed).
fn cmd_tune_decode_split_fused(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_decode_split_fused, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    println!("rustllama tune --decode-split-fused");
    println!("  model = {}", model_path.display());

    // Split is an F32-KV decode-flash; `measure_decode_split_fused` forces f32 + forces
    // the whole-decode step graph on (the win is in-graph only) and compares against the
    // pipe baseline. CUDA-only + the engagement check happen inside the measurement.
    let m_cfg = MeasurementConfig {
        kv_dtype: rustllama_engine::KvDtype::F32,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    let report = measure_decode_split_fused(&model_path, &m_cfg, repeats.max(3) as usize)
        .map_err(|e| anyhow::anyhow!(e))?;

    match (report.capable, report.off_tps, report.on_tps, report.faster) {
        (true, Some(off), Some(on), Some(fast)) => {
            println!("  pipe kernel (OFF)  = {off:.1} tok/s");
            println!(
                "  split-fused (ON)   = {on:.1} tok/s  ({:+.1}%)",
                (on / off - 1.0) * 100.0
            );
            println!(
                "  → {}",
                if fast {
                    "ENABLE — the split-KV fused decode is faster here"
                } else {
                    "keep pipe kernel — split-fused is not a win here"
                }
            );
            let name = rustllama_tuner::VERDICT_DECODE_SPLIT_FUSED_FASTER;
            persist_kernel_verdicts(&[(name.to_string(), fast)])?;
            println!("  → persisted verdict {name} = {fast}");
        }
        _ => {
            println!(
                "  → not measured ({}); verdict left unset — path stays off",
                report
                    .error
                    .unwrap_or_else(|| "decode split-fused A/B did not engage".into())
            );
        }
    }
    Ok(())
}

/// `tune --q4k-direct`: A/B the fused direct-Q4_K MMQ vs the int8-repack MMQ by measured
/// PREFILL ms and persist the PERF verdict `gemm:q4_k_direct_faster`, which
/// `accel::q4k_direct_enabled` reads. Each arm is a `model bench` SUBPROCESS with
/// `RUSTLLAMA_GEMM_Q4K_DIRECT=1/0` (the env wins over the verdict in `q4k_direct_enabled`),
/// so it runs on the real serve-mirroring prefill path — which is what makes the repack's
/// ~3.3GB reclaim-thrash cost visible, and which avoids the fresh-engine repack+device-
/// resident hang an in-process A/B hit. Direct is the DEFAULT (tied/faster at the real model
/// shapes per per-shape ncu, and it frees the repack's VRAM + cold pass), so this only flips
/// to repack where repack is >3% faster end-to-end (a VRAM-rich card that never thrashes AND
/// wins per-call). CUDA-only; off NVIDIA it skips and persists nothing (direct stays on).
fn cmd_tune_q4k_direct(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    println!("rustllama tune --q4k-direct");
    println!("  model = {}", model_path.display());

    if !rustllama_models::accel::cuda_active() {
        println!(
            "  → skipped (no active NVIDIA GPU) — the Q4_K direct/repack MMQ is CUDA-only; \
             verdict left unset"
        );
        return Ok(());
    }

    // Run the A/B as `model bench` SUBPROCESSES with RUSTLLAMA_GEMM_Q4K_DIRECT=1/0 rather
    // than an in-process fresh engine: the subprocess reuses the exact serve-mirroring
    // prefill path (device-resident GPU GEMM), which is what makes the repack's real cost
    // visible AND avoids the fresh-engine repack+device-resident hang. The env wins over the
    // banked verdict in `accel::q4k_direct_enabled`, so each arm runs the kernel we ask for.
    let model_str = model_path.to_string_lossy().to_string();
    let reps = repeats.max(3).to_string();
    let bench_prefill_ms = |direct: bool| -> Option<f64> {
        let text = tune_bench_child(
            &[
                "--model",
                &model_str,
                "--ctx-size",
                "2048",
                "--prompt-tokens",
                "512",
                "--decode-tokens",
                "16",
                "--repeats",
                &reps,
            ],
            &[("RUSTLLAMA_GEMM_Q4K_DIRECT", if direct { "1" } else { "0" })],
        )?;
        bench_stat(&text, "prefill", "min")
    };

    let direct_ms = bench_prefill_ms(true);
    let repack_ms = bench_prefill_ms(false);

    match (direct_ms, repack_ms) {
        (Some(d), Some(r)) => {
            // Direct wins ties (it also frees ~3.3GB); fall to repack only if it is >3%
            // faster end-to-end — a VRAM-rich card that never thrashes AND wins per-call.
            let fast = d < r * 1.03;
            println!("  direct MMQ  = {d:.1} ms prefill");
            println!(
                "  repack MMQ  = {r:.1} ms prefill  ({:+.1}%)",
                (r / d - 1.0) * 100.0
            );
            println!(
                "  → {}",
                if fast {
                    "DIRECT — the fused direct MMQ wins here (and frees ~3.3GB)"
                } else {
                    "repack MMQ — it is >3% faster end-to-end on this device"
                }
            );
            let name = rustllama_tuner::VERDICT_GEMM_Q4K_DIRECT_FASTER;
            persist_kernel_verdicts(&[(name.to_string(), fast)])?;
            println!("  → persisted verdict {name} = {fast}");
        }
        _ => {
            println!(
                "  → not measured (a `model bench` arm produced no prefill timing); \
                 verdict left unset — direct stays default-on"
            );
        }
    }
    Ok(())
}

/// The margin a pipelined decode must beat the synchronous one by (median decode tok/s) for
/// `tune --pipe-decode` to enable it: a draw stays synchronous.
const PIPE_DECODE_MIN_GAIN: f64 = 1.005;

/// `tune --pipe-decode` (Stage 1e-h): A/B the PIPELINED decode (`rustllama_models::pipe_decode`)
/// against the synchronous one and persist the PERF verdicts `accel::pipe_decode_enabled`
/// reads (with the device kernels' parity verdicts `pipe:kernels_mlx` / `pipe:sample_mlx`,
/// which `--validate-kernels` banks): `decode:pipelined` from a greedy pair of arms,
/// `decode:pipelined_sampled` from a sampled one (temperature 0.7, top-k 20, top-p 0.8,
/// presence penalty 1, seed 1 — the engine verifies each device draw). Each arm is a `model
/// bench` CHILD with `RUSTLLAMA_PIPE_DECODE=1/0` (`..._SAMPLED=1/0`; the env wins over the
/// verdict), at depth 512 as decode is served after a prompt. On only where both arms
/// produced the SAME tokens (`model bench`'s `tokens` digest) AND the pipelined arm's median
/// decode beat the synchronous one by [`PIPE_DECODE_MIN_GAIN`]. An arm that did not engage (no
/// device steps: another backend, MLA, a hybrid, a soft-capped head, the kernels' verdicts
/// off) leaves the verdict unset.
fn cmd_tune_pipe_decode(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    println!("rustllama tune --pipe-decode");
    println!("  model = {}", model_path.display());

    if !rustllama_models::accel::mlx_active() {
        println!(
            "  → skipped (no active Metal GPU) — the pipelined decode is implemented by the \
             Metal decode chain; verdict left unset"
        );
        return Ok(());
    }

    let model_str = model_path.to_string_lossy().to_string();
    let cfg_str = config_path.to_string_lossy().to_string();
    let reps = repeats.max(6).to_string();
    // (median decode tok/s, token digest, device steps, redrawn steps) of one arm.
    let arm = |extra: &[&str], env: (&str, &str)| -> Option<(f64, String, u64, u64)> {
        let mut args: Vec<&str> = vec![
            "--config",
            &cfg_str,
            "--model",
            &model_str,
            "--ctx-size",
            "2048",
            "--prompt-tokens",
            "512",
            "--decode-tokens",
            "64",
            "--repeats",
            &reps,
            "--no-head",
        ];
        args.extend_from_slice(extra);
        let text = tune_bench_child(&args, &[env])?;
        let tps = bench_stat(&text, "decode", "median")?;
        let line = |label: &str| {
            text.lines()
                .find(|l| l.trim_start().starts_with(label) && l.contains(':'))
                .and_then(|l| l.split_once(':'))
                .map(|(_, v)| v.trim().to_string())
        };
        let tokens = line("tokens")?;
        let pipelined = line("pipelined");
        let steps = pipelined
            .as_deref()
            .and_then(|v| {
                v.split_whitespace()
                    .next()
                    .and_then(|n| n.parse::<u64>().ok())
            })
            .unwrap_or(0);
        // "<n> device steps, <r> redrawn"
        let redrawn = pipelined
            .as_deref()
            .and_then(|v| v.split(',').nth(1))
            .and_then(|v| {
                v.split_whitespace()
                    .next()
                    .and_then(|n| n.parse::<u64>().ok())
            })
            .unwrap_or(0);
        Some((tps, tokens, steps, redrawn))
    };

    // Greedy (the argmax, no penalty: the device pick is the token), then a sampled decode
    // the engine verifies — a chat's sampler: temperature, top-k, top-p and a presence
    // penalty, a fixed seed.
    let sampled_args = [
        "--temperature",
        "0.7",
        "--top-k",
        "20",
        "--top-p",
        "0.8",
        "--presence-penalty",
        "1.0",
        "--seed",
        "1",
    ];
    let pairs: [(&str, &[&str], &str, &str); 2] = [
        (
            "greedy",
            &[],
            "RUSTLLAMA_PIPE_DECODE",
            rustllama_tuner::VERDICT_DECODE_PIPELINED,
        ),
        (
            "sampled",
            &sampled_args,
            "RUSTLLAMA_PIPE_DECODE_SAMPLED",
            rustllama_tuner::VERDICT_DECODE_PIPELINED_SAMPLED,
        ),
    ];
    for (what, extra, env, name) in pairs {
        println!("  [{what}]");
        let piped = arm(extra, (env, "1"));
        let sync = arm(extra, (env, "0"));
        match (piped, sync) {
            (Some((p, pt, steps, redrawn)), Some((s, st, _, _))) if steps > 0 => {
                let same = pt == st;
                let on = same && p > s * PIPE_DECODE_MIN_GAIN;
                println!("  synchronous = {s:.2} tok/s decode  tokens {st}");
                println!(
                    "  pipelined   = {p:.2} tok/s decode  tokens {pt}  ({:+.1}%, {steps} device \
                     steps, {redrawn} redrawn)",
                    (p / s - 1.0) * 100.0
                );
                println!(
                    "  → {}",
                    if !same {
                        "SYNCHRONOUS — the pipelined decode picked different tokens"
                    } else if on {
                        "PIPELINED — the same tokens, faster"
                    } else {
                        "SYNCHRONOUS — the same tokens, not faster here"
                    }
                );
                persist_kernel_verdicts(&[(name.to_string(), on)])?;
                println!("  → persisted verdict {name} = {on}");
            }
            (Some(_), Some(_)) => {
                println!(
                    "  → not measured (the pipelined arm kept no token on the device: this \
                     model's forward or the device kernels' verdicts do not take it); verdict \
                     left unset"
                );
            }
            _ => {
                println!(
                    "  → not measured (a `model bench` arm produced no decode timing); verdict \
                     left unset"
                );
            }
        }
    }
    Ok(())
}

/// Run `rustllama model bench <args>` as a CHILD process with `envs` set, for a tune stage
/// whose arms must not share a process (a process-wide decision the arm flips, or state a
/// first arm leaves behind), and return its stdout + stderr — `None` if it could not start
/// or outlived its budget (a third of `RUSTLLAMA_TUNE_STAGE_TIMEOUT_SECS`, default 1800 s:
/// the stage runner's kill reaches only the stage process, so an arm that outlived it would
/// be orphaned with the model still in VRAM under every later stage; 0 = no limit).
fn tune_bench_child(args: &[&str], envs: &[(&str, &str)]) -> Option<String> {
    fn drain_pipe<R: std::io::Read + Send + 'static>(
        pipe: Option<R>,
    ) -> Option<std::thread::JoinHandle<Vec<u8>>> {
        pipe.map(|mut r| {
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let _ = r.read_to_end(&mut buf);
                buf
            })
        })
    }
    let arm_budget_secs = std::env::var("RUSTLLAMA_TUNE_STAGE_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(1800)
        / 3;
    let exe = std::env::current_exe().ok()?;
    let mut cmd = std::process::Command::new(&exe);
    cmd.args(["model", "bench"]).args(args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd
        // `model bench` mirrors serve's first-load auto-tune; this model is mid-sweep (no
        // placement entry yet), so without the marker the arm would start a nested `tune
        // --all` — also when the stage is run by hand, outside `tune --all`.
        .env(rustllama_server::TUNE_CHILD_ENV, "1")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .ok()?;
    // Drain both pipes on helper threads so a chatty child cannot block on a full pipe
    // while we poll for exit.
    let out = drain_pipe(child.stdout.take());
    let err = drain_pipe(child.stderr.take());
    let deadline = (arm_budget_secs > 0)
        .then(|| std::time::Instant::now() + std::time::Duration::from_secs(arm_budget_secs));
    let finished = loop {
        match child.try_wait() {
            Ok(Some(_)) => break true,
            Ok(None) if deadline.is_some_and(|d| std::time::Instant::now() > d) => break false,
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(250)),
            Err(_) => break false,
        }
    };
    if !finished {
        let _ = child.kill();
        let _ = child.wait();
    }
    let join = |h: Option<std::thread::JoinHandle<Vec<u8>>>| {
        h.and_then(|h| h.join().ok()).unwrap_or_default()
    };
    let (out, err) = (join(out), join(err));
    finished.then(|| {
        format!(
            "{}{}",
            String::from_utf8_lossy(&out),
            String::from_utf8_lossy(&err)
        )
    })
}

/// One figure of `model bench`'s summary — `label` (`prefill`, `decode`) and `which`
/// (`min`, `median`, `max`) of a line like `  decode        : min   145.49 tok/s  median ...`.
fn bench_stat(text: &str, label: &str, which: &str) -> Option<f64> {
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with(label) && l.contains(':') && l.contains(which))?;
    let j = line.find(which)? + which.len();
    let num: String = line[j..]
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    num.parse::<f64>().ok().filter(|v| *v > 0.0)
}

/// `tune --decode-flash-pipe4` (Stage 1e-f): A/B the FLOAT4 + depth-2-prefetch decode
/// flash (`pipe4`) against the SPLIT-FUSED baseline and persist the PERF verdict
/// `attn:decode_flash_pipe4_faster`, which — ANDed with the `attn:decode_flash_pipe4`
/// parity verdict from `--validate-kernels` — `accel::decode_flash_pipe4_enabled` reads
/// to auto-enable pipe4 only where it beats split-fused at DECODE on this device+model
/// (pipe4 takes precedence over split-fused when it wins). pipe4's dot reassociates, so
/// its CORRECTNESS is established separately (the parity probe); this gates on SPEED.
/// The A/B is WHOLE-DECODE (step graph forced on, model reloaded per arm) at a mid-
/// length prompt where the latency-hiding win is already clear of noise (it grows with
/// context). CUDA-only + head_dim % 128 == 0; on any other host
/// `measure_decode_flash_pipe4` returns BEFORE loading, so it prints "skipped" and
/// persists nothing — the path stays force-gated only (fail-closed to split-fused).
fn cmd_tune_decode_flash_pipe4(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_decode_flash_pipe4, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    println!("rustllama tune --decode-flash-pipe4");
    println!("  model = {}", model_path.display());

    // pipe4 is an F32-KV decode-flash; the measurement forces f32 + forces the whole-
    // decode step graph on (the latency-hiding win is in-graph only) and compares against
    // the split-fused baseline. CUDA-only + head_dim/engagement checks are inside it.
    let m_cfg = MeasurementConfig {
        kv_dtype: rustllama_engine::KvDtype::F32,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    let report = measure_decode_flash_pipe4(&model_path, &m_cfg, repeats.max(3) as usize)
        .map_err(|e| anyhow::anyhow!(e))?;

    match (report.capable, report.off_tps, report.on_tps, report.faster) {
        (true, Some(off), Some(on), Some(fast)) => {
            println!("  split-fused (OFF)  = {off:.1} tok/s");
            println!(
                "  pipe4 (ON)         = {on:.1} tok/s  ({:+.1}%)",
                (on / off - 1.0) * 100.0
            );
            println!(
                "  → {}",
                if fast {
                    "ENABLE — float4 + prefetch decode flash is faster here"
                } else {
                    "keep split-fused — pipe4 is not a win here"
                }
            );
            let name = rustllama_tuner::VERDICT_DECODE_FLASH_PIPE4_FASTER;
            persist_kernel_verdicts(&[(name.to_string(), fast)])?;
            println!("  → persisted verdict {name} = {fast}");
        }
        _ => {
            println!(
                "  → not measured ({}); verdict left unset — path stays off",
                report
                    .error
                    .unwrap_or_else(|| "decode pipe4 A/B did not engage".into())
            );
        }
    }
    Ok(())
}

/// `tune --kv-mirror-f16` (Stage 1e-b): A/B the whole-mirror f16 KV decode win and
/// persist the PERF verdict `attn:kv_mirror_f16_faster`, which — ANDed with the
/// correctness verdict `attn:kv_mirror_f16` — `accel::kv_mirror_f16_enabled` reads to
/// auto-enable the f16 attention KV mirror only where it's measured faster on this
/// device+model (i.e. where the attention is grid-starved, so halving the KV
/// byte-stream speeds decode). f16 KV is lossy; its CORRECTNESS is validated
/// separately (`doctor --cuda-parity attn:kv_mirror_f16` + coherence runs), so this
/// gates on SPEED. CUDA-only; on any other host it persists nothing — the mirror stays
/// f32 (fail-closed).
fn cmd_tune_kv_mirror_f16(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    println!("rustllama tune --kv-mirror-f16");
    println!("  model = {}", model_path.display());

    // The f16 mirror is part of the CUDA device-resident attention path: nothing to
    // measure off CUDA.
    if !rustllama_models::accel::cuda_active() {
        println!("  → not measured (no active NVIDIA GPU); verdict left unset — mirror stays f32");
        return Ok(());
    }
    // Each arm is its own `model bench` PROCESS, f32 host K/V (the mirror's element type
    // is orthogonal to it), `RUSTLLAMA_KV_MIRROR_F16` picking the mirror — as serve,
    // where the decision is made once a process. Both arms in one process (the force
    // flipped between them) put the f16 arm's whole decode on the CPU once the batched
    // device prefill block and the whole-step graph had run the f32 arm: 12 vs 145 tok/s
    // (Qwen3-4B, RTX 3070 Ti), and the verdict banked off.
    // A representative decode: a 512-token prompt (so the flash decode reads a real K/V
    // range, where halving its bytes matters) and 128 decode tokens.
    let model_str = model_path.to_string_lossy().to_string();
    let reps = repeats.max(3).to_string();
    let arm = |f16: bool| -> (Option<f64>, bool) {
        let text = tune_bench_child(
            &[
                "--model",
                &model_str,
                "--kv-dtype",
                "f32",
                "--ctx-size",
                "1024",
                "--prompt-tokens",
                "512",
                "--decode-tokens",
                "128",
                "--repeats",
                &reps,
            ],
            &[("RUSTLLAMA_KV_MIRROR_F16", if f16 { "1" } else { "0" })],
        );
        let engaged = text.as_deref().is_some_and(|t| {
            t.lines()
                .any(|l| l.trim_start().starts_with("kv mirror") && l.contains("f16"))
        });
        (
            text.as_deref()
                .and_then(|t| bench_stat(t, "decode", "median")),
            engaged,
        )
    };
    let (off, _) = arm(false);
    let (on, engaged) = arm(true);
    // The decode win is +6-8% on a grid-starved slice; ON must beat OFF by >3% to clear
    // run-to-run noise. Fail-closed otherwise.
    const WIN_MARGIN: f64 = 1.03;
    match (off, on) {
        (Some(off), Some(on)) if engaged => {
            let win = on > off * WIN_MARGIN;
            println!("  f32 mirror (OFF) = {off:.1} tok/s");
            println!(
                "  f16 mirror (ON)  = {on:.1} tok/s  ({:+.1}%)",
                (on / off - 1.0) * 100.0
            );
            println!(
                "  → {}",
                if win {
                    "ENABLE — f16 KV mirror speeds decode here (accepting the prefill cost)"
                } else {
                    "keep f32 mirror — f16 KV is not a decode win here"
                }
            );
            let name = rustllama_tuner::VERDICT_ATTN_KV_MIRROR_F16_FASTER;
            persist_kernel_verdicts(&[(name.to_string(), win)])?;
            println!("  → persisted verdict {name} = {win}");
        }
        (Some(_), Some(_)) => println!(
            "  → not measured (the f16 K/V mirror never engaged: head_dim not 16-aligned, or \
             the TC-prefill gate the shared mirror rides on is off); verdict left unset — \
             mirror stays f32"
        ),
        _ => println!(
            "  → not measured (a `model bench` arm produced no decode timing); verdict left \
             unset — mirror stays f32"
        ),
    }
    Ok(())
}

/// `tune --kv-mirror-q8` (Stage 1e-b companion): A/B the whole-mirror Q8_0 KV decode win
/// and persist the PERF verdict `attn:kv_mirror_q8_faster`, which — ANDed with the
/// correctness verdict `attn:kv_mirror_q8` — `accel::kv_mirror_q8_enabled` reads to
/// auto-enable the Q8 mirror only where it's measured faster on this device+model. The Q8
/// decode flash dequantizes codes+scales per K/V read, so at a short (L2-resident) mirror
/// it is COMPUTE-bound and SLOWER than f16; it can win only where the mirror is large
/// enough to be DRAM-bandwidth-bound (long context). This A/Bs decode at a representative
/// depth and banks the winner, fail-closed. CUDA-only; on any other host it persists
/// nothing — the mirror stays f16 (the default). The OFF arm is the f16 mirror (what Q8
/// must beat), forced via `RUSTLLAMA_KV_MIRROR_F16=1` + `RUSTLLAMA_KV_MIRROR_Q8=0`.
fn cmd_tune_kv_mirror_q8(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    println!("rustllama tune --kv-mirror-q8");
    println!("  model = {}", model_path.display());

    // The Q8 mirror is part of the CUDA device-resident attention path: nothing to
    // measure off CUDA.
    if !rustllama_models::accel::cuda_active() {
        println!("  → not measured (no active NVIDIA GPU); verdict left unset — mirror stays f16");
        return Ok(());
    }
    // Each arm is its own `model bench` PROCESS, f32 host K/V (the mirror's element type
    // is orthogonal to it), the env pair picking the mirror — as serve, where the decision
    // is made once a process. A representative decode at a DEEPER context than the f16
    // sweep: Q8 only wins where the mirror outgrows L2 and goes DRAM-bandwidth-bound, so
    // this uses a long prompt (a real K/V range) + many decode tokens. The OFF arm is the
    // f16 mirror (Q8 must beat it); the ON arm forces Q8 (and keeps TC prefill on, which
    // the shared mirror rides).
    let model_str = model_path.to_string_lossy().to_string();
    let reps = repeats.max(3).to_string();
    let arm = |q8: bool| -> (Option<f64>, bool) {
        // The env pair picks the mirror; TC prefill is forced on (the shared mirror rides it).
        let envs: [(&str, &str); 3] = if q8 {
            [
                ("RUSTLLAMA_FLASH_PREFILL_TC", "1"),
                ("RUSTLLAMA_KV_MIRROR_Q8", "1"),
                ("RUSTLLAMA_KV_MIRROR_F16", "0"),
            ]
        } else {
            [
                ("RUSTLLAMA_FLASH_PREFILL_TC", "1"),
                ("RUSTLLAMA_KV_MIRROR_Q8", "0"),
                ("RUSTLLAMA_KV_MIRROR_F16", "1"),
            ]
        };
        let text = tune_bench_child(
            &[
                "--model",
                &model_str,
                "--kv-dtype",
                "f32",
                "--ctx-size",
                "4096",
                "--prompt-tokens",
                "2048",
                "--decode-tokens",
                "128",
                "--repeats",
                &reps,
            ],
            &envs,
        );
        // The Q8 decode flash logs "q8_0-mirror ... ENGAGED" when it runs; the f16 arm
        // logs "f16-mirror ... ENGAGED". Confirm the intended mirror actually engaged.
        let marker = if q8 { "q8_0-mirror" } else { "f16-mirror" };
        let engaged = text.as_deref().is_some_and(|t| {
            t.lines()
                .any(|l| l.contains("decode flash") && l.contains(marker) && l.contains("ENGAGED"))
        });
        (
            text.as_deref()
                .and_then(|t| bench_stat(t, "decode", "median")),
            engaged,
        )
    };
    let (off, _) = arm(false); // f16 mirror (baseline)
    let (on, engaged) = arm(true); // Q8 mirror
    // The decode win must clear run-to-run noise. Fail-closed otherwise.
    const WIN_MARGIN: f64 = 1.03;
    match (off, on) {
        (Some(off), Some(on)) if engaged => {
            let win = on > off * WIN_MARGIN;
            println!("  f16 mirror (OFF) = {off:.1} tok/s");
            println!(
                "  Q8 mirror (ON)   = {on:.1} tok/s  ({:+.1}%)",
                (on / off - 1.0) * 100.0
            );
            println!(
                "  → {}",
                if win {
                    "ENABLE — Q8 KV mirror speeds decode here (DRAM-bound mirror; accepting the dequant cost)"
                } else {
                    "keep f16 mirror — Q8 KV is not a decode win here (mirror still L2-resident / compute-bound)"
                }
            );
            let name = rustllama_tuner::VERDICT_ATTN_KV_MIRROR_Q8_FASTER;
            persist_kernel_verdicts(&[(name.to_string(), win)])?;
            println!("  → persisted verdict {name} = {win}");
        }
        (Some(_), Some(_)) => println!(
            "  → not measured (the Q8 K/V mirror never engaged: head_dim not 16-aligned, or \
             the TC-prefill gate the shared mirror rides on is off); verdict left unset — \
             mirror stays f16"
        ),
        _ => println!(
            "  → not measured (a `model bench` arm produced no decode timing); verdict left \
             unset — mirror stays f16"
        ),
    }
    Ok(())
}

/// Persist the per-model MoE VRAM-margin winner (bytes) into the tuner cache,
/// keyed by model stem under `moe_vram_margin` (mirrors `persist_placement_winner`).
/// `load_inner` reads it at load so `serve` auto-applies the decode-optimal
/// margin with no env var. Best-effort: a missing cache dir is a warned no-op.
pub fn persist_moe_vram_margin_winner(model_key: &str, margin_bytes: u64) -> anyhow::Result<()> {
    use rustllama_tuner::{load_cache, save_cache, TuningResult};
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping moe-vram-margin persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    std::fs::create_dir_all(&cache_dir)?;
    let mut tuning = load_cache(&cache_dir, &key)?
        .unwrap_or_else(|| TuningResult::empty(key.clone(), device.clone()));
    tuning
        .moe_vram_margin
        .insert(model_key.to_string(), margin_bytes);
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(&cache_dir, &tuning)?;
    Ok(())
}

/// Persist the per-model autotuned CacheBlend recompute ratio into the tuner
/// cache, keyed by model stem (mirrors `persist_moe_vram_margin_winner`). The
/// serve path reads it via `cacheblend_ratio_from_cache_or_default` and applies
/// it with `cpu.set_cacheblend`. Best-effort: a missing cache dir is a warned
/// no-op.
pub fn persist_cacheblend_winner(model_key: &str, ratio: f32) -> anyhow::Result<()> {
    use rustllama_tuner::{load_cache, save_cache, TuningResult};
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping cacheblend persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    std::fs::create_dir_all(&cache_dir)?;
    let mut tuning = load_cache(&cache_dir, &key)?
        .unwrap_or_else(|| TuningResult::empty(key.clone(), device.clone()));
    rustllama_tuner::set_cacheblend_ratio(&mut tuning, model_key, ratio);
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(&cache_dir, &tuning)?;
    Ok(())
}

/// Persist a model's best-drafter winner (keyed by file stem, like the CacheBlend
/// ratio — NOT the global system key the legacy `speculative_mtp` / tree-width
/// winners use), so two models on one host keep DISTINCT spec strategies. Graceful
/// no-op when no cache dir resolves.
pub fn persist_spec_strategy_winner(
    model_key: &str,
    strategy: rustllama_tuner::SpecStrategy,
) -> anyhow::Result<()> {
    use rustllama_tuner::{load_cache, save_cache, TuningResult};
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping spec_strategy persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    std::fs::create_dir_all(&cache_dir)?;
    let mut tuning = load_cache(&cache_dir, &key)?
        .unwrap_or_else(|| TuningResult::empty(key.clone(), device.clone()));
    rustllama_tuner::set_spec_strategy(&mut tuning, model_key, strategy);
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(&cache_dir, &tuning)?;
    Ok(())
}

/// `tune --cacheblend` (a `tune --all` sub-stage): autotune the CacheBlend
/// recompute ratio — the SMALLEST ratio whose blended next-token distribution
/// stays coherent (cosine ≥ 0.98) vs a full prefill on synthetic multi-chunk
/// contexts — and persist it per model. Dense F32-KV models only; hybrid /
/// unsupported models persist `0.0` (CacheBlend off). The serve path applies the
/// winner to RAG `documents` requests when `[tuning].auto_apply_cacheblend` is on.
fn cmd_tune_cacheblend(
    config_path: &std::path::Path,
    model_override: Option<String>,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::measure_cacheblend_ratio;

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    let model_key = rustllama_tuner::model_key(&model_path);

    // Ascending candidates: pick the smallest coherent one.
    let candidates = [0.1f32, 0.15, 0.25, 0.4, 0.6];
    const COHERENCE_MIN_COS: f32 = 0.98;
    let ctx_size = (resolve_config_ctx(cfg.inference.ctx_size, &model_path) as usize).max(256);

    println!("rustllama tune --cacheblend");
    println!("  model      = {}", model_path.display());
    println!("  candidates = {candidates:?}");
    println!("  coherence  = cosine >= {COHERENCE_MIN_COS} vs full prefill");

    let m = measure_cacheblend_ratio(&model_path, ctx_size, &candidates, COHERENCE_MIN_COS)
        .map_err(|e| anyhow::anyhow!("cacheblend measurement failed: {e}"))?;
    for (r, cos) in &m.per_ratio_cos {
        println!("  ratio {r:<4} -> mean cosine {cos:.5}");
    }
    if m.chosen_ratio > 0.0 {
        println!("  WINNER: recompute_ratio = {} (coherent)", m.chosen_ratio);
    } else {
        println!(
            "  WINNER: CacheBlend DISABLED (no swept ratio stayed coherent / unsupported model)"
        );
    }
    persist_cacheblend_winner(&model_key, m.chosen_ratio)?;
    Ok(())
}

/// `tune --moe-vram-margin` (a `tune --all` sub-stage): sweep the MoE
/// tiered-expert VRAM margin (headroom reserved below free VRAM) and persist the
/// per-model margin whose decode tok/s is best. A smaller margin promotes more
/// experts to GPU (faster) until paging thrash; the sweep reloads per margin and
/// keeps the sweet spot. CUDA / dedicated-SYCL MoE only; inert elsewhere.
/// The model's tuned kv_dtype winner from the tuner cache (what serve's
/// auto-apply uses at load), falling back to `default` (the config value) when
/// none is cached / the cache can't be read. The MoE-margin sweep measures at
/// this so the persisted margin matches the KV mirror size serve will run with.
fn tuned_kv_dtype_or(default: &str, model: &str) -> String {
    rustllama_tuner::default_cache_dir()
        .and_then(|dir| {
            let (key, _device) = rustllama_tuner::cache_context();
            rustllama_tuner::load_cache_for(&dir, &key, model)
                .ok()
                .flatten()
        })
        .and_then(|t| t.kv_dtype)
        .unwrap_or_else(|| default.to_string())
}

fn cmd_tune_moe_vram_margin(
    config_path: &std::path::Path,
    model_override: Option<String>,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_moe_vram_margin_candidates, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    let model_key = rustllama_tuner::model_key(&model_path);

    const GIB: u64 = 1024 * 1024 * 1024;
    // Largest-first: the measurement's tie-break keeps the earlier (larger,
    // safer) margin when two are within noise.
    let margins: Vec<u64> = vec![2 * GIB, 3 * GIB / 2, GIB, 3 * GIB / 4, GIB / 2];

    let decode_tokens = decode_tokens.max(64);
    let ctx_size =
        (prompt_tokens as usize + decode_tokens as usize + 8).max(cfg.inference.ctx_size as usize);
    // Measure at the kv_dtype SERVE will use (the tuned winner if cached, else
    // the config value) — the KV mirror's VRAM footprint scales with it, so
    // sweeping at the wrong dtype can persist a mismatched margin.
    let kv_dtype_str = tuned_kv_dtype_or(
        &cfg.inference.kv_dtype,
        &rustllama_tuner::model_key(&model_path),
    );
    let kv_dtype = parse_kv_dtype(&kv_dtype_str).unwrap_or(rustllama_engine::KvDtype::F32);
    let m_cfg = MeasurementConfig {
        kv_dtype,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    println!("rustllama tune --moe-vram-margin");
    println!("  model         = {}", model_path.display());
    println!("  kv_dtype      = {kv_dtype_str} (as serve will run it)");
    println!(
        "  margins (GiB) = {}",
        margins
            .iter()
            .map(|m| format!("{:.2}", *m as f64 / GIB as f64))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "  decode_tokens = {decode_tokens}, repeats = {}",
        repeats.max(2)
    );
    println!();

    let report = measure_moe_vram_margin_candidates(
        &model_path,
        &margins,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats.max(2),
        &m_cfg,
    )
    .map_err(|e| anyhow::anyhow!(e.to_string()))?;

    for (m, tps) in &report.candidates {
        match tps {
            Some(t) => println!("  margin {:.2} GiB → {t:.2} tok/s", *m as f64 / GIB as f64),
            None => println!(
                "  margin {:.2} GiB → (no measurement)",
                *m as f64 / GIB as f64
            ),
        }
    }
    if !report.capable {
        println!(
            "  → skipped: {}",
            report
                .error
                .unwrap_or_else(|| "MoE VRAM tier inert on this host".into())
        );
        return Ok(());
    }
    match report.winner {
        Some(m) => {
            println!("  → winner: {:.2} GiB margin", m as f64 / GIB as f64);
            persist_moe_vram_margin_winner(&model_key, m)?;
            println!("  → persisted per-model margin (serve auto-applies it at load)");
        }
        None => println!("  → no candidate produced a measurement; nothing persisted"),
    }
    Ok(())
}

fn cmd_tune_kv_dtype(
    config_path: &std::path::Path,
    model_override: Option<String>,
    candidates_csv: &str,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_kv_dtype_candidates, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;

    // Hybrid (transformer+SSM) models: the hybrid attention forward implements
    // EVERY KV dtype (f32/q4_0 have dedicated calibrated arms; q8_0 / TurboQuant
    // / NVFP4 / MXFP route through the same per-dtype flash decode/prefill
    // kernels the dense path uses). Rather than restrict hybrids to {f32,q4_0}
    // and require a manual `RUSTLLAMA_HYBRID_KV_ANY` to try the rest, the sweep
    // now MEASURES the full candidate grid on hybrids too and lets its
    // coherence-first gate decide: an aggressive quant that diverges from the
    // f32 reference (e.g. 1-bit tq1) is rejected automatically, a coherent one
    // is adopted + persisted. We set the hybrid-KV-any flag for THIS tune
    // subprocess (in-process, via the typed accel knob — T3, was a
    // `set_var`) so each candidate is honored verbatim during measurement —
    // otherwise the engine's load-time hybrid coercion would force every
    // non-f32/q4_0 candidate to f32 and the sweep would grade f32 against
    // itself. The persisted winner is a coherence-VALIDATED choice the serve
    // path then honors with no user env var. Non-hybrids are unaffected.
    let is_hybrid = gguf_is_hybrid(&model_path);
    if is_hybrid {
        rustllama_engine::set_hybrid_kv_any(true);
    }

    let candidates: Vec<rustllama_engine::KvDtype> = candidates_csv
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(parse_kv_dtype)
        .collect::<anyhow::Result<Vec<_>>>()?;
    if candidates.is_empty() {
        anyhow::bail!("--kv-dtype-candidates produced an empty list");
    }
    if repeats == 0 {
        anyhow::bail!("--kv-dtype-repeats must be >= 1");
    }
    // Coherence needs a longer decode sample than the shared tune default (16):
    // the gate is an EXACT top-1 match, and a marginally-lossy KV dtype can agree
    // for the first few tokens then diverge — so grade over >=64 decode tokens
    // for a robust verdict. Cheap next to the per-candidate model load; only this
    // sweep is affected (placement/other sweeps keep the caller's value).
    let decode_tokens = decode_tokens.max(64);

    let m_cfg = MeasurementConfig {
        // Initial value is irrelevant — measure_kv_dtype_candidates overrides
        // it per candidate. We still need a valid one for the struct init.
        kv_dtype: candidates[0],
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    // Room for the per-candidate prefill probe too (see `KV_PREFILL_PROBE_TOKENS`).
    let ctx_size = (prompt_tokens as usize + decode_tokens as usize + 8)
        .max(rustllama_engine::measurement::KV_PREFILL_PROBE_TOKENS + 8)
        .max(cfg.inference.ctx_size as usize);

    println!("rustllama tune --kv-dtype");
    println!("  model         = {}", model_path.display());
    println!(
        "  candidates    = {}",
        candidates
            .iter()
            .map(kv_dtype_to_str)
            .collect::<Vec<_>>()
            .join(", ")
    );
    if is_hybrid {
        println!(
            "  hybrid model: sweeping full grid — coherence gate decides which \
             quant KV (if any) is honored"
        );
    }
    println!("  ctx_size      = {ctx_size}");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per candidate)");
    println!();

    let report = measure_kv_dtype_candidates(
        &model_path,
        &candidates,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )?;
    println!("  total load time {:.1} ms", report.total_load_ms);
    println!();

    // Coherence baseline: prefer F32 if present; else fall back
    // to the highest-precision candidate that produced tokens.
    // This is the reference for top-1 agreement scoring.
    let reference_dt = if candidates.contains(&rustllama_engine::KvDtype::F32) {
        rustllama_engine::KvDtype::F32
    } else {
        // Pick the highest-bits candidate that ran successfully.
        report
            .candidates
            .iter()
            .filter(|c| c.decode_tokens.is_some())
            .max_by(|a, b| {
                a.kv_dtype
                    .approx_bits_per_element()
                    .partial_cmp(&b.kv_dtype.approx_bits_per_element())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|c| c.kv_dtype)
            .unwrap_or(rustllama_engine::KvDtype::F32)
    };
    let agreements = report.agreement_vs(reference_dt);

    println!(
        "  {:>6}  {:>9}  {:>11}  {:>11}  {:>11}  {:>7}  {:>9}  notes",
        "dtype", "warmup", "median tps", "p100 tps", "prefill tps", "bpe", "vs-ref"
    );
    // Coherence threshold: a candidate must agree with the reference dtype on
    // 100% of the measured decode tokens (EXACT top-1 match) to remain eligible.
    // A quant KV is adopted only when it is LOSSLESS on the probe — anything that
    // diverges even once falls back to the next-smaller coherent dtype (and
    // ultimately f32). This is deliberately strict: KV error compounds over
    // context, so "near-coherent" is not good enough to ship as the auto default.
    const COHERENCE_THRESHOLD: f32 = 1.0;

    // Speed-first-if-it-fits selection budget. Among coherent
    // candidates we want the FASTEST that still fits memory, only
    // downgrading to a smaller (slower) KV dtype under genuine
    // memory pressure. Estimate each candidate's K+V cache at the
    // DEPLOYMENT context (`[inference].ctx_size`, not the tiny probe
    // ctx used for the sweep) by scaling the f16-based
    // `kv_cache_vram_bytes` by the dtype's bits/16, and budget it
    // against available system RAM.
    //
    // RAM (not VRAM) is the pool here because (a) this stage runs
    // BEFORE the placement stage, so we don't yet know if the model
    // will be GPU- or CPU-placed, and (b) the primary target is a
    // unified-memory iGPU where the KV cache lives in shared RAM
    // anyway. On a discrete GPU the placement stage's own VRAM gate
    // remains the authoritative fit check; this budget is a coarse
    // guard that keeps us from choosing a KV dtype whose cache would
    // blow out host memory at the configured context. A budget of 0
    // (dims unreadable / RAM query failed) disables the gate and
    // honors the pure speed-first pick.
    let deploy_ctx = resolve_config_ctx(cfg.inference.ctx_size, &model_path).max(1);
    // f16-based KV cache size at the deployment context (0 if dims
    // couldn't be read → fit gate disabled below). The per-dtype
    // estimate scales this by bits/16.
    let f16_base_for_fit: u64 = match read_dims_and_quant_from_gguf(&model_path) {
        Ok((dims, _quant)) => rustllama_tuner::placement::kv_cache_vram_bytes(dims, deploy_ctx),
        Err(e) => {
            tracing::warn!(error = %e, "kv_dtype: could not read dims for fit budget; speed-first without the fit gate");
            0
        }
    };
    // Budget: half of available RAM (leaves headroom for weights +
    // activations + OS). 0 base ⇒ 0 budget ⇒ gate disabled (pure
    // speed-first).
    let kv_budget_bytes: u64 = if f16_base_for_fit == 0 {
        0
    } else {
        let mib = |b: u64| (b as f64) / (1024.0 * 1024.0);
        let ram_budget = rustllama_runtime::memory_info().available_bytes / 2;
        // Budget against where the KV cache will ACTUALLY live. On a
        // dedicated-VRAM dispatch GPU the placement stage makes the KV
        // device-resident, so budgeting against host RAM wrongly excludes a fast
        // dtype on a RAM-starved box fronting a big GPU — e.g. a 9 GB container
        // on a 24 GB card picked the 1.7x-slower f16 over f32 at ctx=32768 purely
        // because f32's KV didn't fit ½ of 9 GB of RAM it was never going to use.
        // Budget against VRAM there (coarse guard; the placement stage remains the
        // authoritative VRAM fit check), and fall back to RAM/2 for CPU-only /
        // unified-memory iGPU hosts where the KV really does live in shared RAM.
        let (budget, pool) = if dispatch_gpu_has_dedicated_vram() {
            match detect_dispatch_gpu_vram_mb() {
                Some(vram_mb) => (ram_budget.max(vram_mb * 1024 * 1024), "dispatch GPU VRAM"),
                None => (ram_budget, "½ available RAM"),
            }
        } else {
            (ram_budget, "½ available RAM")
        };
        println!(
            "  fit budget    = {:.0} MiB ({pool}); KV@ctx{} f16 base {:.0} MiB",
            mib(budget),
            deploy_ctx,
            mib(f16_base_for_fit),
        );
        budget
    };
    let kv_bytes_for = |dt: rustllama_engine::KvDtype| -> u64 {
        ((f16_base_for_fit as f64) * (dt.approx_bits_per_element() as f64) / 16.0) as u64
    };

    // The smallest coherent dtype that fits the budget and is not slower than
    // the fastest one (within the tolerance), falling back to the smallest
    // coherent under memory pressure (see `pick_smallest_not_slower_if_fits`).
    let chosen_pick =
        report.pick_smallest_not_slower_if_fits(COHERENCE_THRESHOLD, kv_budget_bytes, kv_bytes_for);
    for c in &report.candidates {
        let name = kv_dtype_to_str(&c.kv_dtype);
        let bpe = c.kv_dtype.approx_bits_per_element();
        let agree_str = agreements
            .iter()
            .find(|(dt, _)| *dt == c.kv_dtype)
            .and_then(|(_, a)| *a)
            .map(|a| format!("{:.0}%", a * 100.0))
            .unwrap_or_else(|| "—".to_string());
        let pick_marker = if chosen_pick == Some(c.kv_dtype) {
            "  ★ pick"
        } else {
            ""
        };
        match (c.median_tps, c.max_tps, c.error.as_ref()) {
            (Some(med), Some(max), _) => {
                let pf = c
                    .prefill_tps
                    .map(|p| format!("{p:>7.0} tps"))
                    .unwrap_or_else(|| format!("{:>11}", "—"));
                println!(
                    "  {name:>6}  {:>7.0} ms  {med:>7.2} tps  {max:>7.2} tps  {pf}  {bpe:>5.1}b  {agree_str:>9}{pick_marker}",
                    c.warmup_ms,
                );
            }
            (_, _, Some(err)) => {
                println!(
                    "  {name:>6}  {:>7.0} ms  {:>11}  {:>11}  {:>11}  {bpe:>5.1}b  {agree_str:>9}  {err}",
                    c.warmup_ms, "—", "—", "—"
                );
            }
            _ => {}
        }
    }
    println!();
    // Selection ladder:
    //   1. The SMALLEST coherent dtype (≥COHERENCE_THRESHOLD agreement vs
    //      the reference) whose KV cache fits the memory budget and that
    //      is not slower than the fastest one beyond the tolerance;
    //      smallest coherent under memory pressure.
    //   2. Fall back to the pure tok/s winner if no candidate
    //      cleared the coherence bar.
    //   3. Else nothing ran — leave the config value as-is.
    let chosen = chosen_pick.or(report.winner);
    match chosen {
        Some(dt) => {
            let s = kv_dtype_to_str(&dt);
            let ref_s = kv_dtype_to_str(&reference_dt);
            let how = if chosen_pick == Some(dt) {
                let fits = kv_budget_bytes == 0 || kv_bytes_for(dt) <= kv_budget_bytes;
                if fits {
                    format!(
                        "smallest dtype with ≥{:.0}% top-1 agreement vs {ref_s} that fits the memory budget and is within {:.0}% of the fastest in decode and prefill",
                        COHERENCE_THRESHOLD * 100.0,
                        rustllama_engine::measurement::KV_DTYPE_SPEED_TOLERANCE * 100.0
                    )
                } else {
                    format!(
                        "memory-pressure fallback: smallest dtype with ≥{:.0}% top-1 agreement vs {ref_s} (nothing faster fit the budget)",
                        COHERENCE_THRESHOLD * 100.0
                    )
                }
            } else {
                "tok/s-only (no candidate cleared the coherence bar)".to_string()
            };
            println!("  → pick: kv_dtype = {s}  [{how}]");
            if let Err(e) = persist_kv_dtype_winner(&s) {
                tracing::warn!(error = %e, "failed to persist kv_dtype winner to tuner cache");
            }
        }
        None => println!("  → no candidate completed; falling back to config value"),
    }
    Ok(())
}

/// Sweep `[inference].flash_attention = true vs false`, pick the one
/// that maximizes decode tok/s. Reuses a single loaded engine — flash
/// is a hot toggle. Persists winner under `flash_attention`.
fn cmd_tune_flash_attention(
    config_path: &std::path::Path,
    model_override: Option<String>,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_flash_attention_candidates, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--flash-repeats must be >= 1");
    }

    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    let ctx_size =
        (prompt_tokens as usize + decode_tokens as usize + 8).max(cfg.inference.ctx_size as usize);

    println!("rustllama tune --flash-attention");
    println!("  model         = {}", model_path.display());
    println!("  candidates    = on, off");
    println!("  ctx_size      = {ctx_size}");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per candidate)");
    println!();

    let report = measure_flash_attention_candidates(
        &model_path,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )?;
    println!("  model loaded in {:.1} ms", report.load_ms);
    println!();
    println!(
        "  {:>5}  {:>9}  {:>11}  {:>11}  notes",
        "flash", "warmup", "median tps", "p100 tps"
    );
    for c in &report.candidates {
        let name = if c.flash_attention { "on" } else { "off" };
        match (c.median_tps, c.max_tps, c.error.as_ref()) {
            (Some(med), Some(max), _) => {
                let star = if report.winner == Some(c.flash_attention) && med >= report.winner_tps {
                    "  ★ best"
                } else {
                    ""
                };
                println!(
                    "  {name:>5}  {:>7.0} ms  {med:>7.2} tps  {max:>7.2} tps {star}",
                    c.warmup_ms,
                );
            }
            (_, _, Some(err)) => {
                println!(
                    "  {name:>5}  {:>7.0} ms  {:>11}  {:>11}  {err}",
                    c.warmup_ms, "—", "—"
                );
            }
            _ => {}
        }
    }
    println!();
    match report.winner {
        Some(flag) => {
            println!(
                "  → measured winner: flash_attention = {flag} at {:.2} tok/s median",
                report.winner_tps
            );
            if let Err(e) = persist_flash_attention_winner(flag) {
                tracing::warn!(error = %e, "failed to persist flash_attention winner");
            }
        }
        None => println!("  → no candidate completed; falling back to config value"),
    }
    Ok(())
}

/// A/B MTP (NextN) self-speculative decode by measured decode tok/s.
/// Loads the model once and flips the hot `set_mtp_speculative` toggle
/// between arms (no reload). Hybrid + NextN-head models only: a
/// non-capable model records `Some(false)` (nothing to tune) and the
/// axis is skipped. Persists winner under `speculative_mtp`; engine
/// auto-applies on next load when `[tuning].auto_apply_speculative_mtp
/// = true`.
fn cmd_tune_speculative_mtp(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_speculative_mtp, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--speculative-mtp-repeats must be >= 1");
    }

    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    println!("rustllama tune --speculative-mtp");
    println!("  model   = {}", model_path.display());
    println!("  repeats = {repeats} (median per arm)");
    println!();

    let report = measure_speculative_mtp(&model_path, &m_cfg, repeats as usize)
        .map_err(|e| anyhow::anyhow!("MTP measurement failed: {e}"))?;

    // A non-capable model (not hybrid, or no NextN head) can never use MTP —
    // record `false` so the axis reads as tuned (an instant no-op next run)
    // rather than re-measuring every load.
    if !report.capable {
        println!("  skipped: no NextN head (MTP n/a)");
        if let Err(e) = persist_speculative_mtp_winner(false) {
            tracing::warn!(error = %e, "failed to persist speculative_mtp winner (false)");
        }
        return Ok(());
    }

    let fmt = |t: Option<f64>| {
        t.map(|v| format!("{v:.2} tps"))
            .unwrap_or_else(|| "—".to_string())
    };
    println!("  off (classic decode) = {}", fmt(report.off_tps));
    println!("  on  (MTP self-spec)  = {}", fmt(report.on_tps));
    if let Some(err) = report.error.as_ref() {
        println!("  note: {err}");
    }
    // A non-capable / off-wins model records `false` (Some(false) or a None
    // winner both collapse to disable).
    let winner = report.winner.unwrap_or(false);
    println!();
    println!("  → pick: speculative_mtp = {winner}");
    if let Err(e) = persist_speculative_mtp_winner(winner) {
        tracing::warn!(error = %e, "failed to persist speculative_mtp winner");
    }
    Ok(())
}

/// Sweep tree-structured MTP speculation across per-depth branching-WIDTH
/// candidate vectors by measured EFFECTIVE decode tok/s; pick the best + persist
/// it under `winner_tree_widths`. Loads the model once and drains the tree-spec
/// stream per candidate (accept rate is reported, tok/s decides).
///
/// Gate: a model with no MTP/NextN draft head can't run tree spec, so the sweep
/// SKIPs — prints a SKIP line and writes NO winner (the config default stays in
/// force; nothing to tune). This is the write-blind reality on every publicly
/// available GGUF (no small MTP-head model exists), so the stage must degrade to
/// SKIP cleanly rather than error. Auto-applied on next load when
/// `[tuning].auto_apply_tree_widths = true`.
fn cmd_tune_tree_widths(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_tree_widths, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--tree-widths-repeats must be >= 1");
    }

    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    // Candidate grid: a small, fixed set covering shallow-narrow → deeper/wider
    // caterpillar shapes, PLUS whatever `[inference].speculative_tree_widths` is
    // configured to, so the configured value always competes. Deduped,
    // order-preserving (the configured default is appended only if novel).
    let mut candidates: Vec<Vec<u32>> = vec![
        vec![2],
        vec![2, 2],
        vec![2, 2, 2],
        vec![4, 2],
        vec![2, 2, 2, 2],
        vec![4, 4, 2],
    ];
    let configured = cfg.inference.speculative_tree_widths.clone();
    if !configured.is_empty() && !candidates.contains(&configured) {
        candidates.push(configured);
    }

    println!("rustllama tune --tree-widths");
    println!("  model      = {}", model_path.display());
    println!("  repeats    = {repeats} (median per candidate)");
    println!("  candidates = {candidates:?}");
    println!();

    let report = measure_tree_widths(&model_path, &m_cfg, &candidates, repeats as usize)
        .map_err(|e| anyhow::anyhow!("tree-widths measurement failed: {e}"))?;

    // SKIP cleanly on a non-tree-capable model. Unlike the MTP A/B (which records
    // Some(false)), there is no "off" width vector to persist — leaving the
    // winner unset means the config default is used, so the sweep writes nothing.
    if !report.capable {
        println!("  skipped: model carries no MTP/NextN draft head (tree spec inert)");
        return Ok(());
    }

    let fmt_tps = |t: Option<f64>| {
        t.map(|v| format!("{v:.2} tps"))
            .unwrap_or_else(|| "—".to_string())
    };
    let fmt_acc = |a: Option<f64>| {
        a.map(|v| format!("{:.0}%", v * 100.0))
            .unwrap_or_else(|| "—".to_string())
    };
    println!("  {:>14}  {:>12}  {:>8}", "widths", "decode tps", "accept");
    for c in &report.candidates {
        println!(
            "  {:>14}  {:>12}  {:>8}",
            format!("{:?}", c.widths),
            fmt_tps(c.tok_s),
            fmt_acc(c.accept),
        );
    }
    if let Some(err) = report.error.as_ref() {
        println!("  note: {err}");
    }
    println!();

    // Winner = the candidate with the best measured effective tok/s (ties broken
    // deterministically toward the smaller tree — see `pick_tree_widths`).
    match rustllama_tuner::pick_tree_widths(&report.candidates) {
        Some(winner) => {
            println!("  → pick: speculative_tree_widths = {winner:?}");
            if let Err(e) = persist_tree_widths_winner(&winner) {
                tracing::warn!(error = %e, "failed to persist tree_widths winner");
            }
        }
        None => println!("  → no candidate completed; falling back to config value"),
    }
    Ok(())
}

/// Best-DRAFTER sweep (`tune --spec-strategy`, a `tune --all` sub-stage): measure
/// decode tok/s for every AVAILABLE self-contained speculative-decoding strategy
/// (classic/None, n-gram, lookahead, + MTP and tree when the model carries a
/// NextN head) and persist the FASTEST per model under `spec_strategy[<stem>]`.
/// Spec decoding is lossless (every draft is target-verified ⇒ byte-identical
/// output), so the pick is a pure decode-tok/s argmax — no coherence gate (unlike
/// the kv-dtype sweep). The Tree candidate reuses the tuned tree-width winner (so
/// `tune --all` runs `--tree-widths` first), and this SUBSUMES `--speculative-mtp`
/// (its on/off arms are the MTP/None candidates). Auto-applied on next load when
/// `[tuning].auto_apply_spec_strategy = true` (enable winner, disable the rest).
fn cmd_tune_spec_strategy(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_spec_strategy, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--spec-strategy-repeats must be >= 1");
    }
    let model_key = rustllama_tuner::model_key(&model_path);

    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    // The Tree candidate needs a width vector: prefer the tuned tree-width winner
    // (persisted by `--tree-widths`, which `tune --all` runs FIRST), else the
    // configured `[inference].speculative_tree_widths`, else the harness default
    // (the measurement picks `[2,2,2,2]` when this is `None`).
    let tree_widths: Option<Vec<u32>> = rustllama_tuner::default_cache_dir()
        .and_then(|dir| {
            tree_widths_from_cache_or_default_to(
                &dir,
                &rustllama_tuner::system_fingerprint(),
                &model_key,
            )
        })
        .or_else(|| {
            let w = cfg.inference.speculative_tree_widths.clone();
            (!w.is_empty()).then_some(w)
        });

    println!("rustllama tune --spec-strategy");
    println!("  model       = {}", model_path.display());
    println!("  repeats     = {repeats} (median per candidate)");
    if let Some(w) = tree_widths.as_ref() {
        println!("  tree widths = {w:?} (for the Tree candidate)");
    }
    println!();

    let report = measure_spec_strategy(
        &model_path,
        &m_cfg,
        tree_widths.as_deref(),
        repeats as usize,
    )
    .map_err(|e| anyhow::anyhow!("spec-strategy measurement failed: {e}"))?;

    let fmt = |t: Option<f64>| {
        t.map(|v| format!("{v:.2} tps"))
            .unwrap_or_else(|| "—".to_string())
    };
    println!("  {:>12}  {:>12}", "strategy", "decode tps");
    for c in &report.candidates {
        let mut line = format!(
            "  {:>12}  {:>12}",
            format!("{:?}", c.strategy),
            fmt(c.tok_s)
        );
        if let Some(err) = c.error.as_ref() {
            line.push_str(&format!("  ({err})"));
        }
        println!("{line}");
    }
    if let Some(err) = report.error.as_ref() {
        println!("  note: {err}");
    }
    println!();

    // Winner = the fastest measured strategy (lossless ⇒ no coherence gate; ties
    // broken toward the cheaper drafter — see `pick_spec_strategy`).
    match rustllama_tuner::pick_spec_strategy(&report.candidates) {
        Some(winner) => {
            println!("  → pick: spec_strategy[{model_key}] = {winner:?}");
            if let Err(e) = persist_spec_strategy_winner(&model_key, winner) {
                tracing::warn!(error = %e, "failed to persist spec_strategy winner");
            }
        }
        None => println!("  → no candidate completed; falling back to config value"),
    }
    Ok(())
}

/// A/B the chunked-parallel SSM (DeltaNet) prefill path by measured
/// prefill tok/s. Loads the model once and toggles the
/// `RUSTLLAMA_SSM_PREFILL_CHUNKED` env var (read per-forward) between
/// arms (no reload). Hybrid models only: a non-hybrid model records
/// `Some(false)` (nothing to tune). Persists winner under
/// `ssm_prefill_chunked`; engine auto-applies on next load when
/// `[tuning].auto_apply_ssm_prefill_chunked = true`.
fn cmd_tune_ssm_prefill_chunked(
    config_path: &std::path::Path,
    model_override: Option<String>,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_ssm_prefill_chunked, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--ssm-prefill-chunked-repeats must be >= 1");
    }

    println!("rustllama tune --ssm-prefill-chunked");
    println!("  model   = {}", model_path.display());
    println!("  repeats = {repeats} (median per arm)");
    println!();

    // The chunked-parallel SSM prefill path only exists on hybrid
    // (transformer+SSM / DeltaNet) models; on anything else the env toggle
    // changes nothing and both arms measure the same path. Skip the sweep and
    // record "off" so the axis reads as tuned.
    if !gguf_is_hybrid(&model_path) {
        println!("  skipped: not a hybrid model");
        if let Err(e) = persist_ssm_prefill_chunked_winner(false) {
            tracing::warn!(error = %e, "failed to persist ssm_prefill_chunked winner (false)");
        }
        return Ok(());
    }

    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    let report = measure_ssm_prefill_chunked(&model_path, &m_cfg, repeats as usize)
        .map_err(|e| anyhow::anyhow!("SSM prefill measurement failed: {e}"))?;

    let fmt = |t: Option<f64>| {
        t.map(|v| format!("{v:.2} tps"))
            .unwrap_or_else(|| "—".to_string())
    };
    println!(
        "  off (sequential prefill) = {}",
        fmt(report.off_prefill_tps)
    );
    println!(
        "  on  (chunked-parallel)   = {}",
        fmt(report.on_prefill_tps)
    );
    if let Some(err) = report.error.as_ref() {
        println!("  note: {err}");
    }
    let winner = report.winner.unwrap_or(false);
    println!();
    println!("  → pick: ssm_prefill_chunked = {winner}");
    if let Err(e) = persist_ssm_prefill_chunked_winner(winner) {
        tracing::warn!(error = %e, "failed to persist ssm_prefill_chunked winner");
    }
    Ok(())
}

// ============================================================
// P16: numeric perf-knob sweep commands.
// ============================================================

/// Parse a comma-separated numeric candidate list (shared by the P16 sweeps).
fn parse_u64_candidates(csv: &str, flag: &str) -> anyhow::Result<Vec<u64>> {
    let v: Vec<u64> = csv
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u64>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| anyhow::anyhow!("invalid {flag} list: {e}"))?;
    if v.is_empty() {
        anyhow::bail!("{flag} produced no values");
    }
    Ok(v)
}

/// Build a `MeasurementConfig` from config + the resolved tune objective.
fn perf_knob_measurement_cfg(
    cfg: &rustllama_config::Config,
) -> anyhow::Result<rustllama_engine::measurement::MeasurementConfig> {
    let k = cfg.inference.resolved_kv_dtype();
    Ok(rustllama_engine::measurement::MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: resolve_optimize_for(cfg),
    })
}

/// Print one numeric perf-knob sweep's candidate table.
fn print_perf_candidates(candidates: &[rustllama_tuner::PerfCandidate], metric_label: &str) {
    let fmt = |t: Option<f64>| {
        t.map(|v| format!("{v:.2} tps"))
            .unwrap_or_else(|| "—".to_string())
    };
    let fmt_j = |t: Option<f64>| {
        t.map(|v| format!("{v:.2} tok/J"))
            .unwrap_or_else(|| "—".to_string())
    };
    println!("  {:>12}  {:>14}  {:>14}", "value", metric_label, "energy");
    for c in candidates {
        println!(
            "  {:>12}  {:>14}  {:>14}",
            c.value,
            fmt(c.tok_s),
            fmt_j(c.tokens_per_joule),
        );
    }
}

/// P16: sweep the CPU parallel-matvec crossover. Persists the winner under
/// `parallel_matvec_crossover`; no measurable winner → nothing persisted (the
/// engine keeps the 256 default, byte-identical).
fn cmd_tune_parallel_matvec_crossover(
    config_path: &std::path::Path,
    model_override: Option<String>,
    candidates_csv: &str,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::measure_parallel_matvec_crossover;
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--perf-knob-repeats must be >= 1");
    }
    let candidates =
        parse_u64_candidates(candidates_csv, "--parallel-matvec-crossover-candidates")?;
    let m_cfg = perf_knob_measurement_cfg(&cfg)?;

    println!("rustllama tune --parallel-matvec-crossover");
    println!("  model      = {}", model_path.display());
    println!("  candidates = {candidates:?}");
    println!("  objective  = {}", m_cfg.optimize_for.as_str());
    println!("  repeats    = {repeats} (median per candidate)");
    println!();

    let report = measure_parallel_matvec_crossover(
        &model_path,
        &m_cfg,
        &candidates,
        repeats as usize,
        prompt_tokens,
        decode_tokens,
    )
    .map_err(|e| anyhow::anyhow!("parallel-matvec-crossover measurement failed: {e}"))?;
    print_perf_candidates(&report.candidates, "decode tps");
    if let Some(err) = report.error.as_ref() {
        println!("  note: {err}");
    }
    println!();
    let default = rustllama_kernels_cpu::PARALLEL_MATVEC_CROSSOVER_DEFAULT as u64;
    match rustllama_tuner::pick_perf_knob(&report.candidates, m_cfg.optimize_for, default) {
        Some(v) => {
            println!("  → pick: parallel_matvec_crossover = {v}");
            if let Err(e) = persist_parallel_matvec_crossover_winner(v as u32) {
                tracing::warn!(error = %e, "failed to persist parallel_matvec_crossover winner");
            }
        }
        None => println!("  → no measurable winner; keeping default {default} (unchanged)"),
    }
    Ok(())
}

/// P16: sweep the GPU-vs-CPU matvec FLOP crossover. Persists the winner under
/// `matvec_min_flops`; no winner → the `0` default (byte-identical).
fn cmd_tune_matvec_min_flops(
    config_path: &std::path::Path,
    model_override: Option<String>,
    candidates_csv: &str,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::measure_matvec_min_flops;
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--perf-knob-repeats must be >= 1");
    }
    let candidates = parse_u64_candidates(candidates_csv, "--matvec-min-flops-candidates")?;
    let m_cfg = perf_knob_measurement_cfg(&cfg)?;

    println!("rustllama tune --matvec-min-flops");
    println!("  model      = {}", model_path.display());
    println!("  candidates = {candidates:?}");
    println!("  objective  = {}", m_cfg.optimize_for.as_str());
    println!("  repeats    = {repeats} (median per candidate)");
    println!();

    let report = measure_matvec_min_flops(
        &model_path,
        &m_cfg,
        &candidates,
        repeats as usize,
        prompt_tokens,
        decode_tokens,
    )
    .map_err(|e| anyhow::anyhow!("matvec-min-flops measurement failed: {e}"))?;
    print_perf_candidates(&report.candidates, "decode tps");
    if let Some(err) = report.error.as_ref() {
        println!("  note: {err}");
    }
    println!();
    // Historical default (accel::MATVEC_MIN_FLOPS_DEFAULT): 0 = no threshold,
    // every matvec GPU-eligible. The CLI doesn't link rustllama-models, so the
    // value is mirrored here (a dead-heat tie-break keeps it → byte-identical).
    let default = 0u64;
    match rustllama_tuner::pick_perf_knob(&report.candidates, m_cfg.optimize_for, default) {
        Some(v) => {
            println!("  → pick: matvec_min_flops = {v}");
            if let Err(e) = persist_matvec_min_flops_winner(v) {
                tracing::warn!(error = %e, "failed to persist matvec_min_flops winner");
            }
        }
        None => println!("  → no measurable winner; keeping default {default} (unchanged)"),
    }
    Ok(())
}

/// P16: sweep the DeltaNet prefill chunk length. Hybrid models only; persists
/// the winner under `ssm_chunk`. No winner / non-hybrid → the 64 default.
fn cmd_tune_ssm_chunk(
    config_path: &std::path::Path,
    model_override: Option<String>,
    candidates_csv: &str,
    prompt_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::measure_ssm_chunk;
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--perf-knob-repeats must be >= 1");
    }
    let candidates = parse_u64_candidates(candidates_csv, "--ssm-chunk-candidates")?;
    let m_cfg = perf_knob_measurement_cfg(&cfg)?;

    println!("rustllama tune --ssm-chunk");
    println!("  model      = {}", model_path.display());
    println!("  candidates = {candidates:?}");
    println!("  objective  = {}", m_cfg.optimize_for.as_str());
    println!("  repeats    = {repeats} (median per candidate)");
    println!();

    // The chunk LENGTH only affects the chunked-parallel SSM (DeltaNet) prefill
    // path, which exists only on hybrid models. SKIP cleanly otherwise (nothing
    // to tune → leave the winner unset → engine keeps the 64 default).
    if !gguf_is_hybrid(&model_path) {
        println!("  skipped: not a hybrid model (ssm_chunk inert)");
        return Ok(());
    }

    let report = measure_ssm_chunk(
        &model_path,
        &m_cfg,
        &candidates,
        repeats as usize,
        prompt_tokens,
    )
    .map_err(|e| anyhow::anyhow!("ssm-chunk measurement failed: {e}"))?;
    print_perf_candidates(&report.candidates, "prefill tps");
    if let Some(err) = report.error.as_ref() {
        println!("  note: {err}");
    }
    println!();
    let default = rustllama_kernels_cpu::delta_net::SSM_CHUNK_DEFAULT as u64;
    match rustllama_tuner::pick_perf_knob(&report.candidates, m_cfg.optimize_for, default) {
        Some(v) => {
            println!("  → pick: ssm_chunk = {v}");
            if let Err(e) = persist_ssm_chunk_winner(v as u32) {
                tracing::warn!(error = %e, "failed to persist ssm_chunk winner");
            }
        }
        None => println!("  → no measurable winner; keeping default {default} (unchanged)"),
    }
    Ok(())
}

/// Sweep `[inference].flash_attention_kv_min` across candidate
/// thresholds. The kernel-dispatch site reads
/// `RUSTLLAMA_FLASH_KV_LEN_MIN`; we set it per candidate and time
/// decode tok/s, picking the host-specific break-even crossover
/// between flash-decode and standard attention. Persists winner
/// under `flash_kv_min`.
fn cmd_tune_flash_kv_min(
    config_path: &std::path::Path,
    model_override: Option<String>,
    candidates_csv: &str,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_flash_kv_min_candidates, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--flash-kv-min-repeats must be >= 1");
    }
    let candidates: Vec<u32> = candidates_csv
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| anyhow::anyhow!("invalid --flash-kv-min-candidates list: {e}"))?;
    if candidates.is_empty() {
        anyhow::bail!("--flash-kv-min-candidates produced no values");
    }

    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    // Decode must exceed the largest candidate or the threshold
    // doesn't actually affect dispatch (we'd measure the same path
    // for every candidate). Bump it to 2× the largest candidate.
    let largest = *candidates.iter().max().unwrap_or(&256);
    let decode_tokens = decode_tokens.max(largest * 2);
    let ctx_size =
        (prompt_tokens as usize + decode_tokens as usize + 8).max(cfg.inference.ctx_size as usize);

    println!("rustllama tune --flash-kv-min");
    println!("  model         = {}", model_path.display());
    println!(
        "  candidates    = {}",
        candidates
            .iter()
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("  ctx_size      = {ctx_size}");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens} (clamped to 2× largest candidate)");
    println!("  repeats       = {repeats} (median per candidate)");
    println!();

    let report = measure_flash_kv_min_candidates(
        &model_path,
        &candidates,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )?;
    println!("  model loaded in {:.1} ms", report.load_ms);
    println!();
    println!(
        "  {:>6}  {:>9}  {:>11}  {:>11}  notes",
        "kv_min", "warmup", "median tps", "p100 tps"
    );
    for c in &report.candidates {
        match (c.median_tps, c.max_tps, c.error.as_ref()) {
            (Some(med), Some(max), _) => {
                let star = if report.winner == Some(c.kv_min) && med >= report.winner_tps {
                    "  ★ best"
                } else {
                    ""
                };
                println!(
                    "  {:>6}  {:>7.0} ms  {med:>7.2} tps  {max:>7.2} tps {star}",
                    c.kv_min, c.warmup_ms,
                );
            }
            (_, _, Some(err)) => println!(
                "  {:>6}  {:>7.0} ms  {:>11}  {:>11}  {err}",
                c.kv_min, c.warmup_ms, "—", "—"
            ),
            _ => {}
        }
    }
    println!();
    match report.winner {
        Some(v) => {
            println!(
                "  → measured winner: flash_kv_min = {v} at {:.2} tok/s median",
                report.winner_tps
            );
            if let Err(e) = persist_flash_kv_min_winner(v) {
                tracing::warn!(error = %e, "failed to persist flash_kv_min winner");
            }
        }
        None => println!("  → no candidate completed; falling back to config value"),
    }
    Ok(())
}

/// Sweep `[inference].prefix_cache_max_snapshots` across pool
/// depths. Persists winner under `prefix_cache_max_snapshots`.
fn cmd_tune_prefix_snapshots(
    config_path: &std::path::Path,
    model_override: Option<String>,
    candidates_csv: &str,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_prefix_snapshots_candidates, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--prefix-snapshots-repeats must be >= 1");
    }
    let candidates: Vec<u32> = candidates_csv
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| anyhow::anyhow!("invalid --prefix-snapshots-candidates list: {e}"))?;
    if candidates.is_empty() {
        anyhow::bail!("--prefix-snapshots-candidates produced no values");
    }

    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    let ctx_size =
        (prompt_tokens as usize + decode_tokens as usize + 8).max(cfg.inference.ctx_size as usize);

    println!("rustllama tune --prefix-snapshots");
    println!("  model         = {}", model_path.display());
    println!(
        "  candidates    = {}",
        candidates
            .iter()
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("  ctx_size      = {ctx_size}");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per candidate)");
    println!();

    let report = measure_prefix_snapshots_candidates(
        &model_path,
        &candidates,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )?;
    println!("  model loaded in {:.1} ms", report.load_ms);
    println!();
    println!(
        "  {:>5}  {:>9}  {:>11}  {:>11}  notes",
        "depth", "warmup", "median tps", "p100 tps"
    );
    for c in &report.candidates {
        match (c.median_tps, c.max_tps, c.error.as_ref()) {
            (Some(med), Some(max), _) => {
                let star = if report.winner == Some(c.max_snapshots) && med >= report.winner_tps {
                    "  ★ best"
                } else {
                    ""
                };
                println!(
                    "  {:>5}  {:>7.0} ms  {med:>7.2} tps  {max:>7.2} tps {star}",
                    c.max_snapshots, c.warmup_ms,
                );
            }
            (_, _, Some(err)) => println!(
                "  {:>5}  {:>7.0} ms  {:>11}  {:>11}  {err}",
                c.max_snapshots, c.warmup_ms, "—", "—"
            ),
            _ => {}
        }
    }
    println!();
    match report.winner {
        Some(v) => {
            println!(
                "  → measured winner: prefix_cache_max_snapshots = {v} at {:.2} tok/s median",
                report.winner_tps
            );
            if let Err(e) = persist_prefix_snapshots_winner(v) {
                tracing::warn!(error = %e, "failed to persist prefix_snapshots winner");
            }
        }
        None => println!("  → no candidate completed; falling back to config value"),
    }
    Ok(())
}

/// Sweep `KV_TILE` for the SYCL flash-attn-v3 decode kernel. The
/// kernel reads `RUSTLLAMA_FLASH_V3_KV_TILE` at dispatch time; we
/// set it per candidate, time decode tok/s, and persist the winner
/// to the tuner cache. Only meaningful on real-SYCL builds; on
/// mock-feature builds every candidate measures the same CPU code
/// path.
fn cmd_tune_flash_v3_kv_tile(
    config_path: &std::path::Path,
    model_override: Option<String>,
    candidates_csv: &str,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_flash_v3_kv_tile_candidates, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--flash-v3-kv-tile-repeats must be >= 1");
    }
    let candidates: Vec<u32> = candidates_csv
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| anyhow::anyhow!("invalid --flash-v3-kv-tile-candidates list: {e}"))?;
    if candidates.is_empty() {
        anyhow::bail!("--flash-v3-kv-tile-candidates produced no values");
    }
    for c in &candidates {
        if !matches!(c, 16 | 32 | 64) {
            tracing::warn!(
                candidate = c,
                "KV_TILE candidate outside the kernel's supported set {{16, 32, 64}}; \
                 the kernel will fall back to 32 for this value"
            );
        }
    }

    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    let ctx_size =
        (prompt_tokens as usize + decode_tokens as usize + 8).max(cfg.inference.ctx_size as usize);

    println!("rustllama tune --flash-v3-kv-tile");
    println!("  model         = {}", model_path.display());
    println!(
        "  candidates    = {}",
        candidates
            .iter()
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("  ctx_size      = {ctx_size}");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per candidate)");
    println!();

    let report = measure_flash_v3_kv_tile_candidates(
        &model_path,
        &candidates,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )?;
    println!("  model loaded in {:.1} ms", report.load_ms);
    println!();
    println!(
        "  {:>5}  {:>9}  {:>11}  {:>11}  notes",
        "tile", "warmup", "median tps", "p100 tps"
    );
    for c in &report.candidates {
        match (c.median_tps, c.max_tps, c.error.as_ref()) {
            (Some(med), Some(max), _) => {
                let star = if report.winner == Some(c.kv_tile) && med >= report.winner_tps {
                    "  ★ best"
                } else {
                    ""
                };
                println!(
                    "  {:>5}  {:>7.0} ms  {med:>7.2} tps  {max:>7.2} tps {star}",
                    c.kv_tile, c.warmup_ms,
                );
            }
            (_, _, Some(err)) => println!(
                "  {:>5}  {:>7.0} ms  {:>11}  {:>11}  {err}",
                c.kv_tile, c.warmup_ms, "—", "—"
            ),
            _ => {}
        }
    }
    println!();
    match report.winner {
        Some(v) => {
            println!(
                "  → measured winner: flash_v3_kv_tile = {v} at {:.2} tok/s median",
                report.winner_tps
            );
            if let Err(e) = persist_flash_v3_kv_tile_winner(v) {
                tracing::warn!(error = %e, "failed to persist flash_v3_kv_tile winner");
            }
        }
        None => println!("  → no candidate completed; falling back to kernel default (32)"),
    }

    // P19: ADAPTIVE per-kv_len-bucket sweep. The sweep above measured the
    // configured (mid) context; re-run the SAME bench at a SHORT and a LONG
    // context so the dispatch (`accel::fa_v3_tile_for`) can pick the best
    // KV_TILE per kv_len bucket (the kernel's crossover points are <512 /
    // 512..4096 / >=4096). Each is one more `measure_flash_v3_kv_tile_candidates`
    // run — the FA-v3 tok/s bench — at the bucket's representative context.
    let mid_win = report.winner.unwrap_or(32);
    let sweep_at = |ptoks: u32| -> Option<u32> {
        let ctx =
            (ptoks as usize + decode_tokens as usize + 8).max(cfg.inference.ctx_size as usize);
        match measure_flash_v3_kv_tile_candidates(
            &model_path,
            &candidates,
            ctx,
            ptoks,
            decode_tokens,
            repeats,
            &m_cfg,
        ) {
            Ok(r) => r.winner,
            Err(e) => {
                tracing::warn!(error = %e, prompt = ptoks, "flash-v3 bucket sweep failed");
                None
            }
        }
    };
    println!();
    println!("  adaptive per-kv_len-bucket sweep (short=64, long=4096 prompt tokens)…");
    let short_win = sweep_at(64).unwrap_or(mid_win);
    let long_win = sweep_at(4096).unwrap_or(mid_win);
    println!(
        "  → adaptive winners: short(<512)={short_win}  mid(512..4096)={mid_win}  long(>=4096)={long_win}"
    );
    if let Err(e) = persist_flash_v3_kv_tile_by_bucket([short_win, mid_win, long_win]) {
        tracing::warn!(error = %e, "failed to persist flash_v3_kv_tile_by_bucket");
    }
    Ok(())
}

/// P19: criterion-free FlashAttention bench. Reports PREFILL tok/s +
/// FLASH-DECODE tok/s for the FA-v3 and FA-v2 generations (reuses
/// `measurement.rs` timing — no criterion). A reporting aid for the FA-v3
/// KV-tile stage; persists nothing.
fn cmd_tune_flash_bench(
    config_path: &std::path::Path,
    model_override: Option<String>,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_flash_attn_bench, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--flash-v3-kv-tile-repeats must be >= 1");
    }
    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    println!("rustllama tune --flash-bench");
    println!("  model         = {}", model_path.display());
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per cell)");
    println!();

    let report = measure_flash_attn_bench(
        &model_path,
        prompt_tokens,
        decode_tokens,
        repeats as usize,
        &m_cfg,
    )
    .map_err(|e| anyhow::anyhow!("flash bench failed: {e}"))?;

    let fmt = |v: Option<f64>| match v {
        Some(t) => format!("{t:>8.2} tps"),
        None => format!("{:>8}", "n/a"),
    };
    println!("  {:>5}  {:>12}  {:>14}", "gen", "prefill", "flash-decode");
    println!(
        "  {:>5}  {:>12}  {:>14}",
        "v3",
        fmt(report.v3_prefill_tps),
        fmt(report.v3_decode_tps)
    );
    println!(
        "  {:>5}  {:>12}  {:>14}",
        "v2",
        fmt(report.v2_prefill_tps),
        fmt(report.v2_decode_tps)
    );
    if let Some(e) = report.error.as_ref() {
        println!();
        println!("  note: {e}");
    }
    Ok(())
}

/// Sweep `[inference].kv_page_size` across candidate token-counts-
/// per-page. Reloads the engine per candidate; only meaningful when
/// `kv_cache_layout = "paged"`. Persists winner under `kv_page_size`.
fn cmd_tune_kv_page_size(
    config_path: &std::path::Path,
    model_override: Option<String>,
    candidates_csv: &str,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_kv_page_size_candidates, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--kv-page-size-repeats must be >= 1");
    }
    if cfg.inference.kv_cache_layout != "paged" {
        tracing::warn!(
            layout = %cfg.inference.kv_cache_layout,
            "kv_page_size sweep is a no-op on non-paged layouts \
             (all candidates measure the same path)"
        );
    }
    let candidates: Vec<u32> = candidates_csv
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| anyhow::anyhow!("invalid --kv-page-size-candidates list: {e}"))?;
    if candidates.is_empty() {
        anyhow::bail!("--kv-page-size-candidates produced no values");
    }

    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    let ctx_size =
        (prompt_tokens as usize + decode_tokens as usize + 8).max(cfg.inference.ctx_size as usize);

    println!("rustllama tune --kv-page-size");
    println!("  model         = {}", model_path.display());
    println!("  layout        = {}", cfg.inference.kv_cache_layout);
    println!(
        "  candidates    = {}",
        candidates
            .iter()
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("  ctx_size      = {ctx_size}");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per candidate)");
    println!();

    let report = measure_kv_page_size_candidates(
        &model_path,
        &candidates,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )?;
    println!("  total load time {:.1} ms", report.total_load_ms);
    println!();
    println!(
        "  {:>5}  {:>9}  {:>11}  {:>11}  notes",
        "page", "warmup", "median tps", "p100 tps"
    );
    for c in &report.candidates {
        match (c.median_tps, c.max_tps, c.error.as_ref()) {
            (Some(med), Some(max), _) => {
                let star = if report.winner == Some(c.page_size) && med >= report.winner_tps {
                    "  ★ best"
                } else {
                    ""
                };
                println!(
                    "  {:>5}  {:>7.0} ms  {med:>7.2} tps  {max:>7.2} tps {star}",
                    c.page_size, c.warmup_ms,
                );
            }
            (_, _, Some(err)) => println!(
                "  {:>5}  {:>7.0} ms  {:>11}  {:>11}  {err}",
                c.page_size, c.warmup_ms, "—", "—"
            ),
            _ => {}
        }
    }
    println!();
    match report.winner {
        Some(v) => {
            println!(
                "  → measured winner: kv_page_size = {v} at {:.2} tok/s median",
                report.winner_tps
            );
            if let Err(e) = persist_kv_page_size_winner(v) {
                tracing::warn!(error = %e, "failed to persist kv_page_size winner");
            }
        }
        None => println!("  → no candidate completed; falling back to config value"),
    }
    Ok(())
}

/// Sweep `[inference].kv_cache_layout` ("contiguous" vs "paged"),
/// pick the value that maximizes decode tok/s. Reloads per candidate.
/// Persists winner under `kv_cache_layout`.
fn cmd_tune_kv_layout(
    config_path: &std::path::Path,
    model_override: Option<String>,
    candidates_csv: &str,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_kv_layout_candidates, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    let candidates: Vec<String> = candidates_csv
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if candidates.is_empty() {
        anyhow::bail!("--kv-layout-candidates produced an empty list");
    }
    if repeats == 0 {
        anyhow::bail!("--kv-layout-repeats must be >= 1");
    }

    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        // Overridden per candidate by the measurement loop.
        kv_cache_layout: candidates[0].clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    let ctx_size =
        (prompt_tokens as usize + decode_tokens as usize + 8).max(cfg.inference.ctx_size as usize);

    println!("rustllama tune --kv-layout");
    println!("  model         = {}", model_path.display());
    println!("  candidates    = {}", candidates.join(", "));
    println!("  ctx_size      = {ctx_size}");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per candidate)");
    println!();

    let report = measure_kv_layout_candidates(
        &model_path,
        &candidates,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )?;
    println!("  total load time {:.1} ms", report.total_load_ms);
    println!();
    println!(
        "  {:>10}  {:>9}  {:>11}  {:>11}  notes",
        "layout", "warmup", "median tps", "p100 tps"
    );
    for c in &report.candidates {
        let name = c.kv_cache_layout.as_str();
        match (c.median_tps, c.max_tps, c.error.as_ref()) {
            (Some(med), Some(max), _) => {
                let star = if report.winner.as_deref() == Some(name) && med >= report.winner_tps {
                    "  ★ best"
                } else if c.abandoned {
                    "  (warmup under half the best — repeats skipped)"
                } else {
                    ""
                };
                println!(
                    "  {name:>10}  {:>7.0} ms  {med:>7.2} tps  {max:>7.2} tps {star}",
                    c.warmup_ms,
                );
            }
            (_, _, Some(err)) => {
                println!(
                    "  {name:>10}  {:>7.0} ms  {:>11}  {:>11}  {err}",
                    c.warmup_ms, "—", "—"
                );
            }
            _ => {}
        }
    }
    println!();
    match &report.winner {
        Some(layout) => {
            println!(
                "  → measured winner: kv_cache_layout = {layout} at {:.2} tok/s median",
                report.winner_tps
            );
            if let Err(e) = persist_kv_cache_layout_winner(layout) {
                tracing::warn!(error = %e, "failed to persist kv_cache_layout winner");
            }
        }
        None => println!("  → no candidate completed; falling back to config value"),
    }
    Ok(())
}

/// P9 `tune --batching` A/B: measure single-stream prefill+decode tok/s on the
/// continuous-batching `PagedBatchEngine` vs the contiguous `ContiguousEngine`, print
/// the comparison, and persist the faster-for-single-stream engine under
/// `batching_engine`. The serve path reads this (when `[server].fused_decode`
/// is unset + `[tuning].auto_apply_batching`) to decide whether default-on
/// continuous batching is safe for the single user on this (system, model).
fn cmd_tune_batching(
    config_path: &std::path::Path,
    model_override: Option<String>,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_batching_candidates, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--repeats must be >= 1");
    }
    // Paged requires F32 KV today; the A/B measures both engines at F32 so the
    // comparison is apples-to-apples (the paged engine builds its own F32 pool).
    let m_cfg = MeasurementConfig {
        kv_dtype: rustllama_engine::KvDtype::F32,
        kv_cache_layout: "contiguous".to_string(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    let ctx_size =
        (prompt_tokens as usize + decode_tokens as usize + 8).max(cfg.inference.ctx_size as usize);

    println!("rustllama tune --batching");
    println!("  model         = {}", model_path.display());
    println!("  ctx_size      = {ctx_size}");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per engine)");
    println!("  metric        = single-stream effective tok/s (prefill + decode)");
    println!();

    let report = measure_batching_candidates(
        &model_path,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )?;
    println!("  total load time {:.1} ms", report.total_load_ms);
    println!();
    println!(
        "  {:>12}  {:>9}  {:>11}  {:>11}  notes",
        "engine", "warmup", "median tps", "p100 tps"
    );
    for c in &report.candidates {
        let name = c.engine.as_str();
        match (c.median_tps, c.max_tps, c.error.as_ref()) {
            (Some(med), Some(max), _) => {
                let star = if report.winner.as_deref() == Some(name) {
                    "  ★ winner"
                } else {
                    ""
                };
                println!(
                    "  {name:>12}  {:>7.0} ms  {med:>7.2} tps  {max:>7.2} tps {star}",
                    c.warmup_ms,
                );
            }
            (_, _, Some(err)) => {
                println!(
                    "  {name:>12}  {:>7.0} ms  {:>11}  {:>11}  {err}",
                    c.warmup_ms, "—", "—"
                );
            }
            _ => {}
        }
    }
    println!();
    if let (Some(p), Some(c)) = (report.paged_tps, report.contiguous_tps) {
        let ratio = if c > 0.0 { p / c } else { 0.0 };
        println!(
            "  single-stream paged/contiguous ratio = {ratio:.3} \
             (paged {p:.2} vs contiguous {c:.2} tok/s)"
        );
    }
    match &report.winner {
        Some(engine) => {
            println!(
                "  → single-stream winner: {engine} \
                 (serve uses {} by default on this system+model)",
                if engine == "paged" {
                    "continuous batching"
                } else {
                    "the contiguous engine"
                }
            );
            if let Err(e) = persist_batching_winner(engine) {
                tracing::warn!(error = %e, "failed to persist batching winner");
            }
        }
        None => {
            println!("  → neither engine completed a run; leaving the batching default (paged)")
        }
    }
    Ok(())
}

/// Comprehensive autotune: chain every sweep in coordinate-descent
/// order, feeding each stage's winner into the next stage's
/// measurement config. Persists all winners to the cache.
///
/// Order: kernel LWS → kv_dtype → flash_attention → kv_cache_layout
/// → placement (measured) → batch_size → threads. The first stage is
/// the existing per-shape kernel LWS sweep; the rest are the new
/// engine-level sweeps. Stages that depend on a prior winner (e.g.
/// placement uses the chosen kv_dtype + flash setting) consult the
/// cache between phases rather than re-passing values through call
/// arguments.
/// Run one `tune --<stage>` as an isolated subprocess of this binary.
///
/// The autotuner reloads the model many times per `tune --all` run,
/// and on this SYCL stack the cumulative USM / stream state across
/// ~16 in-process reloads faults the driver (0xC0000005) mid-sweep —
/// a hard access violation that `catch_unwind` cannot contain and that
/// would otherwise abort the whole `tune --all` process, losing every
/// later stage AND making the mandatory first-load autotune report a
/// failure (even though the earlier stages' winners persisted). Running
/// the crash-prone model-reloading stages as fresh child processes —
/// mirroring `doctor --sycl-parity`, which subprocesses each probe so a
/// DEVICE_LOST only kills its child — resets that per-process state to
/// zero, so each stage loads into a clean driver. Every model-reloading
/// stage of `tune --all` (1b/per-device-perf, 2/kv_dtype, 3/flash,
/// 4/kv_layout, 5/placement, 6/batch_size, and 7–10) goes through here;
/// only Stage 1 (the pure SYCL kernel-LWS shape sweep, which loads no
/// full model) stays in-process, so the parent performs ZERO model
/// loads and can never reach the fault threshold.
///
/// `extra_args` are the stage's candidate + prompt/decode-token + repeats
/// flags, forwarded verbatim so a user's `tune --all` sizing overrides
/// (`--kv-dtype-candidates`, `--batch-candidates`, `--prompt-tokens`, …)
/// reach the child rather than being silently dropped. The child's own
/// `--<stage>` dispatch parses them exactly as a standalone single-stage
/// invocation would, so behavior matches the former in-process call.
/// Stages 7–10 pass no extra args (their subcommands use the same
/// quick-by-default sizing, escalated together by `--thorough`).
///
/// Each stage subcommand persists its own winner to the shared
/// tuner-cache TOML, so a child that succeeds contributes exactly what
/// the in-process call would; a child that crashes is logged and the
/// parent moves on. The child inherits the parent's env (keep_quant_raw
/// etc.) and never passes `--force`/`--clear` — the parent already
/// cleared the cache once at the top of the sweep, and each child only
/// adds its key (so an earlier stage's winner is never wiped mid-run).
fn run_tune_stage_subprocess(
    config_path: &std::path::Path,
    model: &Option<String>,
    stage_flag: &str,
    thorough: bool,
    stage_label: &str,
    extra_args: &[String],
) -> anyhow::Result<()> {
    let exe = std::env::current_exe()
        .map_err(|e| anyhow::anyhow!("cannot resolve current exe for tune subprocess: {e}"))?;
    let mut cmd = std::process::Command::new(exe);
    // `--config` is a global arg; forward the parent's resolved path so
    // the child keys the same cache + honors the same config overrides.
    cmd.arg("--config").arg(config_path);
    cmd.arg("tune").arg(stage_flag);
    if let Some(m) = model {
        cmd.arg("--model").arg(m);
    }
    if thorough {
        cmd.arg("--thorough");
    }
    // Stage-specific candidate/sizing flags (empty for stages 7–10).
    for a in extra_args {
        cmd.arg(a);
    }
    // Mark the stage (and anything it spawns — the q4k-direct stage measures through
    // `model bench` subprocesses) as part of this sweep, so a measurement subprocess
    // never auto-tunes the still-untuned model into a nested `tune --all`.
    cmd.env(rustllama_server::TUNE_CHILD_ENV, "1");
    // Hard wall-clock BACKSTOP for a truly WEDGED stage — a forward that never
    // returns (the spec-strategy stage 9b's historical failure under speculation) —
    // which would block `.status()` FOREVER and stall the whole `tune --all`. This is
    // ONLY for the infinite-hang case: the per-stage measurements now bound their own
    // SLOW-but-progressing candidates themselves (e.g. `bench_spec_stream`'s timeout
    // scales with the measured decode speed of THIS model+config), so a legit slow
    // sweep on a big / CPU-placed / `--thorough` model stays under budget rather than
    // being false-killed. The budget is AWARE of the tuning adjustments it can see:
    // `--thorough` (more candidates + repeats) widens it. Overridable via
    // `RUSTLLAMA_TUNE_STAGE_TIMEOUT_SECS` (0 = no limit, the old unbounded behavior) —
    // raise it for an unusually slow setup; the kill message names the env var.
    let budget_secs = std::env::var("RUSTLLAMA_TUNE_STAGE_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(if thorough { 3600 } else { 1800 });
    let mut child = cmd
        .spawn()
        .map_err(|e| anyhow::anyhow!("failed to spawn `tune {stage_flag}` subprocess: {e}"))?;
    let deadline = (budget_secs > 0)
        .then(|| std::time::Instant::now() + std::time::Duration::from_secs(budget_secs));
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if let Some(d) = deadline {
                    if std::time::Instant::now() > d {
                        let _ = child.kill();
                        let _ = child.wait();
                        anyhow::bail!(
                            "`tune {stage_label}` subprocess exceeded the {budget_secs}s budget — \
                             killed (likely wedged); continuing with the remaining stages \
                             (raise/disable via RUSTLLAMA_TUNE_STAGE_TIMEOUT_SECS)"
                        );
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
            Err(e) => {
                let _ = child.kill();
                anyhow::bail!("failed waiting on `tune {stage_flag}` subprocess: {e}");
            }
        }
    };
    if status.success() {
        Ok(())
    } else {
        // A crashed child (access violation, DEVICE_LOST) surfaces here
        // as a non-success status; the caller logs and continues so the
        // remaining stages still run.
        anyhow::bail!("`tune {stage_label}` subprocess exited with {status}")
    }
}

/// The full kv-dtype sweep grid. This is the `--kv-dtype-candidates` arg
/// default (single source of truth — the arg references this const), and the
/// sentinel `cmd_tune_all` compares against to detect "user did not override".
pub const KV_DTYPE_FULL_GRID: &str =
    "f32,f16,bf16,q8_0,q4_0,tq1,tq2,tq4,tq8,nvfp4,mxfp4,mxfp6,mxfp8";
/// B3: the trimmed quick-mode kv-dtype grid — f32 + the two common coherent
/// quants (the realistic winners). The exotic tq*/nvfp4/mxfp* quants (rare
/// winners, always lossy) are swept only under `--thorough`. Trimming the quick
/// first-load sweep from 13 to 4 candidates removes ~9 full model reloads.
const KV_DTYPE_QUICK_GRID: &str = "f32,f16,q8_0,q4_0";

#[allow(clippy::too_many_arguments)]
fn cmd_tune_all(
    config_path: &std::path::Path,
    device_spec: Option<String>,
    model_override: Option<String>,
    thorough: bool,
    clear: bool,
    vram_mb: u64,
    vram_headroom_mb: u64,
    placement_ctx: Option<u32>,
    measure_prompt_tokens: u32,
    measure_decode_tokens: u32,
    measure_repeats: u32,
    batch_candidates: &str,
    // The batch-size stage (6) now runs as a subprocess; its prefill prompt
    // length is derived by the child from `--thorough` (there is no
    // `--batch-prompt-tokens` flag to forward), so this caller-supplied
    // sizing is no longer consumed here. Kept for call-site stability;
    // prefixed to mark unused.
    _batch_prompt_tokens: u32,
    batch_repeats: u32,
    // Threads stage (7) now runs as a subprocess with its own quick-by-default
    // sizing, so these caller-supplied sizings are no longer consumed here.
    // Kept in the signature for call-site stability; prefixed to mark unused.
    _threads_candidates: &str,
    _threads_decode_tokens: u32,
    _threads_repeats: u32,
    kv_dtype_candidates: &str,
    kv_dtype_prompt_tokens: u32,
    kv_dtype_decode_tokens: u32,
    kv_dtype_repeats: u32,
    flash_prompt_tokens: u32,
    flash_decode_tokens: u32,
    flash_repeats: u32,
    kv_layout_candidates: &str,
    kv_layout_prompt_tokens: u32,
    kv_layout_decode_tokens: u32,
    kv_layout_repeats: u32,
    skip_cached: bool,
    force: bool,
) -> anyhow::Result<()> {
    println!("rustllama tune --all");
    println!("  mode = {}", if thorough { "thorough" } else { "quick" });
    if skip_cached {
        println!("  skip-cached = on (stages with a persisted winner will be skipped)");
    }
    if force {
        println!("  force       = on (cache will be invalidated; every stage re-runs)");
    }
    println!();

    // Resolve the cache KEY (whole-system fingerprint) + cache dir so the
    // skip-cached path can peek at which stages already have winners. The key
    // resolves on SYCL / CUDA / CPU hosts alike, so the snapshot + force-wipe
    // target the same cache file the engine + per-stage persistence use.
    // (`--device` / `device_spec` is still forwarded to the Stage-1 kernel-LWS
    // sweep, which needs a concrete SYCL device index.)
    let cache_dir = rustllama_tuner::default_cache_dir();
    let cache_key = rustllama_tuner::system_fingerprint();

    // `--force` invalidates the cache before stage 1 runs.
    // Stage 1 (`cmd_tune`) also honors the `clear` arg by deleting
    // its own cache file, so passing `clear=true` from here would
    // double-wipe — we do the wipe explicitly here so any later
    // stage that loads the cache sees the empty state too.
    if force {
        if let Some(dir) = cache_dir.as_ref() {
            let path = rustllama_tuner::cache_path_for(dir, &cache_key);
            if path.exists() {
                if let Err(e) = std::fs::remove_file(&path) {
                    tracing::warn!(error = %e, path = %path.display(),
                        "force: failed to delete cache file; continuing anyway");
                } else {
                    println!("force: cleared {}", path.display());
                }
            }
        }
    }

    // Snapshot the cache *after* a potential force-wipe so the
    // skip checks below see the post-wipe state.
    let cached: Option<rustllama_tuner::TuningResult> = if skip_cached && !force {
        cache_dir
            .as_ref()
            .and_then(|dir| rustllama_tuner::load_cache(dir, &cache_key).ok().flatten())
    } else {
        None
    };

    // Placement is PER-MODEL (keyed by the model's file stem), so it must
    // only be treated as "already cached" when the cache holds an entry for
    // THIS model — not merely for some other model. The previous
    // `!placement.is_empty()` skipped Stage 5 for any never-tuned model, so
    // its placement was never persisted and `is_untuned` stayed true forever
    // (re-running first-load tuning on every load). Derive the stem from
    // `--model` (a `.gguf` path in the first-load-autotune subprocess) or the
    // config's `[model].path`. (NB: placement is a per-DEVICE property today;
    // a whole-system fingerprint is the planned evolution — see the mixed
    // multi-GPU/CPU case — but the per-model keying is correct either way.)
    // Derive the per-model cache key from the RESOLVED model path, so a hub
    // ref / cached id and the on-disk path it resolves to yield the same stem
    // (the subprocess stages resolve `--model` the same way).
    let tune_model_path: Option<std::path::PathBuf> = {
        let cfg = rustllama_config::load(config_path).unwrap_or_default();
        effective_model_path(model_override.clone(), &cfg, config_path).ok()
    };
    let tune_model_key: Option<String> = tune_model_path
        .as_ref()
        .map(|p| rustllama_tuner::model_key(p));
    // The winners THIS model banked itself: the "already tuned" probe for the
    // per-model stages. A value another model's tune left system-wide is not
    // this model's, so it must not skip the stage.
    let own: Option<&rustllama_tuner::ModelWinners> =
        match (cached.as_ref(), tune_model_key.as_ref()) {
            (Some(t), Some(k)) => t.model_winners.get(k),
            _ => None,
        };
    let has_kernels = cached
        .as_ref()
        .map(|t| !t.kernels.is_empty())
        .unwrap_or(false);
    let has_kv_dtype = own.is_some_and(|w| w.kv_dtype.is_some());
    let has_flash = own.is_some_and(|w| w.flash_attention.is_some());
    let has_kv_layout = own.is_some_and(|w| w.kv_cache_layout.is_some());
    // P9: single-stream batching A/B winner (`"paged"` / `"contiguous"`).
    let has_batching = own.is_some_and(|w| w.batching_engine.is_some());
    // Cheap GGUF capability peek (metadata only, no weights) so the sweep can
    // skip the stages a model CANNOT use — otherwise each such stage spawns a
    // subprocess that loads the WHOLE model just to self-skip (a full 27B load
    // wasted per no-op stage: the Ternary-Bonsai-2-27B first load wasted one on
    // moe-vram-margin AND one on MTP). Resolve the same model path the stage
    // subprocesses will. A failed peek (`None`) ⇒ don't gate (run every stage),
    // the safe fallback. Each gate's non-capable path persists nothing that
    // `is_untuned` (placement-keyed) reads, so a skip never re-triggers tuning.
    let model_caps: Option<(bool, bool, bool, bool)> = {
        let cfg = rustllama_config::load(config_path).unwrap_or_default();
        effective_model_path(model_override.clone(), &cfg, config_path)
            .ok()
            .map(|p| {
                (
                    gguf_is_moe(&p),
                    gguf_has_ssm(&p),
                    gguf_supports_mtp(&p),
                    gguf_is_seq_model(&p),
                )
            })
    };
    let cap_moe = model_caps.map_or(true, |c| c.0);
    let cap_ssm = model_caps.map_or(true, |c| c.1);
    let cap_mtp = model_caps.map_or(true, |c| c.2);
    // A per-layer SeqModel: the model stages below whose knob its forward does not read
    // are skipped (see `gguf_is_seq_model`); kernel verdicts, per-device perf,
    // placement, threads, decision calibration and the host matvec crossovers still run.
    let cap_seq = model_caps.is_some_and(|c| c.3);
    const SEQ_SKIP: &str =
        "(skipped: per-layer forward (gen_arch SeqModel) — it does not read this stage's knob)";
    // The device-block A/Bs of Stage 1d..1e-g measure CUDA (1e-c..1e-g) or CUDA / SYCL (1d,
    // 1e) paths. Where no such GPU enumerates (a Mac: Metal's blocks are verdict rules) each
    // spawned a subprocess only to report "not measured"; skipped here instead. The parent
    // already enumerated both backends for the system fingerprint.
    let cuda_gpu = rustllama_kernels_cuda::device_count() > 0;
    let cuda_or_sycl_gpu = cuda_gpu || rustllama_kernels_sycl::device_count().is_ok_and(|n| n > 0);
    const NO_CUDA_SKIP: &str = "(skipped: no NVIDIA GPU — this A/B measures a CUDA path)";
    const NO_DEV_SKIP: &str =
        "(skipped: no CUDA or SYCL GPU — this A/B measures their device blocks)";
    let has_placement = match (cached.as_ref(), tune_model_key.as_ref()) {
        (Some(t), Some(k)) => t.placement.contains_key(k),
        _ => false,
    };
    // Per-model MoE VRAM margin (Stage 5b). Like placement, keyed by model stem.
    let has_moe_vram_margin = match (cached.as_ref(), tune_model_key.as_ref()) {
        (Some(t), Some(k)) => t.moe_vram_margin.contains_key(k),
        _ => false,
    };
    let has_cacheblend = match (cached.as_ref(), tune_model_key.as_ref()) {
        (Some(t), Some(k)) => t.cacheblend_recompute_ratio.contains_key(k),
        _ => false,
    };
    let has_batch_size = own.is_some_and(|w| w.batch_size.is_some());
    let has_decision_calibration = cached
        .as_ref()
        .map(|t| !t.decision_calibration.is_empty())
        .unwrap_or(false);
    // Phase 3: per-device (GPU + CPU tier) measured decode tok/s. Feeds the
    // Phase 5 heat placement planner, which requires MEASURED perf.
    // Cached only where it holds the ACTIVE GPU's own key: a Mac had banked its Metal
    // decode under a phantom SYCL key, and the stage, skipped on any entry, never
    // measured the Metal tier the planner looks up.
    let has_per_device_perf = cached
        .as_ref()
        .map(|t| {
            !t.per_device_perf.is_empty()
                && rustllama_engine::measurement::active_gpu_slug()
                    .is_none_or(|(slug, _)| t.per_device_perf.contains_key(&slug))
        })
        .unwrap_or(false);
    let has_multi_gpu = own.is_some_and(|w| w.multi_gpu_mode.is_some());
    // Kernel verdicts are cached ONLY if present AND stamped by the
    // CURRENT build — a different build may have changed the kernels (e.g.
    // a Blackwell GEMM fix), so re-validate on a build change. This is
    // the self-heal that auto-refreshes verdicts after an upgrade without
    // the user clearing any cache. T4: compare the kernel-source BUILD ID
    // (`{version}+{sycl}+{cuda}+{mlx}` kernel-source hashes), not just the
    // crate version, so an intra-version kernel edit also re-validates. An
    // old cache (serde-default `""`) never matches ⇒ re-validate (safe).
    let build_id = rustllama_tuner::kernel_build_id();
    let has_kernel_verdicts = cached
        .as_ref()
        .map(|t| !t.kernel_verdicts.is_empty() && t.kernel_build_id == build_id)
        .unwrap_or(false);
    // #2 device-attn PERF verdict — build-stamped like the kernel verdicts
    // (a new build may change the block's cost), keyed by its own name so it's
    // independent of the parity verdicts. `Some(false)` (measured no-win) still
    // counts as decided, so use `contains_key`.
    // A host runs exactly one backend's A/B — the CUDA #2 block, the Feature-1a
    // SYCL block, or the Feature-1c MLX block — persisting its own (disjoint)
    // key, so ANY of the three keys present means dev-attn is decided for this
    // host.
    let has_dev_attn = cached
        .as_ref()
        .map(|t| {
            (t.kernel_verdicts
                .contains_key(rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK)
                || t.kernel_verdicts
                    .contains_key(rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_SYCL)
                || t.kernel_verdicts
                    .contains_key(rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_MLX))
                && t.kernel_build_id == build_id
        })
        .unwrap_or(false);
    // Device-resident PREFILL perf verdict — build-stamped like dev-attn, its own
    // (CUDA-only) key. `Some(false)` (measured no-win) still counts as decided, so
    // use `contains_key`.
    let has_dev_prefill = cached
        .as_ref()
        .map(|t| {
            (t.kernel_verdicts
                .contains_key(rustllama_tuner::VERDICT_PREFILL_DEV_RESIDENT_BLOCK)
                || t.kernel_verdicts
                    .contains_key(rustllama_tuner::VERDICT_PREFILL_DEV_RESIDENT_BLOCK_SYCL))
                && t.kernel_build_id == build_id
        })
        .unwrap_or(false);
    // Whole-prefill-step CUDA graph PERF verdict — build-stamped like dev-prefill
    // (a kernel-source edit changes the graph's cost), its own (CUDA-only) key.
    // `Some(false)` (measured no-win) still counts as decided, so use `contains_key`.
    let has_prefill_step_graph = cached
        .as_ref()
        .map(|t| {
            t.kernel_verdicts
                .contains_key(rustllama_tuner::VERDICT_PREFILL_STEP_CUDA_GRAPH_FASTER)
                && t.kernel_build_id == build_id
        })
        .unwrap_or(false);
    // Software-pipelined decode-flash PERF verdict — build-stamped (a kernel-source
    // edit changes the pipe kernel's cost), its own (CUDA-only) key. `Some(false)`
    // (measured no-win) still counts as decided, so use `contains_key`.
    let has_decode_pipeline = cached
        .as_ref()
        .map(|t| {
            t.kernel_verdicts
                .contains_key(rustllama_tuner::VERDICT_DECODE_ATTN_PIPELINE_FASTER)
                && t.kernel_build_id == build_id
        })
        .unwrap_or(false);
    // Split-KV fused decode-flash PERF verdict — build-stamped (a kernel-source edit
    // changes the split kernel's cost), its own (CUDA-only) key. `Some(false)`
    // (measured no-win) still counts as decided, so use `contains_key`.
    let has_decode_split_fused = cached
        .as_ref()
        .map(|t| {
            t.kernel_verdicts
                .contains_key(rustllama_tuner::VERDICT_DECODE_SPLIT_FUSED_FASTER)
                && t.kernel_build_id == build_id
        })
        .unwrap_or(false);
    // FLOAT4 + prefetch (pipe4) decode-flash PERF verdict — build-stamped (a kernel-
    // source edit changes pipe4's cost), its own (CUDA-only) key. `Some(false)`
    // (measured no-win) still counts as decided, so use `contains_key`.
    let has_decode_flash_pipe4 = cached
        .as_ref()
        .map(|t| {
            t.kernel_verdicts
                .contains_key(rustllama_tuner::VERDICT_DECODE_FLASH_PIPE4_FASTER)
                && t.kernel_build_id == build_id
        })
        .unwrap_or(false);
    // Fused direct-Q4_K vs int8-repack MMQ prefill PERF verdict — build-stamped (a kernel-
    // source edit changes both kernels' cost), its own (CUDA-only) key. `Some(false)`
    // (repack measured faster) still counts as decided, so use `contains_key`.
    let has_q4k_direct = cached
        .as_ref()
        .map(|t| {
            t.kernel_verdicts
                .contains_key(rustllama_tuner::VERDICT_GEMM_Q4K_DIRECT_FASTER)
                && t.kernel_build_id == build_id
        })
        .unwrap_or(false);
    // Whole-mirror f16 KV perf verdict — build-stamped like dev-prefill, its own
    // (CUDA-only) key. `Some(false)` (measured no-win) still counts as decided, so
    // use `contains_key` (re-runs on a kernel-source/build change via build_id).
    let has_kv_mirror_f16 = cached
        .as_ref()
        .map(|t| {
            t.kernel_verdicts
                .contains_key(rustllama_tuner::VERDICT_ATTN_KV_MIRROR_F16_FASTER)
                && t.kernel_build_id == build_id
        })
        .unwrap_or(false);
    // Tree-width winner. It does NOT persist a sentinel on a non-capable model
    // (there is no "off" width vector) — the sweep SKIPs and writes nothing — so
    // `is_some()` is the "already tuned" probe. A SKIPped (write-blind) model
    // therefore re-runs the stage each `tune --all`: a fast capability probe +
    // clean SKIP, never an error.
    let has_tree_widths = own.is_some_and(|w| w.winner_tree_widths.is_some());
    // Best-drafter winner (the Stage 9b `--spec-strategy` sweep, which subsumes the
    // old MTP A/B). PER-MODEL — keyed by stem like placement/cacheblend, the fix
    // for the old system-global MTP/tree winners — so `contains_key(stem)` is the
    // "already tuned" probe and two models on one host keep distinct winners.
    let has_spec_strategy = match (cached.as_ref(), tune_model_key.as_ref()) {
        (Some(t), Some(k)) => t.spec_strategy.contains_key(k),
        _ => false,
    };
    let has_ssm_prefill_chunked = own.is_some_and(|w| w.ssm_prefill_chunked.is_some());
    // P16 numeric perf-knob axes: the two matvec crossovers are host-wide, ssm_chunk
    // is this model's. `is_some()` is the "already tuned" probe; ssm_chunk SKIPs
    // (writes nothing) on a non-hybrid model, so it re-probes cheaply each run —
    // same as tree-widths.
    let has_parallel_matvec_crossover = cached
        .as_ref()
        .map(|t| t.parallel_matvec_crossover.is_some())
        .unwrap_or(false);
    let has_matvec_min_flops = cached
        .as_ref()
        .map(|t| t.matvec_min_flops.is_some())
        .unwrap_or(false);
    let has_ssm_chunk = own.is_some_and(|w| w.ssm_chunk.is_some());

    let skip = |populated: bool| skip_cached && !force && populated;

    // Stage 1 (kernel LWS) is the ONLY stage that runs in-process: with
    // `measure_tok_s = false` (passed below) it loads NO full model — it
    // opens the GGUF tensor table and sweeps packed-quant matvec LWS on a
    // single SYCL stream. Every stage AFTER it reloads the model (each via
    // a `measure_*` helper), and on this SYCL stack ~16 cumulative
    // in-process reloads fault the driver with a 0xC0000005 access
    // violation mid-sweep. So stages 1b-6 (like 7-10) now run as ISOLATED
    // SUBPROCESSES via `run_tune_stage_subprocess`: each child loads the
    // model into fresh SYCL/USM state, the parent performs ZERO model
    // loads for the whole `--all` run, and a child crash is contained +
    // logged so the remaining stages still run. Coordinate descent is
    // preserved — stages run sequentially and each child reads the
    // current on-disk tuner cache and writes its winner back before the
    // next stage spawns. The stages' candidate/sizing overrides are
    // forwarded to each child (see the per-stage `args_*` below), so a
    // user's `tune --all --kv-dtype-candidates …` / `--thorough` is not
    // silently dropped; the mandatory first-load autotune uses defaults
    // either way.
    println!("Stage 1/10: kernel LWS (per-shape packed-quant matvec)");
    println!("--------");
    let model_clone_for_stages = model_override.clone();
    if skip(has_kernels) {
        println!("(skipped: kernel LWS winners already cached)");
    } else if let Err(e) = cmd_tune(
        config_path,
        device_spec,
        model_override,
        thorough,
        clear,
        false,
        0,
        0,
    ) {
        tracing::warn!(error = %e, "stage 1 (kernel LWS) failed; continuing with remaining stages");
    }

    println!();
    println!("Stage 1c/10: validate GPU kernels (tensor-core GEMM / XMX parity → auto-enable)");
    println!("--------");
    if skip(has_kernel_verdicts) {
        println!("(skipped: kernel verdicts already cached for this build)");
    } else {
        // Hardware-only (model-independent) + fast; still a subprocess for a
        // clean GPU context, consistent with the other stages.
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--validate-kernels",
            thorough,
            "1c (validate kernels)",
            &[],
        ) {
            tracing::warn!(error = %e, "stage 1c (validate kernels) failed; continuing");
        }
    }
    // CUDA: three perf A/Bs below are rules (see `cuda_rule_verdicts`); `--thorough`
    // measures them.
    let cuda_rules = if thorough {
        None
    } else {
        cuda_rule_verdicts(cache_dir.as_deref(), &cache_key)
    };
    let bank_rule = |name: &str, on: bool, why: &str| {
        let verdict = [(name.to_string(), on)];
        match persist_kernel_verdicts(&verdict) {
            Ok(()) => println!("(rule, CUDA: {why}: {name} = {on}; --thorough measures it)"),
            Err(e) => tracing::warn!(error = %e, "could not bank rule verdict {name}"),
        }
    };

    println!();
    println!("Stage 1d/10: dev-attn perf (A/B the #2 device-resident attention block, f32 KV)");
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !cuda_or_sycl_gpu {
        println!("{NO_DEV_SKIP}");
    } else if skip(has_dev_attn) {
        println!("(skipped: dev-attn verdict already cached for this build)");
    } else {
        // Model-dependent f32-KV decode A/B; CUDA-only (the stage self-skips off
        // CUDA). Subprocess like the others for a clean GPU context.
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--dev-attn",
            thorough,
            "1d (dev-attn perf)",
            &[],
        ) {
            tracing::warn!(error = %e, "stage 1d (dev-attn perf) failed; continuing");
        }
    }

    println!();
    println!("Stage 1e/10: dev-prefill perf (A/B the device-resident prefill block, f32 KV)");
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !cuda_or_sycl_gpu {
        println!("{NO_DEV_SKIP}");
    } else if skip(has_dev_prefill) {
        println!("(skipped: dev-prefill verdict already cached for this build)");
    } else if cuda_rules.is_some() {
        bank_rule(
            rustllama_tuner::VERDICT_PREFILL_DEV_RESIDENT_BLOCK,
            true,
            "the device-resident prefill block runs the host path's kernels without its round trips",
        );
    } else {
        // Model-dependent f32-KV prefill A/B; CUDA-only (the stage self-skips off
        // CUDA). Subprocess like the others for a clean GPU context.
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--dev-prefill",
            thorough,
            "1e (dev-prefill perf)",
            &[],
        ) {
            tracing::warn!(error = %e, "stage 1e (dev-prefill perf) failed; continuing");
        }
    }

    println!();
    println!(
        "Stage 1e-c/10: prefill-step-graph perf (A/B the whole-step CUDA graph vs the eager block, f32 KV)"
    );
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !cuda_gpu {
        println!("{NO_CUDA_SKIP}");
    } else if skip(has_prefill_step_graph) {
        println!("(skipped: prefill-step-graph verdict already cached for this build)");
    } else {
        // Device-vs-device f32-KV prefill A/B; CUDA-only (the stage self-skips off
        // CUDA). Runs AFTER Stage 1e — the graph only engages with the device-resident
        // block active, and after Stage 1c banks `prefill:step_cuda_graph` (the parity
        // half of its serve gate). Subprocess like the others for a clean GPU context.
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--prefill-step-graph",
            thorough,
            "1e-c (prefill-step-graph perf)",
            &[],
        ) {
            tracing::warn!(error = %e, "stage 1e-c (prefill-step-graph perf) failed; continuing");
        }
    }

    println!();
    println!("Stage 1e-b/10: kv-mirror-f16 perf (A/B the f16 KV mirror decode win, f32 KV)");
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !cuda_gpu {
        println!("{NO_CUDA_SKIP}");
    } else if skip(has_kv_mirror_f16) {
        println!("(skipped: kv-mirror-f16 verdict already cached for this build)");
    } else if let Some(parity) = cuda_rules {
        bank_rule(
            rustllama_tuner::VERDICT_ATTN_KV_MIRROR_F16_FASTER,
            parity,
            if parity {
                "an f16 K/V mirror halves the bytes each decode step reads"
            } else {
                "the f16 K/V mirror failed its parity check here"
            },
        );
    } else {
        // Model-dependent f32-KV-storage decode A/B; CUDA-only (the stage self-skips
        // off CUDA). Runs AFTER Stage 1c — `--validate-kernels` banks `attn:prefill_tc`,
        // the gate the SHARED mirror rides on, so the ON arm can actually engage f16.
        // Subprocess like the others for a clean GPU context.
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--kv-mirror-f16",
            thorough,
            "1e-b (kv-mirror-f16 perf)",
            &[],
        ) {
            tracing::warn!(error = %e, "stage 1e-b (kv-mirror-f16 perf) failed; continuing");
        }
    }
    // The three stages below A/B kernels that read the f32 K/V mirror. Where 1e-b (or an
    // earlier tune) put this model's mirror at f16, neither arm runs them — both ran the
    // f16 decode kernel, 133 s of noise on an RTX 3070 Ti — so they are skipped; their
    // verdicts stay unset (fail-closed: the base kernel) for a model that does use f32.
    let f16_mirror = f16_kv_mirror_on(cache_dir.as_deref(), &cache_key, tune_model_path.as_deref());
    const F16_MIRROR_SKIP: &str =
        "(skipped: this model attends over the f16 K/V mirror — the f32-mirror kernel is not used)";

    println!();
    println!(
        "Stage 1e-d/10: decode-pipeline perf (A/B the pipelined decode flash vs the base kernel, f32 KV)"
    );
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !cuda_gpu {
        println!("{NO_CUDA_SKIP}");
    } else if f16_mirror {
        println!("{F16_MIRROR_SKIP}");
    } else if skip(has_decode_pipeline) {
        println!("(skipped: decode-pipeline verdict already cached for this build)");
    } else {
        // Whole-decode f32-KV A/B; CUDA-only (the stage self-skips off CUDA). Forces the
        // step graph ON for both arms (the pipelining win is in-graph only) and reloads
        // per arm (the kernel is baked at graph capture). Runs AFTER Stage 1c banks
        // `attn:decode_pipeline` (the parity half of its serve gate). Subprocess like the
        // others for a clean GPU context.
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--decode-pipeline",
            thorough,
            "1e-d (decode-pipeline perf)",
            &[],
        ) {
            tracing::warn!(error = %e, "stage 1e-d (decode-pipeline perf) failed; continuing");
        }
    }

    println!();
    println!(
        "Stage 1e-e/10: decode-split-fused perf (A/B the split-KV fused decode flash vs the pipe kernel, f32 KV)"
    );
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !cuda_gpu {
        println!("{NO_CUDA_SKIP}");
    } else if f16_mirror {
        println!("{F16_MIRROR_SKIP}");
    } else if skip(has_decode_split_fused) {
        println!("(skipped: decode-split-fused verdict already cached for this build)");
    } else {
        // Whole-decode f32-KV A/B; CUDA-only (the stage self-skips off CUDA). Forces the
        // step graph ON for both arms (the SM-fill win is in-graph only) and reloads per
        // arm (the kernel is baked at graph capture). Runs AFTER Stage 1c banks
        // `attn:decode_splitfused` (the parity half of its serve gate) AND after 1e-d so
        // the baseline arm reflects the pipe winner. Subprocess for a clean GPU context.
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--decode-split-fused",
            thorough,
            "1e-e (decode-split-fused perf)",
            &[],
        ) {
            tracing::warn!(error = %e, "stage 1e-e (decode-split-fused perf) failed; continuing");
        }
    }

    println!();
    println!(
        "Stage 1e-f/10: decode-flash-pipe4 perf (A/B float4+prefetch decode flash vs split-fused, f32 KV)"
    );
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !cuda_gpu {
        println!("{NO_CUDA_SKIP}");
    } else if f16_mirror {
        println!("{F16_MIRROR_SKIP}");
    } else if skip(has_decode_flash_pipe4) {
        println!("(skipped: decode-flash-pipe4 verdict already cached for this build)");
    } else {
        // Whole-decode f32-KV A/B; CUDA-only + head_dim % 128 == 0 (the stage self-skips
        // otherwise). Forces the step graph ON for both arms (the latency-hiding win is
        // in-graph only) and reloads per arm (the kernel is baked at graph capture). Runs
        // AFTER 1e-e so pipe4 is A/B'd against the split-fused baseline it supersedes.
        // Subprocess for a clean GPU context.
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--decode-flash-pipe4",
            thorough,
            "1e-f (decode-flash-pipe4 perf)",
            &[],
        ) {
            tracing::warn!(error = %e, "stage 1e-f (decode-flash-pipe4 perf) failed; continuing");
        }
    }

    println!();
    println!(
        "Stage 1e-g/10: q4k-direct perf (A/B fused direct-Q4_K MMQ vs the int8-repack MMQ by prefill ms)"
    );
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !cuda_gpu {
        println!("{NO_CUDA_SKIP}");
    } else if skip(has_q4k_direct) {
        println!("(skipped: q4k-direct verdict already cached for this build)");
    } else if cuda_rules.is_some() {
        bank_rule(
            rustllama_tuner::VERDICT_GEMM_Q4K_DIRECT_FASTER,
            true,
            "the direct Q4_K GEMM keeps no int8 copy of the weights",
        );
    } else {
        // End-to-end prefill A/B; CUDA-only (the stage self-skips off CUDA). Fresh load per
        // arm so the repack arm re-incurs its ~3.3GB reclaim-thrash (the real cost an
        // isolated-kernel A/B misses). Direct is the default, so this only flips to repack
        // where repack is >3% faster. Subprocess for a clean GPU context.
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--q4k-direct",
            thorough,
            "1e-g (q4k-direct perf)",
            &[],
        ) {
            tracing::warn!(error = %e, "stage 1e-g (q4k-direct perf) failed; continuing");
        }
    }

    println!();
    println!(
        "Stage 1e-h/10: pipelined decode (A/B the device-picked greedy decode vs the synchronous one)"
    );
    println!("--------");
    // Read after Stage 1c banked this build's verdicts: the pipelined decode runs on the
    // Metal decode chain and its device kernels' parity verdict.
    let pipe_ready = cache_dir
        .as_deref()
        .and_then(|d| rustllama_tuner::load_cache(d, &cache_key).ok().flatten())
        .is_some_and(|t| {
            let v = |k: &str| t.kernel_verdicts.get(k).copied().unwrap_or(false);
            v(rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_MLX)
                && v(rustllama_tuner::VERDICT_PIPE_KERNELS_MLX)
        });
    let has_pipe_decode = cached
        .as_ref()
        .map(|t| {
            t.kernel_verdicts
                .contains_key(rustllama_tuner::VERDICT_DECODE_PIPELINED)
                && t.kernel_verdicts
                    .contains_key(rustllama_tuner::VERDICT_DECODE_PIPELINED_SAMPLED)
                && t.kernel_build_id == build_id
        })
        .unwrap_or(false);
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !pipe_ready {
        println!(
            "(skipped: no Metal decode chain with passing pipelined-decode kernels — the only \
             backend that implements it)"
        );
    } else if skip(has_pipe_decode) {
        println!("(skipped: pipelined-decode verdict already cached for this build)");
    } else if let Err(e) = run_tune_stage_subprocess(
        config_path,
        &model_clone_for_stages,
        "--pipe-decode",
        thorough,
        "1e-h (pipelined decode)",
        &[],
    ) {
        tracing::warn!(error = %e, "stage 1e-h (pipelined decode) failed; continuing");
    }

    println!();
    println!("Stage 1b/10: per-device perf (each GPU + CPU tier decode tok/s — heat placement)");
    println!("--------");
    if skip(has_per_device_perf) {
        println!("(skipped: per-device perf already cached)");
    } else {
        // Reuse the placement measurement's prompt/decode sizing so the
        // synthetic decode is representative of the placement sweep. Runs AFTER
        // the kernel verdicts and the device-block A/Bs (1c..1e-g): measured before
        // them, on a cold machine every GPU ran its fail-closed slow kernels (an
        // RTX 3070 Ti 23 tok/s on Qwen3-4B where it serves 160) and the banked
        // GPU-vs-CPU ratio — cached once per system — was ~7x too small.
        let args_1b = vec![
            "--prompt-tokens".to_string(),
            measure_prompt_tokens.to_string(),
            "--decode-tokens".to_string(),
            measure_decode_tokens.to_string(),
            "--repeats".to_string(),
            measure_repeats.to_string(),
        ];
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--per-device-perf",
            thorough,
            "1b (per-device perf)",
            &args_1b,
        ) {
            tracing::warn!(error = %e, "stage 1b (per-device perf) failed; continuing");
        }
    }

    println!();
    println!("Stage 1f/10: multi-gpu mode (A/B single / pipeline / tensor — fastest decode; SKIPs on <2 GPUs)");
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if skip(has_multi_gpu) {
        println!("(skipped: multi-GPU mode already cached)");
    } else {
        // Measured autotune: reload under each mode + bench. SKIPs internally on a
        // single-GPU host (the common case). Runs AFTER stage 1b so pp/tp placement
        // reads the banked per-device perf. Subprocess for a clean GPU context.
        let args_1f = vec![
            "--prompt-tokens".to_string(),
            measure_prompt_tokens.to_string(),
            "--decode-tokens".to_string(),
            measure_decode_tokens.to_string(),
            "--repeats".to_string(),
            measure_repeats.to_string(),
        ];
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--multi-gpu",
            thorough,
            "1f (multi-gpu mode)",
            &args_1f,
        ) {
            tracing::warn!(error = %e, "stage 1f (multi-gpu mode) failed; continuing");
        }
    }

    println!();
    println!("Stage 2/10: kv_dtype  (coherence-first: smallest KV dtype whose decode matches F32)");
    println!("--------");
    // Where this model's device attention runs over the f16 K/V mirror, an f16 host K/V
    // cache holds exactly the mirror's bits (`HostKv`): its output is f32's, byte for
    // byte, and its rows are what the lazy host K/V leaves owed instead of draining. The
    // packed types are graded against that exactness and lose it (Qwen3-4B: q8_0 81%,
    // q4_0 73% top-1 agreement), so the 58 s sweep can only pick f16 — banked here, as
    // llama.cpp defaults to f16 K/V. Not for MLA (its latent cache) or a hybrid (its
    // coherence guardrail); `--thorough` or an explicit grid still sweeps.
    // On Apple Silicon (`mlx_rules`) the Metal blocks attend over the host K/V in place,
    // f32 or f16 alike, and the packed types run on the host: f16, banked the same way.
    let mlx = mlx_rules(cache_dir.as_deref(), &cache_key);
    let mlx_kv_f16 =
        mlx.decode_block && std::env::var("RUSTLLAMA_MLX_UNIFIED_KV").map_or(true, |v| v != "0");
    let kv_f16_by_rule = (f16_mirror || mlx_kv_f16)
        && !thorough
        && kv_dtype_candidates == KV_DTYPE_FULL_GRID
        && !cap_ssm
        && !tune_model_path.as_deref().is_some_and(gguf_is_mla);
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if skip(has_kv_dtype) {
        println!("(skipped: kv_dtype winner already cached)");
    } else if kv_f16_by_rule {
        if f16_mirror {
            println!(
                "(skipped: this model attends over the f16 K/V mirror — an f16 host K/V is its exact bits; kv_dtype = f16 banked, --thorough sweeps)"
            );
        } else {
            println!(
                "(rule, Metal: the blocks attend over the host K/V in place, f16 on the GPU and the packed types on the host; kv_dtype = f16 banked, --thorough sweeps)"
            );
        }
        if let Err(e) = persist_kv_dtype_winner("f16") {
            tracing::warn!(error = %e, "failed to persist kv_dtype winner (f16)");
        }
    } else {
        // B3: a quick first-load sweep only needs the realistic winners, so trim
        // the full default grid to KV_DTYPE_QUICK_GRID (13 → 4 reloads). Honor
        // the full grid under --thorough, and honor an EXPLICIT user grid
        // verbatim (only the unmodified default is trimmed). For the user's
        // coherence-f32-forced hybrids f32 still wins — it is in the trimmed set.
        let kv_grid: &str = if !thorough && kv_dtype_candidates == KV_DTYPE_FULL_GRID {
            println!(
                "  (quick: kv-dtype grid trimmed to {KV_DTYPE_QUICK_GRID}; --thorough sweeps all)"
            );
            KV_DTYPE_QUICK_GRID
        } else {
            kv_dtype_candidates
        };
        let args_2 = vec![
            "--prompt-tokens".to_string(),
            kv_dtype_prompt_tokens.to_string(),
            "--decode-tokens".to_string(),
            kv_dtype_decode_tokens.to_string(),
            "--repeats".to_string(),
            kv_dtype_repeats.to_string(),
            "--kv-dtype-candidates".to_string(),
            kv_grid.to_string(),
        ];
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--kv-dtype",
            thorough,
            "2 (kv_dtype)",
            &args_2,
        ) {
            tracing::warn!(error = %e, "stage 2 (kv_dtype) failed; continuing");
        }
    }

    println!();
    println!("Stage 2b/10: cacheblend  (smallest RAG-chunk recompute ratio that stays coherent)");
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if skip(has_cacheblend) {
        println!("(skipped: cacheblend winner already cached)");
    } else {
        // Coherence-only (forces contiguous F32 KV internally); no decode
        // sizing. Dense non-hybrid models only — hybrids persist 0.0 (off).
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--cacheblend",
            thorough,
            "2b (cacheblend)",
            &[],
        ) {
            tracing::warn!(error = %e, "stage 2b (cacheblend) failed; continuing");
        }
    }

    println!();
    println!("Stage 3/10: flash_attention");
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if skip(has_flash) {
        println!("(skipped: flash_attention winner already cached)");
    } else {
        let args_3 = vec![
            "--prompt-tokens".to_string(),
            flash_prompt_tokens.to_string(),
            "--decode-tokens".to_string(),
            flash_decode_tokens.to_string(),
            "--repeats".to_string(),
            flash_repeats.to_string(),
        ];
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--flash-attention",
            thorough,
            "3 (flash_attention)",
            &args_3,
        ) {
            tracing::warn!(error = %e, "stage 3 (flash_attention) failed; continuing");
        }
    }

    // Where decode attention runs in a GPU device block here (the verdicts stages 1c..1e
    // banked), the paged layout and the paged engine — which attend on the HOST — cannot win
    // single-stream (the 2x RTX 3070 Ti box, Qwen3-4B: decode 18 vs 158 tok/s, effective 23
    // vs 32): their two A/Bs (~85 s a model) are skipped and contiguous is banked (continuous
    // batching is default-on where no winner is). Not for MLA models, whose attention is not
    // the blocks'.
    let paged_cannot_win = !tune_model_path.as_deref().is_some_and(gguf_is_mla)
        && device_decode_attention_on(cache_dir.as_deref(), &cache_key);
    const PAGED_SKIP: &str = "(skipped: decode attention runs in a GPU device block here — the paged layout / engine attend on the host and cannot win single-stream; contiguous banked)";

    println!();
    println!("Stage 4/10: kv_cache_layout");
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if skip(has_kv_layout) {
        println!("(skipped: kv_cache_layout winner already cached)");
    } else if paged_cannot_win {
        println!("{PAGED_SKIP}");
        if let Err(e) = persist_kv_cache_layout_winner("contiguous") {
            tracing::warn!(error = %e, "stage 4 (kv_cache_layout): banking contiguous failed");
        }
    } else {
        // Measure this A/B at a REPRESENTATIVE context, not the tiny default
        // decode-sweep size. The paged engine's attention still falls back to the
        // HOST at both prefill and decode (GPU paged attention is Phase A), so
        // paged only beats contiguous at a ~64-token context where that fallback
        // is cheap — at a real prompt it is far slower (observed ~22x on a
        // 512-token prefill, and decode 57 vs 99 tok/s). A tiny-context sweep
        // therefore MIS-PICKS paged for single-stream serving; a 512/128 window
        // exposes the host-fallback penalty so the decode-tok/s metric favors
        // contiguous until the GPU paged-attention path lands.
        let kvl_prompt = kv_layout_prompt_tokens.max(512);
        let kvl_decode = kv_layout_decode_tokens.max(128);
        let args_4 = vec![
            "--prompt-tokens".to_string(),
            kvl_prompt.to_string(),
            "--decode-tokens".to_string(),
            kvl_decode.to_string(),
            "--repeats".to_string(),
            kv_layout_repeats.to_string(),
            "--kv-layout-candidates".to_string(),
            kv_layout_candidates.to_string(),
        ];
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--kv-layout",
            thorough,
            "4 (kv_cache_layout)",
            &args_4,
        ) {
            tracing::warn!(error = %e, "stage 4 (kv_cache_layout) failed; continuing");
        }
    }

    println!();
    println!("Stage 4b/10: batching (single-stream paged-vs-contiguous A/B — default-on guard)");
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if skip(has_batching) {
        println!("(skipped: batching winner already cached)");
    } else if paged_cannot_win {
        println!("{PAGED_SKIP}");
        if let Err(e) = persist_batching_winner("contiguous") {
            tracing::warn!(error = %e, "stage 4b (batching): banking contiguous failed");
        }
    } else {
        // P9: measures single-stream prefill+decode tok/s on the paged
        // (continuous-batching) engine vs the contiguous engine and persists
        // the faster one under `batching_engine`. The serve path reads it to
        // decide whether default-on continuous batching regresses the
        // single-user case. Measure at a REPRESENTATIVE context (like the
        // kv-layout stage), not the tiny decode-sweep size: the paged engine's
        // attention still falls back to the HOST (GPU paged attention is Phase A),
        // so at a ~64-token prompt the penalty is invisible and paged is
        // mis-picked, but at a real prompt it is far slower (~22x on a 512-token
        // prefill). A 512/128 window exposes that so the single-user guard is honest.
        let b_prompt = measure_prompt_tokens.max(512);
        let b_decode = measure_decode_tokens.max(128);
        let args_4b = vec![
            "--prompt-tokens".to_string(),
            b_prompt.to_string(),
            "--decode-tokens".to_string(),
            b_decode.to_string(),
            "--repeats".to_string(),
            measure_repeats.to_string(),
        ];
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--batching",
            thorough,
            "4b (batching)",
            &args_4b,
        ) {
            tracing::warn!(error = %e, "stage 4b (batching) failed; continuing");
        }
    }

    println!();
    println!("Stage 5/10: placement (measured)");
    println!("--------");
    if skip(has_placement) {
        println!("(skipped: placement winner already cached)");
    } else {
        // `--measure` selects the dynamic measurement half (the in-process
        // call forced `measure = true`); VRAM budget + optional ctx are
        // forwarded so the child fits the same candidate table.
        let mut args_5 = vec![
            "--measure".to_string(),
            "--vram-mb".to_string(),
            vram_mb.to_string(),
            "--vram-headroom-mb".to_string(),
            vram_headroom_mb.to_string(),
            "--prompt-tokens".to_string(),
            measure_prompt_tokens.to_string(),
            "--decode-tokens".to_string(),
            measure_decode_tokens.to_string(),
            "--repeats".to_string(),
            measure_repeats.to_string(),
        ];
        if let Some(ctx) = placement_ctx {
            args_5.push("--placement-ctx".to_string());
            args_5.push(ctx.to_string());
        }
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--placement",
            thorough,
            "5 (placement)",
            &args_5,
        ) {
            tracing::warn!(error = %e, "stage 5 (placement) failed; continuing");
        }
    }

    println!();
    println!("Stage 5b/10: moe-vram-margin (promote the decode-optimal expert count to GPU)");
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !cap_moe {
        println!("(skipped: model is dense — no MoE experts to promote to VRAM)");
    } else if skip(has_moe_vram_margin) {
        println!("(skipped: moe-vram-margin winner already cached)");
    } else {
        // Model-dependent reload-per-margin decode A/B; CUDA / dedicated-SYCL
        // MoE only (the stage self-skips + persists nothing otherwise).
        let args_5b = vec![
            "--prompt-tokens".to_string(),
            measure_prompt_tokens.to_string(),
            "--decode-tokens".to_string(),
            measure_decode_tokens.to_string(),
            "--repeats".to_string(),
            measure_repeats.to_string(),
        ];
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--moe-vram-margin",
            thorough,
            "5b (moe-vram-margin)",
            &args_5b,
        ) {
            tracing::warn!(error = %e, "stage 5b (moe-vram-margin) failed; continuing");
        }
    }

    println!();
    println!("Stage 6/10: batch_size");
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if skip(has_batch_size) {
        println!("(skipped: batch_size winner already cached)");
    } else if cuda_rules.is_some() {
        // A rule on CUDA: the AUTO chunk already sizes the device-resident prefill to
        // the measured sweet spot (2048) under free VRAM, falling back on OOM; the
        // sweep, at its short prompt, picked among candidates within noise of each
        // other, and a pick under AUTO's cost the long prompts (pp16384 2-4%).
        println!(
            "(rule, CUDA: batch_size stays AUTO — the device prefill chunk is sized to free VRAM; --thorough measures it)"
        );
    } else if !thorough && mlx.prefill_block {
        // The Metal prefill block's AUTO chunk is sized the same way, to free unified
        // memory (`resolve_prefill_chunk`): the sweep's pick on an M4 was its largest
        // candidate, 2048, as AUTO's (Granite 3.1 3B-A800M pp2048 at chunk 512 / 1024 /
        // 2048: 1490 / 1442 / 1424 ms; Qwen3-4B, dense, flat: 5581 / 5598 / 5586).
        println!(
            "(rule, Metal: batch_size stays AUTO — the prefill block's chunk is sized to free memory; --thorough measures it)"
        );
    } else {
        // `batch_candidates` / `batch_repeats` are already the effective
        // (quick/thorough-resolved) values; the child re-applies the same
        // `--thorough` transform idempotently (quick forces "128,256" +
        // a 256-token prefill regardless, which is what these resolve to).
        let args_6 = vec![
            "--batch-candidates".to_string(),
            batch_candidates.to_string(),
            "--repeats".to_string(),
            batch_repeats.to_string(),
        ];
        if let Err(e) = run_tune_stage_subprocess(
            config_path,
            &model_clone_for_stages,
            "--batch-size",
            thorough,
            "6 (batch_size)",
            &args_6,
        ) {
            tracing::warn!(error = %e, "stage 6 (batch_size) failed; continuing");
        }
    }

    // Stages 7-10 also run as ISOLATED SUBPROCESSES (they reload the model
    // too). They forward no candidate/sizing flags — their subcommands use
    // the same quick-by-default sizing, escalated together by --thorough.
    // (Stage 7, `tune --threads`, is not part of `--all`: rayon's pool is sized once a
    // process, so it timed one thread count and banked nothing — 12 s every run.)

    println!();
    println!("Stage 8/10: decision calibration (temperature scaling)");
    println!("--------");
    if skip(has_decision_calibration) {
        println!("(skipped: decision calibration already cached)");
    } else if let Err(e) = run_tune_stage_subprocess(
        config_path,
        &model_clone_for_stages,
        "--decision-calibrate",
        thorough,
        "8 (decision calibration)",
        &[],
    ) {
        tracing::warn!(error = %e, "stage 8 (decision calibration) failed; continuing");
    }

    println!();
    println!("Stage 9/10: tree-width (branching-width tree-spec decode tok/s)");
    println!("--------");
    // Tree spec needs a NextN head, so SKIP a non-MTP model cheaply (the stage
    // would self-SKIP after a full model load otherwise). Run FIRST: the Stage 9b
    // best-drafter sweep's Tree candidate reuses this winner.
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !cap_mtp {
        println!("(skipped: model has no NextN/MTP head — tree spec N/A)");
    } else if skip(has_tree_widths) {
        println!("(skipped: tree_widths winner already cached)");
    } else if let Err(e) = run_tune_stage_subprocess(
        config_path,
        &model_clone_for_stages,
        "--tree-widths",
        thorough,
        "9 (tree-width)",
        &[],
    ) {
        tracing::warn!(error = %e, "stage 9 (tree-width) failed; continuing");
    }

    // A dense model that decodes whole on the CUDA step graph (by the placement Stage 5
    // banked), or any model the Metal decode chain runs whole: the drafters and the host
    // matvec crossovers below have nothing to win there (`cuda_step_decodes_whole_model`,
    // `mlx_chain_decodes_whole_model`), so they are left at their defaults.
    let whole_step = !thorough && {
        let cfg = rustllama_config::load(config_path).unwrap_or_default();
        let pinned = cfg.inference.n_gpu_layers_override();
        cfg.model.eagle_head.is_none()
            && cfg.inference.speculative_draft_path.is_none()
            && ((!cap_moe
                && cuda_step_decodes_whole_model(
                    cache_dir.as_deref(),
                    &cache_key,
                    tune_model_path.as_deref(),
                    tune_model_key.as_deref(),
                    pinned,
                ))
                || (!cap_ssm
                    && mlx_chain_decodes_whole_model(
                        mlx,
                        cache_dir.as_deref(),
                        &cache_key,
                        tune_model_path.as_deref(),
                        tune_model_key.as_deref(),
                        pinned,
                        cap_moe,
                    )))
    };
    const WHOLE_STEP_SKIP: &str =
        "(skipped: the model decodes whole on the GPU — the CUDA step graph / the Metal decode chain — left at its default; --thorough measures)";

    println!();
    println!("Stage 9b/10: best drafter (per-strategy decode tok/s)");
    println!("--------");
    // SUBSUMES the old MTP on/off A/B (None/Mtp are candidates). NOT gated on
    // cap_mtp: n-gram + lookahead are self-contained and worth measuring on EVERY
    // model (one may beat classic even without a NextN head); the measurement's
    // own capability probes skip the Mtp/Tree candidates when there's no head.
    // Per-model winner (keyed by stem), so it runs once per distinct model.
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if skip(has_spec_strategy) {
        println!("(skipped: spec_strategy winner already cached for this model)");
    } else if whole_step && !cap_mtp {
        println!("{WHOLE_STEP_SKIP}");
    } else if let Err(e) = run_tune_stage_subprocess(
        config_path,
        &model_clone_for_stages,
        "--spec-strategy",
        thorough,
        "9b (best drafter)",
        &[],
    ) {
        tracing::warn!(error = %e, "stage 9b (best drafter) failed; continuing");
    }

    println!();
    println!("Stage 10/10: chunked SSM prefill (prefill tok/s)");
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !cap_ssm {
        println!("(skipped: model has no SSM layers — chunked SSM prefill N/A)");
    } else if skip(has_ssm_prefill_chunked) {
        println!("(skipped: ssm_prefill_chunked winner already cached)");
    } else if let Err(e) = run_tune_stage_subprocess(
        config_path,
        &model_clone_for_stages,
        "--ssm-prefill-chunked",
        thorough,
        "10 (chunked SSM prefill)",
        &[],
    ) {
        tracing::warn!(error = %e, "stage 10 (chunked SSM prefill) failed; continuing");
    }

    // P16 numeric perf-knob axes. Host-wide (not per-model); each is a short
    // candidate sweep that persists its winner (or keeps the default on a tie /
    // SKIP). They run AFTER the earlier stages so they measure under the chosen
    // kv_dtype / placement (coordinate descent).
    println!();
    println!("Stage 10a/10: parallel-matvec crossover (decode tok/s)");
    println!("--------");
    if skip(has_parallel_matvec_crossover) {
        println!("(skipped: parallel_matvec_crossover winner already cached)");
    } else if whole_step {
        println!("{WHOLE_STEP_SKIP}");
    } else if let Err(e) = run_tune_stage_subprocess(
        config_path,
        &model_clone_for_stages,
        "--parallel-matvec-crossover",
        thorough,
        "10a (parallel-matvec crossover)",
        &[],
    ) {
        tracing::warn!(error = %e, "stage 10a (parallel-matvec crossover) failed; continuing");
    }

    println!();
    println!("Stage 10b/10: matvec GPU/CPU FLOP crossover (decode tok/s)");
    println!("--------");
    if skip(has_matvec_min_flops) {
        println!("(skipped: matvec_min_flops winner already cached)");
    } else if whole_step {
        println!("{WHOLE_STEP_SKIP}");
    } else if let Err(e) = run_tune_stage_subprocess(
        config_path,
        &model_clone_for_stages,
        "--matvec-min-flops",
        thorough,
        "10b (matvec min-flops)",
        &[],
    ) {
        tracing::warn!(error = %e, "stage 10b (matvec min-flops) failed; continuing");
    }

    println!();
    println!("Stage 10c/10: DeltaNet prefill chunk length (prefill tok/s)");
    println!("--------");
    if cap_seq {
        println!("{SEQ_SKIP}");
    } else if !cap_ssm {
        println!("(skipped: model has no SSM layers — DeltaNet chunk length N/A)");
    } else if skip(has_ssm_chunk) {
        println!("(skipped: ssm_chunk winner already cached)");
    } else if let Err(e) = run_tune_stage_subprocess(
        config_path,
        &model_clone_for_stages,
        "--ssm-chunk",
        thorough,
        "10c (DeltaNet chunk length)",
        &[],
    ) {
        tracing::warn!(error = %e, "stage 10c (DeltaNet chunk length) failed; continuing");
    }

    println!();
    println!("=== tune --all complete ===");
    println!("All winners persisted to the tuner cache; the engine will pick");
    println!("them up on next model load (when [tuning].auto_apply_* = true).");
    Ok(())
}

/// Map a `KvDtype` back to its config-string form. Pairs with
/// `parse_kv_dtype` so a winner survives a cache round-trip.
fn kv_dtype_to_str(dt: &rustllama_engine::KvDtype) -> String {
    match dt {
        rustllama_engine::KvDtype::F32 => "f32".to_string(),
        rustllama_engine::KvDtype::F16 => "f16".to_string(),
        rustllama_engine::KvDtype::Bf16 => "bf16".to_string(),
        rustllama_engine::KvDtype::Q8_0 => "q8_0".to_string(),
        rustllama_engine::KvDtype::Tq(bits) => format!("tq{bits}"),
        rustllama_engine::KvDtype::Nvfp4 => "nvfp4".to_string(),
        rustllama_engine::KvDtype::Q4_0 => "q4_0".to_string(),
        rustllama_engine::KvDtype::Mxfp4 => "mxfp4".to_string(),
        rustllama_engine::KvDtype::Mxfp6 => "mxfp6".to_string(),
        rustllama_engine::KvDtype::Mxfp8 => "mxfp8".to_string(),
    }
}

/// Persist the kv_dtype winner to the tuner cache. Graceful no-op
/// when no SYCL device is visible (mirrors `persist_batch_size_winner`).
pub fn persist_kv_dtype_winner(kv_dtype: &str) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping kv_dtype persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_kv_dtype_winner_to(&cache_dir, &key, &device, kv_dtype)?;
    println!("saved kv_dtype winner to {}", path.display());
    Ok(())
}

pub fn persist_kv_dtype_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    kv_dtype: &str,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.kv_dtype = Some(kv_dtype.to_string()));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

pub fn persist_flash_attention_winner(flash: bool) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping flash_attention persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_flash_attention_winner_to(&cache_dir, &key, &device, flash)?;
    println!("saved flash_attention winner to {}", path.display());
    Ok(())
}

pub fn persist_flash_attention_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    flash: bool,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.flash_attention = Some(flash));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

pub fn persist_speculative_mtp_winner(v: bool) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping speculative_mtp persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_speculative_mtp_winner_to(&cache_dir, &key, &device, v)?;
    println!("saved speculative_mtp winner to {}", path.display());
    Ok(())
}

pub fn persist_speculative_mtp_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    v: bool,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.speculative_mtp = Some(v));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

/// Persist the tree-width winner (`[inference].speculative_tree_widths`) to the
/// tuner cache, keyed by the whole-system fingerprint like the other spec
/// winners. Graceful no-op when no cache dir resolves.
pub fn persist_tree_widths_winner(widths: &[u32]) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping tree_widths persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_tree_widths_winner_to(&cache_dir, &key, &device, widths)?;
    println!("saved tree_widths winner to {}", path.display());
    Ok(())
}

pub fn persist_tree_widths_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    widths: &[u32],
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.winner_tree_widths = Some(widths.to_vec()));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

pub fn persist_ssm_prefill_chunked_winner(v: bool) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping ssm_prefill_chunked persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_ssm_prefill_chunked_winner_to(&cache_dir, &key, &device, v)?;
    println!("saved ssm_prefill_chunked winner to {}", path.display());
    Ok(())
}

pub fn persist_ssm_prefill_chunked_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    v: bool,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.ssm_prefill_chunked = Some(v));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

// --- P16: numeric perf-knob winner persistence (keyed by system fingerprint,
// like the other host-wide winners — these are per-host, not per-model). ---

pub fn persist_parallel_matvec_crossover_winner(v: u32) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!(
            "no tuner cache dir resolvable; skipping parallel_matvec_crossover persistence"
        );
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(&cache_dir)?;
    let mut tuning = load_cache(&cache_dir, &key)?
        .unwrap_or_else(|| TuningResult::empty(key.clone(), device.clone()));
    tuning.parallel_matvec_crossover = Some(v);
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(&cache_dir, &tuning)?;
    println!(
        "saved parallel_matvec_crossover winner to {}",
        cache_path_for(&cache_dir, &key).display()
    );
    Ok(())
}

pub fn persist_matvec_min_flops_winner(v: u64) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping matvec_min_flops persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(&cache_dir)?;
    let mut tuning = load_cache(&cache_dir, &key)?
        .unwrap_or_else(|| TuningResult::empty(key.clone(), device.clone()));
    tuning.matvec_min_flops = Some(v);
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(&cache_dir, &tuning)?;
    println!(
        "saved matvec_min_flops winner to {}",
        cache_path_for(&cache_dir, &key).display()
    );
    Ok(())
}

pub fn persist_ssm_chunk_winner(v: u32) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping ssm_chunk persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(&cache_dir)?;
    let mut tuning = load_cache(&cache_dir, &key)?
        .unwrap_or_else(|| TuningResult::empty(key.clone(), device.clone()));
    tuning.set_winner(|w| w.ssm_chunk = Some(v));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(&cache_dir, &tuning)?;
    println!(
        "saved ssm_chunk winner to {}",
        cache_path_for(&cache_dir, &key).display()
    );
    Ok(())
}

/// P16 read-back: the three numeric perf-knob winners from the tuner cache,
/// gated by `[tuning].auto_apply_perf_knobs`. `None` when off / no cache / no
/// winner → the engine keeps the kernel's historical default (byte-identical).
pub fn perf_knob_winners_from_cache(
    auto_apply: bool,
    model: &str,
) -> (Option<u32>, Option<u64>, Option<u32>) {
    if !auto_apply {
        return (None, None, None);
    }
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        return (None, None, None);
    };
    let key = rustllama_tuner::system_fingerprint();
    match rustllama_tuner::load_cache_for(&cache_dir, &key, model) {
        Ok(Some(t)) => (t.parallel_matvec_crossover, t.matvec_min_flops, t.ssm_chunk),
        _ => (None, None, None),
    }
}

pub fn persist_kv_cache_layout_winner(layout: &str) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping kv_cache_layout persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_kv_cache_layout_winner_to(&cache_dir, &key, &device, layout)?;
    println!("saved kv_cache_layout winner to {}", path.display());
    Ok(())
}

pub fn persist_kv_cache_layout_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    layout: &str,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.kv_cache_layout = Some(layout.to_string()));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

/// P9: persist the `tune --batching` winner (`"paged"` / `"contiguous"`) to the
/// tuner cache under `batching_engine`. Graceful no-op when no cache dir is
/// resolvable (mirrors the other persisters).
pub fn persist_batching_winner(engine: &str) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping batching_engine persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_batching_winner_to(&cache_dir, &key, &device, engine)?;
    println!("saved batching_engine winner to {}", path.display());
    Ok(())
}

pub fn persist_batching_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    engine: &str,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.batching_engine = Some(engine.to_string()));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

// ============================================================
// E2 autotuner candidates: flash_kv_min + prefix_cache_max_snapshots
// ============================================================

pub fn persist_flash_kv_min_winner(kv_min: u32) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping flash_kv_min persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_flash_kv_min_winner_to(&cache_dir, &key, &device, kv_min)?;
    println!("saved flash_kv_min winner to {}", path.display());
    Ok(())
}

pub fn persist_flash_kv_min_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    kv_min: u32,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.flash_kv_min = Some(kv_min));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

pub fn persist_prefix_snapshots_winner(depth: u32) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!(
            "no tuner cache dir resolvable; skipping prefix_cache_max_snapshots persistence"
        );
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_prefix_snapshots_winner_to(&cache_dir, &key, &device, depth)?;
    println!(
        "saved prefix_cache_max_snapshots winner to {}",
        path.display()
    );
    Ok(())
}

pub fn persist_prefix_snapshots_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    depth: u32,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.prefix_cache_max_snapshots = Some(depth));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

/// Consumer-side hook for flash_attention_kv_min. Returns the
/// `config_default` when auto-apply is off OR the cache lacks an
/// entry; otherwise returns the cached winner.
pub fn flash_kv_min_from_cache_or_default(
    config_default: u32,
    auto_apply: bool,
    model: &str,
) -> u32 {
    if !auto_apply {
        return config_default;
    }
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        return config_default;
    };
    let key = rustllama_tuner::system_fingerprint();
    flash_kv_min_from_cache_or_default_to(&cache_dir, &key, model, config_default)
}

pub fn flash_kv_min_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model: &str,
    config_default: u32,
) -> u32 {
    rustllama_tuner::load_cache_for(cache_dir, key, model)
        .ok()
        .flatten()
        .and_then(|t| t.flash_kv_min)
        .unwrap_or(config_default)
}

/// Consumer-side hook for prefix_cache_max_snapshots.
pub fn prefix_snapshots_from_cache_or_default(
    config_default: u32,
    auto_apply: bool,
    model: &str,
) -> u32 {
    if !auto_apply {
        return config_default;
    }
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        return config_default;
    };
    let key = rustllama_tuner::system_fingerprint();
    prefix_snapshots_from_cache_or_default_to(&cache_dir, &key, model, config_default)
}

pub fn prefix_snapshots_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model: &str,
    config_default: u32,
) -> u32 {
    rustllama_tuner::load_cache_for(cache_dir, key, model)
        .ok()
        .flatten()
        .and_then(|t| t.prefix_cache_max_snapshots)
        .unwrap_or(config_default)
}

pub fn persist_kv_page_size_winner(page_size: u32) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping kv_page_size persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_kv_page_size_winner_to(&cache_dir, &key, &device, page_size)?;
    println!("saved kv_page_size winner to {}", path.display());
    Ok(())
}

pub fn persist_kv_page_size_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    page_size: u32,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.kv_page_size = Some(page_size));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

/// Consumer-side hook for AUTO MoE placement: the cached
/// `(placement, gpu_split_permille)` winner when `auto_apply` is on AND a
/// sweep has run; `None` otherwise (caller falls back to `"uniform"` +
/// split 0). MoE placement is always auto — there is no config key.
pub fn moe_placement_from_cache_or_default(auto_apply: bool, model: &str) -> Option<(String, u32)> {
    if !auto_apply {
        return None;
    }
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    moe_placement_from_cache_or_default_to(&cache_dir, &key, model)
}

pub fn moe_placement_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model: &str,
) -> Option<(String, u32)> {
    let t = rustllama_tuner::load_cache_for(cache_dir, key, model)
        .ok()
        .flatten()?;
    let placement = t.moe_placement?;
    Some((placement, t.moe_gpu_split_permille.unwrap_or(0)))
}

/// `rustllama tune --multi-gpu`: measured autotune — A/B single-device, pipeline,
/// and tensor parallelism by decode tok/s and persist the fastest under
/// `multi_gpu_mode`. SKIPs (persists nothing) on a single-GPU host.
fn cmd_tune_multi_gpu(
    config_path: &std::path::Path,
    model_override: Option<String>,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
) -> anyhow::Result<()> {
    use rustllama_engine::measurement::{measure_multi_gpu_candidates, MeasurementConfig};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let model_path = effective_model_path(model_override, &cfg, config_path)?;
    if repeats == 0 {
        anyhow::bail!("--repeats must be >= 1");
    }
    let k = cfg.inference.resolved_kv_dtype();
    let m_cfg = MeasurementConfig {
        kv_dtype: parse_kv_dtype(k)?,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };
    // Phase A: measure at the ctx serve ACTUALLY uses (AUTO → trained window ∩ cap
    // ∩ single-GPU VRAM fit), not the tiny `prompt+decode+8` synthetic ctx that let
    // every mode trivially fit GPU0 and banked an OOMing `pp` by noise. With the
    // VRAM cap applied (as serve does single-GPU), the modes load without the
    // OOM-retry storm, and the existing "fastest among successful loads" winner
    // picks the mode that actually fits. (Phase B will lift the cap for a
    // distributing arm so PP/TP's larger-ctx advantage is measured.)
    let resolved_ctx = resolve_config_ctx(cfg.inference.ctx_size, &model_path);
    let (serve_ctx, _) = vram_capped_auto_ctx(resolved_ctx, &model_path, 128);
    let ctx_size = (serve_ctx as usize).max(prompt_tokens as usize + decode_tokens as usize + 8);

    // Phase C1 — CAPACITY-first auto-select. If a pipeline split serves a materially
    // larger window than a single GPU can (the single-GPU cap had to shrink the
    // trained window to fit VRAM), `pp` is the only mode that "can load the entire
    // model" at its context — bank it WITHOUT a speed A/B (PP is the capacity win;
    // its decode is naturally a touch slower than a single GPU's but it is the only
    // way to serve the full window). When a single GPU already serves the full
    // resolved window, capacity is equal → fall through to the speed measurement
    // (which also lets TP win once Phase C2 lands). Analytic (no OOM-storm load).
    if let Ok((dims, _q)) = read_dims_and_quant_from_gguf(&model_path) {
        if let Some(pp_ctx) = pp_window_ctx_estimate(&dims, &model_path) {
            // "Materially larger" = PP serves >= 1.25× the single-GPU window AND the
            // single-GPU cap actually shrank the resolved (trained ∩ cap) window.
            let single_gpu_shrank = serve_ctx < resolved_ctx;
            if single_gpu_shrank && pp_ctx >= (serve_ctx as f64 * 1.25) as u32 {
                println!("rustllama tune --multi-gpu");
                println!("  model         = {}", model_path.display());
                println!(
                    "  CAPACITY: pipeline serves ~{pp_ctx} ctx across {} GPUs vs ~{serve_ctx} \
                     on one (trained window {resolved_ctx}); banking `pp` so the full window \
                     loads across both cards.",
                    rustllama_models::accel::usable_cuda_device_count()
                );
                persist_multi_gpu_winner("pp")?;
                println!("  → persisted multi_gpu_mode = pp (auto-applies when [inference].multi_gpu is unset)");
                return Ok(());
            }
        }
    }

    println!("rustllama tune --multi-gpu");
    println!("  model         = {}", model_path.display());
    println!("  ctx_size      = {ctx_size}");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats} (median per mode)");
    println!();

    let report = measure_multi_gpu_candidates(
        &model_path,
        ctx_size,
        prompt_tokens,
        decode_tokens,
        repeats,
        &m_cfg,
    )?;
    if let Some(reason) = &report.skipped {
        println!("  SKIP: {reason}");
        println!("  nothing persisted (single-device is the only mode here).");
        return Ok(());
    }
    println!("  {:>6}  {:>11}  notes", "mode", "median tps");
    for c in &report.candidates {
        match c.median_tps {
            Some(m) => println!("  {:>6}  {m:>11.2}", c.mode),
            None => println!(
                "  {:>6}  {:>11}  {}",
                c.mode,
                "-",
                c.error.as_deref().unwrap_or("failed")
            ),
        }
    }
    println!();
    match &report.winner {
        Some(mode) => {
            println!(
                "  winner: {mode} at {:.2} tok/s (single-device baseline {:.2} tok/s)",
                report.winner_tps, report.baseline_tps
            );
            persist_multi_gpu_winner(mode)?;
            println!(
                "  applied automatically on next load when [inference].multi_gpu is \
                 unset and [tuning].auto_apply_multi_gpu = true"
            );
        }
        None => println!("  no mode produced a successful run; nothing persisted"),
    }
    Ok(())
}

/// Bank the measured multi-GPU mode winner into the tuner cache's
/// `multi_gpu_mode`, keyed by this (system, model).
pub fn persist_multi_gpu_winner(mode: &str) -> anyhow::Result<()> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping multi_gpu_mode persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    std::fs::create_dir_all(&cache_dir)?;
    let mut tuning = load_cache(&cache_dir, &key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.multi_gpu_mode = Some(mode.to_string()));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(&cache_dir, &tuning)?;
    println!(
        "saved multi_gpu_mode winner to {}",
        cache_path_for(&cache_dir, &key).display()
    );
    Ok(())
}

pub fn persist_moe_placement_winner(placement: &str, split_permille: u32) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping moe_placement persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path =
        persist_moe_placement_winner_to(&cache_dir, &key, &device, placement, split_permille)?;
    println!("saved moe_placement winner to {}", path.display());
    Ok(())
}

pub fn persist_moe_placement_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    placement: &str,
    split_permille: u32,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| {
        w.moe_placement = Some(placement.to_string());
        w.moe_gpu_split_permille = Some(split_permille);
    });
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

/// The measured multi-GPU mode winner (`tune --multi-gpu`) from the tuner cache
/// for this (system, model), or `None` when unmeasured / no cache dir. Consumed by
/// `promote_memory_env_from_config` when `[inference].multi_gpu` is unset AND
/// `[tuning].auto_apply_multi_gpu`.
fn multi_gpu_mode_from_cache(model: &str) -> Option<String> {
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let (key, _device) = rustllama_tuner::cache_context();
    rustllama_tuner::load_cache_for(&cache_dir, &key, model)
        .ok()
        .flatten()?
        .multi_gpu_mode
}

/// Consumer-side hook for kv_page_size — read the cached winner
/// when `auto_apply` is on AND a cache entry exists; otherwise
/// return the config default.
pub fn kv_page_size_from_cache_or_default(
    config_default: u32,
    auto_apply: bool,
    model: &str,
) -> u32 {
    if !auto_apply {
        return config_default;
    }
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        return config_default;
    };
    let key = rustllama_tuner::system_fingerprint();
    kv_page_size_from_cache_or_default_to(&cache_dir, &key, model, config_default)
}

pub fn kv_page_size_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model: &str,
    config_default: u32,
) -> u32 {
    rustllama_tuner::load_cache_for(cache_dir, key, model)
        .ok()
        .flatten()
        .and_then(|t| t.kv_page_size)
        .unwrap_or(config_default)
}

pub fn persist_flash_v3_kv_tile_winner(kv_tile: u32) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping flash_v3_kv_tile persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_flash_v3_kv_tile_winner_to(&cache_dir, &key, &device, kv_tile)?;
    println!("saved flash_v3_kv_tile winner to {}", path.display());
    Ok(())
}

pub fn persist_flash_v3_kv_tile_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    kv_tile: u32,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.flash_v3_kv_tile = Some(kv_tile));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

/// Consumer-side hook for the flash-attn-v3 KV_TILE. Returns the
/// cached winner if auto-apply is on AND a cache entry exists;
/// otherwise `None` so the kernel uses its built-in default (32).
pub fn flash_v3_kv_tile_from_cache_or_default(auto_apply: bool, model: &str) -> Option<u32> {
    if !auto_apply {
        return None;
    }
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    flash_v3_kv_tile_from_cache_or_default_to(&cache_dir, &key, model)
}

pub fn flash_v3_kv_tile_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model: &str,
) -> Option<u32> {
    rustllama_tuner::load_cache_for(cache_dir, key, model)
        .ok()
        .flatten()
        .and_then(|t| t.flash_v3_kv_tile)
}

/// P19: persist the ADAPTIVE per-`kv_len`-bucket flash-v3 KV_TILE winners
/// `[short, mid, long]`. Also writes `mid` to the single global
/// `flash_v3_kv_tile` for back-compat with the env-var apply path.
pub fn persist_flash_v3_kv_tile_by_bucket(buckets: [u32; 3]) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!(
            "no tuner cache dir resolvable; skipping flash_v3_kv_tile bucket persistence"
        );
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(&cache_dir)?;
    let mut tuning = load_cache(&cache_dir, &key)?
        .unwrap_or_else(|| TuningResult::empty(key.clone(), device.clone()));
    tuning.set_winner(|w| {
        w.flash_v3_kv_tile = Some(buckets[1]);
        w.flash_v3_kv_tile_by_bucket = Some(buckets.to_vec());
    });
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(&cache_dir, &tuning)?;
    println!(
        "saved flash_v3_kv_tile_by_bucket [short={}, mid={}, long={}] to {}",
        buckets[0],
        buckets[1],
        buckets[2],
        cache_path_for(&cache_dir, &key).display()
    );
    Ok(())
}

/// P19: consumer-side hook for the adaptive per-bucket KV_TILE winners. Returns
/// `[short, mid, long]` when auto-apply is on AND a cache entry exists; else
/// `None` so the kernel keeps its built-in heuristic (byte-identical).
pub fn flash_v3_kv_tile_by_bucket_from_cache(auto_apply: bool, model: &str) -> Option<[u32; 3]> {
    if !auto_apply {
        return None;
    }
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    let v = rustllama_tuner::load_cache_for(&cache_dir, &key, model)
        .ok()
        .flatten()
        .and_then(|t| t.flash_v3_kv_tile_by_bucket)?;
    if v.len() == 3 {
        Some([v[0], v[1], v[2]])
    } else {
        None
    }
}

/// Consumer-side hook for kv_dtype: look up the cached winner and
/// return it as a config-string when auto-apply is on AND a cache
/// entry exists. Otherwise returns `None` so the caller falls back
/// to the config value.
pub fn kv_dtype_from_cache_or_default(auto_apply: bool, model: &str) -> Option<String> {
    if !auto_apply {
        return None;
    }
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    kv_dtype_from_cache_or_default_to(&cache_dir, &key, model)
}

pub fn kv_dtype_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model: &str,
) -> Option<String> {
    rustllama_tuner::load_cache_for(cache_dir, key, model)
        .ok()
        .flatten()
        .and_then(|t| t.kv_dtype)
}

pub fn flash_attention_from_cache_or_default(auto_apply: bool, model: &str) -> Option<bool> {
    if !auto_apply {
        return None;
    }
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    flash_attention_from_cache_or_default_to(&cache_dir, &key, model)
}

pub fn flash_attention_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model: &str,
) -> Option<bool> {
    rustllama_tuner::load_cache_for(cache_dir, key, model)
        .ok()
        .flatten()
        .and_then(|t| t.flash_attention)
}

pub fn speculative_mtp_from_cache_or_default(auto_apply: bool, model: &str) -> Option<bool> {
    if !auto_apply {
        return None;
    }
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    speculative_mtp_from_cache_or_default_to(&cache_dir, &key, model)
}

pub fn speculative_mtp_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model: &str,
) -> Option<bool> {
    rustllama_tuner::load_cache_for(cache_dir, key, model)
        .ok()
        .flatten()
        .and_then(|t| t.speculative_mtp)
}

/// The autotuned `speculative_tree_widths` winner from the tuner cache, when
/// `[tuning].auto_apply_tree_widths` is on. `None` = untuned / no draft head
/// (sweep SKIPped) / auto-apply off — the caller then keeps the config
/// `[inference].speculative_tree_widths` unchanged. Mirrors
/// `speculative_mtp_from_cache_or_default`.
pub fn tree_widths_from_cache_or_default(auto_apply: bool, model: &str) -> Option<Vec<u32>> {
    if !auto_apply {
        return None;
    }
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    tree_widths_from_cache_or_default_to(&cache_dir, &key, model)
}

pub fn tree_widths_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model: &str,
) -> Option<Vec<u32>> {
    rustllama_tuner::load_cache_for(cache_dir, key, model)
        .ok()
        .flatten()
        .and_then(|t| t.winner_tree_widths)
        .filter(|w| !w.is_empty())
}

/// The autotuned CacheBlend recompute ratio for `model_stem` from the tuner
/// cache, when `[tuning].auto_apply_cacheblend` is on. `Some(0.0)` means the
/// stage ran and disabled CacheBlend; `None` means untuned (caller falls back
/// to `[inference].cacheblend_recompute_ratio`).
pub fn cacheblend_ratio_from_cache_or_default(auto_apply: bool, model_stem: &str) -> Option<f32> {
    if !auto_apply {
        return None;
    }
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    rustllama_tuner::load_cache(&cache_dir, &key)
        .ok()
        .flatten()
        .and_then(|t| rustllama_tuner::cacheblend_ratio_for(&t, model_stem))
}

/// The autotuned best spec-decoding strategy for `model_stem` from the tuner
/// cache, when `[tuning].auto_apply_spec_strategy` is on. `None` = untuned (the
/// caller then falls back to the legacy per-flag drafter config + the global
/// `speculative_mtp` / `winner_tree_widths` winners). Keyed by file stem (the
/// per-model fix), unlike the legacy global winners.
pub fn spec_strategy_from_cache_or_default(
    auto_apply: bool,
    model_stem: &str,
) -> Option<rustllama_tuner::SpecStrategy> {
    if !auto_apply {
        return None;
    }
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    rustllama_tuner::load_cache(&cache_dir, &key)
        .ok()
        .flatten()
        .and_then(|t| rustllama_tuner::spec_strategy_for(&t, model_stem))
}

pub fn ssm_prefill_chunked_from_cache_or_default(auto_apply: bool, model: &str) -> Option<bool> {
    if !auto_apply {
        return None;
    }
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    ssm_prefill_chunked_from_cache_or_default_to(&cache_dir, &key, model)
}

pub fn ssm_prefill_chunked_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model: &str,
) -> Option<bool> {
    rustllama_tuner::load_cache_for(cache_dir, key, model)
        .ok()
        .flatten()
        .and_then(|t| t.ssm_prefill_chunked)
}

pub fn kv_cache_layout_from_cache_or_default(auto_apply: bool, model: &str) -> Option<String> {
    if !auto_apply {
        return None;
    }
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    kv_cache_layout_from_cache_or_default_to(&cache_dir, &key, model)
}

pub fn kv_cache_layout_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model: &str,
) -> Option<String> {
    rustllama_tuner::load_cache_for(cache_dir, key, model)
        .ok()
        .flatten()
        .and_then(|t| t.kv_cache_layout)
}

/// Update the tuner cache's `placement[model_key]` slot with the
/// measured winner. Convenience wrapper that resolves the default
/// cache dir + auto-detects the SYCL device 0 fingerprint, then
/// dispatches to [`persist_placement_winner_to`]. Returns `Ok(())`
/// even when no SYCL device is detected — without a fingerprint
/// there's no cache file to write to, so this is a graceful no-op
/// rather than a hard error.
pub fn persist_placement_winner(model_key: &str, n_gpu_layers: u32) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping placement persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_placement_winner_to(&cache_dir, &key, &device, model_key, n_gpu_layers)?;
    println!("saved placement winner to {}", path.display());
    Ok(())
}

/// Lower-level placement persister: writes directly to `cache_dir`
/// for the supplied `fp`. Returns the path written to. Exposed
/// separately so tests can drive it against a tempdir + synthetic
/// fingerprint without needing a real SYCL device, and so future
/// callers (GUI, scripted tuning runs) can target an alternate
/// cache root.
pub fn persist_placement_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    model_key: &str,
    n_gpu_layers: u32,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, PlacementPlan, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.placement.insert(
        model_key.to_string(),
        PlacementPlan {
            n_gpu_layers,
            overrides: Vec::new(),
        },
    );
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

/// Update the tuner cache's `batch_size` slot. Convenience wrapper
/// around [`persist_batch_size_winner_to`]; same graceful-on-no-
/// device behavior as [`persist_placement_winner`].
///
/// Batch size is not per-model — it's a per-device characteristic
/// of prefill scheduling — so it lives at the top of the cache,
/// not under a model key.
pub fn persist_batch_size_winner(batch_size: u32) -> anyhow::Result<()> {
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        tracing::warn!("no tuner cache dir resolvable; skipping batch_size persistence");
        return Ok(());
    };
    let (key, device) = rustllama_tuner::cache_context();
    let path = persist_batch_size_winner_to(&cache_dir, &key, &device, batch_size)?;
    println!("saved batch_size winner to {}", path.display());
    Ok(())
}

/// Lower-level batch-size persister; see
/// [`persist_placement_winner_to`] for the dispatch shape.
pub fn persist_batch_size_winner_to(
    cache_dir: &std::path::Path,
    key: &str,
    device: &rustllama_tuner::DeviceFingerprint,
    batch_size: u32,
) -> anyhow::Result<std::path::PathBuf> {
    use rustllama_tuner::{cache_path_for, load_cache, save_cache, TuningResult};
    std::fs::create_dir_all(cache_dir)?;
    let mut tuning = load_cache(cache_dir, key)?
        .unwrap_or_else(|| TuningResult::empty(key.to_string(), device.clone()));
    tuning.set_winner(|w| w.batch_size = Some(batch_size));
    tuning.last_tuned = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| format!("{}", d.as_secs()));
    save_cache(cache_dir, &tuning)?;
    Ok(cache_path_for(cache_dir, key))
}

/// Consumer-side hook for the placement axis: look up the cached
/// `n_gpu_layers` winner for `(device, model_key)` and return it
/// if the auto-apply flag is on AND the cache has an entry;
/// otherwise return `config_default` unchanged.
///
/// `auto_apply` is the `[tuning].auto_apply_placement` flag — when
/// `false`, the function returns `config_default` without touching
/// the cache. When `true`, a cache miss also returns `config_default`
/// (so a fresh install with no tuner history behaves identically to
/// the legacy config-only path).
///
/// Resolves the default cache dir + auto-detects SYCL device 0.
/// Returns the config default verbatim when either resolution
/// fails — no warning logs, this is the silent fallback path that
/// every non-SYCL build hits.
pub fn placement_from_cache_or_default(
    model_key: &str,
    config_default: u32,
    auto_apply: bool,
) -> u32 {
    if !auto_apply {
        return config_default;
    }
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        return config_default;
    };
    let key = rustllama_tuner::system_fingerprint();
    placement_from_cache_or_default_to(&cache_dir, &key, model_key, config_default)
}

/// Lower-level placement consumer; takes an explicit cache dir +
/// fingerprint so tests + alternate-cache flows can drive it
/// directly without needing a real SYCL device.
pub fn placement_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model_key: &str,
    config_default: u32,
) -> u32 {
    match rustllama_tuner::load_cache(cache_dir, key) {
        Ok(Some(tuning)) => tuning
            .placement
            .get(model_key)
            .map(|p| p.n_gpu_layers)
            .unwrap_or(config_default),
        _ => config_default,
    }
}

/// Peek the tuner cache for a measured `n_gpu_layers` winner for
/// `(device 0, model_key)`. Returns `None` when there is no entry — an
/// unseen model — which is what triggers the first-load auto-tune probe.
/// Unlike [`placement_from_cache_or_default`], this distinguishes "no
/// cache entry" from "cached value happens to equal the config default",
/// a distinction the `serve` placement precedence needs.
pub fn placement_cache_lookup(model_key: &str) -> Option<u32> {
    let cache_dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    match rustllama_tuner::load_cache(&cache_dir, &key) {
        Ok(Some(tuning)) => tuning.placement.get(model_key).map(|p| p.n_gpu_layers),
        _ => None,
    }
}

/// Consumer-side hook for the batch-size axis: `model`'s own `batch_size`
/// winner, else `config_default` (0 = AUTO) — never the system-wide value (the
/// last tune of any model; `TuningResult::for_model`). Per model because the
/// prefill GEMM shapes the chunk amortizes are the model's.
pub fn batch_size_from_cache_or_default(config_default: u32, auto_apply: bool, model: &str) -> u32 {
    if !auto_apply {
        return config_default;
    }
    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        return config_default;
    };
    let key = rustllama_tuner::system_fingerprint();
    batch_size_from_cache_or_default_to(&cache_dir, &key, model, config_default)
}

/// Lower-level batch-size consumer; see
/// [`placement_from_cache_or_default_to`] for the contract.
pub fn batch_size_from_cache_or_default_to(
    cache_dir: &std::path::Path,
    key: &str,
    model: &str,
    config_default: u32,
) -> u32 {
    match rustllama_tuner::load_cache_for(cache_dir, key, model) {
        Ok(Some(tuning)) => tuning.batch_size.unwrap_or(config_default),
        _ => config_default,
    }
}

/// P16: resolve the autotune OBJECTIVE (`optimize_for`) that the sweeps rank
/// candidates by. Precedence: the `tune --optimize-for` flag (promoted to
/// `RUSTLLAMA_TUNE_OPTIMIZE_FOR` at the Tune dispatch, so it also reaches the
/// `tune --all` subprocess stages) > a user-set `RUSTLLAMA_TUNE_OPTIMIZE_FOR` >
/// `[tuning].optimize_for`. An unrecognized value falls back to the default
/// (`Throughput`), so a typo never silently changes the objective.
fn resolve_optimize_for(cfg: &rustllama_config::Config) -> rustllama_tuner::OptimizeFor {
    use rustllama_tuner::OptimizeFor;
    if let Ok(v) = std::env::var("RUSTLLAMA_TUNE_OPTIMIZE_FOR") {
        if let Some(o) = OptimizeFor::parse(&v) {
            return o;
        }
    }
    OptimizeFor::parse(&cfg.tuning.optimize_for).unwrap_or_default()
}

/// CLI parity with the GUI Status page's "Tuner cache" panel:
/// print the per-device tuner state in human-readable form.
/// Returns Ok(()) regardless of whether a SYCL device is visible —
/// the no-device path prints a clear "rebuild with --features
/// sycl" hint rather than erroring.
///
/// `pub` so the dispatcher in `run()` can call it; also lets
/// integration tests drive the formatter against a tempdir-backed
/// cache via the lower-level helpers.
pub fn cmd_tuning_show(config_path: &std::path::Path) -> anyhow::Result<()> {
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    println!("rustllama tuning show");
    println!("  config              = {}", config_path.display());
    println!(
        "  auto_apply_placement = {}",
        cfg.tuning.auto_apply_placement
    );
    println!(
        "  auto_apply_batch_size= {}",
        cfg.tuning.auto_apply_batch_size
    );
    println!();

    let Some(cache_dir) = rustllama_tuner::default_cache_dir() else {
        println!(
            "no tuner cache directory resolvable — this is unusual; check that \
             %LOCALAPPDATA% / $XDG_DATA_HOME is writable, or set \
             [tuning].cache_dir in the config to an explicit path."
        );
        return Ok(());
    };
    println!("  cache dir           = {}", cache_dir.display());

    // The cache is keyed by the whole-system fingerprint now, so it resolves
    // on SYCL / CUDA / CPU hosts alike. The SYCL device (if any) is only shown
    // for context — its absence no longer hides the cache.
    let key = rustllama_tuner::system_fingerprint();
    match rustllama_tuner::fingerprint_active_device() {
        Some(fp) => {
            println!("  device              = {} ({})", fp.name, fp.slug());
            println!("  driver              = {}", fp.driver_ver);
            println!("  vram                = {} MiB", fp.vram_mb);
        }
        None => {
            println!("  device              = (no SYCL device — CUDA/CPU host)");
        }
    }
    println!("  cache key           = {key}");
    let cache_path = rustllama_tuner::cache_path_for(&cache_dir, &key);
    println!("  cache file          = {}", cache_path.display());

    let tuning = match rustllama_tuner::load_cache(&cache_dir, &key)? {
        Some(t) => t,
        None => {
            println!();
            println!("cache file not found — run `rustllama tune` to populate it:");
            println!("  rustllama tune                                # kernel-LWS sweep");
            println!(
                "  rustllama tune --placement --measure          # placement winner per model"
            );
            println!("  rustllama tune --batch-size                   # prefill chunk-size winner");
            return Ok(());
        }
    };

    println!();
    println!(
        "  last tuned          = {}",
        tuning.last_tuned.as_deref().unwrap_or("(never)")
    );
    println!("  kernel-LWS shapes   = {}", tuning.kernels.len());
    println!();

    println!("placement winners ({}):", tuning.placement.len());
    if tuning.placement.is_empty() {
        println!("  (none — run `rustllama tune --placement --measure` for a model to populate)");
    } else {
        for (model_key, plan) in &tuning.placement {
            println!("  {model_key:<40}  n_gpu_layers = {}", plan.n_gpu_layers);
        }
    }
    println!();
    println!(
        "per-model winners ({}; each model's own, over the system-wide values below):",
        tuning.model_winners.len()
    );
    if tuning.model_winners.is_empty() {
        println!("  (none — no model tuned since per-model winners were introduced)");
    } else {
        let mut models: Vec<_> = tuning.model_winners.iter().collect();
        models.sort_by(|a, b| a.0.cmp(b.0));
        for (model_key, w) in models {
            println!("  {model_key:<40}  {}", w.summary());
        }
    }
    println!();
    println!("system-wide winners (the most recent tune of any model; used for a model with no value of its own):");
    println!();
    println!("batch_size winner (the last tune's; a model reads only its own):");
    match tuning.batch_size {
        Some(b) => println!("  {b}"),
        None => {
            println!("  (none — run `rustllama tune --batch-size` to populate)")
        }
    }
    println!();
    println!("speculative winners:");
    match tuning.speculative_mtp {
        Some(b) => println!("  speculative_mtp = {b}"),
        None => println!("  speculative_mtp = (none — run `rustllama tune --speculative-mtp`)"),
    }
    match tuning.winner_tree_widths.as_ref() {
        Some(w) => println!("  tree_widths     = {w:?}"),
        None => println!("  tree_widths     = (none — run `rustllama tune --tree-widths`)"),
    }
    println!();
    // P16: numeric perf-knob axis winners + the objective they were ranked by.
    // "(none)" = no winner cached → the engine keeps the kernel's historical
    // default (byte-identical): crossover 256, min_flops 0, chunk 64.
    println!(
        "perf-knob winners (objective = {}):",
        cfg.tuning.optimize_for
    );
    match tuning.parallel_matvec_crossover {
        Some(v) => println!("  parallel_matvec_crossover = {v}"),
        None => println!(
            "  parallel_matvec_crossover = (none — default 256; run \
             `rustllama tune --parallel-matvec-crossover`)"
        ),
    }
    match tuning.matvec_min_flops {
        Some(v) => println!("  matvec_min_flops          = {v}"),
        None => println!(
            "  matvec_min_flops          = (none — default 0; run \
             `rustllama tune --matvec-min-flops`)"
        ),
    }
    match tuning.ssm_chunk {
        Some(v) => println!("  ssm_chunk                 = {v}"),
        None => println!(
            "  ssm_chunk                 = (none — default 64; run \
             `rustllama tune --ssm-chunk`)"
        ),
    }
    println!(
        "  auto_apply_perf_knobs     = {}",
        cfg.tuning.auto_apply_perf_knobs
    );
    println!();
    // The serve engine: CONTIGUOUS is the DEFAULT; the paged batching engine is
    // OPT-IN via an explicit `[server].fused_decode = true`. `batching_engine`
    // is the single-stream A/B winner MEASURED by `tune --batching` — now
    // ADVISORY: serve no longer auto-applies it (only an explicit `Some(true)`
    // selects paged).
    println!("batching (serve engine; contiguous default, paged opt-in):");
    match tuning.batching_engine.as_deref() {
        Some(e) => println!(
            "  batching_engine   = {e}  (tuner MEASURED single-stream {} faster/parity here; \
             advisory — set fused_decode = true to use paged)",
            if e == "contiguous" {
                "contiguous"
            } else {
                "paged (CB)"
            }
        ),
        None => println!(
            "  batching_engine   = (none — run `rustllama tune --batching` to measure; serve \
             defaults to the contiguous engine regardless)"
        ),
    }
    println!("  auto_apply_batching = {}", cfg.tuning.auto_apply_batching);
    let fused_src = match cfg.server.fused_decode {
        Some(true) => "explicit config: ON (paged, opt-in)".to_string(),
        Some(false) => "explicit config: OFF (contiguous)".to_string(),
        None => "unset ⇒ contiguous (default; paged is opt-in via fused_decode = true)".to_string(),
    };
    println!("  fused_decode      = {fused_src}");
    println!();
    // P16: the paged-KV evictor + USM-lock config keys (not swept — runtime
    // config; `[inference]`, env `RUSTLLAMA_KV_*` / `RUSTLLAMA_LOCK_USM*` wins).
    println!("paged-KV evictor / USM-lock config:");
    println!(
        "  kv_sliding_window = {} (0 = off)",
        cfg.inference.kv_sliding_window
    );
    println!(
        "  kv_heavy_hitter   = {} (0 = off)  sink = {}",
        cfg.inference.kv_heavy_hitter, cfg.inference.kv_heavy_sink
    );
    println!(
        "  lock_usm          = {}  budget = {} MB",
        cfg.inference.lock_usm, cfg.inference.lock_usm_mb
    );
    println!();
    // P19: flash-attn-v3 KV_TILE winners — the single global (env-applied) + the
    // ADAPTIVE per-kv_len-bucket winners (applied via the kernel's `tile_size`
    // param, read by `accel::fa_v3_tile_for`). "(none)" ⇒ the kernel keeps its
    // built-in env+kv_len heuristic (byte-identical). From `tune --flash-v3-kv-tile`.
    println!("flash-attn-v3 KV_TILE winners:");
    match tuning.flash_v3_kv_tile {
        Some(t) => println!("  flash_v3_kv_tile  = {t} (global / env-applied)"),
        None => println!("  flash_v3_kv_tile  = (none — run `rustllama tune --flash-v3-kv-tile`)"),
    }
    match tuning.flash_v3_kv_tile_by_bucket.as_ref() {
        Some(b) if b.len() == 3 => println!(
            "  per-kv_len-bucket = short(<512)={}  mid(512..4096)={}  long(>=4096)={}",
            b[0], b[1], b[2]
        ),
        _ => println!("  per-kv_len-bucket = (none — adaptive; byte-identical default)"),
    }
    println!();
    // On-device GPU-kernel verdicts (populated by `tune --validate-kernels`).
    // These are the auto-enable decisions the dispatch layer reads: `true` =
    // matched the CPU reference on this machine (and, for a perf-gated/lossy
    // probe, also faster), `false` = miscomputed / crashed / not-faster →
    // fail-closed OFF. A verdict absent from the map was never validated (or the
    // probe SKIPped for lack of the capability) and also reads as OFF.
    println!("kernel verdicts ({}):", tuning.kernel_verdicts.len());
    // T4: the build id the verdicts were stamped under. When it differs from the
    // CURRENT build (`{version}+{sycl}+{cuda}+{mlx}` kernel-source hashes), the
    // first-load self-heal re-runs `tune --validate-kernels` automatically.
    let cur_build = rustllama_tuner::kernel_build_id();
    let stamped = if tuning.kernel_build_id.is_empty() {
        "(unstamped — pre-T4 cache; will re-validate)".to_string()
    } else if tuning.kernel_build_id == cur_build {
        format!("{} (current)", tuning.kernel_build_id)
    } else {
        format!(
            "{} (STALE vs current {cur_build} — will re-validate)",
            tuning.kernel_build_id
        )
    };
    println!("  kernel_build_id   = {stamped}");
    if tuning.kernel_verdicts.is_empty() {
        println!("  (none — run `rustllama tune --validate-kernels` on a GPU host to populate)");
    } else {
        let mut keys: Vec<&String> = tuning.kernel_verdicts.keys().collect();
        keys.sort();
        for k in keys {
            let v = tuning.kernel_verdicts[k];
            println!(
                "  {k:<32} {}",
                if v { "ON  (pass)" } else { "off (fail-closed)" }
            );
        }
    }
    Ok(())
}

/// Drive the engine once per batch-size candidate, time the prefill
/// phase of a fixed-length synthetic prompt, pick the candidate with
/// the highest prefill tok/s.
///
/// Loads the model exactly once — `set_prefill_chunk_size` is a
/// cheap setter that takes effect on the next generate call.
///
/// Returns `Some(batch_size)` of the highest-throughput candidate,
/// or `None` if every candidate failed.
///
/// `pub` so integration tests can exercise the measurement loop
/// against synth fixtures.
pub fn measure_batch_size_candidates(
    model_path: &std::path::Path,
    candidates: &[usize],
    prompt_tokens: u32,
    repeats: u32,
    cfg: &rustllama_config::Config,
) -> anyhow::Result<Option<usize>> {
    use rustllama_engine::measurement::{
        measure_batch_size_candidates as engine_measure_batch, MeasurementConfig,
    };

    // Measure on the device-resident prefill path (f32 KV), where chunk size matters
    // — on a non-f32 serve the block is off and the chunk is ~irrelevant, so an
    // f32-chosen winner does no harm there.
    let kv_dtype = parse_kv_dtype("f32")?;
    let m_cfg = MeasurementConfig {
        kv_dtype,
        kv_cache_layout: cfg.inference.kv_cache_layout.clone(),
        flash_attention: cfg.inference.flash_attention,
        n_gpu_layers: cfg.inference.n_gpu_layers,
        optimize_for: rustllama_tuner::OptimizeFor::Throughput,
    };

    let report = engine_measure_batch(model_path, candidates, prompt_tokens, repeats, &m_cfg)?;

    println!("  model loaded in {:.1} ms", report.load_ms);
    println!();
    println!(
        "  {:>5}  {:>9}  {:>13}  {:>13}  notes",
        "batch", "warmup", "median pf tps", "p100 pf tps"
    );
    for c in &report.candidates {
        match (c.median_tps, c.max_tps, c.error.as_ref()) {
            (Some(med), Some(max), _) => {
                let star = if report.winner == Some(c.batch_size) && med >= report.winner_tps {
                    "  ★ best"
                } else {
                    ""
                };
                println!(
                    "  {:>5}  {:>7.0} ms  {med:>9.1} tps  {max:>9.1} tps {star}",
                    c.batch_size, c.warmup_ms,
                );
            }
            (_, _, Some(err)) => {
                println!(
                    "  {:>5}  {:>7.0} ms  {:>13}  {:>13}  {err}",
                    c.batch_size, c.warmup_ms, "—", "—"
                );
            }
            _ => {}
        }
    }
    println!();
    match report.winner {
        Some(b) => println!(
            "  → measured winner: batch_size = {b} at {:.1} prefill tok/s median",
            report.winner_tps
        ),
        None => println!("  → no candidate completed"),
    }
    Ok(report.winner)
}

/// Read just enough GGUF metadata to populate `ModelDims` + infer
/// the weight quant. Mirrors the inspector's metadata-key extraction
/// (architecture-qualified key with bare-key fallback for older
/// converters) but keeps the dependency surface tiny.
///
/// Quant detection scans the tensor table for the dominant
/// quantized weight format (Q4_K, Q5_K, Q8_0, F16) — matches what
/// llama.cpp + rustllama_hub's model-card path use to label the
/// model. Tensors at other dtypes (norms in F32, etc.) don't count
/// against the dominant pick.
///
/// `pub` so integration tests can exercise the metadata-extraction
/// path against synth fixtures without running the whole CLI.
pub fn read_dims_and_quant_from_gguf(
    path: &std::path::Path,
) -> anyhow::Result<(
    rustllama_tuner::placement::ModelDims,
    rustllama_tuner::placement::WeightQuant,
)> {
    use rustllama_gguf::{GgmlType, Gguf, MetadataValue};
    use rustllama_tuner::placement::{ModelDims, WeightQuant};

    let gguf = Gguf::open(path).map_err(|e| anyhow::anyhow!("open {}: {e}", path.display()))?;
    let arch = gguf
        .architecture()
        .ok_or_else(|| anyhow::anyhow!("GGUF has no general.architecture metadata"))?
        .to_string();

    let key = |k: &str| -> Option<u32> {
        let full = format!("{arch}.{k}");
        gguf.metadata_get(&full)
            .or_else(|| gguf.metadata_get(k))
            .and_then(MetadataValue::as_u32)
    };
    let n_layers =
        key("block_count").ok_or_else(|| anyhow::anyhow!("GGUF missing `{arch}.block_count`"))?;
    let d_model = key("embedding_length")
        .ok_or_else(|| anyhow::anyhow!("GGUF missing `{arch}.embedding_length`"))?;
    let d_ff = key("feed_forward_length")
        .ok_or_else(|| anyhow::anyhow!("GGUF missing `{arch}.feed_forward_length`"))?;
    let n_heads = key("attention.head_count")
        .ok_or_else(|| anyhow::anyhow!("GGUF missing `{arch}.attention.head_count`"))?;
    // GQA off → kv_heads == heads. Standard llama-family default.
    let n_kv_heads = key("attention.head_count_kv").unwrap_or(n_heads);
    // head_dim is implied as d_model / n_heads when the explicit key
    // isn't present — historic GGUFs predate the explicit field.
    let head_dim = key("attention.key_length")
        .or_else(|| key("rope.dimension_count"))
        .unwrap_or(d_model / n_heads.max(1));
    let vocab_size = gguf
        .metadata_get("tokenizer.ggml.tokens")
        .and_then(|v| match v {
            MetadataValue::Array(a) => Some(a.len() as u32),
            _ => None,
        })
        .ok_or_else(|| anyhow::anyhow!("GGUF missing tokenizer.ggml.tokens"))?;

    // MoE expert counts — zero on dense GGUFs.
    let n_experts = key("expert_count").unwrap_or(0);
    let n_experts_used = if n_experts >= 2 {
        key("expert_used_count").unwrap_or(1)
    } else {
        0
    };
    let n_experts_shared = if n_experts >= 2 {
        key("expert_shared_count").unwrap_or(0)
    } else {
        0
    };

    // Quant detection: tally bytes per dtype across the tensor
    // table, pick the dominant quantized one. Norms / biases in F32
    // are tiny and don't sway the pick. GgmlType doesn't implement
    // Ord (deliberate — enum ordering would be a footgun) so we
    // tally into a Vec keyed by the type's canonical name string.
    let mut bytes_by: Vec<(GgmlType, u64)> = Vec::new();
    for t in gguf.tensors() {
        match bytes_by.iter_mut().find(|(d, _)| *d == t.dtype) {
            Some(entry) => entry.1 += t.byte_size,
            None => bytes_by.push((t.dtype, t.byte_size)),
        }
    }
    let dominant = bytes_by
        .iter()
        .max_by_key(|(_, b)| *b)
        .map(|(t, _)| *t)
        .unwrap_or(GgmlType::F16);
    let quant = match dominant {
        GgmlType::Q4_K => WeightQuant::Q4_K_M,
        GgmlType::Q5_K => WeightQuant::Q5_K_M,
        GgmlType::Q8_0 => WeightQuant::Q8_0,
        GgmlType::F16 | GgmlType::Bf16 => WeightQuant::F16,
        // K-quants below 4-bit + IQ formats aren't in the tuner's
        // pricing table (v1 only models the four locked formats).
        // Approximate to the nearest priced quant so the user still
        // gets a sweep — log a warning so they know the estimate
        // is an over-approximation.
        other => {
            tracing::warn!(
                dtype = ?other,
                "tuner placement: dominant quant not in v1 pricing table — \
                 approximating as Q4_K_M (slight VRAM over-estimate)"
            );
            WeightQuant::Q4_K_M
        }
    };

    Ok((
        ModelDims {
            n_layers,
            d_model,
            d_ff,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            n_experts,
            n_experts_used,
            n_experts_shared,
        },
        quant,
    ))
}

/// How many accelerated-kernel verdicts are live for THIS build, for the bench headers.
/// Empty / stale ⇒ the verdict-gated fast paths (tensor cores, CUDA graphs, int-dot, CPU
/// W8A8 …) are fail-closed OFF and a bench measures the conservative path.
fn kernel_verdict_status() -> Option<String> {
    let dir = rustllama_tuner::default_cache_dir()?;
    let key = rustllama_tuner::system_fingerprint();
    let t = rustllama_tuner::load_cache(&dir, &key).ok()??;
    let passing = t.kernel_verdicts.values().filter(|v| **v).count();
    let total = t.kernel_verdicts.len();
    let stale =
        !t.kernel_verdicts.is_empty() && t.kernel_build_id != rustllama_tuner::kernel_build_id();
    let note = if stale {
        " (STALE build-id → fast paths OFF; run `tune --validate-kernels`)"
    } else if total == 0 {
        " (none validated → fast paths OFF; run `tune --validate-kernels`)"
    } else {
        ""
    };
    Some(format!("{passing}/{total} verdicts ON{note}"))
}

/// `doctor --kernel-bench`: see [`rustllama_models::kernel_bench`].
fn run_kernel_bench(
    config_path: &std::path::Path,
    backend: BenchBackend,
    formats: Vec<String>,
    (rows, cols, tokens): (usize, usize, usize),
    threads: Option<usize>,
) -> anyhow::Result<()> {
    if rows == 0 || cols == 0 || cols % 32 != 0 {
        anyhow::bail!(
            "--rows must be > 0 and --cols a positive multiple of 32 (got {rows} x {cols}; a              format whose blocks do not tile --cols is skipped)"
        );
    }
    use rustllama_models::kernel_bench as kb;
    let mut cfg = rustllama_config::load_with_profile(config_path, None).unwrap_or_default();
    rustllama_kernels_cpu::install_thread_pool(threads.unwrap_or(cfg.inference.threads as usize));
    apply_bench_backend(backend, &mut cfg.inference)?;
    if let Some(bad) = formats
        .iter()
        .find(|f| !kb::format_names().iter().any(|n| n.eq_ignore_ascii_case(f)))
    {
        anyhow::bail!(
            "unknown format {bad:?} (known: {})",
            kb::format_names().join(", ")
        );
    }
    let gpu = !matches!(backend, BenchBackend::Cpu | BenchBackend::Npu);
    let opts = kb::KernelBenchOpts {
        formats,
        m: rows,
        k: cols,
        n: tokens.max(2),
        // the CPU attention kernels are what a CPU run uses; on a GPU backend attention
        // runs inside the device-resident blocks (`model bench`)
        attention: !gpu,
        ..Default::default()
    };
    println!("rustllama kernel bench");
    println!(
        "  backend  = {}",
        bench_backend_report(backend, if gpu { 1 } else { 0 })
    );
    println!(
        "  cpu      = {}",
        rustllama_kernels_cpu::hostinfo::detect().summary()
    );
    println!(
        "  threads  = {}",
        rustllama_kernels_cpu::hostinfo::pool_threads()
    );
    println!(
        "  kernels  = {}",
        kernel_verdict_status().unwrap_or_else(|| "no tuner cache (fast paths OFF)".into())
    );
    println!(
        "  shapes   = matvec {m}x{k}, gemm {m}x{k}x{n}; best of {r} (matvec {r4})",
        m = opts.m,
        k = opts.k,
        n = opts.n,
        r = opts.reps,
        r4 = opts.reps * 4
    );
    if gpu {
        println!(
            "  note     = GPU rows go through the host dispatch (activations up, outputs down);"
        );
        println!(
            "             `model bench` measures the device-resident blocks. dev = where a row ran"
        );
    }
    println!();
    println!(
        "  {:<9} {:<13} {:>16} {:>12} {:>9} {:>9}  {}",
        "format", "op", "shape", "time", "GB/s", "GOPS", "dev"
    );
    kb::run(&opts, |r| {
        let time = if r.us >= 10_000.0 {
            format!("{:.2} ms", r.us / 1e3)
        } else {
            format!("{:.1} us", r.us)
        };
        println!(
            "  {:<9} {:<13} {:>16} {:>12} {:>9.1} {:>9.1}  {}",
            r.format,
            r.op,
            format!("{}x{}x{}", r.m, r.k, r.n),
            time,
            r.gbps,
            r.gops,
            r.device
        );
    });
    Ok(())
}

/// Restrict this process to `backend` (see [`BenchBackend`]): the other backends'
/// dispatch switches go off (env, read when each backend first initializes — so this
/// runs before the model loads), and a backend that is not present is an error.
fn apply_bench_backend(
    backend: BenchBackend,
    inf: &mut rustllama_config::InferenceConfig,
) -> anyhow::Result<()> {
    let off = |vars: &[&str]| {
        for v in vars {
            std::env::set_var(v, "0");
        }
    };
    const CUDA: &str = "RUSTLLAMA_CUDA_DISPATCH";
    const SYCL: &str = "RUSTLLAMA_SYCL_DISPATCH";
    const MLX: &str = "RUSTLLAMA_MLX_DISPATCH";
    const NPU: &str = "RUSTLLAMA_NPU_ENABLED";
    let sycl_gpus = || rustllama_kernels_sycl::device_count().unwrap_or(0);
    match backend {
        BenchBackend::Auto => {}
        BenchBackend::Cpu => {
            off(&[CUDA, SYCL, MLX, NPU]);
            inf.gpu_enabled = false;
            inf.npu_enabled = false;
        }
        BenchBackend::Cuda => {
            if rustllama_kernels_cuda::device_count() == 0 {
                anyhow::bail!("--backend cuda: no NVIDIA CUDA device is visible");
            }
            off(&[SYCL, MLX, NPU]);
            inf.npu_enabled = false;
        }
        BenchBackend::Sycl => {
            if sycl_gpus() == 0 {
                anyhow::bail!("--backend sycl: no SYCL GPU is visible");
            }
            off(&[CUDA, MLX, NPU]);
            inf.npu_enabled = false;
        }
        BenchBackend::Metal => {
            if rustllama_kernels_mlx::device_count() == 0 {
                anyhow::bail!("--backend metal: no Metal GPU is visible");
            }
            off(&[CUDA, SYCL, NPU]);
            inf.npu_enabled = false;
        }
        BenchBackend::Npu => {
            off(&[CUDA, SYCL, MLX]);
            inf.gpu_enabled = false;
            inf.npu_enabled = true;
            rustllama_models::accel::set_npu_offload_forced(true);
            if rustllama_models::accel::npu_offload_status().is_none() {
                anyhow::bail!(
                    "--backend npu: no usable NPU (Intel via OpenVINO, AMD via Ryzen AI / XRT)"
                );
            }
        }
    }
    Ok(())
}

/// The device(s) the bench actually runs on, for the header: names the GPU behind the
/// active dispatch (or why the run is on the CPU) and the NPU offload state.
fn bench_backend_report(requested: BenchBackend, n_gpu_layers: u32) -> String {
    use rustllama_models::accel;
    let req = format!("{requested:?}").to_lowercase();
    let mut s = if n_gpu_layers == 0 {
        "cpu".to_string()
    } else if accel::cuda_available() {
        let n = rustllama_kernels_cuda::device_count();
        let info = rustllama_kernels_cuda::device_info(0).ok();
        match info {
            Some(i) => format!(
                "cuda ({}{}, sm_{}{})",
                i.name,
                if n > 1 {
                    format!(" ×{n}")
                } else {
                    String::new()
                },
                i.compute_capability.0,
                i.compute_capability.1
            ),
            None => "cuda".to_string(),
        }
    } else if accel::mlx_available() {
        match rustllama_kernels_mlx::device_info(0) {
            Ok(i) => format!("metal ({})", i.name),
            Err(_) => "metal".to_string(),
        }
    } else if rustllama_kernels_sycl::device_count().unwrap_or(0) > 0
        && !std::env::var("RUSTLLAMA_SYCL_DISPATCH").is_ok_and(|v| v == "0")
    {
        match accel::first_enabled_sycl_device_index()
            .and_then(|d| rustllama_kernels_sycl::device_info(d).ok())
        {
            Some(i) => format!("sycl ({})", i.name),
            None => "sycl".to_string(),
        }
    } else {
        "cpu".to_string()
    };
    if let Some((vendor, on)) = accel::npu_offload_status() {
        s += &format!(
            " + npu {vendor} prefill offload {}",
            if on { "ON" } else { "off (no passing verdict)" }
        );
    }
    if requested != BenchBackend::Auto {
        s += &format!("   [requested: {req}]");
    }
    s
}

/// `model bench`'s sampler flags: each `None` keeps the argmax decode's value (temperature 0,
/// no top-k / top-p / min-p, no penalty, seed 0).
#[derive(Clone, Copy, Debug, Default)]
struct BenchSampling {
    temperature: Option<f32>,
    top_k: Option<u32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    seed: Option<u64>,
}

/// fields without writing to disk. The synthetic prompt is a
/// monotonic token sequence (1, 2, 3, …) clipped to the vocab — any
/// real model has a vocab in the thousands, so this exercises the
/// full pipeline without depending on a tokenizer.
#[allow(clippy::too_many_arguments)]
fn bench(
    config_path: &std::path::Path,
    profile: Option<&str>,
    model_override: Option<&str>,
    flash_override: Option<bool>,
    kv_dtype_override: Option<&str>,
    ctx_size_override: Option<usize>,
    prompt_tokens: u32,
    decode_tokens: u32,
    repeats: u32,
    backend: BenchBackend,
    threads: Option<usize>,
    samp: BenchSampling,
    strata_path: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    use rustllama_engine::{ContiguousEngine, SamplingParams};

    let mut cfg = rustllama_config::load_with_profile(config_path, profile)?;
    // The CPU pool is built once per process, before the first parallel kernel.
    rustllama_kernels_cpu::install_thread_pool(threads.unwrap_or(cfg.inference.threads as usize));
    let model_path = effective_model_path(model_override.map(str::to_string), &cfg, config_path)?;
    let ctx_size = ctx_size_override
        .unwrap_or_else(|| resolve_config_ctx(cfg.inference.ctx_size, &model_path) as usize);
    // An AUTO ctx (no --ctx-size, config 0) is fitted to memory below, as serve does.
    let auto_ctx = ctx_size_override.is_none() && cfg.inference.ctx_size == 0;

    // T0a (measurement fairness): make `bench` measure what `serve` actually runs.
    // `serve` force-runs the first-load autotune before load — it populates
    // placement / kv_dtype / flash / spec winners AND the `kernel_verdicts` that
    // gate the tensor-core / CUDA-graph / int-dot fast paths. `bench` historically
    // skipped it, so a fresh bench measured the FAIL-CLOSED default path (all
    // accelerated kernels OFF) — the "rustllama looks ~2x slower" trap. Mirror
    // serve: autotune this model first (idempotent — skips when already tuned; a
    // GGUF-less model DIRECTORY has no GGUF to tune via the subprocess path, so
    // skip there). Explicit `--kv-dtype` / `--flash` overrides still WIN below, so
    // an A/B of a specific setting is unaffected.
    if !rustllama_gguf::is_non_gguf_dir(&model_path) {
        rustllama_server::maybe_first_load_autotune(&model_path, true);
    }
    // After the autotune (its subprocess must not inherit a single-backend env and
    // bank that as the system's winners), before anything touches a device.
    apply_bench_backend(backend, &mut cfg.inference)?;
    // This model's own tuner winners (over the system-wide ones).
    let tuned_key = rustllama_tuner::model_key(&model_path);

    // KV dtype precedence: explicit `--kv-dtype` override → tuner-cache winner
    // (auto_apply_kv_dtype) → config default. The cache tier is the T0a addition so
    // bench honors the tuned winner exactly as serve does.
    let kv_dtype_str = match kv_dtype_override {
        Some(s) => s.to_string(),
        None => kv_dtype_from_cache_or_default(cfg.tuning.auto_apply_kv_dtype, &tuned_key)
            .unwrap_or_else(|| cfg.inference.resolved_kv_dtype().to_string()),
    };
    let kv_dtype = parse_kv_dtype(&kv_dtype_str)?;
    // Fit an AUTO window to memory exactly as serve does, once the backend is chosen.
    let ctx_size = if auto_ctx {
        let (capped, note) = vram_capped_auto_ctx(
            ctx_size as u32,
            &model_path,
            host_kv_bytes_per_32(&kv_dtype_str),
        );
        if let Some(note) = note {
            tracing::warn!(model = %model_path.display(), "{note}");
        }
        capped as usize
    } else {
        ctx_size
    };
    // Flash precedence mirrors kv_dtype: `--flash` override → tuner winner → config.
    let flash_enabled = match flash_override {
        Some(b) => b,
        None => {
            flash_attention_from_cache_or_default(cfg.tuning.auto_apply_flash_attention, &tuned_key)
                .unwrap_or(cfg.inference.flash_attention)
        }
    };

    println!("rustllama bench");
    println!("  model         = {}", model_path.display());
    if let Some(s) = strata_path {
        println!("  strata        = {} (.strata expert container)", s.display());
    }
    println!("  ctx_size      = {ctx_size}");
    println!("  kv_dtype      = {kv_dtype_str}");
    println!("  flash         = {flash_enabled}");
    println!("  prompt_tokens = {prompt_tokens}");
    println!("  decode_tokens = {decode_tokens}");
    println!("  repeats       = {repeats}");
    // T0a self-documenting banner: how many accelerated-kernel verdicts are live
    // for THIS build. Empty / stale ⇒ the TC / CUDA-graph / int-dot fast paths are
    // fail-closed OFF, so the numbers below are the conservative path — re-run
    // `tune --validate-kernels` (every rebuild re-stamps the build id).
    if let Some(s) = kernel_verdict_status() {
        println!("  kernel paths  = {s}");
    }
    println!();

    // Same memory-knob promotion as `serve` — bench is the A/B tool
    // for the expert cache / pagelock / zero-copy settings, so it
    // must load the model under the same env the server would.
    promote_memory_env_from_config(&cfg.inference, &cfg.tuning, &tuned_key);
    let load_start = std::time::Instant::now();
    // Use the strata-aware load path when --strata is provided (Compact Qwen4).
    let mut cpu = if let Some(strata) = strata_path {
        ContiguousEngine::load_with_options_layout_page_size_lora_ple_and_strata(
            &model_path,
            ctx_size,
            true,
            kv_dtype,
            &cfg.inference.kv_cache_layout,
            cfg.inference.kv_page_size,
            None, // no LoRA for bench
            cfg.inference.ple_path.as_deref().map(std::path::Path::new),
            Some(strata),
        )
    } else {
        ContiguousEngine::load_with_options_and_layout(
            &model_path,
            ctx_size,
            true,
            kv_dtype,
            &cfg.inference.kv_cache_layout,
        )
    }
    .map_err(|e| anyhow::anyhow!("load failed: {e}"))?;
    cpu.set_flash_attention(flash_enabled);
    // Resolve `n_gpu_layers` the SAME way `serve` does, rather than passing the
    // raw config value. A fresh config's AUTO sentinel (N_GPU_LAYERS_AUTO = 999)
    // is NOT a layer count: the engine's per-tensor device plan (VRAM-fit /
    // measured-perf heat) is installed only when AUTO is resolved through
    // `auto_place_heat`. Handing the sentinel straight to `set_n_gpu_layers`
    // left the model all-CPU, so bench silently measured the WRONG device (looked
    // like a 2x "regression" that was really a CPU run). Precedence mirrors the
    // serve load path: hard GPU-fit guardrail → explicit override → cached tuner
    // winner → AUTO heat/VRAM-fit.
    let placement_opts = rustllama_engine::placement_auto::AutoPlacementOpts {
        cpu_enabled: cfg.inference.cpu_enabled,
        gpu_enabled: cfg.inference.gpu_enabled,
        vram_only: cfg.inference.vram_only,
        ..Default::default()
    };
    let override_n = if cfg.inference.gpu_enabled {
        cfg.inference.n_gpu_layers_override()
    } else {
        None
    };
    let model_key = rustllama_tuner::model_key(&model_path);
    let cached_placement = cfg
        .tuning
        .auto_apply_placement
        .then(|| placement_cache_lookup(&model_key))
        .flatten();
    let force_gpu_fit = !cfg.inference.cpu_enabled || cfg.inference.vram_only;
    // Pipeline parallelism takes precedence over an explicit / cached layer count, as
    // on the serve path: the heat planner's pp branch splits the layers into per-GPU
    // stages and installs the plan (without it the bench ran everything on GPU 0).
    let applied_n_gpu_layers = if rustllama_models::accel::multi_gpu_mode_is_pipeline()
        || cpu.moe_pipeline()
        || cpu.has_own_forward()
    {
        let decision = cpu.auto_place_heat(&placement_opts);
        if let Some(err) = &decision.placement_error {
            anyhow::bail!(
                "pipeline placement failed for {}: {err}",
                model_path.display()
            );
        }
        tracing::info!(
            n_gpu_layers = decision.n_gpu_layers,
            pipeline = rustllama_models::accel::multi_gpu_plan_spans_devices(),
            reason = %decision.reason,
            "bench placement: multi-GPU pipeline"
        );
        decision.n_gpu_layers
    } else if force_gpu_fit {
        cpu.auto_place_heat(&placement_opts).n_gpu_layers
    } else if let Some(n) = override_n {
        n
    } else if cpu.moe_expert_placement().is_some() {
        // As on the serve path: the engine split this MoE model's experts between the
        // GPU and the host; every layer and the LM head run on the GPU.
        cpu.n_layers() as u32 + 1
    } else if let Some(n) = cached_placement {
        n
    } else {
        cpu.auto_place_heat(&placement_opts).n_gpu_layers
    };
    if applied_n_gpu_layers != cfg.inference.n_gpu_layers {
        tracing::info!(
            configured = cfg.inference.n_gpu_layers,
            applied = applied_n_gpu_layers,
            "bench placement: resolved n_gpu_layers (AUTO → VRAM-fit/heat plan)"
        );
    }
    // GPUs disabled (`gpu_enabled = false`, `--backend cpu|npu`): no layer is offloaded,
    // whatever a cached placement says.
    let applied_n_gpu_layers = if cfg.inference.gpu_enabled {
        applied_n_gpu_layers
    } else {
        0
    };
    cpu.set_n_gpu_layers(applied_n_gpu_layers);
    cpu.set_prefix_cache(false); // bench is comparable across repeats only without prefix reuse

    // T0a: apply the same speculative winners `serve` applies, through the shared
    // `TunerWinners::apply_to` — the per-model best-drafter winner drives the
    // mutual-exclusion enable/disable, with the config flags as the fallback when
    // no cached winner exists. Draft-model spec + CacheBlend are serve-only (bench
    // loads no second model and runs with prefix cache off), so both stay `None`.
    let spec_ngram = cfg.inference.speculative_ngram.then(|| {
        rustllama_engine::speculative::NgramDrafterConfig {
            n_match: cfg.inference.ngram_n_match as usize,
            n_draft: cfg.inference.ngram_n_draft as usize,
            ..Default::default()
        }
    });
    let spec_lookahead = cfg.inference.speculative_lookahead.then(|| {
        rustllama_engine::speculative::LookaheadDrafterConfig {
            ngram: cfg.inference.lookahead_ngram as usize,
            window: cfg.inference.lookahead_window as usize,
            ..Default::default()
        }
    });
    let applied_mtp = if cfg.tuning.auto_apply_speculative_mtp {
        speculative_mtp_from_cache_or_default(true, &tuned_key)
            .unwrap_or(cfg.inference.speculative_mtp)
    } else {
        cfg.inference.speculative_mtp
    };
    let spec_tree = cfg.inference.speculative_tree.then(|| {
        tree_widths_from_cache_or_default(cfg.tuning.auto_apply_tree_widths, &tuned_key)
            .unwrap_or_else(|| cfg.inference.speculative_tree_widths.clone())
    });
    let spec_strategy_winner =
        spec_strategy_from_cache_or_default(cfg.tuning.auto_apply_spec_strategy, &model_key);
    rustllama_engine::tuner_apply::TunerWinners {
        draft: None,
        ngram: spec_ngram,
        lookahead: spec_lookahead,
        mtp: applied_mtp,
        tree_widths: spec_tree,
        spec_strategy: spec_strategy_winner,
        cacheblend_ratio: None,
    }
    .apply_to(&mut cpu);
    // T5e — SuffixDecoding (config flag; TODO(T5e follow-up): fold into
    // SpecStrategy + TunerWinners mutual-exclusion). Applied after the winners.
    if cfg.inference.speculative_suffix {
        cpu.set_suffix_speculative(Some(rustllama_engine::speculative::SuffixDrafterConfig {
            n_min_match: cfg.inference.suffix_n_min_match as usize,
            n_draft: cfg.inference.suffix_n_draft as usize,
            max_match: cfg.inference.suffix_max_match as usize,
            q: 0.5,
        }));
    }
    // T5d — self-speculative / early-exit (head-free, dense-only). TODO(T5d
    // follow-up): SpecStrategy::SelfSpec + TunerWinners mutual-exclusion.
    if cfg.inference.speculative_self {
        cpu.set_self_speculative(Some(rustllama_engine::speculative::SelfSpecConfig {
            exit_layer: cfg.inference.self_exit_layer as usize,
            n_draft: cfg.inference.self_n_draft as usize,
        }));
    }
    // Apply the tuned prefill chunk size (= [inference].batch_size) exactly as
    // serve does, so `model bench` measures the served prefill path. Cache winner
    // (auto_apply_batch_size) > config default; the env override below still wins.
    let applied_batch_size = batch_size_from_cache_or_default(
        cfg.inference.batch_size,
        cfg.tuning.auto_apply_batch_size,
        &tuned_key,
    );
    cpu.set_prefill_chunk_size(applied_batch_size as usize);
    // pp-chunk perf A/B knob (temporary experiment — env-gated, default off).
    // `bench` otherwise inherits the engine's DEFAULT_PREFILL_CHUNK (512), so a
    // 2048-token prefill runs as 4×512 chunks and the Q4_K GEMM / flash-attn
    // prefill always launch at N=512. Overriding the chunk lets us A/B whether
    // the 32%-occupancy GEMM is wave-quantization-limited at N=512 (one N=2048
    // launch → 4× the blocks/waves) and how flash-attn prefill scales with a
    // wider query tile. Mathematically equivalent to chunked prefill (causal
    // within-chunk + prior-chunk KV), modulo fp accumulation order.
    if let Ok(s) = std::env::var("RUSTLLAMA_PREFILL_CHUNK") {
        if let Ok(n) = s.parse::<usize>() {
            if n > 0 {
                cpu.set_prefill_chunk_size(n);
                println!("  prefill_chunk = {n} (env override)");
            }
        }
    }
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    println!("  load          = {load_ms:.1} ms");
    // Make the device placement explicit so a CPU-vs-GPU run is never
    // mistaken for a kernel regression (the AUTO-sentinel trap).
    if applied_n_gpu_layers == u32::MAX {
        // A per-layer forward (gen_arch SeqModel): it sized its own GPU cutoff at load.
        println!("  n_gpu_layers  = the model's own (per-layer forward)");
    } else {
        println!(
            "  n_gpu_layers  = {applied_n_gpu_layers} / {} total",
            cpu.n_layers()
        );
    }
    println!(
        "  backend       = {}",
        bench_backend_report(backend, applied_n_gpu_layers)
    );
    println!(
        "  cpu           = {}",
        rustllama_kernels_cpu::hostinfo::detect().summary()
    );
    println!(
        "  threads       = {}",
        rustllama_kernels_cpu::hostinfo::pool_threads()
    );
    // Surface MoE info post-load so users comparing MoE vs dense
    // tok/s rows can see at a glance which row is which.
    if let Some(moe) = cpu.llama_config().moe.as_ref() {
        let shared = moe.n_experts_shared;
        if shared > 0 {
            println!(
                "  moe           = {} routed, top-{}, {shared} shared",
                moe.n_experts, moe.n_experts_used,
            );
        } else {
            println!(
                "  moe           = {} routed, top-{}",
                moe.n_experts, moe.n_experts_used,
            );
        }
    }

    // Synthetic prompt: monotonic ids (1, 2, 3, …) clipped to vocab.
    let vocab = cpu.vocab_size() as i32;
    let prompt_ids: Vec<i32> = (0..prompt_tokens as i32)
        .map(|i| 1 + (i % (vocab - 1)))
        .collect();

    // Deterministic / greedy sampling for the bench. We override
    // only the fields that need to differ from `Default` rather
    // than enumerating every field — the struct has grown over
    // time (mirostat, logprobs, grammar, ...) and the bench
    // doesn't care about most of them.
    // `--temperature` etc. replace the argmax (`tune --pipe-decode`'s sampled arms).
    let sampling = SamplingParams {
        temperature: samp.temperature.unwrap_or(0.0),
        top_p: samp.top_p.unwrap_or(1.0),
        top_k: samp.top_k.unwrap_or(0),
        min_p: samp.min_p.unwrap_or(0.0),
        typical_p: 1.0,
        repeat_penalty: samp.repeat_penalty.unwrap_or(1.0),
        presence_penalty: samp.presence_penalty.unwrap_or(0.0),
        frequency_penalty: samp.frequency_penalty.unwrap_or(0.0),
        seed: samp.seed.unwrap_or(0),
        max_tokens: decode_tokens,
        stop: Vec::new(),
        ..SamplingParams::default()
    };

    let mut prefill_ms = Vec::with_capacity(repeats as usize);
    let mut decode_tps = Vec::with_capacity(repeats as usize);
    let mut wall_ms = Vec::with_capacity(repeats as usize);

    rustllama_kernels_cuda::phase_prof::reset(); // RUSTLLAMA_PHASE_PROFILE accounting
    let mut last_generated: Vec<u32> = Vec::new();
    let pipe_steps0 = rustllama_models::pipe_decode::device_steps();
    let redraws0 = rustllama_models::pipe_decode::redraws();
    
    // Check if speculative decoding should be used (RUSTLLAMA_BENCH_SPEC=1)
    let use_spec = std::env::var("RUSTLLAMA_BENCH_SPEC").is_ok();
    
    // Try MTP first (more effective), fall back to ngram
    let mtp_enabled = if use_spec { cpu.mtp_speculative() } else { false };
    let ngram_cfg = if use_spec && !mtp_enabled {
        cpu.ngram_speculative()
    } else {
        None
    };
    
    for r in 0..repeats {
        cpu.clear_prefix_cache();
        // Profile the LAST run only: earlier runs carry one-time warm-up (allocs, staging).
        if rustllama_kernels_cuda::phase_prof::enabled() {
            rustllama_kernels_cuda::phase_prof::reset();
        }
        let t = std::time::Instant::now();
        
        if mtp_enabled {
            // Use MTP speculative decoding (returns TokenStream, collect synchronously)
            let mut stream = match cpu.speculate_mtp_stream_from_ids(
                prompt_ids.to_vec(),
                sampling.clone(),
                None,  // No tree widths, use default linear MTP
            ) {
                Ok(s) => s,
                Err(e) => return Err(anyhow::anyhow!("MTP speculative generate failed: {e}")),
            };
            
            let mut generated = Vec::new();
            use futures::StreamExt as _;
            let result = futures::executor::block_on(async {
                while let Some(item) = stream.next().await {
                    match item {
                        Ok(token) => generated.push(token.id),
                        Err(e) => return Err(anyhow::anyhow!("MTP stream error: {e}")),
                    }
                }
                Ok(())
            });
            
            result.map_err(|e| anyhow::anyhow!("MTP decode failed: {e}"))?;
            last_generated = generated;
        } else if let Some(cfg) = ngram_cfg {
            // Use speculative decoding path (returns TokenStream, collect synchronously)
            let mut stream = match cpu.speculate_ngram_stream_from_ids(
                prompt_ids.to_vec(),
                cfg,
                sampling.clone(),
            ) {
                Ok(s) => s,
                Err(e) => return Err(anyhow::anyhow!("speculative generate failed: {e}")),
            };
            
            let mut generated = Vec::new();
            use futures::StreamExt as _;
            let result = futures::executor::block_on(async {
                while let Some(item) = stream.next().await {
                    match item {
                        Ok(token) => generated.push(token.id),
                        Err(e) => return Err(anyhow::anyhow!("stream error: {e}")),
                    }
                }
                Ok(())
            });
            
            result.map_err(|e| anyhow::anyhow!("speculative decode failed: {e}"))?;
            last_generated = generated;
        } else {
            // Classic synchronous path
            eprintln!("[DEBUG] About to call generate_token_ids with {} prompt tokens, decoding {} tokens", 
                prompt_ids.len(), decode_tokens);
            last_generated = cpu
                .generate_token_ids(&prompt_ids, decode_tokens, &sampling)
                .map_err(|e| anyhow::anyhow!("generate failed: {e}"))?;
            eprintln!("[DEBUG] generate_token_ids returned {} tokens", last_generated.len());
        }
        
        let wall = t.elapsed().as_secs_f64() * 1000.0;
        let stats = cpu.last_request_stats();
        eprintln!("[DEBUG] Stats: prefill_ms={} decode_ms={} decode_forwards={}", 
            stats.prefill_ms, stats.decode_ms, stats.decode_forwards());
        let pf_ms = stats.prefill_ms;
        let dc_ms = stats.decode_ms;
        let tok_s = if dc_ms > 0.0 {
            (stats.decode_forwards() as f64) / (dc_ms / 1000.0)
        } else {
            0.0
        };
        println!(
            "  run {:>2}/{:<2}  prefill = {pf_ms:>8.1} ms  decode = {dc_ms:>8.1} ms  ({tok_s:>6.2} tok/s)  wall = {wall:>8.1} ms",
            r + 1,
            repeats,
        );
        prefill_ms.push(pf_ms);
        decode_tps.push(tok_s);
        wall_ms.push(wall);
    }

    fn stats(label: &str, mut xs: Vec<f64>, unit: &str) {
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = xs.len();
        let min = xs[0];
        let max = xs[n - 1];
        let median = if n % 2 == 1 {
            xs[n / 2]
        } else {
            (xs[n / 2 - 1] + xs[n / 2]) / 2.0
        };
        println!("  {label:<14}: min {min:>8.2} {unit}  median {median:>8.2} {unit}  max {max:>8.2} {unit}");
    }
    println!();
    if rustllama_models::accel::bench_prefill_no_head() {
        println!("  (--no-head: prefill without the last token's LM head, as llama-bench's ppN)");
    }
    stats("prefill", prefill_ms, "ms");
    stats("decode", decode_tps, "tok/s");
    stats("wall", wall_ms, "ms");
    // Which element type the CUDA attention K/V mirror ran at (`tune --kv-mirror-f16`
    // reads it from its arms' output).
    if rustllama_models::accel::kv_mirror_f16_hits() > 0 {
        println!("  kv mirror     : f16");
    }
    // The greedy tokens of the last run (FNV-1a over their ids) — `tune --pipe-decode`
    // compares its two arms' — and how many decode steps kept their token on the device.
    let fnv = last_generated
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, &t| {
            (h ^ t as u64).wrapping_mul(0x0000_0100_0000_01b3)
        });
    println!("  tokens        : {fnv:016x} ({})", last_generated.len());
    let pipe_steps = rustllama_models::pipe_decode::device_steps() - pipe_steps0;
    if pipe_steps > 0 {
        let redraws = rustllama_models::pipe_decode::redraws() - redraws0;
        println!("  pipelined     : {pipe_steps} device steps, {redraws} redrawn");
    }
    // Phase profiler (RUSTLLAMA_PHASE_PROFILE=1): per-call matvec H2D/kernel/D2H
    // split, batched=prefill GEMM vs single=decode matvec — localizes the
    // host-in/host-out transfer overhead vs actual compute.
    let phase = rustllama_kernels_cuda::phase_prof::dump();
    if !phase.is_empty() {
        println!();
        println!("{phase}");
    }
    // MoE tiered-expert engine: how many matvecs ran against a promoted
    // (device-resident) expert during the bench. Non-zero confirms the
    // (auto-enabled) device tier actually engaged (vs silently falling back);
    // omitted when 0 so non-MoE / non-promoted benches stay quiet.
    let dev_resident = rustllama_engine::moe_dev_resident_hits();
    if dev_resident > 0 {
        println!();
        println!("  moe device-resident expert matvecs = {dev_resident}");
    }
    Ok(())
}

/// Map a `kv_dtype` config string to the enum the engine expects.
/// Accepts common spellings:
///   - `""` / `"f32"` / `"fp32"` / `"float32"` → `F32` (default).
///   - `"f16"` / `"fp16"` / `"float16"` → `F16`; `"bf16"` / `"bfloat16"`
///     → `Bf16` (M6: 2-byte half KV, the mid-range option).
///   - `"q8"` / `"q8_0"` / `"int8"` → `Q8_0` (per-row 8-bit + scale).
///   - `"tq1"` / `"tq2"` / `"tq4"` / `"tq8"` → TurboQuant
///     (Walsh–Hadamard rotation + uniform N-bit quant).
///   - `"nvfp4"` → NVIDIA NVFP4 (E2M1 + per-block FP8 scale).
fn parse_kv_dtype(s: &str) -> anyhow::Result<rustllama_engine::KvDtype> {
    let lower = s.to_ascii_lowercase();
    if matches!(lower.as_str(), "" | "f32" | "fp32" | "float32") {
        return Ok(rustllama_engine::KvDtype::F32);
    }
    if matches!(lower.as_str(), "q8" | "q8_0" | "int8") {
        return Ok(rustllama_engine::KvDtype::Q8_0);
    }
    if let Some(dtype) = rustllama_engine::KvDtype::parse(&lower) {
        return Ok(dtype);
    }
    anyhow::bail!("unknown kv_dtype `{s}` (expected: f32, f16, bf16, q8_0, q4_0, tq1, tq2, tq4, tq8, nvfp4, mxfp4, mxfp6, mxfp8)");
}

// ----- chat history (unified sessions + conversations) -----

/// Route a `rustllama chat <sub>` history command to the right store: a
/// purely-numeric identifier is a GUI conversation (sqlite, `history`
/// feature); anything else is a saved-session name (file-backed).
fn run_chat_history(cmd: ChatCmd) -> anyhow::Result<()> {
    match cmd {
        ChatCmd::List { json } => chat_history_list(json),
        ChatCmd::Search {
            query,
            name,
            case_sensitive,
        } => sessions_search(&query, case_sensitive, name.as_deref()),
        ChatCmd::Show { id, format } => match id.parse::<i64>() {
            Ok(cid) => {
                #[cfg(feature = "history")]
                {
                    conv_show(cid, &format)
                }
                #[cfg(not(feature = "history"))]
                {
                    let _ = &format;
                    anyhow::bail!(no_history_feature_msg(cid))
                }
            }
            Err(_) => sessions_show(&id, &format),
        },
        ChatCmd::Delete { id } => match id.parse::<i64>() {
            Ok(cid) => {
                #[cfg(feature = "history")]
                {
                    conv_delete(cid)
                }
                #[cfg(not(feature = "history"))]
                {
                    anyhow::bail!(no_history_feature_msg(cid))
                }
            }
            Err(_) => sessions_delete(&id),
        },
        ChatCmd::Export { id, format, out } => match id.parse::<i64>() {
            Ok(cid) => {
                #[cfg(feature = "history")]
                {
                    conv_export(cid, &format, out.as_deref())
                }
                #[cfg(not(feature = "history"))]
                {
                    let _ = (&format, &out);
                    anyhow::bail!(no_history_feature_msg(cid))
                }
            }
            Err(_) => sessions_export(&id, &format, out.as_deref()),
        },
    }
}

/// Message for the slim (no-`history`) build when a numeric id targets the
/// sqlite conversation store that isn't compiled in.
#[cfg(not(feature = "history"))]
fn no_history_feature_msg(id: i64) -> String {
    format!(
        "conversation {id}: this build was compiled without the `history` \
         feature (sqlite conversation store unavailable). Use a saved-session \
         name, or a default-features build."
    )
}

/// `chat list` — a unified view over both stores: file-backed saved
/// sessions (name-keyed) and, when the `history` feature is on, the GUI's
/// sqlite conversations (id-keyed). Prints each store as its own labeled
/// section so the two identifier spaces stay clear.
fn chat_history_list(json: bool) -> anyhow::Result<()> {
    if json {
        // Two labeled JSON arrays (one per store) rather than one blob —
        // the identifier spaces (name vs numeric id) are distinct.
        println!("// saved sessions");
        sessions_list(true)?;
        #[cfg(feature = "history")]
        {
            println!("// conversations");
            conv_list(true)?;
        }
    } else {
        println!("== Saved sessions (resume/show by name) ==");
        sessions_list(false)?;
        #[cfg(feature = "history")]
        {
            println!("\n== Conversations (resume/show by numeric id) ==");
            conv_list(false)?;
        }
    }
    Ok(())
}

/// Load a saved chat's transcript for `chat --resume`. A numeric id is a
/// GUI conversation (needs the `history` feature); anything else is a
/// saved-session name. Returns `(messages, model_hint)` — the hint is the
/// model the session was saved with, used when `--model` isn't given.
fn load_resumable_chat(
    id_or_name: &str,
) -> anyhow::Result<(Vec<rustllama_client::ChatMessage>, Option<String>)> {
    use rustllama_client::ChatMessage;
    if let Ok(cid) = id_or_name.parse::<i64>() {
        #[cfg(feature = "history")]
        {
            let store = open_conv_store()?;
            let conv = store
                .get_conversation(cid)?
                .ok_or_else(|| anyhow::anyhow!("conversation {cid} not found"))?;
            let msgs = conv
                .messages
                .into_iter()
                .map(|m| ChatMessage {
                    role: m.role,
                    content: m.content,
                })
                .collect();
            return Ok((msgs, None));
        }
        #[cfg(not(feature = "history"))]
        {
            anyhow::bail!(no_history_feature_msg(cid));
        }
    }
    let session =
        session::load(id_or_name).map_err(|e| anyhow::anyhow!("resume `{id_or_name}`: {e}"))?;
    Ok((session.messages, Some(session.model)))
}

// ----- sessions -----

fn sessions_list(json: bool) -> anyhow::Result<()> {
    let entries = session::list().map_err(|e| anyhow::anyhow!(e))?;
    if json {
        println!("{}", serde_json::to_string_pretty(&entries)?);
        return Ok(());
    }
    if entries.is_empty() {
        println!("(no saved sessions)");
        return Ok(());
    }
    println!("{:<32} {:<24} {:>5}  UPDATED_AT", "NAME", "MODEL", "MSGS");
    for e in entries {
        let model = if e.model.len() > 24 {
            format!("{}…", &e.model[..23])
        } else {
            e.model
        };
        println!(
            "{:<32} {:<24} {:>5}  {}",
            e.name, model, e.message_count, e.updated_at
        );
    }
    Ok(())
}

fn sessions_show(name: &str, format: &str) -> anyhow::Result<()> {
    let session = session::load(name).map_err(|e| anyhow::anyhow!(e))?;
    match format {
        "markdown" => {
            print!("{}", session::render_markdown(&session));
        }
        _ => {
            println!(
                "session `{}`  model={}  messages={}",
                session.name,
                session.model,
                session.messages.len()
            );
            println!(
                "created_at={}  updated_at={}",
                session.created_at, session.updated_at
            );
            println!("---");
            for m in &session.messages {
                println!("[{}]", m.role);
                println!("{}", m.content);
                println!();
            }
        }
    }
    Ok(())
}

fn sessions_search(
    query: &str,
    case_sensitive: bool,
    name_filter: Option<&str>,
) -> anyhow::Result<()> {
    if query.is_empty() {
        anyhow::bail!("search query must not be empty");
    }
    let hits =
        session::search(query, case_sensitive, name_filter).map_err(|e| anyhow::anyhow!(e))?;
    if hits.is_empty() {
        println!("(no matches)");
        return Ok(());
    }
    let mut current_session: Option<String> = None;
    for h in &hits {
        if current_session.as_deref() != Some(h.session_name.as_str()) {
            println!(
                "\n=== {} (updated_at={}) ===",
                h.session_name, h.session_updated_at
            );
            current_session = Some(h.session_name.clone());
        }
        println!("  [{}] msg #{}", h.role, h.message_index);
        // Indent the snippet by 4 so multi-line matches are visually
        // attached to the message header above.
        for line in h.snippet.lines() {
            println!("    {line}");
        }
    }
    println!("\n{} match(es) across {} session(s)", hits.len(), {
        let mut names = hits
            .iter()
            .map(|h| h.session_name.as_str())
            .collect::<Vec<_>>();
        names.sort();
        names.dedup();
        names.len()
    });
    Ok(())
}

fn sessions_delete(name: &str) -> anyhow::Result<()> {
    session::delete(name).map_err(|e| anyhow::anyhow!(e))?;
    println!("deleted session `{name}`");
    Ok(())
}

fn sessions_export(name: &str, format: &str, out: Option<&std::path::Path>) -> anyhow::Result<()> {
    let session = session::load(name).map_err(|e| anyhow::anyhow!(e))?;
    let content = match format {
        "json" => serde_json::to_string_pretty(&session)?,
        _ => session::render_markdown(&session),
    };
    match out {
        Some(path) => {
            std::fs::write(path, &content)?;
            println!("exported `{name}` → {}", path.display());
        }
        None => print!("{content}"),
    }
    Ok(())
}

// ----- models -----

fn models_list() -> anyhow::Result<()> {
    let cache_dir = rustllama_hub::default_cache_dir()
        .ok_or_else(|| anyhow::anyhow!("could not resolve cache dir"))?;
    // `list_cached_models` surfaces cached GGUF files AND MLX model
    // directories (mlx-lm / mlx-community layout), so both show up here and
    // can be loaded on the running server by name.
    let entries = rustllama_hub::list_cached_models(&cache_dir)?;
    if entries.is_empty() {
        println!("(no cached models in {})", cache_dir.display());
        return Ok(());
    }
    println!("{:<48} {:>10}  PATH", "NAME", "SIZE_MB");
    for entry in entries {
        // GGUF = the file size; MLX dir = the sum of its `*.safetensors`
        // shards (the weights), since the dir's own `metadata().len()` is
        // meaningless.
        let size_mb = if entry.is_dir {
            mlx_dir_weight_bytes(&entry.path) as f64 / (1024.0 * 1024.0)
        } else {
            std::fs::metadata(&entry.path)
                .map(|m| (m.len() as f64) / (1024.0 * 1024.0))
                .unwrap_or(0.0)
        };
        let label = if entry.is_dir {
            format!("{} (mlx)", entry.name)
        } else {
            entry.name.clone()
        };
        println!("{:<48} {:>10.1}  {}", label, size_mb, entry.path.display());
    }
    Ok(())
}

/// Total bytes of an MLX model directory's `*.safetensors` shards — the
/// weights that dominate its on-disk size. Best-effort; 0 on an unreadable
/// dir. (Mirrors the server's `/api/tags` size column.)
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

fn models_rm(hub_ref_or_path: &str) -> anyhow::Result<()> {
    let path = resolve_model_path(hub_ref_or_path)?;
    if !path.exists() {
        anyhow::bail!("not in cache: {}", path.display());
    }
    // A model directory's re-lay cache (named by the directory's path: before it goes).
    if let Some(p) = rustllama_gguf::mlx::remove_relay_cache(&path) {
        println!("removed {}", p.display());
    }
    // A split model is every file of its set; a model directory its own files.
    for p in rustllama_gguf::model_files(&path) {
        std::fs::remove_file(&p)?;
        println!("removed {}", p.display());
    }
    // A model directory left empty goes too (it is the `owner__repo` dir itself).
    if path.is_dir() {
        if std::fs::remove_dir(&path).is_ok() {
            println!("removed {}", path.display());
        }
        return Ok(());
    }

    // Clean up an empty owner__repo directory if applicable.
    if let Some(parent) = path.parent() {
        if let Ok(mut it) = std::fs::read_dir(parent) {
            if it.next().is_none() {
                let _ = std::fs::remove_dir(parent);
            }
        }
    }
    Ok(())
}

fn models_use(config_path: &std::path::Path, hub_ref_or_path: &str) -> anyhow::Result<()> {
    let path = resolve_model_path(hub_ref_or_path)?;
    if !path.exists() {
        anyhow::bail!(
            "not in cache: {} (run `rustllama pull` first)",
            path.display()
        );
    }
    let mut cfg = rustllama_config::load(config_path).unwrap_or_default();
    cfg.model.path = Some(path.clone());
    cfg.model.hub = None;
    rustllama_config::save(config_path, &cfg)?;
    println!("active model: {}", path.display());
    Ok(())
}

fn models_inspect(path: &std::path::Path, list_tensors: bool, as_json: bool) -> anyhow::Result<()> {
    use rustllama_gguf::{Gguf, MetadataValue};

    let gguf = Gguf::open(path).map_err(|e| anyhow::anyhow!("open {}: {e}", path.display()))?;

    // ---- pull common metadata keys ----------------------------------
    let arch = gguf.architecture().unwrap_or("?").to_string();
    let model_name = gguf
        .metadata_get("general.name")
        .and_then(MetadataValue::as_string)
        .unwrap_or("(unnamed)")
        .to_string();
    let model_size_label = gguf
        .metadata_get("general.size_label")
        .and_then(MetadataValue::as_string)
        .map(str::to_string);
    let quant_label = gguf
        .metadata_get("general.file_type")
        .and_then(MetadataValue::as_u32)
        .map(|n| format!("file_type={n}"));

    let key = |k: &str| -> Option<u32> {
        // try `{arch}.{k}` first, fall back to bare `k` for older converters
        let full = format!("{arch}.{k}");
        gguf.metadata_get(&full)
            .or_else(|| gguf.metadata_get(k))
            .and_then(MetadataValue::as_u32)
    };
    let ctx_train = key("context_length");
    let n_layers = key("block_count");
    let d_model = key("embedding_length");
    let n_heads = key("attention.head_count");
    let n_kv_heads = key("attention.head_count_kv");
    let head_dim = key("attention.key_length").or_else(|| key("rope.dimension_count"));
    let vocab_size = gguf
        .metadata_get("tokenizer.ggml.tokens")
        .and_then(|v| match v {
            MetadataValue::Array(a) => Some(a.len() as u32),
            _ => None,
        });
    // MoE expert counts: filtered to >=2 so single-expert synthetic
    // GGUFs don't get reported as MoE; matches the convention used by
    // the HTTP `/api/gguf/inspect` endpoint.
    let n_experts = key("expert_count").filter(|&n| n >= 2);
    let n_experts_used = n_experts.and_then(|_| key("expert_used_count").or(Some(1)));
    let n_experts_shared = n_experts.and_then(|_| key("expert_shared_count").or(Some(0)));

    // ---- model card sidecar (if any) -------------------------------
    let card = rustllama_hub::model_card::load_for_gguf(path);

    // ---- tensor stats ----------------------------------------------
    let tensors = gguf.tensors();
    let total_tensors = tensors.len();
    let total_bytes: u64 = tensors.iter().map(|t| t.byte_size).sum();
    let total_params: u64 = tensors.iter().map(|t| t.element_count()).sum();
    // Histogram by dtype.
    let mut dtype_counts: std::collections::BTreeMap<&'static str, (u64, u64)> =
        std::collections::BTreeMap::new();
    for t in tensors {
        let name = ggml_type_name(t.dtype);
        let entry = dtype_counts.entry(name).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += t.byte_size;
    }
    let file_size = rustllama_gguf::model_file_bytes(path.as_ref());

    if as_json {
        let dtype_json: Vec<_> = dtype_counts
            .iter()
            .map(|(name, (count, bytes))| {
                serde_json::json!({ "dtype": name, "tensor_count": count, "bytes": bytes })
            })
            .collect();
        let tensors_json: Option<Vec<_>> = if list_tensors {
            Some(
                tensors
                    .iter()
                    .map(|t| {
                        serde_json::json!({
                            "name": t.name,
                            "dtype": ggml_type_name(t.dtype),
                            "shape": t.dims,
                            "elements": t.element_count(),
                            "bytes": t.byte_size,
                            "offset": t.abs_offset,
                        })
                    })
                    .collect(),
            )
        } else {
            None
        };
        let payload = serde_json::json!({
            "path": path.display().to_string(),
            "architecture": arch,
            "name": model_name,
            "size_label": model_size_label,
            "quantization": quant_label,
            "context_length": ctx_train,
            "block_count": n_layers,
            "embedding_length": d_model,
            "head_count": n_heads,
            "head_count_kv": n_kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab_size,
            "n_experts": n_experts,
            "n_experts_used": n_experts_used,
            "n_experts_shared": n_experts_shared,
            "tensor_count": total_tensors,
            "total_params": total_params,
            "total_tensor_bytes": total_bytes,
            "file_bytes": file_size,
            "dtypes": dtype_json,
            "tensors": tensors_json,
            "model_card": card,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    // ---- human-readable summary ------------------------------------
    println!("path:           {}", path.display());
    println!("file size:      {}", human_bytes(file_size));
    println!("architecture:   {arch}");
    println!("name:           {model_name}");
    if let Some(s) = &model_size_label {
        println!("size label:    {s}");
    }
    if let Some(q) = &quant_label {
        println!("quantization:  {q}");
    }
    print_kv("context_length", ctx_train);
    print_kv("block_count", n_layers);
    print_kv("embedding_length", d_model);
    print_kv("head_count", n_heads);
    print_kv("head_count_kv", n_kv_heads);
    print_kv("head_dim", head_dim);
    print_kv("vocab_size", vocab_size);
    if let Some(n) = n_experts {
        let used = n_experts_used.unwrap_or(0);
        let shared = n_experts_shared.unwrap_or(0);
        if shared > 0 {
            println!("MoE:            {n} routed, top-{used}, {shared} shared");
        } else {
            println!("MoE:            {n} routed, top-{used}");
        }
    }
    println!();
    println!("tensors:        {total_tensors}");
    println!("total params:   {}", human_count(total_params));
    println!("tensor bytes:   {}", human_bytes(total_bytes));
    println!();
    println!("dtype breakdown:");
    for (name, (count, bytes)) in &dtype_counts {
        println!("  {name:<6} {count:>6}  ({})", human_bytes(*bytes));
    }

    if let Some(c) = &card {
        println!();
        println!("model card (HuggingFace):");
        if let Some(url) = &c.source_url {
            println!("  source:        {url}");
        }
        if let Some(license) = &c.license {
            println!("  license:       {license}");
        }
        if let Some(library) = &c.library_name {
            println!("  library:       {library}");
        }
        if let Some(base) = &c.base_model {
            println!("  base model:    {base}");
        }
        if let Some(creator) = &c.model_creator {
            println!("  creator:       {creator}");
        }
        if let Some(quantized_by) = &c.quantized_by {
            println!("  quantized by:  {quantized_by}");
        }
        if !c.tags.is_empty() {
            println!("  tags:          {}", c.tags.join(", "));
        }
        if !c.language.is_empty() {
            println!("  languages:     {}", c.language.join(", "));
        }
        if let Some(desc) = &c.description {
            println!("  description:   {desc}");
        }
    }

    if list_tensors {
        println!();
        println!("tensor table:");
        println!(
            "  {:<40} {:<8} {:<20} {:>14}",
            "name", "dtype", "shape", "bytes"
        );
        for t in tensors {
            let shape = t
                .dims
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("×");
            println!(
                "  {:<40} {:<8} {:<20} {:>14}",
                truncate(&t.name, 40),
                ggml_type_name(t.dtype),
                shape,
                human_bytes(t.byte_size),
            );
        }
    }

    Ok(())
}

fn ggml_type_name(t: rustllama_gguf::GgmlType) -> &'static str {
    // Delegate to the canonical name table so a new GgmlType can
    // never silently drift out of `models inspect` (this used to be
    // a hand-maintained duplicate match).
    t.as_str()
}

fn print_kv(key: &str, value: Option<u32>) {
    match value {
        Some(v) => println!("{key:<15}: {v}"),
        None => println!("{key:<15}: (not present)"),
    }
}

fn human_bytes(n: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = KIB * 1024;
    const GIB: u64 = MIB * 1024;
    if n >= GIB {
        format!("{:.2} GiB", n as f64 / GIB as f64)
    } else if n >= MIB {
        format!("{:.2} MiB", n as f64 / MIB as f64)
    } else if n >= KIB {
        format!("{:.2} KiB", n as f64 / KIB as f64)
    } else {
        format!("{n} B")
    }
}

fn human_count(n: u64) -> String {
    const M: u64 = 1_000_000;
    const B: u64 = 1_000_000_000;
    if n >= B {
        format!("{:.2} B", n as f64 / B as f64)
    } else if n >= M {
        format!("{:.1} M", n as f64 / M as f64)
    } else {
        format!("{n}")
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        let mut out = String::with_capacity(max);
        out.push_str(&s[..max.saturating_sub(1)]);
        out.push('…');
        out
    }
}

/// Resolve the effective model for a subcommand: the `--model` override when
/// given, else `[model].path` from the config. EITHER source is run through
/// [`resolve_model_path`], so a hub ref (`org/repo:file.gguf`), a bare cached
/// id, or a path on disk works in either slot (CLAUDE.md notes `[model].path`
/// may itself be a hub ref). `config_path` names the config in the "no model"
/// error. This is the single front door every model-taking subcommand uses so
/// resolution is identical whether you typed `--model` or set the config.
fn effective_model_path(
    model_override: Option<String>,
    cfg: &rustllama_config::Config,
    config_path: &std::path::Path,
) -> anyhow::Result<PathBuf> {
    let spec = match model_override {
        Some(s) => s,
        None => cfg
            .model
            .path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no model: pass --model or set [model].path in {}",
                    config_path.display()
                )
            })?,
    };
    resolve_model_path(&spec)
}

/// Resolve `[inference].ctx_size` for a load / KV-sizing path.
///
/// An explicit non-zero value is honored as-is. The AUTO sentinel (`0`, the
/// default) derives the window from the model's trained `context_length`
/// (peeked cheaply from the GGUF), capped by the engine resolver
/// (`rustllama_engine::auto_ctx_from_train`, ceiling 32768); a model with no
/// readable window (e.g. an MLX directory) falls back to 8192. Used by the
/// serve-startup load, the placement sweep's KV pricing, and `model bench` —
/// the paths that need the resolved value WITHOUT a full engine load (the
/// engine itself backstops a stray `0` the same way).
fn resolve_config_ctx(config_ctx: u32, model_path: &std::path::Path) -> u32 {
    if config_ctx != 0 {
        return config_ctx;
    }
    let ctx_train = rustllama_server::peek_gguf_ctx_train(model_path).unwrap_or(0);
    rustllama_engine::auto_ctx_from_train(ctx_train)
}

/// When ctx is AUTO (the zero-config default) on a SINGLE active CUDA GPU, cap the
/// resolved context to what the device and the host can actually hold. An uncapped
/// 32K window on an 8 GB card runs the device out of memory, and each per-layer
/// device op then fails over to the CPU (a 2048-token prefill went from 0.6 s to
/// minutes).
///
/// What scales with the context:
///  * VRAM — every layer's K and V are mirrored on the device, sized by max_ctx:
///    `n_layers * 2 * n_kv_heads * head_dim * ctx * elem`, where `elem` is 2 bytes
///    when the f16 mirror is active (`accel::kv_mirror_elem_bytes`) and 4 otherwise.
///    It does not shrink with `n_gpu_layers` (the whole-step graph mirrors all
///    layers).
///  * host RAM — the KV cache proper, f32: the same product at 4 bytes.
/// What does not, and what each memory saving gives back to the context:
///  * device weights — only the bytes this model does NOT share with one already
///    loaded (`rustllama_tensor::dedup_shared_bytes_in_gguf`): a second copy of a
///    resident model adds none. Models loaded earlier are charged too (their
///    weights upload lazily, so free VRAM does not show them yet), and weight
///    bytes this process already holds on the device count as capacity, not as
///    someone else's usage.
///  * host weights — nothing when they are mapped from the file (zero-copy): the
///    RAM a private copy would have taken is left to the KV cache.
///  * a fixed ~1.5 GiB of VRAM overhead (CUDA context, prefill activation slab at
///    the 2048-token chunk, the Q6_K prefill pack, decode scratch — measured:
///    1.03 GiB beyond weights + mirror on a 4B model with sub-1K prompts).
///
/// The cap is the largest ctx with `weights + overhead + mirror <= 95% of capacity`
/// and a host KV of at most half the RAM left after the weights. This replaced a
/// model that charged 8 bytes per element (an f32 mirror plus a device "storage"
/// copy that does not exist) and no weights: on an 8 GB card with a 2.4 GB model it
/// gave 9472 tokens where ~26K fit. Returns the (possibly reduced) ctx + a note when
/// it bit. Bypassed off CUDA and when a distributing multi-GPU plan is active (that
/// splits the mirror across devices) — and it only ever reduces a value.
fn vram_capped_auto_ctx(
    resolved_ctx: u32,
    model_path: &std::path::Path,
    host_kv_bytes_per_32: u64,
) -> (u32, Option<String>) {
    // Bypass off CUDA, and whenever pipeline parallelism is requested or already
    // installed: PP splits the all-layers mirror across the stage GPUs, so the
    // full trained window fits — the single-GPU cap would wrongly shrink it. The
    // MODE check matters because this runs at engine-load, BEFORE placement installs
    // the plan (so `multi_gpu_plan_active()` is not yet true here on the pp path).
    // Off CUDA — and on a CUDA GPU that allocates from system RAM (DGX Spark's GB10,
    // Jetson / Thor), where the device mirror and weights share RAM with the host cache —
    // the one-pool fit.
    if !rustllama_models::accel::cuda_active()
        || rustllama_models::accel::unified_memory_gpu_active()
    {
        return host_memory_capped_auto_ctx(resolved_ctx, model_path, host_kv_bytes_per_32);
    }
    // A MoE model under the expert placement keeps the routed experts that do not fit
    // in host memory: they do not bound the window (see `AutoCtxFit::max_ctx`). Without
    // this, a model larger than the GPU always took the 2048-token floor.
    let (expert_bytes, expert_layer_max) = if rustllama_engine::moe_expert_placement_applies() {
        gguf_routed_expert_bytes(model_path)
    } else {
        (0, 0)
    };
    // ...and with >= 2 usable GPUs that placement may spread it over all of them (a
    // pipeline split): the window is then fitted to their combined memory below.
    let moe_multi = expert_bytes > 0 && rustllama_engine::moe_pipeline_placement_may_apply();
    if !moe_multi
        && (rustllama_models::accel::multi_gpu_mode_is_pipeline()
            || rustllama_models::accel::multi_gpu_mode_is_context()
            || rustllama_models::accel::multi_gpu_plan_spans_devices())
    {
        // CP keeps the KV on HOST and streams per-step position blocks to the GPUs,
        // so its context is bounded by RAM, not VRAM — the single-GPU VRAM cap would
        // wrongly shrink it. (PP splits the mirror across stage GPUs; both lift the cap.)
        return (resolved_ctx, None);
    }
    let Ok((dims, _quant)) = read_dims_and_quant_from_gguf(model_path) else {
        return (resolved_ctx, None);
    };
    let Some(free) = rustllama_runtime::gpu_detect::nvidia_free_vram_bytes(0) else {
        return (resolved_ctx, None);
    };
    // Weight bytes of the models already loaded, shared tensors counted once.
    let earlier = rustllama_models::accel::loaded_weight_bytes();
    let file_bytes = rustllama_gguf::model_file_bytes(model_path.as_ref());
    let shared = rustllama_models::accel::weights_shared_with_loaded(model_path).min(file_bytes);
    let new_weights = file_bytes - shared;
    // Spread (`pp`, or auto with a model one GPU cannot hold): every usable GPU's free
    // memory, each with its own fixed overhead.
    let spread_devices: Vec<u32> = if moe_multi
        && (rustllama_models::accel::multi_gpu_mode_is_pipeline()
            || earlier + new_weights + AutoCtxFit::OVERHEAD > (free as f64 * 0.95) as u64)
    {
        rustllama_models::accel::usable_cuda_device_indices()
    } else {
        Vec::new()
    };
    let (free, devices) = if spread_devices.len() >= 2 {
        let sum = spread_devices
            .iter()
            .map(|&d| rustllama_runtime::gpu_detect::nvidia_free_vram_bytes(d).unwrap_or(0))
            .sum::<u64>();
        (sum, spread_devices.len() as u64)
    } else {
        (free, 1)
    };
    let flex = expert_bytes.min(new_weights);
    let fit = AutoCtxFit {
        n_layers: dims.n_layers,
        n_kv_heads: dims.n_kv_heads,
        head_dim: dims.head_dim,
        mirror_elem_bytes: rustllama_models::accel::kv_mirror_elem_bytes(dims.head_dim as usize)
            as u64,
        device_weights: earlier + new_weights - flex,
        flex_weights: flex,
        flex_stage: if flex > 0 { expert_layer_max } else { 0 },
        device_capacity: free + rustllama_models::accel::cuda_weight_cache_bytes(),
        devices,
        host_weights: if rustllama_models::accel::zerocopy_weights() {
            0
        } else {
            new_weights
        },
        host_avail: rustllama_models::accel::available_ram_bytes(),
        host_bytes_per_32: host_kv_bytes_per_32,
    };
    let ctx_cap = fit.max_ctx();
    if resolved_ctx <= ctx_cap {
        return (resolved_ctx, None);
    }
    let experts = if flex > 0 {
        format!(
            ", plus ~{} of routed experts that the GPU shares with the window (half each at \
             most; the rest stay in host memory)",
            human_bytes(flex)
        )
    } else {
        String::new()
    };
    let note = format!(
        "auto ctx {resolved_ctx} → {ctx_cap}: per 1K ctx tokens the device KV mirror ({} layers, \
         {}-bit) takes ~{} of VRAM and the host KV cache ~{} of RAM; with ~{} of weights to hold \
         ({} shared with loaded models){experts} on a GPU with ~{} available, {resolved_ctx} ctx \
         does not fit. Set [inference].ctx_size explicitly to override, or use multi-GPU to serve \
         the full trained window across both GPUs.",
        dims.n_layers,
        fit.mirror_elem_bytes * 8,
        human_bytes(fit.vram_per_ctx() * 1024),
        human_bytes(fit.host_per_ctx() * 1024),
        human_bytes(fit.device_weights),
        human_bytes(shared),
        human_bytes(fit.device_capacity),
    );
    (ctx_cap, Some(note))
}

/// A GGUF's routed MoE expert bytes (`*_exps` tensors): `(total, largest layer's)`;
/// `(0, 0)` for a dense model or an unreadable file. The largest layer is the staging
/// buffer the expert placement holds once a layer's experts stay on the host.
fn gguf_routed_expert_bytes(path: &std::path::Path) -> (u64, u64) {
    let Ok(gguf) = rustllama_gguf::Gguf::open(path) else {
        return (0, 0);
    };
    let mut per_layer: std::collections::BTreeMap<u32, u64> = Default::default();
    for t in gguf.tensors() {
        if !t.name.contains("_exps") {
            continue;
        }
        let layer = t
            .name
            .strip_prefix("blk.")
            .and_then(|r| r.split('.').next())
            .and_then(|n| n.parse().ok())
            .unwrap_or(u32::MAX);
        *per_layer.entry(layer).or_default() += t.byte_size;
    }
    (
        per_layer.values().sum(),
        per_layer.values().copied().max().unwrap_or(0),
    )
}

/// The AUTO-context fit off CUDA, where every K/V copy lives in system RAM: the host cache,
/// and on a GPU that shares RAM (an integrated SYCL GPU such as Iris Xe, or an Apple GPU) the
/// f16 device mirror and the device copy of the weights as well. The window is the largest
/// whose K/V fits in half the free RAM left after the weights — the RAM half of the CUDA
/// fit. Unbounded before: at AUTO 32768 a 0.6B model on an Iris Xe laptop committed a
/// 3.5 GiB USM mirror up front with 3.7 GiB free, and every decode token paged (3.6 tok/s,
/// against 7 at a 4096 window). Only ever reduces a value.
fn host_memory_capped_auto_ctx(
    resolved_ctx: u32,
    model_path: &std::path::Path,
    host_kv_bytes_per_32: u64,
) -> (u32, Option<String>) {
    let Ok((dims, _quant)) = read_dims_and_quant_from_gguf(model_path) else {
        return (resolved_ctx, None);
    };
    let avail = rustllama_models::accel::available_ram_bytes();
    if avail == u64::MAX {
        return (resolved_ctx, None);
    }
    let file_bytes = rustllama_gguf::model_file_bytes(model_path.as_ref());
    let shared_gpu = rustllama_models::accel::unified_memory_gpu_active();
    let host_weights = if rustllama_models::accel::zerocopy_weights() {
        0
    } else {
        file_bytes
    };
    let device_weights = if shared_gpu { file_bytes } else { 0 };
    let elems =
        (dims.n_layers.max(1) as u64) * 2 * (dims.n_kv_heads as u64) * (dims.head_dim as u64);
    // bytes per ctx token, x32: the host cache, plus the f16 mirror (2 bytes = 64 / 32)
    let per_ctx_x32 = elems * (host_kv_bytes_per_32 + if shared_gpu { 64 } else { 0 });
    if per_ctx_x32 == 0 {
        return (resolved_ctx, None);
    }
    let budget = avail.saturating_sub(host_weights + device_weights) / 2;
    let cap = ((budget.saturating_mul(32) / per_ctx_x32).min(u32::MAX as u64) as u32 / 256 * 256)
        .max(2048);
    if resolved_ctx <= cap {
        return (resolved_ctx, None);
    }
    let note = format!(
        "auto ctx {resolved_ctx} → {cap}: per 1K ctx tokens the K/V takes ~{} of system RAM{};          with ~{} free and ~{} of weights to hold, {resolved_ctx} ctx does not fit in half of          what is left. Set [inference].ctx_size explicitly to override.",
        human_bytes(per_ctx_x32 * 1024 / 32),
        if shared_gpu {
            " (host cache + the GPU's f16 mirror, which shares it)"
        } else {
            ""
        },
        human_bytes(avail),
        human_bytes(host_weights + device_weights),
    );
    (cap, Some(note))
}

/// Host K/V cache size of a `kv_dtype` name, in bytes per 32 elements (see
/// [`AutoCtxFit::host_bytes_per_32`]).
fn host_kv_bytes_per_32(kv_dtype: &str) -> u64 {
    match kv_dtype.to_ascii_lowercase().as_str() {
        "f16" | "bf16" => 64,
        "q8_0" => 33,
        "q4_0" => 18,
        _ => 128,
    }
}

/// Inputs of the auto-context fit (see [`vram_capped_auto_ctx`]); pure, so the
/// arithmetic is unit-tested without a GPU.
struct AutoCtxFit {
    n_layers: u32,
    n_kv_heads: u32,
    head_dim: u32,
    /// Device KV mirror element size: 2 (f16) or 4 (f32).
    mirror_elem_bytes: u64,
    /// Weight bytes the device must hold: this model's unshared bytes + earlier models'
    /// (without `flex_weights`).
    device_weights: u64,
    /// Routed MoE expert bytes that need not be on the device: under the MoE expert
    /// placement the experts that do not fit stay in host memory (0 otherwise).
    flex_weights: u64,
    /// The staging buffer host-expert layers stream through (one layer's experts), held
    /// once any expert stays on the host.
    flex_stage: u64,
    /// Device memory available to this process: free + what it already holds in weights
    /// (summed over the GPUs a MoE expert placement spreads the model over).
    device_capacity: u64,
    /// The GPUs `device_capacity` spans: each has its own fixed overhead.
    devices: u64,
    /// Private host RAM this model's weights will take (0 when mapped from the file).
    host_weights: u64,
    /// Free host RAM now (`u64::MAX` = unknown ⇒ no RAM bound).
    host_avail: u64,
    /// Host K/V cache size in bytes per 32 elements: 128 (f32), 64 (f16), 33 (Q8_0),
    /// 18 (Q4_0).
    host_bytes_per_32: u64,
}

impl AutoCtxFit {
    /// VRAM overhead that does not scale with the context.
    const OVERHEAD: u64 = 1536 << 20;

    /// K and V (the 2), per kv-head x head_dim, per layer, per ctx token.
    fn elems_per_ctx(&self) -> u64 {
        (self.n_layers.max(1) as u64) * 2 * (self.n_kv_heads as u64) * (self.head_dim as u64)
    }
    fn vram_per_ctx(&self) -> u64 {
        self.elems_per_ctx() * self.mirror_elem_bytes
    }
    fn host_per_ctx(&self) -> u64 {
        self.elems_per_ctx() * self.host_bytes_per_32 / 32
    }
    /// Largest context that fits (floored to 256, at least 2048); `u32::MAX` when the
    /// model has no KV footprint to bound.
    fn max_ctx(&self) -> u32 {
        let (vram, host) = (self.vram_per_ctx(), self.host_per_ctx());
        if vram == 0 {
            return u32::MAX;
        }
        let room = ((self.device_capacity as f64) * 0.95) as u64;
        let fixed = self
            .device_weights
            .saturating_add(Self::OVERHEAD * self.devices.max(1));
        let mut by_vram = room.saturating_sub(fixed.saturating_add(self.flex_weights)) / vram;
        if self.flex_weights > 0 {
            // MoE expert placement: the experts that do not fit stay in host memory, so
            // they do not bound the window. It takes at most half of the room left after
            // the other weights and the staging buffer — the GPU-resident experts keep the
            // rest — so a long trained window never puts every expert on the CPU.
            by_vram =
                by_vram.max(room.saturating_sub(fixed.saturating_add(self.flex_stage)) / 2 / vram);
        }
        let by_ram = if self.host_avail == u64::MAX {
            u64::MAX
        } else {
            (self.host_avail.saturating_sub(self.host_weights) / 2) / host
        };
        let ctx = by_vram.min(by_ram).min(u32::MAX as u64) as u32;
        (ctx / 256 * 256).max(2048)
    }
}

/// Phase C1 (capacity-aware multi-GPU auto-select): a conservative estimate of the
/// largest context a PIPELINE split can serve across the usable CUDA GPUs. Under PP
/// the KV STORAGE lives on host; the GPU footprint is the resident weights + the
/// all-layers f32 decode mirror (which scales with ctx), split across the stage
/// GPUs. So the combined window is `(Σ free_i × 0.80 − N × 512 MiB reserve −
/// weights) / (n_layers × 2 × n_kv × head_dim × 4)`. Weights are over-estimated by
/// the GGUF file size × 1.1 (covers the non-layer embedding / LM-head the stage
/// planner doesn't separately budget) so a `pp` we bank genuinely installs. `None`
/// on <2 usable CUDA GPUs (PP is meaningless) or when the fit can't be computed.
fn pp_window_ctx_estimate(
    dims: &rustllama_tuner::placement::ModelDims,
    model_path: &std::path::Path,
) -> Option<u32> {
    let n = rustllama_models::accel::usable_cuda_device_count();
    if n < 2 {
        return None;
    }
    let mut agg_free: u64 = 0;
    for i in 0..n as u32 {
        agg_free += rustllama_runtime::gpu_detect::nvidia_free_vram_bytes(i)?;
    }
    let weights = (rustllama_gguf::model_file_bytes(model_path.as_ref()) as f64 * 1.1) as u64;
    const PER_GPU_RESERVE: u64 = 512 << 20;
    let budget = (((agg_free as f64) * 0.80) as u64)
        .saturating_sub(PER_GPU_RESERVE * n as u64)
        .saturating_sub(weights);
    let mirror_per_ctx =
        (dims.n_layers.max(1) as u64) * 2 * (dims.n_kv_heads as u64) * (dims.head_dim as u64) * 4;
    if mirror_per_ctx == 0 || budget == 0 {
        return None;
    }
    Some((((budget / mirror_per_ctx) as u32) / 256 * 256).max(2048))
}

fn resolve_model_path(s: &str) -> anyhow::Result<PathBuf> {
    let raw = PathBuf::from(s);
    // An existing path (absolute OR relative to the CWD) is used verbatim;
    // an absolute path that merely carries an extension also passes (lets a
    // not-yet-downloaded target resolve to where it WILL land — `model use`
    // / `pull` rely on naming a stable target before the file exists). Only
    // when neither holds do we consult the cache.
    if raw.exists() || (raw.is_absolute() && raw.extension().is_some()) {
        return Ok(raw);
    }
    let cache_dir = rustllama_hub::default_cache_dir()
        .ok_or_else(|| anyhow::anyhow!("could not resolve cache dir"))?;
    // Superset cache lookup — hub ref (`org/repo:file.gguf`), bare cached id /
    // file stem, or MLX model dir — the same resolver the server + GUI use.
    if let Some(found) = rustllama_hub::resolve_model_spec(s, &cache_dir) {
        return Ok(found);
    }
    // Not in the cache: a well-formed hub ref still resolves to its would-be
    // location so `model use org/repo:file` (before `pull`) names a stable
    // target; anything else is unresolvable.
    let hub_ref = rustllama_hub::HubRef::parse(s).map_err(|e| {
        anyhow::anyhow!("{s:?} is not an existing path, a cached id, or a valid hub ref: {e}")
    })?;
    Ok(hub_ref.local_path(&cache_dir))
}

// ----- config -----

fn config_show(config_path: &std::path::Path) -> anyhow::Result<()> {
    let cfg = rustllama_config::load(config_path)?;
    println!("{}", toml::to_string_pretty(&cfg)?);
    Ok(())
}

fn config_get(config_path: &std::path::Path, key: &str) -> anyhow::Result<()> {
    let cfg = rustllama_config::load(config_path)?;
    let val = toml::Value::try_from(&cfg)?;
    let leaf = lookup_dotted(&val, key).ok_or_else(|| anyhow::anyhow!("no value at `{key}`"))?;
    println!("{}", format_leaf(leaf));
    Ok(())
}

fn config_set(config_path: &std::path::Path, key: &str, value: &str) -> anyhow::Result<()> {
    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let mut val = toml::Value::try_from(&cfg)?;
    set_dotted(&mut val, key, parse_value(value))?;
    let updated: rustllama_config::Config = val.try_into()?;
    rustllama_config::save(config_path, &updated)?;
    println!("set {key} = {value}");
    Ok(())
}

fn config_edit(config_path: &std::path::Path) -> anyhow::Result<()> {
    if !config_path.exists() {
        let cfg = rustllama_config::Config::default();
        rustllama_config::save(config_path, &cfg)?;
    }
    let editor = std::env::var("EDITOR")
        .or_else(|_| std::env::var("VISUAL"))
        .unwrap_or_else(|_| "notepad".to_string());
    let status = std::process::Command::new(&editor)
        .arg(config_path)
        .status()
        .map_err(|e| anyhow::anyhow!("failed to launch editor {editor:?}: {e}"))?;
    if !status.success() {
        anyhow::bail!("editor exited with {:?}", status.code());
    }
    // Validate after the edit so a syntax error surfaces immediately.
    rustllama_config::load(config_path)?;
    println!("saved {}", config_path.display());
    Ok(())
}

/// Validate the config without starting the server. Surfaces parse
/// errors (with line numbers from `toml`), validation failures
/// (mutual-exclusive keys, invalid kv_dtype), and unknown profile
/// names. Exits non-zero on any problem so CI / scripts can gate on
/// `rustllama config validate --profile prod`.
fn config_validate(config_path: &std::path::Path, profile: Option<&str>) -> anyhow::Result<()> {
    if !config_path.exists() {
        println!("config file does not exist: {}", config_path.display());
        println!("(this is fine — defaults apply)");
        return Ok(());
    }
    let cfg = rustllama_config::load(config_path)?;
    println!("config: {} — parses + validates", config_path.display());

    // Profile check: name must exist if specified. Print all
    // available profiles regardless so the user sees what's there.
    let profile_names = cfg.profile_names();
    if profile_names.is_empty() {
        println!("profiles: <none defined>");
    } else {
        println!(
            "profiles: {} defined ({})",
            profile_names.len(),
            profile_names.join(", "),
        );
    }
    if let Some(name) = profile {
        if !name.is_empty() {
            if profile_names.iter().any(|p| *p == name) {
                println!("profile `{name}`: applies cleanly");
                // Apply on a clone to surface any post-merge issues
                // without keeping the mutation.
                let mut probe = cfg.clone();
                probe.apply_profile(name);
                rustllama_config::validate(&probe)?;
                println!("profile `{name}`: post-merge config validates");
            } else {
                anyhow::bail!(
                    "unknown profile `{name}` (available: {})",
                    if profile_names.is_empty() {
                        "<none>".to_string()
                    } else {
                        profile_names.join(", ")
                    }
                );
            }
        }
    }

    // KV dtype sanity check: `[inference].kv_dtype` is a string in
    // the schema; we ping `parse_kv_dtype` to catch bad spellings.
    match parse_kv_dtype(&cfg.inference.kv_dtype) {
        Ok(d) => println!("kv_dtype: `{}` → {:?}", cfg.inference.kv_dtype, d),
        Err(e) => anyhow::bail!("[inference].kv_dtype: {e}"),
    }

    Ok(())
}

// ----- conv (sqlite-backed conversation store) -----
// The whole section rides the default-on `history` feature; slim
// builds drop it together with the server's rusqlite dependency.

/// Default location for the conversations sqlite, matching where
/// `serve` opens its store. Lives under `<cache_dir>/conversations.db`
/// (the runtime's cache_dir is the same directory that holds the
/// model cache + tuning data).
#[cfg(feature = "history")]
fn conv_db_path() -> Option<std::path::PathBuf> {
    let paths = rustllama_runtime::paths();
    Some(paths.cache_dir.join("conversations.db"))
}

#[cfg(feature = "history")]
fn open_conv_store() -> anyhow::Result<rustllama_server::history::HistoryStore> {
    let path =
        conv_db_path().ok_or_else(|| anyhow::anyhow!("cannot resolve conversations.db path"))?;
    Ok(rustllama_server::history::HistoryStore::open(path)?)
}

#[cfg(feature = "history")]
fn conv_list(json: bool) -> anyhow::Result<()> {
    let store = open_conv_store()?;
    let rows = store.list_conversations()?;
    if json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    if rows.is_empty() {
        println!("no conversations stored");
        return Ok(());
    }
    println!("{:>6}  {:<20}  {}", "id", "updated_at", "title");
    for row in &rows {
        // updated_at is unix-seconds; render as a short relative
        // "<n>m ago" or absolute date depending on age. Keeps the
        // output scannable without pulling in a date-formatting
        // dependency.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let age = now - row.updated_at;
        let when = if age < 60 {
            "just now".to_string()
        } else if age < 3600 {
            format!("{}m ago", age / 60)
        } else if age < 86_400 {
            format!("{}h ago", age / 3600)
        } else {
            format!("{}d ago", age / 86_400)
        };
        println!("{:>6}  {:<20}  {}", row.id, when, row.title);
    }
    Ok(())
}

#[cfg(feature = "history")]
fn conv_show(id: i64, format: &str) -> anyhow::Result<()> {
    let store = open_conv_store()?;
    let conv = store
        .get_conversation(id)?
        .ok_or_else(|| anyhow::anyhow!("conversation {id} not found"))?;
    match format {
        "markdown" => {
            println!("# {}\n", conv.summary.title);
            for m in &conv.messages {
                let role = match m.role.as_str() {
                    "user" => "User",
                    "assistant" => "Assistant",
                    "system" => "System",
                    "tool" => "Tool",
                    other => other,
                };
                println!("## {role}\n\n{}\n", m.content);
            }
        }
        _ => {
            // Plain text: just the messages, role-prefixed.
            println!("{}", conv.summary.title);
            println!("{}", "=".repeat(conv.summary.title.len().min(60)));
            for m in &conv.messages {
                println!("\n[{}]\n{}", m.role, m.content);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "history")]
fn conv_export(id: i64, format: &str, out: Option<&std::path::Path>) -> anyhow::Result<()> {
    let store = open_conv_store()?;
    let conv = store
        .get_conversation(id)?
        .ok_or_else(|| anyhow::anyhow!("conversation {id} not found"))?;
    let body = match format {
        "markdown" | "md" => {
            let mut s = String::new();
            s.push_str(&format!("# {}\n\n", conv.summary.title));
            s.push_str(&format!(
                "<!-- created_at={}, updated_at={} -->\n\n",
                conv.summary.created_at, conv.summary.updated_at
            ));
            for m in &conv.messages {
                let role = match m.role.as_str() {
                    "user" => "User",
                    "assistant" => "Assistant",
                    "system" => "System",
                    "tool" => "Tool",
                    other => other,
                };
                s.push_str(&format!("## {role}\n\n{}\n\n", m.content));
            }
            s
        }
        "json" => serde_json::to_string_pretty(&conv)?,
        other => anyhow::bail!("unknown format `{other}` (expected: markdown, md, json)"),
    };
    match out {
        Some(path) => {
            std::fs::write(path, body)?;
            println!("wrote {}", path.display());
        }
        None => print!("{body}"),
    }
    Ok(())
}

#[cfg(feature = "history")]
fn conv_delete(id: i64) -> anyhow::Result<()> {
    let store = open_conv_store()?;
    if store.delete_conversation(id)? {
        println!("deleted conversation {id}");
    } else {
        anyhow::bail!("conversation {id} not found");
    }
    Ok(())
}

fn lookup_dotted<'a>(v: &'a toml::Value, key: &str) -> Option<&'a toml::Value> {
    let mut cur = v;
    for part in key.split('.') {
        cur = cur.as_table()?.get(part)?;
    }
    Some(cur)
}

fn set_dotted(v: &mut toml::Value, key: &str, new: toml::Value) -> anyhow::Result<()> {
    let parts: Vec<&str> = key.split('.').collect();
    if parts.is_empty() {
        anyhow::bail!("empty key");
    }
    let mut cur = v;
    for part in &parts[..parts.len() - 1] {
        let tbl = cur
            .as_table_mut()
            .ok_or_else(|| anyhow::anyhow!("path traverses through non-table at `{part}`"))?;
        cur = tbl
            .entry((*part).to_string())
            .or_insert_with(|| toml::Value::Table(toml::value::Table::new()));
    }
    let tbl = cur
        .as_table_mut()
        .ok_or_else(|| anyhow::anyhow!("non-table at parent of `{key}`"))?;
    tbl.insert(parts.last().unwrap().to_string(), new);
    Ok(())
}

fn parse_value(s: &str) -> toml::Value {
    // Try bool, integer, float, then bare string.
    if let Ok(b) = s.parse::<bool>() {
        return toml::Value::Boolean(b);
    }
    if let Ok(i) = s.parse::<i64>() {
        return toml::Value::Integer(i);
    }
    if let Ok(f) = s.parse::<f64>() {
        return toml::Value::Float(f);
    }
    toml::Value::String(s.to_string())
}

fn format_leaf(v: &toml::Value) -> String {
    match v {
        toml::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

// ----- chat REPL -----

/// Format a REPL sampling knob for the `/help` listing: the explicitly-set
/// value, or `"model default"` when unset (the request omits that field so the
/// server's per-model recommended sampling applies).
fn fmt_sampling_opt<T: std::fmt::Display>(v: Option<T>) -> String {
    v.map(|x| x.to_string())
        .unwrap_or_else(|| "model default".to_string())
}

/// A generous, context-aware default for an interactive client's `max_tokens`.
///
/// The old flat `512` truncated every normal-length reply and, worse, starved
/// a reasoning model's `<think>` block (Qwen3 can spend hundreds of tokens
/// thinking before the answer even starts — a 512 cap cut off mid-thought and
/// left an opaque "[thinking…]" with no answer). `max_tokens` is a HARD output
/// cap, not a sampling recommendation, and the server already clamps it to
/// `ctx_size - prompt`, so a large value is safe — it just means "generate
/// until EOS / a stop sequence, up to what the context allows".
///
/// When the model's context length is known (the TUI / REPL fetch it from
/// `/v1/metrics` at startup) we default to it; otherwise a generous `4096`
/// fallback. Both are capped at `8192` so an unusually large context (e.g.
/// 128k) doesn't make a single interactive reply able to eat the whole window.
pub(crate) fn default_max_tokens(ctx_size: u32) -> u32 {
    /// Fallback when the context length is unknown (metrics miss / no config).
    const FALLBACK: u32 = 4096;
    /// Ceiling so a huge context can't yield an absurd single-reply cap.
    const CAP: u32 = 8192;
    let base = if ctx_size > 0 { ctx_size } else { FALLBACK };
    base.min(CAP)
}

/// Initial sampling overrides from the `chat` CLI flags. Each `None` is
/// OMITTED from the wire request so the server applies its per-model
/// recommended sampling (e.g. Qwen3/Qwen3.5's run-on-curbing recipe); `Some`
/// seeds the interactive session (still adjustable via the `/temp`, `/top_p`,
/// `/top_k`, `/repeat_penalty`, `/presence_penalty` commands).
#[derive(Clone, Copy, Default)]
pub(crate) struct ChatSampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub repeat_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
}

/// Build a REPL chat request. The sampling fields pass through AS-IS: `None`
/// means the user never set that knob via a `/temp` / `/top_p` / `/top_k` /
/// `/repeat_penalty` / `/presence_penalty` command (or the matching CLI flag),
/// so it is OMITTED from the wire request (serde `skip_serializing_if`) and the
/// server applies its per-model recommended sampling (or generic default);
/// `Some` is an explicit override that wins. `max_tokens` (a hard output cap)
/// is always sent, and `allow_clarify` is the CLARIFY opt-in (`None` when off,
/// so the request is wire-identical to the plain path). Shared by the main
/// "user typed a message" path and `/regenerate` so both stay in lockstep.
#[allow(clippy::too_many_arguments)]
fn build_repl_request(
    model: String,
    messages: Vec<rustllama_client::ChatMessage>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    max_tokens: u32,
    repeat_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    clarify_enabled: bool,
    compaction: Option<String>,
) -> rustllama_client::ChatRequest {
    rustllama_client::ChatRequest {
        model,
        messages,
        temperature,
        top_p,
        top_k,
        max_tokens: Some(max_tokens),
        repeat_penalty,
        presence_penalty,
        seed: None,
        stream: true,
        stream_options: Some(rustllama_client::StreamOptions {
            include_usage: true,
        }),
        allow_clarify: clarify_enabled.then_some(true),
        compaction,
    }
}

/// The RUSTLLAMA.md text for a chat session (`rustllama_client::project_context`): the
/// file beside `config_path`, then the root's down to the working directory's, fitted to
/// `[ui].rustllama_md_max_tokens` (0 = a quarter of `ctx_size`) with `model`'s tokenizer.
/// Shared by the REPL and the TUI.
pub(crate) async fn load_rustllama_md(
    client: &rustllama_client::Client,
    model: &str,
    ctx_size: u32,
    max_tokens: u32,
    config_path: &std::path::Path,
) -> rustllama_client::project_context::Fitted {
    use rustllama_client::project_context as pc;
    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    let user_dir = config_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(std::path::Path::to_path_buf)
        .or_else(|| std::env::current_dir().ok());
    let model = (!model.is_empty()).then_some(model);
    pc::load(
        client,
        model,
        &cwd,
        user_dir.as_deref(),
        pc::budget_tokens(ctx_size, max_tokens),
    )
    .await
}

/// A REPL request's messages: the history as sent ([`history_for_request`]) with the
/// RUSTLLAMA.md block in its system message where that is on.
fn repl_request_messages(
    messages: &[rustllama_client::ChatMessage],
    md: Option<&rustllama_client::project_context::Fitted>,
) -> Vec<rustllama_client::ChatMessage> {
    let mut out = history_for_request(messages);
    if let Some(f) = md {
        rustllama_client::project_context::apply(&mut out, &f.text);
    }
    out
}

fn print_rustllama_md(md: &rustllama_client::project_context::Fitted, on: bool) {
    if !on {
        println!("\x1b[2mRUSTLLAMA.md: off (/rustllama-md on)\x1b[0m");
        return;
    }
    if md.files.is_empty() {
        println!("\x1b[2mRUSTLLAMA.md: none found\x1b[0m");
        return;
    }
    println!("\x1b[2mRUSTLLAMA.md: {}\x1b[0m", md.summary());
    for w in md.warnings() {
        println!("\x1b[33mRUSTLLAMA.md: {w}\x1b[0m");
    }
}

#[allow(clippy::too_many_arguments)]
async fn chat_repl(
    config_path: &std::path::Path,
    system: Option<String>,
    model: Option<String>,
    target: ChatTarget,
    initial: Vec<rustllama_client::ChatMessage>,
    sampling: ChatSampling,
    rustllama_md: bool,
) -> anyhow::Result<()> {
    use rustllama_client::{ChatMessage, ServerKind};

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    // Sent with every request: the server shortens this chat once it outgrows the
    // context window (the REPL keeps no history of its own to shorten).
    let compaction = Some(cfg.ui.compaction.clone()).filter(|c| !c.trim().is_empty());

    // The server (`resolve_chat_target`): reached, or the built-in one started and
    // waited for. Fails fast where a named server does not answer.
    let (client, info) = target.connect(|m| println!("{m}")).await?;
    let foreign = info.kind != ServerKind::Rustllama;
    println!(
        "connected to {} ({}model: {})",
        target.url,
        if foreign {
            "OpenAI-compatible server, "
        } else {
            ""
        },
        if info.model_id.is_empty() {
            "none loaded"
        } else {
            info.model_id.as_str()
        }
    );

    // Loaded model's context length for the per-reply stats line's
    // context-usage readout, fetched ONCE like the TUI does:
    // `/v1/metrics.ctx_size` is the live value (engine `n_ctx()`), with the
    // on-disk `[inference].ctx_size` as a fallback, else `0` (unknown → the
    // stats line simply omits the context piece). Best-effort — a miss never
    // blocks the chat.
    // (Another kind of server has no metrics, and this config's window is not its.)
    let ctx_size: u32 = match client.metrics().await {
        Ok(m) if m.ctx_size > 0 => m.ctx_size as u32,
        _ if foreign => 0,
        _ => cfg.inference.ctx_size,
    };

    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(sys) = system {
        messages.push(ChatMessage {
            role: "system".into(),
            content: sys,
        });
    }
    // Seed with a resumed transcript (`chat --resume`) so the next turn
    // continues the saved conversation. Echo it back so the user sees the
    // context they're picking up from.
    if !initial.is_empty() {
        for m in &initial {
            // Display-strip a resumed assistant turn's reasoning span (the
            // stored transcript keeps it; this is only the echo).
            let shown = if m.role == "assistant" {
                rustllama_client::strip_reasoning(&m.content)
            } else {
                m.content.as_str()
            };
            println!("\x1b[2m[{}]\x1b[0m {}", m.role, shown);
        }
        messages.extend(initial);
    }
    // Empty string means "let the server pick its default model". With
    // the multi-model registry, sending `model: "default"` would fail
    // resolution (no model is literally named "default"); empty is the
    // sentinel for "use default" per the server's resolve() contract.
    // Empty = the server's default — rustllama's; another server needs a name, so it
    // gets the first model it lists.
    let mut model_label = model.unwrap_or_default();
    if model_label.is_empty() && foreign {
        model_label = info.model_id.clone();
    }
    // Runtime-tweakable sampling. `None` = the user has NOT set this field, so
    // the request OMITS it (serde `skip_serializing_if`) and the server applies
    // its per-model recommended sampling (or generic default). The `/temp`,
    // `/top_p`, `/top_k`, `/repeat_penalty` commands flip the matching field to
    // `Some`, which then overrides the recommendation. `max_tokens` is a hard
    // output cap (not a sampling recommendation), so it is always sent — seeded
    // to a generous context-aware default (`/max_tokens <n>` overrides).
    // Seeded from the `chat` CLI flags (`--temperature` etc.); each stays `None`
    // unless the flag was given, so by default the server's per-model
    // recommendation still applies.
    let mut temperature: Option<f32> = sampling.temperature;
    let mut max_tokens: u32 = default_max_tokens(ctx_size);
    let mut top_p: Option<f32> = sampling.top_p;
    let mut top_k: Option<u32> = sampling.top_k;
    let mut repeat_penalty: Option<f32> = sampling.repeat_penalty;
    let mut presence_penalty: Option<f32> = sampling.presence_penalty;
    // Auto-run tools: OFF prompts approve/deny on each proposed tool call;
    // ON accepts silently. Toggled with `/auto`. (The REPL never executes
    // tools — this only gates the confirmation prompt.)
    let mut auto_tools = false;
    // CLARIFY: ON lets the model pause and ask a clarifying question (with
    // selectable options) instead of guessing — the server injects the
    // reserved `ask_user` tool. Default ON so this UI can surface clarifying
    // questions; toggled with `/clarify`. OFF sends the plain (no-tool)
    // request path, wire-identical to a client that never knew CLARIFY.
    // CLARIFY runs through rustllama's `ask_user` tool: off on another server.
    let mut clarify_enabled = !foreign;

    // rustyline editor with history under %APPDATA%\rustllama\chat_history
    let history_path = rustllama_config::default_config_path()
        .and_then(|p| p.parent().map(|d| d.join("chat_history")));
    let mut rl = rustyline::DefaultEditor::new()?;
    if let Some(ref hp) = history_path {
        let _ = rl.load_history(hp);
    }

    println!("type a message; /help for commands");
    println!(
        "\x1b[2mclarifying questions: {} (/clarify to toggle)\x1b[0m",
        if clarify_enabled { "on" } else { "off" }
    );
    // RUSTLLAMA.md: read once per session (and on `/rustllama-md reload` or a model
    // switch), added to every request's system message — never to `messages`.
    let mut md_on = cfg.ui.rustllama_md && rustllama_md;
    let md_max = cfg.ui.rustllama_md_max_tokens;
    let mut md = if md_on {
        load_rustllama_md(&client, &model_label, ctx_size, md_max, config_path).await
    } else {
        Default::default()
    };
    if md_on {
        print_rustllama_md(&md, true);
    }
    loop {
        let line = match rl.readline("> ") {
            Ok(l) => l,
            Err(rustyline::error::ReadlineError::Interrupted)
            | Err(rustyline::error::ReadlineError::Eof) => break,
            Err(e) => return Err(e.into()),
        };
        // PowerShell on Windows pipes a UTF-8 BOM at stream start, which
        // would otherwise break the very first slash command (the BOM
        // appears before `/` and `strip_prefix('/')` fails). Strip it
        // defensively — the BOM is meaningless mid-stream too.
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if trimmed.is_empty() {
            continue;
        }
        let _ = rl.add_history_entry(trimmed);

        if let Some(rest) = trimmed.strip_prefix('/') {
            let cmd = rest.split_whitespace().next().unwrap_or("");
            let arg = rest[cmd.len()..].trim().to_string();
            match cmd {
                "exit" | "quit" => break,
                "help" => {
                    // Slash commands mirror the `rustllama` CLI verbs.
                    println!("commands (mirror the CLI verbs):");
                    println!("  /exit, /quit       quit");
                    println!("  /help              this list");
                    println!("  /reset, /clear     drop user+assistant history (system kept)");
                    println!("  /system <text>     replace the system prompt (omit text to clear)");
                    println!("  /regenerate        re-run the last user turn (drop prior assistant reply)");
                    println!(
                        "  /rustllama-md [on|off|reload]  RUSTLLAMA.md in the system prompt (current: {})",
                        if md_on { "on" } else { "off" }
                    );
                    println!("  model (like `rustllama model`):");
                    println!("    /model <id>          quick-switch THIS chat's model");
                    println!("    /model list          list models on the connected server");
                    println!("    /model load <ref>    load a model (no promote; hub ref or path)");
                    println!("    /model default <ref> load + promote to server default");
                    println!("    /model unload <id>   unload a model (not the default)");
                    println!("  chat history (like `rustllama chat`):");
                    println!("    /chat list           list saved sessions");
                    println!("    /chat save [name]    persist this conversation");
                    println!("    /chat resume <name>  reload a saved session into this chat");
                    println!("    /chat delete <name>  delete a saved session");
                    println!("  sampling / output:");
                    println!(
                        "    /temp <0..2>       sampling temperature; alias /temperature (current: {})",
                        fmt_sampling_opt(temperature)
                    );
                    println!(
                        "    /top_p <0..1>      nucleus-sampling cutoff (current: {})",
                        fmt_sampling_opt(top_p)
                    );
                    println!(
                        "    /top_k <0|N>       keep top-K tokens; 0 = full vocab (current: {})",
                        fmt_sampling_opt(top_k)
                    );
                    println!(
                        "    /repeat_penalty <0.5..2.0>  discourage repeats; 1.0 = off (current: {})",
                        fmt_sampling_opt(repeat_penalty)
                    );
                    println!(
                        "    /presence_penalty <-2..2>   curb run-on/emoji spiral; unset = model default (current: {})",
                        fmt_sampling_opt(presence_penalty)
                    );
                    println!("    /max_tokens <n>    per-turn token cap (current: {max_tokens})");
                    println!(
                        "    /auto [on|off]     toggle auto-run of proposed tool calls (current: {})",
                        if auto_tools { "on" } else { "off" }
                    );
                    println!(
                        "    /clarify [on|off]  let the model ask clarifying questions (current: {})",
                        if clarify_enabled { "on" } else { "off" }
                    );
                    println!("    /save <path>       append the last assistant message to a file");
                    println!(
                        "    /transcript <path> dump the full conversation as markdown to a file"
                    );
                    continue;
                }
                "reset" | "clear" => {
                    messages.retain(|m| m.role == "system");
                    println!("[history cleared, system preserved]");
                    continue;
                }
                "rustllama-md" | "rustllama_md" => {
                    match arg.as_str() {
                        "on" => md_on = true,
                        "off" => md_on = false,
                        "" | "reload" => {}
                        other => {
                            println!("usage: /rustllama-md [on|off|reload] (got `{other}`)");
                            continue;
                        }
                    }
                    if md_on {
                        md =
                            load_rustllama_md(&client, &model_label, ctx_size, md_max, config_path)
                                .await;
                    }
                    print_rustllama_md(&md, md_on);
                    for f in md.files.iter().filter(|f| md_on && f.kept_tokens > 0) {
                        println!(
                            "\x1b[2m  {} ({} tokens)\x1b[0m",
                            f.path.display(),
                            f.kept_tokens
                        );
                    }
                    continue;
                }
                "system" => {
                    messages.retain(|m| m.role != "system");
                    if !arg.is_empty() {
                        messages.insert(
                            0,
                            ChatMessage {
                                role: "system".into(),
                                content: arg,
                            },
                        );
                    }
                    println!("[system prompt updated]");
                    continue;
                }
                "regenerate" | "regen" => {
                    // Drop the most recent assistant turn (if any) so
                    // the `messages` list ends with the last user turn,
                    // then re-run generation against that state.
                    if messages.last().map(|m| m.role.as_str()) == Some("assistant") {
                        messages.pop();
                    }
                    if !messages.iter().any(|m| m.role == "user") {
                        println!("no user turn to regenerate");
                        continue;
                    }
                    println!("[regenerating last turn]");
                    let req = build_repl_request(
                        model_label.clone(),
                        repl_request_messages(&messages, md_on.then_some(&md)),
                        temperature,
                        top_p,
                        top_k,
                        max_tokens,
                        repeat_penalty,
                        presence_penalty,
                        clarify_enabled,
                        compaction.clone(),
                    );
                    drive_chat_stream(&client, req, &mut messages, ctx_size).await?;
                    continue;
                }
                // `/model …` mirrors the `rustllama model` CLI verbs:
                //   /model              show the active model + usage
                //   /model list         list loaded models (server)
                //   /model load <ref>   load without promoting to default
                //   /model default <r>  load + promote to server default
                //   /model unload <id>  unload (refuses the default)
                //   /model <id>         quick-switch THIS chat's routing
                "model" => {
                    let sub = arg.split_whitespace().next().unwrap_or("");
                    let subarg = arg[sub.len()..].trim().to_string();
                    let model_before = model_label.clone();
                    match sub {
                        "" => {
                            let shown = if model_label.is_empty() {
                                "(server default)".to_string()
                            } else {
                                model_label.clone()
                            };
                            println!("current model: {shown}");
                            println!(
                                "usage: /model <id> | list | load <ref> | default <ref> | unload <id>"
                            );
                        }
                        "list" => match client.list_models().await {
                            Ok(v) => {
                                let data = v.get("data").and_then(|d| d.as_array());
                                match data {
                                    Some(arr) if !arr.is_empty() => {
                                        println!("available models:");
                                        for m in arr {
                                            let id =
                                                m.get("id").and_then(|s| s.as_str()).unwrap_or("?");
                                            let is_default = m
                                                .get("is_default")
                                                .and_then(|b| b.as_bool())
                                                .unwrap_or(false);
                                            let marker = if is_default { " (default)" } else { "" };
                                            let active = if *id == *model_label
                                                || (model_label.is_empty() && is_default)
                                            {
                                                " *"
                                            } else {
                                                ""
                                            };
                                            println!("  {id}{marker}{active}");
                                        }
                                    }
                                    _ => println!("(no models loaded)"),
                                }
                            }
                            Err(e) => println!("[error listing models: {e}]"),
                        },
                        "load" | "default" => {
                            if subarg.is_empty() {
                                println!("usage: /model {sub} <hub-ref|path>");
                                continue;
                            }
                            let promote = sub == "default";
                            let mut params = rustllama_client::LoadModelParams::default();
                            match classify_swap_target(&subarg) {
                                SwapTarget::Hub(h) => params.hub = Some(h),
                                SwapTarget::Path(p) => params.path = Some(p),
                            }
                            print!("[loading...");
                            let _ = std::io::Write::flush(&mut std::io::stdout());
                            match client.load_model(&params).await {
                                Ok(resp) => {
                                    let new_id = resp
                                        .get("model_id")
                                        .and_then(|s| s.as_str())
                                        .unwrap_or("?")
                                        .to_string();
                                    if promote {
                                        match client.set_default_model(&new_id).await {
                                            Ok(_) => {
                                                model_label = new_id.clone();
                                                println!(" loaded `{new_id}` (now default)]");
                                            }
                                            Err(e) => {
                                                println!(" loaded but failed to promote: {e}]")
                                            }
                                        }
                                    } else {
                                        println!(
                                            " loaded `{new_id}` (not default; /model {new_id} to route here)]"
                                        );
                                    }
                                }
                                Err(e) => println!(" failed: {e}]"),
                            }
                        }
                        "unload" => {
                            if subarg.is_empty() {
                                println!("usage: /model unload <id>");
                                continue;
                            }
                            // Refuse to unload the current default (same rule
                            // as the `rustllama model unload` CLI command).
                            let is_default = match client.list_models().await {
                                Ok(v) => v
                                    .get("data")
                                    .and_then(|d| d.as_array())
                                    .map(|arr| {
                                        arr.iter().any(|m| {
                                            m.get("id").and_then(|s| s.as_str())
                                                == Some(subarg.as_str())
                                                && m.get("is_default")
                                                    .and_then(|b| b.as_bool())
                                                    .unwrap_or(false)
                                        })
                                    })
                                    .unwrap_or(false),
                                Err(_) => false,
                            };
                            if is_default {
                                println!(
                                    "[`{subarg}` is the default model and can't be unloaded; /model default <other> first]"
                                );
                                continue;
                            }
                            match client.unload_model(&subarg).await {
                                Ok(_) => println!("[unloaded `{subarg}`]"),
                                Err(e) => println!("[error: {e}]"),
                            }
                        }
                        // Bare `/model <id>` — quick-switch this chat's routing.
                        _ => {
                            model_label = arg.clone();
                            println!("[switched to model: {model_label}]");
                        }
                    }
                    // Another model counts RUSTLLAMA.md with its own tokenizer.
                    if md_on && model_label != model_before {
                        md =
                            load_rustllama_md(&client, &model_label, ctx_size, md_max, config_path)
                                .await;
                        for w in md.warnings() {
                            println!("[33mRUSTLLAMA.md: {w}[0m");
                        }
                    }
                    continue;
                }
                "temp" | "temperature" => {
                    match arg.parse::<f32>() {
                        Ok(t) if (0.0..=2.0).contains(&t) => {
                            temperature = Some(t);
                            println!("[temperature = {t}]");
                        }
                        Ok(_) => println!("temperature out of range [0.0, 2.0]"),
                        Err(_) => println!("usage: /temp <0.0..2.0>"),
                    }
                    continue;
                }
                "max_tokens" => {
                    match arg.parse::<u32>() {
                        Ok(n) if n > 0 && n <= 32768 => {
                            max_tokens = n;
                            println!("[max_tokens = {max_tokens}]");
                        }
                        Ok(_) => println!("max_tokens out of range (1..=32768)"),
                        Err(_) => println!("usage: /max_tokens <n>"),
                    }
                    continue;
                }
                // Toggle auto-run-tools (accept proposed tool calls without
                // prompting). `on`/`off` force a state; bare toggles.
                "auto" => {
                    auto_tools = match arg.as_str() {
                        "on" => true,
                        "off" => false,
                        "" => !auto_tools,
                        other => {
                            println!("usage: /auto [on|off]  (got `{other}`)");
                            continue;
                        }
                    };
                    println!("[auto-tools {}]", if auto_tools { "on" } else { "off" });
                    continue;
                }
                "clarify" => {
                    clarify_enabled = match arg.as_str() {
                        "on" => true,
                        "off" => false,
                        "" => !clarify_enabled,
                        other => {
                            println!("usage: /clarify [on|off]  (got `{other}`)");
                            continue;
                        }
                    };
                    println!(
                        "[clarifying questions {}]",
                        if clarify_enabled { "on" } else { "off" }
                    );
                    continue;
                }
                "top_p" => {
                    match arg.parse::<f32>() {
                        Ok(p) if (0.0..=1.0).contains(&p) => {
                            top_p = Some(p);
                            println!("[top_p = {p}]");
                        }
                        Ok(_) => println!("top_p out of range [0.0, 1.0]"),
                        Err(_) => println!("usage: /top_p <0.0..1.0>"),
                    }
                    continue;
                }
                "top_k" => {
                    match arg.parse::<u32>() {
                        Ok(k) if k <= 1_000_000 => {
                            top_k = Some(k);
                            println!(
                                "[top_k = {k} ({})]",
                                if k == 0 { "disabled" } else { "active" }
                            );
                        }
                        Ok(_) => println!("top_k absurdly large"),
                        Err(_) => println!("usage: /top_k <0 = disabled | 1..>"),
                    }
                    continue;
                }
                "repeat_penalty" => {
                    match arg.parse::<f32>() {
                        Ok(rp) if (0.5..=2.0).contains(&rp) => {
                            repeat_penalty = Some(rp);
                            println!("[repeat_penalty = {rp}]");
                        }
                        Ok(_) => println!("repeat_penalty out of range [0.5, 2.0]"),
                        Err(_) => println!("usage: /repeat_penalty <0.5..2.0>"),
                    }
                    continue;
                }
                "presence_penalty" => {
                    match arg.parse::<f32>() {
                        Ok(pp) if (-2.0..=2.0).contains(&pp) => {
                            presence_penalty = Some(pp);
                            println!("[presence_penalty = {pp}]");
                        }
                        Ok(_) => println!("presence_penalty out of range [-2.0, 2.0]"),
                        Err(_) => println!("usage: /presence_penalty <-2.0..2.0>"),
                    }
                    continue;
                }
                "save" => {
                    if arg.is_empty() {
                        println!("usage: /save <path>");
                        continue;
                    }
                    let last_assistant = messages
                        .iter()
                        .rev()
                        .find(|m| m.role == "assistant")
                        .map(|m| m.content.clone());
                    match last_assistant {
                        Some(text) => {
                            use std::io::Write;
                            let mut f = std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(&arg)?;
                            writeln!(f, "{text}")?;
                            println!("appended to {arg}");
                        }
                        None => println!("no assistant response yet"),
                    }
                    continue;
                }
                "transcript" => {
                    if arg.is_empty() {
                        println!("usage: /transcript <path>");
                        continue;
                    }
                    use std::io::Write;
                    let mut f = std::fs::File::create(&arg)?;
                    writeln!(f, "# rustllama chat transcript")?;
                    writeln!(f, "model: {model_label}\n")?;
                    for m in &messages {
                        writeln!(f, "## {}\n", m.role)?;
                        writeln!(f, "{}\n", m.content)?;
                    }
                    println!("wrote transcript to {arg} ({} messages)", messages.len());
                    continue;
                }
                // `/chat …` mirrors the `rustllama chat` history verbs,
                // operating on the saved-session store + this live buffer:
                //   /chat list             list saved sessions
                //   /chat save [name]      persist the current conversation
                //   /chat resume <name>    replace the buffer with a session
                //   /chat delete <name>    delete a saved session
                "chat" => {
                    let sub = arg.split_whitespace().next().unwrap_or("");
                    let subarg = arg[sub.len()..].trim().to_string();
                    match sub {
                        "" | "list" => match session::list() {
                            Ok(entries) if entries.is_empty() => {
                                println!("(no saved sessions)");
                            }
                            Ok(entries) => {
                                println!("saved sessions (most-recently-updated first):");
                                for e in entries {
                                    println!(
                                        "  {:<24}  model={}  msgs={}  updated=epoch-{}",
                                        e.name, e.model, e.message_count, e.updated_at
                                    );
                                }
                            }
                            Err(e) => println!("[error listing sessions: {e}]"),
                        },
                        "save" => {
                            let name = if subarg.is_empty() {
                                format!("session-{}", session_default_name())
                            } else {
                                subarg
                            };
                            match session::save(&name, &model_label, &messages) {
                                Ok(path) => println!(
                                    "saved session `{name}` ({} messages) to {}",
                                    messages.len(),
                                    path.display()
                                ),
                                Err(e) => println!("[save failed: {e}]"),
                            }
                        }
                        "resume" | "load" => {
                            if subarg.is_empty() {
                                println!("usage: /chat resume <name>     (see /chat list)");
                                continue;
                            }
                            match session::load(&subarg) {
                                Ok(s) => {
                                    messages = s.messages;
                                    if !s.model.is_empty() {
                                        model_label = s.model;
                                    }
                                    println!(
                                        "resumed session `{}` ({} messages, model={})",
                                        s.name,
                                        messages.len(),
                                        model_label
                                    );
                                }
                                Err(e) => println!("[resume failed: {e}]"),
                            }
                        }
                        "delete" => {
                            if subarg.is_empty() {
                                println!("usage: /chat delete <name>     (see /chat list)");
                                continue;
                            }
                            match session::delete(&subarg) {
                                Ok(()) => println!("deleted session `{subarg}`"),
                                Err(e) => println!("[delete failed: {e}]"),
                            }
                        }
                        other => {
                            println!("unknown: /chat {other} (try list|save|resume|delete)");
                        }
                    }
                    continue;
                }
                other => {
                    println!("unknown command: /{other} (try /help)");
                    continue;
                }
            }
        }

        messages.push(ChatMessage {
            role: "user".into(),
            content: trimmed.to_string(),
        });

        // Drive the turn, then service any interactive follow-up (CLARIFY
        // option pick / tool-confirm) by appending a user turn and
        // re-issuing, until the model finishes normally.
        loop {
            let req = build_repl_request(
                model_label.clone(),
                repl_request_messages(&messages, md_on.then_some(&md)),
                temperature,
                top_p,
                top_k,
                max_tokens,
                repeat_penalty,
                presence_penalty,
                clarify_enabled,
                compaction.clone(),
            );
            match drive_chat_stream(&client, req, &mut messages, ctx_size).await? {
                StreamOutcome::Normal => break,
                StreamOutcome::AskUser { prompt, options } => {
                    // Record the question as an assistant turn so the
                    // follow-up request is coherent, then read the pick.
                    messages.push(ChatMessage {
                        role: "assistant".into(),
                        content: prompt,
                    });
                    match read_clarify_selection(&mut rl, &options)? {
                        Some(answer) => {
                            println!("\x1b[2m[you chose: {answer}]\x1b[0m");
                            messages.push(ChatMessage {
                                role: "user".into(),
                                content: answer,
                            });
                            // Loop: re-issue with the answer appended.
                        }
                        None => break, // aborted — leave the question in view
                    }
                }
                StreamOutcome::ToolCalls(calls) => {
                    let summary = summarize_tool_calls(&calls);
                    if auto_tools {
                        println!("\x1b[2m[auto-accepted tool call: {summary}]\x1b[0m");
                        break;
                    }
                    println!("[model proposes tool call: {summary}]");
                    let ans = match rl.readline("run it? [y/N] ") {
                        Ok(l) => l,
                        Err(rustyline::error::ReadlineError::Interrupted)
                        | Err(rustyline::error::ReadlineError::Eof) => break,
                        Err(e) => return Err(e.into()),
                    };
                    let approved =
                        matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes" | "a");
                    if approved {
                        // The REPL has no tool executor, so "approve" just
                        // acknowledges — nothing runs.
                        println!("[approved — the chat has no tool executor, so nothing ran]");
                        break;
                    }
                    // Deny: ask the model to answer directly, then re-issue.
                    messages.push(ChatMessage {
                        role: "user".into(),
                        content: "Please don't run that tool — answer directly instead.".into(),
                    });
                }
            }
        }
        continue;
    }

    if let Some(hp) = history_path {
        let _ = rl.save_history(&hp);
    }
    println!("bye.");
    Ok(())
}

/// Default session name when `/save_session` is invoked without an
/// argument. Uses epoch-seconds so we never collide with an existing
/// session unless the user is calling /save_session twice in the same
/// second (in which case overwriting their own save is reasonable).
fn session_default_name() -> String {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs().to_string())
        .unwrap_or_else(|_| "now".into())
}

/// Run one streaming chat round-trip from the REPL: send the request,
/// print tokens as they arrive, and stash the assembled assistant reply
/// onto `messages` (or pop the trailing user turn on error). Shared by
/// the main "user typed a message" path and the `/regenerate` command.
/// One-shot text completion via `POST /v1/completions`. Bypasses the
/// chat template — the prompt goes verbatim. Used by `rustllama
/// generate` for scripts / CI / quick smoke tests.
///
/// Reads stdin when `read_stdin` is true and appends it to `prompt`
/// (separated by `\n` when both are non-empty). When `as_json` is
/// true, the full `CompletionResponse` JSON is printed; otherwise
/// just the generated text (no trailing newline added — clients can
/// pipe directly without trimming).
#[allow(clippy::too_many_arguments)]
async fn generate_oneshot(
    config_path: &std::path::Path,
    prompt: String,
    read_stdin: bool,
    model: Option<String>,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    repeat_penalty: f32,
    seed: Option<u64>,
    suffix: Option<String>,
    stream: bool,
    as_json: bool,
    base_url: Option<String>,
) -> anyhow::Result<()> {
    use rustllama_client::{Client, CompletionRequest};
    use std::io::Read as _;

    if stream && as_json {
        anyhow::bail!("--stream and --json are mutually exclusive");
    }

    // Assemble the prompt: arg + optional stdin (newline-joined).
    let mut full_prompt = prompt;
    if read_stdin {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf)?;
        let trimmed = buf.trim_end_matches('\n').to_string();
        if !trimmed.is_empty() {
            if !full_prompt.is_empty() {
                full_prompt.push('\n');
            }
            full_prompt.push_str(&trimmed);
        }
    }
    if full_prompt.is_empty() {
        anyhow::bail!("generate: empty prompt (pass arg or `--stdin`)");
    }

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let server_url = resolve_base_url(&cfg, base_url.as_deref());
    let client = Client::new(server_url.as_str())?;

    let req = CompletionRequest {
        model: model.unwrap_or_default(),
        prompt: full_prompt,
        suffix,
        temperature: Some(temperature),
        top_p: Some(top_p),
        // `0` is the sentinel for "no top-k truncation"; passing
        // `None` drops the field from the wire JSON so the server
        // applies its own default. Mirror the same for
        // repeat_penalty = 1.0 (= "no penalty").
        top_k: if top_k == 0 { None } else { Some(top_k) },
        repeat_penalty: if (repeat_penalty - 1.0).abs() < 1e-6 {
            None
        } else {
            Some(repeat_penalty)
        },
        max_tokens: Some(max_tokens),
        stop: Vec::new(),
        seed,
        stream: false,
    };

    if stream {
        use futures::StreamExt as _;
        use rustllama_client::CompletionEvent;
        use std::io::Write as _;
        let mut stream = client
            .completions_stream(req)
            .await
            .map_err(|e| anyhow::anyhow!("/v1/completions stream failed: {e}"))?;
        while let Some(ev) = stream.next().await {
            match ev {
                Ok(CompletionEvent::Content(t)) => {
                    print!("{t}");
                    let _ = std::io::stdout().flush();
                }
                Ok(CompletionEvent::Finish(_)) => break,
                Ok(CompletionEvent::Error(e)) => {
                    anyhow::bail!("server error: {e}");
                }
                Ok(CompletionEvent::Usage(_)) => {
                    // Stats are tracked server-side; the CLI's
                    // streaming path stays output-pure (just text).
                }
                Err(e) => anyhow::bail!("stream error: {e}"),
            }
        }
        return Ok(());
    }

    let resp = client
        .completions(&req)
        .await
        .map_err(|e| anyhow::anyhow!("/v1/completions failed: {e}"))?;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::to_value(&CompletionResponseShim {
                id: &resp.id,
                model: &resp.model,
                system_fingerprint: resp.system_fingerprint.as_deref(),
                choices: resp
                    .choices
                    .iter()
                    .map(|c| CompletionChoiceShim {
                        text: &c.text,
                        index: c.index,
                        finish_reason: c.finish_reason.as_deref(),
                    })
                    .collect(),
                usage: resp.usage.as_ref().map(|u| UsageShim {
                    prompt_tokens: u.prompt_tokens,
                    completion_tokens: u.completion_tokens,
                    total_tokens: u.total_tokens,
                    prefill_ms: u.prefill_ms,
                    decode_ms: u.decode_ms,
                    tokens_prefilled: u.tokens_prefilled,
                    cache_hit_tokens: u.cache_hit_tokens,
                }),
            })?)?
        );
    } else {
        // Print just the text from choice[0]. Editor scripts can
        // pipe directly: `rustllama generate "..." | tee out.txt`.
        let text = resp.choices.first().map(|c| c.text.as_str()).unwrap_or("");
        print!("{text}");
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }
    Ok(())
}

/// Local shim structs used to re-serialize the `CompletionResponse`
/// for `--json` output. The client crate's response struct is
/// deserialize-only; round-tripping through these shims avoids
/// adding `Serialize` to the public client types.
#[derive(serde::Serialize)]
struct CompletionResponseShim<'a> {
    id: &'a str,
    model: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_fingerprint: Option<&'a str>,
    choices: Vec<CompletionChoiceShim<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<UsageShim>,
}

#[derive(serde::Serialize)]
struct CompletionChoiceShim<'a> {
    text: &'a str,
    index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<&'a str>,
}

#[derive(serde::Serialize)]
struct UsageShim {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decode_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tokens_prefilled: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_hit_tokens: Option<u32>,
}

/// One-shot embedding via `POST /v1/embeddings`. Symmetric to
/// `generate_oneshot` for the embedding model. Output modes:
///   - default: prints a summary (`dim=4096, ||v||=1.000, first=[...], last=[...]`)
///   - `--full`: prints every f32 on one line, space-separated
///   - `--json`: prints the full EmbeddingsResponse JSON
#[allow(clippy::too_many_arguments)]
async fn embed_oneshot(
    config_path: &std::path::Path,
    input: String,
    read_stdin: bool,
    model: Option<String>,
    dimensions: Option<u32>,
    as_json: bool,
    full: bool,
    base_url: Option<String>,
) -> anyhow::Result<()> {
    use rustllama_client::{Client, EmbeddingValue, EmbeddingsInput, EmbeddingsRequest};
    use std::io::Read as _;

    if as_json && full {
        anyhow::bail!("--full and --json are mutually exclusive");
    }

    let mut full_input = input;
    if read_stdin {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf)?;
        let trimmed = buf.trim_end_matches('\n').to_string();
        if !trimmed.is_empty() {
            if !full_input.is_empty() {
                full_input.push('\n');
            }
            full_input.push_str(&trimmed);
        }
    }
    if full_input.is_empty() {
        anyhow::bail!("embed: empty input (pass arg or `--stdin`)");
    }

    let cfg = rustllama_config::load(config_path).unwrap_or_default();
    let server_url = resolve_base_url(&cfg, base_url.as_deref());
    let client = Client::new(server_url.as_str())?;

    let req = EmbeddingsRequest {
        model,
        input: EmbeddingsInput::Single(full_input),
        encoding_format: None,
        dimensions,
    };
    let resp = client
        .embeddings(&req)
        .await
        .map_err(|e| anyhow::anyhow!("/v1/embeddings failed: {e}"))?;

    if as_json {
        // Round-trip through a serializable shim — like generate
        // --json, this avoids adding Serialize to the public
        // deserialize-only response types.
        let vectors: Vec<serde_json::Value> = resp
            .data
            .iter()
            .map(|item| match &item.embedding {
                EmbeddingValue::Floats(v) => serde_json::json!({
                    "object": item.object,
                    "index": item.index,
                    "embedding": v,
                }),
                EmbeddingValue::Base64(s) => serde_json::json!({
                    "object": item.object,
                    "index": item.index,
                    "embedding": s,
                }),
            })
            .collect();
        let payload = serde_json::json!({
            "object": resp.object,
            "data": vectors,
            "model": resp.model,
            "usage": {
                "prompt_tokens": resp.usage.prompt_tokens,
                "total_tokens": resp.usage.total_tokens,
            },
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    let item = resp
        .data
        .first()
        .ok_or_else(|| anyhow::anyhow!("server returned no embedding vectors"))?;
    let vec_f32: Vec<f32> = match &item.embedding {
        EmbeddingValue::Floats(v) => v.clone(),
        EmbeddingValue::Base64(_) => anyhow::bail!(
            "embedding came back base64-encoded; pass `--json` to inspect raw or omit encoding_format"
        ),
    };

    if full {
        let strs: Vec<String> = vec_f32.iter().map(|x| format!("{x}")).collect();
        println!("{}", strs.join(" "));
    } else {
        // Compact summary: dim, L2 norm, first/last 8 elements.
        let norm: f32 = vec_f32.iter().map(|x| x * x).sum::<f32>().sqrt();
        let take = 8usize.min(vec_f32.len());
        let head = vec_f32[..take]
            .iter()
            .map(|x| format!("{x:.4}"))
            .collect::<Vec<_>>()
            .join(", ");
        let tail = if vec_f32.len() > 2 * take {
            let start = vec_f32.len() - take;
            let s = vec_f32[start..]
                .iter()
                .map(|x| format!("{x:.4}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!(", …, {s}")
        } else {
            String::new()
        };
        println!(
            "dim={}, ||v||={:.4}, first={}: [{}{}]",
            vec_f32.len(),
            norm,
            take,
            head,
            tail,
        );
        println!(
            "(model={}, prompt_tokens={})",
            resp.model, resp.usage.prompt_tokens
        );
    }
    Ok(())
}

/// What a streaming turn ended in — drives the REPL's interactive follow-up
/// (CLARIFY option pick / tool-confirm) after [`drive_chat_stream`] returns.
enum StreamOutcome {
    /// A normal completion (or an error already reported); nothing to prompt.
    Normal,
    /// CLARIFY: the model asked the user a question with selectable options.
    AskUser {
        prompt: String,
        options: Vec<String>,
    },
    /// The model proposed one or more tool calls; the REPL applies its
    /// confirm / auto-run policy over them.
    ToolCalls(Vec<rustllama_client::ToolCall>),
}

/// Build the outgoing chat history for a request, stripping each PRIOR
/// assistant turn's `<think>` reasoning span. Qwen3 (and other reasoning
/// models) expect only the final answer of earlier turns fed back on the next
/// turn — re-sending the `<think>` scratchpad drifts the context. The stored
/// `messages` keep the raw content (so `/save` and the on-screen transcript are
/// unaffected); this shapes only what goes on the wire.
fn history_for_request(
    messages: &[rustllama_client::ChatMessage],
) -> Vec<rustllama_client::ChatMessage> {
    messages
        .iter()
        .map(|m| rustllama_client::ChatMessage {
            role: m.role.clone(),
            content: if m.role == "assistant" {
                rustllama_client::strip_reasoning(&m.content).to_string()
            } else {
                m.content.clone()
            },
        })
        .collect()
}

async fn drive_chat_stream(
    client: &rustllama_client::Client,
    req: rustllama_client::ChatRequest,
    messages: &mut Vec<rustllama_client::ChatMessage>,
    ctx_size: u32,
) -> anyhow::Result<StreamOutcome> {
    use futures::StreamExt as _;
    use rustllama_client::{ChatEvent, ChatMessage, StatsTimer};
    use std::io::Write as _;

    // Client-side timing for the compact per-reply stats line. The clock starts
    // at request-send (so TTFT ≈ the prefill latency the client sees, incl.
    // queue + network), and each streamed token advances the decode wall-time.
    // This is the SAME `StatsTimer`/`InferenceStats` helper the TUI and GUI
    // use, so the plain line REPL prints the identical readout on any terminal.
    let mut timer = StatsTimer::start();

    let mut stream = match client.chat_stream(req).await {
        Ok(s) => s,
        Err(e) => {
            println!("error: {e}");
            // The REPL prepared `messages` so the request would be sent —
            // since the request failed, drop the trailing user turn so
            // the next request doesn't include an unanswered prompt.
            if messages.last().map(|m| m.role.as_str()) == Some("user") {
                messages.pop();
            }
            return Ok(StreamOutcome::Normal);
        }
    };

    let mut content = String::new();
    // Bytes of the reasoning-STRIPPED answer already printed live. The REPL
    // hides a prompt-opened `<think>` reasoning span (Qwen3) that would
    // otherwise leak a bare `</think>` into the terminal — see the Content arm.
    let mut printed: usize = 0;
    let mut got_error = false;
    let mut last_usage: Option<rustllama_client::Usage> = None;
    // CLARIFY / tool-confirm signals — surfaced by the client just before
    // Finish. Handled by the caller after this turn's output is flushed.
    let mut ask_user: Option<(String, Vec<String>)> = None;
    let mut tool_calls: Option<Vec<rustllama_client::ToolCall>> = None;
    while let Some(ev) = stream.next().await {
        match ev {
            Ok(ChatEvent::Start(_)) => {}
            Ok(ChatEvent::Content(t)) => {
                // First token marks TTFT; every token bumps the decode count
                // (the client-side fallback when the server omits `usage`).
                timer.on_token();
                content.push_str(&t);
                // Reasoning-aware live print. A reasoning model (Qwen3) streams
                // its `<think>` scratchpad FIRST — the chat template opened
                // `<think>` in the PROMPT, so the completion carries only the
                // closing `</think>`. Until that close arrives we can't tell
                // reasoning from answer, so we HOLD output; once it closes,
                // `strip_reasoning` yields the answer and we stream it (and
                // everything after) live. A non-reasoning reply (no `</think>`)
                // is flushed once the stream ends (post-loop) — a deliberate
                // trade so a prompt-opened chain-of-thought is never shown here
                // (the TUI/GUI re-render and hide it continuously). The stored
                // `content` keeps the raw bytes for history/tool parsing.
                if content.contains("</think>") {
                    let visible = rustllama_client::strip_reasoning(&content);
                    if visible.len() > printed {
                        print!("{}", &visible[printed..]);
                        let _ = std::io::stdout().flush();
                        printed = visible.len();
                    }
                }
            }
            Ok(ChatEvent::AskUser {
                prompt, options, ..
            }) => {
                // Echo the question inline (it isn't content); the caller
                // prints the numbered options and reads a selection.
                print!("{prompt}");
                let _ = std::io::stdout().flush();
                ask_user = Some((prompt, options));
            }
            Ok(ChatEvent::ToolCalls(calls)) => {
                tool_calls = Some(calls);
            }
            Ok(ChatEvent::Usage(u)) => {
                // Save for printing after Finish — usage typically
                // arrives between the last Content chunk and Finish;
                // printing it here would interleave with token output.
                last_usage = Some(u);
            }
            // Do NOT stop at Finish: under `include_usage` the `usage` chunk comes AFTER
            // the finish chunk (OpenAI's order), so stopping here dropped the token counts
            // and the stats line read `ctx 1/4096 · 1 tok`. Drain to the end of the stream,
            // as the TUI and the GUI do.
            Ok(ChatEvent::Finish(_reason)) => {}
            Ok(ChatEvent::Error(e)) => {
                println!("\n[server error: {e}]");
                got_error = true;
                break;
            }
            Err(e) => {
                println!("\n[stream error: {e}]");
                got_error = true;
                break;
            }
        }
    }
    // Flush any answer not yet printed live: the tail after a reasoning span
    // closed, OR — for a non-reasoning reply that never emitted `</think>` — the
    // whole answer, which was held back so a prompt-opened reasoning span is
    // never shown. `strip_reasoning` returns the content unchanged when there is
    // no `</think>`, so a normal reply prints here in full.
    if !got_error {
        let visible = rustllama_client::strip_reasoning(&content);
        if visible.len() > printed {
            print!("{}", &visible[printed..]);
        }
    }
    println!();

    // Compact per-reply stats — the SAME `InferenceStats` one-liner the TUI /
    // GUI footer shows (e.g. `TTFT 0.74s · prefill 478 t/s · decode 17.8 t/s ·
    // ctx 467/8192 (6%) · 467 tok`), printed dim after the reply. Combines the
    // client-measured TTFT + decode wall-time with the server `usage` token
    // counts and the model's context size. Shown only on a clean finish; a
    // mid-reply error skips it. An all-unknown line (no server usage, no
    // measured timing) formats empty and is suppressed.
    if !got_error {
        let line = timer
            .snapshot(last_usage.as_ref(), ctx_size)
            .format_compact();
        if !line.is_empty() {
            println!("\x1b[2m[{line}]\x1b[0m");
        }
    }

    if got_error {
        if messages.last().map(|m| m.role.as_str()) == Some("user") {
            messages.pop();
        }
        return Ok(StreamOutcome::Normal);
    }
    if !content.is_empty() {
        messages.push(ChatMessage {
            role: "assistant".into(),
            content,
        });
    }
    // CLARIFY takes precedence over a tool-call terminus (mirrors the
    // server): the model paused to ask, so prompt the user for that.
    if let Some((prompt, options)) = ask_user {
        return Ok(StreamOutcome::AskUser { prompt, options });
    }
    if let Some(calls) = tool_calls {
        return Ok(StreamOutcome::ToolCalls(calls));
    }
    Ok(StreamOutcome::Normal)
}

/// Print numbered CLARIFY options and read the user's pick. A bare number
/// selects that option; any other non-empty line is used verbatim as a
/// freeform answer; an empty line defaults to the first option. Returns
/// `None` if the user aborted (Ctrl-C / EOF).
fn read_clarify_selection(
    rl: &mut rustyline::DefaultEditor,
    options: &[String],
) -> anyhow::Result<Option<String>> {
    println!();
    for (i, o) in options.iter().enumerate() {
        println!("  {}. {o}", i + 1);
    }
    let line = match rl.readline("choose> ") {
        Ok(l) => l,
        Err(rustyline::error::ReadlineError::Interrupted)
        | Err(rustyline::error::ReadlineError::Eof) => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(options.first().cloned());
    }
    if let Ok(n) = trimmed.parse::<usize>() {
        if n >= 1 && n <= options.len() {
            return Ok(Some(options[n - 1].clone()));
        }
    }
    Ok(Some(trimmed.to_string()))
}

/// One-line summary of proposed tool calls for the REPL.
fn summarize_tool_calls(calls: &[rustllama_client::ToolCall]) -> String {
    calls
        .iter()
        .map(|c| format!("{}({})", c.name, c.arguments))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_for_request_strips_prior_assistant_reasoning() {
        let msgs = vec![
            rustllama_client::ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            },
            rustllama_client::ChatMessage {
                role: "assistant".into(),
                content: "chain of thought here</think>Hello!".into(),
            },
            rustllama_client::ChatMessage {
                role: "user".into(),
                content: "again".into(),
            },
        ];
        let out = history_for_request(&msgs);
        // The prior assistant turn is re-sent WITHOUT its reasoning span.
        assert_eq!(out[1].content, "Hello!");
        // User turns are untouched, and the stored messages are not mutated.
        assert_eq!(out[0].content, "hi");
        assert_eq!(out[2].content, "again");
        assert_eq!(msgs[1].content, "chain of thought here</think>Hello!");
    }

    #[test]
    fn repl_request_omits_unset_sampling_and_keeps_overrides() {
        use rustllama_client::ChatMessage;
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "hi".into(),
        }];

        // Fresh REPL state (no /temp etc.): every sampling field is omitted so
        // the server applies its per-model recommendation; only the max_tokens
        // hard cap is sent.
        let req = build_repl_request(
            "m".into(),
            msgs.clone(),
            None,
            None,
            None,
            512,
            None,
            None,
            true,
            Some("summarize".into()),
        );
        assert_eq!(req.temperature, None);
        assert_eq!(req.top_p, None);
        assert_eq!(req.top_k, None);
        assert_eq!(req.repeat_penalty, None);
        assert_eq!(req.max_tokens, Some(512));
        // The serialized wire form must NOT carry the unset knobs (serde
        // `skip_serializing_if`), so the server never sees a client override.
        let wire = serde_json::to_value(&req).unwrap();
        assert!(wire.get("temperature").is_none());
        assert!(wire.get("top_p").is_none());
        assert!(wire.get("top_k").is_none());
        assert!(wire.get("repeat_penalty").is_none());

        // Explicit overrides (as the /temp, /top_k commands set) ARE sent;
        // unset fields still omitted.
        let req2 = build_repl_request(
            "m".into(),
            msgs,
            Some(0.3),
            None,
            Some(50),
            256,
            None,
            None,
            true,
            Some("summarize".into()),
        );
        assert_eq!(req2.temperature, Some(0.3));
        assert_eq!(req2.top_k, Some(50));
        assert_eq!(req2.top_p, None);
        assert_eq!(req2.repeat_penalty, None);
        let wire2 = serde_json::to_value(&req2).unwrap();
        // f32→f64 widening isn't bit-exact, so assert presence + epsilon, not ==.
        let t = wire2
            .get("temperature")
            .and_then(|v| v.as_f64())
            .expect("temperature present");
        assert!((t - 0.3).abs() < 1e-6);
        assert_eq!(wire2.get("top_k").and_then(|v| v.as_u64()), Some(50));
        assert!(wire2.get("top_p").is_none());
    }

    #[test]
    fn default_max_tokens_is_ctx_aware_and_never_512() {
        // Known context → default IS that context (capped), never the old 512.
        assert_eq!(default_max_tokens(2048), 2048);
        assert_eq!(default_max_tokens(8192), 8192);
        assert_ne!(default_max_tokens(8192), 512);
        // A huge context is capped so a single reply can't eat the whole window.
        assert_eq!(default_max_tokens(131_072), 8192);
        // Unknown context (metrics miss / no config) → the generous fallback.
        assert_eq!(default_max_tokens(0), 4096);
        assert_ne!(default_max_tokens(0), 512);
    }

    #[test]
    fn authority_host_brackets_ipv6_only() {
        // IPv4 / hostnames pass through untouched.
        assert_eq!(authority_host("127.0.0.1"), "127.0.0.1");
        assert_eq!(authority_host("0.0.0.0"), "0.0.0.0");
        assert_eq!(authority_host("localhost"), "localhost");
        // Bare IPv6 literals get bracketed for the URL/socket authority.
        assert_eq!(authority_host("::1"), "[::1]");
        assert_eq!(authority_host("fe80::1"), "[fe80::1]");
        // Already-bracketed input is left alone (idempotent).
        assert_eq!(authority_host("[::1]"), "[::1]");
    }

    #[test]
    fn classify_swap_target_hub_ref() {
        assert_eq!(
            classify_swap_target(
                "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:qwen2.5-coder-7b-instruct-q4_k_m.gguf"
            ),
            SwapTarget::Hub(
                "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:qwen2.5-coder-7b-instruct-q4_k_m.gguf"
                    .to_string()
            )
        );
    }

    #[test]
    fn classify_swap_target_unix_absolute_path() {
        assert_eq!(
            classify_swap_target("/home/user/models/model.gguf"),
            SwapTarget::Path(std::path::PathBuf::from("/home/user/models/model.gguf"))
        );
    }

    #[test]
    fn classify_swap_target_windows_path() {
        // C:\models\foo.gguf — has a colon but isn't a hub ref.
        let win = "C:\\models\\foo.gguf";
        assert_eq!(
            classify_swap_target(win),
            SwapTarget::Path(std::path::PathBuf::from(win))
        );
        // Forward-slash variant: C:/models/foo.gguf — still a path.
        let win_fwd = "C:/models/foo.gguf";
        assert_eq!(
            classify_swap_target(win_fwd),
            SwapTarget::Path(std::path::PathBuf::from(win_fwd))
        );
    }

    #[test]
    fn classify_swap_target_bare_filename_is_path() {
        // No `/` and no `:` — definitely a path (relative file).
        assert_eq!(
            classify_swap_target("model.gguf"),
            SwapTarget::Path(std::path::PathBuf::from("model.gguf"))
        );
    }

    #[test]
    fn parse_kv_dtype_accepts_known_spellings() {
        use rustllama_engine::KvDtype;
        for s in ["", "f32", "F32", "fp32", "float32"] {
            assert!(
                matches!(parse_kv_dtype(s).unwrap(), KvDtype::F32),
                "expected F32 for {s:?}"
            );
        }
        for s in ["q8_0", "Q8_0", "q8", "int8"] {
            assert!(
                matches!(parse_kv_dtype(s).unwrap(), KvDtype::Q8_0),
                "expected Q8_0 for {s:?}"
            );
        }
        // q4_0 KV is now a supported, autotune-picked dtype (contiguous
        // backend; whitening + kv-bias calibration). It used to be rejected.
        assert!(matches!(parse_kv_dtype("q4_0").unwrap(), KvDtype::Q4_0));
        assert!(parse_kv_dtype("nonsense").is_err());
    }

    /// The auto-context fit credits each memory saving: the f16 mirror, weights shared
    /// with a loaded model, and weights mapped from the file instead of copied.
    #[test]
    fn auto_ctx_fit_credits_each_memory_saving() {
        // Qwen3-4B (36 layers, 8 KV heads, head_dim 128) on an 8 GB card.
        let base = AutoCtxFit {
            n_layers: 36,
            n_kv_heads: 8,
            head_dim: 128,
            mirror_elem_bytes: 2,
            device_weights: 2500 << 20,
            flex_weights: 0,
            flex_stage: 0,
            device_capacity: 7900 << 20,
            devices: 1,
            host_weights: 0,
            host_avail: u64::MAX,
            host_bytes_per_32: 128,
        };
        assert_eq!(base.vram_per_ctx(), 147_456);
        assert_eq!(base.host_per_ctx(), 294_912);
        // (7900 * 0.95 - 2500 - 1536) MiB / 147456 B = 24668 -> 24576.
        assert_eq!(base.max_ctx(), 24_576);
        // An f32 mirror costs twice the VRAM per token.
        let f32_mirror = AutoCtxFit {
            mirror_elem_bytes: 4,
            ..base
        };
        assert_eq!(f32_mirror.max_ctx(), 12_288);
        // A second model that shares nothing doubles the weights to hold...
        let unshared_second = AutoCtxFit {
            device_weights: 5000 << 20,
            ..base
        };
        assert_eq!(unshared_second.max_ctx(), 6_656);
        // ...one that shares everything adds none: same window as the first.
        let shared_second = AutoCtxFit {
            device_weights: 2500 << 20,
            ..base
        };
        assert_eq!(shared_second.max_ctx(), base.max_ctx());
        // Host RAM bounds the f32 KV cache to half of what is left after the weights:
        // copied weights take their 2500 MiB out of 8 GiB first, mapped ones do not.
        let copied = AutoCtxFit {
            host_avail: 8192 << 20,
            host_weights: 2500 << 20,
            ..base
        };
        assert_eq!(copied.max_ctx(), 9_984);
        let mapped = AutoCtxFit {
            host_avail: 8192 << 20,
            host_weights: 0,
            ..base
        };
        assert_eq!(mapped.max_ctx(), 14_336);
        // ...and an f16 host cache holds twice the tokens in the same RAM.
        let f16_host = AutoCtxFit {
            host_bytes_per_32: 64,
            ..mapped
        };
        assert_eq!(f16_host.host_per_ctx(), 147_456);
        assert_eq!(f16_host.max_ctx(), 24_576);
        // Packed host rows: 4-bit blocks are 18 bytes per 32 values, so a quarter of
        // that RAM already holds the whole VRAM-bounded window.
        let q4_host = AutoCtxFit {
            host_bytes_per_32: host_kv_bytes_per_32("q4_0"),
            host_avail: 2048 << 20,
            ..mapped
        };
        assert_eq!(q4_host.host_per_ctx(), 41_472);
        assert_eq!(q4_host.max_ctx(), 24_576);
        assert_eq!(host_kv_bytes_per_32("Q8_0"), 33);
        assert_eq!(host_kv_bytes_per_32("f32"), 128);
        // Never below the usable floor; no KV footprint => unbounded.
        let tiny = AutoCtxFit {
            device_capacity: 3000 << 20,
            ..base
        };
        assert_eq!(tiny.max_ctx(), 2_048);
        let no_kv = AutoCtxFit {
            n_kv_heads: 0,
            ..base
        };
        assert_eq!(no_kv.max_ctx(), u32::MAX);
    }

    /// Under the MoE expert placement the routed experts that do not fit stay in host
    /// memory: a model larger than the GPU is bounded by its other weights, and the
    /// window takes at most half of what is left, not the 2048-token floor.
    #[test]
    fn auto_ctx_fit_moe_experts_flex_to_host() {
        // Qwen1.5-MoE-like (24 layers, 16 KV heads, head_dim 128, f16 mirror):
        // 196608 bytes a token.
        let moe = AutoCtxFit {
            n_layers: 24,
            n_kv_heads: 16,
            head_dim: 128,
            mirror_elem_bytes: 2,
            device_weights: 1000 << 20,
            flex_weights: 7900 << 20,
            flex_stage: 260 << 20,
            device_capacity: 8000 << 20,
            devices: 1,
            host_weights: 0,
            host_avail: u64::MAX,
            host_bytes_per_32: 128,
        };
        assert_eq!(moe.vram_per_ctx(), 196_608);
        // Counted as device weights, the experts overflow the GPU: the floor.
        let rigid = AutoCtxFit {
            device_weights: 8900 << 20,
            flex_weights: 0,
            flex_stage: 0,
            ..moe
        };
        assert_eq!(rigid.max_ctx(), 2_048);
        // (8000 * 0.95 - 1000 - 1536 - 260) MiB / 2 / 196608 B = 12810 -> 12800.
        assert_eq!(moe.max_ctx(), 12_800);
        // Experts that all fit beside a larger window: the whole-model fit wins,
        // (7600 - 1000 - 1536 - 1000) MiB / 196608 B = 21674 -> 21504.
        let fits = AutoCtxFit {
            flex_weights: 1000 << 20,
            ..moe
        };
        assert_eq!(fits.max_ctx(), 21_504);
    }
}
