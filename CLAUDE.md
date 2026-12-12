# CLAUDE.md — rustllama

Guidance for Claude Code (and humans) working in this repo. Read this first; it
captures the non-obvious build rules, architecture, and gotchas that aren't
derivable from a quick look at the tree.

## What this is

**rustllama** is a from-scratch Rust LLM runtime — an OpenAI/Ollama-compatible
inference server + CLI + native egui GUI. It is **clean-room: no `llama.cpp`
dependency**. It owns its whole compute stack: a real-only kernel layer over
**Intel SYCL + NVIDIA CUDA + Apple Metal/MLX + CPU**, GGUF/safetensors loaders,
tokenizers, chat templating, a KV cache, sampling, an autotuner, and
quantization tooling.

- Targets: **Windows x64, Linux x64, Linux aarch64** (DGX Spark / GB10),
  **macOS arm64 (Apple Silicon) + x86_64 (Intel)**.
- License: **MIT OR Apache-2.0**, © 2026 Matt Smith (`LICENSE-MIT`,
  `LICENSE-APACHE`). Application workspace — every crate is `publish = false`.
- Status: experimental / pre-1.0 (`version = 0.1.1`). Edition 2021,
  `rust-version = 1.89`.

## Repo layout

```
crates/                         (23-crate Cargo workspace)
  rustllama-tensor              tensor types / dtype defs
  rustllama-gguf                GGUF read/write, quant encode/decode (26 formats)
  rustllama-safetensors         AWQ/GPTQ safetensors load path
  rustllama-tokenizer           tokenizers wrapper + chat detok (Utf8Stream)
  rustllama-kernels-cpu         SIMD CPU kernels (AVX2/AVX-512 x86, NEON aarch64, rayon matmul)
  rustllama-kernels-sycl        SYCL kernels (icx/icpx; x86 only — no-op stub on aarch64)
  rustllama-kernels-cuda        native CUDA kernels (nvcc; inert off-NVIDIA; Blackwell/Hopper TC)
  rustllama-kernels-mlx         Metal/MLX kernels (xcrun metal + ObjC++; inert off Apple)
  rustllama-kernels-common      what the GPU backends share: PackedKind, the device blocks'
                                format codes (BlockFmt -> generated rsl_formats.h), and the
                                kernel build scripts' helpers (IQ tables, kernel hash)
  rustllama-l0-sys              Level-Zero Sysman FFI (power/energy telemetry)
  rustllama-npu                 Intel OpenVINO / AMD XRT NPU compute offload (dlopen'd, default-on)
  rustllama-models              model archs, forward pass, device dispatch (accel.rs)
  rustllama-tuner               device fingerprint + autotune cache
  rustllama-engine              generation loop, sampling, KV cache, placement
  rustllama-config              config.toml schema + load/validate
  rustllama-hub                 HuggingFace hub download/cache
  rustllama-runtime             paths, server-record lockfile, crash handling
  rustllama-server              axum HTTP server (OpenAI + Ollama APIs, bearer auth)
  rustllama-client              HTTP client used by chat/lsp
  rustllama-gui                 native egui/eframe GUI (glow + winit; rfd dialogs)
  rustllama-rag                 code-aware RAG indexer (tree-sitter, opt-in)
  rustllama-lsp                 LSP bridge (inline completion via FIM)
  rustllama-cli                 the `rustllama` binary — all subcommands
app/
  desktop/                      the `rustllama` binary — CLI/GUI dispatcher; embeds the server + native egui GUI
scripts/                        build + release wrappers (see below)
docs/                           architecture.md, quant-formats.md, sycl-offload.md, ...
xtask/                          workspace automation
release/                        release artifact staging output
```

## Build & run  ← read this before building

The compute kernels are **real-only and always compiled** — there are **no
`sycl`/`cuda`/`mock` cargo features**. Backends are detected at startup. This
means:

- Building any crate that transitively touches the kernel layer requires
  **Intel oneAPI (`icx`/`icpx`) AND the CUDA Toolkit (`nvcc`) on PATH**.
- `scripts\build-env.bat <cargo args…>` sets up that env (MSVC vcvars + oneAPI
  setvars + auto-detected `CUDA_PATH`) and then runs cargo. **Always build the
  GPU-dependent crates through it**, never bare `cargo build`.

**Canonical commands** (run from repo root; on Windows invoke the `.bat`
wrappers via the PowerShell tool, not a long `cmd /c` string — the harness
mangles long batch strings):

| Goal | Command |
|------|---------|
| GUI release artifact (native egui) | `scripts\build.bat` |
| Headless server/CLI build | `scripts\build.bat --headless` |
| Linux x86_64 / aarch64 build in Docker | `scripts\build-linux-gpu-docker.bat` / `scripts\build-linux-arm64-gpu-docker.bat` |
| Arbitrary cargo cmd with the full toolchain env | `scripts\build-env.bat build --release …` |
| Check a **toolchain-free** crate (no env needed) | `cargo check -p rustllama-runtime` |

The **10 toolchain-free crates** (no transitive `kernels-sycl`/`kernels-cuda`
dep) can be built/checked/tested with plain cargo, and are what CI's
`cargo-check` job builds/tests on a plain Windows runner: `rustllama-config`,
`-tensor`, `-tokenizer`, `-gguf`, `-kernels-cpu`, `-l0-sys`, `-runtime`,
`-hub`, `-npu`, `-kernels-common`. Everything else (models, engine, server, cli, tuner, app, and
the crates that pull them) needs the GPU toolchains; CI now also validates these
via the `gpu-tests` Docker job (`continue-on-error`, builds
`scripts/Dockerfile.linux-gpu` and tests models/engine/server/tuner/cli inside
it), and they're built on a dev box with both toolchains installed. Source of
truth: `.github/workflows/ci.yml`.

**Reading build results:** PowerShell `... | Tee-Object | Select-Object` masks
cargo's exit code — don't trust `$LASTEXITCODE` through a pipe. Redirect to a
log (`cmd /c "scripts\build.bat > build.log 2>&1"`) and scan for `error[`. The
8-line vcvars `'M' is not recognized` noise from `build-env.bat` is **benign**,
not a failure.

**Process hygiene:** before launching `rustllama.exe` to actually *run*
inference, kill stale `rustllama` + `cmd` processes — a leftover server holds
RAM and OOMs the new run. (This does **not** apply before a *build*; killing
`cmd.exe` mid-session also slows subsequent `cmd /c` spawns.)

**Profiles:** `release` keeps `debug = 1` (so `cdb.exe` can symbolize hangs);
`dist` (`cargo build --profile dist`) is the ship profile (fat LTO, stripped).
**Never set `panic = "abort"`** — the embedded server thread relies on
`catch_unwind`.

## Kernel layer & device model

- **SYCL, CUDA, and Metal GPUs are first-class equals at the surface.** CPU is
  the 2nd-place fallback used only when no usable GPU is present. The
  **tuner/placement layer decides** actual device use from there, weighted by
  measured **performance and VRAM** — including on mixed SYCL+CUDA or
  multi-CUDA-of-varying-perf systems, with true cross-GPU layer distribution as
  the target (see `memory`/plan for the multi-GPU roadmap).
- matvec dispatch (`rustllama-models/src/accel.rs`) currently routes to ONE
  active backend: CUDA (`cuda_active()`) first if a usable NVIDIA GPU exists,
  else the SYCL device, else the Metal/MLX device (Apple Silicon), else CPU —
  gated by `n_gpu_layers`. Specialized tensor-core / matrix-engine GEMM paths
  layer on top — CUDA Blackwell FP4/FP6/FP8, Hopper FP8 `wgmma`, SYCL Intel
  XMX/DPAS bf16 — and **auto-enable per device, no env vars**: the `tune
  --validate-kernels` stage runs the parity probes on-device and caches a
  pass/fail verdict (`TuningResult.kernel_verdicts`); `accel.rs`'s gates
  (`fp4_tc_enabled`/`hopper_tc_enabled`/`xmx_enabled` → `kernel_verdict`) turn a
  path on only where it matched the CPU reference, off otherwise (fail-closed).
  The first-load path re-validates on a build/version change (self-heal).
- **Q4_K prefill GEMM path** (CUDA, the matvec on `prefill` is batched → GEMM,
  the ~2.3× prefill win): prefill was matvec-compute-bound, so the batched Q4_K
  matvec routes through a **weight-reusing tiled GEMM** instead of a per-token
  re-streaming matvec. Two kernels, both verdict + perf-gated like the TC paths,
  tried in order on the batched path (`n >= 16`; decode/single-row runs the
  **MMVQ-style f32 matvec** — one row per 4-warp block, 8 super-blocks of weight
  loads in flight, for Q4_K and Q6_K; graph-capturable, graded vs the CPU ref;
  `RUSTLLAMA_Q4K_MMVQ=0` / `RUSTLLAMA_Q6K_MMVQ=0` fall back to the 1-warp kernel;
  Q4_K runs 2 OR 4 rows per block so each f32 activation load serves all its rows (it
  was L1-bound on activation reads, not DRAM-bound); 2-vs-4 is AUTO per-system via the
  `matvec:q4_k_rows4` verdict (4-row banked only where it measured faster on the fused
  qkv+gate/up decode shape — LOSSLESS, bit-identical; fail-closed to 2; RTX 3070 Ti
  sm_86 picks 4 = +5.2% decode), `RUSTLLAMA_Q4K_MMVQ_ROWS=1|2|4` overrides; the
  STANDALONE Q4_K matvec (o_proj, a Q4_K ffn_down) stays at 2 rows — 4 rows there is 115
  regs and 3.3 waves of a 2560-row matrix (decode 161.1 vs 162.2 tok/s) —
  `RUSTLLAMA_Q4K_SOLO_ROWS=2|4` overrides that one alone; at K <= 2048 (8 super-blocks, ONE
  pass of a 4-warp block, so a 2-row block's launch is block-turnover bound) both take 4 rows
  (`rsl_q4k_rows_k`) and Q6_K a 4-row kernel (`matvec_q6_k_mmvq_rows_kernel`,
  `RUSTLLAMA_Q6K_ROWS=0` a row a block), the same bits — Gemma 1.1 2B decode 240.7 -> 261.3
  tok/s (its tied 256000 x 2048 Q6_K head had run at ~240 GB/s);
  the decode block runs q/k/v and gate/up each as ONE fused multi-matrix MMVQ
  launch, mixed Q4_K/Q6_K, bit-identical to the separate launches —
  `RUSTLLAMA_MMVQ_FUSE=0` disables; decode attention over the f16 KV mirror is
  split-KV and GQA-group-shared, K/V read once per KV head —
  `RUSTLLAMA_DECODE_F16_GQA=0` / `RUSTLLAMA_DECODE_F16_SPLIT=0` step back — and TILED: a
  warp takes 4 positions a step, all the group's head x position dots reduced in one
  transposed butterfly and each lane exponentiating only its own score, with the split
  count following the LIVE window (~64 positions a split; one split writes `out`
  directly, no partials / arrival) instead of max_ctx (16 splits of a few positions at a
  short context) — 9.9 -> 8.1 us a layer at ~72 positions, 16.6 -> 13.6 at ~576; Qwen3-4B
  decode with the qkv-post fusion below and the 2-row standalone Q4_K: 159.2 -> 165.6
  tok/s (llama.cpp 160.6), 152.4 -> 160.4 at depth 512 (156.9). The tiled kernel takes
  any group up to 8, a group of 3 run as 4 and 5..7 as 8 (pad heads get a zero query and
  are never stored) — Llama-3.2-3B's group of 3 read each K/V row 3 times on the per-head
  kernel before (decode at depth 512 201.3 -> 202.2 tok/s, llama.cpp 203.3).
  `RUSTLLAMA_DECODE_F16_TILE=0` steps back to the one-position form,
  `RUSTLLAMA_DECODE_F16_SPLIT_POS=<n>` moves the positions a split. A mirror shorter than
  1024 positions still splits up to 4 ways (`rsl_f16_decode_n_splits`): the per-layer device
  forwards' mirror starts at 256, which had been ONE split — the unsplit per-head kernel —
  so their decode ran slower at depth 8 than at 512 (Gemma 2 2B 205 -> 223 tok/s, llama.cpp
  213.6; Gemma 3 1B 374 -> 425; Gemma 1.1 2B 254 -> 272, 265;
  `RUSTLLAMA_DECODE_F16_SHORT_SPLITS=0` the old count). A group of 8 at width 256 (Gemma
  1.1's MQA) needs 64.5 KB of shared memory in the tiled kernel and takes the per-head one;
  opting the tiled kernel into the larger carve-out LOST (one kv head: a grid of a few
  blocks, 272 -> 263 tok/s). The tiled kernel's split count stops at 32, not the per-head
  kernel's 16 (`rsl_f16_tile_max_splits`, `RUSTLLAMA_DECODE_F16_TILE_MAX_SPLITS=<n>`): at a
  16K window 16 splits of 8 kv heads were 128 blocks on 48 SMs, each streaming 1024
  positions — Qwen3-4B decode at depth 16384 86.7 -> 92.4 tok/s (llama.cpp 95.1),
  Llama-3.2-3B 111.0 -> 118.8 (122.4). That count is then WAVE-FITTED (`rsl_f16_tile_wave_fit`:
  the split count c <= it minimizing ceil(n_kv c / slots) / c, the smaller on a tie; slots =
  SMs x the occupancy API's blocks a SM): an RTX 3070 Ti holds 2 such blocks a SM, 96 slots,
  so 8 kv heads x 32 splits was 2.67 waves and the fit takes 12, one wave — at depth 16384 /
  8192 / 4096, Qwen3-4B 92.4 / 115.2 / 132.9 -> 96.4 / 120.9 / 139.0 tok/s (llama.cpp 95.1 /
  119.0 / 135.9), Llama-3.2-3B 118.7 / 148.3 / 170.1 -> 123.4 / 154.6 / 177.1 (122.4 / 153.3 /
  175.7), Qwen3-0.6B 191.5 / 276.5 / 366.9 -> 195.1 / 286.2 / 374.9 (177.3 / 251.6 / 317.4).
  `RUSTLLAMA_DECODE_F16_WAVE_FIT=0` (or a pinned `..._TILE_MAX_SPLITS`) keeps the count. The Q4_K
  decode matvecs can also run **W4A8** (int8 activations, LOSSY, graph-capturable +
  fused — one quant pass per q/k/v or gate/up group), auto-enabled only where the
  `matvec:q4_k_w4a8` verdict is correct AND faster, `RUSTLLAMA_Q4K_W4A8=0|1` to
  override — a WASH on Ampere vs the 2-row f32 kernel, so it auto-disables there):
  **int8 tensor cores** (`gemm_q4_k_w8a8_tc`, nvcuda::wmma
  s8, W8A8 — LOSSY, graded vs a fair W8A8 ref, `kernel_verdict("gemm:q4_k_w8a8_tc")`,
  enabled only where it beats the f32 GEMM) then the **register-blocked f32 GEMM**
  (`gemm_q4_k_f32`, BIT-EXACT, `kernel_verdict("gemm:q4_k_f32")`, the lossless
  fallback that still beats the re-streaming matvec). No env var.
- **Shared device attention context** (`rustllama-models/src/accel/dev_attn.rs`): the
  per-op CUDA and Metal/MLX attention paths — device K/V mirrors written a row a step, the
  epoch / valid-length staleness gate, Q / out and batched-prefill scratch, flash decode /
  prefill over f32 and every packed K/V format — are ONE generic body over `AttnDev`
  (buffer type, active gate, stream, error latch, per-thread context slot) and
  `AttnKernels` (the 16 flash kernels, listed once in the `attn_kernels!` macro; each
  backend forwards to its own crate's function of the same name and signature). They were
  two copies of ~2500 lines. `accel.rs` keeps the public `try_*_cuda_*` / `try_*_mlx_*`
  names as one-line wrappers. A kernel added to one backend goes in the macro list, so
  the other must have it too. SYCL keeps its own USM context (a different API shape).
- VRAM-fit placement (`rustllama-engine/src/placement_auto.rs`,
  `auto_n_gpu_layers`) budgets **CUDA-first** (mirrors dispatch), else Metal, else SYCL,
  else all-CPU. Once `tune` has banked per-device decode perf, the HEAT planner
  (`multi_gpu::plan_heat_placement` / `build_tiers`) places instead, one tier per measured
  device: CUDA, Metal (`mlx_gpu_key`, the unified pool as its budget), the active SYCL device
  — only where a SYCL device enumerates (`first_enabled_sycl_device_index` answers `Some(0)`
  with none, and the stub build's `device_info(0)` succeeds with zeros) — and the CPU. A Mac
  had banked its Metal decode as `sycl:0000::0MiB` (`measurement::active_gpu_slug` knew no
  Metal), the planner built a 0-byte GPU tier from it, and after its first-load autotune
  EVERY model there ran on the CPU (Qwen3-4B pp512 1.66 -> 3.02 s, decode 35 -> 27 tok/s).
  `tune --all` re-measures per-device perf where the cache lacks the active GPU's own key.
- Prefer-L0-over-OpenCL is only a **backend-view collapse** for enumeration; it
  is NOT a device preference — placement chooses the device.
- Devices are fingerprinted by **driver-invariant UUID** (SYCL
  `ext::intel::info::device::uuid`, CUDA `cudaDeviceProp.uuid`).
  `rustllama_tuner::system_fingerprint()` dedups GPUs across backends + CPU
  cores + RAM into one FNV-1a slug used as the tuner-cache key.

## Paths & state (binary-relative by default)

`rustllama_runtime::paths()` resolves all state **relative to the running exe by
default** (self-contained folder):

- `config.toml` sits **beside** the binary; `models/`, `tuning/`, `sessions/`,
  `runtime/`, `logs/` are subdirectories.
- Opt out to OS standard dirs (`%APPDATA%`/`%LOCALAPPDATA%`, XDG) via the
  `RUSTLLAMA_SYSTEM_DIRS` env var or a `system.flag` file next to the exe.
- `--config` and individual config keys still override specific paths. A
  relative `[model].path` resolves against the process CWD (not `models/`), so
  prefer absolute or a hub ref for the default model.

## CLI surface (`rustllama <cmd>`)

Top-level commands (each parent auto-provides a `help` subcommand; `/`-prefixed
commands in the chat REPL/TUI mirror this verb set):

- `serve` — start the HTTP server. `--model <gguf>` (repeatable; first = default),
  `--ip`, `--port`, `--api-key <token>` (requires `Authorization: Bearer`; flag >
  `RUSTLLAMA_API_KEY` > `[server].api_key`). `--lora <gguf>` merges a LoRA adapter
  into the FIRST (default) startup model at load (overrides `[model].lora`);
  `--eagle-head <gguf>` attaches an EAGLE draft head to it (overrides
  `[model].eagle_head`). Auto-tunes each model on first load.
- `chat` — interactive REPL, or full-screen `--tui`. `--resume <id|name>`,
  `--model`, `--system`, `--base-url`/`--ip`/`--port`/`--api-key` (default: the
  built-in server — see "Chat clients' server" below), `--no-rustllama-md`. History
  subcommands: `chat list|show|export|delete|search`.
- `generate` / `embed` — one-shot `/v1/completions` / `/v1/embeddings`.
- `model` — `list|pull|rm|use|inspect|load|unload|default|bench`. `use` sets the
  config default; `load`/`unload`/`default` manage the *running server's* loaded
  set (can't `unload` the current default). `bench` = synthetic prefill+decode;
  `--backend auto|cpu|cuda|sycl|metal|npu` measures ONE backend (the others' dispatch
  switched off; fails rather than measuring another device), `--threads` the CPU pool,
  `--no-head` times the prefill without the last token's LM head (as llama-bench's ppN).
- `config` — manage the on-disk config.
- `tune` — autotuner. `tune --all` runs every sweep (coordinate-descent),
  including the `--validate-kernels` stage (Stage 1c): it runs the GPU kernel
  parity probes on-device and caches a pass/fail verdict per kernel, which the
  dispatch gates read to auto-enable the Blackwell/Hopper/XMX tensor-core paths
  where they match the CPU reference. `tune --show` prints tuner-cache state.
  Individual sweeps: `--kv-dtype`, `--flash-attention`, `--kv-layout`,
  `--placement`, `--batch-size`, `--threads`, `--moe-placement`,
  `--flash-kv-min`, `--validate-kernels`, etc.
- `quantize` / `imatrix` / `kv-calibrate` — quantization + calibration tooling.
- `doctor` — diagnostics. `--sycl-smoke`, `--sycl-parity`, `--cuda-parity`,
  `--metal-parity`, `--cpu-parity` run the kernel parity/stability harnesses
  against the CPU reference (`--sycl-parity` subprocesses each probe — including
  an `xmx:gemm` probe — so a DEVICE_LOST only kills its child; `--cuda-parity`,
  `--metal-parity`, and `--cpu-parity` run in-process). `--sycl-tier-parity`
  validates the MoE tiered-expert PROMOTION path on a dedicated SYCL GPU
  (synthesize a Q4_K expert → promote to USM exactly as the tier does → run the
  real device-resident matvec dispatch → grade vs CPU); SKIPs off dedicated-SYCL
  HW (CUDA/integrated/MLX-unified/CPU, where the tier is a no-op). `--npu-parity`
  validates the NPU **compute offload** (Phase 5) for BOTH vendors — Intel
  (compile a MatMul to the NPU via OpenVINO) and AMD (a single-op ONNX `Gemm`
  run on the Ryzen AI / XDNA NPU via ONNX Runtime + the VitisAI EP) — grading
  each vs the CPU reference; each SKIPs off its vendor's NPU / runtime. The
  dispatch (`accel.rs`) auto-enables each NPU offload only where it both matched
  the CPU reference AND measured FASTER than the GPU/CPU at a representative
  prefill GEMM (verdicts `npu:{matmul_f32,faster_than_gpu}` for Intel,
  `npu:amd_{matmul_f32,faster_than_gpu}` for AMD, set by `tune
  --validate-kernels`) — no hardcoded CUDA-first gate, fail-closed off NPU HW.
  Also reports per-device `xmx_capable` (Intel XMX/DPAS capability).
  `--kernel-bench` is the builtin kernel benchmark for every arch / backend: each
  weight format's decode matvec and `--tokens` prefill GEMM on synthetic 4096x4096
  weights through the forward pass's own dispatch, plus the CPU attention kernels
  (µs, GB/s, GOPS); `--backend` / `--formats` / `--threads` select. On the CPU a
  `matvec-cold` row times the matvec over copies of the weight (>= 256 MiB, cycled, so each
  call reads DRAM as a model's decode does): the warm row runs from the L3.
- `gui` — launch the native egui GUI (`--base-url`/`--ip`/`--port`/`--api-key`, as
  `chat`). `lsp` — LSP bridge over stdio. `version`.

## Config & server

- `config.toml` sections: `[model]` (path/hub, chat_template, `mmproj`, `lora`,
  `eagle_head`), `[inference]` (n_gpu_layers, ctx_size,
  batch_size, kv_dtype (k_dtype overrides it), flash_attention, speculative_ngram,
  moe_placement, lock_ram_mb, `[inference.placement]`), `[server]`
  (bind_addr, **port 11434** default, api_key, require_auth_loopback,
  max_loaded_models, `concurrency`, `max_pending_per_model`, `result_cache_mb`,
  `reasoning_format`, `keep_alive`, `mcp_request_urls`, `compaction`), `[ui]` (`compaction`,
  `rustllama_md`, `rustllama_md_max_tokens`, `server_url`, `api_key`),
  `[tuning]` (auto_apply_* flags, opportunistic_refine),
  `[embeddings]`, `[reranker]`, `[[mcp_servers]]` (MCP servers for `/v1/responses`).
- **Auto context size:** `[inference].ctx_size` defaults to `0` = **AUTO**
  (`CTX_SIZE_AUTO`): at load the engine opens the model's own trained window
  (GGUF `<arch>.context_length`), capped at `rustllama_engine::CTX_AUTO_CAP`
  (32768) so a 128K/1M-ctx model doesn't reserve a giant KV cache by surprise;
  a sub-cap model gets exactly its trained window. Any explicit non-zero value
  is honored as-is (even above the trained length — relies on RoPE scaling).
  Resolution is centralized: both engines backstop a `0` in their load path
  (`auto_ctx_from_train`, reported via `n_ctx()` / `/v1/metrics.ctx_size`), and
  the serve-startup / placement-sweep / `model bench` paths resolve it up front
  (`resolve_config_ctx` → `peek_gguf_ctx_train`) so the KV-cost pricing + logs
  use the real window. There is no `serve --ctx-size` flag — set the config key
  (or a `--profile`).
  On a single CUDA GPU an AUTO window is additionally fitted to memory
  (`vram_capped_auto_ctx` / `AutoCtxFit` in the CLI): the device KV mirror at its real
  element size (f16 where that verdict is on), the weights this model does not share
  with a loaded one, ~1.5 GiB of fixed VRAM overhead, and a host K/V cache of at most
  half the free RAM (zero-copy weights take none of it) — 23.8K tokens for a 4B model
  on an 8 GB card. It only ever reduces; an explicit `ctx_size` is honored as-is. A MoE
  model under the MoE expert placement (`rustllama_engine::moe_expert_placement_applies`)
  is bounded by its OTHER weights: the routed experts that do not fit stay in host
  memory, so the window may take up to half of the VRAM left after the non-expert
  weights, the overhead and the staging buffer (the GPU-resident experts the rest), or
  the whole-model fit where that is larger (`AutoCtxFit::flex_weights`). Counted as
  device weights, a model larger than the GPU always got the 2048-token floor:
  Qwen1.5-MoE Q4_K_M (trained 32768) on an 8 GB RTX 3070 Ti now opens 11264, with 13
  of 24 layers' experts on the host (9 at ctx 4096: decode ~72 vs ~89 tok/s). Where that
  placement spreads over several GPUs (`moe_pipeline_placement_may_apply` and the model
  does not fit the first), the same fit runs over the sum of their free VRAM, the fixed
  overhead counted once per GPU.
  On a UNIFIED-memory NVIDIA GPU (DGX Spark / GB10: `integrated`, or aarch64 with the
  device total within 10% of MemTotal — `device_is_unified` / `rsl_cuda_device_unified`,
  `accel::unified_memory_gpu_active`) the window takes the host-memory fit instead (one
  pool), and free "VRAM" is `MemAvailable` from /proc/meminfo (free hugepages where
  HugePages_Total > 0) whenever that is larger: there `cudaMemGetInfo` does not count the
  page cache the OS can reclaim, and understates (`rsl_cuda_mem_info`,
  `gpu_detect::uma_adjusted_free`). WRITE-BLIND: no GB10 here.
- **Auto prefill chunk (batch_size):** `[inference].batch_size` is the prefill
  chunk size in tokens and defaults to `0` = **AUTO**: on the device-resident
  CUDA prefill path the engine sizes the chunk up to the measured sweet spot
  (2048) under a free-VRAM budget (a larger chunk amortizes the prefill GEMM's
  weight re-reads — ~1.13× pp2048 on Ampere), and falls back to 512 on the host
  path. `resolve_prefill_chunk` (engine) does the resolution per-prefill; the
  device-resident prefill GEMM's OOM fallback is the safety net. Any explicit
  non-zero `batch_size` is pinned as-is (manual override), and the autotuner's
  `tune --batch-size` sweep can bank a winner FOR THE TUNED MODEL — a model reads only its
  own (`TuningResult::for_model` clears the system-wide value, as for the K/V type): an
  inherited chunk cost another model 2-4% of pp16384 against AUTO. The sweep engages the
  batched device-resident path (`set_prefill_batched`) so it measures where chunk size
  actually matters. On a CUDA host `tune --all` leaves it AUTO without measuring (the
  device chunk is sized to free VRAM; `--thorough` measures).
- **Host K/V type on CUDA:** the device-resident blocks attend over their own device
  mirror; the host K/V cache is only where a token's K/V is written back and what the
  mirror is re-seeded from. So `kv_dtype = "f32"` or `"f16"` is a STORAGE choice there
  (`rustllama_kernels_cuda::HostKv`): f16 halves the host cache and the pooled prefix
  snapshots, halves the bytes drained per layer, and gives byte-identical output (it
  is exactly what an f16 mirror holds). `q8_0` and `q4_0` are PACKED storage behind
  the same paths (`HostKv::Coded` + `rustllama-models/src/kv_host_codec.rs`; the
  bytes are the ones those dtypes' host attention arms write, so a sequence can move
  between the two): decode speed and the output of an uninterrupted sequence are the
  mirror's, at 1/2 (q8_0) or ~1/3.5 (q4_0) of the f16 host RAM — but a mirror REBUILT
  from the host copy (restored prefix, another model's turn) holds 8-/4-bit rows, so
  the same prompt can continue differently cold vs. restored. That is LOSSY and why
  the tuner's K/V stage grades every candidate with the mirror rebuilt before each
  token (`accel::set_kv_mirror_rebuild_probe`) and picks the smallest type that
  still matches f32 exactly and is within 3% of the fastest in decode AND in a
  512-token prefill (`KV_PREFILL_PROBE_TOKENS`). Row packing is on the CPU (AVX2,
  `rustllama-kernels-cpu/src/kv_pack.rs`): ~1.5% (q8_0) / ~2.6% (q4_0) of decode on a
  1.8 GHz Xeon, but every prefill layer's whole chunk is packed as it drains, inside
  the block (pp512 under q8_0: Qwen3-0.6B 19 -> 86 ms, Qwen3-4B Q4_K_M +35 ms) — graded
  on decode alone, the stage picked q8_0 for that. `RUSTLLAMA_HOST_KV_PACKED=0` puts
  those two dtypes back on the host attention path. Other KV dtypes take the host
  attention path; the per-layer (non-step-graph) CUDA decode blocks are f32-host only. The SYCL decode and
  prefill blocks and the Metal decode block take f32 OR f16 host K/V (`accel::HostKvRows`;
  the SYCL mirror is f16, so an f16 host row is its bits — the prefill block copies the
  chunk's mirror rows down, flags bit 2; the Metal mirror is f32, an f16 history widened as
  it is seeded): they took f32 alone, so `kv_dtype = "f16"` put attention on the CPU there
  (Iris Xe, f16 K/V — the tuner had banked it from another model's tune as the system-wide
  K/V type — decode at depth 16 / 512: Qwen3-0.6B Q8_0 ~11 / ~9.5 -> 28-31 / 25-28 tok/s,
  Q4_K_M ~9-13 / ~7.6-10.5 -> 41-43 / 34; the prefill block's pp512 ~2.9 s on the host path ->
  0.8-1.3 s on a throttling laptop). `doctor --sycl-parity`'s prefill-block probe runs every
  case again into f16 host caches: residual bit-identical, each host row the f32 row's f16
  (`f16_host_exact`). The per-layer
  CUDA decode block (`decode_attn_block_f32{,_graph}`) takes q / k / v biases (Qwen1.5 /
  2 / 2.5: added after the q/k/v matvec, before the head norms and RoPE, eager and
  per-layer graph alike; all three or none); it declined every biased model before.
- **VLM / vision:** set `[model].mmproj` to a paired vision-tower (mmproj) GGUF
  to enable image inputs on `/v1/chat/completions` (OpenAI `image_url` content
  blocks) and `chat --image`; the loader verifies projector/decoder dims and
  refuses a mismatched pair. Qwen2-VL / Qwen2.5-VL use a **sectioned-position
  (mRoPE)** serve path (`forward_*_mrope` in `llama_arch.rs`: the 3-D `[t,h,w]`
  rotation compresses rotation positions, not KV slots).
- **RoPE layout (llama family):** GGUFs of the interleaved-RoPE families (`llama` —
  Llama 2/3, Mistral/Mixtral-as-`llama` — `granite`, `granitemoe`, `deci`, `minicpm`,
  `baichuan`, `internlm2`, `xverse`, `smollm3`, `arcee`, `deepseek`, `mistral3`:
  `INTERLEAVED_ROPE_ARCHES` in `llama_arch.rs`) store q / k for the INTERLEAVED rotation
  (dims 2i, 2i+1); Qwen et al. are stored HALF-SPLIT (i, i + head_dim/2). Every backend
  rotates interleaved pairs natively — the CPU kernels (`rope_apply_cs_interleaved`), the
  CUDA RoPE kernels' `il` argument (set per call by `CudaMatvecCache::set_rope_il` and
  keyed into every captured graph), the SYCL decode / prefill blocks' qkv-post and RoPE
  kernels (flags bit 2 / bit 4, `DecodeBlockExtras::rope_interleaved`) and the Metal
  decode block's RoPE kernel (`rope_il`) — so the rows stay as stored
  (`LlamaConfig::rope_interleaved`, decided by `LlamaModel::load` via
  `rope_native_interleaved`, once per process): no second copy of q / k, they stay
  zero-copy. (The SYCL and Metal blocks were half-split only, and a SYCL / Metal host
  reordered at load: Granite / Llama ran an owned copy of every q / k there.) With
  `RUSTLLAMA_ROPE_INTERLEAVED=0` `LlamaWeights::from_gguf` reorders each head's attn_q /
  attn_k rows (+ their biases / head norms) half-split as they load
  (`qk_unpermute_head_dim`, row j·half + i ← 2i + j; `Tensor::permute_rows`, any block
  format, an owned interned copy written straight from the mapped rows). Either way pair
  i turns by the same angle, so the values are the same, permuted within each head.
  `doctor --sycl-parity`'s block probes run the layer both ways (`il_k_exact`: the K rows
  the same bits, permuted; `il_err`: the residual to float order); `--metal-parity` runs
  its llama-style layer interleaved. `RUSTLLAMA_ROPE_INTERLEAVED=0` forces the reorder,
  `=1` the stored layout. LoRA adapters for a reordered base get the same
  reorder of their q / k `B` rows (`LoraAdapter::align_to_base`, at every merge / attach
  site — it reads the same config flag). The K/V persistence sidecar records the layout
  (`RLKV` v2): K rows of one layout are never restored into the other, and the context
  shift re-rotates K in its own (`KvCache::rope_interleaved`,
  `rope_shift_interleaved_inplace`). Llama-3.2-3B at ctx 4096, native vs reorder: host anon
  idle 96 vs 285 MiB, peak 371 vs 560; greedy text identical and = llama.cpp's; pp512 /
  decode unchanged (61.8 vs 62.1 ms, 204.8 vs 204.9 tok/s). With every op f32 (CPU, W8A8
  off, f32 K/V) the two agree to 5e-4 in logprobs; where activations go through int8
  (CPU W8A8, the CUDA int8 GEMMs) the permuted sums flip different roundings, a near-tie
  can go either way (a repeated-text prompt's "1." vs "1\n": 0.07 apart, as f16 vs f32 K/V
  moves it). Without one of the
  two, Llama-3.2-3B was incoherent on every backend. MLA `deepseek2`
  (DeepSeek V2 / V3 / R1, Kimi K2) and `glm-dsa` (GLM-5.x) store their decoupled-RoPE rows
  interleaved too — each q head's rope slice and the rope key after the latent in
  `attn_kv_a_mqa` (row-norm pairing on DeepSeek-V2-Lite's GGUF: 4.4x / 2.4x; GLM-5.2's:
  2.2x / 3.1x) — and `load_mla_layers` reorders just those rows (`MLA_INTERLEAVED_ROPE_ARCHES`, `mla_rope_perm`). How to tell a new family:
  rows of a rotation pair carry one frequency, so their norms agree — compare (2i, 2i+1)
  against (j, j + hd/2) on a mid layer's attn_k. (`RUSTLLAMA_ROPE_INTERLEAVED=1` also
  skips the MLA reorder; MLA then rotates its rope slices interleaved on the host.) The GGUF
  `rope_freqs.weight` table (Llama-3.1+: the llama3 frequency smoothing, precomputed,
  with no `rope.scaling.*` keys) divides each frequency (`RopeScaling::freq_factors`,
  `with_rope_freq_factors`); it rides the scaled inverse-frequency table every backend
  and device block already takes. A PARTIAL rotation (only the first `rope_dim` of each
  head's dims turn, half-split pairs (i, i + rope_dim/2); the rest pass through — GLM-4.x
  64 of 128) is FOLDED into a full one at load (`llama_config::partial_rotary` /
  `fold_partial_rope`): every attention path here turns the whole head (the dense / MoE
  forward never read `rope_dim`), so each head's q / k rows (+ biases, head norms, LoRA
  `B` rows: `llama_arch::qk_load_perm`) are reordered to put rotated pair i at full pair
  (i, i + head_dim/2) and the pass-through dims in the other pairs (`partial_rope_perm`),
  and a `freq_factors` table turns pair i < rope_dim/2 at the partial rotation's own
  (scaled) frequency i and the rest at 0 (an infinite divisor: cos 1, sin 0). q·k is the
  partial rotation's exactly (`partial_rope_fold_matches_partial_rotation`). Not hybrids
  (they rotate partially in their own forward) nor MLA (its rope slice is a head of its
  own); the generic forward below folds the same way. Both GLM-4.x layouts are half-split
  (row norm vs frequency index, Spearman: 0.82 / 0.94 half-split vs 0.41 / 0.43
  interleaved, GLM-4.7 / GLM-4.6V-Flash attn_k).
- **Granite 3.x (`granite`, `granitemoe`, `granitemoeshared`):** its four multipliers are
  FOLDED at load so no forward or device block carries them (`LlamaConfig::from_gguf`):
  `logits_scaling` DIVIDES the logits (stored as `logit_scale = 1/s`; Cohere's
  multiplies); the residual multiplier r (`x += r · block(x)`) holds the stream as x / r —
  every block reads it only through an RMSNorm and RMSNorm(x / r, eps / r²) = RMSNorm(x,
  eps) — so the embedding enters as `embedding_scale / r` (`LlamaModel::scale_embed_rows`,
  at every place token rows enter the stack) and every norm takes eps / r²;
  `attention_multiplier` replaces 1/√head_dim by scaling W_q's rows through their block
  scales (`Tensor::scaled`, `LlamaWeights::fold_attention_scale`, `attn_q_row_scale`; a
  LoRA's q delta the same). Pre-tokenizer `refact` is StarCoder's. All of them were
  ignored before: the output was garbage. Granite 3.1 3B-A800M Q4_K_M vs llama.cpp, top-5
  next-token logprobs teacher-forced over three texts: top-1 108 / 110, 58 / 58, 43 / 44
  (the misses near-ties), mean |Δ| on the top token 0.03-0.04.
- **Generic per-layer forward (`rustllama-models/src/gen_arch.rs`, `GenModel`):** the
  families whose layers differ in ways the `LlamaModel` fast paths do not carry — `ouro`
  (LOOPED: the whole stack `num_loops` times, K/V per (pass, layer), the output norm
  between passes), `flint` (per-layer RoPE / sliding masks, sigmoid + bias router),
  `llama4` (NoPE every 4th layer, chunked attention), and every Gemma (`gemma`,
  `gemma2`, `gemma3`, `gemma3n`, `gemma4`: GeGLU, `bf16(sqrt(d))` embedding scale,
  local / global RoPE tables, soft-caps, K/V sharing, per-layer inputs, Gemma 3n's
  AltUp streams + LAuReL + Gaussian top-k FFN, Gemma 4's per-layer head widths and
  26B-A4B dense + routed FFN), and GLM (`glm4`: GLM-4-0414 / GLM-4.6V-Flash — sandwich
  norms, gate and up fused in one `ffn_up`, gate rows first; `glm4moe`: GLM-4.5 / 4.6 /
  4.7 — leading dense layers, then sigmoid-routed experts with a selection bias and a
  shared expert, `post_attention_norm` as the pre-FFN norm; both with q/k/v biases and the
  partial RoPE folded as above). The engine drives it through `SeqModel` (`seq_model`,
  like the Mamba scan); its `LlamaModel` slot is a SHELL with zero embeddings, so every
  generation path (logprobs, prompt logprobs, CacheBlend) must route to `seq_model` —
  one that did not returned flat logits (`-ln V` everywhere). Projections go through
  the normal matvec dispatch (GPU where enabled, layer cutoff sized to free VRAM by the
  model itself, `plan_gpu`); norms, RoPE and attention run on the host over an f16 K/V
  cache, attention through the tiled CPU kernels (`attn_tiled::{prefill,decode}_half_ex`:
  `Opts` carries the scale, soft-cap, window, chunk and sinks, `Layout` the
  position-major ring cache; they ran one (row, head) a task, key by key — Gemma 3 1B
  Q4_K_M, CPU on the 10-core Broadwell: pp512 257 tok/s, decode 28.2 (llama.cpp CPU 160 /
  20.2)). The engine's placement leaves a `SeqModel` alone (`seq_model_placement`): its
  `LlamaModel` is a shell, and a per-tensor plan naming none of the real weights sent
  every one to the CPU on any tuned GPU box. Routed experts (this
  forward and every other `SeqModel`) run through `gen_arch::run_routed`: in decode,
  every picked expert's gate / up as a few multi-matrix calls and then their downs the
  same way (`experts_one_row` → `matvec_tensor_dispatch_multi_x` →
  `matvec_tensors_multi_x`: up to 8 matrices and 8 inputs a call, each input quantized
  once, the bits of one call a matrix) — they ran one expert at a time, three pool joins
  each; in prefill each expert's rows as one batched GEMM. Inkling-2-Mini UD-IQ3_XXS,
  CPU decode on the laptop: 2.2 -> 3.8-4.0 tok/s (llama.cpp 2.9-3.5, interleaved).
  TRIED AND REMOVED: asking the OS for the picked experts' mapped bytes first
  (`PrefetchVirtualMemory` / `MADV_WILLNEED`) where the experts outgrow RAM — the picks
  are known only just before they are read, so it had no lead time: 3.9 -> 2.4 tok/s.
  Beam search refuses
  these models. `RUSTLLAMA_GEN_FORWARD=1` routes any plain dense GQA model through it
  (the parity check: Qwen3-4B / Llama-3.2-3B match the main path's greedy text);
  `RUSTLLAMA_GEN_TRACE=1` prints each layer's hidden RMS / range to stderr.
  `RUSTLLAMA_MM_CHECK=<rel>` grades every projection of these forwards (`gen_arch::mm`:
  `GenModel`, `Qwen4Model`, `Glm5NextModel`; not the LM head) against an f64 product over
  the dequantized weight (F32 / F16 / BF16 / Q8_0 / Q4_K / Q5_K / Q6_K) and prints each
  whose relative L2 error exceeds `<rel>`, with the input's max / rms — what sizes the
  int8-activation (W8A8) noise of a new model.
- **Per-layer CUDA device-resident forwards** (`gen_arch/dev.rs` for `GenModel`,
  `llama_arch/hybrid_dev.rs` for the `qwen35` hybrid; what they share in `dev_seq.rs`):
  the residual, every projection, the norms, RoPE, the K/V writes and attention stay on
  the GPU; the host embeds the tokens and reads the last row's logits. The host forwards
  drove the GPU one op at a time with host I/O around each and attended (and ran the
  delta rule) on the CPU. `dev_seq`: offsets into one device allocation (`Off`), the
  model's small tensors packed and uploaded as one buffer (`Packer`), a request's
  head-major f16 K/V mirror (`DevKv`), the decode step's captured graph (`StepGraph`;
  `RUSTLLAMA_GEN_DEVICE_GRAPH=0` = eager steps), the LM head (`head_logits`: a packed head
  of 32K+ rows runs as row chunks whose logits are copied down while the next computes,
  `CudaMatvecCache::head_matvec_d2h` — so it runs after the step graph, not inside it;
  a final soft-cap, Gemma 2's, applied per chunk on the device), the token rows
  (`upload_rows`: the embedding and per-layer tables stay in host memory, a prompt's rows
  go up RAW and are decoded on the device, `rsl_cuda_rows_dequant` — Q8_0 / Q4_0 / Q4_K /
  Q5_K / Q6_K / F16 / BF16, the scalar host lookup's bits; Gemma 4 E2B's 8960-wide
  per-layer table was 4.6M values dequantized on one host core and 18 MB of f32 uploaded
  for a 512-token prompt, its Q4_0 rows are 2.6 MB — gathered straight into page-locked
  staging the cache keeps, `CudaMatvecCache::dev_upload_with`, rewritten only once its last
  copy is done: a fresh pageable buffer a call went through the driver's bounce, 1.4 ->
  0.43 ms of Qwen3.5-4B's pp512), and the profiler
  (`RUSTLLAMA_PHASE_PROFILE=1`: each op timed with a drain before and after, sums by label
  to stderr). Projections go through the shared accel helpers:
  `cuda_mm` / `cuda_mm_multi` / `cuda_mm_shared` (one input, several matrices, one
  activation quantization) / `cuda_swiglu_ffn` (gate / up storing the product, then the
  down under one quantization — SwiGLU or GeGLU, the activation passed down per stream,
  `rsl_cuda_set_glu_act`, into every fused gate/up epilogue; graded by `gemm:q4_k_group`'s
  GeGLU case); F32 / F16 / BF16 matrices (Gemma 3n / 4 keep some, and one kept a whole
  model on the host) through `rsl_cuda_dense_mm`. Matrices whose K is a multiple of 128
  but not 256 (Gemma 3 1B's d_model 1152) take the int8 tensor-core GEMMs off the raw
  blocks: to 32 tokens the legacy register kernel (`gemm_legacy_w8a8_dense`: Q8_0 / Q5_0 /
  Q4_0 / IQ4_NL / MXFP4 type 39), past that the warp-specialized raw GEMM, whose rounds are
  128 weights (`rsl_w8raw_kmod_ws`: the 32-weight-block formats and Q8_0 at K % 128), gate
  / up fused with the GeGLU epilogue as at K % 256; graded with `gemm:raw_w8a8_tc` (6912 x
  1152 at 512 tokens 0.145 ms, the batched matvec ~12.6). They ran the batched matvec, then
  the legacy kernel alone, which re-reads its weights for every 16 / 24-token tile (~32
  TOPS at 512 tokens; the warp-specialized kernel ~50): Gemma 3 1B pp512 25.8 -> 18.1 ms,
  pp4096 219 -> 146 (llama.cpp 28.0 / 204), pp32 4.9 (7.0), pp128 6.9 (12.0). Attention: decode the split-KV f16 flash decode, prefill the f16 tensor-core
  flash prefill (head widths to 256, soft-cap and window masks in the kernels), a 512-wide
  head (Gemma 4's global layers) the GQA-shared wide kernel (`flash_attn_wide_f16_kernel`
  behind `flash_attn_rows_f16`: a block a (kv head, split, query row) whose warps are the
  group's q heads, so each K / V row is read once for the group; decode split-KV over ~64
  positions a split with a last-block combine; graded by `attn:rows_f16_wide`;
  `RUSTLLAMA_ATTN_WIDE=0` the per-(row, head) kernel, which ran a decode as 8 blocks — 167
  us a layer at depth ~576 — and a 512-row prefill at 1.26 ms a layer); its PREFILL on tensor
  cores (`flash_attn_prefill_wide_tc_kernel`, sm_80+: a block 32 (position, q head) rows of
  one kv head, 8 warps = 2 row groups x 4 slices of 128 dims over 16-key K / V tiles
  double-buffered by cp.async; each slice's partial scores go through shared memory and are
  summed in slice order, so a row group's four warps carry the same softmax state; fp16 Q / P,
  f32 accumulation — LOSSY as the head-256 TC prefill, graded by `attn:rows_f16_wide_tc` and
  on only where also faster than the CUDA-core kernel, `RUSTLLAMA_ATTN_WIDE_TC=0|1`): 512
  tokens 0.708 -> 0.144 ms a layer. A sandwich norm (Gemma 2 / 3, GLM-4) is ONE launch with
  the residual add and the next norm (`norm_add_rmsnorm_v4_kernel`: the branch normed, added,
  the sum normed for the FFN or the next layer, its int8 codes written where a GEMM group is
  armed; the products rounded apart, `__fmul_rn`, so it is the two launches' bits — graded by
  `fused:norm_add_rmsnorm`; `RUSTLLAMA_NORM_SANDWICH=0` the two launches): decode Gemma 2 2B
  203.0 -> 205.1 tok/s, Gemma 3 1B 367.3 -> 374.2. Gemma 3n / 4's last `shared_kv_layers` layers write no
  K/V (they read an earlier layer's), so in prefill only the last row's state matters from the
  first of them on, and nothing at all in a chunk whose logits are not wanted: both forwards
  carry just that row there (`GenModel::tail_from`, host and device; the device tail runs the
  decode-form layers at the last row's position; `RUSTLLAMA_GEN_SHARED_TAIL=0` runs every row)
  — Gemma 4 E2B's 20 shared layers were ~26 ms of a 512-token prefill. Greedy text identical
  either way (Gemma 4 E2B / 3n E2B, device and host, prompts to 980 tokens). GenModel scope: the dense
  layers (Gemma 1 / 2 / 3 / 3n / 4 E2B-E4B, GLM-4 dense, Ouro, `RUSTLLAMA_GEN_FORWARD`
  models) incl. per-layer inputs, K/V sharing, AltUp, LAuReL, the sparse gate; no MoE,
  sinks, chunked attention, NoPE temperature (those stay on the host forward).
  `RUSTLLAMA_GEN_DEVICE=0|1` overrides its gate (default: the `attn:prefill_tc` and
  `attn:kv_mirror_f16` verdicts). A launch that fails part-way moves the request's K/V to
  the host stores and the host forward continues. The hybrid's state lives with the
  sequence's caches (`HybState` in the `DeltaNetCache`: each DeltaNet layer's conv and
  recurrent state on the device, the attention layers' f16 mirror); the device state runs
  ahead of the host copy and `sync_from_device` brings it back at every snapshot point;
  K/V rows drain to the host cache as the next layers run (the main path's async drain,
  `drain_kv_rows_async`). Its delta rule runs a block a (v head, 32 state columns), each
  warp holding 32 state rows in registers across the chunk, a row's norms and gates
  computed a row ahead (`hyb_delta_rule_mw_kernel`; `RUSTLLAMA_HYB_DELTA_MW=0` the
  one-warp kernel) — in decode. Prefill (two rows or more, sm_80+) runs a state COLUMN a
  few lanes (`hyb_delta_rule_col_kernel`: each column's QK rows split over 4 lanes of one
  warp, QK / 4 a lane in registers, rows staged 8 at a time into shared memory by cp.async,
  double-buffered, a chunk's norms / decays / gates computed by every warp before its rows;
  a row is two register passes over broadcast float4s, the column's lanes summing their
  partials by XOR shuffles — a butterfly, so every lane holds the same bits — with no
  barrier or global load — the MW kernel spent ~1 us a row on those). A column a thread
  (all 128 rows) spilled at 255 registers and was no faster than the MW kernel; 2 lanes 222
  registers, 4 lanes 128 (`RUSTLLAMA_HYB_DELTA_COL_TPC=2|4`, default 4). 512 rows x 32 heads:
  MW 0.517 ms, 2 lanes 0.491, 4 lanes 0.379 (llama.cpp's delta rule ~0.33; 8 lanes, 16-row chunks
  and a one-pass form fusing a row's update into the next row's dots each LOST — the kernel's
  comment); Qwen3.5-4B pp512
  98.5 -> 95.0 ms (llama.cpp 91.5-93.8), greedy text and teacher-forced logprobs the same.
  Float order only, verdict `hyb:delta_col` (vs the MW kernel, AND faster),
  `RUSTLLAMA_HYB_DELTA_COL=0|1`. A CHUNKED form (the UT / WY products over 32-row chunks:
  `hyb_dr_prep_kernel` + `hyb_dr_scan_kernel`, its scratch the FFN's dead gate / up rows)
  runs prefill from `RUSTLLAMA_HYB_DELTA_CHUNK_MIN` rows (default 64) where the
  `hyb:delta_chunked` verdict says it is faster (`RUSTLLAMA_HYB_DELTA_CHUNK=0|1`): exact to
  float order (greedy text and teacher-forced logprobs the same), but on the RTX 3070 Ti it
  LOST — 0.670 vs 0.517 ms a 512-row x 32-head layer, Qwen3.5-4B pp512 102.0 vs 98.7 ms —
  so it stays off there. The layer sequence is written ONCE for every backend
  (`llama_arch/hybrid_ops.rs`: `HybPlan` — the layers, their small tensors packed, the
  geometry — `HybLayout`, the scratch, and `LlamaModel::hyb_layers` over `HybOps`, the
  dozen device ops a backend provides); `hybrid_dev.rs` is the CUDA ops (`CudaHyb`), the
  sequence state, the step graph and the drain. Hybrid scope: dense-FFN `qwen35` without
  the Prism Hadamard rotation, key heads 64 / 128, attention heads to 256;
  `RUSTLLAMA_HYBRID_DEVICE=0|1`.
- **SYCL hybrid forward** (`llama_arch/hybrid_sycl.rs`, the `rsl_hyb_*` ops in
  rsl_kernels.cpp): the same `hyb_layers` over SYCL ops — the decode block's MMVQ matvecs
  (one stacked launch for a one-format q / k / v, the fused SwiGLU pair), the prefill
  block's GEMMs (int8 per format by `sycl_prefill_w8a8_codes`, one activation quantization
  a group) and flash kernels, plus its own: conv + SiLU, the delta rule a row at a time (a
  work-group a (v head, 16 columns), each sub-group holding QK/8 state rows in registers
  across the rows) or as 32-row chunks (the SYCL chunked rule, `RUSTLLAMA_HYB_DELTA_CHUNK` /
  `_MIN`), the gated norm, the attention's q / k / v post (head norms, partial RoPE, the f16
  mirror rows) and its output gate. A forward queues every op of a 256-row run on the
  in-order queue and waits once. The SYCL context is per thread and a request may run on
  any blocking thread, so the device never holds a sequence's only copy: after every run
  the conv / recurrent state goes back into the `DeltaNetCache` and the attention rows
  into the host K/V; the device copy (in the thread's USM context) is reused where it
  continues exactly that state (`SeqTag`: the cache's id + a generation every host write
  bumps, the position, the K/V cache), else re-seeded. Gate: `hyb:dev_sycl` (its kernels
  vs a CPU reference of the host arithmetic, `doctor --sycl-parity`) + the decode / prefill
  blocks' gates; `RUSTLLAMA_HYBRID_DEVICE=0|1`. Qwen3.5-4B Q4_K_S on the Iris Xe (a
  throttling laptop, two interleaved rounds): pp512 16-22 s (host) -> 5.5-6.3 s (llama.cpp
  SYCL 6.3-8.3), pp16 0.55-0.76 s (2.5-2.8), decode 2.7-3.1 -> 6.3-7.2 tok/s (7.2-7.8);
  device vs host greedy text the same over four prompts to 454 tokens, top-1 every
  position. The chunked delta rule wins in the model (pp512 5.5-6.3 vs 7.1-7.5 s a row at
  a time) though the probe's lone 256-row call times it slower. `RUSTLLAMA_PHASE_PROFILE=1`
  times its ops as the CUDA forwards' profiler does (the queue drained before and after each
  op, the same tables: `dev_seq::prof`'s `*_with` forms take the backend's drain).
  The run around the layers — the per-model plan, the device data in a per-thread context,
  chunks of 256 rows, seeding and the state's write-back — is `llama_arch/hybrid_hv.rs`. A
  run's final recurrent state is OWED, not copied back (`HvOwed`, shared by the cache and
  the context, once a forward has succeeded on the model): the cache takes it back where the
  host needs it (`DeltaNetCache::sync_from_device` before a snapshot, `take_to_host`, another
  context's seed — it reads the device memory, host-visible from any thread), and a context
  that is about to overwrite or free it (another sequence, model, thread exit) first copies
  it out. 48 MiB a Qwen3.5-4B decode token had been copied back, on one core, on an iGPU
  sharing the memory bus. The code is
  shared by every backend whose device memory the host can address (`HvBackend`: SYCL's
  shared USM, Metal's shared buffers); `hybrid_sycl.rs` and `hybrid_mlx.rs` hold only their
  ops. The **Metal hybrid forward** (`hybrid_mlx.rs`, the `rsl_mlx_hyb_*` entry points over
  `mlx/rsl_mlx_hyb.metal`, an optional metallib like the fast kernels): one command buffer a
  chunk — conv + SiLU, the delta rule a row at a time (a threadgroup a (v head, 32 columns),
  QK/4 state rows a simdgroup in registers), the gated norm, the attention's q / k / v post,
  flash attention over the f16 mirrors (a simdgroup a (row, head), a lane a key) and the
  output gate; projections through the base / fast block-format matvecs and GEMMs. Gate:
  `hyb:dev_mlx` (`doctor --metal-parity`: the same CPU reference as `hyb:dev_sycl`, one
  backend-generic check, `hyb_kernel_check`, which grades both backends' attention kernels
  too); `RUSTLLAMA_HYBRID_DEVICE=0|1`. A decode row's attention runs the split-KV flash
  decode of the dense blocks (`mlx_encode_flash_decode_f32`, ~64 positions a split, its f16
  form; head widths 64 / 128 / 256, group <= 8) — the per-(row, head) kernel a lane a key
  slowed with depth. The ops run on a CONCURRENT encoder, a buffer-scope barrier only before
  an op that reads what an earlier one wrote (`mlxh_bar`), and independent matvecs of one
  input — the in-projection's, gate and up — are grouped with none between them
  (`rsl_mlx_hyb_group`); on a serial encoder (`RUSTLLAMA_MLX_CONCURRENT=0`) the GPU drained
  between every two dispatches touching one buffer, so the in-projection's four matvecs (two
  of them 32 rows) ran one after another. Its RMSNorms read float4s. Prefill attention (two
  rows or more) runs the dense blocks' flash prefill — at width 256 the quad-split kernel
  below: a 512-row layer 9.4 -> 1.4 ms. Qwen3.5-4B Q4_K_S on an Apple M4 (`--no-head`):
  pp512 3098 ms (the base GEMMs for its Q5_K tensors) -> 1481 -> 1343 (llama.cpp 1288);
  decode at depth 512 24.3 -> 29.9 -> 34.8 tok/s (llama.cpp 32.7), at depth 8 35.2 (tg64
  33.05); greedy text = the host forward's.
  A `SeqModel` request continues the last request's live state where its tokens are a
  prefix of the prompt, or cuts it back to the common prefix where the model can drop
  positions (`SeqModel::truncate`: K/V can, a recurrent state cannot)
  (`ContiguousEngine::seq_state_for`; `RUSTLLAMA_SEQ_PREFIX_REUSE=0` starts each from
  empty): a chat's next turn re-prefilled the whole conversation. The live state is SHARED
  with the engine's forks (`seq_live`, an `Arc`; a request takes it, so two at once never
  share it): a streamed request runs on a fork, and a fork-local state was never seen again
  — every streamed turn re-prefilled (`tests/pure_ssm_engine.rs`); that fork now reports
  into the engine's stats, which its own slots had swallowed (`usage` and `/v1/metrics`
  read zeros for every `SeqModel` chat). A model that cannot cut
  its state back but can copy it (`SeqModel::checkpoints` / `checkpoint` / `restore`; Qwen4:
  the DeltaNet / PLE states and the incomplete index group, the K/V rows truncated) has a
  checkpoint taken one token before each prompt's end (`seq_prefill`: the prompt runs as
  two forwards there): the next turn shares that prompt but not the reply as generated
  (Qwen 3.5 / 4 re-render the reasoning trimmed), so the live state alone never matched
  past it. A hybrid's turn end is
  pooled by the commit; the next request no longer stashes that same state again
  (`PrefixCachePool::has_hybrid_anchor`: Qwen3.5-4B's ~50 MB of recurrent state was copied a
  second time inside the next request's time to first token). RTX 3070 Ti, pp512 ms / decode
  tok/s, host forward -> device (llama.cpp): Gemma 3 1B Q4_K_M ~930 / ~52 -> 26.7 / 385.1
  (28.7 / 320.6); Gemma 2 2B 46.6 / 212.5 (52.3 / 214.2); Gemma 3n E2B Q4_0 77.7 -> 61.4 /
  174.6 (106.1 / 170.9; the shared tail); Gemma 1.1 2B 43.4 / 261.0 (45.7 / 264.4); Gemma 4
  E2B Q4_0 53.4 -> 48.2 -> 21.6 / 215.5 (27.9 / 208.7; the wide attention kernel took decode
  from 175.6, its tensor-core prefill and the shared tail the rest); Qwen3.5-4B Q4_K_S 5467 /
  48.9 -> 95.0 / 146.3 (91.5 / 145.3). Those pp512 figures carried the LM head: `model bench
  --no-head` was honored by the main llama prefill alone (`accel::no_head_scope` /
  `head_skipped` now, in every `SeqModel` forward and the hybrid's) — with it, and the
  staged token rows, round 58 (llama-bench pp512 / tg64 in brackets): Gemma 3 1B 25.8 / 382.8
  (28.7 / 322.1), Gemma 2 2B 45.3 / 211.8 (52.6 / 214.2), Gemma 1.1 2B 42.4 / 260.4 (45.4 /
  264.1), Gemma 3n E2B 60.5 / 174.5 (107.4 / 171.0), Gemma 4 E2B 19.0 / 215.4 (27.9 / 208.9),
  Qwen3.5-4B 93.2 / 146.1 (91.8 / 145.2).
- **SYCL / Metal generic forward** (`gen_arch/blocks.rs`, the accel helpers `sycl_gen_*` /
  `mlx_gen_*`): ONE driver over both backends' device blocks — a backend provides the calls
  of the `GenBlocks` trait (prepare the mirrors, a prefill layer, fetch the kept residual, a
  chained decode layer, drain, read rows back), the driver the plan, the layer walk, the
  fall-back to the host and the K/V traffic (rows cross as f16 bits through `GenRowSink`).
  Metal where its gate is on, else SYCL. SYCL: a
  `GenModel` whose layers are all plain (no per-layer inputs, AltUp, K/V sharing, shared
  tail, sinks; a q-scale other than 1/√head_dim only through a q head norm, which takes it)
  runs every layer through the llama SYCL blocks — the prefill block over a chunk, the
  decode block chained across layers (`defer`, one drain a token). What GenModel needs
  beyond them rides `RslGenExt` (`DecodeBlockExtras::{post_attn_norm, post_ffn_norm,
  gelu}`): the sandwich norms on the attention and FFN outputs (Gemma 2 / 3, GLM-4: the o
  output normed before its residual add; the down output normed, then added) and GeGLU (the
  fused gate / up epilogue and the unfused pass take `glu` 2 = gelu-tanh). Its K/V: each
  layer's f16 head-major mirror lives in the thread's USM context (`SyclGenKv`, one slot a
  layer, capacity grown by doubling), the prefill block writes no host K/V
  (`HostKvPtr::None`, `no_host_kv`), and every block's new rows are copied out into the
  host `KvStore` after it — the host copy stays the truth for the CPU forward. A request is
  identified by a tag (`GenState::sycl_tag`); `sycl_ok` bounds the prefix the mirrors hold
  (cut by `truncate`, raised only where every layer ran on the device), and a mirror is
  re-seeded from the host store (ring-aware for windowed layers) past it. Any decline sends
  the remaining layers to the host forward. `RUSTLLAMA_GEN_SYCL=0|1` overrides its gate
  (default: the prefill block's gate; decode also the decode block's).
  `doctor --sycl-parity`'s block probes run a gen layer (sandwich norms + GeGLU; the
  prefill one with no host K/V, its mirror rows graded): `gen_cos` / `gen_err` /
  `gen_kv_cos`. METAL: the decode block (chained, one wait a token) and the prefill block
  (the residual kept between layers) take the same extras (`mk::GenExtras`: the sandwich
  norms as ONE launch with the residual add and the next norm,
  `rsl_mlx_norm_add_rmsnorm_v4_f32_kernel`; GeGLU's `rsl_mlx_gelu_mul_f32_kernel`; `act`
  bit 1 makes a block decline rather than leave the FFN to the host). Its mirrors are f16
  (`RUSTLLAMA_GEN_MLX_F16=0`: f32), head-major, one per K/V slot in a thread-local context of
  their own (`MlxGenCtx`, its own stream; capacity grown by doubling): the host store's own
  bits, seeded and read back as they are, half the bytes each attention reads (the blocks'
  K/V kernels take either type, `GenExtras::kv_f16`). The prefill blocks CHAIN (committed, not
  waited; `RUSTLLAMA_MLX_PREFILL_CHAIN=0` waits): the call's K/V rows are copied into the host
  store once its last layer is fetched, not after each layer, and any decline or failure
  settles what is still running first (`GenBlocks::settle`). A decode step that ran every
  layer takes the output norm and LM head into the chain's last command buffer
  (`GenBlocks::decode_drain_head` → `mk::decode_chain_head`, as the llama forward does;
  `RUSTLLAMA_MLX_CHAIN_HEAD=0`): the head (Gemma 3's 262144 x 1152 Q8_0, ~3 ms of an ~11 ms
  token) had its own command buffer after the drain's wait, its norm on the host.
  Gate: `RUSTLLAMA_GEN_MLX=0|1`, default the Metal prefill block's verdict (decode also the
  decode block's); `doctor --metal-parity`'s block probes run a gen variant (sandwich +
  GeGLU, f32 and f16 mirrors). Gemma 3 1B Q4_K_M on an M4, pp512 / decode at depth 512
  (llama.cpp 251 ms — 2037 tok/s — / 100.8; tg64 102.0):
  host forward 2520 ms / ~15 tok/s -> 381 ms / 89.8 (with the Q5_0 GEMM below; the blocks
  alone, Q5_0 on the base kernel, 2520 ms / 81.5) -> 284 ms / 92.1 (the quad-split flash
  prefill for its 256-wide heads; 348 ms on the per-(row, head) kernel) -> 273.6 ms / 100.5
  (f16 mirrors: decode 97.9 with f32; the in-chain head: 98.0 without it; the chained
  prefill: 281.6 ms without it). Greedy text identical device (f16 or f32) vs host.
- **Qwen3-Next (`qwen3next`: Qwen3-Next-80B-A3B, Qwen3-Coder-Next)** runs on the Qwen3.5
  hybrid forward. Its GGUFs keep HF's layout: each DeltaNet layer's q / k / v / z fused in
  `ssm_in` (per key head q | k | v | z) and b / a in `ssm_ba` (per key head b | a), the
  value heads in GROUPED order (head j reads key head j / (n_v / n_k); Qwen3.5's GGUFs are
  TILED, h % n_k), and no `full_attention_interval` key (every fourth layer is attention).
  The loader permutes the fused rows into Qwen3.5's four tensors (`qwen3next_ssm_projections`,
  row views of one permuted copy); the per-value-head tensors (conv v channels, `ssm_a`,
  `ssm_dt`, `ssm_out` columns) stay grouped and `HybridConfig::v_grouped` picks the head
  mapping (`dn_key_head`). The CUDA decode step gets q / k expanded per value head; the
  per-layer device forward (`hybrid_dev.rs`) declines grouped models. `tests/qwen3next.rs`:
  one model's values written in both layouts (`SynthHybridLayout`) give the same logits per
  token and through the batched prefill. Never run on a real model (80B: no disk here).
- **Qwen4 (`qwen4exp`, `rustllama-models/src/qwen4_arch.rs`, `Qwen4Model`):** a second
  `SeqModel` beside `GenModel` (`gen_arch::seq_arch` / `load_seq_model` pick either; the
  engine takes the `SeqLoaded`). The residual is FOUR streams (`hyper_connection.count`),
  each `[d]`, laid out stream-major `[hc][d]` — the embedding copied into each. Every
  mixer and FFN reads a MIX of them and writes back through per-stream injection weights:
  `hn` = each stream's RMSNorm (`hc_*_norm`, the `1 +` folded), `mix = mean_s(sigmoid(up ·
  silu(down · hn / hc))[s] * hn[s])`, `inj = 2 sigmoid(inject · hn / hc)` — `hc_*_down_inject`
  holds the rank-256 down rows and then the `hc` inject rows (or `hc_*_down` + `hc_*_inject`
  apart, as Qwen3.8-Flash-Next's GGUFs store them — and `attn_qkv` + `attn_gate`,
  `ssm_beta` + `ssm_alpha`: `gen_arch::CatProj` loads a projection whole or in parts, and
  the load splits it into row views of the file's tensors, one per output (`row_split`: no
  copy; the CUDA cache keys a weight by its address, so a fused tensor and a part starting at
  its first byte must never both be uploaded), run as one multi-matrix call over one
  quantization of the input); the head reads
  `output_hc_*` (no inject, no final norm). Three of every four layers are Gated DeltaNet
  (`attn_qkv_gate` = q | k | v | z, value head h reading key head h % n_k — the GGUF's
  tiled order), the fourth gated attention (`attn_q` per head = q 256 | gate 256, q / k
  head norms, RoPE on each head's first 64 dims, `out *= sigmoid(gate)`) whose keys
  past `indexer.top_k` are picked by the QSA indexer: a compressed key per group of
  `compress_ratios` (4) positions (k_norm of the mean raw key, RoPE'd at the group's
  first position), score Σ_heads relu(q · kc) / sqrt(128), the best top_k / 4 groups plus
  the open tail; dense while the window has at most that many groups. Experts: softmax
  top-8, renormalized, plus a shared expert times sigmoid(`ffn_gate_inp_shexp` · x).
  Layer 1 adds the PLE n-gram embedding: 16 hash heads (2- and 3-grams of the token
  history, a predecessor replaced by eos past a document boundary) index
  `per_layer_token_embd` (Qwen4-35B-A3B: 160M x 128 IQ4_NL, ~11 GB — BORROWED from the
  mmap, only the looked-up rows are ever read), gated per stream against the hidden
  state and followed by a dilated causal conv (dilation = the n-gram size). On CUDA the
  load plans VRAM (`Qwen4Model::plan_gpu`, 1.5 GiB held back a GPU): LM head first, then
  each layer's dense weights, the experts only once every layer's dense weights fit. Over
  several CUDA GPUs (`multi_gpu = "pp"`, or AUTO — unset, no tuner winner — where one GPU
  would leave experts on the host; `off` or `tp` keep one GPU, and a SYSTEM-WIDE `tp` winner
  another model's `tune` banked counts; `RUSTLLAMA_MOE_DEVICE_PLAN=0` too) the layers
  split into contiguous stages (`plan_multi`): the last GPU takes the trailing layers whole,
  the first the head and every leading layer's dense weights, then its trailing layers'
  experts; the rest stay in host memory, registered by address (`MoeHostExperts`), and
  the split is installed as a pipeline plan (`SeqModel::device_plan`, read by the engine's
  `seq_model_placement`). Qwen4-35B-A3B Q4_K_M on 2x 8 GB: 20 of 40 layers' experts on the
  GPUs (8 on one). PREFILL of a MoE layer (2+ rows) runs on the layer's GPU
  (`moe_dev` -> `accel::cuda_moe_prefill_rows` -> `CudaMatvecCache::moe_ffn_prefill_rows`:
  the prefill block's device router, sort and grouped expert GEMMs over host rows, one
  upload and one download): a GPU layer over its experts' device copies, a host-expert
  layer streaming its experts through the staging buffer (the model's claim) from
  `RUSTLLAMA_MOE_STREAM_MIN_ROWS` rows. It had run a batched GEMM per picked expert and
  matrix with a host round trip each — and the host experts on the CPU. The grouped downs
  take Q4_K (`moe_grouped_modes`: the gate/up launch's register-direct kernel over the
  down table alone, no second output). Its chunks are 2048 rows (a host layer's 432 MiB
  cross PCIe once a chunk). Decode is unchanged. Off CUDA every weight is offered to the
  dispatch, as `GenModel` does. Sampling: a GGUF's `general.sampling.{temp,top_k,top_p,min_p}` is a
  tier of `recommended_sampling` below the sidecar and the arch table (`qwen4exp` is in
  the table: temp 1.0, top_k 20, top_p 0.95). Not read: the MTP sidecar, the vision
  tower (mmproj), `ple.image_token_id`; `rope.dimension_sections` is mRoPE, the same as
  plain RoPE for text. Parity: `tests/qwen4.rs` runs the GGUFs named in
  `RUSTLLAMA_QWEN4_FIXTURE` (stems with `.gguf` / `.ids` / `.logits`, built out of tree
  from `tiny-random/qwen4-moe` and a float64 reference written from the HF semantics)
  whole and as prefill + decode steps + chunks, dense and sparse indexer: max error ~1e-5
  against logits of 0.1. Real model (Qwen4-35B-A3B Q4_K_M, CPU) vs llama.cpp, top-5
  next-token logprobs teacher-forced over a 65-token text: top-1 62 / 65, mean |Δ| 0.17.
  Our f32-activation run is as far from llama.cpp (0.21) as from our int8-activation
  default (0.20): both W8A8 schemes (per-32 for Q8_0, per-256 for the K-quants) add the
  same noise, and the greedy texts part only at near-ties (London / Lyon, 0.07 apart).
  PREFILL on CUDA is DEVICE-RESIDENT (`qwen4_arch/dev.rs`, `run_rows_dev`; chunks of at
  least `RUSTLLAMA_QWEN4_DEV_MIN_ROWS`, default 64): a chunk's four streams stay on the GPU
  through every layer of a pipeline stage — the mixes and injections (`q4_groups_rmsnorm`,
  `q4_hc_act`, `q4_hc_combine`, `q4_hc_inject`), the PLE block (`q4_ple_gate`,
  `q4_ple_conv`; its IQ4_NL table rows looked up on the host — no device row decode for
  IQ4_NL), DeltaNet on the hybrid forward's kernels (`hyb_conv_silu`, `hyb_delta_rule` —
  value heads tiled `h % n_k` as Qwen3.5's — and `hyb_gated_rmsnorm_sig`, gated by sigmoid
  where Qwen3.5 gates by SiLU), the attention's q / k / v post into an f16 K/V mirror per
  GPU (`dev_seq::DevKv` in `DevSt`; the host K/V stays the truth — each layer's new rows
  come down as it runs, and a mirror is re-seeded from the host past the positions it
  holds), the tensor-core flash prefill for the rows the indexer leaves dense, `q4_attn_keys`
  for the rows it restricts (a block a (kv head, row), a warp a q head, 32-key tiles of the
  picked positions; the group scores and top-k stay on the host: the index keys and queries
  come down, the picks go up), and the MoE through `accel::cuda_moe_prefill_dev` (device
  rows in and out; a host-expert layer streamed). Over two GPUs each stage runs on its own
  GPU (`pipeline_layer_cuda_device`, the host dispatch's routing, so both share one device
  copy of each weight), the streams crossing through the host. The DeltaNet and PLE states
  go up before a chunk and come back after it. A chunk that fails part-way is undone (the
  host state as it was) and the host forward runs it; after a failed launch every later
  chunk does. The host forward had run every op with a host round trip around it and
  attended on the CPU a (row, head) a task: a 2030-token prompt took ~120 s on the 2x RTX
  3070 Ti box (half of it attention), the GPUs near idle, and an agent client's ~10K-token
  first turn did not answer for minutes. Now a fresh 2030-token prompt prefills in ~2.6 s
  and a fresh ~10K-token first turn answers in ~18 s; a server's FIRST request adds the
  weights' first upload and the cold page faults of the PLE table and the host experts
  (~20 s at 2K tokens). The GPUs run in bursts between the host-expert staging and the
  host's PLE lookups. `RUSTLLAMA_QWEN4_DEVICE=0|1`
  (default: the f16 tensor-core prefill and f16 K/V verdicts). Decode stays on the host
  forward. Its attention — and every host without CUDA, and a declined chunk — runs the
  tiled CPU kernels (`attn_tiled::{prefill,decode}_half_ex`; a restricted row over its
  picked positions alone, `attn_tiled::decode_half_keys`, the key-subset form, graded
  against the scalar reference): the host 2030-token prefill ~120 -> ~55 s.
  `RUSTLLAMA_QWEN4_DEV_CHECK=1` runs each device chunk on the host forward first (then undone)
  and prints the device's relative L2 distance from it per layer (streams, mixes, block
  outputs — sampled rows), per attention layer's K / V, per DeltaNet state, and the
  sampled rows' next-token logprobs; `=2` ISOLATES each block (the device's mixer and FFN
  read the host run's inputs). Isolated, f32 activations on both sides (the int8 GEMM
  verdicts off, `RUSTLLAMA_CPU_W8A8=0`), 2019 tokens: DeltaNet outputs 2-8e-6, attention
  1-3e-4 (the fp16 tensor-core flash), K 1e-5, V and the MoE the same bits (the host forward
  runs its MoE on the same kernels), DeltaNet states 3e-5, logits 3e-5, every sampled row's
  top token the same. CHAINED those differences grow to ~0.3 of the streams by the last
  layer — some DeltaNet layers amplify an input change ~30x, near-tie expert picks flip —
  and the sampled rows' top tokens agree 27 / 34 (mean |Δ| 1.0 on the host's top token):
  this model's own sensitivity (the host's int8 vs f32 activations move the top
  alternatives' logprobs by as much, 0.5-0.8 nats), so greedy texts part at near-ties
  ('**Paris**' vs 'Paris.').
- **GLM-5.3-Flash (`glm5-next`, `rustllama-models/src/glm5next_arch.rs`, `Glm5NextModel`):**
  a third `SeqModel` (`seq_arch` / `load_seq_model`). Four residual streams under mHC
  (`hc_{attn,ffn}_{fn,base,scale}`): the streams' unweighted RMSNorm projected to pre /
  post / comb, `pre = sigmoid + eps` collapses them, `post = 2 sigmoid` expands the block's
  output, `comb` (row softmax + eps, then Sinkhorn: a column normalize and
  `sinkhorn_iterations - 1` row + column rounds) mixes the old streams as `combᵀ · H`; the
  head reads the streams' MEAN through `output_norm`. Three of four layers are KDA (Kimi
  Delta Attention: q / k / v each a projection + causal depthwise conv + SiLU, a log-decay
  PER KEY CHANNEL `lb * sigmoid(-ssm_a[h] * (f_b(f_a x) + dt_bias))` with `lb =
  kda.gate_lower_bound`, `ssm_a` holding `-exp(A_log)`; the output RMSNormed per head and
  gated by `sigmoid(g_b(g_a x))`). The fourth is MLA with NO RoPE (`rope.dimension_count =
  0`, refused otherwise), run ABSORBED over an f16 cache of the normed latent (each head's
  query carried into latent space by its `attn_k_b`, the weighted latent sum out through
  its `attn_v_b`), keys past `indexer.top_k` chosen by the DSA indexer: per position a
  LayerNorm'd key and a gate, each complete group of `kpool` (4) positions compressed to
  `Σ softmax_j(gate + ape[j]) * key` per channel, a query scoring group g as `Σ_h w_h /
  sqrt(heads) * relu(q_h · k_g / sqrt(dim))`, the best `top_k / kpool` groups plus its own
  incomplete group; dense while it has no more complete groups than that. An
  `indexer.types` false layer reuses the picks of the layer right before it (HF passes them
  one layer on). FFN: `leading_dense_block_count` dense layers, then sigmoid-routed experts
  (selection bias, `expert_weights_scale`) + an unweighted shared expert; every SwiGLU
  clamps `gate <= L`, `|up| <= L` (`swiglu_clamp_{exp,shexp}`, per layer). Not read: the MTP
  block, the vision tower. Parity: `tests/glm5next.rs` (`RUSTLLAMA_GLM5NEXT_FIXTURE`, same
  stem convention as Qwen4's; built out of tree from `tiny-random/glm-5.3-flash` — FP8 E4M3
  with 32x32 block scales, dequantized — and a float64 reference written from the HF
  semantics with the latent rounded to f16 as cached here), dense and sparse indexer, whole
  and as prefill + decode steps + chunks: max error ~4e-5 against logits of ~1. GOTCHA: that
  checkpoint's routed experts are raw FP8 codes (std ~128, their scales left at ~1; every
  other tensor std 0.02): as shipped, FFN outputs reach 1e5, router picks sit 1e-4 apart and
  a float32 run of the reference ALONE moved its logits by 0.6 — the fixture rescales such
  tensors to std 0.02 and spreads the router logits (x8). Check a new fixture's conditioning
  (float32 vs float64 reference) before chasing a mismatch.
- **DeepSeek V4 (`deepseek4`, `rustllama-models/src/dsv4_arch.rs`, `DeepSeekV4Model`):** a
  fourth `SeqModel`. The four-stream mHC residual is GLM-5.3-Flash's (`glm5next_arch::
  hc_pre` = `hc_mix` + `hc_collapse`, `hc_post`, shared); the head reads the streams through its own connection
  (`output_hc_{fn,base,scale}`: `pre = sigmoid(...) + eps`, no post / comb), then
  `output_norm`. Attention has ONE shared 512-wide head per position that is key AND value
  (`attn_kv` + `attn_kv_a_norm`, RoPE on its last 64 dims, pairs INTERLEAVED as DeepSeek's
  `view_as_complex` reads them — and as unsloth's V4-Flash GGUF stores them: row-norm
  pairing on blk.0, `attn_kv` 2.5x, `attn_q_b` 2.0x, the norm's weights 1.7x); queries are `q_b(norm(q_a x))` with an unweighted RMSNorm
  per head; the softmax adds a per-head SINK (`attn_sinks`, `exp(sink - max)` in the
  denominator, unscaled); the output is turned back by the conjugate rotation at the
  query's position, then a GROUPED low-rank projection (`attn_output_a` viewed as
  `output_group_count` matrices, one per group of heads, then `attn_output_b`). Keys: the
  last `sliding_window` positions (128, own included; a ring per layer) plus, where
  `compress_ratios[l] = r > 0`, one COMPRESSED entry per complete group of r positions —
  per channel `sum_j softmax_j(gate · x + ape[j]) * (kv · x)`, the compressor's RMSNorm,
  RoPE at the group's first position. r = 4 overlaps (projections 2 x 512: a group pools
  the previous group's rows in the first half with its own in the second); a query sees
  every group with `g < (p + 1) / r` where r = 128, the indexer's best `indexer.top_k`
  where r = 4 (its own overlapping compressor of width 128; `sum_h w_h relu(q_h · k_g)`,
  `w = proj · x / sqrt(dim * heads)`, ties to the lower group). Compressed layers rotate at
  `compress_rope_freq_base` with YaRN (`rope.scaling.*`, DeepSeek's V4-Flash values where a
  GGUF has none), window-only layers at `rope.freq_base` without. MoE: sqrt(softplus)
  scores (`expert_gating_func` 4; 2 sigmoid, 1 softmax), the first `hash_layer_count`
  layers routed by token id (`ffn_gate_tid2eid`, an I32 `[vocab][k]` table), the rest by
  top-k of score + `exp_probs_b`; weights the picked scores normalized, times
  `expert_weights_scale`; clamped SwiGLU experts + shared expert. Not applied: the FP8 /
  FP4 rounding DeepSeek simulates on cached keys and the indexer (QAT), the indexer's
  Hadamard rotation (q · k unchanged). Not read: the MTP block. GGUF integer tensors
  (`I8` / `I16` / `I32` / `I64` / `F64`, types 24-28) parse (`GgmlType`), and `quantize`
  passes them through. Parity: `tests/dsv4.rs` (`RUSTLLAMA_DSV4_FIXTURE`, Qwen4's stem
  convention; built out of tree from `tiny-random/deepseek-v4-bf16` and a float64
  reference written from DeepSeek's `model.py`, with the window, the r = 128 ratio and the
  indexer's top_k shrunk so ~50 tokens reach every path), whole, as prefill + decode steps
  + chunks, and in chunks of three: max error 6e-7 against logits of ~0.5. Never run on a
  real model (V4-Flash is 280B+: no disk for it here); the V4-Flash and V4.1-Flash GGUFs'
  metadata and tensor names (headers read remotely) match this loader.
- **DeepSeek V4.1 (`deepseek41`)** runs on the same `DeepSeekV4Model` (DeepSeek's V4.1
  `model.py` / `engram.py`): no RMSNorm on the query heads; compressors without a position
  bias or overlap, a ratio-1 compressor ungated (its entry the projection alone); only the
  `kv_source_layers` compress and only the `indexer.source_layers` index — every other
  layer attends / reuses the latest source's entries / picks, and an index source that is
  also a K/V source owns the index keys (`k_norm(indexer.attn_k · latent)`, RoPE'd at the
  group's first position); TWO-LEVEL selection from `indexer.candidate_source_layer` on
  (`candidate_mask`: that layer's visible scores in blocks of `candidate_block_size`, the
  `candidate_top_k_blocks` best by their best entry plus the newest block, later sources
  scoring only inside them); a LAGGED mHC `pre` (a layer's attention reads its streams
  through the previous layer's FFN `pre` — layer 0 stream 0 alone — its FFN through its own
  attention's, the head through the last FFN's, then `output_norm`, no head connection);
  and Engram before the `ple.layers`: each position's 2- .. n-grams of `engram.token_map`
  ids hashed per layer and head into rows of `per_layer_token_embd`, `engram_kv` to a key
  per stream and one value, each stream adding `sigmoid(ssqrt(h · gate · key / (rms rms
  sqrt(d)))) * value`. The table is GGUF type 43 (`GgmlType::Mxfp8Lead`: OCP MXFP8 E4M3
  with the E8M0 scale byte FIRST, read off the data — ~200 GB, mapped and read a row at a
  time). Not read: the vision path, the `dspark` draft head. Parity: `tests/dsv4.rs` takes
  V4.1 stems too (built from DeepSeek's V4.1 reference code in float64): max error ~1.5e-6
  against logits of ~3. Never run on a real model.
- **Inkling (`inkling`, `inkling2`, `inkling2_loop`; `rustllama-models/src/inkling_arch.rs`,
  `InklingModel`):** Thinking Machines' Inkling / Inkling-Small (v1) and Inkling 2 /
  Inkling-2-Mini, a fifth `SeqModel`. NO RoPE: position enters through short causal
  convolutions (k and v before attention, the attention and FFN outputs after) and a
  learned relative-position bias (`r_h · P[dist]`, `r = W_r x`, zero past the extent); full
  layers scale q and that bias by `tau(p) = 1 + alpha ln(max((p + 1) / n_floor, 1))`,
  sliding layers see `window` keys. v1: a plain residual, q / k head norms, scale
  `1 / head_dim`, two dense SwiGLU layers then sigmoid-routed experts whose router also
  scores two SHARED experts (every picked and shared expert weighted `sigmoid(l) / sum`).
  v2 replaces the residual with BLOCK ATTENTION RESIDUALS — each layer input is a softmax
  mix (one learned query; three for a full layer's q / k / v) over the RMS-normed states at
  the last block boundaries plus the running state — with L2-clipped q / k / relative
  states, a per-head sink logit, a sigmoid output gate, DYNAMIC k / v convs on full layers
  (static taps + a per-token projection), soft-capped experts (`softcap(g, 4) sigmoid(g)
  softcap(u, 25)`) and logits capped at 30. `inkling2_loop` (Inkling-2-Mini) runs layers
  `[loop.start, loop.end)` `loop.count` times: every pass after the first restarts from
  the pre-loop state with its own K/V and conv states, each loop layer gating four
  MESSAGES (mixes of the previous pass's later block states and final state) into its q, k,
  v and FFN inputs (`(1 - tanh(W_f z)) x + tanh(W_g z) m`). Layouts read off ggml-org's BF16
  GGUF against the HF checkpoint (convs `[channels][K]`, last tap current row; v2's bias
  bank `[extent][d_rel]`, v1's `[d_rel][extent]`; fused expert gate_up gates first).
  Expert tensors may carry a per-expert `<name>.scale` (F32), applied to the expert's
  outputs: NVIDIA's second-level NVFP4 scale, kept apart by every quant — unsloth's
  IQ1_S / IQ2_* / type-42 re-quantizations of those experts were quantized without it.
  GGUF types: 40 (`Nvfp4Ggml`: NVFP4 in 36-byte super-blocks of 64, four E4M3 scales then
  four 8-byte code runs) and 42 (`Q2_0`: `{f16 d, 16 bytes}` a 64, code j at byte j/4 bits
  2(j%4), weight `d (code - 1)`, read off unsloth's UD-Q2_K_XL against ggml-org's NVFP4 copy
  of the same experts). Where no CUDA / Metal device is active both stay AS STORED
  (`Dtype::Nvfp4GgmlRaw` / `Dtype::Q2_0Raw`: borrowed from the mapping under zero-copy, CPU
  matvecs reading them in place — `nvfp4::matvec_nvfp4_ggml_w_f32_a`, `matvec_q2_0_w_f32_a`,
  AVX2 + scalar; on SYCL the generic block formats `BlockFmt::Nvfp4G` / `Q2_0`, below);
  re-laid, Inkling-2-Mini UD-IQ3_XXS's 3.6 GiB of type-40 experts were an owned copy. Where
  one is, they are re-laid losslessly for its kernels: 40 into `Nvfp4Raw`
  (Metal, and CUDA where the Blackwell FP4 tensor-core GEMM is on; other CUDA devices read
  type 40 as stored, `RSL_GEN_NVFP4G` below),
  42 into `Q4_0Raw` (nibble = code + 7 — every backend's Q4_0 kernels, at twice its bytes).
  Ids 39 / 40 / 42 re-lay straight from the file's bytes (they went through a whole f32
  dequantize first: 2.7 GB a 2304 x 2304 x 128 expert tensor) and a re-laid tensor never
  borrows the mapping. Not read: the vision tower, `loop.varying` (refused). Parity: `tests/inkling.rs`
  (`RUSTLLAMA_INKLING_FIXTURE`, Qwen4's stem convention; float64 references written from
  the HF modeling files, a looped v2 and a v1): 1.3e-3 / 9e-5 of the logits' scale, the
  looped one's error the reference's own f32-vs-f64 spread at the same positions. GOTCHA:
  three passes amplify f16 K/V rounding flips, and a top-k routing margin of 1e-4..6e-4
  flips under them (a seed whose smallest margins were 2.4e-4 / 1.4e-4 failed by ~0.5
  exactly at those rows) — the generator prints its smallest margins; pick a seed clear of
  them before chasing a mismatch. Real model (Inkling-2-Mini UD-IQ3_XXS, CPU) vs llama.cpp,
  top-5 next-token logprobs teacher-forced over a 76-token text: top-1 73 / 75, mean |Δ| 0.023
  on the top token, 0.078 over the shared top-5 (our f32-activation run: 74 / 75, 0.022 /
  0.084; ours int8 vs f32: 0.016 / 0.060); greedy text the same through "A. Simple sentence",
  then a `\n` vs `\n\n` near-tie. Before the IQ3_XXS grid fix below it was 67 / 75, 0.16 /
  0.41 — that gap was the grid, not activation noise. Private memory 456 vs 2382 MiB (the
  type-40 experts read in place). UD-Q2_K_XL (type 42; llama.cpp cannot load it): coherent;
  its type-42 experts against the same
  experts' type-40 copy in UD-IQ3_XXS, each times its `.scale`: cos 0.93, norm ratio 0.97 — a
  4-level quantizer's error, so the decode is right.
- **Embedding models** (`[embeddings]`, `/v1/embeddings`, RAG; `rustllama-models/src/embed_model.rs`,
  `EmbedModel`): BERT-family encoders (`BertModel`) and **EmbeddingGemma** (`gemma-embedding`).
  EmbeddingGemma is Gemma 3's layout run as a BIDIRECTIONAL encoder on `GenModel`
  (`GenModel::encode`, `is_encoder`): every layer sees the whole input, a sliding layer the
  keys with |i - j| < w / 2 + 1 — HF halves the window for bidirectional attention (512 ->
  257 each side), stored as `window` with `future = window - 1` — a full layer every key.
  The tiled CPU attention takes keys AFTER the query through `attn_tiled::Opts::future` (0 =
  causal; prefill only). On CUDA the whole input runs through the device-resident GenModel
  layers in ONE pass (`GenModel::encode_dev`: a layer's attention needs every row's K/V
  first, so the scratch grows past a prefill chunk to the input; one grow-only K/V mirror
  serves every request), attention through the GQA prefill kernel's BI form
  (`flash_attn_prefill_bidir_f16`: each row also sees the keys up to `future` positions
  after it; the causal instantiations compile as before; graded by
  `attn:prefill_bidir_f16`). Then the final norm, the `pooling_type` pooling (mean / CLS /
  last), the `dense_2..` projections (768 -> 3072 -> 768, no bias) and L2 normalization. Its
  SentencePiece tokenizer adds BOS AND EOS (`Tokenizer::append_eos`, called by the
  embeddings path only — a chat prompt never gets an EOS). Vs llama-server
  (`--embedding --pooling mean`), embeddinggemma-300M Q8_0: cosine 0.9987-0.9998 over
  4..1634 tokens on CUDA and CPU alike, the same token counts, no trend with length (so the
  window halving agrees). Request latency at 17 / 138 / 326 tokens, RTX 3070 Ti: 5.4 / 6.3 /
  8.8 ms vs llama-server's 13.2 / 15.9 / 19.4 (the host forward, a round trip a projection:
  60 / 147 / 285); laptop CPU 93 / 358 / 807 ms vs 73 / 477 / 1139.
  BERT (`bert_arch.rs`; bge, E5, MiniLM, nomic-bert): the tokenizer reads the SEP id under the
  spec's own spelling too (`tokenizer.ggml.seperator_token_id`) and finds `[CLS]` / `[SEP]` by
  string where no id is pinned (bge-small-en-v1.5's GGUF has neither key: no `[CLS] … [SEP]`
  before), and a WORD-START marked vocab (`▁word` starts a word, a bare piece continues one —
  that GGUF, no `##` anywhere) is translated id for id into HF WordPiece's `word` / `##cont`
  (read as is, most words were `[UNK]`: 200 tokens of a text that has 393). The vector is
  L2-normalized (`EmbedModel::forward_embed`; bge's pooled row had norm ~9). Host body: every
  projection through the forward pass's dispatch (it called the CPU kernels directly — a GPU
  box encoded on the CPU, bge-small at 121 tokens 409 ms vs llama-server's 8), q / k / v over
  one activation quantization, the tiled CPU attention with every key visible (`future =
  usize::MAX`), SIMD GELU and residual + LayerNorm over the spin pool. CUDA body
  (`forward_layers_dev`, f32 rows `[n][d]` on the device): q / k / v by `cuda_mm_shared`, o /
  up / down by `cuda_mm`, attention by `bert_attn_f32` (head widths 32 / 64; a block 32 query
  rows of a head, four warps splitting the keys, merged in warp order; the biases folded in),
  `add_layernorm_rows` (residual + bias + LayerNorm, two-pass variance) and `bias_gelu_rows`;
  graded by `bert:dev_cuda` against an f64 reference, `RUSTLLAMA_BERT_DEVICE=0|1`; a failed
  launch sends this and every later input to the host body. bge-small-en-v1.5 Q8_0 vs
  llama-server (`--pooling cls`): cosine 0.99978-0.99996 over 4..393 tokens, the same token
  counts; RTX 3070 Ti at 6 / 21 / 62 / 142 / 445 tokens 1.4 / 1.6 / 2.1 / 2.5 / 5.0 ms vs 4.2 /
  5.9 / 6.6 / 7.3 / 9.2 (the dispatch-GEMM host body: 3.8 / 8.8 / 15.4 / 25.7 / 90.8).
  On the CPU an encoder's inputs are short, so each projection's fixed costs decide: the int8
  quantization of a GEMM input is split over the spin pool from 8K values and sums its
  16-code groups with SIMD (`Q8Act::quantize`; it ran on one core, 12-41 us a call), q / k / v
  and gate / up quantize their input once and run as ONE pool epoch over every matrix's row
  blocks (`q8act::gemm_multi`, each matrix cut as alone — bit-identical; reached through
  `matvec_tensors_batched_dispatch` from the GenModel and BERT forwards), and GenModel's host
  RoPE computes each table's cos / sin once a forward (`RopeRows`), not per layer and per q /
  k (~3 ms of EmbeddingGemma's 40 ms at 27 tokens). 10-core Broadwell vs llama-server:
  bge-small at 6 / 21 / 62 / 142 / 445 tokens 3.5 / 7.5 / 15.1 / 40.1 / 113 ms vs 7.1 / 10.2 /
  23.9 / 38.3 / 128; EmbeddingGemma at 8 / 25 / 91 / 169 / 578 tokens 10.5 / 27.4 / 127 / 196
  / 550 vs 17.9 / 30.9 / 127 / 233 / 688. (On the ten physical cores alone: ~0.5 ms faster
  below 30 tokens, 1.6x slower at 445 — the thread count stays the pool's.)
- The server speaks the **OpenAI** API (`/v1/chat/completions`, `/v1/completions`,
  `/v1/embeddings`, `/v1/models`, and the **Responses** API — `/v1/responses` + GET /
  DELETE `/v1/responses/{id}` + `/input_items`: `rustllama-server/src/responses.rs`
  translates the request onto the chat path, always streamed, and folds the chat chunks
  into `reasoning` / `message` / `function_call` output items and the typed SSE events
  (`response.created` … `response.completed`, `sequence_number`s); `store` keeps each
  turn — its input and output as chat messages + a link to its predecessor — in a bounded
  in-memory store (2048 responses / 64 MiB) for `previous_response_id`, and an evicted
  ancestor is a 404, never a shortened conversation; hosted tools other than `mcp` are
  skipped with a warning, `background` / `conversation` / `item_reference` / `file_id`
  are 400s. **MCP** (`rustllama-server/src/mcp.rs`, an MCP CLIENT: JSON-RPC over
  Streamable HTTP or a stdio subprocess, protocol 2025-06-18): an `mcp` tool names a
  server by `server_label` — one of `[[mcp_servers]]` (`url` + `headers`, or `command` /
  `args` / `env`; `allowed_tools`; `require_approval` `always` (default) | `never`), or
  the request's own `server_url` only where `[server].mcp_request_urls = true` (off: a
  request must not make the server open arbitrary URLs). Its `tools/list` is offered to
  the model beside the function tools (an `mcp_list_tools` item the first time a
  conversation sees the server); a call runs here (`mcp_call`, its `output` / `error`)
  and generation continues with the result — a chat pass per round, every pass's items
  in one response, `max_tool_calls` (default 32) bounding the calls — or, needing
  approval, comes back as an `mcp_approval_request` that the next request answers with
  an `mcp_approval_response` (approved: runs first; declined: the model is told). One
  connection per server, reused across requests, reconnected once on a transport error),
  the **Anthropic Messages** API
  (`/v1/messages`, for Claude Code), and the **Ollama** API (`/api/*`), plus
  `/healthz`, `/v1/capabilities`, `/v1/tuning_summary`, and model
  load/default/unload endpoints. Server tracing goes to **stdout**, not stderr.
  `sysinfo` is built without its `multithread` feature: its refreshes (every `/v1/metrics`
  poll reads the CPU frequencies) had run as jobs on rayon's global pool, and behind a
  prefill's work there a poll waited seconds — an agent client's status line stalled.
- **Reasoning models** (`rustllama-server/src/reasoning.rs`,
  `rustllama-tokenizer/src/reasoning.rs`): the thinking span comes back APART from the
  answer — OpenAI `message.reasoning_content` / `delta.reasoning_content`, Anthropic
  `thinking` blocks (an empty `signature_delta` before each block's stop), Ollama
  `message.thinking` / generate `thinking` — split on the token stream by
  `ReasoningSplitter` (`<think>`, `[THINK]`, `<seed:think>`, `<|START_THINKING|>`; a span
  counts only at the output's start or where the rendered prompt left it open, as
  DeepSeek-R1's template does; split before tool calls are parsed). `[server].reasoning_format`
  (`auto` default | `deepseek` | `none`) or the request's `reasoning_format: "none"` keep it
  in the content as generated. On / off reaches the model through its chat template:
  OpenAI `reasoning_effort` (`"none"` = off; every value also as the template's
  `reasoning_effort`, gpt-oss), `enable_thinking`, `chat_template_kwargs` (wins); Anthropic
  `thinking.type`; Ollama `think` (bool or level) — as `enable_thinking` (Qwen3, SmolLM3,
  GLM) and `thinking` (DeepSeek-V3.1) (`SamplingParams::chat_template_kwargs`, merged
  into the template globals, never over `messages` / `tools`). A BUDGET (Anthropic
  `budget_tokens`, OpenAI `thinking_budget` / `reasoning_budget`; `SamplingParams::
  reasoning_budget`) is enforced in the engine (`rustllama-engine/src/reasoning_budget.rs`):
  past N tokens inside the span the next tokens are forced to `"
" + close + "

"` (the
  close tag as its own vocab token where it is one) and the model answers from there; 0 =
  close at once (thinking off for a template with no switch). Budgeted requests skip the
  speculative paths. The client rewraps `reasoning_content` deltas as `<think>…</think>`
  in its content stream, so the REPL / TUI / GUI reasoning card read them as before.
- **On-demand loading + keep-alive** (`rustllama-server/src/model_life.rs`): a
  generation request naming a model that is not loaded — any cached GGUF / MLX dir /
  pulled hub ref by the model-name rules, or one this server loaded before (its source is
  remembered by id, the default's too) — loads it through the server's `ModelLoader`,
  which `cli::serve` installs over its own startup load (`load_serve_model`): config ctx /
  AUTO VRAM fit, KV type, engine choice, mmproj, the default model's LoRA / EAGLE head.
  `POST /v1/models/load` goes through it too (its old body is the loader-less fallback;
  it had taken a 4B model's whole 32K window). A request body never opens an arbitrary
  path. `[server].keep_alive` (`RUSTLLAMA_KEEP_ALIVE`; Ollama's: `"5m"`, seconds, `0` =
  unload when idle, negative = never — the default) and a request's own `keep_alive`
  (Ollama chat / generate; an extension on OpenAI chat / completions) set how long a model
  stays loaded after its last request; a 500 ms reaper unloads expired ones (the default
  too — the next model-less request loads it again). A model is busy while anything holds
  its `ServingModel` or permit (`Arc::strong_count(pending) > 1`). Ollama chat / generate
  with no messages / prompt = load (`done_reason: "load"`), with `keep_alive: 0` = unload;
  `/api/ps` `expires_at` is real; timestamps are RFC 3339 (were `epoch-<secs>`). Every
  unload (explicit, LRU, keep-alive) RELEASES memory once its last request is done
  (`release_models` → `reclaim_device_memory`): dedup sweep, heap trim, and
  `accel::release_device_memory` — the CUDA / MLX weight caches are keyed by host address
  and were only cleared by the next load (an unloaded 4B kept 7.2 GB of VRAM); with
  nothing left loaded the K/V mirrors and scratch go too (`CudaMatvecCache::release_all`).
  Other contiguous models' requests are held off (all their gate permits) while their
  weights are cleared; they re-upload on their next request.
- **Generation limit:** an OpenAI chat request with no `max_tokens` / `max_completion_tokens`
  (the latter wins) generates as far as the context leaves (`MAX_TOKENS_UNSET`, resolved by
  `clamp_max_tokens_to_ctx` to the room after the prompt less 32 positions; 512 where the
  prompt cannot be counted). It was the engine default, 512: an agent client (Hermes) that
  sends no limit had its tool call cut off mid-arguments. `reasoning_effort: "none"` turns
  thinking off and is not passed to the template as an effort (Qwen4's raises on it).
- **Context overflow + compaction** (`rustllama-server/src/compaction.rs`): the server
  does NOT shorten a conversation by default (`[server].compaction = "off"`, env
  `RUSTLLAMA_COMPACTION`) — an agent client (opencode, Claude Code) compacts its own
  history, and does so on the error its API's clients recognize: a prompt that does not
  fit is a 400 `ContextOverflow` in that API's shape (OpenAI `context_length_exceeded` +
  "This model's maximum context length is …", Anthropic "prompt is too long: N tokens > M
  maximum", Ollama `{"error"}`; it was plain text, and `/v1/messages` had no check).
  `"truncate"` drops the oldest turns after the system messages until prompt + generation
  room fit; `"summarize"` also appends the loaded model's summary of them to the system
  message (greedy, thinking off, in pieces folded into a running summary when the dropped
  turns outgrow the window; a failed summary falls back to dropping). The kept run starts
  at a user message (a tool call is never parted from its result) and is the longest that
  fits — counted as the template renders it, tools included; a latest turn too long alone
  is still the 400. A request's own `compaction` field (a rustllama extension on OpenAI
  chat, Anthropic, Ollama chat) or Responses `truncation` (`"auto"` / `"disabled"`, also
  accepted on chat; the response object now reports it) wins for that request.
  rustllama's GUI / `chat` REPL / TUI send `[ui].compaction` (default `"summarize"`):
  they keep no history of their own to shorten. A compacted response carries
  `x-rustllama-compaction: <mode>; dropped_messages=<n>; prompt_tokens=<before>`. (The
  K/V-level `context_shift` / `kv_heavy_hitter` knobs are separate and off by default.)
- **RUSTLLAMA.md** (`rustllama-client/src/project_context.rs`): standing instructions for
  rustllama's OWN chat clients (the `chat` REPL, the TUI, the GUI), as CLAUDE.md is to
  Claude Code — on by default (`[ui].rustllama_md`; `chat --no-rustllama-md`,
  `/rustllama-md on|off|reload`, the GUI composer's checkbox and Settings). Sources, most
  general first: the `RUSTLLAMA.md` beside config.toml, then each one from the filesystem
  root down to the working directory (a file reached twice is read once). The text is added
  to each REQUEST's system message (`project_context::apply`), never to the stored
  history or saved chats. Sizing: it rides every request, so it is held to
  `[ui].rustllama_md_max_tokens` (0 = AUTO: a quarter of the context window, 4096 where the
  window is unknown; never over half), counted with the loaded model's tokenizer
  (`/v1/tokenize`; a token per 3 bytes if that fails). The file nearest the working
  directory gets the budget first; one that does not fit is cut at a line break with a
  note in the prompt and a warning in the client, one with no room is left out. A model
  switch or a new GUI chat re-reads and re-fits it. Being system text, it is in every
  `prompt_tokens` / context meter and survives the server's compaction. API requests never
  get it (their client owns the prompt).
- **Multi-LoRA (P11):** resident adapters attach at runtime via
  `POST /v1/lora/load` (UNMERGED) and list via `GET /v1/lora[?model=<id>]`. A
  request selects an adapter either with the explicit `lora` field or the
  `model: "base:adapter"` convention (a `base:adapter` where `base` resolves and
  `adapter` is resident). The startup-model `--lora` / `[model].lora` path is the
  separate merge-at-load (Phase-1) route.
- **Request scheduling (P14):** `X-RustLlama-Priority` and
  `X-RustLlama-Deadline-Ms` request headers reorder/deadline waiters in the
  per-model submit queue; depth is capped by `[server].max_pending_per_model`
  (over-depth ⇒ `503` + `Retry-After: 2`) and parallelism by
  `[server].concurrency` (continuous-batching slot count on the paged engine).
- **Decode modes:** beyond the speculative paths, `num_beams > 1` on a chat /
  completions request runs a deterministic multi-hypothesis **beam search**
  (non-streaming, no tools — refused with those); the CPU kernels carry a
  shared-prefix **cascade attention** path for batched sequences. Canonical
  **Mamba / SSM** models (`mamba` / `mamba2` / `jamba` / `falcon-mamba`) load and
  serve through the `ContiguousEngine` selective-scan forward (F9).
- **BOS:** the GGUF-built tokenizers have no post-processor, so `Tokenizer::encode(_, true)`
  prepends BOS itself where `tokenizer.ggml.add_bos_token` is set (Llama 3, Mistral,
  Gemma; not Qwen) — once: not when the text already starts with it (a chat template
  that renders `bos_token`). `/v1/completions` encodes with the model's flag (it used
  `false`, and every other `encode(_, add_bos_token())` caller got no BOS either): a raw
  Llama-3.2 completion without BOS continued a different text than llama.cpp's. Where
  the GGUF has no `add_bos_token` key (Llama-3.x GGUFs do not), the tokenizer family
  decides (`default_add_bos`): SentencePiece `llama` and the Llama-3 BPE pre-tokenizers
  (`llama-bpe`, `llama3`, `llama-v3`) yes, the rest no.
- **MLX affine formats (MA2 .. MA8)** (`rustllama-gguf/src/ma.rs`): Apple MLX's affine
  weights (`mlx.core.quantize`, mode "affine": codes + a scale and bias per group) re-laid
  LOSSLESSLY into one row-major stream of 64-weight blocks — an f16 scale `s`, an f16 bias
  `b`, then the codes in planes (weight `s q + b`): MA2 20 bytes (a 2-bit plane), MA3 28 (+ a
  1-bit plane), MA4 36 (two Q4_1-ordered nibble halves), MA5 44, MA6 52 (nibbles + a 1- / 2-bit
  plane), MA8 68. GGUF ids 1040..1045 (`GgmlType::Ma*`, `quantize --type ma4` etc.),
  `Dtype::Ma*Raw` (raw at every size, every backend), `BlockFmt` codes 22..27 /
  `PackedKind::Ma*` (`RSL_FMT_MA2..MA8`). An MLX group of 128 is two blocks under one header;
  bf16 / f32 headers round to f16 (inexact only in f16's subnormal range). `ma::unpack_codes`
  / `dequant_ma` are the reference every kernel is graded against; the CPU f32-activation
  matvec and embedding lookup are `rustllama-kernels-cpu/src/ma.rs`.
- **MA kernels.** METAL: base-library matvecs (`rsl_mlx_matvec_ma*`, so the decode / prefill
  blocks and the MoE paths take every width — `mlx_block_weight_kind`), fast decode matvecs
  in the MMVQ layout (4 lanes a 64-weight block, the rows' loads hoisted, MA2 / MA4's planes
  read in place against a pre-scaled activation) and one block dequant behind every GEMM form
  (32- / 64-token, bf16 tiles, BX inputs, grouped MoE); fast formats 19..24, verdicts
  `matvec:mlx_fast:ma<b>` / `gemm:mlx_simd:ma<b>` / `gemm:mlx_bf16:ma<b>`. M4 GPU time vs the
  base kernels, decode (six shapes) / GEMM (2048x2048 at 128 tokens): MA2 2.18x / 7.79x, MA3
  2.41x / 12.07x, MA4 1.54x / 8.54x, MA5 1.91x / 13.60x, MA6 2.76x / 21.96x, MA8 1.03x / 7.58x
  (the base MA8 matvec already streams); bf16 tiles 1.03-1.04x. AARCH64 CPU W8A8
  (`q8act::Fmt` bits 24..29, verdicts `cpu:w8a8:ma<b>` / `cpu:w8a8_gemm:ma<b>`): a block runs
  as two 32-weight units of the 32-weight machinery with a minimum (Q4_1's arithmetic; MA8's
  codes XOR 0x80, its minimum b + 128 s) — `neon::row_b32` takes two blocks a step, the i8mm
  packed GEMM packs a block as two panels. M4, 2560 x 2560 from DRAM over the pool, int8 vs
  f32-activation us: MA2 25 / 632, MA3 39 / 927, MA4 33 / 1136, MA5 41 / 958, MA6 45 / 1109,
  MA8 57 / 625. Real mlx-community directories on the M4 (`model bench --no-head --repeats 6`,
  f16 K/V), pp512 ms / decode tok/s at depth 512, vs mlx-lm and llama.cpp on the same-size
  GGUF: Qwen3-0.6B-8bit 166.8 / 128.5 (mlx-lm 184.1 / 142.9; Q8_0 169.2 / 121.3), Qwen3-4B-4bit
  1176.7 / 41.3 (1170.7 / 42.8; Q4_K_M 1214.3 / 36.6), Qwen3-4B-8bit 1175.8 / 23.4 (1208.4 /
  23.9; Q8_0 1165.6 / 23.5), Llama-3.2-3B-4bit 907.7 / 51.4 (891.8 / 54.5; 925.2 / 45.1),
  gemma-3-1b-4bit 249.8 / 137.7 (254.2 / 149.9; 251.4 / 101.1), Qwen1.5-MoE-4bit 764 / 64.3
  (750.7 / 67.9; Q4_0 730.4 / 60.2); the M4's CPU, Qwen3-0.6B-8bit 414 / 125.7 (llama.cpp CPU
  Q8_0 477 / 89.2; mlx-lm's CPU device 115 s / 3.3 — no yardstick there), Qwen3-4B-4bit 2531 /
  40.0 (Q4_K_M 3280 / 27.3). Teacher-forced vs mlx-lm cast to float32 over ~222 tokens: Metal
  top-1 at every position, mean |Δ| on the top token 0.0002-0.0006 (MoE 0.0020); the CPU under
  W8A8 0.010-0.032 (215-221 / 222 top-1, `RUSTLLAMA_CPU_W8A8=0`: the Metal figures); mlx-lm's
  own bf16 run is 0.002-0.021 from its float32 cast. GOTCHA (measuring): mlx-lm's decode
  keeps the GPU fed by queuing step t+1 before it reads token t (`async_eval`); our chain idles
  ~0.36 ms a token (Qwen3-0.6B: ~112 us first buffer's start, ~170 us drain wake-up, ~65 us
  host) — the gap the pipelined decode (below) closes on Metal. CUDA: the MA widths are generic MMVQ members (gen codes
  17..22, `RslGen<FMT>`, 4 lanes a 64-weight block, the bias through the activation sums;
  q/k/v and gate/up fused; `matvec:gen_mmvq_multi:ma<b>`) with an int8 decode body beside it
  (`matvec:gen_w8a8:ma<b>`, on only where faster — RTX 3070 Ti, decode shapes summed f32 /
  int8 us: MA2 95.5 / 83.0, on; MA3..MA8 1-5% slower, off). Prefill runs them as raw-block
  formats of the int8 GEMMs (register-direct to 32 tokens, warp-specialized + stream-K past
  that, grouped SwiGLU; `gemm:raw_w8a8_tc`), folded as Q4_1's with ONE bias fold a 64-weight
  block; in the warp-specialized tile the bias term is a tf32 MMA of the block biases against
  the activation sums (TFB, `RslWsTfb`). 2048x4096, int8 GEMM vs the batched matvec: 8 tokens
  0.021-0.036 vs 0.36-1.02 ms, 512 tokens 0.21-0.23 vs 19-57 ms. The MoE step kinds take MA
  experts (`step:moe` grades ma4/ma4, ma3/ma6, ma8/ma5, ma2/ma8; never run on a real MA MoE on
  CUDA). Every MA kind has a real launch, so none is uploaded and then declined. The tiled f16
  decode and the GQA tensor-core prefill take head_dim 64 (`attn:kv_mirror_f16`,
  `attn:prefill_tc_f16kv` grade hd 64 / 128 / 256 — GGUFs too): Llama-3.2-1B pp512 35.45 ->
  26.14 ms, decode at depth 512 313.1 -> 556.1 tok/s. X86 CPU W8A8 (the same `q8act::Fmt`
  entries and verdicts as aarch64): `x86::ma_halves<B>` decodes a block's two 32-code halves to
  the unsigned codes `maddubs` takes (MA8 XOR 0x80), the bias as a minimum through the
  activation's per-32 code sums; one- and four-row forms (`row_ma` / `rows4_ma`); vs the
  f32-activation kernel, matvec / GEMM: MA2 30.8x / 61.8x, MA3 29.9x / 68.7x, MA4 22.1x /
  73.6x, MA5 21.4x / 61.5x, MA6 19.9x / 84.6x, MA8 6.7x / 34.3x (the f32 reference,
  `q8act::matvec_ma_w_f32_a` over `ma_unit_codes`, is the format spec a weight at a time). Real
  dirs (`model bench --no-head --repeats 3`), pp512 ms / decode tok/s at depth 512, RTX 3070 Ti,
  vs llama.cpp (pp512 ms / tg@d512) and mlx-lm[cuda] (pp512 ms / tok/s): Qwen3-0.6B-4bit 17.0 /
  681 (Q4_0 21.3 / 484; 426 / 94), -8bit 16.8 / 503 (Q8_0 19.1 / 404; 45.8 / 103),
  Llama-3.2-1B-4bit 26.1 / 556 (Q4_0 26.3 / 476; 851 / 169), Qwen3-1.7B-4bit 39.7 / 379 (37.6 /
  317; 1292 / 95), Qwen3-4B-4bit 86.9 / 185 (Q4_0 80.7 / 164; 3327 / 75). 10-core Broadwell CPU:
  Qwen3-0.6B-4bit 1407 / 50.8 (llama.cpp CPU Q4_0 1783 / 46.9), -8bit 1850 / 31.9 (Q8_0 1980 /
  38.0), Llama-3.2-1B-4bit 2414 / 32.4 (Q4_0 3141 / 32.8), Qwen3-1.7B-4bit 3545 / 22.2 (4793 /
  22.4) — mlx[cuda] has no CPU device to compare. A dir's greedy text = its GGUF's (`quantize`
  passes MA through) on CUDA and the CPU; teacher-forced vs mlx-lm's native bf16 forward over
  206 tokens: CUDA top-1 197-204, mean |Δ| 0.038-0.070 (Llama 203 / 203, 0.0032; the bf16
  reference's own noise is in those). The warp-specialized MA GEMM stages a round's per-32
  activation scales as [token][4], one 16-byte cp.async a token (XS16: Q4_0 9728x2560 at 512
  tokens 418 -> 387 us); its consumers compute the activation code sums with an all-ones int8
  MMA (SMM) instead of producer-staged ones, and fold a block's two halves once (BLK); TFB stays
  only for MA2 / MA3 / MA4 in the 128 x 64 tile (`RslWsTfb`). MA4 9728x2560 at 512 tokens 511 ->
  459 us (Q4_1 499, Q4_0 387). pp512: Qwen3-1.7B-4bit 39.7 -> 32.7-35.6 ms (llama.cpp Q4_0
  39.2), Qwen3-4B-4bit 86.9 -> 72.3-77.4 (80.6); decode 378 / 184.7 tok/s (317.1 / 164.1). On
  Linux the in-memory re-lay (no cache area, `RUSTLLAMA_MLX_RELAY_CACHE=0`) is advised
  `MADV_HUGEPAGE` before its fill: Qwen3-0.6B-8bit CPU decode at depth 512 30.5-31.0 ->
  40.6-40.9 tok/s (Q8_0 GGUF 34.1-34.7, llama.cpp CPU 36.9) — measured before the cache file
  existed; the cache file takes the GGUF mapping's huge-folio advice. TRIED AND REMOVED: the
  sums by a swapped-operand MMA (MA4 488 vs 460 us); TFB in the wide tile (MA3 / MA5 / MA6 slower
  at 128 and 512 tokens); the x86 `rows4_ma` bias folded once a block (prefill slower, MA8 6416
  -> 7007 us at 16 tokens). OPEN: the MA4 GEMM ~16% behind our own Q4_0's (the bias term and
  the 64-weight decode); MA8 x86 CPU prefill 1835 vs our Q8_0's 1600 ms (llama.cpp 2537).
- **MA kernels on SYCL** (`rsl_kernels.cpp`, block codes 22..27): the six MLX affine formats
  run as stored through the generic block machinery. DECODE: `RslMmvqGen` f32 lanes, four
  16-weight lanes a 64-weight block; lane t takes word t of each 16-byte code run (elements 16p
  + 4t + e), so one load instruction's four lanes read 16 contiguous bytes, and the bias rides
  the lane's activation sum (one multiply-add a lane). MA4 / MA5 / MA6 share one nibble lane
  (`RslDeqMaNib<HI>`); MA3 / MA5's extra bit is spread into each byte by one multiply. PREFILL:
  int8 words `RslW8MA2..MA8` (the unsigned codes as int8, the bias Q4_1's minimum term; MA8's
  codes XOR 0x80, its bias b + 128 s) for the int8 GEMM and the int8 decode records, and each
  format's `deq8` for the tiled f32 GEMM. Accepted wherever codes 0..21 are: the decode /
  prefill blocks, the per-op single-row / fused gate-up / batched paths (`packed_matvec_kind`,
  verdict-gated past IQ1_M), the hybrid forward and the MoE decode / prefill FFNs. The
  per-format int8 masks the decode block, prefill block and MoE prefill carry in `flags >> 8`
  are a 64-bit flags word now (a 32-bit word held codes 0..23 only). Verdicts: `matvec:ma<b>` /
  `matvecb:ma<b>` / `fused:ma<b>` (exact vs `rustllama_gguf::ma`); `gemm:w8a8_sycl:ma<b>` (on:
  0.34-0.55 vs 0.61-0.90 ms f32 at 128 tokens on an Iris Xe); `matvec:w8a8_sycl:ma<b>`
  (fail-closed off there: int8 0.94-1.57x the f32 lanes' time per shape — they already stream).
  The MoE probes run an ma4 / ma6 pair, and the MoE prefill probe fails where the int8 path did
  not engage (`w8a8_not_engaged`). Iris Xe, Qwen3-0.6B dirs, pp512 ms / decode tok/s at depth
  512, two interleaved rounds (llama.cpp SYCL on the GGUF at the same width): 3bit 964-2437 /
  17.3-30.1 (Q3_K 1071-1260 / 11.7-14.0), 4bit 775-1592 / 15.8-36.4 (Q4_0 1166-1432 /
  8.1-16.5), 6bit 1099-1636 / 10.8-22.8 (Q6_K 1468-1581 / 10.4-11.6), 8bit 1082-1427 /
  15.5-18.7 (Q8_0 1237-1565 / 11.7-15.9); Qwen3.5-4B-4bit (hybrid forward) 6068-9644 /
  3.56-7.17 (Q4_K_S 9429-9713 / 3.30-3.95). Greedy text identical SYCL vs CPU on five dirs
  (Qwen3-0.6B 3 / 4 / 8-bit, Qwen3.5-0.8B-4bit, Llama-3.2-1B-Instruct-4bit). OPEN: MA8 prefill
  ~10% behind our Q8_0 (1082-1182 vs 944-1033 ms); x86 CPU BF16 prefill (any BF16 model, MLX dir
  or GGUF) 2.3-2.8x behind llama.cpp's, BF16 decode 2x ahead.
- **Pipelined decode** (`rustllama-models/src/pipe_decode.rs`: the `PipelinedDecode`
  capability — `submit` / `collect` / `discard` — a backend implements; `DevicePipe` over the
  llama forward and the `accel::pipe_*` hooks; the engine's `try_pipelined_decode` in every
  contiguous decode loop; Metal implements it). A step's token stays ON THE DEVICE: the step
  ends with a device pick into a token slot and the next step's chain opens with a device
  embedding gather from that slot (`rsl_mlx_pipe_embed`, the fast formats' `_gather_`
  kernels), so the host submits step t + 1 before it reads token t (two head buffers, two slab
  banks, one step in flight); a stop (EOS, a stop string, max_tokens) discards the step past it
  and truncates its K/V row. Greedy: the device argmax (`rsl_mlxf_argmax_*`, ties to the lower
  index, NaN skipped) over the same in-chain norm + head — the synchronous decode's bits.
  Sampled and penalized: the device draws from a look-ahead copy of the engine sampler's
  uniform (`Sampler::pipe_draw` / `rng_lookahead`: top-k 1..64, temperature softmax, min-p,
  top-p, the index-order walk) after the repetition / frequency / presence penalties over the
  last 64 tokens (`rsl_mlxf_penalize`, each distinct token once); the kernel keeps the raw
  logits it overwrote, the host's read restores them, and the engine re-samples every token
  with its OWN sampler while t + 1 runs — where the two part, the step built on the device's
  token is discarded and resubmitted from the engine's, so the output IS the synchronous
  decode's. Every serve request carries some penalty (an arch table's presence 1.0, the default
  repetition 1.1): without the penalized draw nothing served pipelined. Synchronous: grammar,
  logprobs, logit bias, DRY, Mirostat / typical / XTC / dynatemp, top-k 0 or past 64 with
  temperature > 0, the GPU sampler, every `SeqModel` forward (Gemma, Qwen4, ...), MLA, hybrids,
  soft-capped heads. Gates: `pipe:kernels_mlx` (gather vs the CPU rows, argmax edge cases,
  chained steps, a penalized step's logits read back bit-exact) and `pipe:sample_mlx` (240
  draws vs the engine's sampler: 239 equal, the other a near-boundary draw), both `doctor
  --metal-parity`; then `tune --pipe-decode` (in `--all`) banks `decode:pipelined` (greedy) and
  `decode:pipelined_sampled` (T 0.7 / top-k 20 / top-p 0.8 / presence 1.0) where the tokens are
  the same AND it is >= 0.5% faster. `RUSTLLAMA_PIPE_DECODE=0|1` /
  `RUSTLLAMA_PIPE_DECODE_SAMPLED=0|1`; `model bench` takes `--temperature`, `--top-k`,
  `--top-p`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`,
  `--seed` and prints the device steps and redraws. M4, decode at depth 512 (`--repeats 6`, f16
  K/V), sync -> pipelined (mlx-lm / llama.cpp): Qwen3-0.6B-4bit 198 -> 212.5 (232.5), -8bit
  128.7 -> 134.2 (140.4), Q8_0 125.9 -> 130.6 (121.8); Qwen3-4B-4bit 41.3 -> 41.9 (42.9),
  Q4_K_M 37.35 -> 37.8 (36.9), -8bit 23.4 -> 23.65 (23.9), Q8_0 23.2 -> 23.4 (23.6);
  Llama-3.2-3B-4bit 51.4 -> 52.4 (54.6), Q4_K_M 46.4 -> 47.1 (45.8); Qwen1.5-MoE-4bit 64.1 ->
  64.2 (67.8), Q4_0 61.4 -> 62.7 (60.3); penalized / sampled the same gains, 0 redrawn
  (0.6B-4bit repeat 1.1 199.4 -> 213.3, T 0.7 + presence 1.0 197.5 -> 209.8). Serve, one
  streamed chat request at temperature 0 with the default penalties, 256 tokens: Qwen3-0.6B-4bit
  212.6 -> 229.9 tok/s (mlx_lm.server 194.2). What is left to mlx-lm's bench decode is GPU
  kernel time.
- **MLX / safetensors model directories** (`rustllama-gguf/src/mlx/`): a Hugging Face
  checkpoint directory (`config.json` + `*.safetensors` + `tokenizer.json`) — an
  `mlx-community/*` upload (affine `.weight` / `.scales` / `.biases` at any bits / group,
  per-module overrides in `quantization`, or the `mxfp4` / `nvfp4` / `mxfp8` modes) or an
  unquantized one — opens AS A GGUF (`Gguf::open(dir)` → `mlx::open_dir`; `mlx::is_model_dir`
  decides; AWQ / GPTQ `quant_method` checkpoints keep their own loader). CONFIG: `config.json`
  (or its `text_config`) becomes the `{arch}.*` metadata (`config::plan`, from the HF field
  semantics), each tensor its GGUF name (`names::map`), a vision / audio tower left out.
  TOKENIZER: `tokenizer.json` rides along whole as `tokenizer.huggingface.json` and the
  tokenizer crate builds from it, with the BOS / EOS / pad / end-of-turn ids (`tok::metadata`);
  BOS is `add_bos_token` from tokenizer_config.json, else whether the post-processor's
  `TemplateProcessing` starts a sequence with it — also inside a `Sequence` of processors, as
  Llama 3's is (read at the top level only, the Llama-3.2 dir had 53 tokens where mlx-lm has
  54). CHAT TEMPLATE: tokenizer_config.json's `chat_template` (a string or HF's named list),
  else `chat_template.jinja`, else `chat_template.json`; the template environment has HF's
  `strftime_now(format)` (UTC, `strftime_utc`) — Granite 3.x calls it unguarded (every chat
  render failed as "unknown function"), Llama 3.x where defined. `generation_config.json` is
  the first tier of `recommended_sampling`. ARCHITECTURES: `llama` / `mistral` / `mixtral`,
  `granite`, `granitemoe`, `smollm3`, `qwen2`, `qwen3`, `qwen2_moe`, `qwen3_moe`, `phi3`,
  `gemma` / `gemma2` / `gemma3(_text)`, `glm4`, `deepseek_v2` / `v3` (→ `deepseek2`),
  `qwen3_5(_text)`, `qwen3_5_moe`, `qwen3_next`; REFUSED with a message: any other
  `model_type` (gpt-oss, olmo2, ...), SmolLM3's NoPE layers (`no_rope_layers`), a MoE with
  `decoder_sparse_step` != 1 or `mlp_only_layers`, an unknown `rope_scaling` type. WEIGHTS:
  MLX affine at a group of 64 or a multiple → MA2..MA8 (`relay`, the same codes); a group of
  32 at 4 / 5 bits → Q4_1 / Q5_1 (exact), other group-32 widths → f16; the micro-scaled modes
  → our MXFP4 / NVFP4 / MXFP8 (lossless); floats as stored (bf16 as BF16), 1-D weights f32.
  LAYOUT: the interleaved-RoPE families (`llama`, `mistral`, `granite*`, `smollm3`) get their
  q / k rows reordered per head (`gguf[h·hd + 2i + j] = hf[h·hd + j·hd/2 + i]`, codes and
  scales together); Gemma's and HF Qwen3.5's norms become `1 + w` (an MLX conversion of
  Qwen3.5 already holds it, told apart by the conv taps' layout); Qwen3.5's value heads go
  GROUPED → TILED; `A_log` → `ssm_a = -exp(A_log)`; per-expert matrices stacked, fused
  `qkv_proj` / `gate_up_proj` split; llama3 / LongRoPE divisors → `rope_freqs.weight`;
  Granite's attention_multiplier fold takes MA blocks (`Tensor::scaled` scales their f16
  scale and bias). DATA: opening reads only the headers; a float tensor kept as stored is a
  window of its safetensors mapping where its offset is aligned for its type (many
  mlx-community files leave the header unpadded: then it is copied — Qwen3-0.6B-bf16 1137 MiB).
  Everything re-laid is written ONCE into a RE-LAY CACHE FILE (`mlx/cache.rs`):
  `models/.mlx-relay/<128-bit FNV of the canonical dir>.rlc`, never inside the model directory;
  a 4 KiB header (magic, format, key, length, directory), then the data. The key hashes the
  importer's sources (`build.rs`), each weight file's name / size / mtime, `config.json` and the
  re-laid table; a mismatched file is rewritten. It is written on the first data access
  (`mlx::Built`), row-parallel by positioned writes into a temporary file (pages go to the page
  cache, not the working set), synced and renamed; the safetensors pages read for it are dropped
  from the working set (`VirtualUnlock` / `MADV_DONTNEED`). It is then mapped read-only like a
  GGUF: borrowed under the zero-copy rules, reclaimable. A later open maps it and reads no
  safetensors data. Any write failure falls back to one anonymous mapping (pagefile-backed);
  `RUSTLLAMA_MLX_RELAY_CACHE=0` forces that, a path moves the cache, and `model rm` / Ollama
  delete remove the file. Laptop CPU, `serve` + one 8-token completion, ctx 4096, dir (cold /
  warm) vs a GGUF of the same model, peak working set MiB: Qwen3-0.6B-4bit 574 / 573 vs Q4_0 727
  (cache 320 MiB); -8bit 932 / 931 vs Q8_0 937 (604 MiB); -bf16 (unpadded) 1307 / 1307 vs BF16
  1312 (1137 MiB); Qwen3.5-0.8B-bf16 1653 / 1653 vs 1665 (1.9 MiB). With the cache off: 802 /
  1370 / 2436 / 1652, the in-memory copy plus the safetensors pages read to make it. Peak
  private, warm vs GGUF: 1344-1348 vs 1371-1372 (Qwen3.5 734 vs 755). A cold load peaks ~83 MiB
  higher only because the re-lay starts rayon's 20 workers during the load (43 vs 23 threads at
  ready); private after the first request is the same. Load time from a hot page cache, warm dir
  vs GGUF: 0.67-0.98 vs 0.61-1.12 s (Qwen3.5 1.34 vs 1.28); a cold load adds the write, 1.6-3.8
  s. GOTCHA (measuring loads on Windows): a connect to a port not yet listening retries for ~2
  s, so a `/healthz` poll steps the ready time by ~0.5 s — take the log's "listening"
  timestamp; and evict or pre-read both files, or the GGUF's first read from disk looks like a
  dir win. SURFACES: every loader,
  peek and `model inspect` reads a directory as a file, and so do `serve --model <dir>`, the
  on-demand load, `model list` / `/api/tags` (format "mlx", quantization "mlx-<b>bit"), `model
  rm`, `model bench` and `tune` (keyed by the directory name); `model pull owner/repo` fetches
  the whole directory into `models/owner__repo`, and a request may name it by that hub ref
  (`owner/repo` matches the id `owner__repo` exactly, case aside, nothing looser —
  `match_model_name`). `ContiguousEngine::load_mlx` (the llama-only dequantizing transcode)
  remains only for MLX dirs without a `tokenizer.json`. CHECKS: synthetic directories per family
  (`mlx::tests`; `rustllama-models tests/mlx_import.rs`: affine weights at every width, group 64
  and 128, run as their values; a directory's logits = those of the GGUF written from its
  bytes), `RUSTLLAMA_MLX_VS_GGUF="<dir>=<gguf>;..."` (`mlx::tests::real_dir_vs_gguf`),
  `RUSTLLAMA_TOK_PAIRS` (tokenizer `hf_dir_vs_gguf`: 0 mismatches on Qwen3, Qwen3.5, gemma-3,
  SmolLM2). Dir vs a GGUF of the same weights (CPU, f32 activations, teacher-forced over two
  texts): Qwen3-0.6B-bf16 vs BF16 98 / 98 top-1, mean |Δ| 0.0000; SmolLM2-135M vs F16 106 / 106,
  0.0013; Qwen3.5-0.8B-bf16 101 / 102, 0.0031 — greedy chats identical. Against the bf16
  checkpoint, MLX 8 / 6 / 4 / 3-bit 93 / 92 / 83 / 59 of 98, 0.060 / 0.126 / 0.412 / 1.405;
  GGUF Q8_0 / Q4_0 / Q4_K_M / Q3_K 93 / 82 / 81 / 65, 0.075 / 0.410 / 0.471 / 0.685 (MLX 3-bit
  holds its tied embedding / head at 3 bits, the Q3_K GGUF at Q8_0). Vs mlx-lm (on an M4, logits
  cast to f32; ours on the x86 CPU, f32 activations): Qwen3-0.6B-4bit 96 / 98, 0.0298;
  Llama-3.2-1B-Instruct-4bit 97 / 97, 0.0021; gemma-3-1b-it-4bit 111 / 111, 0.0039;
  Qwen3.5-0.8B-4bit 101 / 102, 0.0173. WRITE-BLIND (synthetic only): `qwen2_moe` / `qwen3_moe` /
  `granitemoe` / `mixtral`, `deepseek_v2` / `v3`, `qwen3_next`, `glm4`, the micro-scaled modes
  (Qwen1.5-MoE-A2.7B-4bit ran on the M4: see MA kernels). Coherent greedy chats: Llama-3.2-1B,
  Qwen2.5-0.5B, gemma-2-2b, granite-3.3-2b, Phi-3.5-mini, Qwen3.5-0.8B / 4B, gemma-3-1b (4-bit),
  SmolLM2-135M.
- **Split GGUFs** (`<stem>-0000k-of-0000n.gguf`; the metadata in file 1 with
  `split.count` / `split.tensors.count`): `Gguf::open` on ANY file of a set opens the
  whole set from file 1 — each tensor records its shard (`TensorInfo::shard`) and a
  borrowed zero-copy weight keeps its own shard's map (`Gguf::mmap_backing`). Sizes
  (`rustllama_gguf::model_file_bytes`), deletes (`model_files`), the model list (later
  shards hidden) and `model pull` (every shard, one progress total, returns file 1) take
  the set as one model.
- **Multi-token-prediction blocks:** trailing `<arch>.nextn_predict_layers` blocks (one
  with `nextn.eh_proj`, or no `attn_norm`) are not part of the stack — DeepSeek V3 / R1's
  blk.61, GLM-4.5 / 4.7's blk.92, GLM-5's blk.78 — on every non-hybrid model (`LlamaConfig`;
  `GenModel::load`'s `n_blocks` for the metadata arrays vs `n_layers`). Current
  DeepSeek / GLM-5 / GigaChat 3 GGUFs also split the MLA KV up-projection per head
  (`attn_k_b` + `attn_v_b`, no `attn_kv_b`): `mla_kv_b_from_split` assembles the combined
  matrix (`tests/mla.rs`: split == combined, bit-exact). GLM-5.x (`glm-dsa`) is DeepSeek
  V3.2's layout and runs the MLA path WITH its DSA lightning indexer (`MlaIndexerWeights`,
  `mla_index_select`; HF `GlmMoeDsaIndexer`): each position's key is `LayerNorm(attn_k ·
  x)` (eps 1e-6; its first rope dims rotated — stored interleaved, reordered half-split
  with the norm's weight / bias), kept per layer (`MlaKvCache::index_key`); a query is
  `attn_q_b` of the q latent per indexer head, weighted by `proj · x`; a position scores
  `Σ_h w_h relu(q_h · k_t) / sqrt(heads · dim)` and the best `indexer.top_k` (ties to the
  earlier) are the ones attended — every position while the window holds at most top_k.
  An `indexer.types` false layer reuses the layer before it's selection. Not applied: the
  indexer's Hadamard rotation (on q and k alike, q · k unchanged) and its FP8 rounding.
  A V3.2 GGUF without the indexer tensors runs dense (exact to 2048 keys). `tests/mla.rs`:
  dense within top_k, a different selection past it, naive == absorbed. A MoE router with
  no `expert_gating_func` key is sigmoid where the GGUF has a selection bias
  (`exp_probs_b`), else softmax (`expert_gating_sigmoid` — ggml-org's GLM-4.7-Flash, a
  `deepseek2`, has the bias and no key), and a MoE model's leading dense layers take
  their own FFN width (`feed_forward_length`; the experts' is
  `expert_feed_forward_length`: GLM-4.7-Flash 10240 vs 1536 — the MLA forward sized both
  by the experts' and panicked). GLM-4.7-Flash Q4_K (CPU) vs llama.cpp, top-5 next-token
  logprobs teacher-forced over a 65-token text: top-1 64 / 65, mean |Δ| 0.03 on the top
  token, 0.08 over the shared top-5 (the greedy texts part after the first sentence, at a
  near-tie). MLA requests reuse the LIVE sequence's common prefix
  (`prepare_prefix_reuse`: the latent cache truncates like K/V); the snapshot pool holds no
  latents, so a chat re-prefilled its whole conversation every turn before.
- **Chat templates:** `tojson` is HF's (`py_tojson` in the tokenizer crate: Python
  `json.dumps(ensure_ascii=False)` — `", "` / `": "` separators, `","` when indented,
  Python float reprs `1.0` / `1e-05`, non-ASCII raw; `indent` / `ensure_ascii` /
  `separators` / `sort_keys`), the text every template was trained against. The serde
  filter it replaced wrote `{"a":1}` and refused GLM's `tojson(ensure_ascii=False)`, so
  every GLM render failed. Request JSON keeps its key order (workspace `serde_json`
  `preserve_order`): a tool schema's properties render in the order the client sent them,
  not sorted. Pre-tokenizers: GLM 4.x / 5.x (`glm4`) the Llama-3 regex, Qwen4 (`qwen4`)
  Qwen 3.5's without its NFC, GigaChat 3 (`gigachat`) o200k's. A turn also ends at
  `tokenizer.ggml.eot_token_id` / `eom_token_id` and at GLM's `<|user|>` /
  `<|observation|>` (`Tokenizer::eog_token_ids`).
- **Tool-call formats** (`rustllama-server/src/tool_formats.rs`): besides
  `<tool_call>{json}</tool_call>`, `<|python_tag|>` and `[TOOL_CALLS][…]`, the whole-output
  and streaming parsers read DeepSeek V3.2 / V4 DSML, DeepSeek V3 / R1 / V3.1, Kimi K2,
  GLM 4.5..5.x (`<arg_key>` / `<arg_value>`), Qwen3-Coder / Qwen 3.5..4
  (`<function=f><parameter=p>`), Mistral `[TOOL_CALLS]f[ARGS]{…}` and Inkling — each read
  off the templates the GGUFs ship. The XML and DSML forms write a string argument as raw
  text, so a value's JSON type comes from the request's tool schema (`ParamTypes`: `2024`
  stays a string where the parameter is one); with no schema a value that parses as JSON
  is that value. The streaming parser holds the output back from any opener in
  `STREAM_MARKERS`.
- **SentencePiece (`tokenizer.ggml.model = "llama"`):** encoded as a BPE whose merges
  are recovered from the piece scores (`spm_merges`: every split of a normal piece into
  two pieces, ranked by the joined piece's score), no split at spaces. A BPE-trained
  SentencePiece stores minus each merge's rank as the score; the Unigram (Viterbi) model
  this replaced maximized the scores' SUM and so chose short early pieces — Gemma 3 read
  `▁the` as `▁t` + `he` and its replies misread the prompt (`mutex` -> `mute`).
- **Sampling penalties:** repeat / frequency / presence look at the last 64 tokens
  of the history (`PENALTY_LAST_N`, llama.cpp's and Ollama's `repeat_last_n`), and
  the repetition penalty applies once per DISTINCT token (`apply_all_penalties`, the
  one path every sampler and spec-verify caller goes through; the SYCL GPU sampler
  matches). Over the whole prompt, per occurrence, Qwen1.5's recommended 1.05
  compounded to ~4x on every common word and a long-prompt completion lost its
  spaces ("attributedto") — that looked like a forward-pass bug and was not. DRY
  still sees the whole history.
- **IQ1_S / IQ1_M decode:** a weight is `dl · (g ± 1/8)` — `IQ1S_GRID` already holds the
  −1 / 0 / +1 coordinates, the delta's sign from qh bit 15 (IQ1_M: bits 3 / 7 of each qh
  byte), + where clear. Every path (gguf dequant + encoder, CPU scalar / AVX2 / AVX-512 /
  NEON, CUDA, SYCL, Metal) decoded `dl · (g − 1 ± 1/8)` until 2026-12: self-consistent with
  our encoder (round trips passed), but an asymmetric range — "IQ1_S needs an imatrix,
  cos ~0.6" was this bug. Checked against unsloth's IQ1_S experts vs the same experts as
  IQ2_S in another of their quants: cos 0.84 / norm ratio 1.05 decoded right, 0.46 / 1.9
  the old way.
- **Quantize: a block never crosses a row** (`quantize.rs`, `fit_row_blocks`): a target's block
  must divide `dims[0]`, the row length — every row-wise kernel reads a row as whole blocks, and
  llama.cpp refuses the file otherwise. Until 2026-12 it checked the ELEMENT COUNT, so a 4-wide
  `ssm_conv1d` (Qwen3.5) was written as Q4_0 and Gemma 3 1B's 1152-wide rows as Q4_K. A misfit
  takes a 32-weight-block stand-in (Q4_K -> Q5_0, Q5_K -> Q5_1, Q6_K -> Q8_0, the 2- to 4-bit K /
  IQ formats -> IQ4_NL), else the source dtype; a source written the old way is rewritten as F32,
  its values exactly.
- **IQ3_XXS grid:** `IQ3XXS_GRID` (rustllama-gguf `dequant.rs`, the one source of the
  CUDA / SYCL / Metal build.rs tables and the encoder) had four wrong entries at 168..=171
  — one holding a byte of 172, not an IQ3_XXS magnitude (`{4, 12, .., 52, 62}`) — and
  every entry after them shifted down by two, until 2026-12: every IQ3_XXS weight past
  entry 167, about a third, decoded to another grid point on every backend. Found because
  the NEON W8A8 kernel (`sdot`, signed bytes) read 172 as −84 where x86's `maddubs`
  (unsigned) did not. HOW TO CHECK A CODEBOOK: take a tensor stored in that format in one
  quant of a model and the same tensor in another format (another quant of the same
  model, or a Q8_0), and for each grid entry regress its four bytes over every weight
  that used it against the reference (scaled by the block's own scale and the global
  ratio) — a right table fits within a fraction of a level step, a wrong entry is off by
  whole levels. Every IQ grid (IQ1_S, IQ2_XXS / XS / S, IQ3_XXS / S) now fits with no
  entry off; `iq3_grids_are_well_formed` checks the IQ3 tables' bytes and ordering.
- **Chat clients' server** (`rustllama_cli::resolve_chat_target` / `ChatTarget::connect` /
  `start_builtin_server`, shared by the `chat` REPL, the TUI and the GUI): by default each
  talks to its BUILT-IN server — the live server record's (a `serve`, or another client's
  built-in server, already running here: attached, so one model is in memory, not two),
  else whatever listens on `[server].port`, else a `serve` from this config started
  IN-PROCESS on a thread with its own tokio runtime. `--base-url` / `--ip` / `--port`
  (on `chat` and `gui`) or `[ui].server_url` name another server instead: a remote
  `rustllama serve`, or ANY OpenAI-compatible endpoint (`http://host:8080`,
  `http://host:11434/v1`, `https://host/api/v1` — the client resolves every route under
  the URL's path, `/v1` counted once). `Client::probe` / `server_kind` tells rustllama
  (its `/healthz` object) from another server (`/v1/models` answers): there the requests
  drop the rustllama fields (`compaction`, `allow_clarify`), CLARIFY starts off, a chat
  with no `--model` takes the first listed model, the context window is unknown, and the
  GUI shows the server as up without metrics (its model / tuning / settings panels are
  rustllama's). API key: `--api-key` > `[ui].api_key`, and for the built-in server
  `[server].api_key` (`RUSTLLAMA_API_KEY`) — a local key is never sent elsewhere. The REPL
  / TUI log to `logs/chat-server.log` (the built-in server logs every request); its
  startup output (load, first-load autotune) prints before the prompt / screen, after
  which `rustllama_server::quiet_console` stops an on-demand load's autotune echo. The GUI
  starts its server with `RUSTLLAMA_GUI_EMBEDDED=1`: the start skips the blocking
  first-load autotune (that runs as a subprocess behind a progress modal instead).

## Autotuner

Per-(system, model) first-load autotune (`rustllama-server/src/autotune.rs`):
on a model's first load, if untuned, spawn `tune --all` as a subprocess (GUI
shows a progress modal; CLI echoes to console). A coherence guardrail can force
KV→f32. Winners persist to the tuner cache keyed by `system_fingerprint()` (so
they work on SYCL/CUDA/CPU hosts alike) and auto-apply on next load per the
`[tuning].auto_apply_*` flags. Everything a sweep measures ON A MODEL — kv_dtype,
flash_attention, kv layout/page size, batch_size, multi-GPU mode, batching engine,
threads, MoE placement, the flash/SSM/spec knobs — is also kept per model
(`TuningResult.model_winners`, keyed by file stem; `tune` names its model via
`rustllama_tuner::set_tune_model`, persisters write through `set_winner`), and
every reader takes the model key (`load_cache_for` / `for_model`): a model reads
its own winner, else the system-wide value (the last tune of any model) — but never another
model's K/V type (`kv_dtype` / `kv_dtype_groups`): the K/V stage grades it on the tuned
model alone, so an untuned model keeps the configured type (a laptop's Qwen3-0.6B had
picked up f16 from another model's tune this way). Only
machine properties — kernel verdicts, per-device perf, the host matvec
crossovers — are system-wide alone. Stages that cannot apply to a model are skipped
off GGUF capability peeks before they load it; a model that runs on a per-layer
`SeqModel` forward (`gen_arch::seq_arch`: the generic forward, Qwen4, GLM-5.3-Flash,
DeepSeek V4, Inkling) skips every stage whose knob that forward does not read (the
device-resident attention / prefill block A/Bs, multi-GPU mode, K/V type and layout,
CacheBlend, flash attention, batching engine, MoE VRAM margin, prefill chunk, the
speculative sweeps, the SSM / DeltaNet chunk lengths) with a `(skipped: per-layer
forward …)` line — each had loaded a multi-GB model to measure a setting nothing used.
The f32-mirror decode-flash A/Bs (stages 1e-d/e/f: pipe, split-fused, pipe4) are skipped where
the model attends over the f16 K/V mirror (`f16_kv_mirror_on`: its verdicts, head_dim % 16)
— both arms ran the same f16 kernel, 133 s of noise — and force the f32 mirror where they run
(`set_kv_mirror_f16_force`); the K/V layout stage skips a candidate's repeats when its warmup
decode is under half the best median. A cold `tune --all` (Qwen3-4B Q4_K_M, the 2x RTX 3070 Ti
box): 621 -> 414 s — per system / build: per-device perf 68, kernel verdicts 32, the device
attention / prefill A/Bs ~80; per model: K/V type 58, K/V layout 44 (the paged candidate's
warmup alone 25: 18 vs 158 tok/s), batching engine 42, drafter 21, matvec crossovers 24. The
per-device perf stage (1b, once per system) now runs after the kernel verdicts and the device
block A/Bs, just before the multi-GPU stage that reads it: run first, on a cold machine it
timed every GPU on its fail-closed kernels (an RTX 3070 Ti 23 tok/s on Qwen3-4B, serving 160),
and took 68 s; after them, ~8 s. And
where decode attention runs in a GPU device block (the CUDA step graph or per-layer block, the
SYCL or Metal block, by the verdicts this run banked; not an MLA model), the K/V layout and
batching stages are skipped with contiguous banked (`paged_cannot_win`): the paged layout and
engine attend on the host and lost every such A/B (decode 18 vs 158 tok/s, effective 23 vs
32) — ~85 s a model. With both: 414 -> 265 s.
Three more per-model stages are rules where a measurement could only confirm the rule
(`--thorough`, or an explicit kv grid, still measures): where the model attends over the f16
K/V mirror (not MLA, not a hybrid) the K/V type stage banks f16 without the sweep — an f16
host K/V holds the mirror's exact bits, so it equals f32 byte for byte, and the packed types
it grades against that exactness fail it (q8_0 81%, q4_0 73% top-1 on Qwen3-4B) — 58 s; a
dense model whose banked placement puts every layer on a GPU that decodes on the CUDA step
graph (`cuda_step_decodes_whole_model`, no EAGLE head / draft model configured) skips the
drafter sweep (no drafter 155 tok/s, n-gram 113, lookahead 113) and the two host matvec
crossovers (every candidate within 0.2%: that decode runs no host matvec), left at their
defaults — 44 s; and `tune --threads` is no longer part of `--all` (rayon's pool is sized
once a process: it timed one count and banked nothing, every run) — 12 s. Cold `tune --all`,
Qwen3-4B Q4_K_M on one RTX 3070 Ti: 256 -> 142 s, 120 of them the per-system stages.
Every stage prefills its synthetic prompt as `serve` does (`set_prefill_batched` from the
config at `tune` start: the process cells default off and only `serve` / `model bench`
promoted them, so each decode A/B had prefilled its 512-token prompt a token at a time — a
kv-mirror-f16 arm ~4.7 s for ~1.1 s of decode). The kv-mirror-f16 stage (1e-b) and the
q4k-direct stage (1e-g) run each arm as its own `model bench` child (`tune_bench_child`,
`bench_stat`; the f16 arm's engagement read off its `kv mirror : f16` line). **GOTCHA (open):**
flipped f32 -> f16 inside ONE process, after the f32 arm had run the device prefill block
and the whole-step graph, every CUDA dispatch of the f16 arm silently went to the CPU (12
tok/s, GPU idle, no error, no panic; needs both of those paths, unaffected by the prefill
graphs, lazy host K/V, the weight arena or the drain) — the stage banked the f16 mirror OFF,
and the K/V type rule above then did not apply. `serve` picks the mirror type once a process,
so it never sees it; root cause not found. As children: 145.1 vs 159.8 tok/s, ENABLE, 10 s.
Cold `tune --all`, the same model and GPU: 142 -> 97 s (kernel verdicts 33, the device block
A/Bs ~40, per-device perf 6). On CUDA three more of those A/Bs are rules (`cuda_rule_verdicts`,
read off the verdicts Stage 1c just banked; `--thorough` measures them): the device-resident
prefill block on (1e — it runs the host path's kernels without the round trips), the f16 K/V
mirror on wherever its parity passed (1e-b — it halves the bytes a decode step reads), the
direct Q4_K GEMM on (1e-g — no int8 copy of the weights), each a `(rule, CUDA: …)` line; and
the batch-size sweep (6) leaves `batch_size` AUTO there (the device chunk is sized to free
VRAM; its short-prompt pick, inside the noise, had cost pp16384 2-4% against AUTO). Each A/B
loaded the model twice. The decode-graph A/Bs (1d, 1e-c) stay measured: the whole-step graph
LOST on an sm_120 MIG slice. 97 -> 70 s.
On Apple Silicon the same three rules read the Metal blocks' verdicts (`mlx_rules`): the K/V
type stage banks f16 (the blocks attend over the host K/V in place, f32 or f16 alike, and the
packed types fall to the host attention path — Granite 3.1 3B-A800M on an M4: f32 128.2 / f16
127.5 / q8_0 17.7 / q4_0 12.1 tok/s, f16 100% top-1), the batch-size sweep leaves AUTO (the
Metal prefill block's chunk is sized up to 2048 under free unified memory: Granite pp2048 at
chunk 512 / 1024 / 2048 1490 / 1442 / 1424 ms, dense Qwen3-4B flat), and a model the decode
chain runs whole (`mlx_chain_decodes_whole_model`) skips the drafter sweep (no drafter 126.6
tok/s, n-gram 67.7, lookahead 62.7) and the host matvec crossovers. Placement budgets a Mac's
GPU by Metal's `recommendedMaxWorkingSetSize` (`detect_dispatch_gpu_vram_mb`; 12124 MiB of the
M4's 16 GB): it had priced every model against a nominal 4 GiB, and Llama-3.2-3B's 32K f16
K/V alone is 3.5 GiB — a handful of GPU layers banked, the rest decoded on the CPU. Cold
`tune --all`, Granite on the M4: 112 -> 36 s.

The sweep's `--validate-kernels` stage runs the GPU kernel parity probes and
caches a pass/fail **verdict** per kernel (`TuningResult.kernel_verdicts`); the
`accel.rs` gates read it to AUTO-ENABLE the Blackwell/Hopper tensor-core + Intel
XMX GEMM paths + the Q4_K prefill GEMMs (`gemm:q4_k_f32` bit-exact,
`gemm:q4_k_w8a8_tc` int8-TC) only where they pass (fail-closed, **no env vars** —
the removed `RUSTLLAMA_FP4_TC`/`_FP8_WGMMA`/`_SYCL_XMX`). The probes are also
**perf-gated** where a kernel is lossy or just an alternative: the int8-TC GEMM
grades against a *fair W8A8* reference (int8-activation round-trip, since it's
lossy vs f32) and auto-enables only where it's both correct AND measured faster
than the f32 GEMM.
**Self-heal:**
even when a model is already tuned, the first-load path re-runs
`--validate-kernels` if the cache's verdicts are missing or were stamped by a
DIFFERENT build version — so a new build (incl. a kernel fix) auto-(re)validates
without the user clearing any cache. An embedding / reranker encoder is never swept, so its
first load runs the verdict half alone (`autotune::maybe_validate_kernels`): an
embeddings-only server, or one whose GPU is hidden (another system fingerprint), had no
verdicts and ran every gated kernel off — the CPU's int8-activation matvecs too.

## Testing & validation

- `cargo test --tests --lib -p <crate>` for the 10 toolchain-free crates (what
  CI's `cargo-check` job runs — the `--tests` half pulls in each crate's `tests/`
  integration suites, e.g. gguf's + tokenizer's, alongside the lib unit tests).
- CI (`.github/workflows/ci.yml`) also enforces, on the 10 free crates:
  `cargo fmt --all -- --check` (all crates), `cargo clippy --all-targets … -- -D
  warnings` as a **hard gate**, plus the `gpu-tests` Docker job
  (`continue-on-error`) that builds `scripts/Dockerfile.linux-gpu` and tests the
  GPU-toolchain crates (models/engine/server/tuner/cli) inside it.
- Kernel correctness: `rustllama doctor --sycl-parity` (SYCL, per-probe
  subprocessed) / `--cuda-parity` (CUDA, in-process) / `--metal-parity` (Metal,
  in-process) — every GPU kernel family vs its CPU reference on identical
  inputs. `--cpu-parity` self-checks the CPU matvec SIMD / rayon-parallel paths
  against a naive scalar reference on this host (f32, f16, PTQ1_0 ternary
  fastdot/batched). The aarch64 NEON forward-pass ports (RMSNorm/RoPE/GQA/flash)
  carry their own scalar-parity `#[test]`s, validated under QEMU.
- GPU/multi-GPU code that can't be exercised on available hardware is validated
  by parity harness + review; on-device confirmation happens on the user's HW.
- Windows hang debugging: attach `cdb.exe` non-invasively for symbolized stacks;
  sample the CPU delta before bisecting. Never write a self-recursive
  `OnceLock` init (caused a past deadlock).
- Linux crash report (`rustllama-runtime/src/crash/fatal.rs`, installed with the panic
  hook): a SIGSEGV / SIGBUS / SIGILL / SIGFPE prints one block on stderr — the thread's
  name and tid, the fault address, pc / sp, the executable's load base, and every word of
  the faulting thread's stack (128 KiB from sp) that points into its code, as `exe+0x…`
  for `addr2line -f -C -e rustllama <offset>` — then Rust's stack-overflow check or the
  default action runs as before. A Qwen4 server had died on a call through a corrupted
  pointer (`segfault at 531376 ip 0000000000531376`, thread `tokio-rt-worker`, ~1.3 s into
  a 13K-token prefill) with nothing but the kernel's line (no panic; apport takes the core);
  seven Hermes-like replays, six under gdb, did not crash. A thread spawned without a name
  inherits its creator's, so `tokio-rt-worker` can be a runtime library's helper thread.
  `RUSTLLAMA_SIGNAL_REPORT=0` leaves the handlers alone; `RUSTLLAMA_QWEN4_DEVICE=0` takes
  Qwen4 off its device prefill.

## Release builds

Five self-contained artifacts, `rustllama-{version}-{os}-{arch}.{ext}`. **All
five are GUI builds** — the single binary is a superset that also runs headless
via `rustllama serve` (so the aarch64 / DGX Spark archive still serves on a
headless box; the GUI build just adds the egui desktop shell):

- Windows x64 `.zip` (GUI) — `scripts\release-windows.bat`
- Linux x64 `.tar.gz` (GUI) — `scripts\release-linux-x86_64.bat`
- Linux aarch64 `.tar.gz` (GUI, DGX Spark / GB10) —
  `scripts\release-linux-arm64.bat` (Docker/QEMU, SBSA CUDA repo)
- macOS arm64 (Apple Silicon) `.tar.gz` (GUI) — `scripts/release-macos.sh arm64`
- macOS x86_64 (Intel) `.tar.gz` (GUI) — `scripts/release-macos.sh x86_64`

**Bundled NPU runtimes (x86_64 Windows + Linux).** The `rustllama-npu` backend
dlopen's a vendor runtime (Intel OpenVINO / AMD XRT, both Apache-2.0) that the
release **bundles next to the binary** — user installs nothing (the one piece we
can't ship, the NPU kernel driver, is already present on NPU-equipped machines).
Windows staging is in `xtask stage-redist` (needs `OPENVINO_DIR` / `XILINX_XRT`
set); Linux staging is in `_release_package.sh` (reads `OPENVINO_DIR`, which
`Dockerfile.linux-gpu` points at an /opt/openvino install). The full
offload-ready OpenVINO set (~122 MB: core + NPU plugin + the ~96 MB graph
compiler + GGUF/IR frontends) ships so the artifact can offload to the NPU once
the op-offload path lands. Best-effort + fail-soft: a box without the runtime or
an NPU enumerates nothing. aarch64/macOS carry no NPU runtime (no x86 Intel/AMD
NPU there). The loader resolves the lib exe-relative (Windows: flat beside the
binary; Linux: `./lib` — `dlopen` of a bare name can't find `./lib`).

**CUDA arch coverage** (`RUSTLLAMA_CUDA_ARCHS`, set per release in
`_release_build_linux.sh` / `release-windows.bat`): x86 ships
`75;80;86;89;90a;100a;120a` (Turing → consumer Blackwell), aarch64 that +
`121a` (GB10 / DGX Spark). The accelerated `a` arches (`90a`, `12xa`) are what
compile the Hopper FP8 / Blackwell FP4 tensor-core kernels so the self-check can
auto-enable them; the rest get the base path. GPU arch is host-independent, so
both artifacts carry the full set — only GB10's `121a` is ARM-only. (Jetson/Tegra
`sm_87` uses a separate Tegra CUDA repo and isn't in the SBSA release.)

The in-container entrypoint `scripts/_release_build_linux.sh` builds GUI by
default for both Linux arches (`HEADLESS=1` would build server-only; neither
release wrapper sets it). Both Docker images carry the egui/GL build deps.

The **two macOS artifacts are built ON A MAC** (no Docker): `release-macos.sh`
drives `build-macos.sh` (native egui GUI; CPU real on both arches, MLX/Metal
real on Apple Silicon; **SYCL + CUDA compile to inert stubs** — neither oneAPI
nor nvcc exists on macOS). Cross-build the non-native arch with `--target`
(`rustup target add …`; the C stubs cross-compile via clang `-arch`).

Each bundles the binary + its non-system shared libs + README + LICENSE + docs
in a nested dir. Linux uses patchelf `$ORIGIN` RPATH so a single `rustllama`
binary finds its `.so`s; macOS uses the Mach-O analogue — `otool -L` to walk
dylib deps, `install_name_tool` to rewrite them to `@rpath` + add an
`@loader_path/../lib` rpath, then an ad-hoc `codesign -s -` (a real Developer
ID can replace `-` later). Packaging helpers: `_release_package.ps1` (bsdtar),
`_release_package.sh`, `_release_build_linux.sh`; macOS packaging is inline in
`release-macos.sh`.

## Useful environment variables

- `RUSTLLAMA_SYSTEM_DIRS` — use OS dirs instead of binary-relative paths.
- `RUSTLLAMA_KEEP_ALIVE` — `[server].keep_alive` (env wins): how long an idle model
  stays loaded (see On-demand loading + keep-alive).
- `RUSTLLAMA_COMPACTION=off|truncate|summarize` — `[server].compaction` (env wins): what
  the server does with a conversation longer than the context window for requests that
  do not ask themselves (see Context overflow + compaction).
- `RUSTLLAMA_API_KEY` — bearer token for `[server].api_key` (env tier: flag >
  env > config). Non-empty ⇒ `Authorization: Bearer` required (loopback exempt
  unless `[server].require_auth_loopback`).
- `RUSTLLAMA_GUI_EMBEDDED` — set by the GUI; skips the blocking startup autotune.
- `RUSTLLAMA_TUNE_CHILD` — internal marker a `tune` run sets on its subprocesses
  (`rustllama_server::TUNE_CHILD_ENV`); `maybe_first_load_autotune` is a no-op under
  it, so a stage's `model bench` measurement subprocess never starts a nested sweep.
- `RUSTLLAMA_DISABLED_GPUS` — exclude specific GPUs from selection.
- `RUSTLLAMA_ZEROCOPY_WEIGHTS=0|1` — force zero-copy weights off / on (config:
  `[inference].zerocopy_weights`; env wins). Unset = AUTO: raw quant tensors are
  borrowed from the GGUF mmap (no private copy — ready in ~1/10 the time, weights are
  reclaimable file pages) whenever a GPU backend holds the weights in its own buffers —
  CUDA (including layers a partial offload leaves in RAM), a SYCL device, Metal: there
  a private copy was a second resident copy of the model beside the device one — and on
  every Linux host: there the CPU decodes FASTER from the
  mapping (advised for 2 MiB pages, see `RUSTLLAMA_HUGE_PAGES`) than from a copy —
  10-core Broadwell, copy vs mapped: Qwen3-0.6B Q8_0 36.9 vs 39.6 tok/s, Qwen3-4B
  Q4_K_M 13.7 vs 14.6, Llama-3.2-3B 16.2 vs 18.1. Other CPU-only hosts copy unless the
  copy would not fit in free RAM, in which case the file is mapped
  (`accel::zerocopy_spill_rule`).
- `RUSTLLAMA_HUGE_PAGES=0` — leave weight memory on 4 KiB pages (Linux; default: the
  GGUF mapping is advised `MADV_HUGEPAGE` at open, so a cold read fills 2 MiB page-cache
  folios where the filesystem keeps large folios — ext4 from 6.16, XFS — and an OWNED
  weight copy (`rustllama_tensor::huge`) is advised before it is written). A CPU matvec
  reads at the memory's bandwidth, and that depends on the physical layout: 3 GB read in
  expert-sized windows on the Broadwell, 4 KiB pages faulted interleaved with another
  allocation ~30 GB/s, small page-cache folios ~28, 2 MiB pages ~44. Owned copies: 4 KiB
  vs 2 MiB, Qwen3-0.6B Q8_0 32.6 vs 36.9 tok/s, Qwen3-4B 12.7 vs 13.7. Mapped, small vs
  huge folios: 0.6B 42.8 vs 39.6 (the one loss, unexplained), 4B 14.4 vs 14.6, Llama-3.2-3B
  15.4 vs 18.1. A raw-passthrough tensor loads as ONE copy (it went through an f32
  dequantize stage first). GOTCHA: folios persist in the page cache across processes —
  an A/B of small vs huge must evict the file between runs. GOTCHA (where pages land): re-measured
  later on the same Broadwell, one 3 GB read ran ~31 GB/s from fresh anonymous 2 MiB pages,
  ~34 from anonymous 4 KiB pages and 39-46 from page-cache file mappings (`FilePmdMapped`),
  run to run — the ~44 for anonymous 2 MiB pages above did not reproduce. Bandwidth follows
  the pages' physical placement, so an owned-copy vs mapped A/B on one box is confounded by
  it: compare the same kind of memory, several fresh processes each.
- `RUSTLLAMA_CPU_W8A8=0|1` — CPU int8-activation (W8A8) matvecs + prefill GEMMs off / on
  for every format they cover (default: per format from the `cpu:w8a8:<fmt>` verdict — the
  `tune --validate-kernels` probe grades each against the fair W8A8 reference and enables it
  only where it is also >=3% faster than the f32-activation kernel; LOSSY, fail-closed). The
  matvec half is timed as decode runs it: over the spin pool, cycling >= 64 MiB of weight
  copies so each call reads DRAM — one thread on a cache-resident matrix had timed Q8_0 on an
  M4 at 1.02-1.11x (its f32 kernel, ~16 G weights/s alone, is not what bounds decode) and left
  it off; the pool from DRAM 1.24x, Qwen3-0.6B Q8_0 decode 99.6 -> 124.6 tok/s.
  `rustllama-kernels-cpu/src/q8act.rs`, x86 AVX2 (`maddubs`) and aarch64 dotprod (`sdot`,
  inline asm — the intrinsic is past the MSRV). Q8_0 / Q4_0 take a per-32 activation scale,
  Q4_K / Q6_K a per-256 one with the sub-block scales inside the integer dot (int32 across
  the super-block). The batched matvec runs as one GEMM over the chunk (row blocks across
  the pool, token tiles of 4). Qwen3-0.6B Q8_0 on a 10-core Broadwell: pp512 12.0 -> 2.16 s.
  Formats: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL (per-32 activation scale), Q4_K,
  Q5_K, Q6_K, Q3_K, Q2_K, IQ4_XS, IQ3_S (per-256; IQ3_S: one `vpgatherdd` of the eight
  9-bit-indexed grid words a 32 weights, the sign bits moved onto the activation by
  `sign_epi8`, the unsigned magnitudes `maddubs`'d, the per-32 scale in the `madd`; aarch64
  looks the words up and flips the weights' signs for `sdot`). IQ3_XXS / IQ2_XXS / IQ2_XS /
  IQ2_S (`row_iq_grid`: x86 one gather of a 32's grid entries in element order, the sign
  vector one 64-bit gather of `KSIGN_PM1` — `KSIGNS_IQ2XS` spelled out as ±1 bytes — or
  IQ2_S's sign bytes by compare; aarch64 looks the entries up and multiplies by the ±1
  bytes; the per-32 or per-16 scale in the `madd` / `mla`), IQ1_S / IQ1_M (`8·(g ± 1/8)`
  = `8g ± 1`, an odd int8: magnitude 1 / 7 / 9 into `maddubs`, sign onto the activation,
  the 1/8 into the float scale), NVFP4 (ours and type 40) / MXFP4 (ours and type 39; `row_e2m1`: a `pshufb`
  of the doubled E2M1 codebook; NVFP4's two per-16 E4M3 scales of a 32 one float vector),
  Q2_0 (type 42: unsigned codes, the −1 the activation block's code sum) — per-32
  activation scale for the FP4s and Q2_0 (`act_block` 32 under a 64-weight block for type
  40 / Q2_0), per-256 for the IQs. One thread, 2560 x 2560, matvec / 16-token GEMM vs the
  f32-activation kernels (laptop P-core): NVFP4 14.6x / 23x, type 40 14x / 21x, MXFP4 8x /
  11x, IQ1_M 6.1x / 12x, IQ2_XS / IQ2_S 4.3x / 9x, IQ3_XXS / IQ2_XXS 2.8x / 7.5x, IQ1_S /
  Q2_0 1.1-1.2x / 2.5-3.5x. The matvec and the prefill GEMM are graded
  apart (`cpu:w8a8:<fmt>` / `cpu:w8a8_gemm:<fmt>`): a format can win one and lose the
  other. x86 runs a four-row matvec form (one activation load serves four rows;
  `RUSTLLAMA_CPU_ROWS4=0` = one row at a time, only float summation order differs). Four rows
  are four DRAM streams a thread, and the L2 streamer neither crosses a 4 KiB page nor keeps
  forty streams fed (cold Q4_K, one row a time 33.7 GB/s, four 27.6): the four-row kernels
  prefetch each row `RUSTLLAMA_CPU_PREFETCH=<bytes>` ahead (default 512, 0 = none; past a
  row's end, the same row of the next group). From DRAM (`doctor --kernel-bench`'s
  `matvec-cold` row), Broadwell: Q4_0 30.8 -> 35.6 GB/s, Q4_K 28.6 -> 35.3 (256 and 1024 bytes
  less); Qwen3-4B decode Q4_0 13.1 -> 14.4 tok/s (llama.cpp 14.2), Q4_K_M 14.1 -> 15.4; on a
  6P + 8E Raptor Lake laptop (three interleaved rounds, it throttles) Q4_K_M 5.0 / 6.0 / 6.8 ->
  5.9 / 7.2 / 7.2 (llama.cpp CPU 4.0 / 5.5 / 5.6). aarch64 has NO four-row form
  (`neon::rows4_ok`): `sdot` leaves no int16 step to amortize, and on an M4 four rows a
  thread are four short DRAM streams — Q4_0 over ten cores 102.5 GB/s a row at a time, 88.5
  four (a prefetch of the next four rows made it worse, on four threads too). Its
  32-weight-block row kernel (`neon::row_b32`, ONE body over Q8_0 / Q4_0 / Q4_1 / Q5_0 /
  Q5_1 / IQ4_NL / type-39 MXFP4) amortizes the per-block fold over FOUR consecutive blocks
  of one row instead: their scales one vector (`fcvtl` of four f16s), each block's two
  `sdot`s pairwise-added into one int32x4, one `fmla` against the token's four activation
  scales — it folded each block alone, with a scalar f16 convert. Q8_0 one M4 P-core 15.6 ->
  62.4 G weights/s, from DRAM over ten cores 95.6 -> 105.7 GB/s; Qwen3-0.6B Q8_0 decode at
  depth 8 128.5 -> 138.2 tok/s (llama.cpp CPU 126.5). Q5's fifth bits and IQ2_S's sign
  bytes are spread by one `tbl` a 16 (`qh_spread`, four `dup`s from general registers
  before), and IQ3_S's eight grid words load straight into lanes (`vld1q_lane_u32`; through
  a stack array the vector load waited on store forwarding): IQ3_S +13%, IQ2_S +15% a
  thread, Qwen3-4B IQ3_M decode at depth 512 16.8 -> 18.6 tok/s (llama.cpp 15.5). LOST:
  Q2_K / Q3_K scales by an integer lane-`mla` (cold 71 -> 65 / 80.5 -> 62 GB/s). On x86
  IQ4_XS takes its activation in a PAIR16 layout (`Fmt::act_pair16`: each 64 codes'
  middle 16-byte groups swapped, so a 32-byte load lines up with the low / high nibbles of
  one 16-byte weight load — no shuffle a pair; the scales come pre-split even / odd), a
  third activation slot beside the per-32 and per-256 ones (`Q8Act::fits` checks the
  layout): IQ4_XS one thread 8.4 -> 11.7 G weights/s. q/k/v and gate/up run as ONE
  multi-matrix call over one quantized activation (`matvec_tensors_multi`, up to 8 —
  the host MoE experts' gate/up, four experts a call; `matvec_tensors_multi_x` gives each
  matrix one of up to 8 inputs, each quantized once — their downs; outputs bit-identical
  to one call a matrix).
  LOADER RULE: where these kernels run (`q8act::cpu_ok()`), Q5_0 / Q4_1 / Q5_1 / Q2_K /
  Q3_K / IQ4_XS / IQ4_NL / IQ3_S tensors stay raw at every size — the "fits in L3 → dequantize to
  F16" rule read 4-6x the bytes per decode and spent ~40 s dequantizing a 4B model — and
  the IQ2 / IQ3_XXS / IQ1 / FP4 / Q2_0 ones too.
  Broadwell 10C, Qwen3-4B decode vs llama.cpp: Q2_K 17.7 / 14.4, Q3_K_M 14.2 / 12.7,
  IQ4_XS 13.3 / 10.8, Q4_K_M 12.1 / 12.0, Q4_0 12.5 / 13.6; 0.6B Q8_0 43.8 / 41.6 (before the
  row prefetch above; with it, a later session: Q4_0 14.4 / 14.2, Q4_K_M 15.4).
  PACKED PREFILL GEMM (`q8act/pack.rs` x86, `q8act/pack_neon.rs` aarch64;
  `RUSTLLAMA_CPU_PACK=0` = the row kernels): from 8 tokens, the K-quant and IQ GEMMs
  (Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / IQ3_S / IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S /
  IQ1_M, + IQ4_XS on aarch64) decode each L2-sized row block's weights
  ONCE per GEMM into a per-thread panel in the four-row kernel's register layout (no
  persistent copy) — the row kernels unpacked every weight again for each 4-token tile
  (128 times in a 512-token prefill), and on Broadwell the shifts / masks / bit tests share
  port 0 with the `maddubs` / `madd`. x86: codes unsigned, every offset (Q3_K's −4, Q6_K's
  −32, the K-quant minimums) a per-16 multiplier of the activation's 16-code int16 sums
  (four `madd`s a super-block and token, for all four rows), the 6-bit scales pre-widened
  and pre-broadcast; one
  `madd` a 32-code group where four `maddubs` fit int16 (Q4_K / Q5_K / IQ3_S), two where
  they do not. IQ3_S's signed grid values (±1..15) are stored as w + 16 (1..31, unsigned)
  with −16 · its per-32 scale as the per-16 multiplier, in units of d: its row kernel
  gathered the eight grid words of a 32 weights for every 4-token tile, the panel once a
  GEMM. aarch64: signed codes (offsets folded in), `sdot` by element over a 4x4-transposed
  panel, minimums by `vmlal_n_s16` — or, where the CPU has Armv8.6 `i8mm` (DGX Spark's
  X925 / A725, Graviton 3+, Apple M2+; `RUSTLLAMA_CPU_I8MM=0` = `sdot`), `smmla`: one
  instruction a 2-row x 2-token x 8-code block (32 multiply-adds, an `sdot` 16), the panel
  holding each chunk as rows (0, 1) / (2, 3) x 8 codes and the activation two tokens
  interleaved eight codes at a time (`Q8Act::qp`, built once per GEMM input where that
  GEMM runs); a 16-code chunk of four rows x two tokens is four `smmla` + two scale `mla`s
  (`sdot`: eight + two), and Q2_K / Q3_K take the chunk scale INTO the int8 codes (sc·q <=
  45; −sc·(q − 4) in [−128, 124] with d negated) — four `smmla`, nothing else. Graded
  against the fair reference, every format (QEMU `-cpu max`, then an Apple M4). With `i8mm`
  the 32-weight formats pack too (Q8_0 / Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / type-39 MXFP4,
  `pack_quad32`: a block of four rows as rows (0, 1) / (2, 3) x 8 codes with their f32
  scales beside it, each token pair's activation scales and `d · Σq` as `[t0 t1 t0 t1]`,
  `Q8Act::dp` / `sp`): a 32-code block of four rows x two tokens is eight `smmla` and one f32
  fold a row pair, where the row kernels folded each (row, token) — one M4 P-core, 64 tokens,
  G weight-tokens/s: Q8_0 88 -> 181, Q4_0 81 -> 182, Q5_0 54 -> 170, Q4_1 62 -> 163, IQ4_NL
  80 -> 180; Qwen3-0.6B Q8_0 pp512 on the M4's ten cores 621 -> 373 ms (llama.cpp CPU 473),
  greedy text the same. (No `sdot` form: those row kernels have nothing left to unpack.)
  One thread, 128 tokens: IQ3_S 3.4x (9.8 -> 33.5 G
  weight-tokens/s), Q2_K / Q3_K / Q6_K ~1.9x, Q5_K 1.65x, Q4_K 1.3x. Qwen3-4B IQ3_M on the
  10-core Broadwell: pp128 4.1 -> 1.46 s, pp512 16.6 -> 5.64 s, decode at depth 128 10.2
  tok/s (llama.cpp 2.55 s / 9.85 s / 6.06). The IQ grid formats (IQ3_XXS, IQ2_*, IQ1_*)
  decode through their row kernels' own group decoders (`neon::iq_grid_group` /
  `iq1_group`, `x86::iq_grid_gs` / `iq1s_w` / `iq1m_w` — one decode for both paths), the
  signs on the weights: aarch64 takes the signed codes as they are; x86 stores w + the
  largest magnitude, the offset a per-16 multiplier as IQ3_S's (IQ1's 8g ± 1 + 9, 0..18 —
  IQ1_S one `madd` a 32; IQ2 + 43, 0..86, IQ3_XXS + 62, 0..124 — past 63 two `maddubs`
  overflow int16, so one `madd` a `maddubs`, `SPLIT`). Their row kernels gathered the grid
  entries and sign vectors of every 32 weights for each 4-token tile. One thread, 64
  tokens, G weight-tokens/s, row -> packed: M4 IQ3_XXS 44.9 -> 144, IQ2_XXS 65 -> 151,
  IQ2_XS 58 -> 150, IQ2_S 54 -> 149, IQ1_S 66 -> 150, IQ1_M 51 -> 144; Broadwell IQ3_XXS 9.3
  -> 20.5, IQ2_XXS / XS / S ~10.3 -> ~20.9, IQ1_S 9.9 -> 26.6, IQ1_M 8.5 -> 24.4. Qwen3-4B
  IQ3_XXS pp512 on the M4's CPU 7128 -> 2222 ms (llama.cpp CPU 3453 ms), greedy text the same
  packed / row; the 10-core Broadwell, pp512 / decode at depth 512: IQ3_XXS 7.27 s / 9.4
  tok/s (llama.cpp CPU 9.95 s / 7.2), IQ3_M 5.65 s / 10.5 (9.84 s / 5.9), Q2_K 6.13 s / 18.0
  (10.97 s / 11.0). The GEMM is no longer
  bit-identical to the decode matvec (f32
  summation order — both are graded vs the fair W8A8 reference, as the CUDA GEMMs vs
  their MMVQ matvecs).
- `RUSTLLAMA_CPU_SPIN_POOL=0` — the CPU decode matvecs back on rayon (default:
  `spin_pool.rs`, a persistent pool whose workers spin ~500 us then park, joining an
  epoch per call — rayon's wake-up and join cost ~10 us a call, ~3 calls a layer).
  Broadwell 10C decode: 0.6B 36.9 -> 43.9 tok/s, 4B Q4_K_M 11.2 -> 12.1. One caller at a
  time (a second request, a nested call or a rayon worker takes rayon — same tasks, same
  bits). `RUSTLLAMA_CPU_SPIN_THREADS=<n>` sizes it; default the rayon pool's size capped
  at the PERFORMANCE cores on a hybrid CPU (`hostinfo::detect().performance`): Windows
  from `EfficiencyClass`, Linux from the Intel hybrid `cpu_core` PMU's cpulist, Arm big /
  LITTLE from each core's MIDR (X-series > A7x / Neoverse > A5x — so a DGX Spark's 10
  X925 + 10 A725 decode on the X925s) or `cpu_capacity`. A one-token matvec ends with its
  slowest task: 6P + 8E laptop, Qwen3-0.6B decode 33.4 tok/s on six threads, 29.4 on all
  twenty. Not on Apple Silicon (macOS takes every core): its efficiency cores share the
  memory fabric at a far smaller speed gap, and the tasks are taken dynamically (four a
  thread) — an M4 (4P + 6E) at 4 / 8 / 10 threads, Qwen3-0.6B Q8_0 79.7 / 90.8 / 102.8
  tok/s, Qwen3-4B Q4_K_M 28.1 / 40.8 / 38.7 (llama.cpp CPU, 10 threads: 128 / 35.6).
  Prefill's GEMMs stay on rayon, every core.
- `RUSTLLAMA_CPU_ATTN_TILED=0` — CPU GQA attention back on the per-head flash kernels
  (default where head_dim % 32 == 0: `attn_tiled.rs` — the KV group's query rows share each
  64-key tile, two rows a pass, scores / softmax / P·V in registers; decode splits the window
  across threads; AVX2 + NEON; within 1e-5 of the scalar reference).
- (No env var) **Host RoPE cos/sin cache + row-parallel prefill stages.** The host RoPE
  (`LlamaModel::rope_rotate_inplace`, every CPU forward) rotates by a per-position
  `(cos, sin)` slab from `RopeCsCache` — filled 256 positions at a time on first use, kept
  for the model's life, the per-call kernels' exact expressions (bit-identical; another
  head_dim, theta / scaling branch or a position past 2^18 falls back) — instead of
  `head_dim/2` `powf` + `sin` + `cos` on every call, two calls a layer per token. The
  batched prefills' per-token stages (norms, bias + q/k head norm + RoPE, SwiGLU, residual
  adds — `prefill_rows_*` in `llama_arch.rs`) fan out across the rayon pool from 8 rows;
  they ran on one core between GEMMs that use them all.
- `RUSTLLAMA_SYCL_BLOCK_CHAIN=0` — sync the host once per layer in the SYCL decode block
  again (default: consecutive DENSE layers CHAIN — each block is only submitted, the
  residual stays in the block's slab for the next layer (`hidden_on_sycl` in the forward),
  each layer's K / V row stays in its per-layer slot, and `accel::sycl_decode_chain_drain`
  — after the layer loop, before a layer the chain cannot take, or in
  `DecodeKvDrainGuard` on an early exit — waits ONCE and writes the residual and every
  chained layer's host K/V row). The per-layer `q.wait()` + host round trip left the Iris
  Xe idle ~13 of ~42 ms a token. `doctor --sycl-parity`'s block probe checks two chained
  layers bit-identical to two unchained ones (`chain_exact`). Qwen3-0.6B Q8_0 decode on an
  Iris Xe: 24.7 -> 29.4 tok/s. The block's verdict (`attn:dev_resident_block_sycl`) is
  PERF-gated by `tune --dev-attn` and build-stamped: after a rebuild run it (and
  `--validate-kernels`) before benching, or the block is off.
- `RUSTLLAMA_SYCL_DECODE_WAVE_FIT=0` — keep the SYCL decode attention's split count (the
  f16-mirror flash decode of the decode block, split-KV per 16 positions, up to 64). Default:
  wave-fitted as CUDA's (`rsl_fd_wave_fit`: the count c <= it minimizing ceil(n_heads c /
  slots) / c, slots = EUs x hardware threads an EU, `rsl_dev_sg_slots`) — an Iris Xe has 672,
  so 16 heads x 64 splits was 1.52 waves and the fit takes 42. Both decode kernels (the tiled
  and the per-head one) read a lane's slice of a K / V row as 32-bit words in 16-byte loads
  where the mirrors are 16-byte aligned (`RslFdRow`; one load message a row at head_dim 128,
  where 2-byte loads were 8, each a 16-lane gather touching 4 cache lines for 32 bytes — the
  attention ran ~13 GB/s at depth), and request a step's V rows with its K rows (they do not
  depend on the scores; not at width 256, whose rows would not fit the registers). Same bits.
  Qwen3-0.6B Q8_0 decode on the Iris Xe at depth 512 / 2048 / 8192: 28.5 / 18.9 / 10.0 ->
  28-33 / 20.5-24.5 / 12.2-15.5 tok/s (llama.cpp SYCL 21.0-22.6 / 14.6-18.7 / 7.5-8.6; the
  laptop throttles, two interleaved rounds). The fit itself measured inside that noise here.
- `RUSTLLAMA_SYCL_UNIFIED_KV=0|1` — keep a separate device K/V mirror on a unified-memory SYCL
  GPU / use the host K/V as the mirror on any SYCL device (default: on where the SYCL GPU
  shares the host's memory — `unified_memory_gpu_active`, no CUDA or Metal device active). An
  iGPU's "device" mirror is the same LPDDR as the host K/V cache, so an f16 cache held every
  K/V row twice and the blocks copied each between them. Here the f16 `KvCache` slabs are
  allocated in shared USM (`KvBuf::Usm`, unzeroed: every reader is bounded by `seq_len`) and
  handed to the SYCL decode / prefill blocks as `HostKvRows::Dev16`: they attend over them
  directly — nothing seeded, the valid length the position, no host write-back (the prefill
  block runs with `HostKvPtr::None`, the chain drain skips them). The context's own f16
  mirrors are allocated only when a path still needs them (`UsmAttnContext::
  ensure_kv_mirrors`: the per-op decode, a non-unified block). Greedy text identical unified
  / mirror / host prefill. Qwen3-0.6B Q8_0 at ctx 8448, pp8192 (with the zero-copy weights
  under `RUSTLLAMA_ZEROCOPY_WEIGHTS`): peak private 3479 -> 1946 MB, working set 3050 -> 2472,
  GPU shared 1456 -> 1432 (llama.cpp SYCL 2823 / 3341 / 2318); prefill at depth 2048
  5.1-5.3 -> 4.3-4.5 s (the block no longer copies the chunk's rows down); decode unchanged.
- `RUSTLLAMA_SYCL_MMVQ_ROWS=1|2|4` (rows a work-group, default 2) /
  `RUSTLLAMA_SYCL_MMVQ_NW=1|2|4` (sub-groups a work-group; default 4 for rows of >= 32
  sub-group passes, else 2 — the fixed 4 spent short rows on the barrier + combine) — the
  SYCL MMVQ decode matvecs (Q4_K / Q8_0 / Q6_K). The sixteen other block formats (Q4_0 /
  Q4_1 / Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / Q5_K / Q3_K / Q2_K / IQ3_S / IQ3_XXS / IQ2_XXS / IQ2_XS
  / IQ2_S / IQ1_S / IQ1_M, block codes 3..18) and the GGUF layouts run as stored (type-39
  MXFP4 19, type-40 NVFP4 20, type-42 Q2_0 21: E2M1 codes through the doubled codebook from
  the sub-group, the E8M0 / E4M3 scale halved — the CUDA forms' arithmetic) run one
  generic sub-group matvec (`RslMmvqGen<lane>`): each format's lane decodes its 8 codes a
  step with WORD-WIDE masks (a u32 of nibbles, `rsl_u8x4_f`, not a byte loop) into floats
  plus 1, 2 or 4 scale groups' (scale, offset) pairs, and the dot is Σ_g sc_g·Σ q·a +
  mo_g·S_g with each group's activation sum S_g computed ONCE as the activation is loaded
  (the offset / minimum terms cost one FMA a group, not one a weight). K-quant 6-bit
  scales / mins unpack two at a time from three words (`rsl_kq_scale_min2`). IQ4_XS's and
  IQ4_NL's codebook comes through the sub-group (lane i holds entry i, each code a
  `select_from_group`) — indexing a constant array was a gather load per code; the int8
  GEMM's IQ4 words take it the same way. A shuffle needs the sub-group CONVERGED, so the
  matvec's block loop (`rsl_mmvq_blocks`) runs whole passes for these lanes, a lane past
  the row's last block adding 0. IQ3_S's lane takes half a 32-group: its qs
  bytes one 2-byte-aligned word, its 16 sign bits one halfword, each grid word's signs
  applied as int8 by `rsl_iq3s_sword` — a negative odd magnitude is the byte XOR 0xFE, the
  four sign bits spread to each byte's bit 0 by one multiply, times 0xFE (no carries); the
  same word feeds its int8 GEMM form (`RslW8IQ3S`). The six 2- / 3- / 1-bit IQ formats share
  ONE decode (`RslIqIQ*::oct`: an 8-weight entry as int8 bytes, the signs applied by a mask
  XOR + add — `KSIGN_MASK` COMPUTED, `rsl_ksign_mask`: the eighth sign is the parity of the
  seven, so a popcount and the spread, not a gather from a 1 KB table, each lane a different
  line — IQ2_S's raw sign byte spread by two multiplies — IQ1's `8g ± 1`
  from `IQ1S_NIB` by a multiply-add + XOR; `dl` the half's scale in those units) behind the
  matvec lanes, the tiled GEMM's `deq8` and the int8 GEMM's words (`RslDeqIQ` / `RslW8IQ`);
  they ran a work-item a row (and a row and token in prefill) before. Qwen3-0.6B IQ3_M on the Iris Xe (it ran
  the host path before): pp128 5795 -> 226-325 ms, pp512 20965 -> ~1150 ms, decode at
  depth 16 7.5 -> 14-23 tok/s (llama.cpp SYCL 309-491 ms, 1069-1235 ms, 13.2-13.4); with the
  computed masks and the sub-group codebook (its IQ4_XS tensors), another session, two
  interleaved rounds: pp512 670-679 ms (llama.cpp 754-767), decode 26.7-27.3 (17-20); IQ4_XS
  606-780 ms (803-827), 33-37 tok/s (18-22). IQ3_XXS's lane still gathers four grid words a
  16 weights (1.7x IQ2_XXS's matvec time). Graded per
  format by `matvec:<fmt>` (decode block) / `matvecb:<fmt>` (prefill block);
  fail-closed per format. Iris Xe, Qwen3-0.6B decode at depth 16 vs llama.cpp SYCL
  (interleaved rounds): Q8_0 33-37 / 27-28, Q4_K_M 43-49 / 32, Q3_K 45.5 / 32, Q2_K 46 /
  32, IQ4_XS 37-40 / 18. The decode block runs a one-format q/k/v
  as ONE stacked launch (`rsl_mmvq_run3`, the same bits as three), the FFN down
  projection adds straight into the residual (no add pass), and
  `RUSTLLAMA_SYCL_QKV_POST=0` puts the q/k/v bias + head norm + RoPE + mirror writes back
  on up to nine launches (default: one, a work-group per head row).
  `RUSTLLAMA_SYCL_MMVQ_SWIGLU=0` — the decode gate / up pair, then a silu·up launch again
  (default: the pair stores `silu(gate) * up` straight from its sums).
  Every block format (codes 0..21) goes through ONE pair of entry points — `rsl_block_mv_usm`
  / `rsl_block_mm_usm` (a format code; flags accumulate / GLU / W8A8 / wait; returns 0 where
  declined), `sk::block_mv_usm_raw` / `block_mm_usm_raw` — where each format had three or four
  FFIs of its own (~3.5K lines of C++, the .def, the Rust wrappers). The codes are
  `rustllama_kernels_common::BlockFmt` (re-exported as `sk::BlockFmt`), the CUDA and Metal
  ones' source too. The per-op paths (single-row, fused gate/up, batched — what a forward
  outside the blocks runs) read ONE dtype table (`packed_matvec_kind`) and take codes 19..21
  only where their `matvec:` / `matvecb:` verdict passed (no USM copy otherwise; the CPU
  reads them in place). `tune`'s LWS sweep keeps only PTQ1_0's packed kernel: the block formats
  run fixed-geometry MMVQ launches that never read a local size.
- `RUSTLLAMA_SYCL_W8A8_DECODE=0|1` — the SYCL decode matvecs on f32 activations again / force
  int8 for every format (default, PER FORMAT: the `matvec:w8a8_sycl:<fmt>` verdict — LOSSY,
  graded vs the fair W8A8 reference, one matrix and the gate / up pair, AND >= 3% faster summed
  over five decode shapes, a 4B model's K = 4096 and a 0.6B's K = 1024 / 3072, with none > 2%
  slower). The input is quantized once a launch into 48-byte RECORDS a 32-group (the codes,
  the scale, the two 16-halves' code sums; `rsl_quant_rec_nowait`) and the format's int8 words
  — the prefill GEMM's `RslW8*` — are dp4a'd in the MMVQ layout (`RslMmvqW8`: a lane 16
  weights, one 16-byte record load). The decode block's flags carry the codes in bits 8..26
  (`DecodeBlockExtras::w8a8_codes`, `accel::sycl_decode_w8a8_codes`); the hybrid forward's
  single-row projections take them too. Iris Xe, 4096x4096 + 1024x4096, f32 -> int8 ms: Q2_K
  0.31 -> 0.20, IQ1_S 0.74 -> 0.50, IQ2_S 0.82 -> 0.58, IQ2_XXS 0.96 -> 0.74, IQ3_S 1.16 ->
  0.98 — the formats whose f32 lanes are decode-bound; it loses where the f32 lanes already
  stream at the memory's rate (Q4_0 0.20 -> 0.26, Q8_0, Q4_K, Q6_K). In-model, Qwen3-0.6B at
  depth 16: Q2_K +10-20%; Q5_K, 3% faster over the two K = 4096 shapes alone, decoded 8-23%
  SLOWER (hence the small-K shapes).
- `RUSTLLAMA_SYCL_PREFILL_BLOCK=0|1` — the SYCL device-resident PREFILL block
  (`rsl_prefill_block_usm`, `accel::try_prefill_block_sycl_f32`: one DENSE layer over the
  chunk on the in-order queue — GEMMs, batched qkv post writing the f16 K/V mirror, flash
  prefill over the mirror, one wait; the residual stays on the device between layers; F32
  KV; Q4_K / Q8_0 / Q6_K weights plus the sixteen generic block formats, each where its
  `matvecb:<fmt>` verdict passed) off / forced. Default: its parity verdict
  (`attn:dev_prefill_block_sycl`, `tune --validate-kernels`) AND its perf verdict
  (`prefill:dev_resident_block_sycl`, `tune --dev-prefill`, build-stamped — re-run both
  after a rebuild). Its flash prefill is a work-group of 16 sub-groups of ONE kv head (G
  heads x 16/G positions) staging each 16-key K/V tile once in SLM.
  `RUSTLLAMA_SYCL_W8A8=0|1` — the block's GEMMs on f32 activations again / force int8
  for every format (default, PER FORMAT: Q4_K / Q8_0 / Q6_K from the
  `attn:dev_prefill_block_w8a8_sycl` verdict — LOSSY, the layer graded vs the f32 path
  fed the same int8-round-tripped activations, AND faster — and each of the sixteen generic
  formats from its own `gemm:w8a8_sycl:<fmt>` verdict, the GEMM vs the fair W8A8
  reference AND faster than its f32 tiled GEMM; `sycl_prefill_w8a8_codes`, bit c = block
  code c, passed to C++ in flag bits 8..26). The host-batched dispatch (every per-layer
  `SeqModel` forward's and pipeline stage's prefill projections) runs the same int8 GEMM
  where the format's bit is set (`rsl_batched_gemm_w8a8_usm`, its own activation scratch on
  the stream) — it had only the f32 tiled half. Every format has an int8 form
  (`RslW8*`: a word of four int8 codes + per-32 or per-16 scales and offsets; Q2_K's
  per-16 minimums take per-16 activation sums the staging computes in-kernel, `MIN16`,
  one dp4a against 0x01010101 + two sub-group XOR shuffles; Q3_K / Q2_K take each 16's
  scale INTO the int8 codes as the CUDA raw-block GEMMs do — Q2_K sc·q <= 45, Q3_K the
  negated 6-bit scale times q − 4 by one multiply-add on the packed word — so no per-16
  fold sits in the dot loop: Q2_K's kernel had spilled 1280 bytes a thread and its
  k / v / o / down GEMMs ran 44% slower than Q3_K's, in-model pp512 ~1260 -> ~990 ms;
  `-DRSL_W8_ABSORB=0` the per-16 fold): activations
  quantized per 32 (`rsl_quant_act_q8_nowait`, a K-quant min term from the same codes),
  weights' int8 codes staged in SLM, `dp4a` dots through IGC's `__builtin_IB_dp4a_ss`
  (`sycl::ext::oneapi::dot_acc` is NOT lowered to dp4a: 568 vs 934 G dots/s). Qwen3-0.6B
  Q8_0 on an Iris Xe vs llama.cpp SYCL: pp512 1530 (host path) -> 1126 (block) -> ~500 ms
  (W8A8) (llama.cpp 763), pp128 424 -> 304 -> 149 (193).
  **GOTCHA (IGC, oneAPI 2026.0):** a constant zero-VECTOR store into SLM
  (`tile[c] = sycl::vec<uint16_t, 8>(0)`) in ANY kernel made every SLM kernel of
  `rsl_kernels.cpp` 4-6x slower, even ones that never ran it (the flash prefill was 19 ms
  a layer, 1.8 in a microbench). A select (`in ? v : U(0)`) and constant tables are fine.
  If a kernel is slower in the module than alone, compile it into a microbench WITH its
  module neighbours and bisect.
  **GOTCHA (IGC, same module effect):** a table passed BY VALUE as a kernel argument and
  indexed by a runtime value (the MoE FFN's per-expert weight pointers, `t.g[e]`) goes to
  private memory, and with those kernels in the module the prefill block ran ~2x slower
  in-model (Qwen3-0.6B Q8_0 pp512 ~575 -> ~1420 ms), though every probe-level kernel
  timing was unchanged. Such a table lives in USM and the kernel reads it through a pointer
  (`RslMoeTab` in `moe_tab`): back to 564-627 ms. After adding kernels to
  `rsl_kernels.cpp`, re-bench the prefill block in-model, not just the new probe.
- `RUSTLLAMA_SYCL_MOE_FFN=0|1` — a MoE layer's decode FFN on the host again / forced onto
  the SYCL device (default: the `moe:dev_ffn_sycl` verdict, `tune --validate-kernels`;
  fail-closed). Where the SYCL decode block ran the layer's attention, `rsl_moe_ffn_usm`
  runs the routed experts as TWO launches — every picked expert's gate / up as one
  MMVQ launch storing `silu(gate) * up` (`rsl_moe_gu_submit`, work-groups expert-major),
  then every expert's down summing `w_e · dot` straight into the block's residual slab
  (`rsl_moe_down_submit`) — and the shared expert as a second call over the same staged
  input; the router stays on the host (`moe::try_moe_ffn_sycl_decode`, the picks feed the
  usage sidecar as before), and the residual stays CHAINED on the device for the next
  layer. Every MMVQ format pair the decode block takes; up to 16 picked experts. Graded
  vs the CPU reference over four format pairs, top-4 and top-1, with a shared expert
  (`probe_moe_ffn_sycl`). Granite 3.1 3B-A800M Q4_K_M on the Iris Xe: decode 6.4-7.4 ->
  21-27 tok/s (llama.cpp SYCL tg64 18.1-19.4; at depth 512 17.5-21.9 vs 11.9).
- `RUSTLLAMA_SYCL_MOE_PREFILL=0|1` — a MoE layer's PREFILL FFN as host-batched per-expert
  GEMMs again / forced onto the SYCL device (default: the `moe:dev_prefill_sycl` verdict
  AND the prefill block's own gate; fail-closed). The SYCL twin of the CUDA grouped MoE
  prefill: the prefill block runs the layer's attention ALONE (flags bit 3, `d_ff = 0`; the
  residual stays on the device and the post-attention norm is left in the slab), the host
  reads that normed chunk (`rsl_prefill_block_fetch_ffn_in`), routes it and sorts the rows
  by expert (`moe::route_chunk` / `sort_chunk_by_expert`, the CUDA path's helpers), and ONE
  call (`rsl_moe_prefill_usm`, `moe::moe_ffn_chunk_sycl`) queues the rest with no wait:
  gather by the permutation, one activation quantization, each expert's gate / up and
  down GEMM over its rows (the prefill block's f32 or int8 GEMMs, per format by
  `sycl_prefill_w8a8_codes`), one SiLU, the shared expert (sigmoid-gated or plain), and one
  combine adding `Σ w · down` into the residual — the next layer's block chains on it. The
  host-batched form had synced ~120 times a layer. One format for the experts' gate / up
  and one for their downs. Graded vs the CPU reference over four format pairs, 24 / 40
  tokens, f32 and int8 (`probe_moe_prefill_sycl`). Granite 3.1 3B-A800M Q4_K_M on the Iris
  Xe, two interleaved rounds: pp512 5.7-6.0 s (host GEMMs) -> 2.23-2.67 s (llama.cpp SYCL
  2.69-2.76 s), pp128 1.14-1.21 s (1.29-1.34 s); teacher-forced top-1 vs llama.cpp
  unchanged (108 / 110, 58 / 58, 43 / 44).
- `RUSTLLAMA_MLX_MOE_FFN=0|1` / `RUSTLLAMA_MLX_MOE_PREFILL=0|1` — the Metal twins of the two
  SYCL MoE paths above, off / forced (default: the `moe:dev_ffn_mlx` / `moe:dev_prefill_mlx`
  verdicts, `doctor --metal-parity` / `tune --validate-kernels`, and the Metal decode /
  prefill block's own gate; fail-closed). DECODE: the decode block runs the layer's
  attention alone, the host routes the returned FFN input, and `rsl_mlx_moe_ffn_f32` encodes
  every picked expert's gate / up, SiLU · up and down, the shared expert, and one weighted
  combine into the residual as ONE encode that opens a decode chain the next layer's block
  continues (`accel::try_moe_ffn_mlx`). It had run three matvecs per expert, each its own
  command buffer and wait. PREFILL: the prefill block takes `d_ff = 0` (attention alone,
  the post-attention norm left in the slab, `rsl_mlx_prefill_block_fetch_ffn_in`), and
  `rsl_mlx_moe_prefill_f32` runs, as one command buffer, the gather by the sort's
  permutation, each expert's gate / up and down GEMM over its rows (the fast simdgroup
  GEMMs where their bit is on), the shared expert, and the combine into the resident
  residual. ONE driver serves both backends (`moe::moe_ffn_chunk_dev` / `moe_chunk_dev_ready`
  and `try_moe_ffn_dev_decode`, over `accel::DevMoe`): the routing and the sort are the
  shared `route_chunk` / `sort_chunk_by_expert` (`route_chunk` routes a chunk's tokens across
  the rayon pool, 16 a task, and collects the picks in token order — the same assignments and
  usage counts; on one core it was ~1.2 ms of idle GPU a 512-token Granite layer). GROUPED
  (`RUSTLLAMA_MLX_MOE_GROUPED=0` = a launch per expert and matrix): where the routed experts
  are stacked in one GGUF mapping (`mk::MoeStacked`, bound no-copy) and both GEMMs' fast
  kernels are on, each expert's sorted rows are padded to a multiple of 8 (a pad row a copy of
  a real one, its output never read; `perm` / `combine` re-expressed in the padded layout) and
  cut into whole 64 x 8NJ tiles — its 64-token tiles and one of the rest's width
  (`rsl_gemmv_body<F, NJ>`, the 64-token kernel's body with NJ token fragments a simdgroup:
  NJ 4 ran as fast as 8, 3 / 5..7 at 2.6-2.9 TFLOPS) — so every expert's gate and up are one
  launch per tile width (`rsl_mlxf_gemmg<NJ>_*`, reading the UNSORTED input's rows through the
  padded perm: no gather pass), the downs likewise (`rsl_mlxf_gemmgs<NJ>_*`). The per-expert
  launches had been 8-16 threadgroups each (0.4-0.8 TFLOPS) and cut a ~100-row expert as 64 +
  32 + 32 rows, the tails on the 32-token kernel with most rows masked. Bit-identical to the
  per-expert launches (`grouped_exact`; with the bf16 tiles of `RUSTLLAMA_MLX_GEMM_BF16` too —
  the whole 64-row tiles on them in both, the tails f32). LOST: the down GEMM applying SiLU · up as it staged
  its input (no activation pass) — each 64-row output tile re-reads that input, 24 times at
  d_model 1536, and U doubled those reads (3.0 -> 3.5 ms a layer). The MoE command buffer is
  committed and NOT waited (`pf_pending`, settled by the next block's own wait or a fetch —
  where a GPU failure surfaces; `RUSTLLAMA_MLX_MOE_NOWAIT=0` waits). `RSL_MLX_PROF=12` splits
  it into gate+up / act+down / combine. Graded vs the CPU reference over five format pairs
  (`probe_moe_ffn_mlx` / `probe_moe_prefill_mlx`: top-4 / top-1 with a shared expert, and 24
  / 100 / 300 / 40 rows, on the base and fast kernels, each grouped and per expert). Granite
  3.1 3B-A800M Q4_K_M on an M4: decode at depth 512 7.3 -> 56.3 tok/s (llama.cpp 122.8),
  pp512 1662 -> 518 -> 482 -> 384 ms (llama.cpp 330 ms, 1551 tok/s; a layer's GPU time:
  attention block 2.9 ms, experts 9.2 -> 8.2 — gate+up 5.0, act+down 2.9, combine 0.3);
  greedy text the same grouped / per expert and device / host (`RUSTLLAMA_MLX_MOE_PREFILL=0`)
  under a fresh tuner cache. GOTCHA (measuring): `model bench` has no warmup run and the M4's
  first runs after a load ran 25-70% slower, decode too — use `--repeats 6` and read the steady
  runs. GOTCHA (comparing builds): binary-relative state means another checkout's binary runs
  with ITS OWN tuner cache — a model's banked winners (K/V type, drafter) change the host
  path's text at a near-tie; compare builds under the same (or a fresh) cache.
  `RUSTLLAMA_MLX_MOE_ROUTE=0|1` — the decode ROUTER on the device, off / forced (default: the
  `moe:dev_route_mlx` verdict; fail-closed). The host-routed decode above had one host round
  trip a layer: the attention block was committed and waited on before the host could route.
  Here the attention-only block CHAINS (`mk::decode_block_next_moe` before it: the FFN input
  stays in its slab) and `rsl_mlx_moe_ffn_routed_f32` encodes into the same open chain: the
  router's logits spread over the GPU (`rsl_mlx_moe_route_wide_logits_kernel`: a simdgroup a
  router row, f32 / f16, float4 loads), then the picks at one token through the prefill
  router's `rsl_mlx_moe_route_pick_rows_kernel` (softmax or sigmoid, top-k by score + selection
  bias with ties to the lower index, renormalized and scaled — the CPU router's semantics, and
  the shared expert's sigmoid gate). It had been ONE threadgroup (`rsl_mlx_moe_route_kernel`,
  `RUSTLLAMA_MLX_MOE_ROUTE_WIDE=0`) reading the whole router — Granite's 40 x 1536 f32, 245 KB
  a layer — on one GPU core: ~18 us a layer (timed by running it twice: 121.0 -> 113.0 tok/s).
  Granite decode at depth 8, f16 K/V: 121.0 -> 130.8 tok/s (llama.cpp 127.6). Then every picked
  expert's gate and up as ONE expert-indexed dispatch each (the fast matvecs' `NAME_id` forms in
  `rsl_mlx_fast.metal`, `RSL_MLXF_MV_PAIR`: threadgroup row y = the pick, its expert read off
  the ids buffer; every expert of a stacked tensor at one stride), one SiLU / GeGLU pass, the
  downs as one dispatch, the shared expert beside them, and the combine into the chain's
  residual — no host sync until the token's drain. Taken only where the stacked experts lie at
  a uniform stride inside ONE GGUF mapping (`mlx_stacked_span`, bound no-copy through
  `MlxMatvecCache::mapped_device_ptr`) and nothing needs the picks on the host
  (`accel::moe_host_picks_needed`: the tier's usage learning, the expert cache, router debug;
  not with group-limited top-k, expert parallelism or spill); a decline after the block has
  chained drains it, reads the FFN input back (`rsl_mlx_decode_block_fetch_ffn_in`) and runs
  the host-routed path. Graded by `probe_moe_route_mlx` (four format pairs x softmax top-8 +
  gated shared / sigmoid + bias x 2.5 top-6 + shared / unnormalized top-4, base and fast
  kernels, residual vs the CPU reference; the decline's fetch bit-exact; and each case again
  through the in-chain LM head after the routed layer, `decode_chain_head`). Granite 3.1
  3B-A800M on the M4, decode at depth 512: 59.0 -> 99.1 tok/s, then 122.0-122.4 with the wide
  router and the f16 K/V split rule (llama.cpp tg64 @ d512 122.2), greedy text identical
  device- vs host-routed. The device routers (decode and prefill) take the router / shared gate
  as f32 rows, f16 rows or ANY block format (`MoeRoutedDev::{router_code, shared_gate_code}`):
  a block format's logits come from its format's matvec / GEMM on f32 activations, in a split
  layout the pick kernel reads (`RslMoeRoute::lg_split`). MLX directories quantize the router
  (Qwen1.5-MoE: MA4), and every such layer had been routed on the host: pp512 938-945 -> 764
  ms, decode 45.3 -> 64.3 tok/s (mlx-lm 750.7 / 67.9). The HOST routers (`route_topk`, the
  shared gates, the chunk router) run `matvec_tensor_f32_act` — never the CPU's W8A8 kernels:
  the logits make a discrete choice, and under int8 activations an MA4 router's near-tie picks
  moved the teacher-forced mean |Δ| vs mlx-lm 8x (0.0168 vs 0.0020). TRIED AND REMOVED (each one launch and one barrier a layer
  less, Granite decode at depth 8): the experts' gate, up and SiLU · up as ONE expert-indexed
  dispatch (each simdgroup its rows of both, then the product) — 117.7 -> 115.4 tok/s, gate
  and up no longer side by side, the dense blocks' finding again; the expert combine left
  PENDING for the next layer's first norm to add, as a dense layer's FFN output is — within
  the noise. Barrier count is not what bounds this decode.
  `RUSTLLAMA_MLX_MOE_PREFILL_ROUTE=0|1` — the PREFILL's router and sort on the device, off /
  forced (default: the `moe:dev_prefill_route_mlx` verdict and the device MoE prefill's own
  gate; fail-closed; the decode router's conditions — no host picks, plain top-k — and not
  under the no-shared-expert debug knob). The host-routed prefill read the attention-only
  block's FFN input back (a wait for the attention), routed and sorted the chunk on the CPU and
  copied the tables in, the GPU idle, every layer. `rsl_mlx_moe_prefill_routed_f32` runs it all
  as GPU kernels: the router logits (`rsl_mlx_moe_route_logits_kernel`: 8 tokens a
  threadgroup, their rows staged 256 columns at a time, each router row read once for the 8),
  the picks (`rsl_mlx_moe_route_pick_rows_kernel`, a simdgroup a token through
  `rsl_route_pick` — the decode router's selection code, shared), the sort's plan (one
  threadgroup: counts, padded starts, the tile records of each width in a fixed region, the
  INDIRECT dispatch arguments) and scatter (a simdgroup an expert, its picks in order by
  prefix sums, its pads a copy of its last row), then the grouped GEMMs as
  `dispatchThreadgroupsWithIndirectBuffer` — the grid read off the GPU's own table — the
  shared expert, the activation and the combine. No host write, so no wait: the command buffer
  is deferred like the chained prefill blocks'. Graded by `probe_moe_prefill_route_mlx` (40
  experts, softmax / sigmoid + bias / unnormalized, f16 routers, 24 / 100 / 300 tokens; vs an
  f64 CPU routing, near-ties left out; with and without the FFN input read back first,
  bit-identical). Granite 3.1 3B-A800M on the M4, pp512 385 -> 349 ms (llama.cpp 330); greedy
  text the same on and off, a 647-token prompt included.
- `RUSTLLAMA_MLX_NOCOPY=0` — copy every weight into a Metal buffer of its own again (default:
  a weight inside a GGUF mapping is WRAPPED, `newBufferWithBytesNoCopy` over the page-aligned
  span of the mapping that holds it — `rsl_mlx_wrap_host`, `rustllama_gguf::mapping_containing`
  — so the GPU reads the file pages the host already maps: no second, private copy of the
  model). The registry resolves a pointer into any wrapped span, overlapping spans included.
  Peak footprint at ctx 4096 (`/usr/bin/time -l`, M4), copy -> wrapped: Qwen3-4B Q4_K_M 3978 ->
  1601 MiB, Qwen3-0.6B Q8_0 1859 -> 1254, Granite 3.1 3B-A800M 2663 -> 815; same speed. Most of
  what remained over llama.cpp's (229 / 204 / 152 — which leave out its no-copy K/V buffer, see
  the GOTCHA below) was the f32 K/V mirrors beside the host K/V: `RUSTLLAMA_MLX_UNIFIED_KV`.
- `RUSTLLAMA_MLX_UNIFIED_KV=0` — keep the Metal blocks' own f32 K/V mirrors beside the host K/V
  cache (default on Apple: the host cache's f32 / f16 slabs are anonymous pages a no-copy Metal
  buffer wraps — `rsl_mlx_host_alloc`, `MlxHostBuf`, `KvBuf::Mlx` — and the decode and prefill
  blocks attend over them IN PLACE, `HostKvRows::Dev32` / `Dev16` under `mlx_unified_kv`:
  nothing seeded, no mirror, no row written back; SYCL's unified K/V on an iGPU is the same
  idea). The kernels that touch K/V are templated on its element type (`act` bit 2 = f16
  slabs: the K/V write, the qkv post, the split / one-pass flash decode, the tiled / per-row
  flash prefill), so `kv_dtype = "f16"` attends over f16 rows on the GPU — it had been widened
  into an f32 mirror. `doctor --metal-parity`'s block probes run every case over f16 mirrors
  too, the reference attending over the f16-rounded cache. Qwen3-4B Q4_K_M at ctx 1024 after a
  574-token request (the server, `footprint --vmObjectDirty`): f32 + mirror 687 MiB, f16 +
  mirror 607, unified f32 524, unified f16 376 (llama.cpp, f16 K/V: 383); pp512 / decode the
  same (~1.66 s, 34-35 tok/s); greedy text identical across all four (and for Llama-3.2-3B,
  Granite 3.1 3B-A800M, Qwen3-0.6B). The tuner's K/V stage now banks f16 there by itself
  (Qwen3-4B quick grid: f16 35.6 vs f32 35.4 tok/s, both 100% top-1; q8_0 / q4_0 39% / 59% and
  ~10 tok/s on the host attention path) — llama.cpp's default. **GOTCHA (measuring):**
  pages a no-copy Metal buffer wraps are not in `phys_footprint` (`/usr/bin/time -l`'s "peak
  memory footprint", `footprint`'s default) — the unified K/V and llama.cpp's own K/V both
  vanish from it (f16 and f32 read the same 287 MiB). Use `footprint --vmObjectDirty <pid>`:
  Metal wires such a buffer whole, so its full `max_ctx` size counts, as llama.cpp's does.
- `RUSTLLAMA_RESULT_CACHE_MB=<n>` — byte budget of each result cache (embeddings,
  reranker scores: exact, per loaded model, LRU; `rustllama-server/src/result_cache.rs`);
  `0` disables. Config: `[server].result_cache_mb` (default 32); env wins.
- `RUSTLLAMA_PREFIX_CACHE_MB=<n>` — byte budget of each engine's cross-request prefix
  (KV snapshot) pool; `0` = uncapped. Default: an eighth of the RAM free at first
  use, clamped to 256 MiB ..= 4 GiB (a snapshot is ~295 KB per prompt token on a 4B
  model, so the entry count alone bounded nothing).
- `RUSTLLAMA_TENSOR_DEDUP=0` — give every loaded tensor its own copy. Default: a
  tensor byte-identical (same dtype + shape) to one already resident shares its
  host storage — heap or mapped — and so its device buffer (`rustllama_tensor::dedup`) — the same
  model under two names costs one model's RAM/VRAM. Whole tensors only: inside a
  quantized tensor there is nothing to share (measured ≤0.2%). The table's entries are
  weak, but a dead OWNED entry still pins its MEMORY (an `Arc<[u8]>`'s bytes live in the
  Arc's own allocation, freed only at weak count 0), so dead entries are swept every 64
  registrations and by `dedup_sweep` after each load and unload — Llama-3.2-3B's q / k
  sources, dropped after the RoPE reorder, had held ~190 MiB.
- `RUSTLLAMA_WEIGHT_ARENA=0` — one cudaMalloc per uploaded weight again. Default: a CUDA
  device's weights are carved (256-byte aligned) from ONE reserved address range whose
  physical pages are mapped as it grows — CUDA virtual memory management
  (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`) reached through cudart's driver
  entry-point query, so libcuda is never linked (`rsl_cuda_varena_*`; `WeightArena` in the
  matvec cache, released whole, after a device sync, when the cache clears for a reload).
  A cudaMalloc takes whole 2 MiB pages — a 2.05 MiB attn_v took 4: Qwen3-4B Q4_K_M's 253
  matrices wasted 185 MiB, Qwen3-0.6B Q8_0's 226, Llama-3.2-3B's 143, a MoE's per-expert
  copies far more (~1.5 GiB for Qwen1.5-MoE, simulated). Not under layer streaming (its
  evictions free single weights). Same speed, same bits. Peak VRAM at ctx 4096 vs
  llama.cpp, with the raw Q6_K / Q8_0 GEMMs above: Qwen3-4B Q4_K_M 3986 -> 3258 MiB
  (3230), Llama-3.2-3B 3224 -> 2654 (2634), Qwen3-0.6B Q8_0 2012 -> 1272 (1278). The CUDA
  prefill block's activation slab (`prefill_act`, one per chunk) lays the FFN's gate | act
  over the attention half's h_norm | q | k | v | attn_out, dead by then (hidden | o | h_norm2
  stay apart: `o` is the FFN add left pending into the next layer's norm) — Qwen3-4B 39936
  -> 27136 floats a token, 103 -> 70 MiB at a 677-token prompt (llama.cpp's compute buffer
  at its 512-token batch: 81): 3254 -> 3222 MiB after that request (llama.cpp 3230), same
  speed, parity probes bit-identical.
- `RUSTLLAMA_HEAP_TRIM=0` — leave freed heap pages resident (Linux glibc; default:
  `malloc_trim(0)` after a model load, after an unload, and once a server's requests have
  finished with none finishing in the next 2 s — `rustllama_engine::trim_host_heap`).
  glibc serves an allocation under its dynamic mmap threshold (up to 32 MiB) from the
  thread's arena and keeps the pages when it is freed: Qwen3-4B host anon idle after load
  225 -> 94 MB (llama.cpp 250), after two 677-token requests 624 -> 366 MB (llama.cpp 280
  peak — the rest is the host K/V cache and the prefix snapshot; llama.cpp keeps K/V in
  VRAM only).
- `RUSTLLAMA_HOST_KV_LAZY=0` — drain every token's K/V row into the host cache again
  (default: LAZY HOST K/V — the CUDA decode step graph and device-resident prefill block
  leave their rows in the device mirror they attend over, owed to the host slabs, where
  the host slab's element type is the mirror's: f16 KV with the f16 mirror, f32 with the
  f32 one; packed q8_0 / q4_0 slabs keep their drain). The CUDA cache keeps a per-slot
  record (`LazyKvSlot`: the slabs, and the first row the host lacks) and copies the rows
  down — the drain's exact bytes, just later — before anything else uses the slot: a bind
  to other slabs (another model / cache), a K/V epoch change or truncation cap, a mirror
  rebuild, a cache clear. Host-side, `KvCache.layers` is a `KvSlabs`
  (`llama_arch/kv_slabs.rs`, the slab vector private to it): `host()` / `host_ref()` for a
  host reader or writer (syncs, or asserts synced), `shape()` for layout questions,
  `device()` + `mark_device_owed()` for the lazy blocks (marked BEFORE the call — a block
  that fails part-way may have left rows); `reset` / `restore_prefix` / drop FORGET what
  the device holds for them, `truncate_to` drops owed rows past the kept prefix. A host
  page nothing writes is never made resident, and `reset` no longer clears rows of a slab
  a lazy block ran on (every reader is bounded by `seq_len`). The prefix pool takes the
  live sequence LAZILY too: `commit_snapshot` no longer copies every request's sequence
  into the pool; `prepare_prefix_reuse` stashes it (`stash_live`) only when a request is
  about to drop a tail of at least `PREFIX_REUSE_MIN_TOKENS` (a pool entry wins, a fresh
  start, a shorter LCP), and the K/V persistence sidecar stashes it before writing
  (hybrid turn ends are still pooled at once: their recurrent state is valid only there).
  Only the last request's PROMPT counts toward that tail (`last_commit`,
  `live_prompt_len`): a re-sent prompt drops just its old completion, which nothing asks
  for again — counting it stashed (and synced) the whole sequence on every retry. A
  prompt the chat path tokenizes in chunks (split at `<|`, `drive_generation`) matches the
  live sequence chunk by chunk: the pool / truncate step waits for the final match
  (`prepare_prefix_reuse_streamed` / `finish_deferred_reuse`), and the match only extends
  while nothing has diverged — truncating at the first chunk dropped device-owed rows that
  the next chunk's match then re-seeded from empty host slabs (a re-sent chat prompt
  decoded `


…`), and matching past a divergence reused K/V computed over a different
  context. Greedy
  text identical lazy vs eager over extend / edit / switch / pool restore / a second model
  taking the mirrors, f16 and f32 host K/V (Qwen3-4B + 0.6B, Llama-3.2-3B + Qwen3-4B).
  Host anon after two 677 + 128-token requests at ctx 4096, f16 KV, lazy vs eager:
  Qwen3-4B 147 vs 265 MB, Llama-3.2-3B 346 vs 438, Qwen3-0.6B 142 vs 233. Peak anon is now
  the model LOAD's transient (Qwen3-4B 274 MiB, llama.cpp 280; 0.6B 250, llama.cpp 265).
- `RUSTLLAMA_DISABLED_NPUS` — exclude specific NPUs by index (the NPU analog of
  `RUSTLLAMA_DISABLED_GPUS`); `RUSTLLAMA_NPU_ENABLED=0` sidelines all NPUs. NPUs
  are enumerated (Intel via OpenVINO, AMD via XRT; both dlopen'd, default-on) and
  folded into `system_fingerprint()` like GPUs. `[inference].disabled_npus` /
  `npu_enabled` are the config equivalents.
- `OPENVINO_DIR` / `INTEL_OPENVINO_DIR`, `XILINX_XRT` — **release-staging only**
  (not read at runtime): point the NPU-runtime bundling at an OpenVINO / XRT SDK
  (see Release builds). The shipped binary dlopen's the bundled libs, no env var.
- `RUSTLLAMA_IQ_GPU=1` — run IQ1_S imatrix weighting on the GPU during quantize.
- `RUSTLLAMA_PREFILL_KV_DRAIN_ASYNC=0` — step the CUDA device-resident prefill
  block's K/V host-cache drain back to the in-line copy at layer end (default: a
  helper thread + side stream drain it while the layer's remaining kernels run;
  chunks under 16 KB of staging stay in-line —
  `RUSTLLAMA_PREFILL_KV_DRAIN_MIN_BYTES` moves that floor).
- `RUSTLLAMA_PREFILL_KV_DRAIN_EVENT=0` — step that drain's hand-off back to two host
  syncs of the main stream per layer (default: the side stream waits on an event
  recorded after the staging kernels and the block only joins the helper at layer end,
  so the host never waits on the main stream inside the layer loop — GPU idle in an
  8-token prefill 3 ms -> 0.8 ms, 10.98 -> 10.40 ms).
- `RUSTLLAMA_PREFILL_KV_DRAIN_DEFER=0` — join that drain at its own layer's end again
  (default: it keeps running into the NEXT layer's block, which joins it just before
  submitting its own — so it overlaps that block's norm and q/k/v GEMMs too; the blocks
  alternate between two staging slots, the second allocated only once a drain is left
  running. The prefill forward's `DecodeKvDrainGuard` joins the last one; a re-seed of
  the slabs it writes, a mirror reset, a decode step and a failed block (redone on the
  host into the same slabs) join it first. Packed q8_0 / q4_0 slabs are still joined in
  the block: the job encodes through the slab's codec, which lives for the call only).
  `RUSTLLAMA_PREFILL_KV_DRAIN_PINNED=0` — let the drain copy straight into the pageable
  host slabs again (default: DMA into the helper's page-locked bounce buffer, then the
  helper copies each head's row into the slab, K's while V's DMA runs — a pageable D2H
  ran ~3 GB/s here, and issued from the helper thread it held up the main thread's
  launches: deferred without the bounce, pp2048 was 104 ms). Qwen3-0.6B Q8_0 on an RTX
  3070 Ti, both on vs both off: pp128 7.85 -> 5.65 ms, pp512 23.6 -> 18.4 (llama.cpp
  19.4), pp2048 71.6 -> 67.7 (77.8).
  `RUSTLLAMA_PREFILL_KV_DRAIN_THREADS=<n>` — the bounce-to-slab row copies' helper threads
  besides the drain worker (default 3, `CopyCrew`; 0 = the worker copies alone). A K or V
  half of 256 KB or more is cut by byte range across every head's row (any head count),
  the worker taking one slice; own threads, not rayon's (the drain is joined by a forward
  that may run on a rayon worker). One thread copied into pageable memory at ~5 GB/s on
  the 1.8 GHz Xeon: at 512 tokens of Qwen3-0.6B a layer's 2 MB drain outlasted the layer's
  kernels, and the next layer, which joins it before launching its attention half, left
  the GPU idle ~114 us a layer (nsys: 3.2 ms of an 18.9 ms prefill, our kernels 1.7 ms
  FASTER than llama.cpp's). 0 -> 3, with the prefill graphs: 0.6B pp512 18.3 -> 16.0 ms
  (llama.cpp 18.1-19.7), pp2048 75.5 -> 71.4 (77.1); Qwen3-4B (never drain-bound) unchanged.
- `RUSTLLAMA_PREFILL_LAST=0` — prefill the prompt minus its last token and run that token
  through a decode forward to get the first completion token (default: where the batched
  contiguous prefill applies it takes the whole prompt and the first token is sampled from
  its logits — one full weight pass less per request, ~6 ms off time-to-first-token for a
  4B model; `RequestStats.first_token_from_prefill` / `decode_forwards()` keep decode
  rates honest). `model bench`'s prefill figure then covers all N prompt tokens, as
  llama-bench's ppN does — AND that token's LM head, which llama-bench's ppN never runs (its
  prompt runs compute no logits; nsys: the 151936-row head appears once, in its warmup):
  ~0.57 ms of Qwen3-4B's prefill on an RTX 3070 Ti (Q6_K head). `model bench --no-head`
  skips it (zero logits; `accel::set_bench_prefill_no_head`, and in the forwards that serve
  prefill and decode through one entry — every `SeqModel`, the hybrid's device forwards —
  `accel::no_head_scope` / `head_skipped` for a forward of 2+ rows) — compare THAT with ppN.
- `RUSTLLAMA_MATVEC_CHUNKED_D2H=0` — run the large single-row CUDA matvec (the decode LM
  head, ~152K rows) as one kernel + one pageable download again (default: 4 row-chunk
  kernels, each chunk's 150 KB copied on the side stream into page-locked memory while
  the next computes, and into the logits while the GPU is still busy — the 600 KB
  download was ~140 us of a ~6.4 ms token; decode 156.6 -> 158.7 tok/s on Qwen3-4B).
- `RUSTLLAMA_DECODE_KV_GATHER=0` — step the CUDA decode step graph's per-token
  K/V host drain back to two strided copies per layer (default: one captured
  gather node + one D2H).
- `RUSTLLAMA_DECODE_FUSE_QKV_POST=0` — run the CUDA decode step's q / k head-norm + RoPE
  and the V mirror write as three launches again (default where both norms exist and the
  K write is folded: one `qkv_norm_rope_scatter_dpos` launch — q heads, k heads writing
  the f16 K mirror row, v rows into the V mirror; the same values). A model with NO head
  norms (Llama, Mistral, Qwen2) runs its twin, `qkv_rope_scatter_dpos`: q / k RoPE and both
  mirror rows in one launch where there were four (two RoPE, two scatters, ~1.1-1.4 us
  each); any q|k|v bias is still its own add before it. Llama-3.2-3B decode at depth 512
  201.2 -> 204.5 tok/s (llama.cpp 203.0), the same greedy text.
- `RUSTLLAMA_DECODE_KV_SCATTER_ASYNC=0` — scatter that drained K/V into the host caches
  in line again (default: f32 / f16 host slabs are written on the drain helper while the
  next pipeline stage and the LM head run — only `hidden` is copied before the step
  returns; the decode forward joins it as it returns, `DecodeKvDrainGuard`; packed q8_0 /
  q4_0 slabs stay in line). The drain went 76 -> 4.5 us a stage call; Qwen1.5-MoE 2-GPU
  decode 211.6 -> 213.8 tok/s, dense Qwen3-4B 156.0 -> 156.7.
- `RUSTLLAMA_Q80_MMVQ=0` — Q8_0 decode matvecs on the warp-per-row kernel (or the
  repacked decode kernel, `RUSTLLAMA_Q8_REPACK_DECODE`) again (default: the MMVQ layout
  straight off the 34-byte blocks — 4-warp blocks, `RUSTLLAMA_Q80_MMVQ_ROWS=1|2|4` rows
  a block, default 2, every count the same bits; each lane's 8 weights come as aligned
  words funnel-shifted past the blocks' 2-byte misalignment; q/k/v and gate/up each ONE
  multi-matrix launch, the FFN down folding the residual add — graded by
  `matvec:q8_0_mmvq_multi`: fused bit-identical to separate, `out += W·x` equal to
  matvec + add). Qwen3-0.6B Q8_0 decode 389 -> 553 tok/s (llama.cpp 440), at depth 512
  370 -> 515 (420).
- `RUSTLLAMA_Q5K_MMVQ=0` — Q5_K decode matvecs off the MMVQ kernel (default: the Q4_K
  MMVQ layout over the 176-byte super-blocks, each lane OR-ing its elements' fifth bits
  in from qh; `RUSTLLAMA_Q5K_MMVQ_ROWS=1|2|4` rows a block, default 2, the same bits; in
  the fused q/k/v and gate/up multi-matrix launches next to Q4_K / Q6_K, graded by
  `matvec:q5_k_mmvq_multi`). Qwen3-4B Q5_K_M decode 21.8 -> 144.9 tok/s (llama.cpp 142.6),
  140.2 at depth 512 (140.0).
- `RUSTLLAMA_GEMM_Q5K=0` — Q5_K prefill on the batched f32 matvec again (default on
  sm_80+: the Q4_K int8 tensor-core GEMMs instantiated for Q5_K — register-direct to 32
  tokens (`RUSTLLAMA_GEMM_Q5K_REG_MAX_N=<n>`; its 24-token chunks lost to the warp-specialized
  kernel at 40 / 48: 17.3 -> 14.6 ms, 18.0 -> 14.2), warp-specialized + stream-K past that,
  q/k/v and gate/up grouped with the SwiGLU
  epilogue — the fifth bits staged next to the nibbles and OR'd in as each MMA operand is
  built: 0..31, the same int8 dot and fold). LOSSY (int8 activations): verdict
  `gemm:q5_k_w8a8_tc`, graded vs the fair W8A8 reference across batch sizes AND faster than
  the matvec (2048x4096: 8 tokens 1.01 -> 0.027 ms, 512: ~58 -> 0.23 ms). In the
  register-direct kernel the qh pieces ride a super-block ahead in registers, except in
  the token-chunked forms (25..32 tokens), where they go straight into the warp's slab by
  cp.async (the 24-token-chunk form spilled 44 bytes, 12 with it; 32 tokens 13.5 -> 12.9
  ms) — everywhere else cp.async cost (8 tokens 8.8 -> 10.7). At one and two token fragments
  the producer lanes store the qh words TRANSPOSED (`RSL_Q5_QHT`, `rsl_q5t_pack`: a word per
  row, t4 and sub-block quad, byte b = the low word's bits 4p..4p+3 | the high word's) so a
  fifth bit is one shift + mask off a word the lane loads once a super-block (`rsl_q5t_bit4`),
  not a select of two words and a shift a pair; same bits (9728x2560 / 2560x9728 / 6144x2560 /
  2560x4096, us: 8 tokens 54.4 / 59.6 / 40.4 / 32.2 -> 53.1 / 58.0 / 36.0 / 31.6). Not at three
  fragments: at 255 registers every qh variant tried there spilled (56-80 bytes, 20 tokens 68.8
  -> 73.5-77.7 us). Qwen3-4B Q5_K_M vs llama.cpp (`--no-head`, ms): pp8 8.05 / 8.68, pp16 8.66
  / 9.58, pp32 11.51 / 13.23, pp33 13.02 / 13.94, pp40 13.07 / 14.30, pp48 13.30 / 15.31, pp128
  23.26 / 30.01, pp512 85.85 / 86.03. At 17..24 tokens Q5_K runs as a RAW-BLOCK format of the
  int8 register-direct GEMM instead (`RSL_W8_Q5K`: each lane decodes its octet of a 128-weight
  chunk's four sub-blocks into the warp's slab, folded as Q4_1's with the sub-block's -dmin * m
  times the activation sums; float order only; `RUSTLLAMA_GEMM_Q5K_RAW=0` = the Q4_K kernel's Q5
  form): 9728x2560 at 24 tokens 70.9 -> 67.6 us; pp20 10.92 -> 10.49 ms, pp24 11.21 -> 10.84
  (llama.cpp 9.83 / 9.98); with the later launch fusions and prefill graphs below, pp17 / pp20
  / pp24 9.38 / 9.69 / 10.13 ms (llama.cpp 10.05 / 9.81 / 9.97, its spread ±9%) — pp24 the last
  step behind: at three fragments either form is register-bound (67.6 us vs Q4_K's 52.1 for
  22% more bytes). At one / two fragments the raw form lost 10-30%.
- `RUSTLLAMA_QX_MMVQ=0` — the decode matvecs of the formats with no MMVQ kernel of their
  own (Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / Q3_K / Q2_K / IQ3_S) on the row-dot kernels
  again (default: one generic MMVQ family over the raw blocks, `RslGen<FMT>` — the Q4_K
  MMVQ layout, `RUSTLLAMA_QX_MMVQ_ROWS=1|2|4` rows a block, default 4, the same bits; warps
  a block by K, `rsl_gen_nw` — the count (2..8) whose passes over a row leave the fewest
  idle: 5 at K = 2560, whose 10 super-blocks took two passes of 4 warps, the second on one
  warp while three waited at the combine's barrier; `RUSTLLAMA_QX_MMVQ_NW=<n>` pins it; q/k/v
  and gate/up each one multi-matrix launch; graded per format by `matvec:gen_mmvq_multi`).
  A q/k/v whose v is Q4_K or Q5_K (IQ3_M, Q2_K, Q3_K_M, IQ4_XS models) is ONE launch too: the
  v segment runs the standalone Q4_K / Q5_K MMVQ body (2 rows a block) on 4 of the block's
  warps, the rest adding exact zeros to the combine — every row the bits of its separate
  matvec (`matvec:gen_mmvq_mixed`; not where Q4_K's would be W4A8). Q2_K 185.6 -> 189.9
  tok/s, IQ3_M 149.8 -> 152.9, Q3_K_M 171.9 -> 173.6, IQ4_XS 168.3 -> 173.6 (llama.cpp
  170.3; d512 167.8 vs 166.4).
  Q2_K / Q3_K / IQ3_S turn a code into a float with ONE PRMT — the byte under 0.5's
  exponent as the top mantissa bits, `rsl_b7_f32` = 0.5 + b/256 (Q2_K's code times twice its
  scale first, one IMAD per four) — FFMA it, and take 0.5·Σx off once per chunk; their
  scales unpack packed (PRMT-gathered bytes, exact magic-number floats). They ran ~9.4
  instructions a weight, 2.3x llama.cpp's dp4a count (a FADD per byte for the 2^23 bias,
  int->float of every scale, ncu + SASS histogram); the bias costs a few ulps of the f32
  dot (Q2_K max_rel vs the CPU 1e-4 -> 4e-4). IQ3_S (IQ3_M models) reads its 512-word grid
  — a 9-bit gather per four weights — from a shared-memory copy staged each block (a
  bank-conflicted LDS serves random gathers several times faster than divergent L1 lines),
  stored 4·(16 + v) so a sign is an XOR of 0x78; all its staging loads issue before the
  first store (a loop over the runtime stride serialized them: 133 -> 125 tok/s).
  Qwen3-4B decode d0 / d512 vs llama.cpp: Q2_K 163.6 -> 185.8 / 179.4 (194.0 / 189.0),
  IQ3_M 27.7 -> 133.5 -> 150.1 / 145.2 (157.4 / 154.3), Q3_K_M 66.1 -> 154.1 -> 171.8 /
  166.7 (157.2 / 153.8), IQ4_XS 21.1 -> 164.9 -> 168.5 / 163.1 (170.2 / 166.2), Q4_0 33.4
  -> 175.0 -> 179.2 / 172.9 (169.2 / 165.2). 4 rows lost with 4 warps (Q2_K 169 vs 181 at 2
  rows: the K = 2560 imbalance costs twice per block) and won with 5; a persistent IQ3_S
  grid (one staging a block for many row groups) lost (152.3 -> 149.8, a barrier a round).
- `RUSTLLAMA_QX_W8A8=0|1` — the Q3_K / Q2_K / IQ3_S decode matvecs on the f32-activation
  bodies above again / force int8 (default, PER FORMAT: the `matvec:gen_w8a8:<fmt>` verdict —
  LOSSY, graded vs a fair reference with the activation round-tripped through int8 at one
  scale per 128, the fused q/k/v + gate/up, the accumulating down and the mixed Q4_K / Q5_K-v
  launch bit-identical to their separate matvecs, AND >=3% faster summed over the decode
  shapes with none >2% slower; fail-closed). The f32 bodies spent ~4.5 instructions a weight
  (PRMT + FFMA a weight, the scale and code unpacking around them — Qwen3-4B Q2_K's 2560x9728
  Q3_K down ran at ~330 GB/s). Here the activation is quantized once a launch group
  (`rsl_gen_q128_kernel`: a warp a 128, scale max-abs / 127), and a thread's 16 weights of a
  super-block all lie in one 128-element half, so its whole share is ONE integer dot — DP4A
  over the codes as bytes, the sub-block scales inside the integer sum, one float fold a row a
  super-block. Q3_K: each plane's codes as value + 4 (the hmask bit into bit 2), the -4 a DP4A
  of the activation against -4 bytes shared by the rows, the 6-bit scale an IMAD, the -32 of
  every scale folded once; its 110-byte blocks are 2-byte aligned, read as ALIGNED words
  funnel-shifted by the phase (8 loads a row where 16-bit pairs were 11). Q2_K: the 2-bit
  codes times their 4-bit scale in the packed word (bytes <= 45, no carries) DP4A'd into one
  sum, the minimums against int16 pairs of the plane sums by two DP2As. IQ3_S: the grid
  staged raw (odd magnitudes as bytes), a negative value XOR 0xFE. Every row's words are
  requested before any is used. Where K / 256 >= 16 (the FFN down, o at K = 4096) Q3_K runs
  8 threads a super-block instead of 16 (`T8`: 32 weights a thread, warps a block 4..8 by
  the fewest idle super-block slots; K alone picks the layout, so fused and separate launches
  stay the same bits): o 14.5 -> 12.1 us, down 30.3 -> 25.2 (llama.cpp 12.0 / 23.2).
  `RUSTLLAMA_QX_W8A8_ROWS=1|2|4` sets the standalone rows (T8 default 2). Qwen3-4B decode
  d0 / d512 vs llama.cpp: Q2_K 185.8 / 179.4 -> 206.3 / 197.5 -> (T8, its Q3_K tensors) 216.6
  / 206.8 (194.3 / 189.2), IQ3_M 150.1 / 145.2 -> 173.5 / 166.9 (157.4 / 154.2), Q3_K_M
  171.8 / 166.7 -> 184.8 / 178.1 (157.1 / 153.7). Q2_K takes T8 too (`rsl_gen_rows_q2k_w8_t8`:
  a thread's 8 qs bytes a plane lie in one 16-weight scale group, as the 16-thread map's 4
  do): its 16-thread form ran the 2560x9728 probe shape 26.5 -> 28.5 us, and the format's
  verdict, which allows no shape 2% slower, had gone OFF — the model's Q2_K tensors back on
  the f32 body. T8: o 10.8 -> 8.8, down 26.4 -> 21.3, verdict on; Qwen3-4B Q2_K d8 / d512
  222.1 / 206.5 tok/s (f32 body 186.7 / 176.0; llama.cpp 193.8 / 188.8).
  The six other IQ formats (IQ3_XXS 9, IQ2_XXS 10, IQ2_XS 11, IQ2_S 12, IQ1_S 13, IQ1_M 14 —
  the gen codes, mask bit = code) are generic MMVQ members with an int8 body ONLY: their f32
  form is the old row-dot kernel, so with the verdict off (or `=0`) the launcher reports "not
  launched" and the row-dot kernel runs (`rsl_cuda_gen_runs` tells the Rust side which, for
  the fused gate/up guard). Each decodes through a table rustllama-kernels-common derives from
  the codebook into every backend's iq_grids include (`build_support`): IQ2's grid entries as
  eight 2-bit codes OR'd with the KSIGNS sign flags as nibbles, four signed values {8, 25, 43}
  one PRMT; IQ3_XXS's magnitudes negated by KSIGNS byte masks (`(g ^ m) + (m & 0x01010101)`);
  IQ1's codes g + 1 as nibbles, `8c + 121` (or + 119) XOR 0x80 a byte = the int8 8g ± 1, the
  1/8 in the float scale — staged in shared memory once a block (`rsl_gen_tab_stage`). Per
  layer of Qwen3-4B's shapes, us summed (row-dot -> int8, RTX 3070 Ti): IQ3_XXS 1251 -> 131,
  IQ2_XXS 1072 -> 104, IQ2_XS 1316 -> 108, IQ2_S 1073 -> 119, IQ1_S 896 -> 103, IQ1_M 997 -> 113.
  In model (Qwen3-4B IQ3_XXS: q / k IQ2_S, v Q4_K, o IQ3_S, FFN IQ3_XXS; with the raw IQ
  GEMMs below), vs llama.cpp: decode 174.7 / 166.1 tok/s at depth 8 / 512 (165.9 at tg64), pp8
  8.6 ms (12.8), pp32 12.1 (14.1), pp512 72.9 (87.0); teacher-forced top-5 over 195 tokens,
  top-1 191 / 192 (the miss a 0.1-margin tie), mean |d| on the top token 0.006-0.024, the decode
  path's 120 generated positions 120 / 120. With these verdicts stale (a rebuild, no tune) the
  same model decodes 26.7 tok/s on the row-dot kernels: run `tune --validate-kernels` first.
  GGUF type-40 NVFP4 (Inkling-2-Mini's experts) is gen code 15 (`RSL_GEN_NVFP4G`, int8 body
  only, verdict `matvec:gen_w8a8:nvfp4g`), read AS STORED — four 36-byte blocks a 256-weight
  unit, a thread one block's 16-code run: its E4M3 scale and two code words, each word's
  E2M1 nibbles to doubled int8 by `rsl_e2m1x2_word`, four DP4As, the scale halved; the
  batched (prefill) form runs the same body a token at a time. It was re-laid into our own
  NVFP4 blocks for the f32 row-dot kernel: 4096x4096 kernel-bench, matvec 285.0 -> 49.6 us,
  512 tokens 64.6 -> 10.3 ms, and the tensor stays borrowed from the mapping.
  GGUF type-39 MXFP4 (gpt-oss) is gen code 16 (`RSL_GEN_MXFP4G`, `Dtype::Mxfp4GgmlRaw`), read
  AS STORED by the CUDA, SYCL (block code 19) and CPU kernels, and a `quantize` target
  (`mxfp4g`; `mxfp4` is our id 1025 — the same values, our layout; `q2_0` writes type 42): its 17-byte blocks (the E8M0 scale FIRST, then
  IQ4_NL's nibble order — low nibbles elements 0..15, high 16..31) go through IQ4_NL's PRMT
  codebook lookup with the doubled E2M1 codebook and the scale halved — the f32 MMVQ body, the
  raw int8 GEMM (register-direct / warp-specialized, the grouped SwiGLU form; graded with
  `gemm:raw_w8a8_tc`), and on the CPU `mxfp::matvec_mxfp4_ggml_w_f32_a` + the W8A8 row
  kernels. It was re-laid at load into our interleaved MXFP4 blocks (scale last), whose CUDA
  kernels are the row-dot form: 4096x4096 kernel-bench, RTX 3070 Ti, matvec 252.7 -> 47.7 us,
  512 tokens 62.1 -> 2.17 ms; gpt-oss's 2880x2880 matvec 113.0 -> 37.5 us. 10-core Broadwell:
  matvec 305.5 -> 249.6 us, 64 tokens 12.6 -> 8.9 ms. A zero-copy tensor stays a view of the
  mapping; it is re-laid into `Mxfp4Raw` only where the Blackwell FP4 tensor-core GEMM runs
  it or no CUDA / CPU kernel reads it. OPEN: gpt-oss's 2880-wide K is 90 blocks of 32, not
  a multiple of 128, so its prefill takes the batched matvec (2880x2880 at 8 tokens 325 us)
  — the raw GEMMs need K % 128 (past 32 tokens) or % 256.
- (No env var) **CUDA batched routing — one ladder for every caller.** A batched (prefill)
  matvec of a packed weight goes through `CudaMatvecCache::packed_batched_launch` whoever
  calls it: the device-resident blocks (`matvec_packed_batched_dev_io`), the host-in / host-out
  path every `SeqModel` forward and every pipeline stage's host hop use
  (`matvec_packed_batched`), and promoted MoE experts (`_dev_resident`, `repack_ok = false`:
  no GEMM that keeps a repacked copy). Order: the raw-block int8 GEMM (`raw_w8a8_fmt`), then
  Q8_0 int8-TC / f32, Q4_K int8-TC / f32, Q6_K, Q5_0, Q5_K, else the format's batched matvec
  (`launch_packed_matvec_batched`). `accel::sync_cuda_prefill_flags` pushes the GEMM
  verdicts into the cache before every batched path (the cfg setters bump the graph epoch
  only on a change). Before this the host path had its own shorter ladder with no raw-block,
  Q5_K or Q5_0 GEMM — every Gemma / GLM / Qwen4 / DeepSeek V4 / Inkling projection in
  prefill, and every pipeline stage's: kernel-bench 4096x4096x512 (host dispatch, RTX 3070
  Ti), ms: Q5_K 533.7 -> 2.28, IQ4_XS 268.9 -> 2.18, IQ3_S 140.3 -> 2.19, Q4_0 59.8 -> 2.19,
  Q2_K 27.5 -> 2.32, Q3_K 23.7 -> 2.19 (Q4_K / Q6_K already 2.2).
- `RUSTLLAMA_GEMM_RAW=0` — Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / Q3_K / IQ3_S / Q2_K and
  the six other IQ formats' prefill on the batched matvec again (default on sm_80+, K % 256
  == 0 — the 2-byte-aligned super-blocks, Q3_K / IQ3_S / IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S /
  IQ1_S: % 512; the 32-weight-block formats past 32 tokens: % 128, Gemma 3 1B's 1152: int8 tensor
  cores straight off the GGUF blocks, each kernel decoding them into its int8 slab as it
  stages — NO repacked copy; register-direct to 32 tokens, 25..32 in ONE pass of four 8-token
  fragments a warp (no spill; two 16-token chunks each decoded every weight — one layer of
  Qwen3-4B at 32 tokens, us: Q4_0 276 -> 235, Q3_K 349 -> 269, IQ3_S 350 -> 278, IQ4_XS 294 ->
  251, and Q4_1 / Q5_0 / Q5_1, which had stopped at 24 for the warp-specialized kernel, 358 ->
  300 / 353 -> 258 / 387 -> 319; `RUSTLLAMA_GEMM_RAW_CF4=0` the chunks again, those three back
  to 24) — `RUSTLLAMA_GEMM_RAW_REG_MAX_N=<n>` moves all; 48 tokens 19.0 -> 16.0 ms on the
  warp-specialized kernel for Q4_0, 18.7 -> 16.3 for Q2_K —
  warp-specialized + stream-K past that). Q4_1 / Q5_1's `m` is folded as `m * xs * (sum of the int8 activations)` from
  the quantizer's per-32 sums (the Q4_K min term); Q3_K's per-16 scale goes INTO the int8
  (the scale NEGATED times the signed 3-bit value stays in [-128, 124]; un-negated it
  reaches +128 at the quantizer's extreme scale), so its fold is the 32-weight formats'
  with `-d`; four of those int8 come from ONE multiply-add — `128 + S * (u - 4)` is in [0,
  252] for every scale and code, so `u * S + (128 - 4S) * 0x01010101` on the packed codes
  (negative S too, mod 2^32) has every byte exact with no carry between them, and XOR 0x80
  each makes it signed (it was two 16-bit-lane multiplies and a permute; the four groups'
  scales come a byte each from two permutes): same bits, Q3_K 5-10% faster at every batch
  size (9728x2560, us: 8 tokens 53.3 -> 48.2, 24: 65.4 -> 60.2, 40: 96.2 -> 89.1, 512: 458
  -> 427). IQ3_S: a grid gather (the grid staged in shared memory each block) and a sign
  XOR give int8 in [-15, 15], IQ4_XS's per-32 scale shape. Q2_K: the int8 is sc * q (<= 45,
  fold scale d) and its per-16 minimums take a SECOND MMA a sub-block — A = each row's group
  minimum copied into every byte of the group's operand registers, its integer dot folded
  with -dmin (a SPLIT format: the lane that decodes an A chunk consumes it, so the
  minimums stay in its registers; the warp-specialized producers stage them in the f16
  scale space). IQ3_XXS / IQ2_XXS / IQ1_S (per-32 scales) and IQ2_XS / IQ2_S / IQ1_M (per-16,
  `S16`: two m16n8k16 MMAs a sub-block, as Q6_K) decode a 256-weight chunk's four 8-weight
  entries a lane (`GT`) through their int8 decode matvecs' tables (rustllama-kernels-common's
  `*_NIB` / `KSIGN_MASK`), staged in shared memory each block: an IQ2 entry one byte permute,
  IQ3_XXS's signs a mask XOR + add, IQ1's `8g ± 1` one multiply-add + XOR. 2048x4096 vs the
  batched matvec (RTX 3070 Ti), ms: 8 tokens 0.023-0.029 vs 0.19-0.29, 512 tokens 0.17-0.23 vs
  9.4-14.9; the grouped SwiGLU form bit-identical too (IQ2_XXS / IQ2_S / IQ1_M graded). LOSSY (int8 activations): verdict `gemm:raw_w8a8_tc`, fair W8A8
  reference across batch sizes AND faster than the matvec. Qwen3-4B pp512: Q4_0 8.5 s ->
  75.3 ms (llama.cpp 79.9), IQ4_XS 26.9 s -> 77.0 ms (73.9), Q3_K_M 80.1 (92.4), IQ3_M
  41.9 s -> 76.1 ms (87.3; pp8 270 -> 10.3 ms vs 9.3, pp2048 323 vs 365), Q2_K 3.48 s ->
  94.4 ms (106.9; pp8 54.2 -> 9.4 ms vs 12.5, pp2048 393 vs 443). These
  kernels (and the register-direct Q8_0 / Q6_K one) hold the weights in the m16n8k32
  A-fragment order — a lane's four operand registers one 16-byte chunk, XOR-swizzled over
  the banks — so a fragment is one LDS.128 straight into the MMA (the row-major slab took
  ~3 register moves an MMA to pair up: gate/up time tracked instruction count, not MMAs),
  and IQ4_NL / IQ4_XS decode through a PRMT codebook lookup whose table is read from a
  mutable `__device__` array (as constants ptxas rematerialized them at every use). No
  switch; the same bits. IQ4_XS pp32 16.4 -> 13.9 ms, pp512 86.2 -> 77.0, pp2048 373 ->
  330 (llama.cpp 12.4 / 73.9 / 311); Q3_K_M pp2048 354 -> 340 (385). Short batches: every
  K-split boundary's memory sectors are read twice a wave apart (the IQ4_XS gate at 5
  splits read 18.9 MB of DRAM for 13.2 MB of weight), so the register-direct kernel keeps
  TWO chunks' raw words in flight for IQ4_XS at one / two token fragments and splits K
  less (4 blocks per SM — the 32-weight-block formats at one / two fragments too, whose 8
  had only been measured against 20: 4-shape sums 3-6% faster, and Qwen3-4B Q4_0 pp16 had
  been 9.19 ms, slower than pp20's 8.56; it was 20
  at <= 8 tokens for Q3_K / Q2_K / IQ3_S, 9728x2560 Q3_K at 8 tokens 76 -> 67 us, and 5
  past 8 tokens, the 2560-row shapes at 32 tokens IQ4_XS 79 -> 67 us, Q3_K 81 -> 73, Q2_K
  85 -> 75): IQ4_XS pp8 10.70 -> 8.23 ms (llama.cpp 7.59), pp32 13.9 -> 13.35 (with the
  launch fusions and prefill graphs below, pp8 / pp16 / pp32 6.30 / 7.88 / 9.31 vs llama.cpp
  7.60 / 8.36 / 12.20); Q4_0 pp16
  11.42 -> 10.77, pp32 14.35 -> 13.83.
  (No env var; `-DRSL_RAW_CL=0` A/B build) The 32-weight-block formats at one / two token
  fragments and Q2_K at one take their weights through a COALESCED loader (CL,
  `rsl_w8raw_cl`): each step the warp loads its 32 rows' next 256 weights as whole 16-byte
  pieces into a raw slab (a row every 16 * pieces bytes, its window at the global address's
  phase mod 16, so the formats' word loaders read the slab exactly as they read memory; a
  piece only where it starts inside the row's window — none past the matrix's last 16-byte
  granule; the weight must be 16-byte aligned, else the warp-specialized kernel), the next
  step's pieces requested before this one's two chunks are decoded from the slab. Each lane
  had loaded its own 18-24-byte blocks as 5-6 words, every one touching its 8 rows' 3-4
  sectors (ncu, Q4_0 9728x2560 at 8 tokens: 2.91M L1 sectors vs the Q4_K kernel's 0.92M for
  the same bytes, DRAM 55% busy vs 71%). Bit-identical. 4-shape sums, us: 8 tokens Q4_0
  175 -> 157, Q4_1 194 -> 172, Q5_0 195 -> 176, Q5_1 209 -> 185, IQ4_NL 180 -> 159, Q2_K
  148 -> 143; 16: Q4_0 189 -> 174, Q5_0 207 -> 197, IQ4_NL 192 -> 181. Not at three
  fragments (the pieces' registers: spills) nor IQ4_XS / Q3_K / IQ3_S (2-25% slower: their
  lanes already read a row's contiguous bytes; decode bounds them). With the 4-a-SM split:
  Qwen3-4B Q4_0 pp8 8.21 -> 7.02 ms, pp16 9.19 -> 8.11 (llama.cpp 10.04 / 10.01).
  **GOTCHA (ptxas, sm_86): every global load of these kernels shares ONE dependency barrier
  (SASS control bits: all LDGs write SB5, consumers wait for it to drain).** So a prefetch only
  overlaps if nothing consumes a load between its issue and its data's use: the chunk's first
  MMA, waiting for its hoisted activations, also waited for the next chunk's weights requested
  just before it — a full DRAM latency a chunk (ncu, Q3_K 9728x2560 at 24 tokens: that one
  IMMA 20% of all stall samples; the barrier bits are in each instruction's control word in
  `cuobjdump -sass`). Fixes,
  all bit-identical (`-DRSL_RAW_DPF=0` / `-DRSL_RAW_DPFC=0` / `-DRSL_RAW_CLA=0` A/B builds):
  CLA — CL's pieces by cp.async straight into the raw slab (its own wait group), the next
  step's issued once both chunks' words are in registers; CL now runs wherever CL + CLA
  measured faster (`rsl_w8raw_cl` / `rsl_w8raw_cla`: the 32-weight formats and Q2_K at one /
  two fragments, IQ4_XS at one, IQ4_NL / Q2_K at three). 4-shape sums, us, shipped -> CLA: 8
  tokens Q4_0 157 -> 145, Q4_1 171 -> 153, Q5_0 176 -> 163, Q5_1 185 -> 171, Q2_K 143 -> 125,
  IQ4_XS 164 -> 152; 16: Q4_1 207 -> 178, Q5_0 196 -> 178, Q5_1 217 -> 199. DPFC (IQ4_NL at
  two fragments, CL through registers): the next step's pieces after the second chunk's first
  MMAs, 180 -> 168. DPF (the per-lane loaders, `rsl_w8raw_dpf`): the next chunk's weights
  after sub-block 0's first MMA, predicated on its result so ptxas cannot hoist them back —
  repacked Q8_0 / Q6_K at three fragments 230 -> 216 (2560x9728 77 -> 68), Q5_K 229 -> 225,
  Q3_K at two 183 -> 180, IQ4_XS / Q2_K at four. Each moves register allocation, so each is
  per (format, fragments) where it won. (Lost: L2 prefetch, 5-40%; next chunk's activations
  into a second register set, `RSL_RAW_XP`; cp.async for the Q4_K kernel's super-blocks, 8-40%.)
  `RUSTLLAMA_GEMM_Q4K_REG_BLOCKS` overrides the split target here too. Each chunk's first
  sub-blocks' ACTIVATION operands (B, per-32 scales, sums) are requested at the chunk's top,
  before its decode (`HS`, per instantiation): at the 6 warps an SM these launches have,
  loaded at use every sub-block's first MMA waited on L2 (ncu: long_scoreboard on the
  IMMAs' B registers), and whether nvcc hoisted them itself swung 15% with unrelated edits.
  Microbench sums over the three Qwen3-4B shapes: 24 tokens Q3_K 210 -> 177 us, IQ4_XS
  205 -> 162, IQ3_S 202 -> 180; 8 tokens Q3_K 182 -> 147; 16 tokens Q4_1 209 -> 180 (not
  Q2_K at 16, nor the token-chunked 25..32 form but for Q4_0).
  The register-direct fold is `cacc += xscl * dw * d` with no zero term (`+ (AFF ? t : 0)`
  left an FFMA with 0 and an FADD in every non-AFF instantiation, 6-7% of the instructions),
  and for Q3_K / Q2_K, whose fold scale is one a super-block, each sub-block adds `xscl * d`
  into a chunk sum that the scale (Q2_K: and -dmin) multiplies ONCE a chunk (`FSC`; not
  Q2_K's two-fragment form, where it cost 14% — 142 vs 168 registers, codegen). Float
  summation order only, graded by the same probe. Microbench 9728x2560 / 2560x9728 /
  6144x2560, us: Q4_0 16 tokens 65.6 / 62.1 -> 62.2 / 58.4; Q2_K 8 tokens 44.9 / 48.1 / 33.3
  -> 42.9 / 46.1 / 32.0, 24 tokens 60.9 / 64.6 / 42.5 -> 58.2 / 61.6 / 41.2.
  `RUSTLLAMA_GEMM_RAW_SWIGLU=0` — gate and up as two launches + `silu_mul` again (default:
  ONE warp-specialized launch holding the same rows of both, storing `silu(gate) * up` and
  — under the quant hold — int8-quantizing it for the down projection; bit-identical;
  pp512 IQ4_XS 104.9 -> 93.3 ms, Q4_0 87.8 -> 78.4, Q3_K_M 101.6 -> 92.4).
  `RUSTLLAMA_GEMM_RAW_WIDE=0` — keep the 128x64 warp-specialized tile past 64 tokens
  (default: 64 rows x 128 tokens — the producers decode every weight of a round and were
  what bounded these kernels; the wide tile has the same MMAs a round on half the rows, and
  each weight is decoded once per 128 tokens; same bits): IQ4_XS pp512 92.9 -> 85.8 ms,
  pp2048 397 -> 372.5; Q3_K_M 92.2 -> 83.6, 383 -> 355; Q4_0 78.5 -> 76.2, 336 -> 323.
  (No env var) In a batch's part token tile the warp-specialized producers (these, the
  Q4_K / Q5_K and the int8-repack kernels) ZERO-FILL the pad tokens' activation copies (cp.async src-size 0, `rsl_ws_padz`) instead of clamping
  them to the last token: clamped, every SM's pad copies of a round hit ONE 128-byte line —
  one L2 slice — and the producers, which wait on their copies right after the decode,
  stalled there, so 33..48 tokens cost MORE than 64 (9728x2560, us: Q4_0 87.8 at 40 vs 73.1
  at 64 -> 71.8; IQ4_XS 104.0 vs 89.2 -> 81.5). Same bits. In-model 40 / 48 tokens: IQ4_XS
  14.41 / 14.20 -> 13.33 / 13.62 ms (llama.cpp 13.06 / 13.51), Q4_0 12.19 / 12.03 -> 11.61 /
  11.69; Q5_K_M pp33 / pp40 14.13 / 13.86 -> 13.14 / 13.06 (13.94 / 14.30). The rebuilt
  producer loops also run pp512 faster: IQ4_XS 76.5 -> 72.3 (73.6), Q4_0 74.8 -> 71.5, Q4_K_M
  79.9 -> 78.4 (83.0).
  **GOTCHA (nvcc):** `#pragma unroll` is a request. nvcc 12.4 left the WS consumer's
  row-fragment fold loop ROLLED in the Q4_1 / Q5_1 instantiations, so the MMA results and
  accumulators went to a 320-byte stack frame: 10x slower (789 vs 80 us, 2560x9728 at 40
  tokens), and those tensors sit inside every Q4_0 model. The fold now unrolls by
  `rsl_static_for` (a template recursion, each index a constant) — no request to ignore.
  After a kernel edit, check `cuobjdump -res-usage <obj> | grep STACK:[1-9]`, and measure
  with the release toolkit (13.x): 12.4 builds of the same source ran the raw-format
  register-direct GEMMs 5-14% slower.
- `RUSTLLAMA_GEMM_REG_SK=0|1` — the Q3_K / Q2_K / IQ3_S register-direct prefill GEMM at 9..24
  tokens (IQ3_S: 8..24) as planned (unsplit / K-split) again / STREAM-K at every shape (default:
  stream-K where a matrix has at least six 256-weight units a warp — on Qwen3-4B the gate / up
  and down projections). The kernel's `SK` form runs about two warps a warp scheduler
  (`RUSTLLAMA_GEMM_REG_SK_WARPS=<n>` a SM, default 8) and lays the 32-row tiles' K-loops end to
  end, split evenly over them; a warp's range is the end of one tile and / or the start of the
  next, and a split tile's pieces join as the warp-specialized stream-K tail's do (the last to
  arrive sums them in piece order: deterministic, only float order changes). The unsplit gate
  was 304 warps on 192 schedulers, the 4-way-split down 320. Microbench 9728x2560 / 2560x9728 at
  24 tokens, us: Q3_K 60.1 / 61.1 -> 56.1 / 57.1, Q2_K 56.0 / 59.1 -> 51.6 / 53.1, IQ3_S 65.0 /
  66.7 -> 62.4 / 62.8; the smaller matrices (k / v: one unit a warp, ten pieces to join) and the
  other formats (~250 registers or two chunks in flight) lost, so they keep the plan. Qwen3-4B
  (`--no-head`, ms): Q3_K_M pp16 / 20 / 24 8.08 / 8.82 / 9.14 -> 7.97 / 8.79 / 9.08 (llama.cpp
  7.97 / 8.64 / 8.80), Q2_K 7.64 / 8.34 / 8.68 -> 7.49 / 8.24 / 8.51, IQ3_M pp8 7.66 -> 7.56,
  pp24 9.83 -> 9.72. Not Q3_K / Q2_K at 8 tokens: the down projection's K-split reduce it saves
  is folded into the residual add in the model (Q2_K pp8 5.98 -> 6.16). `doctor --cuda-parity`
  grades it forced at its own shapes (`gemm:raw_w8a8_tc`).
- `RUSTLLAMA_GEMM_Q80_INT8_PATH=0` — every Q8_0 prefill GEMM on the 64x128 int8 kernel
  again (default on sm_80+ where the int8 repack exists and K % 256 == 0: the ladder the
  Q6_K tensors' int8 repack path runs — register-direct to 48 tokens, K-split staged to
  128, warp-specialized + stream-K past that; `gemm:q8_0_w8a8_tc` grades it per batch
  size, 8..200, against the staged kernel and the fair W8A8 reference). Qwen3-0.6B Q8_0:
  pp8 11.3 -> 3.2 ms, pp32 12.1 -> 3.8, pp128 11.1 -> 7.9, pp2048 ~87 -> 71.2 (llama.cpp
  3.5 / 4.5 / 8.4 / 77.5).
- `RUSTLLAMA_GEMM_Q80_RAW=0` / `RUSTLLAMA_GEMM_Q6K_RAW=0` — keep a repacked int8 copy of
  the Q8_0 / Q6_K weights for prefill again (default on sm_80+ where Q8_0's K % 256 == 0 /
  Q6_K's K % 512 == 0 and the weight is 8-byte aligned: the raw-block formats `RSL_W8_Q80`
  / `RSL_W8_Q6K` of the raw int8 GEMMs above — register-direct to 32 tokens,
  warp-specialized + stream-K past that — decode the GGUF blocks as they stage, so there
  is no second copy: Qwen3-4B Q4_K_M's Q6_K repack was 502 MiB of VRAM, a Q8_0 model's a
  whole model). Q8_0: each lane's 8 words funnel-shifted past an odd block's 2-byte phase;
  the coalesced loader at one / two fragments (17 16-byte pieces a row a step — the piece
  key holds 5 bits). Q6_K is now EXACT Q6_K (the repack re-quantized it to Q8_0;
  `gemm:q6_k_via_q8_0` grades against the fair W8A8 reference of the Q6_K weights, the
  re-quantized kernel only as a bound). Its scales are per 16 weights, so a sub-block is
  TWO m16n8k16 MMAs (`S16`, `rsl_mma_s16` — the m16n8k32 operand's k order does not split
  into two 16-weight halves), their int results times the two int8 scales summed in int,
  the super-block's d applied once a chunk; a word's four q − 32 as int8 are
  `t = q ^ 0x20202020; t | ((t & 0x20202020) * 6)`. Cost (`--no-head`, ms, repack -> raw):
  Qwen3-4B Q4_K_M pp8 6.98 -> 7.11, pp64 12.46 -> 13.07, pp512 75.8 -> 78.2, pp2048 324.6
  -> 333.8 (llama.cpp pp8 7.91, pp512 83.2); Qwen3-0.6B Q8_0 pp32 2.56 -> 3.08, pp48 3.42
  -> 4.17 (llama.cpp pp32 4.5), pp512 17.0 -> 16.1.
- `RUSTLLAMA_GEMM_Q4K_REG=0` — keep short prefill batches (Q4_K: to 32 tokens, the Q6_K
  repack: 48) on the staged short-batch GEMM (default on sm_80+: the register-direct kernel — independent
  32-row warps, weights fetched in whole memory lines through a warp-private slab, no
  block barriers, each row's next super-block header prefetched with its nibbles, one warp
  per block; 15.7 -> 8.0 ms for an 8-token prefill of Qwen3-4B on an RTX 3070 Ti).
  `RUSTLLAMA_GEMM_Q4K_REG_BLOCKS=<n>` aims its K-split at n blocks in flight (default: no
  split where the 32-row tiles already give every SM four one-warp blocks, else split K
  to about six per SM — measured per shape; the occupancy-filling split lost on the
  reduce and uneven chunks). `RUSTLLAMA_GEMM_Q6K_REG=0` is the same switch for the Q6_K tensors' GEMM
  (the int8 repack path — where it still runs: `RUSTLLAMA_GEMM_Q6K_RAW=0`, or K % 512 != 0; with both on, 8 tokens 15.8 -> 11.4 ms, 16 tokens 16.7 -> 14.4).
  17..24 tokens run in ONE pass over the weights with three 8-token column fragments a warp
  (each sub-block's MMAs + fold one row fragment at a time, so they fit 32-row warps; 20
  tokens 11.70 -> 10.31 ms, 24: 11.98 -> 10.63) — `RUSTLLAMA_GEMM_REG_WIDE=0` puts them back
  on 16-token chunks; 25..32 tokens run as 16-token chunks and 33..48 as two 24-token
  chunks of three fragments, the chunks of one row tile side by side so the second finds
  the weights in L2 (33 tokens 15.42 -> 12.77 ms vs the 64-token kernels, 40: 15.79 ->
  13.72, 48: 15.23 -> 14.73; four fragments lost: the Q4_K kernel spills, and even the
  non-spilling Q6_K one was slower); `RUSTLLAMA_GEMM_REG_MAX_N=<n>` lowers the 48-token
  limit (past it the 64-token warp-specialized kernels win). Q4_K stops at 32 since the
  warp-specialized kernel's 3-fragment consumers (`RUSTLLAMA_GEMM_WS_CF3`): one pass over the
  weights beat the two chunks at 33..48 (Qwen3-4B Q4_K_M `--no-head`, ms: 33 tokens 11.23 ->
  10.65, 40: 12.05 -> 10.84, 48: 12.99 -> 11.01; 9728x2560 at 48 tokens 91.1 -> 71.7 us) —
  `RUSTLLAMA_GEMM_Q4K_REG_MAX_N=<n>` moves that limit (48 again where WS_CF3 or the
  warp-specialized kernel is off). Each
  warp's slab is just its 32 rows and the weight / header loads skip L1
  (`ld.global.nc.L1::no_allocate`): the old 9 KB block made the driver carve 100 KB of
  shared memory and leave L1 28 KB, too little for the activations every warp re-reads
  (16 tokens 8.78 -> 8.32 ms, 32: 12.27 -> 11.51).
  The Q4_K kernel at one and three fragments decodes its rows' scales ONCE a super-block,
  a lane per row, into shared memory (`RUSTLLAMA_GEMM_REG_SSC=<mask>`, bit cf-1; default 5)
  instead of each of a row's four lanes re-deriving them in the fold, and at two and three
  ends each super-block's basic block with a never-taken branch on a kernel argument
  (`RUSTLLAMA_GEMM_REG_FENCE=<mask>`, default 6) so the scheduler stops pulling the next
  super-block's loads up into this one — at 255 registers that spilled. Same bits; 8 tokens
  7.65 -> 7.49 ms, 20: 10.27 -> 9.30, 24: 10.65 -> 9.63. A sub-block is ONE m16n8k32 MMA a
  token fragment (the lane's 8 bytes of each row as its four A registers), not two chained
  m16n8k16 (the same integer dot; 1-3% at 24-32 tokens), and Q5_K at one / two fragments
  reads its rows' qh words once a super-block, not once a pair (32 tokens: 9728x2560 83.3 ->
  78.8 us; at three they spill). (SSC at two fragments LOST — no
  spill there to remove, and the scale reads land on the critical path; cp.async of the
  weights a K-tile at a time was 30% slower — 32 bytes of each of 16 rows a request is ~4x
  the cache-line lookups of whole-row loads, and the activation loads queued behind them; an
  L1 prefetch of the next super-block's activations lost too.)
  `doctor --cuda-parity` grades both across batch sizes (`gemm:q4_k_w8a8_tc`,
  `gemm:q6_k_via_q8_0`).
- `RUSTLLAMA_GEMM_Q4K_SB=0` — keep long prefill batches on the 64-row Q4_K GEMM (default
  on sm_80+ from 30 tokens: the super-block-round kernel — one block per SM, one staging
  round per 256-weight super-block with batched vector loads, next-round weight prefetch,
  token tiles on grid x so the blocks sharing a weight tile read it from DRAM once;
  bit-identical; Qwen3-4B on an RTX 3070 Ti: 512 tokens 133.9 -> 111.6 ms, 2048 564 -> 480).
  `RUSTLLAMA_GEMM_Q4K_SB_MIN_N=<n>` moves the 30-token threshold. A SINGLE Q4_K matrix (o, a
  Q4_K FFN down) past the register-direct kernel's batches takes it too — up to 64 it ran
  the staged 64-column kernel (`RUSTLLAMA_GEMM_Q4K_PART_MAX_N`, now the register-direct
  limit), a third slower
  (64 tokens, us: 2560x4096 73.6 -> 48.5, 2560x9728 135.6 -> 85.8): Qwen3-4B Q4_K_M pp64
  14.15 -> 12.47 ms (llama.cpp 17.09).
  `RUSTLLAMA_GEMM_Q6K_SB=0` / `_SB_MIN_N` are the same switches for the Q6_K tensors'
  GEMM (the int8 repack path; default from 129 tokens; 512 tokens 110.7 -> 106.7 ms) —
  now behind `RUSTLLAMA_GEMM_Q6K_WS=0` / `_WS_MIN_N`: the warp-specialized int8 kernel
  takes every Q6_K batch past the register-direct kernel's 48 tokens (128: 24.6 -> 22.8), and
  from 33 tokens where the weight has 2048+ rows to fill its 128-row tiles — 33..48 tokens
  were two register-direct passes over the weights (us, 48 tokens: 2560x9728 107.5 -> 81.9,
  2560x4096 50.5 -> 44.9; a 1024-row attn_v keeps them, 21.9 vs 27.5). Q8_0 the same.
- `RUSTLLAMA_GEMM_Q4K_WS=0` — run those long-batch Q4_K launches on the super-block-round
  kernel instead of its WARP-SPECIALIZED successor (default on sm_80+: 4 producer warps only
  stage — cp.async + scale decode — and 8 consumer warps only compute, handing 3 stage
  buffers over through named barriers; 128x64 tiles; same group modes / epilogues; bit-
  identical; the FFN call 561 -> 442 us; prefill 128 tokens 30.5 -> 24.4 ms, 2048: 362 -> 343).
- `RUSTLLAMA_GEMM_WS_SK=0` — keep every tile of the warp-specialized GEMMs (Q4_K and the Q6_K
  int8 repack) whole. Default: they run one block per SM, so when a launch's last wave holds
  at most half as many tiles as SMs (`RUSTLLAMA_GEMM_WS_SK_MAX=<percent>`, default 50), those
  tiles' K-loops are split evenly across every SM in a second, STREAM-K launch (`RslWsSk`):
  each piece stores its partial sums and the last piece of a tile to finish adds them up in
  piece order (deterministic) and stores the tile. Not for the SwiGLU launch (its quantizing
  epilogue needs whole tiles). Only the split tiles' float addition order changes — graded
  within 1e-5 by `gemm:ws_stream_k`. Qwen3-4B on an RTX 3070 Ti: pp320 54.6 -> 50.9 ms, pp384
  61.8 -> 60.2, pp512 83.6 -> 81.0, pp640 103.1 -> 101.1. A 2/3-full last wave gained nothing
  (it already runs faster per tile, fewer SMs contending) and the stream-K blocks in the
  whole-tile kernel cost its loop code, hence a separate `SK = true` instantiation and launch.
- `RUSTLLAMA_GEMM_WS_CF3=0` — keep the 4-fragment consumers on a batch of 33..48 tokens
  (default: in every warp-specialized int8 GEMM's 128x64 tile — Q4_K / Q5_K, the Q6_K / Q8_0
  int8 repack, the raw formats, SwiGLU launches included — at most 48 tokens give each
  consumer warp 3 token fragments, token groups 0..23 and 24..47, instead of 4, groups 0..31
  and 32..63: the MMAs and folds past token 48 were all pad, a 40-token batch spending 3/8 of
  them there. `CFT` template argument; every element's fold is unchanged, the same bits).
  Which side bounds these kernels (9728x2560 at 40 tokens, us, the producers' decode or the
  consumers' MMAs stubbed out): Q2_K's consumers alone 100 of 107 — its minimum-term MMA
  doubles their work — Q3_K / IQ4_XS about even (61-66 each alone, 82-89 together). Microbench
  9728x2560 at 40 tokens: Q2_K 107.3 -> 87.7, Q3_K 89.2 -> 80.1, IQ4_XS 81.4 -> 75.5, IQ3_S
  92.5 -> 86.2, Q4_0 72.0 -> 67.5, Q5_K 89.2 -> 80.2, Q6_K (repack) 76.6 -> 71.8.
- `RUSTLLAMA_GEMM_Q4K_GROUP=0` — one prefill GEMM launch per Q4_K matrix again (default:
  where the super-block kernel runs, q/k/v that are Q4_K go in one launch and gate + up
  in one launch whose blocks hold the same 64 rows of both and store `silu(gate) * up`
  directly — fuller waves with one block per SM, and the gate projection is never
  written; bit-identical, graded by `gemm:q4_k_group`; 512 tokens 97.4 -> 90.1 ms, 128
  tokens 36.0 -> 31.1). Up to 48 tokens the register-direct kernel takes the Q4_K q/k/v
  as one launch the same way (one K-split reduce for the group; its split can differ from
  the per-matrix launches', so the probe grades it within 1e-5 of their largest output;
  8 tokens 8.42 -> 8.05 ms, 16: 9.57 -> 9.19).
  `RUSTLLAMA_GEMM_SWIGLU_QUANT=0` — leave the down projection's input quantization to its
  own pass (default: the grouped SwiGLU kernel also int8-quantizes its product, with
  q4k_quant_act_kernel's arithmetic, into a second scratch that is swapped in under the
  FFN's QuantHold; 512 tokens 90.9 -> 89.6 ms).
- `RUSTLLAMA_GEMM_SILU_FUSED=0` — keep SwiGLU's `silu(gate) * up` as its own pass
  (default: the super-block Q4_K kernel computing `up` applies it as it stores its
  result; same values; 512 tokens 106.3 -> 105.0 ms).
- `RUSTLLAMA_GEMM_DEFER_REDUCE=0` — let the short-batch (<= 48 tokens) o and FFN-down
  GEMMs reduce their own K-split again (default: the prefill block arms a stream hand-off
  — `gemm_arm_defer_reduce` — and the residual add, or add + RMSNorm after o, sums the
  partials as it reads them: one launch less per projection, the same bits, graded by
  `fused:defer_reduce`; 8 tokens 8.05 -> 7.96 ms, 16: 9.22 -> 9.06).
- Launch-count fusions of the CUDA prefill block, all bit-identical (graded by
  `fused:qkv_defer_quant`). Why: on Ampere each stream launch leaves the GPU ~0.65 us idle
  before the next kernel starts (nsys, every gap the same whatever the kernels), ~720
  launches in a 24-token prefill of a 36-layer model = 0.45 ms of a 9.6 ms prefill.
  `RUSTLLAMA_GEMM_DEFER_QKV=0` — the q / k / v GEMMs reduce their own K-split again
  (default: each that splits K leaves its partials in a slot buffer of its own,
  `rsl_cuda_gemm_defer_qkv`, and the fused qkv-post kernel sums them in reduce order as it
  loads each row). `RUSTLLAMA_PREQUANT=0` — the int8 GEMMs quantize their own inputs again
  (default: the PRODUCER of a GEMM group's input also writes its int8 codes / scales / sums
  — `rsl_cuda_arm_act_quant` arms the next float4 RMSNorm or add + RMSNorm, the SwiGLU
  product is stored quantized by `silu_mul_quant` under the FFN's hold — and the group's
  hold adopts them; `q4k_quant_act_kernel`'s arithmetic, eight lanes a 32-group).
  `RUSTLLAMA_ATTN_QUANT=0` — the GQA flash prefill kernel's epilogue no longer writes the
  o projection's int8 input. `RUSTLLAMA_PREFILL_RES_FOLD=0` — each block adds its FFN
  output into the resident residual itself again (default: the down projection's K-split
  partials — kept past later GEMMs by `rsl_cuda_gemm_take_deferred_keep` — or its plain
  output are left pending, `prefill_res_pending`, and the NEXT layer's attention norm adds
  them as it normalizes, `add_rmsnorm_ks`; a download of `hidden` applies a pending add
  first, an upload drops it). All four off -> on, Qwen3-4B (`--no-head`, ms, llama.cpp in
  brackets): Q4_K_M pp8 6.90 -> 6.56 (7.90), pp24 8.84 -> 8.40 (9.38), pp512 77.7 -> 75.7
  (83.0); Q3_K_M pp24 9.10 -> 8.53 (8.79), pp512 75.5 -> 73.1 (91.6); Q5_K_M pp24 10.52 ->
  9.94 (9.94), pp512 86.0 -> 83.3 (85.7); Q2_K pp8 5.99 -> 5.63 (12.46).
- `RUSTLLAMA_PREFILL_GRAPH=0` — issue every CUDA prefill layer eagerly (default: a dense
  layer's launch sequence is captured into CUDA graphs the SECOND time the same sequence
  is issued and replayed after that — `prefill_layer_graph_run`; replayed kernels start
  ~0.06 us apart instead of ~0.65). A layer is TWO graphs, split where its K/V drain
  starts (the drain's event must follow the staging kernels, not the whole layer). The
  key hashes everything the kernels bake (buffers, weights, shapes, `kv_len_base`, dispatch
  flags, the pending residual add, the allocator's free generation and the dispatch-setter
  epoch, `rsl_cuda_free_gen` / `rsl_cuda_cfg_epoch`), and the stream's `RslIssueState` (the
  .cu's swapped scratch / K-split / hold / arm state) must match the capture's; a replay
  restores the post-state. Two sequences remembered per slot: the K-split keep buffer
  swaps once per layer but the last, so a layer's state alternates between forwards. So it
  replays only for a REPEATED shape — benchmarks, a re-sent request; a one-off prompt is
  issued eagerly as before (nothing captured on first sight). TRIED AND REMOVED: graphing the
  first sight too — capture, then `cudaGraphExecUpdate` into a kept executable keyed by the
  capture's topology (node types + kernels: 31 instantiations over 2228 layer parts of 44
  one-off prompts). Bit-identical, and in `model bench` 3-9% faster at pp8-24, but through
  a server the same 44 prompts took the same time or longer (0.6B, 48 tokens or less: 69 vs
  66 ms): a capture costs the host as much as issuing the launches, plus ~13 us of end /
  update / launch a part, and a short one-off prefill is host-bound. Allocations / frees during a
  capture are refused (the capture fails, the layer runs eagerly, the sequence is marked
  not to retry). Bit-identical, graded by `prefill:layer_graph` (every replay vs the eager
  block, hidden + host K/V; `RUSTLLAMA_PREFILL_GRAPH_DIAG=1` prints replay / capture / eager
  counts). Qwen3-4B (`--no-head`, ms, llama.cpp in brackets): Q4_K_M pp8 6.58 -> 6.35
  (7.91), pp24 8.42 -> 8.30 (9.39), pp512 76.3 -> 75.9 (83.2); Q3_K_M pp8 6.70 -> 6.44
  (7.77), pp24 8.54 -> 8.32 (8.80); Q5_K_M pp24 9.97 -> 9.75 (9.94); IQ4_XS pp16 8.09 ->
  7.83 (8.38); Q2_K pp24 7.98 -> 7.69 (10.58); Qwen3-0.6B Q8_0 pp24 2.71 -> 2.44 (3.79).
  **GOTCHA (drain ordering):** the prefill block must JOIN the previous layer's K/V drain
  BEFORE it queues the side stream's wait for this layer's staging
  (`rsl_cuda_side_after_main`). The helper queues a job's copies only when it picks the job
  up; a wait queued ahead of them held them behind this layer's kernels and the join then
  held the host for a whole copy every layer. Eager issue (~20 launches a layer) kept the
  host slower than the helper and hid it; graph replays did not (4B pp512 76 -> 84 ms), and
  nsys slowed the host enough to hide it again — measure such races without the profiler.
- `RUSTLLAMA_FLASH_PREFILL_GQA=0` — step CUDA prefill attention over the f16 K/V mirror
  back to the per-head FA2 kernel (default on sm_80+ for head_dim 128: one block per
  64 (position, head) rows of ONE kv head's GQA group, so the group shares each K/V tile;
  32-key cp.async double-buffered tiles, ldmatrix operands; 304 -> 96 us per layer at 512
  tokens, 2048-token prefill 461 -> 384 ms; lossy like FA2 — fp16 Q/P, graded by
  `attn:prefill_tc_f16kv`, same error vs the CPU reference as FA2). Any group size: with
  a group that does not divide 64 (Llama-3.2-3B's 3) a block takes 64 / G positions and
  masks its pad rows — that model went to the per-head kernel before, pp512 68.1 -> 64.1
  ms, pp2048 301 -> 257.5 (llama.cpp 62.5 / 258.9).
- `RUSTLLAMA_ATTN_PVH=0|1` — that kernel's P·V MMAs (head_dim 128) accumulate in f32 / in
  fp16 (default: the `attn:prefill_pvh` verdict — correct AND faster; fail-closed). GeForce
  Ampere runs fp16-accumulate MMAs at twice the f32-accumulate rate, and at 16K positions
  the prefill's attention ran at ~92% of the f32-accumulate peak. Each 32-key tile's P·V
  sums into fresh fp16 registers, added to the f32 O once a tile; a tile whose half sums
  overflowed (an all-ones exponent: `(h & 0x7C00) + 0x0400` sets the top bit there alone,
  one add a pair, then one warp vote) is redone in f32. LOSSY (an fp16 sum of at most 32
  keys, each P <= 1): graded vs the CPU reference, plus a V of ~20000 that overflows a tile.
  Not at width 256 (its O already fills the registers). Qwen3-4B pp16384 4600 -> 4381 ms
  (llama.cpp 4279), Llama-3.2-3B 3315 -> 3159 (3222), Qwen3-0.6B 1326 -> 1225 (1140); pp4096
  1-3% (4B 738 -> 724, llama.cpp 749).
- (No env var) That kernel's online softmax (every head width): a tile that every row of
  the warp sees whole (below the diagonal, inside the window; never a pad row) takes no
  mask, and O is rescaled only where some row's running max moved — a rescale of exactly 1
  is the identity, so both give the same bits; without a soft-cap the scores are kept in
  log2 units (log2 e folded into the scale) so each exponent is one `ex2` (`__expf`
  multiplies first) — float rounding only. In a long prefill most tiles are both: ~1/3 of
  the softmax instructions, which sit between the QK and P·V MMAs. pp16384 Qwen3-4B 4381 ->
  4280 ms (llama.cpp 4279), Llama-3.2-3B 3159 -> 3128 (3222), Qwen3-0.6B 1225 -> 1181
  (1141); pp4096 720 (749), 560 (557), 163 (169).
- `RUSTLLAMA_ATTN_PREFILL_SPLIT=0` — keep every block of that kernel whole (default: a TAIL
  KEY SPLIT, `rsl_attn_prefill_split`). Deep into a long prompt a chunk's blocks are of
  nearly one length, so they run in waves of SMs x blocks a SM and the last wave holds the
  remainder: Qwen3-0.6B (8 kv heads, a group of 2 — 32 positions a block) at a 2048-token
  chunk is 512 blocks on an RTX 3070 Ti's 96 slots, 5.33 waves, the last a third full. The
  whole waves run as before and each block past them is cut along its key tiles into
  slots / tail pieces (<= 8, each at least two key tiles), so the tail is one full wave of
  shorter pieces; each piece leaves its partial O / max / sum and the last of a block's
  pieces to arrive merges them IN PIECE ORDER (the same bits whichever arrives last) — the
  kernel's `SPL` form, a 1-D grid in the 2-D grid's block order. Only where the tail is at
  most half a wave (a fuller one gains less than the partials cost, as the WS GEMMs'
  stream-K found) and the keys start at least a chunk back (a shorter prefix gives blocks of
  very different lengths, which the longest-first order already packs); under a graph
  capture only with scratch already there. Float order only, graded by
  `attn:prefill_tc_f16kv` with the split forced (`rsl_cuda_set_attn_split_force`: the later
  half of any call's blocks cut in 3). Qwen3-0.6B pp16384 1181 -> 1139-1146 ms (llama.cpp
  1137).
- `RUSTLLAMA_QUANT_HOLD=0` — let every int8 prefill GEMM quantize its own input again
  (default: q/k/v share one activation quantization, gate/up another — 5 launches per
  layer down to 2; same values).
- `RUSTLLAMA_QK_NORM_ROPE_FUSED=0` — step the prefill block's per-head q/k RMSNorm + RoPE
  back to two kernels (default for head_dim 128: one pass, one warp per row; same values).
- `RUSTLLAMA_PREFILL_QKV_POST=0` — run the prefill block's step between the q/k/v
  projections and attention as six launches again (default for head_dim 128: one kernel
  does q and k norm + RoPE and writes K/V into the device mirror and the host-drain
  staging; bit-identical, graded by `fused:qkv_post`; 8 tokens 7.96 -> 7.67 ms, 16:
  9.09 -> 8.76, 512: 84.5 -> 83.6).
- `RUSTLLAMA_PREFILL_NOSYNC=0` — keep the per-launch device sync in the CUDA eager
  prefill block (default: the layer's ~16 kernels queue back to back on the one
  stream and the block syncs once before the host reads; the phase profiler always
  keeps the per-launch syncs).
- `RUSTLLAMA_NORM_V4=0` — step the CUDA RMSNorm / add+RMSNorm kernels back to the
  scalar 256-thread form (default: one float4 load per thread + warp-shuffle
  reduction — the per-token norms were latency-bound, not work-bound).
- `RUSTLLAMA_PHASE_PROFILE=1` — `model bench` prints a per-phase prefill/decode
  split (device phases + host-side buckets, last run only).
- `RUSTLLAMA_MLX_FAST=0|1` — the fast Metal kernels off / on for every format whose
  pipeline built (default, per format and kernel: the `matvec:mlx_fast:<fmt>` /
  `gemm:mlx_simd:<fmt>` verdicts — `doctor --metal-parity` / `tune --validate-kernels`
  grade each vs the CPU reference over ragged shapes AND time it against the base kernel;
  on only where correct AND faster; fail-closed). `mlx/rsl_mlx_fast.metal`, a metallib of
  its own (`build.rs` compiles it tolerantly: if this toolchain rejects it, the base
  library still ships and every fast probe SKIPs). Q4_K / Q6_K / Q8_0 / Q4_0 and the other
  32-weight-block formats Q5_0 / Q5_1 / Q4_1 / IQ4_NL (one templated lane and dequant,
  `rsl_mv_b32<F>` / `rsl_deq16_b32<F>`; the fifth bits spread into each byte by one
  multiply, IQ4_NL's codebook a constant table), and Q5_K / Q3_K / Q2_K / IQ4_XS (Q5_K on
  Q4_K's lanes, each lane OR-ing its fifth bits in from qh; Q3_K / Q2_K on Q6_K's lane map,
  Q3_K's hmask bit into bit 2 of each byte and its -4 through the activation sums; IQ4_XS a
  lane a 32-weight sub-block through IQ4_NL's codebook): the DECODE
  matvec in the CUDA MMVQ layout (two simdgroups x two rows a 64-thread threadgroup; K-quants
  8 lanes a super-block, 32 weights a lane; Q8_0 / Q4_0 4 lanes a block; the offset /
  minimum terms through the activation sums; `simd_sum` a row) — the base kernels were a
  thread a row — and the PREFILL GEMM on `simdgroup_float8x8` (a 64-row x 32-token tile,
  BK 32, four simdgroups of 16 rows x 32 tokens, weights dequantized to f32 threadgroup
  tiles; from 64 tokens a 64 x 64 tile, `rsl_mlxf_gemm64_*`: BK 16, four simdgroups of 16
  rows x 64 tokens, the activations staged k-major so the B fragments load untransposed,
  the next step's dequantized weights and activations in registers before this step's
  MMAs — each weight dequantized once per 64 tokens. It takes WHOLE tiles only (M % 64 ==
  0): the tokens past the last whole 64 run on the 32-token kernel as a GEMM of their own,
  x and out advanced (`mlxf_gemm_plan` / `mlxf_enc_gemm`); `RUSTLLAMA_MLX_GEMM64=0` the
  32-token kernel alone. Same arithmetic. Q4_K 9216x2560 at 256 tokens 2.61 -> 2.87 TFLOPS,
  3.00 with the whole-tile body's address math hoisted (no bounds left in it); pp512
  Qwen3-4B Q4_K_M 1637 -> 1482 -> 1438 ms, Qwen3.5-4B Q4_K_S 1617 -> 1481 -> 1438 (llama.cpp
  1215 / 1288). The M4's pure-MMA peak measured 3.83 TFLOPS (f32 fragments; f16 3.94), so the
  kernel runs at ~78% of it; with neither the dequant nor the activation reloads in its loop
  (a timing bound, wrong output) it ran 3.34 — the staging, barriers and fragment loads
  themselves. LOST against it (Q4_K 9216x2560 / 2560x9216 at 512 tokens, 3.02 / 2.95):
  BK 32 with every thread dequantizing 2.91 / 2.82; double-buffered tiles, one barrier a step,
  2.66 / 2.49; every thread dequantizing 8 weights a step 2.84 / 2.73 (two simdgroups free of
  dequant overlap it); 8-simdgroup 128 x 64 / 64 x 128 tiles 2.88-2.95; half tiles (the same
  speed as bfloat, but an LLM's outlier activations pass half's range); activations stored as
  half in memory (no faster). BF16 TILES (`rsl_mlxf_gemm64b_*`: `rsl_gemmv_body`'s tile type
  T = bfloat — weights and activations rounded to bf16 as they are staged, bf16 fragments, f32
  accumulators; LOSSY): 3.16 / 3.05 TFLOPS. Per format by the `gemm:mlx_bf16:<fmt>` verdict
  (`doctor --metal-parity`: cos > 0.9999 and max error under 8e-3 of the output's scale — every
  format measured cos >= 0.999997, 2.4-2.9e-3 — AND faster than the f32 tiles by GPU time,
  1.02-1.05x; fail-closed), only where the format's f32 GEMM bit is on;
  `RUSTLLAMA_MLX_GEMM_BF16=0|1` turns every format off / on (`mk::set_fast_bf16_mask`). The
  grouped MoE GEMMs' whole 64-row tiles take it too (`rsl_mlxf_gemmgb8_*` / `gemmgsb8_*`, by
  the same bits; their tails stay f32, as the per-expert launches' 32-token tails do, so
  grouped is still their bits — `probe_moe_prefill_mlx` runs a bf16 pass). The 32-token
  kernel stays f32. pp512 (`--no-head`, M4), f32 -> bf16 tiles: Qwen3-0.6B Q8_0 184.8 ->
  176.9 ms, Qwen3-4B Q4_K_M 1340.5 -> 1290.3, Llama-3.2-3B 1038.5 -> 999.1, Qwen3.5-4B Q4_K_S
  1344.3 -> 1299.8, Gemma 3 1B 273.7 -> 263.9, Granite 3.1 3B-A800M 348.6 -> 336.4 (llama.cpp
  169 / 1214 / 924 / 1288 / 251 / 330); greedy text the same on each, a 567-token prompt
  included. LOST: a BK 32 step in the bf16 kernel (half-size tiles let it fit in the f32
  kernel's threadgroup memory, so half the barriers a MMA; simdgroups 0-1 dequantizing a row's
  32 weights, 2-3 staging the activations) — pp512 Qwen3-4B 1290 -> 1505 ms, Qwen3-0.6B 177.6
  -> 199.6. BX: the PRODUCER of a prefill GEMM group's input (the RMSNorm, the add + RMSNorm,
  the SiLU / GeGLU product) also writes a bf16 copy, which the 64-token bf16 GEMM reads
  (`rsl_mlxf_gemm64x_*`) — bit-identical to rounding as it stages — and stores its f32 rows
  only past the tokens every GEMM of the group reads as bf16 (`RUSTLLAMA_MLX_GEMM_BX=0` off):
  pp512 Qwen3-4B Q4_K_M 1289.8 -> 1227.5 ms, Llama-3.2-3B 999.4 -> 947.0, Qwen3-0.6B Q8_0 177.1
  -> 170.4.
  **GOTCHA (Metal compiler, M4):** of the 16-accumulator shapes
  only 2 x 8 a simdgroup ran well (4 x 4 ~0.55 TFLOPS, 2 x 16 ~0.25), and ANY edge path in
  its store — an 8 x 8 threadgroup scratch with simdgroup barriers, per-lane bounded stores
  through `thread_elements`, even a `continue` past M / N — took the main loop from 2.9 to
  ~2.1 TFLOPS though it never ran; hence the whole tiles. The MMA ORDER matters as much: each
  a fragment over 8 consecutive MMAs (i outer) ran pure MMAs at 3.8 TFLOPS, the same 16 with j
  outer at 0.7. The Q4_K / Q5_K decode lanes take their sub-blocks' 6-bit scales branch-free
  from the 12 bytes as three words (`rsl_q4k_sm2`): the byte form's per-lane branch (g < 2 vs
  g >= 2) split each simdgroup into two passes — 4096x4096 93.4 -> 90.3 us, 9728x2560 146.8 ->
  136.9; Qwen3-4B decode 34.8 -> 36.0 tok/s. The decode block (`rsl_mlx_decode_attn_block_f32`) takes them too
  (`mlx_block_mv`); its probe runs every case on both. Weight offsets must be 4- (Q4_K) or
  2-byte aligned, x 16-byte; else the base kernel runs. The decode block takes every GGUF
  block format the base matvec library has (codes 0..18, `mlx_block_weight_kind`), q/k/v
  biases and the Qwen3 q / k head norms (bias -> head norm -> RoPE, the host order); its
  probe runs a llama-style and a Qwen-style (biases + head norms, mixed Q4_K / Q4_0 / Q6_K
  / Q8_0) layer. The speed half of each probe is GPU time (`MlxMatvecCache::bench_mm`,
  `rsl_mlx_bench_mm`: the launches back to back in one command buffer, timed by its GPU
  timestamps) — timed through `matvec_packed`, a call's ~0.3 ms host round trip outweighed a
  decode matvec; the decode matvec is summed over six shapes (K 1024..4096 and a 32K-row
  head: the base kernel's speed moves with K), the per-shape times in the detail. Validated
  on an Apple M4 (10 cores, 16 GB): every Metal kernel family passes `doctor
  --metal-parity`. GPU time there: Q4_K / Q6_K fast matvecs 4.6x / 5.8x the base kernel,
  the GEMMs 7-27x (2.0-2.3 TFLOPS at 2048x4096x512); the base Q8_0 / Q4_0 matvecs already
  stream ~105 GB/s (of ~120), their fast ones 0.97x / 0.88x and off. The 32-weight formats'
  GEMMs 8.8-10.7x the base kernel (2048x2048 at 128 tokens ~0.44 ms each); their decode
  matvecs Q5_0 1.08x, Q5_1 1.07x, IQ4_NL 1.45x, Q4_1 0.89x (off). Q5_K / Q3_K / Q2_K /
  IQ4_XS: decode 5.0x / 5.5x / 6.2x / 6.2x, GEMMs 21-23x (2048x2048 at 128 tokens 0.44-0.50
  ms) — they had run the base kernels, and a Q4_K_S / Q4_K_M model's Q5_K tensors with them
  (Qwen3.5-4B Q4_K_S: every ssm_out, attn_v and some ffn_down). A Q4_K_M model keeps the
  tensors whose K is not a multiple of 256 in Q5_0 (Gemma 3 1B's 1152: q / k / v / gate /
  up), which had run the base GEMM — a thread a row, every weight read once a token. The IQ
  grid formats IQ3_S / IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ1_M are fast formats 12..18
  (the mask is 64 bits now: decode bits 0..31, GEMM bits 32..63; `FAST_FORMATS`): the decode
  lane a 32-weight sub-block (`rsl_mv_iq_body<F>` over `rsl_iq_dec<F>`), its grid / sign /
  IQ1 tables staged in threadgroup memory once a threadgroup (`rsl_iq_stage`; the GEMMs'
  dequant `rsl_deq16_iq<F>` reads the constant tables) — the tables rustllama-kernels-common
  derives for the CUDA / SYCL int8 decoders (`iq_grids_metal.h`): signs applied to four grid
  bytes at once as `(g ^ m) + (m & 0x01010101)` (no grid value is 0, so no carry), IQ1's `g ±
  1/8` as `sc · (code + off)`, the offset folded through each group's activation sum; every
  GEMM form takes them (32- / 64-token, bf16 tiles, the grouped MoE GEMMs). GPU time vs the
  base kernels: decode 4.1-8.0x (six shapes, IQ1_S 4.06x .. IQ2_XXS 8.03x), GEMMs 20.8-27.7x
  (2048x2048 at 128 tokens 432-447 us, as every other format's — the GEMM body, not the
  dequant, bounds it). Qwen3-4B on the M4 (`--no-head`, pp512 / decode at depth 512, llama.cpp
  in brackets): IQ3_M 19.3 s / 22.4 -> 1291 ms / 41.2 tok/s (~1213 / 39.2), IQ3_XXS 23.0 s /
  22.8 -> 1272 / 44.4 (~1195 / 42.6); Q2_K 1321 / 38.8 (~1235 / 38.7). Greedy text fast =
  base kernels on both IQ models. TRIED AND REMOVED: a
  64-token GEMM tile as 2 x 2 simdgroups of 32 rows x 32 tokens (16 MMAs for 8 fragment
  loads) — ~550 GFLOPS whether its weight tile was f32, half widened to f32 fragments
  (`thread_elements`), or half times f32 fragments (mixed-type MMA); half weight tiles in
  the 64 x 64 kernel, +2-3% (lossy); half x half (activations rounded too), 13% faster but
  it saturated an FFN input (LLM outlier channels pass half's range: the prefill-block
  probe's cos -0.62).
- **Metal device-resident blocks** (`rsl_mlx.mm`). DECODE CHAIN: consecutive dense layers'
  decode blocks encode without a wait, the residual in the stream's chain buffer, and
  `mlx_decode_chain_drain` waits once a token (like the SYCL chain);
  `RUSTLLAMA_MLX_BLOCK_CHAIN=0` commits and waits every layer. The chain's command buffer is
  COMMITTED after its first layer and then every `RUSTLLAMA_MLX_CHAIN_COMMIT` layers (default
  4; 0 = once, at the drain), so the GPU runs the first layers while the host encodes the
  rest — one buffer a token left the GPU idle through all 28 layers' encoding. A block's slab
  (its activations and the norm / RoPE / bias copies) is kept a CHAIN POSITION
  (`mlx_block_slab`), reused next token after the drain's wait — it was a fresh shared buffer
  every layer and token. The q / k / v biases, head norms, RoPE and mirror writes are ONE
  launch, the prefill block's post at one row (`RUSTLLAMA_MLX_DECODE_POST=0`: up to nine
  launches and three barriers), and a chained layer's FFN output is added into the residual
  by the NEXT layer's first norm (add + RMSNorm, one launch; the drain adds the last;
  `RUSTLLAMA_MLX_DEFER_ADD=0`). The model's output RMSNorm and LM head are encoded into the
  chain's LAST command buffer (`rsl_mlx_decode_chain_head`, `accel::mlx_decode_chain_head`:
  the last layer's pending add folded into the norm's launch, the head through `mlx_enc_mm`
  — the fast matvec where its verdict is on; taken where the per-op dispatch would have run
  the head on Metal and no imatrix / LoRA hook wants it; `RUSTLLAMA_MLX_CHAIN_HEAD=0` = the
  drain, a host norm and the head in a command buffer of its own): Qwen3-4B Q4_K_M decode
  37.06 -> 37.6 tok/s (llama.cpp tg64 37.74). TRIED AND REMOVED: gate, up and silu(gate) *
  up as ONE dispatch (each simdgroup its rows of both matrices, then the product): one
  barrier and one launch less a layer, but gate and up no longer ran side by side — 37.5 ->
  37.4 tok/s, and the same loss in the hybrid forward. Qwen3-0.6B Q8_0 on the M4, decode at depth 512: ~100 ->
  105.6 (slab pool) -> 109.5 tok/s (commits); at depth ~16: 119.7 -> 121.1 (post + deferred
  add; llama.cpp tg64 129.6). Without any barrier (`RSL_MLX_NOBAR=1`, WRONG output, a timing
  probe) it ran 134: the eleven barriers a layer cost ~0.8 ms a token; `RSL_MLX_PROF=1`
  prints the chain's wall / encode / GPU time (encoding all 28 layers ~0.27 ms). Within a
  block the stages run on a CONCURRENT encoder with buffer-scope
  memory barriers between dependent stages (`RUSTLLAMA_MLX_CONCURRENT=0` = serial encoders).
  Decode attention is split-KV (a combine pass; head widths 64 / 128 / 256, group <= 8;
  `RUSTLLAMA_MLX_DECODE_SPLIT=0` the one-pass kernel): splits of at least 64 positions
  (`RUSTLLAMA_MLX_DECODE_SPLIT_POS`) and at most 32 threadgroups a call, kv heads x splits
  (`RUSTLLAMA_MLX_DECODE_SPLIT_TG`). On the M4, 32-64 threadgroups decoded fastest at every
  depth 512..8192: uncapped, 8 kv heads ran 128-256 at depth 2048 — Granite 3.1 3B-A800M 104.9
  -> 108.9 tok/s, Qwen3-0.6B 98.5 -> 103.2, Llama-3.2-3B 41.7 -> 42.6; one kv head (Gemma 3
  1B) keeps its 64 positions a split. At depth 8192 (f16 K/V), vs llama.cpp: Qwen3-0.6B 60.9
  (55.2), Qwen3-4B 25.8 (25.9), Granite 76.0. Where its 16-byte K / V loads are aligned it
  runs the SETS kernel (`rsl_mlx_flash_decode_sets_*`): P sets of the group's simdgroups share
  a threadgroup (up to 8, within 32 simdgroups — 16 at width 256), set s taking tiles s, s + P,
  ..., the sets' (max, sum, acc) merged in set order; ~8 threadgroups fill the M4, so its
  `RUSTLLAMA_MLX_DECODE_SPLIT_TG` default is 8 (32 for the one-set kernel) and eight kv heads
  need no split and no combine pass. `RUSTLLAMA_MLX_DECODE_SETS=0` the one-set kernel; graded by
  `attn:decode_split` (GQA 1 / 2 / 3 / 4 / 8, widths 64 / 128 / 256, f32 and f16 caches, plain
  / window / soft-cap). f16 K/V, depth 512 / 4096: Qwen3-0.6B MA4 ~193 / ~107 -> ~198 / ~112
  tok/s, Qwen3-4B MA4 41.0 / 33.3 -> 41.5 / 34.6. `RSL_MLX_PROF=1` splits a decode chain's GPU
  idle (first buffer's start, gaps between buffers, drain wake-up, host time);
  `RSL_MLX_NOBAR_MASK=<n>` drops single barrier sites (timing only — each of a dense layer's
  ten was worth ~3.5 us). Prefill attention runs
  TILED (`mlx_flash_prefill_pso`; one kv head's GQA group shares each K/V tile): at width 64
  the 128-thread kernel (`rsl_mlx_flash_prefill_tiled_*`), at 128 a PAIR-SPLIT one
  (`rsl_mlx_flash_prefill_pair_*`: 256 threads, 32-key tiles, the simdgroups in pairs — each
  half of a pair scores half the tile's keys and multiplies P·V into half the head's dims;
  `RUSTLLAMA_MLX_PREFILL_PAIR=0` the 128-thread kernel), at 256 a QUAD-SPLIT one
  (`rsl_mlx_flash_prefill_quad_*`: 16 rows a threadgroup, each simdgroup of a quad a quarter
  of the dims; the four partial scores summed in a fixed order through threadgroup memory).
  **GOTCHA (M4 registers):** past ~24 simdgroup fragments live a lane — Q and O of a 128-wide
  head in one simdgroup — the kernel fell off a cliff (1.9 -> 0.6-0.8 TFLOPS); splitting the
  dims keeps each simdgroup under it. 512 rows, one layer of Qwen3-4B: 3.67 -> 1.23 ms (9.99
  -> 3.19 at depth 512); at width 256 (Gemma 3, Qwen3.5's attention) 10.07 ms on the
  per-(row, head) kernel -> 1.39. Graded by `attn:prefill_tiled` (widths 64 / 128 / 256, GQA
  1..16) and `hyb_kernel_check`'s ragged many-tile cases; `RUSTLLAMA_MLX_PREFILL_TILED=0` the
  per-(row, head) kernel. Qwen3-4B Q4_K_M pp512 1438 -> 1353 ms (llama.cpp 1214); what is
  left is GEMM time. Over f16 caches at width 128, from 96 new rows (or 32 past 512
  positions), a 64-ROW kernel (`rsl_mlx_flash_prefill_r64_h_d128`: 8 simdgroups each holding
  8 rows whole, K and V staged together as f16 tiles, each tile serving 64 rows;
  `RUSTLLAMA_MLX_PREFILL_ROWS64=0` the pair kernel); the pair kernel over f16 runs float x half
  MMAs with the V tile's loads issued before S, the quad kernel f16 fragments in mixed MMAs. 32
  q / 8 kv heads: 512 tokens 1120 -> 994 us, 2048 16.3 -> 13.0 ms; Qwen3-4B Q4_K_M pp2048 5283
  -> 5160 ms (llama.cpp 5225.6). `attn:prefill_tiled` grades the f16 forms. The
  PREFILL BLOCK (`rsl_mlx_prefill_block_f32`, `accel::try_prefill_block_mlx_f32`) runs one
  dense layer over the chunk as ONE command buffer: RMSNorm, q / k / v GEMMs, a fused post
  (bias, head norm, RoPE — interleaved or half-split — q in place, K / V into the f32
  mirrors), the tiled flash prefill, o, add + RMSNorm, gate / up, SiLU·up, down, the residual
  add, one commit + wait. The residual stays in the stream's buffer between layers
  (`keep_hidden` / `hidden_resident`, fetched by `fetch_resident_prefill_hidden_mlx_f32`); the
  chunk's K/V rows are copied from the host-visible mirrors into the host slabs after it.
  Every block format the decode block takes, f32 or f16 host K/V. Gate: the
  `attn:dev_prefill_block_mlx` verdict (`doctor --metal-parity`: a llama-style interleaved
  Q4_K layer and a Qwen-style mixed-format one with biases + head norms, 40 rows after 5, with
  window / soft-cap cases, base and fast kernels; residual graded by worst |err| / max |ref|,
  the mirror rows by cosine, a kept residual bit-identical to an unkept one) — a rule, not a
  perf A/B; `RUSTLLAMA_MLX_PREFILL_BLOCK=0|1`. `RSL_MLX_PROF=1` prints each block's encode and
  GPU time; `RSL_MLX_PROF=12` commits and waits at every stage boundary and sums each stage's
  GPU time (timing only — it never chains). Qwen3-0.6B Q8_0 on the M4 (`--no-head`): pp512 456 ms (per-op) -> 354 (tiled
  attention) -> 246 (prefill block; llama.cpp ~169); the block is GPU-bound (8.5 of ~8.9 ms a
  layer), its f32 simdgroup GEMMs at ~2.1 TFLOPS. Under the unified K/V with the residual kept,
  the prefill blocks CHAIN (`GenExtras::chain`, act bit 3): each layer's command buffer is
  committed and not waited — the K/V rows are already in the host slabs, the residual in the
  stream's buffer — so the GPU runs layer l while the host encodes l + 1. The norm / bias /
  RoPE copies a block writes go to a 3-slot ring of small buffers (`pf_sm`), a slot reused only
  once the command buffer that last read it is done; every outstanding buffer (`pf_out`) is
  settled by a fetch, the MoE call, a non-resident block, `rsl_mlx_prefill_settle` (the
  forward's drop guard, `accel::settle_prefill_mlx`, on any exit) or the stream's destroy, and a
  failed one fails the settle. `RUSTLLAMA_MLX_PREFILL_CHAIN=0` waits every layer. Bit-identical
  (the kept-residual probe runs four layers chained). Qwen3-0.6B Q8_0 pp512 193 -> 184.7 ms,
  Qwen3-4B 1352 -> 1339. The generic forward's Metal prefill (Gemma) chains too (see the SYCL /
  Metal generic forward). TRIED AND REMOVED: the FFN activation as the up GEMM's epilogue —
  the gate GEMM first, then the up GEMM (the 64- and 32-token fast kernels, a GLU form of each)
  storing act(gate) · (W x) straight from the gate's output: one pass, one barrier and the up
  buffer's write and read less a layer, in the prefill block and the hybrid forward. Every
  model's prefill took 1.37-1.54x as long, pp512 ms: Gemma 3 1B 272.5 -> 420.0, Qwen3-0.6B 182.6 -> 250.8,
  Qwen3-4B 1331 -> 1952, Qwen3.5-4B 1339 -> 1870. Far more than gate and up no longer running
  side by side could cost; most likely the 64-token kernel's store GOTCHA under
  `RUSTLLAMA_MLX_FAST` (any change to its store slowed its main loop), not isolated.
- (No env var) **MoE tiered-expert engine — AUTO on CUDA, no knob.** A MoE model
  on a CUDA box automatically promotes its hottest experts (usage-ranked from the
  per-model sidecar) into the GPU's device (managed) memory at load so they run
  GPU-resident regardless of the `n_gpu_layers` layer cutoff (the lifted dispatch
  in `accel.rs`). Budget = the `auto` projection: free VRAM at load − non-expert
  weights − a **KV-mirror-aware margin** (the flash-decode KV mirror's bytes for
  the active kv_dtype, min 1 GiB, covering the device context + scratch + frag),
  capped at total expert bytes. No env var: the tier self-limits — a failed VRAM
  query or a tiny/unified GPU yields budget 0 → no promotion. Auto-enables on
  **CUDA** (managed memory) OR a **dedicated SYCL GPU** (Intel Arc/PVC, USM —
  `sycl_dedicated_vram_bytes`, total-VRAM proxy since SYCL has no free query;
  WRITE-BLIND, no dedicated-SYCL HW to validate). Inert off GPU, on unified /
  integrated iGPUs (Iris Xe — `is_integrated` → no promotion, USM is host-backed
  there), and on Apple MLX (unified memory → the device tier is a no-op by
  construction: no dedicated VRAM to promote into).
  Safe-by-construction: managed memory oversubscribes to host-paged UVM + no-double
  promotion, so an over-estimate degrades to "slower", never OOM/wrong-answer.
  Device-cache + KV-mirror state is reset on every model load so reloads (the
  KV-dtype sweep, multi-model serve) don't reuse a stale host-addr-keyed buffer.
  Validated on-device (RTX 2000 Ada, Qwen3-30B-A3B: 5.25→~12.86 tok/s coherent,
  with the autotuner's 100%-coherence-gated q4_0 KV). (Removed env var:
  `RUSTLLAMA_MOE_VRAM_EXPERT_MB` — the tier is unconditional now.) Skipped under
  a ≥2-GPU pipeline split: the stages hold every expert of their layers already,
  and the tier's promotion would land on GPU 0 alone. Wherever the expert placement
  below applies (CUDA, not expert-parallel mode) it takes its place.
- `RUSTLLAMA_MOE_DEVICE_PLAN=0` — put a MoE model on CUDA through the managed tier above
  again (default, not in expert-parallel mode: **MoE expert placement**,
  `plan_moe_host_experts` in the engine; over SEVERAL GPUs `plan_moe_pipeline` in
  `multi_gpu.rs`). OVER EVERY ALLOWED GPU (the CUDA devices `RUSTLLAMA_DISABLED_GPUS` /
  `[inference].disabled_gpus` leave, ≥2; `multi_gpu` unset / `auto` / `pp`): where the
  model does not fit one GPU (or `pp` asks), the load splits the layers into contiguous
  per-GPU stages AND keeps the fewest leading layers' experts on the host that make the
  split fit (each GPU's budget = its free VRAM − the 512 MiB reserve; a layer costs its
  dense weights + its K/V mirror + its experts unless they are host-side; the head stage
  holds the LM head, the host layers' stage the one staging buffer). The split is
  budget-proportional (`balance_stages`), else a greedy fill where that is what fits.
  The engine installs it as the pipeline plan (`auto_place_heat`, measured perf or not);
  host layers run exactly as on one GPU, on their stage's GPU (the staging claim is per
  device). Qwen1.5-MoE Q4_K_M on 2× RTX 3070 Ti: no host layers needed — pp512 7076,
  decode 222 tok/s, 4978 / 5224 MiB; 6 host layers pinned: pp512 1899, decode 104.7,
  4444 / 4080 MiB; greedy text the same as the old pipeline path (all experts on GPU)
  and as one GPU's (CPU experts), respectively — the two differ at a W8A8 near-tie, as
  CPU vs GPU experts always did. The AUTO window then sums the GPUs' free VRAM
  (`AutoCtxFit::devices`: the fixed overhead once per GPU). ON ONE GPU: every layer
  runs on the GPU — serve and `model bench` put all of them there, LM head included
  (`accel::moe_device_plan`) — and the routed experts of as many layers as fit are plain
  device weights in the weight arena: free VRAM − every non-expert weight − the K/V
  mirror − a 512 MiB working reserve (`RUSTLLAMA_MOE_DEVICE_RESERVE_MB`) − one layer's
  staging buffer once any layer stays on the host. The LAST layers get the GPU; a prefix
  keeps its experts in host RAM (`RUSTLLAMA_MOE_HOST_LAYERS=<n>` pins it). Why: the
  managed tier put experts in managed memory the decode step graph cannot read, so a
  model one layer too big ran EVERY MoE layer on the per-token host path (Qwen1.5-MoE
  Q4_K_M, 9.5 GB, on an 8 GB RTX 3070 Ti: 15 tok/s decode, 53 tok/s prefill).
  DECODE: a host layer stays inside the step graph — after the device router the
  capture forks onto a second stream that copies the normed row + picks down, runs the
  CPU W8A8 experts as a HOST NODE (`cudaLaunchHostFunc`, `moe::moe_routed_host`) and
  copies their sum back while the main stream runs the shared expert; one graph launch
  a token still. PREFILL: a host layer's chunk of at least `RUSTLLAMA_MOE_STREAM_MIN_ROWS`
  rows (default 64; 0 = always, a huge value = never) STREAMS the layer's experts: the
  device prefill block queues the copy of its gate / up / down expert tensors into ONE
  staging buffer before its attention (`StepMoe::host` means "staged" in prefill;
  `moe_stage_begin`), the grouped device-sorted expert GEMMs read them through a staged
  pointer table, and the next layer's copy waits on the buffer's free event. A shorter
  chunk runs attention in the block and the experts on the CPU after it (64 is where
  the two broke even: pp64 200 vs 192 tok/s). **GOTCHA (GeForce):** no read-only
  `cudaHostRegister` (`cudaDevAttrHostRegisterReadOnlySupported` = 0), and a plain
  register of the GGUF's read-only mapping fails (invalid argument) — so the copies go
  through `MoeStager`: a thread + helpers memcpy each layer's experts into a 3 x 4 MB
  page-locked ring, each slot's DMA fenced by its own event
  (`RUSTLLAMA_MOE_STAGE_THREADS`, default 3, the copying threads — 2 / 3 / 4: pp512 1440
  / 1432 / 1411, pp2048 2476 / 2525 / 2501); where registration succeeds
  (`HostRegistration`) the DMA reads the mapped weights directly. H2D measured ~7 GB/s
  pageable, ~10.5 through the ring, 12 pinned. Qwen1.5-MoE Q4_K_M on one RTX 3070 Ti, 9
  of 24 layers' experts on the host, ctx 4096 (`--repeats 3`): pp512 307 (CPU experts)
  -> 1039 (pageable copies) -> ~1430 tok/s, pp2048 ~2520, decode 77 -> 90 with the huge
  pages below (llama.cpp `-ncmoe 9`: 1009 / 76.2; `-ncmoe 8` 1113 / 81.7 at llama-bench's
  small context); host anon ~270 MB (llama.cpp 373 — the host experts stay file-backed in
  both). Greedy text identical streamed vs CPU experts. HOST EXPERTS ON 2 MiB PAGES
  (`rustllama-models/src/huge_pages.rs`, `LlamaModel::huge_page_moe_host_experts`, before
  `set_moe_host_experts`): the host-expert matvecs read every picked expert once a token,
  and from 4 KiB file pages they stopped at ~28 GB/s on the 10-core Broadwell whose 2 MiB
  pages read at ~44 (a page walk every 4 KiB; ten threads or twenty, the same). IN PLACE
  first: the range's whole 2 MiB pages are advised `MADV_HUGEPAGE` and faulted in
  (`MADV_POPULATE_READ`) — where the filesystem keeps large page-cache folios (ext4 from
  Linux 6.16, XFS) the readahead reads 2 MiB folios and each maps by one PMD entry; still
  file-backed, shared, reclaimable, nothing added. `/proc/self/smaps` `FilePmdMapped`
  says whether it took; a range the cache already held in small folios (read before the
  advice) is dropped (`MADV_DONTNEED` + `POSIX_FADV_DONTNEED`, only a read-only file
  mapping with no private pages) and read again — once: the folios outlive the process,
  and the next load maps them at once (Qwen1.5-MoE's 3 GB: +11 s that one load on this
  box's disk). What does not come up huge is COPIED into anonymous memory advised before
  it is written, where the copy fits the zero-copy spill rule (the same speed, +the bytes
  in anon: 3.2 GB; a copy page-locks on GeForce, so prefill DMAs straight from it — no
  faster than the ring, the same text). `RUSTLLAMA_MOE_HOST_HUGE=0` leaves the mapping
  alone, `=file` in place only, `=copy` copies; default both, on Linux with THP not
  `never`. GOTCHA: huge folios persist in the page cache, so after one load an `=0` run
  maps them huge too — clear the file from the cache for a 4 KiB baseline. The plan is
  PER MODEL (`LlamaModel::
  set_moe_host_experts` / `moe_host_expert_layer`; the engine reports it as
  `moe_expert_placement`): its host experts are registered with the dispatch by ADDRESS
  (`accel::MoeHostExperts`, read by `weight_forced_to_cpu` — two loaded models share
  tensor names), and each model holds a claim on the one staging buffer
  (`accel::MoeStageClaim`: sized to the largest live claim, freed with the last), so a
  second model loaded beside it leaves its placement alone. **GOTCHA:** `model bench` has
  no warmup run — at `--repeats 2` the median held run 1's weight upload; use 3.
- `RUSTLLAMA_DEV_STEP_MOE=0|1` — keep MoE layers off / force them onto the CUDA
  whole-decode-step graph (default: the `step:moe` verdict, fail-closed). A MoE
  layer runs in the step graph as router + top-k ON THE DEVICE (CPU semantics:
  descending score, ties to the lower index; softmax or sigmoid, renormalize,
  scale, optional selection bias), the shared expert (sigmoid-gated for
  Qwen2-MoE), and the picked experts' gate/up and down matvecs indexed through
  per-layer device tables of every expert's matrix — the SAME per-expert device
  copies the per-expert matvec path uploads (a whole-tensor upload held every
  expert twice and collided with expert 0's key). The step needs every expert of
  its layers resident, so it takes a MoE model fully on GPU(s); under a pipeline
  split each GPU runs its own stage's step graph (`step_stages` in
  `llama_arch.rs`), hidden handed over through the host. q/k/v biases ride the
  step graph too. Qwen1.5-MoE-A2.7B on 2× RTX 3070 Ti (`multi_gpu = "pp"`):
  decode 3.9 → 143 tok/s, greedy output identical to the per-layer path. The step's
  router runs 1024 threads wide (`moe_route_one_kernel`: 8 threads a logit, float4 loads,
  the same bits — one 256-thread block on one SM was 45 us a layer) and the Q8_0 / Q5_0 /
  Q4_0 expert downs 8 lanes a block, two rows a warp (`moe_step_down_q32_kernel`,
  reassociated; the lane-per-weight form was load-pipe bound, 68 → 30 us): 154 → 206
  tok/s (llama.cpp 219). The Q4_K expert gate/up runs in the MMVQ layout, two rows of
  gate and up a 4-warp block (`moe_step_gate_up_mmvq_kernel`; 36.3 → 30.7 us a layer;
  `RUSTLLAMA_MOE_GU_ROWS=0` the warp-per-row kernel again, `1|2|4` the rows a block):
  206 → 211.
  Pipeline stages are now split BUDGET-PROPORTIONALLY (`balance_stages` in
  `multi_gpu.rs`; the greedy fill packed GPU 0 to its budget and OOM'd it), and a
  weight the plan puts on another GPU never falls through to GPU 0's cache
  (`plan_routes_off_default`; the fused expert gate/up matvec runs on its layer's
  GPU).
- `RUSTLLAMA_MOE_PREFILL_GROUPED=0` — prefill a MoE layer token by token again
  (default: the chunk is routed once and its rows grouped by expert, each picked
  expert running ONE batched GEMM over its rows — `moe_chunk_prefill_applies`). On
  CUDA the whole MoE layer runs inside the device-resident prefill block
  (`moe_ffn_prefill_resident`): router + top-k on the device, the picks downloaded
  and counting-sorted into per-expert row groups on the host, then gather → each
  expert's gate/up (one grouped SwiGLU launch) + down → shared expert → weighted
  combine on the device; q/k/v biases ride the block too. The experts use the decode
  step's per-expert device copies (`StepMoe::expert_slices`) and never take a GEMM
  path that keeps a repacked copy (Q8_0 int8-TC, Q6_K via Q8_0 — a second copy of
  every expert does not fit). Q5_0 weights (Qwen1.5-MoE's expert downs) have their
  own f32 GEMM (`gemm:q5_0_f32` verdict, ~10x the batched matvec). Under a pipeline
  split each layer's block runs on its stage's GPU (`hidden` crosses stages through
  the host) and numbers that GPU's K/V mirrors within the stage, as the decode step
  graph does (`pipeline_stage_local`) — with model-wide numbers every request threw
  the decode mirrors away. Qwen1.5-MoE-A2.7B on 2× RTX 3070 Ti: pp512 7.55 s →
  0.32 s, decode 130 → 141 tok/s (the prefill leaves the decode mirrors filled).
  `RUSTLLAMA_GEMM_MOE_GROUPED=0|1` — run that layer's experts one launch per expert
  again / force the grouped form (default: the `gemm:moe_grouped` verdict, correct AND
  faster): every picked expert's gate + up is ONE register-direct Q4_K launch (a
  device table of the experts' weight pointers + 16-row tiles of each expert's row
  run, `moe_expert_tiles`), and every expert's down ONE f32 Q8_0 / Q5_0 launch over
  the same tiles — bit-identical down, gate/up within the register kernel's K-split
  rounding; pp128 207 → 86 ms, pp512 313 → 210 ms. `RUSTLLAMA_GEMM_MOE_DOWN_W8A8=0|1`
  — those grouped downs on the f32 GEMM again / force int8 (default: the
  `gemm:moe_down_w8a8` verdict): int8 tensor cores straight off the raw Q8_0 / Q5_0
  blocks (`moe_legacy_w8a8_reg_kernel`: each lane decodes one block of its rows into a
  warp-private slab — word-aligned loads funnel-shifted, Q5_0's high bits and −16 rebuilt
  four values at a time; no repacked copy). LOSSY (int8 activations), graded against the
  f32 GEMM over int8-round-tripped activations; pp128 86 → 38 ms, pp512 211 → 96 ms.
  `RUSTLLAMA_MOE_DEV_SORT=0|1` — sort the layer's rows by expert on the host again / force
  the device sort (default: the `moe:dev_sort` verdict, exact vs the host counting sort;
  only where both expert GEMMs run grouped): `moe_sort_rows_kernel` writes perm / combine /
  the grouped launches' tiles (padded with empty records, so no count comes back), the
  layer never syncs, and the picks reach the expert-usage sidecar by an async download
  read a layer later — the per-layer picks download, host sort and table uploads stalled
  behind the K/V drain (~650 us of idle GPU a layer). The prefill router
  (`moe_route_rows_kernel`) runs 8 rows a block, an 8x8 register tile of logits a warp,
  router + rows cp.async-staged, top-k a warp per row — the same bits as the decode
  step's one-block-per-row router (176 → 53 us a 512-token layer). pp512 96 → 78 ms
  (llama.cpp ~80), pp128 38 → 32 ms.
  `RUSTLLAMA_MOE_GU_SWIGLU=0` — store the grouped expert gate and up and run `silu(gate) *
  up` as its own pass again (default: the grouped gate/up launch's warps hold 16 rows of
  gate AND the same 16 of up, store `silu(gate) * up` directly — the dense grouped SwiGLU's
  epilogue, bit-identical — and quantize their input straight from the unsorted rows
  through the sort's permutation, `q4k_quant_act_gather_kernel`, so the gathered f32 copy is
  never written). `RUSTLLAMA_MOE_GU_CF3=0` — every expert's rows in 16-row records again
  (default: an expert's rows go in 24-row records — three token fragments a weight pass,
  for gate/up and the int8 down alike — where `125 * ceil(c/24) < 100 * ceil(c/16)`;
  `_CF3_COST=<n>` moves the 125, `_CF3_MODE=0` the mixed cut, 24-row records plus a 16-row
  rest, which reads a split expert's weights twice). pp512 78.3 → 74.1 ms, pp128 32.6 →
  31.9; head to head pp512 73.4 vs llama.cpp 79.0, pp128 31.6 vs 36.5.
- The prefill block's q/k/v BIASES (Qwen1.5/2/2.5) ride the fused qkv-post kernel
  (`RUSTLLAMA_PREFILL_QKV_POST`): added to each row as it is loaded, no separate
  `add_bias_rows` pass of q, k and v (three launches a layer, ~19 us each at 512 tokens).
- (Removed) `RUSTLLAMA_FP4_TC` / `_FP8_WGMMA` / `_FP8_WGMMA_TMA` / `_SYCL_XMX`:
  the Blackwell/Hopper tensor-core + Intel XMX/DPAS GEMM paths now **auto-enable
  per device** via an on-device self-check (`tune --validate-kernels` →
  `kernel_verdicts`), not env flags. The XMX kernel is always compiled now
  (`build.rs` always emits `-DRSL_SYCL_XMX`; safe on non-XMX GPUs — JIT `spir64`,
  only launched when capable + verdict-enabled).
- (Removed, P5b) `RUSTLLAMA_MOE_GATE_UP_FUSED` / `_MIXED_PRECISION_MATVEC` /
  `_FUSED_OUT_PROJ_NORM` / `_SAMPLER_GPU` / `_USM_KV` / `_GPU_DEQUANT`: these
  default-off GPU fusions/paths now **auto-enable from an on-device verdict**
  (fail-closed), not env flags. MoE gate+up fused → per-dtype `fused:<dtype>`
  (the Iris-Xe/OpenCL garbage incident now auto-detects as MISCOMPUTE → stays
  off); mixed-precision matvec → per-dtype `matvec_f16in:<dtype>` (graded vs an
  f16-roundtrip ref AND perf-gated); GPU sampler → `sampler:gpu` (correct AND
  faster); USM KV → `kv:usm` (perf; banked by `collect_kv_usm_verdict` — a
  persistent-USM-vs-host-restage decode A/B, HW-gated to a dedicated SYCL GPU,
  write-blind off Arc/PVC); GPU
  quantize-dequant → `dequant:gpu` (the `quantize` cmd reads it and passes the
  decision into the toolchain-free gguf pipeline). `fused_out_proj_norm` is
  fail-closed OFF until its composite `fused:out_proj_norm` verdict lands (P6).
  The imatrix command forces all fusions off via
  `rustllama_engine::set_fusions_disabled(true)` (was `set_var(...,"0")`).
- (Removed env gating, T4-related) the verdict self-heal now keys on
  `rustllama_tuner::kernel_build_id()` = `{version}+{sycl}+{cuda}+{mlx}` kernel-
  source FNV hashes (each kernel `build.rs` emits `RSL_<B>_KERNEL_HASH` →
  `KERNEL_HASH` const, through `rustllama_kernels_common::build_support::
  kernel_hash`), so an **intra-version kernel source edit auto-re-runs**
  `tune --validate-kernels` on next load — no manual `tune --validate-kernels`
  (the GOTCHA that it keyed on `CARGO_PKG_VERSION` alone is fixed). The hash also
  covers the GENERATED headers the kernels include (the IQ tables from
  rustllama-gguf's sources, `rsl_formats.h`): an IQ grid fix there changed every
  backend's kernels but not their hash before.
- Perf levers (production CPU-path recipe): `SYCL_DISPATCH=0`, `LOCK_RAM_MB`
  (also an `[inference]` key), `TERNARY_FASTDOT=1`, `PROFILE_HYBRID_PREFILL`.

## Conventions

- Match the surrounding code's comment density, naming, and idioms. This tree
  comments the *why* (hardware quirks, format constraints) heavily — keep that.
- Keep committed files free of personal paths / machine names (the repo was
  scrubbed for public release).
- No `llama.cpp`, no copyleft deps — the runtime is clean-room and permissively
  licensed; keep it that way.
