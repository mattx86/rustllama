# Qwen4 Heat-Tier Expert Cache — Implementation Plan

Goal: close the Qwen4-35B-A3B decode gap (rustllama ~11 tok/s vs Strata 26-35) by adding a
Strata-style heat-based VRAM expert tier with eviction. The bottleneck is `moe (host)` CPU
matvec over 16 host-expert layers = 40% of decode time.

## Why this exists

Qwen4-35B-A3B places 16 expert layers on host CPU (raw `plan_multi` VRAM fit). Every decoded
token runs a CPU matvec over those layers' experts. Strata instead keeps a VRAM-resident tier
of "hot" experts and lets the GPU compute them, reading only the misses from host RAM.

Measured in Strata (`expert_cache.hpp`): the CPU expert pool is 663.6 MB/token at ~40 GB/s
= 16.2 ms on a ~53 ms token — 96% exposed because the residual chain is serial. The only way
past it is to stop reading those bytes: put some experts in VRAM, compute them on GPU.

## Strata's algorithm (the blueprint)

Source: `engine/include/strata/core/{expert_cache.hpp, ink_expert_policy.hpp}`,
`engine/include/strata/program/adapt_decay.hpp`, `engine/include/strata/core/low_vram_rules.hpp`.

### 1. VRAM tier = fixed slot arena + residency table (`ExpertCache`)
- Allocate `n_slots * blob_bytes` of DEVICE memory once, plus a `n_layers * n_expert`
  residency table mapping `(layer, expert) -> slot index` or `-1` (not resident).
- Slots sized against MEASURED steady-state free VRAM (live run), NOT startup assumptions.
  Strata: 6414 MiB free at steady state vs 5413 MiB for 4105 slots — fits with ~1 GB spare.
- **Per-layer admission** (`set_per_layer_admission`): layer `l` may only use slots
  `[l*q, (l+1)*q)` where `q = slots/n_layers`. Without this, arrival-order admission fills
  the cache entirely inside the first position's layers (~26 layers of position 0) and hits
  collapse to 2.97%. With it, 8 slots/layer is worth 21.4%, 64 slots/layer worth 70.4%.
- The base cache does NOT evict — `admit` returns `-1` when full. Eviction is the adaptive
  tier's job (below), because "eviction policy is a measured question."

### 2. Heat = decayed routing usage count (`InkExpertPolicy`)
- Every routed expert adds +1.0 to its `usage` each time it fires. (Middle layers that run
  3 passes/token count up to 3x.)
- After each adaptation round, ALL usage is multiplied by `decay` (default 0.7). This makes
  the tier forget old routing and track current hotness.

### 3. Swap round (the eviction/promotion policy)
Run every `adapt_every` positions (default 4). One `round()`:
- Candidates: non-resident experts with `usage >= usage_floor` (2.0), sorted hottest-first.
- Targets: resident slots sorted coldest-first (empty slots count as usage -1, take anything).
- Swap candidate `c` into slot `s` (owner `v`) only if `usage(c) > usage(v) + min_gain` (1.5).
  Since both lists are sorted, the first failure breaks the loop (nothing further can win).
- Cap: at most `swaps_cap` (96) swaps per round. Dampened for tiny caches:
  - `< 12.5%` of experts resident -> cap 16
  - `< 25%` resident -> cap 32
  (anti-PCIe-thrashing: a tiny cache swapping 2000+ blobs/session regresses decode 14-26%)
- **Pinning**: the top `pin_frac` (25%) of the starting order are pinned and never move.
- A round only PLANS: it returns the swap list and updates its own resident picture. The
  caller copies bytes and flips the table LATER, between tokens — never inside one token
  (all passes of a token must see the same experts).

### 4. Async execution
- Swaps run on the adaptive tier's thread while the GPU commits/drafts.
- Swap-IN: copy the expert's bytes from host RAM into its VRAM slot (GPU stream).
- Swap-OUT: copy the evicted expert's bytes back from VRAM into an exchange buffer, so the
  CPU can compute `out` from RAM while the swap is in flight; `commit_exchanges` moves them
  into `in`'s place in RAM once the swap lands. The RAM copy then again holds exactly the
  experts no core slot does, and no swap reads the file.
- With a layer split (multi-GPU), each cache owns its layers; the copy-back reads the owning
  card's cache on that card's stream.

### 5. VRAM sizing rules (`low_vram_rules.hpp`)
- Non-vision reserve: 480 MiB on <= 8.5 GiB cards, 550 MiB on <= 12.5 GiB (recovers 120-200 slots).
- Windows WDDM discrete GPUs keep a hard post-load free-VRAM floor (1280/960/640/448 MiB by size).
- L3 CPU prefetch auto-on when VRAM <= 13 GiB, > 50% experts in host RAM, >= 8 CPU workers.

## rustllama integration points

Current expert compute path (Qwen4):
```
moe() [qwen4_arch.rs:2104]
  -> moe_dev()            (GPU path, device-resident experts)
  -> run_routed / run_routed_with_cache [gen_arch.rs]
     -> experts_one_row   (gate/up/down per expert)
        -> mm / mm_rows   (dispatch via accel.rs)
```
Dispatch decides CPU-vs-GPU by `weight_forced_to_cpu(&tensor)` — ADDRESS-based
(`MOE_HOST_RANGES` registered by `MoeHostExperts::register`).

Primitives available:
- `upload_bytes_to_device(bytes) -> Option<Storage>` (accel.rs:23026) — CUDA managed / SYCL USM.
- `device_free_bytes(d)` — per-device free VRAM.
- `set_current_layer_idx(li)` — gates GPU matvec blocks by layer cutoff.
- Existing expert registry (`register_layer_experts`, accel.rs:7496) captures spill metadata
  (dtype, n_elems per gate/up/down) + layer pool ranges — but NOTHING consumes it for
  runtime heat/eviction yet. That's the gap this work fills.

### Plan (phased)

**Phase A — heat tracker (pure host, no GPU, testable without a card)**
- New module `crates/rustllama-models/src/expert_heat.rs`: port `InkExpertPolicy` —
  usage counts, decay, swap-round planner. Pure Rust, unit-tested against the C++ semantics.
- Wire `record_routing` (already called in `moe()`) to feed the heat tracker instead of /
  alongside the existing LRU cache.

**Phase B — VRAM slot arena + residency table**
- New `ExpertTier` struct: allocate device memory for `n_slots` slots, residency table,
  per-layer admission. Size against measured free VRAM at load.
- Promotion: on a swap-in, `upload_bytes_to_device` the expert's gate/up/down into its slot;
  register the slot address so `weight_forced_to_cpu` routes it to GPU.
- Demotion: copy evicted expert back to host RAM (exchange buffer), unregister from GPU.

**Phase C — async swap driver**
- Run swap rounds every N tokens on a background thread (or between decode steps).
- Copy bytes on the GPU stream; flip residency between tokens, never inside one.
- Multi-GPU: each card's tier owns its layers; copy-back on the owning card's stream.

**Phase D — sizing + anti-thrash + validation**
- Port `low_vram_rules` reserve/dampen logic.
- Parity probe: heat-tier decode output == host-path decode output (same greedy text).
- Benchmark on box (2x3070 Ti) via gpu-window; target Strata's 26-35 tok/s.

## CRITICAL FINDINGS (resolved 2026-12-31)

### F1. Qwen4 has NO existing GPU-promotion tier — the LlamaWeights machinery does NOT apply
`LlamaWeights::promote_experts_to_device` (llama_arch.rs:1994) is a LOAD-TIME, whole-block,
static-residency promotion driven by a persisted sidecar's rank. It operates on `moe_blocks`.
**Qwen4 has no `moe_blocks`** — it uses its own `Moe` struct (`qwen4_arch.rs:468`) with
per-expert `gate/up/down: Vec<Tensor>`. So the existing tier never engages for Qwen4. That is
exactly why `tune --moe-vram-margin` was SKIPPED and 16 layers stay on host.

### F2. Qwen4's only expert cache today is HOST-RAM (gguf_expert_cache), not VRAM
`qwen4_arch.rs:1080-1086`: a `GgufExpertCache` with a 4 GB budget keeps "hot" experts resident
in **system RAM** (LRU via `record_routing`). Cached experts still run CPU matvec — it avoids
re-decoding from GGUF, not the CPU compute. This is NOT a GPU tier. (The deadlock fixed in
514f55a was here.)

### F3. Qwen4 forward runs each layer ONCE per token — no ×3 pass multiplier
`run_rows` (qwen4_arch.rs:1501) iterates `self.layers` once. Strata's "×3 for middle layers"
heat weighting does NOT apply. Heat model simplifies to: usage += 1.0 per routing, decay 0.7.

### F4. Promotion primitive already exists and is purpose-built
`upload_bytes_to_device` (accel.rs:23020) → `upload_bytes_to_cuda_managed` (22979): "Used by
the MoE tiered-expert tier to promote a hot expert into VRAM." Returns a device `Storage`
(managed memory, CPU-mappable, prefetched to GPU). One allocation per call (not a sub-allocated
arena) — fine for per-expert promotion; an arena would be an optimization.

### F5. The routing gate flips automatically on promotion — no dynamic range bookkeeping
`weight_forced_to_cpu` = `moe_host_expert_weight(t)` OR `tensor_forced_to_cpu(name)`.
`moe_host_expert_weight` (accel.rs:7944) returns false at its FIRST check if the tensor's
storage is NOT host-addressable (`CpuOwned`/`MmapBorrowed`) — device storage short-circuits
before the address-range scan. So **swapping an expert's `Storage` host→device automatically
routes it to GPU**; demotion (device→host) needs the address re-added to `MOE_HOST_RANGES`
(a simple write). No complex dynamic registration needed for promotion.

### F6. `moe_tier_active()` gate + non-promoted→CPU routing already exist
`set_moe_tier_active(true)` (accel.rs:4589) arms "route NON-promoted expert views to CPU"
(accel.rs:4593). The LlamaWeights tier uses this. A Qwen4 tier can reuse the same gate + the
`upload_bytes_to_device` producer; only the ranking source and the eviction driver are new.

## Approach decision

Two options (see below). Recommendation: **Approach A** (Qwen4-specific heat tier in
`qwen4_arch.rs`), because Qwen4's `Moe` dispatch is structurally different from `LlamaWeights`
(per-expert Vec<Tensor> + its own `moe()` forward), and forcing it through the LlamaWeights
block machinery would be a larger, riskier refactor than a focused tier.

### Approach A — Qwen4-specific heat tier (RECOMMENDED)
Port Strata's `InkExpertPolicy` + slot residency into `qwen4_arch.rs`:
- New `expert_heat.rs`: usage counts, decay, swap-round planner (pure host, unit-tested).
- In `Moe`/`Qwen4Model`: a VRAM tier holding promoted experts' device `Storage`s.
- Promotion: on swap-in, `upload_bytes_to_device` the expert's gate/up/down; replace the
  `Moe.gate[e]/up[e]/down[e]` tensors' storage (or hold a side map) so `mm` routes to GPU.
- Demotion: copy back to host RAM, re-register address in `MOE_HOST_RANGES`.
- Drive swap rounds every N tokens between decode steps (never inside one).

### Approach B — generalize the LlamaWeights tier to Qwen4
Adapt `promote_experts_to_device`/`moe_blocks` to work with Qwen4's `Moe`. Reuses more
existing code but requires restructuring Qwen4's expert storage to match `moe_blocks`' shape
— a bigger refactor of the hot forward path.

## Open questions — RESOLVED (see F1-F6 above)
1. Arena sub-allocation: NOT needed initially — `upload_bytes_to_device` does one managed
   alloc per expert; an arena is a later optimization if per-alloc overhead matters.
2. Dynamic address registration: promotion needs NONE (device storage short-circuits the gate);
   demotion needs a simple `MOE_HOST_RANGES` re-add. RESOLVED by F5.
3. Qwen4 pass count: layers run ONCE per token — no ×3 heat weighting. RESOLVED by F3.

## Remaining design questions (before Phase B)
- Where to hold promoted device tensors: replace `Moe.gate/up/down` storage in place, or keep
  a side `HashMap<(layer,expert), DeviceStorage>` consulted by the dispatch? (In-place is
  simpler for the gate but mutates shared `Moe`; side map avoids that.)
- ~~Multi-GPU device targeting~~ RESOLVED: see "Device-targeting fix" below.
- Budget sizing: how much VRAM for the tier? Strata sizes against measured steady-state free
  VRAM; rustllama's `plan_multi` already reserves GPU_RESERVE. Need a Qwen4-specific expert
  budget that leaves room for KV + dense + the staging buffer.

## Device-targeting fix (RESOLVED 2026-12-31)

**Problem:** `upload_bytes_to_cuda_managed` hardcoded `device = 0`, but Qwen4 splits experts
across cuda:0/cuda:1 (stages). Promoting a layer-20 expert would allocate on device 0 even
when its layer is planned on device 1 — the pages fault-migrate from the wrong card during
decode.

**How dispatch actually routes (verified):** the matvec dispatch does NOT read the tensor's
storage device — it uses `plan_cuda_device(tensor_name)` → the installed `MultiGpuPlan`'s
`device_for(name, current_layer_idx())`, then `cuda_cache_for(device)` for the per-device
matvec cache. So execution device is decided by the PLAN + layer index. The only gap was the
ALLOCATION + PREFETCH targeting device 0.

**The C++ side is already device-aware:** `rsl_cuda_malloc_managed(device, n)` does
`cudaSetDevice(device)` + `cudaMallocManaged`; `rsl_cuda_prefetch_managed(device, ptr, n)`
prefetches onto that device. Only the Rust wrapper hardcoded 0.

**Fix applied (accel.rs):**
- `upload_bytes_to_device_on(bytes, device)` — new, promotes onto a specific CUDA device.
- `upload_bytes_to_cuda_managed_on(bytes, device)` — the device-parameterized producer;
  `device` flows through malloc/prefetch/free AND into `Storage::device_from_raw(..., device)`.
- `upload_bytes_to_device(bytes)` / `upload_bytes_to_cuda_managed(bytes)` now delegate to
  `_on(bytes, 0)` — behavior identical for existing callers (llama_arch promote_tensor,
  gpu_parity SYCL check).

**How the heat tier uses it:** for a layer's expert promotion, get the target device from
`self.plan.as_ref().and_then(|p| p.layer_device(li))` (Qwen4 already stores this plan; see
qwen4_arch.rs:1099/1262), then `upload_bytes_to_device_on(bytes, dev)`. The storage carries
the device index; the dispatch's `plan_cuda_device` + `cuda_cache_for(dev)` execute it there.

## Status
- [x] Root-cause bugs fixed (fd06684 no-op, 514f55a deadlock) — benchmarks cleanly now.
- [x] Baseline measured: ~11 tok/s decode, moe(host)=40%.
- [x] Strata algorithm extracted and documented (this file).
- [ ] Phase A-D implementation.