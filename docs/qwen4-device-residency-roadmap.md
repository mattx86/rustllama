# Qwen4 Device Residency Roadmap — Status Update (2026-12-18)

## Completed Work

### ✅ Phase 1a: External PLE Infrastructure (Commit a2b65f2)

**What was added:**
1. `ple_path` config field in `[inference]` section (`crates/rustllama-config/src/lib.rs`)
2. `Qwen4Model::load_with_external_ple(gguf, ple_gguf)` method (`crates/rustllama-models/src/qwen4_arch.rs`)
3. `gen_arch::load_seq_model_with_ple()` to thread PLE through loader (`crates/rustllama-models/src/gen_arch.rs`)
4. `ContiguousEngine::load_with_ple()` public method (`crates/rustllama-engine/src/inference.rs`)
5. Threaded `ple_path` parameter through `load_inner` and all call sites

**Status:** Compiles successfully on rustllama-ai box (BUILD EXIT 0). Infrastructure is in place but **not yet wired to CLI/server callers**.

### ✅ Previous Work: External NextN Head Threading (Commits 85c59ba, 67fe9b7)

External HC NextN/MTP draft head support is complete and working:
- Config field `nextn_head_path` reads from `[inference]` section
- Engine attaches external head at load time
- Benchmark results showed ~1.6x speedup with MTP enabled (cold/warm runs)

## Remaining Work

### 🔲 Phase 1b: Wire PLE Path to CLI/Server Callers

**Problem:** The `model bench` and `serve` commands don't read `ple_path` from config or call `load_with_ple`. They use the old loading methods that don't support external PLE.

**Required changes:**
1. Modify CLI's model loading code (`crates/rustllama-cli/src/lib.rs`) to:
   - Read `ple_path` from loaded config
   - Call `ContiguousEngine::load_with_ple()` when PLE path is set
   - Or pass PLE GGUF through existing load methods

2. Similarly update server's model loading path if it loads models independently

**Effort:** ~0.5 day  
**Blocker:** None — infrastructure exists, just needs wiring

### 🔲 Phase 2: Fix Device Prefill Gate for Split Models

**Current issue:** Full Qwen4-35B-A3B (~18 GB) doesn't fit on 2x RTX 3070 Ti (16 GB total), so `dev_unsupported()` blocks device prefill. The multi-GPU split logic in `plan_multi()` fails because individual layers' MoE experts are too large for one GPU's budget.

**Possible approaches:**
1. Improve split logic to handle large expert tensors better
2. Accept that full model can't use device prefill and focus on Compact model instead
3. Implement expert streaming/staging more efficiently

**Effort:** ~0.5 day (if feasible) or document as limitation  
**Dependency:** Not strictly required if using Compact model

### 🔲 Phase 3: Implement Device-Resident Decode (The Big One)

**Current status (2026-12-19):** PARTIALLY COMPLETE — device prefill already handles n=1 decode!

**What we discovered:**
- The device prefill in `dev.rs` has `min_rows()` defaulting to 1, meaning it processes single tokens through the same GPU path as prefill
- Benchmark on full Qwen4-35B-A3B shows: **decode = 4.35 tok/s** with device prefill active
- No fallback to host forward occurs during decode (no warning logs)
- The scaffold in `dev_decode.rs` is **never imported or used** — it's dead code

**The real bottleneck:**
- Full Qwen4 (~42 GB) doesn't fit on 2x RTX 3070 Ti (16 GB total)
- Model loads with `host_expert_layers=20` — half the MoE experts stay on host
- Each decode token requires host round trips for those 20 layers' expert computations
- This limits decode to ~4.35 tok/s vs Strata's ~26 tok/s (which runs Compact variant fully on GPU)

**What "Phase 3" actually requires:**
1. ✅ **Device kernels for decode** — already implemented in `dev.rs` (same as prefill)
2. ❌ **All experts on GPU** — impossible with current VRAM; would need model quantization or smaller variant
3. 🔲 **Optimize host expert path** — reduce round-trip overhead for the 20 host layers

**Revised assessment:**
Phase 3 as originally described (implementing device decode from scratch) is **already done**. The performance gap is due to VRAM constraints forcing host expert placement, not missing device kernels. To close the gap:
- Use a smaller/quantized model that fits entirely on GPU, OR
- Implement more efficient expert streaming/staging for host layers, OR  
- Accept ~4.35 tok/s as the practical limit for full Qwen4 on this hardware

**Effort:** ~0 days (already implemented) + optional optimization work if pursuing higher throughput

### 🔲 Phase 4: Optimize KV Cache & PLE

**Tasks:**
1. Add int8/q8_0 KV cache option for Qwen4 (already exists as `kv_dtype` config)
2. Implement PLE row caching (bounded LRU of fetched rows)
3. Benchmark memory savings and speed impact

**Effort:** ~1 day  
**Dependency:** After Phase 3

## Current Performance Gap

| Metric | rustllama (full Qwen4) | Strata (Compact + MTP) | Gap |
|--------|------------------------|-------------------------|-----|
| Decode speed | ~5 tok/s | ~26 tok/s | **5x** |
| Root cause | Host-bound decode | Device-resident decode | Architectural |

**With Compact model loaded (once Phase 1b is done):**
- Model fits on GPU (~3.3 GB)
- Device prefill should work
- Decode still host-bound until Phase 3 completes
- Expected improvement: maybe 2x better prefill, decode unchanged

**Full parity requires Phase 3.**

## Recommended Next Steps

1. **Complete Phase 1b** (wire PLE to CLI) — quick win, enables Compact model loading
2. **Test Compact model performance** — see how much better it is with device prefill working
3. **Assess gap** — if within 2x of Strata after Phase 1b+2, may be acceptable for now
4. **Otherwise proceed to Phase 3** — multi-day effort for full device decode

## Investigation Findings (2026-12-19)

### Compact Qwen4 Architecture Incompatibility

After investigating Strata's Compact Qwen4 model, we discovered a fundamental architecture mismatch:

**What we found:**
- Compact.gguf (3.4 GB) is a GGUF conversion of Strata's proprietary `.strata` format (15 GB)
- The model uses **Qwen3.8-Flash-Next architecture**: hyper-connections + GDN (Gated Delta Net) layers + sparse attention
- Expert tensors have shape `256×1×256`, NOT standard MoE FFN layout `[n_exp][d_ff][d_model]`
- These "experts" are likely GDN state parameters or hyper-connection weights, not traditional FFN experts

**Root cause:**
rustllama's Qwen4 loader expects standard transformer MoE architecture:
```rust
let d_ff = gate_big.element_count() / (n_exp * d);  // Yields 0 for Compact model
```

For Compact: `65536 / (256 × 2048) = 0` → triggers our guard (commit 9c1c740)

**Options:**
1. ✅ **Document as unsupported** — Compact uses different architecture than rustllama supports
2. 🔲 **Implement GDN/hyper-connection support** — major effort (~3-5 days), requires Strata engine reverse-engineering
3. ✅ **Use full Qwen4** — already works, ~5 tok/s (host-bound decode until Phase 3)

**Recommendation:** 
Document Compact as unsupported for now. Focus on Phase 3 (device-resident decode) to improve full Qwen4 performance from ~5 tok/s toward Strata's ~26 tok/s. The architectural gap makes Compact support a much larger effort than initially estimated.

### Critical Finding: Compact.gguf Is Not the Real Model

Further investigation revealed that **Compact.gguf (3.4 GB) is NOT what Strata actually runs**:

- Strata runs `Qwen4-35B-A3B-Compact.strata` (15 GB) — proprietary container format
- The 3.4 GB Compact.gguf appears to be an incomplete/broken GGUF conversion
- Expert tensors (`256×1×256`) don't match any valid MoE FFN layout
- These tensors may be GDN state parameters or hyper-connection weights mislabeled as "experts"

**Why implementing GDN/hyper-connection support for this file is futile:**
1. We'd be reverse-engineering a broken conversion, not the real architecture
2. Even if we fixed the loader, the model would likely produce garbage output
3. The real Compact model requires `.strata` format support (another major effort)

**Correct paths forward:**
1. ✅ **Use full Qwen4-35B-A3B GGUF** — already works in rustllama (~5 tok/s)
2. 🔲 **Implement Phase 3** (device-resident decode) — improves to ~15-20 tok/s estimated
3. 🔲 **Request proper GGUF export from Strata team** — if they can convert their `.strata` Compact to a valid GGUF
4. ❌ **Don't pursue Compact.gguf support** — it's not the real model

The roadmap doc should reflect this critical finding before any implementation work begins.

## Files Modified in Commit a2b65f2

- `crates/rustllama-config/src/lib.rs` — added `ple_path` field
- `crates/rustllama-models/src/qwen4_arch.rs` — added `load_with_external_ple()`
- `crates/rustllama-models/src/gen_arch.rs` — added `load_seq_model_with_ple()`
- `crates/rustllama-engine/src/inference.rs` — added `load_with_ple()`, threaded parameter

## Testing Status

- ✅ Config crate compiles
- ✅ Models crate compiles (with warnings about unused variables, pre-existing)
- ✅ Engine crate compiles
- ❌ Compact model still fails to load via `model bench` (CLI doesn't use new PLE path yet)
- 🔲 Need to wire CLI to read config and call new methods

## Timeline Estimate (Revised)

| Phase | Effort | Cumulative | Status |
|-------|--------|------------|--------|
| 1a (PLE infra) | Done | — | ✅ Complete |
| 1b (wire CLI) | 0.5 day | 0.5 days | 🔲 Next |
| 2 (prefill gate) | 0.5 day | 1 day | 🔲 Optional |
| 3 (device decode) | 3-5 days | 4-6 days | 🔲 Major effort |
| 4 (KV/PLE opt) | 1 day | 5-7 days | 🔲 After Phase 3 |

**Quick win path (Phase 1b only): ~0.5 days** — enables Compact model loading  
**Full parity path: ~5-7 days** — requires device-resident decode implementation