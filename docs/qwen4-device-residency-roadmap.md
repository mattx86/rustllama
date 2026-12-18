# Qwen4 Device Residency Roadmap

## Current State (2026-12-18)

### Performance Comparison

| Metric | rustllama (full Qwen4 Q4_K_M) | Strata (Compact Qwen4 + MTP) |
|--------|-------------------------------|------------------------------|
| Decode speed | ~5 tok/s (host-bound) | ~26 tok/s (device-resident) |
| Prefill (63 tokens) | ~2.5s hot | ~0.2s |
| Model size | ~18 GB (Q4_K_M, 3 shards) | ~3.3 GB (Compact, Q8_0 experts) |
| GPU fit | Does NOT fit on 2x RTX 3070 Ti (16 GB total) | Fits easily on one GPU |
| KV dtype | f32/f16 | int8/q4_0/fp8 |

**Gap: 5x slower decode.** This is architectural, not a tuning issue.

### What Exists

1. **Device-resident PREFILL** (`crates/rustllama-models/src/qwen4_arch/dev.rs`, 1832 lines):
   - Fully implemented for chunks >= `RUSTLLAMA_QWEN4_DEV_MIN_ROWS` (default 1)
   - Runs HC mixes, DeltaNet/attention, MoE FFN on GPU
   - Pipeline stages across multiple GPUs via `layer_device()`
   - **BUT**: gated by `dev_unsupported()` which checks if all layers fit

2. **Device-resident DECODE** (`crates/rustllama-models/src/qwen4_arch/dev_decode.rs`, 68 lines):
   - **Scaffold only** — `run_decode()` always returns false
   - Placeholder structs with no actual device operations
   - Falls back to host forward path

3. **External PLE support**: Config field `ple_path` added but not threaded through loader

### Why Device Prefill Is Blocked

The gate at `dev.rs:691`:
```rust
if self.plan.is_none() && (self.gpu_dense as usize) < self.layers.len() {
    return Some("not every layer's dense weights fit the GPU");
}
```

For the full Qwen4-35B-A3B (~18 GB in Q4_K_M):
- Two RTX 3070 Ti = 16 GB VRAM total
- Model does NOT fit → `gpu_dense < layers.len()` → device prefill blocked
- All compute runs on host CPU

Strata's Compact model (2.83B params, ~3.3 GB) fits easily and uses device-resident decode.

### What Strata Does Differently

1. **Smaller model**: Compact quantization (2.83B vs ~35B params)
2. **Device-resident decode**: Full GPU execution path for single-token generation
3. **int8/q4_0 KV cache**: Half the memory bandwidth of f32
4. **PLE row cache**: Bounded cache of fetched PLE rows (90 bytes each)
5. **Pipeline windows**: Overlapped prefill/decode across GPU stages

## Roadmap to Parity

### Phase 1: External PLE Support (Prerequisite for Compact Model)

**Goal**: Load Strata's Compact Qwen4 which ships PLE separately (11+ GB table).

**Tasks**:
1. Thread `ple_path` config through engine model loader
2. Modify `Qwen4Model::load()` to accept optional second Gguf for PLE
3. Merge PLE tensor into model weights post-load (similar to LoRA merge pattern)
4. Test with Compact.gguf + Qwen4-35B-A3B-PLE-Q4.gguf

**Effort**: ~1 day  
**Blocker**: None (config field already added)

### Phase 2: Fix Device Prefill Gate for Split Models

**Goal**: Enable device prefill when model spans multiple GPUs via pipeline.

**Current issue**: `dev_unsupported()` blocks when `plan.is_none() && gpu_dense < layers.len()`. But with a multi-GPU plan, this check should pass differently.

**Tasks**:
1. Audit `plan_multi()` and `plan_single()` to understand when `gpu_dense` is set correctly
2. Modify `dev_unsupported()` to handle split cases properly
3. Verify device prefill works for full Qwen4 across 2 GPUs
4. Benchmark improvement (prefill should speed up significantly)

**Effort**: ~0.5 day  
**Dependency**: Phase 1 not required, can be done in parallel

### Phase 3: Implement Device-Resident Decode (The Big One)

**Goal**: Replace the scaffold in `dev_decode.rs` with actual GPU execution for single-token decode.

**Why this is hard**:
- Qwen4 has hybrid architecture: DeltaNet layers + attention layers + MoE FFN
- Each layer type needs different device kernels
- State management: KV cache, DeltaNet states, PLE states must stay on device between tokens
- Parity testing against host reference is critical (numerical precision)

**Tasks**:
1. **Understand existing device prefill kernels** (`dev.rs` uses `hybrid_dev.rs` for DeltaNet, attention kernels from other models)
2. **Design decode-specific state layout**: What stays on device vs what comes down each token?
3. **Implement HC mix kernel** (hyper-connection mixing, small matrices)
4. **Implement DeltaNet decode kernel** (conv + delta rule + gated norm for one token)
5. **Implement attention decode kernel** (q/k/v projection, flash decode over KV mirror, output proj)
6. **Implement MoE FFN decode kernel** (router, top-k, expert GEMMs — reuse prefill's grouped GEMM path?)
7. **Wire up `run_decode()`** to call these kernels in sequence
8. **Parity testing**: Compare device vs host output for N tokens, verify logprob agreement
9. **Performance tuning**: Minimize host-device round trips

**Effort**: 3-5 days (multi-day effort per handoff notes)  
**Dependencies**: Phase 2 helps but not strictly required  
**Risk**: High — numerical precision issues may require debugging on GPU window

### Phase 4: Optimize KV Cache & PLE

**Goal**: Match Strata's memory optimizations.

**Tasks**:
1. Add int8/q8_0 KV cache option for Qwen4 (already exists as `kv_dtype` config)
2. Implement PLE row caching (bounded LRU of fetched rows)
3. Benchmark memory savings and speed impact

**Effort**: ~1 day  
**Dependency**: After Phase 3 (decode must work first to measure impact)

### Phase 5: Integration & Validation

**Goal**: End-to-end validation that rustllama meets or exceeds Strata performance.

**Tasks**:
1. Run full benchmark suite on GPU window
2. Compare against Strata baseline (same prompts, same settings)
3. Document results
4. Commit and push

**Effort**: ~0.5 day  
**Dependency**: All previous phases

## Alternative Path: Accept the Gap

If device-resident decode proves too complex or time-consuming:

1. Focus on Phase 2 (fix prefill gate) — this alone may improve prefill significantly
2. Add int8 KV cache support — reduces memory bandwidth
3. Document that Qwen4 decode remains host-bound in rustllama
4. Recommend users use Strata for Qwen4 or wait for future rustllama releases

This path achieves ~2x improvement (better prefill + int8 KV) but doesn't close the 5x decode gap.

## Recommended Approach

**Do Phase 1 + Phase 2 first** (quick wins, ~1.5 days total):
- External PLE support enables Compact model loading
- Fixed prefill gate improves prefill speed for full model

**Then assess**: With better prefill and Compact model option, how close can we get without full device decode? If within 2x of Strata, may be acceptable. Otherwise, proceed to Phase 3.

## Files to Modify

| File | Change | Phase |
|------|--------|-------|
| `crates/rustllama-config/src/lib.rs` | ✅ Already added `ple_path` field | Done |
| `crates/rustllama-engine/src/inference.rs` | Thread PLE GGUF through loader | 1 |
| `crates/rustllama-models/src/qwen4_arch.rs` | Accept external PLE in `load()` | 1 |
| `crates/rustllama-models/src/qwen4_arch/dev.rs` | Fix `dev_unsupported()` gate | 2 |
| `crates/rustllama-models/src/qwen4_arch/dev_decode.rs` | Implement device decode kernels | 3 |
| `crates/rustllama-kernels-cuda/src/` | New decode kernels if needed | 3 |

## Testing Strategy

- **Unit tests**: Parity checks for each kernel (device vs host, tolerance ~1e-4)
- **Integration tests**: Full model load + generate N tokens, compare output
- **Benchmark**: `model bench` with same settings as Strata comparison
- **GPU window**: All testing on rustllama-ai box via `gpu-window.sh`

## Timeline Estimate

| Phase | Effort | Cumulative |
|-------|--------|------------|
| 1 (PLE) | 1 day | 1 day |
| 2 (prefill gate) | 0.5 day | 1.5 days |
| 3 (device decode) | 3-5 days | 4.5-6.5 days |
| 4 (KV/PLE opt) | 1 day | 5.5-7.5 days |
| 5 (validation) | 0.5 day | 6-8 days |

**Total: ~6-8 days of focused work** for full parity.  
**Quick win path (Phase 1+2 only): ~1.5 days** for partial improvement.