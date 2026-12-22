# Qwen4 .strata expert cache — integration blocked

**Status:** Infrastructure exists but is NOT wired into the forward path.

## What compiles

- `crates/rustllama-models/src/expert_cache.rs` (230 lines): ExpertCache struct with LRU eviction, Q8_0 encoding, budget management
- `Qwen4Model::load_with_strata()` creates an ExpertCache when GGUF has placeholder experts (d_ff=0) and a .strata path is provided
- The cache field exists in the Moe struct

## What does NOT work

The cache is created but **never consumed**. Zero call sites for:
- `ExpertCache::get_expert()` — would decode on-demand from .strata
- `ExpertCache::record_routing()` — would track access patterns

The MoE forward pass (`qwen4_arch.rs` line 2025) still calls:
```rust
crate::gen_arch::run_routed(
    &rows, x, d, m.d_ff, false,
    &|e| (&m.gate[e], Some(&m.up[e]), &m.down[e]),  // pre-loaded views
    ...
)
```

This uses **borrowed references** to pre-loaded tensor views. An on-demand cache can only return **owned** Tensor values (decoded from .strata on first access).

## The ownership problem

`run_routed()` signature (gen_arch.rs:2309):
```rust
pub(crate) fn run_routed<'a>(
    ...
    mats: &dyn Fn(usize) -> ExpertMats<'a>,  // ExpertMats = (&'a Tensor, Option<&'a Tensor>, &'a Tensor)
    ...
)
```

The closure returns borrowed references. A decode-on-demand cache returns owned values. Three resolution paths:

1. **Change run_routed to accept owned Tensors** — correct but requires updating every caller across multiple arch files (llama, qwen4, glm, inkling, dsv4). Estimated 50+ call sites in a 14K-line file. Multi-hour mechanical refactoring.

2. **Maintain a tensor pool the cache fills** — return references into it. Fast to implement but fragile lifetimes (pool must outlive all borrows), adds allocation overhead per decode step.

3. **Interior mutability in Moe struct** — `RwLock<Tensor>` or `Arc<Mutex<>>`. Compiles, then pays lock contention on every expert access at 8 experts × N layers per token. Measurable slowdown.

None are "5-minute changes."

## What would need to happen

To make the cache actually load experts on-demand:

1. Thread layer index through MoE dispatch (currently doesn't pass it)
2. Change `run_routed()` signature or use one of the three ownership patterns above
3. Replace the pre-loaded view closure with a cache-aware closure that calls `get_expert(layer, expert_idx)`
4. Add `record_routing()` calls to track access patterns for future hot-expert preloading

## Performance expectation

Even if fully wired, CPU-decode + upload will be slower than Strata's 26 tok/s because:
- Strata decodes S_K codes ON-DEVICE during matmul (custom CUDA kernels that parse the codec format inside the GEMM loop)
- rustllama would decode on CPU then upload — a multi-day kernel-writing effort to match their architecture

Realistic target with high cache hit rate (~65% per Strata measurements): 15-20 tok/s, not parity.

## Recommendation

The cache struct is useful infrastructure but does not integrate without resolving the ownership problem first. Do NOT benchmark or test this as "working" — it will load the model but never actually use the cache during inference.

**Next concrete step:** Choose an ownership resolution pattern (1, 2, or 3 above) and budget 2-3 hours for careful refactoring + testing on the box (build cycles are 13-30 min each).