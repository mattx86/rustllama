//! Native NVIDIA CUDA compute kernels for rustllama.
//!
//! This crate is real-only (no mock) and is pulled in solely when the
//! `cuda` backend is enabled, so CPU / Intel-only builds never compile it
//! and never need the CUDA toolkit. It links the nvcc-compiled kernels
//! statically (see build.rs), so a CUDA-enabled binary carries its device
//! code and the static CUDA runtime; only the NVIDIA driver is a runtime
//! dependency.
//!
//! The surface is intentionally small for now — device query + reference
//! rmsnorm/matvec — establishing the FFI + build pattern. The quant-packed
//! matvecs (PTQ1_0 / Q4_K / Q6_K / Q8_0) and flash attention port from the
//! SYCL kernels, kept behind the same parity discipline against the CPU
//! reference.

use std::collections::HashMap;
use std::os::raw::{c_char, c_int, c_uint, c_void};

/// T4: FNV-1a-64 hash (hex) of this crate's kernel sources, computed by
/// `build.rs` and injected via `cargo:rustc-env=RSL_CUDA_KERNEL_HASH`. Folded
/// (with the SYCL/MLX twins) into `rustllama_tuner::kernel_build_id()` so a CUDA
/// kernel edit re-triggers the first-load verdict self-heal.
pub const KERNEL_HASH: &str = env!("RSL_CUDA_KERNEL_HASH");

/// Opaque handle to the C `rsl_cuda_stream` (device + cudaStream_t).
#[repr(C)]
struct RslCudaStreamRaw {
    _private: [u8; 0],
}

#[derive(Debug, thiserror::Error)]
pub enum CudaError {
    #[error("CUDA device {0} not found")]
    NoSuchDevice(u32),
    #[error("CUDA kernel error (code {0})")]
    Kernel(i32),
}

/// One CUDA device's properties.
#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    pub name: String,
    pub total_mem_bytes: u64,
    /// Compute capability, e.g. `(9, 0)` for Hopper.
    pub compute_capability: (i32, i32),
    /// Stable, driver-invariant device UUID (`cudaDeviceProp.uuid`).
    pub uuid: [u8; 16],
}

extern "C" {
    fn rsl_cuda_device_count() -> c_int;
    fn rsl_cuda_device_info(
        idx: c_int,
        name: *mut c_char,
        name_cap: c_int,
        total_mem: *mut u64,
        cc_major: *mut c_int,
        cc_minor: *mut c_int,
        uuid: *mut u8,
    ) -> c_int;
    fn rsl_cuda_mem_info(idx: c_int, free_b: *mut u64, total_b: *mut u64) -> c_int;
    fn rsl_cuda_device_unified(idx: c_int) -> c_int;
    fn rsl_cuda_rmsnorm_f32(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        n_rows: c_int,
        d: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_cuda_matvec_f32(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        m_rows: c_int,
        k_dim: c_int,
    ) -> c_int;
    // P17: Gated-DeltaNet chunked-prefill recurrence over all V-heads (host-copy).
    fn rsl_cuda_delta_net_chunk_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        g: *const f32,
        beta: *const f32,
        state: *mut f32,
        out: *mut f32,
        n_heads: c_int,
        seq_len: c_int,
        head_qk_dim: c_int,
        head_v_dim: c_int,
        chunk_len: c_int,
    ) -> c_int;

    // Device-resident path.
    fn rsl_cuda_stream_create(device_index: c_int) -> *mut RslCudaStreamRaw;
    fn rsl_cuda_stream_destroy(s: *mut RslCudaStreamRaw);
    // Free the stream's cached Q8_0 prefill-GEMM weight repacks (model-reload hook).
    fn rsl_cuda_q8_0_repack_reset(s: *mut RslCudaStreamRaw);
    fn rsl_cuda_malloc_from_host(
        s: *mut RslCudaStreamRaw,
        src: *const c_void,
        n_bytes: u64,
    ) -> *mut c_void;
    fn rsl_cuda_malloc_device(s: *mut RslCudaStreamRaw, n_bytes: u64) -> *mut c_void;
    // RUSTLLAMA_VRAM_DIAG accounting: the tag the next allocation on this thread is
    // booked under (NUL-terminated, 'static), and an on-demand report to stderr.
    fn rsl_cuda_set_alloc_tag(tag: *const c_char);
    fn rsl_cuda_vram_report(why: *const c_char);
    fn rsl_cuda_free(s: *mut RslCudaStreamRaw, dev_ptr: *mut c_void);
    // The weight arena (CUDA virtual memory: one address range, pages mapped as it grows).
    fn rsl_cuda_varena_create(s: *mut RslCudaStreamRaw) -> *mut c_void;
    fn rsl_cuda_varena_alloc(a: *mut c_void, n_bytes: u64) -> *mut c_void;
    fn rsl_cuda_varena_used(a: *const c_void) -> u64;
    fn rsl_cuda_varena_mapped(a: *const c_void) -> u64;
    fn rsl_cuda_varena_destroy(a: *mut c_void);
    // Device-indexed managed-memory alloc/free (MoE tiered tier; stream-free).
    fn rsl_cuda_malloc_managed(device: c_int, n_bytes: u64) -> *mut c_void;
    fn rsl_cuda_free_managed(device: c_int, ptr: *mut c_void);
    // Prefetch a managed allocation onto the GPU (avoids lazy fault-migration
    // during decode) + a device-wide sync to drain the async prefetches.
    fn rsl_cuda_prefetch_managed(device: c_int, ptr: *const c_void, n_bytes: u64) -> c_int;
    fn rsl_cuda_device_sync(device: c_int) -> c_int;
    // Grouped routed-expert FFN (MoE tiered-expert decode fast path): the whole
    // top-k expert FFN for one token in one on-device pass. One entry per
    // warp-cooperative quant (Q4_K / Q8_0 / Q6_K); identical signature.
    #[allow(clippy::too_many_arguments)]
    fn rsl_cuda_moe_ffn_grouped_q4k(
        s: *mut RslCudaStreamRaw,
        gate_ptrs: *const *const c_void,
        up_ptrs: *const *const c_void,
        down_ptrs: *const *const c_void,
        weights: *const f32,
        x: *const f32,
        ff: *mut f32,
        out: *mut f32,
        n_pick: c_int,
        d_model: c_int,
        d_ff: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn rsl_cuda_moe_ffn_grouped_q8_0(
        s: *mut RslCudaStreamRaw,
        gate_ptrs: *const *const c_void,
        up_ptrs: *const *const c_void,
        down_ptrs: *const *const c_void,
        weights: *const f32,
        x: *const f32,
        ff: *mut f32,
        out: *mut f32,
        n_pick: c_int,
        d_model: c_int,
        d_ff: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn rsl_cuda_moe_ffn_grouped_q6_k(
        s: *mut RslCudaStreamRaw,
        gate_ptrs: *const *const c_void,
        up_ptrs: *const *const c_void,
        down_ptrs: *const *const c_void,
        weights: *const f32,
        x: *const f32,
        ff: *mut f32,
        out: *mut f32,
        n_pick: c_int,
        d_model: c_int,
        d_ff: c_int,
    ) -> c_int;
    // S_K quantized expert matvec (Strata format): fused decode+matvec for MoE experts.
    // One entry per codec variant; identical signature pattern to Q4_K/Q8_0/Q6_K above.
    fn rsl_cuda_matvec_sk_s4k(
        stream: *mut c_void,
        weights: *const u8,
        x: *const f32,
        out: *mut f32,
        n_rows: c_int,
        n_sb_per_row: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_sk_s8k(
        stream: *mut c_void,
        weights: *const u8,
        x: *const f32,
        out: *mut f32,
        n_rows: c_int,
        n_sb_per_row: c_int,
    ) -> c_int;
    // Additional S_K codec entry points (S1.5, S2_K, S3_K, S5_K, S6_K, S2_E8P)
    // can be added following the same pattern as needed.
    // FWHT-128 transform for activation rotation before expert forward pass.
    fn rsl_cuda_fwht128(
        stream: *mut c_void,
        x: *const f32,
        y: *mut f32,
        n128: c_int,
    ) -> c_int;
    // Grouped expert kernel for MoE prefill (multiple experts in parallel).
    #[allow(clippy::too_many_arguments)]
    fn rsl_cuda_moe_grouped_sk_s4k(
        stream: *mut c_void,
        expert_weights: *const *const u8,
        entry_offsets: *const i32,
        x_rotated: *const f32,
        out: *mut f32,
        n_groups: c_int,
        cap_entries: c_int,
        n_embd: c_int,
        n_ff: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn rsl_cuda_moe_grouped_sk_s8k(
        stream: *mut c_void,
        expert_weights: *const *const u8,
        entry_offsets: *const i32,
        x_rotated: *const f32,
        out: *mut f32,
        n_groups: c_int,
        cap_entries: c_int,
        n_embd: c_int,
        n_ff: c_int,
    ) -> c_int;
    fn rsl_cuda_memcpy_h2d(
        s: *mut RslCudaStreamRaw,
        dst_dev: *mut c_void,
        src_host: *const c_void,
        n_bytes: u64,
    ) -> c_int;
    fn rsl_cuda_memcpy_d2h(
        s: *mut RslCudaStreamRaw,
        dst_host: *mut c_void,
        src_dev: *const c_void,
        n_bytes: u64,
    ) -> c_int;
    // CUDA graph capture for the device-resident DECODE attention block
    // (Feature 1b). Async memcpy variants + stream sync + graph lifecycle; every
    // entry returns a status and the Rust caller falls back to the eager block on
    // any non-zero return. Graph/exec handles are opaque `*mut c_void`.
    fn rsl_cuda_memcpy_h2d_async(
        s: *mut RslCudaStreamRaw,
        dst_dev: *mut c_void,
        src_host: *const c_void,
        n_bytes: u64,
    ) -> c_int;
    fn rsl_cuda_memcpy_d2h_async(
        s: *mut RslCudaStreamRaw,
        dst_host: *mut c_void,
        src_dev: *const c_void,
        n_bytes: u64,
    ) -> c_int;
    fn rsl_cuda_memcpy_d2d_async(
        s: *mut RslCudaStreamRaw,
        dst_dev: *mut c_void,
        src_dev: *const c_void,
        n_bytes: u64,
    ) -> c_int;
    fn rsl_cuda_memcpy_d2h_2d_async(
        s: *mut RslCudaStreamRaw,
        dst_host: *mut c_void,
        dpitch: u64,
        src_dev: *const c_void,
        spitch: u64,
        width_bytes: u64,
        height: u64,
    ) -> c_int;
    // Side-stream strided D2H: overlaps a host-bound drain with compute on the main
    // stream (`ensure` on the owning thread, the copy from a helper thread).
    fn rsl_cuda_side_stream_ensure(s: *mut RslCudaStreamRaw) -> c_int;
    fn rsl_cuda_side_after_main(s: *mut RslCudaStreamRaw) -> c_int;
    fn rsl_cuda_side_d2h_slot(
        s: *mut RslCudaStreamRaw,
        dst_host: *mut c_void,
        src_dev: *const c_void,
        bytes: u64,
        slot: c_int,
    ) -> c_int;
    fn rsl_cuda_side_wait_slot(s: *mut RslCudaStreamRaw, slot: c_int) -> c_int;
    fn rsl_cuda_host_alloc(p: *mut *mut c_void, bytes: u64) -> c_int;
    fn rsl_cuda_host_free(p: *mut c_void);
    fn rsl_cuda_side_d2h_2d(
        s: *mut RslCudaStreamRaw,
        dst_host: *mut c_void,
        dpitch: u64,
        src_dev: *const c_void,
        spitch: u64,
        width_bytes: u64,
        height: u64,
    ) -> c_int;
    // PP-0 multi-GPU transport: enable P2P + cross-device peer copy.
    fn rsl_cuda_enable_peer_access(accessing_dev: c_int, peer_dev: c_int) -> c_int;
    fn rsl_cuda_memcpy_peer(
        s: *mut RslCudaStreamRaw,
        dst: *mut c_void,
        dst_dev: c_int,
        src: *const c_void,
        src_dev: c_int,
        n_bytes: u64,
    ) -> c_int;
    fn rsl_cuda_stream_sync(s: *mut RslCudaStreamRaw) -> c_int;
    // cudaEvent timing (the sync-free, graph-representative phase timer for the
    // decode-block TRUE breakdown — see RUSTLLAMA_DECODE_BLOCK_DIAG).
    fn rsl_cuda_event_create() -> *mut std::ffi::c_void;
    fn rsl_cuda_event_record(e: *mut std::ffi::c_void, s: *mut RslCudaStreamRaw) -> c_int;
    fn rsl_cuda_event_elapsed_ms(a: *mut std::ffi::c_void, b: *mut std::ffi::c_void) -> f32;
    fn rsl_cuda_event_destroy(e: *mut std::ffi::c_void);
    // 1 = the event's work is done, 0 = not yet, < 0 = error. Never blocks.
    fn rsl_cuda_event_query(e: *mut std::ffi::c_void) -> c_int;
    // C1 — resident-state single-token Gated-DeltaNet recurrence step. All pointers
    // are DEVICE pointers; `state` is the RESIDENT per-layer S (caller-owned), the
    // rest are the uploaded per-token I/O. Declines (nonzero) when qk != vd.
    fn rsl_cuda_delta_net_step_f32(
        s: *mut RslCudaStreamRaw,
        qkv_conv: *const f32,
        gate: *const f32,
        decay: *const f32,
        beta: *const f32,
        ssm_norm: *const f32,
        state: *mut f32,
        out: *mut f32,
        n_v_heads: c_int,
        n_qk_heads: c_int,
        qk: c_int,
        vd: c_int,
        q_block: c_int,
        k_block: c_int,
        rms_eps: f32,
    ) -> c_int;
    fn rsl_cuda_graph_begin_capture(s: *mut RslCudaStreamRaw) -> c_int;
    fn rsl_cuda_graph_end_capture(s: *mut RslCudaStreamRaw, out_graph: *mut *mut c_void) -> c_int;
    fn rsl_cuda_graph_instantiate(graph: *mut c_void, out_exec: *mut *mut c_void) -> c_int;
    fn rsl_cuda_graph_exec_update(exec: *mut c_void, graph: *mut c_void) -> c_int;
    fn rsl_cuda_graph_launch(exec: *mut c_void, s: *mut RslCudaStreamRaw) -> c_int;
    fn rsl_cuda_graph_destroy(graph: *mut c_void);
    fn rsl_cuda_graph_exec_destroy(exec: *mut c_void);
    // Deferred-sync scope: suppress rsl_cuda_check's per-launch device sync (this thread).
    fn rsl_cuda_set_nosync(v: c_int);
    fn rsl_cuda_matvec_ptq1_0_packed_f32(
        s: *mut RslCudaStreamRaw,
        w_bytes_dev: *const c_void,
        x_dev: *const f32,
        out_dev: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ptq1_0_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w_bytes_dev: *const c_void,
        x_dev: *const f32,
        out_dev: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_hadamard_forward(
        s: *mut RslCudaStreamRaw,
        x_dev: *const f32,
        signs_dev: *const f32,
        out_dev: *mut f32,
        n_elems: c_int,
        block: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q8_0_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q8_0_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q4_k_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q4_k_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // Q4_K prefill GEMM (Phase 1): tiled, shared-mem weight REUSE, f32 accumulate
    // (bit-exact). out[N,M] = x[N,K] . W[M,K]^T. Selected by accel.rs on the
    // prefill path via the `gemm:q4_k_f32` verdict.
    fn rsl_cuda_gemm_q4_k_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // Q8_0 prefill GEMM: tiled, shared-mem weight REUSE, f32 accumulate (bit-exact,
    // LOSSLESS — the Q8_0 analogue of `rsl_cuda_gemm_q4_k_f32`). out[N,M] = x[N,K] .
    // W[M,K]^T. Selected by accel.rs on the prefill path via `gemm:q8_0_f32`.
    fn rsl_cuda_gemm_q8_0_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // The Q5_0 twin of the above (same register-blocked f32 GEMM, 22-byte blocks).
    fn rsl_cuda_gemm_q5_0_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // MoE prefill: every routed expert's Q4_K gate (wtab[gi]) and up (wtab[ntab + gi]) over
    // its expert-sorted rows in one launch; `tiles` = int4 records {group, first row,
    // rows <= 16, 0} (device). 1 = not available here (nothing launched).
    fn rsl_cuda_moe_gemm_q4k_pair(
        s: *mut RslCudaStreamRaw,
        wtab: *const c_void,
        ntab: c_int,
        tiles: *const c_void,
        n_tiles: c_int,
        x: *const f32,
        rows: c_int,
        k: c_int,
        m: c_int,
        out0: *mut f32,
        out1: *mut f32,
    ) -> c_int;
    // Every routed expert's Q4_K gate and up with SwiGLU in the epilogue: act = silu(gate x)
    // * (up x), records t2 (<= 16 rows, n2) then t3 (<= 24 rows, n3). 1 = not run here.
    fn rsl_cuda_moe_gemm_q4k_swiglu(
        s: *mut RslCudaStreamRaw,
        wtab: *const c_void,
        ntab: c_int,
        t2: *const c_void,
        n2: c_int,
        t3: *const c_void,
        n3: c_int,
        x: *const f32,
        perm: *const c_int,
        rows: c_int,
        k: c_int,
        m: c_int,
        act: *mut f32,
    ) -> c_int;
    // 1 where rsl_cuda_moe_gemm_q4k_swiglu runs on this stream's device.
    fn rsl_cuda_moe_gu_swiglu_ok(s: *mut RslCudaStreamRaw) -> c_int;
    // The same for the experts' down projections, Q8_0 (fmt 0) or Q5_0 (fmt 1), f32.
    fn rsl_cuda_moe_gemm_legacy_f32(
        s: *mut RslCudaStreamRaw,
        fmt: c_int,
        wtab: *const c_void,
        tiles: *const c_void,
        n_tiles: c_int,
        x: *const f32,
        k: c_int,
        m: c_int,
        out: *mut f32,
    ) -> c_int;
    // The MoE prefill expert sort on the device: perm / comb ([nk] each), the grouped
    // launches' tile records (int4 {expert, first row, rows <= 16, 0}, then empty ones up
    // to max_tiles) from the picks `ids` ([nk]) — and the expert gate/up launch's two record
    // lists (<= 16 rows, <= 24 rows, each expert's rows cut by moe_gu_split's rule with cost
    // w3; empty records up to max2 / max3). gu2 / gu3 both null = none.
    fn rsl_cuda_moe_sort_rows_gu(
        s: *mut RslCudaStreamRaw,
        ids: *const c_int,
        nk: c_int,
        top_k: c_int,
        n_exp: c_int,
        perm: *mut c_int,
        comb: *mut c_int,
        tiles: *mut c_int,
        max_tiles: c_int,
        gu2: *mut c_int,
        max2: c_int,
        gu3: *mut c_int,
        max3: c_int,
        w3: c_int,
        mode: c_int,
    ) -> c_int;
    // 1 where the grouped Q4_K MoE launch runs on this stream's device.
    fn rsl_cuda_moe_grouped_ok(s: *mut RslCudaStreamRaw) -> c_int;
    // The same on int8 tensor cores (W8A8, lossy): x is quantized per 32 in the call.
    // 1 = not available here (pre-sm_80, k % 128 != 0; nothing launched).
    // tiles3: n3 records of <= 24 rows (may be null / 0; n_tiles may be 0 with it).
    fn rsl_cuda_moe_gemm_legacy_w8a8(
        s: *mut RslCudaStreamRaw,
        fmt: c_int,
        wtab: *const c_void,
        tiles: *const c_void,
        n_tiles: c_int,
        tiles3: *const c_void,
        n3: c_int,
        x: *const f32,
        rows: c_int,
        k: c_int,
        m: c_int,
        out: *mut f32,
    ) -> c_int;
    // x[r, c] += bias[c] over n rows of width d.
    fn rsl_cuda_add_bias_rows(
        s: *mut RslCudaStreamRaw,
        x: *mut f32,
        bias: *const f32,
        n: c_int,
        d: c_int,
    ) -> c_int;
    // BERT's bidirectional attention over f32 q / k / v rows (+ biases), head_dim 32 / 64.
    fn rsl_cuda_bert_attn_f32(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        bq: *const f32,
        bk: *const f32,
        bv: *const f32,
        out: *mut f32,
        n: c_int,
        n_heads: c_int,
        head_dim: c_int,
    ) -> c_int;
    // x[r] = LayerNorm(x[r] + (res[r] + rb)) * w + b (res / rb optional).
    fn rsl_cuda_add_layernorm_rows(
        s: *mut RslCudaStreamRaw,
        x: *mut f32,
        res: *const f32,
        rb: *const f32,
        w: *const f32,
        b: *const f32,
        n: c_int,
        d: c_int,
        eps: f32,
    ) -> c_int;
    // x[r, c] = gelu_tanh(x[r, c] + bias[c]) (bias optional).
    fn rsl_cuda_bias_gelu_rows(
        s: *mut RslCudaStreamRaw,
        x: *mut f32,
        bias: *const f32,
        n: c_int,
        d: c_int,
    ) -> c_int;
    // Q4_K prefill GEMM (Phase 2): int8 tensor-core W8A8 (lossy). Same shape;
    // selected via the `gemm:q4_k_w8a8_tc` verdict.
    fn rsl_cuda_gemm_q4_k_w8a8_tc(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // Q5_K prefill GEMM: the Q4_K kernels' Q5 forms (W8A8, lossy). 1 = not handled here.
    fn rsl_cuda_gemm_q5_k_w8a8_tc(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // Raw-block prefill GEMM (Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / Q3_K / IQ3_S / Q2_K: `fmt` =
    // the gen_mmvq_fmt code),
    // int8 tensor cores off the GGUF blocks (W8A8, lossy). 1 = not handled here.
    fn rsl_cuda_gemm_raw_w8a8(
        s: *mut RslCudaStreamRaw,
        fmt: c_int,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // Q8_0 (fmt 0) / Q5_0 (fmt 1) with K % 128 == 0 but not % 256: int8 tensor cores off
    // the raw blocks. 1 = not handled here.
    fn rsl_cuda_gemm_legacy_w8a8_dense(
        s: *mut RslCudaStreamRaw,
        fmt: c_int,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // The raw-block FFN gate + up + SwiGLU in one launch (`act` = silu(x Wg^T) * (x Wu^T)).
    // 1 = not handled here (run gate and up one by one).
    fn rsl_cuda_gemm_raw_swiglu(
        s: *mut RslCudaStreamRaw,
        fmt: c_int,
        wg: *const c_void,
        wu: *const c_void,
        x: *const f32,
        act: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // Q8_0 prefill GEMM (T3c): int8 tensor-core W8A8 (lossy). Same shape; selected
    // via the `gemm:q8_0_w8a8_tc` verdict. K % 32 == 0.
    fn rsl_cuda_gemm_q8_0_w8a8_tc(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // Q6_K prefill GEMM via a one-time Q6_K -> Q8_0 re-quant (6->8-bit, near-
    // lossless) + the optimized Q8_0 int8-TC 64x128 GEMM. Q6_K has no native TC
    // GEMM, so its tensors (ffn_down + attn_v in Q4_K_M) otherwise fall to the slow
    // re-streaming batched matvec (~87% of prefill per ncu). K % 256 == 0.
    fn rsl_cuda_gemm_q6_k_via_q8_0(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // Q4_K W4A8 DECODE matvec (single-row, lossy int8-activation). Selected via
    // the `matvec:q4_k_w4a8` verdict (correct + perf-gated vs the f32 matvec).
    fn rsl_cuda_matvec_q4_k_w4a8(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    // Q8_0 W8A8 DECODE matvec (single-row, lossy int8-activation; T3a). Selected
    // via the `matvec:q8_0_w8a8` verdict (correct + perf-gated vs the f32 matvec).
    fn rsl_cuda_matvec_q8_0_w8a8(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    // Aligned DECODE matvec over the cached Q8_0 repack (lookup-only, -1 if the
    // repack isn't cached → caller runs the byte-packed matvec).
    fn rsl_cuda_matvec_q8_0_repacked(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    // Accumulate variant: out += W·x (FFN final-residual fold); -1 if no repack.
    fn rsl_cuda_matvec_q8_0_repacked_accum(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    // Q4_0 / Q5_0 W8A8 DECODE matvecs (single-row, lossy int8-activation; T3b).
    // Selected via `matvec:q4_0_w8a8` / `matvec:q5_0_w8a8` (correct + perf-gated).
    fn rsl_cuda_matvec_q4_0_w8a8(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q5_0_w8a8(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q6_k_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q6_k_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // Q4_K / Q6_K matvecs that ACCUMULATE into `out` (out += W·x) for the FFN down
    // residual fold. Return -1 ("not handled") when the MMVQ path is unavailable.
    fn rsl_cuda_matvec_q4_k_accum_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q6_k_accum_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    // W4A8 fused twin (one int8 quant pass of x; Q4_K rows via DP4A). Same codes.
    fn rsl_cuda_matvec_mmvq_multi_w4a8(
        s: *mut RslCudaStreamRaw,
        n: c_int,
        w: *const *const c_void,
        kinds: *const c_int,
        outs: *const *mut f32,
        ms: *const c_int,
        x: *const f32,
        k: c_int,
    ) -> c_int;
    // Pre-size the int8-activation scratch for K ≤ max_k (call OUTSIDE capture).
    fn rsl_cuda_ensure_q4k_act_scratch(s: *mut RslCudaStreamRaw, max_k: c_int) -> c_int;
    // Q8_0 MMVQ decode matvec: out += W·x (-1 = not applicable); whether it is on.
    fn rsl_cuda_matvec_q8_0_accum_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_q8_0_mmvq_on() -> c_int;
    // Q5_K MMVQ decode matvec: out += W·x (-1 = not applicable); whether it is on.
    fn rsl_cuda_matvec_q5_k_accum_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_q5_k_mmvq_on() -> c_int;
    // The generic MMVQ decode family (Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / Q3_K /
    // Q2_K / IQ3_S; `fmt` = gen_mmvq_fmt): out += W·x (0 = done, 1 = not applicable, -1 = error);
    // whether it is on.
    fn rsl_cuda_matvec_gen_accum_f32(
        s: *mut RslCudaStreamRaw,
        fmt: c_int,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_gen_mmvq_on() -> c_int;
    fn rsl_cuda_gen_runs(fmt: c_int) -> c_int;
    // The W8A8 bodies of that family (Q2_K / Q3_K / IQ3_S): bit `fmt` on = int8 activations.
    fn rsl_cuda_set_gen_w8a8_mask(mask: c_uint);
    // Fused multi-matrix MMVQ decode matvec (≤3 Q4_K/Q6_K matrices sharing x, or ≤3
    // Q8_0 ones). Returns 0 = launched, 1 = not handled (caller runs separate matvecs).
    fn rsl_cuda_matvec_mmvq_multi_f32(
        s: *mut RslCudaStreamRaw,
        n: c_int,
        w: *const *const c_void,
        kinds: *const c_int,
        outs: *const *mut f32,
        ms: *const c_int,
        x: *const f32,
        k: c_int,
    ) -> c_int;

    // Additional packed matvecs (K-quants Q5_K/Q2_K/Q8_K, legacy quants
    // Q4_0/Q5_0/Q4_1/Q5_1, IQ family, NVFP4). One thread per output row.
    fn rsl_cuda_matvec_q5_k_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q5_k_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q2_k_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q2_k_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q8_k_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q8_k_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q4_0_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q4_0_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q5_0_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q5_0_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q4_1_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q4_1_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q5_1_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q5_1_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq4_nl_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq4_nl_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq4_xs_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq4_xs_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq2_xxs_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq2_xxs_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq2_xs_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq2_xs_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq2_s_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq2_s_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq3_xxs_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq3_xxs_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq3_s_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq3_s_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq1_s_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq1_s_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq1_m_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq1_m_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_nvfp4_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_nvfp4_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // GGUF type-40 NVFP4 as stored: 36 B / 64 weights, K%64==0 (the generic family's W8A8
    // body where its verdict is on and K%256==0, else the row-dot kernel).
    fn rsl_cuda_matvec_nvfp4g_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_nvfp4g_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // GGUF type-39 MXFP4 as stored (gpt-oss): 17 B / 32 weights, the scale first, K%32==0
    // (the generic family's f32 body where K%64==0, else the row-dot kernel).
    fn rsl_cuda_matvec_mxfp4g_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_mxfp4g_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // MLX affine MA2..MA8 as stored: 64-weight blocks {f16 s, f16 b, code planes}, w = s q + b,
    // K%64==0 (the generic family's f32 body, else the row-dot kernel).
    fn rsl_cuda_matvec_ma2_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ma2_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ma3_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ma3_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ma4_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ma4_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ma5_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ma5_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ma6_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ma6_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ma8_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ma8_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // OCP Microscaling FP4/FP6/FP8. 32-elem blocks + trailing E8M0 scale
    // byte; K%32==0. MXFP4: 17 B, MXFP6: 25 B, MXFP8: 33 B per block.
    fn rsl_cuda_matvec_mxfp4_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_mxfp4_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_mxfp6_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_mxfp6_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_mxfp8_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_mxfp8_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // Q3_K + PQ2_0 (parity-gap close). Q3_K: 110 B/256, K%256==0.
    // PQ2_0: 34 B/128, K%128==0.
    fn rsl_cuda_matvec_q3_k_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q3_k_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_pq2_0_packed_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_pq2_0_packed_f32_batched(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;

    // Fused gate+up matvec (decode): one launch computes gate_out + up_out for
    // the FFN. gw/uw = packed gate/up weights [M,K]; gout/uout = [M] device ptrs.
    fn rsl_cuda_matvec_q8_0_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q4_k_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q6_k_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_q5_k_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq4_nl_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq4_xs_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq1_s_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq1_m_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq2_xxs_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq2_xs_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq2_s_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq3_xxs_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_iq3_s_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_matvec_ptq1_0_packed_f32_gate_up_fused(
        s: *mut RslCudaStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;

    // Forward-pass primitives (device-resident, f32).
    fn rsl_cuda_norm_add_rmsnorm_f32(
        s: *mut RslCudaStreamRaw,
        hidden: *mut f32,
        branch: *mut f32,
        pw: *const f32,
        nw: *const f32,
        y: *mut f32,
        n_rows: c_int,
        d: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_cuda_add_rmsnorm_f32(
        s: *mut RslCudaStreamRaw,
        hidden: *mut f32,
        branch: *const f32,
        w: *const f32,
        y_norm: *mut f32,
        n_rows: c_int,
        d: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_cuda_rope_f32(
        s: *mut RslCudaStreamRaw,
        qk: *mut f32,
        n_heads: c_int,
        head_dim: c_int,
        pos: c_int,
        inv_freq: *const f32,
        il: c_int,
    ) -> c_int;
    // Device-resident PREFILL block: batched RoPE (per-row position base_pos+row)
    // + head-major KV mirror scatter of n_new token-major rows.
    fn rsl_cuda_rope_rows_f32(
        s: *mut RslCudaStreamRaw,
        qk: *mut f32,
        n_heads: c_int,
        head_dim: c_int,
        base_pos: c_int,
        n_rows: c_int,
        inv_freq: *const f32,
        il: c_int,
    ) -> c_int;
    fn rsl_cuda_qk_norm_rope_rows_f32(
        s: *mut RslCudaStreamRaw,
        qk: *mut f32,
        w: *const f32,
        n_heads: c_int,
        head_dim: c_int,
        base_pos: c_int,
        n_rows: c_int,
        inv_freq: *const f32,
        eps: f32,
        il: c_int,
    ) -> c_int;
    fn rsl_cuda_kv_scatter_rows_f32(
        s: *mut RslCudaStreamRaw,
        mirror: *mut f32,
        src: *const f32,
        n_new: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        col_base: c_int,
    ) -> c_int;
    // Stream-based device-resident RMSNorm + Qwen3 per-head q/k RMSNorm (#2
    // activation residency): device pointers, no internal round-trip.
    fn rsl_cuda_rmsnorm_dev_f32(
        s: *mut RslCudaStreamRaw,
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        n_rows: c_int,
        d: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_cuda_qk_head_norm_f32(
        s: *mut RslCudaStreamRaw,
        buf: *mut f32,
        w: *const f32,
        n_heads: c_int,
        head_dim: c_int,
        eps: f32,
    ) -> c_int;
    // Fused per-head RMSNorm + RoPE (bit-exact to qk_head_norm_f32 then rope_rows_f32).
    // `kmirror` (null for q) + `max_ctx`: when non-null, also scatter the post-RoPE row
    // to the f16 KV mirror at [head, base_pos+row, :] (fuses the decode K scatter).
    fn rsl_cuda_qk_norm_rope_f32(
        s: *mut RslCudaStreamRaw,
        buf: *mut f32,
        w: *const f32,
        inv_freq: *const f32,
        n_heads: c_int,
        head_dim: c_int,
        base_pos: c_int,
        n_rows: c_int,
        eps: f32,
        kmirror: *mut c_void,
        max_ctx: c_int,
        il: c_int,
    ) -> c_int;
    // The decode step's q/k RoPE and K/V f16 mirror rows in one launch (no head norms).
    fn rsl_cuda_qkv_rope_scatter_dpos(
        s: *mut RslCudaStreamRaw,
        q: *mut f32,
        k: *mut f32,
        v: *const f32,
        inv_freq: *const f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        d_pos: *const c_int,
        kmirror: *mut c_void,
        vmirror: *mut c_void,
        max_ctx: c_int,
        il: c_int,
    ) -> c_int;
    // The decode step's q/k norm + RoPE and K/V f16 mirror rows in one launch.
    fn rsl_cuda_qkv_norm_rope_scatter_dpos(
        s: *mut RslCudaStreamRaw,
        q: *mut f32,
        k: *mut f32,
        v: *const f32,
        qw: *const f32,
        kw: *const f32,
        inv_freq: *const f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        d_pos: *const c_int,
        eps: f32,
        kmirror: *mut c_void,
        vmirror: *mut c_void,
        max_ctx: c_int,
        il: c_int,
    ) -> c_int;
    // Device-pos fused qk-norm + RoPE (base_pos from d_pos[0], single decode row).
    fn rsl_cuda_qk_norm_rope_f32_dpos(
        s: *mut RslCudaStreamRaw,
        buf: *mut f32,
        w: *const f32,
        inv_freq: *const f32,
        n_heads: c_int,
        head_dim: c_int,
        d_pos: *const c_int,
        eps: f32,
        kmirror: *mut c_void,
        max_ctx: c_int,
        il: c_int,
    ) -> c_int;
    fn rsl_cuda_silu_mul_f32(
        s: *mut RslCudaStreamRaw,
        x: *const f32,
        y: *const f32,
        out: *mut f32,
        n: c_int,
    ) -> c_int;
    // P6-fusions (write-blind mirrors of the SYCL fused f32 kernels).
    fn rsl_cuda_rmsnorm_matvec_f32(
        s: *mut RslCudaStreamRaw,
        x: *const f32,
        wnorm: *const f32,
        wmat: *const f32,
        y: *mut f32,
        n_rows: c_int,
        k: c_int,
        m: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_cuda_down_residual_f32(
        s: *mut RslCudaStreamRaw,
        ff: *const f32,
        wmat: *const f32,
        resid: *const f32,
        y: *mut f32,
        n_rows: c_int,
        k: c_int,
        m: c_int,
    ) -> c_int;
    fn rsl_cuda_add_f32(
        s: *mut RslCudaStreamRaw,
        hidden: *mut f32,
        branch: *const f32,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_scale_f32(s: *mut RslCudaStreamRaw, x: *mut f32, f: f32, n: c_int) -> c_int;
    fn rsl_cuda_gelu_mul_f32(
        s: *mut RslCudaStreamRaw,
        g: *const f32,
        u: *const f32,
        out: *mut f32,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_hyb_conv_silu(
        s: *mut RslCudaStreamRaw,
        x: *const f32,
        w: *const f32,
        state: *mut f32,
        out: *mut f32,
        n: c_int,
        c: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_hyb_delta_rule(
        s: *mut RslCudaStreamRaw,
        qkv: *const f32,
        alpha: *const f32,
        beta: *const f32,
        ssm_a: *const f32,
        dt_bias: *const f32,
        state: *mut f32,
        o: *mut f32,
        n: c_int,
        n_v: c_int,
        n_qk: c_int,
        qk: c_int,
        c: c_int,
        vd: c_int,
        scr: *mut f32,
        scr_floats: i64,
    ) -> c_int;
    fn rsl_cuda_hyb_delta_chunk_floats(n: c_int, n_v: c_int, qk: c_int) -> i64;
    fn rsl_cuda_set_hyb_delta_chunk(v: c_int);
    fn rsl_cuda_set_hyb_delta_col(v: c_int);
    fn rsl_cuda_hyb_gated_rmsnorm(
        s: *mut RslCudaStreamRaw,
        o: *mut f32,
        z: *const f32,
        w: *const f32,
        rows: c_int,
        width: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_cuda_hyb_attn_post(
        s: *mut RslCudaStreamRaw,
        qg: *const f32,
        k: *const f32,
        v: *const f32,
        qn: *const f32,
        kn: *const f32,
        inv: *const f32,
        q: *mut f32,
        km: *mut c_void,
        vm: *mut c_void,
        kst: *mut f32,
        vst: *mut f32,
        sst: std::os::raw::c_long,
        shs: std::os::raw::c_long,
        n: c_int,
        nh: c_int,
        nkv: c_int,
        hd: c_int,
        rd: c_int,
        cap: c_int,
        dpos: *const c_int,
        pos0: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_cuda_hyb_attn_gate(
        s: *mut RslCudaStreamRaw,
        a: *mut f32,
        qg: *const f32,
        n: c_int,
        nh: c_int,
        hd: c_int,
    ) -> c_int;
    fn rsl_cuda_hyb_gated_rmsnorm_sig(
        s: *mut RslCudaStreamRaw,
        o: *mut f32,
        z: *const f32,
        w: *const f32,
        rows: c_int,
        width: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_cuda_q4_bcast(
        s: *mut RslCudaStreamRaw,
        h: *mut f32,
        e: *const f32,
        n: c_int,
        hc: c_int,
        d: c_int,
    ) -> c_int;
    fn rsl_cuda_q4_groups_rmsnorm(
        s: *mut RslCudaStreamRaw,
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        groups: c_int,
        ng: c_int,
        d: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_cuda_q4_hc_act(
        s: *mut RslCudaStreamRaw,
        dn: *mut f32,
        ij: *mut f32,
        n: c_int,
        rank: c_int,
        hc: c_int,
    ) -> c_int;
    fn rsl_cuda_q4_hc_combine(
        s: *mut RslCudaStreamRaw,
        up: *const f32,
        hn: *const f32,
        mix: *mut f32,
        n: c_int,
        hc: c_int,
        d: c_int,
    ) -> c_int;
    fn rsl_cuda_q4_hc_inject(
        s: *mut RslCudaStreamRaw,
        h: *mut f32,
        inj: *const f32,
        y: *const f32,
        n: c_int,
        hc: c_int,
        d: c_int,
    ) -> c_int;
    fn rsl_cuda_q4_ple_gate(
        s: *mut RslCudaStreamRaw,
        kn: *const f32,
        qn: *const f32,
        value: *const f32,
        gv: *mut f32,
        n: c_int,
        hc: c_int,
        d: c_int,
        scale: f32,
    ) -> c_int;
    fn rsl_cuda_q4_ple_conv(
        s: *mut RslCudaStreamRaw,
        h: *mut f32,
        gv: *const f32,
        x: *const f32,
        w: *const f32,
        hist: *mut f32,
        n: c_int,
        ch: c_int,
        k: c_int,
        dil: c_int,
    ) -> c_int;
    fn rsl_cuda_q4_attn_keys(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        km: *const c_void,
        vm: *const c_void,
        out: *mut f32,
        keys: *const c_int,
        koff: *const c_int,
        rows: c_int,
        nh: c_int,
        nkv: c_int,
        hd: c_int,
        cap: c_int,
        scale: f32,
    ) -> c_int;
    fn rsl_cuda_q4_ix_post(
        s: *mut RslCudaStreamRaw,
        q: *mut f32,
        qn: *const f32,
        inv: *const f32,
        rows: c_int,
        stride: c_int,
        ih: c_int,
        hd: c_int,
        rd: c_int,
        pos0: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_cuda_q4_ix_score(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        comp: *const f32,
        scores: *mut f32,
        rows: c_int,
        stride: c_int,
        ih: c_int,
        hd: c_int,
        score_stride: c_int,
        base: c_int,
        ratio: c_int,
        scale: f32,
    ) -> c_int;
    fn rsl_cuda_q4_ix_pick_scan(
        s: *mut RslCudaStreamRaw,
        koff: *mut c_int,
        base: c_int,
        ratio: c_int,
        budget: c_int,
        rows: c_int,
    ) -> c_int;
    fn rsl_cuda_q4_ix_pick(
        s: *mut RslCudaStreamRaw,
        scores: *const f32,
        keys: *mut c_int,
        koff: *mut c_int,
        rows: c_int,
        score_stride: c_int,
        base: c_int,
        ratio: c_int,
        budget: c_int,
    ) -> c_int;
    fn rsl_cuda_softcap_f32(
        s: *mut RslCudaStreamRaw,
        x: *mut f32,
        n: std::os::raw::c_long,
        c: f32,
    ) -> c_int;
    fn rsl_cuda_dense_mm(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        kind: c_int,
        x: *const f32,
        y: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_altup_router(
        s: *mut RslCudaStreamRaw,
        x: *const f32,
        rw: *const f32,
        out: *mut f32,
        n: c_int,
        d: c_int,
        ni: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_cuda_altup_predict(
        s: *mut RslCudaStreamRaw,
        st: *const f32,
        pred: *mut f32,
        modal: *const f32,
        p: *const f32,
        n: c_int,
        d: c_int,
        ni: c_int,
    ) -> c_int;
    fn rsl_cuda_altup_correct(
        s: *mut RslCudaStreamRaw,
        st: *mut f32,
        pred: *const f32,
        h: *const f32,
        modal: *const f32,
        c: *const f32,
        n: c_int,
        d: c_int,
        ni: c_int,
    ) -> c_int;
    fn rsl_cuda_mul_cols_f32(
        s: *mut RslCudaStreamRaw,
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        n: c_int,
        d: c_int,
    ) -> c_int;
    fn rsl_cuda_rescale_rows_f32(
        s: *mut RslCudaStreamRaw,
        x: *mut f32,
        r: *const f32,
        n: c_int,
        d: c_int,
    ) -> c_int;
    fn rsl_cuda_gauss_topk_rows_f32(
        s: *mut RslCudaStreamRaw,
        g: *mut f32,
        n: c_int,
        f: c_int,
        z: f32,
    ) -> c_int;
    fn rsl_cuda_gelu_mul_strided_f32(
        s: *mut RslCudaStreamRaw,
        g: *const f32,
        u: *const f32,
        out: *mut f32,
        rows: c_int,
        width: c_int,
        u_stride: c_int,
    ) -> c_int;
    fn rsl_cuda_flash_attn_rows_f16(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        d_pos: *const c_int,
        kv_base: c_int,
        n_rows: c_int,
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_moe_route_topk(
        s: *mut RslCudaStreamRaw,
        x: *const f32,
        router: *const f32,
        sel_bias: *const f32,
        shared_gate: *const f32,
        n_exp: c_int,
        d: c_int,
        top_k: c_int,
        gating_sigmoid: c_int,
        norm_topk: c_int,
        wscale: f32,
        ids: *mut c_int,
        wts: *mut f32,
        shared_scale: *mut f32,
    ) -> c_int;
    fn rsl_cuda_moe_route_topk_rows(
        s: *mut RslCudaStreamRaw,
        x: *const f32,
        router: *const f32,
        sel_bias: *const f32,
        shared_gate: *const f32,
        n_exp: c_int,
        d: c_int,
        top_k: c_int,
        gating_sigmoid: c_int,
        norm_topk: c_int,
        wscale: f32,
        ids: *mut c_int,
        wts: *mut f32,
        shared_scale: *mut f32,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_moe_step_gate_up(
        s: *mut RslCudaStreamRaw,
        kind: c_int,
        gate_tab: *const c_void,
        up_tab: *const c_void,
        ids: *const c_int,
        x: *const f32,
        ff: *mut f32,
        top_k: c_int,
        d_ff: c_int,
        d_model: c_int,
    ) -> c_int;
    fn rsl_cuda_moe_gather_rows(
        s: *mut RslCudaStreamRaw,
        x: *const f32,
        perm: *const c_int,
        xp: *mut f32,
        rows: c_int,
        d: c_int,
    ) -> c_int;
    fn rsl_cuda_moe_combine_rows(
        s: *mut RslCudaStreamRaw,
        dp: *const f32,
        combine: *const c_int,
        wts: *const f32,
        top_k: c_int,
        shared_out: *const f32,
        shared_scale: *const f32,
        out: *mut f32,
        n: c_int,
        d: c_int,
        accum: c_int,
    ) -> c_int;
    fn rsl_cuda_moe_step_down(
        s: *mut RslCudaStreamRaw,
        kind: c_int,
        down_tab: *const c_void,
        ids: *const c_int,
        wts: *const f32,
        ff: *const f32,
        shared_out: *const f32,
        shared_scale: *const f32,
        hidden: *mut f32,
        top_k: c_int,
        d_model: c_int,
        d_ff: c_int,
    ) -> c_int;
    fn rsl_cuda_moe_host_ensure(s: *mut RslCudaStreamRaw) -> c_int;
    fn rsl_cuda_moe_host_begin(
        s: *mut RslCudaStreamRaw,
        io: *mut f32,
        x: *const f32,
        picks: *const c_void,
        d: c_int,
        n_pick: c_int,
        func: unsafe extern "C" fn(*mut c_void),
        data: *mut c_void,
        y: *mut f32,
    ) -> c_int;
    fn rsl_cuda_moe_host_end(
        s: *mut RslCudaStreamRaw,
        hidden: *mut f32,
        y: *const f32,
        shared_out: *const f32,
        shared_scale: *const f32,
        d: c_int,
    ) -> c_int;
    fn rsl_cuda_host_register(p: *mut c_void, bytes: u64) -> c_int;
    fn rsl_cuda_host_unregister(p: *mut c_void) -> c_int;
    fn rsl_cuda_moe_stage_copy(
        s: *mut RslCudaStreamRaw,
        dst: *const *mut c_void,
        src: *const *const c_void,
        bytes: *const u64,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_moe_stage_wait(s: *mut RslCudaStreamRaw) -> c_int;
    fn rsl_cuda_moe_stage_release(s: *mut RslCudaStreamRaw) -> c_int;
    fn rsl_cuda_moe_stage_sync(s: *mut RslCudaStreamRaw) -> c_int;
    fn rsl_cuda_moe_stage_ensure(s: *mut RslCudaStreamRaw) -> c_int;
    fn rsl_cuda_moe_stage_wait_free(s: *mut RslCudaStreamRaw) -> c_int;
    fn rsl_cuda_moe_stage_chunk(
        s: *mut RslCudaStreamRaw,
        dst: *mut c_void,
        src: *const c_void,
        bytes: u64,
        ev: *mut c_void,
    ) -> c_int;
    fn rsl_cuda_moe_stage_mark_ready(s: *mut RslCudaStreamRaw) -> c_int;
    fn rsl_cuda_event_sync(e: *mut c_void) -> c_int;
    fn rsl_cuda_rows_dequant(
        s: *mut RslCudaStreamRaw,
        raw: *const c_void,
        dense: c_int,
        fmt: c_int,
        n: c_int,
        width: c_int,
        row_bytes: usize,
        scale: f32,
        out: *mut f32,
    ) -> c_int;
    fn rsl_cuda_embedding_lookup_f32(
        s: *mut RslCudaStreamRaw,
        table: *const f32,
        ids: *const c_int,
        out: *mut f32,
        n_ids: c_int,
        d: c_int,
    ) -> c_int;
    fn rsl_cuda_flash_attn_decode_f32(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    // Fused split-KV decode (atomic last-block-combines) — standalone EAGER entry for
    // the attn:decode_splitfused parity probe. `partials` = [n_heads*n_splits*(head_dim+2)]
    // f32, `counter` = [n_heads] ints (the entry memsets it).
    fn rsl_cuda_flash_attn_decode_splitfused_f32(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        partials: *mut f32,
        counter: *mut c_int,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        n_splits: c_int,
        window: c_int,
        softcap: f32,
    ) -> c_int;
    // GQA-group-shared split-KV decode flash (EAGER probe entry). Returns -2 for an
    // unsupported n_gqa (caller falls back to the split-fused kernel).
    fn rsl_cuda_flash_attn_decode_splitfused_gqa_f32(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        partials: *mut f32,
        counter: *mut c_int,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        n_splits: c_int,
        window: c_int,
        softcap: f32,
    ) -> c_int;
    // float4 + depth-2 pipelined split-KV decode flash (EAGER probe entry). Returns -2
    // for head_dim % 128 != 0 (caller falls back to the split-fused kernel).
    fn rsl_cuda_flash_attn_decode_splitfused_pipe4_f32(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        partials: *mut f32,
        counter: *mut c_int,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        n_splits: c_int,
        window: c_int,
        softcap: f32,
    ) -> c_int;
    // CP (context parallelism): one decode-attention PARTIAL over a compact position
    // block on `device`, returned to host as [n_heads*(head_dim+2)] {acc,m,l} per head.
    fn rsl_cuda_cp_decode_partial_f32(
        device: c_int,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        partials: *mut f32,
        n_heads: c_int,
        n_gqa: c_int,
        head_dim: c_int,
        kv_len: c_int,
        scale: f32,
        window: c_int,
        softcap: f32,
    ) -> c_int;
    // Device-pos twins of rope_f32 / kv_scatter_rows_f32 / flash_attn_decode_f32
    // for the PERSISTENT capture-once decode step graph: the position is read from
    // a 1-int device buffer `d_pos`, so the captured graph is static (only d_pos's
    // CONTENTS change between token replays, never the nodes).
    fn rsl_cuda_rope_f32_dpos(
        s: *mut RslCudaStreamRaw,
        qk: *mut f32,
        n_heads: c_int,
        head_dim: c_int,
        d_pos: *const c_int,
        inv_freq: *const f32,
        il: c_int,
    ) -> c_int;
    fn rsl_cuda_kv_scatter_rows_f32_dpos(
        s: *mut RslCudaStreamRaw,
        mirror: *mut f32,
        src: *const f32,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        d_pos: *const c_int,
    ) -> c_int;
    fn rsl_cuda_flash_attn_decode_f32_dpos(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        d_pos: *const c_int,
        window: c_int,
        softcap: f32,
    ) -> c_int;
    // One-launch gather of column d_pos of `n_bufs` KV mirrors (device pointer table)
    // into a contiguous staging buffer - the decode step graph's host-drain source.
    fn rsl_cuda_kv_gather_cols_dpos(
        s: *mut RslCudaStreamRaw,
        stage: *mut std::ffi::c_void,
        mirrors: *const std::ffi::c_void,
        n_bufs: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        d_pos: *const c_int,
        f16: c_int,
    ) -> c_int;
    // f16-mirror twins of the two _dpos entries above, for the whole-decode-step graph
    // when the shared KV mirror is f16 (the fast-prefill dtype). `mirror`/`k`/`v` are
    // `__half*` device buffers (passed as void*).
    fn rsl_cuda_kv_scatter_rows_f16_dpos(
        s: *mut RslCudaStreamRaw,
        mirror: *mut std::ffi::c_void,
        src: *const f32,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        d_pos: *const c_int,
    ) -> c_int;
    fn rsl_cuda_flash_attn_decode_f16_dpos(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        d_pos: *const c_int,
        window: c_int,
        softcap: f32,
    ) -> c_int;
    // Process-wide override for the software-pipelined decode flash (driven by the
    // `attn:decode_pipeline` verdict from accel.rs). v: 0=base kernel, 1=pipe kernel,
    // anything else = clear the override (fall back to RUSTLLAMA_DECODE_ATTN_PIPELINE).
    fn rsl_cuda_set_decode_attn_pipeline(v: c_int);
    // Process-wide override for the split-KV FUSED decode flash (driven by the
    // `attn:decode_split_fused` verdict). v: 0=off, 1=on, else = clear the override
    // (fall back to RUSTLLAMA_DECODE_ATTN_SPLIT_FUSED).
    fn rsl_cuda_set_decode_attn_split_fused(v: c_int);
    // Capture-safe override for the GQA-group-shared split-KV decode flash (driven by
    // the `attn:decode_flash_gqa` verdict). v: 0=off, 1=on, else = clear the override
    // (fall back to RUSTLLAMA_DECODE_FLASH_GQA).
    fn rsl_cuda_set_decode_flash_gqa(v: c_int);
    // Capture-safe override for the float4+pipe2 split-KV decode flash (driven by the
    // `attn:decode_flash_pipe4` verdict). v: 0=off, 1=on, else = clear the override
    // (fall back to RUSTLLAMA_DECODE_FLASH_PIPE4).
    fn rsl_cuda_set_decode_flash_pipe4(v: c_int);
    // Capture-safe override for the 64x128 fragment-direct prefill GEMM tile
    // (1 on / 0 off / -1 env). accel pushes the verdict-driven decision.
    fn rsl_cuda_set_gemm_64x128(v: c_int);
    // Override for the fused direct-Q4_K MMQ vs the int8-repack MMQ prefill GEMM
    // (1 direct / 0 repack / -1 env-default-on). accel pushes the verdict decision.
    fn rsl_cuda_set_q4k_direct(v: c_int);
    // Force for the register-direct small-batch GEMMs (1 on / 0 staged / -1 env default).
    fn rsl_cuda_set_gemm_small_reg(v: c_int);
    // Force the warp-specialized GEMMs' stream-K tail (1 on / 0 whole tiles / -1 env default).
    fn rsl_cuda_set_gemm_ws_sk(v: c_int);
    // Force the raw register-direct GEMM's stream-K form (1 on / 0 off / -1 env + size rule).
    fn rsl_cuda_set_gemm_reg_sk(v: c_int);
    // The tensor-core 512-wide flash prefill (1 on / 0 the CUDA-core kernel / -1 env default).
    fn rsl_cuda_set_attn_wide_tc(v: c_int);
    // The GQA flash prefill's fp16-accumulate P V (1 on / 0 off / -1 env default, off).
    fn rsl_cuda_set_attn_pvh(v: c_int);
    fn rsl_cuda_set_attn_split_force(f: c_int);
    fn rsl_cuda_q4k_quant_hold(s: *mut RslCudaStreamRaw, on: c_int);
    fn rsl_cuda_gemm_q4_k_group(
        s: *mut RslCudaStreamRaw,
        n: c_int,
        w: *const *const c_void,
        out: *const *mut f32,
        m: *const c_int,
        x: *const f32,
        k: c_int,
        n_tok: c_int,
        swiglu: c_int,
    ) -> c_int;
    fn rsl_cuda_gemm_q5_k_group(
        s: *mut RslCudaStreamRaw,
        n: c_int,
        w: *const *const c_void,
        out: *const *mut f32,
        m: *const c_int,
        x: *const f32,
        k: c_int,
        n_tok: c_int,
        swiglu: c_int,
    ) -> c_int;
    fn rsl_cuda_gemm_arm_silu_gate(s: *mut RslCudaStreamRaw, gate: *const f32);
    fn rsl_cuda_gemm_take_silu_done(s: *mut RslCudaStreamRaw) -> c_int;
    // The gated FFN's activation the fused gate / up epilogues apply: 0 SiLU, 1 gelu_tanh.
    fn rsl_cuda_set_glu_act(s: *mut RslCudaStreamRaw, act: c_int);
    // K-split reduce hand-off (see rsl_cuda_gemm_arm_defer_reduce in the .cu): the next
    // one-matrix short-batch GEMM may leave its partials for the residual add to sum.
    fn rsl_cuda_gemm_arm_defer_reduce(s: *mut RslCudaStreamRaw);
    fn rsl_cuda_gemm_take_deferred(s: *mut RslCudaStreamRaw, part: *mut *const f32) -> c_int;
    fn rsl_cuda_gemm_take_deferred_keep(s: *mut RslCudaStreamRaw, part: *mut *const f32) -> c_int;
    // The prefill block's q / k / v K-split hand-off (rsl_cuda_gemm_defer_qkv in the .cu):
    // while armed, their GEMMs leave their partials for the fused qkv-post kernel to sum.
    fn rsl_cuda_gemm_defer_qkv(s: *mut RslCudaStreamRaw, on: c_int);
    fn rsl_cuda_gemm_defer_flush(s: *mut RslCudaStreamRaw) -> c_int;
    // The per-layer prefill graphs' validity inputs (see `prefill_layer_graph_run`): the
    // device-memory free generation, the dispatch-override epoch, and the stream's issue
    // state (an opaque fixed-size blob).
    fn rsl_cuda_free_gen() -> u64;
    fn rsl_cuda_cfg_epoch() -> u64;
    fn rsl_cuda_issue_state_size() -> usize;
    fn rsl_cuda_issue_state_get(s: *const RslCudaStreamRaw, out: *mut c_void);
    fn rsl_cuda_issue_state_set(s: *mut RslCudaStreamRaw, inp: *const c_void);
    // RMSNorm pre-quantization (rsl_cuda_arm_act_quant): the next norm launch also writes
    // its output's int8 quantization, which the next quant hold adopts.
    fn rsl_cuda_arm_act_quant(s: *mut RslCudaStreamRaw);
    fn rsl_cuda_silu_mul_quant_f32(
        s: *mut RslCudaStreamRaw,
        x: *const f32,
        y: *const f32,
        out: *mut f32,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_add_ks_f32(
        s: *mut RslCudaStreamRaw,
        hidden: *mut f32,
        part: *const f32,
        ks: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_cuda_add_rmsnorm_ks_f32(
        s: *mut RslCudaStreamRaw,
        hidden: *mut f32,
        part: *const f32,
        ks: c_int,
        branch: *mut f32,
        w: *const f32,
        y_norm: *mut f32,
        n_rows: c_int,
        d: c_int,
        eps: f32,
    ) -> c_int;
    // Override for the Q4_K MMVQ decode rows-per-block body (1/2/4; else clears to the
    // env/default 2). accel pushes the per-system `matvec:q4_k_rows4` verdict decision.
    fn rsl_cuda_set_q4k_rows(v: c_int);
    // Eager pre-capture allocation of the split-KV fused decode scratch (partials +
    // per-head arrival counter). No-op unless the fused-split gate is on; MUST be
    // called OUTSIDE graph capture (cudaMalloc is illegal mid-capture). Best-effort.
    fn rsl_cuda_ensure_fd_scratch(
        s: *mut RslCudaStreamRaw,
        n_heads: c_int,
        head_dim: c_int,
    ) -> c_int;
    // GPU paged attention (Phase B): block-table flash-decode against the
    // whole-pool device mirror. `block_table` = [ceil(kv_len/page_size)] i32.
    fn rsl_cuda_flash_attn_decode_paged_f32(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        kv_pool: *const f32,
        block_table: *const c_int,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        layer_idx: c_int,
        n_layers: c_int,
        page_size: c_int,
        kv_len: c_int,
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_flash_attn_prefill_f32(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len_base: c_int,
        n_new: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;

    // Tensor-core (FP16 WMMA) twin of the above — same signature + semantics,
    // lossy (fp16 QK/PV). Returns -1 on an unsupported shape (non-16-aligned
    // head_dim) so the caller falls back to the scalar kernel.
    fn rsl_cuda_flash_attn_prefill_f16_tc(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len_base: c_int,
        n_new: c_int,
        window: c_int,
        softcap: f32,
        // Whole-mirror f16 KV: 1 ⇒ k/v point into an f16 KV mirror (read as __half
        // on load); 0 ⇒ the legacy f32 mirror (__float2half on load). Passthrough
        // at 0 ⇒ byte-identical to before.
        kv_f16: c_int,
    ) -> c_int;

    // A bidirectional encoder's attention over an f16 K/V mirror: the GQA prefill
    // kernel's BI form (keys up to `future` positions after each row too).
    fn rsl_cuda_flash_attn_prefill_bidir_f16(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const c_void,
        v: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len_base: c_int,
        n_new: c_int,
        window: c_int,
        future: c_int,
        softcap: f32,
    ) -> c_int;

    // f16-KV decode flash (whole-mirror f16 KV): q/out stay f32, k/v point into the
    // f16 KV mirror (passed as *const u16 ≈ __half). Same semantics as
    // rsl_cuda_flash_attn_decode_f32, half the KV bytes.
    fn rsl_cuda_flash_attn_decode_f16kv(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const u16,
        v: *const u16,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        window: c_int,
        softcap: f32,
    ) -> c_int;

    // Q8_0 K/V mirror: quantized twin of the f16 mirror. Each mirror holds the
    // int8 codes [n_kv_heads, max_ctx, head_dim] followed by one f32 absmax scale
    // per row [n_kv_heads * max_ctx]; the kernels locate the scale array with
    // rsl_q8_scales(). Same KV bytes as f16 is NOT the point — this halves KV vs
    // f16 at the cost of an on-store quant + a per-row rescale in attention.
    // Store the post-RoPE rows quantized (scatter twin) …
    fn rsl_cuda_kv_q8_store_rows(
        s: *mut RslCudaStreamRaw,
        km: *mut c_void,
        vm: *mut c_void,
        k: *const f32,
        v: *const f32,
        n_rows: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        base: c_int,
        d_pos: *const c_int,
    ) -> c_int;

    // … fused q/k-RMSNorm + RoPE + Q8_0 store for the d_pos (one position per
    // row) path, the Q8_0 twin of qkv_post_f32's mirror write.
    fn rsl_cuda_qkv_post_q8_dpos(
        s: *mut RslCudaStreamRaw,
        q: *mut f32,
        k: *mut f32,
        v: *const f32,
        qw: *const f32,
        kw: *const f32,
        inv_freq: *const f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        d_pos: *const c_int,
        eps: f32,
        kmirror: *mut c_void,
        vmirror: *mut c_void,
        max_ctx: c_int,
        il: c_int,
    ) -> c_int;

    // Decode flash over the Q8_0 mirror: q/out f32, k/v point into the mirror
    // (codes + scales). Per-row scales ride through the Q·K dot and the P·V
    // weighting. Same semantics as rsl_cuda_flash_attn_decode_f32.
    fn rsl_cuda_flash_attn_decode_q8kv(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const c_void,
        v: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        d_pos: *const c_int,
        window: c_int,
        softcap: f32,
    ) -> c_int;

    // Prefill flash over the Q8_0 mirror via the tensor-core path: dequant the
    // [kv_len_base, kv_len_base+n_new) window to an f16 staging buffer (`deq`,
    // deq_bytes >= 2 * n_kv_heads * kv_len * head_dim * 2) and run the f16 TC
    // kernel. Returns -2 (and disarms act_quant) on an unsupported shape.
    fn rsl_cuda_flash_attn_prefill_q8kv_tc(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k: *const c_void,
        v: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len_base: c_int,
        n_new: c_int,
        window: c_int,
        softcap: f32,
        deq: *mut c_void,
        deq_bytes: usize,
    ) -> c_int;

    // f16 twin of rsl_cuda_kv_scatter_rows_f32: scatter n_new post-RoPE f32 rows
    // into the head-major KV mirror at col_base, converting to f16 on store
    // (mirror as *mut u16 ≈ __half). Serves prefill (n_new) + decode (n_new=1).
    fn rsl_cuda_kv_scatter_rows_f16(
        s: *mut RslCudaStreamRaw,
        mirror: *mut u16,
        src: *const f32,
        n_new: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        col_base: c_int,
    ) -> c_int;
    // The prefill block's q/k norm + RoPE and K/V mirror + staging writes in one launch
    // (head_dim 128); 1 = not applicable, nothing launched.
    fn rsl_cuda_qkv_post_f32(
        s: *mut RslCudaStreamRaw,
        q: *mut f32,
        k: *const f32,
        v: *const f32,
        qw: *const f32,
        kw: *const f32,
        qb: *const f32,
        kb: *const f32,
        vb: *const f32,
        inv_freq: *const f32,
        km: *mut c_void,
        vm: *mut c_void,
        mf16: c_int,
        ks: *mut c_void,
        vs: *mut c_void,
        sf16: c_int,
        n_new: c_int,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        base_pos: c_int,
        eps: f32,
        il: c_int,
    ) -> c_int;

    // Quantized-KV flash attention (F32 Q/out, packed K/V dequantized
    // on the fly). K/V are packed-byte device pointers.
    fn rsl_cuda_flash_attn_decode_q4_0(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_flash_attn_prefill_q4_0(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len_base: c_int,
        n_new: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_flash_attn_decode_nvfp4(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_flash_attn_prefill_nvfp4(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len_base: c_int,
        n_new: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    // MXFP4/6/8-KV flash: 32-elem blocks + trailing E8M0 scale byte
    // (bytes_per_row = (head_dim/32)*{17,25,33}); mirror the NVFP4 entries.
    fn rsl_cuda_flash_attn_decode_mxfp4(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_flash_attn_prefill_mxfp4(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len_base: c_int,
        n_new: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_flash_attn_decode_mxfp6(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_flash_attn_prefill_mxfp6(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len_base: c_int,
        n_new: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_flash_attn_decode_mxfp8(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_flash_attn_prefill_mxfp8(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len_base: c_int,
        n_new: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_flash_attn_decode_tq(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        bits: c_int,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_flash_attn_prefill_tq(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        bits: c_int,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len_base: c_int,
        n_new: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    // Q8_0-KV flash: i8 K/V slab + per-row f32 scale (see safe wrappers).
    fn rsl_cuda_flash_attn_decode_q8_0(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_flash_attn_prefill_q8_0(
        s: *mut RslCudaStreamRaw,
        q: *const f32,
        k_packed: *const c_void,
        v_packed: *const c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len_base: c_int,
        n_new: c_int,
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_cuda_argmax_f32(
        s: *mut RslCudaStreamRaw,
        logits: *const f32,
        vocab: c_int,
        out_idx: *mut c_int,
    ) -> c_int;

    // ---- Blackwell SM12x tensor-core GEMMs (cuda/rsl_blackwell.cuh) ----
    // `*_available` is 1 only when this binary compiled the real `mma.sync`
    // path (an SM12x `a`/`f` arch was in RUSTLLAMA_CUDA_ARCHS) AND device
    // `dev` is SM12x Blackwell. The GEMM entry points take W (M×K, packed
    // FP4), X (N×K f32, quantized to FP4 in-kernel => W4A4), OUT (N×M f32),
    // and return -2 when the TC path is unavailable so the caller falls back.
    fn rsl_cuda_blackwell_tc_available(dev: c_int) -> c_int;
    fn rsl_cuda_gemm_nvfp4_tc_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_gemm_mxfp4_tc_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    // FP8 (MXFP8, W8A8) and FP6 (MXFP6, W6A6) block-scaled TC GEMMs
    // (kind::mxf8f6f4, m16n8k32, K % 32 == 0). Same (M,N,K)/return contract.
    fn rsl_cuda_gemm_mxfp8_tc_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_gemm_mxfp6_tc_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    // Phase 4: TMA-staged NVFP4 (cp.async.bulk activation staging). Same
    // (M,N,K)/return contract as rsl_cuda_gemm_nvfp4_tc_f32.
    fn rsl_cuda_gemm_nvfp4_tc_tma_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    // Phase 5: 2:4 structured-sparse FP8 GEMM. W = dense E4M3 (1 B/elem),
    // magnitude-pruned to 2:4 on-device + mma.sp. OPT-IN (quality caveat).
    fn rsl_cuda_gemm_fp8_sp24_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;

    // Hopper (sm_90a) FP8 `wgmma.mma_async` tensor-core GEMM (MXFP8 W8A8,
    // m64n16k32, K % 32 == 0) + a TMA-staged variant. Same (M,N,K)/return
    // contract as the Blackwell GEMMs; return -2 when the Hopper TC path is
    // unavailable so the caller falls back to the scalar path. WRITE-BLIND:
    // compile-only — the project has no GH200 to runtime-validate these.
    fn rsl_cuda_hopper_tc_available(dev: c_int) -> c_int;
    fn rsl_cuda_gemm_mxfp8_wgmma_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_cuda_gemm_mxfp8_wgmma_tma_f32(
        s: *mut RslCudaStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;

    fn rsl_cuda_consume_error_count() -> c_int;
    fn rsl_cuda_clear_error();
}

/// Whether this binary compiled the Blackwell SM12x tensor-core GEMM path
/// (an `a`/`f` SM12x arch was in `RUSTLLAMA_CUDA_ARCHS`) AND device `dev` is a
/// real SM12x Blackwell GPU. `false` on every non-Blackwell host and on a
/// default (Ampere→Hopper) build — callers keep the scalar packed path there.
pub fn blackwell_tc_available(dev: u32) -> bool {
    // SAFETY: no pointer args; the shim queries cudaDeviceProp internally.
    unsafe { rsl_cuda_blackwell_tc_available(dev as c_int) == 1 }
}

/// The Blackwell FP4 tensor-core GEMMs. `kind` selects NVFP4 vs MXFP4. See the
/// extern block's note for the operand contract. Returns `Err(Kernel(-2))`
/// when the TC path is unavailable (the caller then uses the scalar path);
/// any other non-zero rc is a launch error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaFp4TcKind {
    Nvfp4,
    Mxfp4,
}

/// Run a Blackwell FP4 tensor-core GEMM: `out[N×M] = X[N×K] · W[M×K]ᵀ`, W in
/// FP4 (NVFP4/MXFP4) blocks, X f32 (quantized to FP4 on the fly). `K % 64 == 0`.
///
/// # Safety
/// `w`/`x`/`out` must be live device buffers on `stream` sized for (M,N,K):
/// `w` = M rows of FP4 blocks, `x` = N·K f32, `out` = N·M f32.
pub unsafe fn gemm_fp4_tc_f32(
    kind: CudaFp4TcKind,
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), CudaError> {
    let rc = match kind {
        CudaFp4TcKind::Nvfp4 => {
            rsl_cuda_gemm_nvfp4_tc_f32(stream.raw(), w, x, out, m as c_int, n as c_int, k as c_int)
        }
        CudaFp4TcKind::Mxfp4 => {
            rsl_cuda_gemm_mxfp4_tc_f32(stream.raw(), w, x, out, m as c_int, n as c_int, k as c_int)
        }
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Blackwell MXFP8 (W8A8) tensor-core GEMM: `out[N×M] = X[N×K] · W[M×K]ᵀ`, W in
/// MXFP8 (per-32 E8M0, E4M3 elements), X f32 (quantized to E4M3 on the fly).
/// `K % 32 == 0`. `Err(Kernel(-2))` when the TC path is unavailable.
///
/// # Safety
/// `w` (M rows of MXFP8 blocks), `x` (N·K f32), `out` (N·M f32) must be live
/// device buffers on `stream`.
pub unsafe fn gemm_mxfp8_tc_f32(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), CudaError> {
    let rc =
        rsl_cuda_gemm_mxfp8_tc_f32(stream.raw(), w, x, out, m as c_int, n as c_int, k as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Blackwell MXFP6 (W6A6) tensor-core GEMM, as [`gemm_mxfp8_tc_f32`] but W in
/// MXFP6 (per-32 E8M0, E3M2 elements), activations quantized to E3M2.
///
/// # Safety
/// As [`gemm_mxfp8_tc_f32`], with `w` holding MXFP6 (25B/32) blocks.
pub unsafe fn gemm_mxfp6_tc_f32(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), CudaError> {
    let rc =
        rsl_cuda_gemm_mxfp6_tc_f32(stream.raw(), w, x, out, m as c_int, n as c_int, k as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Whether this binary compiled the Hopper sm_90a FP8 `wgmma` tensor-core GEMM
/// path (an sm_90x `a`/`f` arch was in `RUSTLLAMA_CUDA_ARCHS`) AND device `dev`
/// is a real Hopper (sm_90) GPU. `false` on every non-Hopper host and on a
/// default (Ampere→Hopper, non-accelerated) build. WRITE-BLIND: never validated
/// at runtime by this project (no GH200) — a GH200 owner confirms via
/// `doctor --cuda-parity`.
pub fn hopper_tc_available(dev: u32) -> bool {
    // SAFETY: no pointer args; the shim queries cudaDeviceProp internally.
    unsafe { rsl_cuda_hopper_tc_available(dev as c_int) == 1 }
}

/// Hopper MXFP8 (W8A8) FP8 `wgmma` tensor-core GEMM: `out[N×M] = X[N×K] · W[M×K]ᵀ`,
/// W in MXFP8 (per-32 E8M0, E4M3 elements), X f32 (quantized to E4M3 on the fly).
/// `K % 32 == 0`. `tma` selects the `cp.async.bulk`-staged variant.
/// `Err(Kernel(-2))` when the Hopper TC path is unavailable (caller falls back
/// to the scalar path). WRITE-BLIND: compile-only, no GH200 to validate.
///
/// # Safety
/// `w` (M rows of MXFP8 blocks), `x` (N·K f32), `out` (N·M f32) must be live
/// device buffers on `stream`.
pub unsafe fn gemm_mxfp8_wgmma_f32(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    tma: bool,
) -> Result<(), CudaError> {
    let rc = if tma {
        rsl_cuda_gemm_mxfp8_wgmma_tma_f32(
            stream.raw(),
            w,
            x,
            out,
            m as c_int,
            n as c_int,
            k as c_int,
        )
    } else {
        rsl_cuda_gemm_mxfp8_wgmma_f32(stream.raw(), w, x, out, m as c_int, n as c_int, k as c_int)
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Blackwell TMA-staged NVFP4 tensor-core GEMM — numerically identical to
/// [`gemm_fp4_tc_f32`] with `Nvfp4`, but stages the activation tile via
/// `cp.async.bulk` + an mbarrier (Phase 4). `K % 64 == 0`.
///
/// # Safety
/// As [`gemm_fp4_tc_f32`].
pub unsafe fn gemm_nvfp4_tc_tma_f32(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), CudaError> {
    let rc =
        rsl_cuda_gemm_nvfp4_tc_tma_f32(stream.raw(), w, x, out, m as c_int, n as c_int, k as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Blackwell 2:4 structured-sparse FP8 tensor-core GEMM. `w` is a DENSE E4M3
/// weight (1 byte/elem, M×K, row-major); the kernel magnitude-prunes each
/// 4-group to 2:4 and runs `mma.sp`. `K % 64 == 0`.
///
/// QUALITY CAVEAT: 2:4 magnitude pruning drops 50% of weights per 4-group — a
/// no-op only for 2:4-trained models, otherwise a silent accuracy loss. Use
/// only for sparsity-aware models or accepted-loss scenarios.
///
/// # Safety
/// `w` (M·K E4M3 bytes), `x` (N·K f32), `out` (N·M f32) must be live device
/// buffers on `stream`.
pub unsafe fn gemm_fp8_sp24_f32(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), CudaError> {
    let rc =
        rsl_cuda_gemm_fp8_sp24_f32(stream.raw(), w, x, out, m as c_int, n as c_int, k as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Number of visible NVIDIA CUDA devices (0 when none / driver absent).
pub fn device_count() -> u32 {
    // SAFETY: no pointer args; the C shim returns a plain count.
    unsafe { rsl_cuda_device_count().max(0) as u32 }
}

/// Properties of CUDA device `idx`.
pub fn device_info(idx: u32) -> Result<CudaDeviceInfo, CudaError> {
    let mut name = [0 as c_char; 256];
    let mut mem: u64 = 0;
    let mut maj: c_int = 0;
    let mut min: c_int = 0;
    let mut uuid: [u8; 16] = [0u8; 16];
    // SAFETY: all out-pointers reference live stack storage; the shim
    // NUL-terminates `name` within `name_cap` and writes 16 UUID bytes.
    let rc = unsafe {
        rsl_cuda_device_info(
            idx as c_int,
            name.as_mut_ptr(),
            256,
            &mut mem,
            &mut maj,
            &mut min,
            uuid.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(CudaError::NoSuchDevice(idx));
    }
    let name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Ok(CudaDeviceInfo {
        name,
        total_mem_bytes: mem,
        compute_capability: (maj, min),
        uuid,
    })
}

/// Whether CUDA device `idx` allocates from system RAM (no memory of its own): an
/// integrated GPU (Jetson / Thor), or on an aarch64 host one whose memory matches the
/// system's (DGX Spark's GB10). `false` when the query fails.
pub fn device_is_unified(idx: u32) -> bool {
    // SAFETY: FFI; reads device properties.
    unsafe { rsl_cuda_device_unified(idx as c_int) == 1 }
}

/// Current FREE device memory (bytes) on CUDA device `idx`, or `None` if the query
/// fails. Used by the decode step-graph VRAM-fit gate to decline (→ per-layer) before
/// a near-full card would OOM the capture's scratch allocs. On a unified-memory device
/// ([`device_is_unified`]) the larger of `cudaMemGetInfo`'s figure and `/proc/meminfo`'s
/// MemAvailable — NVIDIA's DGX Spark guidance: `cudaMemGetInfo` understates what can be
/// allocated there (it does not count reclaimable memory).
pub fn device_free_bytes(idx: u32) -> Option<u64> {
    let mut free_b: u64 = 0;
    let mut total_b: u64 = 0;
    // SAFETY: both out-pointers reference live stack storage.
    let rc = unsafe { rsl_cuda_mem_info(idx as c_int, &mut free_b, &mut total_b) };
    if rc == 0 {
        Some(free_b)
    } else {
        None
    }
}

/// RMSNorm over `n_rows` rows of length `d`: `y = x·rsqrt(mean(x²)+eps)·w`.
/// `x`/`y` are `n_rows*d`; `w` is `d`.
pub fn rmsnorm_f32(
    x: &[f32],
    w: &[f32],
    y: &mut [f32],
    n_rows: usize,
    d: usize,
    eps: f32,
) -> Result<(), CudaError> {
    assert_eq!(x.len(), n_rows * d);
    assert_eq!(y.len(), n_rows * d);
    assert!(w.len() >= d);
    // SAFETY: slices outlive the call; lengths are checked above.
    let rc = unsafe {
        rsl_cuda_rmsnorm_f32(
            x.as_ptr(),
            w.as_ptr(),
            y.as_mut_ptr(),
            n_rows as c_int,
            d as c_int,
            eps,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Dense f32 mat-vec: `out[m] = Σ_k W[m*k_dim+k]·x[k]` (row-major W).
pub fn matvec_f32(
    weights: &[f32],
    x: &[f32],
    out: &mut [f32],
    m_rows: usize,
    k_dim: usize,
) -> Result<(), CudaError> {
    assert_eq!(weights.len(), m_rows * k_dim);
    assert!(x.len() >= k_dim);
    assert!(out.len() >= m_rows);
    // SAFETY: slices outlive the call; lengths are checked above.
    let rc = unsafe {
        rsl_cuda_matvec_f32(
            weights.as_ptr(),
            x.as_ptr(),
            out.as_mut_ptr(),
            m_rows as c_int,
            k_dim as c_int,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// S_K quantized expert matvec (S4_K codec): fused decode+matvec for MoE experts.
/// Weights are S_K superblock-encoded (134 bytes per 256-weight superblock).
pub fn matvec_sk_s4k(
    stream: *mut c_void,
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    n_rows: usize,
    n_sb_per_row: usize,
) -> Result<(), CudaError> {
    assert_eq!(weights.len(), n_rows * n_sb_per_row * 134);
    assert_eq!(x.len(), n_rows * n_sb_per_row * 256);
    assert!(out.len() >= n_rows);
    
    let rc = unsafe {
        rsl_cuda_matvec_sk_s4k(
            stream,
            weights.as_ptr(),
            x.as_ptr(),
            out.as_mut_ptr(),
            n_rows as c_int,
            n_sb_per_row as c_int,
        )
    };
    
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// S_K quantized expert matvec (S8_K codec): fused decode+matvec for MoE experts.
/// Weights are S_K superblock-encoded (262 bytes per 256-weight superblock).
pub fn matvec_sk_s8k(
    stream: *mut c_void,
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    n_rows: usize,
    n_sb_per_row: usize,
) -> Result<(), CudaError> {
    assert_eq!(weights.len(), n_rows * n_sb_per_row * 262);
    assert_eq!(x.len(), n_rows * n_sb_per_row * 256);
    assert!(out.len() >= n_rows);
    
    let rc = unsafe {
        rsl_cuda_matvec_sk_s8k(
            stream,
            weights.as_ptr(),
            x.as_ptr(),
            out.as_mut_ptr(),
            n_rows as c_int,
            n_sb_per_row as c_int,
        )
    };
    
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// FWHT-128 transform: Fast Walsh-Hadamard Transform on activation vectors.
/// Input/output must be multiples of 128 elements.
pub fn fwht128(
    stream: *mut c_void,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), CudaError> {
    assert!(x.len() % 128 == 0);
    assert_eq!(y.len(), x.len());
    
    let n128 = x.len() / 128;
    
    let rc = unsafe {
        rsl_cuda_fwht128(
            stream,
            x.as_ptr(),
            y.as_mut_ptr(),
            n128 as c_int,
        )
    };
    
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Grouped expert kernel for MoE prefill (S4_K codec).
/// Processes multiple experts in parallel with grid-stride loops.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_sk_s4k(
    stream: *mut c_void,
    expert_weights: &[*const u8],
    entry_offsets: &[i32],
    x_rotated: &[f32],
    out: &mut [f32],
    n_groups: usize,
    cap_entries: usize,
    n_embd: usize,
    n_ff: usize,
) -> Result<(), CudaError> {
    assert_eq!(entry_offsets.len(), n_groups + 1);
    assert!(x_rotated.len() >= n_embd);
    assert!(out.len() >= cap_entries * n_embd);
    
    let rc = unsafe {
        rsl_cuda_moe_grouped_sk_s4k(
            stream,
            expert_weights.as_ptr(),
            entry_offsets.as_ptr(),
            x_rotated.as_ptr(),
            out.as_mut_ptr(),
            n_groups as c_int,
            cap_entries as c_int,
            n_embd as c_int,
            n_ff as c_int,
        )
    };
    
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Grouped expert kernel for MoE prefill (S8_K codec).
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_sk_s8k(
    stream: *mut c_void,
    expert_weights: &[*const u8],
    entry_offsets: &[i32],
    x_rotated: &[f32],
    out: &mut [f32],
    n_groups: usize,
    cap_entries: usize,
    n_embd: usize,
    n_ff: usize,
) -> Result<(), CudaError> {
    assert_eq!(entry_offsets.len(), n_groups + 1);
    assert!(x_rotated.len() >= n_embd);
    assert!(out.len() >= cap_entries * n_embd);
    
    let rc = unsafe {
        rsl_cuda_moe_grouped_sk_s8k(
            stream,
            expert_weights.as_ptr(),
            entry_offsets.as_ptr(),
            x_rotated.as_ptr(),
            out.as_mut_ptr(),
            n_groups as c_int,
            cap_entries as c_int,
            n_embd as c_int,
            n_ff as c_int,
        )
    };
    
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// P17: Gated-DeltaNet chunked-prefill recurrence over ALL V-heads (host-copy): the
/// hybrid forward's chunked delta rule ([`hyb_delta_rule`]) on host data, in its
/// pre-normalized form. Head-major: `q`/`k` are `[n_heads*seq_len*head_qk_dim]`
/// (l2-normed, `q` scaled), `v`/`out` `[n_heads*seq_len*head_v_dim]`, `g` (log decay) /
/// `beta` (the gate) `[n_heads*seq_len]`, `state` `[n_heads*head_qk_dim*head_v_dim]` read
/// as incoming and overwritten with the post-sequence recurrent state. `head_qk_dim` 64
/// or 128 and `head_v_dim` a multiple of 32, else an error (the caller's CPU path runs);
/// `chunk_len` is not read (the device's chunks are 32 rows).
#[allow(clippy::too_many_arguments)]
pub fn delta_net_chunk_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    n_heads: usize,
    seq_len: usize,
    head_qk_dim: usize,
    head_v_dim: usize,
    chunk_len: usize,
) -> Result<(), CudaError> {
    assert_eq!(q.len(), n_heads * seq_len * head_qk_dim);
    assert_eq!(k.len(), n_heads * seq_len * head_qk_dim);
    assert_eq!(v.len(), n_heads * seq_len * head_v_dim);
    assert_eq!(g.len(), n_heads * seq_len);
    assert_eq!(beta.len(), n_heads * seq_len);
    assert_eq!(state.len(), n_heads * head_qk_dim * head_v_dim);
    assert_eq!(out.len(), n_heads * seq_len * head_v_dim);
    // SAFETY: slices outlive the call; lengths are checked above.
    let rc = unsafe {
        rsl_cuda_delta_net_chunk_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            g.as_ptr(),
            beta.as_ptr(),
            state.as_mut_ptr(),
            out.as_mut_ptr(),
            n_heads as c_int,
            seq_len as c_int,
            head_qk_dim as c_int,
            head_v_dim as c_int,
            chunk_len as c_int,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

// ============================================================
// Phase profiler (env `RUSTLLAMA_PHASE_PROFILE=1`): host-side wall-time split of
// the matvec ladder into H2D(x) / kernel / D2H(out), keyed by `single` (decode
// single-row matvec) vs `batched` (prefill GEMM). This localizes the host-in/
// host-out overhead — whether forward time is transfers vs compute. Disabled =
// one relaxed-atomic bool load, no timing. Reported as us/call by `model bench`.
// ============================================================
pub mod phase_prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    static EN: OnceLock<bool> = OnceLock::new();
    pub fn enabled() -> bool {
        *EN.get_or_init(|| std::env::var("RUSTLLAMA_PHASE_PROFILE").is_ok())
    }
    static S_H2D: AtomicU64 = AtomicU64::new(0);
    static S_KER: AtomicU64 = AtomicU64::new(0);
    static S_D2H: AtomicU64 = AtomicU64::new(0);
    static S_CALLS: AtomicU64 = AtomicU64::new(0);
    static B_H2D: AtomicU64 = AtomicU64::new(0);
    static B_KER: AtomicU64 = AtomicU64::new(0);
    static B_D2H: AtomicU64 = AtomicU64::new(0);
    static B_CALLS: AtomicU64 = AtomicU64::new(0);
    // Prefill GEMM total (the USM/TC batched path `try_matvec_tensor_batched_usm_f32`,
    // which the batched matvec_packed buckets above do NOT see): whole-call wall
    // time incl. its internal transfers+kernel.
    static PG_NS: AtomicU64 = AtomicU64::new(0);
    static PG_CALLS: AtomicU64 = AtomicU64::new(0);
    /// Record one prefill USM/TC GEMM call's total nanoseconds.
    pub fn add_prefill_gemm(ns: u64) {
        PG_NS.fetch_add(ns, Ordering::Relaxed);
        PG_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    // Device-resident PREFILL block (`prefill_attn_block_f32`) per-LAYER phase
    // split: hidden/norm H2D, on-device matmul+glue compute (rmsnorm/QKV/qk-norm/
    // RoPE/O/residual/FFN), attention (KV-scatter + flash-prefill), K/V + hidden
    // D2H. Isolated with a stream sync per phase (perturbs absolute time, but the
    // RATIO is the signal) — the device block bypasses the matvec buckets above.
    static PB_H2D: AtomicU64 = AtomicU64::new(0);
    static PB_COMPUTE: AtomicU64 = AtomicU64::new(0);
    static PB_ATTN: AtomicU64 = AtomicU64::new(0);
    static PB_D2H: AtomicU64 = AtomicU64::new(0);
    static PB_CALLS: AtomicU64 = AtomicU64::new(0);
    // Sub-split of PB_COMPUTE (which lumps the 7 batched GEMMs + the glue kernels:
    // rmsnorm / qk-norm / rope / silu_mul / add). PB_GEMM = all 7 projection+FFN
    // GEMMs (qkv/o/gate/up/down); PB_FFN = the 3 FFN GEMMs alone (gate/up/down).
    // glue = compute - gemm. Lets the ncu-free profiler say whether the prefill
    // compute is GEMM-bound (→ the ncu-gated GEMM wall) or glue-bound (→ kernel
    // fusion) and whether the FFN or the attn projections dominate the GEMM time.
    static PB_GEMM: AtomicU64 = AtomicU64::new(0);
    static PB_FFN: AtomicU64 = AtomicU64::new(0);
    /// Record one device-resident prefill-block layer's H2D/compute/attn/D2H ns,
    /// plus the GEMM (all 7) and FFN-GEMM (gate/up/down) sub-slices of compute.
    pub fn add_prefill_block(h2d: u64, compute: u64, attn: u64, d2h: u64, gemm: u64, ffn: u64) {
        PB_H2D.fetch_add(h2d, Ordering::Relaxed);
        PB_COMPUTE.fetch_add(compute, Ordering::Relaxed);
        PB_ATTN.fetch_add(attn, Ordering::Relaxed);
        PB_D2H.fetch_add(d2h, Ordering::Relaxed);
        PB_GEMM.fetch_add(gemm, Ordering::Relaxed);
        PB_FFN.fetch_add(ffn, Ordering::Relaxed);
        PB_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    // Device-resident DECODE block (`decode_attn_block_f32`, eager path —
    // RUSTLLAMA_DEV_STEP_GRAPH=0 + dev-attn on) per-LAYER phase split: the 7
    // matvecs (qkv/o/gate/up/down), the flash-decode attention (+ mirror write),
    // the glue (rmsnorm/qk-norm/rope/silu/residual), and H2D/D2H. Localizes the
    // decode bottleneck (matvec bandwidth vs attn vs the many-small-kernels glue).
    static DB_MATVEC: AtomicU64 = AtomicU64::new(0);
    static DB_ATTN: AtomicU64 = AtomicU64::new(0);
    static DB_GLUE: AtomicU64 = AtomicU64::new(0);
    static DB_XFER: AtomicU64 = AtomicU64::new(0);
    static DB_CALLS: AtomicU64 = AtomicU64::new(0);
    // FFN subset of DB_MATVEC (gate/up/down matvecs); the rest is the attention
    // projections (qkv/o). Tells the ncu-free decode profiler whether the FFN or
    // the attn-projection matvecs dominate the decode matvec time (both are
    // single-row weight-bandwidth reads) — the fusion-lever discriminator.
    static DB_FFN: AtomicU64 = AtomicU64::new(0);
    /// Record one eager decode-block layer's matvec/attn/glue/transfer ns, plus
    /// the FFN-matvec (gate/up/down) sub-slice of matvec.
    pub fn add_decode_block(matvec: u64, attn: u64, glue: u64, xfer: u64, ffn: u64) {
        DB_MATVEC.fetch_add(matvec, Ordering::Relaxed);
        DB_ATTN.fetch_add(attn, Ordering::Relaxed);
        DB_GLUE.fetch_add(glue, Ordering::Relaxed);
        DB_FFN.fetch_add(ffn, Ordering::Relaxed);
        DB_XFER.fetch_add(xfer, Ordering::Relaxed);
        DB_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    // HOST-side wall buckets of one batched prefill forward — the time that is in NO
    // device phase above (scratch alloc + embed, the host KV-cache scatter, the final
    // hidden drain, the tail norm + LM head) plus the two enclosing walls (whole layer
    // loop, whole device-block call) so the remainder is attributable. Totals in ms.
    pub const HOST_NAMES: [&str; 15] = [
        "embed + scratch alloc",
        "layer loop (wall)",
        "device block call (wall, incl. setup)",
        "host K/V scatter",
        "resident hidden drain",
        "final norm + lm head",
        "decode step: setup + uploads",
        "decode step: graph launch + sync",
        "decode step: K/V + hidden drain",
        "decode step call (wall, incl. lock)",
        "decode token: embed + pre-graph setup",
        "decode token: layer gather + step call",
        "decode token: final norm + lm head",
        "decode token: forward (wall)",
        "host-path prefill: attention (K/V write + attend)",
    ];
    static HOST_NS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
    static HOST_CALLS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
    /// Record `ns` against host bucket `idx` (see [`HOST_NAMES`]). No-op when disabled.
    pub fn add_host(idx: usize, ns: u64) {
        if enabled() && idx < HOST_NS.len() {
            HOST_NS[idx].fetch_add(ns, Ordering::Relaxed);
            HOST_CALLS[idx].fetch_add(1, Ordering::Relaxed);
        }
    }
    /// `Some(now)` when profiling is on — pair with [`host_lap`].
    pub fn host_mark() -> Option<std::time::Instant> {
        enabled().then(std::time::Instant::now)
    }
    /// Charge the time since `mark` to bucket `idx` and restart the mark.
    pub fn host_lap(mark: &mut Option<std::time::Instant>, idx: usize) {
        if let Some(t) = mark {
            add_host(idx, t.elapsed().as_nanos() as u64);
            *t = std::time::Instant::now();
        }
    }
    /// Record one decode (single-row) matvec's H2D/kernel/D2H nanoseconds.
    pub fn add_single(h2d: u64, ker: u64, d2h: u64) {
        S_H2D.fetch_add(h2d, Ordering::Relaxed);
        S_KER.fetch_add(ker, Ordering::Relaxed);
        S_D2H.fetch_add(d2h, Ordering::Relaxed);
        S_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    /// Record one prefill (batched) GEMM's H2D/kernel/D2H nanoseconds.
    pub fn add_batched(h2d: u64, ker: u64, d2h: u64) {
        B_H2D.fetch_add(h2d, Ordering::Relaxed);
        B_KER.fetch_add(ker, Ordering::Relaxed);
        B_D2H.fetch_add(d2h, Ordering::Relaxed);
        B_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    pub fn reset() {
        for c in [
            &S_H2D,
            &S_KER,
            &S_D2H,
            &S_CALLS,
            &B_H2D,
            &B_KER,
            &B_D2H,
            &B_CALLS,
            &PG_NS,
            &PG_CALLS,
            &PB_H2D,
            &PB_COMPUTE,
            &PB_ATTN,
            &PB_D2H,
            &PB_GEMM,
            &PB_FFN,
            &PB_CALLS,
            &DB_MATVEC,
            &DB_ATTN,
            &DB_GLUE,
            &DB_XFER,
            &DB_FFN,
            &DB_CALLS,
        ] {
            c.store(0, Ordering::Relaxed);
        }
        for c in HOST_NS.iter().chain(HOST_CALLS.iter()) {
            c.store(0, Ordering::Relaxed);
        }
    }
    /// Formatted us-per-call breakdown (empty string if nothing recorded).
    pub fn dump() -> String {
        let ld = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let (sc, bc, pg, pb) = (ld(&S_CALLS), ld(&B_CALLS), ld(&PG_CALLS), ld(&PB_CALLS));
        let db = ld(&DB_CALLS);
        if sc == 0 && bc == 0 && pg == 0 && pb == 0 && db == 0 {
            return String::new();
        }
        let per = |n: u64, calls: u64| {
            if calls > 0 {
                n as f64 / 1e3 / calls as f64
            } else {
                0.0
            }
        };
        let mut s = String::from("[phase] matvec H2D / kernel / D2H, us per call:\n");
        if db > 0 {
            let mv = ld(&DB_MATVEC);
            let ffn = ld(&DB_FFN);
            s += &format!(
                "  dev-decode block (per layer): calls={db} matvec={:.1} attn={:.1} glue={:.1} xfer={:.1} total={:.1}\n",
                per(mv, db),
                per(ld(&DB_ATTN), db),
                per(ld(&DB_GLUE), db),
                per(ld(&DB_XFER), db),
                per(mv + ld(&DB_ATTN) + ld(&DB_GLUE) + ld(&DB_XFER), db)
            );
            s += &format!(
                "    matvec split: ffn={:.1} qkvo={:.1}  [matvec {:.0}% of decode block]\n",
                per(ffn, db),
                per(mv.saturating_sub(ffn), db),
                {
                    let tot = mv + ld(&DB_ATTN) + ld(&DB_GLUE) + ld(&DB_XFER);
                    if tot > 0 {
                        mv as f64 * 100.0 / tot as f64
                    } else {
                        0.0
                    }
                }
            );
        }
        if pb > 0 {
            let gemm = ld(&PB_GEMM);
            let ffn = ld(&PB_FFN);
            let glue = ld(&PB_COMPUTE).saturating_sub(gemm);
            s += &format!(
                "  dev-prefill block (per layer): calls={pb} h2d={:.1} compute={:.1} attn={:.1} d2h={:.1} total={:.1}\n",
                per(ld(&PB_H2D), pb),
                per(ld(&PB_COMPUTE), pb),
                per(ld(&PB_ATTN), pb),
                per(ld(&PB_D2H), pb),
                per(ld(&PB_H2D) + ld(&PB_COMPUTE) + ld(&PB_ATTN) + ld(&PB_D2H), pb)
            );
            s += &format!(
                "    compute split: gemm={:.1} (ffn={:.1} qkvo={:.1}) glue={:.1}  [gemm {:.0}% of compute]\n",
                per(gemm, pb),
                per(ffn, pb),
                per(gemm.saturating_sub(ffn), pb),
                per(glue, pb),
                if ld(&PB_COMPUTE) > 0 {
                    gemm as f64 * 100.0 / ld(&PB_COMPUTE) as f64
                } else {
                    0.0
                }
            );
        }
        if pb > 0 {
            // Whole-run totals (ms): the device phases above, then the host buckets.
            let ms = |n: u64| n as f64 / 1e6;
            s += &format!(
                "  dev-prefill block TOTAL ms: h2d={:.1} compute={:.1} attn={:.1} d2h={:.1} sum={:.1}\n",
                ms(ld(&PB_H2D)),
                ms(ld(&PB_COMPUTE)),
                ms(ld(&PB_ATTN)),
                ms(ld(&PB_D2H)),
                ms(ld(&PB_H2D) + ld(&PB_COMPUTE) + ld(&PB_ATTN) + ld(&PB_D2H))
            );
        }
        for (i, name) in HOST_NAMES.iter().enumerate() {
            let (n, c) = (ld(&HOST_NS[i]), ld(&HOST_CALLS[i]));
            if c > 0 {
                s += &format!(
                    "  host: {name:<38} {:>8.1} ms  (calls={c}, {:.1} us/call)\n",
                    n as f64 / 1e6,
                    per(n, c)
                );
            }
        }
        if pg > 0 {
            s += &format!(
                "  prefill GEMM (usm/TC, whole call): calls={pg} total={:.1} us/call ({:.1} ms all)\n",
                per(ld(&PG_NS), pg),
                ld(&PG_NS) as f64 / 1e6
            );
        }
        if bc > 0 {
            s += &format!(
                "  prefill(batched): calls={bc} h2d={:.1} kernel={:.1} d2h={:.1} total={:.1}\n",
                per(ld(&B_H2D), bc),
                per(ld(&B_KER), bc),
                per(ld(&B_D2H), bc),
                per(ld(&B_H2D) + ld(&B_KER) + ld(&B_D2H), bc)
            );
        }
        if sc > 0 {
            s += &format!(
                "  decode(single):   calls={sc} h2d={:.1} kernel={:.1} d2h={:.1} total={:.1}",
                per(ld(&S_H2D), sc),
                per(ld(&S_KER), sc),
                per(ld(&S_D2H), sc),
                per(ld(&S_H2D) + ld(&S_KER) + ld(&S_D2H), sc)
            );
        }
        s
    }
}

// ============================================================
// Device-resident path (streams + device buffers + packed kernels)
// ============================================================

/// A CUDA stream bound to a device — owns a `cudaStream_t`, the handle
/// weights/activations are allocated against. Mirrors the SYCL crate's
/// stream model; used from a single owning worker thread.
pub struct CudaStream {
    raw: *mut RslCudaStreamRaw,
    device: u32,
}

// SAFETY: the stream is driven from one owning thread (the CUDA worker),
// like the SYCL stream; the raw handle is never shared concurrently.
unsafe impl Send for CudaStream {}

impl CudaStream {
    /// Create a stream on `device_index`; `None` when no such device.
    pub fn create(device_index: u32) -> Option<Self> {
        // SAFETY: FFI; returns null on failure, checked below.
        let raw = unsafe { rsl_cuda_stream_create(device_index as c_int) };
        if raw.is_null() {
            None
        } else {
            Some(Self {
                raw,
                device: device_index,
            })
        }
    }
    pub fn device(&self) -> u32 {
        self.device
    }
    fn raw(&self) -> *mut RslCudaStreamRaw {
        self.raw
    }
    /// Free this stream's cached Q8_0 prefill-GEMM weight repacks. Call on model
    /// reload: the repack cache keys on the weight device pointer, which the
    /// allocator reuses across model loads, so a stale entry must not survive.
    /// Idempotent (empty cache → no-op).
    pub fn q8_0_repack_reset(&self) {
        // SAFETY: FFI; frees + clears the stream's repack cache.
        unsafe { rsl_cuda_q8_0_repack_reset(self.raw) };
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        // SAFETY: `raw` came from rsl_cuda_stream_create and is freed once.
        unsafe { rsl_cuda_stream_destroy(self.raw) };
    }
}

/// `RUSTLLAMA_VRAM_DIAG=1`: book the next device allocation on this thread under the
/// Rust call site `loc` (`file:line`), so the C-side accounting can tell a weight upload
/// from a KV mirror from a scratch buffer. Off: nothing.
fn vram_diag_tag(loc: &'static std::panic::Location<'static>) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| {
        std::env::var("RUSTLLAMA_VRAM_DIAG").is_ok_and(|v| !v.is_empty() && v != "0")
    }) {
        return;
    }
    static TAGS: std::sync::Mutex<Vec<(usize, u32, &'static std::ffi::CStr)>> =
        std::sync::Mutex::new(Vec::new());
    let file = loc.file().rsplit(['/', '\\']).next().unwrap_or(loc.file());
    let key = (file.as_ptr() as usize, loc.line());
    let mut tags = TAGS.lock().unwrap_or_else(|e| e.into_inner());
    let tag = match tags.iter().find(|t| (t.0, t.1) == key) {
        Some(t) => t.2,
        None => {
            let c: &'static std::ffi::CStr = Box::leak(
                std::ffi::CString::new(format!("{file}:{}", loc.line()))
                    .unwrap_or_default()
                    .into_boxed_c_str(),
            );
            tags.push((key.0, key.1, c));
            c
        }
    };
    // SAFETY: `tag` is a leaked, NUL-terminated 'static string.
    unsafe { rsl_cuda_set_alloc_tag(tag.as_ptr()) };
}

fn vram_diag_untag() {
    // SAFETY: null clears the thread's tag.
    unsafe { rsl_cuda_set_alloc_tag(std::ptr::null()) };
}

/// `RUSTLLAMA_VRAM_DIAG=1`: print the live device allocations by site to stderr.
pub fn vram_report(why: &str) {
    let c = std::ffi::CString::new(why).unwrap_or_default();
    // SAFETY: FFI; a no-op unless the diagnostic is on.
    unsafe { rsl_cuda_vram_report(c.as_ptr()) };
}

/// A device-memory buffer allocated on a [`CudaStream`]; freed on drop.
pub struct CudaDeviceBuffer<'s> {
    ptr: *mut c_void,
    len_bytes: usize,
    stream: &'s CudaStream,
}

impl<'s> CudaDeviceBuffer<'s> {
    /// Allocate device memory and copy `src` bytes into it (e.g. a weight).
    #[track_caller]
    pub fn from_host(stream: &'s CudaStream, src: &[u8]) -> Option<Self> {
        vram_diag_tag(std::panic::Location::caller());
        // SAFETY: FFI; null on failure.
        let ptr = unsafe {
            rsl_cuda_malloc_from_host(
                stream.raw(),
                src.as_ptr() as *const c_void,
                src.len() as u64,
            )
        };
        vram_diag_untag();
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                len_bytes: src.len(),
                stream,
            })
        }
    }
    /// Allocate `n_bytes` of uninitialized device memory.
    #[track_caller]
    pub fn alloc(stream: &'s CudaStream, n_bytes: usize) -> Option<Self> {
        if n_bytes == 0 {
            return None;
        }
        vram_diag_tag(std::panic::Location::caller());
        // SAFETY: FFI; null on failure.
        let ptr = unsafe { rsl_cuda_malloc_device(stream.raw(), n_bytes as u64) };
        vram_diag_untag();
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                len_bytes: n_bytes,
                stream,
            })
        }
    }
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr
    }
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }
    /// Copy `src` host bytes into this buffer.
    pub fn copy_from_host(&mut self, src: &[u8]) -> Result<(), CudaError> {
        // SAFETY: FFI; ptr is a live device allocation on `stream`.
        let rc = unsafe {
            rsl_cuda_memcpy_h2d(
                self.stream.raw(),
                self.ptr,
                src.as_ptr() as *const c_void,
                src.len() as u64,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(CudaError::Kernel(rc))
        }
    }
    /// Copy this buffer's bytes into `dst` (host).
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), CudaError> {
        // SAFETY: FFI; ptr is a live device allocation on `stream`.
        let rc = unsafe {
            rsl_cuda_memcpy_d2h(
                self.stream.raw(),
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                dst.len() as u64,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(CudaError::Kernel(rc))
        }
    }
    /// Copy `src` host bytes into this buffer starting at `byte_offset`.
    /// Enables incremental in-place updates — e.g. appending one KV row to
    /// a persistent device-resident cache without re-uploading the whole
    /// slab. Errors (→ caller falls back to CPU) if `[offset, offset+len)`
    /// exceeds the allocation.
    pub fn copy_from_host_at(&mut self, byte_offset: usize, src: &[u8]) -> Result<(), CudaError> {
        if byte_offset
            .checked_add(src.len())
            .map(|end| end > self.len_bytes)
            .unwrap_or(true)
        {
            return Err(CudaError::Kernel(-1));
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: FFI; the bounds check above keeps the offset write inside
        // this live device allocation on `stream`.
        let dst = unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void };
        let rc = unsafe {
            rsl_cuda_memcpy_h2d(
                self.stream.raw(),
                dst,
                src.as_ptr() as *const c_void,
                src.len() as u64,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(CudaError::Kernel(rc))
        }
    }
    /// Copy `dst.len()` bytes starting at `byte_offset` into `dst` (host).
    /// Symmetric with [`Self::copy_from_host_at`].
    pub fn copy_to_host_at(&self, byte_offset: usize, dst: &mut [u8]) -> Result<(), CudaError> {
        if byte_offset
            .checked_add(dst.len())
            .map(|end| end > self.len_bytes)
            .unwrap_or(true)
        {
            return Err(CudaError::Kernel(-1));
        }
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: FFI; the bounds check above keeps the offset read inside
        // this live device allocation on `stream`.
        let src = unsafe { (self.ptr as *const u8).add(byte_offset) as *const c_void };
        let rc = unsafe {
            rsl_cuda_memcpy_d2h(
                self.stream.raw(),
                dst.as_mut_ptr() as *mut c_void,
                src,
                dst.len() as u64,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(CudaError::Kernel(rc))
        }
    }
}

impl<'s> Drop for CudaDeviceBuffer<'s> {
    fn drop(&mut self) {
        // SAFETY: ptr came from this stream's allocator; freed once.
        unsafe { rsl_cuda_free(self.stream.raw(), self.ptr) };
    }
}

/// Drain + reset the per-thread kernel error latch. Non-zero ⇒ a kernel
/// call failed (the caller falls back to the CPU kernel).
pub fn consume_error_count() -> i32 {
    // SAFETY: FFI; no arguments.
    unsafe { rsl_cuda_consume_error_count() }
}

/// Drain + discard the per-thread CUDA runtime last-error WITHOUT touching the
/// kernel-error latch. Call at the entry of a device path that must not inherit
/// a stale `cudaErrorInvalidDevice` left latched by an out-of-range enumeration
/// probe on the same thread (see `rsl_cuda_clear_error`), so that path's own
/// post-launch check reports only its own result.
pub fn clear_last_error() {
    // SAFETY: FFI; no arguments.
    unsafe { rsl_cuda_clear_error() };
}

// ---- CUDA graph capture helpers (Feature 1b) -----------------------------
// Thin safe wrappers over the graph FFI, used by
// `CudaMatvecCache::decode_attn_block_f32_graph`. Each returns `true`/a handle
// on success; the caller treats any failure as "fall back to the eager block".

/// Begin capturing `stream` into a graph. `true` on success.
/// RAII deferred-sync scope: while alive, kernel launches on this thread skip the
/// per-launch `cudaDeviceSynchronize` in `rsl_cuda_check`; the owner syncs the stream
/// itself before anything reads the results. Not a capture: nothing is baked and lazy
/// device allocation stays legal.
struct NoSyncGuard;

impl NoSyncGuard {
    fn new() -> Self {
        // SAFETY: FFI; sets a thread-local flag.
        unsafe { rsl_cuda_set_nosync(1) };
        NoSyncGuard
    }
}

impl Drop for NoSyncGuard {
    fn drop(&mut self) {
        // SAFETY: FFI; clears the thread-local flag.
        unsafe { rsl_cuda_set_nosync(0) };
    }
}

/// `RUSTLLAMA_PREFILL_NOSYNC=0` keeps the eager prefill block's per-launch device sync
/// (default: one sync per layer). Read once.
fn prefill_nosync_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_PREFILL_NOSYNC").map_or(true, |v| v != "0"))
}

/// `RUSTLLAMA_PREFILL_RES_FOLD=0`: each prefill block adds its FFN output into the resident
/// residual itself again (see `CudaMatvecCache::prefill_res_pending`).
fn prefill_res_fold_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_PREFILL_RES_FOLD").map_or(true, |v| v != "0"))
}

/// `RUSTLLAMA_PREFILL_GRAPH=0` issues every prefill layer's kernels one by one again
/// (default: a layer whose launch sequence repeats is captured into a CUDA graph and
/// replayed — see `CudaMatvecCache::prefill_layer_graph_run`). Read once.
fn prefill_layer_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_PREFILL_GRAPH").map_or(true, |v| v != "0"))
}

/// `RUSTLLAMA_PREFILL_GRAPH_DIAG=1`: count the per-layer prefill graphs' replays, captures
/// and eager issues, printed every 256 layers (stderr). Read once.
fn prefill_layer_graph_diag() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_PREFILL_GRAPH_DIAG").is_ok_and(|v| v == "1"))
}

/// The stream's issue state (see `RslIssueState` in the .cu) as bytes.
fn issue_state_get(stream: &CudaStream) -> Vec<u8> {
    // SAFETY: the blob is exactly rsl_cuda_issue_state_size() bytes; the stream is live.
    unsafe {
        let mut v = vec![0u8; rsl_cuda_issue_state_size()];
        rsl_cuda_issue_state_get(stream.raw(), v.as_mut_ptr() as *mut c_void);
        v
    }
}

/// Restore a blob [`issue_state_get`] took on this stream.
fn issue_state_set(stream: &CudaStream, st: &[u8]) {
    // SAFETY: as above; `st` came from issue_state_get (same size).
    unsafe {
        debug_assert_eq!(st.len(), rsl_cuda_issue_state_size());
        rsl_cuda_issue_state_set(stream.raw(), st.as_ptr() as *const c_void);
    }
}

/// FNV-1a over a list of words — a per-layer prefill graph's key.
fn fnv_words(words: &[u64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in words {
        for b in w.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The prefill block's phase-profile accumulators (`RUSTLLAMA_PHASE_PROFILE`), passed
/// to the closures that issue a layer's kernels: `[h2d, compute, attn, d2h]` ns, the
/// current phase's start, and the GEMM / FFN sub-totals.
struct PfProf {
    pb: [u64; 4],
    tmark: std::time::Instant,
    gemm_ns: u64,
    ffn_ns: u64,
}

/// One prefill layer's captured launch sequence (see
/// `CudaMatvecCache::prefill_layer_graph_run`): what it was captured under and what it
/// leaves behind.
struct PrefillLayerGraph {
    /// Every input the sequence bakes (pointers, shapes, flags, the pending residual add,
    /// the free generation and the dispatch epoch), hashed.
    key: u64,
    /// The stream's issue state before / after the captured issue.
    pre: Vec<u8>,
    post: Vec<u8>,
    /// `prefill_res_pending` after the captured issue.
    pending_out: Option<(c_int, usize)>,
    exec: CudaGraphExecHandle,
}

/// Identity of one layer's host norm slices (addresses + lengths, FNV-1a; never 0) —
/// what a resident device copy of them is keyed on. The slices belong to a loaded
/// model's weights, so they are stable until that model is dropped (and the device
/// caches are reset on every model load); another loaded model has its own.
fn norm_slices_ident(
    attn: &[f32],
    post: &[f32],
    inv_freq: &[f32],
    q: Option<&[f32]>,
    k: Option<&[f32]>,
) -> u64 {
    let mut id: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |s: Option<&[f32]>| {
        let (p, n) = s.map_or((0, 0), |s| (s.as_ptr() as usize, s.len()));
        for v in [p as u64, n as u64] {
            id = (id ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(Some(attn));
    mix(Some(post));
    mix(Some(inv_freq));
    mix(q);
    mix(k);
    id | 1
}

/// Smallest K/V staging (bytes, K + V of one layer's chunk) whose host drain runs on
/// the helper thread + side stream instead of in-line at layer end. 16 KB (~2 tokens
/// of an 8-KV-head, 128-dim model): below that the in-line copy is as fast. On an RTX
/// 3070 Ti the old 1 MB floor left a 64-token chunk's drain at 120 us per layer in-line
/// (13% of that prefill). `RUSTLLAMA_PREFILL_KV_DRAIN_MIN_BYTES` overrides. Read once.
fn prefill_kv_drain_min_bytes() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("RUSTLLAMA_PREFILL_KV_DRAIN_MIN_BYTES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(16 << 10)
    })
}

fn graph_begin_capture(stream: &CudaStream) -> bool {
    // SAFETY: FFI; the stream handle is live for the call.
    unsafe { rsl_cuda_graph_begin_capture(stream.raw()) == 0 }
}

/// End capture, returning the captured graph handle (`None` on failure — the
/// stream is returned to the non-capturing state either way).
fn graph_end_capture(stream: &CudaStream) -> Option<*mut c_void> {
    let mut graph: *mut c_void = std::ptr::null_mut();
    // SAFETY: FFI; `graph` is written on success.
    let rc = unsafe { rsl_cuda_graph_end_capture(stream.raw(), &mut graph as *mut *mut c_void) };
    if rc == 0 && !graph.is_null() {
        Some(graph)
    } else {
        None
    }
}

/// Instantiate a captured `graph` into an executable (`None` on failure).
///
/// SAFETY: `graph` is a live graph handle from [`graph_end_capture`].
unsafe fn graph_instantiate(graph: *mut c_void) -> Option<CudaGraphExecHandle> {
    let mut exec: *mut c_void = std::ptr::null_mut();
    let rc = rsl_cuda_graph_instantiate(graph, &mut exec as *mut *mut c_void);
    if rc == 0 && !exec.is_null() {
        Some(CudaGraphExecHandle { exec })
    } else {
        None
    }
}

/// Patch `exec` in place from a freshly captured `graph` of identical topology.
/// `true` only when the update fully succeeded (else the caller re-instantiates).
///
/// SAFETY: `exec`/`graph` are live handles on this cache's device.
unsafe fn graph_exec_update(exec: &CudaGraphExecHandle, graph: *mut c_void) -> bool {
    rsl_cuda_graph_exec_update(exec.exec, graph) == 0
}

/// Launch `exec` on `stream` (async; pair with [`stream_sync`]). `true` on success.
///
/// SAFETY: `exec` is a live executable graph; `stream` is its device's stream.
unsafe fn graph_launch(exec: &CudaGraphExecHandle, stream: &CudaStream) -> bool {
    rsl_cuda_graph_launch(exec.exec, stream.raw()) == 0
}

/// Block until all queued stream work (incl. a graph launch) completes.
/// One layer's HOST K (or V) slab as the device blocks see it: head-major
/// `[n_kv_heads, max_ctx, head_dim]`, f32 or f16.
///
/// The device blocks never compute on the host cache. They attend over their own
/// device mirror; the host slab is where a token's K/V is written back to, and what
/// the mirror is re-seeded from (a restored prefix, another model's turn, a fallback).
/// So the host element type is a STORAGE choice: an f16 slab is half the RAM, half
/// the bytes drained back per token, and — the mirror being f16 on the fast path —
/// exactly what the device already holds, so a re-seed reproduces it bit for bit.
///
/// `Coded` goes below what the device holds: the slab is kept in a packed format
/// (8- or 4-bit) behind a [`HostKvCodec`]. The device still computes on its own
/// mirror, so decode speed and the output of an uninterrupted sequence are those of
/// the mirror's type; the packing only shows when the mirror is rebuilt from the
/// host copy, which then hands back the rows as the codec decodes them (lossy).
pub enum HostKv<'a> {
    F32(&'a mut [f32]),
    F16(&'a mut [u16]),
    Coded(Box<dyn HostKvCodec + 'a>),
}

/// A host K (or V) slab in a packed format, addressed like the plain slabs: logical
/// element `(h * max_ctx + pos) * head_dim + e`. Always whole rows of `head_dim`.
pub trait HostKvCodec: Send {
    /// Logical elements the slab holds (`n_kv_heads * max_ctx * head_dim`).
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Base address of the packed storage — the slab's identity.
    fn addr(&self) -> usize;
    /// Encode device rows into logical elements `[at, at + n)`: `src` holds `n`
    /// values as raw bytes, f16 when `src_f16`, f32 otherwise (aligned for either).
    fn store(&mut self, at: usize, src: &[u8], src_f16: bool);
    /// Decode logical elements `[at, at + n)` into the bytes a device buffer of
    /// `dst_f16` elements takes.
    fn load(&self, at: usize, n: usize, dst_f16: bool) -> Vec<u8>;
}

/// A [`HostKvCodec`] pointer handed to the drain helper thread. The block keeps the
/// codec alive and untouched until it has joined the job (`KvDrainJoin`).
#[derive(Clone, Copy)]
struct CodecPtr(*mut (dyn HostKvCodec + 'static));
// SAFETY: `HostKvCodec: Send`, and the job has exclusive use until it is joined.
unsafe impl Send for CodecPtr {}

impl HostKv<'_> {
    /// Elements in the slab.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F16(s) => s.len(),
            Self::Coded(c) => c.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Bytes per element of the rows the DEVICE stages for this slab's drain: f32
    /// for an f32 slab, f16 for an f16 one and for a packed one (the codec encodes
    /// from f16 rows — half the bytes to bring back, nothing it can use lost).
    pub fn stage_elem_bytes(&self) -> usize {
        match self {
            Self::F32(_) => 4,
            Self::F16(_) | Self::Coded(_) => 2,
        }
    }
    pub fn is_f32(&self) -> bool {
        matches!(self, Self::F32(_))
    }
    pub fn is_coded(&self) -> bool {
        matches!(self, Self::Coded(_))
    }
    /// Which storage form this is — two slabs drained through one staging buffer
    /// must agree on it.
    fn kind(&self) -> u8 {
        match self {
            Self::F32(_) => 0,
            Self::F16(_) => 1,
            Self::Coded(_) => 2,
        }
    }
    /// Base address — the slab's identity (see `CudaMatvecCache::bind_attn_kv`).
    pub fn addr(&self) -> usize {
        match self {
            Self::F32(s) => s.as_ptr() as usize,
            Self::F16(s) => s.as_ptr() as usize,
            Self::Coded(c) => c.addr(),
        }
    }
    /// The slab as raw bytes — plain slabs only: a packed slab has no element
    /// bytes to copy into (empty, so a direct copy into it fails its bounds check).
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as `bytes`; any bit pattern is a valid f32 / u16.
        unsafe {
            match self {
                Self::F32(s) => {
                    std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 4)
                }
                Self::F16(s) => {
                    std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 2)
                }
                Self::Coded(_) => &mut [],
            }
        }
    }
    /// A read-only view of the same slab.
    pub fn as_ref(&self) -> HostKvRef<'_> {
        match self {
            Self::F32(s) => HostKvRef::F32(s),
            Self::F16(s) => HostKvRef::F16(s),
            Self::Coded(c) => HostKvRef::Coded(&**c),
        }
    }
    /// The codec as the drain helper thread takes it; `None` for a plain slab.
    fn codec_ptr(&mut self) -> Option<CodecPtr> {
        match self {
            Self::Coded(c) => {
                let p: *mut (dyn HostKvCodec + '_) = &mut **c;
                // SAFETY: only the trait object's lifetime bound is erased; the
                // job that holds the pointer is joined before the borrow ends.
                Some(CodecPtr(unsafe {
                    std::mem::transmute::<
                        *mut (dyn HostKvCodec + '_),
                        *mut (dyn HostKvCodec + 'static),
                    >(p)
                }))
            }
            _ => None,
        }
    }
    /// Store `src` — device rows of `src_f16` elements, as raw bytes — at element
    /// `at`, converting when the element types differ.
    fn store_from_device(&mut self, at: usize, src: &[u8], src_f16: bool) {
        use half::slice::HalfFloatSliceExt;
        if let Self::Coded(c) = self {
            return c.store(at, src, src_f16);
        }
        match (self, src_f16) {
            (Self::F32(s), false) => {
                let n = src.len() / 4;
                // SAFETY: plain bytes into f32s.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        s[at..at + n].as_mut_ptr() as *mut u8,
                        n * 4,
                    )
                }
            }
            (Self::F16(s), true) => {
                let n = src.len() / 2;
                // SAFETY: plain bytes into u16s.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        s[at..at + n].as_mut_ptr() as *mut u8,
                        n * 2,
                    )
                }
            }
            (Self::F32(s), true) => {
                let n = src.len() / 2;
                // SAFETY: `src` holds n f16 values (device buffers are aligned for u16).
                let h = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const half::f16, n) };
                h.convert_to_f32_slice(&mut s[at..at + n]);
            }
            (Self::F16(s), false) => {
                let n = src.len() / 4;
                // SAFETY: `src` holds n f32 values; the destination is n f16 (u16) values.
                let (f, h) = unsafe {
                    (
                        std::slice::from_raw_parts(src.as_ptr() as *const f32, n),
                        std::slice::from_raw_parts_mut(
                            s[at..at + n].as_mut_ptr() as *mut half::f16,
                            n,
                        ),
                    )
                };
                h.convert_from_f32_slice(f);
            }
            (Self::Coded(_), _) => unreachable!("handled above"),
        }
    }
}

/// Read-only [`HostKv`]: what seeding the device mirror from the host cache takes.
#[derive(Clone, Copy)]
pub enum HostKvRef<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
    Coded(&'a (dyn HostKvCodec + 'a)),
}

fn bytes_of_f32(s: &[f32]) -> &[u8] {
    // SAFETY: f32s are plain bytes.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}
fn bytes_of_u16(s: &[u16]) -> &[u8] {
    // SAFETY: u16s are plain bytes.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
}

impl<'a> HostKvRef<'a> {
    /// Elements in the slab.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F16(s) => s.len(),
            Self::Coded(c) => c.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Elements `[at, at + n)` as the bytes a device buffer of `dst_f16` elements
    /// takes: borrowed when the element types match, converted (a packed slab:
    /// decoded) otherwise.
    fn rows_for_device(&self, at: usize, n: usize, dst_f16: bool) -> std::borrow::Cow<'a, [u8]> {
        use half::slice::HalfFloatSliceExt;
        use std::borrow::Cow;
        if let Self::Coded(c) = self {
            return Cow::Owned(c.load(at, n, dst_f16));
        }
        match (self, dst_f16) {
            (Self::F32(s), false) => Cow::Borrowed(&bytes_of_f32(s)[at * 4..(at + n) * 4]),
            (Self::F16(s), true) => Cow::Borrowed(&bytes_of_u16(s)[at * 2..(at + n) * 2]),
            (Self::F32(s), true) => {
                let mut h = vec![half::f16::ZERO; n];
                h.convert_from_f32_slice(&s[at..at + n]);
                // SAFETY: f16 is a transparent u16; plain bytes.
                let b = unsafe { std::slice::from_raw_parts(h.as_ptr() as *const u8, n * 2) };
                Cow::Owned(b.to_vec())
            }
            (Self::F16(s), false) => {
                // SAFETY: f16 is a transparent u16.
                let h = unsafe {
                    std::slice::from_raw_parts(s[at..at + n].as_ptr() as *const half::f16, n)
                };
                let mut f = vec![0f32; n];
                h.convert_to_f32_slice(&mut f);
                // SAFETY: plain bytes.
                let b = unsafe { std::slice::from_raw_parts(f.as_ptr() as *const u8, n * 4) };
                Cow::Owned(b.to_vec())
            }
            (Self::Coded(_), _) => unreachable!("handled above"),
        }
    }
}

/// LAZY HOST K/V: a device K/V mirror slot whose host copy lags it. A decode step or
/// prefill block run with [`CudaMatvecCache::set_kv_lazy`] skips its host drain: the
/// rows stay in the mirror, which the device paths attend over anyway, and rows
/// `[host_len, attn_valid_len)` of every head are owed to the host slabs `k` / `v`.
/// Only where the slab's element type is the mirror's, so the write-back
/// ([`CudaMatvecCache::lazy_writeback`]) is a copy of exactly the bytes the drain would
/// have written. Everything that would drop or replace those mirror rows writes them
/// back first — another cache binding the slot, a K/V epoch change, a truncation, a
/// mirror rebuild, `clear` — except the owner discarding its own content
/// ([`CudaMatvecCache::lazy_forget_idents`]); the owner brings them down itself before
/// a host reader runs ([`CudaMatvecCache::lazy_sync_idents`]).
///
/// What it saves is host RAM: a host slab page nothing writes is never made resident,
/// so a sequence served from the GPU keeps its K/V in VRAM only (Qwen3-4B, f16: ~147 KB
/// of host RAM per token, 3.5 GB at a 24K context).
#[derive(Clone, Copy, Debug)]
struct LazyKvSlot {
    /// Host K / V slab base addresses (K's is the slot's `attn_kv_ident`).
    k: usize,
    v: usize,
    /// Elements in each slab (bounds of the write-back).
    elems: usize,
    /// Element type of the slabs and of the mirror that holds the rows.
    f16: bool,
    n_kv_heads: usize,
    head_dim: usize,
    /// Rows per head of the slabs and the mirror.
    max_ctx: usize,
    /// Rows `[0, host_len)` of every head are current on the host.
    host_len: u32,
}

/// One K/V host-cache drain for the prefill block's helper thread (see
/// `CudaMatvecCache::prefill_attn_block_f32`): raw addresses (not `Send` as pointers)
/// of the stream, the device staging (K then V) and the host KV slab columns.
struct KvDrainJob {
    raw: usize,
    sk: usize,
    sv: usize,
    kp: usize,
    vp: usize,
    pitch: u64,
    row: u64,
    heads: u64,
    /// Packed host slabs (K, V): the staging — f16, K then V, head-major — comes
    /// back whole into the worker's buffer and each head's rows are encoded into
    /// logical elements `[at0 + h * at_pitch ..]`. `kp`/`vp`/`pitch` are unused.
    codec: Option<(CodecPtr, CodecPtr)>,
    at0: usize,
    at_pitch: usize,
    /// The decode step's K/V scatter instead (host only — the rows are already on the
    /// host): every other field is unused.
    scatter: Option<Box<DecodeScatter>>,
}

/// A host K/V slab the decode scatter writes, as raw parts — the job holds it past the
/// borrow it came from, and is joined before the slab is touched again (`DecodeScatter`).
/// Plain slabs only (a packed slab's codec does not outlive the call).
#[derive(Clone, Copy)]
enum RawHostKv {
    F32(usize, usize),
    F16(usize, usize),
}

impl RawHostKv {
    fn of(kv: &mut HostKv<'_>) -> Self {
        match kv {
            HostKv::F32(s) => Self::F32(s.as_mut_ptr() as usize, s.len()),
            HostKv::F16(s) => Self::F16(s.as_mut_ptr() as usize, s.len()),
            HostKv::Coded(_) => unreachable!("the decode scatter takes plain slabs"),
        }
    }
    /// # Safety
    /// The slab is alive and nothing else touches it until the job is joined.
    unsafe fn store(self, at: usize, src: &[u8], src_f16: bool) {
        match self {
            Self::F32(p, n) => HostKv::F32(std::slice::from_raw_parts_mut(p as *mut f32, n))
                .store_from_device(at, src, src_f16),
            Self::F16(p, n) => HostKv::F16(std::slice::from_raw_parts_mut(p as *mut u16, n))
                .store_from_device(at, src, src_f16),
        }
    }
}

/// The decode step's K/V rows — staged on the host by the gather drain, K then V per
/// layer, head-major, in the mirror's element type — into each layer's host slab at
/// `pos`. 2 * layers * kv heads rows, each in its own page of a large slab: ~200 ns a
/// row in cache and TLB misses — 76 us a 12-layer stage, which the next pipeline stage
/// (or the LM head) waited on. On the drain helper it overlaps them.
struct DecodeScatter {
    /// The staging (the cache's `step_kv_host`, untouched until the job is joined).
    stage: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_kv: usize,
    max_ctx: usize,
    pos: usize,
    mirror_f16: bool,
    targets: Vec<(RawHostKv, RawHostKv)>,
}

impl DecodeScatter {
    /// # Safety
    /// As [`RawHostKv::store`]; `stage` holds `2 * targets.len() * d_kv` elements.
    unsafe fn run(&self) {
        let me = if self.mirror_f16 { 2 } else { 4 };
        let st = std::slice::from_raw_parts(
            self.stage as *const u8,
            2 * self.targets.len() * self.d_kv * me,
        );
        let row = self.head_dim * me;
        for (i, (kt, vt)) in self.targets.iter().enumerate() {
            for h in 0..self.n_kv_heads {
                let dst = (h * self.max_ctx + self.pos) * self.head_dim;
                let ks = (2 * i * self.d_kv + h * self.head_dim) * me;
                let vs = ks + self.d_kv * me;
                kt.store(dst, &st[ks..ks + row], self.mirror_f16);
                vt.store(dst, &st[vs..vs + row], self.mirror_f16);
            }
        }
    }
}

/// Completion slot shared by the drain worker and the block: `None` = a job is running.
type KvDrainDone = std::sync::Arc<(std::sync::Mutex<Option<bool>>, std::sync::Condvar)>;

/// The drain helper: ONE parked thread per cache, fed through a channel. A thread per
/// layer was fine for megabyte chunks, but waking a parked thread costs microseconds
/// where creating one costs tens (more on Windows), which is what lets chunks down to
/// tens of kilobytes drain off the block's critical path.
struct KvDrainWorker {
    tx: std::sync::mpsc::Sender<KvDrainJob>,
    done: KvDrainDone,
}

impl KvDrainWorker {
    fn spawn() -> Option<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<KvDrainJob>();
        let done: KvDrainDone =
            std::sync::Arc::new((std::sync::Mutex::new(Some(true)), std::sync::Condvar::new()));
        let slot = done.clone();
        std::thread::Builder::new()
            .name("rsl-kv-drain".into())
            .spawn(move || {
                // Exits when the cache (the only sender) is dropped.
                let mut packed_stage: Vec<u16> = Vec::new();
                let mut bounce: Option<PinnedBuf> = None;
                let mut crew: Option<CopyCrew> = None;
                while let Ok(j) = rx.recv() {
                    if let Some(sc) = j.scatter {
                        // SAFETY: the cache keeps the staging and the caller the slabs
                        // alive and untouched until this job is joined.
                        unsafe { sc.run() };
                        let (m, cv) = &*slot;
                        *m.lock().unwrap_or_else(|e| e.into_inner()) = Some(true);
                        cv.notify_all();
                        continue;
                    }
                    if let Some((ck, cv)) = j.codec {
                        // Packed host slabs: one contiguous D2H of the f16 staging,
                        // then the encode — both off the block's critical path.
                        let (row, heads) = (j.row as usize, j.heads as usize);
                        let total = 2 * heads * row; // bytes, K then V
                        if packed_stage.len() < total / 2 {
                            packed_stage.resize(total / 2, 0);
                        }
                        // SAFETY: as below; the codecs are exclusively this job's
                        // until the block joins it.
                        let ok = unsafe {
                            let got = rsl_cuda_side_d2h_2d(
                                j.raw as *mut RslCudaStreamRaw,
                                packed_stage.as_mut_ptr() as *mut c_void,
                                total as u64,
                                j.sk as *const c_void,
                                total as u64,
                                total as u64,
                                1,
                            ) == 0;
                            if got {
                                let st = std::slice::from_raw_parts(
                                    packed_stage.as_ptr() as *const u8,
                                    total,
                                );
                                let (ks, vs) = st.split_at(heads * row);
                                for h in 0..heads {
                                    let at = j.at0 + h * j.at_pitch;
                                    (*ck.0).store(at, &ks[h * row..(h + 1) * row], true);
                                    (*cv.0).store(at, &vs[h * row..(h + 1) * row], true);
                                }
                            }
                            got
                        };
                        let (m, cv) = &*slot;
                        *m.lock().unwrap_or_else(|e| e.into_inner()) = Some(ok);
                        cv.notify_all();
                        continue;
                    }
                    // SAFETY: the block keeps the staging and the host slabs alive and
                    // untouched until it has waited on this job (`KvDrainJoin`).
                    let half = (j.heads * j.row) as usize; // K's bytes, and V's
                    if prefill_kv_drain_pinned() {
                        if let Some(pb) = PinnedBuf::ensure(&mut bounce, 2 * half) {
                            // SAFETY: as below; `pb` holds K then V, each copy waited on
                            // (its slot's event) before its bytes are read.
                            if crew.is_none()
                                && half >= CopyCrew::MIN_BYTES
                                && prefill_kv_drain_threads() > 0
                            {
                                crew = CopyCrew::spawn(prefill_kv_drain_threads());
                            }
                            let ok =
                                unsafe { drain_via_bounce(&j, pb as *mut u8, half, crew.as_ref()) };
                            let (m, cv) = &*slot;
                            *m.lock().unwrap_or_else(|e| e.into_inner()) = Some(ok);
                            cv.notify_all();
                            continue;
                        }
                    }
                    let ok = unsafe {
                        let raw = j.raw as *mut RslCudaStreamRaw;
                        rsl_cuda_side_d2h_2d(
                            raw,
                            j.kp as *mut c_void,
                            j.pitch,
                            j.sk as *const c_void,
                            j.row,
                            j.row,
                            j.heads,
                        ) == 0
                            && rsl_cuda_side_d2h_2d(
                                raw,
                                j.vp as *mut c_void,
                                j.pitch,
                                j.sv as *const c_void,
                                j.row,
                                j.row,
                                j.heads,
                            ) == 0
                    };
                    let (m, cv) = &*slot;
                    *m.lock().unwrap_or_else(|e| e.into_inner()) = Some(ok);
                    cv.notify_all();
                }
            })
            .ok()?;
        Some(Self { tx, done })
    }

    /// Queue `job`; the returned join MUST be waited on (its `Drop` does) before the
    /// staging or the host slabs are touched or released. `None` if it was not queued.
    fn submit(&self, job: KvDrainJob) -> Option<KvDrainJoin> {
        let (m, _) = &*self.done;
        *m.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if self.tx.send(job).is_err() {
            *m.lock().unwrap_or_else(|e| e.into_inner()) = Some(false);
            return None;
        }
        Some(KvDrainJoin(Some(self.done.clone())))
    }
}

/// `RUSTLLAMA_PREFILL_KV_DRAIN_DEFER=0` joins a prefill block's K/V drain at the block's
/// end again (default: it keeps running into the next layer's block, which joins it just
/// before it starts its own — the copy then overlaps that block's norm and q/k/v
/// projections too, not just the rest of its own layer; at 512 tokens of Qwen3-0.6B the
/// drain outlasted the rest of its layer and the GPU sat idle ~200 us a layer). The
/// caller joins the last one ([`CudaMatvecCache::join_decode_drain`]) before it reads the
/// host slabs; the models crate's prefill forward does on its way out.
fn prefill_kv_drain_defer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_PREFILL_KV_DRAIN_DEFER").map_or(true, |v| v != "0"))
}

/// `RUSTLLAMA_PREFILL_KV_DRAIN_THREADS=<n>` — the drain worker's copy helpers
/// ([`CopyCrew`]) besides itself (default 3; 0 = the worker copies alone).
fn prefill_kv_drain_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("RUSTLLAMA_PREFILL_KV_DRAIN_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3)
            .min(15)
    })
}

/// `RUSTLLAMA_PREFILL_KV_DRAIN_PINNED=0` lets the prefill K/V drain copy straight into the
/// (pageable) host slabs again (default: through a page-locked bounce buffer, see
/// [`drain_via_bounce`]).
fn prefill_kv_drain_pinned() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("RUSTLLAMA_PREFILL_KV_DRAIN_PINNED").map_or(true, |v| v != "0")
    })
}

/// A plain-slab prefill K/V drain through the worker's page-locked bounce buffer `pb`
/// (`2 * half` bytes): the staging's K and V halves (head-major, `row` bytes a head) come
/// over as two DMA copies on the side stream at the link's speed, and each head's row is
/// then copied into the slab on the host — K's while V's copy is still running, a large
/// half split across the worker's [`CopyCrew`]. Straight
/// into the pageable slab the driver did that host copy itself, behind its own staging:
/// ~3 GB/s, 680 us a layer of Qwen3-0.6B at 512 tokens — longer than the layer's
/// kernels, so the next layer waited on it (6 ms of a 24 ms prefill with the GPU idle).
/// Slots 6 and 7 of the side stream's events (the LM head's chunked download, on the
/// owner thread and never during a drain, takes 0..3).
///
/// # Safety
/// `pb` holds `2 * half` bytes; the job's staging and slabs are alive and untouched by
/// anyone else until the job is joined.
unsafe fn drain_via_bounce(
    j: &KvDrainJob,
    pb: *mut u8,
    half: usize,
    crew: Option<&CopyCrew>,
) -> bool {
    let raw = j.raw as *mut RslCudaStreamRaw;
    let (row, heads, pitch) = (j.row as usize, j.heads as usize, j.pitch as usize);
    unsafe {
        let k_iss = rsl_cuda_side_d2h_slot(
            raw,
            pb as *mut c_void,
            j.sk as *const c_void,
            half as u64,
            6,
        ) == 0;
        let v_iss = k_iss
            && rsl_cuda_side_d2h_slot(
                raw,
                pb.add(half) as *mut c_void,
                j.sv as *const c_void,
                half as u64,
                7,
            ) == 0;
        // Every issued copy is waited on, failed or not: it writes `pb`.
        let k_ok = k_iss && rsl_cuda_side_wait_slot(raw, 6) == 0;
        let rows = |src: *const u8, dst: usize| RowCopy {
            src: src as usize,
            dst,
            pitch,
            row,
            heads,
            b0: 0,
            b1: row,
        };
        if k_ok && v_iss {
            CopyCrew::copy(crew, rows(pb, j.kp));
        }
        let v_ok = v_iss && rsl_cuda_side_wait_slot(raw, 7) == 0;
        if k_ok && v_ok {
            CopyCrew::copy(crew, rows(pb.add(half), j.vp));
        }
        k_ok && v_ok
    }
}

/// One slice of a bounce-to-slab copy: bytes `[b0, b1)` of each of `heads` rows, the rows
/// `row` bytes apart in `src` (the bounce buffer) and `pitch` bytes apart in `dst` (the
/// host slab).
#[derive(Clone, Copy)]
struct RowCopy {
    src: usize,
    dst: usize,
    pitch: usize,
    row: usize,
    heads: usize,
    b0: usize,
    b1: usize,
}

impl RowCopy {
    /// # Safety
    /// `src` / `dst` hold the bytes named above, and nothing else touches them meanwhile.
    unsafe fn run(self) {
        if self.b1 <= self.b0 {
            return;
        }
        for h in 0..self.heads {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (self.src + h * self.row + self.b0) as *const u8,
                    (self.dst + h * self.pitch + self.b0) as *mut u8,
                    self.b1 - self.b0,
                );
            }
        }
    }
}

/// The drain worker's copy helpers. Its bounce-to-slab row copies ran on the worker alone,
/// ~5 GB/s into pageable memory on the 1.8 GHz Broadwell box: at 512 tokens of Qwen3-0.6B a
/// layer's 2 MB K/V drain outlasted the layer's kernels, and the next layer, which joins it
/// before it is let go, left the GPU idle ~114 us a layer (3.2 ms of an 18.9 ms prefill).
/// A large copy is cut by byte range across every row, so it splits whatever the head
/// count. Threads of its own, not rayon's: the drain is joined by a forward that may itself
/// run on a rayon worker, and a full pool would never pick the copies up.
struct CopyCrew {
    tx: Vec<std::sync::mpsc::Sender<RowCopy>>,
    done: std::sync::mpsc::Receiver<()>,
}

impl CopyCrew {
    /// Copies below this (per K or V half) stay on the worker: waking the crew costs more.
    const MIN_BYTES: usize = 256 << 10;

    fn spawn(n: usize) -> Option<Self> {
        let (dtx, done) = std::sync::mpsc::channel::<()>();
        let mut tx = Vec::with_capacity(n);
        for i in 0..n {
            let (t, r) = std::sync::mpsc::channel::<RowCopy>();
            let d = dtx.clone();
            std::thread::Builder::new()
                .name(format!("rsl-kv-copy{i}"))
                .spawn(move || {
                    // Exits when the worker (the only sender) is dropped.
                    while let Ok(c) = r.recv() {
                        // SAFETY: the worker waits for this slice before the job is done.
                        unsafe { c.run() };
                        if d.send(()).is_err() {
                            break;
                        }
                    }
                })
                .ok()?;
            tx.push(t);
        }
        Some(Self { tx, done })
    }

    /// Run `c` (all of its bytes), split across the crew and the calling thread when it is
    /// large enough and there is a crew; returns once every slice has landed.
    ///
    /// # Safety
    /// As [`RowCopy::run`].
    unsafe fn copy(crew: Option<&Self>, c: RowCopy) {
        let Some(crew) = crew.filter(|_| c.heads * (c.b1 - c.b0) >= Self::MIN_BYTES) else {
            unsafe { c.run() };
            return;
        };
        let parts = crew.tx.len() + 1;
        // Slice bounds on 64-byte lines: no line is written by two threads.
        let per = ((c.b1 - c.b0).div_ceil(parts) + 63) & !63;
        let mut sent = 0usize;
        let mut b = c.b0 + per; // the caller takes the first slice
        for t in &crew.tx {
            if b >= c.b1 {
                break;
            }
            let s = RowCopy {
                b0: b,
                b1: (b + per).min(c.b1),
                ..c
            };
            match t.send(s) {
                Ok(()) => sent += 1,
                Err(e) => unsafe { e.0.run() },
            }
            b = s.b1;
        }
        unsafe {
            RowCopy {
                b1: (c.b0 + per).min(c.b1),
                ..c
            }
            .run()
        };
        for _ in 0..sent {
            // A crew thread only stops once the worker drops the crew (nothing in a slice
            // can panic), so every slice sent reports back.
            let _ = crew.done.recv();
        }
    }
}

/// A queued K/V drain. The worker writes through raw pointers into the caller's host KV
/// slabs and reads the device staging buffer, so the job MUST complete before either can
/// be touched or released: `Drop` waits on every exit path, `finish` waits and reports
/// whether both copies landed.
struct KvDrainJoin(Option<KvDrainDone>);
impl KvDrainJoin {
    fn wait(done: &KvDrainDone) -> bool {
        let (m, cv) = &**done;
        let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
        while g.is_none() {
            g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.unwrap_or(false)
    }
    fn finish(&mut self) -> bool {
        self.0.take().is_some_and(|d| Self::wait(&d))
    }
}
impl Drop for KvDrainJoin {
    fn drop(&mut self) {
        if let Some(d) = self.0.take() {
            let _ = Self::wait(&d);
        }
    }
}

/// `RUSTLLAMA_DECODE_KV_SCATTER_ASYNC=0` keeps the decode step's K/V scatter into the
/// host slabs in line (default: on the drain helper, where the caller joins it).
fn decode_kv_scatter_async() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("RUSTLLAMA_DECODE_KV_SCATTER_ASYNC").map_or(true, |v| v != "0")
    })
}

/// The decode scatter has a K and a V slab for every layer of the step.
fn targets_ok(n_layers: usize, nk: usize, nv: usize) -> bool {
    nk >= n_layers && nv >= n_layers
}

/// `RUSTLLAMA_PREFILL_KV_DRAIN_ASYNC=0` steps the prefill K/V host-cache drain back
/// to the in-line copy at layer end (default: helper thread + side stream).
fn prefill_kv_drain_async() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("RUSTLLAMA_PREFILL_KV_DRAIN_ASYNC")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// `RUSTLLAMA_DECODE_KV_GATHER=0` steps the decode step graph's host K/V drain back
/// to the per-layer strided copies (default: one captured gather node + one D2H).
fn decode_kv_gather_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("RUSTLLAMA_DECODE_KV_GATHER")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// `RUSTLLAMA_PREFILL_KV_DRAIN_EVENT=0` steps the prefill block's K/V drain hand-off back
/// to two host syncs of the main stream per layer (default: none — see the block's 5b).
fn prefill_kv_drain_event() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("RUSTLLAMA_PREFILL_KV_DRAIN_EVENT")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Launch the single-row packed matvec kernel of `kind`: `out[M] = W(M,K) · x[K]`, all
/// device pointers on `stream` — each format's public entry, so the generic MMVQ family
/// (and its W8A8 bodies, per the mask) where that applies.
///
/// # Safety
/// `w_ptr` holds `m` rows of `kind` at `k` columns; `x_ptr` / `out_ptr` hold `k` / `m`
/// floats.
pub unsafe fn launch_packed_matvec(
    stream: &CudaStream,
    kind: CudaPackedKind,
    w_ptr: *const c_void,
    x_ptr: *const f32,
    out_ptr: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), CudaError> {
    unsafe {
        match kind {
            CudaPackedKind::Ptq1_0 => matvec_ptq1_0_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Q8_0 => matvec_q8_0_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Q4_K => matvec_q4_k_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Q6_K => matvec_q6_k_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Q5_K => matvec_q5_k_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Q2_K => matvec_q2_k_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Q8_K => matvec_q8_k_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Q4_0 => matvec_q4_0_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Q5_0 => matvec_q5_0_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Q4_1 => matvec_q4_1_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Q5_1 => matvec_q5_1_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Iq4_Nl => matvec_iq4_nl_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Iq4_Xs => matvec_iq4_xs_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Iq2_Xxs => {
                matvec_iq2_xxs_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k)
            }
            CudaPackedKind::Iq2_Xs => matvec_iq2_xs_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Iq2_S => matvec_iq2_s_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Iq3_Xxs => {
                matvec_iq3_xxs_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k)
            }
            CudaPackedKind::Iq3_S => matvec_iq3_s_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Iq1_S => matvec_iq1_s_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Iq1_M => matvec_iq1_m_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Nvfp4 => matvec_nvfp4_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Nvfp4Ggml => {
                matvec_nvfp4g_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k)
            }
            CudaPackedKind::Mxfp4Ggml => {
                matvec_mxfp4g_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k)
            }
            CudaPackedKind::Mxfp4 => matvec_mxfp4_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Mxfp6 => matvec_mxfp6_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Mxfp8 => matvec_mxfp8_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Q3_K => matvec_q3_k_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Pq2_0 => matvec_pq2_0_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Ma2 => matvec_ma2_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Ma3 => matvec_ma3_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Ma4 => matvec_ma4_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Ma5 => matvec_ma5_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Ma6 => matvec_ma6_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            CudaPackedKind::Ma8 => matvec_ma8_packed_f32(stream, w_ptr, x_ptr, out_ptr, m, k),
            // type 42 is re-laid into Q4_0 wherever CUDA runs (llama_arch's load rule)
            CudaPackedKind::Q2_0 => Err(CudaError::Kernel(-1)),
        }
    }
}

/// Launch the batched packed matvec kernel of `kind` over `n` rows — the bit-exact
/// per-kind form that re-streams the weight a token: `out[N,M] = x[N,K] · W(M,K)ᵀ`, all
/// device pointers on `stream`. [`CudaMatvecCache`]'s batched paths run it where no
/// prefill GEMM takes the weight.
///
/// # Safety
/// `w_ptr` holds `m` rows of `kind` at `k` columns; `x_ptr` / `out_ptr` hold `n * k` /
/// `n * m` floats.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_packed_matvec_batched(
    stream: &CudaStream,
    kind: CudaPackedKind,
    w_ptr: *const c_void,
    x_ptr: *const f32,
    out_ptr: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), CudaError> {
    unsafe {
        match kind {
            CudaPackedKind::Ptq1_0 => {
                matvec_ptq1_0_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Q8_0 => {
                matvec_q8_0_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Q4_K => {
                matvec_q4_k_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Q6_K => {
                matvec_q6_k_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Q5_K => {
                matvec_q5_k_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Q2_K => {
                matvec_q2_k_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Q8_K => {
                matvec_q8_k_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Q4_0 => {
                matvec_q4_0_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Q5_0 => {
                matvec_q5_0_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Q4_1 => {
                matvec_q4_1_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Q5_1 => {
                matvec_q5_1_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Iq4_Nl => {
                matvec_iq4_nl_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Iq4_Xs => {
                matvec_iq4_xs_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Iq2_Xxs => {
                matvec_iq2_xxs_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Iq2_Xs => {
                matvec_iq2_xs_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Iq2_S => {
                matvec_iq2_s_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Iq3_Xxs => {
                matvec_iq3_xxs_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Iq3_S => {
                matvec_iq3_s_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Iq1_S => {
                matvec_iq1_s_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Iq1_M => {
                matvec_iq1_m_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Nvfp4 => {
                matvec_nvfp4_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Nvfp4Ggml => {
                matvec_nvfp4g_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Mxfp4Ggml => {
                matvec_mxfp4g_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Mxfp4 => {
                matvec_mxfp4_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Mxfp6 => {
                matvec_mxfp6_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Mxfp8 => {
                matvec_mxfp8_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Q3_K => {
                matvec_q3_k_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Pq2_0 => {
                matvec_pq2_0_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Ma2 => {
                matvec_ma2_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Ma3 => {
                matvec_ma3_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Ma4 => {
                matvec_ma4_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Ma5 => {
                matvec_ma5_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Ma6 => {
                matvec_ma6_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            CudaPackedKind::Ma8 => {
                matvec_ma8_packed_f32_batched(stream, w_ptr, x_ptr, out_ptr, m, k, n)
            }
            // type 42 is re-laid into Q4_0 wherever CUDA runs (llama_arch's load rule)
            CudaPackedKind::Q2_0 => Err(CudaError::Kernel(-1)),
        }
    }
}

/// Page-locked host buffer (`cudaMallocHost`), grown on demand, freed on drop.
struct PinnedBuf {
    ptr: *mut c_void,
    cap: usize,
}
// SAFETY: plain host memory owned by this value; no thread affinity.
unsafe impl Send for PinnedBuf {}
impl PinnedBuf {
    /// A buffer of at least `bytes`, or `None` when page-locked memory is unavailable.
    fn ensure(slot: &mut Option<PinnedBuf>, bytes: usize) -> Option<*mut c_void> {
        if slot.as_ref().is_some_and(|b| b.cap >= bytes) {
            return slot.as_ref().map(|b| b.ptr);
        }
        *slot = None;
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: FFI; writes the allocation to `p`.
        if unsafe { rsl_cuda_host_alloc(&mut p, bytes as u64) } != 0 || p.is_null() {
            return None;
        }
        *slot = Some(PinnedBuf { ptr: p, cap: bytes });
        Some(p)
    }
}
impl Drop for PinnedBuf {
    fn drop(&mut self) {
        // SAFETY: allocated by rsl_cuda_host_alloc, freed once.
        unsafe { rsl_cuda_host_free(self.ptr) };
    }
}

/// Host memory page-locked in place (`cudaHostRegister`, read-only where the driver can)
/// so the GPU's copy engine reads it directly: a host-expert MoE layer's expert tensors,
/// streamed to the device on every long prefill chunk. Unregistered on drop — which must
/// come before the memory goes (an unmapped file view): the owner holds it next to the
/// tensors, declared ahead of them.
pub struct HostRegistration {
    ptr: usize,
    len: usize,
}

impl HostRegistration {
    /// Page-lock the whole pages covering each `(address, length)` range: ranges are
    /// widened to 4 KiB pages and merged (the driver refuses a page registered twice),
    /// then registered one merged range at a time. All or nothing: where the driver
    /// refuses one (a read-only file mapping on a GPU without read-only registration),
    /// the rest are let go too and the result is empty.
    pub fn register_ranges(ranges: &[(usize, usize)]) -> Vec<HostRegistration> {
        const PAGE: usize = 4096;
        let mut v: Vec<(usize, usize)> = ranges
            .iter()
            .filter(|r| r.1 > 0)
            .map(|&(p, n)| (p & !(PAGE - 1), (p + n + PAGE - 1) & !(PAGE - 1)))
            .collect();
        v.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (a, b) in v {
            match merged.last_mut() {
                Some(m) if a <= m.1 => m.1 = m.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        let mut out = Vec::with_capacity(merged.len());
        for (a, b) in merged {
            // SAFETY: FFI; the range is live host memory the caller owns (see the type's
            // doc), page-locked read-only or refused.
            if unsafe { rsl_cuda_host_register(a as *mut c_void, (b - a) as u64) } != 0 {
                return Vec::new(); // `out` unregisters as it drops
            }
            out.push(HostRegistration { ptr: a, len: b - a });
        }
        out
    }

    /// Bytes this registration page-locks.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it covers nothing (never, for a constructed one).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for HostRegistration {
    fn drop(&mut self) {
        // SAFETY: registered by `register_ranges` at this address, unregistered once.
        unsafe { rsl_cuda_host_unregister(self.ptr as *mut c_void) };
    }
}

/// Byte-range copies split across helper threads and the caller (the MoE stager's bounce
/// copies). Threads of its own, like [`CopyCrew`]'s: the copies run while a forward on
/// the rayon pool waits for them.
struct ByteCrew {
    tx: Vec<std::sync::mpsc::Sender<(usize, usize, usize)>>,
    done: std::sync::mpsc::Receiver<()>,
}

impl ByteCrew {
    fn spawn(n: usize) -> Self {
        let (dtx, done) = std::sync::mpsc::channel::<()>();
        let mut tx = Vec::with_capacity(n);
        for i in 0..n {
            let (t, r) = std::sync::mpsc::channel::<(usize, usize, usize)>();
            let d = dtx.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("rsl-moe-stage{i}"))
                .spawn(move || {
                    // Exits when the stager (the only sender) is dropped.
                    while let Ok((dst, src, n)) = r.recv() {
                        // SAFETY: the stager waits for this slice before it reuses either side.
                        unsafe {
                            std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n)
                        };
                        if d.send(()).is_err() {
                            break;
                        }
                    }
                });
            if spawned.is_ok() {
                tx.push(t);
            }
        }
        Self { tx, done }
    }

    /// Copy `n` bytes `src` -> `dst`, cut on 64-byte lines across the crew and the caller.
    ///
    /// # Safety
    /// Both ranges are valid for `n` bytes, disjoint, and untouched by others until return.
    unsafe fn copy(&self, dst: usize, src: usize, n: usize) {
        let parts = self.tx.len() + 1;
        let per = (n.div_ceil(parts) + 63) & !63;
        let mut sent = 0usize;
        let mut off = per.min(n); // the caller takes the first slice
        for t in &self.tx {
            if off >= n {
                break;
            }
            let len = per.min(n - off);
            match t.send((dst + off, src + off, len)) {
                Ok(()) => sent += 1,
                Err(e) => unsafe {
                    let (d, s, l) = e.0;
                    std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, l)
                },
            }
            off += len;
        }
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, per.min(n)) };
        for _ in 0..sent {
            let _ = self.done.recv();
        }
    }
}

/// One host-expert layer's copy into the staging buffer: `(device dst, host src, bytes)`.
struct StageJob {
    seq: u64,
    segs: Vec<(usize, usize, usize)>,
}

/// What the stager and the prefill block tell each other: the last job whose copies are
/// all queued (`done`; `failed` = the last that failed), and the last whose readers are
/// queued on the main stream (`released` — the next job's copies wait for its event).
#[derive(Default)]
struct StageSt {
    done: u64,
    failed: u64,
    released: u64,
}

/// The prefill's MoE expert stager for host memory the driver cannot page-lock in place
/// (a read-only file mapping on a GPU without read-only registration — every GeForce
/// here): a thread that copies each job's bytes, with its crew, into a small page-locked
/// ring and queues each slot's DMA into the staging buffer as soon as it is full, the
/// slot reused once its DMA is done. A pageable copy goes through the driver's own
/// staging, one thread, and holds up the calling thread for all of it (7 GB/s on the
/// Broadwell box); this ring ran 10.5-11 GB/s (4 MB slots — small enough that the DMA
/// reads them from the LLC — and four copying threads; pinned memory runs 12 GB/s).
struct MoeStager {
    tx: Option<std::sync::mpsc::Sender<StageJob>>,
    sh: std::sync::Arc<(std::sync::Mutex<StageSt>, std::sync::Condvar)>,
    th: Option<std::thread::JoinHandle<()>>,
    seq: u64,
}

/// Bytes a bounce slot holds, and the slots.
const STAGE_SLOT_BYTES: usize = 4 << 20;
const STAGE_SLOTS: usize = 3;

/// Threads copying into the stager's ring, its own thread included
/// (`RUSTLLAMA_MOE_STAGE_THREADS`, default 3). A memcpy from the page cache saturated at
/// four on the 10-core Broadwell (15.9 GB/s), but the copies run beside the prefill's
/// own host work: Qwen1.5-MoE with 9 host layers, interleaved medians, 2 / 3 / 4 threads,
/// pp512 1440 / 1432 / 1411 tok/s, pp2048 2476 / 2525 / 2501.
fn moe_stage_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("RUSTLLAMA_MOE_STAGE_THREADS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(3usize)
            .clamp(1, 16)
    })
}

impl MoeStager {
    /// A stager for `stream` (its copy stream and events created already). `None` where the
    /// thread or the page-locked ring cannot be had.
    fn spawn(stream: *mut RslCudaStreamRaw) -> Option<Self> {
        let mut ring: Vec<Option<PinnedBuf>> = (0..STAGE_SLOTS).map(|_| None).collect();
        let mut slots = [0usize; STAGE_SLOTS];
        for (slot, buf) in slots.iter_mut().zip(ring.iter_mut()) {
            *slot = PinnedBuf::ensure(buf, STAGE_SLOT_BYTES)? as usize;
        }
        // The slots' DMA fences, created on the stream's device (the caller set it).
        let mut evs = [0usize; STAGE_SLOTS];
        for i in 0..STAGE_SLOTS {
            // SAFETY: FFI; a null event is checked.
            let e = unsafe { rsl_cuda_event_create() };
            if e.is_null() {
                for &e in &evs[..i] {
                    // SAFETY: created above, destroyed once.
                    unsafe { rsl_cuda_event_destroy(e as *mut c_void) };
                }
                return None;
            }
            evs[i] = e as usize;
        }
        let sh = std::sync::Arc::new((
            std::sync::Mutex::new(StageSt::default()),
            std::sync::Condvar::new(),
        ));
        let (tx, rx) = std::sync::mpsc::channel::<StageJob>();
        let sh2 = sh.clone();
        let stream = stream as usize;
        let th = std::thread::Builder::new()
            .name("rsl-moe-stager".into())
            .spawn(move || {
                let crew = ByteCrew::spawn(moe_stage_threads() - 1);
                let _ring = ring; // the slots live as long as the thread
                let s = stream as *mut RslCudaStreamRaw;
                let mut used = [false; STAGE_SLOTS];
                let mut k = 0usize;
                while let Ok(job) = rx.recv() {
                    let mut ok = true;
                    let mut after_free = false;
                    'job: for &(dst, src, len) in &job.segs {
                        let mut off = 0usize;
                        while off < len {
                            let n = STAGE_SLOT_BYTES.min(len - off);
                            // SAFETY: FFI; the slot's last DMA must be done before its reuse.
                            if used[k] && unsafe { rsl_cuda_event_sync(evs[k] as *mut c_void) } != 0
                            {
                                ok = false;
                                break 'job;
                            }
                            // SAFETY: the slot holds STAGE_SLOT_BYTES >= n, no DMA reads it
                            // (synced above); the source is the job's live host tensor.
                            unsafe { crew.copy(slots[k], src + off, n) };
                            if !after_free {
                                // The previous job's readers must be queued (their event
                                // recorded) before this job's copies may wait on it.
                                let (m, cv) = &*sh2;
                                let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
                                while g.released + 1 < job.seq {
                                    g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                                }
                                drop(g);
                                // SAFETY: FFI on the owner's live stream (it outlives us).
                                if unsafe { rsl_cuda_moe_stage_wait_free(s) } != 0 {
                                    ok = false;
                                    break 'job;
                                }
                                after_free = true;
                            }
                            // SAFETY: inside the staging buffer (the owner checked the job);
                            // the slot is not rewritten before `evs[k]`.
                            if unsafe {
                                rsl_cuda_moe_stage_chunk(
                                    s,
                                    (dst + off) as *mut c_void,
                                    slots[k] as *const c_void,
                                    n as u64,
                                    evs[k] as *mut c_void,
                                )
                            } != 0
                            {
                                ok = false;
                                break 'job;
                            }
                            used[k] = true;
                            k = (k + 1) % STAGE_SLOTS;
                            off += n;
                        }
                    }
                    // SAFETY: FFI on the owner's live stream.
                    ok = ok && unsafe { rsl_cuda_moe_stage_mark_ready(s) } == 0;
                    let (m, cv) = &*sh2;
                    let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
                    g.done = job.seq;
                    if !ok {
                        g.failed = job.seq;
                    }
                    cv.notify_all();
                }
                for (i, &e) in evs.iter().enumerate() {
                    if used[i] {
                        unsafe { rsl_cuda_event_sync(e as *mut c_void) };
                    }
                    unsafe { rsl_cuda_event_destroy(e as *mut c_void) };
                }
            })
            .ok()?;
        Some(Self {
            tx: Some(tx),
            sh,
            th: Some(th),
            seq: 0,
        })
    }

    /// Queue a job; its sequence number, or `None` when the thread is gone.
    fn submit(&mut self, segs: Vec<(usize, usize, usize)>) -> Option<u64> {
        let seq = self.seq + 1;
        self.tx.as_ref()?.send(StageJob { seq, segs }).ok()?;
        self.seq = seq;
        Some(seq)
    }

    /// Block until job `seq`'s copies are all queued; whether they were.
    fn wait_queued(&self, seq: u64) -> bool {
        let (m, cv) = &*self.sh;
        let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
        while g.done < seq {
            g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.failed != seq
    }

    /// Job `seq`'s readers are queued (the main stream's free event recorded after them).
    fn release(&self, seq: u64) {
        let (m, cv) = &*self.sh;
        let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
        g.released = g.released.max(seq);
        cv.notify_all();
    }
}

impl Drop for MoeStager {
    fn drop(&mut self) {
        // Every job it was handed runs to its end first: the jobs read host tensors and
        // write the staging buffer, which outlive this only until the caller moves on.
        self.release(self.seq);
        self.tx = None;
        if let Some(t) = self.th.take() {
            let _ = t.join();
        }
    }
}

/// One device-sorted MoE prefill layer's picks on their way to the host (for the
/// expert-usage learning): an asynchronous copy into page-locked memory and an event
/// recorded after it, which the host polls — it never waits on the layer for them.
struct MoePickSlot {
    buf: Option<PinnedBuf>,
    n: usize,
    ev: *mut c_void,
    pending: bool,
}
// SAFETY: the event handle and the page-locked buffer are owned by this value.
unsafe impl Send for MoePickSlot {}
/// Page-locked staging of [`CudaMatvecCache::dev_upload_with`] and the event recorded
/// after its last copy (null until the first copy: created right after it, while the
/// thread's current device is the stream's — the copy sets it — so the event belongs to
/// the stream's device on a multi-GPU box).
struct UploadStage {
    buf: Option<PinnedBuf>,
    ev: *mut c_void,
}
// SAFETY: the event handle and the page-locked buffer are owned by this value.
unsafe impl Send for UploadStage {}
impl Drop for UploadStage {
    fn drop(&mut self) {
        // SAFETY: created by rsl_cuda_event_create (or null, which it ignores), destroyed
        // once. The buffer drops after: cudaFreeHost waits for the device.
        unsafe { rsl_cuda_event_destroy(self.ev) };
    }
}

impl Drop for MoePickSlot {
    fn drop(&mut self) {
        // SAFETY: created by rsl_cuda_event_create, destroyed once.
        unsafe { rsl_cuda_event_destroy(self.ev) };
    }
}

/// Rows from which a single-row matvec takes the chunked, overlapped download.
const MATVEC_CHUNKED_MIN_ROWS: usize = 32768;

/// Whether an `m`-row LM head goes through [`CudaMatvecCache::head_matvec_d2h`]'s
/// overlapped download (large enough, the switch on) — what a device-resident forward
/// asks before it leaves the head out of its decode step.
pub fn head_matvec_d2h_applies(m: usize) -> bool {
    m >= MATVEC_CHUNKED_MIN_ROWS && matvec_chunked_d2h_enabled()
}
/// `RUSTLLAMA_MATVEC_CHUNKED_D2H=0` keeps the large single-row matvec (the LM head) as
/// one kernel + one pageable download.
fn matvec_chunked_d2h_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("RUSTLLAMA_MATVEC_CHUNKED_D2H")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

fn stream_sync(stream: &CudaStream) -> bool {
    // SAFETY: FFI; the stream handle is live for the call.
    unsafe { rsl_cuda_stream_sync(stream.raw()) == 0 }
}

/// Seconds for `iters` calls of `launch` queued back to back on `stream` — no per-launch
/// device sync (as the forward's graphs and nosync blocks run them), one stream sync at
/// the end; one untimed call first. For the tuner's perf probes of short kernels: a sync
/// after every launch adds its own latency to each and keeps the clocks from ramping (a
/// 27 us matvec timed 39 us that way). `None` if a sync failed.
pub fn time_queued(stream: &CudaStream, iters: usize, mut launch: impl FnMut()) -> Option<f64> {
    let _ns = NoSyncGuard::new();
    launch();
    if !stream_sync(stream) {
        return None;
    }
    let t = std::time::Instant::now();
    for _ in 0..iters {
        launch();
    }
    stream_sync(stream).then(|| t.elapsed().as_secs_f64())
}

/// Free a captured graph handle (the exec is independent once instantiated /
/// updated). Null-safe.
///
/// SAFETY: `graph` is a live graph handle or null.
unsafe fn graph_destroy(graph: *mut c_void) {
    rsl_cuda_graph_destroy(graph);
}

/// Async device→device copy of `n_bytes` from `src` to `dst` on `stream` (the
/// graph path's KV-mirror scatter, issued inside the capture region). `true` on
/// success.
///
/// SAFETY: `dst`/`src` are live device pointers on `stream` with ≥ `n_bytes`.
unsafe fn memcpy_d2d_async(
    stream: &CudaStream,
    dst: *mut c_void,
    src: *const c_void,
    n_bytes: usize,
) -> bool {
    rsl_cuda_memcpy_d2d_async(stream.raw(), dst, src, n_bytes as u64) == 0
}

/// PTQ1_0 packed matvec on device pointers: `out[M] = W(M,K) @ x[K]`.
///
/// SAFETY: `w_bytes` (M·(K/128)·28 bytes), `x` (K f32) and `out` (M f32)
/// must be device pointers valid on `stream`'s device; `k % 128 == 0`.
pub unsafe fn matvec_ptq1_0_packed_f32(
    stream: &CudaStream,
    w_bytes: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), CudaError> {
    let rc =
        rsl_cuda_matvec_ptq1_0_packed_f32(stream.raw(), w_bytes, x, out, m as c_int, k as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Device-ptr folded-matvec picker for the rmsfold/smfold chain: PTQ1_0 or its
/// 2-bit PQ2_0 sibling (the only two folded Prism formats). SAFETY: as the two
/// `matvec_*_packed_f32` it forwards to.
pub unsafe fn matvec_folded_dev(
    stream: &CudaStream,
    kind: CudaPackedKind,
    w_bytes: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), CudaError> {
    match kind {
        CudaPackedKind::Pq2_0 => matvec_pq2_0_packed_f32(stream, w_bytes, x, out, m, k),
        _ => matvec_ptq1_0_packed_f32(stream, w_bytes, x, out, m, k),
    }
}

/// Batched PTQ1_0 matvec over N rows. `x` = [N,K], `out` = [N,M] device ptrs.
///
/// SAFETY: as [`matvec_ptq1_0_packed_f32`], with x/out sized for N rows.
pub unsafe fn matvec_ptq1_0_packed_f32_batched(
    stream: &CudaStream,
    w_bytes: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_matvec_ptq1_0_packed_f32_batched(
        stream.raw(),
        w_bytes,
        x,
        out,
        m as c_int,
        k as c_int,
        n as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Blockwise Prism Hadamard on device pointers.
///
/// SAFETY: `x`, `signs`, `out` are device pointers of `n_elems` f32 on
/// `stream`'s device; `block` a power of two ≤ 4096 dividing `n_elems`.
pub unsafe fn hadamard_forward(
    stream: &CudaStream,
    x: *const f32,
    signs: *const f32,
    out: *mut f32,
    n_elems: usize,
    block: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_hadamard_forward(
        stream.raw(),
        x,
        signs,
        out,
        n_elems as c_int,
        block as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Allocate `n_bytes` of CUDA **managed** memory on `device` (CPU-mappable,
/// migrates on access) for the MoE tiered-expert tier. `None` on failure.
/// Device-global (no stream) — free with [`free_managed`] (the two together
/// back `Storage::device_from_raw(DeviceBackend::Cuda, …)` in the engine).
pub fn malloc_managed(device: u32, n_bytes: usize) -> Option<*mut u8> {
    if n_bytes == 0 {
        return None;
    }
    // SAFETY: FFI; returns null on failure, checked below.
    let p = unsafe { rsl_cuda_malloc_managed(device as c_int, n_bytes as u64) };
    if p.is_null() {
        None
    } else {
        Some(p as *mut u8)
    }
}

/// Free a [`malloc_managed`] allocation on `device`.
///
/// # Safety
/// `ptr` came from [`malloc_managed`] on this `device` and is freed exactly once.
pub unsafe fn free_managed(device: u32, ptr: *mut u8) {
    rsl_cuda_free_managed(device as c_int, ptr as *mut c_void);
}

/// Prefetch a [`malloc_managed`] allocation onto `device` so its pages are
/// device-resident before the first kernel touches them (skips lazy CPU→GPU
/// fault-migration during decode). Best-effort: `true` on success, `false` if
/// the device/OS doesn't support it (pages then migrate lazily, as before).
///
/// # Safety
/// `ptr` is a live managed allocation of at least `n_bytes` on `device`.
pub unsafe fn prefetch_managed(device: u32, ptr: *const u8, n_bytes: usize) -> bool {
    if ptr.is_null() || n_bytes == 0 {
        return false;
    }
    rsl_cuda_prefetch_managed(device as c_int, ptr as *const c_void, n_bytes as u64) == 0
}

/// Block until all prior work on `device` finishes — including the async
/// [`prefetch_managed`] migrations. Call once after a batch of promotions.
pub fn device_sync(device: u32) -> bool {
    // SAFETY: FFI; sets the device + synchronizes. No pointers involved.
    unsafe { rsl_cuda_device_sync(device as c_int) == 0 }
}

/// Generate the single + batched safe wrappers for a packed-quant matvec.
/// SAFETY (all): `w`, `x`, `out` are device pointers on `stream`'s device
/// sized for the quant's block layout and the given M/K(/N).
macro_rules! cuda_packed_matvec {
    ($single:ident, $batched:ident, $raw_s:ident, $raw_b:ident) => {
        #[allow(clippy::missing_safety_doc)]
        pub unsafe fn $single(
            stream: &CudaStream,
            w: *const c_void,
            x: *const f32,
            out: *mut f32,
            m: usize,
            k: usize,
        ) -> Result<(), CudaError> {
            let rc = $raw_s(stream.raw(), w, x, out, m as c_int, k as c_int);
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::Kernel(rc))
            }
        }
        #[allow(clippy::missing_safety_doc)]
        pub unsafe fn $batched(
            stream: &CudaStream,
            w: *const c_void,
            x: *const f32,
            out: *mut f32,
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<(), CudaError> {
            let rc = $raw_b(stream.raw(), w, x, out, m as c_int, k as c_int, n as c_int);
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::Kernel(rc))
            }
        }
    };
}

/// Fused multi-matrix MMVQ decode matvec: 1..=3 matrices sharing the input `x`
/// (length `k`, `k % 256 == 0`), each `(is_q6_k, w, out, m)` — `is_q6_k` false =
/// Q4_K. One launch, bit-identical to the separate Q4_K/Q6_K MMVQ matvecs.
/// `Ok(false)` = not handled (gate `RUSTLLAMA_MMVQ_FUSE=0`, an MMVQ escape hatch
/// set, or an unsupported shape) — nothing was launched; run the separate matvecs.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn matvec_mmvq_multi_f32(
    stream: &CudaStream,
    mats: &[(bool, *const c_void, *mut f32, usize)],
    x: *const f32,
    k: usize,
) -> Result<bool, CudaError> {
    unsafe { matvec_mmvq_multi(stream, mats, x, k, false) }
}

/// Fused multi-matrix MMVQ decode matvec of an all-Q8_0 group: 1..=3 matrices
/// `(w, out, m)` sharing `x` (length `k`, `k % 32 == 0`), one launch, bit-identical to
/// the separate Q8_0 MMVQ matvecs ([`matvec_q8_0_packed_f32`]). `Ok(false)` = not
/// handled (`RUSTLLAMA_MMVQ_FUSE=0`, `RUSTLLAMA_Q80_MMVQ=0`, an unaligned buffer) —
/// nothing was launched; run the separate matvecs.
///
/// # Safety
/// Each `w` is a live device Q8_0 matrix of `m` rows by `k`, each `out` holds `m` f32,
/// `x` holds `k`, all on `stream`'s device.
pub unsafe fn matvec_q80_multi_f32(
    stream: &CudaStream,
    mats: &[(*const c_void, *mut f32, usize)],
    x: *const f32,
    k: usize,
) -> Result<bool, CudaError> {
    if mats.is_empty() || mats.len() > 3 {
        return Ok(false);
    }
    let mut w = [std::ptr::null::<c_void>(); 3];
    let kinds = [2 as c_int; 3];
    let mut outs = [std::ptr::null_mut::<f32>(); 3];
    let mut ms = [0 as c_int; 3];
    for (i, &(wp, op, m)) in mats.iter().enumerate() {
        w[i] = wp;
        outs[i] = op;
        ms[i] = m as c_int;
    }
    let rc = unsafe {
        rsl_cuda_matvec_mmvq_multi_f32(
            stream.raw(),
            mats.len() as c_int,
            w.as_ptr(),
            kinds.as_ptr(),
            outs.as_ptr(),
            ms.as_ptr(),
            x,
            k as c_int,
        )
    };
    match rc {
        0 => Ok(true),
        1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

/// `out += W·x` for a Q8_0 matrix through the MMVQ kernel (the FFN down's residual
/// fold). `Ok(false)` = not applicable (MMVQ off, an unaligned buffer); nothing launched.
///
/// # Safety
/// `w` is a live device Q8_0 matrix of `m` rows by `k`, `out` holds `m` f32, `x` `k`,
/// all on `stream`'s device.
pub unsafe fn matvec_q8_0_accum_f32(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<bool, CudaError> {
    match unsafe { rsl_cuda_matvec_q8_0_accum_f32(stream.raw(), w, x, out, m as c_int, k as c_int) }
    {
        0 => Ok(true),
        -1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

/// Fused multi-matrix MMVQ decode matvec of a group with Q5_K: 1..=3 matrices
/// `(q6, w, out, m)` — Q5_K (`q6 = false`) or Q6_K — sharing `x` (`k % 256 == 0`), one
/// launch, bit-identical to the separate MMVQ matvecs. `Ok(false)` = not handled
/// (`RUSTLLAMA_MMVQ_FUSE=0`, `RUSTLLAMA_Q5K_MMVQ=0` / `RUSTLLAMA_Q6K_MMVQ=0`): nothing was
/// launched.
///
/// # Safety
/// As [`matvec_mmvq_multi`].
pub unsafe fn matvec_mmvq_multi_q5(
    stream: &CudaStream,
    mats: &[(bool, *const c_void, *mut f32, usize)],
    x: *const f32,
    k: usize,
) -> Result<bool, CudaError> {
    if mats.is_empty() || mats.len() > 3 {
        return Ok(false);
    }
    let mut w = [std::ptr::null::<c_void>(); 3];
    let mut kinds = [3 as c_int; 3];
    let mut outs = [std::ptr::null_mut::<f32>(); 3];
    let mut ms = [0 as c_int; 3];
    for (i, &(q6, wp, op, m)) in mats.iter().enumerate() {
        w[i] = wp;
        kinds[i] = if q6 { 1 } else { 3 };
        outs[i] = op;
        ms[i] = m as c_int;
    }
    let rc = unsafe {
        rsl_cuda_matvec_mmvq_multi_f32(
            stream.raw(),
            mats.len() as c_int,
            w.as_ptr(),
            kinds.as_ptr(),
            outs.as_ptr(),
            ms.as_ptr(),
            x,
            k as c_int,
        )
    };
    match rc {
        0 => Ok(true),
        1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

/// `out += W·x` for a Q5_K matrix through the MMVQ kernel (the FFN down's residual fold).
/// `Ok(false)` = not applicable (MMVQ off, `k % 256`); nothing launched.
///
/// # Safety
/// `w` is a live device Q5_K matrix of `m` rows by `k`, `out` holds `m` f32, `x` `k`,
/// all on `stream`'s device.
pub unsafe fn matvec_q5_k_accum_f32(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<bool, CudaError> {
    match unsafe { rsl_cuda_matvec_q5_k_accum_f32(stream.raw(), w, x, out, m as c_int, k as c_int) }
    {
        0 => Ok(true),
        -1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

/// Whether Q5_K decode matvecs run the MMVQ kernel (`RUSTLLAMA_Q5K_MMVQ`, default on).
pub fn q5_k_mmvq_on() -> bool {
    unsafe { rsl_cuda_q5_k_mmvq_on() != 0 }
}

/// Whether Q8_0 decode matvecs run the MMVQ kernel (`RUSTLLAMA_Q80_MMVQ`, default on).
pub fn q8_0_mmvq_on() -> bool {
    unsafe { rsl_cuda_q8_0_mmvq_on() != 0 }
}

/// The generic MMVQ family's format count (`RSL_GEN_NFMT`): codes `0..GEN_NFMT`.
pub const GEN_NFMT: i32 = 23;

/// The format code (`RSL_GEN_*` in rsl_cuda.cu) of a kind whose decode matvecs run the
/// generic MMVQ family — the formats with no MMVQ kernel of their own — else `None`.
pub fn gen_mmvq_fmt(kind: CudaPackedKind) -> Option<i32> {
    match kind {
        CudaPackedKind::Q4_0 => Some(0),
        CudaPackedKind::Q4_1 => Some(1),
        CudaPackedKind::Q5_0 => Some(2),
        CudaPackedKind::Q5_1 => Some(3),
        CudaPackedKind::Iq4_Nl => Some(4),
        CudaPackedKind::Iq4_Xs => Some(5),
        CudaPackedKind::Q3_K => Some(6),
        CudaPackedKind::Q2_K => Some(7),
        CudaPackedKind::Iq3_S => Some(8),
        // int8-only: a W8A8 body and no f32 one (their row-dot kernels where it is off).
        CudaPackedKind::Iq3_Xxs => Some(9),
        CudaPackedKind::Iq2_Xxs => Some(10),
        CudaPackedKind::Iq2_Xs => Some(11),
        CudaPackedKind::Iq2_S => Some(12),
        CudaPackedKind::Iq1_S => Some(13),
        CudaPackedKind::Iq1_M => Some(14),
        CudaPackedKind::Nvfp4Ggml => Some(15),
        CudaPackedKind::Mxfp4Ggml => Some(16),
        // MLX affine as stored (f32 bodies only)
        CudaPackedKind::Ma2 => Some(17),
        CudaPackedKind::Ma3 => Some(18),
        CudaPackedKind::Ma4 => Some(19),
        CudaPackedKind::Ma5 => Some(20),
        CudaPackedKind::Ma6 => Some(21),
        CudaPackedKind::Ma8 => Some(22),
        _ => None,
    }
}

/// Whether the generic MMVQ family is on (`RUSTLLAMA_QX_MMVQ`, default on).
pub fn gen_mmvq_on() -> bool {
    unsafe { rsl_cuda_gen_mmvq_on() != 0 }
}

/// Whether a decode matvec of `kind` runs the generic MMVQ family: the family is on and,
/// for the int8-only formats (IQ3_XXS / IQ2_* / IQ1_*), their W8A8 body too — where it is
/// off they keep their row-dot kernels, fused gate/up included.
pub fn gen_mmvq_runs(kind: CudaPackedKind) -> bool {
    gen_mmvq_fmt(kind).is_some_and(|f| unsafe { rsl_cuda_gen_runs(f as c_int) != 0 })
}

static GEN_W8A8_MASK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Which formats of the generic MMVQ family decode with int8 activations (bit
/// [`gen_mmvq_fmt`]; Q2_K / Q3_K / IQ3_S and the int8-only IQ3_XXS / IQ2_* / IQ1_* have the
/// W8A8 body — LOSSY, so the dispatch sets this from their `matvec:gen_w8a8:<fmt>` verdicts). Process-wide: every stream's
/// standalone, accumulating and fused launches of those formats. `RUSTLLAMA_QX_W8A8=0|1`
/// overrides it inside the kernels.
pub fn set_gen_w8a8_mask(mask: u32) {
    GEN_W8A8_MASK.store(mask, std::sync::atomic::Ordering::Relaxed);
    unsafe { rsl_cuda_set_gen_w8a8_mask(mask as c_uint) };
}

/// The mask last set by [`set_gen_w8a8_mask`] (the graph paths pre-size the int8
/// activation scratch before capture where it is non-zero).
pub fn gen_w8a8_mask() -> u32 {
    GEN_W8A8_MASK.load(std::sync::atomic::Ordering::Relaxed)
}

/// Fused multi-matrix MMVQ decode matvec of a one-format group of the generic family
/// (`fmt` = [`gen_mmvq_fmt`]): 1..=3 matrices `(w, out, m)` sharing `x` (length `k`), one
/// launch, bit-identical to the separate matvecs. `Ok(false)` = not handled
/// (`RUSTLLAMA_MMVQ_FUSE=0`, `RUSTLLAMA_QX_MMVQ=0`, an unsupported shape or alignment) —
/// nothing was launched; run the separate matvecs.
///
/// # Safety
/// Each `w` is a live device matrix of that format, `m` rows by `k`; each `out` holds `m`
/// f32, `x` holds `k`, all on `stream`'s device.
pub unsafe fn matvec_gen_multi_f32(
    stream: &CudaStream,
    fmt: i32,
    mats: &[(*const c_void, *mut f32, usize)],
    x: *const f32,
    k: usize,
) -> Result<bool, CudaError> {
    if mats.is_empty() || mats.len() > 3 || !(0..GEN_NFMT).contains(&fmt) {
        return Ok(false);
    }
    let mut w = [std::ptr::null::<c_void>(); 3];
    let kinds = [16 + fmt as c_int; 3];
    let mut outs = [std::ptr::null_mut::<f32>(); 3];
    let mut ms = [0 as c_int; 3];
    for (i, &(wp, op, m)) in mats.iter().enumerate() {
        w[i] = wp;
        outs[i] = op;
        ms[i] = m as c_int;
    }
    let rc = unsafe {
        rsl_cuda_matvec_mmvq_multi_f32(
            stream.raw(),
            mats.len() as c_int,
            w.as_ptr(),
            kinds.as_ptr(),
            outs.as_ptr(),
            ms.as_ptr(),
            x,
            k as c_int,
        )
    };
    match rc {
        0 => Ok(true),
        1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

/// Fused multi-matrix MMVQ decode matvec of a group of one generic-family format with
/// Q4_K or Q5_K matrices beside it (not both) — the q/k/v of IQ3_M, Q2_K, Q3_K_M and IQ4_XS
/// models, whose v is Q4_K or Q5_K: 1..=3 matrices `(kind, w, out, m)` sharing `x` (length
/// `k`), one launch, every row bit-identical to its separate matvec (the Q4_K / Q5_K rows to
/// the f32 MMVQ kernel's — not W4A8's). A one-format group runs as
/// [`matvec_gen_multi_f32`]. `Ok(false)` = not handled (no generic-family matrix, another
/// kind, two generic formats, a gate off, an unsupported shape) — nothing was launched.
///
/// # Safety
/// Each `w` is a live device matrix of its kind, `m` rows by `k`; each `out` holds `m` f32,
/// `x` holds `k`, all on `stream`'s device.
pub unsafe fn matvec_gen_mixed_multi_f32(
    stream: &CudaStream,
    mats: &[(CudaPackedKind, *const c_void, *mut f32, usize)],
    x: *const f32,
    k: usize,
) -> Result<bool, CudaError> {
    if mats.is_empty() || mats.len() > 3 {
        return Ok(false);
    }
    let mut w = [std::ptr::null::<c_void>(); 3];
    let mut kinds = [0 as c_int; 3];
    let mut outs = [std::ptr::null_mut::<f32>(); 3];
    let mut ms = [0 as c_int; 3];
    for (i, &(kind, wp, op, m)) in mats.iter().enumerate() {
        kinds[i] = match (kind, gen_mmvq_fmt(kind)) {
            (_, Some(f)) => 16 + f as c_int,
            (CudaPackedKind::Q4_K, None) => 0,
            (CudaPackedKind::Q5_K, None) => 3,
            _ => return Ok(false),
        };
        w[i] = wp;
        outs[i] = op;
        ms[i] = m as c_int;
    }
    if kinds[..mats.len()].iter().all(|&c| c < 16) {
        return Ok(false);
    }
    let rc = unsafe {
        rsl_cuda_matvec_mmvq_multi_f32(
            stream.raw(),
            mats.len() as c_int,
            w.as_ptr(),
            kinds.as_ptr(),
            outs.as_ptr(),
            ms.as_ptr(),
            x,
            k as c_int,
        )
    };
    match rc {
        0 => Ok(true),
        1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

/// `out += W·x` for a matrix of the generic MMVQ family (`fmt` = [`gen_mmvq_fmt`]), the
/// FFN down's residual fold. `Ok(false)` = not applicable; nothing launched.
///
/// # Safety
/// `w` is a live device matrix of that format, `m` rows by `k`; `out` holds `m` f32, `x`
/// `k`, all on `stream`'s device.
pub unsafe fn matvec_gen_accum_f32(
    stream: &CudaStream,
    fmt: i32,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<bool, CudaError> {
    match unsafe {
        rsl_cuda_matvec_gen_accum_f32(
            stream.raw(),
            fmt as c_int,
            w,
            x,
            out,
            m as c_int,
            k as c_int,
        )
    } {
        0 => Ok(true),
        1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

/// [`matvec_mmvq_multi_f32`] with an int8 choice: `int8 = true` quantizes `x` once
/// and runs the Q4_K segments through the LOSSY W4A8 DP4A body (Q6_K segments stay
/// f32) — the fused twin of [`matvec_q4_k_w4a8`]. `Ok(false)` = not handled (no Q4_K
/// segment, gates off, or mid-capture without the pre-sized int8 scratch).
#[allow(clippy::missing_safety_doc)]
pub unsafe fn matvec_mmvq_multi(
    stream: &CudaStream,
    mats: &[(bool, *const c_void, *mut f32, usize)],
    x: *const f32,
    k: usize,
    int8: bool,
) -> Result<bool, CudaError> {
    if mats.is_empty() || mats.len() > 3 {
        return Ok(false);
    }
    let mut w = [std::ptr::null::<c_void>(); 3];
    let mut kinds = [0 as c_int; 3];
    let mut outs = [std::ptr::null_mut::<f32>(); 3];
    let mut ms = [0 as c_int; 3];
    for (i, &(q6, wp, op, m)) in mats.iter().enumerate() {
        w[i] = wp;
        kinds[i] = q6 as c_int;
        outs[i] = op;
        ms[i] = m as c_int;
    }
    let entry = if int8 {
        rsl_cuda_matvec_mmvq_multi_w4a8
    } else {
        rsl_cuda_matvec_mmvq_multi_f32
    };
    let rc = unsafe {
        entry(
            stream.raw(),
            mats.len() as c_int,
            w.as_ptr(),
            kinds.as_ptr(),
            outs.as_ptr(),
            ms.as_ptr(),
            x,
            k as c_int,
        )
    };
    match rc {
        0 => Ok(true),
        1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

cuda_packed_matvec!(
    matvec_q8_0_packed_f32,
    matvec_q8_0_packed_f32_batched,
    rsl_cuda_matvec_q8_0_packed_f32,
    rsl_cuda_matvec_q8_0_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_q4_k_packed_f32,
    matvec_q4_k_packed_f32_batched,
    rsl_cuda_matvec_q4_k_packed_f32,
    rsl_cuda_matvec_q4_k_packed_f32_batched
);

/// Q4_K / Q6_K matvecs that ACCUMULATE into `out` (out += W·x) — the FFN down residual
/// fold. `Ok(true)` = accumulated, `Ok(false)` = the MMVQ accum path was unavailable
/// (caller runs the separate matvec + add), `Err` = a CUDA error.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn matvec_q4_k_accum_f32(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<bool, CudaError> {
    match rsl_cuda_matvec_q4_k_accum_f32(stream.raw(), w, x, out, m as c_int, k as c_int) {
        0 => Ok(true),
        -1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}
#[allow(clippy::missing_safety_doc)]
pub unsafe fn matvec_q6_k_accum_f32(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<bool, CudaError> {
    match rsl_cuda_matvec_q6_k_accum_f32(stream.raw(), w, x, out, m as c_int, k as c_int) {
        0 => Ok(true),
        -1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

/// Generate the safe wrapper for a fused gate+up matvec (decode). One launch
/// computes gate_out + up_out, reusing the parity-validated per-format row_dot.
/// SAFETY (all): `gw`/`uw`/`x`/`gout`/`uout` are device pointers on `stream`'s
/// device sized for the quant's block layout and the given M/K.
macro_rules! cuda_gate_up_fused {
    ($name:ident, $raw:ident) => {
        #[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
        pub unsafe fn $name(
            stream: &CudaStream,
            gw: *const c_void,
            uw: *const c_void,
            x: *const f32,
            gout: *mut f32,
            uout: *mut f32,
            m: usize,
            k: usize,
        ) -> Result<(), CudaError> {
            let rc = $raw(stream.raw(), gw, uw, x, gout, uout, m as c_int, k as c_int);
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::Kernel(rc))
            }
        }
    };
}
cuda_gate_up_fused!(
    matvec_q8_0_gate_up_fused,
    rsl_cuda_matvec_q8_0_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_q4_k_gate_up_fused,
    rsl_cuda_matvec_q4_k_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_q6_k_gate_up_fused,
    rsl_cuda_matvec_q6_k_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_q5_k_gate_up_fused,
    rsl_cuda_matvec_q5_k_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_iq4_nl_gate_up_fused,
    rsl_cuda_matvec_iq4_nl_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_iq4_xs_gate_up_fused,
    rsl_cuda_matvec_iq4_xs_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_iq1_s_gate_up_fused,
    rsl_cuda_matvec_iq1_s_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_iq1_m_gate_up_fused,
    rsl_cuda_matvec_iq1_m_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_iq2_xxs_gate_up_fused,
    rsl_cuda_matvec_iq2_xxs_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_iq2_xs_gate_up_fused,
    rsl_cuda_matvec_iq2_xs_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_iq2_s_gate_up_fused,
    rsl_cuda_matvec_iq2_s_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_iq3_xxs_gate_up_fused,
    rsl_cuda_matvec_iq3_xxs_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_iq3_s_gate_up_fused,
    rsl_cuda_matvec_iq3_s_packed_f32_gate_up_fused
);
cuda_gate_up_fused!(
    matvec_ptq1_0_gate_up_fused,
    rsl_cuda_matvec_ptq1_0_packed_f32_gate_up_fused
);

/// Safe wrapper for the Q4_K prefill GEMM (tiled, shared-mem weight reuse, f32
/// accumulate — bit-exact). `out` = [N,M] row-major, `x` = [N,K] row-major, `w`
/// = Q4_K packed [M,K]. This is the weight-reuse replacement for the batched
/// matvec on the prefill path.
///
/// SAFETY: `w`/`x`/`out` are device pointers on `stream`'s device sized for the
/// Q4_K block layout and the given M/K/N (K % 256 == 0).
#[allow(clippy::missing_safety_doc)]
pub unsafe fn gemm_q4_k_f32(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_gemm_q4_k_f32(stream.raw(), w, x, out, m as c_int, k as c_int, n as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Safe wrapper for the Q8_0 f32-reuse prefill GEMM (bit-exact, LOSSLESS — the
/// Q8_0 analogue of [`gemm_q4_k_f32`]). Selected only when the `gemm:q8_0_f32`
/// verdict passed.
///
/// SAFETY: `w`/`x`/`out` are device pointers on `stream`'s device sized for the
/// Q8_0 block layout and the given M/K/N (K % 32 == 0).
#[allow(clippy::missing_safety_doc)]
pub unsafe fn gemm_q8_0_f32(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_gemm_q8_0_f32(stream.raw(), w, x, out, m as c_int, k as c_int, n as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Q5_0 prefill GEMM — the register-blocked f32 GEMM of [`gemm_q8_0_f32`] over Q5_0's
/// 22-byte blocks: lossless, each weight tile read once per 64 tokens instead of once
/// per token by the batched matvec. Selected only when the `gemm:q5_0_f32` verdict
/// passed.
///
/// SAFETY: `w`/`x`/`out` are device pointers on `stream`'s device sized for the
/// Q5_0 block layout and the given M/K/N (K % 32 == 0).
#[allow(clippy::missing_safety_doc)]
pub unsafe fn gemm_q5_0_f32(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_gemm_q5_0_f32(stream.raw(), w, x, out, m as c_int, k as c_int, n as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// MoE prefill: every routed expert's Q4_K gate and up in ONE launch over the expert-sorted
/// rows `x` (`[rows, k]`): `wtab` is a device table of `2 * ntab` weight pointers (the
/// gates, then the ups, by group), `tiles` `n_tiles` device int4 records {group, first
/// row, rows <= 16, 0}; gate rows into `out0`, up rows into `out1` (`[rows, m]` each; a
/// null `out1` runs the first matrix alone). `Ok(false)` where it does not run (pre-sm_80
/// / the direct Q4_K kernels switched off): nothing launched.
///
/// # Safety
/// Every pointer is a live device pointer on `stream`'s device, sized as described.
#[allow(clippy::too_many_arguments)]
pub unsafe fn moe_gemm_q4k_pair(
    stream: &CudaStream,
    wtab: *const c_void,
    ntab: usize,
    tiles: *const c_void,
    n_tiles: usize,
    x: *const f32,
    rows: usize,
    k: usize,
    m: usize,
    out0: *mut f32,
    out1: *mut f32,
) -> Result<bool, CudaError> {
    match rsl_cuda_moe_gemm_q4k_pair(
        stream.raw(),
        wtab,
        ntab as c_int,
        tiles,
        n_tiles as c_int,
        x,
        rows as c_int,
        k as c_int,
        m as c_int,
        out0,
        out1,
    ) {
        0 => Ok(true),
        1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

/// MoE prefill: every routed expert's Q4_K gate AND up with SwiGLU applied as they are
/// stored — `act` `[rows, m]` = silu(gate x) * (up x), the gate projection never written —
/// over two record lists: `t2` (`n2` records of <= 16 rows) and `t3` (`n3` of <= 24 rows:
/// one pass over an expert's weights for up to 24 of its rows). The same bits as
/// [`moe_gemm_q4k_pair`] followed by [`silu_mul_f32`]. `perm` non-null: `x` is the
/// un-gathered input and row r of the launch is its row `perm[r]`, quantized straight from
/// there (no gathered f32 copy; the same codes). `Ok(false)` where it does not run (as
/// there, or `RUSTLLAMA_MOE_GU_SWIGLU=0`): nothing launched.
///
/// # Safety
/// As [`moe_gemm_q4k_pair`]; `t2` / `t3` hold `n2` / `n3` records (may be null where 0).
#[allow(clippy::too_many_arguments)]
pub unsafe fn moe_gemm_q4k_swiglu(
    stream: &CudaStream,
    wtab: *const c_void,
    ntab: usize,
    t2: *const c_void,
    n2: usize,
    t3: *const c_void,
    n3: usize,
    x: *const f32,
    perm: *const i32,
    rows: usize,
    k: usize,
    m: usize,
    act: *mut f32,
) -> Result<bool, CudaError> {
    match rsl_cuda_moe_gemm_q4k_swiglu(
        stream.raw(),
        wtab,
        ntab as c_int,
        t2,
        n2 as c_int,
        t3,
        n3 as c_int,
        x,
        perm,
        rows as c_int,
        k as c_int,
        m as c_int,
        act,
    ) {
        0 => Ok(true),
        1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

/// MoE prefill: every routed expert's Q8_0 / Q5_0 down projection in ONE launch (the f32
/// register-blocked GEMM's arithmetic, bit-identical to one [`gemm_q8_0_f32`] /
/// [`gemm_q5_0_f32`] per expert). `wtab` = device table of the groups' weight pointers,
/// `tiles` as for [`moe_gemm_q4k_pair`]; `x` `[rows, k]` -> `out` `[rows, m]`.
///
/// # Safety
/// As [`moe_gemm_q4k_pair`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn moe_gemm_legacy_f32(
    stream: &CudaStream,
    kind: CudaPackedKind,
    wtab: *const c_void,
    tiles: *const c_void,
    n_tiles: usize,
    x: *const f32,
    k: usize,
    m: usize,
    out: *mut f32,
) -> Result<(), CudaError> {
    let fmt = match kind {
        CudaPackedKind::Q8_0 => 0,
        CudaPackedKind::Q5_0 => 1,
        _ => return Err(CudaError::Kernel(-1)),
    };
    match rsl_cuda_moe_gemm_legacy_f32(
        stream.raw(),
        fmt,
        wtab,
        tiles,
        n_tiles as c_int,
        x,
        k as c_int,
        m as c_int,
        out,
    ) {
        0 => Ok(()),
        e => Err(CudaError::Kernel(e)),
    }
}

/// MoE prefill: every routed expert's Q8_0 / Q5_0 down projection in ONE int8 tensor-core
/// launch straight off the raw blocks (W8A8, LOSSY: `x` is quantized per 32 in the call —
/// graded by `gemm:moe_down_w8a8` against the f32 GEMM over int8-round-tripped
/// activations). Arguments as [`moe_gemm_legacy_f32`] plus `rows` (of `x`) and `tiles3`
/// (`n3` records of <= 24 rows, the gate/up launch's mixed lists — [`moe_gemm_q4k_swiglu`];
/// null / 0 for none, `n_tiles` may then be 0): a row's result does not depend on its
/// record. `Ok(false)` where it does not run (pre-sm_80, `k % 128 != 0`): nothing launched.
///
/// # Safety
/// As [`moe_gemm_q4k_pair`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn moe_gemm_legacy_w8a8(
    stream: &CudaStream,
    kind: CudaPackedKind,
    wtab: *const c_void,
    tiles: *const c_void,
    n_tiles: usize,
    tiles3: *const c_void,
    n3: usize,
    x: *const f32,
    rows: usize,
    k: usize,
    m: usize,
    out: *mut f32,
) -> Result<bool, CudaError> {
    let fmt = match kind {
        CudaPackedKind::Q8_0 => 0,
        CudaPackedKind::Q5_0 => 1,
        _ => return Err(CudaError::Kernel(-1)),
    };
    match rsl_cuda_moe_gemm_legacy_w8a8(
        stream.raw(),
        fmt,
        wtab,
        tiles,
        n_tiles as c_int,
        tiles3,
        n3 as c_int,
        x,
        rows as c_int,
        k as c_int,
        m as c_int,
        out,
    ) {
        0 => Ok(true),
        1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

/// MoE prefill: sort the picks `ids` (`[nk]`, `[n, top_k]` row-major) by expert ON THE
/// DEVICE — `perm[row]` the token of expert-sorted row `row`, `comb[i]` the row of pick
/// `i` (rows of one expert in pick order), and `tiles` the grouped launches' records
/// {expert, first row, rows <= 16, 0}, then empty records up to `max_tiles` (>= `nk / 16`
/// rounded up + `n_exp`). `gu` = (`gu2`, `max2`, `gu3`, `max3`, `w3`, uniform): also the expert
/// gate/up launch's record lists ([`moe_gemm_q4k_swiglu`]) — every expert's rows cut by
/// [`moe_gu_split`] into 24-row records (`gu3`) and then 16-row ones (`gu2`), each list
/// padded with empty records to its bound ([`moe_gu_bounds`]).
///
/// # Safety
/// Every pointer is a live device pointer on `stream`'s device, sized as described.
#[allow(clippy::too_many_arguments)]
pub unsafe fn moe_sort_rows(
    stream: &CudaStream,
    ids: *const i32,
    nk: usize,
    top_k: usize,
    n_exp: usize,
    perm: *mut i32,
    comb: *mut i32,
    tiles: *mut i32,
    max_tiles: usize,
    gu: Option<(*mut i32, usize, *mut i32, usize, usize, bool)>,
) -> Result<(), CudaError> {
    let (g2, m2, g3, m3, w3, uni) =
        gu.unwrap_or((std::ptr::null_mut(), 0, std::ptr::null_mut(), 0, 0, false));
    match rsl_cuda_moe_sort_rows_gu(
        stream.raw(),
        ids,
        nk as c_int,
        top_k as c_int,
        n_exp as c_int,
        perm,
        comb,
        tiles,
        max_tiles as c_int,
        g2,
        m2 as c_int,
        g3,
        m3 as c_int,
        w3 as c_int,
        uni as c_int,
    ) {
        0 => Ok(()),
        e => Err(CudaError::Kernel(e)),
    }
}

/// The expert tiles [`moe_gemm_q4k_pair`] / [`moe_gemm_legacy_f32`] walk, appended to
/// `out` as int4 records {group, first row, rows, 0}: each group's `(first row, rows)`
/// run cut into tiles of at most 16 rows. Returns the tile count.
pub fn moe_expert_tiles(runs: impl Iterator<Item = (usize, usize)>, out: &mut Vec<u8>) -> usize {
    let mut n = 0;
    for (gi, (start, cnt)) in runs.enumerate() {
        let mut r = 0;
        while r < cnt {
            let c = (cnt - r).min(16);
            for v in [gi as i32, (start + r) as i32, c as i32, 0] {
                out.extend_from_slice(&v.to_ne_bytes());
            }
            n += 1;
            r += c;
        }
    }
    n
}

/// The expert gate/up launch's cut of an expert's `c` rows (the device sort's rule, see
/// moe_sort_rows_kernel): how many records of 24 rows (three token fragments, one pass over
/// the expert's weights) — the rest in records of 16 (two fragments) — minimizing
/// `100 * n16 + w3 * n24`, `w3` a three-fragment pass's cost in hundredths of a
/// two-fragment one; ties to fewer 24-row records. Never more than two 16-row records (the
/// search starts where the rest is <= 32 rows; three would cost more than two 24-row ones
/// anyway wherever w3 < 150), which is what bounds that list ([`moe_gu_bounds`]).
/// `uniform`: all 24-row records or all 16-row ones, whichever costs less — no expert's
/// weights read by both launches.
pub fn moe_gu_split(c: usize, w3: usize, uniform: bool) -> usize {
    if uniform {
        let q = c.div_ceil(24);
        return if w3 * q < 100 * c.div_ceil(16) { q } else { 0 };
    }
    let lo = c.saturating_sub(32).div_ceil(24);
    let mut best = (usize::MAX, 0);
    for q in lo..=c.div_ceil(24) {
        let cost = 100 * c.saturating_sub(24 * q).div_ceil(16) + w3 * q;
        if cost < best.0 {
            best = (cost, q);
        }
    }
    best.1
}

/// Bounds of the two gate/up record lists for `nk` rows over `n_exp` experts: (16-row
/// records, 24-row records).
pub fn moe_gu_bounds(nk: usize, n_exp: usize, uniform: bool) -> (usize, usize) {
    let all16 = nk.div_ceil(16) + n_exp;
    (
        if uniform {
            all16
        } else {
            (2 * n_exp).min(all16)
        },
        nk.div_ceil(24) + n_exp,
    )
}

/// The host form of the device sort's gate/up record lists over `runs` (`(first row, rows)`
/// per group, in group order): int4 records appended to `out2` (<= 16 rows) and `out3`
/// (<= 24 rows). Returns their counts.
pub fn moe_gu_tiles(
    runs: impl Iterator<Item = (usize, usize)>,
    w3: usize,
    uniform: bool,
    out2: &mut Vec<u8>,
    out3: &mut Vec<u8>,
) -> (usize, usize) {
    let (mut n2, mut n3) = (0, 0);
    let put = |out: &mut Vec<u8>, v: [i32; 4]| {
        for x in v {
            out.extend_from_slice(&x.to_ne_bytes());
        }
    };
    for (gi, (start, cnt)) in runs.enumerate() {
        let q = moe_gu_split(cnt, w3, uniform);
        for j in 0..q {
            put(
                out3,
                [
                    gi as i32,
                    (start + 24 * j) as i32,
                    (cnt - 24 * j).min(24) as i32,
                    0,
                ],
            );
            n3 += 1;
        }
        let r = cnt.saturating_sub(24 * q);
        let mut j = 0;
        while j * 16 < r {
            put(
                out2,
                [
                    gi as i32,
                    (start + 24 * q + 16 * j) as i32,
                    (r - 16 * j).min(16) as i32,
                    0,
                ],
            );
            n2 += 1;
            j += 1;
        }
    }
    (n2, n3)
}

/// The expert gate/up launch's 24-row record cost (`moe_gu_split`'s `w3`) and cut
/// (uniform), or `None` for 16-row records only: `RUSTLLAMA_MOE_GU_CF3=0` off,
/// `RUSTLLAMA_MOE_GU_CF3_COST=<w3>` (default 125: a 24-row pass measured ~1.25 16-row
/// ones), `RUSTLLAMA_MOE_GU_CF3_MODE=0` the mixed cut. The uniform cut is the default: an
/// expert whose rows the mixed cut split across both launches had its weights read from
/// DRAM twice (the launches do not run together) — Qwen1.5-MoE pp512 on 2x RTX 3070 Ti:
/// 16-row records only 75.9 ms, mixed 75.2, uniform 74.1; pp128 31.7 / 32.0 / 31.9.
fn moe_gu_cf3_cost() -> Option<(usize, bool)> {
    static W: std::sync::OnceLock<Option<(usize, bool)>> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        if std::env::var("RUSTLLAMA_MOE_GU_CF3").is_ok_and(|v| v.trim() == "0") {
            return None;
        }
        let w3 = std::env::var("RUSTLLAMA_MOE_GU_CF3_COST")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&w| w > 0 && w < 10_000)
            .unwrap_or(125);
        let uni = !std::env::var("RUSTLLAMA_MOE_GU_CF3_MODE").is_ok_and(|v| v.trim() == "0");
        Some((w3, uni))
    })
}

/// Safe wrapper for the Q4_K int8 tensor-core prefill GEMM (W8A8, lossy). Same
/// device-pointer contract as `gemm_q4_k_f32`; the kernel quantizes activations
/// to int8 internally. Selected only when the `gemm:q4_k_w8a8_tc` verdict passed.
///
/// SAFETY: `w`/`x`/`out` are device pointers on `stream`'s device sized for the
/// Q4_K block layout and the given M/K/N (K % 256 == 0).
#[allow(clippy::missing_safety_doc)]
pub unsafe fn gemm_q4_k_w8a8_tc(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), CudaError> {
    let rc =
        rsl_cuda_gemm_q4_k_w8a8_tc(stream.raw(), w, x, out, m as c_int, k as c_int, n as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// The Q5_K prefill GEMM (W8A8, lossy): the Q4_K int8 kernels in their Q5_K forms (the
/// fifth bits OR'd into the nibbles). Same contract as [`gemm_q4_k_w8a8_tc`]; `Ok(false)`
/// = not handled here (pre-sm_80, `RUSTLLAMA_GEMM_Q5K=0`) — nothing written, run the
/// batched matvec. Selected only where the `gemm:q5_k_w8a8_tc` verdict passed.
///
/// SAFETY: as [`gemm_q4_k_w8a8_tc`], for the Q5_K block layout (K % 256 == 0).
#[allow(clippy::missing_safety_doc)]
pub unsafe fn gemm_q5_k_w8a8_tc(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<bool, CudaError> {
    match rsl_cuda_gemm_q5_k_w8a8_tc(stream.raw(), w, x, out, m as c_int, k as c_int, n as c_int) {
        0 => Ok(true),
        1 => Ok(false),
        rc => Err(CudaError::Kernel(rc)),
    }
}

/// The kinds the raw-block int8 prefill GEMM ([`gemm_raw_w8a8`]) takes, as its format code:
/// the formats whose every value (Q3_K: times its per-16 scale; Q4_1 / Q5_1: less the
/// block minimum; IQ3_S / IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S: a signed grid magnitude; IQ1_S /
/// IQ1_M: 8 times its grid value plus or minus 1; Q2_K: times its per-16 scale, the per-16
/// minimums through a second MMA; IQ2_XS / IQ2_S / IQ1_M with their per-16 scales through two
/// k16 MMAs a sub-block, as the raw Q6_K kernel's; the MLX affine MA2..MA8: the code — MA8's
/// less 128, its bias b + 128 s —, each 32-weight half a sub-block and the bias through the
/// activation sums, as Q4_1's minimum) is an exact int8.
pub fn raw_w8a8_fmt(kind: CudaPackedKind) -> Option<i32> {
    match kind {
        CudaPackedKind::Q4_0
        | CudaPackedKind::Q4_1
        | CudaPackedKind::Q5_0
        | CudaPackedKind::Q5_1
        | CudaPackedKind::Iq4_Nl
        | CudaPackedKind::Iq4_Xs
        | CudaPackedKind::Q3_K
        | CudaPackedKind::Q2_K
        | CudaPackedKind::Iq3_S
        | CudaPackedKind::Iq3_Xxs
        | CudaPackedKind::Iq2_Xxs
        | CudaPackedKind::Iq2_Xs
        | CudaPackedKind::Iq2_S
        | CudaPackedKind::Iq1_S
        | CudaPackedKind::Iq1_M
        | CudaPackedKind::Mxfp4Ggml
        | CudaPackedKind::Ma2
        | CudaPackedKind::Ma3
        | CudaPackedKind::Ma4
        | CudaPackedKind::Ma5
        | CudaPackedKind::Ma6
        | CudaPackedKind::Ma8 => gen_mmvq_fmt(kind),
        _ => None,
    }
}

/// Prefill GEMM for Q8_0 / Q5_0 / Q4_0 / IQ4_NL / type-39 MXFP4 matrices whose K is a multiple
/// of 128 but not of 256 (the raw-block GEMMs walk K in 256-weight steps): int8 tensor cores
/// straight off the GGUF blocks, no repacked copy. These are the rows a K-quant GGUF cannot
/// store as super-blocks — Gemma 3 1B's d_model 1152, Qwen2.5-0.5B's 896 — and every such row
/// of a Q4_0 / IQ4_NL / MXFP4 GGUF (Gemma 3 1B QAT Q4_0). W8A8, LOSSY — gated with the raw formats
/// (`gemm:raw_w8a8_tc`). `Ok(false)` = not handled (another kind or K, pre-sm_80,
/// `RUSTLLAMA_GEMM_RAW=0`): nothing launched.
///
/// # Safety
/// `w` / `x` / `out` are device pointers of `m * k` weights, `n * k` and `n * m` floats on
/// this stream's device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_legacy_w8a8_dense(
    stream: &CudaStream,
    kind: CudaPackedKind,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<bool, CudaError> {
    let fmt = match kind {
        CudaPackedKind::Q8_0 => 0,
        CudaPackedKind::Q5_0 => 1,
        CudaPackedKind::Q4_0 => 2,
        CudaPackedKind::Iq4_Nl => 3,
        CudaPackedKind::Mxfp4Ggml => 4,
        _ => return Ok(false),
    };
    if k % 256 == 0 || k % 128 != 0 {
        return Ok(false);
    }
    match rsl_cuda_gemm_legacy_w8a8_dense(
        stream.raw(),
        fmt,
        w,
        x,
        out,
        m as c_int,
        k as c_int,
        n as c_int,
    ) {
        0 => Ok(true),
        1 => Ok(false),
        rc => Err(CudaError::Kernel(rc)),
    }
}

/// Prefill GEMM for Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / Q3_K / IQ3_S / Q2_K weights: int8
/// tensor cores
/// straight off the GGUF blocks, each kernel decoding them into its int8 slab as it stages (no repacked
/// copy of the weight). The register-direct kernel up to 48 tokens, the warp-specialized
/// one past that. W8A8, LOSSY — gated by the `gemm:raw_w8a8_tc` verdict. `Ok(false)` = not
/// handled (another kind, pre-sm_80, K % 256 != 0 — Q3_K / IQ3_S: % 512; the 32-weight formats
/// take K % 128 past the register-direct batches —, `RUSTLLAMA_GEMM_RAW=0`): nothing
/// launched, run the batched matvec.
///
/// SAFETY: `w` is a live device copy of the `[m, k]` weight, `x` `[n, k]` and `out`
/// `[n, m]` live device buffers on `stream`.
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn gemm_raw_w8a8(
    stream: &CudaStream,
    kind: CudaPackedKind,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<bool, CudaError> {
    let Some(fmt) = raw_w8a8_fmt(kind) else {
        return Ok(false);
    };
    match rsl_cuda_gemm_raw_w8a8(
        stream.raw(),
        fmt as c_int,
        w,
        x,
        out,
        m as c_int,
        k as c_int,
        n as c_int,
    ) {
        0 => Ok(true),
        1 => Ok(false),
        rc => Err(CudaError::Kernel(rc)),
    }
}

/// The FFN's gate + up + SwiGLU for raw-block weights ([`raw_w8a8_fmt`]; gate and up of one
/// kind and row count `m`) in ONE warp-specialized launch: `act` (`[n, m]`) = silu(x Wg^T) *
/// (x Wu^T), the gate projection never written; under a quantization hold
/// ([`gemm_quant_hold`]) the product's int8 quantization for the down projection comes out of
/// the same epilogue. Bit-identical to [`gemm_raw_w8a8`] for gate and for up (whole tiles)
/// then [`silu_mul_f32`]. `Ok(false)` = not handled (a short batch — the register-direct
/// kernel's —, another kind, `RUSTLLAMA_GEMM_RAW_SWIGLU=0`, ...): nothing launched.
///
/// SAFETY: `wg` / `wu` are live device copies of the `[m, k]` weights, `x` `[n, k]` and `act`
/// `[n, m]` live device buffers on `stream`.
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn gemm_raw_swiglu(
    stream: &CudaStream,
    kind: CudaPackedKind,
    wg: *const c_void,
    wu: *const c_void,
    x: *const f32,
    act: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<bool, CudaError> {
    let Some(fmt) = raw_w8a8_fmt(kind) else {
        return Ok(false);
    };
    match rsl_cuda_gemm_raw_swiglu(
        stream.raw(),
        fmt as c_int,
        wg,
        wu,
        x,
        act,
        m as c_int,
        k as c_int,
        n as c_int,
    ) {
        0 => Ok(true),
        1 => Ok(false),
        rc => Err(CudaError::Kernel(rc)),
    }
}

/// Arm (`true`) or drop an activation-quant hold on `stream` (the prefill block's
/// `QuantHold`, for the parity probes): while armed, int8 GEMMs over the same input pointer
/// and size quantize it once, and a SwiGLU launch leaves its product quantized for the next.
/// The caller must not rewrite a held input, and must drop the hold.
pub fn gemm_quant_hold(stream: &CudaStream, on: bool) {
    // SAFETY: only sets the stream's hold state.
    unsafe { rsl_cuda_q4k_quant_hold(stream.raw(), on as c_int) };
}

/// Offer the SwiGLU epilogue — store `silu(gate) * up` — to the next batched GEMM on
/// `stream` (the prefill block arms it around its `up` projection); see
/// [`gemm_take_silu_done`].
///
/// SAFETY: `gate` is a live device buffer the size of that GEMM's output.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn gemm_arm_silu_gate(stream: &CudaStream, gate: *const f32) {
    rsl_cuda_gemm_arm_silu_gate(stream.raw(), gate);
}

/// Whether the GEMM since [`gemm_arm_silu_gate`] applied the epilogue (its output is then
/// `silu(gate) * up`, else plain `up`). Always disarms.
pub fn gemm_take_silu_done(stream: &CudaStream) -> bool {
    // SAFETY: only reads and clears the stream's epilogue state.
    unsafe { rsl_cuda_gemm_take_silu_done(stream.raw()) != 0 }
}

/// [`gemm_q4_k_group`] over Q5_K matrices (bit-identical to separate
/// [`gemm_q5_k_w8a8_tc`] calls, + `silu_mul_f32` for `swiglu`). `Ok(false)` = declined.
///
/// SAFETY: as [`gemm_q4_k_group`].
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn gemm_q5_k_group(
    stream: &CudaStream,
    ws: &[*const c_void],
    outs: &[*mut f32],
    ms: &[usize],
    x: *const f32,
    k: usize,
    n: usize,
    swiglu: bool,
) -> Result<bool, CudaError> {
    gemm_kq_group(true, stream, ws, outs, ms, x, k, n, swiglu)
}

/// Several Q4_K matrices over one input `x` (`[n, k]`) in one launch (see
/// `rsl_cuda_gemm_q4_k_group`): `swiglu == false` writes each `x · W_i^T` to `outs[i]`
/// (`[n, ms[i]]`); `swiglu == true` takes (gate, up) and writes `silu(x·Wg^T) * (x·Wu^T)`
/// to `outs[0]`. Bit-identical to separate [`gemm_q4_k_w8a8_tc`] calls (+ `silu_mul_f32`).
/// `Ok(false)` = declined (this batch would not take the grouped kernel; nothing was
/// done — run the matrices one by one).
///
/// SAFETY: every pointer is a live device buffer on `stream` sized as above; 1..=3
/// matrices (exactly 2 of equal rows for `swiglu`).
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn gemm_q4_k_group(
    stream: &CudaStream,
    ws: &[*const c_void],
    outs: &[*mut f32],
    ms: &[usize],
    x: *const f32,
    k: usize,
    n: usize,
    swiglu: bool,
) -> Result<bool, CudaError> {
    gemm_kq_group(false, stream, ws, outs, ms, x, k, n, swiglu)
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_kq_group(
    q5: bool,
    stream: &CudaStream,
    ws: &[*const c_void],
    outs: &[*mut f32],
    ms: &[usize],
    x: *const f32,
    k: usize,
    n: usize,
    swiglu: bool,
) -> Result<bool, CudaError> {
    let m32: Vec<c_int> = ms.iter().map(|&m| m as c_int).collect();
    if ws.len() != outs.len() || ws.len() != ms.len() {
        return Err(CudaError::Kernel(-1));
    }
    let f = if q5 {
        rsl_cuda_gemm_q5_k_group
    } else {
        rsl_cuda_gemm_q4_k_group
    };
    let rc = f(
        stream.raw(),
        ws.len() as c_int,
        ws.as_ptr(),
        outs.as_ptr(),
        m32.as_ptr(),
        x,
        k as c_int,
        n as c_int,
        swiglu as c_int,
    );
    match rc {
        0 => Ok(true),
        1 => Ok(false),
        e => Err(CudaError::Kernel(e)),
    }
}

/// Q8_0 W8A8 int8 tensor-core PREFILL GEMM (T3c). Same device-pointer contract as
/// [`gemm_q4_k_w8a8_tc`]; Q8_0 weights are already int8 (symmetric), the kernel
/// quantizes activations to int8 internally. Selected only when the
/// `gemm:q8_0_w8a8_tc` verdict passed. K % 32 == 0. On sm_80+ with K % 256 == 0 the
/// kernels read the 34-byte GGUF blocks themselves (no repacked copy of the weight;
/// `RUSTLLAMA_GEMM_Q80_RAW=0` builds and keeps one again); otherwise an int8 repack is
/// cached device-side keyed by `w`.
///
/// SAFETY: `w`/`x`/`out` are device pointers on `stream`'s device sized for the
/// Q8_0 block layout and the given M/K/N.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn gemm_q8_0_w8a8_tc(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), CudaError> {
    let rc =
        rsl_cuda_gemm_q8_0_w8a8_tc(stream.raw(), w, x, out, m as c_int, k as c_int, n as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Q6_K int8 tensor-core prefill GEMM (its tensors are ffn_down + attn_v in Q4_K_M; on
/// the re-streaming batched matvec they were ~87% of prefill per ncu). On sm_80+ with
/// K % 512 == 0 the kernels read the Q6_K blocks themselves — int8 q - 32, each
/// sub-block two k16 MMAs combined with its per-16 scales: exact Q6_K, no copy of the
/// weight (`RUSTLLAMA_GEMM_Q6K_RAW=0`: the repack below). Otherwise a one-time Q6_K ->
/// Q8_0 re-quantization (near-lossless) cached device-side keyed by `w` feeds the Q8_0
/// int8 kernels. Same device-pointer contract as [`gemm_q8_0_w8a8_tc`]. K % 256 == 0.
///
/// SAFETY: `w`/`x`/`out` are device pointers on `stream`'s device sized for the Q6_K
/// block layout and the given M/K/N.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn gemm_q6_k_via_q8_0(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), CudaError> {
    let rc =
        rsl_cuda_gemm_q6_k_via_q8_0(stream.raw(), w, x, out, m as c_int, k as c_int, n as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// W4A8 Q4_K DECODE matvec (single row): int8-activation dot, the lossy +
/// perf-gated decode twin of [`gemm_q4_k_w8a8_tc`]. `out` = [M], `x` = [K], `w`
/// = Q4_K packed [M,K].
///
/// # Safety
/// `w`/`x`/`out` are device pointers on `stream`'s device sized for (M,K)/K/M;
/// `K % 256 == 0`. The wrapper quantizes `x` to int8 internally + synchronizes.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn matvec_q4_k_w4a8(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_matvec_q4_k_w4a8(stream.raw(), w, x, out, m as c_int, k as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Aligned Q8_0 DECODE matvec over the cached repack (lookup-only). Reuses the
/// per-stream Q8_0 repack the prefill GEMM builds (keyed by the SAME weight device
/// ptr) so the decode's coalesced weight reads are 32-ALIGNED instead of straddling
/// the 34-byte block boundary. Returns `Err` when the repack isn't cached (caller
/// falls back to the byte-packed [`matvec_q8_0_packed_f32`]). Bit-equal math.
///
/// # Safety
/// `w`/`x`/`out` are device pointers on `stream`'s device sized for (M,K)/K/M;
/// `K % 32 == 0`.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn matvec_q8_0_repacked(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_matvec_q8_0_repacked(stream.raw(), w, x, out, m as c_int, k as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Whether the aligned repacked Q8_0 DECODE matvec is enabled (A/B lever
/// `RUSTLLAMA_Q8_REPACK_DECODE=1`). Default OFF → the byte-packed matvec runs
/// (byte-identical to today). Lookup-only + fail-closed, so even ON it only
/// engages where the prefill already built the repack.
fn q8_repack_decode_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Default ON: the on-device A/B measured a consistent ~+10% decode and it is
    // bit-equal + lookup-only + fallback-safe (no repack cached ⇒ byte-packed
    // matvec). RUSTLLAMA_Q8_REPACK_DECODE=0 disables it for an A/B.
    *EN.get_or_init(|| {
        std::env::var("RUSTLLAMA_Q8_REPACK_DECODE")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Whether the device-resident DECODE block fuses the dense FFN gate+up into one
/// matvec launch (`RUSTLLAMA_DECODE_FUSED_GATE_UP=1`). Default OFF → the two
/// separate `matvec_packed_dev_io` calls run (byte-identical to today). The fused
/// kernel is BIT-EXACT to the two calls (same per-format row_dot), so this is a
/// pure perf A/B lever: one launch + activation read once vs two.
///
/// MEASURED (RTX PRO 6000 Blackwell MIG 1g.24gb, sm_120): a NET LOSS in
/// production — stays OFF. The eager profiler showed the fused ffn-matvec slice
/// DROP (87.5→69.3 us) because the eager path pays per-kernel launch overhead that
/// collapsing 2 launches→1 saves. But production runs the per-layer CUDA GRAPH
/// (launches already eliminated), and there the fused kernel is INTRINSICALLY
/// slower than two back-to-back matvecs (the combined 2M-output launch has worse
/// occupancy/access than two overlapping M-output launches): graph decode
/// regressed 199.9→182.8 tok/s (-8.5%). So decode matvec is kernel-EXECUTION-bound
/// (the n=1 memory-access pattern), not launch/fusion-bound; fusion repackages the
/// row_dot without improving it and the repackaging hurts. Kept in-tree (bit-exact,
/// env-gated off) for a non-MIG ncu box where the fused kernel could be retuned to
/// win; the same wall applies to qkv fusion (not built). Same launch-overhead-vs-
/// real-kernel-time trap as the whole-step graph + the 128x128 GEMM tile.
/// A/B override for the Q4_K W4A8 (int8-activation, LOSSY) decode matvecs:
/// `RUSTLLAMA_Q4K_W4A8=0` forces the lossless f32 MMVQ, `=1` forces W4A8; unset ⇒
/// the on-device `matvec:q4_k_w4a8` verdict decides (fail-closed).
fn q4k_w4a8_override() -> Option<bool> {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("RUSTLLAMA_Q4K_W4A8").as_deref() {
        Ok("0") => Some(false),
        Ok("1") => Some(true),
        _ => None,
    })
}

fn decode_fused_gate_up_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var("RUSTLLAMA_DECODE_FUSED_GATE_UP")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

/// Whether the device-resident DECODE block fuses the Qwen3 qk-head-norm + RoPE
/// into one kernel per tensor. Default ON (`RUSTLLAMA_DECODE_FUSE_QKNORM_ROPE=0`
/// disables for an A/B). The fused kernel is BIT-EXACT to the separate qk-norm +
/// rope (same reduction + rotation), so there is NO correctness risk, and it is a
/// confirmed structural win — 4 latency-bound 1-row glue kernels → 2. Pod-validated
/// on the production GRAPH (Qwen3-0.6B-Q8_0, sm_120 MIG): decode 196.9→208.5 tok/s
/// (+5.9%). Fewer kernels is strictly better for these latency-bound ops on any GPU
/// / any qk-norm model, so it defaults on (like `q8_repack_decode`). Only engages
/// when both q/k are normed (Qwen3); other models keep the separate rope path.
fn decode_fuse_qknorm_rope_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var("RUSTLLAMA_DECODE_FUSE_QKNORM_ROPE")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Whether the decode graph paths fold the K scatter into the fused K norm-rope kernel
/// (write the post-RoPE K straight to the f16 KV mirror, dropping the separate K scatter
/// kernel). Default on; `RUSTLLAMA_DECODE_FUSE_KSCATTER=0` for the A/B. Only engages on
/// the f16-mirror graph decode paths; bit-exact (the mirror gets f16(rotated K), exactly
/// what the separate scatter wrote).
fn decode_fuse_qkv_post_enabled() -> bool {
    // `RUSTLLAMA_DECODE_FUSE_QKV_POST=0`: the decode step's q / k norm-RoPE and the V
    // scatter as three launches again (default: one, `qkv_norm_rope_scatter_dpos`).
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var("RUSTLLAMA_DECODE_FUSE_QKV_POST")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

fn decode_fuse_kscatter_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var("RUSTLLAMA_DECODE_FUSE_KSCATTER")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Whether the decode block folds the FFN final residual-add INTO the down matvec
/// (`hidden += W_down·act`, Q8_0 repacked path), deleting the separate `add_f32`
/// glue kernel. Default ON (`RUSTLLAMA_DECODE_FUSE_FINAL_ADD=0` disables). Bit-exact
/// + a confirmed (if small) structural win — pod production-GRAPH A/B: decode
/// 190.6→192.6 tok/s (+1.0%, OFF/ON ranges non-overlapping). Falls back to the
/// matvec + separate add when not Q8_0 / no repack cached.
fn decode_fuse_final_add_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var("RUSTLLAMA_DECODE_FUSE_FINAL_ADD")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Arm the decode-block TRUE breakdown ONCE (`RUSTLLAMA_DECODE_BLOCK_DIAG=1`):
/// returns true on the FIRST eager decode-block call only, so that call records
/// cudaEvents at its section boundaries (start / pre-attn / attn / post-attn /
/// xfer) → the real per-section GPU time with launch overhead EXCLUDED, vs the
/// sync-distorted `DB_*` eager profiler (which measures CPU launch + GPU). Combined
/// with the matvec-diag matvec time, this splits the non-matvec decode cost (glue
/// vs attn vs xfer) truly — the "which glue to fuse" question.
fn decode_block_diag_arm() -> bool {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static DONE: AtomicBool = AtomicBool::new(false);
    static CALLS: AtomicU32 = AtomicU32::new(0);
    let en = *ENABLED.get_or_init(|| {
        std::env::var("RUSTLLAMA_DECODE_BLOCK_DIAG")
            .map(|v| v == "1")
            .unwrap_or(false)
    });
    if !en {
        return false;
    }
    // Skip a WARMUP window (first ~64 block calls ≈ 2+ decode tokens' worth of
    // layers) so the armed block measures STEADY-STATE kernel time — NOT the cold
    // first call, where one-time weight H2D uploads + JIT and (if co-run) the
    // matvec-diag's 128 MB self-timing land in the pre-attn interval and dwarf the
    // kernels. By call 64 those are done. Then the first eligible call arms once.
    if CALLS.fetch_add(1, Ordering::Relaxed) < 64 {
        return false;
    }
    DONE.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
}

/// Single-row Q8_0 W8A8 int-dot DECODE matvec (int8 activations, LOSSY) — the
/// MMVQ-style decode analog of [`matvec_q4_k_w4a8`] for Q8_0 (symmetric: no
/// min term). `out` = [M], `x` = [K], `w` = Q8_0 packed [M,K].
///
/// # Safety
/// `w`/`x`/`out` are device pointers on `stream`'s device sized for (M,K)/K/M;
/// `K % 32 == 0`. The wrapper quantizes `x` to int8 internally + synchronizes.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn matvec_q8_0_w8a8(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_matvec_q8_0_w8a8(stream.raw(), w, x, out, m as c_int, k as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Single-row Q4_0 W8A8 int-dot DECODE matvec (int8 activations, LOSSY; T3b).
/// Symmetric (weight = nibble-8). `K % 32 == 0`.
///
/// # Safety
/// Device pointers on `stream`'s device sized for (M,K)/K/M; wrapper quantizes +
/// synchronizes.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn matvec_q4_0_w8a8(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_matvec_q4_0_w8a8(stream.raw(), w, x, out, m as c_int, k as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Single-row Q5_0 W8A8 int-dot DECODE matvec (int8 activations, LOSSY; T3b).
/// Symmetric (weight = (nibble|5th_bit<<4)-16). `K % 32 == 0`.
///
/// # Safety
/// Device pointers on `stream`'s device sized for (M,K)/K/M; wrapper quantizes +
/// synchronizes.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn matvec_q5_0_w8a8(
    stream: &CudaStream,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_matvec_q5_0_w8a8(stream.raw(), w, x, out, m as c_int, k as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}
cuda_packed_matvec!(
    matvec_q6_k_packed_f32,
    matvec_q6_k_packed_f32_batched,
    rsl_cuda_matvec_q6_k_packed_f32,
    rsl_cuda_matvec_q6_k_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_q5_k_packed_f32,
    matvec_q5_k_packed_f32_batched,
    rsl_cuda_matvec_q5_k_packed_f32,
    rsl_cuda_matvec_q5_k_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_q2_k_packed_f32,
    matvec_q2_k_packed_f32_batched,
    rsl_cuda_matvec_q2_k_packed_f32,
    rsl_cuda_matvec_q2_k_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_q8_k_packed_f32,
    matvec_q8_k_packed_f32_batched,
    rsl_cuda_matvec_q8_k_packed_f32,
    rsl_cuda_matvec_q8_k_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_q4_0_packed_f32,
    matvec_q4_0_packed_f32_batched,
    rsl_cuda_matvec_q4_0_packed_f32,
    rsl_cuda_matvec_q4_0_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_q5_0_packed_f32,
    matvec_q5_0_packed_f32_batched,
    rsl_cuda_matvec_q5_0_packed_f32,
    rsl_cuda_matvec_q5_0_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_q4_1_packed_f32,
    matvec_q4_1_packed_f32_batched,
    rsl_cuda_matvec_q4_1_packed_f32,
    rsl_cuda_matvec_q4_1_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_q5_1_packed_f32,
    matvec_q5_1_packed_f32_batched,
    rsl_cuda_matvec_q5_1_packed_f32,
    rsl_cuda_matvec_q5_1_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_iq4_nl_packed_f32,
    matvec_iq4_nl_packed_f32_batched,
    rsl_cuda_matvec_iq4_nl_packed_f32,
    rsl_cuda_matvec_iq4_nl_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_iq4_xs_packed_f32,
    matvec_iq4_xs_packed_f32_batched,
    rsl_cuda_matvec_iq4_xs_packed_f32,
    rsl_cuda_matvec_iq4_xs_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_iq2_xxs_packed_f32,
    matvec_iq2_xxs_packed_f32_batched,
    rsl_cuda_matvec_iq2_xxs_packed_f32,
    rsl_cuda_matvec_iq2_xxs_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_iq2_xs_packed_f32,
    matvec_iq2_xs_packed_f32_batched,
    rsl_cuda_matvec_iq2_xs_packed_f32,
    rsl_cuda_matvec_iq2_xs_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_iq2_s_packed_f32,
    matvec_iq2_s_packed_f32_batched,
    rsl_cuda_matvec_iq2_s_packed_f32,
    rsl_cuda_matvec_iq2_s_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_iq3_xxs_packed_f32,
    matvec_iq3_xxs_packed_f32_batched,
    rsl_cuda_matvec_iq3_xxs_packed_f32,
    rsl_cuda_matvec_iq3_xxs_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_iq3_s_packed_f32,
    matvec_iq3_s_packed_f32_batched,
    rsl_cuda_matvec_iq3_s_packed_f32,
    rsl_cuda_matvec_iq3_s_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_iq1_s_packed_f32,
    matvec_iq1_s_packed_f32_batched,
    rsl_cuda_matvec_iq1_s_packed_f32,
    rsl_cuda_matvec_iq1_s_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_iq1_m_packed_f32,
    matvec_iq1_m_packed_f32_batched,
    rsl_cuda_matvec_iq1_m_packed_f32,
    rsl_cuda_matvec_iq1_m_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_nvfp4_packed_f32,
    matvec_nvfp4_packed_f32_batched,
    rsl_cuda_matvec_nvfp4_packed_f32,
    rsl_cuda_matvec_nvfp4_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_nvfp4g_packed_f32,
    matvec_nvfp4g_packed_f32_batched,
    rsl_cuda_matvec_nvfp4g_packed_f32,
    rsl_cuda_matvec_nvfp4g_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_mxfp4g_packed_f32,
    matvec_mxfp4g_packed_f32_batched,
    rsl_cuda_matvec_mxfp4g_packed_f32,
    rsl_cuda_matvec_mxfp4g_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_ma2_packed_f32,
    matvec_ma2_packed_f32_batched,
    rsl_cuda_matvec_ma2_packed_f32,
    rsl_cuda_matvec_ma2_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_ma3_packed_f32,
    matvec_ma3_packed_f32_batched,
    rsl_cuda_matvec_ma3_packed_f32,
    rsl_cuda_matvec_ma3_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_ma4_packed_f32,
    matvec_ma4_packed_f32_batched,
    rsl_cuda_matvec_ma4_packed_f32,
    rsl_cuda_matvec_ma4_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_ma5_packed_f32,
    matvec_ma5_packed_f32_batched,
    rsl_cuda_matvec_ma5_packed_f32,
    rsl_cuda_matvec_ma5_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_ma6_packed_f32,
    matvec_ma6_packed_f32_batched,
    rsl_cuda_matvec_ma6_packed_f32,
    rsl_cuda_matvec_ma6_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_ma8_packed_f32,
    matvec_ma8_packed_f32_batched,
    rsl_cuda_matvec_ma8_packed_f32,
    rsl_cuda_matvec_ma8_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_mxfp4_packed_f32,
    matvec_mxfp4_packed_f32_batched,
    rsl_cuda_matvec_mxfp4_packed_f32,
    rsl_cuda_matvec_mxfp4_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_mxfp6_packed_f32,
    matvec_mxfp6_packed_f32_batched,
    rsl_cuda_matvec_mxfp6_packed_f32,
    rsl_cuda_matvec_mxfp6_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_mxfp8_packed_f32,
    matvec_mxfp8_packed_f32_batched,
    rsl_cuda_matvec_mxfp8_packed_f32,
    rsl_cuda_matvec_mxfp8_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_q3_k_packed_f32,
    matvec_q3_k_packed_f32_batched,
    rsl_cuda_matvec_q3_k_packed_f32,
    rsl_cuda_matvec_q3_k_packed_f32_batched
);
cuda_packed_matvec!(
    matvec_pq2_0_packed_f32,
    matvec_pq2_0_packed_f32_batched,
    rsl_cuda_matvec_pq2_0_packed_f32,
    rsl_cuda_matvec_pq2_0_packed_f32_batched
);

// ============================================================
// Forward-pass primitive wrappers (device pointers, f32)
// ============================================================

/// Fused add-residual + RMSNorm: `hidden += branch` (in place), then
/// `y_norm = rmsnorm(hidden_row) * w`. Rows of length `d`.
///
/// SAFETY: all pointers are device pointers on `stream`'s device;
/// `hidden`/`y_norm` are `n_rows*d`, `branch` is `n_rows*d`, `w` is `d`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn add_rmsnorm_f32(
    stream: &CudaStream,
    hidden: *mut f32,
    branch: *const f32,
    w: *const f32,
    y_norm: *mut f32,
    n_rows: usize,
    d: usize,
    eps: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_add_rmsnorm_f32(
        stream.raw(),
        hidden,
        branch,
        w,
        y_norm,
        n_rows as c_int,
        d as c_int,
        eps,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// A sandwich norm's block end (Gemma 2 / 3, GLM-4): `branch = rmsnorm(branch) * pw`,
/// `hidden += branch`, `y = rmsnorm(hidden) * nw` — one launch where it was
/// `rmsnorm_dev_f32` + `add_rmsnorm_f32`, the same bits (`RUSTLLAMA_NORM_SANDWICH=0`: the
/// two launches). In the fused form `branch` is only read; `y` may be `branch`.
///
/// SAFETY: device pointers on `stream`'s device; `hidden` / `branch` / `y` `n_rows*d`,
/// `pw` / `nw` `d`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn norm_add_rmsnorm_f32(
    stream: &CudaStream,
    hidden: *mut f32,
    branch: *mut f32,
    pw: *const f32,
    nw: *const f32,
    y: *mut f32,
    n_rows: usize,
    d: usize,
    eps: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_norm_add_rmsnorm_f32(
        stream.raw(),
        hidden,
        branch,
        pw,
        nw,
        y,
        n_rows as c_int,
        d as c_int,
        eps,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// RoPE in place over `qk` = [n_heads, head_dim] with precomputed
/// `inv_freq` = [head_dim/2], at absolute position `pos`.
///
/// SAFETY: `qk` and `inv_freq` are device pointers; `head_dim` even.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn rope_f32(
    stream: &CudaStream,
    qk: *mut f32,
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: *const f32,
    // Rotate INTERLEAVED pairs (2j, 2j + 1) — a llama-family GGUF's q / k rows as
    // stored — instead of half-split (j, j + head_dim / 2).
    il: bool,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_rope_f32(
        stream.raw(),
        qk,
        n_heads as c_int,
        head_dim as c_int,
        pos as c_int,
        inv_freq,
        il as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Batched RoPE for the device-resident PREFILL block: rotate `n_rows` rows of
/// `qk` = [n_rows, n_heads, head_dim], each row `r` at absolute position
/// `base_pos + r`. Matches [`rope_f32`] numerics at `n_rows == 1`.
///
/// SAFETY: `qk` (≥ `n_rows*n_heads*head_dim`) + `inv_freq` (≥ `head_dim/2`) are
/// device pointers on `stream`; `head_dim` even.
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn rope_rows_f32(
    stream: &CudaStream,
    qk: *mut f32,
    n_rows: usize,
    n_heads: usize,
    head_dim: usize,
    base_pos: usize,
    inv_freq: *const f32,
    // Rotate INTERLEAVED pairs (2j, 2j + 1) — a llama-family GGUF's q / k rows as
    // stored — instead of half-split (j, j + head_dim / 2).
    il: bool,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_rope_rows_f32(
        stream.raw(),
        qk,
        n_heads as c_int,
        head_dim as c_int,
        base_pos as c_int,
        n_rows as c_int,
        inv_freq,
        il as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// The prefill block's q or k: per-head RMSNorm with the shared weight `norm_w` (skipped
/// when `None`), then batched RoPE with row `r` at position `base_pos + r` — one pass over
/// the buffer where the kernel has a fused form (head_dim 128), else the two kernels
/// ([`qk_head_norm_f32`], [`rope_rows_f32`]) in that order. Same values either way.
///
/// # Safety
/// `qk` is a device buffer of `n_rows * n_heads * head_dim` floats; `norm_w` (`head_dim`)
/// and `inv_freq` (`head_dim / 2`) are device pointers.
#[allow(clippy::too_many_arguments)]
pub unsafe fn qk_norm_rope_rows_f32(
    stream: &CudaStream,
    qk: *mut f32,
    norm_w: Option<*const f32>,
    n_rows: usize,
    n_heads: usize,
    head_dim: usize,
    base_pos: usize,
    inv_freq: *const f32,
    eps: f32,
    // Rotate INTERLEAVED pairs (2j, 2j + 1) — a llama-family GGUF's q / k rows as
    // stored — instead of half-split (j, j + head_dim / 2).
    il: bool,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_qk_norm_rope_rows_f32(
        stream.raw(),
        qk,
        norm_w.unwrap_or(std::ptr::null()),
        n_heads as c_int,
        head_dim as c_int,
        base_pos as c_int,
        n_rows as c_int,
        inv_freq,
        eps,
        il as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Scatter `n_new` post-RoPE K/V rows (token-major `[n_new, n_kv_heads,
/// head_dim]`) into the head-major KV mirror `[n_kv_heads, max_ctx, head_dim]`
/// at column `col_base` (`mirror[h, col_base+i, :] = src[i, h, :]`). The
/// device-resident PREFILL analogue of the decode block's per-column d2d write.
///
/// SAFETY: `mirror` (≥ `n_kv_heads*max_ctx*head_dim`) + `src` (≥
/// `n_new*n_kv_heads*head_dim`) are device pointers on `stream`; `col_base +
/// n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn kv_scatter_rows_f32(
    stream: &CudaStream,
    mirror: *mut f32,
    src: *const f32,
    n_new: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    col_base: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_kv_scatter_rows_f32(
        stream.raw(),
        mirror,
        src,
        n_new as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        col_base as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// f16 twin of [`kv_scatter_rows_f32`] (whole-mirror f16 KV): scatter `n_new`
/// post-RoPE f32 rows into the head-major f16 KV mirror at `col_base`, converting
/// to f16 on store. `mirror` is a `*mut u16` (≈ `__half`) device pointer.
///
/// SAFETY: `mirror`/`src` are device pointers on `stream`; `mirror` sized for the
/// f16 mirror (`n_kv_heads*max_ctx*head_dim` halves), `src` ≥ `n_new*n_kv_heads*head_dim` f32.
pub unsafe fn kv_scatter_rows_f16(
    stream: &CudaStream,
    mirror: *mut u16,
    src: *const f32,
    n_new: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    col_base: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_kv_scatter_rows_f16(
        stream.raw(),
        mirror,
        src,
        n_new as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        col_base as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// The prefill block's whole step from the q/k/v projections to attention in one launch:
/// q and k per-head RMSNorm (each skipped when its weight is `None`) + RoPE at position
/// `base_pos + row`, q left in place, and k / v written into the head-major KV mirror
/// (`km` / `vm`, f16 when `mirror_f16`) at column `base_pos + row` and — when `ks` / `vs`
/// are non-null — into the chunk staging (pitch `n_new`, column 0; f16 when `stage_f16`).
/// The same values as [`add_bias_rows_f32`] per bias, [`qk_norm_rope_rows_f32`] twice then
/// [`kv_scatter_rows_f16`] / [`kv_scatter_rows_f32`] four times. `Ok(false)`: no fused form
/// here (head_dim other than 128, an unaligned buffer, `RUSTLLAMA_PREFILL_QKV_POST=0`),
/// nothing launched — run those. `bias`: the q / k / v projection biases (device, one value
/// per output column), added to each row as it is loaded.
///
/// # Safety
/// Device pointers on `stream`: `q` (`n_new * n_heads * head_dim` f32), `k` / `v`
/// (`n_new * n_kv_heads * head_dim`), the norms (`head_dim`), `inv_freq` (`head_dim / 2`),
/// the mirrors sized for `max_ctx` columns, the staging for `n_new`;
/// `base_pos + n_new <= max_ctx`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn qkv_post_f32(
    stream: &CudaStream,
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    q_norm: Option<*const f32>,
    k_norm: Option<*const f32>,
    bias: Option<(*const f32, *const f32, *const f32)>,
    inv_freq: *const f32,
    km: *mut c_void,
    vm: *mut c_void,
    mirror_f16: bool,
    ks: *mut c_void,
    vs: *mut c_void,
    stage_f16: bool,
    n_new: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    base_pos: usize,
    eps: f32,
    // Rotate INTERLEAVED pairs (2j, 2j + 1) — a llama-family GGUF's q / k rows as
    // stored — instead of half-split (j, j + head_dim / 2).
    il: bool,
) -> Result<bool, CudaError> {
    let nul = std::ptr::null();
    let (qb, kb, vb) = bias.unwrap_or((nul, nul, nul));
    let rc = rsl_cuda_qkv_post_f32(
        stream.raw(),
        q,
        k,
        v,
        q_norm.unwrap_or(nul),
        k_norm.unwrap_or(nul),
        qb,
        kb,
        vb,
        inv_freq,
        km,
        vm,
        mirror_f16 as c_int,
        ks,
        vs,
        stage_f16 as c_int,
        n_new as c_int,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        base_pos as c_int,
        eps,
        il as c_int,
    );
    match rc {
        0 => Ok(true),
        1 => Ok(false),
        _ => Err(CudaError::Kernel(rc)),
    }
}

/// Q8_0 twin of [`kv_scatter_rows_f32`]: store `n_rows` post-RoPE K/V rows into the
/// Q8_0 mirror as int8 codes + one f32 absmax scale per row. `d_pos` selects the
/// destination positions (null ⇒ contiguous from `base`); mirrors sized for the
/// codes+scales layout (`n_kv_heads*max_ctx*head_dim` codes + `n_kv_heads*max_ctx` f32).
///
/// SAFETY: `km`/`vm` device pointers sized for the Q8_0 mirror; `k`/`v` ≥
/// `n_rows*n_kv_heads*head_dim` f32; `d_pos` (or null) `n_rows` i32 device ptr;
/// `base + n_rows <= max_ctx` on the contiguous path.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_q8_store_rows(
    stream: &CudaStream,
    km: *mut c_void,
    vm: *mut c_void,
    k: *const f32,
    v: *const f32,
    n_rows: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    base: usize,
    d_pos: *const c_int,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_kv_q8_store_rows(
        stream.raw(),
        km,
        vm,
        k,
        v,
        n_rows as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        base as c_int,
        d_pos,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Fused q/k-RMSNorm + RoPE + Q8_0 store for the d_pos path — the Q8_0 twin of the
/// d_pos mirror write in [`qkv_post_f32`]. `il` rotates interleaved pairs.
///
/// SAFETY: device pointers on `stream`; `q`/`k` `[n_rows, n_heads|n_kv_heads, head_dim]`
/// f32, the norms (`head_dim`), `inv_freq` (`head_dim/2`), mirrors sized for the
/// Q8_0 layout; `d_pos` `n_rows` i32 device ptr.
#[allow(clippy::too_many_arguments)]
pub unsafe fn qkv_post_q8_dpos(
    stream: &CudaStream,
    q: *mut f32,
    k: *mut f32,
    v: *const f32,
    q_norm: *const f32,
    k_norm: *const f32,
    inv_freq: *const f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_pos: *const c_int,
    eps: f32,
    kmirror: *mut c_void,
    vmirror: *mut c_void,
    max_ctx: usize,
    il: bool,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_qkv_post_q8_dpos(
        stream.raw(),
        q,
        k,
        v,
        q_norm,
        k_norm,
        inv_freq,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        d_pos,
        eps,
        kmirror,
        vmirror,
        max_ctx as c_int,
        il as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Decode flash over the Q8_0 mirror: `q`/`out` f32 `[n_heads, head_dim]`, `k`/`v`
/// point into the mirror (codes + scales). Per-row scales ride through the Q·K dot
/// and the P·V weighting. Same semantics as [`flash_attn_decode_f32`].
///
/// SAFETY: all device pointers on `stream`; `d_pos` `kv_len` i32 device ptr;
/// `n_heads % n_kv_heads == 0`; mirrors sized for the Q8_0 layout.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_q8kv(
    stream: &CudaStream,
    q: *const f32,
    k: *const c_void,
    v: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    d_pos: *const c_int,
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_q8kv(
        stream.raw(),
        q,
        k,
        v,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        d_pos,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Prefill flash over the Q8_0 mirror via the f16 tensor-core path: dequant the
/// `[kv_len_base, kv_len_base + n_new)` window into the f16 staging buffer `deq`
/// (≥ `2 * n_kv_heads * kv_len * head_dim * 2` bytes) and run the f16 TC kernel.
/// `rc == -2` ⇒ unsupported shape (caller disarms act_quant), not a hard fault.
///
/// SAFETY: `q`/`out` `[n_new, n_heads, head_dim]` f32; `k`/`v` into the Q8_0 mirror;
/// `deq` a device f16 staging buffer of `deq_bytes`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_q8kv_tc(
    stream: &CudaStream,
    q: *const f32,
    k: *const c_void,
    v: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    window: i32,
    softcap: f32,
    deq: *mut c_void,
    deq_bytes: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_prefill_q8kv_tc(
        stream.raw(),
        q,
        k,
        v,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len_base as c_int,
        n_new as c_int,
        window as c_int,
        softcap,
        deq,
        deq_bytes,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// `x[r][c] += bias[c]` over `n` rows of width `d` (device pointers on `stream`).
///
/// # Safety
/// `x` holds `n * d` f32 and `bias` `d`, both device memory on `stream`.
pub unsafe fn add_bias_rows_f32(
    stream: &CudaStream,
    x: *mut f32,
    bias: *const f32,
    n: usize,
    d: usize,
) -> Result<(), CudaError> {
    match rsl_cuda_add_bias_rows(stream.raw(), x, bias, n as c_int, d as c_int) {
        0 => Ok(()),
        rc => Err(CudaError::Kernel(rc)),
    }
}

/// BERT's bidirectional attention: `out[n][heads * head_dim]` = softmax(q k^T / sqrt(head_dim))
/// v per head over every key, q / k / v as the projections wrote them, each plus its bias
/// where one is given (null = none). head_dim 32 or 64 (else `Err`, nothing launched).
///
/// # Safety
/// q / k / v / out hold `n * heads * head_dim` f32 and the biases `heads * head_dim`, all
/// device memory on `stream`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn bert_attn_f32(
    stream: &CudaStream,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    bias: [*const f32; 3],
    out: *mut f32,
    n: usize,
    n_heads: usize,
    head_dim: usize,
) -> Result<(), CudaError> {
    match rsl_cuda_bert_attn_f32(
        stream.raw(),
        q,
        k,
        v,
        bias[0],
        bias[1],
        bias[2],
        out,
        n as c_int,
        n_heads as c_int,
        head_dim as c_int,
    ) {
        0 => Ok(()),
        rc => Err(CudaError::Kernel(rc)),
    }
}

/// `x[r] = LayerNorm(x[r] + (res[r] + rb)) * w + b` over `n` rows of `d` (<= 2048): `res`
/// null for a plain LayerNorm, `rb` (the residual's projection bias) null for none.
///
/// # Safety
/// x / res hold `n * d` f32, rb / w / b `d`, all device memory on `stream`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn add_layernorm_rows_f32(
    stream: &CudaStream,
    x: *mut f32,
    res: *const f32,
    rb: *const f32,
    w: *const f32,
    b: *const f32,
    n: usize,
    d: usize,
    eps: f32,
) -> Result<(), CudaError> {
    match rsl_cuda_add_layernorm_rows(stream.raw(), x, res, rb, w, b, n as c_int, d as c_int, eps) {
        0 => Ok(()),
        rc => Err(CudaError::Kernel(rc)),
    }
}

/// `x[r, c] = gelu_tanh(x[r, c] + bias[c])` over `n` rows of `d` (`bias` null: none).
///
/// # Safety
/// x holds `n * d` f32 and bias `d`, device memory on `stream`.
pub unsafe fn bias_gelu_rows_f32(
    stream: &CudaStream,
    x: *mut f32,
    bias: *const f32,
    n: usize,
    d: usize,
) -> Result<(), CudaError> {
    match rsl_cuda_bias_gelu_rows(stream.raw(), x, bias, n as c_int, d as c_int) {
        0 => Ok(()),
        rc => Err(CudaError::Kernel(rc)),
    }
}

/// Device-resident RMSNorm: `y[r] = rmsnorm(x[r]) * w`, `n_rows` rows of `d`.
///
/// SAFETY: `x`/`w`/`y` are device pointers on `stream` (`x`,`y` ≥ `n_rows*d`;
/// `w` ≥ `d`); the wrapper synchronizes before returning.
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn rmsnorm_dev_f32(
    stream: &CudaStream,
    x: *const f32,
    w: *const f32,
    y: *mut f32,
    n_rows: usize,
    d: usize,
    eps: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_rmsnorm_dev_f32(stream.raw(), x, w, y, n_rows as c_int, d as c_int, eps);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Qwen3 per-head q/k RMSNorm in place: RMSNorm each of `n_heads` rows of
/// `head_dim` in `buf` with the shared weight `w`.
///
/// SAFETY: `buf` (≥ `n_heads*head_dim`) and `w` (≥ `head_dim`) are device
/// pointers on `stream`; the wrapper synchronizes before returning.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn qk_head_norm_f32(
    stream: &CudaStream,
    buf: *mut f32,
    w: *const f32,
    n_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_qk_head_norm_f32(
        stream.raw(),
        buf,
        w,
        n_heads as c_int,
        head_dim as c_int,
        eps,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Fused per-head RMSNorm + RoPE in one launch — bit-exact to [`qk_head_norm_f32`]
/// then [`rope_rows_f32`] (same reduction + rotation math/order). The decode
/// glue-fusion lever (qk-norm + rope were 4 of the ~8 latency-bound 1-row glue
/// kernels the decode-block diag found at ~50% of the layer).
///
/// SAFETY: `buf` is `[n_rows*n_heads*head_dim]` device f32; `w`/`inv_freq` are
/// device f32 (`[head_dim]` / `[head_dim/2]`).
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn qk_norm_rope_f32(
    stream: &CudaStream,
    buf: *mut f32,
    w: *const f32,
    inv_freq: *const f32,
    n_heads: usize,
    head_dim: usize,
    base_pos: usize,
    n_rows: usize,
    eps: f32,
    kmirror: *mut c_void,
    max_ctx: usize,
    // Rotate INTERLEAVED pairs (2j, 2j + 1) — a llama-family GGUF's q / k rows as
    // stored — instead of half-split (j, j + head_dim / 2).
    il: bool,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_qk_norm_rope_f32(
        stream.raw(),
        buf,
        w,
        inv_freq,
        n_heads as c_int,
        head_dim as c_int,
        base_pos as c_int,
        n_rows as c_int,
        eps,
        kmirror,
        max_ctx as c_int,
        il as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Device-pos fused qk-norm + RoPE (the whole-decode-step graph twin of
/// [`qk_norm_rope_f32`]): the absolute position is read from `d_pos[0]`, single row.
///
/// # Safety
/// `buf`/`w`/`inv_freq`/`d_pos` are live device pointers on `stream` sized for a
/// decode row of `(n_heads, head_dim)`; `head_dim` even and ≤ 2048.
/// [`qkv_norm_rope_scatter_dpos`] for a model WITHOUT q / k head norms (Llama, Mistral,
/// Qwen2): [`rope_f32_dpos`] over the q heads, the same over the k heads writing each
/// post-RoPE row into the f16 K mirror at `d_pos[0]`, and the v rows into the f16 V mirror
/// there — the values of those two RoPE and two [`kv_scatter_rows_f16_dpos`] launches.
///
/// # Safety
/// As [`qkv_norm_rope_scatter_dpos`], without the norm weights.
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn qkv_rope_scatter_dpos(
    stream: &CudaStream,
    q: *mut f32,
    k: *mut f32,
    v: *const f32,
    inv_freq: *const f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_pos: *const c_int,
    kmirror: *mut c_void,
    vmirror: *mut c_void,
    max_ctx: usize,
    // Rotate INTERLEAVED pairs (2j, 2j + 1) — a llama-family GGUF's q / k rows as
    // stored — instead of half-split (j, j + head_dim / 2).
    il: bool,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_qkv_rope_scatter_dpos(
        stream.raw(),
        q,
        k,
        v,
        inv_freq,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        d_pos,
        kmirror,
        vmirror,
        max_ctx as c_int,
        il as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// The decode step's q/k/v post-projection step in one launch: [`qk_norm_rope_f32_dpos`]
/// over the q heads, the same over the k heads writing each post-RoPE row into the f16 K
/// mirror at `d_pos[0]`, and the v rows into the f16 V mirror there
/// ([`kv_scatter_rows_f16_dpos`]) — the same values as those three launches.
///
/// # Safety
/// `q`/`k`/`v` hold `(n_heads | n_kv_heads, head_dim)` f32 rows, `qw`/`kw` the head-norm
/// weights, `inv_freq` `head_dim / 2` floats, the mirrors are f16 `[n_kv_heads, max_ctx,
/// head_dim]`; all live device pointers on `stream`.
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn qkv_norm_rope_scatter_dpos(
    stream: &CudaStream,
    q: *mut f32,
    k: *mut f32,
    v: *const f32,
    qw: *const f32,
    kw: *const f32,
    inv_freq: *const f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_pos: *const c_int,
    eps: f32,
    kmirror: *mut c_void,
    vmirror: *mut c_void,
    max_ctx: usize,
    // Rotate INTERLEAVED pairs (2j, 2j + 1) — a llama-family GGUF's q / k rows as
    // stored — instead of half-split (j, j + head_dim / 2).
    il: bool,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_qkv_norm_rope_scatter_dpos(
        stream.raw(),
        q,
        k,
        v,
        qw,
        kw,
        inv_freq,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        d_pos,
        eps,
        kmirror,
        vmirror,
        max_ctx as c_int,
        il as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn qk_norm_rope_f32_dpos(
    stream: &CudaStream,
    buf: *mut f32,
    w: *const f32,
    inv_freq: *const f32,
    n_heads: usize,
    head_dim: usize,
    d_pos: *const c_int,
    eps: f32,
    kmirror: *mut c_void,
    max_ctx: usize,
    // Rotate INTERLEAVED pairs (2j, 2j + 1) — a llama-family GGUF's q / k rows as
    // stored — instead of half-split (j, j + head_dim / 2).
    il: bool,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_qk_norm_rope_f32_dpos(
        stream.raw(),
        buf,
        w,
        inv_freq,
        n_heads as c_int,
        head_dim as c_int,
        d_pos,
        eps,
        kmirror,
        max_ctx as c_int,
        il as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// SwiGLU: `out[i] = silu(x[i]) * y[i]`, `n` elements.
///
/// SAFETY: `x`, `y`, `out` are device pointers of `n` f32.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn silu_mul_f32(
    stream: &CudaStream,
    x: *const f32,
    y: *const f32,
    out: *mut f32,
    n: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_silu_mul_f32(stream.raw(), x, y, out, n as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// [`silu_mul_f32`] for a down projection under the activation-quant hold: the product
/// and its int8 quantization in one pass, registered with the hold so the down GEMM does
/// not quantize it again (same product, same codes). Outside a hold — or where the fused
/// kernel does not apply — exactly [`silu_mul_f32`].
///
/// SAFETY: as [`silu_mul_f32`].
#[allow(clippy::missing_safety_doc)]
pub unsafe fn silu_mul_quant_f32(
    stream: &CudaStream,
    x: *const f32,
    y: *const f32,
    out: *mut f32,
    n: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_silu_mul_quant_f32(stream.raw(), x, y, out, n as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Offer the next RMSNorm or GQA flash-prefill launch on `stream` the producer-side
/// quantization: it also writes the int8 quantization of its output, and the next quant
/// hold armed on the stream adopts it — the GEMMs under that hold (which must read exactly
/// that output) skip their own quantization pass. One-shot (spent by that launch); arm it
/// right before the producer. `RUSTLLAMA_PREQUANT=0` never arms.
///
/// SAFETY: `stream` is a live stream; FFI flag set only.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn arm_act_quant(stream: &CudaStream) {
    rsl_cuda_arm_act_quant(stream.raw());
}

/// Arm (`true`) or end (`false`) the q / k / v K-split hand-off around the prefill block's
/// three projections: each GEMM that splits K leaves its partials for [`qkv_post_f32`],
/// which sums them as it loads each row (or reduces them into the outputs where it has no
/// fused form). Between the end and [`qkv_post_f32`] the three outputs hold NO values;
/// call [`gemm_defer_flush`] on any path that reads them without it.
///
/// SAFETY: `stream` is a live stream; FFI flag set (arming may launch the reduces an
/// abandoned block left).
#[allow(clippy::missing_safety_doc)]
pub unsafe fn gemm_defer_qkv(stream: &CudaStream, on: bool) {
    rsl_cuda_gemm_defer_qkv(stream.raw(), on as c_int);
}

/// Reduce every pending q / k / v hand-off into its output (no-op where none is pending).
///
/// SAFETY: `stream` is a live stream.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn gemm_defer_flush(stream: &CudaStream) -> Result<(), CudaError> {
    let rc = rsl_cuda_gemm_defer_flush(stream.raw());
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// P6-fusions (write-blind mirror): RMSNorm-of-input fused into the following
/// matvec. `y[r,o] = Σ_i (x[r,i]·rms_scale(x_row)·wnorm[i])·wmat[o,i]`, `wmat`
/// `[m,k]` out-major.
///
/// SAFETY: `x` (≥`n_rows*k`), `wnorm` (≥`k`), `wmat` (≥`m*k`), `y` (≥`n_rows*m`)
/// are device pointers on `stream`; the wrapper synchronizes before returning.
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn rmsnorm_matvec_f32(
    stream: &CudaStream,
    x: *const f32,
    wnorm: *const f32,
    wmat: *const f32,
    y: *mut f32,
    n_rows: usize,
    k: usize,
    m: usize,
    eps: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_rmsnorm_matvec_f32(
        stream.raw(),
        x,
        wnorm,
        wmat,
        y,
        n_rows as c_int,
        k as c_int,
        m as c_int,
        eps,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// P6-fusions (write-blind mirror): FFN down-proj fused with residual add.
/// `y[r,o] = resid[r,o] + Σ_i ff[r,i]·wmat[o,i]`, `wmat` `[m,k]` out-major.
///
/// SAFETY: `ff` (≥`n_rows*k`), `wmat` (≥`m*k`), `resid`/`y` (≥`n_rows*m`) are
/// device pointers on `stream`; the wrapper synchronizes before returning.
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn down_residual_f32(
    stream: &CudaStream,
    ff: *const f32,
    wmat: *const f32,
    resid: *const f32,
    y: *mut f32,
    n_rows: usize,
    k: usize,
    m: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_down_residual_f32(
        stream.raw(),
        ff,
        wmat,
        resid,
        y,
        n_rows as c_int,
        k as c_int,
        m as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Plain element-wise residual add: `hidden[i] += branch[i]` (device f32, in
/// place). Used for the device-resident dense FFN residual (`hidden += ffn_out`)
/// where there's no following RMSNorm to fuse (the next op is the next layer's
/// attn-norm) — so [`add_rmsnorm_f32`] would be wrong.
///
/// SAFETY: `hidden` (mut) and `branch` are device pointers of `n` f32.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn add_f32(
    stream: &CudaStream,
    hidden: *mut f32,
    branch: *const f32,
    n: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_add_f32(stream.raw(), hidden, branch, n as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// `x[i] *= f` over `n` device floats, in place.
///
/// # Safety
/// `x` is a live device pointer of at least `n` floats on `stream`.
pub unsafe fn scale_f32(
    stream: &CudaStream,
    x: *mut f32,
    f: f32,
    n: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_scale_f32(stream.raw(), x, f, n as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// GeGLU's product `out[i] = gelu_tanh(g[i]) * u[i]` over `n` device floats (`out` may be
/// `g`).
///
/// # Safety
/// All three are live device pointers of at least `n` floats on `stream`.
/// The activation the fused gate / up epilogues on `stream` apply from here on: SiLU, or
/// with `gelu` gelu_tanh ([`gelu_mul_f32`]'s expression). The FFN paths set and reset it
/// themselves ([`CudaMatvecCache::swiglu_ffn_dev_io`]); this is for probes.
pub fn set_glu_act(stream: &CudaStream, gelu: bool) {
    // SAFETY: the stream is live; the call only records the flag.
    unsafe { rsl_cuda_set_glu_act(stream.raw(), gelu as c_int) }
}

pub unsafe fn gelu_mul_f32(
    stream: &CudaStream,
    g: *const f32,
    u: *const f32,
    out: *mut f32,
    n: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_gelu_mul_f32(stream.raw(), g, u, out, n as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

fn rc(rc: c_int) -> Result<(), CudaError> {
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// The hybrid DeltaNet layer's causal depthwise conv + SiLU over `n` rows of `c` channels
/// (`x` / `out` `[n][c]`, `w` `[c][k]`), carrying the `k - 1` input rows before the chunk
/// in `state` (`[k-1][c]`, oldest first; left holding the chunk's last `k - 1`). `k` in
/// 2..=5.
///
/// # Safety
/// Live device pointers on `stream`, sized as above; `out` does not overlap `x`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hyb_conv_silu(
    stream: &CudaStream,
    x: *const f32,
    w: *const f32,
    state: *mut f32,
    out: *mut f32,
    n: usize,
    c: usize,
    k: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_hyb_conv_silu(
        stream.raw(),
        x,
        w,
        state,
        out,
        n as c_int,
        c as c_int,
        k as c_int,
    ))
}

/// The gated delta rule over `n` rows: `qkv` rows `c` wide (q heads, k heads — `n_qk` of
/// `qk` each — then `n_v` v heads of `vd`), `alpha` / `beta` `[n][n_v]` (raw projections),
/// `ssm_a` / `dt_bias` `[n_v]`, the state `[n_v][qk][vd]` updated in place, `o` `[n][n_v
/// vd]`. `qk` 64 or 128, `vd` a multiple of 32. `scratch` (`scratch_floats` of device
/// memory, may be null): where it holds [`hyb_delta_chunk_floats`] the rows run as chunks
/// (the `hyb:delta_chunked` form, [`set_hyb_delta_chunk`]), else row by row.
///
/// # Safety
/// Live device pointers on `stream`, sized as above; `scratch` dead for the call.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hyb_delta_rule(
    stream: &CudaStream,
    qkv: *const f32,
    alpha: *const f32,
    beta: *const f32,
    ssm_a: *const f32,
    dt_bias: *const f32,
    state: *mut f32,
    o: *mut f32,
    n: usize,
    n_v: usize,
    n_qk: usize,
    qk: usize,
    c: usize,
    vd: usize,
    scratch: *mut f32,
    scratch_floats: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_hyb_delta_rule(
        stream.raw(),
        qkv,
        alpha,
        beta,
        ssm_a,
        dt_bias,
        state,
        o,
        n as c_int,
        n_v as c_int,
        n_qk as c_int,
        qk as c_int,
        c as c_int,
        vd as c_int,
        scratch,
        scratch_floats.min(i64::MAX as usize) as i64,
    ))
}

/// Device scratch floats the chunked delta rule needs for `n` rows of `n_v` heads (0: it
/// does not apply to this `qk`).
pub fn hyb_delta_chunk_floats(n: usize, n_v: usize, qk: usize) -> usize {
    // SAFETY: arithmetic only, no pointers.
    unsafe { rsl_cuda_hyb_delta_chunk_floats(n as c_int, n_v as c_int, qk as c_int) }.max(0)
        as usize
}

/// The chunked delta rule on (`Some(true)`) or off (`Some(false)`); `None` = the
/// `RUSTLLAMA_HYB_DELTA_CHUNK` env default (on). accel pushes the `hyb:delta_chunked`
/// verdict; the parity harness grades each form with it.
pub fn set_hyb_delta_chunk(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_hyb_delta_chunk(v) }
}

/// The per-row delta rule's column kernel (a state column a thread, rows staged through
/// shared memory; prefill, two rows or more) on (`Some(true)`) or off (`Some(false)`, the
/// multi-warp kernel); `None` = the `RUSTLLAMA_HYB_DELTA_COL` env default (on). accel pushes
/// the `hyb:delta_col` verdict; the parity harness grades each form with it.
pub fn set_hyb_delta_col(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_hyb_delta_col(v) }
}

/// `o[r] = rmsnorm(o[r]) * w * silu(z[r])` over `rows` rows of `width` (`w` `[width]`).
///
/// # Safety
/// Live device pointers on `stream`: `o` / `z` `rows * width`, `w` `width` floats.
pub unsafe fn hyb_gated_rmsnorm(
    stream: &CudaStream,
    o: *mut f32,
    z: *const f32,
    w: *const f32,
    rows: usize,
    width: usize,
    eps: f32,
) -> Result<(), CudaError> {
    rc(rsl_cuda_hyb_gated_rmsnorm(
        stream.raw(),
        o,
        z,
        w,
        rows as c_int,
        width as c_int,
        eps,
    ))
}

/// The hybrid's gated attention after its projections, `n` rows: q (the first half of each
/// head of `qg`, `[n][nh][2 hd]`) and k head-RMSNormed (`qn` / `kn`) and partially rotated
/// (pairs `(i, i + rd/2)` at `pos * inv[i]`, `inv` `rd/2`), q into `q` (`[n][nh][hd]`), k
/// and v into the f16 mirrors `km` / `vm` (`[nkv][cap][hd]`) at `*dpos` (else `pos0 +
/// row`) and as f32 into `kst` / `vst`: row `r` of head `j` at `r * sst + j * shs` (row-major
/// `[n][nkv][hd]`: `sst = nkv hd`, `shs = hd`; head-major `[nkv][n][hd]`: `sst = hd`, `shs =
/// n hd`). `hd` a multiple of 32, <= 1024.
///
/// # Safety
/// Live device pointers on `stream`, sized as above; `dpos` null or one device int.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hyb_attn_post(
    stream: &CudaStream,
    qg: *const f32,
    k: *const f32,
    v: *const f32,
    qn: Option<*const f32>,
    kn: Option<*const f32>,
    inv: *const f32,
    q: *mut f32,
    km: *mut c_void,
    vm: *mut c_void,
    kst: *mut f32,
    vst: *mut f32,
    sst: usize,
    shs: usize,
    n: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    rd: usize,
    cap: usize,
    dpos: *const c_int,
    pos0: usize,
    eps: f32,
) -> Result<(), CudaError> {
    rc(rsl_cuda_hyb_attn_post(
        stream.raw(),
        qg,
        k,
        v,
        qn.unwrap_or(std::ptr::null()),
        kn.unwrap_or(std::ptr::null()),
        inv,
        q,
        km,
        vm,
        kst,
        vst,
        sst as std::os::raw::c_long,
        shs as std::os::raw::c_long,
        n as c_int,
        nh as c_int,
        nkv as c_int,
        hd as c_int,
        rd as c_int,
        cap as c_int,
        dpos,
        pos0 as c_int,
        eps,
    ))
}

/// `a[r][h][i] *= sigmoid(qg[r][h][hd + i])` over `n` rows of `nh` heads: the hybrid's
/// gated attention output gate (`qg` `[n][nh][2 hd]`).
///
/// # Safety
/// Live device pointers on `stream`: `a` `n * nh * hd`, `qg` `2 n nh hd` floats.
pub unsafe fn hyb_attn_gate(
    stream: &CudaStream,
    a: *mut f32,
    qg: *const f32,
    n: usize,
    nh: usize,
    hd: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_hyb_attn_gate(
        stream.raw(),
        a,
        qg,
        n as c_int,
        nh as c_int,
        hd as c_int,
    ))
}

/// [`hyb_gated_rmsnorm`] gated by `sigmoid(z)` instead of `silu(z)` (Qwen4's DeltaNet).
///
/// # Safety
/// As [`hyb_gated_rmsnorm`].
pub unsafe fn hyb_gated_rmsnorm_sig(
    stream: &CudaStream,
    o: *mut f32,
    z: *const f32,
    w: *const f32,
    rows: usize,
    width: usize,
    eps: f32,
) -> Result<(), CudaError> {
    rc(rsl_cuda_hyb_gated_rmsnorm_sig(
        stream.raw(),
        o,
        z,
        w,
        rows as c_int,
        width as c_int,
        eps,
    ))
}

/// Qwen4's embedding into its `hc` residual streams: `h[r][s] = e[r]` (`h` `[n][hc][d]`,
/// `e` `[n][d]`).
///
/// # Safety
/// Live device pointers on `stream`, sized as above.
pub unsafe fn q4_bcast(
    stream: &CudaStream,
    h: *mut f32,
    e: *const f32,
    n: usize,
    hc: usize,
    d: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_q4_bcast(
        stream.raw(),
        h,
        e,
        n as c_int,
        hc as c_int,
        d as c_int,
    ))
}

/// `y[g] = rmsnorm(x[g]) * w[g % ng]` over `groups` `d`-wide groups (`x` / `y` may be one
/// buffer; `w` `[ng][d]`): every stream's RMSNorm of `[rows][ng][d]`.
///
/// # Safety
/// Live device pointers on `stream`: `x` / `y` `groups * d`, `w` `ng * d` floats.
#[allow(clippy::too_many_arguments)]
pub unsafe fn q4_groups_rmsnorm(
    stream: &CudaStream,
    x: *const f32,
    w: *const f32,
    y: *mut f32,
    groups: usize,
    ng: usize,
    d: usize,
    eps: f32,
) -> Result<(), CudaError> {
    rc(rsl_cuda_q4_groups_rmsnorm(
        stream.raw(),
        x,
        w,
        y,
        groups as c_int,
        ng as c_int,
        d as c_int,
        eps,
    ))
}

/// A hyper-connection mix's activations in place: `dn` `[n][rank]` = `silu(dn / hc)`, and
/// `ij` `[n][hc]` (null where the mix does not inject) = `2 sigmoid(ij / hc)`.
///
/// # Safety
/// Live device pointers on `stream`, sized as above (`ij` may be null).
pub unsafe fn q4_hc_act(
    stream: &CudaStream,
    dn: *mut f32,
    ij: *mut f32,
    n: usize,
    rank: usize,
    hc: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_q4_hc_act(
        stream.raw(),
        dn,
        ij,
        n as c_int,
        rank as c_int,
        hc as c_int,
    ))
}

/// A hyper-connection mix's output: `mix[r] = sum_s sigmoid(up[r][s]) * hn[r][s] / hc`
/// (`up` / `hn` `[n][hc][d]`, `mix` `[n][d]`).
///
/// # Safety
/// Live device pointers on `stream`, sized as above.
pub unsafe fn q4_hc_combine(
    stream: &CudaStream,
    up: *const f32,
    hn: *const f32,
    mix: *mut f32,
    n: usize,
    hc: usize,
    d: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_q4_hc_combine(
        stream.raw(),
        up,
        hn,
        mix,
        n as c_int,
        hc as c_int,
        d as c_int,
    ))
}

/// A block's output into the streams: `h[r][s] += inj[r][s] * y[r]` (`h` `[n][hc][d]`,
/// `inj` `[n][hc]`, `y` `[n][d]`).
///
/// # Safety
/// Live device pointers on `stream`, sized as above.
pub unsafe fn q4_hc_inject(
    stream: &CudaStream,
    h: *mut f32,
    inj: *const f32,
    y: *const f32,
    n: usize,
    hc: usize,
    d: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_q4_hc_inject(
        stream.raw(),
        h,
        inj,
        y,
        n as c_int,
        hc as c_int,
        d as c_int,
    ))
}

/// Qwen4's PLE gate a stream: `gv[r][s] = sigmoid(ssqrt(kn[r][s] · qn[r][s] * scale)) *
/// value[r]` (`kn` / `qn` / `gv` `[n][hc][d]`, `value` `[n][d]`). `gv` may be `kn`.
///
/// # Safety
/// Live device pointers on `stream`, sized as above.
#[allow(clippy::too_many_arguments)]
pub unsafe fn q4_ple_gate(
    stream: &CudaStream,
    kn: *const f32,
    qn: *const f32,
    value: *const f32,
    gv: *mut f32,
    n: usize,
    hc: usize,
    d: usize,
    scale: f32,
) -> Result<(), CudaError> {
    rc(rsl_cuda_q4_ple_gate(
        stream.raw(),
        kn,
        qn,
        value,
        gv,
        n as c_int,
        hc as c_int,
        d as c_int,
        scale,
    ))
}

/// Qwen4's PLE convolution and residual adds: `h[t] += gv[t] + silu(conv(x)[t])`, the
/// causal depthwise conv of `x` (`[n][ch]`) with `k` taps (`w` `[ch][k]`) at dilation `dil`,
/// the rows before the chunk from `hist` (`[(k-1) dil][ch]`, oldest first), which is then
/// advanced past the chunk.
///
/// # Safety
/// Live device pointers on `stream`, sized as above; `x` does not overlap `h` or `hist`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn q4_ple_conv(
    stream: &CudaStream,
    h: *mut f32,
    gv: *const f32,
    x: *const f32,
    w: *const f32,
    hist: *mut f32,
    n: usize,
    ch: usize,
    k: usize,
    dil: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_q4_ple_conv(
        stream.raw(),
        h,
        gv,
        x,
        w,
        hist,
        n as c_int,
        ch as c_int,
        k as c_int,
        dil as c_int,
    ))
}

/// Attention over picked keys (Qwen4's QSA indexer): `rows` query rows (`q` / `out`
/// `[rows][nh][hd]`), row `r` attending the positions `keys[koff[r]..koff[r + 1]]` of the
/// head-major f16 mirrors `km` / `vm` (`[nkv][cap][hd]`), scores `scale · q·k`. `hd` 64, 128
/// or 256; a GQA group of at most 32 heads.
///
/// # Safety
/// Live device pointers on `stream`, sized as above; every key `< cap`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn q4_attn_keys(
    stream: &CudaStream,
    q: *const f32,
    km: *const c_void,
    vm: *const c_void,
    out: *mut f32,
    keys: *const i32,
    koff: *const i32,
    rows: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    cap: usize,
    scale: f32,
) -> Result<(), CudaError> {
    rc(rsl_cuda_q4_attn_keys(
        stream.raw(),
        q,
        km,
        vm,
        out,
        keys,
        koff,
        rows as c_int,
        nh as c_int,
        nkv as c_int,
        hd as c_int,
        cap as c_int,
        scale,
    ))
}

/// The QSA indexer's query post (Qwen4): RMSNorm every `hd`-wide head of `rows` index
/// queries and the NeoX partial rope on the first `rd` dims, in place — the host's
/// `rms_w` + `rope_heads`, in that order. Row `r`'s head `h` is at `q[r * stride + h * hd]`
/// (its position `pos0 + r`); `qn` is one head's norm weights, `inv` the rope's `rd / 2`
/// inverse frequencies.
///
/// # Safety
/// Live device pointers on `stream`; `q` is `rows * stride` readable and writable floats;
/// `qn` is `hd` readable floats; `inv` is `rd / 2` readable floats.
#[allow(clippy::too_many_arguments)]
pub unsafe fn q4_ix_post(
    stream: &CudaStream,
    q: *mut f32,
    qn: *const f32,
    inv: *const f32,
    rows: usize,
    stride: usize,
    ih: usize,
    hd: usize,
    rd: usize,
    pos0: usize,
    eps: f32,
) -> Result<(), CudaError> {
    rc(rsl_cuda_q4_ix_post(
        stream.raw(),
        q,
        qn,
        inv,
        rows as c_int,
        stride as c_int,
        ih as c_int,
        hd as c_int,
        rd as c_int,
        pos0 as c_int,
        eps,
    ))
}

/// The QSA indexer's scores (Qwen4): row `r` against group `g` is `scale` times the sum
/// over the `ih` indexer heads of `relu(q_h . kc_g)` — the normed + rotated query heads
/// (`q`, `[rows][ih][hd]`) against the complete groups' index keys (`comp`, `[groups][hd]`,
/// a group's key shared by every head; the first `(base + rows) / ratio` of them), written
/// to `scores` (`[rows][score_stride]`). Groups at or past a row's complete count are
/// left as they are.
///
/// # Safety
/// Live device pointers on `stream`; `q` is `rows * stride` readable floats; `comp` is
/// `((base + rows) / ratio) * hd` readable floats; `scores` is `rows * score_stride`
/// writable floats.
#[allow(clippy::too_many_arguments)]
pub unsafe fn q4_ix_score(
    stream: &CudaStream,
    q: *const f32,
    comp: *const f32,
    scores: *mut f32,
    rows: usize,
    stride: usize,
    ih: usize,
    hd: usize,
    score_stride: usize,
    base: usize,
    ratio: usize,
    scale: f32,
) -> Result<(), CudaError> {
    rc(rsl_cuda_q4_ix_score(
        stream.raw(),
        q,
        comp,
        scores,
        rows as c_int,
        stride as c_int,
        ih as c_int,
        hd as c_int,
        score_stride as c_int,
        base as c_int,
        ratio as c_int,
        scale,
    ))
}

/// The QSA indexer's picks' CSR starts (Qwen4): row `r`'s key count — its `budget` best
/// complete groups' `ratio` positions each, plus its incomplete group's tail — and the
/// prefix into the flat keys, into `koff` (`rows + 1`).
///
/// # Safety
/// Live device pointer on `stream`; `koff` is `rows + 1` writable ints.
pub unsafe fn q4_ix_pick_scan(
    stream: &CudaStream,
    koff: *mut i32,
    base: usize,
    ratio: usize,
    budget: usize,
    rows: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_q4_ix_pick_scan(
        stream.raw(),
        koff,
        base as c_int,
        ratio as c_int,
        budget as c_int,
        rows as c_int,
    ))
}

/// The QSA indexer's picks (Qwen4): each of `rows` restricted rows' `budget` best
/// complete groups — ties to the lower group — ascending, written as their `ratio`
/// positions plus the row's incomplete group's tail, packed at `keys[koff[r]]` (the CSR
/// `q4_attn_keys` reads). `scores` is `q4_ix_score`'s output (`[rows][score_stride]`),
/// `base` the first row's absolute position, `koff` `q4_ix_pick_scan`'s output.
///
/// # Safety
/// Live device pointers on `stream`; `scores` is `rows * score_stride` readable floats;
/// `koff` is `rows + 1` readable ints; `keys` covers `koff[rows]` writable ints.
#[allow(clippy::too_many_arguments)]
pub unsafe fn q4_ix_pick(
    stream: &CudaStream,
    scores: *const f32,
    keys: *mut i32,
    koff: *const i32,
    rows: usize,
    score_stride: usize,
    base: usize,
    ratio: usize,
    budget: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_q4_ix_pick(
        stream.raw(),
        scores,
        keys,
        koff as *mut i32,
        rows as c_int,
        score_stride as c_int,
        base as c_int,
        ratio as c_int,
        budget as c_int,
    ))
}

/// `x[i] = c tanh(x[i] / c)` over `n` floats (a final logit soft-cap).
///
/// # Safety
/// `x` is a live device pointer on `stream` of `n` floats.
pub unsafe fn softcap_f32(
    stream: &CudaStream,
    x: *mut f32,
    n: usize,
    c: f32,
) -> Result<(), CudaError> {
    rc(rsl_cuda_softcap_f32(
        stream.raw(),
        x,
        n as std::os::raw::c_long,
        c,
    ))
}

/// Gemma 3n's AltUp router over `n` rows of `x` (`[n][d]`): `out[r][e] = tanh(x[r] · rw[e]
/// / sqrt(mean(x[r]^2) + eps) / d)`, `rw` the `ni` (<= 8) router rows times its norm.
///
/// # Safety
/// Live device pointers on `stream`: `x` `n * d`, `rw` `ni * d`, `out` `n * ni` floats.
#[allow(clippy::too_many_arguments)]
pub unsafe fn altup_router(
    stream: &CudaStream,
    x: *const f32,
    rw: *const f32,
    out: *mut f32,
    n: usize,
    d: usize,
    ni: usize,
    eps: f32,
) -> Result<(), CudaError> {
    rc(rsl_cuda_altup_router(
        stream.raw(),
        x,
        rw,
        out,
        n as c_int,
        d as c_int,
        ni as c_int,
        eps,
    ))
}

/// AltUp predict over the streams `st` (`[ni][n][d]`) into `pred` (same shape):
/// `pred_j = s_j + sum_i (sum_t p[(j ni + i) ni + t] modal[r][t]) s_i`.
///
/// # Safety
/// Live device pointers on `stream`: `st` / `pred` `ni * n * d`, `modal` `n * ni`, `p`
/// `ni^3` floats; `ni <= 8`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn altup_predict(
    stream: &CudaStream,
    st: *const f32,
    pred: *mut f32,
    modal: *const f32,
    p: *const f32,
    n: usize,
    d: usize,
    ni: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_altup_predict(
        stream.raw(),
        st,
        pred,
        modal,
        p,
        n as c_int,
        d as c_int,
        ni as c_int,
    ))
}

/// AltUp correct: `st_i = pred_i + (h - pred_0) * (1 + sum_t c[i ni + t] modal[r][t])`.
///
/// # Safety
/// As [`altup_predict`]; `h` `n * d`, `c` `ni^2` floats.
#[allow(clippy::too_many_arguments)]
pub unsafe fn altup_correct(
    stream: &CudaStream,
    st: *mut f32,
    pred: *const f32,
    h: *const f32,
    modal: *const f32,
    c: *const f32,
    n: usize,
    d: usize,
    ni: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_altup_correct(
        stream.raw(),
        st,
        pred,
        h,
        modal,
        c,
        n as c_int,
        d as c_int,
        ni as c_int,
    ))
}

/// `out[r][c] = x[r][c] * w[c]` (`out` may be `x`).
///
/// # Safety
/// Live device pointers on `stream`: `x` / `out` `n * d`, `w` `d` floats.
pub unsafe fn mul_cols_f32(
    stream: &CudaStream,
    x: *const f32,
    w: *const f32,
    out: *mut f32,
    n: usize,
    d: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_mul_cols_f32(
        stream.raw(),
        x,
        w,
        out,
        n as c_int,
        d as c_int,
    ))
}

/// Scale each of `x`'s `n` rows to the RMS of `r`'s same row (`x`'s own mean square
/// floored at 1e-5).
///
/// # Safety
/// Live device pointers on `stream`, `n * d` floats each.
pub unsafe fn rescale_rows_f32(
    stream: &CudaStream,
    x: *mut f32,
    r: *const f32,
    n: usize,
    d: usize,
) -> Result<(), CudaError> {
    rc(rsl_cuda_rescale_rows_f32(
        stream.raw(),
        x,
        r,
        n as c_int,
        d as c_int,
    ))
}

/// Gemma 3n's Gaussian top-k of each row of `g` (`[n][f]`): `relu(g - (mean + z * std))`.
///
/// # Safety
/// `g` is a live device pointer of `n * f` floats on `stream`.
pub unsafe fn gauss_topk_rows_f32(
    stream: &CudaStream,
    g: *mut f32,
    n: usize,
    f: usize,
    z: f32,
) -> Result<(), CudaError> {
    rc(rsl_cuda_gauss_topk_rows_f32(
        stream.raw(),
        g,
        n as c_int,
        f as c_int,
        z,
    ))
}

/// [`gelu_mul_f32`] over `rows` rows of `width` whose `u` operand is strided: row `r`'s
/// `u` starts at `u + r * u_stride` (a per-layer slice of Gemma 4's per-layer inputs).
///
/// # Safety
/// `g` / `out` are live device pointers of `rows * width` floats, `u` of
/// `(rows - 1) * u_stride + width`, on `stream`; `u_stride >= width`.
pub unsafe fn gelu_mul_strided_f32(
    stream: &CudaStream,
    g: *const f32,
    u: *const f32,
    out: *mut f32,
    rows: usize,
    width: usize,
    u_stride: usize,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_gelu_mul_strided_f32(
        stream.raw(),
        g,
        u,
        out,
        rows as c_int,
        width as c_int,
        u_stride as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Size `stream`'s split-KV decode partials for `n_heads` x `head_dim` (what
/// [`CudaMatvecCache::ensure_decode_attn_scratch`] does for its own stream). Never
/// allocates during a capture. False if the allocation failed.
pub fn ensure_decode_attn_scratch(stream: &CudaStream, n_heads: usize, head_dim: usize) -> bool {
    // SAFETY: FFI on the live stream; allocates (or keeps) the stream's scratch.
    unsafe { rsl_cuda_ensure_fd_scratch(stream.raw(), n_heads as c_int, head_dim as c_int) == 0 }
}

/// Flash attention of `n_rows` query rows over a head-major f16 K/V mirror for head
/// widths up to 512 (the other f16 kernels stop at 256): decode with `d_pos` (one row at
/// the device position, capture-stable), prefill with `d_pos` null from `kv_base`.
/// `q` / `out` are `[n_rows][n_heads][head_dim]` f32.
///
/// # Safety
/// Live device pointers on `stream`: `k` / `v` `[n_kv_heads][max_ctx][head_dim]` halves,
/// `q` / `out` as above, `d_pos` one int; `n_heads % n_kv_heads == 0`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_rows_f16(
    stream: &CudaStream,
    q: *const f32,
    k: *const std::ffi::c_void,
    v: *const std::ffi::c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    d_pos: *const c_int,
    kv_base: usize,
    n_rows: usize,
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_rows_f16(
        stream.raw(),
        q,
        k,
        v,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        d_pos,
        kv_base as c_int,
        n_rows as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Kind code of the MoE decode-step expert kernels (`rsl_moe_kind<>` in the .cu), or
/// `None` for a kind they do not take.
pub fn moe_step_kind_code(kind: CudaPackedKind) -> Option<c_int> {
    match kind {
        CudaPackedKind::Q4_K => Some(0),
        CudaPackedKind::Q8_0 => Some(1),
        CudaPackedKind::Q6_K => Some(2),
        CudaPackedKind::Q5_0 => Some(3),
        CudaPackedKind::Q4_0 => Some(4),
        CudaPackedKind::Ma2 => Some(5),
        CudaPackedKind::Ma3 => Some(6),
        CudaPackedKind::Ma4 => Some(7),
        CudaPackedKind::Ma5 => Some(8),
        CudaPackedKind::Ma6 => Some(9),
        CudaPackedKind::Ma8 => Some(10),
        _ => None,
    }
}

/// Routing policy of a MoE layer (the CPU `RouterSpec` minus group-limited routing,
/// which the device step does not take).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeRouting {
    pub n_exp: usize,
    pub top_k: usize,
    /// Per-expert sigmoid scores (DeepSeek-V3) instead of a softmax over all experts.
    pub sigmoid: bool,
    /// Renormalize the picked weights to sum to 1.
    pub norm_topk: bool,
    pub weights_scale: f32,
}

/// Router + top-k on the device: `ids[0..top_k]` / `wts[0..top_k]` receive the picks
/// (descending score, ties to the lower index) and their routing weights — the CPU
/// `route_topk_into_spec` for the policies [`MoeRouting`] covers. With `shared_gate`
/// (a `[d]` row) `shared_scale[0]` receives `sigmoid(shared_gate · x)`. Graph-capturable.
///
/// SAFETY: device pointers: `x` `[d]`, `router` `[n_exp, d]`, `sel_bias` `[n_exp]` or
/// null, `shared_gate` `[d]` or null, `ids`/`wts` `[top_k]`, `shared_scale` `[1]`.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub unsafe fn moe_route_topk(
    stream: &CudaStream,
    x: *const f32,
    router: *const f32,
    sel_bias: *const f32,
    shared_gate: *const f32,
    d: usize,
    r: MoeRouting,
    ids: *mut c_int,
    wts: *mut f32,
    shared_scale: *mut f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_moe_route_topk(
        stream.raw(),
        x,
        router,
        sel_bias,
        shared_gate,
        r.n_exp as c_int,
        d as c_int,
        r.top_k as c_int,
        r.sigmoid as c_int,
        r.norm_topk as c_int,
        r.weights_scale,
        ids,
        wts,
        shared_scale,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// The picked experts' `ff[j*d_ff + r] = silu(gate_j·x) * (up_j·x)`; expert `e`'s
/// `[d_ff, d_model]` matrices are at `gate_tab[e]` / `up_tab[e]` (device tables of one
/// device pointer per expert), `e = ids[j]` read on the device. Graph-capturable.
///
/// SAFETY: device pointers sized for the dims; the tables hold a live matrix pointer
/// for every expert index `ids` can hold.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub unsafe fn moe_step_gate_up(
    stream: &CudaStream,
    kind: CudaPackedKind,
    gate_tab: *const c_void,
    up_tab: *const c_void,
    ids: *const c_int,
    x: *const f32,
    ff: *mut f32,
    top_k: usize,
    d_ff: usize,
    d_model: usize,
) -> Result<(), CudaError> {
    let Some(k) = moe_step_kind_code(kind) else {
        return Err(CudaError::Kernel(-1));
    };
    let rc = rsl_cuda_moe_step_gate_up(
        stream.raw(),
        k,
        gate_tab,
        up_tab,
        ids,
        x,
        ff,
        top_k as c_int,
        d_ff as c_int,
        d_model as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// `hidden[c] += Σ_j wts[j]·(down_{ids[j]}[c] · ff_j) + scale·shared_out[c]`, the sum
/// in pick order (scale = `shared_scale[0]`, or 1 when null; the shared term is
/// skipped when `shared_out` is null). Graph-capturable.
///
/// SAFETY: as [`moe_step_gate_up`]; `ff` holds `top_k * d_ff` floats, `hidden` and
/// `shared_out` `d_model`.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub unsafe fn moe_step_down(
    stream: &CudaStream,
    kind: CudaPackedKind,
    down_tab: *const c_void,
    ids: *const c_int,
    wts: *const f32,
    ff: *const f32,
    shared_out: *const f32,
    shared_scale: *const f32,
    hidden: *mut f32,
    top_k: usize,
    d_model: usize,
    d_ff: usize,
) -> Result<(), CudaError> {
    let Some(k) = moe_step_kind_code(kind) else {
        return Err(CudaError::Kernel(-1));
    };
    let rc = rsl_cuda_moe_step_down(
        stream.raw(),
        k,
        down_tab,
        ids,
        wts,
        ff,
        shared_out,
        shared_scale,
        hidden,
        top_k as c_int,
        d_model as c_int,
        d_ff as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Offer the next one-matrix short-batch GEMM on `stream` the K-split hand-off: if it
/// splits K it leaves its partials for [`add_f32_after_gemm`] /
/// [`add_rmsnorm_f32_after_gemm`] to sum (one launch where reduce + add were two) and does
/// NOT write its output. Follow every arm with one of those, or [`gemm_disarm_defer_reduce`]
/// when the GEMM failed.
///
/// SAFETY: `stream` is a live stream; FFI flag set only.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn gemm_arm_defer_reduce(stream: &CudaStream) {
    rsl_cuda_gemm_arm_defer_reduce(stream.raw());
}

/// Drop an armed / taken-but-unused K-split hand-off (error paths).
///
/// SAFETY: `stream` is a live stream; FFI flag clear only.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn gemm_disarm_defer_reduce(stream: &CudaStream) {
    rsl_cuda_gemm_take_deferred(stream.raw(), std::ptr::null_mut());
}

/// [`add_f32`] after a GEMM armed with [`gemm_arm_defer_reduce`]: the residual add of
/// its output `branch`, or — where it left K-split partials — of their sum, in the reduce
/// kernel's order (the same values). Always disarms.
///
/// SAFETY: as [`add_f32`]; `branch` is the armed GEMM's output.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn add_f32_after_gemm(
    stream: &CudaStream,
    hidden: *mut f32,
    branch: *const f32,
    n: usize,
) -> Result<(), CudaError> {
    let mut part: *const f32 = std::ptr::null();
    let ks = rsl_cuda_gemm_take_deferred(stream.raw(), &mut part);
    let rc = if ks > 1 && !part.is_null() {
        rsl_cuda_add_ks_f32(stream.raw(), hidden, part, ks, n as c_int)
    } else {
        rsl_cuda_add_f32(stream.raw(), hidden, branch, n as c_int)
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// [`add_rmsnorm_f32`] after a GEMM armed with [`gemm_arm_defer_reduce`] (see
/// [`add_f32_after_gemm`]). `branch` is that GEMM's output buffer — written here only
/// where the fused kernel does not apply. Always disarms.
///
/// SAFETY: as [`add_rmsnorm_f32`]; `branch` is the armed GEMM's output.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn add_rmsnorm_f32_after_gemm(
    stream: &CudaStream,
    hidden: *mut f32,
    branch: *mut f32,
    w: *const f32,
    y_norm: *mut f32,
    n_rows: usize,
    d: usize,
    eps: f32,
) -> Result<(), CudaError> {
    let mut part: *const f32 = std::ptr::null();
    let ks = rsl_cuda_gemm_take_deferred(stream.raw(), &mut part);
    if ks <= 1 || part.is_null() {
        return add_rmsnorm_f32(stream, hidden, branch, w, y_norm, n_rows, d, eps);
    }
    let rc = rsl_cuda_add_rmsnorm_ks_f32(
        stream.raw(),
        hidden,
        part,
        ks,
        branch,
        w,
        y_norm,
        n_rows as c_int,
        d as c_int,
        eps,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Embedding lookup: `out[i,:] = table[ids[i],:]` (row < 0 ⇒ zeros).
///
/// SAFETY: `table` = [V,d], `out` = [n_ids,d], `ids` = [n_ids] i32 are all
/// device pointers on `stream`'s device.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn embedding_lookup_f32(
    stream: &CudaStream,
    table: *const f32,
    ids: *const c_int,
    out: *mut f32,
    n_ids: usize,
    d: usize,
) -> Result<(), CudaError> {
    let rc =
        rsl_cuda_embedding_lookup_f32(stream.raw(), table, ids, out, n_ids as c_int, d as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// A table's raw value layout as [`rows_dequant`] decodes it: `(dense, fmt)` — `dense`
/// 0 / 1 / 2 for F32 / F16 / BF16 values (`fmt` unused), else `-1` and `fmt` one of the
/// block formats' shared codes (`BlockFmt`: Q8_0, Q4_0, Q4_K, Q5_K, Q6_K).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsLayout {
    pub dense: i32,
    pub fmt: i32,
}

/// Rows of a table gathered raw on the host (`n` rows of `width` values, `row_bytes`
/// each, back to back at `raw`) decoded on the device into `out` `[n][width]`, every
/// value times `scale` — the host lookups' arithmetic, each product rounded alone (the
/// scalar host lookup's bits).
///
/// # Safety
/// `raw` holds `n * row_bytes` bytes and `out` `n * width` floats, device memory on this
/// stream's device; `row_bytes` is `width` values' bytes in `layout`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn rows_dequant(
    stream: &CudaStream,
    raw: *const c_void,
    layout: RowsLayout,
    n: usize,
    width: usize,
    row_bytes: usize,
    scale: f32,
    out: *mut f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_rows_dequant(
        stream.raw(),
        raw,
        layout.dense as c_int,
        layout.fmt as c_int,
        n as c_int,
        width as c_int,
        row_bytes,
        scale,
        out,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// FlashAttention decode (one query per head).
///
/// SAFETY: `q`/`out` = [n_heads,head_dim], `k`/`v` = [n_kv_heads,max_ctx,
/// head_dim] device pointers; `n_heads % n_kv_heads == 0`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_f32(
    stream: &CudaStream,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the CPU
    // `gqa_attention_flash_decode_capped_windowed`. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_f32(
        stream.raw(),
        q,
        k,
        v,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Select the software-pipelined decode-flash kernel process-wide. BOTH decode C
/// entries consult this: the base param-`kv_len` entry ([`flash_attn_decode_f32`])
/// and the capture-once device-pos step-graph entry ([`flash_attn_decode_f32_dpos`]).
/// `Some(true)` = pipe (prefetch the next position's K/V to overlap load latency),
/// `Some(false)` = base kernel, `None` = clear the override (fall back to the
/// `RUSTLLAMA_DECODE_ATTN_PIPELINE` env). Set ONCE before the first decode so the
/// device-pos graph captures the chosen kernel; driven by
/// `accel::decode_attn_pipeline_enabled()` from the on-device `attn:decode_pipeline`
/// verdict (BIT-EXACT + measured-faster). Inert off-NVIDIA.
pub fn set_decode_attn_pipeline(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_decode_attn_pipeline(v) }
}

/// Select the split-KV FUSED decode-flash kernel process-wide for the device-pos
/// whole-decode-step graph entry ([`flash_attn_decode_f32_dpos`]). `Some(true)` =
/// split-fused (n_heads×n_splits blocks, atomic last-block-combine — fills a grid-
/// starved slice), `Some(false)` = off (fall to pipe/base), `None` = clear the
/// override (fall back to the `RUSTLLAMA_DECODE_ATTN_SPLIT_FUSED` env). Set ONCE
/// before the first decode so the captured graph records the chosen kernel; driven by
/// `accel::decode_attn_split_fused_enabled()` from the on-device
/// `attn:decode_splitfused` (correct) + `attn:decode_split_fused_faster` (measured)
/// verdicts. Takes precedence over the pipe kernel when on. Inert off-NVIDIA.
pub fn set_decode_attn_split_fused(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_decode_attn_split_fused(v) }
}

/// Push the verdict-driven decision for the GQA-group-shared split-KV decode flash
/// (`Some(true)` = use it, `Some(false)` = off, `None` = fall back to the
/// `RUSTLLAMA_DECODE_FLASH_GQA` env). Set ONCE before the first decode so the captured
/// graph records the chosen kernel; driven by `accel::decode_flash_gqa_enabled()` from
/// the `attn:decode_flash_gqa` (correct) + `attn:decode_flash_gqa_faster` (measured)
/// verdicts. Takes precedence over the split-fused kernel when on. Inert off-NVIDIA.
pub fn set_decode_flash_gqa(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_decode_flash_gqa(v) }
}

/// Push the verdict-driven decision for the float4 + depth-2 pipelined split-KV decode
/// flash (`Some(true)` = use it, `Some(false)` = off, `None` = fall back to the
/// `RUSTLLAMA_DECODE_FLASH_PIPE4` env). Set ONCE before the first decode so the captured
/// graph records the chosen kernel; driven by `accel::decode_flash_pipe4_enabled()` from
/// the `attn:decode_flash_pipe4` (correct) + `attn:decode_flash_pipe4_faster` (measured)
/// verdicts. TOP precedence among the decode-flash kernels when on. Inert off-NVIDIA.
pub fn set_decode_flash_pipe4(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_decode_flash_pipe4(v) }
}

/// Push the verdict-driven decision for the 64x128 fragment-direct prefill GEMM
/// tile (`Some(true)` = use it, `Some(false)` = force the 64x64, `None` = fall back
/// to the env). accel resolves this once from the kernel verdicts.
pub fn set_gemm_64x128(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_gemm_64x128(v) }
}

/// Push the direct-vs-repack decision for the Q4_K prefill GEMM (`Some(true)` = the
/// fused direct MMQ, `Some(false)` = the int8-repack MMQ, `None` = fall back to the
/// `RUSTLLAMA_GEMM_Q4K_DIRECT` env, default-on). accel pushes the verdict decision
/// (`gemm:q4_k_direct_faster`) before each batched Q4_K GEMM, like `set_gemm_64x128`.
pub fn set_q4k_direct(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_q4k_direct(v) }
}

/// Scope of an activation-quant hold on a stream: while it lives, consecutive int8 GEMMs
/// over the SAME input pointer and size quantize that input once (the C launchers skip the
/// repeat). The caller must not rewrite the input inside the scope. Dropping it clears the
/// hold, so nothing outside the scope can match a stale buffer.
struct QuantHold(*mut RslCudaStreamRaw);

impl QuantHold {
    fn arm(stream: &CudaStream) -> Self {
        let raw = stream.raw();
        unsafe { rsl_cuda_q4k_quant_hold(raw, 1) };
        Self(raw)
    }
}

impl Drop for QuantHold {
    fn drop(&mut self) {
        unsafe { rsl_cuda_q4k_quant_hold(self.0, 0) };
    }
}

/// Force the register-direct small-batch (<= 32 token) GEMM kernels on or off for the
/// Q4_K and Q6_K prefill GEMMs (`None` = the env defaults, on). Process-global; the
/// parity harness uses it to grade the two kernels against each other.
pub fn set_gemm_small_reg(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_gemm_small_reg(v) }
}

/// Force the warp-specialized prefill GEMMs' stream-K tail on or off (`None` = the env
/// default, on): with it, a launch's last partial wave of tiles is split by K across every
/// SM. Process-global; the parity harness uses it to grade split tiles against whole ones.
pub fn set_gemm_ws_sk(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_gemm_ws_sk(v) }
}

/// The 512-wide f16-mirror PREFILL attention on tensor cores (`Some(true)`) or the CUDA-core
/// GQA-shared kernel (`Some(false)`); `None` = the `RUSTLLAMA_ATTN_WIDE_TC` env default (on).
/// accel pushes the `attn:rows_f16_wide_tc` verdict before every forward; the parity harness
/// grades each kernel with it.
pub fn set_attn_wide_tc(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_attn_wide_tc(v) }
}

/// The GQA flash prefill (head_dim 128) with each key tile's P V accumulated in fp16
/// (`Some(true)`) or in f32 (`Some(false)`); `None` = the `RUSTLLAMA_ATTN_PVH` env default
/// (off: lossy, fail-closed). accel pushes the `attn:prefill_pvh` verdict before every
/// forward; the parity harness grades and times each form with it.
pub fn set_attn_pvh(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_attn_pvh(v) }
}

/// The GQA flash prefill's tail key split (see `rsl_attn_prefill_split` in the .cu): `f >= 2`
/// cuts the later half of EVERY call's blocks into `f` pieces (at most 8) merged by their last
/// piece — the parity probe's way to reach the merge at small shapes; `0` = the default rule
/// (only a short last wave, deep into a long prompt). Process-global.
pub fn set_attn_split_force(f: i32) {
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_attn_split_force(f as c_int) }
}

/// Force the raw-block register-direct prefill GEMM's stream-K form (Q3_K / Q2_K at 9..24
/// tokens, IQ3_S at 8..24: the warps share the tiles' K-loops evenly) on at every shape or off (`None` =
/// the env default: on where a matrix has at least six 256-weight units a warp). Process-global;
/// the parity harness uses it to grade the split tiles at its own (smaller) shapes.
pub fn set_gemm_reg_sk(sel: Option<bool>) {
    let v: c_int = match sel {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    };
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_gemm_reg_sk(v) }
}

/// Override the Q4_K MMVQ decode rows-per-block body. `Some(4)` forces the 4-row
/// activation-reuse body (lossless — bit-identical to 2-row, just less L1 activation
/// traffic), `Some(2)` the 2-row, `None` clears to the env/default. accel pushes the
/// per-system `matvec:q4_k_rows4` verdict here, like [`set_q4k_direct`].
pub fn set_q4k_rows(rows: Option<i32>) {
    let v: c_int = rows.unwrap_or(-1);
    // SAFETY: a trivial C setter storing one int to a process global; no pointers.
    unsafe { rsl_cuda_set_q4k_rows(v) }
}

/// Fused split-KV decode attention (atomic last-block-combines) — standalone EAGER
/// entry for the `attn:decode_splitfused` parity probe. `partials` must be
/// `[n_heads*n_splits*(head_dim+2)]` f32 and `counter` `[n_heads]` ints, both device
/// pointers on `stream` (the entry memsets the counter before launch).
///
/// SAFETY: `q`/`out` = [n_heads,head_dim], `k`/`v` = [n_kv_heads,max_ctx,head_dim],
/// `partials`/`counter` sized as above; all device pointers; `n_heads % n_kv_heads == 0`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_splitfused_f32(
    stream: &CudaStream,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    partials: *mut f32,
    counter: *mut c_int,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    n_splits: usize,
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_splitfused_f32(
        stream.raw(),
        q,
        k,
        v,
        partials,
        counter,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        n_splits as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// GQA-group-shared split-KV decode attention — standalone EAGER entry for the
/// `attn:decode_flash_gqa` parity probe. Same scratch contract as
/// [`flash_attn_decode_splitfused_f32`] except the counter is indexed by KV head
/// (`[n_kv_heads]` ints suffice; `[n_heads]` is always safe). Returns
/// `Err(CudaError::Kernel(-2))` for an n_gqa the templated kernel isn't instantiated
/// for (the caller then grades the ordinary split-fused kernel instead).
///
/// SAFETY: `q`/`out` = [n_heads,head_dim], `k`/`v` = [n_kv_heads,max_ctx,head_dim],
/// `partials` = [n_heads*n_splits*(head_dim+2)], `counter` ≥ [n_kv_heads]; all device
/// pointers on `stream`; `n_heads % n_kv_heads == 0`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_splitfused_gqa_f32(
    stream: &CudaStream,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    partials: *mut f32,
    counter: *mut c_int,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    n_splits: usize,
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_splitfused_gqa_f32(
        stream.raw(),
        q,
        k,
        v,
        partials,
        counter,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        n_splits as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// float4 + depth-2 pipelined split-KV decode attention — standalone EAGER entry for
/// the `attn:decode_flash_pipe4` parity probe. Same scratch contract as
/// [`flash_attn_decode_splitfused_f32`] (per-q-head partials + `[n_heads]` counter).
/// Returns `Err(CudaError::Kernel(-2))` for head_dim % 128 != 0 (the caller then grades
/// the ordinary split-fused kernel instead).
///
/// SAFETY: `q`/`out` = [n_heads,head_dim], `k`/`v` = [n_kv_heads,max_ctx,head_dim],
/// `partials` = [n_heads*n_splits*(head_dim+2)], `counter` = [n_heads]; all device
/// pointers on `stream`; `n_heads % n_kv_heads == 0`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_splitfused_pipe4_f32(
    stream: &CudaStream,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    partials: *mut f32,
    counter: *mut c_int,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    n_splits: usize,
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_splitfused_pipe4_f32(
        stream.raw(),
        q,
        k,
        v,
        partials,
        counter,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        n_splits as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// CP (context parallelism): compute ONE decode-attention partial over a compact
/// position block on `device`. Host-API + self-contained (the C side allocs /
/// uploads / launches / downloads / frees) so a caller can run partials per device
/// over the sequence's position blocks and merge them on the host with the flash
/// online-softmax rescale. `q` is `[n_heads*head_dim]`; `k`/`v` are head-major
/// `[n_kv_heads, kv_len, head_dim]` (n_kv_heads = n_heads / n_gqa); `partials_out` is
/// `[n_heads*(head_dim+2)]` filled with `{acc[head_dim], m, l}` per head. `n_gqa` is
/// q-heads-per-kv-head. Returns the raw rc (0 = ok). Pure host memory in/out — no
/// `CudaStream`, since each call targets a specific device.
#[allow(clippy::too_many_arguments)]
pub fn cp_decode_partial_f32(
    device: u32,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    partials_out: &mut [f32],
    n_heads: usize,
    n_gqa: usize,
    head_dim: usize,
    kv_len: usize,
    scale: f32,
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let n_kv = n_heads / n_gqa.max(1);
    debug_assert_eq!(q.len(), n_heads * head_dim);
    debug_assert_eq!(k.len(), n_kv * kv_len * head_dim);
    debug_assert_eq!(v.len(), n_kv * kv_len * head_dim);
    debug_assert_eq!(partials_out.len(), n_heads * (head_dim + 2));
    let rc = unsafe {
        rsl_cuda_cp_decode_partial_f32(
            device as c_int,
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            partials_out.as_mut_ptr(),
            n_heads as c_int,
            n_gqa as c_int,
            head_dim as c_int,
            kv_len as c_int,
            scale,
            window as c_int,
            softcap,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Device-pos twin of [`rope_f32`] for the PERSISTENT capture-once decode step
/// graph: reads the absolute position from the 1-int device buffer `d_pos`.
///
/// SAFETY: `qk`, `inv_freq`, `d_pos` are device pointers on `stream`; `head_dim`
/// even.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn rope_f32_dpos(
    stream: &CudaStream,
    qk: *mut f32,
    n_heads: usize,
    head_dim: usize,
    d_pos: *const c_int,
    inv_freq: *const f32,
    // Rotate INTERLEAVED pairs (2j, 2j + 1) — a llama-family GGUF's q / k rows as
    // stored — instead of half-split (j, j + head_dim / 2).
    il: bool,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_rope_f32_dpos(
        stream.raw(),
        qk,
        n_heads as c_int,
        head_dim as c_int,
        d_pos,
        inv_freq,
        il as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Device-pos twin of [`kv_scatter_rows_f32`] for the capture-once decode step
/// graph: scatter exactly ONE row (`n_new == 1`) at device column `d_pos[0]`.
///
/// SAFETY: `mirror`, `src`, `d_pos` are device pointers on `stream`;
/// `d_pos[0] < max_ctx` (caller contract).
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn kv_scatter_rows_f32_dpos(
    stream: &CudaStream,
    mirror: *mut f32,
    src: *const f32,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    d_pos: *const c_int,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_kv_scatter_rows_f32_dpos(
        stream.raw(),
        mirror,
        src,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        d_pos,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Device-pos twin of [`flash_attn_decode_f32`] for the capture-once decode step
/// graph: reads `kv_len = d_pos[0] + 1` inside the kernel (grid + shmem are
/// pos-independent, so the captured node is static).
///
/// SAFETY: `q`/`k`/`v`/`out`/`d_pos` are device pointers on `stream`;
/// `n_heads % n_kv_heads == 0`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_f32_dpos(
    stream: &CudaStream,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    d_pos: *const c_int,
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_f32_dpos(
        stream.raw(),
        q,
        k,
        v,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        d_pos,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// f16-mirror twin of [`kv_scatter_rows_f32_dpos`] for the decode step graph when the
/// shared KV mirror is f16. `mirror` points at the `__half` mirror (passed as `void*`).
/// SAFETY: as [`kv_scatter_rows_f32_dpos`].
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn kv_scatter_rows_f16_dpos(
    stream: &CudaStream,
    mirror: *mut std::ffi::c_void,
    src: *const f32,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    d_pos: *const c_int,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_kv_scatter_rows_f16_dpos(
        stream.raw(),
        mirror,
        src,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        d_pos,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// f16-mirror twin of [`flash_attn_decode_f32_dpos`] for the decode step graph when the
/// shared KV mirror is f16. `q`/`out` stay f32; `k`/`v` point at the `__half` mirror
/// (passed as `void*`). SAFETY: as [`flash_attn_decode_f32_dpos`].
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_f16_dpos(
    stream: &CudaStream,
    q: *const f32,
    k: *const std::ffi::c_void,
    v: *const std::ffi::c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    d_pos: *const c_int,
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_f16_dpos(
        stream.raw(),
        q,
        k,
        v,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        d_pos,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// f16-KV twin of [`flash_attn_decode_f32`] (whole-mirror f16 KV): `q`/`out` stay
/// f32; `k`/`v` point into the f16 KV mirror (`*const u16` ≈ `__half`). Same
/// online-softmax/GQA/window/softcap numerics, half the KV bytes, f16-lossy.
///
/// SAFETY: same contract as [`flash_attn_decode_f32`], but `k`/`v` are f16 mirror
/// device pointers (`n_kv_heads*max_ctx*head_dim` halves).
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_f16kv(
    stream: &CudaStream,
    q: *const f32,
    k: *const u16,
    v: *const u16,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_f16kv(
        stream.raw(),
        q,
        k,
        v,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// GPU paged attention (Phase B): block-table FlashAttention decode. Reads K/V
/// from the whole-pool device mirror `kv_pool` via `block_table` (logical block
/// -> physical page id) for ONE sequence at `layer_idx`. Matches the contiguous
/// [`flash_attn_decode_f32`] numerics (same CPU reference), differing only in
/// how a logical KV position maps to a device address.
///
/// SAFETY: `q`/`out` = `[n_heads, head_dim]`; `kv_pool` = the pool mirror slab;
/// `block_table` = `[ceil(kv_len / page_size)]` i32 device ptr; `n_heads %
/// n_kv_heads == 0`; `layer_idx < n_layers`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_paged_f32(
    stream: &CudaStream,
    q: *const f32,
    kv_pool: *const f32,
    block_table: *const i32,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    layer_idx: usize,
    n_layers: usize,
    page_size: usize,
    kv_len: usize,
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_paged_f32(
        stream.raw(),
        q,
        kv_pool,
        block_table as *const c_int,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        layer_idx as c_int,
        n_layers as c_int,
        page_size as c_int,
        kv_len as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// FlashAttention prefill (causal, `n_new` queries).
///
/// SAFETY: `q`/`out` = [n_new,n_heads,head_dim], `k`/`v` = [n_kv_heads,
/// max_ctx,head_dim] device pointers; `n_heads % n_kv_heads == 0` and
/// `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_f32(
    stream: &CudaStream,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the CPU
    // `gqa_attention_flash_prefill_capped_windowed`. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_prefill_f32(
        stream.raw(),
        q,
        k,
        v,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len_base as c_int,
        n_new as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Tensor-core (FP16 WMMA) FlashAttention prefill — the lossy TC twin of
/// [`flash_attn_prefill_f32`], same args + semantics. Returns `Err` on an
/// unsupported shape (non-16-aligned head_dim) so the caller can fall back to the
/// scalar kernel. Correctness graded vs the CPU reference with an fp16 tolerance
/// (`doctor --cuda-parity attn:prefill_tc`).
/// A BIDIRECTIONAL encoder's attention (EmbeddingGemma) over an f16 K/V mirror
/// (`k` / `v` head-major `[n_kv][max_ctx][head_dim]` halves): every query row of the call
/// sees the keys from `window` back (0 = no window) to `future` positions after it
/// (`i32::MAX` = every key of the call). head_dim 128 / 256, sm_80+; `Err` elsewhere, so
/// the caller can run its host forward. Lossy as the causal TC prefill (f16 Q / P).
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_bidir_f16(
    stream: &CudaStream,
    q: *const f32,
    k: *const c_void,
    v: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    window: i32,
    future: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_prefill_bidir_f16(
        stream.raw(),
        q,
        k,
        v,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len_base as c_int,
        n_new as c_int,
        window as c_int,
        future as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_f16_tc(
    stream: &CudaStream,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    window: i32,
    softcap: f32,
    // Whole-mirror f16 KV: when true, `k`/`v` point into an f16 KV mirror (read as
    // __half on load inside the kernel); false ⇒ the legacy f32 mirror. The pointer
    // TYPE stays `*const f32` (the kernel reinterprets per this flag).
    kv_f16: bool,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_prefill_f16_tc(
        stream.raw(),
        q,
        k,
        v,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len_base as c_int,
        n_new as c_int,
        window as c_int,
        softcap,
        kv_f16 as c_int,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention decode for a Q4_0 KV cache. `q`/`out` are
/// F32 device pointers `[n_heads, head_dim]`; `k_packed`/`v_packed` are the
/// packed Q4_0 KV cache `[n_kv_heads, max_ctx, (head_dim/32)*18]` bytes.
///
/// SAFETY: all pointers are device pointers on `stream`'s device sized as
/// above; `n_heads % n_kv_heads == 0`, `head_dim % 32 == 0`, `head_dim<=256`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_q4_0(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_decode_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_q4_0(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention prefill for a Q4_0 KV cache. `q`/`out` are
/// F32 `[n_new, n_heads, head_dim]`; K/V packed as in [`flash_attn_decode_q4_0`].
///
/// SAFETY: device pointers as above; `n_heads % n_kv_heads == 0`,
/// `head_dim % 32 == 0`, `head_dim <= 256`, `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_q4_0(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_prefill_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_prefill_q4_0(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len_base as c_int,
        n_new as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention decode for an NVFP4 KV cache. Layout as
/// [`flash_attn_decode_q4_0`] but `bytes_per_row = (head_dim/16)*9`.
///
/// SAFETY: device pointers as above; `head_dim % 16 == 0`, `head_dim <= 256`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_nvfp4(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_decode_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_nvfp4(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention prefill for an NVFP4 KV cache.
///
/// SAFETY: device pointers as above; `head_dim % 16 == 0`, `head_dim <= 256`,
/// `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_nvfp4(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_prefill_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_prefill_nvfp4(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len_base as c_int,
        n_new as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention decode for an MXFP4 KV cache. Layout as
/// [`flash_attn_decode_nvfp4`] but `bytes_per_row = (head_dim/32)*17`
/// (32 elems/block: 16 E2M1-nibble bytes + trailing E8M0 scale).
///
/// SAFETY: device pointers as above; `head_dim % 32 == 0`, `head_dim <= 256`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_mxfp4(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_decode_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_mxfp4(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention prefill for an MXFP4 KV cache.
///
/// SAFETY: device pointers as above; `head_dim % 32 == 0`, `head_dim <= 256`,
/// `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_mxfp4(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_prefill_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_prefill_mxfp4(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len_base as c_int,
        n_new as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention decode for an MXFP6 KV cache. Layout as
/// [`flash_attn_decode_nvfp4`] but `bytes_per_row = (head_dim/32)*25`
/// (32 elems/block: 24-byte LE bitstream of 6-bit E3M2 codes + E8M0 scale).
///
/// SAFETY: device pointers as above; `head_dim % 32 == 0`, `head_dim <= 256`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_mxfp6(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_decode_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_mxfp6(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention prefill for an MXFP6 KV cache.
///
/// SAFETY: device pointers as above; `head_dim % 32 == 0`, `head_dim <= 256`,
/// `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_mxfp6(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_prefill_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_prefill_mxfp6(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len_base as c_int,
        n_new as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention decode for an MXFP8 KV cache. Layout as
/// [`flash_attn_decode_nvfp4`] but `bytes_per_row = (head_dim/32)*33`
/// (32 elems/block: 32 E4M3 bytes + trailing E8M0 scale).
///
/// SAFETY: device pointers as above; `head_dim % 32 == 0`, `head_dim <= 256`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_mxfp8(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_decode_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_mxfp8(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention prefill for an MXFP8 KV cache.
///
/// SAFETY: device pointers as above; `head_dim % 32 == 0`, `head_dim <= 256`,
/// `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_mxfp8(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_prefill_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_prefill_mxfp8(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len_base as c_int,
        n_new as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention decode for a TurboQuant KV cache.
/// `k_packed`/`v_packed` are `[n_kv_heads, max_ctx, ceil(head_dim*bits/8)]`;
/// `k_scales`/`v_scales` are `[n_kv_heads*max_ctx]` F32 per-row scales
/// (indexed `kv_h*max_ctx + t`). `bits` in {1,2,4,8}.
///
/// SAFETY: device pointers as above; `head_dim` a power of two `<= 256`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_tq(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    k_scales: *const f32,
    v_scales: *const f32,
    bits: u32,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_decode_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_tq(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        k_scales,
        v_scales,
        bits as c_int,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention prefill for a TurboQuant KV cache.
///
/// SAFETY: device pointers as above; `head_dim` a power of two `<= 256`,
/// `bits` in {1,2,4,8}, `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_tq(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    k_scales: *const f32,
    v_scales: *const f32,
    bits: u32,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_prefill_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_prefill_tq(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        k_scales,
        v_scales,
        bits as c_int,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len_base as c_int,
        n_new as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention decode for a Q8_0 KV cache. `q`/`out` are
/// F32 device pointers `[n_heads, head_dim]`; `k_packed`/`v_packed` are the
/// i8 KV slabs `[n_kv_heads, max_ctx, head_dim]` (one byte per element, NOT
/// GGUF 34B/32 blocks); `k_scales`/`v_scales` are per-row absmax f32
/// `[n_kv_heads*max_ctx]` (indexed `kv_h*max_ctx + t`). Byte-exact port of
/// the CPU `gqa_attention_flash_decode_q8_0` (raw-i8 dot, factored scale).
///
/// SAFETY: all pointers are device pointers on `stream`'s device sized as
/// above; `n_heads % n_kv_heads == 0`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_q8_0(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    k_scales: *const f32,
    v_scales: *const f32,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_decode_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_decode_q8_0(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        k_scales,
        v_scales,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention prefill for a Q8_0 KV cache. `q`/`out` are
/// F32 `[n_new, n_heads, head_dim]`; K/V + scales as in
/// [`flash_attn_decode_q8_0`].
///
/// SAFETY: device pointers as above; `n_heads % n_kv_heads == 0`,
/// `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_q8_0(
    stream: &CudaStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    k_scales: *const f32,
    v_scales: *const f32,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); the last
    // two params by contract (see `flash_attn_prefill_f32`). Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_flash_attn_prefill_q8_0(
        stream.raw(),
        q,
        k_packed,
        v_packed,
        k_scales,
        v_scales,
        out,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        max_ctx as c_int,
        kv_len_base as c_int,
        n_new as c_int,
        window as c_int,
        softcap,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

/// Greedy argmax over `vocab` f32 logits; writes the chosen index to
/// `out_idx[0]` (lowest index on ties).
///
/// SAFETY: `logits` = [vocab] f32 and `out_idx` = [1] i32 device pointers.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn argmax_f32(
    stream: &CudaStream,
    logits: *const f32,
    vocab: usize,
    out_idx: *mut c_int,
) -> Result<(), CudaError> {
    let rc = rsl_cuda_argmax_f32(stream.raw(), logits, vocab as c_int, out_idx);
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Kernel(rc))
    }
}

// ============================================================
// Device-resident packed-matvec cache (host-orchestrated dispatch)
// ============================================================
//
// The CUDA analogue of the SYCL layer's USM matvec dispatch. Because
// CUDA device memory is NOT host-accessible (unlike SYCL shared USM),
// weights cannot live in `rustllama-tensor`'s `Storage` and be read by
// both host and device — so the CUDA path keeps its OWN device-resident
// weight table here, keyed by the host pointer of the GGUF weight bytes
// (stable for the model's lifetime). Each weight is uploaded ONCE on
// first use and reused for every subsequent matvec (never re-uploaded
// per request — the model's weights stay resident for the process).
//
// This cache owns a stream and is used from a single lock holder at a
// time (the accel layer wraps it in a mutex): CUDA stream ops here are
// serialized, so concurrent forward passes are correct if slower. The
// dominant compute (packed matvecs) routes here; attention / norms stay
// on the proven CPU path in v1.

/// Which packed quant the CUDA matvec cache can dispatch — the shared
/// [`rustllama_kernels_common::PackedKind`] (one enum for every device cache; each
/// variant maps to a `rsl_cuda_matvec_*_packed_f32` kernel with a CPU-parity port in
/// `cuda/rsl_cuda.cu`).
pub use rustllama_kernels_common::PackedKind as CudaPackedKind;

/// Element type of a dense (unquantized) weight matrix run by
/// [`CudaMatvecCache::matvec_dense_dev_io`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseKind {
    F32,
    F16,
    Bf16,
}

impl DenseKind {
    /// Bytes an element.
    pub fn elem_bytes(self) -> usize {
        match self {
            DenseKind::F32 => 4,
            DenseKind::F16 | DenseKind::Bf16 => 2,
        }
    }
}

/// An owned device allocation (raw pointer + capacity), freed on drop
/// via its owning stream. Not tied to the stream by lifetime so it can
/// be cached alongside the stream inside [`CudaMatvecCache`]; the cache
/// declares its buffers BEFORE the stream so they drop first.
struct RawDevBuf {
    ptr: *mut c_void,
    cap_bytes: usize,
    raw_stream: *mut RslCudaStreamRaw,
    /// false: carved from a [`WeightArena`], which frees it (whole) — dropping this one
    /// frees nothing.
    owned: bool,
}

impl RawDevBuf {
    #[track_caller]
    fn alloc(stream: &CudaStream, n_bytes: usize) -> Option<Self> {
        if n_bytes == 0 {
            return None;
        }
        vram_diag_tag(std::panic::Location::caller());
        // SAFETY: FFI; null on failure.
        let ptr = unsafe { rsl_cuda_malloc_device(stream.raw(), n_bytes as u64) };
        vram_diag_untag();
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                cap_bytes: n_bytes,
                raw_stream: stream.raw(),
                owned: true,
            })
        }
    }
    /// `n_bytes` carved from `arena` (not freed on drop: the arena outlives it and frees
    /// it with everything else).
    fn from_arena(arena: &WeightArena, stream: &CudaStream, n_bytes: usize) -> Option<Self> {
        if n_bytes == 0 {
            return None;
        }
        // SAFETY: FFI on a live arena; null on failure.
        let ptr = unsafe { rsl_cuda_varena_alloc(arena.raw, n_bytes as u64) };
        (!ptr.is_null()).then(|| Self {
            ptr,
            cap_bytes: n_bytes,
            raw_stream: stream.raw(),
            owned: false,
        })
    }
    /// Upload `src` bytes (must be <= cap). Returns false on failure.
    fn upload(&mut self, src: &[u8]) -> bool {
        if src.len() > self.cap_bytes {
            return false;
        }
        // SAFETY: FFI; ptr is a live device allocation of cap_bytes.
        let rc = unsafe {
            rsl_cuda_memcpy_h2d(
                self.raw_stream,
                self.ptr,
                src.as_ptr() as *const c_void,
                src.len() as u64,
            )
        };
        rc == 0
    }
    /// Download `dst.len()` bytes into `dst` (must be <= cap).
    fn download(&self, dst: &mut [u8]) -> bool {
        if dst.len() > self.cap_bytes {
            return false;
        }
        // SAFETY: FFI; ptr is a live device allocation of cap_bytes.
        let rc = unsafe {
            rsl_cuda_memcpy_d2h(
                self.raw_stream,
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                dst.len() as u64,
            )
        };
        rc == 0
    }
    /// H2D copy of `src` into this buffer at `byte_offset` (for partial writes:
    /// the activation slab's sub-regions + a KV-mirror row). `byte_offset +
    /// src.len()` must be <= cap.
    fn upload_at(&mut self, byte_offset: usize, src: &[u8]) -> bool {
        if byte_offset + src.len() > self.cap_bytes {
            return false;
        }
        // SAFETY: dst is within the live cap_bytes allocation.
        let dst = unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void };
        let rc = unsafe {
            rsl_cuda_memcpy_h2d(
                self.raw_stream,
                dst,
                src.as_ptr() as *const c_void,
                src.len() as u64,
            )
        };
        rc == 0
    }
    /// D2H copy of `dst.len()` bytes from `byte_offset` into `dst`.
    fn download_at(&self, byte_offset: usize, dst: &mut [u8]) -> bool {
        if byte_offset + dst.len() > self.cap_bytes {
            return false;
        }
        // SAFETY: src is within the live cap_bytes allocation.
        let src = unsafe { (self.ptr as *const u8).add(byte_offset) as *const c_void };
        let rc = unsafe {
            rsl_cuda_memcpy_d2h(
                self.raw_stream,
                dst.as_mut_ptr() as *mut c_void,
                src,
                dst.len() as u64,
            )
        };
        rc == 0
    }
    /// Raw device pointer at `f32_offset` f32-elements into the buffer.
    fn f32_ptr_at(&self, f32_offset: usize) -> *mut f32 {
        // SAFETY: caller keeps the offset within cap_bytes.
        unsafe { (self.ptr as *mut f32).add(f32_offset) }
    }
    /// ASYNC H2D copy of `src` into this buffer at `byte_offset` (the graph
    /// path's non-synchronizing upload; pair with a stream sync). Returns false
    /// on a bad range / launch failure. (Feature 1b.)
    fn upload_at_async(&mut self, byte_offset: usize, src: &[u8]) -> bool {
        if byte_offset + src.len() > self.cap_bytes {
            return false;
        }
        // SAFETY: dst is within the live cap_bytes allocation.
        let dst = unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void };
        let rc = unsafe {
            rsl_cuda_memcpy_h2d_async(
                self.raw_stream,
                dst,
                src.as_ptr() as *const c_void,
                src.len() as u64,
            )
        };
        rc == 0
    }
    /// ASYNC D2H copy of `dst.len()` bytes from `byte_offset` into `dst` (the
    /// graph path's deferred drain, issued AFTER the post-launch stream sync, so
    /// the graph has already completed). Returns false on a bad range / launch
    /// failure. (Feature 1b.)
    fn download_at_async(&self, byte_offset: usize, dst: &mut [u8]) -> bool {
        if byte_offset + dst.len() > self.cap_bytes {
            return false;
        }
        // SAFETY: src is within the live cap_bytes allocation.
        let src = unsafe { (self.ptr as *const u8).add(byte_offset) as *const c_void };
        let rc = unsafe {
            rsl_cuda_memcpy_d2h_async(
                self.raw_stream,
                dst.as_mut_ptr() as *mut c_void,
                src,
                dst.len() as u64,
            )
        };
        rc == 0
    }
    /// ASYNC strided (2-D) D2H drain: `height` rows of `width_bytes`, this buffer's
    /// source rows strided by `src_pitch` bytes from `src_byte_offset`, into host
    /// `dst` whose rows are strided by `dst_pitch` bytes from `dst_byte_offset`. ONE
    /// call replaces a per-row `download_at_async` loop — used by the whole-step
    /// graph to coalesce the head-strided KV-mirror write-back (`n_kv_heads` per-head
    /// copies → 1) (T2). Bounds-checks the last row's end on both sides. Returns
    /// false on a bad range / launch failure.
    #[allow(clippy::too_many_arguments)]
    fn download_2d_at_async(
        &self,
        src_byte_offset: usize,
        src_pitch: usize,
        dst: &mut [u8],
        dst_byte_offset: usize,
        dst_pitch: usize,
        width_bytes: usize,
        height: usize,
    ) -> bool {
        if height == 0 || width_bytes == 0 {
            return true;
        }
        // The last row must end within both allocations.
        let src_end = src_byte_offset + (height - 1) * src_pitch + width_bytes;
        let dst_end = dst_byte_offset + (height - 1) * dst_pitch + width_bytes;
        if src_end > self.cap_bytes || dst_end > dst.len() {
            return false;
        }
        // SAFETY: both ranges validated above; raw ptrs avoid holding a slice borrow
        // across the FFI call.
        let src = unsafe { (self.ptr as *const u8).add(src_byte_offset) as *const c_void };
        let dptr = unsafe { dst.as_mut_ptr().add(dst_byte_offset) as *mut c_void };
        let rc = unsafe {
            rsl_cuda_memcpy_d2h_2d_async(
                self.raw_stream,
                dptr,
                dst_pitch as u64,
                src,
                src_pitch as u64,
                width_bytes as u64,
                height as u64,
            )
        };
        rc == 0
    }
}

impl Drop for RawDevBuf {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: ptr came from this stream's allocator; freed once.
            unsafe { rsl_cuda_free(self.raw_stream, self.ptr) };
        }
    }
}

/// A device allocation a caller outside this crate owns — a per-layer forward's
/// activations, K/V mirrors and norm weights ([`CudaMatvecCache::dev_alloc`]). Freed on
/// drop. Every use goes through the [`CudaMatvecCache`] whose stream allocated it, under
/// that cache's lock.
pub struct DevBuf {
    raw: RawDevBuf,
}

// SAFETY: a plain device address; it is only read or written by work queued on the
// owning cache's stream, behind that cache's mutex (as `CudaMatvecCache` itself).
unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    /// The allocation's device address.
    pub fn ptr(&self) -> *mut c_void {
        self.raw.ptr
    }
    /// The device address as floats.
    pub fn f32(&self) -> *mut f32 {
        self.raw.ptr as *mut f32
    }
    /// Element `i` (of `T`) of the allocation, as a device address.
    pub fn at<T>(&self, i: usize) -> *mut T {
        // SAFETY: address arithmetic only; callers keep `i` inside the allocation.
        unsafe { (self.raw.ptr as *mut T).add(i) }
    }
    pub fn len_bytes(&self) -> usize {
        self.raw.cap_bytes
    }
}

impl CudaMatvecCache {
    /// The stream every launch of this cache is queued on — pass it to the free kernel
    /// wrappers ([`rmsnorm_dev_f32`], [`add_f32`], ...) to order them with this cache's
    /// matvecs and GEMMs.
    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }

    /// `n_bytes` of uninitialized device memory on this cache's device.
    #[track_caller]
    pub fn dev_alloc(&self, n_bytes: usize) -> Option<DevBuf> {
        RawDevBuf::alloc(&self.stream, n_bytes).map(|raw| DevBuf { raw })
    }

    /// Copy `src` to `dst` at byte `off`, ordered on the stream (pageable `src`: the call
    /// returns once the bytes are staged, so `src` may be reused).
    pub fn dev_upload(&self, dst: &DevBuf, off: usize, src: &[u8]) -> bool {
        if off + src.len() > dst.raw.cap_bytes {
            return false;
        }
        if src.is_empty() {
            return true;
        }
        // SAFETY: FFI; the range is inside the allocation.
        unsafe {
            rsl_cuda_memcpy_h2d_async(
                self.stream.raw(),
                dst.at::<u8>(off) as *mut c_void,
                src.as_ptr() as *const c_void,
                src.len() as u64,
            ) == 0
        }
    }

    /// Write `bytes` bytes with `fill` and queue their copy to `dst` at byte `off`, ordered
    /// on the stream, through page-locked staging the cache keeps: the copy engine reads it
    /// directly — a pageable source goes through the driver's bounce buffer (~3 GB/s here)
    /// — and no fresh host pages are faulted in a call. The staging is rewritten only once
    /// its last copy has finished (the event recorded after it). Without page-locked
    /// memory, a pageable buffer and [`Self::dev_upload`].
    pub fn dev_upload_with(
        &mut self,
        dst: &DevBuf,
        off: usize,
        bytes: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> bool {
        if off + bytes > dst.raw.cap_bytes {
            return false;
        }
        if bytes == 0 {
            return true;
        }
        // SAFETY: FFI; the event is ours, recorded after the staging's last copy.
        if !self.up_stage.ev.is_null() && unsafe { rsl_cuda_event_sync(self.up_stage.ev) } != 0 {
            return false;
        }
        let Some(p) = PinnedBuf::ensure(&mut self.up_stage.buf, bytes) else {
            let mut v = vec![0u8; bytes];
            fill(&mut v);
            return self.dev_upload(dst, off, &v);
        };
        // SAFETY: `p` holds >= `bytes` page-locked bytes that no copy reads (synced above).
        fill(unsafe { std::slice::from_raw_parts_mut(p as *mut u8, bytes) });
        let raw = self.stream.raw();
        // SAFETY: FFI; the range is inside the allocation. The copy sets the thread's
        // current device to the stream's, so an event created after it is that device's.
        unsafe {
            if rsl_cuda_memcpy_h2d_async(raw, dst.at::<u8>(off) as *mut c_void, p, bytes as u64)
                != 0
            {
                return false;
            }
            if self.up_stage.ev.is_null() {
                self.up_stage.ev = rsl_cuda_event_create();
            }
            // No event: wait for the copy here instead (the staging is reused next call).
            if self.up_stage.ev.is_null() || rsl_cuda_event_record(self.up_stage.ev, raw) != 0 {
                return rsl_cuda_stream_sync(raw) == 0;
            }
        }
        true
    }

    /// Wait for the stream, then copy `dst.len()` bytes from `src` at byte `off`.
    pub fn dev_download(&self, src: &DevBuf, off: usize, dst: &mut [u8]) -> bool {
        if off + dst.len() > src.raw.cap_bytes {
            return false;
        }
        // SAFETY: FFI; the range is inside the allocation; the stream is drained first so
        // the copy reads finished results.
        unsafe {
            if rsl_cuda_stream_sync(self.stream.raw()) != 0 {
                return false;
            }
            rsl_cuda_memcpy_d2h(
                self.stream.raw(),
                dst.as_mut_ptr() as *mut c_void,
                src.at::<u8>(off) as *const c_void,
                dst.len() as u64,
            ) == 0
        }
    }

    /// `n_bytes` from `src` (byte `src_off`) to `dst` (byte `dst_off`), on the stream.
    pub fn dev_copy(
        &self,
        dst: &DevBuf,
        dst_off: usize,
        src: &DevBuf,
        src_off: usize,
        n_bytes: usize,
    ) -> bool {
        if dst_off + n_bytes > dst.raw.cap_bytes || src_off + n_bytes > src.raw.cap_bytes {
            return false;
        }
        // SAFETY: FFI; both ranges are inside their allocations.
        unsafe {
            rsl_cuda_memcpy_d2d_async(
                self.stream.raw(),
                dst.at::<u8>(dst_off) as *mut c_void,
                src.at::<u8>(src_off) as *const c_void,
                n_bytes as u64,
            ) == 0
        }
    }

    /// Size the split-KV decode attention's partials for `n_heads` x `head_dim`
    /// ([`flash_attn_decode_f16_dpos`] takes its split-KV kernels only where they are).
    pub fn ensure_decode_attn_scratch(&self, n_heads: usize, head_dim: usize) -> bool {
        // SAFETY: FFI on the live stream; allocates (or keeps) the stream's scratch.
        unsafe {
            rsl_cuda_ensure_fd_scratch(self.stream.raw(), n_heads as c_int, head_dim as c_int) == 0
        }
    }

    /// Wait for everything queued on the stream; false if a launch failed.
    pub fn dev_sync(&self) -> bool {
        // SAFETY: FFI on the live stream.
        unsafe { rsl_cuda_stream_sync(self.stream.raw()) == 0 }
    }

    /// While the returned scope lives, launches on THIS thread skip the per-launch device
    /// sync (`rsl_cuda_check`); the owner syncs ([`Self::dev_sync`] /
    /// [`Self::dev_download`]) before reading results.
    pub fn no_sync_scope(&self) -> NoSyncScope {
        NoSyncScope(NoSyncGuard::new())
    }
}

/// [`CudaMatvecCache::no_sync_scope`]'s guard.
pub struct NoSyncScope(#[allow(dead_code)] NoSyncGuard);

/// A launch sequence a caller outside this crate captured on a cache's stream
/// ([`CudaMatvecCache::capture_seq`]) — a per-layer forward's decode step — replayed by
/// [`CudaMatvecCache::launch_seq`]. Everything the launches baked (buffers, weights,
/// shapes) must still hold when it is replayed: key it on them and on
/// [`CudaMatvecCache::graph_epoch`].
pub struct SeqGraph {
    exec: CudaGraphExecHandle,
}

impl CudaMatvecCache {
    /// Capture what `f` queues on this cache's stream into a graph instead of running
    /// it. `None` — nothing ran, the stream is back to normal — if `f` returned false or
    /// queued something a capture cannot hold (an allocation, a free, a sync, a weight
    /// not yet uploaded: run the sequence eagerly once first).
    pub fn capture_seq(&mut self, f: impl FnOnce(&mut Self) -> bool) -> Option<SeqGraph> {
        if !graph_begin_capture(&self.stream) {
            return None;
        }
        let ok = f(self);
        let graph = graph_end_capture(&self.stream)?;
        // SAFETY: `graph` came from the capture just ended; destroyed once, after the
        // instantiated executable (independent of it) is made.
        unsafe {
            let exec = if ok { graph_instantiate(graph) } else { None };
            graph_destroy(graph);
            exec.map(|exec| SeqGraph { exec })
        }
    }

    /// Replay `g` on this cache's stream (async). False if the launch failed.
    pub fn launch_seq(&self, g: &SeqGraph) -> bool {
        // SAFETY: `g.exec` is a live executable instantiated on this cache's device.
        unsafe { graph_launch(&g.exec, &self.stream) }
    }

    /// Changes whenever something a captured sequence may have baked moved: a weight's
    /// device copy (evicted, re-uploaded, the cache cleared), a dispatch setting
    /// (`rsl_cuda_cfg_epoch`), a device free through the counted allocator.
    pub fn graph_epoch(&self) -> u64 {
        // SAFETY: FFI reads of two counters.
        let (f, c) = unsafe { (rsl_cuda_free_gen(), rsl_cuda_cfg_epoch()) };
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in [self.weights_epoch, f, c] {
            h = (h ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }
}

/// The device's weights carved from ONE address range whose pages are mapped as it grows
/// (`rsl_cuda_varena_*`, CUDA virtual memory management). A cudaMalloc per weight took
/// whole 2 MiB pages each: Qwen3-4B Q4_K_M's 253 matrices wasted 185 MiB of VRAM that
/// way, Qwen3-0.6B Q8_0's 226 MiB, a MoE's per-expert copies far more. Freed as a whole
/// on drop (a model reload), after the device is idle. `RUSTLLAMA_WEIGHT_ARENA=0`, or no
/// VMM support, = a cudaMalloc per weight again.
struct WeightArena {
    raw: *mut c_void,
}

impl WeightArena {
    fn new(stream: &CudaStream) -> Option<Self> {
        // SAFETY: FFI; null when the driver has no VMM or the arena is switched off.
        let raw = unsafe { rsl_cuda_varena_create(stream.raw()) };
        (!raw.is_null()).then_some(Self { raw })
    }
    /// (carved, mapped) bytes.
    fn usage(&self) -> (u64, u64) {
        // SAFETY: FFI on a live arena.
        unsafe {
            (
                rsl_cuda_varena_used(self.raw),
                rsl_cuda_varena_mapped(self.raw),
            )
        }
    }
}

impl Drop for WeightArena {
    fn drop(&mut self) {
        // SAFETY: created by rsl_cuda_varena_create; destroyed once. Every RawDevBuf carved
        // from it is dropped first (the cache declares `weights` ahead of the arena, and
        // `clear` empties `weights` before it drops the arena).
        unsafe { rsl_cuda_varena_destroy(self.raw) };
    }
}

#[inline]
fn dn_f32_bytes(s: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding/invalid bit-patterns as bytes; len is exact.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}
#[inline]
fn dn_f32_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    // SAFETY: as above; exclusive borrow preserved.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

// ============================================================
// PP-0 — multi-GPU peer transport (pipeline-stage handoff + TP collectives).
// ============================================================

/// Best-effort enable of direct P2P so `accessing_dev` can read `peer_dev`'s
/// memory (NVLink/PCIe). Returns true if direct peer access is now enabled, false
/// if the pair doesn't support it (a peer copy still works, staged through host) or
/// on any error. Idempotent. Same device → true.
pub fn enable_peer_access(accessing_dev: u32, peer_dev: u32) -> bool {
    // SAFETY: FFI; the C side validates the device indices.
    unsafe { rsl_cuda_enable_peer_access(accessing_dev as c_int, peer_dev as c_int) == 0 }
}

/// Async peer copy of `n_bytes` from `src` (resident on `src_dev`) to `dst`
/// (resident on `dst_dev`) on `stream`. Correct whether or not peer access was
/// enabled (CUDA stages through host when it wasn't). Non-synchronizing — pair with
/// a stream sync. Returns true on success.
///
/// SAFETY: `dst`/`src` must be live device allocations of ≥ `n_bytes` on the named
/// devices for the duration of the (async) copy.
pub unsafe fn peer_memcpy(
    stream: &CudaStream,
    dst: *mut c_void,
    dst_dev: u32,
    src: *const c_void,
    src_dev: u32,
    n_bytes: usize,
) -> bool {
    rsl_cuda_memcpy_peer(
        stream.raw(),
        dst,
        dst_dev as c_int,
        src,
        src_dev as c_int,
        n_bytes as u64,
    ) == 0
}

/// PP-0 parity self-check: round-trip a buffer through `peer_memcpy`. On a
/// single-GPU box `src_dev == dst_dev == device_index`, so this validates the API +
/// exact byte fidelity (the only part verifiable without a 2nd GPU); on real
/// multi-GPU the identical call exercises P2P transport. Returns
/// `(passed, worst_abs_diff)`, or `None` if the device/stream/alloc fails.
pub fn peer_copy_self_check(device_index: u32) -> Option<(bool, f32)> {
    let stream = CudaStream::create(device_index)?;
    let _ = enable_peer_access(device_index, device_index); // no-op (same dev); exercises the path
    let n = 4096usize;
    let src: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 7.0).collect();
    let nbytes = n * 4;
    let mut src_dev = RawDevBuf::alloc(&stream, nbytes)?;
    let dst_dev = RawDevBuf::alloc(&stream, nbytes)?;
    if !src_dev.upload(dn_f32_bytes(&src)) {
        return None;
    }
    // SAFETY: both buffers are live, sized nbytes, on device_index.
    let ok = unsafe {
        peer_memcpy(
            &stream,
            dst_dev.ptr,
            device_index,
            src_dev.ptr as *const c_void,
            device_index,
            nbytes,
        )
    };
    if !ok {
        return Some((false, f32::INFINITY));
    }
    // SAFETY: FFI; blocks until the async peer copy completes.
    unsafe {
        rsl_cuda_stream_sync(stream.raw());
    }
    let mut out = vec![0f32; n];
    if !dst_dev.download(dn_f32_bytes_mut(&mut out)) {
        return None;
    }
    let worst = src
        .iter()
        .zip(&out)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    Some((worst == 0.0, worst))
}

// ============================================================
// TP-1 — multi-GPU collectives (all-reduce / all-gather), hand-rolled over the
// PP-0 peer transport + the on-device add_f32 kernel. No NCCL/oneCCL dependency
// (clean-room, owns its whole compute stack). These are the building blocks of
// tensor parallelism: a row-parallel matmul produces a per-device PARTIAL that an
// all-reduce SUMS to the final output; head-parallel attention produces per-device
// head outputs that an all-gather CONCATENATES before the O-projection.
// ============================================================

/// In-place all-reduce (SUM) across `bufs` — one device buffer per participating
/// GPU, each `n` f32s. STAR schedule: every non-root buffer is peer-copied into a
/// scratch on `bufs[0]`'s device and added into `bufs[0]` (the running sum), then
/// the sum is broadcast back to every buffer. After the call EVERY buffer holds the
/// element-wise sum. All work is enqueued on the ONE root stream, so stream
/// ordering (not explicit syncs) sequences each copy before its add + reuse of the
/// scratch. `stream` MUST be on `bufs[0]`'s device. Returns false on any
/// peer/add/alloc/sync failure.
///
/// SAFETY: each `(dev, ptr)` must be a live device allocation of >= `n` f32s on its
/// named device for the duration of the (async) collective.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn all_reduce_sum_f32(stream: &CudaStream, bufs: &[(u32, *mut f32)], n: usize) -> bool {
    if bufs.is_empty() || n == 0 {
        return false;
    }
    if bufs.len() == 1 {
        return true; // a single participant is already "reduced"
    }
    let root_dev = bufs[0].0;
    let root = bufs[0].1;
    let nbytes = n * 4;
    let Some(scratch) = RawDevBuf::alloc(stream, nbytes) else {
        return false;
    };
    // Reduce every other buffer into the root (copy → add on one stream = ordered).
    for &(dev, ptr) in &bufs[1..] {
        if !peer_memcpy(
            stream,
            scratch.ptr,
            root_dev,
            ptr as *const c_void,
            dev,
            nbytes,
        ) {
            return false;
        }
        if add_f32(stream, root, scratch.ptr as *const f32, n).is_err() {
            return false;
        }
    }
    // Broadcast the sum back to every other buffer.
    for &(dev, ptr) in &bufs[1..] {
        if !peer_memcpy(
            stream,
            ptr as *mut c_void,
            dev,
            root as *const c_void,
            root_dev,
            nbytes,
        ) {
            return false;
        }
    }
    rsl_cuda_stream_sync(stream.raw()) == 0
}

/// All-gather: concatenate each input chunk (`ins[i]`, `n` f32s) into every
/// participant's output slab (`outs[d]`, `ins.len()*n` f32s), chunk `i` at f32
/// offset `i*n`. Pure peer-copy (no reduce) → bit-exact. `ins.len()` must equal
/// `outs.len()` (one in-chunk + one out-slab per participant). The single `stream`
/// drives every copy (`cudaMemcpyPeerAsync` is correct cross-device from one
/// stream). Returns false on any failure.
///
/// SAFETY: each `ins[i]` is a live alloc of >= `n` f32s and each `outs[d]` of >=
/// `ins.len()*n` f32s on their named devices for the call's duration.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn all_gather_f32(
    stream: &CudaStream,
    ins: &[(u32, *const f32)],
    outs: &[(u32, *mut f32)],
    n: usize,
) -> bool {
    let k = ins.len();
    if k == 0 || k != outs.len() || n == 0 {
        return false;
    }
    let nbytes = n * 4;
    for &(ddev, dptr) in outs {
        for (i, &(sdev, sptr)) in ins.iter().enumerate() {
            let dst = (dptr as *mut u8).add(i * nbytes) as *mut c_void;
            if !peer_memcpy(stream, dst, ddev, sptr as *const c_void, sdev, nbytes) {
                return false;
            }
        }
    }
    rsl_cuda_stream_sync(stream.raw()) == 0
}

/// TP-1 parity self-check: all-reduce (SUM). Builds K=3 partials of N f32 on
/// `device_index` (so a single-GPU box validates the reduction ALGEBRA + the
/// peer/add plumbing via self-copies; the real cross-device sum is confirmed on
/// 2+ GPU HW), runs [`all_reduce_sum_f32`], and checks EVERY participant's result
/// (first + last, covering the reduce and the broadcast legs) against the CPU
/// reference sum. Returns `(passed, worst_abs_diff)`, or `None` on setup failure.
pub fn collective_all_reduce_self_check(device_index: u32) -> Option<(bool, f32)> {
    // Drain any stale cudaGetLastError latch (e.g. cudaErrorInvalidDevice from an
    // enumeration probe on this thread) so it isn't misattributed to the add/sync
    // inside the reduce → a false MISCOMPUTE (worst_abs=inf) on a 1-GPU box.
    clear_last_error();
    let stream = CudaStream::create(device_index)?;
    let _ = enable_peer_access(device_index, device_index); // no-op same-dev; exercises the path
    let k = 3usize;
    let n = 2048usize;
    let nbytes = n * 4;
    let parts: Vec<Vec<f32>> = (0..k)
        .map(|p| {
            (0..n)
                .map(|i| ((i + p * 7) as f32) * 0.25 - p as f32)
                .collect()
        })
        .collect();
    let mut reference = vec![0f32; n];
    for p in &parts {
        for (r, &v) in reference.iter_mut().zip(p) {
            *r += v;
        }
    }
    let mut bufs_raw: Vec<RawDevBuf> = Vec::with_capacity(k);
    for p in &parts {
        let mut b = RawDevBuf::alloc(&stream, nbytes)?;
        if !b.upload(dn_f32_bytes(p)) {
            return None;
        }
        bufs_raw.push(b);
    }
    let bufs: Vec<(u32, *mut f32)> = bufs_raw
        .iter()
        .map(|b| (device_index, b.ptr as *mut f32))
        .collect();
    // SAFETY: all buffers are live, N f32, on device_index for this call.
    if !unsafe { all_reduce_sum_f32(&stream, &bufs, n) } {
        return Some((false, f32::INFINITY));
    }
    let mut worst = 0f32;
    for idx in [0usize, k - 1] {
        let mut out = vec![0f32; n];
        if !bufs_raw[idx].download(dn_f32_bytes_mut(&mut out)) {
            return None;
        }
        for (a, b) in out.iter().zip(&reference) {
            worst = worst.max((a - b).abs());
        }
    }
    Some((worst <= 1e-3, worst))
}

/// TP-1 parity self-check: all-gather. Builds K=3 input chunks of N f32 + K output
/// slabs (K*N each) on `device_index`, runs [`all_gather_f32`], and checks the
/// gathered slabs bit-exact against the host concatenation. Single-GPU validates
/// the concat-placement algebra + plumbing; real P2P gather on 2+ GPU HW. Returns
/// `(passed, worst_abs_diff)`, or `None` on setup failure.
pub fn collective_all_gather_self_check(device_index: u32) -> Option<(bool, f32)> {
    clear_last_error(); // drop a stale latch (see all_reduce self-check) → no false inf
    let stream = CudaStream::create(device_index)?;
    let _ = enable_peer_access(device_index, device_index);
    let k = 3usize;
    let n = 1024usize;
    let nbytes = n * 4;
    let ins_host: Vec<Vec<f32>> = (0..k)
        .map(|p| (0..n).map(|i| ((i + p * 11) as f32) * 0.1).collect())
        .collect();
    let mut reference: Vec<f32> = Vec::with_capacity(k * n);
    for p in &ins_host {
        reference.extend_from_slice(p);
    }
    let mut in_bufs: Vec<RawDevBuf> = Vec::with_capacity(k);
    for p in &ins_host {
        let mut b = RawDevBuf::alloc(&stream, nbytes)?;
        if !b.upload(dn_f32_bytes(p)) {
            return None;
        }
        in_bufs.push(b);
    }
    let mut out_bufs: Vec<RawDevBuf> = Vec::with_capacity(k);
    for _ in 0..k {
        out_bufs.push(RawDevBuf::alloc(&stream, k * nbytes)?);
    }
    let ins: Vec<(u32, *const f32)> = in_bufs
        .iter()
        .map(|b| (device_index, b.ptr as *const f32))
        .collect();
    let outs: Vec<(u32, *mut f32)> = out_bufs
        .iter()
        .map(|b| (device_index, b.ptr as *mut f32))
        .collect();
    // SAFETY: ins are N-f32 live allocs, outs are K*N-f32 live allocs, on device.
    if !unsafe { all_gather_f32(&stream, &ins, &outs, n) } {
        return Some((false, f32::INFINITY));
    }
    let mut worst = 0f32;
    for idx in [0usize, k - 1] {
        let mut out = vec![0f32; k * n];
        if !out_bufs[idx].download(dn_f32_bytes_mut(&mut out)) {
            return None;
        }
        for (a, b) in out.iter().zip(&reference) {
            worst = worst.max((a - b).abs());
        }
    }
    Some((worst == 0.0, worst))
}

/// C1 — resident-state Gated-DeltaNet DECODE cache. Holds each SSM layer's
/// recurrent state S (`n_v_heads * head_qk_dim * head_v_dim` f32) RESIDENT in
/// device memory across decoded tokens + reusable per-token I/O scratch. The
/// recurrence is memory-bound on S (~2 MiB/head), so keeping S resident and
/// running the step at device bandwidth beats the CPU per-head path — but ONLY
/// because S never leaves the device on the hot path. Host-authoritative
/// coherence: the caller passes `upload_state = Some(host S)` on the FIRST step
/// after any host write (prefill / restore / reset, tracked by the accel seam),
/// and calls [`download_state`](Self::download_state) to refresh host S at the
/// (rare) snapshot / serialize points. Reset on model load (drops all buffers).
pub struct CudaDeltaNetCache {
    stream: CudaStream,
    states: Vec<Option<RawDevBuf>>, // per layer: [n_v_heads*qk*vd] f32, RESIDENT
    d_qkv: Option<RawDevBuf>,
    d_gate: Option<RawDevBuf>,
    d_decay: Option<RawDevBuf>,
    d_beta: Option<RawDevBuf>,
    d_norm: Option<RawDevBuf>,
    d_out: Option<RawDevBuf>,
}

// SAFETY: the raw device/stream pointers are only ever used behind the global
// `Mutex<CudaDeltaNetCache>` (one thread at a time), exactly as `CudaMatvecCache`.
unsafe impl Send for CudaDeltaNetCache {}

impl CudaDeltaNetCache {
    pub fn new(device_index: u32) -> Option<Self> {
        Some(Self {
            stream: CudaStream::create(device_index)?,
            states: Vec::new(),
            d_qkv: None,
            d_gate: None,
            d_decay: None,
            d_beta: None,
            d_norm: None,
            d_out: None,
        })
    }

    #[track_caller]
    fn ensure_scratch(buf: &mut Option<RawDevBuf>, stream: &CudaStream, n_bytes: usize) -> bool {
        if buf.as_ref().map_or(true, |b| b.cap_bytes < n_bytes) {
            *buf = RawDevBuf::alloc(stream, n_bytes);
        }
        buf.is_some()
    }

    /// Ensure layer `li`'s resident state buffer exists (zeroed on first alloc).
    fn ensure_state(&mut self, li: usize, elems: usize) -> bool {
        if self.states.len() <= li {
            self.states.resize_with(li + 1, || None);
        }
        let need = elems * 4;
        if self.states[li]
            .as_ref()
            .map_or(true, |b| b.cap_bytes < need)
        {
            let mut b = match RawDevBuf::alloc(&self.stream, need) {
                Some(b) => b,
                None => return false,
            };
            if !b.upload(&vec![0u8; need]) {
                return false;
            }
            self.states[li] = Some(b);
        }
        self.states[li].is_some()
    }

    /// One resident-state decode step for SSM layer `li`. `upload_state` is
    /// `Some(host S)` when the device copy is stale and must be refreshed before
    /// the step (None on the hot path). On success `out` holds v_out for all heads
    /// and the device state is updated in place. Returns false (caller falls back
    /// to the CPU recurrence) on any alloc/transfer/kernel miss or `qk != vd`.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        li: usize,
        qkv_conv: &[f32],
        gate: &[f32],
        decay: &[f32],
        beta: &[f32],
        ssm_norm: &[f32],
        out: &mut [f32],
        upload_state: Option<&[f32]>,
        n_v_heads: usize,
        n_qk_heads: usize,
        qk: usize,
        vd: usize,
        q_block: usize,
        k_block: usize,
        rms_eps: f32,
    ) -> bool {
        if qk != vd || n_qk_heads == 0 || n_v_heads == 0 || n_v_heads % n_qk_heads != 0 {
            return false;
        }
        let state_elems = n_v_heads * qk * vd;
        if out.len() != n_v_heads * vd {
            return false;
        }
        if !self.ensure_state(li, state_elems) {
            return false;
        }
        if let Some(hs) = upload_state {
            if hs.len() != state_elems
                || !self.states[li].as_mut().unwrap().upload(dn_f32_bytes(hs))
            {
                return false;
            }
        }
        if !Self::ensure_scratch(
            &mut self.d_qkv,
            &self.stream,
            std::mem::size_of_val(qkv_conv),
        ) || !Self::ensure_scratch(&mut self.d_gate, &self.stream, std::mem::size_of_val(gate))
            || !Self::ensure_scratch(
                &mut self.d_decay,
                &self.stream,
                std::mem::size_of_val(decay),
            )
            || !Self::ensure_scratch(&mut self.d_beta, &self.stream, std::mem::size_of_val(beta))
            || !Self::ensure_scratch(
                &mut self.d_norm,
                &self.stream,
                std::mem::size_of_val(ssm_norm),
            )
            || !Self::ensure_scratch(&mut self.d_out, &self.stream, std::mem::size_of_val(out))
        {
            return false;
        }
        if !self.d_qkv.as_mut().unwrap().upload(dn_f32_bytes(qkv_conv))
            || !self.d_gate.as_mut().unwrap().upload(dn_f32_bytes(gate))
            || !self.d_decay.as_mut().unwrap().upload(dn_f32_bytes(decay))
            || !self.d_beta.as_mut().unwrap().upload(dn_f32_bytes(beta))
            || !self.d_norm.as_mut().unwrap().upload(dn_f32_bytes(ssm_norm))
        {
            return false;
        }
        // SAFETY: all pointers are live device allocations sized to the dims; the
        // wrapper syncs (rsl_cuda_check) before returning, so the download below
        // reads completed results.
        let rc = unsafe {
            rsl_cuda_delta_net_step_f32(
                self.stream.raw(),
                self.d_qkv.as_ref().unwrap().f32_ptr_at(0) as *const f32,
                self.d_gate.as_ref().unwrap().f32_ptr_at(0) as *const f32,
                self.d_decay.as_ref().unwrap().f32_ptr_at(0) as *const f32,
                self.d_beta.as_ref().unwrap().f32_ptr_at(0) as *const f32,
                self.d_norm.as_ref().unwrap().f32_ptr_at(0) as *const f32,
                self.states[li].as_ref().unwrap().f32_ptr_at(0),
                self.d_out.as_ref().unwrap().f32_ptr_at(0),
                n_v_heads as c_int,
                n_qk_heads as c_int,
                qk as c_int,
                vd as c_int,
                q_block as c_int,
                k_block as c_int,
                rms_eps,
            )
        };
        if rc != 0 {
            return false;
        }
        self.d_out.as_ref().unwrap().download(dn_f32_bytes_mut(out))
    }

    /// D2H layer `li`'s resident state into `host` (snapshot / serialize). Returns
    /// false when the layer has no resident buffer (nothing to sync).
    pub fn download_state(&self, li: usize, host: &mut [f32]) -> bool {
        match self.states.get(li).and_then(|o| o.as_ref()) {
            Some(b) if b.cap_bytes >= std::mem::size_of_val(host) => {
                b.download(dn_f32_bytes_mut(host))
            }
            _ => false,
        }
    }

    /// Whether layer `li` currently holds a resident state buffer.
    pub fn has_state(&self, li: usize) -> bool {
        self.states.get(li).map(|o| o.is_some()).unwrap_or(false)
    }

    /// Drop all resident state + scratch (model load / device reset).
    pub fn reset(&mut self) {
        self.states.clear();
        self.d_qkv = None;
        self.d_gate = None;
        self.d_decay = None;
        self.d_beta = None;
        self.d_norm = None;
        self.d_out = None;
    }
}

/// An instantiated CUDA graph executable (`cudaGraphExec_t`) for the Feature-1b
/// device-resident attention block, cached per layer in [`CudaMatvecCache`].
/// Opaque `*mut c_void` handle; freed once on drop via the FFI. The exec is
/// refreshed every decode step (re-captured graph → `exec_update`, or
/// re-instantiate) so it never holds a stale device pointer — but it is still
/// destroyed on model reload (`clear`) and on an attention-shape change.
struct CudaGraphExecHandle {
    exec: *mut c_void,
}

impl Drop for CudaGraphExecHandle {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            // SAFETY: `exec` came from rsl_cuda_graph_instantiate; freed once.
            unsafe { rsl_cuda_graph_exec_destroy(self.exec) };
        }
    }
}

// SAFETY: driven from the single owning worker thread, like CudaStream — the
// handle is never shared concurrently.
unsafe impl Send for CudaGraphExecHandle {}

/// Process-/model-lifetime device-resident weight cache + scratch for
/// the packed-matvec CUDA dispatch. See the module comment above.
pub struct CudaMatvecCache {
    // Declared before `stream` so buffers drop (and free) first.
    weights: HashMap<usize, RawDevBuf>,
    /// Where `weights` are carved from when the cache is not streaming layers (declared
    /// after `weights`: dropped after every buffer carved from it). `None` until the first
    /// upload; `weight_arena_off` once creating it failed (no VMM) — then a cudaMalloc each.
    weight_arena: Option<WeightArena>,
    weight_arena_off: bool,
    x_scratch: Option<RawDevBuf>,
    out_scratch: Option<RawDevBuf>,
    /// Page-locked landing buffer of the chunked large-matvec download.
    pinned_out: Option<PinnedBuf>,
    up_stage: UploadStage,
    // Grouped Q4_K expert-FFN scratch (decode fast path): intermediate
    // ff [n_pick*d_ff], the three expert device-ptr arrays packed back-to-back
    // [3*n_pick ptrs], and the routing weights [n_pick].
    ff_scratch: Option<RawDevBuf>,
    ptr_scratch: Option<RawDevBuf>,
    wt_scratch: Option<RawDevBuf>,
    // #2 on-device activation-residency decode (decode_attn_block_f32): a
    // persistent per-layer F32 KV mirror (same role as CudaAttnContext's, but on
    // THIS cache's stream so the whole attention block runs ordered on one
    // stream) + reusable activation/norm scratch. Allocated lazily on first use.
    attn_k_mirror: Vec<Option<RawDevBuf>>,
    attn_v_mirror: Vec<Option<RawDevBuf>>,
    attn_valid_len: Vec<u32>,
    attn_mirror_ctx: (u32, u32, u32, u32), // (n_layers, n_kv_heads*head_dim, max_ctx, f16?) — rebuild on change
    attn_act: Option<RawDevBuf>, // activation slab: hidden|h_norm|q|k|v|attn_out|o|h_norm2
    attn_norms: Option<RawDevBuf>, // norm-weight slab: attn_norm|post_norm|q_norm|k_norm|inv_freq
    /// Whether `attn_norms` currently holds the N-LAYER resident layout the whole-step graphs
    /// replay against (layer i's norms at `i * norm_floats`). The per-layer eager / per-layer-
    /// graph blocks reuse SLOT 0 of the same slab for whichever layer they run, which silently
    /// replaced layer 0's norms under a persistent step graph (second request on a server:
    /// eager prefill, then the step graph's fast path decoded with the last layer's norms in
    /// layer 0 => garbage). Every slot-0 writer clears this; a step graph re-uploads when clear.
    step_norms_resident: bool,
    /// Host K-slab base address each layer's device KV mirror was last bound to
    /// (0 = unbound). See [`Self::bind_attn_kv`].
    attn_kv_ident: Vec<usize>,
    /// Per mirror slot, the host slabs it holds rows for that they lack ([`LazyKvSlot`]);
    /// `None` = the host has every row the mirror does, or the slot is unbound.
    attn_lazy: Vec<Option<LazyKvSlot>>,
    /// Set by the caller around one decode step / prefill block: skip its host K/V drain
    /// where [`Self::lazy_ok`] allows, recording the slot in `attn_lazy` instead.
    kv_lazy: bool,
    /// The RoPE pair layout of the model whose layers the next block / step graph runs:
    /// INTERLEAVED (2j, 2j + 1) — a llama-family GGUF's q / k rows as stored — or
    /// half-split (j, j + head_dim / 2). Set by the caller with every call
    /// ([`Self::set_rope_il`]); a kernel argument, so part of each captured graph's key.
    rope_il: bool,
    /// Decode step graph host drain: device staging the captured gather node fills with
    /// this token's K then V row of every layer (`[2 * n_layers, d_kv]`, mirror dtype),
    /// the device table of mirror base pointers it reads, the reused host landing buffer
    /// (staging bytes then the hidden row), and whether the CURRENT exec has the node.
    step_kv_stage: Option<RawDevBuf>,
    step_kv_table: Option<RawDevBuf>,
    /// Decode step graph, MoE layers: the device tables of every expert's gate | up |
    /// down matrix address (`3 * n_exp` pointers per MoE layer) the indexed expert
    /// kernels read through the device-side picks. Rebuilt on each capture.
    step_moe_table: Option<RawDevBuf>,
    /// Decode step graph, host-expert MoE layers ([`StepMoe::host`]): the hook the
    /// call in flight installs, every node argument the current exec names (rebuilt
    /// with it), and the page-locked io slab they share (`x | picks | y`, one layer at a
    /// time — the stream runs them in order).
    step_host_hook: Box<HostMoeHook>,
    step_host_nodes: Vec<Box<HostMoeNode>>,
    step_host_io: Option<PinnedBuf>,
    /// MoE prefill FFN slab ([`Self::moe_ffn_prefill`]): rows, expert-sorted rows,
    /// gate / act / down scratch, the shared expert's output, the routing tables.
    moe_pf_slab: Option<RawDevBuf>,
    /// The routed experts of device-resident MoE prefill layers (`[n, top_k]` each) not
    /// yet taken by `accel` for the expert-usage learning.
    moe_pf_ids: Vec<i32>,
    /// Device-sorted layers' picks still on their way down (see [`MoePickSlot`]).
    moe_pf_picks: Vec<MoePickSlot>,
    /// Device-sorted MoE prefill: per MoE layer (keyed by its down-experts tensor), every
    /// expert's gate | up | down device address (`3 * n_exp`), the `weights_epoch` they
    /// were last resolved at, and their device copy, which the grouped launches index by
    /// expert id.
    moe_pf_tabs: HashMap<usize, (u64, Vec<u64>, Option<RawDevBuf>)>,
    /// Prefill of a host-expert MoE layer ([`StepMoe::host`]): the staging buffer its
    /// expert tensors are copied into (reserved at load, [`Self::reserve_moe_stage`]),
    /// the layer (its down-experts key) whose copy the block in flight has queued with
    /// its stager job (0 = a direct copy), whether the sources are page-locked (direct
    /// copies) and else the stager that bounces them through a page-locked ring.
    moe_stage: Option<RawDevBuf>,
    moe_stage_queued: Option<(usize, u64)>,
    moe_stage_direct: bool,
    moe_stager: Option<MoeStager>,
    /// Bumped on every insert into / removal from `weights`: while it holds, every key
    /// still resolves to the same device buffer.
    weights_epoch: u64,
    /// `step_weights_id` memo: (fingerprint of the layers' host keys + sizes, the
    /// `weights_epoch` it was computed at, the id). A MoE step names `3 * n_exp`
    /// expert matrices per layer; this keeps the per-token check to the whole tensors.
    step_wid_memo: Option<(u64, u64, u64)>,
    step_kv_host: Vec<u32>,
    step_kv_gather_live: bool,
    /// The last decode step's K/V scatter on the drain helper (reads `step_kv_host`,
    /// writes the caller's host slabs) — joined before the next step / prefill job /
    /// mirror re-seed on this cache, and by the caller before the token ends.
    decode_drain: Option<KvDrainJoin>,
    /// The last prefill block's K/V drain, left running past the block (see
    /// [`prefill_kv_drain_defer`]): the join, the `prefill_kv_stage` slot it reads, and
    /// the K slab it writes (its base address). Joined with the decode drain.
    prefill_drain: Option<(KvDrainJoin, usize, usize)>,
    /// The caller joins [`Self::join_decode_drain`] before the host slabs are touched
    /// again: the decode step may leave its scatter running (`set_decode_scatter_async`).
    decode_scatter_async: bool,
    /// Host-KV identity epoch the device KV mirrors were last validated under (see
    /// [`Self::sync_attn_kv`]). 0 = never bound.
    attn_kv_epoch: u64,
    // Feature 1b: one cached CUDA-graph executable per layer for the graph-mode
    // attention block (`decode_attn_block_f32_graph`). `None` until the first
    // graph capture for that layer instantiates it; refreshed every step via
    // exec_update. Sized to n_layers (rebuilt on a layer-count change); dropped
    // (execs destroyed) on model reload via `clear`.
    attn_graph_exec: Vec<Option<CudaGraphExecHandle>>,
    // T2 (B1): the ONE cached executable graph for the WHOLE-DECODE-STEP graph —
    // every dense layer's chain captured into a single graph and replayed with one
    // launch + one `stream_sync` per token (vs the per-layer graph's one of each
    // PER layer). `None` until the first step-graph launch; invalidated alongside
    // `attn_graph_exec` on a mirror-ctx change and on `clear`.
    step_graph_exec: Option<CudaGraphExecHandle>,
    // PERSISTENT capture-once step graph: the topology key `step_graph_exec` was
    // captured under. When it matches on the next token, the graph is REPLAYED
    // without re-capture — only the device `d_pos` changes (vs the old path's
    // per-token re-capture + `graph_exec_update`, which regressed −34%). Fields =
    // everything the capture bakes that identifies the layer chain:
    // (n_layers, d_kv, max_ctx, d_ff, has_q_norm, has_k_norm). Per-layer window /
    // softcap are MODEL-CONSTANT, so a model reload (`clear`) or a mirror-ctx
    // realloc — both of which also drop `step_graph_exec` — invalidates the graph.
    // The trailing u64 is the identity of the DEVICE weight buffers the graph baked
    // (`step_weights_id`): this cache is one process-global object, so a second loaded
    // model of the same shape must not replay a graph that points at the first one's
    // weights, and neither may a weight that was re-uploaded to a new device address.
    step_graph_key: Option<(usize, usize, usize, usize, bool, bool, u64)>,
    // T-prefill-graph: the ONE cached executable graph for the WHOLE-PREFILL-STEP
    // graph — every dense layer's BATCHED (n_new>1) attention+FFN chain captured
    // into a single graph and replayed with one launch + one `stream_sync` for the
    // whole chunk (vs the eager prefill block's synchronous per-layer K/V D2H). The
    // prefill graph bakes `kv_len_base` into its scatter/flash launch args, so it is
    // captured ONLY at `kv_len_base==0` (the first chunk) and keyed on the chunk
    // shape so repeated same-size first-chunk prefills (the bench + short-prompt
    // serving) REPLAY it. `None` until the first prefill-step-graph launch;
    // invalidated alongside `step_graph_exec` on a mirror-ctx change and on `clear`.
    prefill_step_graph_exec: Option<CudaGraphExecHandle>,
    // Topology key the `prefill_step_graph_exec` was captured under; a mismatch
    // re-captures. Fields = everything the capture bakes that is NOT the shared
    // resident mirror: (n_layers, n_new, d_ff, has_q_norm, has_k_norm). `kv_len_base`
    // is always 0 for a captured prefill graph (the engage precondition), so it is
    // not in the key.
    prefill_step_graph_key: Option<(usize, usize, usize, bool, bool, u64)>,
    // 1-int device buffer holding the current decode position, read by the `*_dpos`
    // kernels inside the captured step graph so the captured nodes are STATIC (only
    // the buffer's contents change per token). Allocated ONCE with a stable pointer
    // (in `set_d_pos`); never realloc'd between tokens.
    d_pos: Option<RawDevBuf>,
    // A1: when set, the EAGER decode block routes its Q4_K matvecs through the
    // lossy, verdict-gated W4A8 int8-activation kernel instead of the bit-exact
    // f32 warp matvec. Set per-call at the top of `decode_attn_block_f32` from
    // the caller's `q4k_w4a8_enabled()` decision; forced OFF in the graph twin
    // (the W4A8 wrapper synchronizes, so it is not CUDA-graph-capturable).
    q4k_w4a8: bool,
    // The process-wide W4A8 decision for the GRAPH decode paths (the eager block
    // gets it per call): `q4k_w4a8_enabled()` pushed by accel.rs before the graph
    // entries. W4A8 is capturable now (int8 scratch pre-sized before capture).
    q4k_w4a8_allowed: bool,
    // Device-resident PREFILL block (the batched prefill twin of the decode #2
    // block). The caller sets these per-model from the prefill-GEMM verdicts
    // before `prefill_attn_block_f32`, so the batched device-I/O GEMM selects the
    // SAME fast kernel the host-in/host-out prefill path would (weight-reusing
    // Q8_0/Q4_K GEMM). All false ⇒ the bit-exact per-kind batched matvec (still
    // device-resident, just slower) — fail-safe default.
    prefill_q8_0_w8a8_tc: bool,
    prefill_q8_0_f32: bool,
    prefill_q4_k_w8a8_tc: bool,
    prefill_q4_k_f32: bool,
    // Route Q6_K prefill batches through the Q6_K->Q8_0 re-quant + Q8_0 int8-TC GEMM
    // (Q6_K has no native TC GEMM). Set by `accel` from `q6_k_via_q8_0_tc_enabled()`;
    // fail-closed off ⇒ the slow re-streaming batched matvec runs.
    prefill_q6_k_via_q8_0: bool,
    // Q5_0 prefill batches on the register-blocked f32 GEMM (`gemm:q5_0_f32`); off ⇒
    // the re-streaming batched matvec.
    prefill_q5_0_f32: bool,
    // Q5_K prefill batches on the int8 Q5_K GEMM (`gemm:q5_k_w8a8_tc`); off ⇒ the
    // re-streaming batched matvec.
    prefill_q5_k_w8a8_tc: bool,
    // Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / Q3_K prefill batches on the raw-block int8 GEMM
    // (`gemm:raw_w8a8_tc`); off ⇒ the re-streaming batched matvec (Q5_0: its f32 GEMM).
    prefill_raw_w8a8: bool,
    // MoE prefill experts in one launch per GEMM (`gemm:moe_grouped`); off ⇒ one per expert.
    prefill_moe_grouped: bool,
    // Their grouped Q8_0 / Q5_0 downs on int8 tensor cores (`gemm:moe_down_w8a8`, lossy);
    // off ⇒ the f32 grouped GEMM.
    prefill_moe_down_w8a8: bool,
    // Sort a MoE prefill layer's rows by expert on the device (`moe:dev_sort`) where every
    // expert launch is grouped; off ⇒ picks down, host sort, tables up.
    prefill_moe_dev_sort: bool,
    // Use the FP16-WMMA tensor-core flash-attn prefill kernel (vs the scalar f32
    // one) inside the device-resident prefill block. Set by `accel` from the
    // `attn:prefill_tc` verdict before the block runs; lossy (fp16), fail-closed
    // off. The block checks head_dim % 16 == 0 before using it (scalar otherwise).
    prefill_flash_tc: bool,
    // Whole-mirror f16 KV: store the shared per-layer attention KV mirror
    // (`attn_k_mirror`/`attn_v_mirror`, read by BOTH the prefill flash-TC and the
    // decode flash) as f16 instead of f32 — half the KV bytes in attention. Host
    // KV stays f32; this is a device-mirror-only dtype. Set by `accel` from the
    // `attn:kv_mirror_f16` verdict (+ env force), gated to head_dim % 16 == 0 AND
    // the TC prefill path so the scalar prefill never reads an f16 mirror.
    // Fail-closed off ⇒ the f32 mirror path is byte-identical to before.
    kv_mirror_f16: bool,
    // Q8_0 (int8-quantized) whole-mirror KV: codes [n_kv_heads, max_ctx, head_dim]
    // int8 + scales [n_kv_heads*max_ctx] f32, so bytes/mirror =
    // n_kv_heads * max_ctx * (head_dim + 4). Set by `accel` from the
    // `attn:kv_mirror_q8` verdict (+ env force), fail-closed off. Mutually
    // exclusive with kv_mirror_f16 (one mirror buffer, one dtype); disabling
    // lazy mode (the packed mirror matches no HostKv slab dtype).
    kv_mirror_q8: bool,
    // Device-resident PREFILL activation slab (the batched analogue of
    // `attn_act`): hidden|h_norm|q|k|v|attn_out|o|h_norm2[|gate|up|act], each
    // ×n_new rows. Separate from the single-row `attn_act` so prefill and decode
    // don't contend for one slab's size.
    prefill_act: Option<RawDevBuf>,
    /// Head-major f32 staging of one prefill chunk's post-RoPE K then V
    /// (`[n_kv_heads, n_new, head_dim]` each) - the device-side transpose that lets
    /// the host KV cache be filled by ONE strided D2H per K/V with no host re-scatter.
    /// Two of them: a block writes the one its predecessor's still-running drain is not
    /// reading (the second is only allocated once a drain is left running).
    prefill_kv_stage: [Option<RawDevBuf>; 2],
    /// Q8_0 prefill flash dequant staging: the f16 TC kernel reads f16 K/V, so the
    /// Q8 mirror window is dequantized here (codes+scales -> f16) before the TC
    /// launch. Only allocated when the Q8 mirror is active — f16/f32 read the
    /// mirror directly and never touch this buffer.
    prefill_kv_deq: Option<RawDevBuf>,
    /// The eager prefill block's OWN N-layer norm slab (layer i's norms at
    /// `i * norm_floats`) and what each slot holds (`norm_slices_ident` of the host
    /// slices; 0 = nothing). Layer norms never change for a loaded model, so they are
    /// uploaded once per layer instead of on every block call (3-5 synchronous H2D
    /// copies, ~30 us per layer per prefill). Being separate from `attn_norms`, the
    /// block also no longer disturbs the step graphs' resident layout — which used to
    /// cost a full N-layer norm re-upload on the first decode step of every request.
    prefill_norms: Option<RawDevBuf>,
    prefill_norm_ident: Vec<u64>,
    /// The resident prefill residual's last FFN add, not yet applied: the block that
    /// leaves `hidden` on the device for the next layer hands its down projection's output
    /// — `(ks, p)`: K-split partials kept by `rsl_cuda_gemm_take_deferred_keep` (`ks` > 1,
    /// at `p`) or the plain output (`ks` 0, the slab's o region at `p`) — to the next
    /// block's attention norm, which adds it as it normalizes (one add + RMSNorm launch
    /// where the add and the norm were two; the same bits). Whatever else reads the
    /// resident `hidden` applies it first (`apply_prefill_res_pending`); an upload of a
    /// fresh `hidden` drops it.
    prefill_res_pending: Option<(c_int, usize)>,
    /// Per-layer prefill graphs (`prefill_layer_graph_run`), two parts a layer (slot
    /// `2 * layer + part`), up to two graphs a slot; and per slot the signatures of the
    /// last two launch sequences issued eagerly (one is captured when it comes round
    /// again). Two, because a layer's issue state alternates between forwards: each layer
    /// but the last swaps the K-split keep buffer, an odd count in a 36-layer model.
    prefill_layer_graphs: Vec<Vec<PrefillLayerGraph>>,
    prefill_layer_seen: Vec<[u64; 2]>,
    /// Layer parts replayed, captured and issued eagerly (`prefill_layer_graph_stats`,
    /// `RUSTLLAMA_PREFILL_GRAPH_DIAG`).
    prefill_graph_stats: [u64; 3],
    /// Per-layer prefill graphs allowed (`set_prefill_layer_graph`; default on, the
    /// `RUSTLLAMA_PREFILL_GRAPH` env switch applies as well).
    prefill_graph_on: bool,
    /// The prefill block's K/V drain helper (parked thread; started on first use).
    prefill_drain_worker: Option<KvDrainWorker>,
    // AirLLM-style layer streaming: a bounded VRAM window that cycles whole
    // layers' weights through the cache (admit-by-evicting the COLDEST layer)
    // instead of declining once full. `stream_window_layers == 0` (the default)
    // keeps the legacy grow-until-budget behavior — BYTE-IDENTICAL. The dispatch
    // bridge calls `set_layer_tag` before a layer's (or `encode(layer,expert)`'s)
    // matvecs so `ensure_weight` groups + ages weights by layer; these maps are
    // keyed PARALLEL to `weights` so `RawDevBuf` is untouched.
    stream_window_layers: u32,
    current_layer_tag: u32,
    tick: u64,
    layer_keys: HashMap<u32, Vec<usize>>, // layer tag -> its resident weight keys
    layer_last_used: HashMap<u32, u64>,   // layer tag -> last-touched tick
    // B2 (Kindi rmsfold): device-resident folded-qkv scratch — GPU RMSNorm → GPU
    // Hadamard → 3 PTQ1_0 matvecs with the rotated activation kept resident on
    // THIS stream (ordered; no cross-stream race) reading the cached weights.
    // `_hidden`/`_hnorm`/`_xrot` are the k-sized activation stages, `_out` the
    // m-sized projection output; `_wnorm`/`_signs` cache the per-layer norm
    // weight + sign vector keyed by (host_ptr, len) so they upload once (constant
    // across a model's tokens). Declared before `stream` so they free first.
    rmsfold_hidden: Option<RawDevBuf>,
    rmsfold_hnorm: Option<RawDevBuf>,
    rmsfold_xrot: Option<RawDevBuf>,
    rmsfold_out: Option<RawDevBuf>,
    rmsfold_wnorm: Option<RawDevBuf>,
    rmsfold_wnorm_key: Option<(usize, usize)>,
    rmsfold_signs: Option<RawDevBuf>,
    rmsfold_signs_key: Option<(usize, usize)>,
    // B2 FFN (Kindi rmsfold+smfold): the width-`d_ff` legs of the device-resident
    // dense FFN (gate/up projections, the SiLU-gate `act`, and its Hadamard-rotated
    // `arot` down-proj input). The width-`d` stages (rmsnorm/hadamard of the gate/up
    // INPUT) reuse the `rmsfold_*` buffers — qkv and FFN never run in the same layer.
    // `ffn_wnorm` caches the post-attn norm weight SEPARATELY from `rmsfold_wnorm`
    // (attn-norm vs post-attn-norm alternate every layer; a shared key would thrash);
    // `ffn_signs_ff` caches the width-`d_ff` down-input signs. Both host-addr-keyed.
    ffn_gate: Option<RawDevBuf>,
    ffn_up: Option<RawDevBuf>,
    ffn_act: Option<RawDevBuf>,
    ffn_arot: Option<RawDevBuf>,
    ffn_wnorm: Option<RawDevBuf>,
    ffn_wnorm_key: Option<(usize, usize)>,
    ffn_signs_ff: Option<RawDevBuf>,
    ffn_signs_ff_key: Option<(usize, usize)>,
    // Phase 2: a second CUDA stream for PREFETCH — the next layer's weights
    // upload here (async) while the current layer computes on `stream`. Declared
    // before `stream` but after `weights` so prefetch buffers (in `weights`,
    // allocated on this stream) free before it drops. `None` if a second stream
    // couldn't be created (prefetch then degrades to the sync compute-path upload).
    copy_stream: Option<CudaStream>,
    used_bytes: usize,
    budget_bytes: usize,
    stream: CudaStream,
}

/// T2 (B1) — one dense layer's inputs for the whole-decode-step graph
/// ([`CudaMatvecCache::decode_step_graph_f32`]). The caller gathers one of these
/// per layer (weights + norm-weight slices + per-layer SWA window / soft-cap)
/// before the capture; every weight byte-slice + norm slice must outlive the
/// driver call. Mirrors the per-layer `decode_attn_block_f32_graph` args.
#[derive(Clone, Copy)]
pub struct StepLayer<'a> {
    pub wq: (CudaPackedKind, usize, &'a [u8]),
    pub wk: (CudaPackedKind, usize, &'a [u8]),
    pub wv: (CudaPackedKind, usize, &'a [u8]),
    pub wo: (CudaPackedKind, usize, &'a [u8]),
    /// Dense SwiGLU FFN (gate, up, down, d_ff). The step graph requires EVERY
    /// layer dense (FFN in-graph) — a `None` here makes the driver decline.
    pub dense_ffn: Option<(
        (CudaPackedKind, usize, &'a [u8]),
        (CudaPackedKind, usize, &'a [u8]),
        (CudaPackedKind, usize, &'a [u8]),
        usize,
    )>,
    pub attn_norm: &'a [f32],
    pub post_norm: &'a [f32],
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    /// The q/k/v projection biases (Qwen2 / Qwen2.5 / Qwen1.5-MoE), added right after
    /// the projections. All three or none: the decode step adds them in the graph; the
    /// prefill step graph declines a layer that carries them.
    pub qkv_bias: Option<(&'a [f32], &'a [f32], &'a [f32])>,
    /// A MoE layer's FFN, in place of `dense_ffn` (decode step only; exactly one of
    /// the two is set).
    pub moe: Option<StepMoe<'a>>,
    pub inv_freq: &'a [f32],
    /// Per-layer SWA window (0 = full) + Gemma2 attention-logit soft-cap (0 = off).
    pub window: i32,
    pub softcap: f32,
}

/// One routed expert's gate, up and down matrices `(kind, key, bytes)` for
/// [`CudaMatvecCache::moe_ffn_prefill`].
pub type MoeExpertMats<'a> = (
    (CudaPackedKind, usize, &'a [u8]),
    (CudaPackedKind, usize, &'a [u8]),
    (CudaPackedKind, usize, &'a [u8]),
);

/// A MoE layer's FFN for the whole-decode-step graph: router + top-k on the device,
/// the picked experts read through per-layer device tables of every expert's matrices
/// (each expert resident on the device like any weight, so this needs room for every
/// expert of every layer in the step), and an optional always-on shared expert. Weights are `(key, bytes)` /
/// `(kind, key, bytes)` like the dense ones; the router, the selection bias and the
/// shared-expert gate row are f32.
#[derive(Clone, Copy)]
pub struct StepMoe<'a> {
    pub routing: MoeRouting,
    /// `[n_exp, d_model]` f32.
    pub router: (usize, &'a [u8]),
    /// Selection-only score bias `[n_exp]` f32 (DeepSeek-V3 `exp_probs_b`).
    pub sel_bias: Option<(usize, &'a [u8])>,
    /// `[n_exp, d_ff, d_model]` each (one kind for both).
    pub gate_exps: (CudaPackedKind, usize, &'a [u8]),
    pub up_exps: (CudaPackedKind, usize, &'a [u8]),
    /// `[n_exp, d_model, d_ff]`.
    pub down_exps: (CudaPackedKind, usize, &'a [u8]),
    /// One expert's width.
    pub d_ff: usize,
    /// Shared expert `(gate, up, down, width)`.
    pub shared: Option<(
        (CudaPackedKind, usize, &'a [u8]),
        (CudaPackedKind, usize, &'a [u8]),
        (CudaPackedKind, usize, &'a [u8]),
        usize,
    )>,
    /// `[d_model]` f32: the shared expert is scaled by `sigmoid(shared_gate · x)`
    /// (Qwen2-MoE); `None` = unscaled.
    pub shared_gate: Option<(usize, &'a [u8])>,
    /// `Some(layer)`: this layer's routed experts stay in HOST memory (a model larger
    /// than the GPU) and the decode step runs them through the host hook
    /// ([`HostMoeFn`]), handed `layer` (the model's layer index), the normed row and the
    /// device-routed picks. The router and the shared expert still run on the device;
    /// the expert tensors are never uploaded. Decode step only.
    pub host: Option<u32>,
}

/// The decode step's host-expert hook ([`StepMoe::host`]): `(layer, x, ids, wts, y)`
/// writes the picked experts' weighted sum `sum_j wts[j] * expert_ids[j](x)` into `y`
/// (`[d_model]`), returning `false` on failure. It runs on a CUDA driver thread while
/// the graph waits for it — it must not call into CUDA.
pub type HostMoeFn<'a> = &'a (dyn Fn(u32, &[f32], &[i32], &[f32], &mut [f32]) -> bool + Sync);

/// The hook of the decode step in flight, read by every host-expert node of its graph.
/// Set for the duration of one [`CudaMatvecCache::decode_step_graph_f32`] call (it
/// syncs the stream before clearing it), so the closure it points at outlives every
/// node that reads it.
struct HostMoeHook {
    f: std::sync::Mutex<Option<HostMoeFnPtr>>,
    failed: std::sync::atomic::AtomicBool,
}

#[derive(Clone, Copy)]
struct HostMoeFnPtr(*const (dyn Fn(u32, &[f32], &[i32], &[f32], &mut [f32]) -> bool + Sync));
// SAFETY: the closure is `Sync`; the pointer is only dereferenced while the call that
// set it is blocked on the stream (see `HostMoeHook`).
unsafe impl Send for HostMoeFnPtr {}

/// One host-expert node's argument (a captured graph names its address, so it lives in a
/// `Box` until the exec that holds it is gone): the hook, the page-locked io slab
/// (`x [d] | picks [HOST_MOE_PICKS] | y [d]`), the layer and the shapes.
struct HostMoeNode {
    hook: *const HostMoeHook,
    io: *mut f32,
    layer: u32,
    d_model: usize,
    top_k: usize,
}
// SAFETY: plain addresses, read on the CUDA callback thread while the owner waits.
unsafe impl Send for HostMoeNode {}

/// Floats of the picks block a host-expert node copies down: ids `[16]` (as i32) then
/// weights `[16]` — the step's MoE picks slot.
const HOST_MOE_PICKS: usize = 32;

/// The host function every host-expert node runs: calls the hook on the node's io slab.
/// A failure (or a panic, caught here — it must not unwind into the driver) zeroes `y`
/// and flags the hook; the step then reports failure and the caller redoes the token.
unsafe extern "C" fn host_moe_trampoline(data: *mut c_void) {
    // SAFETY: `data` is a live `HostMoeNode` (see its doc), its io slab sized for it.
    let n = unsafe { &*(data as *const HostMoeNode) };
    let hook = unsafe { &*n.hook };
    let d = n.d_model;
    let (x, ids, wts, y) = unsafe {
        (
            std::slice::from_raw_parts(n.io, d),
            std::slice::from_raw_parts(n.io.add(d) as *const i32, n.top_k),
            std::slice::from_raw_parts(n.io.add(d + 16), n.top_k),
            std::slice::from_raw_parts_mut(n.io.add(d + HOST_MOE_PICKS), d),
        )
    };
    let f = hook.f.lock().ok().and_then(|g| *g);
    let ok = match f {
        // SAFETY: set by the call in flight, which outlives this node (see HostMoeHook).
        Some(HostMoeFnPtr(p)) => {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                (*p)(n.layer, x, ids, wts, y)
            }))
            .unwrap_or(false)
        }
        None => false,
    };
    if !ok {
        y.fill(0.0);
        hook.failed
            .store(true, std::sync::atomic::Ordering::Release);
    }
}

/// The MoE prefill slab's regions, in f32 units, each 256-byte aligned (the gather
/// moves float4s): the picks `ids` and their weights `wts` (`[n, top_k]`), the
/// shared-expert scale `ss` (`[n]`), the expert-sorted `perm` then `combine` tables
/// (`[n * top_k]` each, back to back — one upload), the grouped-expert launch tables `mt`
/// (weight pointers + tile records, [`moe_expert_tiles`]), the gathered rows `xp`, the
/// gate / SwiGLU products `g` / `a` (routed `[n * top_k, d_ff]` or shared `[n, sw]`),
/// the expert outputs `dp`, the shared expert's output `sh`, and — for the host-in
/// entry — the uploaded rows `x`.
struct MoePfLayout {
    ids: usize,
    wts: usize,
    ss: usize,
    perm: usize,
    comb: usize,
    mt: usize,
    xp: usize,
    g: usize,
    a: usize,
    dp: usize,
    sh: usize,
    x: usize,
    total: usize,
}

impl MoePfLayout {
    #[allow(clippy::too_many_arguments)]
    fn new(
        n: usize,
        top_k: usize,
        n_exp: usize,
        d_model: usize,
        d_ff: usize,
        sw: usize,
        host_x: bool,
    ) -> Self {
        let al = |v: usize| (v + 63) & !63;
        let nk = n * top_k;
        let ffw = (nk * d_ff).max(n * sw);
        let ids = 0;
        let wts = al(ids + nk);
        let ss = al(wts + nk);
        let perm = al(ss + n);
        let comb = perm + nk;
        // 3 weight pointers per expert (2 floats each), 16-byte alignment padding, and a
        // 4-int tile per 16 rows of each expert's run.
        let mt = al(comb + nk);
        let xp = al(mt + Self::mt_floats(nk, n_exp));
        let g = al(xp + nk * d_model);
        let a = al(g + ffw);
        let dp = al(a + ffw);
        let sh = al(dp + nk * d_model);
        let x = al(sh + if sw > 0 { n * d_model } else { 0 });
        let total = x + if host_x { n * d_model } else { 0 };
        Self {
            ids,
            wts,
            ss,
            perm,
            comb,
            mt,
            xp,
            g,
            a,
            dp,
            sh,
            x,
            total,
        }
    }

    /// Room for [`MoePfLayout::mt`]: the pointer table and every tile any routing of
    /// `nk` (row, pick) pairs over `n_exp` experts can need.
    /// Then the device sort's two gate/up record lists ([`moe_gu_bounds`], the larger cut).
    fn mt_floats(nk: usize, n_exp: usize) -> usize {
        let (m2, m3) = moe_gu_bounds(nk, n_exp, true);
        6 * n_exp + 4 + 4 * (nk.div_ceil(16) + n_exp) + 4 * (m2 + m3)
    }
}

/// The device-sorted MoE prefill's launch tables.
#[derive(Clone, Copy)]
struct MoeDevTabs {
    /// Every expert's gate | up | down device pointers, `n_exp` each.
    wt: *const c_void,
    n_exp: usize,
    /// The 16-row tile records and their bound.
    tiles: *const c_void,
    max_tiles: usize,
    /// The gate/up launch's own lists where the sort wrote them: (16-row records, bound,
    /// 24-row records, bound).
    gu: Option<(*const c_void, usize, *const c_void, usize)>,
}

/// Where a host-expert layer's gate / up / down expert tensors (`lens` bytes, `n_exp`
/// experts each) sit in the MoE staging buffer — 256-aligned offsets — and the bytes it
/// needs. `None` where an expert's slice is not a whole number of 16-byte lines (the
/// grouped kernels load whole lines from each expert's base).
fn moe_stage_offsets(lens: [usize; 3], n_exp: usize) -> Option<([usize; 3], usize)> {
    if n_exp == 0
        || lens
            .iter()
            .any(|&l| l == 0 || l % n_exp != 0 || (l / n_exp) % 16 != 0)
    {
        return None;
    }
    let al = |v: usize| (v + 255) & !255;
    let o1 = al(lens[0]);
    let o2 = al(o1 + lens[1]);
    Some(([0, o1, o2], o2 + lens[2]))
}

fn moe_stage_layout(m: &StepMoe<'_>) -> Option<([usize; 3], usize)> {
    moe_stage_offsets(
        [m.gate_exps.2.len(), m.up_exps.2.len(), m.down_exps.2.len()],
        m.routing.n_exp,
    )
}

/// The staging bytes a host-expert layer with these gate / up / down expert tensor sizes
/// needs ([`CudaMatvecCache::reserve_moe_stage`]); 0 = it cannot be staged.
pub fn moe_stage_need(lens: [usize; 3], n_exp: usize) -> usize {
    moe_stage_offsets(lens, n_exp).map_or(0, |(_, t)| t)
}

impl<'a> StepMoe<'a> {
    /// Expert `e`'s gate / up / down matrices as `(key, bytes)`: the slices of the whole
    /// tensors at its offset, keyed by their host address. That is the key the
    /// per-expert matvec path uploads an expert under (`expert_view` slices the same
    /// storage), so the step and that path share ONE device copy of every expert — a
    /// whole-tensor upload would hold the experts twice and collide with expert 0's key
    /// (same address, other size), each path evicting the other's copy.
    fn expert_slices(&self, e: usize) -> [(usize, &'a [u8]); 3] {
        let n = self.routing.n_exp;
        let one = |b: &'a [u8]| {
            let w = b.len() / n;
            let x = &b[e * w..(e + 1) * w];
            (x.as_ptr() as usize, x)
        };
        [
            one(self.gate_exps.2),
            one(self.up_exps.2),
            one(self.down_exps.2),
        ]
    }

    /// Whether the device step takes this layer: supported expert kinds, gate/up of
    /// one kind, block-aligned widths, whole expert tensors of the stated shape.
    fn fits(&self, d_model: usize) -> bool {
        let r = self.routing;
        let common = r.n_exp > 0
            && r.top_k > 0
            && r.top_k <= 16
            && r.top_k <= r.n_exp
            && r.n_exp <= 1024
            && self.router.1.len() == r.n_exp * d_model * 4
            && self.sel_bias.map_or(true, |b| b.1.len() == r.n_exp * 4)
            && self.shared_gate.map_or(true, |g| g.1.len() == d_model * 4);
        if self.host.is_some() {
            // The decode step never puts the experts on the device: only the router and
            // the shared expert.
            return common;
        }
        common && self.experts_fit(d_model)
    }

    /// The expert tensors' part of [`Self::fits`]: supported kinds, gate/up of one kind,
    /// block-aligned widths, whole tensors of the stated shape. The prefill of a
    /// host-expert layer, which streams them to the device, needs it too.
    fn experts_fit(&self, d_model: usize) -> bool {
        let r = self.routing;
        let (kg, ku, kd) = (self.gate_exps.0, self.up_exps.0, self.down_exps.0);
        let ok_kind = |k: CudaPackedKind| moe_step_kind_code(k).is_some();
        ok_kind(kg)
            && kg == ku
            && ok_kind(kd)
            && d_model % kg.k_alignment() == 0
            && self.d_ff % kd.k_alignment() == 0
            && self.gate_exps.2.len() == r.n_exp * self.d_ff * kg.row_bytes(d_model)
            && self.up_exps.2.len() == self.gate_exps.2.len()
            && self.down_exps.2.len() == r.n_exp * d_model * kd.row_bytes(self.d_ff)
    }

    /// The activation-slab width this layer's FFN needs (the dense `d_ff` slot): the
    /// shared expert's gate/up/act and the picks' `top_k * d_ff` product.
    fn slab_width(&self) -> usize {
        let routed = if self.host.is_some() {
            0
        } else {
            self.routing.top_k * self.d_ff
        };
        routed.max(self.shared.map_or(0, |s| s.3)).max(1)
    }
}

impl CudaMatvecCache {
    /// Create a cache on `device_index` with a device-memory budget for
    /// cached weights (bytes). `None` when no such device / stream fails.
    pub fn new(device_index: u32, budget_bytes: usize) -> Option<Self> {
        let stream = CudaStream::create(device_index)?;
        // Best-effort second stream for prefetch; None just disables overlap.
        let copy_stream = CudaStream::create(device_index);
        Some(Self {
            weights: HashMap::new(),
            weight_arena: None,
            weight_arena_off: false,
            x_scratch: None,
            pinned_out: None,
            up_stage: UploadStage {
                buf: None,
                ev: std::ptr::null_mut(),
            },
            out_scratch: None,
            rmsfold_hidden: None,
            rmsfold_hnorm: None,
            rmsfold_xrot: None,
            rmsfold_out: None,
            rmsfold_wnorm: None,
            rmsfold_wnorm_key: None,
            rmsfold_signs: None,
            rmsfold_signs_key: None,
            ffn_gate: None,
            ffn_up: None,
            ffn_act: None,
            ffn_arot: None,
            ffn_wnorm: None,
            ffn_wnorm_key: None,
            ffn_signs_ff: None,
            ffn_signs_ff_key: None,
            ff_scratch: None,
            ptr_scratch: None,
            wt_scratch: None,
            attn_k_mirror: Vec::new(),
            attn_v_mirror: Vec::new(),
            attn_valid_len: Vec::new(),
            attn_mirror_ctx: (0, 0, 0, 0),
            attn_act: None,
            attn_norms: None,
            step_norms_resident: false,
            attn_kv_ident: Vec::new(),
            attn_lazy: Vec::new(),
            kv_lazy: false,
            rope_il: false,
            step_kv_stage: None,
            step_kv_table: None,
            step_moe_table: None,
            step_host_hook: Box::new(HostMoeHook {
                f: std::sync::Mutex::new(None),
                failed: std::sync::atomic::AtomicBool::new(false),
            }),
            step_host_nodes: Vec::new(),
            step_host_io: None,
            moe_pf_slab: None,
            moe_pf_ids: Vec::new(),
            moe_pf_picks: Vec::new(),
            moe_pf_tabs: HashMap::new(),
            moe_stage: None,
            moe_stage_queued: None,
            moe_stage_direct: false,
            moe_stager: None,
            weights_epoch: 0,
            step_wid_memo: None,
            step_kv_host: Vec::new(),
            decode_drain: None,
            prefill_drain: None,
            decode_scatter_async: false,
            step_kv_gather_live: false,
            attn_kv_epoch: 0,
            attn_graph_exec: Vec::new(),
            step_graph_exec: None,
            step_graph_key: None,
            prefill_step_graph_exec: None,
            prefill_step_graph_key: None,
            d_pos: None,
            q4k_w4a8: false,
            q4k_w4a8_allowed: false,
            prefill_q8_0_w8a8_tc: false,
            prefill_q8_0_f32: false,
            prefill_q4_k_w8a8_tc: false,
            prefill_q4_k_f32: false,
            prefill_q6_k_via_q8_0: false,
            prefill_q5_0_f32: false,
            prefill_q5_k_w8a8_tc: false,
            prefill_raw_w8a8: false,
            prefill_moe_grouped: false,
            prefill_moe_down_w8a8: false,
            prefill_moe_dev_sort: false,
            prefill_flash_tc: false,
            kv_mirror_f16: false,
            kv_mirror_q8: false,
            prefill_act: None,
            prefill_kv_stage: [None, None],
            prefill_kv_deq: None,
            prefill_norms: None,
            prefill_norm_ident: Vec::new(),
            prefill_res_pending: None,
            prefill_layer_graphs: Vec::new(),
            prefill_layer_seen: Vec::new(),
            prefill_graph_stats: [0; 3],
            prefill_graph_on: true,
            prefill_drain_worker: None,
            stream_window_layers: 0,
            current_layer_tag: 0,
            tick: 0,
            layer_keys: HashMap::new(),
            layer_last_used: HashMap::new(),
            copy_stream,
            used_bytes: 0,
            budget_bytes,
            stream,
        })
    }

    /// The device this cache's stream is bound to.
    pub fn device(&self) -> u32 {
        self.stream.device()
    }

    /// Bytes of cached weights currently resident on the device.
    pub fn resident_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Enable AirLLM-style layer streaming: `k > 0` lets `ensure_weight` cycle
    /// whole layers through the cache by evicting the coldest layer to admit a
    /// new one (rather than declining once the budget is full). `0` (default)
    /// keeps the legacy grow-until-budget behavior. `k` is advisory (the actual
    /// window is byte-bounded by `budget_bytes`); it is recorded for diagnostics
    /// and to flip the admission policy on.
    pub fn set_stream_window_layers(&mut self, k: u32) {
        self.stream_window_layers = k;
    }

    /// Tag the layer — or `encode(layer, expert)` for a MoE expert — whose
    /// weights the subsequent `ensure_weight` calls belong to. The dispatch
    /// bridge sets this (under the cache lock) before a layer's matvecs so
    /// streaming can group weights per layer for whole-layer eviction and age
    /// them for the LRU. A no-op effect when streaming is off.
    pub fn set_layer_tag(&mut self, tag: u32) {
        self.current_layer_tag = tag;
    }

    /// Remove `key` from whichever layer group currently holds it (used on the
    /// rare stale-key re-upload path, where a host address now maps to a
    /// different-sized weight).
    fn untrack_key(&mut self, key: usize) {
        for keys in self.layer_keys.values_mut() {
            if let Some(pos) = keys.iter().position(|&k| k == key) {
                keys.swap_remove(pos);
                return;
            }
        }
    }

    /// Evict whole COLDEST layers (never `keep_tag`, the layer being admitted)
    /// until `need` more bytes fit under `budget_bytes`. Whole-layer eviction
    /// guarantees a layer is never left half-resident. Returns false when no
    /// evictable layer remains (everything is the current layer) — the caller
    /// then declines and falls back to CPU.
    fn evict_until_fits(&mut self, need: usize, keep_a: u32, keep_b: u32) -> bool {
        while self.used_bytes + need > self.budget_bytes {
            // Coldest evictable layer: lowest tick, excluding the layer being
            // admitted (`keep_a`) and, for prefetch, the one in flight on the
            // copy stream (`keep_b`; pass `keep_a` again when there is none).
            let mut victim: Option<u32> = None;
            let mut victim_tick: u64 = u64::MAX;
            for (&t, &tick) in self.layer_last_used.iter() {
                if t != keep_a && t != keep_b && tick < victim_tick {
                    victim_tick = tick;
                    victim = Some(t);
                }
            }
            let Some(victim) = victim else {
                return false;
            };
            if let Some(keys) = self.layer_keys.remove(&victim) {
                for k in keys {
                    if let Some(buf) = self.weights.remove(&k) {
                        self.used_bytes = self.used_bytes.saturating_sub(buf.cap_bytes);
                        self.weights_epoch += 1;
                    }
                }
            }
            self.layer_last_used.remove(&victim);
        }
        true
    }

    /// AirLLM Phase 2: asynchronously upload `weights` (the NEXT layer's
    /// `(host_key, bytes)` set) into the streaming window on the COPY stream,
    /// overlapping the H2D transfer with the CURRENT layer's compute on the main
    /// stream. Pair with [`Self::wait_prefetch`] at the top of the next layer
    /// before any compute reads these weights. Eviction protects BOTH the current
    /// compute layer and this prefetch target. No-op when streaming is off or no
    /// copy stream exists; any failure abandons the prefetch (the compute path's
    /// synchronous `ensure_weight` fills the gap, so correctness is unaffected).
    pub fn prefetch_layer(&mut self, prefetch_tag: u32, weights: &[(usize, &[u8])]) {
        if self.stream_window_layers == 0 || self.copy_stream.is_none() {
            return;
        }
        self.tick += 1;
        self.layer_last_used.insert(prefetch_tag, self.tick);
        let current = self.current_layer_tag;
        for &(key, bytes) in weights {
            if bytes.is_empty() {
                continue;
            }
            if matches!(self.weights.get(&key), Some(b) if b.cap_bytes == bytes.len()) {
                continue; // already resident
            }
            if let Some(b) = self.weights.remove(&key) {
                self.used_bytes = self.used_bytes.saturating_sub(b.cap_bytes);
                self.untrack_key(key);
                self.weights_epoch += 1;
            }
            if self.used_bytes + bytes.len() > self.budget_bytes
                && !self.evict_until_fits(bytes.len(), current, prefetch_tag)
            {
                return; // window can't hold current + prefetch; compute will sync-upload
            }
            // Scope the copy-stream borrow to just the alloc so the subsequent
            // `self.weights` mutation doesn't conflict (disjoint fields, but the
            // alloc call borrows one and insert the other).
            let buf = {
                let copy = self.copy_stream.as_ref().unwrap();
                RawDevBuf::alloc(copy, bytes.len())
            };
            let Some(mut buf) = buf else {
                return;
            };
            if !buf.upload_at_async(0, bytes) {
                return;
            }
            self.used_bytes += bytes.len();
            self.weights.insert(key, buf);
            self.weights_epoch += 1;
            self.layer_keys.entry(prefetch_tag).or_default().push(key);
        }
    }

    /// AirLLM Phase 2: block the host until the copy stream's prefetch uploads
    /// have completed, so the compute issued next (on the main stream) can only
    /// observe fully-uploaded weights. Cheap no-op when there is no copy stream.
    pub fn wait_prefetch(&self) {
        if let Some(copy) = self.copy_stream.as_ref() {
            stream_sync(copy);
        }
    }

    /// Bytes of weights currently resident in this cache's device buffers.
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Drop all cached weights (freeing their device buffers) and reset the
    /// byte counter; the reusable scratch buffers are kept (model-agnostic,
    /// resized on demand). Call on model reload: the weight-cache key is the
    /// host byte address (`w_bytes.as_ptr()`), which the allocator reuses across
    /// model loads, so a stale entry from the previous model would otherwise
    /// serve a wrong-sized device buffer (out-of-bounds kernel read → illegal
    /// memory access) or wrong data to the next model, and the never-freed
    /// entries accumulate until VRAM OOMs.
    pub fn clear(&mut self) {
        self.join_decode_drain();
        // The mirrors outlive this, but their slots come unbound: rows a lazy host cache
        // (another loaded model's, still live) lacks go down first.
        self.lazy_writeback_all();
        self.weights.clear();
        // Every buffer carved from the arena is gone with `weights`: release it whole (it
        // waits for the device first). The next model starts a fresh one.
        self.weight_arena = None;
        self.weight_arena_off = false;
        self.weights_epoch += 1;
        self.used_bytes = 0;
        // Free the per-stream Q8_0 prefill-GEMM weight repacks: like `weights`,
        // they are keyed on a device address the allocator reuses across model
        // loads, so a stale entry would serve the wrong weight to the next model.
        self.stream.q8_0_repack_reset();
        // B2 rmsfold: the device scratch + the host-addr cache keys are per-model
        // (keyed like `weights`), so a reload must drop them — otherwise a reused
        // host address could skip the re-upload of a DIFFERENT model's norm/signs.
        self.rmsfold_hidden = None;
        self.rmsfold_hnorm = None;
        self.rmsfold_xrot = None;
        self.rmsfold_out = None;
        self.rmsfold_wnorm = None;
        self.rmsfold_wnorm_key = None;
        self.rmsfold_signs = None;
        self.rmsfold_signs_key = None;
        // B2 FFN: same per-model (host-addr-keyed) lifetime as the rmsfold scratch.
        self.ffn_gate = None;
        self.ffn_up = None;
        self.ffn_act = None;
        self.ffn_arot = None;
        self.ffn_wnorm = None;
        self.ffn_wnorm_key = None;
        self.ffn_signs_ff = None;
        self.ffn_signs_ff_key = None;
        // Streaming residency bookkeeping is per-model (keyed by host addr like
        // `weights`), so it must reset on reload too.
        self.layer_keys.clear();
        self.layer_last_used.clear();
        self.tick = 0;
        // The streaming admission policy is per-model (placement re-sets it); a
        // new model must not inherit the previous one's window.
        self.stream_window_layers = 0;
        // Feature 1b: destroy any cached graph executables. Their captured nodes
        // reference this model's device buffers (weights/mirrors/activation slab),
        // which are now evicted; the next model re-captures + re-instantiates from
        // scratch. Empties the Vec (Drop frees each cudaGraphExec_t).
        self.attn_graph_exec = Vec::new();
        self.attn_kv_ident = Vec::new();
        // The next model's norm slices may reuse these host addresses.
        self.prefill_norm_ident = Vec::new();
        // Nor does an add left pending for the old model's residual carry over.
        self.prefill_res_pending = None;
        // Nor any captured prefill layer (its weights / mirrors are going).
        self.prefill_layer_graphs = Vec::new();
        self.prefill_layer_seen = Vec::new();
        // T2: drop the cached whole-step graph exec for the same reason.
        self.step_graph_exec = None;
        self.step_graph_key = None;
        // T-prefill-graph: drop the cached whole-prefill-step graph exec likewise.
        self.prefill_step_graph_exec = None;
        self.prefill_step_graph_key = None;
        // The d_pos buffer is model-independent (a single int), but drop it so a
        // device reset leaves no dangling buffer; it's re-allocated on next use.
        self.d_pos = None;
        // A staging copy left queued by a failed block is let go (the next load reserves
        // its own staging buffer).
        self.moe_stage_settle();
    }

    /// Free everything this cache holds on the device but its streams: the weights (as
    /// [`Self::clear`]), the per-layer K/V mirrors, and the activation / staging / table
    /// slabs. For when no model is loaded any more (a server's last model unloaded or
    /// idle-expired): `clear` keeps the mirrors and scratch for the next model — sized
    /// for the old one, a 32K-context mirror is gigabytes. Every buffer comes back on
    /// demand. Rows a lazy host cache still lacks are written back first (`clear`, then
    /// the mirror rebuild); a dropped host cache has already given up its slots.
    pub fn release_all(&mut self) {
        self.clear();
        self.rebuild_attn_mirrors((0, 0, 0, 0), 0);
        self.attn_kv_ident = Vec::new();
        self.attn_lazy = Vec::new();
        self.attn_act = None;
        self.attn_norms = None;
        self.step_norms_resident = false;
        self.x_scratch = None;
        self.out_scratch = None;
        self.pinned_out = None;
        self.up_stage.buf = None;
        self.ff_scratch = None;
        self.ptr_scratch = None;
        self.wt_scratch = None;
        self.step_kv_stage = None;
        self.step_kv_table = None;
        self.step_moe_table = None;
        self.moe_pf_slab = None;
        self.moe_pf_tabs.clear();
        self.free_moe_stage();
        self.prefill_act = None;
        self.prefill_kv_stage = [None, None];
        self.prefill_kv_deq = None;
        self.prefill_norms = None;
    }

    #[track_caller]
    fn ensure_scratch(
        slot: &mut Option<RawDevBuf>,
        stream: &CudaStream,
        need_bytes: usize,
    ) -> bool {
        let big_enough = matches!(slot, Some(b) if b.cap_bytes >= need_bytes);
        if big_enough {
            return true;
        }
        match RawDevBuf::alloc(stream, need_bytes) {
            Some(b) => {
                *slot = Some(b);
                true
            }
            None => false,
        }
    }

    /// Ensure the 1-int device `d_pos` buffer exists (allocated ONCE → stable
    /// pointer) and async-upload the current decode position into it on this
    /// cache's stream. The capture-once step graph's `*_dpos` kernels read this at
    /// execution, so the captured nodes stay identical across tokens — only these
    /// 4 bytes change. Returns false on alloc/upload failure.
    fn set_d_pos(&mut self, pos: i32) -> bool {
        if !Self::ensure_scratch(&mut self.d_pos, &self.stream, 4) {
            return false;
        }
        let bytes = pos.to_ne_bytes();
        self.d_pos.as_mut().unwrap().upload_at_async(0, &bytes)
    }

    /// Raw `*const c_int` device pointer into `d_pos` (valid after `set_d_pos`).
    fn d_pos_ptr(&self) -> *const c_int {
        self.d_pos.as_ref().unwrap().ptr as *const c_int
    }

    /// `n_bytes` from the weight arena (created on first use); `None` where it is off or
    /// out of memory — the caller cudaMallocs instead.
    fn arena_alloc(&mut self, n_bytes: usize) -> Option<RawDevBuf> {
        if self.weight_arena.is_none() && !self.weight_arena_off {
            self.weight_arena = WeightArena::new(&self.stream);
            self.weight_arena_off = self.weight_arena.is_none();
        }
        RawDevBuf::from_arena(self.weight_arena.as_ref()?, &self.stream, n_bytes)
    }

    /// (carved, mapped) bytes of the weight arena; (0, 0) without one.
    pub fn weight_arena_usage(&self) -> (u64, u64) {
        self.weight_arena
            .as_ref()
            .map_or((0, 0), WeightArena::usage)
    }

    /// Ensure `weight_key`'s bytes are resident; upload on first use.
    /// Returns false if over budget or an alloc/upload fails. Under streaming
    /// (`stream_window_layers > 0`) an over-budget admission EVICTS the coldest
    /// whole layer to make room instead of declining.
    fn ensure_weight(&mut self, weight_key: usize, w_bytes: &[u8]) -> bool {
        // Streaming: age the current layer so the LRU keeps it hot. Untouched
        // (and the maps stay empty) when streaming is off ⇒ byte-identical.
        let tag = self.current_layer_tag;
        if self.stream_window_layers > 0 {
            self.tick += 1;
            self.layer_last_used.insert(tag, self.tick);
        }
        if let Some(existing) = self.weights.get(&weight_key) {
            if existing.cap_bytes == w_bytes.len() {
                return true;
            }
            // Stale entry: the key is the host byte address, which the allocator
            // reuses across model reloads. A reused address now maps to a
            // DIFFERENT-sized weight — serving the old (possibly smaller) device
            // buffer would read out of bounds (illegal memory access). Evict +
            // re-upload the correct bytes. (A clean reload also calls `clear`;
            // this is the per-entry safety net.)
            self.used_bytes = self.used_bytes.saturating_sub(existing.cap_bytes);
            self.weights.remove(&weight_key);
            self.weights_epoch += 1;
            if self.stream_window_layers > 0 {
                self.untrack_key(weight_key);
            }
        }
        if self.used_bytes + w_bytes.len() > self.budget_bytes {
            // Over budget. Legacy (window 0): decline → the caller falls back to
            // CPU. Streaming: evict the coldest whole layer(s) — never the one
            // being admitted — to cycle the window; decline only if nothing is
            // evictable (everything is the current layer ⇒ window too small).
            if self.stream_window_layers == 0 || !self.evict_until_fits(w_bytes.len(), tag, tag) {
                return false;
            }
        }
        // Carved from the weight arena (whole-model lifetime) unless layers stream through
        // a window, whose evictions must give their memory back one weight at a time.
        let carved = if self.stream_window_layers == 0 {
            self.arena_alloc(w_bytes.len())
        } else {
            None
        };
        let Some(mut buf) = carved.or_else(|| RawDevBuf::alloc(&self.stream, w_bytes.len())) else {
            return false;
        };
        if !buf.upload(w_bytes) {
            return false;
        }
        self.used_bytes += w_bytes.len();
        self.weights.insert(weight_key, buf);
        self.weights_epoch += 1;
        if self.stream_window_layers > 0 {
            self.layer_keys.entry(tag).or_default().push(weight_key);
        }
        true
    }

    /// The large single-row matvec (the LM head: ~152K rows, a 600 KB result) with its
    /// download overlapped: the rows run as 4 kernels; after each, the side stream copies
    /// that chunk into page-locked memory while the next one computes, and the host
    /// copies each landed chunk into `out` while the GPU is still busy. Only the last
    /// chunk's copies stay exposed, where one pageable 600 KB download after the whole
    /// kernel was ~140 us of a ~6.4 ms decode token. Same kernel on row ranges, so the
    /// same values. `None` = not available here (no side stream / pinned memory): the
    /// caller runs the plain path.
    ///
    /// # Safety
    /// Device pointers as for [`launch_packed_matvec`]; `out` holds `m` floats.
    #[allow(clippy::too_many_arguments)]
    unsafe fn matvec_chunked_d2h(
        &mut self,
        kind: CudaPackedKind,
        w_ptr: *const c_void,
        x_ptr: *const f32,
        out_dev: *mut f32,
        out: &mut [f32],
        m: usize,
        k: usize,
        softcap: f32,
    ) -> Option<bool> {
        const NCH: usize = 4;
        let raw = self.stream.raw();
        if unsafe { rsl_cuda_side_stream_ensure(raw) } != 0 {
            return None;
        }
        let pin = PinnedBuf::ensure(&mut self.pinned_out, m * 4)? as *mut f32;
        let rb = kind.row_bytes(k);
        // Chunk boundaries on 64-row multiples keep every chunk's weight base as aligned
        // as row 0's.
        let step = (m.div_ceil(NCH) + 63) & !63;
        let mut issued = 0usize;
        let mut ok = true;
        {
            let _ns = NoSyncGuard::new();
            let mut r0 = 0usize;
            while r0 < m && ok {
                let r1 = (r0 + step).min(m);
                ok = unsafe {
                    launch_packed_matvec(
                        &self.stream,
                        kind,
                        (w_ptr as *const u8).add(r0 * rb) as *const c_void,
                        x_ptr,
                        out_dev.add(r0),
                        r1 - r0,
                        k,
                    )
                    .is_ok()
                        && (softcap <= 0.0
                            || rsl_cuda_softcap_f32(
                                raw,
                                out_dev.add(r0),
                                (r1 - r0) as std::os::raw::c_long,
                                softcap,
                            ) == 0)
                        && rsl_cuda_side_after_main(raw) == 0
                        && rsl_cuda_side_d2h_slot(
                            raw,
                            pin.add(r0) as *mut c_void,
                            out_dev.add(r0) as *const c_void,
                            ((r1 - r0) * 4) as u64,
                            issued as c_int,
                        ) == 0
                };
                if ok {
                    issued += 1;
                }
                r0 = r1;
            }
        }
        // Collect every issued chunk (also on failure: the copies write `pin`).
        let mut r0 = 0usize;
        for c in 0..issued {
            let r1 = (r0 + step).min(m);
            if unsafe { rsl_cuda_side_wait_slot(raw, c as c_int) } != 0 {
                ok = false;
            } else if ok {
                // SAFETY: chunk [r0, r1) of `pin` has landed (its event completed).
                let src = unsafe { std::slice::from_raw_parts(pin.add(r0), r1 - r0) };
                out[r0..r1].copy_from_slice(src);
            }
            r0 = r1;
        }
        // Surface any execution fault of the chunk kernels.
        let synced = stream_sync(&self.stream);
        Some(ok && synced && consume_error_count() == 0)
    }

    /// The LM head of a device-resident forward: `out = W x` for a device row `x_dev`, the
    /// rows computed into `out_dev` (device scratch, `m` floats) and brought down as
    /// [`Self::matvec_chunked_d2h`] does — each quarter's copy behind the next quarter's
    /// kernel, so only the last one's is exposed (a 256K-row head's 1 MB pageable download
    /// after the whole step was ~0.2-0.3 ms of a ~4 ms Gemma token). Queued after whatever
    /// the stream holds. A `softcap` > 0 caps each quarter's logits on the device before
    /// its copy (`c * tanh(z / c)`, Gemma 2's final cap). `None` = not this path (a head
    /// under [`MATVEC_CHUNKED_MIN_ROWS`] rows, a shape the packed kernels do not take, the
    /// weight not placeable, the switch off, no side stream / pinned memory): the caller
    /// runs the head itself.
    ///
    /// # Safety
    /// `x_dev` (`k` floats) and `out_dev` (`m` floats) are live device memory on this
    /// cache's stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn head_matvec_d2h(
        &mut self,
        kind: CudaPackedKind,
        weight_key: usize,
        w_bytes: &[u8],
        x_dev: *const f32,
        out_dev: *mut f32,
        out: &mut [f32],
        m: usize,
        k: usize,
        softcap: f32,
    ) -> Option<bool> {
        if m < MATVEC_CHUNKED_MIN_ROWS
            || !matvec_chunked_d2h_enabled()
            || out.len() < m
            || k == 0
            || k % kind.k_alignment() != 0
            || w_bytes.len() < m * kind.row_bytes(k)
            || x_dev.is_null()
            || out_dev.is_null()
            || !self.ensure_weight(weight_key, w_bytes)
        {
            return None;
        }
        let w_ptr = self.weights[&weight_key].ptr as *const c_void;
        // SAFETY: the weight is this cache's device copy; x_dev / out_dev per the contract.
        unsafe {
            self.matvec_chunked_d2h(kind, w_ptr, x_dev, out_dev, &mut out[..m], m, k, softcap)
        }
    }

    /// Single-row packed matvec `out[M] = W(M,K) @ x[K]` on the device.
    /// Uploads the weight once (keyed by `weight_key`), copies `x` H2D,
    /// launches the kernel, copies `out` D2H. Returns false (caller
    /// falls back to CPU) on any bad shape / budget / kernel failure —
    /// leaving `out` untouched on failure.
    pub fn matvec_packed(
        &mut self,
        kind: CudaPackedKind,
        weight_key: usize,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
    ) -> bool {
        if m == 0 || k == 0 || x.len() != k || out.len() != m {
            return false;
        }
        if k % kind.k_alignment() != 0 || w_bytes.len() < m * kind.row_bytes(k) {
            return false;
        }
        if !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, m * 4)
        {
            return false;
        }
        let prof = phase_prof::enabled();
        let x_bytes: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, k * 4) };
        let t_h2d = prof.then(std::time::Instant::now);
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let h2d_ns = t_h2d.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let w_ptr = self.weights[&weight_key].ptr;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        let t_ker = prof.then(std::time::Instant::now);
        if m >= MATVEC_CHUNKED_MIN_ROWS && matvec_chunked_d2h_enabled() {
            // SAFETY: device pointers as for the single launch below.
            if let Some(ok) =
                unsafe { self.matvec_chunked_d2h(kind, w_ptr, x_ptr, out_ptr, out, m, k, 0.0) }
            {
                if prof {
                    phase_prof::add_single(
                        h2d_ns,
                        t_ker.map_or(0, |t| t.elapsed().as_nanos() as u64),
                        0,
                    );
                }
                return ok;
            }
        }
        // SAFETY: w/x/out are live device buffers on `self.stream` sized
        // for (M,K); the wrapper synchronizes before returning.
        let res = unsafe { launch_packed_matvec(&self.stream, kind, w_ptr, x_ptr, out_ptr, m, k) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
        }
        let ker_ns = t_ker.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, m * 4) };
        let t_d2h = prof.then(std::time::Instant::now);
        let ok = self.out_scratch.as_ref().unwrap().download(out_bytes);
        if prof {
            phase_prof::add_single(
                h2d_ns,
                ker_ns,
                t_d2h.map_or(0, |t| t.elapsed().as_nanos() as u64),
            );
        }
        ok
    }

    /// B2 (Kindi rmsfold): device-resident folded Q/K/V projection — the
    /// pre-attention RMSNorm + the Prism block-Hadamard rotation run ON the
    /// device and the rotated activation STAYS resident while all THREE PTQ1_0
    /// projections (`wq`/`wk`/`wv`) read it, ALL on this cache's stream (ordered
    /// — no cross-stream race) with the weights served from the resident weight
    /// cache. Mirrors the SYCL `try_folded_qkv_rmsfold_usm_f32` chain: it
    /// eliminates the per-projection CPU rotation AND the host round-trip the CPU
    /// path pays (CPU rmsnorm → CPU hadamard → upload → GPU matvec, ×3). q/k/v
    /// share one input + one rotation (the WHT depends only on the input + its
    /// width). `norm_weight` / `signs` cache device-side keyed by (host_ptr, len)
    /// so a layer's constants upload once, not per token.
    ///
    /// Returns false (caller runs the BYTE-IDENTICAL CPU path) on any bad shape /
    /// budget / kernel failure, leaving the outputs untouched. PTQ1_0 only.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_ptq1_0_qkv_rmsfold(
        &mut self,
        // `kind` is the folded weight format — `Ptq1_0` or its 2-bit sibling
        // `Pq2_0` (both Prism, k%128, one f16 scale per 128). rmsnorm/hadamard
        // are dtype-agnostic; only the per-projection matvec + row-bytes differ.
        kind: CudaPackedKind,
        hidden: &[f32],
        norm_weight: &[f32],
        signs: &[f32],
        block: usize,
        eps: f32,
        wq_key: usize,
        wq_bytes: &[u8],
        wk_key: usize,
        wk_bytes: &[u8],
        wv_key: usize,
        wv_bytes: &[u8],
        out_q: &mut [f32],
        out_k: &mut [f32],
        out_v: &mut [f32],
        mq: usize,
        mkv: usize,
        k: usize,
    ) -> bool {
        if !matches!(kind, CudaPackedKind::Ptq1_0 | CudaPackedKind::Pq2_0) {
            return false;
        }
        let align = kind.k_alignment();
        if mq == 0
            || mkv == 0
            || k == 0
            || block == 0
            || k % block != 0
            || k % align != 0
            || hidden.len() != k
            || norm_weight.len() < k
            || signs.len() < k
            || out_q.len() != mq
            || out_k.len() != mkv
            || out_v.len() != mkv
        {
            return false;
        }
        let rb = kind.row_bytes(k);
        if wq_bytes.len() < mq * rb || wk_bytes.len() < mkv * rb || wv_bytes.len() < mkv * rb {
            return false;
        }
        // Weights resident (upload + cache on first use, keyed by host addr).
        if !self.ensure_weight(wq_key, wq_bytes)
            || !self.ensure_weight(wk_key, wk_bytes)
            || !self.ensure_weight(wv_key, wv_bytes)
        {
            return false;
        }
        // Activation stages (k) + output (max m) + the cached norm/signs (k).
        let out_cap = mq.max(mkv) * 4;
        if !Self::ensure_scratch(&mut self.rmsfold_hidden, &self.stream, k * 4)
            || !Self::ensure_scratch(&mut self.rmsfold_hnorm, &self.stream, k * 4)
            || !Self::ensure_scratch(&mut self.rmsfold_xrot, &self.stream, k * 4)
            || !Self::ensure_scratch(&mut self.rmsfold_out, &self.stream, out_cap)
            || !Self::ensure_scratch(&mut self.rmsfold_wnorm, &self.stream, k * 4)
            || !Self::ensure_scratch(&mut self.rmsfold_signs, &self.stream, k * 4)
        {
            return false;
        }
        // Cache the per-layer norm weight + sign vector — upload only when the
        // (host_ptr, len) key changes (constant across a model's tokens). A grow
        // only happens on a wider layer, itself a key change, so the key check
        // alone suffices (no realloc signal needed).
        let wn_key = (norm_weight.as_ptr() as usize, k);
        if self.rmsfold_wnorm_key != Some(wn_key) {
            let b = unsafe { std::slice::from_raw_parts(norm_weight.as_ptr() as *const u8, k * 4) };
            if !self.rmsfold_wnorm.as_mut().unwrap().upload(b) {
                return false;
            }
            self.rmsfold_wnorm_key = Some(wn_key);
        }
        let sg_key = (signs.as_ptr() as usize, k);
        if self.rmsfold_signs_key != Some(sg_key) {
            let b = unsafe { std::slice::from_raw_parts(signs.as_ptr() as *const u8, k * 4) };
            if !self.rmsfold_signs.as_mut().unwrap().upload(b) {
                return false;
            }
            self.rmsfold_signs_key = Some(sg_key);
        }
        // Upload the raw hidden row (the ONE H2D per layer; the CPU path uploads a
        // rotated activation per projection, ×3).
        let hb = unsafe { std::slice::from_raw_parts(hidden.as_ptr() as *const u8, k * 4) };
        if !self.rmsfold_hidden.as_mut().unwrap().upload(hb) {
            return false;
        }
        // Stage 1 — GPU RMSNorm: hidden → hnorm.
        let hidden_ptr = self.rmsfold_hidden.as_ref().unwrap().ptr as *const f32;
        let wnorm_ptr = self.rmsfold_wnorm.as_ref().unwrap().ptr as *const f32;
        let hnorm_ptr = self.rmsfold_hnorm.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: three live device buffers on `self.stream` sized k; the wrapper
        // synchronizes before returning.
        if unsafe { rmsnorm_dev_f32(&self.stream, hidden_ptr, wnorm_ptr, hnorm_ptr, 1, k, eps) }
            .is_err()
        {
            return false;
        }
        // Stage 2 — GPU Hadamard: hnorm → xrot (resident; no host copy).
        let hnorm_cptr = self.rmsfold_hnorm.as_ref().unwrap().ptr as *const f32;
        let signs_ptr = self.rmsfold_signs.as_ref().unwrap().ptr as *const f32;
        let xrot_ptr = self.rmsfold_xrot.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: live device buffers on `self.stream` sized k; wrapper syncs.
        if unsafe { hadamard_forward(&self.stream, hnorm_cptr, signs_ptr, xrot_ptr, k, block) }
            .is_err()
        {
            return false;
        }
        // Stage 3 — three PTQ1_0 matvecs read the SAME resident rotated activation
        // (q/k/v), each writing the shared `rmsfold_out` then downloading to its
        // host output before the next overwrites it (ordered on one stream).
        let xrot_cptr = self.rmsfold_xrot.as_ref().unwrap().ptr as *const f32;
        for (w_key, out, m) in [
            (wq_key, &mut *out_q, mq),
            (wk_key, &mut *out_k, mkv),
            (wv_key, &mut *out_v, mkv),
        ] {
            let w_ptr = self.weights[&w_key].ptr;
            let out_ptr = self.rmsfold_out.as_ref().unwrap().ptr as *mut f32;
            // SAFETY: w (cached), xrot (resident), out (scratch ≥ m) live on
            // `self.stream`; the wrapper synchronizes before returning. The picker
            // routes by `kind` (PTQ1_0 vs its 2-bit PQ2_0 sibling).
            if unsafe { matvec_folded_dev(&self.stream, kind, w_ptr, xrot_cptr, out_ptr, m, k) }
                .is_err()
                || consume_error_count() != 0
            {
                return false;
            }
            let ob = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, m * 4) };
            if !self.rmsfold_out.as_ref().unwrap().download(ob) {
                return false;
            }
        }
        true
    }

    /// B2 (Kindi rmsfold+smfold): device-resident dense FFN for a folded hybrid
    /// layer (PTQ1_0). The whole FFN stays resident on THIS stream: GPU RMSNorm →
    /// Hadamard (gate/up input, "rmsfold") → gate + up matvec → SiLU-gate →
    /// Hadamard (down input, "smfold") → down matvec → one D2H of the result.
    /// Eliminates the two CPU Hadamard rotations + the per-projection host
    /// round-trips the CPU `dense_ffn_one_into` pays. `out` is `w_down(silu(
    /// w_gate(x))·w_up(x))` ONLY (ffn_out) — the caller adds the residual. Width-`d`
    /// stages reuse the `rmsfold_*` scratch (qkv + FFN never run in the same layer);
    /// the width-`d_ff` legs use the `ffn_*` buffers. Returns false ⇒ CPU path.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_ptq1_0_ffn_rmsfold_smfold(
        &mut self,
        // Folded weight format — `Ptq1_0` or the 2-bit `Pq2_0` (see the qkv twin).
        kind: CudaPackedKind,
        hidden: &[f32],
        norm_weight: &[f32],
        signs_in: &[f32],
        signs_ff: &[f32],
        block: usize,
        eps: f32,
        wg_key: usize,
        wg_bytes: &[u8],
        wu_key: usize,
        wu_bytes: &[u8],
        wd_key: usize,
        wd_bytes: &[u8],
        out: &mut [f32],
        d: usize,
        d_ff: usize,
    ) -> bool {
        if !matches!(kind, CudaPackedKind::Ptq1_0 | CudaPackedKind::Pq2_0) {
            return false;
        }
        let align = kind.k_alignment();
        if d == 0
            || d_ff == 0
            || block == 0
            || d % block != 0
            || d_ff % block != 0
            || d % align != 0
            || d_ff % align != 0
            || hidden.len() != d
            || norm_weight.len() < d
            || signs_in.len() < d
            || signs_ff.len() < d_ff
            || out.len() != d
        {
            return false;
        }
        let rb = kind.row_bytes(d);
        let rb_ff = kind.row_bytes(d_ff);
        // gate/up: [d_ff × d]; down: [d × d_ff].
        if wg_bytes.len() < d_ff * rb || wu_bytes.len() < d_ff * rb || wd_bytes.len() < d * rb_ff {
            return false;
        }
        if !self.ensure_weight(wg_key, wg_bytes)
            || !self.ensure_weight(wu_key, wu_bytes)
            || !self.ensure_weight(wd_key, wd_bytes)
        {
            return false;
        }
        // Width-`d` stages reuse the rmsfold scratch; width-`d_ff` legs are own.
        if !Self::ensure_scratch(&mut self.rmsfold_hidden, &self.stream, d * 4)
            || !Self::ensure_scratch(&mut self.rmsfold_hnorm, &self.stream, d * 4)
            || !Self::ensure_scratch(&mut self.rmsfold_xrot, &self.stream, d * 4)
            || !Self::ensure_scratch(&mut self.rmsfold_out, &self.stream, d * 4)
            || !Self::ensure_scratch(&mut self.ffn_gate, &self.stream, d_ff * 4)
            || !Self::ensure_scratch(&mut self.ffn_up, &self.stream, d_ff * 4)
            || !Self::ensure_scratch(&mut self.ffn_act, &self.stream, d_ff * 4)
            || !Self::ensure_scratch(&mut self.ffn_arot, &self.stream, d_ff * 4)
            || !Self::ensure_scratch(&mut self.ffn_wnorm, &self.stream, d * 4)
            || !Self::ensure_scratch(&mut self.rmsfold_signs, &self.stream, d * 4)
            || !Self::ensure_scratch(&mut self.ffn_signs_ff, &self.stream, d_ff * 4)
        {
            return false;
        }
        // FFN norm weight — SEPARATE key from `rmsfold_wnorm` (attn-norm vs
        // post-attn-norm alternate every layer; a shared key would thrash).
        let wn_key = (norm_weight.as_ptr() as usize, d);
        if self.ffn_wnorm_key != Some(wn_key) {
            let b = unsafe { std::slice::from_raw_parts(norm_weight.as_ptr() as *const u8, d * 4) };
            if !self.ffn_wnorm.as_mut().unwrap().upload(b) {
                return false;
            }
            self.ffn_wnorm_key = Some(wn_key);
        }
        // Gate/up-input signs (width `d`) reuse the rmsfold_signs cache — the same
        // width-`d` sign vector qkv uses, so the key never thrashes between them.
        let sg_key = (signs_in.as_ptr() as usize, d);
        if self.rmsfold_signs_key != Some(sg_key) {
            let b = unsafe { std::slice::from_raw_parts(signs_in.as_ptr() as *const u8, d * 4) };
            if !self.rmsfold_signs.as_mut().unwrap().upload(b) {
                return false;
            }
            self.rmsfold_signs_key = Some(sg_key);
        }
        // Down-input signs (width `d_ff`).
        let sf_key = (signs_ff.as_ptr() as usize, d_ff);
        if self.ffn_signs_ff_key != Some(sf_key) {
            let b = unsafe { std::slice::from_raw_parts(signs_ff.as_ptr() as *const u8, d_ff * 4) };
            if !self.ffn_signs_ff.as_mut().unwrap().upload(b) {
                return false;
            }
            self.ffn_signs_ff_key = Some(sf_key);
        }
        // Upload the raw hidden row once.
        let hb = unsafe { std::slice::from_raw_parts(hidden.as_ptr() as *const u8, d * 4) };
        if !self.rmsfold_hidden.as_mut().unwrap().upload(hb) {
            return false;
        }
        let hidden_ptr = self.rmsfold_hidden.as_ref().unwrap().ptr as *const f32;
        let wnorm_ptr = self.ffn_wnorm.as_ref().unwrap().ptr as *const f32;
        let hnorm_ptr = self.rmsfold_hnorm.as_ref().unwrap().ptr as *mut f32;
        // Stage 1 — RMSNorm: hidden → hnorm (d).
        // SAFETY: three live device buffers on `self.stream` sized d; wrapper syncs.
        if unsafe { rmsnorm_dev_f32(&self.stream, hidden_ptr, wnorm_ptr, hnorm_ptr, 1, d, eps) }
            .is_err()
        {
            return false;
        }
        // Stage 2 — rmsfold: hnorm → xrot (d; gate/up input, resident).
        let hnorm_cptr = self.rmsfold_hnorm.as_ref().unwrap().ptr as *const f32;
        let signs_ptr = self.rmsfold_signs.as_ref().unwrap().ptr as *const f32;
        let xrot_ptr = self.rmsfold_xrot.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: live device buffers on `self.stream` sized d; wrapper syncs.
        if unsafe { hadamard_forward(&self.stream, hnorm_cptr, signs_ptr, xrot_ptr, d, block) }
            .is_err()
        {
            return false;
        }
        // Stage 3 — gate + up matvecs read the SAME resident xrot (d → d_ff).
        let xrot_cptr = self.rmsfold_xrot.as_ref().unwrap().ptr as *const f32;
        let wg_ptr = self.weights[&wg_key].ptr;
        let wu_ptr = self.weights[&wu_key].ptr;
        let gate_ptr = self.ffn_gate.as_ref().unwrap().ptr as *mut f32;
        let up_ptr = self.ffn_up.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: cached weights + resident xrot + ffn scratch (≥ d_ff) on the
        // stream. The picker routes by `kind` (PTQ1_0 / PQ2_0).
        if unsafe { matvec_folded_dev(&self.stream, kind, wg_ptr, xrot_cptr, gate_ptr, d_ff, d) }
            .is_err()
            || unsafe { matvec_folded_dev(&self.stream, kind, wu_ptr, xrot_cptr, up_ptr, d_ff, d) }
                .is_err()
            || consume_error_count() != 0
        {
            return false;
        }
        // Stage 4 — SiLU-gate: act = silu(gate)·up (d_ff; resident).
        let gate_cptr = self.ffn_gate.as_ref().unwrap().ptr as *const f32;
        let up_cptr = self.ffn_up.as_ref().unwrap().ptr as *const f32;
        let act_ptr = self.ffn_act.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: live d_ff-sized device buffers on `self.stream`; wrapper syncs.
        if unsafe { silu_mul_f32(&self.stream, gate_cptr, up_cptr, act_ptr, d_ff) }.is_err() {
            return false;
        }
        // Stage 5 — smfold: act → arot (d_ff; down input, resident).
        let act_cptr = self.ffn_act.as_ref().unwrap().ptr as *const f32;
        let signs_ff_ptr = self.ffn_signs_ff.as_ref().unwrap().ptr as *const f32;
        let arot_ptr = self.ffn_arot.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: live d_ff-sized device buffers on `self.stream`; wrapper syncs.
        if unsafe { hadamard_forward(&self.stream, act_cptr, signs_ff_ptr, arot_ptr, d_ff, block) }
            .is_err()
        {
            return false;
        }
        // Stage 6 — down matvec: arot → out (d_ff → d).
        let arot_cptr = self.ffn_arot.as_ref().unwrap().ptr as *const f32;
        let wd_ptr = self.weights[&wd_key].ptr;
        let out_ptr = self.rmsfold_out.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: cached weight + resident arot + rmsfold_out (≥ d) on the stream.
        // Picker routes by `kind` (PTQ1_0 / PQ2_0).
        if unsafe { matvec_folded_dev(&self.stream, kind, wd_ptr, arot_cptr, out_ptr, d, d_ff) }
            .is_err()
            || consume_error_count() != 0
        {
            return false;
        }
        let ob = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, d * 4) };
        if !self.rmsfold_out.as_ref().unwrap().download(ob) {
            return false;
        }
        true
    }

    /// Device-resident single-row packed matvec — the MoE tiered-expert fast
    /// path. Identical math to [`Self::matvec_packed`], but the weight is
    /// ALREADY on the device (`w_ptr_dev`, e.g. a `cudaMallocManaged` buffer
    /// backing a promoted expert): no `weight_key` lookup and **no host→device
    /// weight upload** — that per-call re-streaming is exactly what the device
    /// tier exists to skip. `w_nbytes` is the allocation length, checked against
    /// the format's row stride exactly as the uploading path does. Only `x`
    /// (H2D) and `out` (D2H) still cross the bus. Returns false (caller falls
    /// through to the upload path / CPU) on bad shape / scratch / kernel
    /// failure, leaving `out` untouched. Weight-buffer ownership stays with the
    /// caller's `Tensor` — this cache never frees `w_ptr_dev`.
    ///
    /// # Safety
    /// `w_ptr_dev` must be a live device-accessible pointer (CUDA device or
    /// managed/unified memory) of at least `w_nbytes` bytes on this cache's
    /// device, valid for the duration of the call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matvec_packed_dev_resident(
        &mut self,
        kind: CudaPackedKind,
        w_ptr_dev: *const c_void,
        w_nbytes: usize,
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
    ) -> bool {
        if m == 0 || k == 0 || x.len() != k || out.len() != m {
            return false;
        }
        if w_ptr_dev.is_null() {
            return false;
        }
        if k % kind.k_alignment() != 0 || w_nbytes < m * kind.row_bytes(k) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = w_ptr_dev;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: w is a caller-guaranteed live device buffer; x/out are live
        // device scratch on `self.stream` sized for (M,K); the wrapper
        // synchronizes before returning. Kernel dispatch mirrors
        // `matvec_packed` exactly (same per-format row_dot → bit-exact).
        let res = unsafe {
            match kind {
                CudaPackedKind::Ptq1_0 => {
                    matvec_ptq1_0_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Q8_0 => {
                    matvec_q8_0_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Q4_K => {
                    matvec_q4_k_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Q6_K => {
                    matvec_q6_k_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Q5_K => {
                    matvec_q5_k_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Q2_K => {
                    matvec_q2_k_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Q8_K => {
                    matvec_q8_k_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Q4_0 => {
                    matvec_q4_0_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Q5_0 => {
                    matvec_q5_0_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Q4_1 => {
                    matvec_q4_1_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Q5_1 => {
                    matvec_q5_1_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Iq4_Nl => {
                    matvec_iq4_nl_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Iq4_Xs => {
                    matvec_iq4_xs_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Iq2_Xxs => {
                    matvec_iq2_xxs_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Iq2_Xs => {
                    matvec_iq2_xs_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Iq2_S => {
                    matvec_iq2_s_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Iq3_Xxs => {
                    matvec_iq3_xxs_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Iq3_S => {
                    matvec_iq3_s_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Iq1_S => {
                    matvec_iq1_s_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Iq1_M => {
                    matvec_iq1_m_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Nvfp4 => {
                    matvec_nvfp4_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Nvfp4Ggml => {
                    matvec_nvfp4g_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Mxfp4Ggml => {
                    matvec_mxfp4g_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Mxfp4 => {
                    matvec_mxfp4_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Mxfp6 => {
                    matvec_mxfp6_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Mxfp8 => {
                    matvec_mxfp8_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Q3_K => {
                    matvec_q3_k_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Pq2_0 => {
                    matvec_pq2_0_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Ma2
                | CudaPackedKind::Ma3
                | CudaPackedKind::Ma4
                | CudaPackedKind::Ma5
                | CudaPackedKind::Ma6
                | CudaPackedKind::Ma8 => {
                    launch_packed_matvec(&self.stream, kind, w_ptr, x_ptr, out_ptr, m, k)
                }
                CudaPackedKind::Q2_0 => Err(CudaError::Kernel(-1)),
            }
        };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// Device-I/O packed matvec — the on-device activation-residency primitive
    /// (#2). Identical math to [`Self::matvec_packed`], but BOTH `x` and `out`
    /// are ALREADY device pointers on this cache's stream, so there is **no
    /// H2D upload of x and no D2H download of out** — the activation stays
    /// resident across ops. The weight is still host-keyed (`weight_key` =
    /// `w_bytes.as_ptr()`), uploaded once + cached via [`Self::ensure_weight`]
    /// (attention/dense layer weights aren't promoted, unlike MoE experts).
    /// Bit-exact to `matvec_packed` (same per-format row_dot). Returns false
    /// (caller falls back to the host-I/O path) on bad shape / budget / kernel
    /// failure; `out_dev` is then undefined and the caller must not consume it.
    ///
    /// # Safety
    /// `x_dev` (≥ `k` f32) and `out_dev` (≥ `m` f32) are live device pointers on
    /// this cache's stream for the call; the wrapper synchronizes before return.
    #[allow(clippy::too_many_arguments)]
    /// Push the process-wide Q4_K W4A8 decision (`q4k_w4a8_enabled()`) for the
    /// GRAPH decode paths; call before `decode_attn_block_f32_graph` /
    /// `decode_step_graph_f32` (it is read at capture time).
    pub fn set_q4k_w4a8_allowed(&mut self, on: bool) {
        self.q4k_w4a8_allowed = on;
    }

    /// Several decode projections that read the SAME device input `x_dev` (length
    /// `k`): q/k/v off the attn-norm, gate/up off the ffn-norm. Each entry is
    /// `(kind, weight_key, weight_bytes, out_dev, m)`. When every matrix is Q4_K /
    /// Q6_K they run as ONE fused MMVQ launch (with W4A8 selected: one int8 quant
    /// pass + the DP4A body on the Q4_K rows) — bit-identical to the separate
    /// matvecs of the same flavor, minus the per-launch
    /// ramp/tail that left the small k/v projections under-filling the GPU.
    /// Otherwise (other kinds, `RUSTLLAMA_MMVQ_FUSE=0`, …) it runs the separate
    /// `matvec_packed_dev_io` calls. Plain launches only → graph-capturable.
    ///
    /// # Safety
    /// Same contract as [`Self::matvec_packed_dev_io`] for every entry.
    pub unsafe fn matvec_packed_dev_io_multi(
        &mut self,
        mats: &[(CudaPackedKind, usize, &[u8], *mut f32, usize)],
        x_dev: *const f32,
        k: usize,
    ) -> bool {
        // An all-Q8_0 group (Q8_0 models' q/k/v, gate/up): the Q8_0 MMVQ multi launch.
        let q80 = (1..=3).contains(&mats.len())
            && k > 0
            && k % 32 == 0
            && !x_dev.is_null()
            && mats.iter().all(|&(kind, _, bytes, out, m)| {
                kind == CudaPackedKind::Q8_0
                    && m > 0
                    && !out.is_null()
                    && bytes.len() >= m * kind.row_bytes(k)
            });
        if q80
            && mats
                .iter()
                .all(|&(_, key, bytes, _, _)| self.ensure_weight(key, bytes))
        {
            let mut fm = [(std::ptr::null::<c_void>(), std::ptr::null_mut::<f32>(), 0); 3];
            for (i, &(_, key, _, out, m)) in mats.iter().enumerate() {
                fm[i] = (self.weights[&key].ptr as *const c_void, out, m);
            }
            // SAFETY: cached device weights sized (m,k); x/outs live device pointers on
            // this stream (the caller's contract).
            if let Ok(true) =
                unsafe { matvec_q80_multi_f32(&self.stream, &fm[..mats.len()], x_dev, k) }
            {
                return true;
            }
        }
        // A group of the generic MMVQ family (Q4_0 / IQ4_XS / Q3_K ... models): one format,
        // or one beside Q4_K / Q5_K matrices (the v of IQ3_M / Q2_K / Q3_K_M / IQ4_XS
        // models) — not where Q4_K's separate matvec would be the W4A8 kernel.
        if let Some(kind0) = mats
            .iter()
            .map(|m| m.0)
            .find(|&kd| gen_mmvq_fmt(kd).is_some())
        {
            let ok = (1..=3).contains(&mats.len())
                && k > 0
                && !x_dev.is_null()
                && mats.iter().all(|&(kind, _, bytes, out, m)| {
                    (kind == kind0
                        || kind == CudaPackedKind::Q5_K
                        || (kind == CudaPackedKind::Q4_K && !self.q4k_w4a8))
                        && m > 0
                        && !out.is_null()
                        && k % kind.k_alignment() == 0
                        && bytes.len() >= m * kind.row_bytes(k)
                });
            if ok
                && mats
                    .iter()
                    .all(|&(_, key, bytes, _, _)| self.ensure_weight(key, bytes))
            {
                let mut fm = [(
                    kind0,
                    std::ptr::null::<c_void>(),
                    std::ptr::null_mut::<f32>(),
                    0,
                ); 3];
                for (i, &(kind, key, _, out, m)) in mats.iter().enumerate() {
                    fm[i] = (kind, self.weights[&key].ptr as *const c_void, out, m);
                }
                // SAFETY: cached device weights sized (m,k); x/outs live device pointers on
                // this stream (the caller's contract).
                if let Ok(true) =
                    unsafe { matvec_gen_mixed_multi_f32(&self.stream, &fm[..mats.len()], x_dev, k) }
                {
                    return true;
                }
            }
        }
        // A group with Q5_K (Q5_K_M models: Q5_K q/k + Q6_K v, Q5_K gate/up).
        let q5 = (1..=3).contains(&mats.len())
            && k > 0
            && k % 256 == 0
            && !x_dev.is_null()
            && mats.iter().any(|&(kind, ..)| kind == CudaPackedKind::Q5_K)
            && mats.iter().all(|&(kind, _, bytes, out, m)| {
                m > 0
                    && !out.is_null()
                    && bytes.len() >= m * kind.row_bytes(k)
                    && matches!(kind, CudaPackedKind::Q5_K | CudaPackedKind::Q6_K)
            });
        if q5
            && mats
                .iter()
                .all(|&(_, key, bytes, _, _)| self.ensure_weight(key, bytes))
        {
            let mut fm = [(
                false,
                std::ptr::null::<c_void>(),
                std::ptr::null_mut::<f32>(),
                0,
            ); 3];
            for (i, &(kind, key, _, out, m)) in mats.iter().enumerate() {
                fm[i] = (
                    kind == CudaPackedKind::Q6_K,
                    self.weights[&key].ptr as *const c_void,
                    out,
                    m,
                );
            }
            // SAFETY: cached device weights sized (m,k); x/outs live device pointers on
            // this stream (the caller's contract).
            if let Ok(true) =
                unsafe { matvec_mmvq_multi_q5(&self.stream, &fm[..mats.len()], x_dev, k) }
            {
                return true;
            }
        }
        let fusable = (1..=3).contains(&mats.len())
            && k > 0
            && k % 256 == 0
            && !x_dev.is_null()
            && mats.iter().all(|&(kind, _, bytes, out, m)| {
                m > 0
                    && !out.is_null()
                    && bytes.len() >= m * kind.row_bytes(k)
                    && matches!(kind, CudaPackedKind::Q6_K | CudaPackedKind::Q4_K)
            });
        if fusable
            && mats
                .iter()
                .all(|&(_, key, bytes, _, _)| self.ensure_weight(key, bytes))
        {
            let mut fm = [(
                false,
                std::ptr::null::<c_void>(),
                std::ptr::null_mut::<f32>(),
                0,
            ); 3];
            for (i, &(kind, key, _, out, m)) in mats.iter().enumerate() {
                let wp = self.weights[&key].ptr as *const c_void;
                fm[i] = (kind == CudaPackedKind::Q6_K, wp, out, m);
            }
            // SAFETY: weights are cached device buffers sized (m,k); x/outs are
            // caller-guaranteed live device pointers on this stream.
            // W4A8 selected (lossy, verdict-gated): one int8 quant pass for the group.
            let int8 = self.q4k_w4a8;
            if let Ok(true) =
                unsafe { matvec_mmvq_multi(&self.stream, &fm[..mats.len()], x_dev, k, int8) }
            {
                return true;
            }
        }
        mats.iter().all(|&(kind, key, bytes, out, m)| unsafe {
            self.matvec_packed_dev_io(kind, key, bytes, x_dev, out, m, k)
        })
    }

    /// FFN down-projection that ACCUMULATES into `ph_dev` (the residual stream):
    /// `ph += W_down·act`, folding the separate `add_f32` into the matvec store. Only
    /// Q4_K / Q6_K (via their MMVQ accum entries); returns false for other kinds or when
    /// the MMVQ path is unavailable, so the caller runs the matvec + separate add.
    /// Bit-exact to that path (the dot is unchanged; the store adds instead of sets).
    ///
    /// # Safety
    /// Same contract as [`Self::matvec_packed_dev_io`] (`ph_dev` is the device residual
    /// vector of length `m`).
    pub unsafe fn matvec_down_accum_dev_io(
        &mut self,
        kind: CudaPackedKind,
        weight_key: usize,
        w_bytes: &[u8],
        x_dev: *const f32,
        ph_dev: *mut f32,
        m: usize,
        k: usize,
    ) -> bool {
        let gen = gen_mmvq_fmt(kind);
        let kmod = if kind == CudaPackedKind::Q8_0 || gen.is_some() {
            kind.k_alignment()
        } else {
            256
        };
        if m == 0 || k == 0 || k % kmod != 0 || x_dev.is_null() || ph_dev.is_null() {
            return false;
        }
        if gen.is_none()
            && !matches!(
                kind,
                CudaPackedKind::Q4_K
                    | CudaPackedKind::Q5_K
                    | CudaPackedKind::Q6_K
                    | CudaPackedKind::Q8_0
            )
        {
            return false;
        }
        if w_bytes.len() < m * kind.row_bytes(k) || !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr as *const c_void;
        // SAFETY: w is a cached device buffer sized (m,k); x/ph are caller-guaranteed
        // live device pointers on this stream. -1 ⇒ MMVQ path unavailable (caller falls
        // back); 0 ⇒ accumulated; else a CUDA error.
        let rc = unsafe {
            match kind {
                CudaPackedKind::Q4_K => rsl_cuda_matvec_q4_k_accum_f32(
                    self.stream.raw(),
                    w_ptr,
                    x_dev,
                    ph_dev,
                    m as c_int,
                    k as c_int,
                ),
                CudaPackedKind::Q8_0 => rsl_cuda_matvec_q8_0_accum_f32(
                    self.stream.raw(),
                    w_ptr,
                    x_dev,
                    ph_dev,
                    m as c_int,
                    k as c_int,
                ),
                CudaPackedKind::Q5_K => rsl_cuda_matvec_q5_k_accum_f32(
                    self.stream.raw(),
                    w_ptr,
                    x_dev,
                    ph_dev,
                    m as c_int,
                    k as c_int,
                ),
                _ if gen.is_some() => rsl_cuda_matvec_gen_accum_f32(
                    self.stream.raw(),
                    gen.unwrap_or(0) as c_int,
                    w_ptr,
                    x_dev,
                    ph_dev,
                    m as c_int,
                    k as c_int,
                ),
                _ => rsl_cuda_matvec_q6_k_accum_f32(
                    self.stream.raw(),
                    w_ptr,
                    x_dev,
                    ph_dev,
                    m as c_int,
                    k as c_int,
                ),
            }
        };
        rc == 0
    }

    pub unsafe fn matvec_packed_dev_io(
        &mut self,
        kind: CudaPackedKind,
        weight_key: usize,
        w_bytes: &[u8],
        x_dev: *const f32,
        out_dev: *mut f32,
        m: usize,
        k: usize,
    ) -> bool {
        if m == 0 || k == 0 || x_dev.is_null() || out_dev.is_null() {
            return false;
        }
        if k % kind.k_alignment() != 0 || w_bytes.len() < m * kind.row_bytes(k) {
            return false;
        }
        if !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr;
        // SAFETY: w is cached device memory of the right size; x_dev/out_dev are
        // caller-guaranteed live device pointers on this stream; the wrapper
        // synchronizes. Same per-format row_dot as `matvec_packed` → bit-exact.
        let res = unsafe {
            match kind {
                CudaPackedKind::Ptq1_0 => {
                    matvec_ptq1_0_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Q8_0 => {
                    // The MMVQ kernel straight off the packed blocks (no repack needed;
                    // matvec_q8_0_packed_f32 dispatches to it). With it off
                    // (RUSTLLAMA_Q80_MMVQ=0): the aligned repacked decode matvec (A/B via
                    // RUSTLLAMA_Q8_REPACK_DECODE), reusing the prefill-built repack, else
                    // the byte-packed matvec when the repack isn't cached.
                    if q8_0_mmvq_on() {
                        matvec_q8_0_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                    } else if q8_repack_decode_enabled() {
                        match matvec_q8_0_repacked(&self.stream, w_ptr, x_dev, out_dev, m, k) {
                            Ok(()) => Ok(()),
                            Err(_) => {
                                matvec_q8_0_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                            }
                        }
                    } else {
                        matvec_q8_0_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                    }
                }
                CudaPackedKind::Q4_K => {
                    // A1: lossy W4A8 int8-activation matvec where its verdict
                    // enabled it (the kernel requires K % 256 == 0); else the
                    // bit-exact f32 warp matvec. Only the eager block sets the
                    // flag — the graph twin forces it off (W4A8 syncs internally,
                    // so it is not capturable).
                    if self.q4k_w4a8 && k % 256 == 0 {
                        matvec_q4_k_w4a8(&self.stream, w_ptr as *const c_void, x_dev, out_dev, m, k)
                    } else {
                        matvec_q4_k_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                    }
                }
                CudaPackedKind::Q6_K => {
                    matvec_q6_k_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Q5_K => {
                    matvec_q5_k_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Q2_K => {
                    matvec_q2_k_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Q8_K => {
                    matvec_q8_k_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Q4_0 => {
                    matvec_q4_0_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Q5_0 => {
                    matvec_q5_0_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Q4_1 => {
                    matvec_q4_1_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Q5_1 => {
                    matvec_q5_1_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Iq4_Nl => {
                    matvec_iq4_nl_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Iq4_Xs => {
                    matvec_iq4_xs_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Iq2_Xxs => {
                    matvec_iq2_xxs_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Iq2_Xs => {
                    matvec_iq2_xs_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Iq2_S => {
                    matvec_iq2_s_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Iq3_Xxs => {
                    matvec_iq3_xxs_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Iq3_S => {
                    matvec_iq3_s_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Iq1_S => {
                    matvec_iq1_s_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Iq1_M => {
                    matvec_iq1_m_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Nvfp4 => {
                    matvec_nvfp4_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Nvfp4Ggml => {
                    matvec_nvfp4g_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Mxfp4Ggml => {
                    matvec_mxfp4g_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Mxfp4 => {
                    matvec_mxfp4_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Mxfp6 => {
                    matvec_mxfp6_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Mxfp8 => {
                    matvec_mxfp8_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Q3_K => {
                    matvec_q3_k_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Pq2_0 => {
                    matvec_pq2_0_packed_f32(&self.stream, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Ma2
                | CudaPackedKind::Ma3
                | CudaPackedKind::Ma4
                | CudaPackedKind::Ma5
                | CudaPackedKind::Ma6
                | CudaPackedKind::Ma8 => {
                    launch_packed_matvec(&self.stream, kind, w_ptr, x_dev, out_dev, m, k)
                }
                CudaPackedKind::Q2_0 => Err(CudaError::Kernel(-1)),
            }
        };
        res.is_ok() && consume_error_count() == 0
    }

    /// `out[n][m] = W x[n][k]` for a DENSE weight (`kind`, f32 math over the stored
    /// elements), device in and out: a warp a row at `n == 1`, else a 64 x 64 tiled f32
    /// GEMM. The weight's host bytes upload once, keyed by `weight_key` as the packed
    /// weights are. `k` must be a multiple of 8. For the unquantized tensors a quantized
    /// GGUF keeps (Gemma 3n / 4's small projections).
    ///
    /// # Safety
    /// `x_dev` (>= `n*k` floats, 16-byte aligned) / `out_dev` (>= `n*m`) are live device
    /// pointers on this cache's stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matvec_dense_dev_io(
        &mut self,
        kind: DenseKind,
        weight_key: usize,
        w_bytes: &[u8],
        x_dev: *const f32,
        out_dev: *mut f32,
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        if m == 0 || k == 0 || n == 0 || k % 8 != 0 || x_dev.is_null() || out_dev.is_null() {
            return false;
        }
        if w_bytes.len() < m * k * kind.elem_bytes() || !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr as *const c_void;
        let kc = match kind {
            DenseKind::F32 => 0,
            DenseKind::F16 => 1,
            DenseKind::Bf16 => 2,
        };
        // SAFETY: w is cached device memory of `m * k` elements; x_dev / out_dev are
        // caller-guaranteed live device pointers on this stream.
        let rc = unsafe {
            rsl_cuda_dense_mm(
                self.stream.raw(),
                w_ptr,
                kc,
                x_dev,
                out_dev,
                m as c_int,
                k as c_int,
                n as c_int,
            )
        };
        rc == 0 && consume_error_count() == 0
    }

    /// Set the device-resident PREFILL block's GEMM selection from the caller's
    /// per-model verdicts (prefill-GEMM paths), so the batched device-I/O GEMM
    /// picks the SAME fast kernel the host-in/host-out prefill path would. All
    /// false ⇒ the bit-exact per-kind batched matvec.
    pub fn set_prefill_gemm(
        &mut self,
        q8_0_w8a8_tc: bool,
        q8_0_f32: bool,
        q4_k_w8a8_tc: bool,
        q4_k_f32: bool,
    ) {
        self.prefill_q8_0_w8a8_tc = q8_0_w8a8_tc;
        self.prefill_q8_0_f32 = q8_0_f32;
        self.prefill_q4_k_w8a8_tc = q4_k_w8a8_tc;
        self.prefill_q4_k_f32 = q4_k_f32;
    }

    /// Route Q6_K prefill batches through the Q6_K->Q8_0 re-quant + Q8_0 int8-TC GEMM
    /// (Q6_K has no native TC GEMM). `accel` sets this from `q6_k_via_q8_0_tc_enabled`
    /// before the device-resident prefill block runs; fail-closed off ⇒ the matvec.
    pub fn set_prefill_q6k(&mut self, enabled: bool) {
        self.prefill_q6_k_via_q8_0 = enabled;
    }

    /// Route Q5_0 prefill batches through the register-blocked f32 GEMM. `accel` sets
    /// this from the `gemm:q5_0_f32` verdict; fail-closed off ⇒ the batched matvec.
    pub fn set_prefill_q5_0(&mut self, enabled: bool) {
        self.prefill_q5_0_f32 = enabled;
    }

    /// Route Q5_K prefill batches through the int8 Q5_K GEMM. `accel` sets this from the
    /// `gemm:q5_k_w8a8_tc` verdict; fail-closed off ⇒ the batched matvec.
    pub fn set_prefill_q5_k(&mut self, enabled: bool) {
        self.prefill_q5_k_w8a8_tc = enabled;
    }

    /// Route Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / Q3_K prefill batches through the raw-block int8
    /// GEMM.
    /// `accel` sets this from the `gemm:raw_w8a8_tc` verdict; fail-closed off ⇒ the
    /// batched matvec.
    pub fn set_prefill_raw_w8a8(&mut self, enabled: bool) {
        self.prefill_raw_w8a8 = enabled;
    }

    /// Run a MoE prefill layer's routed experts in one launch per GEMM (gate+up, down)
    /// where their kinds allow. `accel` sets this from the `gemm:moe_grouped` verdict.
    pub fn set_prefill_moe_grouped(&mut self, enabled: bool) {
        self.prefill_moe_grouped = enabled;
    }

    /// Run the grouped expert downs on int8 tensor cores (W8A8) instead of the f32 GEMM.
    /// `accel` sets this from the `gemm:moe_down_w8a8` verdict.
    pub fn set_prefill_moe_down_w8a8(&mut self, enabled: bool) {
        self.prefill_moe_down_w8a8 = enabled;
    }

    /// Sort MoE prefill rows by expert on the device where every expert launch is grouped
    /// (no picks download / host sort / table upload per layer). `accel` sets this from
    /// the `moe:dev_sort` verdict.
    pub fn set_prefill_moe_dev_sort(&mut self, enabled: bool) {
        self.prefill_moe_dev_sort = enabled;
    }

    /// The experts device-resident MoE prefill layers routed their rows to (`[n, top_k]`
    /// per layer, pick order), TAKEN: every layer's picks that reached the host since the
    /// last call. A device-sorted layer's come down asynchronously and may arrive a call
    /// or two late (the host does not wait on the layer for them); a host-sorted layer's
    /// are there at once.
    pub fn moe_prefill_take_ids(&mut self) -> Vec<i32> {
        for sl in self.moe_pf_picks.iter_mut().filter(|sl| sl.pending) {
            // SAFETY: a live event of this slot.
            let q = unsafe { rsl_cuda_event_query(sl.ev) };
            if q == 0 {
                continue;
            }
            sl.pending = false;
            if let (1, Some(b)) = (q, sl.buf.as_ref()) {
                // SAFETY: the copy into `b` (>= n ints) has completed.
                let v = unsafe { std::slice::from_raw_parts(b.ptr as *const i32, sl.n) };
                self.moe_pf_ids.extend_from_slice(v);
            }
        }
        std::mem::take(&mut self.moe_pf_ids)
    }

    /// Select the FP16-WMMA tensor-core flash-attn prefill kernel (vs the scalar
    /// f32 one) for the device-resident prefill block's attention. `accel` sets
    /// this from the `attn:prefill_tc` verdict before the block runs; lossy, so
    /// fail-closed off by default.
    pub fn set_prefill_flash_tc(&mut self, enabled: bool) {
        self.prefill_flash_tc = enabled;
    }

    /// Store the shared attention KV mirror as f16 (vs f32) — halves the KV bytes
    /// read by both the prefill flash-TC and the decode flash. Set by `accel` from
    /// the `attn:kv_mirror_f16` verdict, gated to head_dim % 16 == 0 AND the TC
    /// prefill path. The mirror shape key includes this flag, so a toggle reallocs
    /// the mirror; fail-closed off ⇒ the f32 mirror path is byte-identical.
    /// Bind the per-layer device KV mirrors to the host KV cache's current identity.
    ///
    /// `epoch` is the caller's host-KV content epoch (bumped whenever the host cache is reset
    /// or restored from a prefix snapshot WITHOUT replaying a prefill): if it differs from the
    /// one the mirrors were validated under, every layer's valid length drops to 0 so the next
    /// block re-seeds from the host cache instead of attending over another sequence's rows.
    /// `cap` (when `Some`) additionally truncates the valid length - the host kept only that
    /// many positions of the live sequence, so anything past it in the mirror is stale.
    /// Without this, a prompt served from the cross-request prefix-cache pool decoded against
    /// the PREVIOUS request's K/V (same prompt, temp 0, answer mixed with another prompt).
    /// Let the next decode steps leave their K/V scatter into the host slabs running
    /// on the drain helper. The caller then MUST call [`Self::join_decode_drain`]
    /// before it touches or releases those slabs (the decode forward joins at its end).
    pub fn set_decode_scatter_async(&mut self, on: bool) {
        self.decode_scatter_async = on;
    }

    /// A decode step's K/V scatter or a prefill block's K/V drain is still running
    /// (see [`Self::join_decode_drain`]).
    pub fn decode_drain_pending(&self) -> bool {
        self.decode_drain.is_some() || self.prefill_drain.is_some()
    }

    /// Allow / forbid the per-layer prefill graphs (`prefill_layer_graph_run`) — the parity
    /// probe's A/B; forbidding drops the captured ones.
    pub fn set_prefill_layer_graph(&mut self, on: bool) {
        self.prefill_graph_on = on;
        if !on {
            self.prefill_layer_graphs = Vec::new();
            self.prefill_layer_seen = Vec::new();
        }
    }

    /// The per-layer prefill graphs' counters so far: layer parts replayed, captured, and
    /// issued eagerly where a graph could have run.
    pub fn prefill_layer_graph_stats(&self) -> [u64; 3] {
        self.prefill_graph_stats
    }

    /// Wait for the last decode step's K/V scatter and the last prefill block's K/V
    /// drain (no-op when neither is running): every write into the host slabs that
    /// the drain helper still has in flight.
    pub fn join_decode_drain(&mut self) {
        if let Some(mut j) = self.decode_drain.take() {
            j.finish();
        }
        self.join_prefill_drain();
    }

    /// Drain `n` rows of one layer's K/V from a device staging — K then V, each head-major
    /// `[n_kv_heads][n][head_dim]` f32, written by kernels already queued on this stream —
    /// into the host slabs `k_host` / `v_host` (`[n_kv_heads][max_ctx][head_dim]`) at rows
    /// `pos0..pos0 + n`, on the prefill block's drain helper: the side stream waits for those
    /// kernels (an event, not a host sync), the copies go through the pinned bounce and the
    /// copy crew, and the call returns at once — the job runs while the caller queues its
    /// later layers. One job at a time: the previous one is joined first. The staging and
    /// the slabs must stay alive and untouched until [`Self::join_kv_rows_drain`]. `false`
    /// (nothing queued) where the async drain does not apply (a chunk under the drain's
    /// floor, `RUSTLLAMA_PREFILL_KV_DRAIN_ASYNC=0`, no side stream): copy in line instead.
    /// The per-layer device forwards (the hybrid's attention layers) drain through this.
    ///
    /// # Safety
    /// `stage` is a device pointer of `2 * n_kv_heads * n * head_dim` floats on this
    /// stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn drain_kv_rows_async(
        &mut self,
        stage: *const f32,
        k_host: &mut [f32],
        v_host: &mut [f32],
        n_kv_heads: usize,
        head_dim: usize,
        max_ctx: usize,
        pos0: usize,
        n: usize,
    ) -> bool {
        let row = n * head_dim * 4;
        let need = n_kv_heads * max_ctx * head_dim;
        if stage.is_null()
            || n == 0
            || pos0 + n > max_ctx
            || k_host.len() < need
            || v_host.len() < need
            || 2 * n_kv_heads * row < prefill_kv_drain_min_bytes()
            || !prefill_kv_drain_async()
            || unsafe { rsl_cuda_side_stream_ensure(self.stream.raw()) } != 0
        {
            return false;
        }
        // The helper takes one job at a time (and see the prefill block's start_drain: the
        // previous job ends BEFORE the side stream is told to wait for this staging).
        if let Some(mut j) = self.decode_drain.take() {
            j.finish();
        }
        if !self.join_prefill_drain() {
            return false;
        }
        let evented = !phase_prof::enabled()
            && prefill_kv_drain_event()
            && unsafe { rsl_cuda_side_after_main(self.stream.raw()) } == 0;
        if !evented && !stream_sync(&self.stream) {
            return false;
        }
        if self.prefill_drain_worker.is_none() {
            self.prefill_drain_worker = KvDrainWorker::spawn();
        }
        let job = KvDrainJob {
            raw: self.stream.raw() as usize,
            sk: stage as usize,
            sv: stage as usize + n_kv_heads * row,
            kp: k_host.as_mut_ptr() as usize + pos0 * head_dim * 4,
            vp: v_host.as_mut_ptr() as usize + pos0 * head_dim * 4,
            pitch: (max_ctx * head_dim * 4) as u64,
            row: row as u64,
            heads: n_kv_heads as u64,
            codec: None,
            at0: 0,
            at_pitch: 0,
            scatter: None,
        };
        match self
            .prefill_drain_worker
            .as_ref()
            .and_then(|w| w.submit(job))
        {
            Some(j) => {
                self.prefill_drain = Some((j, 0, k_host.as_ptr() as usize));
                true
            }
            None => false,
        }
    }

    /// Wait for every K/V drain [`Self::drain_kv_rows_async`] (or a prefill block / decode
    /// step) left running; `false` if a copy failed (the host rows it was writing are
    /// stale: copy them again in line).
    pub fn join_kv_rows_drain(&mut self) -> bool {
        if let Some(mut j) = self.decode_drain.take() {
            j.finish();
        }
        self.join_prefill_drain()
    }

    /// Wait for the last prefill block's K/V drain; `false` if its copies failed.
    fn join_prefill_drain(&mut self) -> bool {
        match self.prefill_drain.take() {
            Some((mut j, _, _)) => j.finish(),
            None => true,
        }
    }

    pub fn sync_attn_kv(&mut self, epoch: u64, cap: Option<usize>) {
        // A re-seed reads the host slabs, so a reset joins everything writing them;
        // otherwise a prefill block's drain keeps running into the next layer's block
        // (it writes its own layer's slabs, and a block that would re-seed from those
        // joins it first).
        if self.attn_kv_epoch != epoch || cap.is_some() {
            self.join_decode_drain();
        } else if let Some(mut j) = self.decode_drain.take() {
            j.finish();
        }
        if self.attn_kv_epoch != epoch {
            self.attn_kv_epoch = epoch;
            // Every slot's rows are about to be dropped: those a lazy host cache lacks go
            // down first (an owner replacing its own content discarded its slots already).
            self.lazy_writeback_all();
            for v in self.attn_valid_len.iter_mut() {
                *v = 0;
            }
        }
        if let Some(c) = cap {
            // The truncation names no cache: one that truncated its own slots did so
            // already (`lazy_truncate_idents`), so a lazy slot still past `c` is another
            // cache's sequence, whose rows must not be dropped.
            for slot in 0..self.attn_valid_len.len() {
                if self.attn_valid_len[slot] as usize > c {
                    self.lazy_writeback(slot);
                    self.attn_valid_len[slot] = c as u32;
                }
            }
        }
    }

    /// Whether the next decode step / prefill block may leave its K/V rows in the device
    /// mirror instead of draining them to the host slabs (see [`LazyKvSlot`]). The caller
    /// sets it around one call and clears it after; a block honors it only where
    /// [`Self::lazy_ok`] holds, and the caller must then sync the host slabs (through
    /// [`Self::lazy_sync_idents`]) before anything reads them on the host.
    pub fn set_kv_lazy(&mut self, on: bool) {
        self.kv_lazy = on;
    }

    /// The RoPE pair layout of the layers the next call runs (see `rope_il`): every entry
    /// that launches RoPE sets it under the same lock, so two models of either layout can
    /// share the cache.
    pub fn set_rope_il(&mut self, on: bool) {
        self.rope_il = on;
    }

    /// Lazy mode for a block over these host slabs: requested, and plain slabs of the
    /// mirror's element type (a write-back is then the drain's exact bytes; a packed or
    /// converting slab keeps its drain). Q8_0 disables lazy: the packed mirror matches
    /// no HostKv slab dtype, so write-back would need dequant.
    fn lazy_ok(&self, k: &HostKv<'_>, v: &HostKv<'_>) -> bool {
        self.kv_lazy
            && !self.kv_mirror_q8
            && k.kind() == v.kind()
            && match k {
                HostKv::F16(_) => self.kv_mirror_f16,
                HostKv::F32(_) => !self.kv_mirror_f16,
                HostKv::Coded(_) => false,
            }
    }

    /// Record that slot `slot`'s mirror rows from `start` on were written without being
    /// drained to `k` / `v`. `valid_before` is the slot's valid length before the write:
    /// a slot that was not lazy had every row up to it on the host (drained or seeded).
    #[allow(clippy::too_many_arguments)]
    fn lazy_mark(
        &mut self,
        slot: usize,
        k: &HostKv<'_>,
        v: &HostKv<'_>,
        n_kv_heads: usize,
        head_dim: usize,
        max_ctx: usize,
        start: usize,
        valid_before: u32,
    ) {
        if self.attn_lazy.len() <= slot {
            self.attn_lazy.resize(slot + 1, None);
        }
        let (ka, va) = (k.addr(), v.addr());
        let prev = self.attn_lazy[slot].filter(|s| s.k == ka && s.v == va);
        // A write below the old mark (a rewound sequence rewriting rows) moves it down.
        let host_len = prev.map_or(valid_before, |s| s.host_len).min(start as u32);
        self.attn_lazy[slot] = Some(LazyKvSlot {
            k: ka,
            v: va,
            elems: k.len().min(v.len()),
            f16: self.kv_mirror_f16,
            n_kv_heads,
            head_dim,
            max_ctx,
            host_len,
        });
    }

    /// Copy slot `slot`'s device-only rows into its host slabs and drop the record.
    /// `false` if they could not be copied (a device fault): they are lost, and said so.
    fn lazy_writeback(&mut self, slot: usize) -> bool {
        let Some(s) = self.attn_lazy.get(slot).copied().flatten() else {
            return true;
        };
        self.attn_lazy[slot] = None;
        let valid = (self.attn_valid_len.get(slot).copied().unwrap_or(0) as usize).min(s.max_ctx);
        let a = s.host_len as usize;
        if a >= valid {
            return true;
        }
        let e = if s.f16 { 2 } else { 4 };
        let (km, vm) = match (
            self.attn_k_mirror.get(slot).and_then(|m| m.as_ref()),
            self.attn_v_mirror.get(slot).and_then(|m| m.as_ref()),
        ) {
            (Some(km), Some(vm)) => (km, vm),
            _ => {
                eprintln!("rustllama: K/V mirror slot {slot} lost its rows {a}..{valid} before the host copy");
                return false;
            }
        };
        // Head-major on both sides: rows [a, valid) of every head, one strided copy each.
        let (off, pitch, width) = (
            a * s.head_dim * e,
            s.max_ctx * s.head_dim * e,
            (valid - a) * s.head_dim * e,
        );
        // SAFETY: the owner keeps its slabs alive while a slot names them (it calls
        // `lazy_forget_idents` before freeing them) and reads rows past `host_len` only
        // after a write-back under this cache's lock; the copy is bounds-checked
        // against `elems`.
        let (kb, vb) = unsafe {
            (
                std::slice::from_raw_parts_mut(s.k as *mut u8, s.elems * e),
                std::slice::from_raw_parts_mut(s.v as *mut u8, s.elems * e),
            )
        };
        let ok = km.download_2d_at_async(off, pitch, kb, off, pitch, width, s.n_kv_heads)
            && vm.download_2d_at_async(off, pitch, vb, off, pitch, width, s.n_kv_heads)
            && stream_sync(&self.stream);
        if !ok {
            eprintln!("rustllama: K/V write-back of mirror slot {slot} rows {a}..{valid} failed");
        }
        ok
    }

    /// [`Self::lazy_writeback`] for every slot.
    fn lazy_writeback_all(&mut self) -> bool {
        let mut ok = true;
        for slot in 0..self.attn_lazy.len() {
            if self.attn_lazy[slot].is_some() {
                self.join_decode_drain();
                ok &= self.lazy_writeback(slot);
            }
        }
        ok
    }

    /// Bring down every row the mirrors hold that the host slabs `idents` (K slab base
    /// addresses) lack — what their owner calls before reading them on the host.
    pub fn lazy_sync_idents(&mut self, idents: &[usize]) -> bool {
        let mut ok = true;
        for slot in 0..self.attn_lazy.len() {
            if self.attn_lazy[slot].is_some_and(|s| idents.contains(&s.k)) {
                self.join_decode_drain();
                ok &= self.lazy_writeback(slot);
            }
        }
        ok
    }

    /// The owner of the host slabs `idents` replaced their content or is freeing them:
    /// whatever the mirrors hold for them is dropped and their slots unbound.
    pub fn lazy_forget_idents(&mut self, idents: &[usize]) {
        for slot in 0..self.attn_lazy.len() {
            if self.attn_lazy[slot].is_some_and(|s| idents.contains(&s.k)) {
                self.attn_lazy[slot] = None;
            }
        }
        for slot in 0..self.attn_kv_ident.len() {
            if idents.contains(&self.attn_kv_ident[slot]) {
                self.attn_kv_ident[slot] = 0;
                if let Some(v) = self.attn_valid_len.get_mut(slot) {
                    *v = 0;
                }
            }
        }
    }

    /// The owner of the host slabs `idents` kept only its first `len` positions: the
    /// mirror rows past it are no longer its sequence, so they are neither trusted nor
    /// owed to the host.
    pub fn lazy_truncate_idents(&mut self, idents: &[usize], len: usize) {
        for slot in 0..self.attn_kv_ident.len() {
            if !idents.contains(&self.attn_kv_ident[slot]) {
                continue;
            }
            if let Some(v) = self.attn_valid_len.get_mut(slot) {
                *v = (*v).min(len as u32);
            }
            if let Some(Some(s)) = self.attn_lazy.get_mut(slot) {
                s.host_len = s.host_len.min(len as u32);
            }
        }
    }

    /// Replace the per-layer K/V mirrors for a new shape. Rows the old mirrors hold for
    /// a lazy host cache are written back first (each record carries the old geometry).
    fn rebuild_attn_mirrors(&mut self, mctx: (u32, u32, u32, u32), n_layers: usize) {
        self.lazy_writeback_all();
        self.attn_k_mirror = (0..n_layers).map(|_| None).collect();
        self.attn_v_mirror = (0..n_layers).map(|_| None).collect();
        self.attn_valid_len = vec![0; n_layers];
        self.attn_mirror_ctx = mctx;
    }

    /// Bind layer `layer_idx`'s device KV mirror to the HOST K slab it mirrors (`ident`
    /// = that slab's base address). This cache - mirrors included - is one
    /// process-global object, while every loaded model (and every `KvCache`) owns its
    /// own host slabs. When a different slab shows up for a layer, the mirror rows
    /// belong to another model's / cache's sequence, so the valid length drops to 0
    /// and the block re-seeds from the host cache. Complements [`Self::sync_attn_kv`]
    /// (same slab, content replaced): without it, two same-shape models resident in one
    /// server attended over each other's K/V whenever one reused its live prefix.
    pub fn bind_attn_kv(&mut self, layer_idx: usize, ident: usize) {
        if self.attn_kv_ident.len() <= layer_idx {
            self.attn_kv_ident.resize(layer_idx + 1, 0);
        }
        if self.attn_kv_ident[layer_idx] != ident {
            // The rows the previous cache's host slabs lack go down before the slot is
            // re-seeded for this one.
            if self.attn_lazy.get(layer_idx).is_some_and(|s| s.is_some()) {
                self.join_decode_drain();
                self.lazy_writeback(layer_idx);
            }
            self.attn_kv_ident[layer_idx] = ident;
            if let Some(v) = self.attn_valid_len.get_mut(layer_idx) {
                *v = 0;
            }
        }
    }

    /// Pre-warm every weight of `layers` onto the device and return an identity
    /// (FNV-1a) of the DEVICE buffers they resolved to - what a captured step graph
    /// bakes. `None` if a weight cannot be made resident. A MoE layer's experts are
    /// warmed one matrix each ([`StepMoe::expert_slices`]). Steady state: the layers
    /// name the same host weights and `weights` has not changed since (`weights_epoch`),
    /// so the memoized id stands without a lookup per expert.
    fn step_weights_id(&mut self, layers: &[StepLayer]) -> Option<u64> {
        const FNV: u64 = 0x0000_0100_0000_01b3;
        let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(FNV);
        // (key, bytes) of every weight a layer's chain names, experts as whole tensors.
        let named = |l: &StepLayer<'_>| -> Option<Vec<(usize, usize)>> {
            let mut ws = vec![
                (l.wq.1, l.wq.2.len()),
                (l.wk.1, l.wk.2.len()),
                (l.wv.1, l.wv.2.len()),
                (l.wo.1, l.wo.2.len()),
            ];
            match (l.dense_ffn, l.moe) {
                (Some((wg, wu, wd, _)), None) => {
                    ws.extend([(wg.1, wg.2.len()), (wu.1, wu.2.len()), (wd.1, wd.2.len())]);
                }
                (None, Some(m)) => {
                    ws.push((m.router.0, m.router.1.len()));
                    if let Some(layer) = m.host {
                        // Host experts: never uploaded; the layer's host role is part of
                        // what the graph bakes.
                        ws.push((usize::MAX, layer as usize));
                    } else {
                        ws.extend([
                            (m.gate_exps.1, m.gate_exps.2.len()),
                            (m.up_exps.1, m.up_exps.2.len()),
                            (m.down_exps.1, m.down_exps.2.len()),
                        ]);
                    }
                    ws.extend(m.sel_bias.map(|(k, b)| (k, b.len())));
                    ws.extend(m.shared_gate.map(|(k, b)| (k, b.len())));
                    if let Some((sg, su, sd, _)) = m.shared {
                        ws.extend([(sg.1, sg.2.len()), (su.1, su.2.len()), (sd.1, sd.2.len())]);
                    }
                }
                _ => return None,
            }
            Some(ws)
        };
        let mut fp: u64 = 0xcbf2_9ce4_8422_2325;
        for l in layers {
            for (k, n) in named(l)? {
                fp = mix(mix(fp, k as u64), n as u64);
            }
        }
        if let Some((f, e, id)) = self.step_wid_memo {
            if f == fp && e == self.weights_epoch {
                return Some(id);
            }
        }
        let mut id: u64 = 0xcbf2_9ce4_8422_2325;
        for l in layers {
            // (key, bytes) of every device buffer the layer's chain reads.
            let mut ws: Vec<(usize, &[u8])> = vec![
                (l.wq.1, l.wq.2),
                (l.wk.1, l.wk.2),
                (l.wv.1, l.wv.2),
                (l.wo.1, l.wo.2),
            ];
            match (l.dense_ffn, l.moe) {
                (Some((wg, wu, wd, _)), None) => {
                    ws.extend([(wg.1, wg.2), (wu.1, wu.2), (wd.1, wd.2)]);
                }
                (None, Some(m)) => {
                    ws.push(m.router);
                    if m.host.is_none() {
                        for e in 0..m.routing.n_exp {
                            ws.extend(m.expert_slices(e));
                        }
                    } else {
                        id = mix(id, 0x686f_7374 ^ (m.host.unwrap_or(0) as u64) << 32);
                    }
                    ws.extend(m.sel_bias);
                    ws.extend(m.shared_gate);
                    if let Some((sg, su, sd, _)) = m.shared {
                        ws.extend([(sg.1, sg.2), (su.1, su.2), (sd.1, sd.2)]);
                    }
                }
                _ => return None,
            }
            for (key, bytes) in ws {
                let ptr = match self.weights.get(&key) {
                    Some(b) if b.cap_bytes == bytes.len() => b.ptr as usize,
                    _ => {
                        if !self.ensure_weight(key, bytes) {
                            return None;
                        }
                        self.weights.get(&key)?.ptr as usize
                    }
                };
                id = mix(id, ptr as u64);
            }
        }
        self.step_wid_memo = Some((fp, self.weights_epoch, id));
        Some(id)
    }

    /// Device address of a weight already in the cache (`step_weights_id` put every
    /// weight of the step there before the capture), checked against its size.
    fn cached_weight_ptr(&self, key: usize, bytes: &[u8]) -> Option<*const c_void> {
        match self.weights.get(&key) {
            Some(b) if b.cap_bytes == bytes.len() => Some(b.ptr as *const c_void),
            _ => None,
        }
    }

    pub fn set_kv_mirror_f16(&mut self, enabled: bool) {
        // One mirror buffer, one dtype: f16 and Q8_0 are mutually exclusive.
        if enabled {
            self.kv_mirror_q8 = false;
        }
        self.kv_mirror_f16 = enabled;
    }

    /// Q8_0 (int8-quantized) whole-mirror KV: codes [n_kv_heads, max_ctx, head_dim]
    /// int8 + scales [n_kv_heads*max_ctx] f32, so bytes/mirror =
    /// n_kv_heads * max_ctx * (head_dim + 4). Set by `accel` from the
    /// `attn:kv_mirror_q8` verdict (+ env force), fail-closed off. Mutually
    /// exclusive with kv_mirror_f16.
    pub fn set_kv_mirror_q8(&mut self, enabled: bool) {
        // One mirror buffer, one dtype: f16 and Q8_0 are mutually exclusive.
        if enabled {
            self.kv_mirror_f16 = false;
        }
        self.kv_mirror_q8 = enabled;
    }

    /// One grouped launch over the Q4_K — or Q5_K — matrices `mats` (kind, key, bytes, out,
    /// rows) that share the input `x` — see [`gemm_q4_k_group`]. `None` when it does not
    /// apply here (the matrices not all Q4_K or all Q5_K, that int8 prefill GEMM not
    /// verdict-enabled, a short batch, ...): the caller then runs the matrices one by one.
    /// `Some(ok)` otherwise.
    unsafe fn q4k_group_try(
        &mut self,
        mats: &[(CudaPackedKind, usize, &[u8], *mut f32, usize)],
        x: *const f32,
        k: usize,
        n: usize,
        swiglu: bool,
    ) -> Option<bool> {
        let gk = mats.first()?.0;
        let on = match gk {
            CudaPackedKind::Q4_K => self.prefill_q4_k_w8a8_tc,
            CudaPackedKind::Q5_K => self.prefill_q5_k_w8a8_tc,
            _ => false,
        };
        if !on || k % 256 != 0 || n == 0 || x.is_null() {
            return None;
        }
        let mut ws = Vec::with_capacity(mats.len());
        for &(kind, key, bytes, out, m) in mats {
            if kind != gk
                || out.is_null()
                || m == 0
                || bytes.len() < m * kind.row_bytes(k)
                || !self.ensure_weight(key, bytes)
            {
                return None;
            }
            ws.push(self.weights[&key].ptr as *const c_void);
        }
        let outs: Vec<*mut f32> = mats.iter().map(|m| m.3).collect();
        let ms: Vec<usize> = mats.iter().map(|m| m.4).collect();
        match gemm_kq_group(
            gk == CudaPackedKind::Q5_K,
            &self.stream,
            &ws,
            &outs,
            &ms,
            x,
            k,
            n,
            swiglu,
        ) {
            Ok(true) => Some(true),
            Ok(false) => None,
            Err(_) => Some(false),
        }
    }

    /// The prefill block's q / k / v projections of `x` (`[n, d_model]`). They share the
    /// input, so the Q4_K ones (or, where Q5_K is the majority, the Q5_K ones) run as ONE
    /// grouped launch where that applies (fuller waves on the GPU than three small grids)
    /// and the rest one by one — all under one activation quantization ([`QuantHold`]).
    #[allow(clippy::too_many_arguments)]
    unsafe fn qkv_proj(
        &mut self,
        wq: (CudaPackedKind, usize, &[u8]),
        wk: (CudaPackedKind, usize, &[u8]),
        wv: (CudaPackedKind, usize, &[u8]),
        x: *const f32,
        pq: *mut f32,
        pk: *mut f32,
        pv: *mut f32,
        d_q: usize,
        d_kv: usize,
        d_model: usize,
        n: usize,
    ) -> bool {
        self.shared_input_dev_io(
            &[(wq, pq, d_q), (wk, pk, d_kv), (wv, pv, d_kv)],
            x,
            d_model,
            n,
        )
    }

    /// `n` rows of one device input `x` (`[n, k]`) through several packed matrices, each
    /// `(weight, out, rows)` — the prefill block's q / k / v ([`Self::qkv_proj`]) and the
    /// per-layer device forwards' input groups (q / k / v, DeltaNet's qkv / z / alpha /
    /// beta, a GeGLU's gate / up): under one activation quantization ([`QuantHold`]), the
    /// Q4_K ones (or, where Q5_K is the majority, the Q5_K ones) as ONE grouped launch
    /// where that applies, the rest one by one. The same values as a launch each.
    ///
    /// # Safety
    /// `x` (>= `n*k`) and every `out` (>= `n*rows`) are live device pointers on this
    /// cache's stream; weights as for [`Self::matvec_packed_batched_dev_io`].
    pub unsafe fn shared_input_dev_io(
        &mut self,
        all: &[((CudaPackedKind, usize, &[u8]), *mut f32, usize)],
        x: *const f32,
        d_model: usize,
        n: usize,
    ) -> bool {
        let _hold = QuantHold::arm(&self.stream);
        let q5n = all
            .iter()
            .filter(|(w, _, _)| w.0 == CudaPackedKind::Q5_K)
            .count();
        let gk = if q5n >= 2 {
            CudaPackedKind::Q5_K
        } else {
            CudaPackedKind::Q4_K
        };
        // A group launch takes up to three matrices: the first three of the kind.
        let idx: Vec<usize> = (0..all.len())
            .filter(|&i| all[i].0 .0 == gk)
            .take(3)
            .collect();
        let grp: Vec<(CudaPackedKind, usize, &[u8], *mut f32, usize)> = idx
            .iter()
            .map(|&i| {
                let (w, o, m) = all[i];
                (w.0, w.1, w.2, o, m)
            })
            .collect();
        let grouped = grp.len() >= 2 && {
            match self.q4k_group_try(&grp, x, d_model, n, false) {
                Some(ok) => {
                    if !ok {
                        return false;
                    }
                    true
                }
                None => false,
            }
        };
        for (i, &(w, o, m)) in all.iter().enumerate() {
            if grouped && idx.contains(&i) {
                continue;
            }
            if !self.matvec_packed_batched_dev_io(w.0, w.1, w.2, x, o, m, d_model, n) {
                return false;
            }
        }
        true
    }

    /// The caller holds a [`QuantHold`] across this AND the down projection: gate and up
    /// share one quantization of `x`, and the grouped SwiGLU kernel leaves `act` already
    /// quantized for the down projection under it.
    ///
    /// The prefill block's SwiGLU head: `act = silu(W_gate x) * (W_up x)` for `n` rows of
    /// `x` (device, `[n, d_model]`), into `act` (`[n, d_ff]`); `gate_out` is scratch for
    /// the gate projection. gate and up read the same input, so they share one activation
    /// quantization ([`QuantHold`]); and the `up` GEMM is offered the SwiGLU epilogue — a
    /// kernel that takes it stores `silu(gate) * up` directly, otherwise `up` lands in
    /// `act` and the separate `silu_mul` pass runs over it in place. Same values either
    /// way.
    ///
    /// # Safety
    /// Device pointers sized as above; weights as for
    /// [`Self::matvec_packed_batched_dev_io`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn ffn_gate_up_act(
        &mut self,
        wg: (CudaPackedKind, usize, &[u8]),
        wu: (CudaPackedKind, usize, &[u8]),
        x: *const f32,
        gate_out: *mut f32,
        act: *mut f32,
        d_ff: usize,
        d_model: usize,
        n: usize,
    ) -> bool {
        // Both Q4_K (or both Q5_K): one launch computing gate and up side by side and
        // storing the product.
        if let Some(ok) = self.q4k_group_try(
            &[(wg.0, wg.1, wg.2, act, d_ff), (wu.0, wu.1, wu.2, act, d_ff)],
            x,
            d_model,
            n,
            true,
        ) {
            return ok;
        }
        // Raw-block gate and up of one kind: one launch, SwiGLU (and the down projection's
        // quantization) in its epilogue.
        if self.prefill_raw_w8a8
            && wg.0 == wu.0
            && d_model % 128 == 0
            && raw_w8a8_fmt(wg.0).is_some()
            && wg.2.len() >= d_ff * wg.0.row_bytes(d_model)
            && wu.2.len() >= d_ff * wu.0.row_bytes(d_model)
            && self.ensure_weight(wg.1, wg.2)
            && self.ensure_weight(wu.1, wu.2)
        {
            let pg = self.weights[&wg.1].ptr as *const c_void;
            let pu = self.weights[&wu.1].ptr as *const c_void;
            match gemm_raw_swiglu(&self.stream, wg.0, pg, pu, x, act, d_ff, d_model, n) {
                Ok(true) => return consume_error_count() == 0,
                Ok(false) => {}
                Err(_) => return false,
            }
        }
        let raw = self.stream.raw();
        let fused = {
            if !self.matvec_packed_batched_dev_io(wg.0, wg.1, wg.2, x, gate_out, d_ff, d_model, n) {
                return false;
            }
            rsl_cuda_gemm_arm_silu_gate(raw, gate_out);
            let up_ok =
                self.matvec_packed_batched_dev_io(wu.0, wu.1, wu.2, x, act, d_ff, d_model, n);
            // Always disarm, whichever kernel ran.
            let fused = rsl_cuda_gemm_take_silu_done(raw) != 0;
            if !up_ok {
                return false;
            }
            fused
        };
        // Under the caller's hold the product is quantized for the down projection in the
        // same pass (silu_mul_quant_f32; plain silu_mul outside one).
        fused || silu_mul_quant_f32(&self.stream, gate_out, act, act, n * d_ff).is_ok()
    }

    /// A SwiGLU FFN over `n` rows of device `x` (`[n, d_model]`) into `out` (`[n,
    /// d_model]`), as the prefill block runs it: gate / up through
    /// [`Self::ffn_gate_up_act`] (one grouped launch storing `silu(gate) * up` where the
    /// formats have one) and the down projection, under ONE activation quantization hold —
    /// the down projection finds `act` quantized where the SwiGLU epilogue did it.
    /// `gate_out` is scratch (`[n, d_ff]`). The per-layer device forwards' FFN. `gelu`: a
    /// GeGLU FFN (Gemma) — every epilogue and the fallback product apply gelu_tanh instead
    /// of SiLU (`gelu_mul_f32`'s expression), so the same fusions serve it.
    ///
    /// # Safety
    /// Device pointers sized as above, on this cache's stream; weights as for
    /// [`Self::matvec_packed_batched_dev_io`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn swiglu_ffn_dev_io(
        &mut self,
        wg: (CudaPackedKind, usize, &[u8]),
        wu: (CudaPackedKind, usize, &[u8]),
        wd: (CudaPackedKind, usize, &[u8]),
        x: *const f32,
        gate_out: *mut f32,
        act: *mut f32,
        out: *mut f32,
        d_ff: usize,
        d_model: usize,
        n: usize,
        gelu: bool,
    ) -> bool {
        let raw = self.stream.raw();
        // SAFETY: raw is this cache's live stream; the activation is reset whatever happens.
        unsafe { rsl_cuda_set_glu_act(raw, gelu as c_int) };
        let ok = {
            let _hold = QuantHold::arm(&self.stream);
            self.ffn_gate_up_act(wg, wu, x, gate_out, act, d_ff, d_model, n)
                && self.matvec_packed_batched_dev_io(wd.0, wd.1, wd.2, act, out, d_model, d_ff, n)
        };
        unsafe { rsl_cuda_set_glu_act(raw, 0) };
        ok
    }

    /// Batched device-I/O GEMM — the N-row analogue of
    /// [`Self::matvec_packed_dev_io`] for the device-resident PREFILL block.
    /// `x_dev` = `[n, k]`, `out_dev` = `[n, m]` are activation-slab device
    /// pointers; nothing is uploaded or downloaded (that's the whole point — the
    /// per-op H2D(x)/D2H(out) the host prefill path pays is what this removes).
    /// Q8_0 / Q4_K route to the weight-reusing prefill GEMM when the caller
    /// enabled its verdict via [`Self::set_prefill_gemm`]; every other format (and
    /// the un-verdicted Q8_0/Q4_K) uses the bit-exact per-kind batched matvec.
    /// Returns false on bad shape / unaligned K / a kernel failure.
    ///
    /// # Safety
    /// `w_bytes` outlives the call; `x_dev` (≥ `n*k`) / `out_dev` (≥ `n*m`) are
    /// live device pointers on this cache's stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matvec_packed_batched_dev_io(
        &mut self,
        kind: CudaPackedKind,
        weight_key: usize,
        w_bytes: &[u8],
        x_dev: *const f32,
        out_dev: *mut f32,
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        if m == 0 || k == 0 || n == 0 || x_dev.is_null() || out_dev.is_null() {
            return false;
        }
        if k % kind.k_alignment() != 0 || w_bytes.len() < m * kind.row_bytes(k) {
            return false;
        }
        if !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr as *const c_void;
        // SAFETY: w is cached device memory of the right size; x_dev/out_dev are
        // caller-guaranteed live device pointers on this stream.
        unsafe { self.packed_batched_launch(kind, w_ptr, x_dev, out_dev, m, k, n, true) }
    }

    /// The batched packed matvec of `n` rows on device pointers — the ONE prefill
    /// routing every batched path takes (the device-resident prefill block, the
    /// host-in / host-out path every per-layer forward prefills through, promoted
    /// experts): the prefill GEMMs where their verdicts enabled them
    /// ([`Self::set_prefill_gemm`] and kin — the raw-block int8 GEMM for Q4_0 / Q4_1 /
    /// Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / Q3_K / IQ3_S / Q2_K, then Q8_0 / Q4_K / Q6_K /
    /// Q5_0 / Q5_K), else the bit-exact per-kind batched matvec
    /// ([`launch_packed_matvec_batched`]). `repack_ok = false` skips the two GEMMs that
    /// keep a repacked copy of the weight where their raw-block forms do not apply (Q8_0
    /// int8-TC, Q6_K): a promoted expert's second copy would not fit.
    ///
    /// # Safety
    /// `w_ptr` is a live device matrix of `kind`, `m` rows by `k`; `x_dev` (>= `n*k`) /
    /// `out_dev` (>= `n*m`) are live device pointers on this cache's stream.
    #[allow(clippy::too_many_arguments)]
    unsafe fn packed_batched_launch(
        &mut self,
        kind: CudaPackedKind,
        w_ptr: *const c_void,
        x_dev: *const f32,
        out_dev: *mut f32,
        m: usize,
        k: usize,
        n: usize,
        repack_ok: bool,
    ) -> bool {
        // Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / Q3_K / IQ3_S / Q2_K: the raw-block int8 GEMM
        // where it applies (sm_80+, K % 256 — Q3_K / IQ3_S: % 512; the 32-weight formats' K % 128
        // past the register-direct batches); `Ok(false)` launched nothing, so the arms below run.
        if self.prefill_raw_w8a8 && k % 128 == 0 && raw_w8a8_fmt(kind).is_some() {
            // SAFETY: as below.
            match unsafe { gemm_raw_w8a8(&self.stream, kind, w_ptr, x_dev, out_dev, m, k, n) } {
                Ok(true) => return consume_error_count() == 0,
                Ok(false) => {}
                Err(_) => return false,
            }
        }
        // Q8_0 / Q5_0 / Q4_0 / IQ4_NL / MXFP4 rows of 128-weight multiples that are not whole
        // 256s (Gemma 3 1B's 1152): the same verdict, the raw blocks' int8 GEMM in its K % 128
        // form — before the Q8_0 arms below, whose int8 path keeps a repacked copy of the weight.
        if self.prefill_raw_w8a8
            && k % 256 != 0
            && k % 128 == 0
            && matches!(
                kind,
                CudaPackedKind::Q8_0
                    | CudaPackedKind::Q5_0
                    | CudaPackedKind::Q4_0
                    | CudaPackedKind::Iq4_Nl
                    | CudaPackedKind::Mxfp4Ggml
            )
        {
            // SAFETY: as below.
            match unsafe {
                gemm_legacy_w8a8_dense(&self.stream, kind, w_ptr, x_dev, out_dev, m, k, n)
            } {
                Ok(true) => return consume_error_count() == 0,
                Ok(false) => {}
                Err(_) => return false,
            }
        }
        // SAFETY: the caller's contract; every arm launches on this stream.
        let res = unsafe {
            match kind {
                CudaPackedKind::Q8_0 if repack_ok && self.prefill_q8_0_w8a8_tc && k % 32 == 0 => {
                    gemm_q8_0_w8a8_tc(&self.stream, w_ptr, x_dev, out_dev, m, k, n)
                }
                CudaPackedKind::Q8_0 if self.prefill_q8_0_f32 && k % 32 == 0 => {
                    gemm_q8_0_f32(&self.stream, w_ptr, x_dev, out_dev, m, k, n)
                }
                CudaPackedKind::Q4_K if self.prefill_q4_k_w8a8_tc && k % 256 == 0 => {
                    gemm_q4_k_w8a8_tc(&self.stream, w_ptr, x_dev, out_dev, m, k, n)
                }
                CudaPackedKind::Q4_K if self.prefill_q4_k_f32 && k % 256 == 0 => {
                    gemm_q4_k_f32(&self.stream, w_ptr, x_dev, out_dev, m, k, n)
                }
                // Q6_K: the raw-block int8 GEMM where it applies, else via a Q8_0 repack.
                // Otherwise ffn_down/attn_v fall to the slow matvec (~87% of Q4_K_M prefill
                // per ncu).
                CudaPackedKind::Q6_K if repack_ok && self.prefill_q6_k_via_q8_0 && k % 256 == 0 => {
                    gemm_q6_k_via_q8_0(&self.stream, w_ptr, x_dev, out_dev, m, k, n)
                }
                CudaPackedKind::Q5_0 if self.prefill_q5_0_f32 && k % 32 == 0 => {
                    gemm_q5_0_f32(&self.stream, w_ptr, x_dev, out_dev, m, k, n)
                }
                // Not handled (pre-sm_80): the batched matvec.
                CudaPackedKind::Q5_K if self.prefill_q5_k_w8a8_tc && k % 256 == 0 => {
                    match gemm_q5_k_w8a8_tc(&self.stream, w_ptr, x_dev, out_dev, m, k, n) {
                        Ok(true) => Ok(()),
                        Ok(false) => launch_packed_matvec_batched(
                            &self.stream,
                            kind,
                            w_ptr,
                            x_dev,
                            out_dev,
                            m,
                            k,
                            n,
                        ),
                        Err(e) => Err(e),
                    }
                }
                _ => {
                    launch_packed_matvec_batched(&self.stream, kind, w_ptr, x_dev, out_dev, m, k, n)
                }
            }
        };
        res.is_ok() && consume_error_count() == 0
    }

    /// On-device activation-residency DECODE attention block (#2). Runs the whole
    /// attention block for one token on THIS cache's stream, keeping the
    /// activation resident on device across every op — so instead of ~5 H2D + ~5
    /// D2H per layer, there is one hidden upload + one small K/V download (for the
    /// host KV cache) + hidden/h_norm2 download. Sequence:
    /// `rmsnorm(hidden)→q/k/v=matvec_dev_io→qk_head_norm→rope→[dl k/v; mirror
    /// write]→flash(q,mirror)→attn_out→o=matvec_dev_io→add_rmsnorm(hidden+=o)`.
    /// Weights are `(kind, host_key, bytes)` tuples (uploaded once via the normal
    /// weight cache). `k_row_out`/`v_row_out` receive the post-RoPE K/V so the
    /// caller appends them to the host KV cache. Returns false (caller runs the
    /// host path, `hidden` untouched since it's only written back on full success)
    /// on bad shape / a mirror gap (`pos > valid` — caller must seed) / any
    /// kernel failure. NOT bit-exact (device rmsnorm/attn parallel reduce) —
    /// verdict + fallback gated by the caller. F32 KV only (quant-KV residency is
    /// a follow-up). q/k/v biases ride the block (added right after the projections).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_attn_block_f32(
        &mut self,
        wq: (CudaPackedKind, usize, &[u8]),
        wk: (CudaPackedKind, usize, &[u8]),
        wv: (CudaPackedKind, usize, &[u8]),
        wo: (CudaPackedKind, usize, &[u8]),
        attn_norm: &[f32],
        post_norm: &[f32],
        q_norm: Option<&[f32]>,
        k_norm: Option<&[f32]>,
        // The layer's q / k / v biases (Qwen1.5 / 2 / 2.5), all three or none: added to
        // the projections before the head norms and RoPE, as on the host.
        qkv_bias: Option<(&[f32], &[f32], &[f32])>,
        inv_freq: &[f32],
        hidden: &mut [f32],
        h_norm2: &mut [f32],
        k_row_out: &mut [f32],
        v_row_out: &mut [f32],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_model: usize,
        pos: usize,
        max_ctx: usize,
        n_layers: usize,
        layer_idx: usize,
        rms_eps: f32,
        // Per-layer SWA window (0 = full causal) + Gemma2 attention-logit
        // soft-cap (0 = off) for THIS layer's internal flash-decode. Passthrough
        // no-ops at 0 so a non-SWA / non-Gemma2 layer is byte-identical to the
        // pre-feature block (see `flash_attn_decode_f32`).
        window: i32,
        softcap: f32,
        // Optional dense SwiGLU FFN run device-resident right after the attention
        // block (gate/up → silu → down → residual), so a whole dense layer's
        // decode stays on device. `Some((w_gate, w_up, w_down, d_ff))`, each
        // weight (packed kind, host key, bytes). `None` ⇒ attention-only (the
        // caller runs the FFN on the host path, e.g. for a MoE layer).
        dense_ffn: Option<(
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            usize,
        )>,
        // Cross-layer hidden residency (#2 Phase 2). `upload_hidden=false` ⇒
        // `hidden` is ALREADY resident in the activation slab from the previous
        // layer (skip the H2D upload); `download_hidden=false` ⇒ leave the
        // updated hidden in the slab for the next layer (skip the D2H). The
        // per-layer default is `(true, true)` (Phase-1 behavior). The slab's
        // offset-0 `hidden` survives across calls because same-dim layers don't
        // realloc it and nothing else overwrites offset 0.
        upload_hidden: bool,
        download_hidden: bool,
        // A1: route this block's Q4_K matvecs through the lossy, verdict-gated
        // W4A8 int8-activation kernel (the caller passes `q4k_w4a8_enabled()`).
        // Inert on non-Q4_K weights and on K not divisible by 256.
        w4a8_q4k: bool,
    ) -> bool {
        // Record the per-call W4A8 preference the matvecs below read. Eager path
        // only — the graph twin forces this OFF (W4A8 is not capturable).
        self.q4k_w4a8 = q4k_w4a8_override().unwrap_or(w4a8_q4k);
        let d_q = n_heads * head_dim;
        let d_kv = n_kv_heads * head_dim;
        let d_ff = dense_ffn.as_ref().map(|f| f.3).unwrap_or(0);
        if hidden.len() != d_model
            || h_norm2.len() != d_model
            || k_row_out.len() != d_kv
            || v_row_out.len() != d_kv
            || attn_norm.len() != d_model
            || post_norm.len() != d_model
            || inv_freq.len() != head_dim / 2
            || head_dim % 2 != 0
            || layer_idx >= n_layers
            || pos >= max_ctx
            || n_kv_heads == 0
            || n_heads % n_kv_heads != 0
            || qkv_bias
                .is_some_and(|(bq, bk, bv)| bq.len() != d_q || bk.len() != d_kv || bv.len() != d_kv)
        {
            return false;
        }
        // Per-layer F32 KV mirror on this stream; rebuilt on a shape change.
        let mctx = (
            n_layers as u32,
            d_kv as u32,
            max_ctx as u32,
            self.kv_mirror_f16 as u32 | (self.kv_mirror_q8 as u32) << 1,
        );
        if self.attn_mirror_ctx != mctx {
            self.rebuild_attn_mirrors(mctx, n_layers);
        }
        let valid = self.attn_valid_len[layer_idx];
        if pos as u32 > valid {
            return false; // mirror gap: caller seeds the prefill history / falls back
        }
        // +3·d_ff when a dense FFN follows (gate|up|act appended after h_norm2;
        // ffn_out reuses the now-free `o` region). d_ff = 0 ⇒ attention-only size.
        let act_bytes = (4 * d_model + 2 * d_q + 2 * d_kv + 3 * d_ff) * 4;
        // attn_norm|post_norm|q_norm|k_norm|inv_freq, then the q|k|v biases (when the
        // layer has them) — one run matching q|k|v in the act slab, so one add.
        let no_bias = 2 * d_model + 2 * head_dim + head_dim / 2;
        let bias_floats = if qkv_bias.is_some() {
            d_q + 2 * d_kv
        } else {
            0
        };
        let norm_bytes = (no_bias + bias_floats) * 4;
        let mir_bytes = if self.kv_mirror_q8 {
            // Q8_0 packs codes [n_kv_heads, max_ctx, head_dim] i8 + one f32 scale
            // per (head, position): (head_dim + 4) bytes a row — the f16/f32
            // per-element sizes below do not describe it.
            n_kv_heads * max_ctx * (head_dim + 4)
        } else {
            d_kv * max_ctx * if self.kv_mirror_f16 { 2 } else { 4 }
        };
        if !Self::ensure_scratch(&mut self.attn_act, &self.stream, act_bytes)
            || !Self::ensure_scratch(&mut self.attn_norms, &self.stream, norm_bytes)
            || !Self::ensure_scratch(&mut self.attn_k_mirror[layer_idx], &self.stream, mir_bytes)
            || !Self::ensure_scratch(&mut self.attn_v_mirror[layer_idx], &self.stream, mir_bytes)
        {
            return false;
        }
        // Activation-slab f32 offsets: hidden|h_norm|q|k|v|attn_out|o|h_norm2.
        let (o_hidden, o_hnorm, o_q, o_k, o_v, o_attn, o_o, o_hn2) = (
            0,
            d_model,
            2 * d_model,
            2 * d_model + d_q,
            2 * d_model + d_q + d_kv,
            2 * d_model + d_q + 2 * d_kv,
            2 * d_model + 2 * d_q + 2 * d_kv,
            3 * d_model + 2 * d_q + 2 * d_kv,
        );
        // Dense-FFN slab offsets (gate|up|act), appended after h_norm2; ffn_out
        // reuses `o_o` (free once step-8's add_rmsnorm consumes the o-projection).
        let ffn_base = 4 * d_model + 2 * d_q + 2 * d_kv;
        let (o_gate, o_up, o_act) = (ffn_base, ffn_base + d_ff, ffn_base + 2 * d_ff);
        // Norm-slab f32 offsets: attn_norm|post_norm|q_norm|k_norm|inv_freq.
        let (no_attn, no_post, no_qn, no_kn, no_if) = (
            0,
            d_model,
            2 * d_model,
            2 * d_model + head_dim,
            2 * d_model + 2 * head_dim,
        );
        let fb = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        };
        // Upload hidden (unless it's already resident from the previous layer —
        // cross-layer residency) + the norm weights.
        if upload_hidden
            && !self
                .attn_act
                .as_mut()
                .unwrap()
                .upload_at(o_hidden * 4, fb(hidden))
        {
            return false;
        }
        {
            // Slot 0 of the shared norm slab: invalidates the step graphs' resident layout.
            self.step_norms_resident = false;
            let nrm = self.attn_norms.as_mut().unwrap();
            if !nrm.upload_at(no_attn * 4, fb(attn_norm))
                || !nrm.upload_at(no_post * 4, fb(post_norm))
                || !nrm.upload_at(no_if * 4, fb(inv_freq))
            {
                return false;
            }
            if let Some(w) = q_norm {
                if !nrm.upload_at(no_qn * 4, fb(w)) {
                    return false;
                }
            }
            if let Some(w) = k_norm {
                if !nrm.upload_at(no_kn * 4, fb(w)) {
                    return false;
                }
            }
            if let Some((bq, bk, bv)) = qkv_bias {
                if !nrm.upload_at(no_bias * 4, fb(bq))
                    || !nrm.upload_at((no_bias + d_q) * 4, fb(bk))
                    || !nrm.upload_at((no_bias + d_q + d_kv) * 4, fb(bv))
                {
                    return false;
                }
            }
        }
        // Raw device pointers into the two slabs (copied out → no borrow held).
        let (ph, phn, pq, pk, pv, pat, po, phn2, p_gate, p_up, p_act) = {
            let a = self.attn_act.as_ref().unwrap();
            (
                a.f32_ptr_at(o_hidden),
                a.f32_ptr_at(o_hnorm),
                a.f32_ptr_at(o_q),
                a.f32_ptr_at(o_k),
                a.f32_ptr_at(o_v),
                a.f32_ptr_at(o_attn),
                a.f32_ptr_at(o_o),
                a.f32_ptr_at(o_hn2),
                // Valid only when d_ff > 0 (dense FFN); unused otherwise.
                a.f32_ptr_at(o_gate),
                a.f32_ptr_at(o_up),
                a.f32_ptr_at(o_act),
            )
        };
        let (pan, ppn, pqn, pkn, pif) = {
            let n = self.attn_norms.as_ref().unwrap();
            (
                n.f32_ptr_at(no_attn),
                n.f32_ptr_at(no_post),
                n.f32_ptr_at(no_qn),
                n.f32_ptr_at(no_kn),
                n.f32_ptr_at(no_if),
            )
        };
        let pbias = if qkv_bias.is_some() {
            self.attn_norms.as_ref().unwrap().f32_ptr_at(no_bias)
        } else {
            std::ptr::null_mut()
        };
        // Decode-block phase profiler (RUSTLLAMA_PHASE_PROFILE): per-layer
        // matvec / attn / glue / xfer split, sync-isolated (abs is perturbed; the
        // RATIO is the signal). db = [matvec, attn, glue, xfer] ns.
        let prof = phase_prof::enabled();
        let mut db = [0u64; 4];
        // FFN-matvec (gate/up/down) sub-slice of db[0] (matvec); the rest of db[0]
        // is the qkv/o attention projections. Only measured under PHASE_PROFILE.
        let mut ffn_ns = 0u64;
        let mut tmark = std::time::Instant::now();
        // TRUE sync-free section breakdown (RUSTLLAMA_DECODE_BLOCK_DIAG, one block):
        // cudaEvents at start / pre-attn / attn / post-attn / xfer → GPU time with
        // launch overhead excluded (the graph-representative cost). `bev` collects
        // the 5 boundary events; measured + printed at block end.
        let bdiag = decode_block_diag_arm();
        let mut bev: Vec<*mut std::ffi::c_void> = Vec::new();
        let brec = |bev: &mut Vec<*mut std::ffi::c_void>, raw: *mut RslCudaStreamRaw| {
            if bdiag {
                let e = unsafe { rsl_cuda_event_create() };
                if !e.is_null() {
                    let _ = unsafe { rsl_cuda_event_record(e, raw) };
                }
                bev.push(e);
            }
        };
        brec(&mut bev, self.stream.raw()); // E0: block start
                                           // 1. attn RMSNorm; 2. q/k/v projections (device-I/O, no copy).
        unsafe {
            if rmsnorm_dev_f32(&self.stream, ph, pan, phn, 1, d_model, rms_eps).is_err() {
                return false;
            }
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
            db[2] += tmark.elapsed().as_nanos() as u64; // glue (rmsnorm)
            tmark = std::time::Instant::now();
        }
        let qkv = [
            (wq.0, wq.1, wq.2, pq, d_q),
            (wk.0, wk.1, wk.2, pk, d_kv),
            (wv.0, wv.1, wv.2, pv, d_kv),
        ];
        if !unsafe { self.matvec_packed_dev_io_multi(&qkv, phn, d_model) } {
            return false;
        }
        // 2b. q/k/v biases: q, k and v sit back to back in the act slab and so do the
        //     biases, so one add covers all three (before the norms / RoPE).
        if !pbias.is_null() && unsafe { add_f32(&self.stream, pq, pbias, d_q + 2 * d_kv) }.is_err()
        {
            return false;
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
            db[0] += tmark.elapsed().as_nanos() as u64; // matvec (qkv)
            tmark = std::time::Instant::now();
        }
        // 3. Qwen3 qk-head-norm; 4. RoPE (both device, in place). Fuse norm+rope
        // into ONE kernel per tensor (4 glue kernels → 2) when enabled AND both
        // q/k are normed (Qwen3); bit-exact to the separate path. A/B lever.
        let fuse_qkr = decode_fuse_qknorm_rope_enabled() && q_norm.is_some() && k_norm.is_some();
        unsafe {
            if fuse_qkr {
                // Eager path keeps the separate K scatter (no fusion here); pass null.
                if qk_norm_rope_f32(
                    &self.stream,
                    pq,
                    pqn,
                    pif,
                    n_heads,
                    head_dim,
                    pos,
                    1,
                    rms_eps,
                    std::ptr::null_mut(),
                    0,
                    self.rope_il,
                )
                .is_err()
                    || qk_norm_rope_f32(
                        &self.stream,
                        pk,
                        pkn,
                        pif,
                        n_kv_heads,
                        head_dim,
                        pos,
                        1,
                        rms_eps,
                        std::ptr::null_mut(),
                        0,
                        self.rope_il,
                    )
                    .is_err()
                {
                    return false;
                }
            } else {
                if q_norm.is_some()
                    && qk_head_norm_f32(&self.stream, pq, pqn, n_heads, head_dim, rms_eps).is_err()
                {
                    return false;
                }
                if k_norm.is_some()
                    && qk_head_norm_f32(&self.stream, pk, pkn, n_kv_heads, head_dim, rms_eps)
                        .is_err()
                {
                    return false;
                }
                if rope_f32(&self.stream, pq, n_heads, head_dim, pos, pif, self.rope_il).is_err()
                    || rope_f32(
                        &self.stream,
                        pk,
                        n_kv_heads,
                        head_dim,
                        pos,
                        pif,
                        self.rope_il,
                    )
                    .is_err()
                {
                    return false;
                }
            }
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
            db[2] += tmark.elapsed().as_nanos() as u64; // glue (qk-norm + rope)
            tmark = std::time::Instant::now();
        }
        brec(&mut bev, self.stream.raw()); // E1: end of pre-attn (rmsnorm+qkv+qknorm+rope)
                                           // 5. Download post-RoPE K/V into the caller's host KV-cache row, then
                                           //    scatter the SAME post-RoPE device K/V into the F32 mirror at `pos`,
                                           //    one kv-head at a time (head-major). A2: the mirror write is now an
                                           //    on-chip DEVICE→DEVICE copy straight from the activation slab
                                           //    (pk/pv) instead of re-uploading the just-downloaded host rows —
                                           //    byte-identical to the old host round-trip (same source, same mirror
                                           //    offsets) but without the redundant H2D re-upload. This mirrors the
                                           //    graph twin's step 5. The host download stays: `k_row_out`/`v_row_out`
                                           //    are the caller's output (its host KV cache).
        {
            let a = self.attn_act.as_ref().unwrap();
            let kb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(k_row_out.as_mut_ptr() as *mut u8, d_kv * 4)
            };
            let vb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(v_row_out.as_mut_ptr() as *mut u8, d_kv * 4)
            };
            if !a.download_at(o_k * 4, kb) || !a.download_at(o_v * 4, vb) {
                return false;
            }
        }
        if self.kv_mirror_q8 {
            // Q8_0 packed mirror: quantize+store K and V in ONE launch (int8 codes +
            // per-row f32 absmax scales). d_pos=null => contiguous rows from `pos`
            // (this token, n_new=1). The f16/f32 paths scatter K and V separately;
            // the Q8 store kernel takes both mirrors + both rows in one go.
            let km_base = self.attn_k_mirror[layer_idx].as_ref().unwrap().ptr as *mut c_void;
            let vm_base = self.attn_v_mirror[layer_idx].as_ref().unwrap().ptr as *mut c_void;
            if !unsafe {
                kv_q8_store_rows(
                    &self.stream,
                    km_base,
                    vm_base,
                    pk,
                    pv,
                    1,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    pos,
                    std::ptr::null(),
                )
                .is_ok()
            } {
                return false;
            }
        } else if self.kv_mirror_f16 {
            // Whole-mirror f16 KV: convert-scatter this token's K/V (f32 slab) into
            // the f16 mirror at `pos` (n_new=1). One launch each for K and V.
            let km_base = self.attn_k_mirror[layer_idx].as_ref().unwrap().ptr as *mut u16;
            let vm_base = self.attn_v_mirror[layer_idx].as_ref().unwrap().ptr as *mut u16;
            let ok = unsafe {
                kv_scatter_rows_f16(
                    &self.stream,
                    km_base,
                    pk,
                    1,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    pos,
                )
                .is_ok()
                    && kv_scatter_rows_f16(
                        &self.stream,
                        vm_base,
                        pv,
                        1,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        pos,
                    )
                    .is_ok()
            };
            if !ok {
                return false;
            }
        } else {
            let km_base = self.attn_k_mirror[layer_idx].as_ref().unwrap().ptr as *mut f32;
            let vm_base = self.attn_v_mirror[layer_idx].as_ref().unwrap().ptr as *mut f32;
            let row_bytes = head_dim * 4;
            for h in 0..n_kv_heads {
                let kd = unsafe { km_base.add((h * max_ctx + pos) * head_dim) } as *mut c_void;
                let ks = unsafe { pk.add(h * head_dim) } as *const c_void;
                let vd = unsafe { vm_base.add((h * max_ctx + pos) * head_dim) } as *mut c_void;
                let vs = unsafe { pv.add(h * head_dim) } as *const c_void;
                if !unsafe { memcpy_d2d_async(&self.stream, kd, ks, row_bytes) }
                    || !unsafe { memcpy_d2d_async(&self.stream, vd, vs, row_bytes) }
                {
                    return false;
                }
            }
        }
        if pos as u32 <= valid {
            self.attn_valid_len[layer_idx] = pos as u32 + 1;
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
            db[3] += tmark.elapsed().as_nanos() as u64; // xfer (K/V download + mirror)
            tmark = std::time::Instant::now();
        }
        // 6. Flash decode over [0, pos+1) against the mirror → attn_out (device).
        // Whole-mirror f16 KV: read the f16 mirror via the f16kv kernel; else f32.
        let mir_ptr = self.attn_k_mirror[layer_idx].as_ref().unwrap().ptr;
        let vmir_ptr = self.attn_v_mirror[layer_idx].as_ref().unwrap().ptr;
        let flash_ok = if self.kv_mirror_q8 {
            // Decode flash over the Q8_0 mirror: codes + per-row scales ride through
            // the Q·K dot and the P·V weighting — no f16/f32 mirror reinterpretation.
            // d_pos=null (host pos), kv_len=pos+1.
            unsafe {
                flash_attn_decode_q8kv(
                    &self.stream,
                    pq,
                    mir_ptr as *const c_void,
                    vmir_ptr as *const c_void,
                    pat,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    pos + 1,
                    std::ptr::null(),
                    window,
                    softcap,
                )
                .is_ok()
            }
        } else if self.kv_mirror_f16 {
            unsafe {
                flash_attn_decode_f16kv(
                    &self.stream,
                    pq,
                    mir_ptr as *const u16,
                    vmir_ptr as *const u16,
                    pat,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    pos + 1,
                    window,
                    softcap,
                )
                .is_ok()
            }
        } else {
            unsafe {
                flash_attn_decode_f32(
                    &self.stream,
                    pq,
                    mir_ptr as *const f32,
                    vmir_ptr as *const f32,
                    pat,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    pos + 1,
                    // Per-layer SWA window / Gemma2 soft-cap for this decode step.
                    window,
                    softcap,
                )
                .is_ok()
            }
        };
        if !flash_ok {
            return false;
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
            db[1] += tmark.elapsed().as_nanos() as u64; // attn (flash-decode)
            tmark = std::time::Instant::now();
        }
        brec(&mut bev, self.stream.raw()); // E2: end of attn (kv-write + flash-decode)
                                           // 7. o projection (device-I/O); 8. fused residual + post-attn RMSNorm.
        if !unsafe { self.matvec_packed_dev_io(wo.0, wo.1, wo.2, pat, po, d_model, d_q) } {
            return false;
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
            db[0] += tmark.elapsed().as_nanos() as u64; // matvec (o-proj)
            tmark = std::time::Instant::now();
        }
        unsafe {
            if add_rmsnorm_f32(&self.stream, ph, po, ppn, phn2, 1, d_model, rms_eps).is_err() {
                return false;
            }
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
            db[2] += tmark.elapsed().as_nanos() as u64; // glue (residual + post-attn rmsnorm)
            tmark = std::time::Instant::now();
        }
        // 8b. Optional dense SwiGLU FFN, device-resident: gate/up = W·h_norm2,
        // act = silu(gate)⊙up, ffn_out = W_down·act, hidden += ffn_out. Reads
        // h_norm2 (phn2), writes hidden (ph) in place; ffn_out reuses `po` (the
        // o-projection region, free after step 8). On success the whole dense
        // layer is done on device and the caller skips the host FFN.
        if let Some((wg, wu, wd, _)) = dense_ffn {
            unsafe {
                // Fused gate+up: one launch computes both projections reading h_norm2
                // once (bit-exact to the two matvecs). A/B lever; falls back to the
                // two separate matvecs on an unsupported kind / failure.
                let fused = decode_fused_gate_up_enabled()
                    && !(wg.0 == CudaPackedKind::Q8_0 && q8_0_mmvq_on())
                    && !(wg.0 == CudaPackedKind::Q5_K && q5_k_mmvq_on())
                    && !gen_mmvq_runs(wg.0)
                    && self.matvec_gate_up_fused_dev_io(
                        wg.0, wg.1, wg.2, wu.1, wu.2, phn2, p_gate, p_up, d_ff, d_model,
                    );
                if !fused
                    && !self.matvec_packed_dev_io_multi(
                        &[
                            (wg.0, wg.1, wg.2, p_gate, d_ff),
                            (wu.0, wu.1, wu.2, p_up, d_ff),
                        ],
                        phn2,
                        d_model,
                    )
                {
                    return false;
                }
                if silu_mul_f32(&self.stream, p_gate, p_up, p_act, d_ff).is_err() {
                    return false;
                }
                // Fold the final residual (hidden += W_down·act) INTO the down matvec
                // when enabled: the Q4_K/Q6_K/Q8_0 MMVQ accum, else the Q8_0 repack
                // accum (one kernel instead of matvec + add_f32; bit-exact). Else
                // matvec + add.
                let folded = decode_fuse_final_add_enabled()
                    && (self.matvec_down_accum_dev_io(wd.0, wd.1, wd.2, p_act, ph, d_model, d_ff)
                        || self.matvec_q8_0_repacked_accum_dev_io(
                            wd.0, wd.1, wd.2, p_act, ph, d_model, d_ff,
                        ));
                if !folded {
                    if !self.matvec_packed_dev_io(wd.0, wd.1, wd.2, p_act, po, d_model, d_ff) {
                        return false;
                    }
                    if add_f32(&self.stream, ph, po, d_model).is_err() {
                        return false;
                    }
                }
            }
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
            let e = tmark.elapsed().as_nanos() as u64;
            db[0] += e; // matvec (FFN gate/up/down; silu+add negligible)
            ffn_ns += e;
            tmark = std::time::Instant::now();
        }
        brec(&mut bev, self.stream.raw()); // E3: end of post-attn (o + residual + FFN)
                                           // 9. Download the updated hidden (hidden += o [+ ffn_out]). The post-attn
                                           // norm (h_norm2) is downloaded only when the FFN ran on the HOST — when
                                           // the device FFN above consumed it, the caller skips the host FFN so it's
                                           // unused.
        {
            let a = self.attn_act.as_ref().unwrap();
            // Download hidden unless it stays resident for the next layer
            // (cross-layer residency); the caller drains it once at loop end (or
            // on a fallback to the host path) via `download_resident_hidden_f32`.
            if download_hidden {
                let hb: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(hidden.as_mut_ptr() as *mut u8, d_model * 4)
                };
                if !a.download_at(o_hidden * 4, hb) {
                    return false;
                }
            }
            if dense_ffn.is_none() {
                let h2b: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(h_norm2.as_mut_ptr() as *mut u8, d_model * 4)
                };
                if !a.download_at(o_hn2 * 4, h2b) {
                    return false;
                }
            }
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
            db[3] += tmark.elapsed().as_nanos() as u64; // xfer (hidden/h_norm2 download)
            phase_prof::add_decode_block(db[0], db[1], db[2], db[3], ffn_ns);
        }
        brec(&mut bev, self.stream.raw()); // E4: end of xfer (hidden download)
        if bdiag && bev.len() >= 5 {
            // One end-sync, then the pure GPU time between the in-stream events (NO
            // per-phase sync → launch overhead excluded, graph-representative).
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
            let el = |a: *mut std::ffi::c_void, b: *mut std::ffi::c_void| -> f64 {
                if a.is_null() || b.is_null() {
                    return 0.0;
                }
                let ms = unsafe { rsl_cuda_event_elapsed_ms(a, b) };
                if ms < 0.0 {
                    0.0
                } else {
                    ms as f64 * 1e3 // → us
                }
            };
            let pre = el(bev[0], bev[1]);
            let attn = el(bev[1], bev[2]);
            let post = el(bev[2], bev[3]);
            let xfer = el(bev[3], bev[4]);
            eprintln!(
                "[decode-block-diag] TRUE GPU us/layer (cudaEvents, launch-overhead EXCLUDED): \
                 pre-attn(rmsnorm+qkv+qknorm+rope)={pre:.1} attn(kv+flash)={attn:.1} \
                 post-attn(o+resid+ffn)={post:.1} xfer={xfer:.1} total={:.1}  \
                 [subtract the matvec-diag matvec time from pre+post → glue cost]",
                pre + attn + post + xfer
            );
            for e in &bev {
                unsafe { rsl_cuda_event_destroy(*e) };
            }
        }
        consume_error_count() == 0
    }

    /// Per-layer prefill CUDA graph (`RUSTLLAMA_PREFILL_GRAPH`). A prefill layer's kernels
    /// went to the GPU one `cudaLaunchKernel` at a time, and the GPU sat ~0.65 us idle
    /// between each pair (nsys, a 24-token prefill of a 36-layer model: ~720 launches,
    /// 0.45 ms idle of 9.6 ms); kernels replayed from a graph start ~0.06 us apart. So a
    /// layer whose launch sequence repeats — the same chunk length, buffers, `kv_len_base`
    /// and pending residual add, as every repetition of a benchmark, or a prompt of a length
    /// seen before, has — is captured the SECOND time it is issued and replayed from then
    /// on. The first sight is issued eagerly (a capture costs the host as much as issuing,
    /// and a one-off prompt's prefill is host-bound: run through a patched executable
    /// instead, 44 one-off prompts measured the same or slower). A layer
    /// is two graphs (`slot` = 2 * layer + part), split where its K/V drain starts, and a
    /// slot remembers two sequences: the issue state alternates between forwards (see
    /// `prefill_layer_seen`).
    ///
    /// `issue` queues the layer's kernels — the very code the eager block runs; it may not
    /// sync, allocate, free or read anything back (the .cu refuses allocations and frees
    /// while this thread captures, so such a capture fails instead). `key` hashes every input
    /// the kernels bake; the stream's issue state (`RslIssueState` in the .cu: which scratch
    /// holds which quantization, where the K-split buffers are) must also be what it was at
    /// the capture, and a replay leaves it — and `prefill_res_pending` — exactly as the
    /// captured issue did. Returns `Some(ok)` where the layer ran as a graph, `None` where
    /// the caller must issue it eagerly (first sight without the update path, or a capture
    /// that failed: nothing of it ran and the state is put back).
    unsafe fn prefill_layer_graph_run(
        &mut self,
        slot: usize,
        n_slots: usize,
        key: u64,
        issue: &mut dyn FnMut(&mut Self) -> bool,
    ) -> Option<bool> {
        if self.prefill_layer_graphs.len() != n_slots {
            self.prefill_layer_graphs = (0..n_slots).map(|_| Vec::new()).collect();
            self.prefill_layer_seen = vec![[0; 2]; n_slots];
        }
        let st = issue_state_get(&self.stream);
        let res = 'run: {
            if let Some(g) = self.prefill_layer_graphs[slot]
                .iter()
                .find(|g| g.key == key && g.pre == st)
            {
                if !unsafe { graph_launch(&g.exec, &self.stream) } {
                    break 'run Some(false);
                }
                issue_state_set(&self.stream, &g.post);
                self.prefill_res_pending = g.pending_out;
                self.prefill_graph_stats[0] += 1;
                break 'run Some(true);
            }
            // First sight of this sequence (in this state): remember it, issue it eagerly.
            let words: Vec<u64> = st
                .chunks(8)
                .map(|c| c.iter().rev().fold(0u64, |w, &b| w << 8 | b as u64))
                .collect();
            // Bit 0 set: never the empty slot's 0. Bit 1 flipped (`sig ^ 2`) marks a sequence
            // whose capture failed — it stays eager until something about it changes.
            let sig = fnv_words(&[key, fnv_words(&words)]) | 1;
            let seen = &mut self.prefill_layer_seen[slot];
            if seen.contains(&(sig ^ 2)) {
                self.prefill_graph_stats[2] += 1;
                break 'run None;
            }
            let Some(at) = seen.iter().position(|&s| s == sig) else {
                *seen = [sig, seen[0]];
                self.prefill_graph_stats[2] += 1;
                break 'run None;
            };
            // Second sight: capture it. An error latched before this point is the block's to
            // report (it fails like its end-of-block check would).
            if consume_error_count() != 0 {
                break 'run Some(false);
            }
            seen[at] = sig ^ 2; // until the capture succeeds
            let pin = self.prefill_res_pending;
            let exec = unsafe { self.prefill_layer_capture(&st, issue) }.and_then(|g| {
                let e = unsafe { graph_instantiate(g) };
                unsafe { graph_destroy(g) };
                e
            });
            let Some(exec) = exec else {
                issue_state_set(&self.stream, &st);
                self.prefill_res_pending = pin;
                self.prefill_graph_stats[2] += 1;
                break 'run None;
            };
            let post = issue_state_get(&self.stream);
            let pending_out = self.prefill_res_pending;
            let launched = unsafe { graph_launch(&exec, &self.stream) };
            let graphs = &mut self.prefill_layer_graphs[slot];
            graphs.insert(
                0,
                PrefillLayerGraph {
                    key,
                    pre: st,
                    post,
                    pending_out,
                    exec,
                },
            );
            graphs.truncate(2);
            self.prefill_layer_seen[slot][at] = sig;
            self.prefill_graph_stats[1] += 1;
            Some(launched)
        };
        if prefill_layer_graph_diag() {
            let t = &self.prefill_graph_stats;
            if (t[0] + t[1] + t[2]).is_multiple_of(256) {
                eprintln!(
                    "[prefill-graph] layer parts replayed {} captured {} eager {}",
                    t[0], t[1], t[2]
                );
            }
        }
        res
    }

    /// Capture `issue` into a graph (the stream is in issue state `st`). `None` where the
    /// capture failed — the issue allocated or freed, latched an error or could not be
    /// captured: nothing of it ran, and the issue state and `prefill_res_pending` are put
    /// back. On success the state is what the issue left (as an eager issue would).
    /// The caller checks `consume_error_count()` first.
    unsafe fn prefill_layer_capture(
        &mut self,
        st: &[u8],
        issue: &mut dyn FnMut(&mut Self) -> bool,
    ) -> Option<*mut c_void> {
        let pin = self.prefill_res_pending;
        let gen0 = unsafe { rsl_cuda_free_gen() };
        if graph_begin_capture(&self.stream) {
            let ok = issue(self);
            let graph = graph_end_capture(&self.stream);
            // Whatever the failed capture latched never ran.
            let clean = consume_error_count() == 0;
            match graph {
                Some(g) if ok && clean && unsafe { rsl_cuda_free_gen() } == gen0 => {
                    return Some(g);
                }
                Some(g) => unsafe { graph_destroy(g) },
                None => {}
            }
        }
        issue_state_set(&self.stream, st);
        self.prefill_res_pending = pin;
        None
    }

    /// On-device activation-residency PREFILL block — the batched (n_new-row)
    /// twin of [`Self::decode_attn_block_f32`]. Runs a whole dense layer
    /// (attention + optional SwiGLU FFN) for `n_new` prefill tokens on THIS
    /// cache's stream, keeping the activation slab resident on device across every
    /// op. Instead of ~7 batched GEMMs each paying an H2D(x)+D2H(out) (the prefill
    /// transfer bottleneck — measured ~63% of the batched GEMM time), there is one
    /// hidden upload (layer 0) + one hidden download (last layer) + a small K/V
    /// download for the host KV cache. Sequence per layer:
    /// `rmsnorm→q/k/v=batched_dev_io→qk_head_norm→rope_rows→[dl k/v; mirror
    /// scatter]→flash_prefill(q,mirror)→o=batched_dev_io→add_rmsnorm(hidden+=o)
    /// →[gate/up→silu→down→hidden+=ffn_out]`.
    ///
    /// `hidden` is `[n_new, d_model]` (token-major). `k_cache`/`v_cache` are the
    /// layer's host head-major KV slabs (`[n_kv_heads, max_ctx, head_dim]`): the
    /// post-RoPE K/V is transposed to head-major ON DEVICE and lands in columns
    /// `[kv_len_base, kv_len_base + n_new)` by one strided D2H per K/V - the host no
    /// longer re-scatters a token-major download (that re-scatter was 128 ms of an
    /// 842 ms pp2048 prefill on Qwen3-4B; its 2^21-byte head pitch made all the
    /// per-head write streams alias the same cache sets). The device KV mirror for
    /// this layer holds `[0, kv_len_base + n_new)` after the call (the prefix is
    /// seeded from the host cache when `kv_len_base > 0`), so a following decode
    /// continues from it. Optional q/k/v biases (`qkv_bias`); a MoE layer passes `moe`
    /// in place of `dense_ffn` (see [`Self::moe_ffn_prefill_resident`]). Same
    /// `(upload_hidden, download_hidden)` cross-layer-residency contract as the decode
    /// block.
    /// Returns false (caller runs the host prefill path, `hidden` untouched since
    /// it is only written back on full success) on bad shape / a mirror gap / any
    /// kernel failure. NOT bit-exact (device rmsnorm/attn parallel reduce + the
    /// optional lossy W8A8 GEMM) — verdict + fallback gated by the caller.
    ///
    /// # Safety
    /// Same contract as [`Self::decode_attn_block_f32`]: weight byte-slices live
    /// for the call, host buffers are sized to the dims, the cache owns the
    /// stream + mirrors.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prefill_attn_block_f32(
        &mut self,
        wq: (CudaPackedKind, usize, &[u8]),
        wk: (CudaPackedKind, usize, &[u8]),
        wv: (CudaPackedKind, usize, &[u8]),
        wo: (CudaPackedKind, usize, &[u8]),
        attn_norm: &[f32],
        post_norm: &[f32],
        q_norm: Option<&[f32]>,
        k_norm: Option<&[f32]>,
        // q/k/v projection biases (`[d_q]`, `[d_kv]`, `[d_kv]`), added before the norms
        // and RoPE as on the host.
        qkv_bias: Option<(&[f32], &[f32], &[f32])>,
        inv_freq: &[f32],
        hidden: &mut [f32],  // [n_new * d_model]
        h_norm2: &mut [f32], // [n_new * d_model] (FFN input when host FFN)
        // Host head-major KV cache (prefix seed in, new columns out), f32 or f16 — the
        // new K/V is transposed on the device in the SLAB's element type and copied
        // straight into it.
        mut k_cache: HostKv<'_>,
        mut v_cache: HostKv<'_>,
        dense_ffn: Option<(
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            usize,
        )>,
        // A MoE layer's FFN instead of the dense one (see `moe_ffn_prefill_resident`).
        moe: Option<&StepMoe<'_>>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_model: usize,
        kv_len_base: usize,
        n_new: usize,
        max_ctx: usize,
        n_layers: usize,
        layer_idx: usize,
        rms_eps: f32,
        window: i32,
        softcap: f32,
        upload_hidden: bool,
        download_hidden: bool,
    ) -> bool {
        let d_q = n_heads * head_dim;
        let d_kv = n_kv_heads * head_dim;
        let d_ff = dense_ffn.as_ref().map(|f| f.3).unwrap_or(0);
        // The FFN runs on the host: the block hands it the normed rows.
        let host_ffn = dense_ffn.is_none() && moe.is_none();
        if n_new == 0
            || hidden.len() != n_new * d_model
            // h_norm2 is only written when the FFN runs on the HOST.
            || (host_ffn && h_norm2.len() != n_new * d_model)
            || (dense_ffn.is_some() && moe.is_some())
            // A host-expert layer streams its experts through the staging buffer
            // (reserved at load); the caller passes `None` to run its FFN on the host.
            || moe.is_some_and(|m| {
                !m.fits(d_model)
                    || (m.host.is_some()
                        && (!m.experts_fit(d_model)
                            || moe_stage_layout(m)
                                .is_none_or(|(_, t)| t > self.moe_stage_bytes())))
            })
            || qkv_bias.is_some_and(|(q, k, v)| q.len() != d_q || k.len() != d_kv || v.len() != d_kv)
            || k_cache.len() < d_kv * max_ctx
            || v_cache.len() < d_kv * max_ctx
            || k_cache.kind() != v_cache.kind()
            || attn_norm.len() != d_model
            || post_norm.len() != d_model
            || inv_freq.len() != head_dim / 2
            || head_dim % 2 != 0
            || layer_idx >= n_layers
            || kv_len_base + n_new > max_ctx
            || n_kv_heads == 0
            || n_heads % n_kv_heads != 0
        {
            return false;
        }
        // Per-layer F32 KV mirror on this stream (shared with the decode block);
        // rebuilt on a shape change.
        let mctx = (
            n_layers as u32,
            d_kv as u32,
            max_ctx as u32,
            self.kv_mirror_f16 as u32 | (self.kv_mirror_q8 as u32) << 1,
        );
        if self.attn_mirror_ctx != mctx {
            self.rebuild_attn_mirrors(mctx, n_layers);
        }
        // The previous block's drain may still be writing ITS layer's slabs. A chunk
        // only comes back to the slabs it is draining with nothing in between where a
        // stage holds one layer; then they are joined before the seed below reads them.
        if self
            .prefill_drain
            .as_ref()
            .is_some_and(|p| p.2 == k_cache.addr())
            && !self.join_prefill_drain()
        {
            return false;
        }
        // The staging slot that drain is not reading.
        let si = self.prefill_drain.as_ref().map_or(0, |p| 1 - p.1);
        // Seed the mirror prefix [valid, kv_len_base) from the host cache (a no-op
        // for a fresh single-chunk prefill where kv_len_base == 0).
        if (self.attn_valid_len[layer_idx] as usize) < kv_len_base
            && !unsafe {
                self.seed_attn_mirror_f32(
                    layer_idx,
                    k_cache.as_ref(),
                    v_cache.as_ref(),
                    kv_len_base,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    n_layers,
                )
            }
        {
            return false;
        }
        if (self.attn_valid_len[layer_idx] as usize) < kv_len_base {
            return false; // mirror gap: caller falls back / seeds the history
        }
        // Prefill activation slab (×n_new): hidden|o|h_norm2, then ONE region shared by
        // the attention half's h_norm|q|k|v|attn_out and the FFN's gate|act. The FFN runs
        // after the o projection has read attn_out, so those five are dead by then; `o`
        // (the down projection's output, left pending into the next layer's norm) and
        // `h_norm2` (gate / up's input) are live across it and stay apart. `up` is computed
        // into `act` (the SwiGLU then runs in place, or in the up GEMM's epilogue), so it
        // has no region of its own. The slab was the sum of all of them: Qwen3-4B 39936
        // floats a token -> 27136 (103 -> 70 MiB at 677 tokens; llama.cpp's compute buffer
        // at its 512-token batch is 81).
        let attn_span = d_model + 2 * d_q + 2 * d_kv;
        // (d_ff 0: no dense FFN.)
        let act_bytes = (3 * d_model + attn_span.max(2 * d_ff)) * n_new * 4;
        // N-layer resident norm slab (this block's own; see `prefill_norms`).
        let norm_floats = 2 * d_model + 2 * head_dim + head_dim / 2;
        let norm_bytes = norm_floats * n_layers * 4;
        let norms_before = self.prefill_norms.as_ref().map(|b| b.ptr as usize);
        let mir_bytes = if self.kv_mirror_q8 {
            // Q8_0 packs codes [n_kv_heads, max_ctx, head_dim] i8 + one f32 scale
            // per (head, position): (head_dim + 4) bytes a row — the f16/f32
            // per-element sizes below do not describe it.
            n_kv_heads * max_ctx * (head_dim + 4)
        } else {
            d_kv * max_ctx * if self.kv_mirror_f16 { 2 } else { 4 }
        };
        // Host slab element type: the drain staging and every host offset use it.
        // (A packed slab stages f16 rows; its codec encodes them on the drain.)
        let helem = k_cache.stage_elem_bytes();
        let host_f16 = helem == 2;
        let host_coded = k_cache.is_coded();
        // LAZY HOST K/V: no drain — the rows stay in the mirror, owed to the host slabs
        // (`attn_lazy`). (The staging kernels still run: they are inside the layer's
        // captured graphs.)
        let lazy = self.lazy_ok(&k_cache, &v_cache);
        let stage_bytes = 2 * n_new * d_kv * helem; // head-major K then V
        // Q8_0 prefill flash dequant staging: the f16 TC kernel reads f16 K/V, so the
        // Q8 mirror window [0, kv_len) is dequantized (codes+scales -> f16) into this
        // buffer before the TC launch. K+V, f16, full window; only the Q8 mirror needs
        // it — f16/f32 read the mirror directly. Sized per the kernel's deq_bytes gate.
        let deq_bytes = 4 * n_kv_heads * (kv_len_base + n_new) * head_dim;
        if !Self::ensure_scratch(&mut self.prefill_act, &self.stream, act_bytes)
            || !Self::ensure_scratch(&mut self.prefill_kv_stage[si], &self.stream, stage_bytes)
            || !Self::ensure_scratch(&mut self.prefill_norms, &self.stream, norm_bytes)
            || !Self::ensure_scratch(&mut self.attn_k_mirror[layer_idx], &self.stream, mir_bytes)
            || !Self::ensure_scratch(&mut self.attn_v_mirror[layer_idx], &self.stream, mir_bytes)
            // The Q8 mirror's dequant staging — only when the Q8 mirror is active.
            || (self.kv_mirror_q8
                && !Self::ensure_scratch(&mut self.prefill_kv_deq, &self.stream, deq_bytes))
            // The MoE scratch too, before anything runs: past the attention residual add
            // the resident `hidden` is no longer the layer's input.
            || moe.is_some_and(|m| {
                let l = MoePfLayout::new(
                    n_new,
                    m.routing.top_k,
                    m.routing.n_exp,
                    d_model,
                    m.d_ff,
                    m.shared.map_or(0, |s| s.3),
                    false,
                );
                !Self::ensure_scratch(&mut self.moe_pf_slab, &self.stream, l.total * 4)
            })
            // A host-expert layer's experts start on their way to the staging buffer
            // now, behind the previous staged layer's GEMMs: the copy overlaps this
            // layer's attention.
            || moe.is_some_and(|m| m.host.is_some() && !self.moe_stage_begin(m))
        {
            return false;
        }
        // A fresh slab (first use / more layers) holds nothing yet.
        if self.prefill_norms.as_ref().map(|b| b.ptr as usize) != norms_before
            || self.prefill_norm_ident.len() != n_layers
        {
            self.prefill_norm_ident = vec![0; n_layers];
        }
        // Activation-slab f32 offsets (each region is n_new rows wide).
        // hidden | o | h_norm2 | (h_norm | q | k | v | attn_out) over (gate | act).
        let (o_hidden, o_o, o_hn2) = (0, n_new * d_model, 2 * n_new * d_model);
        let shared = 3 * n_new * d_model;
        let (o_hnorm, o_q, o_k, o_v, o_attn) = (
            shared,
            shared + n_new * d_model,
            shared + n_new * (d_model + d_q),
            shared + n_new * (d_model + d_q + d_kv),
            shared + n_new * (d_model + d_q + 2 * d_kv),
        );
        let (o_gate, o_act) = (shared, shared + n_new * d_ff);
        // Norm-slab offsets: this layer's block of the N-layer slab.
        let nb = layer_idx * norm_floats;
        let (no_attn, no_post, no_qn, no_kn, no_if) = (
            nb,
            nb + d_model,
            nb + 2 * d_model,
            nb + 2 * d_model + head_dim,
            nb + 2 * d_model + 2 * head_dim,
        );
        let fb = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        };
        // Per-layer phase profiling (RUSTLLAMA_PHASE_PROFILE): H2D / compute / attn
        // / D2H, each isolated by a stream sync (perturbs absolute time; the RATIO
        // is the signal). pb = [h2d, compute, attn, d2h] ns.
        let prof = phase_prof::enabled();
        let mut pb = [0u64; 4];
        // Sub-split of the compute phase (pb[1]): GEMM-only vs glue. gemm_ns sums
        // the 7 batched GEMMs (qkv/o/gate/up/down); ffn_ns is the FFN subset
        // (gate/up/down, with the tiny silu/add lumped in). Only measured under
        // RUSTLLAMA_PHASE_PROFILE; each group is bracketed with its own stream sync.
        let mut gemm_ns = 0u64;
        let mut ffn_ns = 0u64;
        let mut tmark = std::time::Instant::now();
        // The block queues ~16 kernels per layer; each launch used to end in a device
        // sync (a host round trip of tens of microseconds — a third of a short prompt's
        // prefill once the GEMMs are cheap). They all run on this one stream, in order,
        // so the syncs are only needed where the HOST reads a result: before the drain
        // helper starts (5b, already explicit) and before step 9's downloads. The
        // profiler keeps the per-launch syncs (its buckets are host timers).
        let nosync = (!prof && prefill_nosync_enabled()).then(NoSyncGuard::new);
        if upload_hidden {
            // A fresh residual: any add left pending for the old one is moot.
            self.prefill_res_pending = None;
            if !self
                .prefill_act
                .as_mut()
                .unwrap()
                .upload_at(o_hidden * 4, fb(hidden))
            {
                return false;
            }
        }
        // This layer's norms: uploaded once, then resident (see `prefill_norms`).
        let nid = norm_slices_ident(attn_norm, post_norm, inv_freq, q_norm, k_norm);
        if self.prefill_norm_ident[layer_idx] != nid {
            self.prefill_norm_ident[layer_idx] = 0;
            let nrm = self.prefill_norms.as_mut().unwrap();
            if !nrm.upload_at(no_attn * 4, fb(attn_norm))
                || !nrm.upload_at(no_post * 4, fb(post_norm))
                || !nrm.upload_at(no_if * 4, fb(inv_freq))
            {
                return false;
            }
            if let Some(w) = q_norm {
                if !nrm.upload_at(no_qn * 4, fb(w)) {
                    return false;
                }
            }
            if let Some(w) = k_norm {
                if !nrm.upload_at(no_kn * 4, fb(w)) {
                    return false;
                }
            }
            self.prefill_norm_ident[layer_idx] = nid;
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
            pb[0] += tmark.elapsed().as_nanos() as u64;
            tmark = std::time::Instant::now();
        }
        let (ph, phn, pq, pk, pv, pat, po, phn2, p_gate, p_act) = {
            let a = self.prefill_act.as_ref().unwrap();
            (
                a.f32_ptr_at(o_hidden),
                a.f32_ptr_at(o_hnorm),
                a.f32_ptr_at(o_q),
                a.f32_ptr_at(o_k),
                a.f32_ptr_at(o_v),
                a.f32_ptr_at(o_attn),
                a.f32_ptr_at(o_o),
                a.f32_ptr_at(o_hn2),
                a.f32_ptr_at(o_gate),
                a.f32_ptr_at(o_act),
            )
        };
        let (pan, ppn, pqn, pkn, pif) = {
            let n = self.prefill_norms.as_ref().unwrap();
            (
                n.f32_ptr_at(no_attn),
                n.f32_ptr_at(no_post),
                n.f32_ptr_at(no_qn),
                n.f32_ptr_at(no_kn),
                n.f32_ptr_at(no_if),
            )
        };
        // The layer's kernels, in two parts around the start of its K/V drain (5b): `issue_a`
        // up to the staging the drain reads, `issue_b` the rest. Issued eagerly, the drain
        // starts between them and overlaps the attention and FFN. As graphs
        // (`prefill_layer_graph_run`) each part is one, and the drain still starts between.
        let kv_row = n_new * head_dim * helem; // one head, all new columns (bytes)
        let kv_pitch = max_ctx * head_dim * helem; // host head stride (bytes)
        let kv_col0 = kv_len_base * head_dim * helem;
        let issue_a = |this: &mut Self, ps: &mut PfProf| -> bool {
            // 1. attn RMSNorm over n_new rows — writing the q/k/v GEMMs' int8 input as well
            // (arm_act_quant; their hold adopts it); 2. q/k/v batched device-I/O GEMMs.
            // The previous layer's FFN output, where it left it pending, is added into the
            // residual by the same launch (see `prefill_res_pending`).
            unsafe {
                arm_act_quant(&this.stream);
                let rc = match this.prefill_res_pending.take() {
                    Some((ks, part)) if ks > 1 => rsl_cuda_add_rmsnorm_ks_f32(
                        this.stream.raw(),
                        ph,
                        part as *const f32,
                        ks,
                        po,
                        pan,
                        phn,
                        n_new as c_int,
                        d_model as c_int,
                        rms_eps,
                    ),
                    Some((_, branch)) => rsl_cuda_add_rmsnorm_f32(
                        this.stream.raw(),
                        ph,
                        branch as *const f32,
                        pan,
                        phn,
                        n_new as c_int,
                        d_model as c_int,
                        rms_eps,
                    ),
                    None => {
                        match rmsnorm_dev_f32(&this.stream, ph, pan, phn, n_new, d_model, rms_eps) {
                            Ok(()) => 0,
                            Err(_) => -1,
                        }
                    }
                };
                if rc != 0 {
                    return false;
                }
            }
            let g_qkv = if prof {
                unsafe { rsl_cuda_stream_sync(this.stream.raw()) };
                Some(std::time::Instant::now())
            } else {
                None
            };
            // q, k and v read the same `phn` (one quantization; the Q4_K ones in one launch).
            // A K-split projection leaves its partials to the fused post step below.
            unsafe { gemm_defer_qkv(&this.stream, true) };
            let qkv_ok =
                unsafe { this.qkv_proj(wq, wk, wv, phn, pq, pk, pv, d_q, d_kv, d_model, n_new) };
            unsafe { gemm_defer_qkv(&this.stream, false) };
            if !qkv_ok {
                let _ = unsafe { gemm_defer_flush(&this.stream) };
                return false;
            }
            // 2b. q/k/v biases (resident like the weights, keyed by their host address), added
            // by the fused post step below as it loads each row, or on their own where it has
            // no form.
            let mut bias_dev = [std::ptr::null::<f32>(); 3];
            if let Some((bq, bk, bv)) = qkv_bias {
                for (i, b) in [bq, bk, bv].into_iter().enumerate() {
                    let key = b.as_ptr() as usize;
                    if !this.ensure_weight(key, fb(b)) {
                        let _ = unsafe { gemm_defer_flush(&this.stream) };
                        return false;
                    }
                    bias_dev[i] = this.weights[&key].ptr as *const f32;
                }
            }
            let bias_opt = qkv_bias.map(|_| (bias_dev[0], bias_dev[1], bias_dev[2]));
            if let Some(t) = g_qkv {
                unsafe { rsl_cuda_stream_sync(this.stream.raw()) };
                ps.gemm_ns += t.elapsed().as_nanos() as u64;
            }
            // 3-5 below in ONE launch where the fused kernel has a form (head_dim 128): q/k
            // norm + RoPE, and K/V into the mirror and the drain staging — six launches (each
            // a 1-2 us kernel plus a launch gap at a handful of tokens) down to one, the same
            // values in every buffer.
            let fused_post = if this.kv_mirror_q8 {
                // Q8_0 mirror: qkv_post_f32 writes the f16/f32 mirror only, and the
                // Q8 fused store (qkv_post_q8_dpos) is single-row / d_pos-driven — the
                // decode graph path, not a batched-prefill kernel. So Q8 prefill takes
                // the unfused fallback below (bias, then batched norm+RoPE) and stores
                // the post-RoPE K/V with one kv_q8_store_rows quantize launch.
                false
            } else {
                let km = this.attn_k_mirror[layer_idx].as_ref().unwrap().ptr;
                let vm = this.attn_v_mirror[layer_idx].as_ref().unwrap().ptr;
                let sk = this.prefill_kv_stage[si].as_ref().unwrap().ptr as usize;
                let sv = sk + n_new * d_kv * helem;
                match unsafe {
                    qkv_post_f32(
                        &this.stream,
                        pq,
                        pk,
                        pv,
                        q_norm.map(|_| pqn as *const f32),
                        k_norm.map(|_| pkn as *const f32),
                        bias_opt,
                        pif,
                        km as *mut c_void,
                        vm as *mut c_void,
                        this.kv_mirror_f16,
                        sk as *mut c_void,
                        sv as *mut c_void,
                        host_f16,
                        n_new,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len_base,
                        rms_eps,
                        this.rope_il,
                    )
                } {
                    Ok(f) => f,
                    Err(_) => return false,
                }
            };
            // No fused form: the biases on their own, before the norm / RoPE below.
            if !fused_post && qkv_bias.is_some() {
                for (bp, p, w) in [
                    (bias_dev[0], pq, d_q),
                    (bias_dev[1], pk, d_kv),
                    (bias_dev[2], pv, d_kv),
                ] {
                    if unsafe { add_bias_rows_f32(&this.stream, p, bp, n_new, w) }.is_err() {
                        return false;
                    }
                }
            }
            // 3. Qwen3 per-head q/k RMSNorm over all n_new*heads rows (shared weight);
            // 4. batched RoPE (each row at kv_len_base+row).
            unsafe {
                if !fused_post
                    && (qk_norm_rope_rows_f32(
                        &this.stream,
                        pq,
                        q_norm.map(|_| pqn as *const f32),
                        n_new,
                        n_heads,
                        head_dim,
                        kv_len_base,
                        pif,
                        rms_eps,
                        this.rope_il,
                    )
                    .is_err()
                        || qk_norm_rope_rows_f32(
                            &this.stream,
                            pk,
                            k_norm.map(|_| pkn as *const f32),
                            n_new,
                            n_kv_heads,
                            head_dim,
                            kv_len_base,
                            pif,
                            rms_eps,
                            this.rope_il,
                        )
                        .is_err())
                {
                    return false;
                }
            }
            if prof {
                unsafe { rsl_cuda_stream_sync(this.stream.raw()) };
                ps.pb[1] += ps.tmark.elapsed().as_nanos() as u64; // compute (pre-attn)
                ps.tmark = std::time::Instant::now();
            }
            // 5. Scatter the post-RoPE device K/V into the head-major mirror at col
            //    kv_len_base (device→device, one launch) and advance valid_len. P1c:
            //    the host-cache K/V download is DEFERRED to step 9 (after the FFN) so
            //    the whole attention+FFN chain runs as one async stream segment with no
            //    mid-layer D2H sync; it reads the head-major staging filled here.
            if !fused_post {
                let km = this.attn_k_mirror[layer_idx].as_ref().unwrap().ptr;
                let vm = this.attn_v_mirror[layer_idx].as_ref().unwrap().ptr;
                // Q8_0 packed mirror: quantize+store the post-RoPE f32 K/V into the
                // int8 mirror in ONE launch (codes + per-row f32 absmax scales).
                // d_pos=null => contiguous rows from kv_len_base. The f16/f32 paths
                // scatter K and V separately; the Q8 store takes both at once.
                let scatter_ok = if this.kv_mirror_q8 {
                    unsafe {
                        kv_q8_store_rows(
                            &this.stream,
                            km as *mut c_void,
                            vm as *mut c_void,
                            pk,
                            pv,
                            n_new,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_len_base,
                            std::ptr::null(),
                        )
                        .is_ok()
                    }
                } else if this.kv_mirror_f16 {
                    // Whole-mirror f16 KV: scatter the post-RoPE f32 K/V into the f16 mirror
                    // (convert on store). Else the byte-identical f32 device→device scatter.
                    unsafe {
                        kv_scatter_rows_f16(
                            &this.stream,
                            km as *mut u16,
                            pk,
                            n_new,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_len_base,
                        )
                        .is_ok()
                            && kv_scatter_rows_f16(
                                &this.stream,
                                vm as *mut u16,
                                pv,
                                n_new,
                                n_kv_heads,
                                head_dim,
                                max_ctx,
                                kv_len_base,
                            )
                            .is_ok()
                    }
                } else {
                    unsafe {
                        kv_scatter_rows_f32(
                            &this.stream,
                            km as *mut f32,
                            pk,
                            n_new,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_len_base,
                        )
                        .is_ok()
                            && kv_scatter_rows_f32(
                                &this.stream,
                                vm as *mut f32,
                                pv,
                                n_new,
                                n_kv_heads,
                                head_dim,
                                max_ctx,
                                kv_len_base,
                            )
                            .is_ok()
                    }
                };
                if !scatter_ok {
                    return false;
                }
                // Same transpose into the chunk-sized staging (pitch n_new, column 0) for
                // the host-cache drain in step 9, in the HOST slab's element type whatever
                // the mirror's is: an f32 host cache keeps full-precision K/V, an f16 one
                // gets the conversion done here on the device and half the bytes to copy.
                let st = this.prefill_kv_stage[si].as_ref().unwrap();
                let sk = st.ptr as usize;
                let sv = sk + n_new * d_kv * helem;
                let stage_ok = unsafe {
                    if host_f16 {
                        kv_scatter_rows_f16(
                            &this.stream,
                            sk as *mut u16,
                            pk,
                            n_new,
                            n_kv_heads,
                            head_dim,
                            n_new,
                            0,
                        )
                        .is_ok()
                            && kv_scatter_rows_f16(
                                &this.stream,
                                sv as *mut u16,
                                pv,
                                n_new,
                                n_kv_heads,
                                head_dim,
                                n_new,
                                0,
                            )
                            .is_ok()
                    } else {
                        kv_scatter_rows_f32(
                            &this.stream,
                            sk as *mut f32,
                            pk,
                            n_new,
                            n_kv_heads,
                            head_dim,
                            n_new,
                            0,
                        )
                        .is_ok()
                            && kv_scatter_rows_f32(
                                &this.stream,
                                sv as *mut f32,
                                pv,
                                n_new,
                                n_kv_heads,
                                head_dim,
                                n_new,
                                0,
                            )
                            .is_ok()
                    }
                };
                if !stage_ok {
                    return false;
                }
            }
            true
        };
        let mut start_drain = |this: &mut Self| -> Option<(bool, bool)> {
            // 5b. Start draining that staging into the host KV cache NOW, on a helper
            //     thread + the side stream: the 2 x n_new*d_kv*4-byte pageable D2H (70 ms
            //     of a 701 ms pp2048 prefill on Qwen3-4B when it ran in-line at layer end,
            //     with the GPU idle) then overlaps the attention / o-proj / FFN kernels
            //     below — and past the block: it is left running into the next layer's
            //     (see prefill_kv_drain_defer), which writes the other staging slot. Tiny
            //     chunks keep the in-line copy (see prefill_kv_drain_min_bytes).
            //     The staging must be final before the side-stream copy reads it. That
            //     used to be a host sync of the main stream here, and a second one at layer
            //     end: two round trips per layer during which the GPU had nothing queued
            //     (~3 ms of an 11 ms 8-token prefill of a 36-layer model was GPU idle).
            //     Now the side stream waits on an EVENT recorded on the main stream after
            //     the staging kernels, and the host goes straight on to queue the rest of
            //     the layer; step 9 then only joins the helper.
            let mut drain_async = false;
            let mut drain_evented = false;
            if lazy {
                return Some((false, false));
            }
            if stage_bytes >= prefill_kv_drain_min_bytes()
                && prefill_kv_drain_async()
                && unsafe { rsl_cuda_side_stream_ensure(this.stream.raw()) } == 0
                && {
                    // The helper takes one job at a time: the previous layer's drain ends
                    // here (it had this layer's norm and q/k/v projections to overlap) —
                    // BEFORE the side stream is told to wait for this layer's staging. The
                    // helper queues a job's copies when it picks the job up, so a wait
                    // queued first would hold them behind this layer's kernels, and the
                    // join would then hold the host until those had run: the GPU idled for
                    // a whole copy every layer. Issuing a layer's ~20 kernels kept the host
                    // slower than the helper; a layer replayed as two graphs did not (Qwen3-4B
                    // pp512 76 -> 82-84 ms).
                    if let Some(mut j) = this.decode_drain.take() {
                        j.finish();
                    }
                    if !this.join_prefill_drain() {
                        return None;
                    }
                    drain_evented = !prof
                        && prefill_kv_drain_event()
                        && unsafe { rsl_cuda_side_after_main(this.stream.raw()) } == 0;
                    drain_evented || stream_sync(&this.stream)
                }
            {
                // In bounds: k/v_cache hold at least d_kv*max_ctx floats and
                // kv_len_base + n_new <= max_ctx (checked above).
                if this.prefill_drain_worker.is_none() {
                    this.prefill_drain_worker = KvDrainWorker::spawn();
                }
                let sk = this.prefill_kv_stage[si].as_ref().unwrap().ptr as usize;
                let job = KvDrainJob {
                    raw: this.stream.raw() as usize,
                    sk,
                    sv: sk + n_new * d_kv * helem,
                    kp: k_cache.addr() + kv_col0,
                    vp: v_cache.addr() + kv_col0,
                    pitch: kv_pitch as u64,
                    row: kv_row as u64,
                    heads: n_kv_heads as u64,
                    codec: k_cache.codec_ptr().zip(v_cache.codec_ptr()),
                    at0: kv_len_base * head_dim,
                    at_pitch: max_ctx * head_dim,
                    scatter: None,
                };
                if let Some(j) = this
                    .prefill_drain_worker
                    .as_ref()
                    .and_then(|w| w.submit(job))
                {
                    this.prefill_drain = Some((j, si, k_cache.addr()));
                    drain_async = true;
                }
            }
            Some((drain_async, drain_evented))
        };
        let issue_b = |this: &mut Self, ps: &mut PfProf| -> bool {
            // 6. Flash-prefill: n_new causal queries over the mirror [0, kv_len_base+n_new).
            let km_ptr = this.attn_k_mirror[layer_idx].as_ref().unwrap().ptr as *const f32;
            let vm_ptr = this.attn_v_mirror[layer_idx].as_ref().unwrap().ptr as *const f32;
            // FP16 tensor-core flash-attn when the verdict enabled it (accel set
            // `prefill_flash_tc`) AND head_dim is 16-aligned; scalar f32 otherwise. The
            // TC kernel is lossy (fp16) but graded vs the CPU ref (attn:prefill_tc).
            let use_flash_tc = this.prefill_flash_tc && head_dim % 16 == 0;
            unsafe {
                let flash_res = if this.kv_mirror_q8 {
                    // Q8_0 mirror: the f16 TC kernel can't read the packed int8+scales
                    // layout, so the kernel dequants the [0, kv_len) window into the f16
                    // staging buffer (`prefill_kv_deq`, sized in the block's staging chain
                    // above) and runs the TC kernel over it. An unsupported shape (rc == -2)
                    // disarms act_quant itself and fails the layer -> caller falls back.
                    let deq = this.prefill_kv_deq.as_ref().unwrap().ptr as *mut c_void;
                    arm_act_quant(&this.stream);
                    flash_attn_prefill_q8kv_tc(
                        &this.stream,
                        pq,
                        km_ptr as *const c_void,
                        vm_ptr as *const c_void,
                        pat,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len_base,
                        n_new,
                        window,
                        softcap,
                        deq,
                        deq_bytes,
                    )
                } else if use_flash_tc {
                    // The o projection quantizes `pat` under its hold below: the GQA kernel
                    // writes that quantization as it stores the output (arm_act_quant).
                    arm_act_quant(&this.stream);
                    flash_attn_prefill_f16_tc(
                        &this.stream,
                        pq,
                        km_ptr,
                        vm_ptr,
                        pat,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len_base,
                        n_new,
                        window,
                        softcap,
                        // Whole-mirror f16 KV: the mirror this reads is f16 iff the cache
                        // flag is set (accel only sets it when use_flash_tc holds, so the
                        // scalar else-branch never sees an f16 mirror).
                        this.kv_mirror_f16,
                    )
                } else {
                    flash_attn_prefill_f32(
                        &this.stream,
                        pq,
                        km_ptr,
                        vm_ptr,
                        pat,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len_base,
                        n_new,
                        window,
                        softcap,
                    )
                };
                if flash_res.is_err() {
                    return false;
                }
            }
            if prof {
                unsafe { rsl_cuda_stream_sync(this.stream.raw()) };
                ps.pb[2] += ps.tmark.elapsed().as_nanos() as u64; // attention (scatter + flash)
                ps.tmark = std::time::Instant::now();
            }
            // 7. o projection (batched device-I/O); 8. fused residual + post-attn RMSNorm.
            let g_o = if prof {
                unsafe { rsl_cuda_stream_sync(this.stream.raw()) };
                Some(std::time::Instant::now())
            } else {
                None
            };
            // A K-split o projection leaves its partials to the add + RMSNorm below; under a
            // hold it finds `pat` already quantized where the attention kernel did it.
            unsafe { gemm_arm_defer_reduce(&this.stream) };
            if !unsafe {
                let _hold = QuantHold::arm(&this.stream);
                this.matvec_packed_batched_dev_io(wo.0, wo.1, wo.2, pat, po, d_model, d_q, n_new)
            } {
                unsafe { gemm_disarm_defer_reduce(&this.stream) };
                return false;
            }
            if let Some(t) = g_o {
                unsafe { rsl_cuda_stream_sync(this.stream.raw()) };
                ps.gemm_ns += t.elapsed().as_nanos() as u64;
            }
            unsafe {
                // A dense FFN's gate / up quantize `phn2` under their hold: the norm writes
                // that quantization too (arm_act_quant).
                if dense_ffn.is_some() {
                    arm_act_quant(&this.stream);
                }
                if add_rmsnorm_f32_after_gemm(
                    &this.stream,
                    ph,
                    po,
                    ppn,
                    phn2,
                    n_new,
                    d_model,
                    rms_eps,
                )
                .is_err()
                {
                    return false;
                }
            }
            // 8b. Optional dense SwiGLU FFN, device-resident.
            if let Some((wg, wu, wd, _)) = dense_ffn {
                let g_ffn = if prof {
                    unsafe { rsl_cuda_stream_sync(this.stream.raw()) };
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                unsafe {
                    // One hold over gate/up AND down: gate and up share the quantization of
                    // `phn2`, and the down projection finds `p_act` already quantized where
                    // the grouped SwiGLU kernel did it.
                    let ffn_ok = {
                        let _hold = QuantHold::arm(&this.stream);
                        this.ffn_gate_up_act(wg, wu, phn2, p_gate, p_act, d_ff, d_model, n_new) && {
                            // A K-split down projection leaves its partials to the residual add.
                            gemm_arm_defer_reduce(&this.stream);
                            this.matvec_packed_batched_dev_io(
                                wd.0, wd.1, wd.2, p_act, po, d_model, d_ff, n_new,
                            )
                        }
                    };
                    if !ffn_ok {
                        gemm_disarm_defer_reduce(&this.stream);
                        return false;
                    }
                    if !download_hidden && prefill_res_fold_enabled() {
                        // `hidden` stays on the device for the next layer: its attention norm
                        // does this add (prefill_res_pending).
                        let mut part: *const f32 = std::ptr::null();
                        let ks = rsl_cuda_gemm_take_deferred_keep(this.stream.raw(), &mut part);
                        this.prefill_res_pending = Some(if ks > 1 && !part.is_null() {
                            (ks, part as usize)
                        } else {
                            (0, po as usize)
                        });
                    } else if add_f32_after_gemm(&this.stream, ph, po, n_new * d_model).is_err() {
                        return false;
                    }
                }
                // FFN GEMM time (gate/up/down; the tiny silu/add are lumped in). Counts
                // toward both the FFN-specific slice and the whole-GEMM slice.
                if let Some(t) = g_ffn {
                    unsafe { rsl_cuda_stream_sync(this.stream.raw()) };
                    let e = t.elapsed().as_nanos() as u64;
                    ps.ffn_ns += e;
                    ps.gemm_ns += e;
                }
            }
            // 8c. Or a MoE layer's routed + shared experts, added into `hidden`.
            if let Some(m) = moe {
                let g_ffn = prof.then(std::time::Instant::now);
                if !unsafe { this.moe_ffn_prefill_resident(m, phn2, ph, n_new, d_model, true) } {
                    return false;
                }
                if let Some(t) = g_ffn {
                    unsafe { rsl_cuda_stream_sync(this.stream.raw()) };
                    let e = t.elapsed().as_nanos() as u64;
                    ps.ffn_ns += e;
                    ps.gemm_ns += e;
                }
            }
            if prof {
                unsafe { rsl_cuda_stream_sync(this.stream.raw()) };
                ps.pb[1] += ps.tmark.elapsed().as_nanos() as u64; // compute (post-attn: o + FFN)
                ps.tmark = std::time::Instant::now();
            }
            true
        };
        let mut ps = PfProf {
            pb,
            tmark,
            gemm_ns,
            ffn_ns,
        };
        // A dense layer queued without per-launch syncs (and no AirLLM window, whose
        // evictions would dangle a captured weight) can run as a graph. The key covers
        // every input the kernels bake: buffers, weights, shapes, the dispatch flags, the
        // residual add left pending, and the allocator / dispatch generations.
        let gkey = (prefill_layer_graph_enabled()
            && self.prefill_graph_on
            && !prof
            && nosync.is_some()
            && moe.is_none()
            && dense_ffn.is_some()
            && self.stream_window_layers == 0)
            .then(|| {
                let bp = |b: &Option<RawDevBuf>| b.as_ref().map_or(0, |b| b.ptr as u64);
                let mut v: Vec<u64> = vec![
                    layer_idx as u64,
                    n_layers as u64,
                    n_new as u64,
                    kv_len_base as u64,
                    max_ctx as u64,
                    d_model as u64,
                    n_heads as u64,
                    n_kv_heads as u64,
                    head_dim as u64,
                    d_ff as u64,
                    rms_eps.to_bits() as u64,
                    window as i64 as u64,
                    softcap.to_bits() as u64,
                    download_hidden as u64,
                    si as u64,
                    helem as u64,
                    nid,
                    q_norm.is_some() as u64 | (k_norm.is_some() as u64) << 1,
                    bp(&self.prefill_act),
                    bp(&self.prefill_norms),
                    bp(&self.prefill_kv_stage[si]),
                    bp(&self.attn_k_mirror[layer_idx]),
                    bp(&self.attn_v_mirror[layer_idx]),
                    self.weights_epoch,
                    [
                        self.kv_mirror_f16,
                        self.prefill_flash_tc,
                        self.prefill_q8_0_w8a8_tc,
                        self.prefill_q8_0_f32,
                        self.prefill_q4_k_w8a8_tc,
                        self.prefill_q4_k_f32,
                        self.prefill_q6_k_via_q8_0,
                        self.prefill_q5_0_f32,
                        self.prefill_q5_k_w8a8_tc,
                        self.prefill_raw_w8a8,
                        prefill_res_fold_enabled(),
                        self.rope_il,
                    ]
                    .iter()
                    .enumerate()
                    .fold(0u64, |m, (i, &f)| m | (f as u64) << i),
                    self.prefill_res_pending
                        .map_or(u64::MAX, |(ks, _)| ks as u64),
                    self.prefill_res_pending.map_or(0, |(_, p)| p as u64),
                    unsafe { rsl_cuda_free_gen() },
                    unsafe { rsl_cuda_cfg_epoch() },
                ];
                let ffn = dense_ffn.map(|(g, u, d, _)| [g, u, d]);
                for t in [wq, wk, wv, wo].iter().chain(ffn.iter().flatten()) {
                    v.extend([
                        t.0 as u64,
                        t.1 as u64,
                        t.2.as_ptr() as u64,
                        t.2.len() as u64,
                    ]);
                }
                if let Some((bq, bk, bv)) = qkv_bias {
                    v.extend([bq.as_ptr() as u64, bk.as_ptr() as u64, bv.as_ptr() as u64]);
                }
                fnv_words(&v)
            });
        // Two graphs a layer, split where the eager block starts its K/V drain: the drain's
        // event has to follow the staging kernels, not the whole layer — recorded after one
        // graph of the layer, the drain lost its overlap with attention + FFN and the next
        // layer's join waited for all of it (Qwen3-4B pp512 73 -> 89 ms).
        let graphed_a = match gkey {
            Some(key) => unsafe {
                self.prefill_layer_graph_run(2 * layer_idx, 2 * n_layers, key, &mut |this| {
                    issue_a(this, &mut ps)
                })
            },
            None => None,
        };
        match graphed_a {
            Some(false) => return false,
            Some(true) => {}
            None => {
                if !issue_a(self, &mut ps) {
                    return false;
                }
            }
        }
        let Some((drain_async, drain_evented)) = start_drain(self) else {
            return false;
        };
        if lazy {
            let vb = self.attn_valid_len[layer_idx];
            self.lazy_mark(
                layer_idx,
                &k_cache,
                &v_cache,
                n_kv_heads,
                head_dim,
                max_ctx,
                kv_len_base,
                vb,
            );
        }
        if (self.attn_valid_len[layer_idx] as usize) < kv_len_base + n_new {
            self.attn_valid_len[layer_idx] = (kv_len_base + n_new) as u32;
        }
        // Part B's key: the layer's, plus what part A left behind (the pending residual
        // add, any allocator / dispatch change since the key was taken).
        let gkey_b = gkey.map(|key| {
            fnv_words(&[
                key,
                0xB,
                self.prefill_res_pending
                    .map_or(u64::MAX, |(ks, _)| ks as u64),
                self.prefill_res_pending.map_or(0, |(_, p)| p as u64),
                unsafe { rsl_cuda_free_gen() },
                unsafe { rsl_cuda_cfg_epoch() },
            ])
        });
        let graphed_b = match gkey_b {
            Some(key) => unsafe {
                self.prefill_layer_graph_run(2 * layer_idx + 1, 2 * n_layers, key, &mut |this| {
                    issue_b(this, &mut ps)
                })
            },
            None => None,
        };
        match graphed_b {
            Some(false) => return false,
            Some(true) => {}
            None => {
                if !issue_b(self, &mut ps) {
                    return false;
                }
            }
        }
        pb = ps.pb;
        tmark = ps.tmark;
        gemm_ns = ps.gemm_ns;
        ffn_ns = ps.ffn_ns;
        // 9. K/V host-cache drain: join the helper started in 5b, or (small chunk /
        //    no helper) copy in-line: one strided 2-D D2H per K/V from the head-major
        //    staging (rows = heads, pitch n_new) straight into the host cache columns
        //    [kv_len_base, +n_new) (pitch max_ctx) - no host re-scatter. Then the
        //    updated hidden (unless it stays resident for the next layer); h_norm2
        //    is downloaded only when the FFN runs on the HOST.
        {
            // Deferred-sync scope: everything queued above must have run (and any
            // execution fault surfaced) before the host reads below. An evented drain
            // with the hidden state staying on the device reads nothing of the main
            // stream here — the join below waits for the side-stream copy, which the
            // event ordered behind the staging kernels — so the rest of the layer
            // stays queued while the host starts on the next one (a fault surfaces at
            // the next sync: the following layer's, or the hidden download's).
            let host_reads_main = download_hidden || host_ffn;
            // (A lazy block reads nothing back either: no drain at all.)
            if nosync.is_some()
                && !((lazy || (drain_evented && drain_async)) && !host_reads_main)
                && !stream_sync(&self.stream)
            {
                return false;
            }
            if lazy {
                // The rows stay in the mirror (`attn_lazy`).
            } else if drain_async {
                // Left running (the next block's submit, a re-seed of these slabs, or
                // the caller's join_decode_drain ends it), or joined here when deferral
                // is off — and for packed slabs: the job encodes through the slab's
                // codec, which the caller's `HostKv` owns for this call only (plain
                // slabs are addresses into the cache's own storage).
                if (host_coded || !prefill_kv_drain_defer()) && !self.join_prefill_drain() {
                    return false;
                }
            } else if host_coded {
                // Packed slabs, in-line: bring the f16 staging back whole, encode.
                let st = self.prefill_kv_stage[si].as_ref().unwrap();
                let mut stage = vec![0u16; 2 * n_new * d_kv];
                let sb: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(stage.as_mut_ptr() as *mut u8, stage.len() * 2)
                };
                if !st.download_at(0, sb) {
                    return false;
                }
                let (ks, vs) = sb.split_at(n_new * d_kv * 2);
                for h in 0..n_kv_heads {
                    let at = (h * max_ctx + kv_len_base) * head_dim;
                    k_cache.store_from_device(at, &ks[h * kv_row..(h + 1) * kv_row], true);
                    v_cache.store_from_device(at, &vs[h * kv_row..(h + 1) * kv_row], true);
                }
            } else {
                let st = self.prefill_kv_stage[si].as_ref().unwrap();
                let kb = k_cache.bytes_mut();
                let vb = v_cache.bytes_mut();
                if !st.download_2d_at_async(0, kv_row, kb, kv_col0, kv_pitch, kv_row, n_kv_heads)
                    || !st.download_2d_at_async(
                        n_new * d_kv * helem,
                        kv_row,
                        vb,
                        kv_col0,
                        kv_pitch,
                        kv_row,
                        n_kv_heads,
                    )
                    || !stream_sync(&self.stream)
                {
                    return false;
                }
            }
            let a = self.prefill_act.as_ref().unwrap();
            if download_hidden {
                let hb: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(
                        hidden.as_mut_ptr() as *mut u8,
                        n_new * d_model * 4,
                    )
                };
                if !a.download_at(o_hidden * 4, hb) {
                    return false;
                }
            }
            if host_ffn {
                let h2b: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(
                        h_norm2.as_mut_ptr() as *mut u8,
                        n_new * d_model * 4,
                    )
                };
                if !a.download_at(o_hn2 * 4, h2b) {
                    return false;
                }
            }
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
            pb[3] += tmark.elapsed().as_nanos() as u64; // D2H (K/V + hidden)
            phase_prof::add_prefill_block(pb[0], pb[1], pb[2], pb[3], gemm_ns, ffn_ns);
        }
        consume_error_count() == 0
    }

    /// T-prefill-graph: WHOLE-PREFILL-STEP CUDA graph — the batched (n_new>1) twin
    /// of [`Self::decode_step_graph_f32`]. Captures EVERY dense layer's batched
    /// attention+FFN prefill chain into ONE `cudaGraph` and replays it with ONE
    /// launch + ONE `stream_sync` for the whole chunk, vs the eager prefill block's
    /// one launch + a SYNCHRONOUS per-layer K/V D2H drain PER layer + a per-layer
    /// norm re-upload. The captured kernels are IDENTICAL to the eager
    /// [`Self::prefill_attn_block_f32`] (via [`Self::issue_prefill_layer_chain`]), so
    /// correctness tracks that block (graded by `doctor --cuda-parity
    /// prefill:step_cuda_graph`); this only changes HOW the ops are submitted.
    ///
    /// `hidden` is `[n_new * d_model]` (in: the chunk's embeds; out: the post-stack
    /// residual stream, drained to host after the launch). `k_caches`/`v_caches` are
    /// the per-layer host head-major KV slabs; this fn drains all n_new new columns
    /// of each layer FROM ITS DEVICE MIRROR (one strided 2-D async copy per layer per
    /// K/V after the single sync), so the caller's per-layer host scatter is skipped.
    ///
    /// ENGAGE RULES (fail-closed `false` → caller runs the eager prefill block): f32
    /// mirror only (no f16 / streaming); `kv_len_base == 0` ONLY (the scatter/flash
    /// launch args bake it, so a captured graph is valid for the first chunk — later
    /// chunks keep the eager path); every layer dense with uniform d_ff + matching
    /// norm shapes. The exec is cached + keyed on `(n_layers, n_new, d_ff, q_norm,
    /// k_norm)`; a same-key call REPLAYS it (only the per-call hidden H2D differs), a
    /// mismatch RE-captures. FAIL-SOFT: any capture/launch/sync error destroys the
    /// partial graph, drains the latch, and returns `false` with host buffers
    /// untouched and the mirror `valid_len` un-advanced, so the caller re-runs the
    /// proven eager block with no corruption.
    ///
    /// # Safety
    /// Weight/norm slices in `layers` outlive the call; `hidden` and the KV caches
    /// are sized to the dims; the cache owns the stream + mirrors.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prefill_step_graph_f32(
        &mut self,
        layers: &[StepLayer],
        hidden: &mut [f32],
        k_caches: &mut [HostKv<'_>],
        v_caches: &mut [HostKv<'_>],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_model: usize,
        kv_len_base: usize,
        n_new: usize,
        max_ctx: usize,
        rms_eps: f32,
    ) -> bool {
        // W4A8 self-syncs ⇒ uncapturable; force the bit-exact f32 batched matvec for
        // the whole step (same invariant as the decode step graph).
        self.q4k_w4a8 = false;
        // F32-mirror ONLY + no AirLLM streaming (a bounded window evicts weights
        // between calls, dangling the captured weight pointers). Both fail-closed.
        if self.kv_mirror_f16 || self.stream_window_layers > 0 {
            return false;
        }
        // Engage ONLY at the first chunk: the scatter/flash launch args bake
        // kv_len_base, so a captured graph is valid for base 0 (empty-mirror start,
        // no history seed). Later chunks keep the eager prefill block.
        if kv_len_base != 0 {
            return false;
        }
        let n_layers = layers.len();
        let d_q = n_heads * head_dim;
        let d_kv = n_kv_heads * head_dim;
        if n_layers == 0
            || n_new == 0
            || hidden.len() != n_new * d_model
            || head_dim % 2 != 0
            || n_kv_heads == 0
            || n_heads % n_kv_heads != 0
            || kv_len_base + n_new > max_ctx
            || k_caches.len() != n_layers
            || v_caches.len() != n_layers
            // This graph copies its K/V straight into f32 host slabs.
            || k_caches.iter().chain(v_caches.iter()).any(|c| !c.is_f32())
        {
            return false;
        }
        // Every layer must be dense with a uniform d_ff + matching norm shapes.
        let Some((_, _, _, d_ff)) = layers[0].dense_ffn else {
            return false;
        };
        for l in layers {
            if l.dense_ffn.map(|f| f.3) != Some(d_ff)
                || l.attn_norm.len() != d_model
                || l.post_norm.len() != d_model
                || l.inv_freq.len() != head_dim / 2
                // The batched prefill chain has no bias add.
                || l.qkv_bias.is_some()
            {
                return false;
            }
        }
        // Mirror ctx: rebuild mirrors + BOTH exec caches on a shape change.
        let mctx = (
            n_layers as u32,
            d_kv as u32,
            max_ctx as u32,
            self.kv_mirror_f16 as u32 | (self.kv_mirror_q8 as u32) << 1,
        );
        if self.attn_mirror_ctx != mctx {
            self.rebuild_attn_mirrors(mctx, n_layers);
            self.attn_graph_exec = (0..n_layers).map(|_| None).collect();
            self.step_graph_exec = None;
            self.step_graph_key = None;
            self.prefill_step_graph_exec = None;
            self.prefill_step_graph_key = None;
        }
        if self.attn_valid_len.len() != n_layers {
            self.attn_valid_len = vec![0; n_layers];
        }

        // Slab sizing: ONE activation slab (×n_new, shared across layers — offset-0
        // hidden carries the residual stream) + an N-LAYER norm slab (each layer's
        // norms resident before capture) + a per-layer F32 KV mirror.
        let act_bytes = (4 * d_model + 2 * d_q + 2 * d_kv + 3 * d_ff) * n_new * 4;
        let norm_floats = 2 * d_model + 2 * head_dim + head_dim / 2;
        let mir_bytes = d_kv * max_ctx * 4;
        if !Self::ensure_scratch(&mut self.prefill_act, &self.stream, act_bytes)
            || !Self::ensure_scratch(
                &mut self.attn_norms,
                &self.stream,
                norm_floats * n_layers * 4,
            )
        {
            return false;
        }
        for i in 0..n_layers {
            if !Self::ensure_scratch(&mut self.attn_k_mirror[i], &self.stream, mir_bytes)
                || !Self::ensure_scratch(&mut self.attn_v_mirror[i], &self.stream, mir_bytes)
            {
                return false;
            }
        }

        let fb = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        };
        // Weight pre-warm (BEFORE any capture): all 7 weights for every layer. A
        // cached weight is a cheap no-op (so ~free on the fast path); never captured.
        // Its result identifies the DEVICE weight buffers the graph bakes.
        let Some(weights_id) = self.step_weights_id(layers) else {
            return false;
        };
        // Persistence key: the topology the captured graph bakes + the device weight
        // buffers it points at (+ the RoPE layout, a kernel argument of its q / k nodes).
        // kv_len_base is always 0 here (engage precondition), so it is not keyed.
        let key = (
            n_layers,
            n_new,
            d_ff,
            layers[0].q_norm.is_some(),
            layers[0].k_norm.is_some(),
            (weights_id ^ (self.rope_il as u64) << 1).wrapping_mul(0x0000_0100_0000_01b3),
        );
        let fast =
            self.prefill_step_graph_exec.is_some() && self.prefill_step_graph_key == Some(key);
        // Norm-slab offsets (within each layer's `norm_floats` block).
        let (no_attn, no_post, no_qn, no_kn, no_if) = (
            0,
            d_model,
            2 * d_model,
            2 * d_model + head_dim,
            2 * d_model + 2 * head_dim,
        );
        // Activation-slab offsets (each region is n_new rows wide).
        let o_hidden = 0;
        // H2D hidden (BOTH paths — it changes every call) into the shared slab; an add left
        // pending for the old residual is moot.
        self.prefill_res_pending = None;
        if !self
            .prefill_act
            .as_mut()
            .unwrap()
            .upload_at_async(o_hidden * 4, fb(hidden))
        {
            return false;
        }
        // Layer norms are CALL-INVARIANT: upload them only on the CAPTURE path (first
        // call / key change); on the fast path they persist in the slab.
        let upload_norms = !fast || !self.step_norms_resident;
        if upload_norms {
            let nrm = self.attn_norms.as_mut().unwrap();
            for (i, l) in layers.iter().enumerate() {
                let base = i * norm_floats;
                if !nrm.upload_at_async((base + no_attn) * 4, fb(l.attn_norm))
                    || !nrm.upload_at_async((base + no_post) * 4, fb(l.post_norm))
                    || !nrm.upload_at_async((base + no_if) * 4, fb(l.inv_freq))
                {
                    return false;
                }
                if let Some(w) = l.q_norm {
                    if !nrm.upload_at_async((base + no_qn) * 4, fb(w)) {
                        return false;
                    }
                }
                if let Some(w) = l.k_norm {
                    if !nrm.upload_at_async((base + no_kn) * 4, fb(w)) {
                        return false;
                    }
                }
            }
        }

        if upload_norms {
            self.step_norms_resident = true;
        }
        if fast {
            // FAST PATH: replay the persistent exec. The async hidden upload above is
            // ordered BEFORE the launch on self.stream, so NO pre-launch sync is
            // needed, and there is NO re-capture / exec_update.
            let e = self.prefill_step_graph_exec.as_ref().unwrap();
            if !unsafe { graph_launch(e, &self.stream) } {
                return false;
            }
        } else {
            // CAPTURE PATH: the pre-capture uploads must complete before capture, then
            // capture the whole-prefill-step chain ONCE, instantiate, cache it + key.
            if !stream_sync(&self.stream) {
                return false;
            }
            // Shared activation-slab offsets (×n_new).
            let (o_hnorm, o_q, o_k, o_v, o_attn, o_o, o_hn2) = (
                n_new * d_model,
                2 * n_new * d_model,
                n_new * (2 * d_model + d_q),
                n_new * (2 * d_model + d_q + d_kv),
                n_new * (2 * d_model + d_q + 2 * d_kv),
                n_new * (2 * d_model + 2 * d_q + 2 * d_kv),
                n_new * (3 * d_model + 2 * d_q + 2 * d_kv),
            );
            let ffn_base = n_new * (4 * d_model + 2 * d_q + 2 * d_kv);
            let (o_gate, o_up, o_act) = (
                ffn_base,
                ffn_base + n_new * d_ff,
                ffn_base + 2 * n_new * d_ff,
            );
            let (ph, phn, pq, pk, pv, pat, po, phn2, p_gate, p_up, p_act) = {
                let a = self.prefill_act.as_ref().unwrap();
                (
                    a.f32_ptr_at(o_hidden),
                    a.f32_ptr_at(o_hnorm),
                    a.f32_ptr_at(o_q),
                    a.f32_ptr_at(o_k),
                    a.f32_ptr_at(o_v),
                    a.f32_ptr_at(o_attn),
                    a.f32_ptr_at(o_o),
                    a.f32_ptr_at(o_hn2),
                    a.f32_ptr_at(o_gate),
                    a.f32_ptr_at(o_up),
                    a.f32_ptr_at(o_act),
                )
            };
            type LayerPtrs = (
                *mut f32,
                *mut f32,
                *mut f32,
                *mut f32,
                *mut f32,
                *mut f32,
                *mut f32,
            );
            let layer_ptrs: Vec<LayerPtrs> = (0..n_layers)
                .map(|i| {
                    let base = i * norm_floats;
                    let n = self.attn_norms.as_ref().unwrap();
                    (
                        n.f32_ptr_at(base + no_attn),
                        n.f32_ptr_at(base + no_post),
                        n.f32_ptr_at(base + no_qn),
                        n.f32_ptr_at(base + no_kn),
                        n.f32_ptr_at(base + no_if),
                        self.attn_k_mirror[i].as_ref().unwrap().ptr as *mut f32,
                        self.attn_v_mirror[i].as_ref().unwrap().ptr as *mut f32,
                    )
                })
                .collect();

            // WARM-UP PASS (eager, NOT captured): issue the whole-step chain once so
            // every LAZY device allocation the active GEMM / flash path makes on a
            // cold cache — the int8-activation scratch (`rsl_q4k_ensure_scratch`
            // cudaMalloc, grown to this n_new's size) and the per-weight int4 repack
            // (`q8_0_repack_kernel`'s cudaMalloc, cached by weight ptr) — happens
            // HERE, outside capture. A `cudaMalloc` inside a capture region is illegal
            // and would invalidate the graph; after this pass + sync those caches are
            // warm, so the captured pass issues only pure kernels (the quant kernel +
            // the TC/f32 GEMM find the scratch big enough and the repack cached). The
            // warm-up overwrites slab offset-0 `hidden` with the residual, so re-upload
            // the embeds before capture. Paid once per key (rare — only on a change).
            {
                let mut warm_ok = true;
                for (i, l) in layers.iter().enumerate() {
                    let (pan, ppn, pqn, pkn, pif, km_base, vm_base) = layer_ptrs[i];
                    warm_ok = warm_ok
                        && unsafe {
                            self.issue_prefill_layer_chain(
                                ph,
                                phn,
                                pq,
                                pk,
                                pv,
                                pat,
                                po,
                                phn2,
                                p_gate,
                                p_up,
                                p_act,
                                pan,
                                ppn,
                                pqn,
                                pkn,
                                pif,
                                km_base,
                                vm_base,
                                l.wq,
                                l.wk,
                                l.wv,
                                l.wo,
                                l.dense_ffn,
                                l.q_norm.is_some(),
                                l.k_norm.is_some(),
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                d_model,
                                d_q,
                                d_kv,
                                d_ff,
                                kv_len_base,
                                n_new,
                                max_ctx,
                                l.window,
                                l.softcap,
                                rms_eps,
                            )
                        };
                }
                if !warm_ok || !stream_sync(&self.stream) || consume_error_count() != 0 {
                    return false;
                }
                // Re-upload the embeds the warm-up clobbered (norms persist in-slab).
                if !self
                    .prefill_act
                    .as_mut()
                    .unwrap()
                    .upload_at_async(o_hidden * 4, fb(hidden))
                    || !stream_sync(&self.stream)
                {
                    return false;
                }
            }

            // ================= BEGIN CAPTURE (one for the whole prefill step) =======
            if !graph_begin_capture(&self.stream) {
                return false;
            }
            let mut chain_ok = true;
            for (i, l) in layers.iter().enumerate() {
                let (pan, ppn, pqn, pkn, pif, km_base, vm_base) = layer_ptrs[i];
                chain_ok = chain_ok
                    && unsafe {
                        self.issue_prefill_layer_chain(
                            ph,
                            phn,
                            pq,
                            pk,
                            pv,
                            pat,
                            po,
                            phn2,
                            p_gate,
                            p_up,
                            p_act,
                            pan,
                            ppn,
                            pqn,
                            pkn,
                            pif,
                            km_base,
                            vm_base,
                            l.wq,
                            l.wk,
                            l.wv,
                            l.wo,
                            l.dense_ffn,
                            l.q_norm.is_some(),
                            l.k_norm.is_some(),
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            d_model,
                            d_q,
                            d_kv,
                            d_ff,
                            kv_len_base,
                            n_new,
                            max_ctx,
                            l.window,
                            l.softcap,
                            rms_eps,
                        )
                    };
            }
            // ================= END CAPTURE (always) =================================
            let graph = graph_end_capture(&self.stream);
            let Some(graph) = graph else {
                return false;
            };
            if !chain_ok {
                unsafe { graph_destroy(graph) };
                return false;
            }
            self.prefill_step_graph_exec = None;
            self.prefill_step_graph_key = None;
            match unsafe { graph_instantiate(graph) } {
                Some(e) => self.prefill_step_graph_exec = Some(e),
                None => {
                    unsafe { graph_destroy(graph) };
                    return false;
                }
            }
            unsafe { graph_destroy(graph) };
            self.prefill_step_graph_key = Some(key);
            let e = self.prefill_step_graph_exec.as_ref().unwrap();
            if !unsafe { graph_launch(e, &self.stream) } {
                return false;
            }
        }
        if !stream_sync(&self.stream) {
            return false;
        }
        if consume_error_count() != 0 {
            return false;
        }

        // Each layer's mirror now holds this chunk's K/V in [0, n_new).
        for i in 0..n_layers {
            self.attn_valid_len[i] = (kv_len_base + n_new) as u32;
        }
        // DEFERRED D2H (after the single sync): each layer's n_new new K/V columns,
        // drained FROM ITS MIRROR into the host head-major KV cache. The mirror and
        // the host cache share the layout ([h*max_ctx + col]*head_dim), and columns
        // [0,n_new) for a head are CONTIGUOUS, so ONE strided 2-D copy per layer per
        // K/V (n_kv_heads rows of n_new*head_dim*4 bytes, head-strided) coalesces what
        // the eager block did as n_new synchronous per-layer downloads.
        let row_bytes = n_new * head_dim * 4; // columns [0,n_new) for one head
        let head_pitch = max_ctx * head_dim * 4; // byte stride between heads
        for i in 0..n_layers {
            // (f32 host slabs here: f16 hosts were declined at entry.)
            let kb = k_caches[i].bytes_mut();
            let vb = v_caches[i].bytes_mut();
            let km_ok = self.attn_k_mirror[i]
                .as_ref()
                .unwrap()
                .download_2d_at_async(0, head_pitch, kb, 0, head_pitch, row_bytes, n_kv_heads);
            let vm_ok = self.attn_v_mirror[i]
                .as_ref()
                .unwrap()
                .download_2d_at_async(0, head_pitch, vb, 0, head_pitch, row_bytes, n_kv_heads);
            if !km_ok || !vm_ok {
                return false;
            }
        }
        // The post-stack hidden (all n_new rows) back to host for the final norm / LM head.
        {
            let a = self.prefill_act.as_ref().unwrap();
            let hb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(hidden.as_mut_ptr() as *mut u8, n_new * d_model * 4)
            };
            if !a.download_at_async(0, hb) {
                return false;
            }
        }
        // The deferred async drains complete before the host reads them.
        stream_sync(&self.stream) && consume_error_count() == 0
    }

    /// CUDA-graph-captured twin of [`Self::decode_attn_block_f32`] (Feature 1b).
    /// Runs the IDENTICAL device chain + math, but captures the whole chain into
    /// a `cudaGraph` and replays it as ONE launch, collapsing the per-op CPU
    /// launch/sync cost the eager block pays for every kernel. The result is the
    /// same (same kernels, same inputs) — this only changes HOW the ops are
    /// submitted, so correctness tracks the eager block (verdict-gated by the
    /// caller; graded by `doctor --cuda-parity attn:dev_resident_block_cuda_graph`).
    ///
    /// Capture rules handled here (a sync / a synchronous memcpy inside a capture
    /// region is illegal): the hidden/norm H2D uploads + the weight pre-warm run
    /// EAGER *before* `begin_capture`; the post-RoPE K/V write into the device KV
    /// mirror is an async device→device copy issued INSIDE the capture; and the
    /// post-RoPE K/V + hidden/h_norm2 device→host copies (for the host KV cache /
    /// the FFN input) are DEFERRED to AFTER the single post-launch stream sync.
    /// Per-layer the executable graph is instantiated once then patched in place
    /// (`exec_update`) with the grown kv_len/pos each step; a topology change
    /// re-instantiates.
    ///
    /// FAIL-SOFT: ANY failure at any step (capture begin/end, a kernel launch, an
    /// instantiate/update, the launch or sync) ends the capture, destroys the
    /// partial graph, drains the error latch, and returns `false` — leaving the
    /// host buffers (`hidden`/`h_norm2`/`k_row_out`/`v_row_out`) UNTOUCHED and the
    /// mirror `valid_len` un-advanced, so the caller re-runs the proven eager
    /// block (which re-does the mirror write at `pos`) with no corruption.
    ///
    /// # Safety
    /// Same contract as [`Self::decode_attn_block_f32`]: weight byte-slices live
    /// for the call, host buffers are sized to the dims, and the cache owns the
    /// stream + mirrors.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_attn_block_f32_graph(
        &mut self,
        wq: (CudaPackedKind, usize, &[u8]),
        wk: (CudaPackedKind, usize, &[u8]),
        wv: (CudaPackedKind, usize, &[u8]),
        wo: (CudaPackedKind, usize, &[u8]),
        attn_norm: &[f32],
        post_norm: &[f32],
        q_norm: Option<&[f32]>,
        k_norm: Option<&[f32]>,
        // The layer's q / k / v biases (Qwen1.5 / 2 / 2.5), all three or none: added to
        // the projections before the head norms and RoPE, as on the host.
        qkv_bias: Option<(&[f32], &[f32], &[f32])>,
        inv_freq: &[f32],
        hidden: &mut [f32],
        h_norm2: &mut [f32],
        k_row_out: &mut [f32],
        v_row_out: &mut [f32],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_model: usize,
        pos: usize,
        max_ctx: usize,
        n_layers: usize,
        layer_idx: usize,
        rms_eps: f32,
        // Per-layer SWA window (0 = full) + Gemma2 attention-logit soft-cap
        // (0 = off); threaded into the captured flash-decode. Passthrough at 0.
        window: i32,
        softcap: f32,
        dense_ffn: Option<(
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            usize,
        )>,
        upload_hidden: bool,
        download_hidden: bool,
    ) -> bool {
        let ok = unsafe {
            self.decode_attn_block_f32_graph_impl(
                wq,
                wk,
                wv,
                wo,
                attn_norm,
                post_norm,
                q_norm,
                k_norm,
                qkv_bias,
                inv_freq,
                hidden,
                h_norm2,
                k_row_out,
                v_row_out,
                n_heads,
                n_kv_heads,
                head_dim,
                d_model,
                pos,
                max_ctx,
                n_layers,
                layer_idx,
                rms_eps,
                window,
                softcap,
                dense_ffn,
                upload_hidden,
                download_hidden,
            )
        };
        if !ok {
            // Drain any latched capture/launch error so the caller's eager
            // fallback (same stream) starts from a clean latch — otherwise its
            // first `consume_error_count` would see this failure and decline too.
            let _ = consume_error_count();
        }
        ok
    }

    /// Inner body of [`Self::decode_attn_block_f32_graph`]; returns `false` on any
    /// failure (the public wrapper then drains the error latch). Kept separate so
    /// the drain happens on every failure path without duplicating it.
    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_attn_block_f32_graph_impl(
        &mut self,
        wq: (CudaPackedKind, usize, &[u8]),
        wk: (CudaPackedKind, usize, &[u8]),
        wv: (CudaPackedKind, usize, &[u8]),
        wo: (CudaPackedKind, usize, &[u8]),
        attn_norm: &[f32],
        post_norm: &[f32],
        q_norm: Option<&[f32]>,
        k_norm: Option<&[f32]>,
        // The layer's q / k / v biases (Qwen1.5 / 2 / 2.5), all three or none: added to
        // the projections before the head norms and RoPE, as on the host.
        qkv_bias: Option<(&[f32], &[f32], &[f32])>,
        inv_freq: &[f32],
        hidden: &mut [f32],
        h_norm2: &mut [f32],
        k_row_out: &mut [f32],
        v_row_out: &mut [f32],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_model: usize,
        pos: usize,
        max_ctx: usize,
        n_layers: usize,
        layer_idx: usize,
        rms_eps: f32,
        // Per-layer SWA window (0 = full) + Gemma2 soft-cap (0 = off); see the
        // eager block. Passthrough no-ops at 0.
        window: i32,
        softcap: f32,
        dense_ffn: Option<(
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            usize,
        )>,
        upload_hidden: bool,
        download_hidden: bool,
    ) -> bool {
        // W4A8 per the pushed verdict (or the A/B override). Capturable: its int8
        // scratch is pre-sized below, before capture.
        self.q4k_w4a8 = q4k_w4a8_override().unwrap_or(self.q4k_w4a8_allowed);
        let d_q = n_heads * head_dim;
        let d_kv = n_kv_heads * head_dim;
        let d_ff = dense_ffn.as_ref().map(|f| f.3).unwrap_or(0);
        // Shape validation — identical to the eager block.
        if hidden.len() != d_model
            || h_norm2.len() != d_model
            || k_row_out.len() != d_kv
            || v_row_out.len() != d_kv
            || attn_norm.len() != d_model
            || post_norm.len() != d_model
            || inv_freq.len() != head_dim / 2
            || head_dim % 2 != 0
            || layer_idx >= n_layers
            || pos >= max_ctx
            || n_kv_heads == 0
            || n_heads % n_kv_heads != 0
            || qkv_bias
                .is_some_and(|(bq, bk, bv)| bq.len() != d_q || bk.len() != d_kv || bv.len() != d_kv)
        {
            return false;
        }
        // Per-layer F32 KV mirror on this stream; rebuilt on a shape change. On a
        // shape change ALSO drop every cached graph exec (its nodes reference the
        // old-shape mirror/slab pointers, and a different n_kv_heads changes the
        // mirror-scatter topology → an exec_update would fail anyway).
        let mctx = (
            n_layers as u32,
            d_kv as u32,
            max_ctx as u32,
            self.kv_mirror_f16 as u32 | (self.kv_mirror_q8 as u32) << 1,
        );
        if self.attn_mirror_ctx != mctx {
            self.rebuild_attn_mirrors(mctx, n_layers);
            self.attn_graph_exec = (0..n_layers).map(|_| None).collect();
        }
        // First use (or a layer-count change not caught above): size the exec Vec.
        if self.attn_graph_exec.len() != n_layers {
            self.attn_graph_exec = (0..n_layers).map(|_| None).collect();
        }
        let valid = self.attn_valid_len[layer_idx];
        if pos as u32 > valid {
            return false; // mirror gap: caller seeds the prefill history / falls back
        }
        // OOM fix for the DEFAULT (per-layer) decode path: the prefill-GEMM int8 repack
        // caches (`q4k_repack` / `q6k_q80_pack`) are a ~GB duplicate of the weights that
        // DECODE NEVER USES (decode runs the per-row packed matvec, not the batched
        // GEMM). Built during prefill, they otherwise leave no room for this path's
        // N-layer KV mirrors at large ctx on a VRAM-tight card — the 4B-on-8GB decode
        // OOM. On the FIRST mirror alloc of the decode phase (layer 0, not yet resident),
        // reclaim them ONCE if free VRAM can't hold all N layers' mirrors + a margin;
        // they rebuild on the next prefill (a ~one-time per-prompt re-repack). Checked
        // once per token (layer 0); the reset is idempotent (no-op once the repacks are
        // gone), so after the first reclaim subsequent tokens free enough and skip it.
        // Fail-open if the free-VRAM query is unavailable.
        if layer_idx == 0 {
            let mir_total = 2u64
                * n_layers as u64
                * (if self.kv_mirror_q8 { n_kv_heads * max_ctx * (head_dim + 4) } else { d_kv * max_ctx * if self.kv_mirror_f16 { 2 } else { 4 } }) as u64;
            let need = mir_total + 512 * 1024 * 1024;
            if device_free_bytes(self.stream.device()).map_or(false, |f| f < need) {
                self.stream.q8_0_repack_reset();
            }
        }
        let act_bytes = (4 * d_model + 2 * d_q + 2 * d_kv + 3 * d_ff) * 4;
        // attn_norm|post_norm|q_norm|k_norm|inv_freq, then the q|k|v biases (when the
        // layer has them) — one run matching q|k|v in the act slab, so one add.
        let no_bias = 2 * d_model + 2 * head_dim + head_dim / 2;
        let bias_floats = if qkv_bias.is_some() {
            d_q + 2 * d_kv
        } else {
            0
        };
        let norm_bytes = (no_bias + bias_floats) * 4;
        let mir_bytes = if self.kv_mirror_q8 {
            // Q8_0 packs codes [n_kv_heads, max_ctx, head_dim] i8 + one f32 scale
            // per (head, position): (head_dim + 4) bytes a row — the f16/f32
            // per-element sizes below do not describe it.
            n_kv_heads * max_ctx * (head_dim + 4)
        } else {
            d_kv * max_ctx * if self.kv_mirror_f16 { 2 } else { 4 }
        };
        if !Self::ensure_scratch(&mut self.attn_act, &self.stream, act_bytes)
            || !Self::ensure_scratch(&mut self.attn_norms, &self.stream, norm_bytes)
            || !Self::ensure_scratch(&mut self.attn_k_mirror[layer_idx], &self.stream, mir_bytes)
            || !Self::ensure_scratch(&mut self.attn_v_mirror[layer_idx], &self.stream, mir_bytes)
        {
            return false;
        }
        // Activation-slab f32 offsets (same as the eager block).
        let (o_hidden, o_hnorm, o_q, o_k, o_v, o_attn, o_o, o_hn2) = (
            0,
            d_model,
            2 * d_model,
            2 * d_model + d_q,
            2 * d_model + d_q + d_kv,
            2 * d_model + d_q + 2 * d_kv,
            2 * d_model + 2 * d_q + 2 * d_kv,
            3 * d_model + 2 * d_q + 2 * d_kv,
        );
        let ffn_base = 4 * d_model + 2 * d_q + 2 * d_kv;
        let (o_gate, o_up, o_act) = (ffn_base, ffn_base + d_ff, ffn_base + 2 * d_ff);
        let (no_attn, no_post, no_qn, no_kn, no_if) = (
            0,
            d_model,
            2 * d_model,
            2 * d_model + head_dim,
            2 * d_model + 2 * head_dim,
        );
        let fb = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        };

        // ---- Weight pre-warm (BEFORE capture): a weight's first-use upload in
        // `ensure_weight` is a synchronous H2D (illegal inside a capture region),
        // so force all weights resident now. A cached weight is a cheap no-op.
        if !self.ensure_weight(wq.1, wq.2)
            || !self.ensure_weight(wk.1, wk.2)
            || !self.ensure_weight(wv.1, wv.2)
            || !self.ensure_weight(wo.1, wo.2)
        {
            return false;
        }
        if let Some((wg, wu, wd, _)) = dense_ffn {
            if !self.ensure_weight(wg.1, wg.2)
                || !self.ensure_weight(wu.1, wu.2)
                || !self.ensure_weight(wd.1, wd.2)
            {
                return false;
            }
        }

        // ---- Host→device uploads (BEFORE capture): hidden (unless resident from
        // the previous layer) + the per-layer norm weights. Async-issued on the
        // stream, then a stream sync leaves the device idle so capture starts
        // clean. (On pageable host memory these complete synchronously anyway.)
        if upload_hidden
            && !self
                .attn_act
                .as_mut()
                .unwrap()
                .upload_at_async(o_hidden * 4, fb(hidden))
        {
            return false;
        }
        {
            // Slot 0 of the shared norm slab: invalidates the step graphs' resident layout.
            self.step_norms_resident = false;
            let nrm = self.attn_norms.as_mut().unwrap();
            if !nrm.upload_at_async(no_attn * 4, fb(attn_norm))
                || !nrm.upload_at_async(no_post * 4, fb(post_norm))
                || !nrm.upload_at_async(no_if * 4, fb(inv_freq))
            {
                return false;
            }
            if let Some(w) = q_norm {
                if !nrm.upload_at_async(no_qn * 4, fb(w)) {
                    return false;
                }
            }
            if let Some(w) = k_norm {
                if !nrm.upload_at_async(no_kn * 4, fb(w)) {
                    return false;
                }
            }
            if let Some((bq, bk, bv)) = qkv_bias {
                if !nrm.upload_at_async(no_bias * 4, fb(bq))
                    || !nrm.upload_at_async((no_bias + d_q) * 4, fb(bk))
                    || !nrm.upload_at_async((no_bias + d_q + d_kv) * 4, fb(bv))
                {
                    return false;
                }
            }
        }
        if !stream_sync(&self.stream) {
            return false;
        }

        // Raw device pointers into the two slabs + the mirror (copied out → no
        // borrow held across the capture chain's `&mut self` matvec calls).
        let (ph, phn, pq, pk, pv, pat, po, phn2, p_gate, p_up, p_act) = {
            let a = self.attn_act.as_ref().unwrap();
            (
                a.f32_ptr_at(o_hidden),
                a.f32_ptr_at(o_hnorm),
                a.f32_ptr_at(o_q),
                a.f32_ptr_at(o_k),
                a.f32_ptr_at(o_v),
                a.f32_ptr_at(o_attn),
                a.f32_ptr_at(o_o),
                a.f32_ptr_at(o_hn2),
                a.f32_ptr_at(o_gate),
                a.f32_ptr_at(o_up),
                a.f32_ptr_at(o_act),
            )
        };
        let (pan, ppn, pqn, pkn, pif) = {
            let n = self.attn_norms.as_ref().unwrap();
            (
                n.f32_ptr_at(no_attn),
                n.f32_ptr_at(no_post),
                n.f32_ptr_at(no_qn),
                n.f32_ptr_at(no_kn),
                n.f32_ptr_at(no_if),
            )
        };
        let pbias = if qkv_bias.is_some() {
            self.attn_norms.as_ref().unwrap().f32_ptr_at(no_bias)
        } else {
            std::ptr::null_mut()
        };
        let km_base = self.attn_k_mirror[layer_idx].as_ref().unwrap().ptr as *mut f32;
        let vm_base = self.attn_v_mirror[layer_idx].as_ref().unwrap().ptr as *mut f32;

        // Size the split-KV decode-flash scratch BEFORE capture: the flash entry inside
        // this captured chain can't cudaMalloc, so without this the f16-mirror split-KV
        // decode (and the f32 split variants) silently fall back to the 1-block-per-head
        // base kernel on this per-layer graph path. Idempotent + cheap once sized.
        unsafe {
            rsl_cuda_ensure_fd_scratch(self.stream.raw(), n_heads as c_int, head_dim as c_int);
        }
        // Likewise the W4A8 int8-activation scratch (largest K this layer quantizes);
        // short ⇒ the captured W4A8 entries degrade to the f32 MMVQ, never malloc.
        if self.q4k_w4a8 || gen_w8a8_mask() != 0 {
            let max_k = d_model.max(d_q).max(d_ff);
            unsafe { rsl_cuda_ensure_q4k_act_scratch(self.stream.raw(), max_k as c_int) };
        }
        // ================= BEGIN CAPTURE =================
        if !graph_begin_capture(&self.stream) {
            return false;
        }
        // Run the whole device chain; accumulate success WITHOUT early-returning
        // (we must always reach `end_capture` to restore the stream). `&&`
        // short-circuits so once a step fails the rest are skipped.
        // Issue the whole device chain (T2: factored into `issue_layer_chain` so a
        // whole-decode-step graph can replay the SAME chain for N layers inside one
        // capture; here it is the N=1 case — byte-for-byte the former inline body).
        let chain_ok = unsafe {
            self.issue_layer_chain(
                ph,
                phn,
                pq,
                pk,
                pv,
                pat,
                po,
                phn2,
                p_gate,
                p_up,
                p_act,
                pan,
                ppn,
                pqn,
                pkn,
                pif,
                km_base,
                vm_base,
                pbias,
                wq,
                wk,
                wv,
                wo,
                dense_ffn,
                q_norm.is_some(),
                k_norm.is_some(),
                n_heads,
                n_kv_heads,
                head_dim,
                d_model,
                d_q,
                d_kv,
                d_ff,
                pos,
                max_ctx,
                window,
                softcap,
                rms_eps,
            )
        };
        // ================= END CAPTURE (always) =================
        let graph = graph_end_capture(&self.stream);
        let Some(graph) = graph else {
            // Capture failed/invalidated; the stream was reset by end_capture.
            return false;
        };
        if !chain_ok {
            unsafe { graph_destroy(graph) };
            return false;
        }

        // Instantiate (first time for this layer) or patch the cached exec in
        // place (subsequent steps — cheap; updates the grown kv_len/pos + the
        // mirror-scatter offset). A failed update re-instantiates. The captured
        // graph is freed once the exec reflects it (the exec is independent).
        let have_exec = self.attn_graph_exec[layer_idx].is_some();
        let mut launch_exec_ok = true;
        if have_exec {
            let updated = {
                let exec = self.attn_graph_exec[layer_idx].as_ref().unwrap();
                unsafe { graph_exec_update(exec, graph) }
            };
            if !updated {
                // Topology changed (e.g. FFN toggled): drop + re-instantiate.
                self.attn_graph_exec[layer_idx] = None;
                match unsafe { graph_instantiate(graph) } {
                    Some(e) => self.attn_graph_exec[layer_idx] = Some(e),
                    None => launch_exec_ok = false,
                }
            }
        } else {
            match unsafe { graph_instantiate(graph) } {
                Some(e) => self.attn_graph_exec[layer_idx] = Some(e),
                None => launch_exec_ok = false,
            }
        }
        unsafe { graph_destroy(graph) };
        if !launch_exec_ok {
            return false;
        }

        // Launch the executable graph, then ONE stream sync.
        {
            let exec = self.attn_graph_exec[layer_idx].as_ref().unwrap();
            if !unsafe { graph_launch(exec, &self.stream) } {
                return false;
            }
        }
        if !stream_sync(&self.stream) {
            return false;
        }
        if consume_error_count() != 0 {
            return false;
        }

        // Mirror row [pos] is now written by the graph; the valid range becomes pos+1
        // exactly like the eager block (a write at an earlier pos truncates it).
        if pos as u32 <= valid {
            self.attn_valid_len[layer_idx] = pos as u32 + 1;
        }

        // ---- DEFERRED device→host copies (AFTER the sync, so the graph has
        // completed): the post-RoPE K/V row into the host KV cache, and the
        // updated hidden / post-attn norm. Async-issued on the now-idle stream
        // (on pageable host memory these complete synchronously).
        {
            let a = self.attn_act.as_ref().unwrap();
            let kb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(k_row_out.as_mut_ptr() as *mut u8, d_kv * 4)
            };
            let vb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(v_row_out.as_mut_ptr() as *mut u8, d_kv * 4)
            };
            if !a.download_at_async(o_k * 4, kb) || !a.download_at_async(o_v * 4, vb) {
                return false;
            }
            if download_hidden {
                let hb: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(hidden.as_mut_ptr() as *mut u8, d_model * 4)
                };
                if !a.download_at_async(o_hidden * 4, hb) {
                    return false;
                }
            }
            if dense_ffn.is_none() {
                let h2b: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(h_norm2.as_mut_ptr() as *mut u8, d_model * 4)
                };
                if !a.download_at_async(o_hn2 * 4, h2b) {
                    return false;
                }
            }
        }
        consume_error_count() == 0
    }

    /// T2 (B1) — WHOLE-DECODE-STEP CUDA graph: capture EVERY dense layer's chain
    /// (`issue_layer_chain`) into ONE graph and replay it with ONE `graph_launch`
    /// + ONE `stream_sync` per token — vs the per-layer graph's one launch + one
    /// sync PER layer. The captured kernels are the SAME as the per-layer graph,
    /// so the result is byte-identical to (and correctness-anchored by) the
    /// validated per-layer path; this removes `(n_layers-1)` syncs + the per-layer
    /// host round-trips per token. PURE-DENSE only: every `StepLayer` must carry
    /// `dense_ffn` (FFN in-graph) — the caller gates on that + the
    /// `step:dev_resident_cuda_graph` verdict + F32-KV / no-bias / no-ring / no-YaRN
    /// / no-streaming preconditions.
    ///
    /// `hidden` is the d_model residual stream (in: layer-0 input; out: post-stack,
    /// pre-final-norm). `k_caches[i]`/`v_caches[i]` are layer i's host KV cache
    /// (`d_kv*max_ctx`, head-major): they SEED each layer's device mirror with the
    /// prefill history before capture, and RECEIVE this token's K/V at `[pos]`
    /// after the single sync — read back from each layer's PERSISTENT mirror (the
    /// shared activation slab holds only the LAST layer's, so it can't be used).
    ///
    /// SAFETY: every weight byte-slice + norm slice must outlive the call and be
    /// sized to the dims; host caches sized `d_kv*max_ctx`; `pos < max_ctx`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_step_graph_f32(
        &mut self,
        layers: &[StepLayer],
        hidden: &mut [f32],
        k_caches: &mut [HostKv<'_>],
        v_caches: &mut [HostKv<'_>],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_model: usize,
        pos: usize,
        max_ctx: usize,
        rms_eps: f32,
    ) -> bool {
        unsafe {
            self.decode_step_graph_f32_host(
                layers, hidden, k_caches, v_caches, n_heads, n_kv_heads, head_dim, d_model, pos,
                max_ctx, rms_eps, None,
            )
        }
    }

    /// [`Self::decode_step_graph_f32`] with layers whose routed experts run on the host
    /// ([`StepMoe::host`]) through `host` — required when any layer has them. The
    /// graph's host nodes call it while the stream runs; it is installed for this call
    /// only (the stream is synced before it is cleared). A failed host call makes the
    /// step fail with `hidden` as it came in.
    ///
    /// SAFETY: as [`Self::decode_step_graph_f32`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_step_graph_f32_host(
        &mut self,
        layers: &[StepLayer],
        hidden: &mut [f32],
        k_caches: &mut [HostKv<'_>],
        v_caches: &mut [HostKv<'_>],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_model: usize,
        pos: usize,
        max_ctx: usize,
        rms_eps: f32,
        host: Option<HostMoeFn<'_>>,
    ) -> bool {
        let any_host = layers
            .iter()
            .any(|l| l.moe.is_some_and(|m| m.host.is_some()));
        if !any_host {
            return unsafe {
                self.decode_step_graph_f32_inner(
                    layers, hidden, k_caches, v_caches, n_heads, n_kv_heads, head_dim, d_model,
                    pos, max_ctx, rms_eps,
                )
            };
        }
        let Some(f) = host else {
            return false;
        };
        // SAFETY: lifetime erasure only — the pointer is cleared below, after the stream
        // sync that waits for every node that may call it.
        let fp = HostMoeFnPtr(unsafe {
            std::mem::transmute::<
                *const (dyn Fn(u32, &[f32], &[i32], &[f32], &mut [f32]) -> bool + Sync + '_),
                *const (dyn Fn(u32, &[f32], &[i32], &[f32], &mut [f32]) -> bool + Sync + 'static),
            >(f as *const _)
        });
        match self.step_host_hook.f.lock() {
            Ok(mut g) => *g = Some(fp),
            Err(_) => return false,
        }
        self.step_host_hook
            .failed
            .store(false, std::sync::atomic::Ordering::Release);
        let saved = hidden.to_vec();
        let ok = unsafe {
            self.decode_step_graph_f32_inner(
                layers, hidden, k_caches, v_caches, n_heads, n_kv_heads, head_dim, d_model, pos,
                max_ctx, rms_eps,
            )
        };
        // Whatever way the step left, no node may still be running when the hook goes.
        let synced = stream_sync(&self.stream);
        if let Ok(mut g) = self.step_host_hook.f.lock() {
            *g = None;
        }
        let failed = self
            .step_host_hook
            .failed
            .swap(false, std::sync::atomic::Ordering::AcqRel);
        if !ok || !synced || failed {
            hidden.copy_from_slice(&saved);
            return false;
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_step_graph_f32_inner(
        &mut self,
        layers: &[StepLayer],
        hidden: &mut [f32],
        k_caches: &mut [HostKv<'_>],
        v_caches: &mut [HostKv<'_>],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_model: usize,
        pos: usize,
        max_ctx: usize,
        rms_eps: f32,
    ) -> bool {
        // The previous step's scatter reads `step_kv_host`, which this step refills.
        self.join_decode_drain();
        let mut dmark = phase_prof::host_mark(); // RUSTLLAMA_PHASE_PROFILE host buckets
                                                 // W4A8 per the pushed verdict (or the A/B override); its int8 scratch is
                                                 // pre-sized at the pre-capture point below.
        self.q4k_w4a8 = q4k_w4a8_override().unwrap_or(self.q4k_w4a8_allowed);
        // The whole-step graph supports BOTH an f32 and an f16 KV mirror (the f16
        // scatter/flash dpos kernels + the f16->f32 drain below), so the fast-prefill
        // f16 mirror no longer forecloses it. Still decline AirLLM layer streaming (a
        // bounded window evicts weights between tokens, dangling the captured weight
        // pointers). Fail-closed.
        if self.stream_window_layers > 0 {
            return false;
        }
        let n_layers = layers.len();
        let d_q = n_heads * head_dim;
        let d_kv = n_kv_heads * head_dim;
        if n_layers == 0
            || hidden.len() != d_model
            || head_dim % 2 != 0
            || n_kv_heads == 0
            || n_heads % n_kv_heads != 0
            || pos >= max_ctx
            || k_caches.len() != n_layers
            || v_caches.len() != n_layers
            || k_caches
                .iter()
                .chain(v_caches.iter())
                .any(|c| c.kind() != k_caches[0].kind())
        {
            return false;
        }
        // Every layer carries ONE FFN — dense SwiGLU or MoE — and matching norm shapes;
        // the q/k/v biases are on every layer or none (one norm-slab layout). `d_ff` is
        // the widest FFN slot any layer needs (a dense layer's d_ff, or a MoE layer's
        // shared expert / picked-experts product), which sizes the activation slab.
        let has_bias = layers[0].qkv_bias.is_some();
        let mut d_ff = 0usize;
        for l in layers {
            let width = match (l.dense_ffn, l.moe) {
                (Some(f), None) => f.3,
                (None, Some(m)) if m.fits(d_model) => m.slab_width(),
                _ => return false,
            };
            d_ff = d_ff.max(width);
            if l.attn_norm.len() != d_model
                || l.post_norm.len() != d_model
                || l.inv_freq.len() != head_dim / 2
                || l.qkv_bias.is_some() != has_bias
                || l.qkv_bias.is_some_and(|(bq, bk, bv)| {
                    bq.len() != d_q || bk.len() != d_kv || bv.len() != d_kv
                })
            {
                return false;
            }
        }
        // Mirror ctx: rebuild mirrors + BOTH exec caches on a shape change.
        let mctx = (
            n_layers as u32,
            d_kv as u32,
            max_ctx as u32,
            self.kv_mirror_f16 as u32 | (self.kv_mirror_q8 as u32) << 1,
        );
        if self.attn_mirror_ctx != mctx {
            self.rebuild_attn_mirrors(mctx, n_layers);
            self.attn_graph_exec = (0..n_layers).map(|_| None).collect();
            self.step_graph_exec = None;
            self.step_graph_key = None;
        }
        if self.attn_valid_len.len() != n_layers {
            self.attn_valid_len = vec![0; n_layers];
        }

        // VRAM reclaim BEFORE the mirror alloc (capture path only — no exec yet). The
        // prefill-GEMM int8 repack caches (`q4k_repack` / `q6k_q80_pack`) are a DUPLICATE
        // of the weights in int8 form that are built during prefill and that DECODE NEVER
        // USES (decode runs the per-row packed matvec, not the batched GEMM). On a VRAM-
        // tight card they can be GBs and leave no room for the whole-step graph's N-layer
        // KV mirrors + capture — the exact reason the graph only fit at tiny ctx. Free
        // them when free VRAM can't hold the mirrors + a headroom margin; they rebuild on
        // the next prefill (a ~one-time per-prompt re-repack, cheap vs the decode win).
        if self.step_graph_exec.is_none() {
            let mir_total = 2u64
                * n_layers as u64
                * (if self.kv_mirror_q8 { n_kv_heads * max_ctx * (head_dim + 4) } else { d_kv * max_ctx * if self.kv_mirror_f16 { 2 } else { 4 } }) as u64;
            let need = mir_total + 512 * 1024 * 1024; // mirrors + capture/slab headroom
            if device_free_bytes(self.stream.device()).map_or(false, |f| f < need) {
                self.stream.q8_0_repack_reset();
            }
        }

        // Slab sizing: ONE activation slab (shared across layers — offset-0 hidden
        // carries the residual stream from layer to layer) + an N-LAYER norm slab
        // (each layer's norms must be resident before capture; token-invariant but
        // re-uploaded here — tiny vs the removed per-layer syncs). The act slab ends in
        // MOE_SMALL floats for a MoE layer's picks (ids | weights | shared scale); a
        // layer's norm block ends in its q|k|v biases when the model has them.
        const MOE_SMALL: usize = 64;
        // ... then `d_model` floats a host-expert layer's routed sum lands in.
        let act_bytes = (5 * d_model + 2 * d_q + 2 * d_kv + 3 * d_ff + MOE_SMALL) * 4;
        let bias_floats = if has_bias { d_q + 2 * d_kv } else { 0 };
        let norm_floats = 2 * d_model + 2 * head_dim + head_dim / 2 + bias_floats;
        let mir_bytes = if self.kv_mirror_q8 {
            // Q8_0 packs codes [n_kv_heads, max_ctx, head_dim] i8 + one f32 scale
            // per (head, position): (head_dim + 4) bytes a row — the f16/f32
            // per-element sizes below do not describe it.
            n_kv_heads * max_ctx * (head_dim + 4)
        } else {
            d_kv * max_ctx * if self.kv_mirror_f16 { 2 } else { 4 }
        };
        if !Self::ensure_scratch(&mut self.attn_act, &self.stream, act_bytes)
            || !Self::ensure_scratch(
                &mut self.attn_norms,
                &self.stream,
                norm_floats * n_layers * 4,
            )
        {
            return false;
        }
        for i in 0..n_layers {
            if !Self::ensure_scratch(&mut self.attn_k_mirror[i], &self.stream, mir_bytes)
                || !Self::ensure_scratch(&mut self.attn_v_mirror[i], &self.stream, mir_bytes)
            {
                return false;
            }
            // Fill any prefill gap for this layer from its host cache (pre-capture
            // H2D), then require contiguity to `pos` — else decline the step graph.
            if (pos as u32) > self.attn_valid_len[i]
                && !self.seed_attn_mirror_f32(
                    i,
                    k_caches[i].as_ref(),
                    v_caches[i].as_ref(),
                    pos,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    n_layers,
                )
            {
                return false;
            }
            if (pos as u32) > self.attn_valid_len[i] {
                return false;
            }
        }

        let fb = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        };
        // Persistence key: the topology the captured graph bakes. When it matches
        // (and an exec + d_pos already exist), the graph is REPLAYED without
        // re-capture — only d_pos changes. Per-layer window/softcap are model
        // constants; a model reload (`clear`) or mirror-ctx realloc — both of which
        // also drop `step_graph_exec`/`step_graph_key` — invalidates a stale graph,
        // and `weights_id` re-captures when ANOTHER resident model of the same shape
        // (or a re-uploaded weight) shows up.
        // Weight pre-warm (BEFORE any capture): all 7 weights for every layer. A
        // cached weight is a cheap no-op (so ~free on the fast path); never captured.
        // Its result identifies the DEVICE weight buffers the graph bakes.
        let Some(weights_id) = self.step_weights_id(layers) else {
            return false;
        };
        // (The bias presence changes the norm-slab layout the graph bakes; the RoPE layout is
        // a kernel argument of its q / k nodes.)
        let weights_id = (weights_id ^ has_bias as u64 ^ (self.rope_il as u64) << 1)
            .wrapping_mul(0x0000_0100_0000_01b3);
        let key = (
            n_layers,
            d_kv,
            max_ctx,
            d_ff,
            layers[0].q_norm.is_some(),
            layers[0].k_norm.is_some(),
            weights_id,
        );
        let fast = self.step_graph_exec.is_some()
            && self.step_graph_key == Some(key)
            && self.d_pos.is_some();
        // Norm-slab offsets (within each layer's `norm_floats` block); the biases
        // (when present) follow inv_freq as one q|k|v run, matching q|k|v in the act slab.
        let no_bias = 2 * d_model + 2 * head_dim + head_dim / 2;
        let (no_attn, no_post, no_qn, no_kn, no_if) = (
            0,
            d_model,
            2 * d_model,
            2 * d_model + head_dim,
            2 * d_model + 2 * head_dim,
        );
        // H2D hidden (BOTH paths — it changes every token) into the shared slab.
        if !self
            .attn_act
            .as_mut()
            .unwrap()
            .upload_at_async(0, fb(hidden))
        {
            return false;
        }
        // Layer norms are token-INVARIANT: upload them on the CAPTURE path (first token /
        // key change) and whenever a slot-0 writer has disturbed the resident layout since;
        // otherwise they persist in the slab.
        let upload_norms = !fast || !self.step_norms_resident;
        if upload_norms {
            let nrm = self.attn_norms.as_mut().unwrap();
            for (i, l) in layers.iter().enumerate() {
                let base = i * norm_floats;
                if !nrm.upload_at_async((base + no_attn) * 4, fb(l.attn_norm))
                    || !nrm.upload_at_async((base + no_post) * 4, fb(l.post_norm))
                    || !nrm.upload_at_async((base + no_if) * 4, fb(l.inv_freq))
                {
                    return false;
                }
                if let Some(w) = l.q_norm {
                    if !nrm.upload_at_async((base + no_qn) * 4, fb(w)) {
                        return false;
                    }
                }
                if let Some(w) = l.k_norm {
                    if !nrm.upload_at_async((base + no_kn) * 4, fb(w)) {
                        return false;
                    }
                }
                if let Some((bq, bk, bv)) = l.qkv_bias {
                    let b0 = base + no_bias;
                    if !nrm.upload_at_async(b0 * 4, fb(bq))
                        || !nrm.upload_at_async((b0 + d_q) * 4, fb(bk))
                        || !nrm.upload_at_async((b0 + d_q + d_kv) * 4, fb(bv))
                    {
                        return false;
                    }
                }
            }
        }
        if upload_norms {
            self.step_norms_resident = true;
        }
        // Upload this token's position into the device `d_pos` buffer (both paths).
        // The captured `*_dpos` kernels read it at EXECUTION, so the captured nodes
        // are identical every token — this 4-byte write is the whole per-token delta.
        if !self.set_d_pos(pos as i32) {
            return false;
        }

        // VRAM-FIT GATE (capture path only): the one-time graph capture allocates
        // transient scratch (rmsnorm/matvec workspaces) ON TOP of the already-resident
        // weights + KV mirrors. On a near-full card that OOMs per-op (log spam) and the
        // chain declines anyway, so decline UP FRONT → the caller runs the per-layer
        // path (which reuses the same weights/mirrors, no waste). The fast replay path
        // skips this: its exec already captured successfully, so it is known to fit.
        // Fail-OPEN if the free-mem query is unavailable (keep prior behavior).
        if !fast {
            if let Some(free_b) = device_free_bytes(self.stream.device()) {
                const CAPTURE_MARGIN: u64 = 128 * 1024 * 1024; // scratch headroom
                if free_b < CAPTURE_MARGIN {
                    return false;
                }
            }
        }

        phase_prof::host_lap(&mut dmark, 6);
        if fast {
            // FAST PATH: replay the persistent exec. The async uploads above (hidden
            // + d_pos) are ordered BEFORE the launch on self.stream, so NO pre-launch
            // sync is needed — and there is NO re-capture and NO exec_update (the two
            // per-token costs that made the old whole-step graph regress −34%).
            let e = self.step_graph_exec.as_ref().unwrap();
            if !unsafe { graph_launch(e, &self.stream) } {
                return false;
            }
        } else {
            // CAPTURE PATH (first token / key change): the pre-capture uploads must
            // complete before capture begins, then capture the whole-step `*_dpos`
            // chain ONCE, instantiate, and cache it + the key for every later token.
            if !stream_sync(&self.stream) {
                return false;
            }
            // Host-drain gather (pre-capture, non-capturing): the staging the captured
            // gather node fills + the device table of the 2*n_layers mirror base
            // pointers it reads (K_i, V_i interleaved). Both must keep a stable device
            // address for the life of the exec, like the mirrors the graph bakes. A
            // failed alloc/upload just captures without the node (per-layer drain).
            // Q8_0-packed mirror: the gather node reads every layer's mirror row at
            // ONE of two element widths (the kernel's f16 flag — f16 or f32); the
            // packed layout (int8 codes + per-row f32 scales) matches neither and
            // there is no Q8 gather kernel. So Q8 never captures the drain node:
            // the host slabs simply don't receive the mirror rows — the same reason
            // lazy_ok excludes Q8 (write-back would need a dequant). `elem` below
            // stays the f16/f32 staging width; Q8 never reaches it (and the D2H
            // drain at the exec tail is gated by the same flag).
            let elem = if self.kv_mirror_f16 { 2 } else { 4 };
            let use_gather = decode_kv_gather_enabled()
                && !self.kv_mirror_q8
                && Self::ensure_scratch(
                    &mut self.step_kv_stage,
                    &self.stream,
                    2 * n_layers * d_kv * elem,
                )
                && Self::ensure_scratch(&mut self.step_kv_table, &self.stream, 2 * n_layers * 8)
                && {
                    let mut tbl: Vec<u8> = Vec::with_capacity(2 * n_layers * 8);
                    for i in 0..n_layers {
                        let km = self.attn_k_mirror[i].as_ref().unwrap().ptr as u64;
                        let vm = self.attn_v_mirror[i].as_ref().unwrap().ptr as u64;
                        tbl.extend_from_slice(&km.to_ne_bytes());
                        tbl.extend_from_slice(&vm.to_ne_bytes());
                    }
                    self.step_kv_table.as_mut().unwrap().upload_at(0, &tbl)
                };
            // Eagerly allocate the split-KV fused scratch (if that path is gated on)
            // HERE — the one guaranteed pre-capture, NON-capturing moment with the dims
            // known. The decode dpos entry runs only DURING capture (can't malloc
            // there), and prefill no longer reliably hits its own prealloc. Best-effort:
            // on failure the dpos split branch simply falls through to the pipe kernel.
            rsl_cuda_ensure_fd_scratch(self.stream.raw(), n_heads as c_int, head_dim as c_int);
            if self.q4k_w4a8 || gen_w8a8_mask() != 0 {
                let max_k = d_model.max(d_q).max(d_ff);
                rsl_cuda_ensure_q4k_act_scratch(self.stream.raw(), max_k as c_int);
            }
            // Shared activation-slab ptrs (offset-0 hidden carries the residual
            // across layers; the chain overwrites the rest per layer).
            let (o_hidden, o_hnorm, o_q, o_k, o_v, o_attn, o_o, o_hn2) = (
                0,
                d_model,
                2 * d_model,
                2 * d_model + d_q,
                2 * d_model + d_q + d_kv,
                2 * d_model + d_q + 2 * d_kv,
                2 * d_model + 2 * d_q + 2 * d_kv,
                3 * d_model + 2 * d_q + 2 * d_kv,
            );
            let ffn_base = 4 * d_model + 2 * d_q + 2 * d_kv;
            let (o_gate, o_up, o_act) = (ffn_base, ffn_base + d_ff, ffn_base + 2 * d_ff);
            let (ph, phn, pq, pk, pv, pat, po, phn2, p_gate, p_up, p_act) = {
                let a = self.attn_act.as_ref().unwrap();
                (
                    a.f32_ptr_at(o_hidden),
                    a.f32_ptr_at(o_hnorm),
                    a.f32_ptr_at(o_q),
                    a.f32_ptr_at(o_k),
                    a.f32_ptr_at(o_v),
                    a.f32_ptr_at(o_attn),
                    a.f32_ptr_at(o_o),
                    a.f32_ptr_at(o_hn2),
                    a.f32_ptr_at(o_gate),
                    a.f32_ptr_at(o_up),
                    a.f32_ptr_at(o_act),
                )
            };
            // Per-layer norm + mirror ptrs (copied out as raw ptrs → no borrow held
            // across the capture loop's `&mut self` calls).
            type LayerPtrs = (
                *mut f32,
                *mut f32,
                *mut f32,
                *mut f32,
                *mut f32,
                *mut f32,
                *mut f32,
                *mut f32,
            );
            let layer_ptrs: Vec<LayerPtrs> = (0..n_layers)
                .map(|i| {
                    let base = i * norm_floats;
                    let n = self.attn_norms.as_ref().unwrap();
                    (
                        n.f32_ptr_at(base + no_attn),
                        n.f32_ptr_at(base + no_post),
                        n.f32_ptr_at(base + no_qn),
                        n.f32_ptr_at(base + no_kn),
                        n.f32_ptr_at(base + no_if),
                        self.attn_k_mirror[i].as_ref().unwrap().ptr as *mut f32,
                        self.attn_v_mirror[i].as_ref().unwrap().ptr as *mut f32,
                        if has_bias {
                            n.f32_ptr_at(base + no_bias)
                        } else {
                            std::ptr::null_mut()
                        },
                    )
                })
                .collect();
            let d_pos_ptr = self.d_pos_ptr();
            // MoE picks: ids [16] (as i32) | weights [16] | shared scale [1].
            let p_moe = self
                .attn_act
                .as_ref()
                .unwrap()
                .f32_ptr_at(ffn_base + 3 * d_ff);
            let (p_ids, p_wts, p_sscale) =
                (p_moe as *mut c_int, unsafe { p_moe.add(16) }, unsafe {
                    p_moe.add(32)
                });
            // MoE expert tables (pre-capture, non-capturing): per MoE layer the device
            // address of every expert's gate | up | down matrix, `n_exp` each, which the
            // indexed expert kernels read through the device-side picks. They name the
            // buffers `weights_id` identified, so they stay valid for the exec's life.
            type MoeTabs = (*const c_void, *const c_void, *const c_void);
            let mut moe_tabs: Vec<Option<MoeTabs>> = vec![None; n_layers];
            if layers
                .iter()
                .any(|l| l.moe.is_some_and(|m| m.host.is_none()))
            {
                let mut tbl: Vec<u8> = Vec::new();
                let mut offs: Vec<Option<(usize, usize)>> = vec![None; n_layers];
                for (i, l) in layers.iter().enumerate() {
                    let Some(m) = l.moe.filter(|m| m.host.is_none()) else {
                        continue;
                    };
                    let n = m.routing.n_exp;
                    let mut cols: [Vec<u64>; 3] = Default::default();
                    for e in 0..n {
                        for (c, (k, b)) in m.expert_slices(e).into_iter().enumerate() {
                            let Some(p) = self.cached_weight_ptr(k, b) else {
                                return false;
                            };
                            cols[c].push(p as u64);
                        }
                    }
                    offs[i] = Some((tbl.len(), n));
                    for p in cols.iter().flatten() {
                        tbl.extend_from_slice(&p.to_ne_bytes());
                    }
                }
                if !Self::ensure_scratch(&mut self.step_moe_table, &self.stream, tbl.len())
                    || !self.step_moe_table.as_mut().unwrap().upload_at(0, &tbl)
                {
                    return false;
                }
                let base = self.step_moe_table.as_ref().unwrap().ptr as usize;
                for (i, o) in offs.into_iter().enumerate() {
                    if let Some((o, n)) = o {
                        let t = |c: usize| (base + o + c * n * 8) as *const c_void;
                        moe_tabs[i] = Some((t(0), t(1), t(2)));
                    }
                }
            }

            // Host-expert layers: the fork stream, the page-locked io slab and one node
            // argument per layer. The previous exec names the old arguments, so it goes
            // first (a failed capture leaves no exec; the next token captures again).
            self.step_graph_exec = None;
            self.step_graph_key = None;
            self.step_host_nodes.clear();
            let p_y = self
                .attn_act
                .as_ref()
                .unwrap()
                .f32_ptr_at(ffn_base + 3 * d_ff + MOE_SMALL);
            let host_io: *mut f32 = if layers
                .iter()
                .any(|l| l.moe.is_some_and(|m| m.host.is_some()))
            {
                if unsafe { rsl_cuda_moe_host_ensure(self.stream.raw()) } != 0 {
                    return false;
                }
                match PinnedBuf::ensure(&mut self.step_host_io, (2 * d_model + HOST_MOE_PICKS) * 4)
                {
                    Some(p) => p as *mut f32,
                    None => return false,
                }
            } else {
                std::ptr::null_mut()
            };

            // ================= BEGIN CAPTURE (one for the whole step) =============
            if !graph_begin_capture(&self.stream) {
                return false;
            }
            let mut chain_ok = true;
            for (i, l) in layers.iter().enumerate() {
                let (pan, ppn, pqn, pkn, pif, km_base, vm_base, pbias) = layer_ptrs[i];
                chain_ok = chain_ok
                    && unsafe {
                        self.issue_layer_chain_dpos(
                            ph,
                            phn,
                            pq,
                            pk,
                            pv,
                            pat,
                            po,
                            phn2,
                            p_gate,
                            p_up,
                            p_act,
                            pan,
                            ppn,
                            pqn,
                            pkn,
                            pif,
                            km_base,
                            vm_base,
                            d_pos_ptr,
                            l.wq,
                            l.wk,
                            l.wv,
                            l.wo,
                            l.dense_ffn,
                            l.q_norm.is_some(),
                            l.k_norm.is_some(),
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            d_model,
                            d_q,
                            d_kv,
                            l.dense_ffn.map_or(d_ff, |f| f.3),
                            max_ctx,
                            l.window,
                            l.softcap,
                            rms_eps,
                            pbias,
                        )
                    };
                if let (Some(m), Some(tabs)) = (l.moe, moe_tabs[i]) {
                    chain_ok = chain_ok
                        && unsafe {
                            self.issue_moe_ffn_dpos(
                                &m, tabs, ph, phn2, po, p_gate, p_up, p_act, p_ids, p_wts,
                                p_sscale, d_model,
                            )
                        };
                } else if let Some((m, layer)) = l.moe.and_then(|m| m.host.map(|h| (m, h))) {
                    let node = Box::new(HostMoeNode {
                        hook: &*self.step_host_hook,
                        io: host_io,
                        layer,
                        d_model,
                        top_k: m.routing.top_k,
                    });
                    let np = &*node as *const HostMoeNode as *mut c_void;
                    self.step_host_nodes.push(node);
                    chain_ok = chain_ok
                        && unsafe {
                            self.issue_moe_ffn_host_dpos(
                                &m, np, host_io, ph, phn2, po, p_gate, p_up, p_act, p_ids,
                                p_sscale, p_y, d_model,
                            )
                        };
                }
            }
            if use_gather {
                // LAST node: every layer's mirror row [pos] -> the contiguous staging.
                chain_ok = chain_ok
                    && unsafe {
                        rsl_cuda_kv_gather_cols_dpos(
                            self.stream.raw(),
                            self.step_kv_stage.as_ref().unwrap().ptr as *mut std::ffi::c_void,
                            self.step_kv_table.as_ref().unwrap().ptr as *const std::ffi::c_void,
                            (2 * n_layers) as c_int,
                            n_kv_heads as c_int,
                            head_dim as c_int,
                            max_ctx as c_int,
                            d_pos_ptr,
                            self.kv_mirror_f16 as c_int,
                        )
                    } == 0;
            }
            // ================= END CAPTURE (always) ==============================
            let graph = graph_end_capture(&self.stream);
            let Some(graph) = graph else {
                return false;
            };
            if !chain_ok {
                unsafe { graph_destroy(graph) };
                return false;
            }
            // Instantiate a FRESH exec (drop any stale one first — NO exec_update,
            // which is what regressed). Cache it + the key for the fast path.
            self.step_graph_exec = None;
            self.step_graph_key = None;
            match unsafe { graph_instantiate(graph) } {
                Some(e) => self.step_graph_exec = Some(e),
                None => {
                    unsafe { graph_destroy(graph) };
                    return false;
                }
            }
            unsafe { graph_destroy(graph) };
            self.step_graph_key = Some(key);
            self.step_kv_gather_live = use_gather;
            let e = self.step_graph_exec.as_ref().unwrap();
            if !unsafe { graph_launch(e, &self.stream) } {
                return false;
            }
        }
        // LAZY HOST K/V: only `hidden` comes back. This token's rows stay in the mirrors,
        // owed to the host slabs (`attn_lazy`) until something needs them there.
        if self.lazy_ok(&k_caches[0], &v_caches[0]) {
            let hb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(hidden.as_mut_ptr() as *mut u8, d_model * 4)
            };
            if !self.attn_act.as_ref().unwrap().download_at_async(0, hb)
                || !stream_sync(&self.stream)
                || consume_error_count() != 0
            {
                return false;
            }
            for i in 0..n_layers {
                let vb = self.attn_valid_len[i];
                self.lazy_mark(
                    i,
                    &k_caches[i],
                    &v_caches[i],
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    pos,
                    vb,
                );
                if pos as u32 <= vb {
                    self.attn_valid_len[i] = pos as u32 + 1;
                }
            }
            phase_prof::host_lap(&mut dmark, 8);
            return true;
        }
        // GATHER DRAIN (the exec ends in the gather node): queue the ONE staging D2H +
        // the hidden row behind the launch, so a single sync covers the graph and the
        // drain. Both land in the reused host buffer; `hidden` and the caches are only
        // written after the sync + error check (fail-soft contract unchanged).
        let gather = self.step_kv_gather_live;
        let elem = if self.kv_mirror_f16 { 2 } else { 4 };
        let stage_bytes = 2 * n_layers * d_kv * elem; // a multiple of 4
        if gather {
            let need = stage_bytes / 4 + d_model;
            if self.step_kv_host.len() != need {
                self.step_kv_host = vec![0u32; need];
            }
            let hb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(self.step_kv_host.as_mut_ptr() as *mut u8, need * 4)
            };
            let (sb, hid) = hb.split_at_mut(stage_bytes);
            if !self
                .step_kv_stage
                .as_ref()
                .unwrap()
                .download_at_async(0, sb)
                || !self.attn_act.as_ref().unwrap().download_at_async(0, hid)
            {
                return false;
            }
        }
        if !stream_sync(&self.stream) {
            return false;
        }
        if consume_error_count() != 0 {
            return false;
        }
        phase_prof::host_lap(&mut dmark, 7);
        if gather {
            for i in 0..n_layers {
                if pos as u32 <= self.attn_valid_len[i] {
                    self.attn_valid_len[i] = pos as u32 + 1;
                }
            }
            let base = self.step_kv_host.as_ptr();
            let hid: &[f32] = unsafe {
                std::slice::from_raw_parts((base as *const f32).add(stage_bytes / 4), d_model)
            };
            hidden.copy_from_slice(hid);
            // The rows into the host slabs on the drain helper where the caller joins
            // it (`set_decode_scatter_async`): the next stage / the LM head need only
            // `hidden`. Plain slabs only — they belong to the caller's KV cache, while a
            // packed slab's codec is the per-call `HostKv`'s and goes with it.
            // RUSTLLAMA_DECODE_KV_SCATTER_ASYNC=0 keeps it in line.
            if self.decode_scatter_async
                && decode_kv_scatter_async()
                && targets_ok(n_layers, k_caches.len(), v_caches.len())
                && k_caches
                    .iter()
                    .chain(v_caches.iter())
                    .all(|c| !c.is_coded())
            {
                if self.prefill_drain_worker.is_none() {
                    self.prefill_drain_worker = KvDrainWorker::spawn();
                }
                let targets: Vec<(RawHostKv, RawHostKv)> = k_caches
                    .iter_mut()
                    .zip(v_caches.iter_mut())
                    .take(n_layers)
                    .map(|(k, v)| (RawHostKv::of(k), RawHostKv::of(v)))
                    .collect();
                let job = KvDrainJob {
                    raw: 0,
                    sk: 0,
                    sv: 0,
                    kp: 0,
                    vp: 0,
                    pitch: 0,
                    row: 0,
                    heads: 0,
                    codec: None,
                    at0: 0,
                    at_pitch: 0,
                    scatter: Some(Box::new(DecodeScatter {
                        stage: base as usize,
                        n_kv_heads,
                        head_dim,
                        d_kv,
                        max_ctx,
                        pos,
                        mirror_f16: self.kv_mirror_f16,
                        targets,
                    })),
                };
                if let Some(j) = self
                    .prefill_drain_worker
                    .as_ref()
                    .and_then(|w| w.submit(job))
                {
                    self.decode_drain = Some(j);
                    phase_prof::host_lap(&mut dmark, 8);
                    return true;
                }
            }
            // Staging row b = 2*i (K) / 2*i+1 (V), head-major [h, e], in the MIRROR's
            // element type; the host cache row is [(h*max_ctx + pos)*head_dim ..]
            // [..head_dim] in the HOST slab's — a plain copy when they match (f16 mirror
            // into an f16 host cache), a vectorized conversion otherwise.
            let mirror_f16 = self.kv_mirror_f16;
            let me = if mirror_f16 { 2 } else { 4 };
            let st: &[u8] =
                unsafe { std::slice::from_raw_parts(base as *const u8, 2 * n_layers * d_kv * me) };
            for i in 0..n_layers {
                for h in 0..n_kv_heads {
                    let dst = (h * max_ctx + pos) * head_dim;
                    let ks = (2 * i * d_kv + h * head_dim) * me;
                    let vs = ks + d_kv * me;
                    k_caches[i].store_from_device(dst, &st[ks..ks + head_dim * me], mirror_f16);
                    v_caches[i].store_from_device(dst, &st[vs..vs + head_dim * me], mirror_f16);
                }
            }
            phase_prof::host_lap(&mut dmark, 8);
            return true;
        }

        // Advance each layer's valid range (mirror row [pos] is now written).
        for i in 0..n_layers {
            if pos as u32 <= self.attn_valid_len[i] {
                self.attn_valid_len[i] = pos as u32 + 1;
            }
        }
        // DEFERRED D2H (after the single sync): this token's K/V for each layer,
        // drained FROM ITS MIRROR (the shared act slab holds only the last layer's)
        // into the host KV cache at `[pos]`, head-major; plus the final hidden once.
        // The mirror AND the host cache share the head-major layout
        // ([h*max_ctx + pos]*head_dim), so ONE strided 2-D copy per layer per K/V
        // coalesces what was `n_kv_heads` per-head copies — 28*8*2=448 → 28*2=56
        // copies/token on this model. The per-head loop was the whole-step graph's
        // dominant per-token cost (nsys: ~55% of API time was cudaMemcpyAsync).
        //
        // f16 MIRROR: the row is f16 but the host cache is f32, so a raw 2-D copy would
        // not convert. Download each layer's [pos] f16 rows CONTIGUOUSLY into host u16
        // staging (one strided 2-D copy per layer per K/V) + the hidden, do ONE sync,
        // then convert f16->f32 into the caches. The launch-collapse win lives in the
        // captured graph; this single post-token sync + the tiny host convert
        // (n_layers*n_kv_heads*head_dim) are negligible.
        // (Also the path for an f16 or packed HOST cache under an f32 mirror: the rows
        // are staged in the mirror's element type and converted into the slab.)
        let mirror_f16 = self.kv_mirror_f16;
        if mirror_f16 || !k_caches[0].is_f32() {
            let me = if mirror_f16 { 2 } else { 4 };
            let per = n_kv_heads * head_dim * me; // bytes per layer per K/V
            let fw = head_dim * me; // one head's [pos] row (bytes)
            let fpitch = max_ctx * head_dim * me; // head stride (bytes)
            let frow0 = pos * head_dim * me; // [pos] offset (bytes)
                                             // u32-backed so the staged rows are aligned for f32 / f16 views.
            let mut kstage: Vec<u32> = vec![0u32; n_layers * per / 4];
            let mut vstage: Vec<u32> = vec![0u32; n_layers * per / 4];
            for i in 0..n_layers {
                let kb: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(
                        (kstage.as_mut_ptr() as *mut u8).add(i * per),
                        per,
                    )
                };
                let vb: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(
                        (vstage.as_mut_ptr() as *mut u8).add(i * per),
                        per,
                    )
                };
                let km_ok = self.attn_k_mirror[i]
                    .as_ref()
                    .unwrap()
                    .download_2d_at_async(frow0, fpitch, kb, 0, fw, fw, n_kv_heads);
                let vm_ok = self.attn_v_mirror[i]
                    .as_ref()
                    .unwrap()
                    .download_2d_at_async(frow0, fpitch, vb, 0, fw, fw, n_kv_heads);
                if !km_ok || !vm_ok {
                    return false;
                }
            }
            {
                let a = self.attn_act.as_ref().unwrap();
                let hb: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(hidden.as_mut_ptr() as *mut u8, d_model * 4)
                };
                if !a.download_at_async(0, hb) {
                    return false;
                }
            }
            if !stream_sync(&self.stream) {
                return false;
            }
            let (kst, vst): (&[u8], &[u8]) = unsafe {
                (
                    std::slice::from_raw_parts(kstage.as_ptr() as *const u8, n_layers * per),
                    std::slice::from_raw_parts(vstage.as_ptr() as *const u8, n_layers * per),
                )
            };
            for i in 0..n_layers {
                for h in 0..n_kv_heads {
                    let dst = (h * max_ctx + pos) * head_dim;
                    let src = i * per + h * fw;
                    k_caches[i].store_from_device(dst, &kst[src..src + fw], mirror_f16);
                    v_caches[i].store_from_device(dst, &vst[src..src + fw], mirror_f16);
                }
            }
            phase_prof::host_lap(&mut dmark, 8);
            return consume_error_count() == 0;
        }
        // f32 MIRROR: coalesced 2-D D2H straight into the host f32 caches — a row is
        // `head_dim*4` bytes with a `max_ctx*head_dim*4`-byte head stride.
        let row_bytes = head_dim * 4; // one head's [pos] row
        let head_pitch = max_ctx * head_dim * 4; // byte stride between heads
        let row0_off = pos * head_dim * 4; // head 0's [pos] row
        for i in 0..n_layers {
            // (f32 host slabs here: the f16-host case took the staged drain above.)
            let kb = k_caches[i].bytes_mut();
            let vb = v_caches[i].bytes_mut();
            let km_ok = self.attn_k_mirror[i]
                .as_ref()
                .unwrap()
                .download_2d_at_async(
                    row0_off, head_pitch, kb, row0_off, head_pitch, row_bytes, n_kv_heads,
                );
            let vm_ok = self.attn_v_mirror[i]
                .as_ref()
                .unwrap()
                .download_2d_at_async(
                    row0_off, head_pitch, vb, row0_off, head_pitch, row_bytes, n_kv_heads,
                );
            if !km_ok || !vm_ok {
                return false;
            }
        }
        {
            let a = self.attn_act.as_ref().unwrap();
            let hb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(hidden.as_mut_ptr() as *mut u8, d_model * 4)
            };
            if !a.download_at_async(0, hb) {
                return false;
            }
        }
        consume_error_count() == 0
    }

    /// T2 — issue ONE layer's captured device chain (rmsnorm → q/k/v → optional
    /// qk-head-norm → RoPE → KV-mirror scatter → flash-decode → o-proj → fused
    /// residual+post-norm → optional dense SwiGLU FFN) onto `self.stream`, using
    /// device pointers the caller already copied out of the slabs/mirror (so no
    /// slab borrow is held across the `&mut self` matvec calls). Issues NO
    /// begin/end-capture and NO sync — so `decode_attn_block_f32_graph_impl` wraps
    /// a single call in one capture (the N=1 case, behavior-identical to the
    /// former inline body), and a whole-decode-step graph can issue it for every
    /// dense layer inside ONE capture (T2 B1). Accumulates success with `&&` so a
    /// failed op skips the rest without early-returning (the caller must still
    /// reach `end_capture`). `has_q_norm`/`has_k_norm` replace the former
    /// `q_norm.is_some()`/`k_norm.is_some()` checks (the caller owns the slices).
    ///
    /// SAFETY: every pointer must be a live device buffer on `self.stream` sized
    /// for the (n_heads,n_kv_heads,head_dim,d_model,d_ff) dims, and `pos < max_ctx`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn issue_layer_chain(
        &mut self,
        ph: *mut f32,
        phn: *mut f32,
        pq: *mut f32,
        pk: *mut f32,
        pv: *mut f32,
        pat: *mut f32,
        po: *mut f32,
        phn2: *mut f32,
        p_gate: *mut f32,
        p_up: *mut f32,
        p_act: *mut f32,
        pan: *mut f32,
        ppn: *mut f32,
        pqn: *mut f32,
        pkn: *mut f32,
        pif: *mut f32,
        km_base: *mut f32,
        vm_base: *mut f32,
        // The layer's q|k|v biases on the device (one run matching q|k|v in the act
        // slab), or null.
        qkv_bias: *mut f32,
        wq: (CudaPackedKind, usize, &[u8]),
        wk: (CudaPackedKind, usize, &[u8]),
        wv: (CudaPackedKind, usize, &[u8]),
        wo: (CudaPackedKind, usize, &[u8]),
        dense_ffn: Option<(
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            usize,
        )>,
        has_q_norm: bool,
        has_k_norm: bool,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_model: usize,
        d_q: usize,
        d_kv: usize,
        d_ff: usize,
        pos: usize,
        max_ctx: usize,
        window: i32,
        softcap: f32,
        rms_eps: f32,
    ) -> bool {
        let mut chain_ok = true;
        // 1. attn RMSNorm.
        chain_ok = chain_ok
            && unsafe { rmsnorm_dev_f32(&self.stream, ph, pan, phn, 1, d_model, rms_eps).is_ok() };
        // 2. q/k/v projections (device-I/O; weights pre-warmed so no upload) —
        //    one fused MMVQ launch where the kinds allow.
        let qkv = [
            (wq.0, wq.1, wq.2, pq, d_q),
            (wk.0, wk.1, wk.2, pk, d_kv),
            (wv.0, wv.1, wv.2, pv, d_kv),
        ];
        chain_ok = chain_ok && unsafe { self.matvec_packed_dev_io_multi(&qkv, phn, d_model) };
        // 2b. q/k/v biases (one add: q|k|v and the biases are each one run).
        if !qkv_bias.is_null() {
            chain_ok =
                chain_ok && unsafe { add_f32(&self.stream, pq, qkv_bias, d_q + 2 * d_kv).is_ok() };
        }
        // 3+4. qk-head-norm then RoPE. Fuse into ONE kernel per tensor when both q/k are
        //       normed (Qwen3) — this graph path previously always ran 4 separate glue
        //       kernels, ~4.6% of decode; the fused kernel is bit-exact (same body the
        //       eager block uses). Else the separate norm(s) + rope.
        let fuse_qkr = decode_fuse_qknorm_rope_enabled() && has_q_norm && has_k_norm;
        // Fold the K scatter into the K norm-rope (write the post-RoPE K straight to the
        // f16 mirror) when fusing AND the mirror is f16 — dropping the separate K scatter.
        let fuse_kscatter = fuse_qkr && self.kv_mirror_f16 && decode_fuse_kscatter_enabled();
        let k_mirror = if fuse_kscatter {
            km_base as *mut c_void
        } else {
            std::ptr::null_mut()
        };
        if fuse_qkr {
            chain_ok = chain_ok
                && unsafe {
                    qk_norm_rope_f32(
                        &self.stream,
                        pq,
                        pqn,
                        pif,
                        n_heads,
                        head_dim,
                        pos,
                        1,
                        rms_eps,
                        std::ptr::null_mut(),
                        0,
                        self.rope_il,
                    )
                    .is_ok()
                        && qk_norm_rope_f32(
                            &self.stream,
                            pk,
                            pkn,
                            pif,
                            n_kv_heads,
                            head_dim,
                            pos,
                            1,
                            rms_eps,
                            k_mirror,
                            max_ctx,
                            self.rope_il,
                        )
                        .is_ok()
                };
        } else {
            if has_q_norm {
                chain_ok = chain_ok
                    && unsafe {
                        qk_head_norm_f32(&self.stream, pq, pqn, n_heads, head_dim, rms_eps).is_ok()
                    };
            }
            if has_k_norm {
                chain_ok = chain_ok
                    && unsafe {
                        qk_head_norm_f32(&self.stream, pk, pkn, n_kv_heads, head_dim, rms_eps)
                            .is_ok()
                    };
            }
            chain_ok = chain_ok
                && unsafe {
                    rope_f32(&self.stream, pq, n_heads, head_dim, pos, pif, self.rope_il).is_ok()
                };
            chain_ok = chain_ok
                && unsafe {
                    rope_f32(
                        &self.stream,
                        pk,
                        n_kv_heads,
                        head_dim,
                        pos,
                        pif,
                        self.rope_il,
                    )
                    .is_ok()
                };
        }
        // 5. Scatter the post-RoPE K / plain V into the KV mirror at `pos`, via
        //    async DEVICE→DEVICE launches (NO host round-trip — that is what makes
        //    the chain capturable). Whole-mirror f16 KV: a single convert-scatter
        //    per K/V (n_new=1) into the f16 mirror; else the per-head f32 memcpy.
        //    The K scatter is skipped when it was folded into the K norm-rope above.
        if self.kv_mirror_q8 {
            // Q8_0 mirror: one quantize+store launch writes K AND V into the packed
            // int8+scales layout — the f16/f32 scatter twins don't describe it.
            // d_pos=null (host pos), contiguous rows from `pos` (this token, n_new=1).
            chain_ok = chain_ok
                && unsafe {
                    kv_q8_store_rows(
                        &self.stream,
                        km_base as *mut c_void,
                        vm_base as *mut c_void,
                        pk,
                        pv,
                        1,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        pos,
                        std::ptr::null(),
                    )
                    .is_ok()
                };
        } else if self.kv_mirror_f16 {
            chain_ok = chain_ok
                && (fuse_kscatter
                    || unsafe {
                        kv_scatter_rows_f16(
                            &self.stream,
                            km_base as *mut u16,
                            pk,
                            1,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            pos,
                        )
                        .is_ok()
                    });
            chain_ok = chain_ok
                && unsafe {
                    kv_scatter_rows_f16(
                        &self.stream,
                        vm_base as *mut u16,
                        pv,
                        1,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        pos,
                    )
                    .is_ok()
                };
        } else {
            let row_bytes = head_dim * 4;
            for h in 0..n_kv_heads {
                let kd = unsafe { km_base.add((h * max_ctx + pos) * head_dim) } as *mut c_void;
                let ks = unsafe { pk.add(h * head_dim) } as *const c_void;
                chain_ok = chain_ok && unsafe { memcpy_d2d_async(&self.stream, kd, ks, row_bytes) };
                let vd = unsafe { vm_base.add((h * max_ctx + pos) * head_dim) } as *mut c_void;
                let vs = unsafe { pv.add(h * head_dim) } as *const c_void;
                chain_ok = chain_ok && unsafe { memcpy_d2d_async(&self.stream, vd, vs, row_bytes) };
            }
        }
        // 6. Flash decode over [0, pos+1) against the mirror → attn_out (device).
        chain_ok = chain_ok
            && unsafe {
                if self.kv_mirror_q8 {
                    // Q8_0 mirror: int8 codes + per-row f32 scales ride through the
                    // Q·K dot and the P·V weighting. d_pos is null here (host pos),
                    // so kv_len is authoritative — pos+1, same as the f16/f32 twins.
                    flash_attn_decode_q8kv(
                        &self.stream,
                        pq,
                        km_base as *const std::ffi::c_void,
                        vm_base as *const std::ffi::c_void,
                        pat,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        pos + 1,
                        std::ptr::null(),
                        window,
                        softcap,
                    )
                    .is_ok()
                } else if self.kv_mirror_f16 {
                    flash_attn_decode_f16kv(
                        &self.stream,
                        pq,
                        km_base as *const u16,
                        vm_base as *const u16,
                        pat,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        pos + 1,
                        window,
                        softcap,
                    )
                    .is_ok()
                } else {
                    flash_attn_decode_f32(
                        &self.stream,
                        pq,
                        km_base as *const f32,
                        vm_base as *const f32,
                        pat,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        pos + 1,
                        // Per-layer SWA window / Gemma2 soft-cap for this decode step.
                        window,
                        softcap,
                    )
                    .is_ok()
                }
            };
        // 7. o projection (device-I/O); 8. fused residual + post-attn RMSNorm.
        chain_ok = chain_ok
            && unsafe { self.matvec_packed_dev_io(wo.0, wo.1, wo.2, pat, po, d_model, d_q) };
        chain_ok = chain_ok
            && unsafe {
                add_rmsnorm_f32(&self.stream, ph, po, ppn, phn2, 1, d_model, rms_eps).is_ok()
            };
        // 8b. Optional dense SwiGLU FFN, device-resident (ffn_out reuses `po`).
        if let Some((wg, wu, wd, _)) = dense_ffn {
            chain_ok = chain_ok
                && unsafe {
                    self.matvec_packed_dev_io_multi(
                        &[
                            (wg.0, wg.1, wg.2, p_gate, d_ff),
                            (wu.0, wu.1, wu.2, p_up, d_ff),
                        ],
                        phn2,
                        d_model,
                    )
                };
            chain_ok = chain_ok
                && unsafe { silu_mul_f32(&self.stream, p_gate, p_up, p_act, d_ff).is_ok() };
            // Fold the residual add into the down matvec (hidden += W_down·act) for
            // Q4_K/Q6_K, dropping the separate add_f32; else matvec + add.
            let folded = decode_fuse_final_add_enabled()
                && unsafe {
                    self.matvec_down_accum_dev_io(wd.0, wd.1, wd.2, p_act, ph, d_model, d_ff)
                };
            if !folded {
                chain_ok = chain_ok
                    && unsafe {
                        self.matvec_packed_dev_io(wd.0, wd.1, wd.2, p_act, po, d_model, d_ff)
                    };
                chain_ok = chain_ok && unsafe { add_f32(&self.stream, ph, po, d_model).is_ok() };
            }
        }
        chain_ok
    }

    /// T-prefill-graph: issue ONE dense layer's BATCHED (n_new>1) prefill chain
    /// (attn RMSNorm → q/k/v batched GEMMs → optional Qwen3 qk-head-norm → batched
    /// RoPE → KV-mirror scatter of all n_new rows → multi-query flash-prefill →
    /// o-proj GEMM → fused residual+post-norm → optional dense SwiGLU FFN) onto
    /// `self.stream`, using device pointers the caller already copied out of the
    /// slabs/mirror (so no slab borrow is held across the `&mut self` matvec calls).
    /// The batched twin of [`Self::issue_layer_chain`]: IDENTICAL kernels to the
    /// eager prefill block [`Self::prefill_attn_block_f32`], issued with NO sync and
    /// NO host round-trip (the per-layer K/V D2H the eager block does is DEFERRED by
    /// the caller to one batched drain after the single post-launch sync), so the
    /// whole prefill step is capturable into ONE graph. F32-mirror ONLY (the caller
    /// declines an f16 mirror for the prefill graph, matching the decode step graph).
    /// Accumulates success with `&&` so a failed op skips the rest without
    /// early-returning (the caller must still reach `end_capture`).
    ///
    /// SAFETY: every pointer must be a live device buffer on `self.stream` sized for
    /// the (n_heads,n_kv_heads,head_dim,d_model,d_ff)×n_new dims, and
    /// `kv_len_base + n_new <= max_ctx`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn issue_prefill_layer_chain(
        &mut self,
        ph: *mut f32,
        phn: *mut f32,
        pq: *mut f32,
        pk: *mut f32,
        pv: *mut f32,
        pat: *mut f32,
        po: *mut f32,
        phn2: *mut f32,
        p_gate: *mut f32,
        _p_up: *mut f32, // (the `up` projection now lands in `p_act`)
        p_act: *mut f32,
        pan: *mut f32,
        ppn: *mut f32,
        pqn: *mut f32,
        pkn: *mut f32,
        pif: *mut f32,
        km_base: *mut f32,
        vm_base: *mut f32,
        wq: (CudaPackedKind, usize, &[u8]),
        wk: (CudaPackedKind, usize, &[u8]),
        wv: (CudaPackedKind, usize, &[u8]),
        wo: (CudaPackedKind, usize, &[u8]),
        dense_ffn: Option<(
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            usize,
        )>,
        has_q_norm: bool,
        has_k_norm: bool,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_model: usize,
        d_q: usize,
        d_kv: usize,
        d_ff: usize,
        kv_len_base: usize,
        n_new: usize,
        max_ctx: usize,
        window: i32,
        softcap: f32,
        rms_eps: f32,
    ) -> bool {
        let mut chain_ok = true;
        // 1. attn RMSNorm over all n_new rows.
        chain_ok = chain_ok
            && unsafe {
                rmsnorm_dev_f32(&self.stream, ph, pan, phn, n_new, d_model, rms_eps).is_ok()
            };
        // 2. q/k/v batched projections (device-I/O; weights pre-warmed so no upload).
        //    One activation quantization for the three (same `phn`), as in the eager block.
        chain_ok = chain_ok
            && unsafe { self.qkv_proj(wq, wk, wv, phn, pq, pk, pv, d_q, d_kv, d_model, n_new) };
        // 3. Qwen3 qk-head-norm over all n_new*heads rows (shared weight), in place.
        // 4. batched RoPE (each of the n_new rows at absolute kv_len_base+row) — one
        //    pass with the norm where the kernel has the fused form.
        chain_ok = chain_ok
            && unsafe {
                qk_norm_rope_rows_f32(
                    &self.stream,
                    pq,
                    has_q_norm.then_some(pqn as *const f32),
                    n_new,
                    n_heads,
                    head_dim,
                    kv_len_base,
                    pif,
                    rms_eps,
                    self.rope_il,
                )
                .is_ok()
            };
        chain_ok = chain_ok
            && unsafe {
                qk_norm_rope_rows_f32(
                    &self.stream,
                    pk,
                    has_k_norm.then_some(pkn as *const f32),
                    n_new,
                    n_kv_heads,
                    head_dim,
                    kv_len_base,
                    pif,
                    rms_eps,
                    self.rope_il,
                )
                .is_ok()
            };
        // 5. Scatter the post-RoPE K / plain V for all n_new rows into the F32 KV
        //    mirror at [kv_len_base, kv_len_base+n_new), via async DEVICE→DEVICE
        //    kernels (NO host round-trip — that is what makes the chain capturable).
        chain_ok = chain_ok
            && unsafe {
                kv_scatter_rows_f32(
                    &self.stream,
                    km_base,
                    pk,
                    n_new,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len_base,
                )
                .is_ok()
            };
        chain_ok = chain_ok
            && unsafe {
                kv_scatter_rows_f32(
                    &self.stream,
                    vm_base,
                    pv,
                    n_new,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len_base,
                )
                .is_ok()
            };
        // 6. Multi-query flash-prefill: n_new causal queries over the mirror
        //    [0, kv_len_base+n_new) → attn_out (device). Use the FP16 tensor-core
        //    flash where the verdict enabled it (`set_prefill_flash_tc`) AND head_dim
        //    is 16-aligned — IDENTICAL to the eager prefill block, which is ~2.7x
        //    faster than scalar on-device (the whole point of the step graph is to NOT
        //    regress the eager block's compute). The mirror is F32 here (the prefill
        //    graph declines an f16 mirror), so the TC kernel reads it as f32 via the
        //    `kv_f16 = self.kv_mirror_f16 (= false)` flag. Both kernels are stream-only
        //    launches (capture-safe; any first-call lazy alloc is warmed by the
        //    pre-capture warm-up pass).
        let use_flash_tc = self.prefill_flash_tc && head_dim % 16 == 0;
        chain_ok = chain_ok
            && unsafe {
                if use_flash_tc {
                    flash_attn_prefill_f16_tc(
                        &self.stream,
                        pq,
                        km_base as *const f32,
                        vm_base as *const f32,
                        pat,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len_base,
                        n_new,
                        window,
                        softcap,
                        self.kv_mirror_f16,
                    )
                    .is_ok()
                } else {
                    flash_attn_prefill_f32(
                        &self.stream,
                        pq,
                        km_base as *const f32,
                        vm_base as *const f32,
                        pat,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len_base,
                        n_new,
                        window,
                        softcap,
                    )
                    .is_ok()
                }
            };
        // 7. o projection (batched device-I/O); 8. fused residual + post-attn RMSNorm.
        chain_ok = chain_ok
            && unsafe {
                self.matvec_packed_batched_dev_io(wo.0, wo.1, wo.2, pat, po, d_model, d_q, n_new)
            };
        chain_ok = chain_ok
            && unsafe {
                add_rmsnorm_f32(&self.stream, ph, po, ppn, phn2, n_new, d_model, rms_eps).is_ok()
            };
        // 8b. Optional dense SwiGLU FFN, device-resident (ffn_out reuses `po`).
        if let Some((wg, wu, wd, _)) = dense_ffn {
            // One hold over gate/up and down, as in the eager block.
            let _hold = QuantHold::arm(&self.stream);
            chain_ok = chain_ok
                && unsafe {
                    self.ffn_gate_up_act(wg, wu, phn2, p_gate, p_act, d_ff, d_model, n_new)
                };
            chain_ok = chain_ok
                && unsafe {
                    self.matvec_packed_batched_dev_io(
                        wd.0, wd.1, wd.2, p_act, po, d_model, d_ff, n_new,
                    )
                };
            drop(_hold);
            chain_ok =
                chain_ok && unsafe { add_f32(&self.stream, ph, po, n_new * d_model).is_ok() };
        }
        chain_ok
    }

    /// Device-pos variant of [`Self::issue_layer_chain`] for the PERSISTENT
    /// capture-once step graph: identical chain, but RoPE / KV-scatter /
    /// flash-decode read the absolute position from the device buffer `d_pos`
    /// instead of a host-baked `pos`, so the captured nodes are STATIC across
    /// tokens (only `d_pos`'s CONTENTS change). F32-KV ONLY — the caller declines
    /// the step graph when the mirror is f16. The one structural difference from
    /// the scalar chain: the decode KV-scatter is ONE `kv_scatter_rows_f32_dpos`
    /// kernel each (n_new=1) rather than the per-head `memcpy_d2d_async` loop (a
    /// memcpy node's dst can't be read from a device position — it must be a
    /// kernel). Numerically identical to `issue_layer_chain` at `d_pos[0] == pos`.
    ///
    /// SAFETY: as `issue_layer_chain`, plus `d_pos` is a live 1-int device buffer
    /// on `self.stream` holding a value `< max_ctx`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn issue_layer_chain_dpos(
        &mut self,
        ph: *mut f32,
        phn: *mut f32,
        pq: *mut f32,
        pk: *mut f32,
        pv: *mut f32,
        pat: *mut f32,
        po: *mut f32,
        phn2: *mut f32,
        p_gate: *mut f32,
        p_up: *mut f32,
        p_act: *mut f32,
        pan: *mut f32,
        ppn: *mut f32,
        pqn: *mut f32,
        pkn: *mut f32,
        pif: *mut f32,
        km_base: *mut f32,
        vm_base: *mut f32,
        d_pos: *const c_int,
        wq: (CudaPackedKind, usize, &[u8]),
        wk: (CudaPackedKind, usize, &[u8]),
        wv: (CudaPackedKind, usize, &[u8]),
        wo: (CudaPackedKind, usize, &[u8]),
        dense_ffn: Option<(
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            usize,
        )>,
        has_q_norm: bool,
        has_k_norm: bool,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_model: usize,
        d_q: usize,
        d_kv: usize,
        d_ff: usize,
        max_ctx: usize,
        window: i32,
        softcap: f32,
        rms_eps: f32,
        // The layer's q|k|v biases on the device (one run matching q|k|v in the act
        // slab), or null.
        qkv_bias: *mut f32,
    ) -> bool {
        let mut chain_ok = true;
        // 1. attn RMSNorm.
        chain_ok = chain_ok
            && unsafe { rmsnorm_dev_f32(&self.stream, ph, pan, phn, 1, d_model, rms_eps).is_ok() };
        // 2. q/k/v projections (device-I/O; weights pre-warmed so no upload) —
        //    one fused MMVQ launch where the kinds allow.
        let qkv = [
            (wq.0, wq.1, wq.2, pq, d_q),
            (wk.0, wk.1, wk.2, pk, d_kv),
            (wv.0, wv.1, wv.2, pv, d_kv),
        ];
        chain_ok = chain_ok && unsafe { self.matvec_packed_dev_io_multi(&qkv, phn, d_model) };
        // 2b. q/k/v biases: q, k and v sit back to back in the act slab and so do the
        //     biases, so one add covers all three (before the norms / RoPE, as on the CPU).
        if !qkv_bias.is_null() {
            chain_ok =
                chain_ok && unsafe { add_f32(&self.stream, pq, qkv_bias, d_q + 2 * d_kv).is_ok() };
        }
        // 3+4. qk-head-norm then RoPE at the device position d_pos[0]. Fuse into ONE
        //       kernel per tensor when both q/k are normed (the device-pos twin of the
        //       host-pos path's fusion; bit-exact). Else separate norm(s) + dpos rope.
        let fuse_qkr = decode_fuse_qknorm_rope_enabled() && has_q_norm && has_k_norm;
        // Fold the K scatter into the K norm-rope when fusing + f16 mirror (see the
        // host-pos path); the dpos kernel reads the column from d_pos so it stays
        // capture-static.
        let fuse_kscatter = fuse_qkr && self.kv_mirror_f16 && decode_fuse_kscatter_enabled();
        let k_mirror = if fuse_kscatter {
            km_base as *mut c_void
        } else {
            std::ptr::null_mut()
        };
        // With the K scatter folded, the V scatter joins too: q / k norm-RoPE and both
        // mirror rows in one launch.
        let fuse_qkv_post = fuse_kscatter && decode_fuse_qkv_post_enabled();
        // No head norms (Llama, Mistral, Qwen2): q / k RoPE and both mirror rows in one
        // launch instead of four (two RoPE, two scatters). Any q|k|v bias was added above.
        let fuse_rope_post = !has_q_norm
            && !has_k_norm
            && self.kv_mirror_f16
            && decode_fuse_kscatter_enabled()
            && decode_fuse_qkv_post_enabled();
        if fuse_rope_post {
            chain_ok = chain_ok
                && unsafe {
                    qkv_rope_scatter_dpos(
                        &self.stream,
                        pq,
                        pk,
                        pv,
                        pif,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        d_pos,
                        km_base as *mut c_void,
                        vm_base as *mut c_void,
                        max_ctx,
                        self.rope_il,
                    )
                    .is_ok()
                };
        } else if fuse_qkv_post {
            chain_ok = chain_ok
                && unsafe {
                    qkv_norm_rope_scatter_dpos(
                        &self.stream,
                        pq,
                        pk,
                        pv,
                        pqn,
                        pkn,
                        pif,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        d_pos,
                        rms_eps,
                        km_base as *mut c_void,
                        vm_base as *mut c_void,
                        max_ctx,
                        self.rope_il,
                    )
                    .is_ok()
                };
        } else if fuse_qkr {
            chain_ok = chain_ok
                && unsafe {
                    qk_norm_rope_f32_dpos(
                        &self.stream,
                        pq,
                        pqn,
                        pif,
                        n_heads,
                        head_dim,
                        d_pos,
                        rms_eps,
                        std::ptr::null_mut(),
                        0,
                        self.rope_il,
                    )
                    .is_ok()
                        && qk_norm_rope_f32_dpos(
                            &self.stream,
                            pk,
                            pkn,
                            pif,
                            n_kv_heads,
                            head_dim,
                            d_pos,
                            rms_eps,
                            k_mirror,
                            max_ctx,
                            self.rope_il,
                        )
                        .is_ok()
                };
        } else {
            if has_q_norm {
                chain_ok = chain_ok
                    && unsafe {
                        qk_head_norm_f32(&self.stream, pq, pqn, n_heads, head_dim, rms_eps).is_ok()
                    };
            }
            if has_k_norm {
                chain_ok = chain_ok
                    && unsafe {
                        qk_head_norm_f32(&self.stream, pk, pkn, n_kv_heads, head_dim, rms_eps)
                            .is_ok()
                    };
            }
            chain_ok = chain_ok
                && unsafe {
                    rope_f32_dpos(
                        &self.stream,
                        pq,
                        n_heads,
                        head_dim,
                        d_pos,
                        pif,
                        self.rope_il,
                    )
                    .is_ok()
                };
            chain_ok = chain_ok
                && unsafe {
                    rope_f32_dpos(
                        &self.stream,
                        pk,
                        n_kv_heads,
                        head_dim,
                        d_pos,
                        pif,
                        self.rope_il,
                    )
                    .is_ok()
                };
        }
        // 5. Scatter the post-RoPE K / plain V into the KV mirror at d_pos[0] — ONE
        //    device kernel each (n_new=1), reading the column from d_pos so the captured
        //    node is static (a per-head memcpy's dst can't be device-read). f16 vs f32
        //    per the shared-mirror dtype (`km_base`/`vm_base` point at the mirror bytes).
        //    The K scatter is skipped when it was folded into the K norm-rope above.
        let kv_f16 = self.kv_mirror_f16;
        if self.kv_mirror_q8 {
            // Q8_0 packed mirror: ONE quantize+store launch writes K AND V at the
            // device position d_pos[0] (int8 codes + per-row f32 absmax scales). The
            // f16/f32 scatter twins can't describe the packed layout and the f16 K/V
            // scatters below are gated off for Q8, so this is the whole store. `base`
            // is unused when d_pos is non-null — the kernel reads the column from it,
            // keeping the captured node static for the capture-once step graph.
            chain_ok = chain_ok
                && unsafe {
                    kv_q8_store_rows(
                        &self.stream,
                        km_base as *mut std::ffi::c_void,
                        vm_base as *mut std::ffi::c_void,
                        pk,
                        pv,
                        1,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        0,
                        d_pos,
                    )
                    .is_ok()
                };
        } else if kv_f16 {
            chain_ok = chain_ok
                && (fuse_kscatter
                    || fuse_rope_post
                    || unsafe {
                        kv_scatter_rows_f16_dpos(
                            &self.stream,
                            km_base as *mut std::ffi::c_void,
                            pk,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            d_pos,
                        )
                        .is_ok()
                    });
            chain_ok = chain_ok
                && (fuse_qkv_post
                    || fuse_rope_post
                    || unsafe {
                        kv_scatter_rows_f16_dpos(
                            &self.stream,
                            vm_base as *mut std::ffi::c_void,
                            pv,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            d_pos,
                        )
                        .is_ok()
                    });
        } else {
            chain_ok = chain_ok
                && unsafe {
                    kv_scatter_rows_f32_dpos(
                        &self.stream,
                        km_base,
                        pk,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        d_pos,
                    )
                    .is_ok()
                };
            chain_ok = chain_ok
                && unsafe {
                    kv_scatter_rows_f32_dpos(
                        &self.stream,
                        vm_base,
                        pv,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        d_pos,
                    )
                    .is_ok()
                };
        }
        // 6. Flash decode over [0, d_pos[0]+1) against the mirror → attn_out.
        if self.kv_mirror_q8 {
            // Q8_0 mirror: int8 codes + per-row f32 scales ride through the Q·K dot
            // and the P·V weighting — no f16/f32 mirror reinterpretation. d_pos is
            // non-null here, so the kernel takes kv_len from d_pos[0]+1 (the
            // pos-independent grid keeps the captured node static); the host kv_len
            // param is only the upper bound it overrides, hence max_ctx.
            chain_ok = chain_ok
                && unsafe {
                    flash_attn_decode_q8kv(
                        &self.stream,
                        pq,
                        km_base as *const std::ffi::c_void,
                        vm_base as *const std::ffi::c_void,
                        pat,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        max_ctx,
                        d_pos,
                        window,
                        softcap,
                    )
                    .is_ok()
                };
        } else if kv_f16 {
            chain_ok = chain_ok
                && unsafe {
                    flash_attn_decode_f16_dpos(
                        &self.stream,
                        pq,
                        km_base as *const std::ffi::c_void,
                        vm_base as *const std::ffi::c_void,
                        pat,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        d_pos,
                        window,
                        softcap,
                    )
                    .is_ok()
                };
        } else {
            chain_ok = chain_ok
                && unsafe {
                    flash_attn_decode_f32_dpos(
                        &self.stream,
                        pq,
                        km_base as *const f32,
                        vm_base as *const f32,
                        pat,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        d_pos,
                        window,
                        softcap,
                    )
                    .is_ok()
                };
        }
        // 7. o projection (device-I/O); 8. fused residual + post-attn RMSNorm.
        chain_ok = chain_ok
            && unsafe { self.matvec_packed_dev_io(wo.0, wo.1, wo.2, pat, po, d_model, d_q) };
        chain_ok = chain_ok
            && unsafe {
                add_rmsnorm_f32(&self.stream, ph, po, ppn, phn2, 1, d_model, rms_eps).is_ok()
            };
        // 8b. Optional dense SwiGLU FFN, device-resident (ffn_out reuses `po`).
        if let Some((wg, wu, wd, _)) = dense_ffn {
            chain_ok = chain_ok
                && unsafe {
                    self.matvec_packed_dev_io_multi(
                        &[
                            (wg.0, wg.1, wg.2, p_gate, d_ff),
                            (wu.0, wu.1, wu.2, p_up, d_ff),
                        ],
                        phn2,
                        d_model,
                    )
                };
            chain_ok = chain_ok
                && unsafe { silu_mul_f32(&self.stream, p_gate, p_up, p_act, d_ff).is_ok() };
            // Fold the residual add into the down matvec (hidden += W_down·act) for
            // Q4_K/Q6_K, dropping the separate add_f32; else matvec + add.
            let folded = decode_fuse_final_add_enabled()
                && unsafe {
                    self.matvec_down_accum_dev_io(wd.0, wd.1, wd.2, p_act, ph, d_model, d_ff)
                };
            if !folded {
                chain_ok = chain_ok
                    && unsafe {
                        self.matvec_packed_dev_io(wd.0, wd.1, wd.2, p_act, po, d_model, d_ff)
                    };
                chain_ok = chain_ok && unsafe { add_f32(&self.stream, ph, po, d_model).is_ok() };
            }
        }
        chain_ok
    }

    /// A MoE layer's FFN inside the decode step, after [`Self::issue_layer_chain_dpos`]
    /// left the post-attention norm in `phn2`: router + top-k → the shared expert (if
    /// any) into `po` → the picked experts' gate/up/silu into `p_gate` (the shared
    /// expert's slot, free by then) → their weighted down rows plus the (gated) shared
    /// output added into `ph`. `tabs` are the layer's device tables of expert gate /
    /// up / down matrix addresses. Every weight is in the cache already
    /// (`step_weights_id`), so nothing here allocates; capture-safe.
    ///
    /// SAFETY: the slab pointers are live and sized for the step (`p_gate`/`p_up`/
    /// `p_act` hold `m.slab_width()` floats, `p_ids`/`p_wts` 16, `p_sscale` 1).
    #[allow(clippy::too_many_arguments)]
    unsafe fn issue_moe_ffn_dpos(
        &mut self,
        m: &StepMoe,
        tabs: (*const c_void, *const c_void, *const c_void),
        ph: *mut f32,
        phn2: *mut f32,
        po: *mut f32,
        p_gate: *mut f32,
        p_up: *mut f32,
        p_act: *mut f32,
        p_ids: *mut c_int,
        p_wts: *mut f32,
        p_sscale: *mut f32,
        d_model: usize,
    ) -> bool {
        let ptr = |k: usize, b: &[u8]| self.cached_weight_ptr(k, b);
        let Some(router) = ptr(m.router.0, m.router.1) else {
            return false;
        };
        let (gate, up, down) = tabs;
        let sel_bias = match m.sel_bias {
            Some((k, b)) => match ptr(k, b) {
                Some(p) => p as *const f32,
                None => return false,
            },
            None => std::ptr::null(),
        };
        let shared_gate = match m.shared_gate {
            Some((k, b)) => match ptr(k, b) {
                Some(p) => p as *const f32,
                None => return false,
            },
            None => std::ptr::null(),
        };
        let mut ok = unsafe {
            moe_route_topk(
                &self.stream,
                phn2,
                router as *const f32,
                sel_bias,
                shared_gate,
                d_model,
                m.routing,
                p_ids,
                p_wts,
                p_sscale,
            )
            .is_ok()
        };
        if let Some((sg, su, sd, sw)) = m.shared {
            ok = ok
                && unsafe {
                    self.matvec_packed_dev_io_multi(
                        &[(sg.0, sg.1, sg.2, p_gate, sw), (su.0, su.1, su.2, p_up, sw)],
                        phn2,
                        d_model,
                    )
                }
                && unsafe { silu_mul_f32(&self.stream, p_gate, p_up, p_act, sw).is_ok() }
                && unsafe { self.matvec_packed_dev_io(sd.0, sd.1, sd.2, p_act, po, d_model, sw) };
        }
        let (kg, kd) = (m.gate_exps.0, m.down_exps.0);
        let top_k = m.routing.top_k;
        ok =
            ok && unsafe {
                moe_step_gate_up(
                    &self.stream,
                    kg,
                    gate,
                    up,
                    p_ids,
                    phn2,
                    p_gate,
                    top_k,
                    m.d_ff,
                    d_model,
                )
                .is_ok()
            } && unsafe {
                moe_step_down(
                    &self.stream,
                    kd,
                    down,
                    p_ids,
                    p_wts,
                    p_gate,
                    if m.shared.is_some() {
                        po
                    } else {
                        std::ptr::null()
                    },
                    if m.shared_gate.is_some() {
                        p_sscale
                    } else {
                        std::ptr::null()
                    },
                    ph,
                    top_k,
                    d_model,
                    m.d_ff,
                )
                .is_ok()
            };
        ok
    }

    /// A host-expert MoE layer's FFN inside the decode step ([`StepMoe::host`]): the
    /// device router + top-k, then a fork that copies the normed row and the picks into
    /// the page-locked `io`, runs the host node `node` (the picked experts on the CPU)
    /// and copies their weighted sum back to `p_y` — while the main stream runs the
    /// shared expert into `po` — then the join adds `p_y` (+ the scaled shared output)
    /// into `ph`. Capture-safe: nothing allocates.
    ///
    /// SAFETY: as [`Self::issue_moe_ffn_dpos`]; `node` is a live `HostMoeNode` over
    /// `io` (`2 * d_model + HOST_MOE_PICKS` floats, page-locked), `p_y` holds `d_model`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn issue_moe_ffn_host_dpos(
        &mut self,
        m: &StepMoe,
        node: *mut c_void,
        io: *mut f32,
        ph: *mut f32,
        phn2: *mut f32,
        po: *mut f32,
        p_gate: *mut f32,
        p_up: *mut f32,
        p_act: *mut f32,
        p_ids: *mut c_int,
        p_sscale: *mut f32,
        p_y: *mut f32,
        d_model: usize,
    ) -> bool {
        let ptr = |k: usize, b: &[u8]| self.cached_weight_ptr(k, b);
        let Some(router) = ptr(m.router.0, m.router.1) else {
            return false;
        };
        let sel_bias = match m.sel_bias {
            Some((k, b)) => match ptr(k, b) {
                Some(p) => p as *const f32,
                None => return false,
            },
            None => std::ptr::null(),
        };
        let shared_gate = match m.shared_gate {
            Some((k, b)) => match ptr(k, b) {
                Some(p) => p as *const f32,
                None => return false,
            },
            None => std::ptr::null(),
        };
        // SAFETY: slab pointers per the caller; the weights are in the cache.
        let mut ok = unsafe {
            moe_route_topk(
                &self.stream,
                phn2,
                router as *const f32,
                sel_bias,
                shared_gate,
                d_model,
                m.routing,
                p_ids,
                p_ids.add(16) as *mut f32,
                p_sscale,
            )
            .is_ok()
        };
        ok = ok
            && unsafe {
                rsl_cuda_moe_host_begin(
                    self.stream.raw(),
                    io,
                    phn2,
                    p_ids as *const c_void,
                    d_model as c_int,
                    HOST_MOE_PICKS as c_int,
                    host_moe_trampoline,
                    node,
                    p_y,
                )
            } == 0;
        if let Some((sg, su, sd, sw)) = m.shared {
            ok = ok
                && unsafe {
                    self.matvec_packed_dev_io_multi(
                        &[(sg.0, sg.1, sg.2, p_gate, sw), (su.0, su.1, su.2, p_up, sw)],
                        phn2,
                        d_model,
                    )
                }
                && unsafe { silu_mul_f32(&self.stream, p_gate, p_up, p_act, sw).is_ok() }
                && unsafe { self.matvec_packed_dev_io(sd.0, sd.1, sd.2, p_act, po, d_model, sw) };
        }
        ok && unsafe {
            rsl_cuda_moe_host_end(
                self.stream.raw(),
                ph,
                p_y,
                if m.shared.is_some() {
                    po
                } else {
                    std::ptr::null()
                },
                if m.shared.is_some() && m.shared_gate.is_some() {
                    p_sscale
                } else {
                    std::ptr::null()
                },
                d_model as c_int,
            )
        } == 0
    }

    /// A MoE layer's FFN over `n` prefill rows, device-resident: one upload of the
    /// normed rows `h` (`[n, d_model]`) and the routing tables, then every routed
    /// expert's gate/up/SwiGLU and down GEMMs back to back over the contiguous run of
    /// rows routed to it (gathered expert-sorted on the device), the shared expert
    /// over all rows, and one combine — each token's picks summed in pick order, plus
    /// `shared_scale[t]` times the shared output — into `out` (`[n, d_model]`), the
    /// one download. The host path paid an upload, a download and a sync around every
    /// expert's every projection.
    ///
    /// Routing (host-computed): `perm[r]` is the token of expert-sorted row `r`,
    /// `combine[t * top_k + j]` the expert-sorted row of token `t`'s pick `j` and
    /// `wts[t * top_k + j]` its weight; `groups` lists each routed expert's
    /// `(first row, row count, matrices)`, rows ascending. `shared` is the shared
    /// expert `(gate, up, down, width)`; `shared_scale` (`[n]`) its per-token scale,
    /// required with it. The GEMM choice follows [`Self::set_prefill_gemm`].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_ffn_prefill(
        &mut self,
        h: &[f32],
        n: usize,
        d_model: usize,
        d_ff: usize,
        top_k: usize,
        perm: &[i32],
        combine: &[i32],
        wts: &[f32],
        groups: &[(usize, usize, MoeExpertMats<'_>)],
        shared: Option<(
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            usize,
        )>,
        shared_scale: Option<&[f32]>,
        out: &mut [f32],
    ) -> bool {
        let nk = n * top_k;
        if n == 0
            || top_k == 0
            || h.len() != n * d_model
            || out.len() != n * d_model
            || perm.len() != nk
            || combine.len() != nk
            || wts.len() != nk
            || shared.is_some() != shared_scale.is_some()
            || shared_scale.is_some_and(|s| s.len() != n)
            || groups.iter().any(|g| g.0 + g.1 > nk)
            || self.stream_window_layers > 0
        {
            return false;
        }
        let l = MoePfLayout::new(
            n,
            top_k,
            groups.len(),
            d_model,
            d_ff,
            shared.map_or(0, |s| s.3),
            true,
        );
        if !Self::ensure_scratch(&mut self.moe_pf_slab, &self.stream, l.total * 4) {
            return false;
        }
        let fb = |v: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
        };
        let ib = |v: &[i32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
        };
        {
            let slab = self.moe_pf_slab.as_mut().unwrap();
            if !slab.upload_at_async(l.x * 4, fb(h))
                || !slab.upload_at_async(l.perm * 4, ib(perm))
                || !slab.upload_at_async(l.comb * 4, ib(combine))
                || !slab.upload_at_async(l.wts * 4, fb(wts))
                || shared_scale.is_some_and(|s| !slab.upload_at_async(l.ss * 4, fb(s)))
            {
                return false;
            }
        }
        let px = self.moe_pf_slab.as_ref().unwrap().f32_ptr_at(l.x);
        // SAFETY: every pointer is inside the slab sized above, on this stream; the
        // weights go through the cache like any prefill GEMM's. The combined rows
        // overwrite X (no longer read).
        unsafe {
            if !self.moe_rows_dev(
                &l, px, n, d_model, d_ff, top_k, groups, None, None, shared, px, false,
            ) {
                return false;
            }
        }
        let ob: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * d_model * 4) };
        self.moe_pf_slab.as_ref().unwrap().download_at(l.x * 4, ob) && consume_error_count() == 0
    }

    /// A MoE layer's FFN over `n` prefill rows that are already on the device — the
    /// device-resident prefill block's FFN: `x` (`[n, d_model]`, the post-attention
    /// normed rows) in, the routed experts' sum plus the scaled shared expert ADDED to
    /// `out` (`[n, d_model]`, the residual stream; written instead with `accum` false —
    /// [`Self::moe_ffn_prefill_rows`]). Router + top-k run on the device
    /// (the decode step's routing, one block per row); only the picks come down, to
    /// sort the rows by expert — each expert's GEMMs need its row count on the host —
    /// and the sort goes back up as `perm` / `combine`. The routing weights and the
    /// shared-expert scale never leave the device. The experts are the per-expert
    /// device copies the decode step and the per-expert matvecs use
    /// ([`StepMoe::expert_slices`]). The slab must be reserved (the block does it).
    ///
    /// # Safety
    /// `x` and `out` are live device pointers on this stream, `[n, d_model]` each.
    unsafe fn moe_ffn_prefill_resident(
        &mut self,
        m: &StepMoe<'_>,
        x: *const f32,
        out: *mut f32,
        n: usize,
        d_model: usize,
        accum: bool,
    ) -> bool {
        let r = m.routing;
        let (top_k, n_exp, d_ff) = (r.top_k, r.n_exp, m.d_ff);
        let nk = n * top_k;
        let l = MoePfLayout::new(
            n,
            top_k,
            n_exp,
            d_model,
            d_ff,
            m.shared.map_or(0, |s| s.3),
            false,
        );
        if n == 0
            || self
                .moe_pf_slab
                .as_ref()
                .map_or(true, |b| b.cap_bytes < l.total * 4)
        {
            return false;
        }
        // Router, selection bias and shared-expert gate row: resident like any weight.
        let mut f32_weight = |w: Option<(usize, &[u8])>| -> Option<*const f32> {
            match w {
                None => Some(std::ptr::null()),
                Some((k, b)) => self
                    .ensure_weight(k, b)
                    .then(|| self.weights[&k].ptr as *const f32),
            }
        };
        let (Some(router), Some(sel_bias), Some(shared_gate)) = (
            f32_weight(Some(m.router)),
            f32_weight(m.sel_bias),
            f32_weight(m.shared_gate),
        ) else {
            return false;
        };
        let (pids, pwts, pss) = {
            let slab = self.moe_pf_slab.as_ref().unwrap();
            (
                slab.f32_ptr_at(l.ids) as *mut c_int,
                slab.f32_ptr_at(l.wts),
                slab.f32_ptr_at(l.ss),
            )
        };
        if unsafe {
            rsl_cuda_moe_route_topk_rows(
                self.stream.raw(),
                x,
                router,
                sel_bias,
                shared_gate,
                n_exp as c_int,
                d_model as c_int,
                top_k as c_int,
                r.sigmoid as c_int,
                r.norm_topk as c_int,
                r.weights_scale,
                pids,
                pwts,
                pss,
                n as c_int,
            )
        } != 0
        {
            return false;
        }
        // Grouped launches throughout: sort on the device too, nothing comes back up.
        let kinds = [m.gate_exps.0, m.up_exps.0, m.down_exps.0];
        let (gu, dn_w8, dn_f32, dn_q4k) = self.moe_grouped_modes(kinds, d_model, d_ff);
        let grouped = gu
            && (dn_w8 || dn_f32 || dn_q4k)
            && n_exp <= 1024
            && self.prefill_moe_dev_sort
            && unsafe { rsl_cuda_moe_grouped_ok(self.stream.raw()) } == 1;
        if m.host.is_some() {
            // A host-expert layer: the block queued the copy of its experts into the
            // staging buffer, read through the staged table. Only the device-sorted
            // grouped launches go through a table — anything else would upload every
            // expert into the weight cache.
            let Some((key, seq)) = self.moe_stage_queued else {
                return false;
            };
            if !grouped || key != m.down_exps.1 {
                return false;
            }
            // The stager's copies must all be queued before the main stream waits on
            // their event (a wait on an event not yet recorded waits for nothing).
            if seq > 0
                && !self
                    .moe_stager
                    .as_ref()
                    .is_some_and(|st| st.wait_queued(seq))
            {
                return false;
            }
            let Some(wt) = self.moe_stage_table(m) else {
                return false;
            };
            // SAFETY: FFI on this cache's live stream.
            if unsafe { rsl_cuda_moe_stage_wait(self.stream.raw()) } != 0 {
                return false;
            }
            let ok = unsafe { self.moe_rows_dev_sorted(m, &l, wt, x, out, n, d_model, accum) };
            // What is queued now is the buffer's last reader, failure or not.
            self.moe_stage_finish();
            return ok;
        }
        if grouped {
            if let Some(wt) = self.moe_layer_table(m) {
                return unsafe { self.moe_rows_dev_sorted(m, &l, wt, x, out, n, d_model, accum) };
            }
        }
        if !stream_sync(&self.stream) {
            return false;
        }
        let mut ids = vec![0i32; nk];
        {
            let ib: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, nk * 4) };
            if !self
                .moe_pf_slab
                .as_ref()
                .unwrap()
                .download_at(l.ids * 4, ib)
            {
                return false;
            }
        }
        // Counting sort of the (row, pick) pairs by expert, rows ascending within one.
        let mut start = vec![0usize; n_exp + 1];
        for &e in &ids {
            if e < 0 || e as usize >= n_exp {
                return false;
            }
            start[e as usize + 1] += 1;
        }
        for e in 0..n_exp {
            start[e + 1] += start[e];
        }
        // perm then combine, back to back as in the slab.
        let mut tables = vec![0i32; 2 * nk];
        let mut fill = start.clone();
        for (i, &e) in ids.iter().enumerate() {
            let row = fill[e as usize];
            fill[e as usize] += 1;
            tables[row] = (i / top_k) as i32;
            tables[nk + i] = row as i32;
        }
        let groups: Vec<(usize, usize, MoeExpertMats<'_>)> = (0..n_exp)
            .filter(|&e| start[e + 1] > start[e])
            .map(|e| {
                let [g, u, d] = m.expert_slices(e);
                (
                    start[e],
                    start[e + 1] - start[e],
                    (
                        (m.gate_exps.0, g.0, g.1),
                        (m.up_exps.0, u.0, u.1),
                        (m.down_exps.0, d.0, d.1),
                    ),
                )
            })
            .collect();
        self.moe_pf_ids.extend_from_slice(&ids);
        let tb: &[u8] =
            unsafe { std::slice::from_raw_parts(tables.as_ptr() as *const u8, tables.len() * 4) };
        // A blocking copy: `tables` is freed when this returns, and an asynchronous copy
        // out of pageable memory may still be reading it then.
        if !self.moe_pf_slab.as_mut().unwrap().upload_at(l.perm * 4, tb) {
            return false;
        }
        unsafe {
            self.moe_rows_dev(
                &l, x, n, d_model, d_ff, top_k, &groups, None, None, m.shared, out, accum,
            )
        }
    }

    /// A MoE layer's FFN over `n` HOST rows `h` (`[n, d_model]`): the routed experts' sum
    /// plus the scaled shared expert written to `out` (`[n, d_model]`) — the prefill of a
    /// per-layer forward (a `SeqModel`: Qwen4), which keeps its residual on the host.
    /// Router, top-k, the sort and the grouped expert GEMMs run exactly as in the prefill
    /// block ([`Self::moe_ffn_prefill_resident`]): a device layer over its experts' device
    /// copies (the ones its per-expert decode matvecs use), a host-expert layer
    /// ([`StepMoe::host`]) by streaming its experts through the staging buffer (the caller
    /// checked [`Self::moe_stage_ready`]). One upload, one download — the host path ran a
    /// GEMM per picked expert and matrix, each with its own host round trip, or the CPU.
    /// False (`out` unspecified) where it does not run: the caller runs the layer's FFN
    /// on the host.
    pub fn moe_ffn_prefill_rows(
        &mut self,
        m: &StepMoe<'_>,
        h: &[f32],
        out: &mut [f32],
        n: usize,
        d_model: usize,
    ) -> bool {
        let r = m.routing;
        if n == 0
            || h.len() != n * d_model
            || out.len() != n * d_model
            || self.stream_window_layers > 0
            || !m.fits(d_model)
            || !m.experts_fit(d_model)
        {
            return false;
        }
        // The rows in at `x` (the host-in layout), the result after everything.
        let l = MoePfLayout::new(
            n,
            r.top_k,
            r.n_exp,
            d_model,
            m.d_ff,
            m.shared.map_or(0, |s| s.3),
            true,
        );
        let o_out = (l.total + 63) & !63;
        if !Self::ensure_scratch(
            &mut self.moe_pf_slab,
            &self.stream,
            (o_out + n * d_model) * 4,
        ) {
            return false;
        }
        let hb: &[u8] = unsafe {
            std::slice::from_raw_parts(h.as_ptr() as *const u8, std::mem::size_of_val(h))
        };
        if !self
            .moe_pf_slab
            .as_mut()
            .unwrap()
            .upload_at_async(l.x * 4, hb)
        {
            return false;
        }
        // A host-expert layer's experts start on their way to the staging buffer.
        if m.host.is_some() && !self.moe_stage_begin(m) {
            return false;
        }
        let (px, po) = {
            let slab = self.moe_pf_slab.as_ref().unwrap();
            (slab.f32_ptr_at(l.x) as *const f32, slab.f32_ptr_at(o_out))
        };
        // SAFETY: `px` / `po` are `[n, d_model]` regions of the slab sized above, past the
        // scratch the FFN uses (its layout without the host rows ends at `l.x`).
        if !unsafe { self.moe_ffn_prefill_resident(m, px, po, n, d_model, false) } {
            // A staged copy the FFN never consumed is let go.
            self.moe_stage_settle();
            return false;
        }
        let ob: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * d_model * 4) };
        self.moe_pf_slab
            .as_ref()
            .unwrap()
            .download_at(o_out * 4, ob)
            && consume_error_count() == 0
    }

    /// [`Self::moe_ffn_prefill_rows`] over DEVICE rows: `x` in, the FFN's output written to
    /// `out` (both `[n, d_model]` on this stream) — a per-layer device forward's MoE layer
    /// (Qwen4's), no host round trip. A host-expert layer's experts stream through the
    /// staging buffer as there (the caller checked [`Self::moe_stage_ready`]). False where
    /// it does not run (`out` unspecified).
    ///
    /// # Safety
    /// `x` and `out` are live, non-overlapping device pointers on this stream, `[n,
    /// d_model]` each.
    pub unsafe fn moe_ffn_prefill_dev(
        &mut self,
        m: &StepMoe<'_>,
        x: *const f32,
        out: *mut f32,
        n: usize,
        d_model: usize,
    ) -> bool {
        let r = m.routing;
        if n == 0 || self.stream_window_layers > 0 || !m.fits(d_model) || !m.experts_fit(d_model) {
            return false;
        }
        let l = MoePfLayout::new(
            n,
            r.top_k,
            r.n_exp,
            d_model,
            m.d_ff,
            m.shared.map_or(0, |s| s.3),
            false,
        );
        if !Self::ensure_scratch(&mut self.moe_pf_slab, &self.stream, l.total * 4) {
            return false;
        }
        if m.host.is_some() && !self.moe_stage_begin(m) {
            return false;
        }
        if !self.moe_ffn_prefill_resident(m, x, out, n, d_model, false) {
            self.moe_stage_settle();
            return false;
        }
        consume_error_count() == 0
    }

    /// The device table of every expert's gate | up | down device pointers of MoE layer
    /// `m` ([`MoeDevTabs`]), resolved (and every expert made resident) when the weight
    /// set changed since it was last checked, uploaded when the pointers moved. `None`
    /// where a weight cannot be made resident or is not 16-aligned (the grouped kernels
    /// load whole 16-byte lines from a weight's base): the host-sorted path then runs.
    fn moe_layer_table(&mut self, m: &StepMoe<'_>) -> Option<*const c_void> {
        let key = m.down_exps.1;
        if let Some((ep, _, Some(b))) = self.moe_pf_tabs.get(&key) {
            if *ep == self.weights_epoch {
                return Some(b.ptr as *const c_void);
            }
        }
        let n = m.routing.n_exp;
        let mut cols: [Vec<u64>; 3] = Default::default();
        for e in 0..n {
            for (c, (k, b)) in m.expert_slices(e).into_iter().enumerate() {
                if !self.ensure_weight(k, b) {
                    return None;
                }
                cols[c].push(self.weights[&k].ptr as u64);
            }
        }
        let ptrs: Vec<u64> = cols.into_iter().flatten().collect();
        if ptrs.iter().any(|p| p % 16 != 0) {
            return None;
        }
        let epoch = self.weights_epoch;
        let ent = self.moe_pf_tabs.entry(key).or_insert((0, Vec::new(), None));
        if ent.1 != ptrs || ent.2.is_none() {
            let bytes: Vec<u8> = ptrs.iter().flat_map(|p| p.to_ne_bytes()).collect();
            // Stream-ordered: launches queued against the old table read it first.
            if !Self::ensure_scratch(&mut ent.2, &self.stream, bytes.len())
                || !ent.2.as_mut().unwrap().upload_at(0, &bytes)
            {
                ent.2 = None;
                return None;
            }
            ent.1 = ptrs;
        }
        ent.0 = epoch;
        Some(ent.2.as_ref().unwrap().ptr as *const c_void)
    }

    /// Reserve the staging buffer host-expert MoE layers ([`StepMoe::host`]) stream their
    /// experts through on a long prefill chunk: `bytes` = the largest such layer's
    /// [`moe_stage_need`] (0 frees it). Called at load, so the prefill chunk sizing that
    /// follows sees the room it takes. `direct`: the experts' host bytes are page-locked
    /// ([`HostRegistration`]) and the copy engine reads them in place; else a stager
    /// thread bounces them through a small page-locked ring ([`MoeStager`]). `false` = no
    /// room: those layers' prefill stays on the host.
    pub fn reserve_moe_stage(&mut self, bytes: usize, direct: bool) -> bool {
        if bytes == 0 {
            self.free_moe_stage();
            return true;
        }
        if !self
            .moe_stage
            .as_ref()
            .is_some_and(|b| b.cap_bytes >= bytes)
        {
            self.free_moe_stage();
            if !Self::ensure_scratch(&mut self.moe_stage, &self.stream, bytes) {
                return false;
            }
        }
        // SAFETY: FFI on this cache's live stream (also makes its device current here,
        // where the stager creates its events).
        if unsafe { rsl_cuda_moe_stage_ensure(self.stream.raw()) } != 0 {
            self.free_moe_stage();
            return false;
        }
        self.moe_stage_direct = direct;
        if !direct && self.moe_stager.is_none() {
            // No stager (no thread / page-locked ring): the copies go pageable, slower.
            self.moe_stager = MoeStager::spawn(self.stream.raw());
        }
        true
    }

    /// The staging buffer's bytes (0 = none reserved).
    pub fn moe_stage_bytes(&self) -> usize {
        self.moe_stage.as_ref().map_or(0, |b| b.cap_bytes)
    }

    /// Whether the prefill block can stream host-expert layer `m`'s experts
    /// ([`StepMoe::host`] set): its shapes, the staging buffer's room, and every expert
    /// launch grouped and device-sorted under the prefill flags set now (the staged
    /// experts are only reachable through a pointer table). Otherwise the caller runs
    /// the layer's FFN on the host.
    pub fn moe_stage_ready(&self, m: &StepMoe<'_>, d_model: usize) -> bool {
        let kinds = [m.gate_exps.0, m.up_exps.0, m.down_exps.0];
        let (gu, dn_w8, dn_f32, dn_q4k) = self.moe_grouped_modes(kinds, d_model, m.d_ff);
        m.host.is_some()
            && m.fits(d_model)
            && m.experts_fit(d_model)
            && gu
            && (dn_w8 || dn_f32 || dn_q4k)
            && self.prefill_moe_dev_sort
            && moe_stage_layout(m).is_some_and(|(_, t)| t <= self.moe_stage_bytes())
            // SAFETY: FFI query on this cache's live stream.
            && unsafe { rsl_cuda_moe_grouped_ok(self.stream.raw()) } == 1
    }

    fn free_moe_stage(&mut self) {
        self.moe_stage_quiesce();
        // Joins the stager (its jobs are done: quiesced above).
        self.moe_stager = None;
        if self.moe_stage.is_some() {
            // Its readers too.
            stream_sync(&self.stream);
        }
        self.moe_stage = None;
    }

    /// Wait until no staging copy is in flight: a queued one is let go, the stager's jobs
    /// are all queued and the copy stream has drained. Before the host tensors the copies
    /// read go away (a model's drop) or the staging buffer is freed.
    pub fn moe_stage_quiesce(&mut self) {
        self.moe_stage_settle();
        if let Some(st) = self.moe_stager.as_ref() {
            st.wait_queued(st.seq);
        }
        if self.moe_stage.is_some() {
            // SAFETY: FFI on this cache's live stream.
            unsafe { rsl_cuda_moe_stage_sync(self.stream.raw()) };
        }
    }

    /// The staged layer's readers are queued on the main stream: record the buffer's free
    /// event after them (the next copy waits on it) and let the stager move on.
    fn moe_stage_finish(&mut self) {
        let Some((_, seq)) = self.moe_stage_queued.take() else {
            return;
        };
        // SAFETY: FFI on this cache's live stream. Without the event the next copy may
        // not overtake what is queued: wait here instead.
        if unsafe { rsl_cuda_moe_stage_release(self.stream.raw()) } != 0 {
            stream_sync(&self.stream);
        }
        if let Some(st) = self.moe_stager.as_ref() {
            st.release(seq);
        }
    }

    /// Let go of a staging copy a block queued and never consumed (it failed before its
    /// FFN): its job must be fully queued before the buffer's free event is recorded, so
    /// the next job's copies cannot start ahead of it.
    fn moe_stage_settle(&mut self) {
        if let (Some((_, seq)), Some(st)) = (self.moe_stage_queued, self.moe_stager.as_ref()) {
            if seq > 0 {
                st.wait_queued(seq);
            }
        }
        self.moe_stage_finish();
    }

    /// Queue the copy of host-expert layer `m`'s expert tensors into the staging buffer,
    /// on the copy stream behind the previous staged layer's GEMMs. The prefill block
    /// calls it before the layer's attention, which the copy then overlaps.
    fn moe_stage_begin(&mut self, m: &StepMoe<'_>) -> bool {
        self.moe_stage_settle();
        let Some((offs, total)) = moe_stage_layout(m) else {
            return false;
        };
        let Some(base) = self
            .moe_stage
            .as_ref()
            .filter(|b| b.cap_bytes >= total)
            .map(|b| b.ptr as usize)
        else {
            return false;
        };
        let srcs = [m.gate_exps.2, m.up_exps.2, m.down_exps.2];
        if !self.moe_stage_direct {
            if let Some(st) = self.moe_stager.as_mut() {
                let segs = (0..3)
                    .map(|i| (base + offs[i], srcs[i].as_ptr() as usize, srcs[i].len()))
                    .collect();
                let Some(seq) = st.submit(segs) else {
                    return false;
                };
                self.moe_stage_queued = Some((m.down_exps.1, seq));
                return true;
            }
        }
        let dst: [*mut c_void; 3] = std::array::from_fn(|i| (base + offs[i]) as *mut c_void);
        let src: [*const c_void; 3] = std::array::from_fn(|i| srcs[i].as_ptr() as *const c_void);
        let bytes: [u64; 3] = std::array::from_fn(|i| srcs[i].len() as u64);
        // SAFETY: the destinations lie inside the staging buffer (layout total checked
        // above); the sources are the layer's host tensors, live for the block.
        let ok = unsafe {
            rsl_cuda_moe_stage_copy(
                self.stream.raw(),
                dst.as_ptr(),
                src.as_ptr(),
                bytes.as_ptr(),
                3,
            )
        } == 0;
        if ok {
            self.moe_stage_queued = Some((m.down_exps.1, 0));
        }
        ok
    }

    /// The pointer table of staged layer `m`: every expert's gate | up | down address in
    /// the staging buffer, in [`Self::moe_layer_table`]'s layout, uploaded once per layer
    /// (the buffer does not move while it is reserved).
    fn moe_stage_table(&mut self, m: &StepMoe<'_>) -> Option<*const c_void> {
        let (offs, _) = moe_stage_layout(m)?;
        let base = self.moe_stage.as_ref()?.ptr as u64;
        let n = m.routing.n_exp;
        let strides = [
            m.gate_exps.2.len() / n,
            m.up_exps.2.len() / n,
            m.down_exps.2.len() / n,
        ];
        let ptrs: Vec<u64> = (0..3)
            .flat_map(|c| (0..n).map(move |e| base + (offs[c] + e * strides[c]) as u64))
            .collect();
        // A key no device-resident layer's table has (tensor data is 2-aligned at least).
        let ent = self
            .moe_pf_tabs
            .entry(m.down_exps.1 | 1)
            .or_insert((0, Vec::new(), None));
        if ent.1 != ptrs || ent.2.is_none() {
            let bytes: Vec<u8> = ptrs.iter().flat_map(|p| p.to_ne_bytes()).collect();
            if !Self::ensure_scratch(&mut ent.2, &self.stream, bytes.len())
                || !ent.2.as_mut().unwrap().upload_at(0, &bytes)
            {
                ent.2 = None;
                return None;
            }
            ent.1 = ptrs;
        }
        Some(ent.2.as_ref().unwrap().ptr as *const c_void)
    }

    /// The device-sorted remainder of [`Self::moe_ffn_prefill_resident`] (the picks are in
    /// the slab): sort the rows by expert into `perm` / `combine` and the grouped
    /// launches' tiles on the device, queue the picks' copy to the host, then the shared
    /// expert-sorted FFN with the layer's pointer table `wt` — no host round trip. Added
    /// into `out` with `accum`, else written.
    ///
    /// # Safety
    /// As [`Self::moe_ffn_prefill_resident`]; `l` is its layout with the picks written.
    #[allow(clippy::too_many_arguments)]
    unsafe fn moe_rows_dev_sorted(
        &mut self,
        m: &StepMoe<'_>,
        l: &MoePfLayout,
        wt: *const c_void,
        x: *const f32,
        out: *mut f32,
        n: usize,
        d_model: usize,
        accum: bool,
    ) -> bool {
        let (top_k, n_exp, d_ff) = (m.routing.top_k, m.routing.n_exp, m.d_ff);
        let nk = n * top_k;
        let max_tiles = nk.div_ceil(16) + n_exp;
        let cut = moe_gu_cf3_cost();
        let (max2, max3) = moe_gu_bounds(nk, n_exp, cut.is_some_and(|c| c.1));
        let (pids, pperm, pcomb, ptiles) = {
            let slab = self.moe_pf_slab.as_ref().unwrap();
            (
                slab.f32_ptr_at(l.ids) as *const c_int,
                slab.f32_ptr_at(l.perm) as *mut c_int,
                slab.f32_ptr_at(l.comb) as *mut c_int,
                slab.f32_ptr_at(l.mt) as *mut c_int,
            )
        };
        // The gate/up lists follow the 16-row tiles in the slab's `mt` region.
        // SAFETY: inside the region (MoePfLayout::mt_floats).
        let (pg2, pg3) = unsafe {
            (
                ptiles.add(4 * max_tiles),
                ptiles.add(4 * (max_tiles + max2)),
            )
        };
        if unsafe {
            rsl_cuda_moe_sort_rows_gu(
                self.stream.raw(),
                pids,
                nk as c_int,
                top_k as c_int,
                n_exp as c_int,
                pperm,
                pcomb,
                ptiles,
                max_tiles as c_int,
                if cut.is_some() {
                    pg2
                } else {
                    std::ptr::null_mut()
                },
                max2 as c_int,
                if cut.is_some() {
                    pg3
                } else {
                    std::ptr::null_mut()
                },
                max3 as c_int,
                cut.map_or(0, |c| c.0) as c_int,
                cut.is_some_and(|c| c.1) as c_int,
            )
        } != 0
        {
            return false;
        }
        self.moe_queue_picks(l, nk);
        let kinds = [m.gate_exps.0, m.up_exps.0, m.down_exps.0];
        let dev = MoeDevTabs {
            wt,
            n_exp,
            tiles: ptiles as *const c_void,
            max_tiles,
            gu: cut.map(|_| (pg2 as *const c_void, max2, pg3 as *const c_void, max3)),
        };
        unsafe {
            self.moe_rows_dev(
                l,
                x,
                n,
                d_model,
                d_ff,
                top_k,
                &[],
                Some(dev),
                Some(kinds),
                m.shared,
                out,
                accum,
            )
        }
    }

    /// Queue the copy of the slab's `nk` picks to the host (a free [`MoePickSlot`]: the
    /// page-locked buffer, then the event). Best effort — it only feeds statistics — and
    /// bounded: past 64 slots in flight the picks are not recorded.
    fn moe_queue_picks(&mut self, l: &MoePfLayout, nk: usize) {
        let i = match self.moe_pf_picks.iter().position(|sl| !sl.pending) {
            Some(i) => i,
            None if self.moe_pf_picks.len() < 64 => {
                // SAFETY: FFI; a null event is checked.
                let ev = unsafe { rsl_cuda_event_create() };
                if ev.is_null() {
                    return;
                }
                self.moe_pf_picks.push(MoePickSlot {
                    buf: None,
                    n: 0,
                    ev,
                    pending: false,
                });
                self.moe_pf_picks.len() - 1
            }
            None => return,
        };
        let sl = &mut self.moe_pf_picks[i];
        let Some(p) = PinnedBuf::ensure(&mut sl.buf, nk * 4) else {
            return;
        };
        // SAFETY: `p` holds >= nk * 4 bytes, page-locked, owned by the slot until it is
        // harvested (the slot stays pending until the copy is done).
        let dst = unsafe { std::slice::from_raw_parts_mut(p as *mut u8, nk * 4) };
        if self
            .moe_pf_slab
            .as_ref()
            .unwrap()
            .download_at_async(l.ids * 4, dst)
            && unsafe { rsl_cuda_event_record(sl.ev, self.stream.raw()) } == 0
        {
            sl.n = nk;
            sl.pending = true;
        }
    }

    /// Which grouped MoE expert launches apply to a layer of these kinds (gate, up, down)
    /// and widths: (gate+up in one launch, the Q8_0 / Q5_0 downs on int8, the Q8_0 / Q5_0
    /// downs on f32, the Q4_K downs on int8). Q4_K downs (Qwen4's experts are Q4_K
    /// throughout) run the gate/up launch's register-direct kernel over its first matrix
    /// alone ([`moe_gemm_q4k_pair`] with no second output) — the same int8 dots and fold as
    /// a dense Q4_K GEMM of those rows.
    fn moe_grouped_modes(
        &self,
        k: [CudaPackedKind; 3],
        d_model: usize,
        d_ff: usize,
    ) -> (bool, bool, bool, bool) {
        let on = self.prefill_moe_grouped;
        let gu = on
            && self.prefill_q4_k_w8a8_tc
            && d_model % 256 == 0
            && k[0] == CudaPackedKind::Q4_K
            && k[1] == CudaPackedKind::Q4_K;
        let legacy = matches!(k[2], CudaPackedKind::Q8_0 | CudaPackedKind::Q5_0);
        let dn_w8 = on && legacy && self.prefill_moe_down_w8a8 && d_ff % 128 == 0;
        let dn_f32 = on
            && d_ff % 32 == 0
            && match k[2] {
                CudaPackedKind::Q8_0 => self.prefill_q8_0_f32,
                CudaPackedKind::Q5_0 => self.prefill_q5_0_f32,
                _ => false,
            };
        let dn_q4k = on
            && self.prefill_q4_k_w8a8_tc
            && d_ff.is_multiple_of(256)
            && k[2] == CudaPackedKind::Q4_K;
        (gu, dn_w8, dn_f32, dn_q4k)
    }

    /// Every routed expert's gate/up -> SwiGLU -> down over its run of the gathered rows
    /// `xp` into `dp` (expert-sorted rows, `[nk, d_model]`). Where `gemm:moe_grouped`
    /// passed and the kinds allow, ONE launch covers all the experts' Q4_K gate and up,
    /// one pass applies SwiGLU, and ONE launch their Q8_0 / Q5_0 downs (on int8 tensor
    /// cores where `gemm:moe_down_w8a8` passed), through a table of the experts' device
    /// weights and their 16-row tiles; a stage that cannot (another kind, pre-sm_80) runs
    /// one expert at a time as before. The table is either built here from `groups` (the
    /// host sort) or `dev` = (every expert's pointers, `n_exp`, the device sort's tiles,
    /// their bound) with `kinds`, `groups` then empty — both stages must be grouped there.
    ///
    /// # Safety
    /// The pointers are live `l` regions of the MoE slab on this stream. `perm` non-null:
    /// `pxp` is the un-gathered input (`[n, d_model]`) and row r is its row `perm[r]` — only
    /// the SwiGLU gate/up launch reads it then.
    #[allow(clippy::too_many_arguments)]
    unsafe fn moe_experts_dev(
        &mut self,
        l: &MoePfLayout,
        groups: &[(usize, usize, MoeExpertMats<'_>)],
        dev: Option<MoeDevTabs>,
        kinds: Option<[CudaPackedKind; 3]>,
        pxp: *const f32,
        perm: *const c_int,
        pg: *mut f32,
        pa: *mut f32,
        pdp: *mut f32,
        d_model: usize,
        d_ff: usize,
        nk: usize,
    ) -> bool {
        let kinds_of = |g: &(usize, usize, MoeExpertMats<'_>)| [g.2 .0 .0, g.2 .1 .0, g.2 .2 .0];
        let first = kinds.or_else(|| groups.first().map(kinds_of));
        let uniform = dev.is_some() || groups.iter().all(|g| Some(kinds_of(g)) == first);
        let (gu_m, dn_w8, dn_f32, dn_q4k) = first.map_or((false, false, false, false), |k| {
            self.moe_grouped_modes(k, d_model, d_ff)
        });
        let gu_grp = uniform && gu_m;
        let dn_grp = uniform && (dn_w8 || dn_f32 || dn_q4k);
        // The device tables both grouped launches read: (gate | up pointers, down
        // pointers, tiles, tile count) and the pointer table's stride.
        let mut grp: Option<(*const c_void, *const c_void, *const c_void, usize)> = None;
        let mut ntab = groups.len();
        if let Some(d) = dev {
            if !(gu_grp && dn_grp) {
                return false;
            }
            ntab = d.n_exp;
            grp = Some((
                d.wt,
                (d.wt as usize + 2 * d.n_exp * 8) as *const c_void,
                d.tiles,
                d.max_tiles,
            ));
        } else if gu_grp || dn_grp {
            // [gate ptrs | up ptrs | down ptrs] by group, then the tiles (16-aligned).
            let ng = groups.len();
            let mut aligned = true;
            let mut tbl: Vec<u8> = Vec::with_capacity(24 * ng + 16 * (nk / 16 + ng + 1));
            for c in 0..3 {
                for g in groups {
                    let w = [g.2 .0, g.2 .1, g.2 .2][c];
                    if !self.ensure_weight(w.1, w.2) {
                        return false;
                    }
                    let p = self.weights[&w.1].ptr as u64;
                    // The grouped kernels load whole 16-byte lines of a weight from its base.
                    aligned &= p % 16 == 0;
                    tbl.extend_from_slice(&p.to_ne_bytes());
                }
            }
            tbl.resize(tbl.len().next_multiple_of(16), 0);
            let tiles_off = tbl.len();
            let n_tiles = moe_expert_tiles(groups.iter().map(|g| (g.0, g.1)), &mut tbl);
            // Blocking: `tbl` is freed on return.
            if aligned {
                if tbl.len() > MoePfLayout::mt_floats(nk, ng) * 4
                    || !self.moe_pf_slab.as_mut().unwrap().upload_at(l.mt * 4, &tbl)
                {
                    return false;
                }
                let base = self.moe_pf_slab.as_ref().unwrap().f32_ptr_at(l.mt) as usize;
                grp = Some((
                    base as *const c_void,
                    (base + 2 * ng * 8) as *const c_void,
                    (base + tiles_off) as *const c_void,
                    n_tiles,
                ));
            }
        }
        // Gate/up -> SwiGLU into `a`: in the GEMM's epilogue (over the device sort's mixed
        // 16- / 24-row records where it wrote them), else the pair launch + silu_mul.
        let mut gu_done = false;
        if let (true, Some((wt, _, tiles, n_tiles))) = (gu_grp, grp) {
            let (t2, n2, t3, n3) = match dev.and_then(|d| d.gu) {
                Some(g) => g,
                None => (tiles, n_tiles, std::ptr::null(), 0),
            };
            match unsafe {
                moe_gemm_q4k_swiglu(
                    &self.stream,
                    wt,
                    ntab,
                    t2,
                    n2,
                    t3,
                    n3,
                    pxp,
                    perm,
                    nk,
                    d_model,
                    d_ff,
                    pa,
                )
            } {
                Ok(true) => gu_done = true,
                // `pxp` is the un-gathered input with a `perm`: nothing else can read it
                // (the caller only passes one where this launch runs).
                Ok(false) if !perm.is_null() => return false,
                Ok(false) => {}
                Err(_) => return false,
            }
        }
        if let (true, false, Some((wt, _, tiles, n_tiles))) = (gu_grp, gu_done, grp) {
            match unsafe {
                moe_gemm_q4k_pair(
                    &self.stream,
                    wt,
                    ntab,
                    tiles,
                    n_tiles,
                    pxp,
                    nk,
                    d_model,
                    d_ff,
                    pg,
                    pa,
                )
            } {
                Ok(true) => {
                    if unsafe {
                        rsl_cuda_silu_mul_f32(self.stream.raw(), pg, pa, pa, (nk * d_ff) as c_int)
                    } != 0
                    {
                        return false;
                    }
                    gu_done = true;
                }
                // The device-sorted path checked availability first: no host groups here.
                Ok(false) if dev.is_some() => return false,
                Ok(false) => {}
                Err(_) => return false,
            }
        }
        // One expert at a time where a stage is not grouped. Both stages so: one hold per
        // expert — its gate and up share one quantization of its rows, and the down
        // projection finds the SwiGLU output quantized.
        let down_per_expert = !dn_grp || grp.is_none();
        for &(start, cnt, (wg, wu, wd)) in groups {
            if cnt == 0 || (gu_done && !down_per_expert) {
                continue;
            }
            let ok = {
                let _hold = QuantHold::arm(&self.stream);
                unsafe {
                    (gu_done
                        || self.ffn_gate_up_act(
                            wg,
                            wu,
                            pxp.add(start * d_model),
                            pg.add(start * d_ff),
                            pa.add(start * d_ff),
                            d_ff,
                            d_model,
                            cnt,
                        ))
                        && (!down_per_expert
                            || self.matvec_packed_batched_dev_io(
                                wd.0,
                                wd.1,
                                wd.2,
                                pa.add(start * d_ff),
                                pdp.add(start * d_model),
                                d_model,
                                d_ff,
                                cnt,
                            ))
                }
            };
            if !ok {
                return false;
            }
        }
        // The downs in one launch, after every expert's SwiGLU output is queued (int8: over
        // the gate/up launch's mixed 16- / 24-row records where the device sort wrote them).
        if let (true, Some((_, wt, tiles, n_tiles))) = (dn_grp, grp) {
            let kind = first.map_or(CudaPackedKind::Q8_0, |k| k[2]);
            if dn_q4k {
                // Q4_K downs: the gate/up launch's kernel over the down table alone, the
                // 16-row tiles (the device sort writes them in every mode).
                return matches!(
                    unsafe {
                        moe_gemm_q4k_pair(
                            &self.stream,
                            wt,
                            ntab,
                            tiles,
                            n_tiles,
                            pa,
                            nk,
                            d_ff,
                            d_model,
                            pdp,
                            std::ptr::null_mut(),
                        )
                    },
                    Ok(true)
                );
            }
            if dn_w8 {
                let (t2, n2, t3, n3) = match dev.and_then(|d| d.gu) {
                    Some(g) => g,
                    None => (tiles, n_tiles, std::ptr::null(), 0),
                };
                match unsafe {
                    moe_gemm_legacy_w8a8(
                        &self.stream,
                        kind,
                        wt,
                        t2,
                        n2,
                        t3,
                        n3,
                        pa,
                        nk,
                        d_ff,
                        d_model,
                        pdp,
                    )
                } {
                    Ok(true) => return true,
                    Ok(false) => {}
                    Err(_) => return false,
                }
            }
            if !dn_f32
                || unsafe {
                    moe_gemm_legacy_f32(
                        &self.stream,
                        kind,
                        wt,
                        tiles,
                        n_tiles,
                        pa,
                        d_ff,
                        d_model,
                        pdp,
                    )
                }
                .is_err()
            {
                return false;
            }
        }
        true
    }

    /// The expert-sorted MoE FFN both prefill entries share, on the device: gather
    /// the rows by `perm`, each routed expert's gate/up/SwiGLU and down GEMMs over its
    /// run of rows, the shared expert over all `n` rows, and the combine (into `out`,
    /// or added to it with `accum`). The routing tables and scratch are `l`'s regions
    /// of the MoE slab.
    ///
    /// # Safety
    /// `x` / `out` are live `[n, d_model]` device pointers on this stream; the slab
    /// holds `l` with its tables filled (stream-ordered).
    #[allow(clippy::too_many_arguments)]
    unsafe fn moe_rows_dev(
        &mut self,
        l: &MoePfLayout,
        x: *const f32,
        n: usize,
        d_model: usize,
        d_ff: usize,
        top_k: usize,
        groups: &[(usize, usize, MoeExpertMats<'_>)],
        dev: Option<MoeDevTabs>,
        kinds: Option<[CudaPackedKind; 3]>,
        shared: Option<(
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            (CudaPackedKind, usize, &[u8]),
            usize,
        )>,
        out: *mut f32,
        accum: bool,
    ) -> bool {
        let nk = n * top_k;
        let (pxp, pg, pa, pdp, psh, pperm, pcomb, pwts, pss) = {
            let slab = self.moe_pf_slab.as_ref().unwrap();
            (
                slab.f32_ptr_at(l.xp),
                slab.f32_ptr_at(l.g),
                slab.f32_ptr_at(l.a),
                slab.f32_ptr_at(l.dp),
                slab.f32_ptr_at(l.sh),
                slab.f32_ptr_at(l.perm) as *const c_int,
                slab.f32_ptr_at(l.comb) as *const c_int,
                slab.f32_ptr_at(l.wts) as *const f32,
                slab.f32_ptr_at(l.ss) as *const f32,
            )
        };
        // Device-sorted with the SwiGLU gate/up launch (the only reader of the gathered rows
        // there): it quantizes the rows straight from `x` through `perm`, no f32 copy.
        // SAFETY: FFI on this cache's stream.
        let fuse = dev.is_some() && unsafe { rsl_cuda_moe_gu_swiglu_ok(self.stream.raw()) } != 0;
        if !fuse
            && unsafe {
                rsl_cuda_moe_gather_rows(
                    self.stream.raw(),
                    x,
                    pperm,
                    pxp,
                    nk as c_int,
                    d_model as c_int,
                )
            } != 0
        {
            return false;
        }
        // The experts never take a path that keeps a repacked copy of the weight (the
        // Q8_0 int8-TC GEMM, Q6_K via Q8_0): one more copy of every expert does not fit
        // beside them — on a 24-layer Qwen1.5-MoE the Q8_0 down repacks alone were 2 GB.
        let saved = (self.prefill_q8_0_w8a8_tc, self.prefill_q6_k_via_q8_0);
        self.prefill_q8_0_w8a8_tc = false;
        self.prefill_q6_k_via_q8_0 = false;
        let ok = unsafe {
            self.moe_experts_dev(
                l,
                groups,
                dev,
                kinds,
                if fuse { x } else { pxp as *const f32 },
                if fuse { pperm } else { std::ptr::null() },
                pg,
                pa,
                pdp,
                d_model,
                d_ff,
                nk,
            )
        };
        (self.prefill_q8_0_w8a8_tc, self.prefill_q6_k_via_q8_0) = saved;
        if !ok {
            return false;
        }
        if let Some((sg, su, sd, sw)) = shared {
            let ok = {
                let _hold = QuantHold::arm(&self.stream);
                unsafe {
                    self.ffn_gate_up_act(sg, su, x, pg, pa, sw, d_model, n)
                        && self
                            .matvec_packed_batched_dev_io(sd.0, sd.1, sd.2, pa, psh, d_model, sw, n)
                }
            };
            if !ok {
                return false;
            }
        }
        unsafe {
            rsl_cuda_moe_combine_rows(
                self.stream.raw(),
                pdp,
                pcomb,
                pwts,
                top_k as c_int,
                if shared.is_some() {
                    psh
                } else {
                    std::ptr::null()
                },
                if shared.is_some() {
                    pss
                } else {
                    std::ptr::null()
                },
                out,
                n as c_int,
                d_model as c_int,
                accum as c_int,
            ) == 0
        }
    }

    /// Drain the cross-layer-resident `hidden` (activation-slab offset 0) to the
    /// host — used when a dense model finishes its device-resident layer run
    /// (loop end) or must fall back to the host path mid-stream (so the stale
    /// host `hidden` is refreshed first). Returns false if the slab isn't present
    /// or the copy failed. `d_model` must match the dims the block ran with.
    pub fn download_resident_hidden_f32(&self, hidden: &mut [f32], d_model: usize) -> bool {
        if hidden.len() != d_model {
            return false;
        }
        let Some(a) = self.attn_act.as_ref() else {
            return false;
        };
        let hb: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(hidden.as_mut_ptr() as *mut u8, d_model * 4) };
        // offset 0 = hidden (see the activation-slab offset tuple).
        a.download_at(0, hb) && consume_error_count() == 0
    }

    /// PREFILL twin of [`Self::download_resident_hidden_f32`] — drain the
    /// cross-layer-resident prefill `hidden` (`[n_new, d_model]`) from the prefill
    /// activation slab (offset 0) to the host. The caller uses it when the
    /// device-resident prefill run ends (before the final norm / LM head) or must
    /// fall back to the host layer body (so the stale host `hidden` is refreshed).
    pub fn download_prefill_resident_hidden_f32(
        &mut self,
        hidden: &mut [f32],
        n_new: usize,
        d_model: usize,
    ) -> bool {
        if hidden.len() != n_new * d_model || n_new == 0 {
            return false;
        }
        if !self.apply_prefill_res_pending(n_new, d_model) {
            return false;
        }
        let Some(a) = self.prefill_act.as_ref() else {
            return false;
        };
        let hb: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(hidden.as_mut_ptr() as *mut u8, n_new * d_model * 4)
        };
        a.download_at(0, hb) && consume_error_count() == 0
    }

    /// Apply an FFN add the last prefill block left pending (`prefill_res_pending`) to the
    /// resident residual, and wait for it — before anything but the next block reads it.
    /// True when nothing was pending.
    fn apply_prefill_res_pending(&mut self, n_new: usize, d_model: usize) -> bool {
        let Some((ks, part)) = self.prefill_res_pending.take() else {
            return true;
        };
        let Some(a) = self.prefill_act.as_ref() else {
            return false;
        };
        let ph = a.f32_ptr_at(0); // `hidden` heads the slab
        let n = (n_new * d_model) as c_int;
        // SAFETY: the slab holds `hidden` and the pending branch for this n_new; kept
        // partials are in the stream's keep buffer.
        let rc = unsafe {
            if ks > 1 {
                rsl_cuda_add_ks_f32(self.stream.raw(), ph, part as *const f32, ks, n)
            } else {
                rsl_cuda_add_f32(self.stream.raw(), ph, part as *const f32, n)
            }
        };
        rc == 0 && stream_sync(&self.stream)
    }

    /// Seed the on-device KV mirror for `layer_idx` with the host cache's prefill
    /// history `[valid, pos)`, so `decode_attn_block_f32`'s `pos > valid` gate passes
    /// once decode starts at `pos = prompt_len` (the mirror begins empty).
    /// `k_cache`/`v_cache` are the layer's host KV slabs, head-major
    /// `[n_kv_heads, max_ctx, head_dim]` (same layout as the mirror), so each head's
    /// missing rows upload as ONE contiguous copy — straight from the slab when its
    /// element type is the mirror's (f16 host + f16 mirror: no conversion at all),
    /// through a vectorized f32<->f16 conversion otherwise. No-op once current. Call
    /// once per layer at the prefill→decode boundary, before the block.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn seed_attn_mirror_f32(
        &mut self,
        layer_idx: usize,
        k_cache: HostKvRef<'_>,
        v_cache: HostKvRef<'_>,
        pos: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_ctx: usize,
        n_layers: usize,
    ) -> bool {
        let d_kv = n_kv_heads * head_dim;
        if layer_idx >= n_layers
            || pos > max_ctx
            || k_cache.len() < d_kv * max_ctx
            || v_cache.len() < d_kv * max_ctx
        {
            return false;
        }
        let mctx = (
            n_layers as u32,
            d_kv as u32,
            max_ctx as u32,
            self.kv_mirror_f16 as u32 | (self.kv_mirror_q8 as u32) << 1,
        );
        if self.attn_mirror_ctx != mctx {
            self.rebuild_attn_mirrors(mctx, n_layers);
        }
        let mirror_f16 = self.kv_mirror_f16;
        let elem = if mirror_f16 { 2 } else { 4 };
        let mir_bytes = d_kv * max_ctx * elem;
        if !Self::ensure_scratch(&mut self.attn_k_mirror[layer_idx], &self.stream, mir_bytes)
            || !Self::ensure_scratch(&mut self.attn_v_mirror[layer_idx], &self.stream, mir_bytes)
        {
            return false;
        }
        let valid = self.attn_valid_len[layer_idx] as usize;
        if valid >= pos {
            return true; // already current
        }
        let n = pos - valid; // rows to upload per head
        for (cache, is_k) in [(k_cache, true), (v_cache, false)] {
            let mirror = if is_k {
                self.attn_k_mirror[layer_idx].as_mut().unwrap()
            } else {
                self.attn_v_mirror[layer_idx].as_mut().unwrap()
            };
            for h in 0..n_kv_heads {
                let at = (h * max_ctx + valid) * head_dim;
                let rows = cache.rows_for_device(at, n * head_dim, mirror_f16);
                if !mirror.upload_at(at * elem, &rows) {
                    return false;
                }
            }
        }
        self.attn_valid_len[layer_idx] = pos as u32;
        consume_error_count() == 0
    }

    /// Grouped Q4_K routed-expert FFN — the MoE tiered-expert DECODE fast path.
    /// Computes `out = Σ_e weight[e] · (Wdown_e · silu(Wgate_e·x) ⊙ (Wup_e·x))`
    /// for all `n_pick` promoted (device-resident) experts in ONE on-device pass
    /// (two batched kernels), instead of the per-expert dispatch's ~17
    /// host↔device round-trips per layer. `x` is uploaded once + `out`
    /// downloaded once; the silu stays on-device, so no per-expert managed-page
    /// migration. The `*_ptrs` are the experts' live device (managed) weight
    /// pointers — Q4_K packed, `gate`/`up` = `[d_ff, d_model]`, `down` =
    /// `[d_model, d_ff]`. `out` is OVERWRITTEN with the routed-expert sum (the
    /// caller adds any shared-expert contribution afterward). Returns false
    /// (caller runs the per-expert path) on bad shape / scratch / kernel
    /// failure, leaving `out` untouched. NOT bit-exact vs the sequential
    /// accumulate (atomicAdd reorders the weighted sum) — verdict + perf gated
    /// by the caller.
    ///
    /// # Safety
    /// Each pointer in `gate_ptrs`/`up_ptrs`/`down_ptrs` is a live
    /// device-accessible (managed/unified) Q4_K weight buffer on this cache's
    /// device, valid for the call, sized for the stated (M,K).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_ffn_grouped_dev_resident(
        &mut self,
        kind: CudaPackedKind,
        x: &[f32],
        gate_ptrs: &[*const c_void],
        up_ptrs: &[*const c_void],
        down_ptrs: &[*const c_void],
        weights: &[f32],
        out: &mut [f32],
        d_model: usize,
        d_ff: usize,
    ) -> bool {
        // Only the warp-cooperative quants have a grouped FFN kernel.
        if !matches!(
            kind,
            CudaPackedKind::Q4_K | CudaPackedKind::Q8_0 | CudaPackedKind::Q6_K
        ) {
            return false;
        }
        let align = kind.k_alignment();
        let n = gate_ptrs.len();
        if n == 0
            || n != up_ptrs.len()
            || n != down_ptrs.len()
            || n != weights.len()
            || x.len() != d_model
            || out.len() != d_model
            || d_model == 0
            || d_ff == 0
            || d_model % align != 0
            || d_ff % align != 0
        {
            return false;
        }
        if gate_ptrs
            .iter()
            .chain(up_ptrs)
            .chain(down_ptrs)
            .any(|p| p.is_null())
        {
            return false;
        }
        let ptr_bytes = std::mem::size_of::<*const c_void>();
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, d_model * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, d_model * 4)
            || !Self::ensure_scratch(&mut self.ff_scratch, &self.stream, n * d_ff * 4)
            || !Self::ensure_scratch(&mut self.ptr_scratch, &self.stream, 3 * n * ptr_bytes)
            || !Self::ensure_scratch(&mut self.wt_scratch, &self.stream, n * 4)
        {
            return false;
        }
        // Upload x.
        let x_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, d_model * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        // Upload the three expert device-ptr arrays packed [gate | up | down].
        // Managed pointers are unified-VA, so their host-side value is the same
        // address the kernel dereferences on-device.
        let mut ptrs: Vec<*const c_void> = Vec::with_capacity(3 * n);
        ptrs.extend_from_slice(gate_ptrs);
        ptrs.extend_from_slice(up_ptrs);
        ptrs.extend_from_slice(down_ptrs);
        let ptr_src: &[u8] =
            unsafe { std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, 3 * n * ptr_bytes) };
        if !self.ptr_scratch.as_mut().unwrap().upload(ptr_src) {
            return false;
        }
        // Upload routing weights.
        let wt_src: &[u8] =
            unsafe { std::slice::from_raw_parts(weights.as_ptr() as *const u8, n * 4) };
        if !self.wt_scratch.as_mut().unwrap().upload(wt_src) {
            return false;
        }
        let base = self.ptr_scratch.as_ref().unwrap().ptr as *const *const c_void;
        let gate_dev = base;
        let up_dev = unsafe { base.add(n) };
        let down_dev = unsafe { base.add(2 * n) };
        let wt_dev = self.wt_scratch.as_ref().unwrap().ptr as *const f32;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let ff_ptr = self.ff_scratch.as_ref().unwrap().ptr as *mut f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: all buffers are live device scratch on this stream sized above;
        // the entry memsets `out`, runs both batched kernels in stream order
        // (kernel 2 reads what kernel 1 wrote), and synchronizes before return.
        // One C entry per warp-cooperative quant; call directly per arm (each
        // returns c_int → the match unifies without a fn-pointer coercion).
        let s = self.stream.raw();
        let (n_c, dm_c, df_c) = (n as c_int, d_model as c_int, d_ff as c_int);
        let rc = unsafe {
            match kind {
                CudaPackedKind::Q4_K => rsl_cuda_moe_ffn_grouped_q4k(
                    s, gate_dev, up_dev, down_dev, wt_dev, x_ptr, ff_ptr, out_ptr, n_c, dm_c, df_c,
                ),
                CudaPackedKind::Q8_0 => rsl_cuda_moe_ffn_grouped_q8_0(
                    s, gate_dev, up_dev, down_dev, wt_dev, x_ptr, ff_ptr, out_ptr, n_c, dm_c, df_c,
                ),
                CudaPackedKind::Q6_K => rsl_cuda_moe_ffn_grouped_q6_k(
                    s, gate_dev, up_dev, down_dev, wt_dev, x_ptr, ff_ptr, out_ptr, n_c, dm_c, df_c,
                ),
                _ => return false, // guarded at entry; unreachable
            }
        };
        if rc != 0 || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, d_model * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// Fused gate+up matvec (decode): one launch computes `gate_out = gate_w @ x`
    /// and `up_out = up_w @ x`, reusing the parity-validated per-format row_dot
    /// (so bit-exact to two separate [`Self::matvec_packed`] calls). Uploads
    /// both weights (keyed separately), stages `x` + a 2*M output slab, downloads
    /// both halves. Returns false (caller runs the two-matvec fallback) on any
    /// bad shape / budget / unsupported kind / kernel failure. Only the formats
    /// with a fused kernel are handled; other kinds return false.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_gate_up_fused(
        &mut self,
        kind: CudaPackedKind,
        gate_key: usize,
        gate_bytes: &[u8],
        up_key: usize,
        up_bytes: &[u8],
        x: &[f32],
        gate_out: &mut [f32],
        up_out: &mut [f32],
        m: usize,
        k: usize,
    ) -> bool {
        if m == 0 || k == 0 || x.len() != k || gate_out.len() != m || up_out.len() != m {
            return false;
        }
        let row_bytes = m * kind.row_bytes(k);
        if k % kind.k_alignment() != 0 || gate_bytes.len() < row_bytes || up_bytes.len() < row_bytes
        {
            return false;
        }
        if !self.ensure_weight(gate_key, gate_bytes) || !self.ensure_weight(up_key, up_bytes) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, 2 * m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let gw_ptr = self.weights[&gate_key].ptr;
        let uw_ptr = self.weights[&up_key].ptr;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        // out_scratch holds [gate_out(M) | up_out(M)]; up starts at element M.
        let gout_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        let uout_ptr = unsafe { gout_ptr.add(m) };
        // SAFETY: gw/uw/x/gout/uout are live device buffers on `self.stream`
        // sized for (M,K) / 2*M; the wrapper synchronizes before returning.
        let res = unsafe {
            match kind {
                CudaPackedKind::Q8_0 => matvec_q8_0_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Q4_K => matvec_q4_k_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Q6_K => matvec_q6_k_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Q5_K => matvec_q5_k_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Iq4_Nl => matvec_iq4_nl_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Iq4_Xs => matvec_iq4_xs_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Iq1_S => matvec_iq1_s_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Iq1_M => matvec_iq1_m_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Iq2_Xxs => matvec_iq2_xxs_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Iq2_Xs => matvec_iq2_xs_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Iq2_S => matvec_iq2_s_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Iq3_Xxs => matvec_iq3_xxs_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Iq3_S => matvec_iq3_s_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                CudaPackedKind::Ptq1_0 => matvec_ptq1_0_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                // No fused kernel for the remaining kinds — caller falls back.
                _ => return false,
            }
        };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        // Download the combined [gate(M) | up(M)] slab and split.
        let mut both = vec![0f32; 2 * m];
        {
            let both_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(both.as_mut_ptr() as *mut u8, 2 * m * 4) };
            if !self.out_scratch.as_ref().unwrap().download(both_bytes) {
                return false;
            }
        }
        gate_out.copy_from_slice(&both[..m]);
        up_out.copy_from_slice(&both[m..2 * m]);
        true
    }

    /// Device-I/O ACCUMULATE matvec for the decode FFN down-projection: `out += W·x`
    /// (Q8_0 repacked path only), folding the FFN final residual (`hidden += ffn_out`)
    /// INTO the down matvec so the separate `add_f32` glue kernel is deleted —
    /// bit-exact. Returns false (caller runs `matvec_packed_dev_io` + `add_f32`) when
    /// the weight isn't Q8_0 / no repack is cached / bad shape.
    ///
    /// # Safety
    /// `x_dev` [k] and `out_dev` [m] are live device f32 buffers on `self.stream`;
    /// `w_bytes` lives for the call.
    #[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
    pub unsafe fn matvec_q8_0_repacked_accum_dev_io(
        &mut self,
        kind: CudaPackedKind,
        weight_key: usize,
        w_bytes: &[u8],
        x_dev: *const f32,
        out_dev: *mut f32,
        m: usize,
        k: usize,
    ) -> bool {
        if !matches!(kind, CudaPackedKind::Q8_0) || m == 0 || k == 0 || k % 32 != 0 {
            return false;
        }
        if w_bytes.len() < m * kind.row_bytes(k) || !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr;
        let rc = rsl_cuda_matvec_q8_0_repacked_accum(
            self.stream.raw(),
            w_ptr,
            x_dev,
            out_dev,
            m as c_int,
            k as c_int,
        );
        rc == 0 && consume_error_count() == 0
    }

    /// Device-I/O fused gate+up matvec for the decode block: one launch computes
    /// `gate_out = gate_w @ x` and `up_out = up_w @ x` reading the activation ONCE,
    /// with `x_ptr`/`gate_out_ptr`/`up_out_ptr` ALREADY device-resident (the decode
    /// activation slab — no stage/download, unlike [`Self::matvec_gate_up_fused`]).
    /// BIT-EXACT to two separate [`Self::matvec_packed_dev_io`] calls (same
    /// per-format row_dot), so the only question is perf (one launch vs two). Only
    /// the common dense quants carry a fused kernel; other kinds / bad shape return
    /// false and the caller runs the two-matvec fallback.
    ///
    /// # Safety
    /// `x_ptr` [k] and `gate_out_ptr`/`up_out_ptr` [m] are live device f32 buffers
    /// on `self.stream`; the weight byte-slices live for the call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matvec_gate_up_fused_dev_io(
        &mut self,
        kind: CudaPackedKind,
        gate_key: usize,
        gate_bytes: &[u8],
        up_key: usize,
        up_bytes: &[u8],
        x_ptr: *const f32,
        gate_out_ptr: *mut f32,
        up_out_ptr: *mut f32,
        m: usize,
        k: usize,
    ) -> bool {
        if m == 0 || k == 0 || x_ptr.is_null() || gate_out_ptr.is_null() || up_out_ptr.is_null() {
            return false;
        }
        let row_bytes = m * kind.row_bytes(k);
        if k % kind.k_alignment() != 0 || gate_bytes.len() < row_bytes || up_bytes.len() < row_bytes
        {
            return false;
        }
        if !self.ensure_weight(gate_key, gate_bytes) || !self.ensure_weight(up_key, up_bytes) {
            return false;
        }
        let gw_ptr = self.weights[&gate_key].ptr;
        let uw_ptr = self.weights[&up_key].ptr;
        // SAFETY: gw/uw are cached device weights sized (M,K); x/gate/up are caller-
        // guaranteed live device buffers on this stream; the wrapper synchronizes.
        let res = match kind {
            CudaPackedKind::Q8_0 => matvec_q8_0_gate_up_fused(
                &self.stream,
                gw_ptr,
                uw_ptr,
                x_ptr,
                gate_out_ptr,
                up_out_ptr,
                m,
                k,
            ),
            CudaPackedKind::Q4_K => matvec_q4_k_gate_up_fused(
                &self.stream,
                gw_ptr,
                uw_ptr,
                x_ptr,
                gate_out_ptr,
                up_out_ptr,
                m,
                k,
            ),
            CudaPackedKind::Q6_K => matvec_q6_k_gate_up_fused(
                &self.stream,
                gw_ptr,
                uw_ptr,
                x_ptr,
                gate_out_ptr,
                up_out_ptr,
                m,
                k,
            ),
            CudaPackedKind::Q5_K => matvec_q5_k_gate_up_fused(
                &self.stream,
                gw_ptr,
                uw_ptr,
                x_ptr,
                gate_out_ptr,
                up_out_ptr,
                m,
                k,
            ),
            // No fused kernel for the remaining kinds → caller falls back.
            _ => return false,
        };
        res.is_ok() && consume_error_count() == 0
    }

    /// Batched packed matvec over `n` input rows. `x` = [N,K] row-major,
    /// `out` = [N,M] row-major. Same semantics as [`Self::matvec_packed`].
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_packed_batched(
        &mut self,
        kind: CudaPackedKind,
        weight_key: usize,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        if m == 0 || k == 0 || n == 0 || x.len() != n * k || out.len() != n * m {
            return false;
        }
        if k % kind.k_alignment() != 0 || w_bytes.len() < m * kind.row_bytes(k) {
            return false;
        }
        if !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, n * k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, n * m * 4)
        {
            return false;
        }
        let prof = phase_prof::enabled();
        let x_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * k * 4) };
        let t_h2d = prof.then(std::time::Instant::now);
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let h2d_ns = t_h2d.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let w_ptr = self.weights[&weight_key].ptr;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        let t_ker = prof.then(std::time::Instant::now);
        // SAFETY: as `matvec_packed`, with x/out sized for N rows.
        if !unsafe {
            self.packed_batched_launch(kind, w_ptr as *const c_void, x_ptr, out_ptr, m, k, n, true)
        } {
            return false;
        }
        if prof {
            unsafe { rsl_cuda_stream_sync(self.stream.raw()) };
        }
        let ker_ns = t_ker.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * m * 4) };
        let t_d2h = prof.then(std::time::Instant::now);
        let ok = self.out_scratch.as_ref().unwrap().download(out_bytes);
        if prof {
            phase_prof::add_batched(
                h2d_ns,
                ker_ns,
                t_d2h.map_or(0, |t| t.elapsed().as_nanos() as u64),
            );
        }
        ok
    }

    /// Device-resident batched packed matvec — the prefill-path analogue of
    /// [`Self::matvec_packed_dev_resident`] (which see for the rationale). The
    /// weight already lives on the device (`w_ptr_dev`, a promoted expert in
    /// managed memory): no `weight_key` lookup, no host→device weight upload.
    /// `w_nbytes` is the allocation length, checked exactly as the uploading
    /// path does. `x` = [N,K] row-major, `out` = [N,M] row-major. Returns false
    /// (caller falls through) on bad shape / scratch / kernel failure, leaving
    /// `out` untouched. Weight ownership stays with the caller's `Tensor`.
    ///
    /// # Safety
    /// `w_ptr_dev` must be a live device-accessible pointer of at least
    /// `w_nbytes` bytes on this cache's device, valid for the call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matvec_packed_batched_dev_resident(
        &mut self,
        kind: CudaPackedKind,
        w_ptr_dev: *const c_void,
        w_nbytes: usize,
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        if m == 0 || k == 0 || n == 0 || x.len() != n * k || out.len() != n * m {
            return false;
        }
        if w_ptr_dev.is_null() {
            return false;
        }
        if k % kind.k_alignment() != 0 || w_nbytes < m * kind.row_bytes(k) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, n * k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, n * m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = w_ptr_dev;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: w is a caller-guaranteed live device buffer; x/out are live
        // device scratch on `self.stream` sized for N rows; the routing is
        // `matvec_packed_batched`'s, minus the GEMMs that keep a repacked copy.
        if !unsafe { self.packed_batched_launch(kind, w_ptr, x_ptr, out_ptr, m, k, n, false) } {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// W4A8 Q4_K DECODE matvec (single row): the lossy, perf-gated int8-
    /// activation decode twin of [`Self::gemm_packed_batched_q4k_w8a8_tc`].
    /// `x` = [K], `out` = [M]. Returns false (caller runs the bit-exact f32
    /// warp matvec) on bad shape / budget / kernel failure.
    pub fn matvec_q4k_w4a8(
        &mut self,
        weight_key: usize,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
    ) -> bool {
        let kind = CudaPackedKind::Q4_K;
        if m == 0 || k == 0 || x.len() != k || out.len() != m {
            return false;
        }
        if k % kind.k_alignment() != 0 || w_bytes.len() < m * kind.row_bytes(k) {
            return false;
        }
        if !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: device buffers sized (M,K)/K/M on self.stream; wrapper syncs.
        let res = unsafe { matvec_q4_k_w4a8(&self.stream, w_ptr, x_ptr, out_ptr, m, k) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// T3a — W8A8 Q8_0 DECODE matvec (single row): the lossy, perf-gated int8-
    /// activation MMVQ-style decode path for Q8_0 (symmetric — no min term).
    /// `x` = [K], `out` = [M]. Returns false (caller runs the bit-exact f32 warp
    /// matvec) on bad shape / budget / kernel failure. Mirrors
    /// [`Self::matvec_q4k_w4a8`]; `K % 32 == 0`.
    pub fn matvec_q8_0_w8a8(
        &mut self,
        weight_key: usize,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
    ) -> bool {
        let kind = CudaPackedKind::Q8_0;
        if m == 0 || k == 0 || x.len() != k || out.len() != m {
            return false;
        }
        if k % kind.k_alignment() != 0 || w_bytes.len() < m * kind.row_bytes(k) {
            return false;
        }
        if !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: device buffers sized (M,K)/K/M on self.stream; wrapper syncs.
        let res = unsafe { matvec_q8_0_w8a8(&self.stream, w_ptr, x_ptr, out_ptr, m, k) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// T3b — W8A8 Q4_0 DECODE matvec (single row): the lossy, perf-gated int8-
    /// activation MMVQ-style decode path for Q4_0 (symmetric — no min term).
    /// Returns false (caller runs the bit-exact f32 warp matvec) on any miss.
    /// Mirrors [`Self::matvec_q8_0_w8a8`]; `K % 32 == 0`.
    pub fn matvec_q4_0_w8a8(
        &mut self,
        weight_key: usize,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
    ) -> bool {
        let kind = CudaPackedKind::Q4_0;
        if m == 0 || k == 0 || x.len() != k || out.len() != m {
            return false;
        }
        if k % kind.k_alignment() != 0 || w_bytes.len() < m * kind.row_bytes(k) {
            return false;
        }
        if !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: device buffers sized (M,K)/K/M on self.stream; wrapper syncs.
        let res = unsafe { matvec_q4_0_w8a8(&self.stream, w_ptr, x_ptr, out_ptr, m, k) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// T3b — W8A8 Q5_0 DECODE matvec (single row). Symmetric (5th bit from qh).
    /// Mirrors [`Self::matvec_q8_0_w8a8`]; `K % 32 == 0`.
    pub fn matvec_q5_0_w8a8(
        &mut self,
        weight_key: usize,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
    ) -> bool {
        let kind = CudaPackedKind::Q5_0;
        if m == 0 || k == 0 || x.len() != k || out.len() != m {
            return false;
        }
        if k % kind.k_alignment() != 0 || w_bytes.len() < m * kind.row_bytes(k) {
            return false;
        }
        if !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: device buffers sized (M,K)/K/M on self.stream; wrapper syncs.
        let res = unsafe { matvec_q5_0_w8a8(&self.stream, w_ptr, x_ptr, out_ptr, m, k) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// Device-resident W4A8 Q4_K decode matvec — the promoted-expert analogue of
    /// [`Self::matvec_q4k_w4a8`]. Weight already on the device (`w_ptr_dev`): no
    /// `weight_key` / no upload. Same lossy int8-activation kernel, so a promoted
    /// Q4_K expert gets the faster decode path (where its verdict/perf gate
    /// passed) without re-upload. Returns false (caller runs the bit-exact f32
    /// dev-resident matvec) on any miss.
    ///
    /// # Safety
    /// `w_ptr_dev` must be a live device-accessible pointer of at least
    /// `w_nbytes` bytes on this cache's device, valid for the call.
    pub unsafe fn matvec_q4k_w4a8_dev_resident(
        &mut self,
        w_ptr_dev: *const c_void,
        w_nbytes: usize,
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
    ) -> bool {
        let kind = CudaPackedKind::Q4_K;
        if m == 0 || k == 0 || x.len() != k || out.len() != m {
            return false;
        }
        if w_ptr_dev.is_null() {
            return false;
        }
        if k % kind.k_alignment() != 0 || w_nbytes < m * kind.row_bytes(k) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = w_ptr_dev;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: w caller-guaranteed live device buffer; x/out device scratch
        // sized K/M; same kernel as the uploading W4A8 matvec.
        let res = unsafe { matvec_q4_k_w4a8(&self.stream, w_ptr, x_ptr, out_ptr, m, k) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// Blackwell FP4 tensor-core batched GEMM (W4A4) — the TC analogue of
    /// [`matvec_packed_batched`](Self::matvec_packed_batched) for NVFP4/MXFP4
    /// weights, routed to the block-scaled `mma.sync` path. Same device-buffer
    /// management (weight uploaded once keyed by `weight_key`, `x` H2D, `out`
    /// D2H) and the SAME `out[n*M + m]` layout, so it is a drop-in for the
    /// scalar batched path when `blackwell_tc_available()`. Returns `false`
    /// (caller falls back to the scalar path) on bad shape / `K % 64 != 0` /
    /// budget / kernel failure, leaving `out` untouched on failure.
    pub fn gemm_fp4_tc(
        &mut self,
        kind: CudaFp4TcKind,
        weight_key: usize,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        // FP4 block geometry: NVFP4 = K/16 × 9B (per-16 E4M3); MXFP4 = K/32 ×
        // 17B (per-32 E8M0). The TC atom also needs K % 64 == 0.
        let (kalign, row_bytes) = match kind {
            CudaFp4TcKind::Nvfp4 => (16usize, (k / 16) * 9),
            CudaFp4TcKind::Mxfp4 => (32usize, (k / 32) * 17),
        };
        if m == 0 || k == 0 || n == 0 || x.len() != n * k || out.len() != n * m {
            return false;
        }
        if k % 64 != 0 || k % kalign != 0 || w_bytes.len() < m * row_bytes {
            return false;
        }
        if !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, n * k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, n * m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: w (M×K FP4 blocks), x (N·K f32), out (N·M f32) are live
        // device buffers on `self.stream`; the wrapper synchronizes.
        let res = unsafe { gemm_fp4_tc_f32(kind, &self.stream, w_ptr, x_ptr, out_ptr, m, n, k) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// Blackwell sm_120a MXFP8 (W8A8) block-scaled tensor-core batched GEMM — the
    /// 8-bit sibling of [`gemm_fp4_tc`](Self::gemm_fp4_tc), over the sm_120
    /// block-scaled MMA. This is DISTINCT from the Hopper `wgmma`
    /// [`gemm_fp8_wgmma`](Self::gemm_fp8_wgmma): same MXFP8 weight format
    /// (K/32 × 33B: 32 E4M3 + 1 E8M0 scale) but a different ISA, selected by
    /// `blackwell_tc_available()` on the dispatch side. Same device-buffer
    /// management + `out[n*M + m]` layout as the FP4 path; `K % 32 == 0`. Returns
    /// `false` (caller falls back to the scalar path) on bad shape / budget /
    /// kernel failure, leaving `out` untouched. WRITE-BLIND: compile-only, no
    /// Blackwell to validate here (gated behind the on-device kernel verdict).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mxfp8_tc(
        &mut self,
        weight_key: usize,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        let row_bytes = (k / 32) * 33;
        if m == 0 || k == 0 || n == 0 || x.len() != n * k || out.len() != n * m {
            return false;
        }
        if k % 32 != 0 || w_bytes.len() < m * row_bytes {
            return false;
        }
        if !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, n * k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, n * m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: as gemm_fp4_tc — live device buffers on self.stream, synced.
        let res = unsafe { gemm_mxfp8_tc_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, n, k) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// Blackwell sm_120a MXFP6 (W6A6) block-scaled tensor-core batched GEMM —
    /// as [`gemm_mxfp8_tc`](Self::gemm_mxfp8_tc) but W in MXFP6 (K/32 × 25B: 32
    /// E3M2 + 1 E8M0 scale). WRITE-BLIND.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mxfp6_tc(
        &mut self,
        weight_key: usize,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        let row_bytes = (k / 32) * 25;
        if m == 0 || k == 0 || n == 0 || x.len() != n * k || out.len() != n * m {
            return false;
        }
        if k % 32 != 0 || w_bytes.len() < m * row_bytes {
            return false;
        }
        if !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, n * k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, n * m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: as gemm_fp4_tc — live device buffers on self.stream, synced.
        let res = unsafe { gemm_mxfp6_tc_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, n, k) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// Hopper sm_90a FP8 `wgmma` tensor-core batched GEMM (MXFP8 W8A8) — the
    /// Hopper analogue of [`gemm_fp4_tc`](Self::gemm_fp4_tc). W is MXFP8
    /// (K/32 × 33B: 32 E4M3 + 1 E8M0 scale), X f32 (quantized to E4M3 on the
    /// fly); K % 32 == 0 (the `wgmma` k-dim). Same device-buffer management +
    /// `out[n*M + m]` layout, so it is a drop-in for the scalar batched path
    /// when `hopper_tc_available()`. `tma` selects the cp.async.bulk-staged
    /// variant. Returns `false` (caller falls back to the scalar path) on bad
    /// shape / budget / kernel failure, leaving `out` untouched on failure.
    /// WRITE-BLIND: compile-only, no GH200 to validate.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_fp8_wgmma(
        &mut self,
        weight_key: usize,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        tma: bool,
    ) -> bool {
        // MXFP8 geometry: K/32 × 33B (32 E4M3 elems + 1 E8M0 scale).
        let row_bytes = (k / 32) * 33;
        if m == 0 || k == 0 || n == 0 || x.len() != n * k || out.len() != n * m {
            return false;
        }
        if k % 32 != 0 || w_bytes.len() < m * row_bytes {
            return false;
        }
        if !self.ensure_weight(weight_key, w_bytes) {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, n * k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, n * m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr;
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: w (M×K MXFP8 blocks), x (N·K f32), out (N·M f32) are live
        // device buffers on `self.stream`; the wrapper synchronizes.
        let res =
            unsafe { gemm_mxfp8_wgmma_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, n, k, tma) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    // ── MoE tiered-expert device-resident TC GEMMs ──────────────────────────
    // Promoted-expert twins of the four tensor-core batched GEMMs above: the
    // weight already lives on the device (`w_ptr_dev`, managed memory), so these
    // skip `weight_key`/`ensure_weight` and the host→device re-upload, feeding
    // the resident pointer to the SAME kernel (identical geometry checks). They
    // close the last batched tradeoff — a promoted NVFP4/MXFP4/MXFP8/MXFP6
    // expert on an already-GPU-placed layer keeps its TC GEMM. Each is
    // verdict-gated at the dispatch (fail-closed: if the kernel is write-blind /
    // unvalidated, its verdict is off and this never runs). `w_ptr_dev` must be
    // a live device buffer of `>= w_nbytes` bytes on this cache's device.

    /// Device-resident [`Self::gemm_fp4_tc`] (NVFP4 / MXFP4, W4A4).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_fp4_tc_dev_resident(
        &mut self,
        kind: CudaFp4TcKind,
        w_ptr_dev: *const c_void,
        w_nbytes: usize,
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        let (kalign, row_bytes) = match kind {
            CudaFp4TcKind::Nvfp4 => (16usize, (k / 16) * 9),
            CudaFp4TcKind::Mxfp4 => (32usize, (k / 32) * 17),
        };
        if m == 0 || k == 0 || n == 0 || x.len() != n * k || out.len() != n * m {
            return false;
        }
        if w_ptr_dev.is_null() || k % 64 != 0 || k % kalign != 0 || w_nbytes < m * row_bytes {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, n * k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, n * m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: w caller-guaranteed live device buffer; x/out device scratch
        // sized N·K / N·M; same kernel as `gemm_fp4_tc`.
        let res =
            unsafe { gemm_fp4_tc_f32(kind, &self.stream, w_ptr_dev, x_ptr, out_ptr, m, n, k) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// Device-resident [`Self::gemm_mxfp8_tc`] (Blackwell MXFP8, W8A8).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_mxfp8_tc_dev_resident(
        &mut self,
        w_ptr_dev: *const c_void,
        w_nbytes: usize,
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        let row_bytes = (k / 32) * 33;
        if m == 0 || k == 0 || n == 0 || x.len() != n * k || out.len() != n * m {
            return false;
        }
        if w_ptr_dev.is_null() || k % 32 != 0 || w_nbytes < m * row_bytes {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, n * k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, n * m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: as gemm_fp4_tc_dev_resident; same kernel as `gemm_mxfp8_tc`.
        let res = unsafe { gemm_mxfp8_tc_f32(&self.stream, w_ptr_dev, x_ptr, out_ptr, m, n, k) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// Device-resident [`Self::gemm_mxfp6_tc`] (Blackwell MXFP6, W6A6).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_mxfp6_tc_dev_resident(
        &mut self,
        w_ptr_dev: *const c_void,
        w_nbytes: usize,
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        let row_bytes = (k / 32) * 25;
        if m == 0 || k == 0 || n == 0 || x.len() != n * k || out.len() != n * m {
            return false;
        }
        if w_ptr_dev.is_null() || k % 32 != 0 || w_nbytes < m * row_bytes {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, n * k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, n * m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: as gemm_fp4_tc_dev_resident; same kernel as `gemm_mxfp6_tc`.
        let res = unsafe { gemm_mxfp6_tc_f32(&self.stream, w_ptr_dev, x_ptr, out_ptr, m, n, k) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// Device-resident [`Self::gemm_fp8_wgmma`] (Hopper MXFP8 wgmma, W8A8).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_fp8_wgmma_dev_resident(
        &mut self,
        w_ptr_dev: *const c_void,
        w_nbytes: usize,
        x: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        tma: bool,
    ) -> bool {
        let row_bytes = (k / 32) * 33;
        if m == 0 || k == 0 || n == 0 || x.len() != n * k || out.len() != n * m {
            return false;
        }
        if w_ptr_dev.is_null() || k % 32 != 0 || w_nbytes < m * row_bytes {
            return false;
        }
        if !Self::ensure_scratch(&mut self.x_scratch, &self.stream, n * k * 4)
            || !Self::ensure_scratch(&mut self.out_scratch, &self.stream, n * m * 4)
        {
            return false;
        }
        let x_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: as gemm_fp4_tc_dev_resident; same kernel as `gemm_fp8_wgmma`.
        let res =
            unsafe { gemm_mxfp8_wgmma_f32(&self.stream, w_ptr_dev, x_ptr, out_ptr, m, n, k, tma) };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }
}

// SAFETY: the cache owns its stream + device buffers and is only ever
// touched by one thread at a time (the accel layer holds it behind a
// mutex). The raw device pointers never alias host memory.
unsafe impl Send for CudaMatvecCache {}
