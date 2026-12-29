//! Apple-Metal / MLX compute kernels for rustllama (the macOS GPU backend).
//!
//! This crate is real-only (no mock/feature gates) and is a first-class
//! peer of the SYCL and CUDA kernel crates: the GPU kernel layer is ALWAYS
//! compiled in, and the backend is selected at engine STARTUP by device
//! detection — never by a cargo feature. The MLX backend is the 4th device
//! tier (beside SYCL, CUDA and CPU); the tuner/placement layer decides
//! actual use, weighted by measured performance and (unified) memory.
//!
//! REAL vs INERT, by target:
//!   * `aarch64-apple-darwin` (Apple Silicon) — the REAL path: a genuine
//!     Metal GPU driven through Apple's MLX (linked via the official mlx-c
//!     C API + hand-written Metal shaders in `mlx/rsl_mlx.mm` / `.metal`).
//!   * Everything else — Windows, Linux, AND Intel macOS (`x86_64-apple-
//!     darwin`, which has no MLX Metal GPU path) — an INERT no-op stub so
//!     the crate links everywhere. `device_count()` returns 0 there → the
//!     engine sees no MLX device and runs on CPU / SYCL / CUDA. build.rs
//!     synthesizes the stub from `mlx/rsl_mlx.def`.
//!
//! The Rust surface below is COMPLETE and compiles unchanged on every
//! target — it is pure FFI (extern decls + safe wrappers). On the stub
//! build the `rsl_mlx_*` symbols resolve to no-ops (return 0), so
//! `device_count()` reports zero devices and the whole backend is inert.
//! The real kernel math lives behind the same FFI names and lands in
//! Phase 1 (`mlx/rsl_mlx.mm` / `.metal`), validated against the CPU
//! reference by the same parity discipline as SYCL/CUDA.
//!
//! APPLE UNIFIED MEMORY (the key architectural difference from CUDA): on
//! Apple Silicon the CPU and GPU share one physical pool, so a Metal
//! `MTLBuffer` with `StorageModeShared` is host-addressable — much closer
//! to SYCL shared USM than to CUDA's separate device memory. The device-
//! resident weight cache below keeps CUDA's shape (upload-once, keyed by
//! host pointer) so dispatch is identical; Phase 1 may collapse the H2D
//! "upload" into a zero-copy wrap of the existing GGUF weight bytes. That
//! optimization is localized to `MlxDeviceBuffer` / the `.mm` allocator.

use std::collections::HashMap;
use std::os::raw::{c_char, c_int, c_longlong, c_void};

/// T4: FNV-1a-64 hash (hex) of this crate's kernel sources, computed by
/// `build.rs` and injected via `cargo:rustc-env=RSL_MLX_KERNEL_HASH`. Folded
/// (with the SYCL/CUDA twins) into `rustllama_tuner::kernel_build_id()` so a
/// Metal/MLX kernel edit re-triggers the first-load verdict self-heal.
pub const KERNEL_HASH: &str = env!("RSL_MLX_KERNEL_HASH");

/// Opaque handle to the C `rsl_mlx_stream` (device + Metal command queue /
/// MLX stream).
#[repr(C)]
struct RslMlxStreamRaw {
    _private: [u8; 0],
}

#[derive(Debug, thiserror::Error)]
pub enum MlxError {
    #[error("MLX device {0} not found")]
    NoSuchDevice(u32),
    #[error("MLX kernel error (code {0})")]
    Kernel(i32),
}

/// One Metal/MLX device's properties.
#[derive(Debug, Clone)]
pub struct MlxDeviceInfo {
    pub name: String,
    pub total_mem_bytes: u64,
    /// Stable, driver-invariant identifier: Metal's `MTLDevice.registryID`
    /// (a `uint64_t` from the IO registry). Metal has no CUDA-style 16-byte
    /// device UUID, so this is the primary fingerprint key on Apple.
    pub registry_id: u64,
    /// 16-byte device UUID for `system_fingerprint()` parity with the
    /// SYCL/CUDA backends. Phase 1 synthesizes it (e.g. `registry_id`
    /// spread over 8 bytes || a name hash); zeroed until then.
    pub uuid: [u8; 16],
}

extern "C" {
    fn rsl_mlx_device_count() -> c_int;
    fn rsl_mlx_device_info(
        idx: c_int,
        name: *mut c_char,
        name_cap: c_int,
        total_mem: *mut u64,
        registry_id: *mut u64,
        uuid: *mut u8,
    ) -> c_int;
    fn rsl_mlx_rmsnorm_f32(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        n_rows: c_int,
        d: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_mlx_matvec_f32(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        m_rows: c_int,
        k_dim: c_int,
    ) -> c_int;
    // P17: Gated-DeltaNet chunked-prefill recurrence over all V-heads (host-copy).
    fn rsl_mlx_delta_net_chunk_f32(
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
    fn rsl_mlx_stream_create(device_index: c_int) -> *mut RslMlxStreamRaw;
    fn rsl_mlx_stream_destroy(s: *mut RslMlxStreamRaw);
    fn rsl_mlx_malloc_from_host(
        s: *mut RslMlxStreamRaw,
        src: *const c_void,
        n_bytes: u64,
    ) -> *mut c_void;
    fn rsl_mlx_malloc_device(s: *mut RslMlxStreamRaw, n_bytes: u64) -> *mut c_void;
    fn rsl_mlx_free(s: *mut RslMlxStreamRaw, dev_ptr: *mut c_void);
    fn rsl_mlx_host_alloc(device_index: c_int, n_bytes: u64) -> *mut c_void;
    fn rsl_mlx_wrap_host(
        s: *mut RslMlxStreamRaw,
        map_base: *const c_void,
        map_len: u64,
        ptr: *const c_void,
        len: u64,
        keepalive: *mut c_void,
        release: Option<unsafe extern "C" fn(*mut c_void)>,
        out_len: *mut u64,
    ) -> *mut c_void;
    fn rsl_mlx_memcpy_h2d(
        s: *mut RslMlxStreamRaw,
        dst_dev: *mut c_void,
        src_host: *const c_void,
        n_bytes: u64,
    ) -> c_int;
    fn rsl_mlx_memcpy_d2h(
        s: *mut RslMlxStreamRaw,
        dst_host: *mut c_void,
        src_dev: *const c_void,
        n_bytes: u64,
    ) -> c_int;
    fn rsl_mlx_matvec_ptq1_0_packed_f32(
        s: *mut RslMlxStreamRaw,
        w_bytes_dev: *const c_void,
        x_dev: *const f32,
        out_dev: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ptq1_0_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w_bytes_dev: *const c_void,
        x_dev: *const f32,
        out_dev: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_hadamard_forward(
        s: *mut RslMlxStreamRaw,
        x_dev: *const f32,
        signs_dev: *const f32,
        out_dev: *mut f32,
        n_elems: c_int,
        block: c_int,
    ) -> c_int;
    // B2 (Kindi rmsfold): device-resident RMSNorm on device pointers (the
    // host-slice `rsl_mlx_rmsnorm_f32` can't feed the next GPU stage). Dispatches
    // the SAME `rsl_mlx_rmsnorm_f32_kernel` on the caller's device buffers — no
    // internal alloc/copy — so the rmsnorm output stays resident for the
    // Hadamard + matvec that follow.
    fn rsl_mlx_rmsnorm_dev(
        s: *mut RslMlxStreamRaw,
        x_dev: *const f32,
        w_dev: *const f32,
        y_dev: *mut f32,
        n_rows: c_int,
        d: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_mlx_matvec_q8_0_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q8_0_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q4_k_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q4_k_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q6_k_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q6_k_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;

    // Additional packed matvecs (K-quants Q5_K/Q2_K/Q8_K/Q3_K, legacy quants
    // Q4_0/Q5_0/Q4_1/Q5_1, IQ family, NVFP4/MXFP4/6/8, PQ2_0). One GPU
    // thread(group) per output row.
    fn rsl_mlx_matvec_q5_k_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q5_k_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q2_k_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q2_k_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q8_k_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q8_k_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;

    // S_K quantized expert matvec kernels (Strata format) for Apple Metal GPUs.
    // Fused decode+matvec with inline superblock decoding during dot product.
    fn rsl_mlx_matvec_sk_s4k(
        s: *mut RslMlxStreamRaw,
        weights: *const u8,
        x: *const f32,
        out: *mut f32,
        n_rows: c_int,
        n_sb_per_row: c_int,
    ) -> c_int;

    fn rsl_mlx_matvec_sk_s8k(
        s: *mut RslMlxStreamRaw,
        weights: *const u8,
        x: *const f32,
        out: *mut f32,
        n_rows: c_int,
        n_sb_per_row: c_int,
    ) -> c_int;

    // FWHT-128 transform for activation rotation before expert forward pass.
    fn rsl_mlx_fwht128(
        s: *mut RslMlxStreamRaw,
        x: *const f32,
        y: *mut f32,
        n128: c_int,
    ) -> c_int;

    fn rsl_mlx_matvec_q4_0_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q4_0_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q5_0_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q5_0_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q4_1_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q4_1_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q5_1_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q5_1_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq4_nl_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq4_nl_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq4_xs_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq4_xs_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq2_xxs_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq2_xxs_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq2_xs_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq2_xs_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq2_s_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq2_s_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq3_xxs_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq3_xxs_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq3_s_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq3_s_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq1_s_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq1_s_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq1_m_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq1_m_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ma2_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ma2_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ma3_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ma3_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ma4_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ma4_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ma5_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ma5_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ma6_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ma6_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ma8_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ma8_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_nvfp4_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_nvfp4_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // OCP Microscaling FP4/FP6/FP8. 32-elem blocks + trailing E8M0 scale
    // byte; K%32==0. MXFP4: 17 B, MXFP6: 25 B, MXFP8: 33 B per block.
    fn rsl_mlx_matvec_mxfp4_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_mxfp4_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_mxfp6_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_mxfp6_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_mxfp8_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_mxfp8_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    // Q3_K + PQ2_0. Q3_K: 110 B/256, K%256==0. PQ2_0: 34 B/128, K%128==0.
    fn rsl_mlx_matvec_q3_k_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q3_k_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_pq2_0_packed_f32(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_pq2_0_packed_f32_batched(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;

    // Fused gate+up matvec (decode): one dispatch computes gate_out + up_out.
    // gw/uw = packed gate/up weights [M,K]; gout/uout = [M] device ptrs.
    fn rsl_mlx_matvec_q8_0_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q4_k_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q6_k_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_q5_k_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq4_nl_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq4_xs_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq1_s_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq1_m_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq2_xxs_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq2_xs_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq2_s_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq3_xxs_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_iq3_s_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_matvec_ptq1_0_packed_f32_gate_up_fused(
        s: *mut RslMlxStreamRaw,
        gw: *const c_void,
        uw: *const c_void,
        x: *const f32,
        gout: *mut f32,
        uout: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;

    // Forward-pass primitives (device-resident, f32).
    fn rsl_mlx_add_rmsnorm_f32(
        s: *mut RslMlxStreamRaw,
        hidden: *mut f32,
        branch: *const f32,
        w: *const f32,
        y_norm: *mut f32,
        n_rows: c_int,
        d: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_mlx_rope_f32(
        s: *mut RslMlxStreamRaw,
        qk: *mut f32,
        n_heads: c_int,
        head_dim: c_int,
        pos: c_int,
        inv_freq: *const f32,
    ) -> c_int;
    fn rsl_mlx_silu_mul_f32(
        s: *mut RslMlxStreamRaw,
        x: *const f32,
        y: *const f32,
        out: *mut f32,
        n: c_int,
    ) -> c_int;
    // P6-fusions (write-blind mirrors of the SYCL fused f32 kernels).
    fn rsl_mlx_rmsnorm_matvec_f32(
        s: *mut RslMlxStreamRaw,
        x: *const f32,
        wnorm: *const f32,
        wmat: *const f32,
        y: *mut f32,
        n_rows: c_int,
        k: c_int,
        m: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_mlx_down_residual_f32(
        s: *mut RslMlxStreamRaw,
        ff: *const f32,
        wmat: *const f32,
        resid: *const f32,
        y: *mut f32,
        n_rows: c_int,
        k: c_int,
        m: c_int,
    ) -> c_int;
    fn rsl_mlx_embedding_lookup_f32(
        s: *mut RslMlxStreamRaw,
        table: *const f32,
        ids: *const c_int,
        out: *mut f32,
        n_ids: c_int,
        d: c_int,
    ) -> c_int;
    fn rsl_mlx_flash_attn_decode_f32(
        s: *mut RslMlxStreamRaw,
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
    // GPU paged attention (Phase F): block-table flash-decode against the
    // whole-pool F32 device mirror. `block_table` = [ceil(kv_len/page_size)] i32.
    fn rsl_mlx_flash_attn_decode_paged_f32(
        s: *mut RslMlxStreamRaw,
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
        // SWA window (0=full causal) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
    ) -> c_int;
    fn rsl_mlx_flash_attn_prefill_f32(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_prefill_f16kv(
        s: *mut RslMlxStreamRaw,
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
    ) -> c_int;
    fn rsl_mlx_flash_decode_split(
        s: *mut RslMlxStreamRaw,
        q: *const f32,
        k: *const c_void,
        v: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        window: c_int,
        softcap: f32,
        kvh: c_int,
        sets: c_int,
    ) -> c_int;

    // Quantized-KV flash attention (F32 Q/out, packed K/V dequantized on the
    // fly). K/V are packed-byte device pointers.
    fn rsl_mlx_flash_attn_decode_q4_0(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_prefill_q4_0(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_decode_nvfp4(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_prefill_nvfp4(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_decode_mxfp4(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_prefill_mxfp4(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_decode_mxfp6(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_prefill_mxfp6(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_decode_mxfp8(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_prefill_mxfp8(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_decode_tq(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_prefill_tq(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_decode_q8_0(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_flash_attn_prefill_q8_0(
        s: *mut RslMlxStreamRaw,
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
    fn rsl_mlx_argmax_f32(
        s: *mut RslMlxStreamRaw,
        logits: *const f32,
        vocab: c_int,
        out_idx: *mut c_int,
    ) -> c_int;

    // Feature 1c: device-resident DECODE attention block (one command buffer).
    // wq/wk/wv/wo + wg/wu/wd + k_mirror/v_mirror are DEVICE pointers; norms/
    // inv_freq + hidden/h_norm2/k_row/v_row are HOST f32. kq/kk/kv_kind/ko +
    // kg/ku/kd are weight format codes (0=Q4_K, 1=Q8_0). The gate/up/down weights
    // + d_ff are the OPTIONAL fused dense SwiGLU FFN (null + d_ff<=0 ⇒
    // attention-only); `ffn_ran` (nullable) receives 1 when the device FFN ran.
    // Returns 1 on success, 0 on decline.
    #[allow(clippy::too_many_arguments)]
    fn rsl_mlx_decode_attn_block_f32(
        s: *mut RslMlxStreamRaw,
        wq_dev: *const c_void,
        kq: c_int,
        wk_dev: *const c_void,
        kk: c_int,
        wv_dev: *const c_void,
        kv_kind: c_int,
        wo_dev: *const c_void,
        ko: c_int,
        wg_dev: *const c_void,
        kg: c_int,
        wu_dev: *const c_void,
        ku: c_int,
        wd_dev: *const c_void,
        kd: c_int,
        d_ff: c_int,
        ffn_ran: *mut c_int,
        attn_norm: *const f32,
        ffn_norm: *const f32,
        inv_freq: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        bq: *const f32,
        bk: *const f32,
        bv: *const f32,
        post_attn_norm: *const f32,
        post_ffn_norm: *const f32,
        act: c_int,
        hidden: *mut f32,
        h_norm2: *mut f32,
        k_row: *mut f32,
        v_row: *mut f32,
        k_mirror: *mut c_void,
        v_mirror: *mut c_void,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        d_model: c_int,
        pos: c_int,
        max_ctx: c_int,
        kv_len: c_int,
        rms_eps: f32,
        // Per-layer SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off).
        window: c_int,
        softcap: f32,
        // Non-zero: q / k are stored with INTERLEAVED rotation pairs (2j, 2j + 1).
        rope_il: c_int,
        // Chain: continue the stream's open command buffer (residual in its chain
        // buffer) / leave this layer's open; `chained` receives 1 when it was left open.
        chain_in: c_int,
        chain_out: c_int,
        chained: *mut c_int,
    ) -> c_int;

    fn rsl_mlx_decode_block_drain(
        s: *mut RslMlxStreamRaw,
        hidden: *mut f32,
        d_model: c_int,
    ) -> c_int;

    #[allow(clippy::too_many_arguments)]
    fn rsl_mlx_decode_chain_head(
        s: *mut RslMlxStreamRaw,
        hidden: *mut f32,
        d_model: c_int,
        norm_w: *const f32,
        eps: f32,
        code: c_int,
        head_w: *const c_void,
        vocab: c_int,
        logits: *mut f32,
    ) -> c_int;

    // The pipelined decode (see `pipe_embed` .. `pipe_argmax`).
    #[allow(clippy::too_many_arguments)]
    fn rsl_mlx_pipe_embed(
        s: *mut RslMlxStreamRaw,
        code: c_int,
        table: *const c_void,
        vocab: c_int,
        d_model: c_int,
        scale: f32,
        slot: c_int,
        tok: c_int,
        bank: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn rsl_mlx_pipe_head(
        s: *mut RslMlxStreamRaw,
        hidden: *mut f32,
        norm_w: *const f32,
        eps: f32,
        code: c_int,
        head_w: *const c_void,
        vocab: c_int,
        d_model: c_int,
        logit_scale: f32,
        out_slot: c_int,
        handle: c_int,
        samp: *const PipeSampleArgs,
    ) -> c_int;
    fn rsl_mlx_pipe_wait(
        s: *mut RslMlxStreamRaw,
        handle: c_int,
        slot: c_int,
        tok: *mut u32,
    ) -> c_int;
    fn rsl_mlx_pipe_logits(
        s: *mut RslMlxStreamRaw,
        handle: c_int,
        d_model: c_int,
        vocab: c_int,
        out: *mut f32,
    ) -> c_int;
    fn rsl_mlx_pipe_argmax(
        s: *mut RslMlxStreamRaw,
        x: *const f32,
        n: c_int,
        scale: f32,
        out: *mut u32,
    ) -> c_int;
    fn rsl_mlx_pipe_sample(
        s: *mut RslMlxStreamRaw,
        x: *const f32,
        n: c_int,
        scale: f32,
        samp: *const PipeSampleArgs,
        out: *mut u32,
    ) -> c_int;

    // A MoE layer's decode FFN opening a decode chain (see `moe_ffn_f32`).
    #[allow(clippy::too_many_arguments)]
    fn rsl_mlx_moe_ffn_f32(
        s: *mut RslMlxStreamRaw,
        x: *const f32,
        hidden: *const f32,
        d_model: c_int,
        n_routed: c_int,
        d_ff: c_int,
        wg: *const *const c_void,
        wu: *const *const c_void,
        kgu: c_int,
        wd: *const *const c_void,
        kd: c_int,
        w_routed: *const f32,
        sh_d_ff: c_int,
        wg_s: *const c_void,
        wu_s: *const c_void,
        kgu_s: c_int,
        wd_s: *const c_void,
        kd_s: c_int,
        w_shared: f32,
        act: c_int,
    ) -> c_int;

    // The device-routed MoE decode FFN (see `moe_ffn_routed_f32`).
    fn rsl_mlx_decode_block_next_moe(s: *mut RslMlxStreamRaw);
    fn rsl_mlx_decode_block_fetch_ffn_in(s: *mut RslMlxStreamRaw, out: *mut f32, n: c_int)
        -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn rsl_mlx_moe_ffn_routed_f32(
        s: *mut RslMlxStreamRaw,
        d_model: c_int,
        n_exp: c_int,
        top_k: c_int,
        w_router: *const c_void,
        router_f16: c_int,
        sel_bias: *const f32,
        gating_sigmoid: c_int,
        norm_topk: c_int,
        w_scale: f32,
        d_ff: c_int,
        wg: *const c_void,
        wu: *const c_void,
        kgu: c_int,
        stride_gu: u64,
        wd: *const c_void,
        kd: c_int,
        stride_d: u64,
        sh_d_ff: c_int,
        wg_s: *const c_void,
        wu_s: *const c_void,
        kgu_s: c_int,
        wd_s: *const c_void,
        kd_s: c_int,
        w_shgate: *const c_void,
        shgate_f16: c_int,
        act: c_int,
        dry_run: c_int,
    ) -> c_int;

    // The device-routed MoE prefill FFN (see `moe_prefill_routed_f32`).
    #[allow(clippy::too_many_arguments)]
    fn rsl_mlx_moe_prefill_routed_f32(
        s: *mut RslMlxStreamRaw,
        n_tok: c_int,
        d_model: c_int,
        n_exp: c_int,
        top_k: c_int,
        w_router: *const c_void,
        router_f16: c_int,
        sel_bias: *const c_void,
        gating_sigmoid: c_int,
        norm_topk: c_int,
        w_scale: f32,
        d_ff: c_int,
        wg: *const c_void,
        wu: *const c_void,
        kgu: c_int,
        stride_gu: u64,
        wd: *const c_void,
        kd: c_int,
        stride_d: u64,
        sh_d_ff: c_int,
        wg_s: *const c_void,
        wu_s: *const c_void,
        kgu_s: c_int,
        wd_s: *const c_void,
        kd_s: c_int,
        w_shgate: *const c_void,
        shgate_f16: c_int,
        act: c_int,
        dry_run: c_int,
    ) -> c_int;

    // The device-resident PREFILL block (see `prefill_block_f32`).
    #[allow(clippy::too_many_arguments)]
    fn rsl_mlx_prefill_block_f32(
        s: *mut RslMlxStreamRaw,
        wq_dev: *const c_void,
        kq: c_int,
        wk_dev: *const c_void,
        kk: c_int,
        wv_dev: *const c_void,
        kv_kind: c_int,
        wo_dev: *const c_void,
        ko: c_int,
        wg_dev: *const c_void,
        kg: c_int,
        wu_dev: *const c_void,
        ku: c_int,
        wd_dev: *const c_void,
        kd: c_int,
        d_ff: c_int,
        attn_norm: *const f32,
        ffn_norm: *const f32,
        inv_freq: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        bq: *const f32,
        bk: *const f32,
        bv: *const f32,
        post_attn_norm: *const f32,
        post_ffn_norm: *const f32,
        act: c_int,
        hidden: *mut f32,
        k_mirror: *mut c_void,
        v_mirror: *mut c_void,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        d_model: c_int,
        kv_len_base: c_int,
        n_new: c_int,
        max_ctx: c_int,
        rms_eps: f32,
        window: c_int,
        softcap: f32,
        rope_il: c_int,
        hidden_resident: c_int,
        keep_hidden: c_int,
    ) -> c_int;

    fn rsl_mlx_prefill_block_fetch(
        s: *mut RslMlxStreamRaw,
        hidden: *mut f32,
        n_elems: core::ffi::c_long,
    ) -> c_int;

    fn rsl_mlx_prefill_block_fetch_ffn_in(
        s: *mut RslMlxStreamRaw,
        out: *mut f32,
        n_elems: core::ffi::c_long,
    ) -> c_int;

    fn rsl_mlx_prefill_settle(s: *mut RslMlxStreamRaw) -> c_int;

    #[allow(clippy::too_many_arguments)]
    fn rsl_mlx_moe_prefill_f32(
        s: *mut RslMlxStreamRaw,
        n_tok: c_int,
        d_model: c_int,
        d_ff: c_int,
        top_k: c_int,
        perm: *const i32,
        combine: *const i32,
        wts: *const f32,
        n_groups: c_int,
        g_first: *const i32,
        g_rows: *const i32,
        wg: *const *const c_void,
        wu: *const *const c_void,
        kgu: c_int,
        wd: *const *const c_void,
        kd: c_int,
        sh_d_ff: c_int,
        wg_s: *const c_void,
        wu_s: *const c_void,
        kgu_s: c_int,
        wd_s: *const c_void,
        kd_s: c_int,
        shared_scale: *const f32,
        act: c_int,
        wg_base: *const c_void,
        wu_base: *const c_void,
        wd_base: *const c_void,
        stride_gu: u64,
        stride_d: u64,
        g_exp: *const i32,
        n_exp: c_int,
    ) -> c_int;

    fn rsl_mlx_consume_error_count() -> c_int;

    // Fast kernels (mlx/rsl_mlx_fast.metal). See `set_fast_mask`.
    fn rsl_mlx_fast_set_mask(mask: c_longlong);
    fn rsl_mlx_fast_get_mask() -> c_longlong;
    fn rsl_mlx_fast_available(s: *mut RslMlxStreamRaw) -> c_longlong;
    fn rsl_mlx_fast_set_bf16_mask(mask: c_int);
    fn rsl_mlx_fast_get_bf16_mask() -> c_int;
    fn rsl_mlx_fast_set_bx(on: c_int);
    fn rsl_mlx_fast_get_bx() -> c_int;
    fn rsl_mlx_fast_bf16_available(s: *mut RslMlxStreamRaw) -> c_int;
    fn rsl_mlx_fast_matvec(
        s: *mut RslMlxStreamRaw,
        fmt: c_int,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_bench_mm(
        s: *mut RslMlxStreamRaw,
        code: c_int,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
        iters: c_int,
    ) -> core::ffi::c_longlong;

    // The hybrid forward's ops (mlx/rsl_mlx_hyb.metal + the base kernels). See [`hyb`].
    fn rsl_mlx_hyb_available(s: *mut RslMlxStreamRaw) -> c_int;
    fn rsl_mlx_hyb_begin(s: *mut RslMlxStreamRaw) -> c_int;
    fn rsl_mlx_hyb_end(s: *mut RslMlxStreamRaw) -> c_int;
    fn rsl_mlx_hyb_rmsnorm(
        s: *mut RslMlxStreamRaw,
        x: *mut f32,
        branch: *const f32,
        w: *const f32,
        y: *mut f32,
        n: c_int,
        d: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_mlx_hyb_add(
        s: *mut RslMlxStreamRaw,
        dst: *mut f32,
        src: *const f32,
        len: c_int,
    ) -> c_int;
    fn rsl_mlx_hyb_silu_mul(
        s: *mut RslMlxStreamRaw,
        g: *const f32,
        u: *const f32,
        out: *mut f32,
        len: c_int,
    ) -> c_int;
    fn rsl_mlx_hyb_mm(
        s: *mut RslMlxStreamRaw,
        w: *const c_void,
        code: c_int,
        x: *const f32,
        y: *mut f32,
        m: c_int,
        k: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_hyb_group(s: *mut RslMlxStreamRaw, on: c_int);
    fn rsl_mlx_hyb_conv_silu(
        s: *mut RslMlxStreamRaw,
        x: *const f32,
        w: *const f32,
        state: *mut f32,
        out: *mut f32,
        n: c_int,
        c: c_int,
        k: c_int,
    ) -> c_int;
    fn rsl_mlx_hyb_delta_rule(
        s: *mut RslMlxStreamRaw,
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
    ) -> c_int;
    fn rsl_mlx_hyb_gated_rmsnorm(
        s: *mut RslMlxStreamRaw,
        o: *mut f32,
        z: *const f32,
        w: *const f32,
        rows: c_int,
        width: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_mlx_hyb_attn_post(
        s: *mut RslMlxStreamRaw,
        qg: *const f32,
        k: *const f32,
        v: *const f32,
        qn: *const f32,
        kn: *const f32,
        inv: *const f32,
        q: *mut f32,
        km: *mut u16,
        vm: *mut u16,
        kst: *mut f32,
        vst: *mut f32,
        sst: c_int,
        shs: c_int,
        n: c_int,
        nh: c_int,
        nkv: c_int,
        hd: c_int,
        rd: c_int,
        cap: c_int,
        pos0: c_int,
        eps: f32,
    ) -> c_int;
    fn rsl_mlx_hyb_attn(
        s: *mut RslMlxStreamRaw,
        q: *const f32,
        km: *const u16,
        vm: *const u16,
        out: *mut f32,
        nh: c_int,
        nkv: c_int,
        hd: c_int,
        cap: c_int,
        pos0: c_int,
        n: c_int,
    ) -> c_int;
    fn rsl_mlx_hyb_attn_gate(
        s: *mut RslMlxStreamRaw,
        a: *mut f32,
        qg: *const f32,
        n: c_int,
        nh: c_int,
        hd: c_int,
    ) -> c_int;
}

/// The hybrid (Gated DeltaNet + gated attention: `qwen35`) device forward's ops
/// (`mlx/rsl_mlx_hyb.metal`, an optional metallib, plus the base library's norms, adds and
/// packed matvecs), driven by rustllama-models' `llama_arch/hybrid_mlx.rs`. A forward's ops
/// are ENCODED between [`hyb::begin`] and [`hyb::end`] into one command buffer, which `end`
/// commits and waits for once. Every op returns true where it was encoded; false = declined
/// (a shape or format it does not take, no forward open, a pointer no registered buffer
/// holds) — the caller still calls `end`, then runs the host forward. All pointers must be
/// device buffers allocated on `s` (interior addresses allowed), sized for the shapes given.
/// Off Apple Silicon every op declines. WRITE-BLIND (never compiled with `xcrun metal`).
pub mod hyb {
    use super::*;

    fn i(v: usize) -> c_int {
        v.min(c_int::MAX as usize) as c_int
    }

    /// Every hybrid pipeline builds on `s`'s device.
    pub fn available(s: &MlxStream) -> bool {
        // SAFETY: FFI on a live stream.
        unsafe { rsl_mlx_hyb_available(s.raw()) == 1 }
    }

    /// Open a forward's command buffer.
    pub fn begin(s: &MlxStream) -> bool {
        // SAFETY: FFI on a live stream.
        unsafe { rsl_mlx_hyb_begin(s.raw()) == 0 }
    }

    /// Commit what the forward encoded and wait; false = the GPU failed (or none was open).
    pub fn end(s: &MlxStream) -> bool {
        // SAFETY: FFI on a live stream.
        unsafe { rsl_mlx_hyb_end(s.raw()) == 0 }
    }

    /// `y = rmsnorm(x) w` over `n` rows of `d`; with `branch`, `x += branch` first (`y` may
    /// be `branch`).
    ///
    /// # Safety
    /// See the module docs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rmsnorm(
        s: &MlxStream,
        x: *mut f32,
        branch: *const f32,
        w: *const f32,
        y: *mut f32,
        n: usize,
        d: usize,
        eps: f32,
    ) -> bool {
        rsl_mlx_hyb_rmsnorm(s.raw(), x, branch, w, y, i(n), i(d), eps) == 0
    }

    /// `dst += src` over `len` floats.
    ///
    /// # Safety
    /// See the module docs.
    pub unsafe fn add(s: &MlxStream, dst: *mut f32, src: *const f32, len: usize) -> bool {
        rsl_mlx_hyb_add(s.raw(), dst, src, i(len)) == 0
    }

    /// `out = silu(g) * u` over `len` floats (`out` may be `g`).
    ///
    /// # Safety
    /// See the module docs.
    pub unsafe fn silu_mul(
        s: &MlxStream,
        g: *const f32,
        u: *const f32,
        out: *mut f32,
        len: usize,
    ) -> bool {
        rsl_mlx_hyb_silu_mul(s.raw(), g, u, out, i(len)) == 0
    }

    /// `y[n][m] = W x` over `n` rows of `k`, `W` a block-format weight (`code`: the shared
    /// block-format codes, rustllama-kernels-common's `BlockFmt`).
    ///
    /// # Safety
    /// See the module docs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mm(
        s: &MlxStream,
        w: *const c_void,
        code: i32,
        x: *const f32,
        y: *mut f32,
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        rsl_mlx_hyb_mm(s.raw(), w, code, x, y, i(m), i(k), i(n)) == 0
    }

    /// Open (`on`) / close a group: the dispatches inside read only what came before it
    /// and write apart, so the concurrent encoder puts no barrier between them.
    pub fn group(s: &MlxStream, on: bool) {
        // SAFETY: FFI on a live stream (a flag on it).
        unsafe { rsl_mlx_hyb_group(s.raw(), c_int::from(on)) }
    }

    /// The causal depthwise conv + SiLU over `n` rows of `c` channels, `k` (2..=5) taps.
    ///
    /// # Safety
    /// See the module docs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_silu(
        s: &MlxStream,
        x: *const f32,
        w: *const f32,
        state: *mut f32,
        out: *mut f32,
        n: usize,
        c: usize,
        k: usize,
    ) -> bool {
        rsl_mlx_hyb_conv_silu(s.raw(), x, w, state, out, i(n), i(c), i(k)) == 0
    }

    /// The gated delta rule a row at a time over `n` conv'd rows (`qk` 64 / 128).
    ///
    /// # Safety
    /// See the module docs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta_rule(
        s: &MlxStream,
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
    ) -> bool {
        rsl_mlx_hyb_delta_rule(
            s.raw(),
            qkv,
            alpha,
            beta,
            ssm_a,
            dt_bias,
            state,
            o,
            i(n),
            i(n_v),
            i(n_qk),
            i(qk),
            i(c),
            i(vd),
        ) == 0
    }

    /// `o = rmsnorm(o) w silu(z)` over `rows` rows of `width`.
    ///
    /// # Safety
    /// See the module docs.
    pub unsafe fn gated_rmsnorm(
        s: &MlxStream,
        o: *mut f32,
        z: *const f32,
        w: *const f32,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> bool {
        rsl_mlx_hyb_gated_rmsnorm(s.raw(), o, z, w, i(rows), i(width), eps) == 0
    }

    /// The gated attention's q / k / v post: head norms (`qn` / `kn` may be null), the
    /// partial RoPE over the first `rd` dims, q into `q`, k / v into the f16 mirrors and
    /// the host staging (`kst` / `vst`, row stride `sst`, head stride `shs`).
    ///
    /// # Safety
    /// See the module docs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_post(
        s: &MlxStream,
        qg: *const f32,
        k: *const f32,
        v: *const f32,
        qn: *const f32,
        kn: *const f32,
        inv: *const f32,
        q: *mut f32,
        km: *mut u16,
        vm: *mut u16,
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
        pos0: usize,
        eps: f32,
    ) -> bool {
        rsl_mlx_hyb_attn_post(
            s.raw(),
            qg,
            k,
            v,
            qn,
            kn,
            inv,
            q,
            km,
            vm,
            kst,
            vst,
            i(sst),
            i(shs),
            i(n),
            i(nh),
            i(nkv),
            i(hd),
            i(rd),
            i(cap),
            i(pos0),
            eps,
        ) == 0
    }

    /// Causal attention of `n` rows at `pos0` over the f16 head-major mirrors.
    ///
    /// # Safety
    /// See the module docs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn(
        s: &MlxStream,
        q: *const f32,
        km: *const u16,
        vm: *const u16,
        out: *mut f32,
        nh: usize,
        nkv: usize,
        hd: usize,
        cap: usize,
        pos0: usize,
        n: usize,
    ) -> bool {
        rsl_mlx_hyb_attn(
            s.raw(),
            q,
            km,
            vm,
            out,
            i(nh),
            i(nkv),
            i(hd),
            i(cap),
            i(pos0),
            i(n),
        ) == 0
    }

    /// `a *= sigmoid(gate)` over `n` rows of `nh` heads of `hd`, the gate the second half
    /// of each `qg` head.
    ///
    /// # Safety
    /// See the module docs.
    pub unsafe fn attn_gate(
        s: &MlxStream,
        a: *mut f32,
        qg: *const f32,
        n: usize,
        nh: usize,
        hd: usize,
    ) -> bool {
        rsl_mlx_hyb_attn_gate(s.raw(), a, qg, i(n), i(nh), i(hd)) == 0
    }
}

/// Number of usable Metal GPU devices exposed through MLX (0 when none /
/// off Apple Silicon → the inert stub build always reports 0).
pub fn device_count() -> u32 {
    // SAFETY: no pointer args; the C shim returns a plain count.
    unsafe { rsl_mlx_device_count().max(0) as u32 }
}

/// Properties of MLX device `idx`.
pub fn device_info(idx: u32) -> Result<MlxDeviceInfo, MlxError> {
    let mut name = [0 as c_char; 256];
    let mut mem: u64 = 0;
    let mut registry_id: u64 = 0;
    let mut uuid: [u8; 16] = [0u8; 16];
    // SAFETY: all out-pointers reference live stack storage; the shim
    // NUL-terminates `name` within `name_cap` and writes 16 UUID bytes.
    let rc = unsafe {
        rsl_mlx_device_info(
            idx as c_int,
            name.as_mut_ptr(),
            256,
            &mut mem,
            &mut registry_id,
            uuid.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(MlxError::NoSuchDevice(idx));
    }
    let name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Ok(MlxDeviceInfo {
        name,
        total_mem_bytes: mem,
        registry_id,
        uuid,
    })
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
) -> Result<(), MlxError> {
    assert_eq!(x.len(), n_rows * d);
    assert_eq!(y.len(), n_rows * d);
    assert!(w.len() >= d);
    // SAFETY: slices outlive the call; lengths are checked above.
    let rc = unsafe {
        rsl_mlx_rmsnorm_f32(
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
        Err(MlxError::Kernel(rc))
    }
}

/// Dense f32 mat-vec: `out[m] = Σ_k W[m*k_dim+k]·x[k]` (row-major W).
pub fn matvec_f32(
    weights: &[f32],
    x: &[f32],
    out: &mut [f32],
    m_rows: usize,
    k_dim: usize,
) -> Result<(), MlxError> {
    assert_eq!(weights.len(), m_rows * k_dim);
    assert!(x.len() >= k_dim);
    assert!(out.len() >= m_rows);
    // SAFETY: slices outlive the call; lengths are checked above.
    let rc = unsafe {
        rsl_mlx_matvec_f32(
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
        Err(MlxError::Kernel(rc))
    }
}

/// P17: Gated-DeltaNet chunked-prefill recurrence over ALL V-heads (host-copy).
/// WRITE-BLIND Metal mirror of the SYCL `delta_net_chunk_f32_usm_raw` + the CPU
/// chunked reference. Head-major: `q`/`k` `[n_heads*seq_len*head_qk_dim]`,
/// `v`/`out` `[n_heads*seq_len*head_v_dim]`, `g`/`beta` `[n_heads*seq_len]`,
/// `state` `[n_heads*head_qk_dim*head_v_dim]` read as incoming and overwritten
/// with the post-sequence recurrent state. `chunk_len == 0` ⇒ 64.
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
) -> Result<(), MlxError> {
    assert_eq!(q.len(), n_heads * seq_len * head_qk_dim);
    assert_eq!(k.len(), n_heads * seq_len * head_qk_dim);
    assert_eq!(v.len(), n_heads * seq_len * head_v_dim);
    assert_eq!(g.len(), n_heads * seq_len);
    assert_eq!(beta.len(), n_heads * seq_len);
    assert_eq!(state.len(), n_heads * head_qk_dim * head_v_dim);
    assert_eq!(out.len(), n_heads * seq_len * head_v_dim);
    // SAFETY: slices outlive the call; lengths are checked above.
    let rc = unsafe {
        rsl_mlx_delta_net_chunk_f32(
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
        Err(MlxError::Kernel(rc))
    }
}

// ============================================================
// Device-resident path (streams + device buffers + packed kernels)
// ============================================================

/// A stream bound to a device — owns a Metal command queue (and/or an MLX
/// stream), the handle weights/activations are allocated against. Mirrors
/// the CUDA/SYCL crates' stream model; used from a single owning worker
/// thread.
pub struct MlxStream {
    raw: *mut RslMlxStreamRaw,
    device: u32,
}

// SAFETY: the stream is driven from one owning thread (the MLX worker),
// like the CUDA/SYCL stream; the raw handle is never shared concurrently.
unsafe impl Send for MlxStream {}

impl MlxStream {
    /// Create a stream on `device_index`; `None` when no such device.
    pub fn create(device_index: u32) -> Option<Self> {
        // SAFETY: FFI; returns null on failure, checked below.
        let raw = unsafe { rsl_mlx_stream_create(device_index as c_int) };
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
    fn raw(&self) -> *mut RslMlxStreamRaw {
        self.raw
    }
}

impl Drop for MlxStream {
    fn drop(&mut self) {
        // SAFETY: `raw` came from rsl_mlx_stream_create and is freed once.
        unsafe { rsl_mlx_stream_destroy(self.raw) };
    }
}

/// `len` elements of host memory the Metal kernels bind IN PLACE: fresh anonymous pages
/// (zero until written, resident only once touched) under one no-copy shared buffer in the
/// device registry (`rsl_mlx_host_alloc`), so a pointer into them is a device pointer. The
/// host K/V cache's slabs on unified memory: the decode / prefill blocks attend over them
/// directly instead of over f32 mirrors of their own. Dropping it releases the registry's
/// reference; the pages are unmapped once no command buffer holds the buffer.
pub struct MlxHostBuf<T: Copy> {
    ptr: std::ptr::NonNull<T>,
    len: usize,
}

// SAFETY: plain host memory owned by this value (the device side only reads / writes it
// through kernels the owner synchronizes with), like a `Vec<T>`.
unsafe impl<T: Copy + Send> Send for MlxHostBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for MlxHostBuf<T> {}

impl<T: Copy> MlxHostBuf<T> {
    /// `len` zeroed elements on device `device_index`; `None` off Apple, for `len` 0, or
    /// when the device will not take the buffer.
    pub fn alloc_zeroed(device_index: u32, len: usize) -> Option<Self> {
        let bytes = len.checked_mul(std::mem::size_of::<T>())?;
        if bytes == 0 {
            return None;
        }
        // SAFETY: FFI; returns null on failure, else page-aligned zeroed memory of at
        // least `bytes` bytes that lives until `rsl_mlx_free`.
        let p = unsafe { rsl_mlx_host_alloc(device_index as c_int, bytes as u64) };
        std::ptr::NonNull::new(p as *mut T).map(|ptr| Self { ptr, len })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `len` initialized (zeroed) elements owned by self.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as `as_slice`, uniquely borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> Drop for MlxHostBuf<T> {
    fn drop(&mut self) {
        // SAFETY: the base `rsl_mlx_host_alloc` returned, freed once (the stream argument
        // is unused by the registry).
        unsafe { rsl_mlx_free(std::ptr::null_mut(), self.ptr.as_ptr() as *mut c_void) };
    }
}

/// A device-memory buffer allocated on an [`MlxStream`]; freed on drop.
///
/// On Apple Silicon this wraps a `MTLBuffer` (StorageModeShared) whose
/// contents pointer is host-addressable — so `copy_from_host` /
/// `copy_to_host` are plain memcpys (and Phase 1 may skip the copy entirely
/// for GGUF weights that already live in a shared allocation).
pub struct MlxDeviceBuffer<'s> {
    ptr: *mut c_void,
    len_bytes: usize,
    stream: &'s MlxStream,
}

impl<'s> MlxDeviceBuffer<'s> {
    /// Allocate device memory and copy `src` bytes into it (e.g. a weight).
    pub fn from_host(stream: &'s MlxStream, src: &[u8]) -> Option<Self> {
        // SAFETY: FFI; null on failure.
        let ptr = unsafe {
            rsl_mlx_malloc_from_host(
                stream.raw(),
                src.as_ptr() as *const c_void,
                src.len() as u64,
            )
        };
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
    pub fn alloc(stream: &'s MlxStream, n_bytes: usize) -> Option<Self> {
        if n_bytes == 0 {
            return None;
        }
        // SAFETY: FFI; null on failure.
        let ptr = unsafe { rsl_mlx_malloc_device(stream.raw(), n_bytes as u64) };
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
    pub fn copy_from_host(&mut self, src: &[u8]) -> Result<(), MlxError> {
        // SAFETY: FFI; ptr is a live device allocation on `stream`.
        let rc = unsafe {
            rsl_mlx_memcpy_h2d(
                self.stream.raw(),
                self.ptr,
                src.as_ptr() as *const c_void,
                src.len() as u64,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(MlxError::Kernel(rc))
        }
    }
    /// Copy this buffer's bytes into `dst` (host).
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), MlxError> {
        // SAFETY: FFI; ptr is a live device allocation on `stream`.
        let rc = unsafe {
            rsl_mlx_memcpy_d2h(
                self.stream.raw(),
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                dst.len() as u64,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(MlxError::Kernel(rc))
        }
    }
    /// Copy `src` host bytes into this buffer starting at `byte_offset`.
    /// Enables incremental in-place updates — e.g. appending one KV row to
    /// a persistent device-resident cache without re-uploading the whole
    /// slab. Errors (→ caller falls back to CPU) if `[offset, offset+len)`
    /// exceeds the allocation.
    pub fn copy_from_host_at(&mut self, byte_offset: usize, src: &[u8]) -> Result<(), MlxError> {
        if byte_offset
            .checked_add(src.len())
            .map(|end| end > self.len_bytes)
            .unwrap_or(true)
        {
            return Err(MlxError::Kernel(-1));
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: FFI; the bounds check above keeps the offset write inside
        // this live device allocation on `stream`.
        let dst = unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void };
        let rc = unsafe {
            rsl_mlx_memcpy_h2d(
                self.stream.raw(),
                dst,
                src.as_ptr() as *const c_void,
                src.len() as u64,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(MlxError::Kernel(rc))
        }
    }
    /// Copy `dst.len()` bytes starting at `byte_offset` into `dst` (host).
    /// Symmetric with [`Self::copy_from_host_at`].
    pub fn copy_to_host_at(&self, byte_offset: usize, dst: &mut [u8]) -> Result<(), MlxError> {
        if byte_offset
            .checked_add(dst.len())
            .map(|end| end > self.len_bytes)
            .unwrap_or(true)
        {
            return Err(MlxError::Kernel(-1));
        }
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: FFI; the bounds check above keeps the offset read inside
        // this live device allocation on `stream`.
        let src = unsafe { (self.ptr as *const u8).add(byte_offset) as *const c_void };
        let rc = unsafe {
            rsl_mlx_memcpy_d2h(
                self.stream.raw(),
                dst.as_mut_ptr() as *mut c_void,
                src,
                dst.len() as u64,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(MlxError::Kernel(rc))
        }
    }
}

impl<'s> Drop for MlxDeviceBuffer<'s> {
    fn drop(&mut self) {
        // SAFETY: ptr came from this stream's allocator; freed once.
        unsafe { rsl_mlx_free(self.stream.raw(), self.ptr) };
    }
}

/// Drain + reset the per-thread kernel error latch. Non-zero ⇒ a kernel
/// call failed (the caller falls back to the CPU kernel).
pub fn consume_error_count() -> i32 {
    // SAFETY: FFI; no arguments.
    unsafe { rsl_mlx_consume_error_count() }
}

/// The formats with fast kernels (`mlx/rsl_mlx_fast.metal`), in their mask order: format
/// `i` is bit `i` of the mask (its decode matvec) and bit `32 + i` (its prefill GEMM).
/// The names are the parity probes' (`matvec:mlx_fast:<name>`, `gemm:mlx_simd:<name>`).
pub const FAST_FORMATS: [(&str, MlxPackedKind); 25] = [
    ("q4_k", MlxPackedKind::Q4_K),
    ("q6_k", MlxPackedKind::Q6_K),
    ("q8_0", MlxPackedKind::Q8_0),
    ("q4_0", MlxPackedKind::Q4_0),
    ("q5_0", MlxPackedKind::Q5_0),
    ("q5_1", MlxPackedKind::Q5_1),
    ("q4_1", MlxPackedKind::Q4_1),
    ("iq4_nl", MlxPackedKind::Iq4_Nl),
    ("q5_k", MlxPackedKind::Q5_K),
    ("q3_k", MlxPackedKind::Q3_K),
    ("q2_k", MlxPackedKind::Q2_K),
    ("iq4_xs", MlxPackedKind::Iq4_Xs),
    ("iq3_s", MlxPackedKind::Iq3_S),
    ("iq3_xxs", MlxPackedKind::Iq3_Xxs),
    ("iq2_xxs", MlxPackedKind::Iq2_Xxs),
    ("iq2_xs", MlxPackedKind::Iq2_Xs),
    ("iq2_s", MlxPackedKind::Iq2_S),
    ("iq1_s", MlxPackedKind::Iq1_S),
    ("iq1_m", MlxPackedKind::Iq1_M),
    ("ma2", MlxPackedKind::Ma2),
    ("ma3", MlxPackedKind::Ma3),
    ("ma4", MlxPackedKind::Ma4),
    ("ma5", MlxPackedKind::Ma5),
    ("ma6", MlxPackedKind::Ma6),
    ("ma8", MlxPackedKind::Ma8),
];

/// The fast-kernel format index of `kind` (see [`FAST_FORMATS`]), `None` without one.
pub fn fast_format(kind: MlxPackedKind) -> Option<usize> {
    FAST_FORMATS.iter().position(|&(_, k)| k == kind)
}

/// Block-format code (rustllama-kernels-common's `BlockFmt`, what the device blocks and
/// [`MlxMatvecCache::bench_mm`] take) of fast format `i`.
pub fn fast_block_code(i: usize) -> i32 {
    use rustllama_kernels_common::BlockFmt as B;
    [
        B::Q4K,
        B::Q6K,
        B::Q8_0,
        B::Q4_0,
        B::Q5_0,
        B::Q5_1,
        B::Q4_1,
        B::Iq4Nl,
        B::Q5K,
        B::Q3K,
        B::Q2K,
        B::Iq4Xs,
        B::Iq3S,
        B::Iq3Xxs,
        B::Iq2Xxs,
        B::Iq2Xs,
        B::Iq2S,
        B::Iq1S,
        B::Iq1M,
        B::Ma2,
        B::Ma3,
        B::Ma4,
        B::Ma5,
        B::Ma6,
        B::Ma8,
    ][i] as i32
}

/// Mask bit of format `i`'s decode matvec.
pub const fn fast_decode_bit(i: usize) -> u64 {
    1 << i
}

/// Mask bit of format `i`'s prefill GEMM.
pub const fn fast_gemm_bit(i: usize) -> u64 {
    1 << (32 + i)
}

/// Which fast kernels run (process-wide; read by every matvec dispatch and the decode
/// block). Off by default: the forward pass sets it from the on-device verdicts, the
/// parity probes set it per kernel. A kernel whose pipeline is unavailable never runs,
/// whatever the mask.
pub fn set_fast_mask(mask: u64) {
    // SAFETY: FFI; stores a 64-bit int.
    unsafe { rsl_mlx_fast_set_mask(mask as c_longlong) }
}

/// The current fast-kernel mask (see [`set_fast_mask`]).
pub fn fast_mask() -> u64 {
    // SAFETY: FFI; loads a 64-bit int.
    unsafe { rsl_mlx_fast_get_mask() as u64 }
}

/// Which formats' 64-token prefill GEMMs run over bf16 tiles (bit `i` = format `i` of
/// [`FAST_FORMATS`]; LOSSY — the weights and activations rounded to bf16, f32 accumulation):
/// only where the format's GEMM bit of [`set_fast_mask`] is on too and the bf16 pipeline
/// built. Off by default: the forward pass sets it from the `gemm:mlx_bf16:<fmt>` verdicts.
pub fn set_fast_bf16_mask(mask: u32) {
    // SAFETY: FFI; stores an int.
    unsafe { rsl_mlx_fast_set_bf16_mask(mask as c_int) }
}

/// The current bf16-tile GEMM mask (see [`set_fast_bf16_mask`]).
pub fn fast_bf16_mask() -> u32 {
    // SAFETY: FFI; loads an int.
    unsafe { rsl_mlx_fast_get_bf16_mask() as u32 }
}

/// BX: where a bf16-tile 64-token GEMM's input comes from a prefill block's own norm or
/// activation launch, that launch also writes the input as bf16 and the GEMM reads it — the
/// value it would have rounded as it staged the f32 rows, so the same bits, without the
/// conversion in the GEMM's staging. Default on (`RUSTLLAMA_MLX_GEMM_BX=0` off); the parity
/// probe flips it to compare the two.
pub fn set_fast_bx(on: bool) {
    // SAFETY: FFI; stores an int.
    unsafe { rsl_mlx_fast_set_bx(on as c_int) }
}

/// Whether BX is on (see [`set_fast_bx`]).
pub fn fast_bx() -> bool {
    // SAFETY: FFI; loads an int.
    unsafe { rsl_mlx_fast_get_bx() != 0 }
}

/// PTQ1_0 packed matvec on device pointers: `out[M] = W(M,K) @ x[K]`.
///
/// SAFETY: `w_bytes` (M·(K/128)·28 bytes), `x` (K f32) and `out` (M f32)
/// must be device pointers valid on `stream`'s device; `k % 128 == 0`.
pub unsafe fn matvec_ptq1_0_packed_f32(
    stream: &MlxStream,
    w_bytes: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), MlxError> {
    let rc =
        rsl_mlx_matvec_ptq1_0_packed_f32(stream.raw(), w_bytes, x, out, m as c_int, k as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(MlxError::Kernel(rc))
    }
}

/// Batched PTQ1_0 matvec over N rows. `x` = [N,K], `out` = [N,M] device ptrs.
///
/// SAFETY: as [`matvec_ptq1_0_packed_f32`], with x/out sized for N rows.
pub unsafe fn matvec_ptq1_0_packed_f32_batched(
    stream: &MlxStream,
    w_bytes: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_matvec_ptq1_0_packed_f32_batched(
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
        Err(MlxError::Kernel(rc))
    }
}

/// Blockwise Prism Hadamard on device pointers.
///
/// SAFETY: `x`, `signs`, `out` are device pointers of `n_elems` f32 on
/// `stream`'s device; `block` a power of two ≤ 4096 dividing `n_elems`.
pub unsafe fn hadamard_forward(
    stream: &MlxStream,
    x: *const f32,
    signs: *const f32,
    out: *mut f32,
    n_elems: usize,
    block: usize,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_hadamard_forward(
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
        Err(MlxError::Kernel(rc))
    }
}

/// B2 (Kindi rmsfold): device-resident RMSNorm `y[r,i] = x[r,i] *
/// rsqrt(mean(x_row²)+eps) * w[i]` on device pointers (reuses the
/// `rsl_mlx_rmsnorm_f32_kernel`). Unlike [`rmsnorm_f32`] (host-slice reference),
/// this keeps the result resident so the Hadamard + matvec can chain without a
/// host round-trip.
///
/// SAFETY: `x`, `y` are device pointers of `n_rows*d` f32 and `w` of `d` f32 on
/// `stream`'s device; the wrapper synchronizes before returning.
pub unsafe fn rmsnorm_dev_f32(
    stream: &MlxStream,
    x: *const f32,
    w: *const f32,
    y: *mut f32,
    n_rows: usize,
    d: usize,
    eps: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_rmsnorm_dev(stream.raw(), x, w, y, n_rows as c_int, d as c_int, eps);
    if rc == 0 {
        Ok(())
    } else {
        Err(MlxError::Kernel(rc))
    }
}

/// Generate the single + batched safe wrappers for a packed-quant matvec.
/// SAFETY (all): `w`, `x`, `out` are device pointers on `stream`'s device
/// sized for the quant's block layout and the given M/K(/N).
macro_rules! mlx_packed_matvec {
    ($single:ident, $batched:ident, $raw_s:ident, $raw_b:ident) => {
        #[allow(clippy::missing_safety_doc)]
        pub unsafe fn $single(
            stream: &MlxStream,
            w: *const c_void,
            x: *const f32,
            out: *mut f32,
            m: usize,
            k: usize,
        ) -> Result<(), MlxError> {
            let rc = $raw_s(stream.raw(), w, x, out, m as c_int, k as c_int);
            if rc == 0 {
                Ok(())
            } else {
                Err(MlxError::Kernel(rc))
            }
        }
        #[allow(clippy::missing_safety_doc)]
        pub unsafe fn $batched(
            stream: &MlxStream,
            w: *const c_void,
            x: *const f32,
            out: *mut f32,
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<(), MlxError> {
            let rc = $raw_b(stream.raw(), w, x, out, m as c_int, k as c_int, n as c_int);
            if rc == 0 {
                Ok(())
            } else {
                Err(MlxError::Kernel(rc))
            }
        }
    };
}

/// Generate the safe wrapper for a fused gate+up matvec (decode). One dispatch
/// computes gate_out + up_out, reusing the format's single-matvec dequant.
/// SAFETY (all): `gw`/`uw`/`x`/`gout`/`uout` are device pointers on `stream`'s
/// device sized for the quant's block layout and the given M/K.
macro_rules! mlx_gate_up_fused {
    ($name:ident, $raw:ident) => {
        #[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
        pub unsafe fn $name(
            stream: &MlxStream,
            gw: *const c_void,
            uw: *const c_void,
            x: *const f32,
            gout: *mut f32,
            uout: *mut f32,
            m: usize,
            k: usize,
        ) -> Result<(), MlxError> {
            let rc = $raw(stream.raw(), gw, uw, x, gout, uout, m as c_int, k as c_int);
            if rc == 0 {
                Ok(())
            } else {
                Err(MlxError::Kernel(rc))
            }
        }
    };
}
mlx_gate_up_fused!(
    matvec_q8_0_gate_up_fused,
    rsl_mlx_matvec_q8_0_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_q4_k_gate_up_fused,
    rsl_mlx_matvec_q4_k_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_q6_k_gate_up_fused,
    rsl_mlx_matvec_q6_k_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_q5_k_gate_up_fused,
    rsl_mlx_matvec_q5_k_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_iq4_nl_gate_up_fused,
    rsl_mlx_matvec_iq4_nl_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_iq4_xs_gate_up_fused,
    rsl_mlx_matvec_iq4_xs_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_iq1_s_gate_up_fused,
    rsl_mlx_matvec_iq1_s_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_iq1_m_gate_up_fused,
    rsl_mlx_matvec_iq1_m_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_iq2_xxs_gate_up_fused,
    rsl_mlx_matvec_iq2_xxs_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_iq2_xs_gate_up_fused,
    rsl_mlx_matvec_iq2_xs_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_iq2_s_gate_up_fused,
    rsl_mlx_matvec_iq2_s_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_iq3_xxs_gate_up_fused,
    rsl_mlx_matvec_iq3_xxs_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_iq3_s_gate_up_fused,
    rsl_mlx_matvec_iq3_s_packed_f32_gate_up_fused
);
mlx_gate_up_fused!(
    matvec_ptq1_0_gate_up_fused,
    rsl_mlx_matvec_ptq1_0_packed_f32_gate_up_fused
);

mlx_packed_matvec!(
    matvec_q8_0_packed_f32,
    matvec_q8_0_packed_f32_batched,
    rsl_mlx_matvec_q8_0_packed_f32,
    rsl_mlx_matvec_q8_0_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_q4_k_packed_f32,
    matvec_q4_k_packed_f32_batched,
    rsl_mlx_matvec_q4_k_packed_f32,
    rsl_mlx_matvec_q4_k_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_q6_k_packed_f32,
    matvec_q6_k_packed_f32_batched,
    rsl_mlx_matvec_q6_k_packed_f32,
    rsl_mlx_matvec_q6_k_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_q5_k_packed_f32,
    matvec_q5_k_packed_f32_batched,
    rsl_mlx_matvec_q5_k_packed_f32,
    rsl_mlx_matvec_q5_k_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_q2_k_packed_f32,
    matvec_q2_k_packed_f32_batched,
    rsl_mlx_matvec_q2_k_packed_f32,
    rsl_mlx_matvec_q2_k_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_q8_k_packed_f32,
    matvec_q8_k_packed_f32_batched,
    rsl_mlx_matvec_q8_k_packed_f32,
    rsl_mlx_matvec_q8_k_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_q4_0_packed_f32,
    matvec_q4_0_packed_f32_batched,
    rsl_mlx_matvec_q4_0_packed_f32,
    rsl_mlx_matvec_q4_0_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_q5_0_packed_f32,
    matvec_q5_0_packed_f32_batched,
    rsl_mlx_matvec_q5_0_packed_f32,
    rsl_mlx_matvec_q5_0_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_q4_1_packed_f32,
    matvec_q4_1_packed_f32_batched,
    rsl_mlx_matvec_q4_1_packed_f32,
    rsl_mlx_matvec_q4_1_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_q5_1_packed_f32,
    matvec_q5_1_packed_f32_batched,
    rsl_mlx_matvec_q5_1_packed_f32,
    rsl_mlx_matvec_q5_1_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_iq4_nl_packed_f32,
    matvec_iq4_nl_packed_f32_batched,
    rsl_mlx_matvec_iq4_nl_packed_f32,
    rsl_mlx_matvec_iq4_nl_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_iq4_xs_packed_f32,
    matvec_iq4_xs_packed_f32_batched,
    rsl_mlx_matvec_iq4_xs_packed_f32,
    rsl_mlx_matvec_iq4_xs_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_iq2_xxs_packed_f32,
    matvec_iq2_xxs_packed_f32_batched,
    rsl_mlx_matvec_iq2_xxs_packed_f32,
    rsl_mlx_matvec_iq2_xxs_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_iq2_xs_packed_f32,
    matvec_iq2_xs_packed_f32_batched,
    rsl_mlx_matvec_iq2_xs_packed_f32,
    rsl_mlx_matvec_iq2_xs_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_iq2_s_packed_f32,
    matvec_iq2_s_packed_f32_batched,
    rsl_mlx_matvec_iq2_s_packed_f32,
    rsl_mlx_matvec_iq2_s_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_iq3_xxs_packed_f32,
    matvec_iq3_xxs_packed_f32_batched,
    rsl_mlx_matvec_iq3_xxs_packed_f32,
    rsl_mlx_matvec_iq3_xxs_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_iq3_s_packed_f32,
    matvec_iq3_s_packed_f32_batched,
    rsl_mlx_matvec_iq3_s_packed_f32,
    rsl_mlx_matvec_iq3_s_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_iq1_s_packed_f32,
    matvec_iq1_s_packed_f32_batched,
    rsl_mlx_matvec_iq1_s_packed_f32,
    rsl_mlx_matvec_iq1_s_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_iq1_m_packed_f32,
    matvec_iq1_m_packed_f32_batched,
    rsl_mlx_matvec_iq1_m_packed_f32,
    rsl_mlx_matvec_iq1_m_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_ma2_packed_f32,
    matvec_ma2_packed_f32_batched,
    rsl_mlx_matvec_ma2_packed_f32,
    rsl_mlx_matvec_ma2_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_ma3_packed_f32,
    matvec_ma3_packed_f32_batched,
    rsl_mlx_matvec_ma3_packed_f32,
    rsl_mlx_matvec_ma3_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_ma4_packed_f32,
    matvec_ma4_packed_f32_batched,
    rsl_mlx_matvec_ma4_packed_f32,
    rsl_mlx_matvec_ma4_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_ma5_packed_f32,
    matvec_ma5_packed_f32_batched,
    rsl_mlx_matvec_ma5_packed_f32,
    rsl_mlx_matvec_ma5_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_ma6_packed_f32,
    matvec_ma6_packed_f32_batched,
    rsl_mlx_matvec_ma6_packed_f32,
    rsl_mlx_matvec_ma6_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_ma8_packed_f32,
    matvec_ma8_packed_f32_batched,
    rsl_mlx_matvec_ma8_packed_f32,
    rsl_mlx_matvec_ma8_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_nvfp4_packed_f32,
    matvec_nvfp4_packed_f32_batched,
    rsl_mlx_matvec_nvfp4_packed_f32,
    rsl_mlx_matvec_nvfp4_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_mxfp4_packed_f32,
    matvec_mxfp4_packed_f32_batched,
    rsl_mlx_matvec_mxfp4_packed_f32,
    rsl_mlx_matvec_mxfp4_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_mxfp6_packed_f32,
    matvec_mxfp6_packed_f32_batched,
    rsl_mlx_matvec_mxfp6_packed_f32,
    rsl_mlx_matvec_mxfp6_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_mxfp8_packed_f32,
    matvec_mxfp8_packed_f32_batched,
    rsl_mlx_matvec_mxfp8_packed_f32,
    rsl_mlx_matvec_mxfp8_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_q3_k_packed_f32,
    matvec_q3_k_packed_f32_batched,
    rsl_mlx_matvec_q3_k_packed_f32,
    rsl_mlx_matvec_q3_k_packed_f32_batched
);
mlx_packed_matvec!(
    matvec_pq2_0_packed_f32,
    matvec_pq2_0_packed_f32_batched,
    rsl_mlx_matvec_pq2_0_packed_f32,
    rsl_mlx_matvec_pq2_0_packed_f32_batched
);

/// Device-ptr folded-matvec picker for the rmsfold/smfold chain: PTQ1_0 or its
/// 2-bit PQ2_0 sibling (the only two folded Prism formats). SAFETY: as the two
/// `matvec_*_packed_f32` it forwards to.
pub unsafe fn matvec_folded_dev(
    stream: &MlxStream,
    kind: MlxPackedKind,
    w: *const c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), MlxError> {
    match kind {
        MlxPackedKind::Pq2_0 => matvec_pq2_0_packed_f32(stream, w, x, out, m, k),
        _ => matvec_ptq1_0_packed_f32(stream, w, x, out, m, k),
    }
}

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
    stream: &MlxStream,
    hidden: *mut f32,
    branch: *const f32,
    w: *const f32,
    y_norm: *mut f32,
    n_rows: usize,
    d: usize,
    eps: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_add_rmsnorm_f32(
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
        Err(MlxError::Kernel(rc))
    }
}

/// RoPE in place over `qk` = [n_heads, head_dim] with precomputed
/// `inv_freq` = [head_dim/2], at absolute position `pos`.
///
/// SAFETY: `qk` and `inv_freq` are device pointers; `head_dim` even.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn rope_f32(
    stream: &MlxStream,
    qk: *mut f32,
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: *const f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_rope_f32(
        stream.raw(),
        qk,
        n_heads as c_int,
        head_dim as c_int,
        pos as c_int,
        inv_freq,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(MlxError::Kernel(rc))
    }
}

/// SwiGLU: `out[i] = silu(x[i]) * y[i]`, `n` elements.
///
/// SAFETY: `x`, `y`, `out` are device pointers of `n` f32.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn silu_mul_f32(
    stream: &MlxStream,
    x: *const f32,
    y: *const f32,
    out: *mut f32,
    n: usize,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_silu_mul_f32(stream.raw(), x, y, out, n as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(MlxError::Kernel(rc))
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
    stream: &MlxStream,
    x: *const f32,
    wnorm: *const f32,
    wmat: *const f32,
    y: *mut f32,
    n_rows: usize,
    k: usize,
    m: usize,
    eps: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_rmsnorm_matvec_f32(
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
        Err(MlxError::Kernel(rc))
    }
}

/// P6-fusions (write-blind mirror): FFN down-proj fused with residual add.
/// `y[r,o] = resid[r,o] + Σ_i ff[r,i]·wmat[o,i]`, `wmat` `[m,k]` out-major.
///
/// SAFETY: `ff` (≥`n_rows*k`), `wmat` (≥`m*k`), `resid`/`y` (≥`n_rows*m`) are
/// device pointers on `stream`; the wrapper synchronizes before returning.
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
pub unsafe fn down_residual_f32(
    stream: &MlxStream,
    ff: *const f32,
    wmat: *const f32,
    resid: *const f32,
    y: *mut f32,
    n_rows: usize,
    k: usize,
    m: usize,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_down_residual_f32(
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
        Err(MlxError::Kernel(rc))
    }
}

/// Embedding lookup: `out[i,:] = table[ids[i],:]` (row < 0 ⇒ zeros).
///
/// SAFETY: `table` = [V,d], `out` = [n_ids,d], `ids` = [n_ids] i32 are all
/// device pointers on `stream`'s device.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn embedding_lookup_f32(
    stream: &MlxStream,
    table: *const f32,
    ids: *const c_int,
    out: *mut f32,
    n_ids: usize,
    d: usize,
) -> Result<(), MlxError> {
    let rc =
        rsl_mlx_embedding_lookup_f32(stream.raw(), table, ids, out, n_ids as c_int, d as c_int);
    if rc == 0 {
        Ok(())
    } else {
        Err(MlxError::Kernel(rc))
    }
}

/// FlashAttention decode (one query per head).
///
/// SAFETY: `q`/`out` = [n_heads,head_dim], `k`/`v` = [n_kv_heads,max_ctx,
/// head_dim] device pointers; `n_heads % n_kv_heads == 0`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_f32(
    stream: &MlxStream,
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
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_decode_f32(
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
        Err(MlxError::Kernel(rc))
    }
}

/// GPU paged attention (Phase F — MLX twin): block-table FlashAttention decode.
/// Reads K/V from the whole-pool F32 device mirror `kv_pool` via `block_table`
/// (logical block -> physical page id) for ONE sequence at `layer_idx`. Matches
/// the contiguous [`flash_attn_decode_f32`] numerics (BIT-EXACT to the CPU
/// reference `gqa_attention_flash_decode_capped_windowed`, F32 pool — no f16
/// round-trip), differing only in how a logical KV position maps to a device
/// address. Mirror of the CUDA `flash_attn_decode_paged_f32` /
/// SYCL `flash_attn_decode_paged_usm`.
///
/// SAFETY: `q`/`out` = `[n_heads, head_dim]` f32; `kv_pool` = the pool mirror
/// slab; `block_table` = `[ceil(kv_len / page_size)]` i32 — all device pointers
/// on `stream`'s device; `n_heads % n_kv_heads == 0`; `layer_idx < n_layers`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_paged_f32(
    stream: &MlxStream,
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
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_decode_paged_f32(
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
        Err(MlxError::Kernel(rc))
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
    stream: &MlxStream,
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
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_prefill_f32(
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
        Err(MlxError::Kernel(rc))
    }
}

/// [`flash_attn_prefill_f32`] over f16 K / V caches (`k` / `v` IEEE halves, the layout of
/// the unified f16 host slabs the device blocks attend over) — the tiled kernels' f16 forms,
/// and at head width 128 from 96 new rows the 64-row kernel.
///
/// SAFETY: as [`flash_attn_prefill_f32`]; `k` / `v` hold `n_kv_heads * max_ctx * head_dim`
/// halves each.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_f16kv(
    stream: &MlxStream,
    q: *const f32,
    k: *const u16,
    v: *const u16,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_prefill_f16kv(
        stream.raw(),
        q,
        k as *const c_void,
        v as *const c_void,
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
        Err(MlxError::Kernel(rc))
    }
}

/// The decode blocks' attention as one call: the split-KV flash decode (+ its combine) over
/// `k` / `v` `[n_kv_heads][max_ctx][head_dim]`, f32 or (`kv_f16`) IEEE halves. `sets`:
/// `Some(false)` the one-set kernel, `Some(true)` the sets kernel (where its 16-byte loads
/// are aligned), `None` the default. The parity probe's entry.
///
/// SAFETY: `q` / `out` device f32 `[n_heads * head_dim]`, `k` / `v` device buffers of
/// `n_kv_heads * max_ctx * head_dim` elements on `stream`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_decode_split(
    stream: &MlxStream,
    q: *const f32,
    k: *const c_void,
    v: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    window: i32,
    softcap: f32,
    kv_f16: bool,
    sets: Option<bool>,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_decode_split(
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
        kv_f16 as c_int,
        sets.map_or(-1, |b| b as c_int),
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(MlxError::Kernel(rc))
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
    stream: &MlxStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_decode_q4_0(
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
        Err(MlxError::Kernel(rc))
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
    stream: &MlxStream,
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
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_prefill_q4_0(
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
        Err(MlxError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention decode for an NVFP4 KV cache. Layout as
/// [`flash_attn_decode_q4_0`] but `bytes_per_row = (head_dim/16)*9`.
///
/// SAFETY: device pointers as above; `head_dim % 16 == 0`, `head_dim <= 256`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_decode_nvfp4(
    stream: &MlxStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_decode_nvfp4(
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
        Err(MlxError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention prefill for an NVFP4 KV cache.
///
/// SAFETY: device pointers as above; `head_dim % 16 == 0`, `head_dim <= 256`,
/// `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_nvfp4(
    stream: &MlxStream,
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
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_prefill_nvfp4(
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
        Err(MlxError::Kernel(rc))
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
    stream: &MlxStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_decode_mxfp4(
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
        Err(MlxError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention prefill for an MXFP4 KV cache.
///
/// SAFETY: device pointers as above; `head_dim % 32 == 0`, `head_dim <= 256`,
/// `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_mxfp4(
    stream: &MlxStream,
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
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_prefill_mxfp4(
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
        Err(MlxError::Kernel(rc))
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
    stream: &MlxStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_decode_mxfp6(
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
        Err(MlxError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention prefill for an MXFP6 KV cache.
///
/// SAFETY: device pointers as above; `head_dim % 32 == 0`, `head_dim <= 256`,
/// `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_mxfp6(
    stream: &MlxStream,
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
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_prefill_mxfp6(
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
        Err(MlxError::Kernel(rc))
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
    stream: &MlxStream,
    q: *const f32,
    k_packed: *const c_void,
    v_packed: *const c_void,
    out: *mut f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_decode_mxfp8(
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
        Err(MlxError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention prefill for an MXFP8 KV cache.
///
/// SAFETY: device pointers as above; `head_dim % 32 == 0`, `head_dim <= 256`,
/// `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_mxfp8(
    stream: &MlxStream,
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
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_prefill_mxfp8(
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
        Err(MlxError::Kernel(rc))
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
    stream: &MlxStream,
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
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_decode_tq(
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
        Err(MlxError::Kernel(rc))
    }
}

/// Quantized-KV FlashAttention prefill for a TurboQuant KV cache.
///
/// SAFETY: device pointers as above; `head_dim` a power of two `<= 256`,
/// `bits` in {1,2,4,8}, `kv_len_base + n_new <= max_ctx`.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_prefill_tq(
    stream: &MlxStream,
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
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_prefill_tq(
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
        Err(MlxError::Kernel(rc))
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
    stream: &MlxStream,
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
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_decode_q8_0(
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
        Err(MlxError::Kernel(rc))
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
    stream: &MlxStream,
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
    // SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off); see the
    // CPU `*_capped_windowed` reference. Byte-identical at 0/0.
    window: i32,
    softcap: f32,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_flash_attn_prefill_q8_0(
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
        Err(MlxError::Kernel(rc))
    }
}

/// Greedy argmax over `vocab` f32 logits; writes the chosen index to
/// `out_idx[0]` (lowest index on ties).
///
/// SAFETY: `logits` = [vocab] f32 and `out_idx` = [1] i32 device pointers.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn argmax_f32(
    stream: &MlxStream,
    logits: *const f32,
    vocab: usize,
    out_idx: *mut c_int,
) -> Result<(), MlxError> {
    let rc = rsl_mlx_argmax_f32(stream.raw(), logits, vocab as c_int, out_idx);
    if rc == 0 {
        Ok(())
    } else {
        Err(MlxError::Kernel(rc))
    }
}

/// Feature 1c: run the WHOLE per-layer DECODE attention block on the Metal GPU
/// as ONE command buffer with ONE compute encoder (the C ABI
/// `rsl_mlx_decode_attn_block_f32`) — rmsnorm → q/k/v matvec → RoPE → KV-mirror
/// write → flash-decode → o-proj → residual + rmsnorm [→ optional dense SwiGLU
/// FFN] — committed with a SINGLE `waitUntilCompleted` instead of the per-op
/// commit+wait flood. `Ok((true, ffn_ran))` = the block ran and wrote
/// `hidden`/`h_norm2`/`k_row`/`v_row` (and when `ffn_ran`, also the fused dense
/// FFN residual into `hidden`); `Ok((false, _))` = the Metal side declined (bad
/// shape / alloc / unsupported matvec code / GPU error) — the caller must fall
/// back to the per-op MLX/CPU ladder, as the host buffers are then unchanged
/// (results are copied out only on success). `kq/kk/kv_kind/ko` are weight format
/// codes (0 = Q4_K, 1 = Q8_0). `k_mirror`/`v_mirror` are the layer's persistent
/// F32 KV device buffers, pre-seeded with rows `[0, pos)`. The MLX KV mirror is
/// F32 (not f16 like SYCL), so the chain is bit-exact f32 end to end.
///
/// Optional dense SwiGLU FFN: pass `dense_ffn = Some((wg, kg, wu, ku, wd, kd,
/// d_ff))` (each weight a device pointer + format code) to run
/// gate/up→silu→down→`hidden += ffn_out` in the SAME command buffer — the whole
/// dense layer. `None` (or `d_ff == 0`) ⇒ attention-only: the second tuple
/// element of the result is then `false` and the caller runs the host FFN. When
/// the FFN ran, `h_norm2` is an unread intermediate and is NOT written back.
///
/// # Safety
///
/// Every pointer must be live for the call and sized to the shape arguments:
/// `wX_dev` the packed weight bytes (device); `attn_norm`/`ffn_norm` ≥ `d_model`,
/// `inv_freq` ≥ `head_dim/2`, `hidden`/`h_norm2` ≥ `d_model`, `k_row`/`v_row` ≥
/// `n_kv_heads*head_dim` (host); `k_mirror`/`v_mirror` ≥
/// `n_kv_heads*max_ctx*head_dim` f32 (device). The dense-FFN weights (when
/// `Some`) are device packed bytes sized to `[d_ff×d_model]` (gate/up) and
/// `[d_model×d_ff]` (down). The block syncs before returning, so there is no
/// host/device overlap on the staged buffers.
#[allow(clippy::missing_safety_doc)]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub unsafe fn decode_attn_block_f32(
    stream: &MlxStream,
    wq_dev: *const c_void,
    kq: i32,
    wk_dev: *const c_void,
    kk: i32,
    wv_dev: *const c_void,
    kv_kind: i32,
    wo_dev: *const c_void,
    ko: i32,
    // Optional dense FFN: (w_gate, k_gate, w_up, k_up, w_down, k_down, d_ff).
    dense_ffn: Option<(
        *const c_void,
        i32,
        *const c_void,
        i32,
        *const c_void,
        i32,
        u32,
    )>,
    attn_norm: *const f32,
    ffn_norm: *const f32,
    inv_freq: *const f32,
    // Optional Qwen3 per-head q / k RMSNorm weights (`head_dim` each) and q / k / v
    // biases (`d_q`, `d_kv`, `d_kv`), HOST f32; null = absent. Applied bias, head norm,
    // then RoPE (the host forward's order).
    q_norm: *const f32,
    k_norm: *const f32,
    qkv_bias: [*const f32; 3],
    // The generic forward's extras (sandwich norms, GeGLU); `GenExtras::default()` = none.
    gen: GenExtras,
    hidden: *mut f32,
    h_norm2: *mut f32,
    k_row: *mut f32,
    v_row: *mut f32,
    k_mirror: *mut c_void,
    v_mirror: *mut c_void,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    d_model: u32,
    pos: u32,
    max_ctx: u32,
    kv_len: u32,
    rms_eps: f32,
    // Per-layer SWA window (0=full causal) + Gemma2 attention-logit soft-cap
    // (0=off), threaded into the block's internal flash-decode. Passthrough
    // no-ops at 0 so a non-SWA / non-Gemma2 layer is byte-identical.
    window: i32,
    softcap: f32,
    // q / k are stored with INTERLEAVED rotation pairs (2j, 2j + 1; the llama family's
    // GGUF layout): the block's RoPE turns those pairs.
    rope_interleaved: bool,
    // CHAIN. `chain_in`: the previous layer's block returned `chained`, so the residual
    // is in the stream's chain buffer (`hidden` is not read) and its command buffer is
    // still open — this layer encodes into it. `chain_out`: where this layer's FFN runs
    // here, leave the command buffer open and the residual in the chain buffer — nothing
    // is committed and `hidden` / `h_norm2` / `k_row` / `v_row` are NOT written (this
    // layer's K / V rows are in the mirrors at `pos`); [`decode_block_drain`] completes
    // it. A decline (`Ok((false, ..))`) with `chain_in` leaves the open chain for the
    // caller to drain.
    chain_in: bool,
    chain_out: bool,
) -> Result<(bool, bool, bool), MlxError> {
    // Unpack the optional dense-FFN tuple into the raw C args (null pointers +
    // d_ff=0 when absent ⇒ attention-only, fail-closed on the Metal side).
    let null = core::ptr::null::<c_void>();
    let (wg, kg, wu, ku, wd, kd, d_ff) = match dense_ffn {
        Some((wg, kg, wu, ku, wd, kd, d_ff)) => (wg, kg, wu, ku, wd, kd, d_ff as c_int),
        None => (null, 0, null, 0, null, 0, 0),
    };
    let mut ffn_ran: c_int = 0;
    let mut chained: c_int = 0;
    let ran = rsl_mlx_decode_attn_block_f32(
        stream.raw(),
        wq_dev,
        kq as c_int,
        wk_dev,
        kk as c_int,
        wv_dev,
        kv_kind as c_int,
        wo_dev,
        ko as c_int,
        wg,
        kg as c_int,
        wu,
        ku as c_int,
        wd,
        kd as c_int,
        d_ff,
        &mut ffn_ran as *mut c_int,
        attn_norm,
        ffn_norm,
        inv_freq,
        q_norm,
        k_norm,
        qkv_bias[0],
        qkv_bias[1],
        qkv_bias[2],
        gen.post_attn_norm,
        gen.post_ffn_norm,
        gen.act(),
        hidden,
        h_norm2,
        k_row,
        v_row,
        k_mirror,
        v_mirror,
        n_heads as c_int,
        n_kv_heads as c_int,
        head_dim as c_int,
        d_model as c_int,
        pos as c_int,
        max_ctx as c_int,
        kv_len as c_int,
        rms_eps,
        window as c_int,
        softcap,
        rope_interleaved as c_int,
        chain_in as c_int,
        chain_out as c_int,
        &mut chained as *mut c_int,
    );
    let chained = ran == 1 && chained == 1;
    // A non-zero kernel-error latch means an encode/launch failure even if the
    // return code didn't capture it — treat it as a decline (fall back to CPU). Not for
    // a block in a chain: a layer left open has its encoding complete (every pipeline
    // was built before the first dispatch) and one that continued a chain has committed
    // it — declined, either would leave the caller's fallback running the layer again
    // over its result. A GPU error there surfaces at the drain.
    if consume_error_count() != 0 && !chained && !chain_in {
        return Ok((false, false, false));
    }
    Ok((ran == 1, ran == 1 && ffn_ran == 1, chained))
}

/// Complete a decode-block chain ([`decode_attn_block_f32`]'s `chain_out`): commit the
/// stream's open command buffer, wait, and copy the residual it left in the chain buffer
/// into `hidden` (when given, `d_model` floats). A no-op returning `Ok(())` when nothing
/// is open. `Err` = the GPU reported an error: the chained layers' results are lost.
///
/// # Safety
///
/// No other thread may use `stream` during the call; `hidden` is the model's width.
pub unsafe fn decode_block_drain(
    stream: &MlxStream,
    hidden: Option<&mut [f32]>,
) -> Result<(), MlxError> {
    let (p, n) = match hidden {
        Some(h) => (h.as_mut_ptr(), h.len() as c_int),
        None => (core::ptr::null_mut(), 0),
    };
    if rsl_mlx_decode_block_drain(stream.raw(), p, n) == 1 {
        Ok(())
    } else {
        Err(MlxError::Kernel(0))
    }
}

/// What [`decode_chain_head`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainHead {
    /// Nothing: no chain was open, or the head could not be encoded — drain as usual.
    NotTaken,
    /// Drained; `hidden` and the logits written.
    Logits,
    /// Drained, `hidden` written, no logits: the caller computes the head.
    Drained,
}

/// [`decode_block_drain`] with the model's output RMSNorm (`norm_w`, `eps`) and LM head
/// (`head_w`: block format `code`, `[logits.len()][hidden.len()]`, a device pointer this
/// stream's registry resolves) encoded into the chain's last command buffer, so the head
/// runs as the last layer ends — no buffer of its own, no host norm, no second wait.
/// `Err` = the chained layers failed (the residual is lost, as the drain's error).
///
/// # Safety
/// `head_w` must be a live device pointer from this backend's registry; `norm_w` holds
/// `hidden.len()` floats.
pub unsafe fn decode_chain_head(
    stream: &MlxStream,
    hidden: &mut [f32],
    norm_w: &[f32],
    eps: f32,
    code: i32,
    head_w: *const c_void,
    logits: &mut [f32],
) -> Result<ChainHead, MlxError> {
    if norm_w.len() < hidden.len() {
        return Ok(ChainHead::NotTaken);
    }
    match rsl_mlx_decode_chain_head(
        stream.raw(),
        hidden.as_mut_ptr(),
        hidden.len() as c_int,
        norm_w.as_ptr(),
        eps,
        code,
        head_w,
        logits.len() as c_int,
        logits.as_mut_ptr(),
    ) {
        1 => Ok(ChainHead::Logits),
        2 => Ok(ChainHead::Drained),
        0 => Ok(ChainHead::NotTaken),
        _ => Err(MlxError::Kernel(0)),
    }
}

// ===== The pipelined decode =====
// A decode step whose sampled token stays on the GPU: `pipe_embed` opens the step's chain
// with the embedding row of the token in a slot of the stream's token buffer (the previous
// step's device argmax wrote it, or the host), the decode blocks chain as usual, and
// `pipe_head` closes it with the output norm, the LM head and the device argmax into another
// slot — committed, NOT waited. The host encodes the next step while this one runs, then
// `pipe_wait`s for it and reads its token.

/// Open a decode chain whose input is row `pipe_tok[slot]` of the embedding `table` (block
/// format `code`, `[vocab][d_model]`, a device pointer this stream's registry resolves), times
/// `scale`; `host_tok` (Some) is written into the slot first. `bank`: the step's slab bank (0 /
/// 1 — consecutive steps alternate, so a step can be encoded while the previous one runs; set
/// even where this declines). `true` = opened (the first decode block continues it); `false`
/// = nothing done (the format has no device gather, a chain is open, ...).
///
/// # Safety
/// `table` must be a live device pointer from this backend's registry.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pipe_embed(
    stream: &MlxStream,
    code: i32,
    table: *const c_void,
    vocab: usize,
    d_model: usize,
    scale: f32,
    slot: usize,
    host_tok: Option<u32>,
    bank: usize,
) -> bool {
    let tok = match host_tok {
        Some(t) if t <= i32::MAX as u32 => t as c_int,
        Some(_) => return false,
        None => -1,
    };
    rsl_mlx_pipe_embed(
        stream.raw(),
        code,
        table,
        vocab as c_int,
        d_model as c_int,
        scale,
        slot as c_int,
        tok,
        (bank & 1) as c_int,
    ) == 1
}

/// What [`pipe_head`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipeHead {
    /// The step is committed (not waited); its token lands in the slot.
    Submitted,
    /// Nothing done: drain the chain and compute the head as usual.
    NotTaken,
    /// The chain completed, its residual in `hidden`; no head.
    Drained,
}

/// The largest top-k the device draw takes ([`PipeSampleArgs::top_k`]).
pub const PIPE_TOP_K_MAX: u32 = 64;

/// A device draw of the pipelined decode ([`pipe_head`], [`pipe_sample`]): the token the
/// engine's sampler would pick with uniform `u` from a temperature softmax (`inv_temp` = 1 /
/// temperature), min-p (0 = off), top-k (1..=[`PIPE_TOP_K_MAX`]) and top-p (1 = off), the
/// kept tokens walked in index order — after the repetition / frequency / presence penalties
/// (`repeat` 1 / `freq` 0 / `pres` 0 = none) over `win[..pen_n]` plus the token in slot
/// `in_slot` (-1: none), each distinct token once (`pen_n` + the slot <= 64). The engine
/// verifies every draw against its sampler.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PipeSampleArgs {
    pub u: f32,
    pub inv_temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: i32,
    pub repeat: f32,
    pub freq: f32,
    pub pres: f32,
    pub pen_n: i32,
    pub in_slot: i32,
    pub win: [u32; 64],
}

impl PipeSampleArgs {
    /// A draw with no penalty.
    pub fn draw(u: f32, inv_temp: f32, top_p: f32, min_p: f32, top_k: i32) -> Self {
        Self {
            u,
            inv_temp,
            top_p,
            min_p,
            top_k,
            repeat: 1.0,
            freq: 0.0,
            pres: 0.0,
            pen_n: 0,
            in_slot: -1,
            win: [0; 64],
        }
    }
}

/// Close the open decode chain with the output RMSNorm (`norm_w`, `eps`), the LM head
/// (`head_w`: block format `code`, `[vocab][hidden.len()]`, a registered device pointer) and
/// the device pick from `logit_scale` x its logits (the argmax; the draw `sample` describes
/// where it is Some) into `pipe_tok[out_slot]`, every buffer committed as step `handle` and
/// not waited. `Err` = the chained layers failed.
///
/// # Safety
/// `head_w` must be a live device pointer from this backend's registry; `norm_w` holds
/// `hidden.len()` floats.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pipe_head(
    stream: &MlxStream,
    hidden: &mut [f32],
    norm_w: &[f32],
    eps: f32,
    code: i32,
    head_w: *const c_void,
    vocab: usize,
    logit_scale: f32,
    out_slot: usize,
    handle: usize,
    sample: Option<&PipeSampleArgs>,
) -> Result<PipeHead, MlxError> {
    if norm_w.len() < hidden.len() {
        return Ok(PipeHead::NotTaken);
    }
    match rsl_mlx_pipe_head(
        stream.raw(),
        hidden.as_mut_ptr(),
        norm_w.as_ptr(),
        eps,
        code,
        head_w,
        vocab as c_int,
        hidden.len() as c_int,
        logit_scale,
        out_slot as c_int,
        (handle & 3) as c_int,
        sample.map_or(std::ptr::null(), |a| a as *const PipeSampleArgs),
    ) {
        1 => Ok(PipeHead::Submitted),
        2 => Ok(PipeHead::Drained),
        0 => Ok(PipeHead::NotTaken),
        _ => Err(MlxError::Kernel(0)),
    }
}

/// Wait for step `handle` and read `pipe_tok[slot]` (None: just wait). `Err` = the GPU
/// reported an error.
pub fn pipe_wait(stream: &MlxStream, handle: usize, slot: Option<usize>) -> Result<u32, MlxError> {
    let mut tok: u32 = 0;
    let s = slot.map(|s| s as c_int).unwrap_or(-1);
    // SAFETY: the stream is live; `tok` is a valid out-pointer.
    let rc = unsafe { rsl_mlx_pipe_wait(stream.raw(), (handle & 3) as c_int, s, &mut tok) };
    if rc == 1 {
        Ok(tok)
    } else {
        Err(MlxError::Kernel(0))
    }
}

/// The logits a waited step `handle` left (`out.len()` = vocab) of a `d_model` model:
/// `true` = copied.
pub fn pipe_logits(stream: &MlxStream, handle: usize, d_model: usize, out: &mut [f32]) -> bool {
    // SAFETY: the stream is live; `out` holds `out.len()` floats.
    unsafe {
        rsl_mlx_pipe_logits(
            stream.raw(),
            (handle & 3) as c_int,
            d_model as c_int,
            out.len() as c_int,
            out.as_mut_ptr(),
        ) == 1
    }
}

/// The pipelined decode's device argmax over HOST logits (`scale` x each; the parity probe):
/// None where it could not run.
pub fn pipe_argmax(stream: &MlxStream, x: &[f32], scale: f32) -> Option<u32> {
    if x.is_empty() {
        return None;
    }
    let mut out: u32 = 0;
    // SAFETY: the stream is live; `x` holds `x.len()` floats.
    let rc =
        unsafe { rsl_mlx_pipe_argmax(stream.raw(), x.as_ptr(), x.len() as c_int, scale, &mut out) };
    (rc == 1).then_some(out)
}

/// The pipelined decode's device draw over HOST logits (`scale` x each; the parity probe):
/// None where it could not run.
pub fn pipe_sample(stream: &MlxStream, x: &[f32], scale: f32, a: &PipeSampleArgs) -> Option<u32> {
    if x.is_empty() {
        return None;
    }
    let mut out: u32 = 0;
    // SAFETY: the stream is live; `x` holds `x.len()` floats; `a` is a valid pointer.
    let rc = unsafe {
        rsl_mlx_pipe_sample(
            stream.raw(),
            x.as_ptr(),
            x.len() as c_int,
            scale,
            a,
            &mut out,
        )
    };
    (rc == 1).then_some(out)
}

/// One set of MoE experts for [`moe_ffn_f32`]: each expert's gate / up / down DEVICE
/// pointers (this stream's registry-resolvable buffers), the block format code of the gates /
/// ups and of the downs, the FFN width, and each expert's weight.
pub struct MoeSet<'a> {
    pub gate: &'a [*const c_void],
    pub up: &'a [*const c_void],
    pub down: &'a [*const c_void],
    pub code_gu: i32,
    pub code_down: i32,
    pub d_ff: usize,
    pub weights: &'a [f32],
}

/// A MoE layer's decode FFN on the Metal device after an attention-only
/// [`decode_attn_block_f32`] (which returned `hidden`, the post-attention residual, and `x`,
/// the FFN input the host routed on): the routed experts' gate / up, SiLU (`gelu`: GeGLU) ·
/// up, their downs and one weighted combine into the residual — `shared` one more expert
/// with its own width and weight — encoded into a NEW decode chain that is left open: the
/// next layer's block continues it (`chain_in`), [`decode_block_drain`] completes it.
/// `Ok(true)` = encoded; `Ok(false)` = declined, nothing encoded (a chain already open, a
/// format / K the matvecs do not take, more than 64 experts); `Err` = declined on an error
/// (a buffer or pipeline missing).
///
/// # Safety
///
/// No other thread may use `stream` until the chain is drained; every pointer in `routed` /
/// `shared` is a live device buffer of this stream holding the format and shape it claims
/// (`[d_ff][d_model]` gate / up, `[d_model][d_ff]` down).
pub unsafe fn moe_ffn_f32(
    stream: &MlxStream,
    x: &[f32],
    hidden: &[f32],
    routed: &MoeSet<'_>,
    shared: Option<&MoeSet<'_>>,
    gelu: bool,
) -> Result<bool, MlxError> {
    let d_model = x.len();
    let n = routed.gate.len();
    if hidden.len() != d_model
        || n == 0
        || routed.up.len() != n
        || routed.down.len() != n
        || routed.weights.len() != n
        || shared.is_some_and(|s| s.gate.len() != 1 || s.up.len() != 1 || s.down.len() != 1)
    {
        return Ok(false);
    }
    let null = core::ptr::null();
    let (sff, sg, su, skgu, sd, skd, sw) = match shared {
        Some(s) => (
            s.d_ff as c_int,
            s.gate[0],
            s.up[0],
            s.code_gu,
            s.down[0],
            s.code_down,
            s.weights.first().copied().unwrap_or(1.0),
        ),
        None => (0, null, null, 0, null, 0, 0.0),
    };
    let r = rsl_mlx_moe_ffn_f32(
        stream.raw(),
        x.as_ptr(),
        hidden.as_ptr(),
        d_model as c_int,
        n as c_int,
        routed.d_ff as c_int,
        routed.gate.as_ptr(),
        routed.up.as_ptr(),
        routed.code_gu,
        routed.down.as_ptr(),
        routed.code_down,
        routed.weights.as_ptr(),
        sff,
        sg,
        su,
        skgu,
        sd,
        skd,
        sw,
        gelu as c_int,
    );
    let errs = rsl_mlx_consume_error_count();
    // Encoded = a chain is open, whatever else the latch holds: the caller must drain it.
    if r == 1 {
        return Ok(true);
    }
    if errs != 0 {
        return Err(MlxError::Kernel(errs));
    }
    Ok(false)
}

/// Most experts the device router takes ([`moe_ffn_routed_f32`]; its threadgroup arrays).
pub const MOE_ROUTE_MAX_EXPERTS: usize = 512;
/// Most picks a token the device router takes.
pub const MOE_ROUTE_MAX_TOPK: usize = 16;

/// The shared expert of a device-routed MoE decode FFN: its width, gate / up (one format,
/// `[d_ff][d_model]`) and down (`[d_model][d_ff]`) DEVICE pointers.
#[derive(Clone, Copy, Debug)]
pub struct MoeSharedDev {
    pub d_ff: usize,
    pub gate: *const c_void,
    pub up: *const c_void,
    pub code_gu: i32,
    pub down: *const c_void,
    pub code_down: i32,
}

/// A MoE layer for [`moe_ffn_routed_f32`]: the router (`[n_exp][d_model]` f32 or f16 rows,
/// or a block format where `router_code` >= 0 — an MLX directory's MA-quantized router, run
/// through its format's matvec / GEMM; DEVICE), its policy, and the experts as STACKED tensors
/// — expert e's gate / up at `gate + e * stride_gu`, its down at `down + e * stride_down`
/// (DEVICE; one format each). `shared_gate`: the shared expert's sigmoid gate row
/// (`[d_model]`, f32 / f16, or block format `shared_gate_code` >= 0; null = the shared expert
/// weighs 1).
#[derive(Clone, Copy, Debug)]
pub struct MoeRoutedDev {
    pub d_model: usize,
    pub n_exp: usize,
    pub top_k: usize,
    pub router: *const c_void,
    pub router_f16: bool,
    /// The router's block format code (`BlockFmt`), -1 = f32 / f16 rows (`router_f16`).
    pub router_code: i32,
    pub sigmoid: bool,
    pub norm_topk: bool,
    pub scale: f32,
    pub d_ff: usize,
    pub gate: *const c_void,
    pub up: *const c_void,
    pub code_gu: i32,
    pub stride_gu: u64,
    pub down: *const c_void,
    pub code_down: i32,
    pub stride_down: u64,
    pub shared: Option<MoeSharedDev>,
    pub shared_gate: *const c_void,
    pub shared_gate_f16: bool,
    /// The shared gate's block format code, -1 = f32 / f16 rows (`shared_gate_f16`).
    pub shared_gate_code: i32,
    pub gelu: bool,
}

/// The C entry points' router / shared-gate kind: 0 = f32 rows, 1 = f16 rows, 2 + code = a
/// block format (`mlx_route_block_code`).
fn route_kind(f16: bool, code: i32) -> c_int {
    if code >= 0 {
        2 + code
    } else {
        f16 as c_int
    }
}

/// Let the NEXT [`decode_attn_block_f32`] on `stream` chain with its attention alone
/// (`chain_out`), leaving its FFN input on the device for [`moe_ffn_routed_f32`]. One call,
/// one block.
pub fn decode_block_next_moe(stream: &MlxStream) {
    // SAFETY: FFI; the stream is live.
    unsafe { rsl_mlx_decode_block_next_moe(stream.raw()) }
}

/// The FFN input an attention-only chained block left (see [`decode_block_next_moe`]), for
/// the host FFN where the routed FFN could not follow — after [`decode_block_drain`].
/// `false` = none.
///
/// # Safety
///
/// No other thread may use `stream`; the chain has been drained.
pub unsafe fn decode_block_fetch_ffn_in(stream: &MlxStream, out: &mut [f32]) -> bool {
    rsl_mlx_decode_block_fetch_ffn_in(stream.raw(), out.as_mut_ptr(), out.len() as c_int) == 1
}

/// A MoE layer's decode FFN ROUTED ON THE DEVICE, encoded into the decode chain an
/// attention-only block left open ([`decode_block_next_moe`], then the block with
/// `chain_out`): the router, the picked experts' gate / up, SiLU (`gelu`: GeGLU) · up, their
/// downs, the shared expert and one weighted combine into the chain's residual — no host
/// sync before the next layer's block. `dry_run`: check every format, shape and pointer
/// without a chain (nothing encoded) — ask before letting the block chain. `Ok(true)` = ok /
/// encoded, `Ok(false)` = declined (nothing encoded), `Err` = declined on an error.
///
/// # Safety
///
/// No other thread may use `stream` until the chain is drained; every pointer in `m` is a
/// live device buffer of this stream's device holding the format and shape it claims (all
/// `n_exp` experts at their strides); `sel_bias` is `n_exp` long.
pub unsafe fn moe_ffn_routed_f32(
    stream: &MlxStream,
    m: &MoeRoutedDev,
    sel_bias: Option<&[f32]>,
    dry_run: bool,
) -> Result<bool, MlxError> {
    if sel_bias.is_some_and(|b| b.len() != m.n_exp)
        || m.n_exp > MOE_ROUTE_MAX_EXPERTS
        || m.top_k > MOE_ROUTE_MAX_TOPK
    {
        return Ok(false);
    }
    let null = core::ptr::null();
    let (sff, sg, su, skgu, sd, skd) = match m.shared {
        Some(s) => (
            s.d_ff as c_int,
            s.gate,
            s.up,
            s.code_gu,
            s.down,
            s.code_down,
        ),
        None => (0, null, null, 0, null, 0),
    };
    let r = rsl_mlx_moe_ffn_routed_f32(
        stream.raw(),
        m.d_model as c_int,
        m.n_exp as c_int,
        m.top_k as c_int,
        m.router,
        route_kind(m.router_f16, m.router_code),
        sel_bias.map_or(core::ptr::null(), |b| b.as_ptr()),
        m.sigmoid as c_int,
        m.norm_topk as c_int,
        m.scale,
        m.d_ff as c_int,
        m.gate,
        m.up,
        m.code_gu,
        m.stride_gu,
        m.down,
        m.code_down,
        m.stride_down,
        sff,
        sg,
        su,
        skgu,
        sd,
        skd,
        m.shared_gate,
        route_kind(m.shared_gate_f16, m.shared_gate_code),
        m.gelu as c_int,
        dry_run as c_int,
    );
    let errs = rsl_mlx_consume_error_count();
    if r == 1 {
        return Ok(true);
    }
    if errs != 0 {
        return Err(MlxError::Kernel(errs));
    }
    Ok(false)
}

/// A MoE layer's PREFILL FFN ROUTED AND SORTED ON THE DEVICE, after an attention-only
/// [`prefill_block_f32`] call (`d_ff` 0) kept the chunk's residual and FFN input on `stream`:
/// the router's logits, picks and weights for every token (the decode router's semantics,
/// [`moe_ffn_routed_f32`]), the rows sorted by expert on the GPU into the grouped GEMMs'
/// padded runs and tile records, the experts (indirect grouped launches), the shared expert
/// and one combine into the residual. Nothing waits: the command buffer is deferred like the
/// chained prefill blocks' ([`prefill_settle`]). `sel_bias`: a DEVICE f32 vector of `n_exp`
/// (null = none). `dry_run`: check formats, shapes, pointers and pipelines only. `Ok(true)` =
/// committed / ok, `Ok(false)` = declined (nothing encoded: the residual intact), `Err` = a
/// GPU failure (the residual is lost) or a decline on an error.
///
/// # Safety
///
/// No other thread may use `stream`; every pointer in `m` (and `sel_bias`) is a live device
/// buffer of this stream's device holding the format and shape it claims (all `n_exp`
/// experts at their strides).
pub unsafe fn moe_prefill_routed_f32(
    stream: &MlxStream,
    m: &MoeRoutedDev,
    sel_bias: *const c_void,
    n_tok: usize,
    dry_run: bool,
) -> Result<bool, MlxError> {
    if m.n_exp > MOE_ROUTE_MAX_EXPERTS || m.top_k > MOE_ROUTE_MAX_TOPK || n_tok == 0 {
        return Ok(false);
    }
    let null = core::ptr::null();
    let (sff, sg, su, skgu, sd, skd) = match m.shared {
        Some(s) => (
            s.d_ff as c_int,
            s.gate,
            s.up,
            s.code_gu,
            s.down,
            s.code_down,
        ),
        None => (0, null, null, 0, null, 0),
    };
    let r = rsl_mlx_moe_prefill_routed_f32(
        stream.raw(),
        n_tok as c_int,
        m.d_model as c_int,
        m.n_exp as c_int,
        m.top_k as c_int,
        m.router,
        route_kind(m.router_f16, m.router_code),
        sel_bias,
        m.sigmoid as c_int,
        m.norm_topk as c_int,
        m.scale,
        m.d_ff as c_int,
        m.gate,
        m.up,
        m.code_gu,
        m.stride_gu,
        m.down,
        m.code_down,
        m.stride_down,
        sff,
        sg,
        su,
        skgu,
        sd,
        skd,
        m.shared_gate,
        route_kind(m.shared_gate_f16, m.shared_gate_code),
        m.gelu as c_int,
        dry_run as c_int,
    );
    let errs = rsl_mlx_consume_error_count();
    if r == 1 {
        return Ok(true);
    }
    if r < 0 || errs != 0 {
        return Err(MlxError::Kernel(errs.max(1)));
    }
    Ok(false)
}

/// The generic per-layer forward's extras both Metal blocks take (`GenModel`: Gemma 2 / 3,
/// GLM-4): the SANDWICH norms (HOST f32, `d_model` each; null = absent) — the attention
/// output normed by `post_attn_norm` before its residual add, the FFN output by
/// `post_ffn_norm` — and `gelu` (GeGLU: gelu-tanh where SwiGLU has SiLU). Any of them, or
/// `need_ffn`, needs the block's FFN: a block that would leave the FFN to the host (a weight
/// format it has no kernel for) declines instead.
#[derive(Clone, Copy, Debug)]
pub struct GenExtras {
    pub post_attn_norm: *const f32,
    pub post_ffn_norm: *const f32,
    pub gelu: bool,
    pub need_ffn: bool,
    /// The K / V mirrors passed are f16, not f32: the host cache's own f16 slabs
    /// ([`MlxHostBuf`]), which the block attends over in place on unified memory.
    pub kv_f16: bool,
    /// [`prefill_block_f32`] only, with `keep_hidden`: CHAIN — commit and return without
    /// waiting, so the GPU runs this layer while the host encodes the next. The caller
    /// must not read the K / V it passed (or free it) before a fetch or
    /// [`prefill_settle`]. `RUSTLLAMA_MLX_PREFILL_CHAIN=0` waits anyway.
    pub chain: bool,
}

impl GenExtras {
    /// The C side's `act` flags: bit 0 GeGLU, bit 1 the FFN must run, bit 2 f16 K/V, bit 3
    /// chain (the prefill block).
    fn act(&self) -> c_int {
        self.gelu as c_int
            | (self.need_ffn as c_int) << 1
            | (self.kv_f16 as c_int) << 2
            | (self.chain as c_int) << 3
    }
}

impl Default for GenExtras {
    fn default() -> Self {
        Self {
            post_attn_norm: core::ptr::null(),
            post_ffn_norm: core::ptr::null(),
            gelu: false,
            need_ffn: false,
            kv_f16: false,
            chain: false,
        }
    }
}

/// A prefill block's weight: a device pointer to the packed bytes + its block format
/// code (`rsl_formats.h`, as [`decode_attn_block_f32`]'s).
#[derive(Clone, Copy, Debug)]
pub struct PrefillWeight {
    pub ptr: *const c_void,
    pub code: i32,
}

/// The seven weights of a dense layer for [`prefill_block_f32`].
#[derive(Clone, Copy, Debug)]
pub struct PrefillWeights {
    pub q: PrefillWeight,
    pub k: PrefillWeight,
    pub v: PrefillWeight,
    pub o: PrefillWeight,
    pub gate: PrefillWeight,
    pub up: PrefillWeight,
    pub down: PrefillWeight,
    pub d_ff: u32,
}

/// A prefill block's geometry.
#[derive(Clone, Copy, Debug)]
pub struct PrefillShape {
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub d_model: u32,
    pub kv_len_base: u32,
    pub n_new: u32,
    pub max_ctx: u32,
    pub rms_eps: f32,
    /// SWA window (0 = full causal).
    pub window: u32,
    /// Attention-logit soft-cap (0 = off).
    pub softcap: f32,
    /// q / k stored with INTERLEAVED rotation pairs (2j, 2j + 1).
    pub rope_interleaved: bool,
}

/// The layer's small tensors for [`prefill_block_f32`], HOST f32: the two RMSNorm weights
/// (`d_model`), RoPE's inverse frequencies (`head_dim / 2`), and the optional Qwen3 q / k
/// head norms (`head_dim`) and q / k / v biases (`d_q`, `d_kv`, `d_kv`; null = absent).
#[derive(Clone, Copy, Debug)]
pub struct PrefillNorms {
    pub attn_norm: *const f32,
    pub ffn_norm: *const f32,
    pub inv_freq: *const f32,
    pub q_norm: *const f32,
    pub k_norm: *const f32,
    pub bias: [*const f32; 3],
}

/// The device-resident PREFILL block (`rsl_mlx_prefill_block_f32`): one DENSE layer over
/// an `n_new`-row chunk in ONE command buffer — row RMSNorm, the q / k / v GEMMs, one fused
/// post (biases, head norms, RoPE, the chunk's K / V rows into the f32 mirrors at
/// `kv_len_base..`), the tiled flash prefill over the mirrors, o, residual + RMSNorm, the
/// SwiGLU FFN and its residual add — one commit and wait. `hidden` (`n_new · d_model`) is
/// read unless `hidden_resident` (the previous call kept the residual on the device with
/// `keep_hidden`) and written unless `keep_hidden` ([`prefill_block_fetch`] reads it
/// later). `Ok(true)` = ran; `Ok(false)` = declined, nothing ran (a kept residual is
/// intact); `Err` = the GPU failed (the residual is lost).
///
/// # Safety
///
/// The weight pointers are registered device buffers' packed bytes of the shape's
/// matrices; the norm pointers are host slices of the documented lengths (or null where
/// optional); `hidden` holds `n_new · d_model` floats; the mirrors are registered device
/// buffers of `n_kv_heads · max_ctx · head_dim` f32. No other thread uses `stream`.
pub unsafe fn prefill_block_f32(
    stream: &MlxStream,
    w: &PrefillWeights,
    norms: &PrefillNorms,
    gen: GenExtras,
    hidden: *mut f32,
    k_mirror: *mut c_void,
    v_mirror: *mut c_void,
    shape: PrefillShape,
    hidden_resident: bool,
    keep_hidden: bool,
) -> Result<bool, MlxError> {
    let r = rsl_mlx_prefill_block_f32(
        stream.raw(),
        w.q.ptr,
        w.q.code,
        w.k.ptr,
        w.k.code,
        w.v.ptr,
        w.v.code,
        w.o.ptr,
        w.o.code,
        w.gate.ptr,
        w.gate.code,
        w.up.ptr,
        w.up.code,
        w.down.ptr,
        w.down.code,
        w.d_ff as c_int,
        norms.attn_norm,
        norms.ffn_norm,
        norms.inv_freq,
        norms.q_norm,
        norms.k_norm,
        norms.bias[0],
        norms.bias[1],
        norms.bias[2],
        gen.post_attn_norm,
        gen.post_ffn_norm,
        gen.act(),
        hidden,
        k_mirror,
        v_mirror,
        shape.n_heads as c_int,
        shape.n_kv_heads as c_int,
        shape.head_dim as c_int,
        shape.d_model as c_int,
        shape.kv_len_base as c_int,
        shape.n_new as c_int,
        shape.max_ctx as c_int,
        shape.rms_eps,
        shape.window as c_int,
        shape.softcap,
        shape.rope_interleaved as c_int,
        hidden_resident as c_int,
        keep_hidden as c_int,
    );
    // The latch is drained either way; a decline (0) ran nothing, whatever it latched (a
    // pipeline that did not build).
    let errs = consume_error_count();
    match r {
        1 => Ok(true),
        0 => Ok(false),
        _ => Err(MlxError::Kernel(errs)),
    }
}

/// Copy the residual [`prefill_block_f32`] kept on the device into `hidden` (the kept
/// chunk's `n_new · d_model` floats). `false` = no kept residual of that size.
///
/// # Safety
///
/// No other thread uses `stream`.
pub unsafe fn prefill_block_fetch(stream: &MlxStream, hidden: &mut [f32]) -> bool {
    rsl_mlx_prefill_block_fetch(
        stream.raw(),
        hidden.as_mut_ptr(),
        hidden.len() as core::ffi::c_long,
    ) == 1
}

/// Copy the FFN input an ATTENTION-ONLY [`prefill_block_f32`] call (`d_ff` 0, the FFN
/// weights null) left on the device — the chunk's post-attention norm, `n_new · d_model` —
/// into `out`, for the router. `false` = none of that size.
///
/// # Safety
///
/// No other thread uses `stream`.
pub unsafe fn prefill_block_fetch_ffn_in(stream: &MlxStream, out: &mut [f32]) -> bool {
    rsl_mlx_prefill_block_fetch_ffn_in(
        stream.raw(),
        out.as_mut_ptr(),
        out.len() as core::ffi::c_long,
    ) == 1
}

/// Wait for every prefill command buffer committed and not waited on `stream` — CHAINED
/// [`prefill_block_f32`] calls ([`GenExtras::chain`]), the MoE prefill — before the host
/// reads or frees what they write (the K / V a chained block was handed). `false` = one
/// failed (latched; a kept residual is lost).
///
/// # Safety
///
/// No other thread uses `stream`.
pub unsafe fn prefill_settle(stream: &MlxStream) -> bool {
    rsl_mlx_prefill_settle(stream.raw()) == 1
}

/// A prefill chunk's MoE routing for [`moe_prefill_f32`]: the chunk's `n_tok · top_k`
/// (token, pick) rows sorted by expert. Sorted row `i` is token `perm[i]`; group `g` (one
/// expert) is rows `first[g] .. first[g] + rows[g]`; `combine[t · top_k + j]` is token `t`'s
/// pick `j`'s sorted row and `wts[t · top_k + j]` its routing weight.
pub struct MoeChunkRouting<'a> {
    pub perm: &'a [i32],
    pub combine: &'a [i32],
    pub wts: &'a [f32],
    pub first: &'a [i32],
    pub rows: &'a [i32],
    pub top_k: usize,
}

/// The routed experts of a [`moe_prefill_f32`] call as STACKED tensors: `n_exp` experts'
/// gate / up matrices at `stride_gu` bytes from `gate` / `up` and their downs at
/// `stride_down` from `down` (registered device pointers, the stacked expert tensors), and
/// group `g`'s expert `expert[g]`. Given, every expert's GEMM of a stage runs as ONE launch
/// over all of them; the per-expert pointers stay the fallback.
pub struct MoeStacked<'a> {
    pub gate: *const c_void,
    pub up: *const c_void,
    pub down: *const c_void,
    pub stride_gu: u64,
    pub stride_down: u64,
    pub n_exp: usize,
    pub expert: &'a [i32],
}

/// A MoE layer's routed + shared experts over an `n_tok`-row prefill chunk
/// (`rsl_mlx_moe_prefill_f32`), after an attention-only [`prefill_block_f32`] call kept the
/// residual and left the FFN input on the device: ONE command buffer — the rows gathered
/// into expert order, each expert's gate / up / down GEMM over its rows, one SiLU (GeGLU
/// with `gelu`), the shared expert over every row (gated per token by `shared_scale`, else
/// 1), one combine into the residual, which stays resident. `routed` holds group `g`'s
/// expert at index `g` (its `weights` unused: the routing carries them); `shared` one
/// expert. `Ok(true)` = ran; `Ok(false)` = declined, nothing ran (the residual intact);
/// `Err` = the GPU failed (the residual is lost).
///
/// # Safety
///
/// The weight pointers are registered device buffers' packed bytes of `d_ff x d_model`
/// (gate / up) and `d_model x d_ff` (down) matrices in the given formats (the shared
/// expert's of its own width); no other thread uses `stream`.
pub unsafe fn moe_prefill_f32(
    stream: &MlxStream,
    n_tok: usize,
    d_model: usize,
    routing: &MoeChunkRouting<'_>,
    routed: &MoeSet<'_>,
    shared: Option<&MoeSet<'_>>,
    shared_scale: Option<&[f32]>,
    gelu: bool,
    stacked: Option<&MoeStacked<'_>>,
) -> Result<bool, MlxError> {
    let r_rows = n_tok * routing.top_k;
    let groups = routing.first.len();
    if n_tok == 0
        || routing.top_k == 0
        || groups == 0
        || routing.rows.len() != groups
        || routed.gate.len() != groups
        || routed.up.len() != groups
        || routed.down.len() != groups
        || routing.perm.len() != r_rows
        || routing.combine.len() != r_rows
        || routing.wts.len() != r_rows
        || shared_scale.is_some_and(|s| s.len() != n_tok)
        || shared.is_some_and(|s| s.gate.len() != 1 || s.up.len() != 1 || s.down.len() != 1)
    {
        return Ok(false);
    }
    let null = core::ptr::null::<c_void>();
    // A stacked set that does not name every group's expert is ignored.
    let stacked = stacked.filter(|st| st.expert.len() == groups && st.n_exp > 0);
    let (sh_ff, wg_s, wu_s, kgu_s, wd_s, kd_s) = match shared {
        Some(s) => (
            s.d_ff as c_int,
            s.gate[0],
            s.up[0],
            s.code_gu,
            s.down[0],
            s.code_down,
        ),
        None => (0, null, null, 0, null, 0),
    };
    let r = rsl_mlx_moe_prefill_f32(
        stream.raw(),
        n_tok as c_int,
        d_model as c_int,
        routed.d_ff as c_int,
        routing.top_k as c_int,
        routing.perm.as_ptr(),
        routing.combine.as_ptr(),
        routing.wts.as_ptr(),
        groups as c_int,
        routing.first.as_ptr(),
        routing.rows.as_ptr(),
        routed.gate.as_ptr(),
        routed.up.as_ptr(),
        routed.code_gu,
        routed.down.as_ptr(),
        routed.code_down,
        sh_ff,
        wg_s,
        wu_s,
        kgu_s,
        wd_s,
        kd_s,
        shared_scale.map_or(core::ptr::null(), |s| s.as_ptr()),
        gelu as c_int,
        stacked.map_or(null, |st| st.gate),
        stacked.map_or(null, |st| st.up),
        stacked.map_or(null, |st| st.down),
        stacked.map_or(0, |st| st.stride_gu),
        stacked.map_or(0, |st| st.stride_down),
        stacked.map_or(core::ptr::null(), |st| st.expert.as_ptr()),
        stacked.map_or(0, |st| st.n_exp as c_int),
    );
    // The latch is drained either way; a decline (0) ran nothing.
    let errs = consume_error_count();
    match r {
        1 => Ok(true),
        0 => Ok(false),
        _ => Err(MlxError::Kernel(errs)),
    }
}

// ============================================================
// Device-resident packed-matvec cache (host-orchestrated dispatch)
// ============================================================
//
// The MLX analogue of the CUDA/SYCL packed-matvec dispatch. The shape is
// copied verbatim from CUDA (upload each weight ONCE, keyed by the host
// pointer of the GGUF weight bytes; reuse for every subsequent matvec)
// even though Apple Silicon is UNIFIED-MEMORY: keeping the identical shape
// makes the accel-layer dispatch backend-agnostic. On Apple the "upload"
// (H2D memcpy into a StorageModeShared MTLBuffer) is cheap, and Phase 1 may
// replace it with a zero-copy MTLBuffer wrap of the existing weight bytes
// (`newBufferWithBytesNoCopy:`), collapsing the cache to a pointer table.
//
// This cache owns a stream and is used from a single lock holder at a time
// (the accel layer wraps it in a mutex): Metal command submissions here are
// serialized, so concurrent forward passes are correct if slower. The
// dominant compute (packed matvecs) routes here; attention / norms stay on
// the proven CPU path in v1.

/// Which packed quant the Metal matvec cache can dispatch — the shared
/// [`rustllama_kernels_common::PackedKind`] (one enum for every device cache; each
/// variant maps to an `rsl_mlx_matvec_*_packed_f32` kernel).
pub use rustllama_kernels_common::PackedKind as MlxPackedKind;

/// An owned device allocation (raw pointer + capacity), freed on drop via
/// its owning stream. Not tied to the stream by lifetime so it can be
/// cached alongside the stream inside [`MlxMatvecCache`]; the cache
/// declares its buffers BEFORE the stream so they drop first.
struct RawDevBuf {
    ptr: *mut c_void,
    cap_bytes: usize,
    raw_stream: *mut RslMlxStreamRaw,
}

impl RawDevBuf {
    fn alloc(stream: &MlxStream, n_bytes: usize) -> Option<Self> {
        if n_bytes == 0 {
            return None;
        }
        // SAFETY: FFI; null on failure.
        let ptr = unsafe { rsl_mlx_malloc_device(stream.raw(), n_bytes as u64) };
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                cap_bytes: n_bytes,
                raw_stream: stream.raw(),
            })
        }
    }
    /// Upload `src` bytes (must be <= cap). Returns false on failure.
    fn upload(&mut self, src: &[u8]) -> bool {
        if src.len() > self.cap_bytes {
            return false;
        }
        // SAFETY: FFI; ptr is a live device allocation of cap_bytes.
        let rc = unsafe {
            rsl_mlx_memcpy_h2d(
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
            rsl_mlx_memcpy_d2h(
                self.raw_stream,
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                dst.len() as u64,
            )
        };
        rc == 0
    }
}

impl Drop for RawDevBuf {
    fn drop(&mut self) {
        // SAFETY: ptr came from this stream's allocator; freed once.
        unsafe { rsl_mlx_free(self.raw_stream, self.ptr) };
    }
}

/// A host mapping (a model file's) that holds some weight's bytes: what
/// [`MlxMatvecCache`] wraps as a no-copy device buffer instead of copying the weight.
pub struct HostMapping {
    /// The mapping's first byte and length.
    pub base: *const u8,
    pub len: usize,
    /// The mapping's owner, kept alive by the device buffer that wraps it.
    pub owner: Box<dyn std::any::Any + Send + Sync>,
}

/// Finds the [`HostMapping`] holding host bytes `[ptr, ptr + len)`, or `None` (a heap
/// copy, a format re-laid at load): installed by the model layer, which knows the GGUF
/// mappings ([`set_host_mapping_resolver`]).
pub type HostMappingResolver = fn(*const u8, usize) -> Option<HostMapping>;

static HOST_MAPPING_RESOLVER: std::sync::OnceLock<HostMappingResolver> = std::sync::OnceLock::new();

/// Install the resolver the weight caches ask before copying a weight (once a process;
/// a second call is ignored).
pub fn set_host_mapping_resolver(f: HostMappingResolver) {
    let _ = HOST_MAPPING_RESOLVER.set(f);
}

/// `RUSTLLAMA_MLX_NOCOPY=0` copies every weight into a buffer of its own again.
fn nocopy_weights_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_MLX_NOCOPY").map_or(true, |v| v != "0"))
}

/// The deallocator of a no-copy wrap: drops the mapping's owner (a leaked
/// `Box<Box<dyn Any>>`, a thin pointer through the C side).
unsafe extern "C" fn release_host_mapping(p: *mut c_void) {
    if !p.is_null() {
        // SAFETY: `p` came from `Box::into_raw` in `MlxMatvecCache::wrap_weight`, and the
        // C side calls this exactly once (the buffer's deallocator, or its failure path).
        drop(unsafe { Box::from_raw(p as *mut Box<dyn std::any::Any + Send + Sync>) });
    }
}

/// A cached weight: a buffer of its own (the bytes copied in), or bytes that already
/// lie inside one of the cache's no-copy wraps of a mapped file (bound in place: the
/// host address is the device address).
enum WeightBuf {
    Copy(RawDevBuf),
    Mapped { ptr: *mut c_void, len: usize },
}

impl WeightBuf {
    fn ptr(&self) -> *mut c_void {
        match self {
            Self::Copy(b) => b.ptr,
            Self::Mapped { ptr, .. } => *ptr,
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Copy(b) => b.cap_bytes,
            Self::Mapped { len, .. } => *len,
        }
    }
    /// Bytes this entry holds beyond the mapping (counted against the budget).
    fn copied_bytes(&self) -> usize {
        match self {
            Self::Copy(b) => b.cap_bytes,
            Self::Mapped { .. } => 0,
        }
    }
}

/// A no-copy device buffer over a mapped file's pages (`rsl_mlx_wrap_host`): its
/// registry entry goes on drop; the buffer itself, and with it the mapping's owner,
/// once no command buffer holds it.
struct NoCopyWrap {
    base: *mut c_void,
    len: usize,
    raw_stream: *mut RslMlxStreamRaw,
}

impl Drop for NoCopyWrap {
    fn drop(&mut self) {
        // SAFETY: `base` is a registry entry this wrap created; removed once.
        unsafe { rsl_mlx_free(self.raw_stream, self.base) };
    }
}

/// Process-/model-lifetime device-resident weight cache + scratch for the
/// packed-matvec MLX dispatch. See the module comment above.
pub struct MlxMatvecCache {
    // Declared before `stream` so buffers drop (and free) first.
    weights: HashMap<usize, WeightBuf>,
    // The no-copy wraps of mapped model files that `Mapped` weights lie in.
    wraps: Vec<NoCopyWrap>,
    x_scratch: Option<RawDevBuf>,
    out_scratch: Option<RawDevBuf>,
    // B2 (Kindi rmsfold): device-resident folded-projection scratch — GPU
    // RMSNorm → GPU Hadamard → matvec with the activation kept resident (mirror
    // of the CUDA cache's rmsfold fields). `_hidden`/`_hnorm`/`_xrot` are the
    // per-stage activations (k), `_out` the matvec result (max m); `_wnorm` /
    // `_signs` cache the per-layer norm weight + sign vector, keyed by
    // (host_ptr, len) so they upload once per layer-constant.
    rmsfold_hidden: Option<RawDevBuf>,
    rmsfold_hnorm: Option<RawDevBuf>,
    rmsfold_xrot: Option<RawDevBuf>,
    rmsfold_out: Option<RawDevBuf>,
    rmsfold_wnorm: Option<RawDevBuf>,
    rmsfold_wnorm_key: Option<(usize, usize)>,
    rmsfold_signs: Option<RawDevBuf>,
    rmsfold_signs_key: Option<(usize, usize)>,
    // B2 (Kindi rmsfold+smfold): device-resident dense-FFN scratch (mirror of the
    // CUDA cache's ffn fields). `_gate`/`_up`/`_act`/`_arot` are the width-`d_ff`
    // stages (gate/up matvec outputs, the SiLU-gate product, and its Hadamard-
    // rotated down-proj input); the width-`d` stages reuse the `rmsfold_*` buffers
    // (qkv + FFN never run in the same layer). `_wnorm` is a SEPARATE norm cache
    // (post-attention norm, distinct from the attn-norm `rmsfold_wnorm`);
    // `_signs_ff` caches the width-`d_ff` down-input signs. Both host-addr-keyed.
    ffn_gate: Option<RawDevBuf>,
    ffn_up: Option<RawDevBuf>,
    ffn_act: Option<RawDevBuf>,
    ffn_arot: Option<RawDevBuf>,
    ffn_wnorm: Option<RawDevBuf>,
    ffn_wnorm_key: Option<(usize, usize)>,
    ffn_signs_ff: Option<RawDevBuf>,
    ffn_signs_ff_key: Option<(usize, usize)>,
    used_bytes: usize,
    budget_bytes: usize,
    // AirLLM-style layer streaming (mirror of CudaMatvecCache). `stream_window_layers
    // == 0` (the default) keeps the legacy grow-until-budget behavior —
    // BYTE-IDENTICAL. On Apple unified memory this caps duplicated weight bytes
    // (the "upload" is an intra-RAM copy) rather than fitting a bigger-than-VRAM
    // model, but it still bounds residency for a model larger than the pool.
    stream_window_layers: u32,
    current_layer_tag: u32,
    tick: u64,
    layer_keys: HashMap<u32, Vec<usize>>,
    layer_last_used: HashMap<u32, u64>,
    stream: MlxStream,
}

impl MlxMatvecCache {
    /// Create a cache on `device_index` with a device-memory budget for
    /// cached weights (bytes). `None` when no such device / stream fails.
    pub fn new(device_index: u32, budget_bytes: usize) -> Option<Self> {
        let stream = MlxStream::create(device_index)?;
        Some(Self {
            weights: HashMap::new(),
            wraps: Vec::new(),
            x_scratch: None,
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
            used_bytes: 0,
            budget_bytes,
            stream_window_layers: 0,
            current_layer_tag: 0,
            tick: 0,
            layer_keys: HashMap::new(),
            layer_last_used: HashMap::new(),
            stream,
        })
    }

    /// The device this cache's stream is bound to.
    pub fn device(&self) -> u32 {
        self.stream.device()
    }

    /// Bytes of cached weights currently resident on the device.
    /// Which fast pipelines build on this device, in the mask's layout (bit `i` format
    /// `i`'s decode matvec, bit `32 + i` its GEMM): 0 where `rsl_mlx_fast.metal` did not
    /// compile or the library did not load.
    pub fn fast_available(&self) -> u64 {
        // SAFETY: FFI on the cache's live stream.
        unsafe { rsl_mlx_fast_available(self.stream.raw()) as u64 }
    }

    /// Which bf16-tile 64-token GEMMs build on this device (bit `i` format `i`; see
    /// [`set_fast_bf16_mask`]).
    pub fn fast_bf16_available(&self) -> u32 {
        // SAFETY: FFI on the cache's live stream.
        unsafe { rsl_mlx_fast_bf16_available(self.stream.raw()) as u32 }
    }

    /// `out[N, M] = W . x^T` on the fast kernel of `kind` (N == 1 the decode matvec, else
    /// the simdgroup GEMM): `None` where it is not taken (no fast kernel for the format, its
    /// mask bit off, no pipeline, a shape or alignment it does not handle) and the base
    /// kernel must run; `Some(ok)` where it ran.
    #[allow(clippy::too_many_arguments)]
    fn try_fast(
        &self,
        kind: MlxPackedKind,
        w: *const c_void,
        x: *const f32,
        out: *mut f32,
        m: usize,
        k: usize,
        n: usize,
    ) -> Option<bool> {
        let f = fast_format(kind)?;
        // SAFETY: w / x / out are live device buffers on `self.stream` sized for (M, K, N);
        // the call synchronizes before returning.
        let rc = unsafe {
            rsl_mlx_fast_matvec(
                self.stream.raw(),
                f as c_int,
                w,
                x,
                out,
                m as c_int,
                k as c_int,
                n as c_int,
            )
        };
        if rc == 1 {
            return None;
        }
        Some(rc == 0 && consume_error_count() == 0)
    }

    /// Microseconds per call of `y[N, M] = W . x^T` for block-format `code` (rustllama-kernels-
    /// common's `BlockFmt`), timed on the GPU: `iters` dispatches back to back in one command
    /// buffer, encoded as the forward pass encodes them under the current fast mask, after
    /// one warm-up buffer. The kernel alone — `matvec_packed`'s host round trip costs ~0.3 ms
    /// a call on an M4, longer than a decode matvec. `x` holds `n * k` values; `None` where
    /// the call was not encoded (format, shape, pipeline, budget) or the GPU failed.
    #[allow(clippy::too_many_arguments)]
    pub fn bench_mm(
        &mut self,
        code: i32,
        weight_key: usize,
        w_bytes: &[u8],
        x: &[f32],
        m: usize,
        k: usize,
        n: usize,
        iters: usize,
    ) -> Option<f64> {
        if x.len() < n * k || iters == 0 {
            return None;
        }
        let w = self.weight_device_ptr(weight_key, w_bytes)?;
        let mut xb = RawDevBuf::alloc(&self.stream, n * k * 4)?;
        let yb = RawDevBuf::alloc(&self.stream, n * m * 4)?;
        // SAFETY: f32 -> bytes view of a live slice.
        let xbytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * k * 4) };
        if !xb.upload(xbytes) {
            return None;
        }
        let run = |it: usize| {
            // SAFETY: w / x / y are live device buffers on this cache's stream sized for (M,
            // K, N); the call waits before returning.
            unsafe {
                rsl_mlx_bench_mm(
                    self.stream.raw(),
                    code as c_int,
                    w,
                    xb.ptr as *const f32,
                    yb.ptr as *mut f32,
                    m as c_int,
                    k as c_int,
                    n as c_int,
                    it as c_int,
                )
            }
        };
        if run(1) <= 0 {
            consume_error_count();
            return None;
        }
        let ns = run(iters);
        if consume_error_count() != 0 || ns <= 0 {
            return None;
        }
        Some(ns as f64 / 1e3 / iters as f64)
    }

    pub fn resident_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Drop all cached weights (freeing their device buffers) and reset the
    /// byte counter. Call on model reload: the weight-cache key is the host byte
    /// address, which the allocator reuses across model loads, so a stale entry
    /// would otherwise serve a wrong-sized/`wrong` buffer to the next model or
    /// accumulate until OOM. (Mirrors `CudaMatvecCache::clear`.)
    pub fn clear(&mut self) {
        self.weights.clear();
        self.wraps.clear();
        self.used_bytes = 0;
        self.layer_keys.clear();
        self.layer_last_used.clear();
        self.tick = 0;
        self.stream_window_layers = 0;
        // B2 rmsfold scratch + host-addr cache keys (null the keys so a reload's
        // reused host addresses never serve a stale norm/sign upload).
        self.rmsfold_hidden = None;
        self.rmsfold_hnorm = None;
        self.rmsfold_xrot = None;
        self.rmsfold_out = None;
        self.rmsfold_wnorm = None;
        self.rmsfold_wnorm_key = None;
        self.rmsfold_signs = None;
        self.rmsfold_signs_key = None;
        // B2 FFN scratch + host-addr cache keys.
        self.ffn_gate = None;
        self.ffn_up = None;
        self.ffn_act = None;
        self.ffn_arot = None;
        self.ffn_wnorm = None;
        self.ffn_wnorm_key = None;
        self.ffn_signs_ff = None;
        self.ffn_signs_ff_key = None;
    }

    /// Enable AirLLM layer streaming (`k > 0`) — `ensure_weight` then cycles whole
    /// layers through the cache by evicting the coldest instead of declining.
    /// `0` (default) = legacy grow-until-budget.
    pub fn set_stream_window_layers(&mut self, k: u32) {
        self.stream_window_layers = k;
    }

    /// Tag the layer — or `encode(layer, expert)` — whose weights the next
    /// `ensure_weight` calls belong to (set by the dispatch bridge under the
    /// cache lock), for whole-layer eviction + LRU aging.
    pub fn set_layer_tag(&mut self, tag: u32) {
        self.current_layer_tag = tag;
    }

    fn untrack_key(&mut self, key: usize) {
        for keys in self.layer_keys.values_mut() {
            if let Some(pos) = keys.iter().position(|&k| k == key) {
                keys.swap_remove(pos);
                return;
            }
        }
    }

    fn evict_until_fits(&mut self, need: usize, keep_a: u32, keep_b: u32) -> bool {
        while self.used_bytes + need > self.budget_bytes {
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
                        self.used_bytes = self.used_bytes.saturating_sub(buf.copied_bytes());
                    }
                }
            }
            self.layer_last_used.remove(&victim);
        }
        true
    }

    fn ensure_scratch(slot: &mut Option<RawDevBuf>, stream: &MlxStream, need_bytes: usize) -> bool {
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

    /// Ensure `weight_key`'s bytes are resident; upload on first use.
    /// Returns false if over budget or an alloc/upload fails.
    /// The device pointer (a shared buffer's contents base) of `w_bytes`'s cached upload,
    /// uploading it on first use — for a caller that binds weights itself (the
    /// device-resident decode block), so a weight has ONE device copy whichever path
    /// reads it. Buffers sit in the process-wide registry, so any stream on this device
    /// can bind it. `None` when the budget declines the upload, or under layer streaming
    /// (an eviction could free a pointer the caller still holds).
    pub fn weight_device_ptr(
        &mut self,
        weight_key: usize,
        w_bytes: &[u8],
    ) -> Option<*const c_void> {
        if self.stream_window_layers > 0 || !self.ensure_weight(weight_key, w_bytes) {
            return None;
        }
        self.weights
            .get(&weight_key)
            .map(|b| b.ptr() as *const c_void)
    }

    /// The device pointer of `w` where its bytes lie in a mapped model file this cache
    /// wraps (or now can): the weight bound in place, never copied, with no cache entry —
    /// for a STACKED tensor read at per-expert offsets ([`moe_ffn_routed_f32`]), whose
    /// per-expert views have entries of their own at the same addresses. `None` for an
    /// owned (heap) weight, or under layer streaming.
    pub fn mapped_device_ptr(&mut self, w: &[u8]) -> Option<*const c_void> {
        (self.stream_window_layers == 0 && self.wrap_weight(w))
            .then_some(w.as_ptr() as *const c_void)
    }

    /// Whether `w`'s bytes lie in a mapped model file this cache wraps (or now does):
    /// then the weight is bound in place and never copied. A wrap is the whole mapping
    /// where the device takes a buffer that long, else a window from the weight's page.
    fn wrap_weight(&mut self, w: &[u8]) -> bool {
        if w.is_empty() || !nocopy_weights_enabled() {
            return false;
        }
        let p = w.as_ptr() as usize;
        let e = p + w.len();
        let covered = |x: &NoCopyWrap| x.base as usize <= p && e <= x.base as usize + x.len;
        if self.wraps.iter().any(covered) {
            return true;
        }
        let Some(resolve) = HOST_MAPPING_RESOLVER.get() else {
            return false;
        };
        let Some(m) = resolve(w.as_ptr(), w.len()) else {
            return false;
        };
        let owner = Box::into_raw(Box::new(m.owner)) as *mut c_void;
        let mut len = 0u64;
        // SAFETY: FFI; `owner` is consumed by the C side (released when the buffer is
        // deallocated, or at once on failure), never touched here again.
        let base = unsafe {
            rsl_mlx_wrap_host(
                self.stream.raw(),
                m.base as *const c_void,
                m.len as u64,
                w.as_ptr() as *const c_void,
                w.len() as u64,
                owner,
                Some(release_host_mapping),
                &mut len,
            )
        };
        if base.is_null() {
            return false;
        }
        let wrap = NoCopyWrap {
            base,
            len: len as usize,
            raw_stream: self.stream.raw(),
        };
        let ok = covered(&wrap);
        self.wraps.push(wrap);
        ok
    }

    fn ensure_weight(&mut self, weight_key: usize, w_bytes: &[u8]) -> bool {
        let tag = self.current_layer_tag;
        if self.stream_window_layers > 0 {
            self.tick += 1;
            self.layer_last_used.insert(tag, self.tick);
        }
        if let Some(existing) = self.weights.get(&weight_key) {
            if existing.len() == w_bytes.len() {
                return true;
            }
            // Stale entry from a prior model (host-address key reused across
            // reloads for a different-sized weight) — evict + re-upload so the
            // kernel never reads a wrong-sized buffer. (Clean reload also calls
            // `clear`; this is the per-entry safety net.)
            self.used_bytes = self.used_bytes.saturating_sub(existing.copied_bytes());
            self.weights.remove(&weight_key);
            if self.stream_window_layers > 0 {
                self.untrack_key(weight_key);
            }
        }
        if self.wrap_weight(w_bytes) {
            // Bound in place inside a wrap of its mapped file: no copy, no budget.
            let ptr = w_bytes.as_ptr() as *mut c_void;
            let len = w_bytes.len();
            self.weights
                .insert(weight_key, WeightBuf::Mapped { ptr, len });
            if self.stream_window_layers > 0 {
                self.layer_keys.entry(tag).or_default().push(weight_key);
            }
            return true;
        }
        if self.used_bytes + w_bytes.len() > self.budget_bytes {
            // Over budget. Legacy: decline → caller falls back to CPU. Streaming:
            // evict the coldest whole layer(s) to cycle the window.
            if self.stream_window_layers == 0 || !self.evict_until_fits(w_bytes.len(), tag, tag) {
                return false;
            }
        }
        let Some(mut buf) = RawDevBuf::alloc(&self.stream, w_bytes.len()) else {
            return false;
        };
        if !buf.upload(w_bytes) {
            return false;
        }
        self.used_bytes += w_bytes.len();
        self.weights.insert(weight_key, WeightBuf::Copy(buf));
        if self.stream_window_layers > 0 {
            self.layer_keys.entry(tag).or_default().push(weight_key);
        }
        true
    }

    /// B2 (Kindi rmsfold): device-resident folded Q/K/V projection for a hybrid
    /// attention layer (Bonsai PTQ1_0). The pre-attention RMSNorm + the Prism
    /// block-Hadamard rotation run ON the GPU and the rotated activation STAYS
    /// resident while all three projections (`wq`/`wk`/`wv`) read it — mirror of
    /// `CudaMatvecCache::matvec_ptq1_0_qkv_rmsfold`. q/k/v share one rmsfold (the
    /// WHT depends only on the input + its width). Returns false (⇒ caller runs
    /// the byte-identical CPU rmsnorm+rotate+matvec path) on any bad shape /
    /// budget / kernel failure.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_ptq1_0_qkv_rmsfold(
        &mut self,
        // `kind` is the folded weight format — `Ptq1_0` or its 2-bit `Pq2_0`
        // sibling (both Prism, k%128). rmsnorm/hadamard are dtype-agnostic; only
        // the per-projection matvec + row-bytes differ.
        kind: MlxPackedKind,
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
        if !matches!(kind, MlxPackedKind::Ptq1_0 | MlxPackedKind::Pq2_0) {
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
        // alone suffices.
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
            let w_ptr = self.weights[&w_key].ptr();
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

    /// B2 (Kindi rmsfold+smfold): device-resident dense FFN for a hybrid layer
    /// (Bonsai PTQ1_0) — the MLX mirror of `CudaMatvecCache::matvec_ptq1_0_ffn_
    /// rmsfold_smfold`. The whole FFN runs on this cache's stream over its
    /// resident weights with the activation kept device-resident: GPU RMSNorm →
    /// Hadamard (gate/up input) → gate + up matvec → SiLU-gate → Hadamard (down
    /// input, "smfold") → down matvec → one D2H. Eliminates the per-projection CPU
    /// rotation + host round-trips the CPU `dense_ffn_one_into` pays.
    ///
    /// `hidden` is the raw d_model input (the device path re-norms it with
    /// `norm_weight` = the post-attention norm, matching the CPU path's `tmp_d`);
    /// `signs_in` is the width-`d` sign vector (gate/up input), `signs_ff` the
    /// width-`d_ff` one (down input). Writes `out` = `w_down(silu(w_gate(x))·
    /// w_up(x))` (ffn_out only — the caller adds the residual). Returns `true`
    /// iff the GPU produced `out`; any miss ⇒ `false` ⇒ caller's CPU path.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_ptq1_0_ffn_rmsfold_smfold(
        &mut self,
        // Folded weight format — `Ptq1_0` or the 2-bit `Pq2_0` (see the qkv twin).
        kind: MlxPackedKind,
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
        if !matches!(kind, MlxPackedKind::Ptq1_0 | MlxPackedKind::Pq2_0) {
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
        // Width-`d` stages reuse the rmsfold scratch (qkv + FFN never run in the
        // same layer); width-`d_ff` legs are own.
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
        // FFN norm weight — SEPARATE key from `rmsfold_wnorm` (post-attention norm
        // vs attn-norm would otherwise thrash across a layer).
        let wn_key = (norm_weight.as_ptr() as usize, d);
        if self.ffn_wnorm_key != Some(wn_key) {
            let b = unsafe { std::slice::from_raw_parts(norm_weight.as_ptr() as *const u8, d * 4) };
            if !self.ffn_wnorm.as_mut().unwrap().upload(b) {
                return false;
            }
            self.ffn_wnorm_key = Some(wn_key);
        }
        // Gate/up-input signs (width `d`) reuse the `rmsfold_signs` cache — same
        // width-`d` key space as the qkv path (they don't coexist in a layer).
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
        // Upload the raw hidden row once (the CPU path uploads a rotated activation
        // per projection instead).
        let hb = unsafe { std::slice::from_raw_parts(hidden.as_ptr() as *const u8, d * 4) };
        if !self.rmsfold_hidden.as_mut().unwrap().upload(hb) {
            return false;
        }
        // Stage 1 — RMSNorm: hidden → hnorm (width d).
        let hidden_ptr = self.rmsfold_hidden.as_ref().unwrap().ptr as *const f32;
        let wnorm_ptr = self.ffn_wnorm.as_ref().unwrap().ptr as *const f32;
        let hnorm_ptr = self.rmsfold_hnorm.as_ref().unwrap().ptr as *mut f32;
        // SAFETY: three live device buffers on `self.stream` sized d; wrapper syncs.
        if unsafe { rmsnorm_dev_f32(&self.stream, hidden_ptr, wnorm_ptr, hnorm_ptr, 1, d, eps) }
            .is_err()
        {
            return false;
        }
        // Stage 2 — Hadamard (gate/up input): hnorm → xrot (resident).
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
        let wg_ptr = self.weights[&wg_key].ptr();
        let wu_ptr = self.weights[&wu_key].ptr();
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
        let wd_ptr = self.weights[&wd_key].ptr();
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

    /// Single-row packed matvec `out[M] = W(M,K) @ x[K]` on the device.
    /// Uploads the weight once (keyed by `weight_key`), copies `x` H2D,
    /// launches the kernel, copies `out` D2H. Returns false (caller falls
    /// back to CPU) on any bad shape / budget / kernel failure — leaving
    /// `out` untouched on failure.
    pub fn matvec_packed(
        &mut self,
        kind: MlxPackedKind,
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
        let x_bytes: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr();
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        if let Some(ok) = self.try_fast(kind, w_ptr, x_ptr, out_ptr, m, k, 1) {
            let out_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, m * 4) };
            return ok && self.out_scratch.as_ref().unwrap().download(out_bytes);
        }
        // SAFETY: w/x/out are live device buffers on `self.stream` sized for
        // (M,K); the wrapper synchronizes before returning.
        let res = unsafe {
            match kind {
                MlxPackedKind::Ptq1_0 => {
                    matvec_ptq1_0_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Q8_0 => {
                    matvec_q8_0_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Q4_K => {
                    matvec_q4_k_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Q6_K => {
                    matvec_q6_k_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Q5_K => {
                    matvec_q5_k_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Q2_K => {
                    matvec_q2_k_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Q8_K => {
                    matvec_q8_k_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Q4_0 => {
                    matvec_q4_0_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Q5_0 => {
                    matvec_q5_0_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Q4_1 => {
                    matvec_q4_1_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Q5_1 => {
                    matvec_q5_1_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Iq4_Nl => {
                    matvec_iq4_nl_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Iq4_Xs => {
                    matvec_iq4_xs_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Iq2_Xxs => {
                    matvec_iq2_xxs_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Iq2_Xs => {
                    matvec_iq2_xs_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Iq2_S => {
                    matvec_iq2_s_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Iq3_Xxs => {
                    matvec_iq3_xxs_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Iq3_S => {
                    matvec_iq3_s_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Iq1_S => {
                    matvec_iq1_s_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Iq1_M => {
                    matvec_iq1_m_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Ma2 => {
                    matvec_ma2_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Ma3 => {
                    matvec_ma3_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Ma4 => {
                    matvec_ma4_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Ma5 => {
                    matvec_ma5_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Ma6 => {
                    matvec_ma6_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Ma8 => {
                    matvec_ma8_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Nvfp4 => {
                    matvec_nvfp4_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                // Types 40 / 39 / 42 are re-laid into Nvfp4 / Mxfp4 / Q4_0 wherever Metal may
                // run them (llama_arch's load rule): no kernel for the stored layouts here.
                MlxPackedKind::Nvfp4Ggml | MlxPackedKind::Mxfp4Ggml | MlxPackedKind::Q2_0 => {
                    Err(MlxError::Kernel(-1))
                }
                MlxPackedKind::Mxfp4 => {
                    matvec_mxfp4_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Mxfp6 => {
                    matvec_mxfp6_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Mxfp8 => {
                    matvec_mxfp8_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Q3_K => {
                    matvec_q3_k_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
                MlxPackedKind::Pq2_0 => {
                    matvec_pq2_0_packed_f32(&self.stream, w_ptr, x_ptr, out_ptr, m, k)
                }
            }
        };
        if res.is_err() || consume_error_count() != 0 {
            return false;
        }
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, m * 4) };
        self.out_scratch.as_ref().unwrap().download(out_bytes)
    }

    /// Fused gate+up matvec (decode): one dispatch computes `gate_out = gate_w
    /// @ x` and `up_out = up_w @ x`, reusing the format's single-matvec dequant
    /// (so bit-exact to two separate [`Self::matvec_packed`] calls). Mirror of
    /// the CUDA `matvec_gate_up_fused`. Uploads both weights (keyed separately),
    /// stages `x` + a 2*M output slab, downloads both halves. Returns false
    /// (caller runs the two-matvec fallback) on any bad shape / budget /
    /// unsupported kind / kernel failure.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_gate_up_fused(
        &mut self,
        kind: MlxPackedKind,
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
        let gw_ptr = self.weights[&gate_key].ptr();
        let uw_ptr = self.weights[&up_key].ptr();
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        // out_scratch holds [gate_out(M) | up_out(M)]; up starts at element M.
        let gout_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        let uout_ptr = unsafe { gout_ptr.add(m) };
        // SAFETY: gw/uw/x/gout/uout are live device buffers on `self.stream`
        // sized for (M,K) / 2*M; the wrapper synchronizes before returning.
        let res = unsafe {
            match kind {
                MlxPackedKind::Q8_0 => matvec_q8_0_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Q4_K => matvec_q4_k_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Q6_K => matvec_q6_k_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Q5_K => matvec_q5_k_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Iq4_Nl => matvec_iq4_nl_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Iq4_Xs => matvec_iq4_xs_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Iq1_S => matvec_iq1_s_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Iq1_M => matvec_iq1_m_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Iq2_Xxs => matvec_iq2_xxs_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Iq2_Xs => matvec_iq2_xs_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Iq2_S => matvec_iq2_s_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Iq3_Xxs => matvec_iq3_xxs_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Iq3_S => matvec_iq3_s_gate_up_fused(
                    &self.stream,
                    gw_ptr,
                    uw_ptr,
                    x_ptr,
                    gout_ptr,
                    uout_ptr,
                    m,
                    k,
                ),
                MlxPackedKind::Ptq1_0 => matvec_ptq1_0_gate_up_fused(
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

    /// Batched packed matvec over `n` input rows. `x` = [N,K] row-major,
    /// `out` = [N,M] row-major. Same semantics as [`Self::matvec_packed`].
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_packed_batched(
        &mut self,
        kind: MlxPackedKind,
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
        let x_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * k * 4) };
        if !self.x_scratch.as_mut().unwrap().upload(x_bytes) {
            return false;
        }
        let w_ptr = self.weights[&weight_key].ptr();
        let x_ptr = self.x_scratch.as_ref().unwrap().ptr as *const f32;
        let out_ptr = self.out_scratch.as_ref().unwrap().ptr as *mut f32;
        if let Some(ok) = self.try_fast(kind, w_ptr, x_ptr, out_ptr, m, k, n) {
            let out_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * m * 4) };
            return ok && self.out_scratch.as_ref().unwrap().download(out_bytes);
        }
        // SAFETY: as `matvec_packed`, with x/out sized for N rows.
        let res = unsafe {
            match kind {
                MlxPackedKind::Ptq1_0 => {
                    matvec_ptq1_0_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Q8_0 => {
                    matvec_q8_0_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Q4_K => {
                    matvec_q4_k_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Q6_K => {
                    matvec_q6_k_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Q5_K => {
                    matvec_q5_k_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Q2_K => {
                    matvec_q2_k_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Q8_K => {
                    matvec_q8_k_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Q4_0 => {
                    matvec_q4_0_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Q5_0 => {
                    matvec_q5_0_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Q4_1 => {
                    matvec_q4_1_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Q5_1 => {
                    matvec_q5_1_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Iq4_Nl => {
                    matvec_iq4_nl_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Iq4_Xs => {
                    matvec_iq4_xs_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Iq2_Xxs => {
                    matvec_iq2_xxs_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Iq2_Xs => {
                    matvec_iq2_xs_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Iq2_S => {
                    matvec_iq2_s_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Iq3_Xxs => {
                    matvec_iq3_xxs_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Iq3_S => {
                    matvec_iq3_s_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Iq1_S => {
                    matvec_iq1_s_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Iq1_M => {
                    matvec_iq1_m_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Ma2 => {
                    matvec_ma2_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Ma3 => {
                    matvec_ma3_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Ma4 => {
                    matvec_ma4_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Ma5 => {
                    matvec_ma5_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Ma6 => {
                    matvec_ma6_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Ma8 => {
                    matvec_ma8_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Nvfp4 => {
                    matvec_nvfp4_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Nvfp4Ggml | MlxPackedKind::Mxfp4Ggml | MlxPackedKind::Q2_0 => {
                    Err(MlxError::Kernel(-1))
                }
                MlxPackedKind::Mxfp4 => {
                    matvec_mxfp4_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Mxfp6 => {
                    matvec_mxfp6_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Mxfp8 => {
                    matvec_mxfp8_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Q3_K => {
                    matvec_q3_k_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
                MlxPackedKind::Pq2_0 => {
                    matvec_pq2_0_packed_f32_batched(&self.stream, w_ptr, x_ptr, out_ptr, m, k, n)
                }
            }
        };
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
// mutex). The raw device pointers never alias host memory unsafely.
unsafe impl Send for MlxMatvecCache {}

// ============================================================================
// S_K Quantized Expert Kernels (Strata format) for Apple Metal GPUs
// Safe Rust wrappers with input validation and error handling
// ============================================================================

impl MlxMatvecCache {
    /// S_K quantized expert matvec (S4_K codec): fused decode+matvec for MoE experts.
    /// Weights are S_K superblock-encoded (134 bytes per 256-weight superblock).
    pub fn matvec_sk_s4k(
        &mut self,
        weights: &[u8],
        x: &[f32],
        out: &mut [f32],
        n_rows: usize,
        n_sb_per_row: usize,
    ) -> bool {
        if n_rows == 0 || n_sb_per_row == 0 {
            return false;
        }
        
        // Validate buffer sizes
        let expected_w = n_rows * n_sb_per_row * 134;
        let expected_x = n_rows * n_sb_per_row * 256;
        if weights.len() != expected_w || x.len() != expected_x || out.len() < n_rows {
            return false;
        }
        
        // SAFETY: caller owns the buffers + ensures they outlive the call.
        let rc = unsafe {
            rsl_mlx_matvec_sk_s4k(
                self.stream.raw,
                weights.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                n_rows as c_int,
                n_sb_per_row as c_int,
            )
        };
        
        rc != 0
    }

    /// S_K quantized expert matvec (S8_K codec): fused decode+matvec for MoE experts.
    /// Weights are S_K superblock-encoded (262 bytes per 256-weight superblock).
    pub fn matvec_sk_s8k(
        &mut self,
        weights: &[u8],
        x: &[f32],
        out: &mut [f32],
        n_rows: usize,
        n_sb_per_row: usize,
    ) -> bool {
        if n_rows == 0 || n_sb_per_row == 0 {
            return false;
        }
        
        // Validate buffer sizes
        let expected_w = n_rows * n_sb_per_row * 262;
        let expected_x = n_rows * n_sb_per_row * 256;
        if weights.len() != expected_w || x.len() != expected_x || out.len() < n_rows {
            return false;
        }
        
        // SAFETY: caller owns the buffers + ensures they outlive the call.
        let rc = unsafe {
            rsl_mlx_matvec_sk_s8k(
                self.stream.raw,
                weights.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                n_rows as c_int,
                n_sb_per_row as c_int,
            )
        };
        
        rc != 0
    }

    /// FWHT-128 transform: Fast Walsh-Hadamard Transform on activation vectors.
    /// Input/output must be multiples of 128 elements.
    pub fn fwht128(
        &mut self,
        x: &[f32],
        y: &mut [f32],
    ) -> bool {
        if x.len() % 128 != 0 || y.len() != x.len() {
            return false;
        }
        
        let n128 = x.len() / 128;
        
        // SAFETY: caller owns the buffers + ensures they outlive the call.
        let rc = unsafe {
            rsl_mlx_fwht128(
                self.stream.raw,
                x.as_ptr(),
                y.as_mut_ptr(),
                n128 as c_int,
            )
        };
        
        rc != 0
    }
}
