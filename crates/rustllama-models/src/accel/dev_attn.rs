//! The per-op device attention context the CUDA and Metal/MLX backends share: K/V
//! mirrors resident on the device (one row written a step), an epoch / valid-length
//! staleness gate, Q / out scratch, the batched prefill scratch, and the flash decode /
//! prefill entry points over them (f32 and every packed K/V format). One generic body
//! ([`AttnContext`], [`flash_attn_decode_f32`], ...) over [`AttnDev`] — the two backends'
//! device APIs are the same calls on their own stream and buffer types, and the bodies
//! were copies of each other. `accel.rs` keeps the public `*_cuda_*` / `*_mlx_*` names as
//! one-line wrappers. (The SYCL path keeps its own USM context: a different API shape.)
//! The docs below were written for CUDA; the MLX instantiation runs the same code.

#![allow(clippy::too_many_arguments)]

use super::*;
use std::cell::RefCell;
use std::thread::LocalKey;

/// A device buffer of an [`AttnDev`] backend: the calls the contexts make on it.
pub(super) trait DevBuf {
    fn len_bytes(&self) -> usize;
    fn as_ptr(&self) -> *const std::ffi::c_void;
    fn as_mut_ptr(&mut self) -> *mut std::ffi::c_void;
    fn copy_from_host(&mut self, src: &[u8]) -> Result<(), ()>;
    fn copy_from_host_at(&mut self, byte_offset: usize, src: &[u8]) -> Result<(), ()>;
    fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), ()>;
}

/// The CUDA backend of the shared context.
pub(super) struct CudaAttn;
/// The Metal/MLX backend of the shared context (inert off Apple Silicon).
pub(super) struct MlxAttn;

/// The flash kernels the context launches, each listed ONCE (its parameters after the
/// stream): [`AttnKernels`] declares them and both backends forward each to their own
/// crate's function of the same name and signature (the backends' docs describe them).
macro_rules! attn_kernels {
    ($($name:ident($($p:ident: $t:ty),* $(,)?);)*) => {
        /// The stream / error types and flash kernels of an [`AttnDev`] backend.
        pub(super) trait AttnKernels {
            type Stream: 'static;
            type Err;
            $(unsafe fn $name(stream: &Self::Stream, $($p: $t),*) -> Result<(), Self::Err>;)*
        }
        impl AttnKernels for CudaAttn {
            type Stream = ck::CudaStream;
            type Err = ck::CudaError;
            $(unsafe fn $name(stream: &ck::CudaStream, $($p: $t),*) -> Result<(), ck::CudaError> {
                ck::$name(stream, $($p),*)
            })*
        }
        impl AttnKernels for MlxAttn {
            type Stream = mk::MlxStream;
            type Err = mk::MlxError;
            $(unsafe fn $name(stream: &mk::MlxStream, $($p: $t),*) -> Result<(), mk::MlxError> {
                mk::$name(stream, $($p),*)
            })*
        }
    };
}

attn_kernels! {
    flash_attn_decode_f32(
        q: *const f32, k: *const f32, v: *const f32, out: *mut f32, n_heads: usize,
        n_kv_heads: usize, head_dim: usize, max_ctx: usize, kv_len: usize, window: i32,
        softcap: f32,
    );
    flash_attn_decode_q8_0(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        k_scales: *const f32, v_scales: *const f32, out: *mut f32, n_heads: usize,
        n_kv_heads: usize, head_dim: usize, max_ctx: usize, kv_len: usize, window: i32,
        softcap: f32,
    );
    flash_attn_decode_q4_0(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        out: *mut f32, n_heads: usize, n_kv_heads: usize, head_dim: usize, max_ctx: usize,
        kv_len: usize, window: i32, softcap: f32,
    );
    flash_attn_decode_tq(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        k_scales: *const f32, v_scales: *const f32, bits: u32, out: *mut f32, n_heads: usize,
        n_kv_heads: usize, head_dim: usize, max_ctx: usize, kv_len: usize, window: i32,
        softcap: f32,
    );
    flash_attn_decode_nvfp4(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        out: *mut f32, n_heads: usize, n_kv_heads: usize, head_dim: usize, max_ctx: usize,
        kv_len: usize, window: i32, softcap: f32,
    );
    flash_attn_decode_mxfp4(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        out: *mut f32, n_heads: usize, n_kv_heads: usize, head_dim: usize, max_ctx: usize,
        kv_len: usize, window: i32, softcap: f32,
    );
    flash_attn_decode_mxfp6(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        out: *mut f32, n_heads: usize, n_kv_heads: usize, head_dim: usize, max_ctx: usize,
        kv_len: usize, window: i32, softcap: f32,
    );
    flash_attn_decode_mxfp8(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        out: *mut f32, n_heads: usize, n_kv_heads: usize, head_dim: usize, max_ctx: usize,
        kv_len: usize, window: i32, softcap: f32,
    );
    flash_attn_prefill_f32(
        q: *const f32, k: *const f32, v: *const f32, out: *mut f32, n_heads: usize,
        n_kv_heads: usize, head_dim: usize, max_ctx: usize, kv_len_base: usize, n_new: usize,
        window: i32, softcap: f32,
    );
    flash_attn_prefill_q8_0(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        k_scales: *const f32, v_scales: *const f32, out: *mut f32, n_heads: usize,
        n_kv_heads: usize, head_dim: usize, max_ctx: usize, kv_len_base: usize, n_new: usize,
        window: i32, softcap: f32,
    );
    flash_attn_prefill_q4_0(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        out: *mut f32, n_heads: usize, n_kv_heads: usize, head_dim: usize, max_ctx: usize,
        kv_len_base: usize, n_new: usize, window: i32, softcap: f32,
    );
    flash_attn_prefill_tq(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        k_scales: *const f32, v_scales: *const f32, bits: u32, out: *mut f32, n_heads: usize,
        n_kv_heads: usize, head_dim: usize, max_ctx: usize, kv_len_base: usize, n_new: usize,
        window: i32, softcap: f32,
    );
    flash_attn_prefill_nvfp4(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        out: *mut f32, n_heads: usize, n_kv_heads: usize, head_dim: usize, max_ctx: usize,
        kv_len_base: usize, n_new: usize, window: i32, softcap: f32,
    );
    flash_attn_prefill_mxfp4(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        out: *mut f32, n_heads: usize, n_kv_heads: usize, head_dim: usize, max_ctx: usize,
        kv_len_base: usize, n_new: usize, window: i32, softcap: f32,
    );
    flash_attn_prefill_mxfp6(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        out: *mut f32, n_heads: usize, n_kv_heads: usize, head_dim: usize, max_ctx: usize,
        kv_len_base: usize, n_new: usize, window: i32, softcap: f32,
    );
    flash_attn_prefill_mxfp8(
        q: *const f32, k_packed: *const std::ffi::c_void, v_packed: *const std::ffi::c_void,
        out: *mut f32, n_heads: usize, n_kv_heads: usize, head_dim: usize, max_ctx: usize,
        kv_len_base: usize, n_new: usize, window: i32, softcap: f32,
    );
}

/// A backend the shared attention context runs on: its buffer type, the active-device
/// gate, the error latch and the per-thread context slot (its stream, error type and
/// kernels: [`AttnKernels`]).
pub(super) trait AttnDev: AttnKernels + Sized + 'static {
    type Buf: DevBuf + 'static;
    /// A usable device of this backend is active (the dispatch gate).
    fn active() -> bool;
    fn create_stream(device: u32) -> Option<Self::Stream>;
    /// A buffer of `bytes` on `stream`, its borrow of the stream widened to `'static`.
    ///
    /// SAFETY: the caller keeps `stream` alive longer than the buffer — the context
    /// declares its stream last, so field drop order frees every buffer first.
    unsafe fn alloc_static(stream: &Self::Stream, bytes: usize) -> Option<Self::Buf>;
    /// Read and reset the kernel-error count (non-zero: a launch failed).
    fn consume_error_count() -> i32;
    /// Drop a stale runtime error left by an earlier call on this thread.
    fn clear_last_error();
    /// The per-thread context of this backend.
    fn ctx() -> &'static LocalKey<RefCell<Option<AttnContext<Self>>>>;
}

thread_local! {
    /// Per-thread CUDA attention context. Built lazily on the first CUDA attention call
    /// once `cuda_active()` is true and a matching config is presented; rebuilt on a
    /// config change. Independent of `USM_ATTN` and `MLX_ATTN`.
    pub(super) static CUDA_ATTN: RefCell<Option<AttnContext<CudaAttn>>> =
        const { RefCell::new(None) };
    /// Per-thread MLX attention context (the CUDA one's twin; its own staleness gate).
    pub(super) static MLX_ATTN: RefCell<Option<AttnContext<MlxAttn>>> =
        const { RefCell::new(None) };
}

/// [`DevBuf`] for a backend's buffer type: its inherent methods, errors dropped.
macro_rules! dev_buf {
    ($b:ty) => {
        impl DevBuf for $b {
            fn len_bytes(&self) -> usize {
                <$b>::len_bytes(self)
            }
            fn as_ptr(&self) -> *const std::ffi::c_void {
                <$b>::as_ptr(self)
            }
            fn as_mut_ptr(&mut self) -> *mut std::ffi::c_void {
                <$b>::as_mut_ptr(self)
            }
            fn copy_from_host(&mut self, src: &[u8]) -> Result<(), ()> {
                <$b>::copy_from_host(self, src).map_err(|_| ())
            }
            fn copy_from_host_at(&mut self, byte_offset: usize, src: &[u8]) -> Result<(), ()> {
                <$b>::copy_from_host_at(self, byte_offset, src).map_err(|_| ())
            }
            fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), ()> {
                <$b>::copy_to_host(self, dst).map_err(|_| ())
            }
        }
    };
}
dev_buf!(ck::CudaDeviceBuffer<'static>);
dev_buf!(mk::MlxDeviceBuffer<'static>);

impl AttnDev for CudaAttn {
    type Buf = ck::CudaDeviceBuffer<'static>;
    fn active() -> bool {
        cuda_active()
    }
    fn create_stream(device: u32) -> Option<ck::CudaStream> {
        ck::CudaStream::create(device)
    }
    unsafe fn alloc_static(stream: &ck::CudaStream, bytes: usize) -> Option<Self::Buf> {
        // SAFETY: the `'_` -> `'static` widening is the contract above.
        ck::CudaDeviceBuffer::alloc(stream, bytes).map(|b| unsafe {
            std::mem::transmute::<ck::CudaDeviceBuffer<'_>, ck::CudaDeviceBuffer<'static>>(b)
        })
    }
    fn consume_error_count() -> i32 {
        ck::consume_error_count()
    }
    fn clear_last_error() {
        ck::clear_last_error()
    }
    fn ctx() -> &'static LocalKey<RefCell<Option<AttnContext<Self>>>> {
        &CUDA_ATTN
    }
}

impl AttnDev for MlxAttn {
    type Buf = mk::MlxDeviceBuffer<'static>;
    fn active() -> bool {
        mlx_active()
    }
    fn create_stream(device: u32) -> Option<mk::MlxStream> {
        mk::MlxStream::create(device)
    }
    unsafe fn alloc_static(stream: &mk::MlxStream, bytes: usize) -> Option<Self::Buf> {
        // SAFETY: the `'_` -> `'static` widening is the contract above.
        mk::MlxDeviceBuffer::alloc(stream, bytes).map(|b| unsafe {
            std::mem::transmute::<mk::MlxDeviceBuffer<'_>, mk::MlxDeviceBuffer<'static>>(b)
        })
    }
    fn consume_error_count() -> i32 {
        mk::consume_error_count()
    }
    /// Nothing to drop: CUDA's is a runtime error a failed device-enumeration probe
    /// leaves latched on the thread; Metal has no such state, and a kernel error is
    /// read (and reset) by `consume_error_count`.
    fn clear_last_error() {}
    fn ctx() -> &'static LocalKey<RefCell<Option<AttnContext<Self>>>> {
        &MLX_ATTN
    }
}

/// Ensure `slot` holds a device buffer of at least `need_bytes`. Grows
/// (free-before-alloc) on a size increase, reused otherwise. Returns
/// false on alloc failure so the caller can fall back to CPU.
pub(super) fn ensure_dev<D: AttnDev>(
    slot: &mut Option<D::Buf>,
    stream: &D::Stream,
    need_bytes: usize,
) -> bool {
    if slot.as_ref().map_or(false, |b| b.len_bytes() >= need_bytes) {
        return true;
    }
    // Free the too-small buffer before allocating its replacement so peak
    // device memory doesn't double.
    *slot = None;
    // SAFETY: `stream` is a field of the owning context (declared last) or of a
    // mirror that likewise declares it after its buffers.
    match unsafe { D::alloc_static(stream, need_bytes) } {
        Some(b) => {
            *slot = Some(b);
            true
        }
        None => false,
    }
}

/// Sized parameters for the CUDA attention context. A mismatch forces a
/// rebuild (different model loaded in the same process/thread). Slimmer
/// than [`UsmAttnConfig`] — the CUDA path only does attention decode, so
/// there are no rmsnorm/silu (`d` / `d_ff`) fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AttnConfig {
    pub(super) n_layers: u32,
    pub(super) n_heads: u32,
    pub(super) n_kv_heads: u32,
    pub(super) head_dim: u32,
    pub(super) max_ctx: u32,
}

/// Per-thread CUDA attention context. Holds a CUDA stream, PER-LAYER
/// persistent device-resident K/V mirrors (each written one row at a time
/// via an offset H2D copy — no host shadow, no full re-upload), a small
/// reusable host staging buffer for the quant path's new row, shared
/// Q / out device scratch, and disjoint F32 / quant staleness gates.
///
/// FIELD ORDER MATTERS: every `CudaDeviceBuffer<'static>` here — including
/// the ones held inside the per-layer `Vec<Option<..>>` mirrors — actually
/// borrows `self.stream` (the `'static` is the same lifetime lie the SYCL
/// context tells). They are declared BEFORE `stream` so Rust's
/// declaration-order field drop frees them while the stream is still
/// alive — exactly how `CudaMatvecCache` orders its buffers. Dropping a
/// `Vec<Option<CudaDeviceBuffer>>` drops each element (freeing it on the
/// still-live stream) before `stream` itself, so no manual `Drop` is
/// needed as a result.
pub(super) struct AttnContext<D: AttnDev> {
    pub(super) cfg: AttnConfig,
    // ---- per-layer persistent F32 K/V device mirrors ----
    /// F32 path: per-layer `[n_kv_heads, max_ctx, head_dim]` f32 device
    /// mirror (`n_kv_heads*max_ctx*head_dim*4` bytes). Allocated lazily on
    /// the layer's first decode step; the new row is written at `pos` with
    /// an offset H2D copy and stays resident across steps.
    pub(super) dev_k_mirror: Vec<Option<D::Buf>>,
    pub(super) dev_v_mirror: Vec<Option<D::Buf>>,
    // ---- per-layer persistent quant K/V device mirrors (+ scales) ----
    /// Quant path: per-layer packed-byte device mirror
    /// (`n_kv_heads*max_ctx*bytes_per_row` bytes), lazily allocated and
    /// re-allocated on a per-layer format change (see `q_bytes_per_row`).
    pub(super) dev_qk_mirror: Vec<Option<D::Buf>>,
    pub(super) dev_qv_mirror: Vec<Option<D::Buf>>,
    /// Per-layer per-row f32 scale mirror — allocated only for the formats
    /// that carry out-of-band scales (Q8_0, TurboQuant).
    /// `[n_kv_heads, max_ctx]` f32.
    pub(super) dev_qk_scales: Vec<Option<D::Buf>>,
    pub(super) dev_qv_scales: Vec<Option<D::Buf>>,
    // ---- shared per-step device scratch (reused across layers) ----
    /// Q input / attention output device scratch, `n_heads*head_dim` f32.
    pub(super) dev_q: Option<D::Buf>,
    pub(super) dev_out: Option<D::Buf>,
    // ---- reusable host staging for ONE new KV row (quant path only) ----
    /// One position's packed bytes across all kv-heads
    /// (`n_kv_heads*bytes_per_row`), reused for K then V each step: the
    /// new row is quantized here, then offset-copied into the device
    /// mirror. The F32 path needs no staging (it uploads `k_row`/`v_row`
    /// straight into the mirror). Sized lazily; never holds KV history.
    pub(super) stage_row: Vec<u8>,
    /// One position's per-kv-head f32 scales (`n_kv_heads`), reused for K
    /// then V; only the scale-carrying quant formats touch it.
    pub(super) stage_scales: Vec<f32>,
    // ---- disjoint staleness gates (F32 vs quant; independent of SYCL) --
    pub(super) kv_valid_len_f32: Vec<u32>,
    pub(super) kv_epoch_f32: u64,
    /// Per-layer packed `bytes_per_row` last used, so a format change
    /// (never in practice) re-allocates that layer's quant mirror.
    pub(super) q_bytes_per_row: Vec<u32>,
    pub(super) kv_valid_len_q: Vec<u32>,
    pub(super) kv_epoch_q: u64,
    // ---- prefill device scratch (batched flash-prefill) ----
    // Independent of the decode scratch above: prefill's Q/out are the
    // batched `[n_new, n_heads, head_dim]` shape (not decode's single
    // `[n_heads, head_dim]` row), and prefill uploads the WHOLE K/V slab
    // provided by the caller each call (no per-layer host shadow — the
    // engine already holds the packed/f32 slab, so there is nothing to
    // accumulate). `dev_prefill_k` / `dev_prefill_v` hold either the f32
    // slab (F32 path) or the packed byte slab (quant path); the scales
    // pair is used only by Q8_0 / TurboQuant. Reused across layers — one
    // prefill runs at a time. Declared BEFORE `stream` so field-drop order
    // frees them while the stream is still alive.
    pub(super) dev_prefill_k: Option<D::Buf>,
    pub(super) dev_prefill_v: Option<D::Buf>,
    pub(super) dev_prefill_k_scales: Option<D::Buf>,
    pub(super) dev_prefill_v_scales: Option<D::Buf>,
    pub(super) dev_prefill_q: Option<D::Buf>,
    pub(super) dev_prefill_out: Option<D::Buf>,
    // ---- owning stream (declared LAST so the buffers above free first) --
    pub(super) stream: D::Stream,
}

impl<D: AttnDev> AttnContext<D> {
    /// Build a fresh CUDA attention context for the given model shape.
    /// `None` when no CUDA device / stream creation fails (callers fall
    /// back to SYCL or CPU). Uses device 0 — the same device the CUDA
    /// matvec cache binds to (`CudaMatvecCache::new(0, ...)`).
    pub(super) fn try_new(cfg: AttnConfig) -> Option<Self> {
        let stream = D::create_stream(0)?;
        let n = cfg.n_layers as usize;
        Some(Self {
            cfg,
            dev_k_mirror: (0..n).map(|_| None).collect(),
            dev_v_mirror: (0..n).map(|_| None).collect(),
            dev_qk_mirror: (0..n).map(|_| None).collect(),
            dev_qv_mirror: (0..n).map(|_| None).collect(),
            dev_qk_scales: (0..n).map(|_| None).collect(),
            dev_qv_scales: (0..n).map(|_| None).collect(),
            dev_q: None,
            dev_out: None,
            stage_row: Vec::new(),
            stage_scales: Vec::new(),
            kv_valid_len_f32: vec![0; n],
            kv_epoch_f32: 0,
            q_bytes_per_row: vec![0; n],
            kv_valid_len_q: vec![0; n],
            kv_epoch_q: 0,
            dev_prefill_k: None,
            dev_prefill_v: None,
            dev_prefill_k_scales: None,
            dev_prefill_v_scales: None,
            dev_prefill_q: None,
            dev_prefill_out: None,
            stream,
        })
    }
}

/// Offset-upload ONE staged position's packed K (or V) row (+ optional
/// per-row scales) into its persistent device mirror at `pos`. The mirror
/// is head-major `[n_kv, max_ctx, bytes_per_row]`, so each kv-head's new
/// row lands at `(h*max_ctx + pos)*bytes_per_row` — a separate bounds-
/// checked `copy_from_host_at` per head (heads are `max_ctx*bytes_per_row`
/// apart, so they can't be coalesced). Scales go to `(h*max_ctx+pos)` in
/// the `[n_kv, max_ctx]` f32 scale mirror. Returns false on any H2D error
/// (→ caller falls back to CPU) — and, crucially, WITHOUT the caller having
/// extended `kv_valid_len`, so a half-written row is never marked valid.
#[allow(clippy::too_many_arguments)]
fn upload_staged_row<D: AttnDev>(
    mirror: &mut D::Buf,
    scales_mirror: Option<&mut D::Buf>,
    stage_row: &[u8],
    stage_scales: &[f32],
    n_kv: usize,
    mc: usize,
    pos: usize,
    bytes_per_row: usize,
    has_scales: bool,
) -> bool {
    for h in 0..n_kv {
        let off = (h * mc + pos) * bytes_per_row;
        if mirror
            .copy_from_host_at(off, &stage_row[h * bytes_per_row..(h + 1) * bytes_per_row])
            .is_err()
        {
            return false;
        }
    }
    if has_scales {
        let sm = match scales_mirror {
            Some(s) => s,
            None => return false,
        };
        let sb: &[u8] =
            unsafe { std::slice::from_raw_parts(stage_scales.as_ptr() as *const u8, n_kv * 4) };
        for h in 0..n_kv {
            let off = (h * mc + pos) * 4;
            if sm.copy_from_host_at(off, &sb[h * 4..(h + 1) * 4]).is_err() {
                return false;
            }
        }
    }
    true
}

/// Try to run F32 KV flash-attention decode on the native CUDA backend.
/// Same public signature as [`try_flash_attn_decode_usm_f32`], so the two
/// are interchangeable at the call site. Returns `true` iff the GPU
/// produced the attention output (written to `out`); `false` for any gate
/// / shape / alloc / kernel failure, on which the caller runs SYCL or CPU.
///
/// `k_row` / `v_row` are the NEW K/V rows for `pos` (`n_kv_heads*head_dim`
/// f32). Only that row is written — one offset H2D copy per kv-head — into
/// this layer's PERSISTENT device-resident f32 mirror; the kernel then runs
/// over `[0, pos+1)` against the mirror. No host shadow, no full re-upload.
#[allow(clippy::too_many_arguments)]
pub(super) fn flash_attn_decode_f32<D: AttnDev>(
    q: &[f32],
    k_row: &[f32],
    v_row: &[f32],
    out: &mut [f32],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
    // Per-layer SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off).
    window: u32,
    softcap: f32,
) -> bool {
    if !D::active() || !gpu_active_for_current_layer() {
        return false;
    }
    let cfg = AttnConfig {
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
    };
    let hd = head_dim as usize;
    let n_kv = n_kv_heads as usize;
    let mc = max_ctx as usize;
    let posu = pos as usize;
    let q_len = (n_heads as usize) * hd;
    let kv_row_len = n_kv * hd;
    if q.len() != q_len
        || k_row.len() != kv_row_len
        || v_row.len() != kv_row_len
        || out.len() != q_len
        || layer_idx >= n_layers as usize
        || pos >= max_ctx
        || n_kv_heads == 0
        || n_heads % n_kv_heads != 0
    {
        return false;
    }
    let mirror_bytes = n_kv * mc * hd * 4; // full f32 device-mirror bytes
    let row_bytes = hd * 4; // one kv-head's f32 row
    let q_bytes = q_len * 4;
    let kv_len = pos + 1;

    D::ctx().with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_rebuild = match slot.as_ref() {
            Some(ctx) => ctx.cfg != cfg,
            None => true,
        };
        if needs_rebuild {
            *slot = AttnContext::<D>::try_new(cfg);
            if slot.is_none() {
                return false;
            }
        }
        let ctx = slot.as_mut().expect("cuda ctx just built");

        // F32 staleness gate (independent of the quant gate + of SYCL).
        let epoch = USM_KV_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if ctx.kv_epoch_f32 != epoch {
            for v in ctx.kv_valid_len_f32.iter_mut() {
                *v = 0;
            }
            ctx.kv_epoch_f32 = epoch;
        }
        let valid = ctx.kv_valid_len_f32[layer_idx];
        if pos > valid {
            log_usm_kv_gap_once(layer_idx, pos, valid);
            return false;
        }

        // Ensure this layer's persistent F32 device mirror (survives
        // across steps; lazily allocated on the layer's first use) plus the
        // shared Q / out scratch. Each `[layer_idx]` mut-borrows a distinct
        // Vec field, disjoint from the `&ctx.stream` borrow.
        if !ensure_dev::<D>(&mut ctx.dev_k_mirror[layer_idx], &ctx.stream, mirror_bytes)
            || !ensure_dev::<D>(&mut ctx.dev_v_mirror[layer_idx], &ctx.stream, mirror_bytes)
            || !ensure_dev::<D>(&mut ctx.dev_q, &ctx.stream, q_bytes)
            || !ensure_dev::<D>(&mut ctx.dev_out, &ctx.stream, q_bytes)
        {
            return false;
        }

        // Write ONLY the new K/V row into the resident mirror at `pos`, one
        // kv-head at a time (head-major layout ⇒ heads are `max_ctx*head_dim`
        // apart, so they can't be coalesced). The mirror stores raw f32
        // identical to `k_row`/`v_row`, so those rows upload straight in —
        // no host staging, no shadow, no full re-upload.
        {
            let k_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(k_row.as_ptr() as *const u8, kv_row_len * 4) };
            let kmir = ctx.dev_k_mirror[layer_idx].as_mut().unwrap();
            for h in 0..n_kv {
                let off = (h * mc + posu) * row_bytes;
                if kmir
                    .copy_from_host_at(off, &k_bytes[h * row_bytes..(h + 1) * row_bytes])
                    .is_err()
                {
                    return false;
                }
            }
        }
        {
            let v_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(v_row.as_ptr() as *const u8, kv_row_len * 4) };
            let vmir = ctx.dev_v_mirror[layer_idx].as_mut().unwrap();
            for h in 0..n_kv {
                let off = (h * mc + posu) * row_bytes;
                if vmir
                    .copy_from_host_at(off, &v_bytes[h * row_bytes..(h + 1) * row_bytes])
                    .is_err()
                {
                    return false;
                }
            }
        }
        // Extend the valid range ONLY after the row is fully resident, so a
        // half-written row is never marked valid (a contiguous append at
        // `pos == valid`; an in-place overwrite at `pos < valid` leaves it).
        if pos == valid {
            ctx.kv_valid_len_f32[layer_idx] = pos + 1;
        }

        // Upload Q into the shared scratch.
        {
            let q_src: &[u8] =
                unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, q_bytes) };
            if ctx.dev_q.as_mut().unwrap().copy_from_host(q_src).is_err() {
                return false;
            }
        }

        // Gather raw device pointers (disjoint fields) and launch over
        // `[0, pos+1)` against the persistent mirror. No full re-upload.
        let stream = &ctx.stream;
        let q_ptr = ctx.dev_q.as_ref().unwrap().as_ptr() as *const f32;
        let k_ptr = ctx.dev_k_mirror[layer_idx].as_ref().unwrap().as_ptr() as *const f32;
        let v_ptr = ctx.dev_v_mirror[layer_idx].as_ref().unwrap().as_ptr() as *const f32;
        let out_ptr = ctx.dev_out.as_mut().unwrap().as_mut_ptr() as *mut f32;
        // SAFETY: all four are live device pointers on `stream`, sized for
        // the shapes below; the wrapper synchronizes before returning so
        // the read-back doesn't race the kernel.
        let launched = unsafe {
            D::flash_attn_decode_f32(
                stream,
                q_ptr,
                k_ptr,
                v_ptr,
                out_ptr,
                n_heads as usize,
                n_kv,
                hd,
                mc,
                kv_len as usize,
                window as i32,
                softcap,
            )
        }
        .is_ok();
        if !launched || D::consume_error_count() != 0 {
            return false;
        }

        // Read the result back into the caller's f32 buffer.
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, q_bytes) };
        ctx.dev_out
            .as_ref()
            .unwrap()
            .copy_to_host(out_bytes)
            .is_ok()
    })
}

/// Seed the native-CUDA F32 decode KV mirror with the prefill history for a
/// layer — upload the rows `[valid..pos)` that aren't resident yet from the
/// host KV cache. Without this, [`try_flash_attn_decode_cuda_f32`]'s
/// resident-mirror gap check (`pos > valid`) declines for the WHOLE
/// generation after a prefill: decode starts at `pos = prompt_len` against an
/// empty mirror (`valid == 0`), so attention silently falls back to the CPU
/// every step (the matvec stays on the GPU, so it reads like a slow,
/// context-scaling decode). Call once per layer at the prefill→decode boundary;
/// a no-op once the mirror is current (`valid >= pos`). `k`/`v` are the host
/// KV cache buffers, head-major `[n_kv_heads, max_ctx, head_dim]` (same layout
/// as the mirror), so each head's missing rows upload as one contiguous copy.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_seed_kv_f32<D: AttnDev>(
    k: &[f32],
    v: &[f32],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    decode_seed_kv_rows::<D>(
        KvSrc::F32(k),
        KvSrc::F32(v),
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// [`decode_seed_kv_f32`] from f32 or f16 host slabs (an f16 head's missing rows are
/// widened into one f32 run, then uploaded).
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_seed_kv_rows<D: AttnDev>(
    k: KvSrc<'_>,
    v: KvSrc<'_>,
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    if !D::active() || !gpu_active_for_current_layer() {
        return false;
    }
    let cfg = AttnConfig {
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
    };
    let hd = head_dim as usize;
    let n_kv = n_kv_heads as usize;
    let mc = max_ctx as usize;
    let posu = pos as usize;
    if n_kv == 0
        || layer_idx >= n_layers as usize
        || posu > mc
        || k.len() < n_kv * mc * hd
        || v.len() < n_kv * mc * hd
    {
        return false;
    }
    let mirror_bytes = n_kv * mc * hd * 4;
    let row_bytes = hd * 4;
    D::ctx().with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_rebuild = match slot.as_ref() {
            Some(ctx) => ctx.cfg != cfg,
            None => true,
        };
        if needs_rebuild {
            *slot = AttnContext::<D>::try_new(cfg);
            if slot.is_none() {
                return false;
            }
        }
        let ctx = slot.as_mut().expect("cuda ctx just built");
        // Same F32 staleness gate as the decode path: a new sequence (epoch
        // bump) invalidates every layer's resident length.
        let epoch = USM_KV_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if ctx.kv_epoch_f32 != epoch {
            for vl in ctx.kv_valid_len_f32.iter_mut() {
                *vl = 0;
            }
            ctx.kv_epoch_f32 = epoch;
        }
        let valid = ctx.kv_valid_len_f32[layer_idx] as usize;
        if valid >= posu {
            return true; // already resident up to here — nothing to seed
        }
        if !ensure_dev::<D>(&mut ctx.dev_k_mirror[layer_idx], &ctx.stream, mirror_bytes)
            || !ensure_dev::<D>(&mut ctx.dev_v_mirror[layer_idx], &ctx.stream, mirror_bytes)
        {
            return false;
        }
        // Upload the missing history rows [valid..pos) per kv-head. Head-major
        // layout ⇒ a head's rows are contiguous, so one copy per head.
        let nrows = posu - valid;
        let len_bytes = nrows * row_bytes;
        let mut widened: Vec<f32> = Vec::new();
        for h in 0..n_kv {
            let off_floats = (h * mc + valid) * hd;
            let off_bytes = off_floats * 4;
            let run = off_floats..off_floats + nrows * hd;
            for (src, mirror) in [(k, &mut ctx.dev_k_mirror), (v, &mut ctx.dev_v_mirror)] {
                let rows: &[f32] = match src {
                    KvSrc::F32(s) => &s[run.clone()],
                    KvSrc::F16(s) => {
                        widened.clear();
                        widened.extend(
                            s[run.clone()]
                                .iter()
                                .map(|&b| half::f16::from_bits(b).to_f32()),
                        );
                        &widened
                    }
                };
                // SAFETY: `rows` is `nrows · hd` f32s, viewed as their `len_bytes` bytes.
                let bytes: &[u8] =
                    unsafe { std::slice::from_raw_parts(rows.as_ptr() as *const u8, len_bytes) };
                if mirror[layer_idx]
                    .as_mut()
                    .unwrap()
                    .copy_from_host_at(off_bytes, bytes)
                    .is_err()
                {
                    return false;
                }
            }
        }
        ctx.kv_valid_len_f32[layer_idx] = pos;
        true
    })
}

/// Seed the native-CUDA QUANTIZED-KV decode mirror with the prefill history
/// for a layer — upload the already-quantized rows `[valid..pos)` straight from
/// the host KV cache. The quant decode path re-quantizes each new row into its
/// device mirror with the SAME CPU quantizer the host slab uses, so the host
/// packed bytes (+ per-row scales, for formats that have them) are
/// BYTE-IDENTICAL to the mirror — a direct copy, no re-quantize. Without this,
/// the quant decode path's gap check (`pos > valid`) declines for the whole
/// generation after a prefill (the same trap the F32 path had), so quant-KV
/// decode attention runs on the CPU. Call once per layer at the prefill→decode
/// boundary; a no-op once resident. `k_packed`/`v_packed` are the host packed
/// slabs (`[n_kv_heads, max_ctx, fmt.bytes_per_row(head_dim)]`);
/// `k_scales`/`v_scales` are the host per-row scale slabs
/// (`[n_kv_heads, max_ctx]` f32) and MUST be `Some` iff `fmt.has_scales()`.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_seed_kv_quant<D: AttnDev>(
    fmt: QuantKv,
    k_packed: &[u8],
    v_packed: &[u8],
    k_scales: Option<&[f32]>,
    v_scales: Option<&[f32]>,
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    if !D::active() || !gpu_active_for_current_layer() {
        return false;
    }
    let cfg = AttnConfig {
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
    };
    let hd = head_dim as usize;
    let n_kv = n_kv_heads as usize;
    let mc = max_ctx as usize;
    let posu = pos as usize;
    if n_kv == 0 || layer_idx >= n_layers as usize || posu > mc {
        return false;
    }
    let bytes_per_row = fmt.bytes_per_row(hd);
    let mirror_len = n_kv * mc * bytes_per_row;
    let scales_len = n_kv * mc;
    let has_scales = fmt.has_scales();
    if k_packed.len() < mirror_len || v_packed.len() < mirror_len {
        return false;
    }
    if has_scales {
        match (k_scales, v_scales) {
            (Some(ks), Some(vs)) if ks.len() >= scales_len && vs.len() >= scales_len => {}
            _ => return false,
        }
    }
    D::ctx().with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_rebuild = match slot.as_ref() {
            Some(ctx) => ctx.cfg != cfg,
            None => true,
        };
        if needs_rebuild {
            *slot = AttnContext::<D>::try_new(cfg);
            if slot.is_none() {
                return false;
            }
        }
        let ctx = slot.as_mut().expect("cuda ctx just built");
        let epoch = USM_KV_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if ctx.kv_epoch_q != epoch {
            for vl in ctx.kv_valid_len_q.iter_mut() {
                *vl = 0;
            }
            ctx.kv_epoch_q = epoch;
        }
        // A format change for this layer re-allocates the packed mirror (+
        // scales) and resets its valid range, mirroring the decode path's gate
        // — so the decode call that follows won't realloc and wipe the seeded
        // rows.
        if ctx.q_bytes_per_row[layer_idx] as usize != bytes_per_row {
            ctx.dev_qk_mirror[layer_idx] = None;
            ctx.dev_qv_mirror[layer_idx] = None;
            ctx.dev_qk_scales[layer_idx] = None;
            ctx.dev_qv_scales[layer_idx] = None;
            ctx.kv_valid_len_q[layer_idx] = 0;
            ctx.q_bytes_per_row[layer_idx] = bytes_per_row as u32;
        }
        let valid = ctx.kv_valid_len_q[layer_idx] as usize;
        if valid >= posu {
            return true; // already resident up to here
        }
        if !ensure_dev::<D>(&mut ctx.dev_qk_mirror[layer_idx], &ctx.stream, mirror_len)
            || !ensure_dev::<D>(&mut ctx.dev_qv_mirror[layer_idx], &ctx.stream, mirror_len)
        {
            return false;
        }
        if has_scales
            && (!ensure_dev::<D>(
                &mut ctx.dev_qk_scales[layer_idx],
                &ctx.stream,
                scales_len * 4,
            ) || !ensure_dev::<D>(
                &mut ctx.dev_qv_scales[layer_idx],
                &ctx.stream,
                scales_len * 4,
            ))
        {
            return false;
        }
        // Upload the missing history rows [valid..pos) per kv-head: a contiguous
        // run of packed rows, plus the matching per-row scales when present.
        let nrows = posu - valid;
        for h in 0..n_kv {
            let off_b = (h * mc + valid) * bytes_per_row;
            let len_b = nrows * bytes_per_row;
            if ctx.dev_qk_mirror[layer_idx]
                .as_mut()
                .unwrap()
                .copy_from_host_at(off_b, &k_packed[off_b..off_b + len_b])
                .is_err()
                || ctx.dev_qv_mirror[layer_idx]
                    .as_mut()
                    .unwrap()
                    .copy_from_host_at(off_b, &v_packed[off_b..off_b + len_b])
                    .is_err()
            {
                return false;
            }
            if has_scales {
                let off_s = h * mc + valid; // f32 element index
                let ks = &k_scales.unwrap()[off_s..off_s + nrows];
                let vs = &v_scales.unwrap()[off_s..off_s + nrows];
                let ks_b: &[u8] =
                    unsafe { std::slice::from_raw_parts(ks.as_ptr() as *const u8, nrows * 4) };
                let vs_b: &[u8] =
                    unsafe { std::slice::from_raw_parts(vs.as_ptr() as *const u8, nrows * 4) };
                if ctx.dev_qk_scales[layer_idx]
                    .as_mut()
                    .unwrap()
                    .copy_from_host_at(off_s * 4, ks_b)
                    .is_err()
                    || ctx.dev_qv_scales[layer_idx]
                        .as_mut()
                        .unwrap()
                        .copy_from_host_at(off_s * 4, vs_b)
                        .is_err()
                {
                    return false;
                }
            }
        }
        ctx.kv_valid_len_q[layer_idx] = pos;
        true
    })
}

/// Shared body for every native-CUDA quantized-KV decode helper. Mirrors
/// [`try_flash_attn_decode_usm_quant`] (same shape gate, same CPU
/// quantizers, same epoch/valid-len gate): quantizes ONLY the new row into
/// a tiny reusable host staging buffer and offset-uploads it into this
/// layer's PERSISTENT device-resident packed mirror at `pos` (see the
/// module note) — no host shadow, no full re-upload. Returns `true` iff the
/// GPU produced the output (in `out`); `false` for any gate / shape / alloc
/// / kernel failure, on which the caller runs SYCL or CPU.
#[allow(clippy::too_many_arguments)]
pub(super) fn flash_attn_decode_quant<D: AttnDev>(
    fmt: QuantKv,
    q: &[f32],
    k_row: &[f32],
    v_row: &[f32],
    out: &mut [f32],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
    // Per-layer SWA window (0=full causal) + Gemma2 attention-logit soft-cap
    // (0=off). Threaded into the quant flash-decode kernels so a Mistral-SWA /
    // Gemma2 layer runs on the GPU bit-exact to the CPU capped+windowed path.
    window: u32,
    softcap: f32,
) -> bool {
    if !D::active() || !gpu_active_for_current_layer() {
        return false;
    }
    let cfg = AttnConfig {
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
    };
    let hd = head_dim as usize;
    let n_kv = n_kv_heads as usize;
    let mc = max_ctx as usize;
    let posu = pos as usize;
    let q_len = (n_heads as usize) * hd;
    let kv_row_len = n_kv * hd;
    if q.len() != q_len
        || k_row.len() != kv_row_len
        || v_row.len() != kv_row_len
        || out.len() != q_len
        || layer_idx >= n_layers as usize
        || pos >= max_ctx
        || n_kv_heads == 0
        || n_heads % n_kv_heads != 0
    {
        return false;
    }
    // Per-format block constraint (same rules as the SYCL quant helper).
    let ok_shape = match fmt {
        QuantKv::Q4_0 => hd % 32 == 0,
        QuantKv::Q8_0 => true,
        QuantKv::Nvfp4 => hd % 16 == 0,
        QuantKv::Tq { bits } => matches!(bits, 1 | 2 | 4 | 8) && hd.is_power_of_two(),
        QuantKv::Mxfp4 | QuantKv::Mxfp6 | QuantKv::Mxfp8 => hd % 32 == 0,
    };
    if !ok_shape {
        return false;
    }
    let bytes_per_row = fmt.bytes_per_row(hd);
    let mirror_len = n_kv * mc * bytes_per_row; // packed bytes
    let scales_len = n_kv * mc; // f32 elements
    let q_bytes = q_len * 4;
    let kv_len = pos + 1;
    let has_scales = fmt.has_scales();

    D::ctx().with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_rebuild = match slot.as_ref() {
            Some(ctx) => ctx.cfg != cfg,
            None => true,
        };
        if needs_rebuild {
            *slot = AttnContext::<D>::try_new(cfg);
            if slot.is_none() {
                return false;
            }
        }
        let ctx = slot.as_mut().expect("cuda ctx just built");

        // Quant staleness gate (independent of the F32 gate + of SYCL).
        let epoch = USM_KV_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if ctx.kv_epoch_q != epoch {
            for v in ctx.kv_valid_len_q.iter_mut() {
                *v = 0;
            }
            ctx.kv_epoch_q = epoch;
        }
        let valid = ctx.kv_valid_len_q[layer_idx];
        if pos > valid {
            log_usm_kv_gap_once(layer_idx, pos, valid);
            return false;
        }

        // A format change for this layer (never in practice) re-allocates
        // the device mirror (+ scales) and resets its valid range — mirrors
        // the SYCL quant gate.
        if ctx.q_bytes_per_row[layer_idx] as usize != bytes_per_row {
            ctx.dev_qk_mirror[layer_idx] = None;
            ctx.dev_qv_mirror[layer_idx] = None;
            ctx.dev_qk_scales[layer_idx] = None;
            ctx.dev_qv_scales[layer_idx] = None;
            ctx.kv_valid_len_q[layer_idx] = 0;
            ctx.q_bytes_per_row[layer_idx] = bytes_per_row as u32;
        }

        // Ensure this layer's persistent packed device mirror (+ scales),
        // the shared Q / out scratch, and the reusable one-row host staging.
        // Each `[layer_idx]` mut-borrows a distinct Vec field, disjoint from
        // the `&ctx.stream` borrow. Any alloc failure → CPU.
        if !ensure_dev::<D>(&mut ctx.dev_qk_mirror[layer_idx], &ctx.stream, mirror_len)
            || !ensure_dev::<D>(&mut ctx.dev_qv_mirror[layer_idx], &ctx.stream, mirror_len)
            || !ensure_dev::<D>(&mut ctx.dev_q, &ctx.stream, q_bytes)
            || !ensure_dev::<D>(&mut ctx.dev_out, &ctx.stream, q_bytes)
        {
            return false;
        }
        if has_scales
            && (!ensure_dev::<D>(
                &mut ctx.dev_qk_scales[layer_idx],
                &ctx.stream,
                scales_len * 4,
            ) || !ensure_dev::<D>(
                &mut ctx.dev_qv_scales[layer_idx],
                &ctx.stream,
                scales_len * 4,
            ))
        {
            return false;
        }
        // Host staging for ONE position's new row (all kv-heads), reused for
        // K then V. Packed: `n_kv*bytes_per_row` bytes; scales: `n_kv` f32.
        let stage_bytes = n_kv * bytes_per_row;
        if !ensure_cuda_shadow_u8(&mut ctx.stage_row, stage_bytes) {
            return false;
        }
        if has_scales && !ensure_cuda_shadow_f32(&mut ctx.stage_scales, n_kv) {
            return false;
        }

        // Quantize + offset-upload the new K row, then the new V row,
        // reusing the one staging buffer. The SAME CPU quantizers the
        // engine's host slab uses keep each mirror row byte-identical, so
        // the GPU output equals the CPU flash-decode result to the
        // fp-reduction tolerance the F32 path already tolerates. Only ONE
        // row moves host→device per call — no full re-upload, no host
        // shadow. `cuda_upload_staged_row` writes the packed row (+ scales)
        // at `pos` via per-kv-head `copy_from_host_at`, and returns false
        // (→ CPU) on any H2D error BEFORE the valid range is extended, so a
        // half-written row is never marked valid.
        cuda_quantize_row_into_stage(
            fmt,
            k_row,
            &mut ctx.stage_row,
            &mut ctx.stage_scales,
            n_kv,
            hd,
            bytes_per_row,
        );
        if !upload_staged_row::<D>(
            ctx.dev_qk_mirror[layer_idx].as_mut().unwrap(),
            ctx.dev_qk_scales[layer_idx].as_mut(),
            &ctx.stage_row,
            &ctx.stage_scales,
            n_kv,
            mc,
            posu,
            bytes_per_row,
            has_scales,
        ) {
            return false;
        }
        cuda_quantize_row_into_stage(
            fmt,
            v_row,
            &mut ctx.stage_row,
            &mut ctx.stage_scales,
            n_kv,
            hd,
            bytes_per_row,
        );
        if !upload_staged_row::<D>(
            ctx.dev_qv_mirror[layer_idx].as_mut().unwrap(),
            ctx.dev_qv_scales[layer_idx].as_mut(),
            &ctx.stage_row,
            &ctx.stage_scales,
            n_kv,
            mc,
            posu,
            bytes_per_row,
            has_scales,
        ) {
            return false;
        }
        // Extend the valid range ONLY after both rows are fully resident
        // (contiguous append at `pos == valid`; in-place overwrite at
        // `pos < valid` leaves it). Same rule as the SYCL quant path.
        if pos == valid {
            ctx.kv_valid_len_q[layer_idx] = pos + 1;
        }

        // Upload Q into the shared scratch.
        {
            let q_src: &[u8] =
                unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, q_bytes) };
            if ctx.dev_q.as_mut().unwrap().copy_from_host(q_src).is_err() {
                return false;
            }
        }

        // Gather raw device pointers (disjoint fields) and launch the
        // format-matching kernel against the persistent packed mirror.
        // Packed K/V are passed as `*const c_void` (the kernel's type);
        // scales / q / out as f32 pointers.
        let stream = &ctx.stream;
        let q_ptr = ctx.dev_q.as_ref().unwrap().as_ptr() as *const f32;
        let k_ptr = ctx.dev_qk_mirror[layer_idx].as_ref().unwrap().as_ptr();
        let v_ptr = ctx.dev_qv_mirror[layer_idx].as_ref().unwrap().as_ptr();
        let out_ptr = ctx.dev_out.as_mut().unwrap().as_mut_ptr() as *mut f32;
        let (ks_ptr, vs_ptr) = if has_scales {
            (
                ctx.dev_qk_scales[layer_idx].as_ref().unwrap().as_ptr() as *const f32,
                ctx.dev_qv_scales[layer_idx].as_ref().unwrap().as_ptr() as *const f32,
            )
        } else {
            (std::ptr::null::<f32>(), std::ptr::null::<f32>())
        };
        // SAFETY: every pointer is a live device allocation on `stream`,
        // sized for the shapes below; the wrappers synchronize before
        // returning so the read-back doesn't race the kernel.
        let launched = unsafe {
            match fmt {
                QuantKv::Q4_0 => D::flash_attn_decode_q4_0(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads as usize,
                    n_kv,
                    hd,
                    mc,
                    kv_len as usize,
                    window as i32,
                    softcap,
                ),
                QuantKv::Q8_0 => D::flash_attn_decode_q8_0(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    ks_ptr,
                    vs_ptr,
                    out_ptr,
                    n_heads as usize,
                    n_kv,
                    hd,
                    mc,
                    kv_len as usize,
                    window as i32,
                    softcap,
                ),
                QuantKv::Nvfp4 => D::flash_attn_decode_nvfp4(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads as usize,
                    n_kv,
                    hd,
                    mc,
                    kv_len as usize,
                    window as i32,
                    softcap,
                ),
                QuantKv::Tq { bits } => D::flash_attn_decode_tq(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    ks_ptr,
                    vs_ptr,
                    bits as u32,
                    out_ptr,
                    n_heads as usize,
                    n_kv,
                    hd,
                    mc,
                    kv_len as usize,
                    window as i32,
                    softcap,
                ),
                QuantKv::Mxfp4 => D::flash_attn_decode_mxfp4(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads as usize,
                    n_kv,
                    hd,
                    mc,
                    kv_len as usize,
                    window as i32,
                    softcap,
                ),
                QuantKv::Mxfp6 => D::flash_attn_decode_mxfp6(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads as usize,
                    n_kv,
                    hd,
                    mc,
                    kv_len as usize,
                    window as i32,
                    softcap,
                ),
                QuantKv::Mxfp8 => D::flash_attn_decode_mxfp8(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads as usize,
                    n_kv,
                    hd,
                    mc,
                    kv_len as usize,
                    window as i32,
                    softcap,
                ),
            }
        }
        .is_ok();
        if !launched || D::consume_error_count() != 0 {
            return false;
        }

        // Read the f32 result back into the caller's buffer.
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, q_bytes) };
        ctx.dev_out
            .as_ref()
            .unwrap()
            .copy_to_host(out_bytes)
            .is_ok()
    })
}

/// Diagnostic: clear the per-thread CUDA attention context. Sibling of
/// [`clear_usm_attn_context`].
pub(super) fn clear_attn_context<D: AttnDev>() {
    D::ctx().with(|cell| {
        *cell.borrow_mut() = None;
    });
}

/// Try to run F32 KV flash-attention PREFILL on the native CUDA backend.
/// Same public signature as [`try_flash_attn_prefill_usm_f32`]. `k` / `v`
/// are the full f32 slab `[n_kv_heads, max_ctx, head_dim]` the caller
/// already holds; the whole slab + Q are uploaded and the kernel walks each
/// query's causal window. `true` iff the GPU produced `out`; else the
/// combinator falls through to SYCL / CPU.
#[allow(clippy::too_many_arguments)]
pub(super) fn flash_attn_prefill_f32<D: AttnDev>(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // Per-layer SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off).
    window: u32,
    softcap: f32,
) -> bool {
    if !D::active() || !gpu_active_for_current_layer() {
        return false;
    }
    if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || max_ctx == 0 || n_new == 0 {
        return false;
    }
    if n_heads % n_kv_heads != 0 || kv_len_base + n_new > max_ctx {
        return false;
    }
    let need_q = n_new * n_heads * head_dim;
    let need_kv = n_kv_heads * max_ctx * head_dim;
    if q.len() != need_q || k.len() != need_kv || v.len() != need_kv || out.len() != need_q {
        return false;
    }
    let mirror_bytes = need_kv * 4;
    let q_bytes = need_q * 4;
    let out_bytes = need_q * 4;
    // Drain any stale per-thread CUDA last-error before this path's launches so a
    // bad-ordinal latch from an earlier enumeration probe on this (paged) worker
    // thread can't surface misattributed at our post-launch check → a spurious
    // "invalid device ordinal" + a needless fallback. (Fail-soft either way.)
    D::clear_last_error();
    D::ctx().with(|cell| {
        let mut slot = cell.borrow_mut();
        // Prefill runs before any decode, so the context is normally None
        // here. Build a minimal one (n_layers = 1: prefill never indexes
        // the per-layer decode shadows) purely to own a stream + the shared
        // prefill scratch. A later decode with the real per-model config
        // rebuilds harmlessly (prefill's scratch is done with by then).
        if slot.is_none() {
            *slot = AttnContext::<D>::try_new(AttnConfig {
                n_layers: 1,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
                max_ctx: max_ctx as u32,
            });
            if slot.is_none() {
                return false;
            }
        }
        let ctx = slot.as_mut().expect("cuda ctx just built");
        if !ensure_dev::<D>(&mut ctx.dev_prefill_k, &ctx.stream, mirror_bytes)
            || !ensure_dev::<D>(&mut ctx.dev_prefill_v, &ctx.stream, mirror_bytes)
            || !ensure_dev::<D>(&mut ctx.dev_prefill_q, &ctx.stream, q_bytes)
            || !ensure_dev::<D>(&mut ctx.dev_prefill_out, &ctx.stream, out_bytes)
        {
            return false;
        }
        // A3: upload ONLY the valid [0, kv_len) positions of each kv-head, not
        // the whole `max_ctx`-strided cache slab (`k`/`v` are the KvCache F32
        // backing store, laid out `[n_kv_heads, max_ctx, head_dim]`, valid only
        // up to `kv_len_base + n_new`). The flash-prefill kernel reads each
        // query's causal window ⊆ [0, kv_len), so the tail [kv_len, max_ctx) is
        // never read on-device — leaving it stale is bit-exact in the output.
        // For a short prompt on a large-ctx model (256 tokens, 32768 ctx) this
        // cuts the per-layer H2D transfer ~100×. The device buffer stays
        // `mirror_bytes` (full max_ctx) so the kernel's `max_ctx`-stride
        // indexing is unchanged; only the copied range shrinks.
        let kv_len = kv_len_base + n_new;
        let head_stride = max_ctx * head_dim; // f32 elems per kv-head
        let valid_elems = kv_len * head_dim; // valid f32 elems per kv-head
        {
            let buf = ctx.dev_prefill_k.as_mut().unwrap();
            for h in 0..n_kv_heads {
                let base = h * head_stride;
                let src = &k[base..base + valid_elems];
                let s: &[u8] = unsafe {
                    std::slice::from_raw_parts(src.as_ptr() as *const u8, valid_elems * 4)
                };
                if buf.copy_from_host_at(base * 4, s).is_err() {
                    return false;
                }
            }
        }
        {
            let buf = ctx.dev_prefill_v.as_mut().unwrap();
            for h in 0..n_kv_heads {
                let base = h * head_stride;
                let src = &v[base..base + valid_elems];
                let s: &[u8] = unsafe {
                    std::slice::from_raw_parts(src.as_ptr() as *const u8, valid_elems * 4)
                };
                if buf.copy_from_host_at(base * 4, s).is_err() {
                    return false;
                }
            }
        }
        {
            let s: &[u8] = unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, q_bytes) };
            if ctx
                .dev_prefill_q
                .as_mut()
                .unwrap()
                .copy_from_host(s)
                .is_err()
            {
                return false;
            }
        }
        let stream = &ctx.stream;
        let q_ptr = ctx.dev_prefill_q.as_ref().unwrap().as_ptr() as *const f32;
        let k_ptr = ctx.dev_prefill_k.as_ref().unwrap().as_ptr() as *const f32;
        let v_ptr = ctx.dev_prefill_v.as_ref().unwrap().as_ptr() as *const f32;
        let out_ptr = ctx.dev_prefill_out.as_mut().unwrap().as_mut_ptr() as *mut f32;
        // SAFETY: live device pointers on `stream`, sized above; the wrapper
        // synchronizes before returning so the read-back doesn't race.
        let launched = unsafe {
            D::flash_attn_prefill_f32(
                stream,
                q_ptr,
                k_ptr,
                v_ptr,
                out_ptr,
                n_heads,
                n_kv_heads,
                head_dim,
                max_ctx,
                kv_len_base,
                n_new,
                window as i32,
                softcap,
            )
        }
        .is_ok();
        if !launched || D::consume_error_count() != 0 {
            return false;
        }
        let out_b: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out_bytes) };
        ctx.dev_prefill_out
            .as_ref()
            .unwrap()
            .copy_to_host(out_b)
            .is_ok()
    })
}

/// Shared body for every native-CUDA quantized-KV prefill helper. Mirrors
/// [`try_flash_attn_prefill_usm_quant`] (packed slab in, f32 out) but
/// uploads to device scratch instead of USM-shared. `k_packed` / `v_packed`
/// are the packed slab bytes; `k_scales` / `v_scales` the per-row f32
/// scales (empty for scale-embedded formats). `true` iff the GPU produced
/// `out`.
#[allow(clippy::too_many_arguments)]
pub(super) fn flash_attn_prefill_quant<D: AttnDev>(
    fmt: QuantKv,
    q: &[f32],
    k_packed: &[u8],
    v_packed: &[u8],
    k_scales: &[f32],
    v_scales: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // Per-layer SWA window (0=full causal) + Gemma2 attention-logit soft-cap
    // (0=off). Threaded into the quant flash-prefill kernels so a Mistral-SWA /
    // Gemma2 layer runs on the GPU bit-exact to the CPU capped+windowed path.
    window: u32,
    softcap: f32,
) -> bool {
    if !D::active() || !gpu_active_for_current_layer() {
        return false;
    }
    if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || max_ctx == 0 || n_new == 0 {
        return false;
    }
    if n_heads % n_kv_heads != 0 || kv_len_base + n_new > max_ctx {
        return false;
    }
    let ok_shape = match fmt {
        QuantKv::Q4_0 => head_dim % 32 == 0,
        QuantKv::Q8_0 => true,
        QuantKv::Nvfp4 => head_dim % 16 == 0,
        QuantKv::Tq { bits } => matches!(bits, 1 | 2 | 4 | 8) && head_dim.is_power_of_two(),
        QuantKv::Mxfp4 | QuantKv::Mxfp6 | QuantKv::Mxfp8 => head_dim % 32 == 0,
    };
    if !ok_shape {
        return false;
    }
    let bytes_per_row = fmt.bytes_per_row(head_dim);
    let need_q = n_new * n_heads * head_dim;
    let need_kv = n_kv_heads * max_ctx * bytes_per_row;
    let need_scales = n_kv_heads * max_ctx;
    let has_scales = fmt.has_scales();
    if q.len() != need_q
        || k_packed.len() != need_kv
        || v_packed.len() != need_kv
        || out.len() != need_q
    {
        return false;
    }
    if has_scales && (k_scales.len() != need_scales || v_scales.len() != need_scales) {
        return false;
    }
    let q_bytes = need_q * 4;
    let out_bytes = need_q * 4;
    let scales_bytes = need_scales * 4;
    // See the f32 twin: drain a stale bad-ordinal latch so it isn't misattributed
    // to this path's post-launch check (fail-soft either way).
    D::clear_last_error();
    D::ctx().with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = AttnContext::<D>::try_new(AttnConfig {
                n_layers: 1,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
                max_ctx: max_ctx as u32,
            });
            if slot.is_none() {
                return false;
            }
        }
        let ctx = slot.as_mut().expect("cuda ctx just built");
        if !ensure_dev::<D>(&mut ctx.dev_prefill_k, &ctx.stream, need_kv)
            || !ensure_dev::<D>(&mut ctx.dev_prefill_v, &ctx.stream, need_kv)
            || !ensure_dev::<D>(&mut ctx.dev_prefill_q, &ctx.stream, q_bytes)
            || !ensure_dev::<D>(&mut ctx.dev_prefill_out, &ctx.stream, out_bytes)
        {
            return false;
        }
        if has_scales
            && (!ensure_dev::<D>(&mut ctx.dev_prefill_k_scales, &ctx.stream, scales_bytes)
                || !ensure_dev::<D>(&mut ctx.dev_prefill_v_scales, &ctx.stream, scales_bytes))
        {
            return false;
        }
        // A3: upload ONLY the valid [0, kv_len) positions of each kv-head (packed
        // rows + their per-row scales), not the whole max_ctx-strided slab. Every
        // quant flash-prefill kernel reads K/V only within [t_start, kv_len_for_q)
        // ⊆ [0, kv_len) (the packed + TQ kernels bound the t-loop at kv_len_for_q),
        // so the stale tail is never dequantized — bit-exact in the output. Cuts
        // the per-layer H2D the same way the f32 path does on a short prompt /
        // large-ctx model. Device buffers stay full-size (max_ctx stride) so the
        // kernels' `kv_h * max_ctx + t` indexing is unchanged. `k_packed` etc. are
        // caller-owned slices, so there is no aliasing with the device buffers.
        let kv_len = kv_len_base + n_new;
        {
            let kb = ctx.dev_prefill_k.as_mut().unwrap();
            for h in 0..n_kv_heads {
                let base = h * max_ctx * bytes_per_row;
                let len = kv_len * bytes_per_row;
                if kb
                    .copy_from_host_at(base, &k_packed[base..base + len])
                    .is_err()
                {
                    return false;
                }
            }
        }
        {
            let vb = ctx.dev_prefill_v.as_mut().unwrap();
            for h in 0..n_kv_heads {
                let base = h * max_ctx * bytes_per_row;
                let len = kv_len * bytes_per_row;
                if vb
                    .copy_from_host_at(base, &v_packed[base..base + len])
                    .is_err()
                {
                    return false;
                }
            }
        }
        if has_scales {
            let ks = ctx.dev_prefill_k_scales.as_mut().unwrap();
            for h in 0..n_kv_heads {
                let base = h * max_ctx; // f32 scales, one per position
                let src = &k_scales[base..base + kv_len];
                let s: &[u8] =
                    unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, kv_len * 4) };
                if ks.copy_from_host_at(base * 4, s).is_err() {
                    return false;
                }
            }
            let vs = ctx.dev_prefill_v_scales.as_mut().unwrap();
            for h in 0..n_kv_heads {
                let base = h * max_ctx;
                let src = &v_scales[base..base + kv_len];
                let s: &[u8] =
                    unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, kv_len * 4) };
                if vs.copy_from_host_at(base * 4, s).is_err() {
                    return false;
                }
            }
        }
        {
            let s: &[u8] = unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, q_bytes) };
            if ctx
                .dev_prefill_q
                .as_mut()
                .unwrap()
                .copy_from_host(s)
                .is_err()
            {
                return false;
            }
        }
        let stream = &ctx.stream;
        let q_ptr = ctx.dev_prefill_q.as_ref().unwrap().as_ptr() as *const f32;
        let k_ptr = ctx.dev_prefill_k.as_ref().unwrap().as_ptr();
        let v_ptr = ctx.dev_prefill_v.as_ref().unwrap().as_ptr();
        let out_ptr = ctx.dev_prefill_out.as_mut().unwrap().as_mut_ptr() as *mut f32;
        let (ks_ptr, vs_ptr) = if has_scales {
            (
                ctx.dev_prefill_k_scales.as_ref().unwrap().as_ptr() as *const f32,
                ctx.dev_prefill_v_scales.as_ref().unwrap().as_ptr() as *const f32,
            )
        } else {
            (std::ptr::null::<f32>(), std::ptr::null::<f32>())
        };
        // SAFETY: live device pointers on `stream`, sized above; the
        // wrappers synchronize before returning.
        let launched = unsafe {
            match fmt {
                QuantKv::Q4_0 => D::flash_attn_prefill_q4_0(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len_base,
                    n_new,
                    window as i32,
                    softcap,
                ),
                QuantKv::Q8_0 => D::flash_attn_prefill_q8_0(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    ks_ptr,
                    vs_ptr,
                    out_ptr,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len_base,
                    n_new,
                    window as i32,
                    softcap,
                ),
                QuantKv::Nvfp4 => D::flash_attn_prefill_nvfp4(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len_base,
                    n_new,
                    window as i32,
                    softcap,
                ),
                QuantKv::Tq { bits } => D::flash_attn_prefill_tq(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    ks_ptr,
                    vs_ptr,
                    bits as u32,
                    out_ptr,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len_base,
                    n_new,
                    window as i32,
                    softcap,
                ),
                QuantKv::Mxfp4 => D::flash_attn_prefill_mxfp4(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len_base,
                    n_new,
                    window as i32,
                    softcap,
                ),
                QuantKv::Mxfp6 => D::flash_attn_prefill_mxfp6(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len_base,
                    n_new,
                    window as i32,
                    softcap,
                ),
                QuantKv::Mxfp8 => D::flash_attn_prefill_mxfp8(
                    stream,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len_base,
                    n_new,
                    window as i32,
                    softcap,
                ),
            }
        }
        .is_ok();
        if !launched || D::consume_error_count() != 0 {
            return false;
        }
        let out_b: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out_bytes) };
        ctx.dev_prefill_out
            .as_ref()
            .unwrap()
            .copy_to_host(out_b)
            .is_ok()
    })
}
