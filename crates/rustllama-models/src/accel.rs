//! Per-thread SYCL accelerator hook for the forward pass.
//!
//! The forward pass in [`crate::llama_arch`] calls into pure-Rust
//! CPU kernels by default. When a SYCL stream is installed on the
//! current thread via [`SyclStreamGuard`], specific dispatch points
//! consult [`try_rmsnorm_f32`] (and friends, as they get added) and
//! route the op to the GPU. The kernel call returns `false` on any
//! failure — `Unavailable` (mock build / no GPU), `InvalidShape`,
//! or runtime errors — so the caller transparently falls back to
//! the CPU kernel.
//!
//! Why TLS instead of threading through `forward_one`:
//! - `forward_one` has 7+ call sites in `rustllama-engine::cpu`;
//!   adding a parameter touches every one.
//! - The SYCL `Stream` is `!Send + !Sync` (SYCL keeps thread-local
//!   state in its runtime), so per-thread installation matches the
//!   underlying constraint exactly.
//! - Each generation call runs inside its own `spawn_blocking` task
//!   on a tokio worker thread; the engine creates a stream at the
//!   start, installs it for the duration of the request, and the
//!   guard's `Drop` impl tears it down on the way out.
//!
//! Parity: every GPU kernel family here is validated against its CPU
//! reference by `rustllama doctor --sycl-parity` / `--cuda-parity` /
//! `--metal-parity` (the harnesses in `rustllama-cli::gpu_parity`), so
//! each dispatch path can be checked independently on the user's
//! hardware.

use half::f16;
use rustllama_kernels_common::{BlockFmt, PackedKind};
use rustllama_kernels_cuda as ck;
use rustllama_kernels_mlx as mk;
use rustllama_kernels_sycl as sk;
use rustllama_tensor::{as_bytes, Dtype, Tensor};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

// ============================================================
// Native CUDA packed-matvec dispatch (NVIDIA backend)
// ============================================================
//
// The CUDA analogue of the SYCL USM matvec ladder below. When a CUDA
// device is present the engine flips the per-thread `CUDA_ACTIVE` flag
// and the packed-matvec dispatch points route the four CUDA-supported
// kinds (PTQ1_0/Q8_0/Q4_K/Q6_K) here FIRST — taking precedence over
// SYCL, matching the user's "gated on CUDA present, with or without a
// SYCL device" choice. Everything is inert when no CUDA device exists:
// [`cuda_cache`] returns `None` (never constructed) and every CUDA
// attempt short-circuits to `false`, so the proven SYCL/CPU path is
// bit-for-bit unchanged on non-NVIDIA hosts (e.g. this Intel box).
//
// Unlike SYCL's host-accessible shared USM, CUDA device memory is not
// host-readable, so weights can't live in `Storage`; the cache keeps
// its own device-resident weight table (uploaded once, keyed by the
// GGUF host pointer). It's process-wide behind a mutex — CUDA stream
// ops serialize, so concurrent requests are correct if slower.

/// Whether the native CUDA packed-matvec backend is active: a usable
/// CUDA device exists (and the env off-switch isn't set). No per-thread
/// opt-in — the cache is process-wide and thread-agnostic, so this is
/// simply "is there a CUDA device to dispatch to". Inert (false, cached)
/// on non-NVIDIA hosts, so no engine wiring is needed and the SYCL/CPU
/// path is untouched there.
#[inline]
pub fn cuda_active() -> bool {
    cuda_cache().is_some()
}

/// Whether a native CUDA compute device is available for dispatch.
/// Public mirror of [`cuda_active`] for operator-facing reporting.
pub fn cuda_available() -> bool {
    cuda_cache().is_some()
}

/// The process-wide device-resident CUDA matvec cache. Lazily created
/// once: `Some` only when an NVIDIA device is visible, the env
/// off-switch (`RUSTLLAMA_CUDA_DISPATCH=0`) isn't set, and a stream +
/// budget could be established; `None` (cached) otherwise. Budget =
/// 85% of device 0's total memory, matching the SYCL VRAM-fit reserve.
fn cuda_cache() -> Option<&'static Mutex<ck::CudaMatvecCache>> {
    static CACHE: OnceLock<Option<Mutex<ck::CudaMatvecCache>>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            // Env off-switch for A/B (mirrors RUSTLLAMA_SYCL_DISPATCH).
            if std::env::var("RUSTLLAMA_CUDA_DISPATCH")
                .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
                .unwrap_or(false)
            {
                return None;
            }
            if ck::device_count() == 0 {
                return None;
            }
            let budget = ck::device_info(0)
                .map(|i| ((i.total_mem_bytes as f64) * 0.85) as usize)
                .unwrap_or(0);
            if budget == 0 {
                return None;
            }
            push_gen_w8a8_mask();
            ck::CudaMatvecCache::new(0, budget).map(Mutex::new)
        })
        .as_ref()
}

/// Push the generic-format W8A8 decode matvecs' per-format gate into the CUDA backend
/// once, before any matvec runs or a step graph is captured: bit `fmt` (the generic
/// family's format code — Q3_K 6, Q2_K 7, IQ3_S 8, and the int8-only IQ3_XXS 9, IQ2_XXS 10,
/// IQ2_XS 11, IQ2_S 12, IQ1_S 13, IQ1_M 14, type-40 NVFP4 15) where `matvec:gen_w8a8:<fmt>` passed (int8
/// activations, one scale a 128 — LOSSY, graded vs the fair per-128 W8A8 reference AND
/// faster than the f32 MMVQ, or for the int8-only formats than their row-dot kernel). Fail-closed; `RUSTLLAMA_QX_W8A8=0|1` overrides in the
/// backend. Reads the tuner cache only (no `cuda_active()`: this runs inside the cache's
/// own init).
fn push_gen_w8a8_mask() {
    static PUSHED: OnceLock<()> = OnceLock::new();
    PUSHED.get_or_init(|| {
        let mut mask = 0u32;
        for (fmt, name) in [
            (6u32, "q3_k"),
            (7, "q2_k"),
            (8, "iq3_s"),
            (9, "iq3_xxs"),
            (10, "iq2_xxs"),
            (11, "iq2_xs"),
            (12, "iq2_s"),
            (13, "iq1_s"),
            (14, "iq1_m"),
            (15, "nvfp4g"),
        ] {
            if kernel_verdict(&format!(
                "{}{name}",
                rustllama_tuner::VERDICT_MATVEC_GEN_W8A8_PREFIX
            )) {
                mask |= 1 << fmt;
            }
        }
        ck::set_gen_w8a8_mask(mask);
    });
}

// ===========================================================================
// C1 — resident-state Gated-DeltaNet DECODE step (CUDA). The per-token recurrence
// is memory-bound on the per-head state S (~2 MiB/head); running it at device
// bandwidth with S kept RESIDENT in VRAM across tokens beats the CPU per-head
// path — but only because S never leaves the device on the hot path. Fail-closed
// behind the `ssm:delta_net_step` verdict; inert off CUDA. Coherence is
// host-authoritative: `DN_SYNCED[li]` marks that the device S[li] is current (it
// was uploaded this decode run). The FEW host-write points — prefill (the chunk
// path), prefix-restore, model load — call `delta_net_invalidate_device()` so the
// next step re-uploads; `delta_net_sync_to_host` drains the device S back to host
// before a snapshot/serialize. WRITE-BLIND: the kernel is parity-probed, but the
// MULTI-TOKEN + prefill-handoff + prefix-reuse coherence must be confirmed live on
// the pod (the single-step probe can't catch a coherence bug).
// ===========================================================================
fn cuda_delta_net_cache() -> Option<&'static Mutex<ck::CudaDeltaNetCache>> {
    static CACHE: OnceLock<Option<Mutex<ck::CudaDeltaNetCache>>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            if std::env::var("RUSTLLAMA_CUDA_DISPATCH")
                .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
                .unwrap_or(false)
            {
                return None;
            }
            if ck::device_count() == 0 {
                return None;
            }
            ck::CudaDeltaNetCache::new(0).map(Mutex::new)
        })
        .as_ref()
}

fn dn_synced() -> &'static Mutex<Vec<bool>> {
    static S: OnceLock<Mutex<Vec<bool>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(Vec::new()))
}

/// The resident-state GPU DeltaNet step maintains ONE sequence's state per layer
/// in a shared device cache, so it is correct ONLY for a SINGLE-SEQUENCE decode
/// (the ContiguousEngine). The paged / continuous-batching engine interleaves
/// MANY sequences through the same per-layer state, so it must stay on the CPU
/// path. This flag is set true by the ContiguousEngine prefill and false by the
/// paged prefill (a server runs one engine, so the active engine's setting wins);
/// default false ⇒ the step is off until a single-sequence prefill opts in.
static DN_RESIDENT_ACTIVE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Mark the resident GPU DeltaNet step as allowed (single-sequence decode) or not
/// (paged multi-sequence). Called from each engine's prefill entry.
pub fn dn_resident_set_active(on: bool) {
    DN_RESIDENT_ACTIVE.store(on, std::sync::atomic::Ordering::Relaxed);
    if !on {
        // Switching to the multi-sequence engine: the shared device state is no
        // longer a single sequence's — drop it so nothing stale lingers.
        delta_net_invalidate_device();
    }
}

/// True while the engine is inside a SPECULATIVE decode region (draft → verify →
/// rollback). The whole-step CUDA graph and the resident DeltaNet step both assume
/// a monotonic single-token decode at an increasing position; speculation rewinds
/// the position (KV `set_seq_len`) and DeltaNet state (snapshot/restore) on reject,
/// which makes the captured step graph wedge/re-capture (~10 s/step) and the
/// resident DeltaNet step's host-sync path fragile. So both self-disable while this
/// is set — spec falls back to the proven per-layer graph / CPU recurrence, and
/// the fast steps stay on for ordinary greedy decode. Set by the engine around
/// every speculative loop.
// Reference COUNT (not a bool) so concurrent / nested speculative streams compose:
// the flag is "active" while any guard is alive. Prevents one stream clearing it
// out from under another (e.g. paged slots, overlapping requests).
static SPEC_ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Mark speculative decode active (`true`) / one region done (`false`). Prefer the
/// [`SpecActiveGuard`] RAII wrapper, which can't leak the flag on an early return
/// or a dropped stream.
pub fn set_spec_active(on: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if on {
        SPEC_ACTIVE.fetch_add(1, Relaxed);
    } else {
        // Saturating — never underflow if a `false` ever arrives unpaired. (A CAS loop:
        // newer toolchains deprecate `fetch_update` for `try_update`, past our MSRV.)
        let mut cur = SPEC_ACTIVE.load(Relaxed);
        while cur > 0 {
            match SPEC_ACTIVE.compare_exchange_weak(cur, cur - 1, Relaxed, Relaxed) {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
    }
}

/// Whether the engine is currently in a speculative decode region.
pub fn spec_active() -> bool {
    SPEC_ACTIVE.load(std::sync::atomic::Ordering::Relaxed) > 0
}

/// RAII marker for a speculative decode region. The engine creates one inside each
/// speculative stream body (right after the worker-install block), so the resident
/// DeltaNet step and the whole-step CUDA graph disable themselves across BOTH the
/// draft and the verify forwards of every round, and auto-re-enable when the stream
/// finishes OR is dropped (client disconnect / cancelled autotune candidate).
pub struct SpecActiveGuard(());
impl SpecActiveGuard {
    pub fn new() -> Self {
        set_spec_active(true);
        SpecActiveGuard(())
    }
}
impl Default for SpecActiveGuard {
    fn default() -> Self {
        Self::new()
    }
}
impl Drop for SpecActiveGuard {
    fn drop(&mut self) {
        set_spec_active(false);
    }
}

/// Whether the resident-state GPU DeltaNet decode step is enabled: the
/// `ssm:delta_net_step` verdict passed on-device AND CUDA is active (cached) AND
/// the single-sequence engine is active (dynamic) AND we are NOT speculating.
/// Fail-closed; the env override `RUSTLLAMA_DELTA_NET_STEP` forces the cached half.
pub fn delta_net_step_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    let base = *EN.get_or_init(|| {
        env_override("RUSTLLAMA_DELTA_NET_STEP").unwrap_or_else(|| {
            kernel_verdict(rustllama_tuner::VERDICT_SSM_DELTA_NET_STEP) && cuda_active()
        })
    });
    // `!pipeline_active()`: a multi-device pipeline split (PP-2) keeps DeltaNet
    // state host-authoritative and routes each SSM layer to its own device, so
    // the device-0-resident step stays off.
    base && DN_RESIDENT_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
        && !spec_active()
        && !pipeline_active()
}

/// Mark the device-resident DeltaNet state stale (next step for each layer
/// re-uploads from host). Called at every host-side write of `recurrent_state`:
/// the chunk prefill, a prefix-cache restore, and model load.
pub fn delta_net_invalidate_device() {
    if let Ok(mut g) = dn_synced().lock() {
        for s in g.iter_mut() {
            *s = false;
        }
    }
}

/// Drain layer `li`'s resident device state into host `recurrent_state` (before a
/// snapshot / serialize). No-op when the device copy isn't live for `li`.
pub fn delta_net_sync_to_host(li: usize, host_state: &mut [f32]) {
    let live = dn_synced()
        .lock()
        .ok()
        .and_then(|g| g.get(li).copied())
        .unwrap_or(false);
    if !live {
        return;
    }
    if let Some(cache) = cuda_delta_net_cache() {
        if let Ok(g) = cache.lock() {
            g.download_state(li, host_state);
        }
    }
}

/// Reset the resident DeltaNet device cache (model load). Drops all buffers and
/// clears the synced flags so a new model re-uploads from scratch.
pub fn delta_net_reset_device() {
    if let Some(cache) = cuda_delta_net_cache() {
        if let Ok(mut g) = cache.lock() {
            g.reset();
        }
    }
    if let Ok(mut g) = dn_synced().lock() {
        g.clear();
    }
}

/// One resident-state GPU DeltaNet decode step for SSM layer `li`. Uploads
/// `recurrent_state` to the device S[li] only when it is stale (first step after a
/// host write), runs the fused 2-pass recurrence + l2norm/q-scale + gated_rmsnorm
/// on-device, and writes `v_out` for all heads. Returns false (caller runs the CPU
/// recurrence) when disabled, off-CUDA, on `qk != vd`, or any transfer/kernel miss.
#[allow(clippy::too_many_arguments)]
pub fn try_delta_net_step_cuda(
    li: usize,
    recurrent_state: &[f32],
    qkv_conv: &[f32],
    gate: &[f32],
    decay: &[f32],
    beta: &[f32],
    ssm_norm: &[f32],
    v_out: &mut [f32],
    n_v_heads: usize,
    n_qk_heads: usize,
    head_qk_dim: usize,
    head_v_dim: usize,
    q_block: usize,
    k_block: usize,
    rms_eps: f32,
) -> bool {
    if !delta_net_step_enabled() || head_qk_dim != head_v_dim {
        return false;
    }
    let Some(cache) = cuda_delta_net_cache() else {
        return false;
    };
    // Is the device S[li] already current for this decode run?
    let synced = {
        let Ok(mut g) = dn_synced().lock() else {
            return false;
        };
        if g.len() <= li {
            g.resize(li + 1, false);
        }
        g[li]
    };
    let Ok(mut c) = cache.lock() else {
        return false;
    };
    let upload = if synced { None } else { Some(recurrent_state) };
    let ok = c.step(
        li,
        qkv_conv,
        gate,
        decay,
        beta,
        ssm_norm,
        v_out,
        upload,
        n_v_heads,
        n_qk_heads,
        head_qk_dim,
        head_v_dim,
        q_block,
        k_block,
        rms_eps,
    );
    drop(c);
    if ok {
        if let Ok(mut g) = dn_synced().lock() {
            if g.len() <= li {
                g.resize(li + 1, false);
            }
            g[li] = true;
        }
    }
    ok
}

/// Map a weight [`Dtype`] to the device matvec caches' packed kind (CUDA's and Metal's —
/// one [`PackedKind`]), or `None` for dtypes they don't dispatch (non-packed F16/BF16 and
/// NVFP4's non-`Raw` markers) — those fall through to the SYCL/CPU ladder. Every
/// packed-quant `*Raw` dtype the loader produces has an arm (`k_alignment` / `row_bytes`
/// gate each shape). `Dtype::MlxAffineRaw` (Apple MLX affine, kept packed) has none: no
/// device kernel reads it yet, so it runs the CPU `matvec_mlx_affine_blob_*` path.
fn dtype_to_packed_kind(dtype: Dtype) -> Option<PackedKind> {
    match dtype {
        Dtype::PTQ1_0Raw => Some(PackedKind::Ptq1_0),
        Dtype::Q8_0Raw => Some(PackedKind::Q8_0),
        Dtype::Q4_KRaw => Some(PackedKind::Q4_K),
        Dtype::Q6_KRaw => Some(PackedKind::Q6_K),
        Dtype::Q5_KRaw => Some(PackedKind::Q5_K),
        Dtype::Q2_KRaw => Some(PackedKind::Q2_K),
        Dtype::Q8_KRaw => Some(PackedKind::Q8_K),
        Dtype::Q4_0Raw => Some(PackedKind::Q4_0),
        Dtype::Q5_0Raw => Some(PackedKind::Q5_0),
        Dtype::Q4_1Raw => Some(PackedKind::Q4_1),
        Dtype::Q5_1Raw => Some(PackedKind::Q5_1),
        Dtype::IQ4_NLRaw => Some(PackedKind::Iq4_Nl),
        Dtype::IQ4_XSRaw => Some(PackedKind::Iq4_Xs),
        Dtype::IQ2_XXSRaw => Some(PackedKind::Iq2_Xxs),
        Dtype::IQ2_XSRaw => Some(PackedKind::Iq2_Xs),
        Dtype::IQ2_SRaw => Some(PackedKind::Iq2_S),
        // IQ3_XXS: an old miscompute here was a grid byte ≥ 128 read through a
        // `(signed char)` cast (the `iq3_xxs:perweight` probe found grid index 170,
        // gpu≈−cpu/2). That byte (0xAC = 172) was itself a transcription error in
        // IQ3XXS_GRID — no IQ3_XXS magnitude exceeds 62 — fixed from data in
        // rustllama-gguf, so every backend now decodes the same, right table. The IQ
        // grid-byte casts in rsl_cuda.cu stay unsigned.
        Dtype::IQ3_XXSRaw => Some(PackedKind::Iq3_Xxs),
        Dtype::IQ3_SRaw => Some(PackedKind::Iq3_S),
        Dtype::IQ1_SRaw => Some(PackedKind::Iq1_S),
        Dtype::IQ1_MRaw => Some(PackedKind::Iq1_M),
        Dtype::Nvfp4Raw => Some(PackedKind::Nvfp4),
        Dtype::Nvfp4GgmlRaw => Some(PackedKind::Nvfp4Ggml),
        Dtype::Q3_KRaw => Some(PackedKind::Q3_K),
        Dtype::PQ2_0Raw => Some(PackedKind::Pq2_0),
        Dtype::Mxfp4Raw => Some(PackedKind::Mxfp4),
        Dtype::Mxfp4GgmlRaw => Some(PackedKind::Mxfp4Ggml),
        Dtype::Q2_0Raw => Some(PackedKind::Q2_0),
        Dtype::Mxfp6Raw => Some(PackedKind::Mxfp6),
        Dtype::Mxfp8Raw => Some(PackedKind::Mxfp8),
        _ => None,
    }
}

/// Single-row packed matvec via the native CUDA backend. Returns
/// `false` on any miss (no device, over budget, kernel failure) so the
/// caller falls through to the SYCL/CPU ladder; leaves `out` untouched
/// on failure.
fn try_matvec_packed_cuda(
    kind: PackedKind,
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.matvec_packed(kind, weight_key, w_bytes, x, out, m, k)
}

/// Device-resident single-row packed matvec (MoE tiered-expert fast path): the
/// weight is ALREADY in CUDA device memory — a promoted expert in managed
/// memory (see [`promote_experts_to_device`]). Feeds the device pointer
/// straight to the kernel, skipping the cache's host→device weight upload (and
/// the `as_bytes` host migration the uploading arm would trigger on managed
/// memory). Returns false on any miss so the caller falls through to the
/// uploading path; leaves `out` untouched on failure.
///
/// # Safety
/// `w_ptr_dev` must be a live device-accessible pointer of at least `w_nbytes`
/// bytes on the default CUDA device, valid for the duration of the call —
/// guaranteed here by the owning `Tensor`'s `Storage::Device` allocation
/// outliving the call.
unsafe fn try_matvec_packed_cuda_dev_resident(
    device: u32,
    kind: PackedKind,
    w_ptr_dev: *const core::ffi::c_void,
    w_nbytes: usize,
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    // `cuda_cache_for(0)` == `cuda_cache()` (the single-device path, byte-identical);
    // EP passes the EXPERT's OWNING device so its managed pages settle there.
    let Some(cache) = cuda_cache_for(device) else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    // SAFETY: caller guarantees `w_ptr_dev` is a live device-accessible (managed)
    // buffer of `>= w_nbytes` bytes for the call; managed memory is reachable from
    // any device, migrating to `device` on access.
    let ok = unsafe { guard.matvec_packed_dev_resident(kind, w_ptr_dev, w_nbytes, x, out, m, k) };
    if ok {
        note_moe_dev_resident_hit();
    }
    ok
}

/// Device-resident lossy W4A8 Q4_K decode matvec (MoE tiered-expert): a promoted
/// Q4_K expert already in CUDA device memory, run through the faster int8-
/// activation decode matvec (verdict+perf-gated, `q4k_w4a8_enabled`) WITHOUT
/// re-upload — so a promoted expert gets the same fast decode path as a
/// non-promoted one. Returns false on any miss (caller falls to the bit-exact
/// f32 dev-resident matvec).
///
/// # Safety
/// `w_ptr_dev` must be a live device-accessible pointer of at least `w_nbytes`
/// bytes on the default CUDA device, valid for the call.
unsafe fn try_matvec_q4k_w4a8_dev_resident(
    w_ptr_dev: *const core::ffi::c_void,
    w_nbytes: usize,
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    // SAFETY: caller guarantees `w_ptr_dev` is a live device buffer of
    // `>= w_nbytes` bytes on this cache's (default) device for the call.
    let ok = unsafe { guard.matvec_q4k_w4a8_dev_resident(w_ptr_dev, w_nbytes, x, out, m, k) };
    if ok {
        note_moe_dev_resident_hit();
    }
    ok
}

/// Fused gate+up matvec via the native CUDA backend. Returns false (caller runs
/// the two-matvec fallback) on any miss — including a `kind` without a fused
/// kernel, which the cache method rejects internally.
#[allow(clippy::too_many_arguments)]
fn try_matvec_gate_up_fused_cuda(
    device_index: u32,
    kind: PackedKind,
    g_key: usize,
    g_bytes: &[u8],
    u_key: usize,
    u_bytes: &[u8],
    x: &[f32],
    gate_out: &mut [f32],
    up_out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let Some(cache) = cuda_cache_for(device_index) else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.matvec_gate_up_fused(
        kind, g_key, g_bytes, u_key, u_bytes, x, gate_out, up_out, m, k,
    )
}

/// Device-resident batched packed matvec (MoE tiered-expert prefill fast path):
/// the weight already lives in CUDA device memory (a promoted expert). The
/// prefill-path analogue of [`try_matvec_packed_cuda_dev_resident`] — feeds the
/// device pointer straight to the batched kernel, skipping the cache upload (and
/// the `as_bytes` host migration of managed pages). Returns false on any miss so
/// the caller falls through; leaves `out` untouched on failure.
///
/// # Safety
/// `w_ptr_dev` must be a live device-accessible pointer of at least `w_nbytes`
/// bytes on the default CUDA device, valid for the call — guaranteed here by the
/// owning `Tensor`'s `Storage::Device` allocation outliving it.
#[allow(clippy::too_many_arguments)]
unsafe fn try_matvec_packed_cuda_batched_dev_resident(
    kind: PackedKind,
    w_ptr_dev: *const core::ffi::c_void,
    w_nbytes: usize,
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    sync_cuda_prefill_flags(&mut guard);
    // SAFETY: caller guarantees `w_ptr_dev` is a live device buffer of
    // `>= w_nbytes` bytes on this cache's (default) device for the call.
    let ok = unsafe {
        guard.matvec_packed_batched_dev_resident(kind, w_ptr_dev, w_nbytes, x, out, m, k, n)
    };
    if ok {
        note_moe_dev_resident_hit();
    }
    ok
}

// ------------------------------------------------------------
// Blackwell SM12x FP4 tensor-core GEMM dispatch (opt-in)
// ------------------------------------------------------------

/// Map a weight [`Dtype`] to the Blackwell FP4 tensor-core kind, or `None`
/// (the dtype has no FP4 TC path — fall through to the scalar dispatch).
fn dtype_to_fp4_tc_kind(dtype: Dtype) -> Option<ck::CudaFp4TcKind> {
    match dtype {
        Dtype::Nvfp4Raw => Some(ck::CudaFp4TcKind::Nvfp4),
        Dtype::Mxfp4Raw => Some(ck::CudaFp4TcKind::Mxfp4),
        _ => None,
    }
}

// ------------------------------------------------------------
// On-device GPU-kernel validation verdicts (auto-enable, no env gate)
// ------------------------------------------------------------

/// Per-process GPU-kernel validation verdicts, loaded once from the
/// autotuner cache (populated by `tune --validate-kernels`). Maps a
/// parity-probe name (`"gemm:mxfp4_tc"`, `"xmx:gemm"`,
/// `"attn:decode_mxfp8"`, …) to whether that kernel matched its CPU
/// reference ON THIS machine. Mirrors [`load_lws_cache_for_device_once`].
/// Empty when the cache is missing or the validation stage hasn't run, so
/// every [`kernel_verdict`] lookup then fails CLOSED.
fn load_kernel_verdicts_once() -> &'static std::collections::HashMap<String, bool> {
    static CACHE: std::sync::OnceLock<std::collections::HashMap<String, bool>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let key = rustllama_tuner::system_fingerprint();
        let Some(dir) = rustllama_tuner::default_cache_dir() else {
            return std::collections::HashMap::new();
        };
        match rustllama_tuner::load_cache(&dir, &key) {
            Ok(Some(t)) => t.kernel_verdicts,
            _ => std::collections::HashMap::new(),
        }
    })
}

/// On-device verdict for a specialized GPU kernel: `true` only when the
/// `tune --validate-kernels` stage confirmed it matches the CPU reference
/// on THIS machine. FAIL-CLOSED — a kernel never validated (or whose probe
/// SKIPped because the device lacks the capability) returns `false`, so the
/// specialized path stays off and the base path runs. This replaces the
/// removed `RUSTLLAMA_FP4_TC` / `_FP8_WGMMA` / `_SYCL_XMX` env gates: the
/// verdict IS the automatic on/off decision.
pub(crate) fn kernel_verdict(name: &str) -> bool {
    load_kernel_verdicts_once()
        .get(name)
        .copied()
        .unwrap_or(false)
}

/// Public verdict reader for OTHER crates (e.g. `rustllama-engine`'s GPU
/// sampler) that need the same fail-closed auto-enable decision but can't reach
/// the `pub(crate)` [`kernel_verdict`]. Same semantics: `true` only when `tune
/// --validate-kernels` recorded a pass on this machine; absent / `false` ⇒ OFF.
pub fn verdict_enabled(name: &str) -> bool {
    kernel_verdict(name)
}

/// A `RUSTLLAMA_*` A/B switch: `"1"` forces a path on, `"0"` off; anything else (or unset)
/// leaves the decision to the caller — normally the path's kernel verdict ([`verdict_gate`]).
pub(crate) fn env_override(name: &str) -> Option<bool> {
    match std::env::var(name).ok().as_deref() {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    }
}

/// The gate of every auto-enabled device path: the env switch `env` ([`env_override`])
/// wins, else the on-device verdict `verdict` (fail-closed).
pub(crate) fn verdict_gate(env: &str, verdict: &str) -> bool {
    verdict_gate_all(env, &[verdict])
}

/// [`verdict_gate`] over several verdicts that must ALL hold — typically a path's
/// correctness verdict and its measured-faster one.
pub(crate) fn verdict_gate_all(env: &str, verdicts: &[&str]) -> bool {
    env_override(env).unwrap_or_else(|| verdicts.iter().all(|v| kernel_verdict(v)))
}

/// Canonical parity-probe dtype name for a packed `Dtype` (e.g. `Q4_KRaw` →
/// `"q4_k"`), matching the SYCL `probe_names()` keys in `gpu_parity.rs`. `None`
/// for a dtype with no packed-matvec probe. Used to build the per-dtype verdict
/// keys (`fused:<name>`) the P5b gates read, so a
/// per-dtype on-device verdict decides each path (fail-closed when the key is
/// absent — e.g. the dtype has no such kernel, or it was never validated).
fn dtype_probe_name(dtype: Dtype) -> Option<&'static str> {
    Some(match dtype {
        Dtype::Q8_0Raw => "q8_0",
        Dtype::Q4_KRaw => "q4_k",
        Dtype::Q5_KRaw => "q5_k",
        Dtype::Q6_KRaw => "q6_k",
        Dtype::IQ4_NLRaw => "iq4_nl",
        Dtype::IQ4_XSRaw => "iq4_xs",
        Dtype::IQ1_SRaw => "iq1_s",
        Dtype::IQ1_MRaw => "iq1_m",
        Dtype::IQ2_XXSRaw => "iq2_xxs",
        Dtype::IQ2_XSRaw => "iq2_xs",
        Dtype::IQ2_SRaw => "iq2_s",
        Dtype::IQ3_XXSRaw => "iq3_xxs",
        Dtype::IQ3_SRaw => "iq3_s",
        Dtype::PTQ1_0Raw => "ptq1_0",
        Dtype::Q4_0Raw => "q4_0",
        Dtype::Q5_0Raw => "q5_0",
        Dtype::Q4_1Raw => "q4_1",
        Dtype::Q5_1Raw => "q5_1",
        Dtype::Q2_KRaw => "q2_k",
        Dtype::Q3_KRaw => "q3_k",
        Dtype::Q8_KRaw => "q8_k",
        Dtype::PQ2_0Raw => "pq2_0",
        Dtype::Mxfp4Raw => "mxfp4",
        Dtype::Mxfp6Raw => "mxfp6",
        Dtype::Mxfp8Raw => "mxfp8",
        _ => return None,
    })
}

/// Whether the per-dtype FUSED gate+up matvec is verdict-enabled for `dtype`.
///
/// C-A (2026-09-06 fail-closed policy): the fused gate/up kernel was disabled
/// after an Iris-Xe/OpenCL incident where a full-model MoE decode (Qwen3.6-35B,
/// IQ2_XXS experts) produced garbage logits. P5b replaced the env gate with the
/// bare `fused:<dtype>` GEMM parity verdict — but that probe is a generic
/// ~512×2048 single GEMM that grades correct on BOTH backends here and so would
/// auto-enable a path the probe does not actually exercise the way the model
/// does. This gate therefore requires TWO verdicts, both fail-closed (missing ⇒
/// OFF): the bare `fused:<dtype>` kernel parity AND
/// `moe:gate_up_coherent:<dtype>` — the real per-expert MoE forward (several
/// experts, realistic non-512 shapes, SwiGLU, routing-weighted sum) graded
/// fused ≡ separate-matvec ≡ CPU. The SYCL dispatch additionally hard-excludes
/// the OpenCL-fallback backend (the incident backend) via
/// [`sycl_fused_backend_trustworthy`], so fusing can never re-enable on the
/// exact 2026-09-06 conditions. Replaces the removed `RUSTLLAMA_MOE_GATE_UP_FUSED`
/// env gate.
fn moe_gate_up_fused_enabled(dtype: Dtype) -> bool {
    if fusions_disabled() {
        return false;
    }
    match dtype_probe_name(dtype) {
        Some(name) => {
            kernel_verdict(&format!(
                "{}{}",
                rustllama_tuner::VERDICT_FUSED_GATE_UP_PREFIX,
                name
            )) && kernel_verdict(&format!(
                "{}{}",
                rustllama_tuner::VERDICT_MOE_GATE_UP_COHERENT_PREFIX,
                name
            ))
        }
        None => false,
    }
}

/// C-A conservative backend gate for the SYCL fused gate/up path: `true` only on
/// the Level-Zero backend. The 2026-09-06 token-soup incident was on the OpenCL
/// FALLBACK backend (Intel Compute Runtime / `ze_loader` missing), across
/// several kernel families; even though the per-dtype coherence probe now grades
/// the fused path correct in isolation here, that synthetic harness does NOT
/// reproduce the original full-model failure, so the incident backend stays
/// hard-excluded regardless of the verdict — and regardless of the
/// `RUSTLLAMA_USM_ATTN=1` force that `usm_attn_enabled` honours (this guard is
/// not overridable: the fused kernel is the exact incident path). Fail-closed:
/// an unknown / no-name backend ⇒ `false`. Only consulted on the SYCL fused
/// dispatch, so returning `false` when there is no SYCL device (CUDA/MLX host,
/// `current_backend_name(0) == None`) is harmless — those backends fuse through
/// their own dispatchers.
fn sycl_fused_backend_trustworthy() -> bool {
    matches!(sk::current_backend_name(0), Some("level_zero"))
}

/// Whether the Blackwell FP4 tensor-core GEMM path is enabled. **AUTOMATIC** —
/// no env var: it turns on only when BOTH FP4 TC GEMM kernels (NVFP4 + MXFP4)
/// passed the on-device self-check (`tune --validate-kernels` → `kernel_verdict`)
/// on this machine, a usable NVIDIA GPU is present (`cuda_active()`), and the
/// device is a TC-capable Blackwell (`ck::blackwell_tc_available`). Fail-closed:
/// if either FP4 kernel hasn't been validated or miscomputed, the whole FP4 TC
/// path stays off and the scalar path runs. Cached once (process-wide).
pub(crate) fn fp4_tc_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        kernel_verdict(rustllama_tuner::VERDICT_GEMM_NVFP4_TC)
            && kernel_verdict(rustllama_tuner::VERDICT_GEMM_MXFP4_TC)
            && cuda_active()
            && ck::blackwell_tc_available(0)
    })
}

/// Batched FP4 tensor-core GEMM via the CUDA cache. `false` on any miss so the
/// caller falls through to the scalar CUDA/SYCL/CPU ladder (untouched `out`).
#[allow(clippy::too_many_arguments)]
fn try_gemm_fp4_tc_batched(
    kind: ck::CudaFp4TcKind,
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.gemm_fp4_tc(kind, weight_key, w_bytes, x, out, m, k, n)
}

/// Whether the Blackwell MXFP8 (W8A8) block-scaled tensor-core GEMM path is
/// enabled. **AUTOMATIC** — on only when the MXFP8-TC kernel passed the
/// on-device self-check (`kernel_verdict`), a usable NVIDIA GPU is present, and
/// the device is a TC-capable Blackwell. Fail-closed; cached once. The sibling
/// of [`fp4_tc_enabled`] for the 8-bit block-scaled kernel, which was validated
/// + probed but previously never wired into dispatch.
fn mxfp8_tc_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        kernel_verdict(rustllama_tuner::VERDICT_GEMM_MXFP8_TC)
            && cuda_active()
            && ck::blackwell_tc_available(0)
    })
}

/// Whether the Blackwell MXFP6 (W6A6) block-scaled tensor-core GEMM path is
/// enabled. As [`mxfp8_tc_enabled`] for the MXFP6 kernel verdict.
fn mxfp6_tc_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        kernel_verdict(rustllama_tuner::VERDICT_GEMM_MXFP6_TC)
            && cuda_active()
            && ck::blackwell_tc_available(0)
    })
}

/// Batched Blackwell MXFP8 tensor-core GEMM via the CUDA cache. `false` on any
/// miss so the caller falls through to the scalar ladder (untouched `out`).
#[allow(clippy::too_many_arguments)]
fn try_gemm_mxfp8_tc_batched(
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.gemm_mxfp8_tc(weight_key, w_bytes, x, out, m, k, n)
}

/// Batched Blackwell MXFP6 tensor-core GEMM via the CUDA cache. See
/// [`try_gemm_mxfp8_tc_batched`].
#[allow(clippy::too_many_arguments)]
fn try_gemm_mxfp6_tc_batched(
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.gemm_mxfp6_tc(weight_key, w_bytes, x, out, m, k, n)
}

// ------------------------------------------------------------
// Hopper SM90a FP8 wgmma tensor-core GEMM dispatch (opt-in)
// ------------------------------------------------------------

/// Whether the Hopper FP8 `wgmma` tensor-core GEMM path is enabled.
/// **AUTOMATIC** — no env var: on only when the Hopper FP8 kernel passed the
/// on-device self-check (`kernel_verdict`), a usable NVIDIA GPU is present, and
/// the device is a TC-capable Hopper (`ck::hopper_tc_available`). No parity
/// probe emits this verdict yet (no GH200 is available to validate), so it
/// stays off automatically until one is. Cached once (process-wide).
fn hopper_tc_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        kernel_verdict(rustllama_tuner::VERDICT_GEMM_FP8_WGMMA)
            && cuda_active()
            && ck::hopper_tc_available(0)
    })
}

/// Whether to use the TMA (`cp.async.bulk`)-staged `wgmma` variant. Defaults to
/// the non-TMA path; the TMA variant would be selected once it has its own
/// validated verdict (there is no on-device TMA-wgmma self-check yet, and no
/// Hopper HW to run it). Cached once.
fn hopper_tc_tma() -> bool {
    false
}

/// Batched Hopper FP8 `wgmma` GEMM via the CUDA cache. `false` on any miss so
/// the caller falls through to the scalar CUDA/SYCL/CPU ladder (untouched
/// `out`). Mirror of [`try_gemm_fp4_tc_batched`].
#[allow(clippy::too_many_arguments)]
fn try_gemm_fp8_wgmma_batched(
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.gemm_fp8_wgmma(weight_key, w_bytes, x, out, m, k, n, hopper_tc_tma())
}

// ── MoE tiered-expert device-resident TC GEMM helpers ───────────────────────
// Promoted-expert twins of the four `try_gemm_*_batched` helpers above: the
// weight is already in CUDA device memory (`w_ptr_dev`), so they skip the cache
// upload. Each records a dev-resident hit on success (observability). SAFETY:
// `w_ptr_dev` is a live device buffer of `>= w_nbytes` bytes on the default
// device, guaranteed by the owning `Tensor`'s `Storage::Device` outliving the
// call.

#[allow(clippy::too_many_arguments)]
unsafe fn try_gemm_fp4_tc_batched_dev_resident(
    kind: ck::CudaFp4TcKind,
    w_ptr_dev: *const core::ffi::c_void,
    w_nbytes: usize,
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    // SAFETY: see module note above.
    let ok = unsafe { guard.gemm_fp4_tc_dev_resident(kind, w_ptr_dev, w_nbytes, x, out, m, k, n) };
    if ok {
        note_moe_dev_resident_hit();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
unsafe fn try_gemm_mxfp8_tc_batched_dev_resident(
    w_ptr_dev: *const core::ffi::c_void,
    w_nbytes: usize,
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    // SAFETY: see module note above.
    let ok = unsafe { guard.gemm_mxfp8_tc_dev_resident(w_ptr_dev, w_nbytes, x, out, m, k, n) };
    if ok {
        note_moe_dev_resident_hit();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
unsafe fn try_gemm_mxfp6_tc_batched_dev_resident(
    w_ptr_dev: *const core::ffi::c_void,
    w_nbytes: usize,
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    // SAFETY: see module note above.
    let ok = unsafe { guard.gemm_mxfp6_tc_dev_resident(w_ptr_dev, w_nbytes, x, out, m, k, n) };
    if ok {
        note_moe_dev_resident_hit();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
unsafe fn try_gemm_fp8_wgmma_batched_dev_resident(
    w_ptr_dev: *const core::ffi::c_void,
    w_nbytes: usize,
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    // SAFETY: see module note above.
    let ok = unsafe {
        guard.gemm_fp8_wgmma_dev_resident(w_ptr_dev, w_nbytes, x, out, m, k, n, hopper_tc_tma())
    };
    if ok {
        note_moe_dev_resident_hit();
    }
    ok
}

// ------------------------------------------------------------
// Intel XMX/DPAS bf16 tensor-core GEMM dispatch (SYCL, opt-in)
// ------------------------------------------------------------

/// Whether the Intel XMX/DPAS bf16 tensor-core GEMM path is enabled.
/// **AUTOMATIC** — no env var: on only when the XMX GEMM kernel passed the
/// on-device self-check (`kernel_verdict("xmx:gemm")`), which the probe records
/// only on an XMX-capable device (Arc Xe-HPG / PVC Xe-HPC), so a passing verdict
/// already implies capability. The per-stream `sk::xmx_available` check still
/// guards the dispatch site. The path dequantizes the weight to f32 and runs a
/// bf16 `joint_matrix` GEMM. Fail-closed; cached once (process-wide).
fn xmx_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_XMX_GEMM))
}

/// **AUTOMATIC** — no env var: the Q4_K prefill GEMM (tiled, shared-mem weight
/// reuse, f32 — BIT-EXACT) is on where its bit-exact parity probe passed on-
/// device (`kernel_verdict("gemm:q4_k_f32")`). Fail-closed: a write-blind kernel
/// bug on an unvalidated arch leaves the verdict unset → the batched matvec runs.
/// This is the weight-reuse fix for the O(M·K·N) re-streaming on the prefill
/// path. Cached once (process-wide).
fn q4k_gemm_f32_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_GEMM_Q4K_F32) && cuda_active())
}

/// **AUTOMATIC** — no env var: the Q4_K int8 tensor-core GEMM (W8A8, LOSSY) is on
/// where its probe recorded a pass (`kernel_verdict("gemm:q4_k_w8a8_tc")`), which
/// requires both correctness (vs a fair W8A8 reference) AND beating the lossless
/// f32 GEMM on-device. So when enabled it is the fastest Q4_K prefill path and is
/// dispatched FIRST; otherwise the bit-exact f32 GEMM runs. Fail-closed; cached.
fn q4k_w8a8_tc_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_GEMM_Q4K_W8A8_TC) && cuda_active())
}

/// **AUTOMATIC** — the Q8_0 W8A8 int8 TC PREFILL GEMM (T3c) is on where its probe
/// passed (`kernel_verdict("gemm:q8_0_w8a8_tc")`) — correct (vs a fair W8A8 ref)
/// AND faster than the f32 batched path on-device. Dispatched FIRST for Q8_0
/// prefill when enabled; otherwise the f32 batched matvec runs. Fail-closed;
/// cached. The Q8_0 analog of [`q4k_w8a8_tc_enabled`].
fn q8_0_w8a8_tc_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_GEMM_Q8_0_W8A8_TC) && cuda_active())
}

/// Q6_K prefill GEMM via a one-time Q6_K → Q8_0 re-quant (6→8-bit, near-lossless) +
/// the optimized Q8_0 int8-TC 64x128 GEMM. Q6_K has NO native TC GEMM, so its
/// tensors (ffn_down + attn_v in Q4_K_M) otherwise fall to the slow re-streaming
/// batched matvec — ncu measured that at ~87% of the 4B prefill GPU time. Reuses the
/// Q8_0 TC path, so it is gated on that path being live ([`q8_0_w8a8_tc_enabled`],
/// which checks the gemm:q8_0_w8a8_tc verdict + cuda_active). `RUSTLLAMA_GEMM_Q6K=0`
/// force-disables (falls back to the matvec). Correctness rides on the Q8_0 verdict
/// + the autotune coherence gate (the re-quant is near-lossless).
fn q6_k_via_q8_0_tc_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    // DEFAULT ON where the Q8_0 int8-TC path is live (it reuses that path's verdict +
    // kernel). The Q6_K->(wq int8 + wd f16) repack is cached once and the 64x128
    // fragment-direct Q8_0 kernel runs directly (single launch, like
    // gemm_q4_k_w8a8_tc). Measured on an RTX 3070 Ti (sm_86): 4B Q4_K_M prefill
    // 3529 -> 1609 ms (2.19x) — it replaces the Q6_K re-streaming matvec that ncu
    // found at ~87% of prefill. Near-lossless (6->8-bit): greedy output is BYTE-
    // IDENTICAL to the matvec. `RUSTLLAMA_GEMM_Q6K=0` force-disables (kill switch).
    *EN.get_or_init(|| {
        !matches!(
            std::env::var("RUSTLLAMA_GEMM_Q6K").ok().as_deref(),
            Some("0")
        ) && q8_0_w8a8_tc_enabled()
    })
}

/// **AUTOMATIC** — no env var: within the Q8_0 W8A8 TC GEMM path, use the 64x128
/// FRAGMENT-DIRECT tile (BIT-EXACT vs the 64x64, but ~2x faster — it folds the
/// per-32 scales straight from the wmma accumulator with no `Cs` round-trip, on a
/// lean 2-block-per-SM tile that halves the weight re-read) where BOTH its verdicts
/// pass: correctness (`gemm:q8_0_w8a8_tc_64x128`) AND faster-than-64x64
/// (`gemm:q8_0_w8a8_tc_64x128_faster`). Pushed as the capture-safe override before
/// the batched GEMM; fail-closed to the 64x64 off CUDA or where either verdict is
/// unset (the fragment-TV-map fold is the one thing that can misbehave on an
/// unvalidated arch). Cached.
fn gemm_q8_0_64x128_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        if !cuda_active() {
            return false;
        }
        // Env overrides the verdict (the pre-verdict A/B switch), mirroring the
        // decode-pipeline gate so `RUSTLLAMA_GEMM_64X128=0` forces the 64x64 baseline.
        verdict_gate_all(
            "RUSTLLAMA_GEMM_64X128",
            &[
                rustllama_tuner::VERDICT_GEMM_Q8_0_64X128,
                rustllama_tuner::VERDICT_GEMM_Q8_0_64X128_FASTER,
            ],
        )
    })
}

/// **AUTOMATIC** — no env var: the Q8_0 f32-reuse PREFILL GEMM (bit-exact,
/// LOSSLESS) is on where its probe recorded a pass
/// (`kernel_verdict("gemm:q8_0_f32")`). The lossless Q8_0 analog of
/// [`q4k_gemm_f32_enabled`]: dispatched BELOW the lossy int8-TC Q8_0 GEMM, so it is
/// the fast Q8_0 prefill path whenever the TC GEMM is perf-gated off. Fail-closed;
/// cached (a write-blind kernel bug on an unvalidated arch leaves the verdict unset
/// → the re-streaming batched matvec runs).
fn q8_0_gemm_f32_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_GEMM_Q8_0_F32) && cuda_active())
}

/// **AUTOMATIC** — the Q5_0 twin of [`q8_0_gemm_f32_enabled`]: Q5_0 prefill batches on
/// the register-blocked f32 GEMM where `gemm:q5_0_f32` passed (correct AND faster than
/// the re-streaming batched matvec). Fail-closed; cached.
fn q5_0_gemm_f32_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_GEMM_Q5_0_F32) && cuda_active())
}

/// **AUTOMATIC** — Q5_K prefill batches on the int8 Q5_K GEMM (the Q4_K int8 kernels'
/// Q5_K forms) where `gemm:q5_k_w8a8_tc` passed: correct against the fair W8A8 reference
/// AND faster than the re-streaming batched matvec. Fail-closed; cached.
fn q5k_w8a8_tc_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_GEMM_Q5K_W8A8_TC) && cuda_active())
}

/// **AUTOMATIC** — Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / Q3_K / IQ3_S / Q2_K prefill batches on the raw-block
/// int8 GEMM where `gemm:raw_w8a8_tc` passed: correct against the fair W8A8 reference AND faster
/// than the re-streaming batched matvec. Fail-closed; cached.
fn raw_w8a8_tc_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_GEMM_RAW_W8A8_TC) && cuda_active())
}

/// MoE prefill: every routed expert's gate+up (Q4_K) and down (Q8_0 / Q5_0) in one launch
/// each per layer instead of one per expert — the `gemm:moe_grouped` verdict (correct and
/// faster). `RUSTLLAMA_GEMM_MOE_GROUPED=0|1` overrides it for an A/B.
fn moe_grouped_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        cuda_active()
            && verdict_gate(
                "RUSTLLAMA_GEMM_MOE_GROUPED",
                rustllama_tuner::VERDICT_GEMM_MOE_GROUPED,
            )
    })
}

/// MoE prefill: the grouped expert downs (Q8_0 / Q5_0) on int8 tensor cores (W8A8, lossy)
/// instead of the f32 grouped GEMM — the `gemm:moe_down_w8a8` verdict (correct against
/// int8-round-tripped activations AND faster). `RUSTLLAMA_GEMM_MOE_DOWN_W8A8=0|1` overrides.
fn moe_down_w8a8_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        cuda_active()
            && verdict_gate(
                "RUSTLLAMA_GEMM_MOE_DOWN_W8A8",
                rustllama_tuner::VERDICT_GEMM_MOE_DOWN_W8A8,
            )
    })
}

/// The 512-wide f16-mirror prefill attention on tensor cores — the `attn:rows_f16_wide_tc`
/// verdict (correct and faster than the CUDA-core kernel); `RUSTLLAMA_ATTN_WIDE_TC=0|1`
/// overrides it.
fn attn_wide_tc_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        cuda_active()
            && verdict_gate(
                "RUSTLLAMA_ATTN_WIDE_TC",
                rustllama_tuner::VERDICT_ATTN_WIDE_TC,
            )
    })
}

/// The GQA flash prefill's fp16-accumulate P V (head_dim 128) — the `attn:prefill_pvh`
/// verdict (correct vs the CPU reference AND faster than the f32-accumulate kernel at a long
/// key range); `RUSTLLAMA_ATTN_PVH=0|1` overrides it.
fn attn_pvh_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        cuda_active() && verdict_gate("RUSTLLAMA_ATTN_PVH", rustllama_tuner::VERDICT_ATTN_PVH)
    })
}

/// The hybrid forward's chunked delta rule in prefill — the `hyb:delta_chunked` verdict
/// (matches the per-row kernel to float order and is faster); `RUSTLLAMA_HYB_DELTA_CHUNK=0|1`
/// overrides it.
fn hyb_delta_chunk_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        cuda_active()
            && verdict_gate(
                "RUSTLLAMA_HYB_DELTA_CHUNK",
                rustllama_tuner::VERDICT_HYB_DELTA_CHUNKED,
            )
    })
}

/// The hybrid forward's per-row delta rule in prefill as a state column a thread — the
/// `hyb:delta_col` verdict (matches the multi-warp kernel to float order and is faster);
/// `RUSTLLAMA_HYB_DELTA_COL=0|1` overrides it.
fn hyb_delta_col_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        cuda_active()
            && verdict_gate(
                "RUSTLLAMA_HYB_DELTA_COL",
                rustllama_tuner::VERDICT_HYB_DELTA_COL,
            )
    })
}

/// MoE prefill: sort a layer's rows by expert on the device where every expert launch is
/// grouped — the `moe:dev_sort` verdict (the device sort matched the host's exactly).
/// `RUSTLLAMA_MOE_DEV_SORT=0|1` overrides.
fn moe_dev_sort_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        cuda_active()
            && verdict_gate(
                "RUSTLLAMA_MOE_DEV_SORT",
                rustllama_tuner::VERDICT_MOE_DEV_SORT,
            )
    })
}

/// **AUTOMATIC** — no env var: the Q4_K W4A8 DECODE matvec (int8 activations,
/// LOSSY) is on where its probe passed (`kernel_verdict("matvec:q4_k_w4a8")`),
/// which requires both correctness (vs a fair W8A8 reference) AND beating the
/// bit-exact f32 warp matvec on-device. So when enabled it is the fastest
/// single-row Q4_K DECODE path and is dispatched FIRST; otherwise the bit-exact
/// f32 matvec runs. Fail-closed; cached. The decode twin of
/// [`q4k_w8a8_tc_enabled`].
fn q4k_w4a8_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_MATVEC_Q4K_W4A8) && cuda_active())
}

/// The 4-rows-per-block Q4_K MMVQ decode body is selected where its per-system probe
/// (`matvec:q4_k_rows4`) measured it FASTER than the 2-row default (LOSSLESS — more
/// activation reuse, bit-identical output). Fail-closed to the 2-row default; cached.
fn q4k_rows4_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_MATVEC_Q4K_ROWS4) && cuda_active())
}

/// Single-row Q4_K W4A8 decode matvec via the native CUDA backend (int8
/// activations, lossy — gated by [`q4k_w4a8_enabled`]). Returns false on any
/// miss so the caller falls through to the bit-exact f32 matvec.
fn try_matvec_q4k_w4a8_cuda(
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.matvec_q4k_w4a8(weight_key, w_bytes, x, out, m, k)
}

/// **AUTOMATIC** — no env var: the Q8_0 W8A8 DECODE matvec (int8 activations,
/// LOSSY; T3a) is on where its probe passed (`kernel_verdict("matvec:q8_0_w8a8")`),
/// which requires both correctness (vs a fair W8A8 reference) AND beating the
/// bit-exact f32 warp matvec on-device. So when enabled it is the fastest
/// single-row Q8_0 DECODE path and is dispatched FIRST; otherwise the bit-exact
/// f32 matvec runs. Fail-closed; cached. The Q8_0 analog of [`q4k_w4a8_enabled`].
fn q8_0_w8a8_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_MATVEC_Q8_0_W8A8) && cuda_active())
}

/// Single-row Q8_0 W8A8 decode matvec via the native CUDA backend (int8
/// activations, lossy — gated by [`q8_0_w8a8_enabled`]). Returns false on any
/// miss so the caller falls through to the bit-exact f32 matvec. Mirrors
/// [`try_matvec_q4k_w4a8_cuda`].
fn try_matvec_q8_0_w8a8_cuda(
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.matvec_q8_0_w8a8(weight_key, w_bytes, x, out, m, k)
}

/// T3b — Q4_0 W8A8 int-dot DECODE gate + driver (fail-closed; mirrors
/// [`q8_0_w8a8_enabled`] / [`try_matvec_q8_0_w8a8_cuda`]).
fn q4_0_w8a8_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_MATVEC_Q4_0_W8A8) && cuda_active())
}

fn try_matvec_q4_0_w8a8_cuda(
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.matvec_q4_0_w8a8(weight_key, w_bytes, x, out, m, k)
}

/// T3b — Q5_0 W8A8 int-dot DECODE gate + driver (fail-closed).
fn q5_0_w8a8_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_MATVEC_Q5_0_W8A8) && cuda_active())
}

fn try_matvec_q5_0_w8a8_cuda(
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.matvec_q5_0_w8a8(weight_key, w_bytes, x, out, m, k)
}

/// Batched XMX/DPAS bf16 GEMM via the USM_ATTN SYCL stream: dequantize W→f32
/// and run the `joint_matrix` GEMM (the kernel zero-pads the M/N/K tails, so no
/// dim alignment is required). `false` on any miss — no USM_ATTN context, the
/// device isn't XMX-capable, the dtype isn't dequantizable to f32, or the
/// kernel reports unavailable/exception — so the caller falls straight through
/// to the proven packed/scalar SYCL/CPU ladder with `out` untouched.
fn try_gemm_xmx_batched(
    w: &Tensor,
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        // Skip the f32 weight dequant entirely on a non-XMX device (Iris Xe /
        // OpenCL fallback / non-XMX build) — the probe is cheap, the dequant
        // is not.
        if !sk::xmx_available(&ctx.stream) {
            return false;
        }
        let Some(w_f32) = dtype_dequant_to_f32(w.dtype, as_bytes(w), m * k) else {
            return false; // exotic codebook/ternary/fp4 dtype — no f32 dequant
        };
        matches!(
            sk::gemm_bf16_xmx_f32_host(&ctx.stream, &w_f32, x, out, m, k, n),
            Ok(true)
        )
    })
}

// ============================================================
// Intel NPU compute offload (Phase 5, OpenVINO) — batched f32 GEMM
// ============================================================

/// Min batch (prefill tokens) to route a GEMM to the NPU: the host round-trip +
/// per-shape graph compile only amortize on prefill-size batches, so decode
/// (single-row / tiny `n`) stays on CPU/GPU. Mirrors the `n >= 16` batched gate.
const NPU_GEMM_MIN_BATCH: usize = 16;

/// The process-wide NPU executor (OpenVINO), created once. `None` off NPU
/// hardware / without the bundled OpenVINO runtime → every offload short-
/// circuits. Mirrors [`cuda_cache`] / [`mlx_cache`].
fn npu_executor() -> Option<&'static rustllama_npu::NpuExecutor> {
    static EX: OnceLock<Option<rustllama_npu::NpuExecutor>> = OnceLock::new();
    // `RUSTLLAMA_NPU_ENABLED=0` / `[inference].npu_enabled = false` sidelines the
    // offload too, not only the enumeration.
    EX.get_or_init(|| {
        rustllama_npu::npu_enabled_env()
            .then(rustllama_npu::NpuExecutor::new)
            .flatten()
    })
    .as_ref()
}

/// Set true only for the brief window of [`npu_perf_probe`] while it times the
/// non-NPU dispatch, so the NPU block short-circuits and the probe measures the
/// GPU/CPU path it is racing the NPU against (avoids self-timing).
static NPU_PROBE_SUPPRESS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether the Intel NPU compute-offload path is enabled. **AUTOMATIC** — no env
/// var: it turns on only when BOTH on-device self-checks passed
/// (`tune --validate-kernels`): the NPU MatMul matched the CPU reference
/// (`kernel_verdict("npu:matmul_f32")`) AND the NPU was measured FASTER than the
/// GPU/CPU at a representative prefill GEMM (`kernel_verdict("npu:faster_than_gpu")`,
/// from [`npu_perf_probe`]) — so the NPU auto-enables only where it is both
/// correct and the fastest matrix engine, which subsumes the old hardcoded
/// CUDA-first gate. FAIL-CLOSED: either verdict missing (or no NPU) → `false`.
/// Cached once (process-wide); inert until a `--validate-kernels` pass on real
/// NPU hardware stamps both verdicts.
fn npu_offload_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    static CORRECT: OnceLock<bool> = OnceLock::new();
    if NPU_FORCED.load(std::sync::atomic::Ordering::Relaxed) {
        return *CORRECT
            .get_or_init(|| kernel_verdict("npu:matmul_f32") && npu_executor().is_some());
    }
    *EN.get_or_init(|| {
        kernel_verdict("npu:matmul_f32")
            && kernel_verdict("npu:faster_than_gpu")
            && npu_executor().is_some()
    })
}

/// `model bench --backend npu`: route the prefill GEMMs to the NPU wherever its
/// CORRECTNESS verdict passed, whether or not it measured faster than the GPU/CPU (the
/// speed verdict is what a benchmark of the NPU is there to find out). Still fail-closed
/// on correctness. Set before the first matvec (the gates cache their answer).
static NPU_FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// See [`NPU_FORCED`].
pub fn set_npu_offload_forced(on: bool) {
    NPU_FORCED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The NPU offload as this process will run it, for benchmark / diagnostics output:
/// `(vendor, enabled)` for the NPU whose runtime + device are present, `None` when there
/// is none. "Enabled" applies the same verdict gates as the dispatch.
pub fn npu_offload_status() -> Option<(&'static str, bool)> {
    if npu_executor().is_some() {
        return Some(("intel", npu_offload_enabled()));
    }
    if amd_npu_executor().is_some() {
        return Some(("amd", amd_npu_offload_enabled()));
    }
    None
}

/// The process-wide AMD NPU executor (ONNX Runtime + VitisAI EP), created once.
/// `None` off Ryzen AI hardware / without ORT + the VitisAI EP. Intel and AMD
/// NPUs are mutually exclusive in practice (a host has one), so one is inert.
fn amd_npu_executor() -> Option<&'static rustllama_npu::AmdNpuExecutor> {
    static EX: OnceLock<Option<rustllama_npu::AmdNpuExecutor>> = OnceLock::new();
    EX.get_or_init(|| {
        rustllama_npu::npu_enabled_env()
            .then(rustllama_npu::AmdNpuExecutor::new)
            .flatten()
    })
    .as_ref()
}

/// Whether the AMD Ryzen AI NPU compute-offload path is enabled — the AMD analog
/// of [`npu_offload_enabled`]: correctness (`npu:amd_matmul_f32`) AND measured
/// faster-than-GPU (`npu:amd_faster_than_gpu`) AND an executor present.
/// FAIL-CLOSED; inert until a `--validate-kernels` pass on Ryzen AI hardware.
fn amd_npu_offload_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    static CORRECT: OnceLock<bool> = OnceLock::new();
    if NPU_FORCED.load(std::sync::atomic::Ordering::Relaxed) {
        return *CORRECT
            .get_or_init(|| kernel_verdict("npu:amd_matmul_f32") && amd_npu_executor().is_some());
    }
    *EN.get_or_init(|| {
        kernel_verdict("npu:amd_matmul_f32")
            && kernel_verdict("npu:amd_faster_than_gpu")
            && amd_npu_executor().is_some()
    })
}

/// Shared body of the NPU perf probes: is `matmul` (an NPU `xwt` GEMM) faster
/// than the REAL non-NPU dispatch (CUDA/SYCL/MLX if present, else the CPU matvec)
/// at a representative Q4_K prefill GEMM — the same paths production runs? The
/// `NPU_PROBE_SUPPRESS` flag forces the NPU dispatch blocks off while timing the
/// non-NPU path (avoids self-timing). `None` if the probe can't be set up.
fn npu_perf_probe_inner<F>(matmul: F) -> Option<bool>
where
    F: Fn(&[f32], usize, usize, &[f32], usize) -> Option<Vec<f32>>,
{
    // Representative prefill GEMM: weight [m,k] Q4_K, activation [n,k], out [n,m].
    let (m, k, n) = (2048usize, 2048usize, 64usize);
    let total = m * k;
    let w_f32: Vec<f32> = (0..total)
        .map(|i| (((i as i64).wrapping_mul(2_654_435_761) % 2000) as f32 - 1000.0) * 0.001)
        .collect();
    let x: Vec<f32> = (0..n * k)
        .map(|j| (((j as i64).wrapping_mul(40_503) % 1000) as f32 - 500.0) * 0.002)
        .collect();
    let mut w_bytes = vec![0u8; (total / 256) * 144];
    rustllama_gguf::encode_k::encode_q4_k(&w_f32, &mut w_bytes);
    let shape: Vec<u64> = vec![m as u64, k as u64];
    let w = Tensor {
        device: rustllama_tensor::Device::Cpu,
        dtype: Dtype::Q4_KRaw,
        strides: rustllama_tensor::contiguous_strides(&shape),
        shape,
        storage: rustllama_tensor::Storage::CpuOwned(w_bytes.into()),
        name: "npu-perf-probe".into(),
        // Physical row-major [out=m, in=k].
        dim_order: rustllama_tensor::DimOrder::RowMajor,
    };
    let w_deq = dtype_dequant_to_f32(w.dtype, as_bytes(&w), total)?;
    let mut out = vec![0f32; n * m];

    const REPS: u32 = 8;
    use std::sync::atomic::Ordering;
    use std::time::Instant;
    // Make the GPU matvec blocks eligible (they gate on the layer cutoff), so the
    // non-NPU timing can actually use the GPU rather than silently hitting CPU.
    set_n_gpu_layers(u32::MAX);
    set_current_layer_idx(0);
    // Warm both: compile the NPU graph, upload GPU weights / prime caches.
    let _ = matmul(&x, n, k, &w_deq, m);
    NPU_PROBE_SUPPRESS.store(true, Ordering::Relaxed);
    crate::llama_arch::matvec_tensor_batched_dispatch(&w, &x, &mut out, m, k, n);
    let t0 = Instant::now();
    for _ in 0..REPS {
        crate::llama_arch::matvec_tensor_batched_dispatch(&w, &x, &mut out, m, k, n);
    }
    let t_other = t0.elapsed();
    NPU_PROBE_SUPPRESS.store(false, Ordering::Relaxed);

    let t1 = Instant::now();
    for _ in 0..REPS {
        let _ = matmul(&x, n, k, &w_deq, m);
    }
    let t_npu = t1.elapsed();
    Some(t_npu < t_other)
}

/// On-device perf probe: is the Intel NPU faster than the GPU/CPU at a
/// representative prefill GEMM? `tune --validate-kernels` caches the result as
/// `npu:faster_than_gpu`, which [`npu_offload_enabled`] ANDs with correctness.
/// `None` when there is no Intel NPU. Write-blind: measured on NPU hardware.
pub fn npu_perf_probe() -> Option<bool> {
    let exec = npu_executor()?;
    npu_perf_probe_inner(|x, n, k, w, m| exec.matmul_xwt_f32(x, n, k, w, m))
}

/// AMD analog of [`npu_perf_probe`] — cached as `npu:amd_faster_than_gpu`.
pub fn amd_npu_perf_probe() -> Option<bool> {
    let exec = amd_npu_executor()?;
    npu_perf_probe_inner(|x, n, k, w, m| exec.matmul_xwt_f32(x, n, k, w, m))
}

/// Bounded host-side cache of dequantized f32 weights for the NPU offload, keyed
/// by the weight's GGUF host pointer (weights are static for the model's life),
/// so repeated prefills skip re-dequantizing the same weight. LRU-evicted under
/// a fixed byte cap — the whole model in f32 would be gigabytes, so this retains
/// only the hottest weights. (`rustllama-models` doesn't depend on
/// `rustllama-runtime`, so the cap is a fixed constant rather than a free-RAM
/// fraction.)
struct NpuDequantCache {
    map: HashMap<usize, (std::sync::Arc<Vec<f32>>, u64)>,
    bytes: usize,
    cap_bytes: usize,
    clock: u64,
}

impl NpuDequantCache {
    fn get(&mut self, ptr: usize) -> Option<std::sync::Arc<Vec<f32>>> {
        self.clock += 1;
        let c = self.clock;
        self.map.get_mut(&ptr).map(|e| {
            e.1 = c;
            e.0.clone()
        })
    }

    fn insert(&mut self, ptr: usize, w: std::sync::Arc<Vec<f32>>) {
        let wb = w.len() * std::mem::size_of::<f32>();
        if wb > self.cap_bytes {
            return; // one weight bigger than the whole cap → don't thrash.
        }
        if let Some(old) = self.map.remove(&ptr) {
            self.bytes = self
                .bytes
                .saturating_sub(old.0.len() * std::mem::size_of::<f32>());
        }
        while self.bytes + wb > self.cap_bytes {
            let Some(victim) = self.map.iter().min_by_key(|(_, e)| e.1).map(|(&k, _)| k) else {
                break;
            };
            if let Some(old) = self.map.remove(&victim) {
                self.bytes = self
                    .bytes
                    .saturating_sub(old.0.len() * std::mem::size_of::<f32>());
            }
        }
        self.clock += 1;
        self.bytes += wb;
        self.map.insert(ptr, (w, self.clock));
    }
}

fn npu_dequant_cache() -> &'static Mutex<NpuDequantCache> {
    static C: OnceLock<Mutex<NpuDequantCache>> = OnceLock::new();
    C.get_or_init(|| {
        Mutex::new(NpuDequantCache {
            map: HashMap::new(),
            bytes: 0,
            // 1 GiB of hot dequantized weights — bounded, never the whole model.
            cap_bytes: 1024 * 1024 * 1024,
            clock: 0,
        })
    })
}

/// Batched NPU GEMM `out[n,m] = x[n,k]·w[m,k]ᵀ`: dequantize `W`→f32 and run it on
/// the NPU via OpenVINO. The exact analog of [`try_gemm_xmx_batched`] (dequant →
/// matrix-engine GEMM, verdict-gated). `false` on any miss — offload disabled,
/// too-small batch, un-dequantizable dtype, or an FFI error — so the caller
/// falls straight through to the proven CPU/GPU ladder with `out` untouched.
fn try_npu_gemm_f32(w: &Tensor, x: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) -> bool {
    if !npu_offload_enabled()
        || n < NPU_GEMM_MIN_BATCH
        || m == 0
        || k == 0
        || x.len() != n * k
        || out.len() != n * m
    {
        return false;
    }
    let Some(exec) = npu_executor() else {
        return false;
    };
    let Some(w_f32) = npu_dequant_weight(w, m * k) else {
        return false;
    };
    let Some(res) = exec.matmul_xwt_f32(x, n, k, &w_f32, m) else {
        return false;
    };
    if res.len() != out.len() {
        return false;
    }
    out.copy_from_slice(&res);
    true
}

/// Dequantize `W`→f32 (`total` elems), reusing a cached dequant for a hot weight
/// (the weight host pointer is a stable key — weights are mmap'd once). `None`
/// for exotic codebook/ternary dtypes. Shared by the Intel + AMD NPU offloads.
fn npu_dequant_weight(w: &Tensor, total: usize) -> Option<std::sync::Arc<Vec<f32>>> {
    let ptr = as_bytes(w).as_ptr() as usize;
    if let Some(cached) = npu_dequant_cache().lock().ok().and_then(|mut c| c.get(ptr)) {
        return Some(cached);
    }
    let deq = dtype_dequant_to_f32(w.dtype, as_bytes(w), total)?;
    let arc = std::sync::Arc::new(deq);
    if let Ok(mut c) = npu_dequant_cache().lock() {
        c.insert(ptr, arc.clone());
    }
    Some(arc)
}

/// AMD Ryzen AI NPU GEMM `out[n,m] = x[n,k]·w[m,k]ᵀ` via ONNX Runtime + VitisAI.
/// The AMD analog of [`try_npu_gemm_f32`] (dequant → whole-graph GEMM, verdict-
/// gated). `false` on any miss → caller falls through to the CPU/GPU ladder.
fn try_amd_npu_gemm_f32(
    w: &Tensor,
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    if !amd_npu_offload_enabled()
        || n < NPU_GEMM_MIN_BATCH
        || m == 0
        || k == 0
        || x.len() != n * k
        || out.len() != n * m
    {
        return false;
    }
    let Some(exec) = amd_npu_executor() else {
        return false;
    };
    let Some(w_f32) = npu_dequant_weight(w, m * k) else {
        return false;
    };
    let Some(res) = exec.matmul_xwt_f32(x, n, k, &w_f32, m) else {
        return false;
    };
    if res.len() != out.len() {
        return false;
    }
    out.copy_from_slice(&res);
    true
}

// ============================================================
// Native MLX packed-matvec dispatch (Apple Metal backend)
// ============================================================
//
// The Apple-Metal analogue of the CUDA packed-matvec dispatch above and
// the SYCL USM ladder below — the 4th device tier (beside SYCL, CUDA and
// CPU). When a Metal GPU is present the packed-matvec dispatch points route
// the supported kinds here, mirroring the CUDA precedence (and mutually
// exclusive with it in practice — a host has Metal xor CUDA/SYCL GPUs).
// Everything is INERT off Apple Silicon: `mk::device_count()` returns 0 →
// [`mlx_cache`] is `None` (never constructed) and every MLX attempt short-
// circuits to `false`, so the proven SYCL/CUDA/CPU path is bit-for-bit
// unchanged on Windows/Linux/Intel-mac hosts.
//
// APPLE UNIFIED MEMORY: unlike CUDA's separate device memory, Apple's GPU
// shares one physical pool with the CPU, so the cache's "upload" is a cheap
// StorageModeShared memcpy. The cache keeps CUDA's shape (upload once,
// keyed by the GGUF host pointer) so this dispatch stays backend-agnostic;
// Phase 1 may collapse it to a zero-copy MTLBuffer wrap of the weight bytes.

/// Whether the native MLX (Apple Metal) packed-matvec backend is active:
/// a usable Metal GPU exists (and the env off-switch isn't set). No per-
/// thread opt-in — the cache is process-wide and thread-agnostic. Mirror of
/// [`cuda_active`]; inert (false, cached) off Apple Silicon, so no engine
/// wiring is needed and the SYCL/CUDA/CPU path is untouched there.
#[inline]
pub fn mlx_active() -> bool {
    mlx_cache().is_some()
}

/// Whether a native MLX compute device is available for dispatch.
/// Public mirror of [`mlx_active`] for operator-facing reporting.
pub fn mlx_available() -> bool {
    mlx_cache().is_some()
}

/// The process-wide device-resident MLX matvec cache. Lazily created once:
/// `Some` only when a Metal GPU is visible, the env off-switch
/// (`RUSTLLAMA_MLX_DISPATCH=0`) isn't set, and a stream + budget could be
/// established; `None` (cached) otherwise. Budget = 85% of device 0's total
/// (unified) memory, matching the CUDA/SYCL VRAM-fit reserve. Phase 0:
/// `mk::device_count()` is 0 everywhere (the stub), so this always caches
/// `None` off Apple Silicon.
fn mlx_cache() -> Option<&'static Mutex<mk::MlxMatvecCache>> {
    static CACHE: OnceLock<Option<Mutex<mk::MlxMatvecCache>>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            // Env off-switch for A/B (mirrors RUSTLLAMA_CUDA_DISPATCH).
            if std::env::var("RUSTLLAMA_MLX_DISPATCH")
                .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
                .unwrap_or(false)
            {
                return None;
            }
            if mk::device_count() == 0 {
                return None;
            }
            let budget = mk::device_info(0)
                .map(|i| ((i.total_mem_bytes as f64) * 0.85) as usize)
                .unwrap_or(0);
            if budget == 0 {
                return None;
            }
            let cache = mk::MlxMatvecCache::new(0, budget)?;
            mk::set_fast_mask(mlx_fast_mask());
            mk::set_host_mapping_resolver(mlx_host_mapping);
            Some(Mutex::new(cache))
        })
        .as_ref()
}

/// The GGUF mapping a weight's bytes lie in, for the Metal cache's NO-COPY weights: a
/// zero-copy (borrowed) tensor is bound in place, through a no-copy buffer over its
/// file's pages (`MlxMatvecCache::wrap_weight`), instead of being copied into a buffer of
/// its own — on unified memory that copy was a second copy of the model beside the
/// mapping. `RUSTLLAMA_MLX_NOCOPY=0` copies again.
fn mlx_host_mapping(ptr: *const u8, len: usize) -> Option<mk::HostMapping> {
    let m = rustllama_gguf::mapping_containing(ptr, len)?;
    let bytes: &[u8] = (*m).as_ref();
    Some(mk::HostMapping {
        base: bytes.as_ptr(),
        len: bytes.len(),
        owner: Box::new(m),
    })
}

/// Which of the fast Metal kernels (`mlx/rsl_mlx_fast.metal`: the MMVQ-layout decode
/// matvecs and the `simdgroup_float8x8` prefill GEMMs of Q4_K / Q6_K / Q8_0 / Q4_0 / Q5_0 /
/// Q5_1 / Q4_1 / IQ4_NL) the
/// forward pass runs: per format and kernel, its on-device verdict
/// (`matvec:mlx_fast:<fmt>` / `gemm:mlx_simd:<fmt>`, `doctor --metal-parity` /
/// `tune --validate-kernels`: matched the CPU reference AND measured faster than the base
/// kernel; fail-closed). `RUSTLLAMA_MLX_FAST=0|1` turns every one off / on (on still only
/// where its pipeline built).
fn mlx_fast_mask() -> u32 {
    let force = match std::env::var("RUSTLLAMA_MLX_FAST").ok().as_deref() {
        Some("0") => Some(false),
        Some("1") => Some(true),
        _ => None,
    };
    let mut mask = 0u32;
    for (i, (name, _)) in mk::FAST_FORMATS.iter().enumerate() {
        if force.unwrap_or_else(|| kernel_verdict(&format!("matvec:mlx_fast:{name}"))) {
            mask |= mk::fast_decode_bit(i);
        }
        if force.unwrap_or_else(|| kernel_verdict(&format!("gemm:mlx_simd:{name}"))) {
            mask |= mk::fast_gemm_bit(i);
        }
    }
    mask
}

/// Single-row packed matvec via the native MLX backend. Returns `false` on
/// any miss (no device, over budget, kernel failure) so the caller falls
/// through to the SYCL/CPU ladder; leaves `out` untouched on failure.
/// Mirror of [`try_matvec_packed_cuda`].
fn try_matvec_packed_mlx(
    kind: PackedKind,
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let Some(cache) = mlx_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.matvec_packed(kind, weight_key, w_bytes, x, out, m, k)
}

/// Fused gate+up matvec via the native MLX backend. Mirror of
/// [`try_matvec_gate_up_fused_cuda`]; returns false on any miss (incl. a `kind`
/// without a fused kernel, which the cache rejects internally).
#[allow(clippy::too_many_arguments)]
fn try_matvec_gate_up_fused_mlx(
    kind: PackedKind,
    g_key: usize,
    g_bytes: &[u8],
    u_key: usize,
    u_bytes: &[u8],
    x: &[f32],
    gate_out: &mut [f32],
    up_out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let Some(cache) = mlx_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.matvec_gate_up_fused(
        kind, g_key, g_bytes, u_key, u_bytes, x, gate_out, up_out, m, k,
    )
}

/// Batched (`n`-row) packed matvec via the native MLX backend. Mirror of
/// [`try_matvec_packed_cuda_batched`].
#[allow(clippy::too_many_arguments)]
fn try_matvec_packed_mlx_batched(
    kind: PackedKind,
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(cache) = mlx_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.matvec_packed_batched(kind, weight_key, w_bytes, x, out, m, k, n)
}

// ============================================================
// Phase 4: multi-GPU device-assignment plan + per-device caches
// ============================================================
//
// Everything here is INERT unless a `MultiGpuPlan` is installed on the current
// generate thread — which only happens when the engine's heat planner runs
// (>1 usable GPU or a heat-placement opt-in, AFTER a tune measured per-device
// perf). With no plan installed (the default, and the single-GPU/CPU box) the
// dispatch path is byte-identical to before this section existed: the gate is a
// single `multi_gpu_plan_active()` TLS bool read that returns `false`.

/// Which compute backend a weight is routed to under a multi-GPU plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuBackend {
    /// Intel SYCL device (the single active per-thread USM stream).
    Sycl,
    /// NVIDIA CUDA device, addressed by 0-based `device_index`.
    Cuda,
    /// Apple Metal / MLX device, addressed by 0-based `device_index`. The
    /// 4th GPU tier; Apple Silicon is single-GPU + unified-memory in
    /// practice, so the multi-device (`device_index != 0`) cross-GPU
    /// routing the CUDA path has is never exercised for Metal — the
    /// single-device `mlx_active()` dispatch below covers it.
    Metal,
}

/// A single GPU target: backend + 0-based device index within that backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceTarget {
    pub backend: GpuBackend,
    pub device_index: u32,
}

/// Phase 5's output, consumed on the Phase 4 dispatch hot path: a per-tensor
/// device-assignment table. A weight NOT present in the plan (`device_for`
/// returns `None`) lives on the CPU tier; a weight present routes to the named
/// GPU device.
///
/// The plan is AUTHORITATIVE when installed: it SUBSUMES both the flat
/// `n_gpu_layers` layer cutoff and the MoE experts→CPU class split (the engine
/// sets `n_gpu_layers = total` when installing a plan so the cutoff never also
/// forces CPU). It is only installed by the engine's heat planner AFTER a tune
/// has measured per-device perf (see `rustllama_engine::multi_gpu`). With no
/// plan installed (the default, and the single-GPU/CPU common case) the
/// dispatch path is byte-identical to before this type existed.
#[derive(Debug, Clone, Default)]
pub struct MultiGpuPlan {
    /// Exact GGUF tensor name → GPU device. An absent name ⇒ CPU tier.
    by_name: HashMap<String, DeviceTarget>,
    /// The GPU that runs attention (and therefore holds the KV cache).
    /// Informational for the engine; `None` when attention is on CPU.
    attn_device: Option<DeviceTarget>,
    /// PP (pipeline): per-LAYER device — `by_layer[L]` = the device running
    /// transformer layer `L`. Empty for a pure per-tensor heat plan. A stage-based
    /// pipeline plan fills this (contiguous layer ranges per device) AND `by_name`
    /// (so the matvec dispatch still routes per tensor); the forward loop reads
    /// `layer_device()` to find stage boundaries for the P2P activation handoff.
    by_layer: Vec<DeviceTarget>,
}

impl MultiGpuPlan {
    pub fn new(by_name: HashMap<String, DeviceTarget>, attn_device: Option<DeviceTarget>) -> Self {
        Self {
            by_name,
            attn_device,
            by_layer: Vec::new(),
        }
    }
    /// Attach a per-layer device map (PP stage plan). Builder-style.
    pub fn with_by_layer(mut self, by_layer: Vec<DeviceTarget>) -> Self {
        self.by_layer = by_layer;
        self
    }
    /// The GPU a weight is assigned to, or `None` for the CPU tier. Per-tensor
    /// (`by_name`) first; falls back to the per-layer map (`by_layer[layer_idx]`)
    /// so a stage plan routes a layer's tensors even if not individually named.
    #[inline]
    pub fn device_for(&self, tensor_name: &str, layer_idx: u32) -> Option<DeviceTarget> {
        self.by_name
            .get(tensor_name)
            .copied()
            .or_else(|| self.by_layer.get(layer_idx as usize).copied())
    }
    /// PP: the device running transformer layer `layer_idx`, or `None` when there
    /// is no per-layer map (pure per-tensor plan) or the index is out of range.
    #[inline]
    pub fn layer_device(&self, layer_idx: usize) -> Option<DeviceTarget> {
        self.by_layer.get(layer_idx).copied()
    }
    /// Whether this is a stage-based pipeline plan (has a per-layer map).
    pub fn is_pipeline(&self) -> bool {
        !self.by_layer.is_empty()
    }
    /// The device running attention (KV-cache-resident GPU), if any.
    pub fn attn_device(&self) -> Option<DeviceTarget> {
        self.attn_device
    }
    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty() && self.by_layer.is_empty()
    }
    /// Number of distinct GPU devices this plan routes weights to. `<= 1`
    /// means no cross-GPU routing is needed (single active device handles
    /// every GPU-assigned tensor).
    pub fn distinct_gpu_count(&self) -> usize {
        let mut set: std::collections::HashSet<DeviceTarget> = std::collections::HashSet::new();
        for t in self.by_name.values() {
            set.insert(*t);
        }
        for t in &self.by_layer {
            set.insert(*t);
        }
        set.len()
    }
}

/// Process-global installed multi-GPU plan. Unlike the per-call TLS knobs
/// (`N_GPU_LAYERS`, `CPU_FORCE_PATTERNS`), a plan is a whole-SYSTEM property
/// installed ONCE at model load by the engine's heat planner, so a single
/// global (visible to every tokio blocking-pool generate thread) is the right
/// shape and avoids re-pushing per call. `RwLock::new(None)` is const, so no
/// lazy init.
static MULTI_GPU_PLAN: std::sync::RwLock<Option<std::sync::Arc<MultiGpuPlan>>> =
    std::sync::RwLock::new(None);

/// Cheap hot-path gate, kept in lockstep with `MULTI_GPU_PLAN`. The dispatch
/// path reads THIS first; a single relaxed-acquire atomic load returning
/// `false` (the default, and the single-GPU/CPU box) means the dispatcher never
/// touches the lock and runs exactly today's code.
static MULTI_GPU_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// PP-2 hot-path gate: a multi-device PIPELINE plan is installed (a per-layer
/// stage map spanning ≥2 distinct GPUs). When set, the single-device-0 resident
/// decode fast paths (the whole-step / whole-layer CUDA graphs, the resident
/// attention block, the resident DeltaNet step, the TP column-split) self-disable
/// so every layer's matvecs route to THAT layer's own device through the
/// per-matvec cross-device dispatch — those fast paths assume all layers live on
/// device 0 and keep cross-token / cross-layer state there, so they would compute
/// a split-off stage's layers on the wrong GPU. Kept in lockstep with
/// `MULTI_GPU_PLAN`. `false` for the default / single-GPU / per-tensor-heat-plan
/// case ⇒ byte-identical to the pre-PP-2 path (one relaxed atomic load).
static PIPELINE_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Install (or clear) the multi-GPU device-assignment plan process-wide.
/// Called by the engine at model load: `Some(plan)` after the heat planner
/// produces one; `None` on every VRAM-fit / tune-measurement load, which also
/// CLEARS any stale plan from a previously-loaded model. Idempotent + safe to
/// call from any thread.
pub fn set_multi_gpu_plan(plan: Option<std::sync::Arc<MultiGpuPlan>>) {
    let active = plan.is_some();
    // PP-2: only a genuine multi-device stage plan (a pipeline per-layer map AND
    // ≥2 distinct GPUs) flips the pipeline gate. A per-tensor heat plan, a
    // single-GPU plan, or `None` leaves it `false`, so those paths keep every
    // resident fast path and stay byte-identical. Computed before `plan` moves
    // into the slot.
    let pipeline = plan
        .as_ref()
        .map(|p| p.is_pipeline() && p.distinct_gpu_count() >= 2)
        .unwrap_or(false);
    let spans = plan
        .as_ref()
        .map(|p| p.distinct_gpu_count() >= 2)
        .unwrap_or(false);
    if let Ok(mut slot) = MULTI_GPU_PLAN.write() {
        *slot = plan;
    }
    MULTI_GPU_ACTIVE.store(active, std::sync::atomic::Ordering::Release);
    PIPELINE_ACTIVE.store(pipeline, std::sync::atomic::Ordering::Release);
    MULTI_GPU_SPANS.store(spans, std::sync::atomic::Ordering::Release);
}

static MULTI_GPU_SPANS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Does the installed plan put tensors on MORE THAN ONE device? `false` with no plan
/// and for a plan whose every entry names the same device — which is what the
/// automatic heat planner installs on a single-GPU box. Whole-model single-device
/// fast paths (the whole-decode-step graph) must ask THIS, not
/// [`multi_gpu_plan_active`]: gating them on "a plan exists" silently dropped a
/// one-GPU model to the per-layer decode path whenever placement was left on AUTO
/// with no cached winner (154 -> 113 tok/s on an RTX 3070 Ti) — including inside
/// every tuner stage that measures decode before the placement stage has run.
#[inline]
pub fn multi_gpu_plan_spans_devices() -> bool {
    MULTI_GPU_SPANS.load(std::sync::atomic::Ordering::Acquire)
}

/// Is a multi-GPU plan installed? Hot-path gate — one atomic load. `false`
/// (default) ⇒ the dispatcher short-circuits to the historical path.
#[inline]
pub fn multi_gpu_plan_active() -> bool {
    MULTI_GPU_ACTIVE.load(std::sync::atomic::Ordering::Acquire)
}

/// PP-2: is a multi-device PIPELINE plan active? One relaxed-acquire atomic load.
/// `true` ⇒ the single-device-0 resident decode fast paths self-disable so each
/// layer runs on its assigned device via the per-matvec cross-device routing.
/// `false` (default / single-GPU / per-tensor plan) ⇒ the historical path.
#[inline]
pub fn pipeline_active() -> bool {
    PIPELINE_ACTIVE.load(std::sync::atomic::Ordering::Acquire)
}

/// PP-2b — the CUDA device index running pipeline-stage layer `layer_idx`, or
/// `None` when no multi-device pipeline plan is active OR this layer's stage isn't
/// a CUDA device (the pipeline stage split is CUDA today). The decode forward reads
/// this to run a stage's device-resident attention block on THAT GPU and to detect
/// stage boundaries (device change ⇒ host round-trip of `hidden`). `None` ⇒ the
/// single-device / host path (default-device residency), byte-identical on 1 GPU.
pub fn pipeline_layer_cuda_device(layer_idx: usize) -> Option<u32> {
    if !pipeline_active() {
        return None;
    }
    match multi_gpu_plan()?.layer_device(layer_idx) {
        Some(t) if t.backend == GpuBackend::Cuda => Some(t.device_index),
        _ => None,
    }
}

/// The pipeline stage holding `layer_idx` on CUDA `device`, as `(index of the layer
/// within the stage, stage length)` — the run of consecutive layers on that device,
/// which is how the decode step graph splits a pipeline (`step_stages` in
/// `llama_arch.rs`) and so how it numbers that GPU's K/V mirrors. A prefill block
/// writing those mirrors must use the same numbering: under the model-wide one the
/// mirror shape changed between every prefill and the next decode, which threw the
/// mirrors away and re-seeded and re-captured the whole stage per request (~26 ms
/// on Qwen1.5-MoE). `(layer_idx, n_layers)` off a pipeline.
fn pipeline_stage_local(layer_idx: usize, n_layers: usize, device: u32) -> (usize, usize) {
    let Some(plan) = multi_gpu_plan().filter(|_| pipeline_active()) else {
        return (layer_idx, n_layers);
    };
    let on = |j: usize| {
        matches!(plan.layer_device(j),
            Some(t) if t.backend == GpuBackend::Cuda && t.device_index == device)
    };
    if !on(layer_idx) {
        return (layer_idx, n_layers);
    }
    let mut start = layer_idx;
    while start > 0 && on(start - 1) {
        start -= 1;
    }
    let mut end = layer_idx + 1;
    while end < n_layers && on(end) {
        end += 1;
    }
    (layer_idx - start, end - start)
}

/// Under a multi-GPU plan, the CUDA device `tensor_name` (in the current layer) is
/// assigned to: `Some(Some(d))` a CUDA device, `Some(None)` a non-CUDA GPU (SYCL),
/// `None` no plan or no GPU assignment (the CPU tier is `tensor_forced_to_cpu`'s).
fn plan_cuda_device(tensor_name: &str) -> Option<Option<u32>> {
    if !multi_gpu_plan_active() {
        return None;
    }
    let t = multi_gpu_plan()?.device_for(tensor_name, current_layer_idx())?;
    Some((t.backend == GpuBackend::Cuda).then_some(t.device_index))
}

/// Whether a multi-GPU plan puts `tensor_name` on a device other than the default
/// CUDA device. Such a weight must never fall through to the default device's cache:
/// that uploads it to the wrong GPU — under a pipeline, the first stage's GPU
/// collected every later-stage weight whose own-device attempt missed and ran out of
/// memory. A miss on its own device falls back to the SYCL/CPU ladder instead.
fn plan_routes_off_default(tensor_name: &str) -> bool {
    matches!(plan_cuda_device(tensor_name), Some(d) if d != Some(CUDA_DEFAULT_DEVICE))
}

/// Snapshot the installed plan (cheap `Arc` clone) for the dispatch branch.
/// Returns `None` (without taking the lock) in the common no-plan case.
#[inline]
fn multi_gpu_plan() -> Option<std::sync::Arc<MultiGpuPlan>> {
    if !multi_gpu_plan_active() {
        return None;
    }
    MULTI_GPU_PLAN.read().ok().and_then(|g| g.clone())
}

/// TP-5 — resolved multi-GPU mode code from `RUSTLLAMA_MULTI_GPU`. The CLI promotes
/// `[inference].multi_gpu` into this env var at startup (env winning, the same
/// pattern as `disabled_gpus` / `cpu_enabled`), so this one read covers both the
/// config key and the env override. 0 = unset/auto, 1 = off, 2 = pipeline, 3 =
/// tensor, 4 = context (CP: split the KV along POSITION), 5 = expert (EP: split the
/// MoE experts across devices).
fn multi_gpu_mode_code() -> u8 {
    match std::env::var("RUSTLLAMA_MULTI_GPU") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "off" => 1,
            "pp" => 2,
            "tp" => 3,
            "cp" => 4,
            "ep" => 5,
            _ => 0,
        },
        Err(_) => 0,
    }
}

/// TP-5 — is PIPELINE mode selected (config or env)? Read by the heat planner to
/// choose the stage-split path. (Replaces the planner's inline env read.)
pub fn multi_gpu_mode_is_pipeline() -> bool {
    multi_gpu_mode_code() == 2
}

/// Is the multi-GPU mode left on AUTO (neither config nor env, nor a tuner winner, names
/// one)? The MoE expert placement then spreads a model larger than one GPU over every
/// usable GPU as a pipeline split.
pub fn multi_gpu_mode_is_auto() -> bool {
    multi_gpu_mode_code() == 0
}

/// CP — is CONTEXT-parallel mode selected (config or env)? Read by the serve
/// placement path to install the position-split plan, and by the ctx-cap +
/// decode forward. Context parallelism replicates the weights on every device and
/// splits the KV cache along POSITION (device d holds a contiguous block of
/// sequence positions), combining the per-device attention partials with the exact
/// online-softmax merge (the split/combine kernel pair). It trades weight memory
/// (replicated) for a per-GPU KV footprint of ctx/N — the right axis for a context
/// LONGER than one GPU can hold, orthogonal to (and composable with) pipeline.
pub fn multi_gpu_mode_is_context() -> bool {
    multi_gpu_mode_code() == 4
}

/// EP — is EXPERT-parallel mode selected (config or env)? Read by the MoE forward to
/// dispatch each token's routed experts to the device that owns them (expert `e` →
/// device `e / ceil(n_experts/N)`), running a per-device grouped FFN over the
/// resident subset and summing the partials. The promoted experts are managed
/// memory, so consistent per-device access settles them across the GPUs — splitting
/// the expert weight memory the way PP splits layers. Inert off CUDA / <2 GPUs / on
/// a dense (non-MoE) model.
pub fn multi_gpu_mode_is_expert() -> bool {
    multi_gpu_mode_code() == 5
}

/// TP-5 — are the TENSOR-parallel dispatch arms (column/row-parallel matvec)
/// allowed? True unless the mode is explicitly `off` (1), `pp` (2), or `cp` (4) —
/// pipeline + context parallelism each own the attention/placement path, and `off`
/// disables all cross-GPU work. Default (auto/tensor) ⇒ true, preserving the
/// auto-on-when-usable behavior. Cheap (env check + one atomic); the `tp_*_usable()`
/// gates still require ≥2 GPUs, so this is inert on a single-GPU box.
pub fn multi_gpu_tp_allowed() -> bool {
    !matches!(multi_gpu_mode_code(), 1 | 2 | 4 | 5)
}

/// The default CUDA device index the single-device dispatch path uses (0).
/// The proven `cuda_cache()` above is pinned to it and is left untouched; the
/// per-device map below only ever constructs caches for OTHER indices, so the
/// working single-GPU CUDA path stays byte-identical.
const CUDA_DEFAULT_DEVICE: u32 = 0;

/// The non-default devices' caches [`cuda_cache_for`] has built (or failed to).
static CUDA_CACHE_MAP: OnceLock<Mutex<HashMap<u32, Option<&'static Mutex<ck::CudaMatvecCache>>>>> =
    OnceLock::new();

/// Every CUDA device cache that exists already — none is created here.
fn cuda_caches_built() -> Vec<&'static Mutex<ck::CudaMatvecCache>> {
    let mut v: Vec<&'static Mutex<ck::CudaMatvecCache>> = cuda_cache().into_iter().collect();
    if let Some(m) = CUDA_CACHE_MAP.get() {
        if let Ok(g) = m.lock() {
            v.extend(g.values().flatten().copied());
        }
    }
    v
}

/// LAZY HOST K/V (`RUSTLLAMA_HOST_KV_LAZY=0` turns it off). The CUDA decode step graph
/// and device-resident prefill block leave a token's K/V rows in the device mirror they
/// attend over instead of draining every row into the host K/V cache: the host copy
/// is brought up to date only when something reads it there (a host-path layer, a
/// prefix snapshot, another cache taking the mirror). A host slab page nothing writes
/// is never made resident, so a sequence served from the GPU keeps its K/V in VRAM
/// only, as llama.cpp does. Only where the host slab's element type is the mirror's
/// (f16 with the f16 mirror, f32 with the f32 one): the late copy is then the bytes the
/// drain would have written, so nothing changes but when they are written.
pub fn host_kv_lazy_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("RUSTLLAMA_HOST_KV_LAZY").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        )
    })
}

/// Bring down every row the CUDA K/V mirrors hold that the host slabs `idents` (each
/// layer's K slab base address) lack. `false` if a write-back failed (logged there).
pub fn cuda_kv_lazy_sync(idents: &[usize]) -> bool {
    let mut ok = true;
    for c in cuda_caches_built() {
        if let Ok(mut g) = c.lock() {
            // A pending truncation or K/V epoch change is applied first, as before any block.
            cuda_sync_attn_kv(&mut g);
            ok &= g.lazy_sync_idents(idents);
        }
    }
    ok
}

/// The host slabs `idents` are being replaced or freed by their owner: drop what the
/// CUDA mirrors hold for them and unbind their slots (nothing is written back).
pub fn cuda_kv_lazy_forget(idents: &[usize]) {
    for c in cuda_caches_built() {
        if let Ok(mut g) = c.lock() {
            g.lazy_forget_idents(idents);
        }
    }
}

/// The owner of the host slabs `idents` kept only its first `len` positions.
pub fn cuda_kv_lazy_truncate(idents: &[usize], len: usize) {
    for c in cuda_caches_built() {
        if let Ok(mut g) = c.lock() {
            g.lazy_truncate_idents(idents, len);
        }
    }
}

/// Per-device CUDA matvec cache, honoring `RUSTLLAMA_DISABLED_GPUS`. Device 0
/// delegates to the proven process-wide `cuda_cache()` (unchanged). Other
/// device indices get a lazily-built, process-lifetime cache stored in a leaked
/// `&'static Mutex<…>` (one per device, exactly like the `OnceLock` the default
/// path uses). Returns `None` for a missing/disabled device or on alloc
/// failure, so the caller falls through to the existing ladder.
///
/// SCAFFOLD NOTE: this is the Phase 4 "per-device resident weight cache"
/// generalization. It is exercised only when a `MultiGpuPlan` routes a weight
/// to a NON-default CUDA device (i.e. >1 usable NVIDIA GPU + an installed
/// plan), which cannot occur on the single-iGPU validation box — so this
/// multi-device path is UNVALIDATED and gated off by plan-absence in the
/// common case. The single-device CUDA path (`cuda_cache()`) is untouched.
fn cuda_cache_for(device_index: u32) -> Option<&'static Mutex<ck::CudaMatvecCache>> {
    if device_index == CUDA_DEFAULT_DEVICE {
        return cuda_cache();
    }
    if cuda_device_disabled(device_index) {
        return None;
    }
    let map = CUDA_CACHE_MAP.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = map.lock().ok()?;
    if let Some(slot) = g.get(&device_index) {
        return *slot;
    }
    let built = build_cuda_cache(device_index);
    g.insert(device_index, built);
    built
}

/// Build a leaked, process-lifetime CUDA cache for `device_index`. Mirrors the
/// budget policy of the default `cuda_cache()` (85% of that device's total
/// memory) and the same env off-switch. `None` when the index is out of range,
/// `RUSTLLAMA_CUDA_DISPATCH=0`, or the stream/alloc fails.
fn build_cuda_cache(device_index: u32) -> Option<&'static Mutex<ck::CudaMatvecCache>> {
    if std::env::var("RUSTLLAMA_CUDA_DISPATCH")
        .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
        .unwrap_or(false)
    {
        return None;
    }
    if device_index >= ck::device_count() {
        return None;
    }
    let budget = ck::device_info(device_index)
        .map(|i| ((i.total_mem_bytes as f64) * 0.85) as usize)
        .unwrap_or(0);
    if budget == 0 {
        return None;
    }
    push_gen_w8a8_mask();
    let cache = ck::CudaMatvecCache::new(device_index, budget)?;
    // Leak once (process-lifetime), exactly like the default path's OnceLock —
    // one cache per physical device, reclaimed at process exit.
    Some(&*Box::leak(Box::new(Mutex::new(cache))))
}

/// `RUSTLLAMA_DISABLED_GPUS` parsed to a set of UNIFIED GPU indices. Inlined
/// (rather than depending on `rustllama-runtime`, which `rustllama-models` does
/// not) to mirror the identical parse already in
/// [`first_enabled_sycl_device_index`].
fn disabled_gpus_env() -> std::collections::HashSet<u32> {
    std::env::var("RUSTLLAMA_DISABLED_GPUS")
        .ok()
        .map(|s| {
            s.split(|c: char| c == ',' || c.is_whitespace())
                .filter_map(|t| t.trim().parse::<u32>().ok())
                .collect()
        })
        .unwrap_or_default()
}

/// Count of distinct PHYSICAL SYCL GPUs (deduped by name, as
/// [`first_enabled_sycl_device_index`] does). The unified enumeration lists
/// these first, so a CUDA device's unified index = this count + its CUDA index.
fn distinct_sycl_gpu_count() -> u32 {
    let n = sk::device_count().unwrap_or(0);
    let mut names: std::collections::HashSet<String> = std::collections::HashSet::new();
    for i in 0..n {
        if let Ok(info) = sk::device_info(i) {
            names.insert(info.name);
        }
    }
    names.len() as u32
}

/// Whether a CUDA device's UNIFIED GPU index is in `RUSTLLAMA_DISABLED_GPUS`.
/// Best-effort defense-in-depth (the engine planner is the authority and never
/// routes to a disabled device): on any probe ambiguity it treats the device as
/// ENABLED so a usable GPU is never silently dropped.
fn cuda_device_disabled(cuda_index: u32) -> bool {
    let disabled = disabled_gpus_env();
    if disabled.is_empty() {
        return false;
    }
    let unified = distinct_sycl_gpu_count().saturating_add(cuda_index);
    disabled.contains(&unified)
}

// ---------------------------------------------------------------
// Multi-GPU tensor parallelism (column-parallel packed matvec)
// ---------------------------------------------------------------
//
// Split the M output rows of a large matvec (the LM head, big prefill
// projections) into contiguous bands — one per usable CUDA device — and run
// each band CONCURRENTLY on its own device (separate CUDA context + per-device
// matvec cache), then gather the output slices. This is COLUMN-parallel: the
// output is PARTITIONED across devices, so there is no cross-device reduction
// (the row-parallel variant that sums partial products — for a K-split — needs
// an all-reduce and is a follow-up).
//
// WRITE-BLIND + UNVALIDATABLE on the author's hardware: every box in the
// validation set is single-GPU, so this is inert there (fewer than 2 usable
// devices → fail-closed to the single-device path). It is additionally
// self-check-gated ([`tp_cuda_usable`]): on a real multi-GPU box it runs the
// column-parallel matvec against the single-device result once and enables the
// split only on a match, so a wrong cross-device encoding degrades to the
// single-device path instead of corrupting output.

/// Distinguishes a TP per-band cache key from the full-weight key on the same
/// device (device 0's per-device cache IS the default cache, so a band and the
/// full weight would otherwise collide under one key).
const TP_KEY_SALT: usize = 0x5450_5F42_414e_4421; // "TP_BAND!"

/// Minimum output rows (M) before the cross-device split pays its broadcast +
/// launch overhead — large projections (LM head ≈ vocab rows) only.
const TP_MIN_ROWS: usize = 4096;

/// Usable CUDA devices (0-based, enabled) for multi-GPU execution.
fn usable_cuda_devices() -> Vec<u32> {
    (0..ck::device_count())
        .filter(|&d| !cuda_device_disabled(d))
        .collect()
}

/// How many usable (enabled, non-disabled) CUDA devices this host has. `>= 2`
/// means a multi-GPU PP/TP choice exists; the measured-autotune `tune --multi-gpu`
/// stage SKIPs below that (single-device is the only mode). `0` off NVIDIA.
pub fn usable_cuda_device_count() -> usize {
    usable_cuda_devices().len()
}

/// The usable (enabled, non-disabled) CUDA device indices, ascending — the GPUs a
/// pipeline split takes stages on, in stage order.
pub fn usable_cuda_device_indices() -> Vec<u32> {
    usable_cuda_devices()
}

/// Column-parallel multi-GPU tensor-parallel packed matvec. Returns `false`
/// (leaving `out` possibly partial — the caller then overwrites it on the
/// single-device path) when fewer than 2 devices are usable or any band fails.
#[allow(clippy::too_many_arguments)]
fn try_matvec_tp_cuda(
    kind: PackedKind,
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let devices = usable_cuda_devices();
    let ndev = devices.len();
    if ndev < 2 || m < ndev {
        return false;
    }
    let row_bytes = kind.row_bytes(k);
    if row_bytes == 0 || w_bytes.len() < m * row_bytes || out.len() != m {
        return false;
    }
    let per = m.div_ceil(ndev);
    let ok = std::sync::atomic::AtomicBool::new(true);
    std::thread::scope(|s| {
        let mut out_rest: &mut [f32] = out;
        let mut row0 = 0usize;
        for (bi, &dev) in devices.iter().enumerate() {
            if row0 >= m {
                break;
            }
            let rows = if bi + 1 == ndev {
                m - row0
            } else {
                per.min(m - row0)
            };
            let (band, rest) = out_rest.split_at_mut(rows);
            out_rest = rest;
            let w_slice = &w_bytes[row0 * row_bytes..(row0 + rows) * row_bytes];
            // Per-band key: distinct from the full-weight key AND stable across
            // calls (so each device re-hits its own band in the cache).
            let band_key = weight_key ^ TP_KEY_SALT ^ row0;
            let ok_ref = &ok;
            s.spawn(move || {
                if !try_matvec_packed_cuda_dev(dev, kind, band_key, w_slice, x, band, rows, k) {
                    ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                }
            });
            row0 += rows;
        }
    });
    ok.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the column-parallel multi-GPU matvec is usable — cached. True only
/// with ≥2 usable CUDA devices AND a passing parity probe (TP == single-device
/// on a Q8_0 weight), so a single-GPU box or a wrong split fails closed.
fn tp_cuda_usable() -> bool {
    static USABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USABLE.get_or_init(|| {
        if !cuda_active() || usable_cuda_devices().len() < 2 {
            return false;
        }
        let kind = PackedKind::Q8_0;
        let (m, k) = (512usize, 256usize);
        // Valid Q8_0 weight from synthetic f32 (row-major 32-blocks).
        let wf: Vec<f32> = (0..m * k)
            .map(|i| (((i as i64 * 2_654_435_761) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let mut w = vec![0u8; (m * k / 32) * 34];
        rustllama_gguf::encode::encode_q8_0(&wf, &mut w);
        let x: Vec<f32> = (0..k).map(|j| ((j % 13) as f32 - 6.0) * 0.1).collect();
        let key = w.as_ptr() as usize;
        let mut ref_out = vec![0f32; m];
        let mut tp_out = vec![0f32; m];
        if !try_matvec_packed_cuda(kind, key, &w, &x, &mut ref_out, m, k) {
            return false;
        }
        if !try_matvec_tp_cuda(kind, key, &w, &x, &mut tp_out, m, k) {
            return false;
        }
        ref_out
            .iter()
            .zip(&tp_out)
            .all(|(a, b)| (a - b).abs() <= 1e-3 + 1e-3 * b.abs())
    })
}

/// TP-2 — distinct cache-key salt for a ROW-parallel (K-split) band, so a
/// K-slice's per-device cache entry can't collide with the full weight OR a
/// COLUMN-split band (`TP_KEY_SALT`).
const TP_KEY_SALT_ROW: usize = 0x5450_524F_575F_4B21; // "TPROW_K!"

/// Minimum contraction width (K) before a ROW-parallel split pays its host-side
/// slice extraction + reduce overhead.
const TP_MIN_K_SPLIT: usize = 4096;

/// TP-4 — host-side cache of extracted ROW-parallel (K-split) weight slices, so
/// the strided per-row gather in [`tp_row_matvec_on`] runs ONCE per (weight host
/// pointer, slice index, split degree) instead of every decode token. The
/// device-resident UPLOAD is already cached per device by `matvec_packed`'s own
/// weight-key cache; this amortizes the HOST extraction on top (the "pre-shard the
/// row-parallel slices, keyed per device" refinement over TP-2's per-call band
/// re-extract). Keyed by the weight's host pointer, so it is cleared on model
/// (re)load by [`reset_device_caches_for_new_model`] — pointers churn and a stale
/// entry could alias a freed weight.
#[allow(clippy::type_complexity)]
static TP_ROW_SLICE_CACHE: Mutex<
    Option<std::collections::HashMap<(usize, usize, usize), std::sync::Arc<Vec<u8>>>>,
> = Mutex::new(None);

/// TP-4 — the device-`di` K-slice for a `ndev`-way split of the weight at
/// `weight_key`, extracting + caching on a miss. The strided gather (one
/// block-aligned sub-run per row at stride `row_bytes`) runs once per (weight,
/// slice, degree); later calls clone the cached `Arc`. The extraction is done
/// OUTSIDE the lock so a cold miss doesn't block other slices.
fn tp_row_slice(
    weight_key: usize,
    w_bytes: &[u8],
    row_bytes: usize,
    rbd: usize,
    m: usize,
    di: usize,
    ndev: usize,
) -> std::sync::Arc<Vec<u8>> {
    let key = (weight_key, di, ndev);
    if let Ok(g) = TP_ROW_SLICE_CACHE.lock() {
        if let Some(s) = g.as_ref().and_then(|map| map.get(&key)) {
            return s.clone();
        }
    }
    let mut w_d = vec![0u8; m * rbd];
    for (r, chunk) in w_d.chunks_mut(rbd).enumerate() {
        let so = r * row_bytes + di * rbd;
        chunk.copy_from_slice(&w_bytes[so..so + rbd]);
    }
    let arc = std::sync::Arc::new(w_d);
    if let Ok(mut g) = TP_ROW_SLICE_CACHE.lock() {
        g.get_or_insert_with(std::collections::HashMap::new)
            .insert(key, arc.clone());
    }
    arc
}

/// Clear the TP-4 row-slice cache (model reload), hooked into
/// [`reset_device_caches_for_new_model`].
pub fn tp_row_slice_cache_reset() {
    if let Ok(mut g) = TP_ROW_SLICE_CACHE.lock() {
        *g = None;
    }
}

/// TP-2 — ROW-parallel (K-split) packed matvec CORE over an EXPLICIT device list,
/// the complement of the column-split [`try_matvec_tp_cuda`] (which splits OUTPUT
/// ROWS). Splits the contraction dim K into `devices.len()` block-aligned slices;
/// device `d` computes the PARTIAL dot over its K-slice and the partials are summed
/// into `out`. A K-slice of a PACKED row is NOT contiguous — it is one block-aligned
/// sub-run per row at stride `row_bytes(k)` (block-aligned so every quant block's
/// scale stays within the slice ⇒ exact dequant), so each device's weight is
/// gathered host-side into a contiguous `[m × row_bytes(kd)]` buffer. `devices` may
/// repeat an index (the self-check passes `[0, 0]` to validate the algebra on ONE
/// GPU). Partials are summed host-side (exact; the device-resident all-reduce from
/// TP-1 is the recombine once partials stay on-device, with PP-2b). Returns false on
/// any miss (caller overwrites `out` on the single-device path).
#[allow(clippy::too_many_arguments)]
fn tp_row_matvec_on(
    devices: &[u32],
    kind: PackedKind,
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let ndev = devices.len();
    let align = kind.k_alignment();
    // The split is only EXACT when each device's K is block-aligned (so a whole
    // number of quant blocks, scales intact) and the row bytes partition evenly.
    if ndev < 2 || k == 0 || align == 0 || k % (ndev * align) != 0 {
        return false;
    }
    let kd = k / ndev;
    let row_bytes = kind.row_bytes(k);
    let rbd = kind.row_bytes(kd);
    if row_bytes == 0 || rbd == 0 || rbd * ndev != row_bytes {
        return false;
    }
    if w_bytes.len() < m * row_bytes || out.len() != m || x.len() != k {
        return false;
    }
    // TP-4: extract (or reuse the cached) per-device K-slice ONCE — the strided
    // per-row gather is amortized across decode tokens, not rebuilt every call.
    let slices: Vec<std::sync::Arc<Vec<u8>>> = (0..ndev)
        .map(|di| tp_row_slice(weight_key, w_bytes, row_bytes, rbd, m, di, ndev))
        .collect();
    // Each device computes the full [m] partial over its K-slice; the scoped joins
    // collect them, then they're summed into `out` (exact reduce of ndev vectors).
    let results: Vec<Option<Vec<f32>>> = std::thread::scope(|s| {
        let handles: Vec<_> = devices
            .iter()
            .enumerate()
            .map(|(di, &dev)| {
                let w_d = slices[di].clone();
                let x_d = x[di * kd..(di + 1) * kd].to_vec();
                // Per-(device-slice) key: distinct from the whole weight AND the
                // column bands, stable so each slice re-hits its own cache entry.
                let band_key = weight_key ^ TP_KEY_SALT_ROW ^ di.wrapping_mul(0x9E37_79B9);
                s.spawn(move || {
                    let mut local = vec![0f32; m];
                    if try_matvec_packed_cuda_dev(
                        dev,
                        kind,
                        band_key,
                        w_d.as_slice(),
                        &x_d,
                        &mut local,
                        m,
                        kd,
                    ) {
                        Some(local)
                    } else {
                        None
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or(None))
            .collect()
    });
    if results.iter().any(|r| r.is_none()) {
        return false;
    }
    out.fill(0.0);
    for part in results.iter().flatten() {
        for (o, &v) in out.iter_mut().zip(part) {
            *o += v;
        }
    }
    true
}

/// TP-2 — ROW-parallel (K-split) packed matvec across the usable CUDA devices.
/// Thin wrapper over [`tp_row_matvec_on`]; `false` (single-device fallback) on <2
/// devices or any miss.
#[allow(clippy::too_many_arguments)]
fn try_matvec_tp_row_cuda(
    kind: PackedKind,
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    tp_row_matvec_on(
        &usable_cuda_devices(),
        kind,
        weight_key,
        w_bytes,
        x,
        out,
        m,
        k,
    )
}

/// TP-2 — shared parity core for the row-parallel matvec: build a synthetic Q8_0
/// weight, run the K-split path over `devices`, and compare to the WHOLE
/// single-device matvec. `(passed, worst_abs)` or `None` on a kernel miss. Used by
/// both the dispatch gate (real devices) and the write-blind self-check (`[0, 0]`).
fn tp_row_parity(devices: &[u32]) -> Option<(bool, f32)> {
    let kind = PackedKind::Q8_0;
    let (m, k) = (256usize, 512usize); // k = 512 = 2*256; block-32 → splits cleanly
    let wf: Vec<f32> = (0..m * k)
        .map(|i| (((i as i64 * 2_654_435_761) % 101) as f32 - 50.0) * 0.02)
        .collect();
    let mut w = vec![0u8; (m * k / 32) * 34];
    rustllama_gguf::encode::encode_q8_0(&wf, &mut w);
    let x: Vec<f32> = (0..k).map(|j| ((j % 13) as f32 - 6.0) * 0.1).collect();
    let key = w.as_ptr() as usize;
    let mut ref_out = vec![0f32; m];
    let mut row_out = vec![0f32; m];
    if !try_matvec_packed_cuda(kind, key, &w, &x, &mut ref_out, m, k) {
        return None;
    }
    if !tp_row_matvec_on(devices, kind, key, &w, &x, &mut row_out, m, k) {
        return None;
    }
    let worst = ref_out
        .iter()
        .zip(&row_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let scale = ref_out.iter().map(|v| v.abs()).fold(0f32, f32::max);
    Some((worst <= 1e-3 + 1e-3 * scale, worst))
}

/// Whether the ROW-parallel multi-GPU matvec is usable — cached. True only with
/// ≥2 usable CUDA devices AND a passing parity probe (K-split-then-sum ==
/// single-device on a Q8_0 weight), so a single-GPU box or a wrong split fails
/// closed. The dispatch gate for the row arm.
fn tp_row_cuda_usable() -> bool {
    static USABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USABLE.get_or_init(|| {
        let devices = usable_cuda_devices();
        if !cuda_active() || devices.len() < 2 {
            return false;
        }
        matches!(tp_row_parity(&devices), Some((true, _)))
    })
}

/// TP-2 write-blind parity self-check (CUDA): grade the ROW-parallel K-split + sum
/// against the WHOLE single-device matvec on ONE device (two LOGICAL K-slices both
/// on device 0, via `[0, 0]`), validating the strided-extraction + reduce ALGEBRA
/// + plumbing — the only part verifiable without a 2nd GPU; the real cross-device
/// split is confirmed on 2+ GPU HW. `None` off CUDA. Read by
/// `doctor --cuda-parity matvec:tp_row`.
pub fn tp_row_self_check() -> Option<(bool, f32)> {
    if !cuda_active() {
        return None;
    }
    tp_row_parity(&[0, 0])
}

/// TP-3 — HEAD-parallel PREFILL attention: split the Q-heads (and GQA-matched
/// KV-heads) into `groups` contiguous head-groups, run flash-prefill per group, and
/// CONCATENATE the per-group outputs. Each head attends only within itself, so the
/// split + concat equals the whole attention bit-for-bit (an all-gather recombine,
/// NO reduce). KV-heads are contiguous (head-major `[n_kv_heads, max_ctx,
/// head_dim]`) so each group's K/V is a byte-slice; Q/out are head-STRIDED within
/// each token (`[n_new, n_heads, head_dim]`), so each group's Q is gathered + its
/// out scattered per token. All groups run on device 0 here (the self-check); the
/// real per-device head shard lands with the device-resident attention path (PP-2b)
/// + TP-1 `all_gather`. Returns false on a mis-aligned split or any kernel miss.
#[allow(clippy::too_many_arguments)]
fn attn_head_split_prefill(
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
    window: u32,
    softcap: f32,
    groups: usize,
) -> bool {
    if groups < 2 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || n_new == 0 {
        return false;
    }
    // The split must land on KV-head AND Q-head boundaries so each group keeps the
    // model's GQA ratio (q_heads/kv_heads) intact — else a group's local head→kv
    // mapping would differ from the whole and the result would diverge.
    if n_heads % n_kv_heads != 0 || n_kv_heads % groups != 0 || n_heads % groups != 0 {
        return false;
    }
    let kvh_g = n_kv_heads / groups; // kv-heads per group (contiguous slice)
    let qh_g = n_heads / groups; // q-heads per group
    let need_kv_g = kvh_g * max_ctx * head_dim;
    for g in 0..groups {
        // K/V: contiguous head-major block for this group's kv-heads.
        let kv_off = g * need_kv_g;
        let k_g = &k[kv_off..kv_off + need_kv_g];
        let v_g = &v[kv_off..kv_off + need_kv_g];
        // Q gather: this group's qh_g heads sit at head offset g*qh_g within each
        // token's n_heads block.
        let mut q_g = vec![0f32; n_new * qh_g * head_dim];
        for (t, row) in q_g.chunks_mut(qh_g * head_dim).enumerate() {
            let so = (t * n_heads + g * qh_g) * head_dim;
            row.copy_from_slice(&q[so..so + qh_g * head_dim]);
        }
        let mut out_g = vec![0f32; n_new * qh_g * head_dim];
        if !try_flash_attn_prefill_cuda_f32(
            &q_g,
            k_g,
            v_g,
            &mut out_g,
            qh_g,
            kvh_g,
            head_dim,
            max_ctx,
            kv_len_base,
            n_new,
            window,
            softcap,
        ) {
            return false;
        }
        // Scatter this group's output back to its head offset per token.
        for (t, row) in out_g.chunks(qh_g * head_dim).enumerate() {
            let dst_off = (t * n_heads + g * qh_g) * head_dim;
            out[dst_off..dst_off + qh_g * head_dim].copy_from_slice(row);
        }
    }
    true
}

/// TP-3 write-blind parity self-check (CUDA): head-parallel PREFILL attention.
/// Splits the Q-heads (and GQA-matched KV-heads) into 2 groups, runs flash-prefill
/// per group (both on device 0 here), concatenates (the all-gather recombine), and
/// grades vs the WHOLE single-call flash-prefill. Each head is independent, so the
/// split is bit-exact — this validates the head-split extraction + concat ALGEBRA
/// + plumbing on one GPU; the real cross-device head shard is confirmed on 2+ GPU
/// HW. `None` off CUDA. Read by `doctor --cuda-parity attn:head_parallel`.
pub fn attn_head_parallel_self_check() -> Option<(bool, f32)> {
    if !cuda_active() {
        return None;
    }
    // The flash kernel is gated by `gpu_active_for_current_layer()`; pin layer 0 so
    // the probe runs regardless of any layer TLS a prior probe left on this thread
    // (n_gpu_layers defaults to u32::MAX, so layer 0 is GPU-active).
    set_current_layer_idx(0);
    // Small GQA attention: 8 Q-heads, 4 KV-heads (gqa=2), head_dim 64, 16 tokens.
    let (n_heads, n_kv_heads, head_dim) = (8usize, 4usize, 64usize);
    let (max_ctx, kv_len_base, n_new) = (32usize, 0usize, 16usize);
    let need_q = n_new * n_heads * head_dim;
    let need_kv = n_kv_heads * max_ctx * head_dim;
    let q: Vec<f32> = (0..need_q)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
        .collect();
    let k: Vec<f32> = (0..need_kv)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
        .collect();
    let v: Vec<f32> = (0..need_kv)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.02)
        .collect();
    let mut whole = vec![0f32; need_q];
    if !try_flash_attn_prefill_cuda_f32(
        &q,
        &k,
        &v,
        &mut whole,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        kv_len_base,
        n_new,
        0,
        0.0,
    ) {
        return None;
    }
    let mut split = vec![0f32; need_q];
    if !attn_head_split_prefill(
        &q,
        &k,
        &v,
        &mut split,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        kv_len_base,
        n_new,
        0,
        0.0,
        2,
    ) {
        return None;
    }
    let worst = whole
        .iter()
        .zip(&split)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    Some((worst <= 1e-4, worst))
}

/// CP write-blind parity self-check (CUDA): CONTEXT-parallel decode attention.
/// Splits the KV along POSITION into 2 contiguous blocks, computes each block's
/// online-softmax PARTIAL on a (separate, if ≥2 present) CUDA device via
/// [`ck::cp_decode_partial_f32`], then MERGES the two partials on the host with the
/// exact flash rescale (`M=max(m_b)`, `L=Σ l_b e^{m_b−M}`, `out=Σ acc_b e^{m_b−M}/L`)
/// — Ring-Attention-style. Grades vs a straight CPU softmax-attention reference.
/// Because the dot/softmax depend only on the (already-RoPE'd) k vectors, not the
/// absolute position, the position-split + merge is bit-exact — this validates the
/// per-device-block partial + cross-device gather + online-softmax combine that the
/// CP forward relies on. On a single GPU both blocks run on device 0 (algebra +
/// wrapper plumbing); the real cross-device split is exercised on 2+ GPU HW. `None`
/// off CUDA. Read by `doctor --cuda-parity attn:context_parallel`.
pub fn attn_context_parallel_self_check() -> Option<(bool, f32)> {
    if !cuda_active() {
        return None;
    }
    set_current_layer_idx(0);
    // Small GQA decode: 8 Q-heads, 4 KV-heads (gqa=2), head_dim 64, 40 positions.
    let (n_heads, n_kv_heads, head_dim, kv_len) = (8usize, 4usize, 64usize, 40usize);
    let n_gqa = n_heads / n_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let q: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
        .collect();
    // head-major [n_kv_heads, kv_len, head_dim]
    let k: Vec<f32> = (0..n_kv_heads * kv_len * head_dim)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
        .collect();
    let v: Vec<f32> = (0..n_kv_heads * kv_len * head_dim)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.02)
        .collect();

    // CPU reference: whole softmax attention of the single query over all positions.
    let mut reference = vec![0f32; n_heads * head_dim];
    for h in 0..n_heads {
        let kv_h = h / n_gqa;
        let mut scores = vec![0f32; kv_len];
        for (t, sc) in scores.iter_mut().enumerate() {
            let mut dot = 0f32;
            for d in 0..head_dim {
                dot += q[h * head_dim + d] * k[(kv_h * kv_len + t) * head_dim + d];
            }
            *sc = dot * scale;
        }
        let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0f32;
        for sc in &mut scores {
            *sc = (*sc - m).exp();
            z += *sc;
        }
        for d in 0..head_dim {
            let mut o = 0f32;
            for (t, &p) in scores.iter().enumerate() {
                o += (p / z) * v[(kv_h * kv_len + t) * head_dim + d];
            }
            reference[h * head_dim + d] = o;
        }
    }

    // CP path: split positions into 2 blocks, partial per device, host-merge.
    let n_dev = usable_cuda_device_count().max(1);
    let blocks = 2usize;
    let block_size = kv_len.div_ceil(blocks);
    let stride = head_dim + 2;
    let mut partials: Vec<Vec<f32>> = Vec::with_capacity(blocks);
    for b in 0..blocks {
        let p0 = b * block_size;
        let p1 = ((b + 1) * block_size).min(kv_len);
        if p0 >= p1 {
            continue;
        }
        let blen = p1 - p0;
        // compact block K/V [n_kv_heads, blen, head_dim]
        let mut kb = vec![0f32; n_kv_heads * blen * head_dim];
        let mut vb = vec![0f32; n_kv_heads * blen * head_dim];
        for kv_h in 0..n_kv_heads {
            let src = (kv_h * kv_len + p0) * head_dim;
            let dst = kv_h * blen * head_dim;
            let n = blen * head_dim;
            kb[dst..dst + n].copy_from_slice(&k[src..src + n]);
            vb[dst..dst + n].copy_from_slice(&v[src..src + n]);
        }
        let dev = if (b as u32) < n_dev as u32 {
            b as u32
        } else {
            0
        };
        let mut part = vec![0f32; n_heads * stride];
        if ck::cp_decode_partial_f32(
            dev, &q, &kb, &vb, &mut part, n_heads, n_gqa, head_dim, blen, scale, 0, 0.0,
        )
        .is_err()
        {
            return None;
        }
        partials.push(part);
    }
    if partials.is_empty() {
        return None;
    }

    // Host online-softmax merge of the per-block partials.
    let mut out = vec![0f32; n_heads * head_dim];
    for h in 0..n_heads {
        let mut big_m = f32::NEG_INFINITY;
        for part in &partials {
            big_m = big_m.max(part[h * stride + head_dim]);
        }
        let mut big_l = 0f32;
        for part in &partials {
            let m_b = part[h * stride + head_dim];
            let l_b = part[h * stride + head_dim + 1];
            if m_b.is_finite() {
                big_l += l_b * (m_b - big_m).exp();
            }
        }
        let inv = if big_l > 0.0 { 1.0 / big_l } else { 0.0 };
        for d in 0..head_dim {
            let mut o = 0f32;
            for part in &partials {
                let m_b = part[h * stride + head_dim];
                if m_b.is_finite() {
                    o += part[h * stride + d] * (m_b - big_m).exp();
                }
            }
            out[h * head_dim + d] = o * inv;
        }
    }

    let worst = reference
        .iter()
        .zip(&out)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    Some((worst <= 1e-4, worst))
}

/// CP forward: compute a layer's DECODE attention for the current query by splitting
/// the KV along POSITION across the usable CUDA devices. Device `d` owns the fixed
/// position block `[d*B, (d+1)*B)` (B = ceil(max_ctx / N)); each participating device
/// computes its block's online-softmax partial over the compact block extracted from
/// the host KV cache, and the partials are merged on the host with the exact flash
/// rescale. Writes `[n_heads*head_dim]` to `out`. Returns false (caller runs the
/// normal single-device attention) unless CP mode is active, CUDA has ≥2 usable
/// devices, the GQA split is clean, and the layer is full-causal (window 0, no
/// softcap — SWA/softcap under a position split needs a GLOBAL window and is deferred).
///
/// First-correct path: it re-extracts + re-uploads each device's block per step
/// (the `cp_decode_partial_f32` host-API allocs/uploads/frees). That re-streams the
/// KV each token — correct but not yet fast; a persistent per-device block mirror
/// (seed once, append the new token to its owner) is the perf follow-up. The memory
/// goal already holds: no device ever holds more than its ctx/N block.
#[allow(clippy::too_many_arguments)]
pub fn try_cp_decode_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    pos: usize,
    scale: f32,
    window: u32,
    softcap: f32,
) -> bool {
    if !cuda_active() || !multi_gpu_mode_is_context() {
        return false;
    }
    if window != 0 || softcap != 0.0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
        return false;
    }
    let n_dev = usable_cuda_device_count();
    if n_dev < 2 {
        return false;
    }
    let n_gqa = n_heads / n_kv_heads;
    let kv_len = pos + 1;
    let block_size = max_ctx.div_ceil(n_dev);
    let stride = head_dim + 2;
    let mut partials: Vec<Vec<f32>> = Vec::with_capacity(n_dev);
    for d in 0..n_dev {
        let p0 = d * block_size;
        if p0 >= kv_len {
            break; // later blocks hold no positions yet
        }
        let p1 = ((d + 1) * block_size).min(kv_len);
        let blen = p1 - p0;
        let mut kb = vec![0f32; n_kv_heads * blen * head_dim];
        let mut vb = vec![0f32; n_kv_heads * blen * head_dim];
        for kv_h in 0..n_kv_heads {
            let src = (kv_h * max_ctx + p0) * head_dim;
            let dst = kv_h * blen * head_dim;
            let n = blen * head_dim;
            kb[dst..dst + n].copy_from_slice(&k_cache[src..src + n]);
            vb[dst..dst + n].copy_from_slice(&v_cache[src..src + n]);
        }
        let mut part = vec![0f32; n_heads * stride];
        if ck::cp_decode_partial_f32(
            d as u32, q, &kb, &vb, &mut part, n_heads, n_gqa, head_dim, blen, scale, 0, 0.0,
        )
        .is_err()
        {
            return false;
        }
        partials.push(part);
    }
    if partials.is_empty() {
        return false;
    }
    for h in 0..n_heads {
        let mut big_m = f32::NEG_INFINITY;
        for part in &partials {
            big_m = big_m.max(part[h * stride + head_dim]);
        }
        let mut big_l = 0f32;
        for part in &partials {
            let m_b = part[h * stride + head_dim];
            let l_b = part[h * stride + head_dim + 1];
            if m_b.is_finite() {
                big_l += l_b * (m_b - big_m).exp();
            }
        }
        let inv = if big_l > 0.0 { 1.0 / big_l } else { 0.0 };
        for d in 0..head_dim {
            let mut o = 0f32;
            for part in &partials {
                let m_b = part[h * stride + head_dim];
                if m_b.is_finite() {
                    o += part[h * stride + d] * (m_b - big_m).exp();
                }
            }
            out[h * head_dim + d] = o * inv;
        }
    }
    true
}

/// Single-row packed matvec on a SPECIFIC CUDA device (Phase 4 cross-GPU
/// routing). Mirrors [`try_matvec_packed_cuda`] but targets `device_index`'s
/// own resident cache. `false` on any miss so the caller falls through.
#[allow(clippy::too_many_arguments)]
fn try_matvec_packed_cuda_dev(
    device_index: u32,
    kind: PackedKind,
    weight_key: usize,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let Some(cache) = cuda_cache_for(device_index) else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    guard.matvec_packed(kind, weight_key, w_bytes, x, out, m, k)
}

/// Per-thread reusable scratch buffers for the LLaMA forward pass.
/// Created on first `forward_one` call on a given thread, resized
/// in-place when model dims change (e.g., a different model is
/// loaded in the same engine binary), and reused across every
/// subsequent forward call from the same thread.
///
/// Replaces ~12 `vec![0f32; ...]` allocations per token. At 4K-token
/// prefill that's a 50K-allocation savings per request — small but
/// real on the per-token wall clock.
///
/// All buffers are sized to the model's max dims (`d`, `d_q`,
/// `d_kv`, `d_ff`) and zero-filled on each forward call (the
/// kernels themselves overwrite via `copy_from_slice`-style writes,
/// but the residual-add pattern reads from these buffers first so
/// stale values would corrupt output).
#[derive(Default)]
pub struct ForwardScratch {
    pub hidden: Vec<f32>,
    pub h_norm: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub attn_proj: Vec<f32>,
    pub gate_buf: Vec<f32>,
    pub up_buf: Vec<f32>,
    pub ffn_buf: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub final_norm: Vec<f32>,
    /// MoE-only scratch — sized when `n_experts > 0` was passed to
    /// [`Self::prepare`]. Dense models leave these at length 0 so
    /// the memory cost is just the empty-Vec struct (~24 bytes
    /// each).
    ///
    /// `moe_down`: per-expert FFN's down-projection output buffer
    /// (`[d_model]`). Distinct from `ffn_out` because the MoE path
    /// accumulates the routed-experts' weighted sum into `ffn_out`
    /// while each expert's individual contribution lands here
    /// first.
    pub moe_down: Vec<f32>,
    /// Per-token expert logit scratch (`[n_experts]`). Receives
    /// the `router @ hidden` result before softmax + top-K
    /// selection.
    pub moe_expert_logits: Vec<f32>,
    /// Top-K selection result (`(expert_idx, weight)` per pick).
    /// Reused across MoE forward calls so the Vec's capacity
    /// grows once to `top_k` and stays there.
    pub moe_routed_picks: Vec<(usize, f32)>,
    /// `(head_dim, rope_theta)`-keyed inverse-frequency cache so
    /// we only recompute the table when the model changes. Stored
    /// as `(head_dim, rope_theta_bits)` for cheap exact comparison.
    pub rope_inv_freq: Vec<f32>,
    rope_key: Option<(u32, u32)>,
    /// Per-row WHT/quantize scratch for the TurboQuant KV append
    /// path. Sized to `head_dim`; the TQ append walks `n_kv_heads`
    /// K + V rows per token and would otherwise allocate this Vec
    /// inline per layer per token. Pooling here cuts ~`2 *
    /// n_layers` micro-allocs per generated token on TQ KV configs.
    pub tq_scratch: Vec<f32>,
    /// H2: pooled K/V gather slabs for paged-KV forward. Sized to
    /// `n_kv_heads × max_ctx × head_dim` so the worst-case kv_len
    /// (a fully-grown context) fits without reallocation. Was a
    /// fresh `vec![0f32; n_kv_heads × kv_len × head_dim]` per token
    /// per call ([llama_arch.rs:4764-4765](llama_arch.rs)) — on a
    /// 4K-context 28-layer model that's ~100-200 MB of allocator
    /// pressure per 1000 tokens. Reused across layers + tokens;
    /// callers pass the `kv_len`-sized prefix as a slice into the
    /// pooled storage. Dense models without paged-KV leave these
    /// at length 0 (Vec struct is ~24 bytes).
    pub paged_k_slab: Vec<f32>,
    pub paged_v_slab: Vec<f32>,
    /// P2: compact gather slabs for an F32 SWA **ring** decode layer. The
    /// ring slab is `cap`-strided and ring-addressed; before attention the
    /// live window (`win_len <= cap` positions) is gathered here in
    /// ASCENDING position order as `[n_kv_heads, win_len, head_dim]`, then
    /// the existing CPU flash/one-step kernel runs over it with stride =
    /// `win_len` and `window = 0` (every gathered position is in-window),
    /// which is bit-identical to the unbounded masked SWA path. Sized to
    /// `n_kv_heads × window × head_dim` on first use; empty (24-byte Vec)
    /// on every non-SWA model.
    pub swa_ring_k: Vec<f32>,
    pub swa_ring_v: Vec<f32>,
}

impl ForwardScratch {
    /// Ensure every buffer is sized to fit the per-forward-call
    /// scratch and that the rope inv-freq table matches the
    /// current model. Cheap on the common case (sizes match,
    /// rope_key matches → just zeros the buffers).
    ///
    /// `n_experts` and `top_k` size the MoE-only buffers; pass
    /// `0` for both on dense models (the buffers will resize
    /// down to 0 but otherwise have no cost).
    pub fn prepare(
        &mut self,
        d: usize,
        d_q: usize,
        d_kv: usize,
        d_ff: usize,
        head_dim: usize,
        rope_theta: f32,
        n_experts: usize,
        top_k: usize,
    ) {
        resize_zero(&mut self.hidden, d);
        resize_zero(&mut self.h_norm, d);
        resize_zero(&mut self.q_buf, d_q);
        resize_zero(&mut self.k_buf, d_kv);
        resize_zero(&mut self.v_buf, d_kv);
        resize_zero(&mut self.attn_out, d_q);
        resize_zero(&mut self.attn_proj, d);
        resize_zero(&mut self.gate_buf, d_ff);
        resize_zero(&mut self.up_buf, d_ff);
        resize_zero(&mut self.ffn_buf, d_ff);
        resize_zero(&mut self.ffn_out, d);
        resize_zero(&mut self.final_norm, d);
        resize_zero(&mut self.tq_scratch, head_dim);
        // MoE scratch — sized only when caller declared MoE
        // model. resize_zero handles shrink-to-zero on dense
        // models cheaply (no realloc, just length update).
        resize_zero(&mut self.moe_down, if n_experts > 0 { d } else { 0 });
        resize_zero(
            &mut self.moe_expert_logits,
            if n_experts > 0 { n_experts } else { 0 },
        );
        // routed_picks holds (usize, f32) tuples; clear & reserve
        // explicitly because resize_zero is f32-only.
        self.moe_routed_picks.clear();
        if top_k > 0 {
            self.moe_routed_picks.reserve(top_k);
        }
        let key = (head_dim as u32, rope_theta.to_bits());
        if self.rope_key != Some(key) {
            self.rope_inv_freq = rope_inv_freq_table(head_dim, rope_theta);
            self.rope_key = Some(key);
        }
    }

    /// H2: ensure the paged-KV gather slabs are sized to hold
    /// `n_kv_heads × kv_len × head_dim` f32s. Idempotent on the
    /// hot path: if the slab is already big enough, zero the prefix
    /// in-place. Otherwise resize-and-zero (grows worst case to
    /// `n_kv_heads × max_ctx × head_dim`).
    ///
    /// Called from the paged-decode/prefill paths instead of per-
    /// token `vec![0f32; slab_len]` allocation. Caller takes the
    /// `[..slab_used]` prefix as `&mut [f32]`.
    pub fn ensure_paged_kv_slab(&mut self, n_kv_heads: usize, kv_len: usize, head_dim: usize) {
        let need = n_kv_heads * kv_len * head_dim;
        resize_zero(&mut self.paged_k_slab, need);
        resize_zero(&mut self.paged_v_slab, need);
    }
}

/// Make `v` exactly `n` zeros (capacity is kept, so no realloc once warm).
///
/// EXACTLY `n`: this used to only grow, zeroing the first `n` of a longer buffer.
/// The scratch is per THREAD, not per model, so after a larger model had run on a
/// thread a smaller one inherited buffers with the larger model's lengths — and
/// kernels that size their work from the output slice (the row-parallel CPU matvec
/// chunks `out`) then indexed past the end of the smaller model's weight: a panic
/// (HTTP 500) on the first request to the smaller model after the larger one.
fn resize_zero(v: &mut Vec<f32>, n: usize) {
    v.clear();
    v.resize(n, 0.0);
}

thread_local! {
    /// Lazily-initialized per-thread `ForwardScratch`. `RefCell` so
    /// `forward_one` can borrow_mut on entry, fill the buffers, and
    /// release on return. Single-threaded TLS keeps the borrow
    /// trivially uncontended.
    static FORWARD_SCRATCH: RefCell<ForwardScratch> =
        RefCell::new(ForwardScratch::default());
}

/// Run `f` with mutable access to this thread's `ForwardScratch`,
/// pre-sized to the given model dims. The scratch is owned by TLS
/// — it persists across calls so the second forward pass on a
/// thread sees zero scratch allocation.
pub fn with_forward_scratch<R>(
    d: usize,
    d_q: usize,
    d_kv: usize,
    d_ff: usize,
    head_dim: usize,
    rope_theta: f32,
    n_experts: usize,
    top_k: usize,
    f: impl FnOnce(&mut ForwardScratch) -> R,
) -> R {
    FORWARD_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare(d, d_q, d_kv, d_ff, head_dim, rope_theta, n_experts, top_k);
        f(&mut scratch)
    })
}

thread_local! {
    /// Per-thread SYCL-health flag. Starts at `true`; flips to
    /// `false` after [`SYCL_FAIL_BUDGET`] consecutive kernel
    /// failures. Once `false`, every `try_*_f32` / `try_*_usm_f32`
    /// short-circuits and the engine stays on the CPU path for the
    /// remainder of this thread's lifetime.
    ///
    /// Why TLS rather than a global atomic: each generate request
    /// runs on a freshly spawned `spawn_blocking` worker thread,
    /// so resetting per-thread also resets per-request. A worker
    /// that successfully ran SYCL on one request doesn't trip the
    /// breaker for unrelated workers; a worker that hits driver
    /// trouble doesn't poison the whole process.
    static SYCL_HEALTHY: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };

    /// Counter of consecutive SYCL FFI failures observed on this
    /// thread. Reset to `0` whenever a kernel call succeeds; once
    /// it crosses [`SYCL_FAIL_BUDGET`], `SYCL_HEALTHY` flips off
    /// and stays off for this thread.
    static SYCL_FAIL_COUNT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };

    /// The per-thread SYCL stream, set via [`SyclStreamGuard::install`]
    /// and cleared on guard drop. `RefCell` because we need
    /// `borrow_mut` from inside a kernel call (the FFI takes
    /// `&mut SyclStream`). Single-threaded TLS so the borrow is
    /// trivially uncontended.
    static SYCL_STREAM: RefCell<Option<sk::SyclStream>> = const { RefCell::new(None) };

    /// Per-thread "use FlashAttention-decode for F32 KV" flag.
    /// Mirrors `[inference].flash_attention` from config; the engine
    /// sets this at the start of each generate call. Defaults to
    /// `true` so unit tests that don't go through the engine still
    /// pick up the new path (matches the config default).
    ///
    /// Currently only consulted by the F32 KV attention dispatch in
    /// `llama_arch::forward_one`. Quantized KV paths keep their fused
    /// dequant+attention kernels — flash-decode there is a follow-up.
    static FLASH_ATTENTION: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };

    /// Per-thread `[inference].n_gpu_layers` cutoff for hybrid
    /// CPU/GPU placement. Layers with `layer_idx < N_GPU_LAYERS` go
    /// through the SYCL/USM dispatch ladder; layers at or above the
    /// cutoff fall through to CPU kernels even when SYCL is healthy.
    ///
    /// Default `u32::MAX` ("all GPU") so unit tests + non-engine
    /// callers behave like before this knob existed. The engine
    /// sets it at the start of each generate call from
    /// `cfg.inference.n_gpu_layers`.
    ///
    /// Why a layer cutoff vs a per-tensor placement map: this
    /// covers ~90% of the "VRAM-tight 7B on Iris Xe" case with one
    /// scalar. Per-tensor regex overrides
    /// (`placement.overrides`) are the next refinement and slot in
    /// behind a separate TLS map without changing this one.
    static N_GPU_LAYERS: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };

    /// Per-thread current layer index, set at the top of each layer
    /// loop iteration in `llama_arch::forward_*`. Read by the
    /// `try_*_usm_f32` dispatch helpers via
    /// [`gpu_active_for_current_layer`] to decide whether this
    /// layer is GPU-resident or CPU-resident.
    ///
    /// Default `0` so a layer 0 in tests that forgot to set this
    /// still gets the GPU path (when SYCL is healthy and
    /// `N_GPU_LAYERS > 0`).
    static CURRENT_LAYER_IDX: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };

    /// AirLLM-style layer streaming window (resident layer count). `0` (default)
    /// = off: the static `N_GPU_LAYERS` prefix + CPU-fallback behavior is
    /// byte-identical. `> 0` = stream every layer through a bounded GPU window
    /// (the byte-bounded LRU in `CudaMatvecCache` enforces the real limit); the
    /// engine also sets `N_GPU_LAYERS = total_layers` so every layer is
    /// GPU-eligible just-in-time. Model-side code reads this to drive per-layer
    /// tagging, to force the eager attention block (the CUDA-graph twin captures
    /// weight device pointers that eviction dangles), and to fire readahead on
    /// the decode path.
    static STREAM_WINDOW: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };

    /// Per-thread current streaming layer tag — the layer index, or
    /// `encode_expert_tag(layer, expert)` for a MoE expert. Set by
    /// `cuda_set_layer_tag` (which also tags the global CUDA cache) so the
    /// per-thread SYCL/MLX weight caches — which live in this crate and can't be
    /// reached by the CUDA cache's lock — read the SAME tag for their own
    /// streaming LRU (whole-layer / per-expert eviction grouping).
    static STREAM_LAYER_TAG: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Engine-side setter for `[inference].n_gpu_layers`. Called once
/// per generate / chat call before the forward pass kicks off.
/// `u32::MAX` (or any value ≥ model.n_layers) means "all GPU";
/// `0` means "all CPU."
pub fn set_n_gpu_layers(n: u32) {
    N_GPU_LAYERS.with(|c| c.set(n));
}

/// Read the per-thread `[inference].n_gpu_layers` cutoff.
pub fn n_gpu_layers() -> u32 {
    N_GPU_LAYERS.with(|c| c.get())
}

/// Model-side setter for the layer the forward pass is currently
/// processing. Called at the top of each layer's loop iteration in
/// `llama_arch::forward_*`. The `try_*_usm_f32` helpers consult
/// this via [`gpu_active_for_current_layer`] to short-circuit the
/// GPU path for layers above the placement cutoff.
pub fn set_current_layer_idx(idx: u32) {
    CURRENT_LAYER_IDX.with(|c| c.set(idx));
}

/// Read the per-thread current layer index. Mostly used by the
/// `try_*_usm_f32` helpers + tests.
pub fn current_layer_idx() -> u32 {
    CURRENT_LAYER_IDX.with(|c| c.get())
}

/// Engine-side setter for the AirLLM streaming window (resident layer count),
/// set per generate alongside [`set_n_gpu_layers`]. `0` = off (byte-identical
/// legacy placement). `> 0` = layer streaming.
pub fn set_stream_window(k: u32) {
    STREAM_WINDOW.with(|c| c.set(k));
}

/// Read the per-thread streaming window. `0` = off. Model-side code gates
/// per-layer tagging / force-eager / decode readahead on `> 0`.
pub fn stream_window() -> u32 {
    STREAM_WINDOW.with(|c| c.get())
}

/// Tag the global CUDA weight cache with the layer (or `encode(layer, expert)`)
/// whose weights are about to be uploaded, so the cache's streaming LRU groups
/// + ages them per layer. Called from the forward loop ONLY under streaming
/// (`stream_window() > 0`), so the normal path never takes this extra lock.
/// A mis-tag (e.g. a concurrent multi-model stream) only changes WHICH layer is
/// evicted — residency/perf, never the math — so it is safe lock-free of the
/// matvec itself.
pub fn cuda_set_layer_tag(tag: u32) {
    // Mirror into the per-thread TLS so the in-crate SYCL cache reads the same
    // tag, and tag whichever global GPU cache is present (CUDA on an NVIDIA host,
    // MLX on a Mac — the other is `None`, a no-op). Name kept for call-site
    // stability; it drives ALL GPU backends.
    STREAM_LAYER_TAG.with(|c| c.set(tag));
    if let Some(cache) = cuda_cache() {
        if let Ok(mut g) = cache.lock() {
            g.set_layer_tag(tag);
        }
    }
    if let Some(cache) = mlx_cache() {
        if let Ok(mut g) = cache.lock() {
            g.set_layer_tag(tag);
        }
    }
}

/// Read the per-thread streaming layer tag (set by [`cuda_set_layer_tag`]). Used
/// by the SYCL/MLX weight caches to group + age weights per layer / expert.
pub fn stream_layer_tag() -> u32 {
    STREAM_LAYER_TAG.with(|c| c.get())
}

/// Push the streaming window (and thus flip the cache's admission policy from
/// grow-until-budget to evict-coldest-layer) onto the global CUDA weight cache.
/// Called by the engine when placement selects streaming. `0` restores legacy.
pub fn cuda_set_stream_window(k: u32) {
    // Flips the admission policy on whichever global GPU cache is present (CUDA
    // or MLX — the other is `None`). Name kept for call-site stability.
    if let Some(cache) = cuda_cache() {
        if let Ok(mut g) = cache.lock() {
            g.set_stream_window_layers(k);
        }
    }
    if let Some(cache) = mlx_cache() {
        if let Ok(mut g) = cache.lock() {
            g.set_stream_window_layers(k);
        }
    }
}

/// AirLLM Phase 2 prefetch: asynchronously upload the NEXT layer's CUDA-packable
/// weights into the streaming window on the cache's copy stream, overlapping the
/// transfer with the CURRENT layer's compute. The forward loop calls this with
/// `encode(layer+1)` and the next block's weight tensors; pair it with
/// [`cuda_wait_prefetch`] at the top of the next layer. Owned-F16 / norm tensors
/// (no `dtype_to_packed_kind`) are skipped. No-op off streaming / off CUDA.
pub fn cuda_prefetch_layer(tag: u32, tensors: &[&rustllama_tensor::Tensor]) {
    let Some(cache) = cuda_cache() else {
        return;
    };
    let mut specs: Vec<(usize, &[u8])> = Vec::with_capacity(tensors.len());
    for t in tensors {
        if weight_forced_to_cpu(&t) || dtype_to_packed_kind(t.dtype).is_none() {
            continue;
        }
        let wb = as_bytes(t);
        specs.push((wb.as_ptr() as usize, wb));
    }
    if specs.is_empty() {
        return;
    }
    if let Ok(mut g) = cache.lock() {
        g.prefetch_layer(tag, &specs);
    }
}

/// AirLLM Phase 2: block until the copy stream's prefetch uploads are done, so
/// the compute issued next only sees fully-uploaded weights. Called at the top of
/// each layer under streaming. No-op off CUDA.
pub fn cuda_wait_prefetch() {
    if let Some(cache) = cuda_cache() {
        if let Ok(g) = cache.lock() {
            g.wait_prefetch();
        }
    }
}

/// AirLLM Phase 5: encode a MoE `(layer, expert)` into a distinct CUDA cache
/// layer-tag (high bit set, so it never collides with a plain dense layer
/// index). The streaming LRU then treats each routed expert as its own eviction
/// group: only the experts a token routes to are uploaded, and cold experts are
/// evicted — the sparse analogue of dense layer streaming (far higher
/// steady-state reuse, since routing revisits hot experts).
pub fn encode_expert_tag(layer: u32, expert: u32) -> u32 {
    0x8000_0000 | ((layer & 0x7FFF) << 16) | (expert & 0xFFFF)
}

/// Whether the GPU path is enabled for the layer that's currently
/// being processed on this thread. Returns `true` when
/// `current_layer_idx < n_gpu_layers`. The `try_*_usm_f32` dispatch
/// helpers short-circuit and return `false` when this is `false`,
/// causing the engine to fall through to the CPU kernel.
///
/// V1 contract: cutoff applies to ALL kernels in the layer (rmsnorm,
/// rope, silu_mul, all matmuls, attention). Per-tensor overrides
/// ([`tensor_forced_to_cpu`]) consult a separate TLS list and run
/// **before** this scalar cutoff in the matvec dispatch — they let
/// a user pin specific weight tensors (e.g. all `ffn_*`) to CPU
/// even when the layer would otherwise route to GPU.
#[inline]
pub fn gpu_active_for_current_layer() -> bool {
    // A DEVICE_LOST is terminal (the SYCL context is gone). Route every
    // layer to CPU for the rest of the session so the flash-attention USM
    // paths (and anything else gated here) stop hitting the dead device —
    // the packed-matvec dispatch is disabled separately in
    // `packed_kind_disabled`.
    if rustllama_kernels_sycl::device_lost() {
        return false;
    }
    current_layer_idx() < n_gpu_layers()
}

thread_local! {
    /// Per-thread list of `[inference].placement.overrides`
    /// patterns whose `device = "cpu"`. The matvec dispatch
    /// helpers (`try_matvec_tensor_usm_f32` + batched variant)
    /// check tensor names against this list via
    /// [`tensor_forced_to_cpu`]; a match forces the CPU path even
    /// when the layer's `n_gpu_layers` cutoff says GPU.
    ///
    /// V1 matching is **substring**: pattern `"ffn"` matches any
    /// tensor name containing `"ffn"` (e.g. `blk.5.ffn_gate.weight`).
    /// The plan's regex-style examples like `"ffn.*"` work as
    /// substrings of normal tensor names because `.*` chars don't
    /// appear in GGUF names — a user who writes `"ffn"` gets the
    /// same matches with a clearer intent. A future regex upgrade
    /// is a one-line swap of `name.contains(pattern)` for a
    /// `Regex::is_match` call.
    static CPU_FORCE_PATTERNS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Set the per-thread CPU-force pattern list. Engine calls this
/// at the start of each generate / chat call with the patterns
/// pulled from `[inference].placement.overrides` (filtered to
/// entries with `device = "cpu"`). Empty list disables override
/// matching entirely — every dispatch falls through to the
/// scalar `n_gpu_layers` cutoff.
pub fn set_cpu_force_patterns(patterns: Vec<String>) {
    CPU_FORCE_PATTERNS.with(|c| *c.borrow_mut() = patterns);
}

/// Whether `tensor_name` matches any CPU-force pattern in the
/// per-thread list. Called by `try_matvec_tensor_usm_f32` (and
/// the batched variant) BEFORE the `n_gpu_layers` cutoff check.
/// V1 matching is substring; see [`set_cpu_force_patterns`] for
/// the rationale.
pub fn tensor_forced_to_cpu(tensor_name: &str) -> bool {
    // (A routed expert that MoE expert placement keeps in host memory is recognized by
    // address, in [`weight_forced_to_cpu`]: names repeat across loaded models.)
    // Phase 5 heat plan (installed only post-tune, on >=1 GPU): the plan is the
    // AUTHORITATIVE per-tensor CPU-vs-GPU decision and flows through THIS
    // existing gate rather than a parallel mechanism. When a plan is installed
    // it is the SOLE authority (the engine folds any user CPU-overrides + the
    // MoE experts→CPU split into it at build time), so we early-return here and
    // skip the legacy MoE/pattern rules below. A tensor the plan does not
    // assign to a GPU device is a CPU-tier tensor. Inert (one atomic load,
    // skipped) when no plan is installed → byte-identical to before.
    if multi_gpu_plan_active() {
        if let Some(plan) = multi_gpu_plan() {
            return plan.device_for(tensor_name, current_layer_idx()).is_none();
        }
    }
    // G8: MoE attn-on-GPU / experts-on-CPU split. When
    // `RUSTLLAMA_MOE_EXPERTS_CPU=1`, the per-expert FFN weights
    // (`*ffn_gate_exps*`, `*ffn_up_exps*`, `*ffn_down_exps*`) and the
    // routing tensor (`*ffn_gate_inp*`) force back to CPU even on
    // GPU layers. Rationale: only top-K of N experts fire per token
    // (~3% at K=8, N=256), so pinning the cold majority to CPU saves
    // the iGPU's ~8 GB USM-shared budget for the hot path (attention).
    // Shared experts and dense FFN stay GPU-dispatch.
    if moe_experts_cpu_enabled() && is_moe_expert_weight(tensor_name) {
        return true;
    }
    CPU_FORCE_PATTERNS.with(|c| {
        let patterns = c.borrow();
        patterns
            .iter()
            .any(|p| !p.is_empty() && tensor_name.contains(p.as_str()))
    })
}

/// G8: routed-experts-on-CPU placement flag. Initialized once from
/// `RUSTLLAMA_MOE_EXPERTS_CPU`, then mutable via
/// [`set_moe_experts_cpu`] so the tuner sweep can A/B placement modes
/// on a live engine and `[inference].moe_placement = "auto"` can
/// resolve from the tuner cache at load.
fn moe_experts_cpu_cell() -> &'static std::sync::atomic::AtomicBool {
    static ENABLED: std::sync::OnceLock<std::sync::atomic::AtomicBool> = std::sync::OnceLock::new();
    ENABLED.get_or_init(|| {
        std::sync::atomic::AtomicBool::new(
            std::env::var("RUSTLLAMA_MOE_EXPERTS_CPU")
                .ok()
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false),
        )
    })
}

pub fn moe_experts_cpu_enabled() -> bool {
    moe_experts_cpu_cell().load(std::sync::atomic::Ordering::Relaxed)
}

/// Toggle routed-experts-on-CPU placement at runtime. Takes effect
/// from the next token's dispatch (consulted per matvec via
/// [`tensor_forced_to_cpu`]).
pub fn set_moe_experts_cpu(enabled: bool) {
    moe_experts_cpu_cell().store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// q★-style CPU/GPU co-execution split for the routed-expert loop, in
/// permille of the top-K picks dispatched to the GPU while the rest
/// run on the CPU concurrently (FreeToken's bandwidth-adaptive
/// co-execution, resolved by measurement rather than the analytic
/// `m·BP/BH` formula — the tuner sweeps end-to-end decode throughput,
/// which folds transfer, dispatch overhead, and memory-bus contention
/// into one honest number; on shared-DRAM iGPUs the sweep is expected
/// to return `0`). `0` (default) disables the split path entirely.
fn moe_gpu_split_cell() -> &'static std::sync::atomic::AtomicU32 {
    static SPLIT: std::sync::OnceLock<std::sync::atomic::AtomicU32> = std::sync::OnceLock::new();
    SPLIT.get_or_init(|| {
        std::sync::atomic::AtomicU32::new(
            std::env::var("RUSTLLAMA_MOE_GPU_SPLIT_PERMILLE")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0)
                .min(1000),
        )
    })
}

pub fn moe_gpu_split_permille() -> u32 {
    moe_gpu_split_cell().load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_moe_gpu_split_permille(permille: u32) {
    moe_gpu_split_cell().store(permille.min(1000), std::sync::atomic::Ordering::Relaxed);
}

/// G7: MoE LRU expert-cache budget (bytes). Backing cell for
/// [`moe_expert_cache_max_bytes`] — initialized once from
/// `RUSTLLAMA_MOE_EXPERT_CACHE_MB`, then mutable via
/// [`set_moe_expert_cache_max_bytes`] so a budget planner can
/// hot-apply a revised cap without a process restart.
fn moe_expert_cache_cap_cell() -> &'static std::sync::atomic::AtomicU64 {
    static CAP: std::sync::OnceLock<std::sync::atomic::AtomicU64> = std::sync::OnceLock::new();
    CAP.get_or_init(|| {
        std::sync::atomic::AtomicU64::new(
            std::env::var("RUSTLLAMA_MOE_EXPERT_CACHE_MB")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0)
                .saturating_mul(1024 * 1024),
        )
    })
}

/// G7: MoE LRU expert-cache budget (MB env var, bytes returned).
/// The forward path pins the observed-hot experts' weight pages in
/// RAM up to this cap — see the expert-pin cache below. mmap +
/// OS page cache approximates LRU implicitly but is unaware of MoE
/// sparsity (~20% of experts handle ~80% of tokens); the explicit
/// cache catches more decode tokens without disk reads, especially
/// for MoE models that don't fit in RAM.
///
/// Returns the configured cap in bytes; `0` (default) means "no
/// explicit cache, rely on OS paging".
pub fn moe_expert_cache_max_bytes() -> u64 {
    moe_expert_cache_cap_cell().load(std::sync::atomic::Ordering::Relaxed)
}

/// Update the expert-cache budget at runtime. Shrinking does not
/// eagerly evict — the next `expert_pin_touch` over-budget check
/// trims the resident set lazily. `0` disables pinning (existing
/// pins remain until [`expert_pin_clear`] or eviction pressure).
pub fn set_moe_expert_cache_max_bytes(bytes: u64) {
    moe_expert_cache_cap_cell().store(bytes, std::sync::atomic::Ordering::Relaxed);
}

// ===========================================================================
// T3: typed load-option knobs (replace the config→env `set_var` bridges).
//
// Each cell initializes ONCE from its legacy `RUSTLLAMA_*` env var — so a
// bare `LlamaModel::load`, a unit test, or `doctor` with no `ContiguousEngine`
// still honors a user-set env var (back-compat) — and is then OVERRIDDEN by
// the engine's `LoadOptions::apply` at load from the typed, env-wins-resolved
// config value (the ONE place precedence lives is the CLI load path). Reads
// are a relaxed atomic load: no per-forward env parse, and crucially NO
// process-global `std::env::set_var` write (which races concurrent loads and
// is `unsafe` in edition 2024). These back the `accel::*()` getters that
// replaced the scattered `std::env::var("RUSTLLAMA_…")` reads for the
// config-mirroring feature/sizing knobs.
// ===========================================================================

/// What zero-copy weights default to when neither the env var nor the config key
/// says: ON when a CUDA GPU is active, OFF otherwise. With the weights resident on
/// the device the host copy is only an upload source, so mapping the file instead
/// of copying it is free at inference time and large at load — RTX 3070 Ti,
/// Qwen3-4B Q4_K_M: ready in 1.6 s instead of 18.6 s, 2.5 GB less private host
/// memory (the weights become reclaimable file pages), decode + prefill unchanged.
/// On Linux a CPU computes FASTER from the mapping than from a private copy: the
/// GGUF mapping is advised for 2 MiB pages (`rustllama_gguf::Gguf::open`), and the
/// page-cache folios a readahead fills lie better in physical memory than a heap
/// copy allocated among the loader's temporaries. CPU-only decode on a 10-core
/// Broadwell, copy (on 2 MiB pages) vs mapped: Qwen3-0.6B Q8_0 36.9 vs 39.6 tok/s
/// (42.8 from small folios), Qwen3-4B Q4_K_M 13.7 vs 14.6, Llama-3.2-3B Q4_K_M 16.2
/// vs 18.1 — so Linux maps whatever the device. A SYCL (Level Zero) or Metal GPU
/// holds the weights in its own buffers too — shared USM / unified-memory buffers,
/// host RAM on an integrated GPU — so a private copy was a SECOND resident copy of
/// the model there. Elsewhere CPU-only hosts keep copying (unmeasured with this
/// layout; force `zerocopy_weights = true` to map).
pub fn zerocopy_weights_default() -> bool {
    cuda_active() || usm_attn_enabled() || mlx_active() || cfg!(target_os = "linux")
}

/// `RUSTLLAMA_ZEROCOPY_WEIGHTS` — borrow raw quant tensors from the GGUF
/// mmap rather than copying to owned heap (pairs with keep-quant-raw). Unset ⇒
/// [`zerocopy_weights_default`].
fn zerocopy_weights_cell() -> &'static std::sync::atomic::AtomicBool {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicBool> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicBool::new(
            std::env::var("RUSTLLAMA_ZEROCOPY_WEIGHTS")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or_else(|_| zerocopy_weights_default()),
        )
    })
}

pub fn zerocopy_weights() -> bool {
    zerocopy_weights_cell().load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_zerocopy_weights(enabled: bool) {
    zerocopy_weights_cell().store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the env var or the config key DECIDED zero-copy (either way), as opposed
/// to the automatic default. An explicit `false` must survive the spill rule below.
fn zerocopy_explicit_cell() -> &'static std::sync::atomic::AtomicBool {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicBool> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicBool::new(std::env::var_os("RUSTLLAMA_ZEROCOPY_WEIGHTS").is_some())
    })
}

pub fn set_zerocopy_weights_explicit(explicit: bool) {
    zerocopy_explicit_cell().store(explicit, std::sync::atomic::Ordering::Relaxed);
}

/// The spill rule, pure: a private copy of a `file_bytes` model needs about that
/// much free RAM plus slack for the KV cache and scratch. If `avail_bytes` cannot
/// cover it, the copy would push the host into swap — and anonymous memory spills
/// by being WRITTEN to the pagefile, where a mapped model file spills by being
/// dropped and re-read. `u64::MAX` = free RAM unknown ⇒ no opinion.
pub fn zerocopy_spill_rule(file_bytes: u64, avail_bytes: u64) -> bool {
    let need = file_bytes
        .saturating_add(file_bytes / 4)
        .saturating_add(1 << 30);
    avail_bytes != u64::MAX && need > avail_bytes
}

/// Per-model half of the automatic zero-copy default, for hosts where the weights
/// stay in RAM (zero-copy otherwise off): map the file anyway when a private copy
/// would not fit in free RAM ([`zerocopy_spill_rule`]). The slower compute from
/// mapped pages is the smaller cost once the alternative is swapping. Never
/// overrides an explicit `zerocopy_weights = false` / `RUSTLLAMA_ZEROCOPY_WEIGHTS=0`.
pub fn zerocopy_wanted_for_spill(file_bytes: u64) -> bool {
    !zerocopy_weights()
        && !zerocopy_explicit_cell().load(std::sync::atomic::Ordering::Relaxed)
        && zerocopy_spill_rule(file_bytes, avail_phys_bytes())
}

/// `RUSTLLAMA_PREFILL_BATCHED` — route non-hybrid contiguous prefill through
/// the batched flash-prefill path. Truthy = non-empty, not "0", not "false".
fn prefill_batched_cell() -> &'static std::sync::atomic::AtomicBool {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicBool> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicBool::new(
            std::env::var("RUSTLLAMA_PREFILL_BATCHED")
                .map(|v| !v.is_empty() && v != "0" && v.to_ascii_lowercase() != "false")
                .unwrap_or(false),
        )
    })
}

pub fn prefill_batched() -> bool {
    prefill_batched_cell().load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_prefill_batched(enabled: bool) {
    prefill_batched_cell().store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// `model bench --no-head`: the batched prefill skips the LM head of its last row (the
/// logits come back zero), so its time is the layers' alone — what llama-bench's ppN
/// measures (its prompt runs compute no logits; ours, serving, take the first token
/// from that row, ~0.57 ms on Qwen3-4B's 151936-row Q6_K head on an RTX 3070 Ti).
/// Benchmark-only: nothing else sets it.
static BENCH_PREFILL_NO_HEAD: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub fn bench_prefill_no_head() -> bool {
    BENCH_PREFILL_NO_HEAD.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_bench_prefill_no_head(on: bool) {
    BENCH_PREFILL_NO_HEAD.store(on, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static HEAD_SKIPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While the returned guard lives, [`head_skipped`] says whether this forward skips its LM
/// head: a prompt's prefill (`n_rows > 1`) under [`bench_prefill_no_head`]. For the forwards
/// whose entry point serves prefill and decode alike (the `SeqModel`s, the hybrid's device
/// forwards); they set it at entry and test it where the head runs, so a chunked prefill's
/// last chunk (one row, say) still counts as prefill.
pub(crate) fn no_head_scope(n_rows: usize) -> NoHeadScope {
    let prev = HEAD_SKIPPED.with(|c| c.replace(n_rows > 1 && bench_prefill_no_head()));
    NoHeadScope(prev)
}

/// See [`no_head_scope`].
pub(crate) struct NoHeadScope(bool);

impl Drop for NoHeadScope {
    fn drop(&mut self) {
        HEAD_SKIPPED.with(|c| c.set(self.0));
    }
}

/// Whether the running forward skips its LM head ([`no_head_scope`]).
pub(crate) fn head_skipped() -> bool {
    HEAD_SKIPPED.with(|c| c.get())
}

/// `RUSTLLAMA_PREFILL_BATCHED_HYBRID` — hybrid chunk prefill with
/// grouped-expert execution. Same truthiness as `prefill_batched`.
fn prefill_batched_hybrid_cell() -> &'static std::sync::atomic::AtomicBool {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicBool> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicBool::new(
            std::env::var("RUSTLLAMA_PREFILL_BATCHED_HYBRID")
                .map(|v| !v.is_empty() && v != "0" && v.to_ascii_lowercase() != "false")
                .unwrap_or(false),
        )
    })
}

pub fn prefill_batched_hybrid() -> bool {
    prefill_batched_hybrid_cell().load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_prefill_batched_hybrid(enabled: bool) {
    prefill_batched_hybrid_cell().store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// `RUSTLLAMA_SSM_PREFILL_CHUNKED` — chunked-parallel SSM (DeltaNet)
/// prefill. Legacy env gate was `var_os(..).is_some()` (PRESENT = on, even
/// `"0"`); the tuner's SSM sweep now toggles this via the setter.
fn ssm_prefill_chunked_cell() -> &'static std::sync::atomic::AtomicBool {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicBool> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicBool::new(
            std::env::var_os("RUSTLLAMA_SSM_PREFILL_CHUNKED").is_some(),
        )
    })
}

pub fn ssm_prefill_chunked() -> bool {
    ssm_prefill_chunked_cell().load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_ssm_prefill_chunked(enabled: bool) {
    ssm_prefill_chunked_cell().store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// `RUSTLLAMA_HYBRID_KV_ANY` — honor a quantized hybrid KV dtype verbatim
/// (lift the load-time coercion to f32). Legacy env gate: PRESENT = on. Set
/// by the autotune kv-dtype sweep + by the serve/HTTP load when applying a
/// coherence-validated cache winner.
fn hybrid_kv_any_cell() -> &'static std::sync::atomic::AtomicBool {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicBool> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicBool::new(std::env::var_os("RUSTLLAMA_HYBRID_KV_ANY").is_some())
    })
}

pub fn hybrid_kv_any() -> bool {
    hybrid_kv_any_cell().load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_hybrid_kv_any(enabled: bool) {
    hybrid_kv_any_cell().store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// `RUSTLLAMA_KV_PERSIST_MB` — cap (MB) on the warm-restart KV sidecar; `0`
/// disables. Read by the engine at load/teardown.
fn kv_persist_mb_cell() -> &'static std::sync::atomic::AtomicU64 {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicU64> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicU64::new(
            std::env::var("RUSTLLAMA_KV_PERSIST_MB")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0),
        )
    })
}

pub fn kv_persist_mb() -> u64 {
    kv_persist_mb_cell().load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_kv_persist_mb(mb: u64) {
    kv_persist_mb_cell().store(mb, std::sync::atomic::Ordering::Relaxed);
}

/// `RUSTLLAMA_KV_PERSIST_INTERVAL_SECS` — F12 periodic-checkpoint cadence
/// (seconds). `0` (default) keeps the historical behavior: the warm-restart
/// sidecar is written only on graceful engine drop. A non-zero value makes the
/// engine also re-write the sidecar at request boundaries once this many
/// seconds have elapsed since the last write, so a hard kill mid-session keeps
/// all but the last interval of KV. Read at request boundaries (not hot-path).
fn kv_persist_interval_secs_cell() -> &'static std::sync::atomic::AtomicU64 {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicU64> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicU64::new(
            std::env::var("RUSTLLAMA_KV_PERSIST_INTERVAL_SECS")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0),
        )
    })
}

pub fn kv_persist_interval_secs() -> u64 {
    kv_persist_interval_secs_cell().load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_kv_persist_interval_secs(secs: u64) {
    kv_persist_interval_secs_cell().store(secs, std::sync::atomic::Ordering::Relaxed);
}

/// `RUSTLLAMA_LOCK_RAM_MB` — RAM-lock budget directive (`"auto"` | MB |
/// unset). Stored as the raw string; the engine's `pagelock` parses it.
/// Returns the engine-set override if present, else the legacy env var.
fn lock_ram_mb_override_cell() -> &'static std::sync::Mutex<Option<String>> {
    static C: std::sync::OnceLock<std::sync::Mutex<Option<String>>> = std::sync::OnceLock::new();
    C.get_or_init(|| std::sync::Mutex::new(None))
}

pub fn lock_ram_mb_directive() -> Option<String> {
    if let Ok(g) = lock_ram_mb_override_cell().lock() {
        if let Some(v) = g.as_ref() {
            return Some(v.clone());
        }
    }
    std::env::var("RUSTLLAMA_LOCK_RAM_MB").ok()
}

pub fn set_lock_ram_mb_directive(directive: String) {
    if let Ok(mut g) = lock_ram_mb_override_cell().lock() {
        *g = Some(directive);
    }
}

// ============================================================
// P16: autotune-axis + config-key setters (accel is the single `LoadOptions`
// surface; these forward to the crate that actually reads the knob).
// ============================================================

/// P16: apply the autotuned parallel-matvec crossover (M rows). Forwards to the
/// CPU-kernel cell that `matvec_f16_w_f32_a` + the packed-quant matvecs read.
pub fn set_parallel_matvec_crossover(m: u32) {
    rustllama_kernels_cpu::set_parallel_matvec_crossover(m as usize);
}

/// Current parallel-matvec crossover (for the sweep's save/restore).
pub fn parallel_matvec_crossover() -> u32 {
    rustllama_kernels_cpu::parallel_matvec_crossover_current() as u32
}

/// P16: apply the autotuned DeltaNet prefill chunk LENGTH. Forwards to the
/// CPU-kernel cell `delta_rule_prefill_chunked` reads.
pub fn set_ssm_chunk(len: u32) {
    rustllama_kernels_cpu::delta_net::set_ssm_chunk(len as usize);
}

/// Current DeltaNet prefill chunk length (for the sweep's save/restore).
pub fn ssm_chunk() -> u32 {
    rustllama_kernels_cpu::delta_net::ssm_chunk_current() as u32
}

// ============================================================
// P17: GPU DeltaNet chunked-prefill dispatch (the hybrid-model tok/s ceiling).
// ============================================================

/// Whether the GPU DeltaNet chunked prefill (`ssm:delta_net`) is on for the host hybrid
/// forward. **AUTOMATIC, no env var**, fail-closed: the on-device verdict
/// [`rustllama_tuner::VERDICT_SSM_DELTA_NET`] (banked by `tune --validate-kernels`:
/// `doctor --cuda-parity` / `--metal-parity` grade the kernel against the CPU chunked
/// reference; `--sycl-parity` also times it, copies included, against the CPU path the
/// forward runs otherwise and passes it only where it is faster — on an integrated GPU it
/// may not be), and an active CUDA / MLX GPU or a SYCL stream on this thread
/// ([`try_delta_net_chunk_prefill`] checks the last per call). When this is `false` the
/// hybrid DeltaNet forward is BYTE-IDENTICAL to the CPU path.
fn delta_net_chunk_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_SSM_DELTA_NET))
}

/// P17: run the Gated-DeltaNet chunked-prefill recurrence for ALL V-heads on the
/// GPU, returning `true` iff it ran and wrote `out` + `state`. Routes CUDA-first
/// (mirroring the matvec dispatch), else Apple MLX, else the SYCL USM path — the
/// one validatable here. Fail-closed: returns `false` (so the caller runs the
/// unchanged CPU per-head path) when the dispatch gate is off, no device is
/// present, a buffer allocation fails, or the kernel reports an error. Inputs are
/// head-major packed exactly as the CPU reference expects (`q`/`k` already
/// L2-normed, `q` pre-scaled; `g` the per-token log-decay; `beta` already
/// sigmoid'd); `state` is read as the incoming per-head recurrent state and
/// overwritten with the post-sequence state.
#[allow(clippy::too_many_arguments)]
pub fn try_delta_net_chunk_prefill(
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
) -> bool {
    if !delta_net_chunk_enabled() {
        return false;
    }
    if n_heads == 0 || seq_len == 0 || head_qk_dim == 0 || head_v_dim == 0 {
        return false;
    }
    debug_assert_eq!(q.len(), n_heads * seq_len * head_qk_dim);
    debug_assert_eq!(k.len(), n_heads * seq_len * head_qk_dim);
    debug_assert_eq!(v.len(), n_heads * seq_len * head_v_dim);
    debug_assert_eq!(g.len(), n_heads * seq_len);
    debug_assert_eq!(beta.len(), n_heads * seq_len);
    debug_assert_eq!(state.len(), n_heads * head_qk_dim * head_v_dim);
    debug_assert_eq!(out.len(), n_heads * seq_len * head_v_dim);

    // CUDA first (mirrors the CUDA-first matvec dispatch) — write-blind, pod-
    // validated. The host-copy wrapper uploads/runs/downloads internally.
    if cuda_active() {
        return ck::delta_net_chunk_f32(
            q,
            k,
            v,
            g,
            beta,
            state,
            out,
            n_heads,
            seq_len,
            head_qk_dim,
            head_v_dim,
            chunk_len,
        )
        .is_ok();
    }
    // Apple MLX (unified memory) — write-blind, Mac-validated.
    if mlx_active() {
        return mk::delta_net_chunk_f32(
            q,
            k,
            v,
            g,
            beta,
            state,
            out,
            n_heads,
            seq_len,
            head_qk_dim,
            head_v_dim,
            chunk_len,
        )
        .is_ok();
    }

    // SYCL: the thread's stream (the forward's), USM buffers on it.
    if !sycl_healthy() {
        return false;
    }
    SYCL_STREAM.with(|slot| {
        let slot = slot.borrow();
        let Some(stream) = slot.as_ref() else {
            return false;
        };
        let bufs = (
            sk::SyclSharedBuffer::<f32>::alloc(stream, q.len()),
            sk::SyclSharedBuffer::<f32>::alloc(stream, k.len()),
            sk::SyclSharedBuffer::<f32>::alloc(stream, v.len()),
            sk::SyclSharedBuffer::<f32>::alloc(stream, g.len()),
            sk::SyclSharedBuffer::<f32>::alloc(stream, beta.len()),
            sk::SyclSharedBuffer::<f32>::alloc(stream, state.len()),
            sk::SyclSharedBuffer::<f32>::alloc(stream, out.len()),
        );
        let (mut qb, mut kb, mut vb, mut gb, mut bb, mut sb, mut ob) = match bufs {
            (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f), Ok(gg)) => (a, b, c, d, e, f, gg),
            _ => return false,
        };
        qb.as_mut_slice().copy_from_slice(q);
        kb.as_mut_slice().copy_from_slice(k);
        vb.as_mut_slice().copy_from_slice(v);
        gb.as_mut_slice().copy_from_slice(g);
        bb.as_mut_slice().copy_from_slice(beta);
        sb.as_mut_slice().copy_from_slice(state); // incoming recurrent state
                                                  // SAFETY: seven live USM allocations on `stream`, sized to the slices above; the
                                                  // kernel `.wait()`s before returning.
        let res = unsafe {
            sk::delta_net_chunk_f32_usm_raw(
                stream,
                qb.as_ptr(),
                kb.as_ptr(),
                vb.as_ptr(),
                gb.as_ptr(),
                bb.as_ptr(),
                sb.as_mut_ptr(),
                ob.as_mut_ptr(),
                n_heads as u32,
                seq_len as u32,
                head_qk_dim as u32,
                head_v_dim as u32,
                chunk_len as u32,
            )
        };
        match res {
            Ok(()) => {
                out.copy_from_slice(ob.as_slice());
                state.copy_from_slice(sb.as_slice());
                true
            }
            Err(_) => false,
        }
    })
}

/// P16: apply `[inference].lock_usm`. Forwards to the SYCL USM-pin gate.
pub fn set_lock_usm(on: bool) {
    sk::set_lock_usm(on);
}

/// P16: apply `[inference].lock_usm_mb`. Forwards to the SYCL USM-pin budget.
pub fn set_lock_usm_mb(mb: u64) {
    sk::set_lock_usm_mb(mb);
}

// --- P16: paged-KV eviction config cells --------------------------------------
// The paged evictor (`paged_kv_cache::Evictor`) used to read three env vars
// directly; they are now `[inference]` config keys surfaced through these cells.
// Each cell INITIALIZES from its legacy `RUSTLLAMA_KV_*` env var on first read
// (so a bare load / a user-set env var keeps working), and the serve/HTTP load
// overrides via the setter with the env-wins-resolved config value. Sentinel
// encoding: `0` = "unset" for the window/hitter cells (matches the old
// `filter(|&n| n > 0)`); `u32::MAX` = "unset" for the sink cell (so an explicit
// `0` sink is distinguishable from "use the default 4").

fn kv_sliding_window_cell() -> &'static std::sync::atomic::AtomicU32 {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicU32> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicU32::new(
            std::env::var("RUSTLLAMA_KV_SLIDING_WINDOW")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(0),
        )
    })
}

fn kv_heavy_hitter_cell() -> &'static std::sync::atomic::AtomicU32 {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicU32> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicU32::new(
            std::env::var("RUSTLLAMA_KV_HEAVY_HITTER")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(0),
        )
    })
}

fn kv_heavy_sink_cell() -> &'static std::sync::atomic::AtomicU32 {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicU32> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicU32::new(
            std::env::var("RUSTLLAMA_KV_HEAVY_SINK")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(u32::MAX),
        )
    })
}

/// Sliding-window retention (token positions); `None` = off (unbounded).
pub fn kv_sliding_window() -> Option<u32> {
    match kv_sliding_window_cell().load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

/// Heavy-hitter recent-keep (token positions); `None` = off.
pub fn kv_heavy_hitter() -> Option<u32> {
    match kv_heavy_hitter_cell().load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

/// Heavy-hitter sink block size (token positions); `None` = use the policy
/// default (4).
pub fn kv_heavy_sink() -> Option<u32> {
    match kv_heavy_sink_cell().load(std::sync::atomic::Ordering::Relaxed) {
        u32::MAX => None,
        n => Some(n),
    }
}

pub fn set_kv_sliding_window(v: Option<u32>) {
    kv_sliding_window_cell().store(v.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
}

pub fn set_kv_heavy_hitter(v: Option<u32>) {
    kv_heavy_hitter_cell().store(v.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
}

pub fn set_kv_heavy_sink(v: Option<u32>) {
    kv_heavy_sink_cell().store(v.unwrap_or(u32::MAX), std::sync::atomic::Ordering::Relaxed);
}

// P1 context shift. `RUSTLLAMA_CONTEXT_SHIFT=1` (or the `[inference]
// .context_shift` config key via the load path) enables llama.cpp-style
// generation past `ctx_size`: on overflow the first `context_shift_keep`
// positions are kept, a chunk after them is dropped, and the retained K is
// re-RoPE'd down to stay contiguous. OFF by default ⇒ the historic
// `PromptTooLong` / hard-stop behavior is byte-identical.
fn context_shift_cell() -> &'static std::sync::atomic::AtomicBool {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicBool> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicBool::new(
            std::env::var("RUSTLLAMA_CONTEXT_SHIFT")
                .ok()
                .map(|v| {
                    let v = v.trim();
                    v == "1" || v.eq_ignore_ascii_case("true")
                })
                .unwrap_or(false),
        )
    })
}

fn context_shift_keep_cell() -> &'static std::sync::atomic::AtomicU32 {
    static C: std::sync::OnceLock<std::sync::atomic::AtomicU32> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::sync::atomic::AtomicU32::new(
            std::env::var("RUSTLLAMA_CONTEXT_SHIFT_KEEP")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(DEFAULT_CONTEXT_SHIFT_KEEP),
        )
    })
}

/// Default number of leading positions retained across a context shift (the
/// system/BOS prefix). Small + safe; a request's own `context_shift_keep`
/// config key overrides it.
pub const DEFAULT_CONTEXT_SHIFT_KEEP: u32 = 4;

/// Whether context-shift (generate past `ctx_size`) is enabled.
pub fn context_shift_enabled() -> bool {
    context_shift_cell().load(std::sync::atomic::Ordering::Relaxed)
}

/// Number of leading positions to keep across a context shift.
pub fn context_shift_keep() -> u32 {
    context_shift_keep_cell().load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_context_shift(enabled: bool) {
    context_shift_cell().store(enabled, std::sync::atomic::Ordering::Relaxed);
}

pub fn set_context_shift_keep(keep: u32) {
    context_shift_keep_cell().store(keep, std::sync::atomic::Ordering::Relaxed);
}

/// `RUSTLLAMA_MEMORY_BUDGET` — `"auto"` enables the load-time expert-cache
/// budget planner. Override-or-env, same precedence as the other knobs.
fn memory_budget_override_cell() -> &'static std::sync::Mutex<Option<String>> {
    static C: std::sync::OnceLock<std::sync::Mutex<Option<String>>> = std::sync::OnceLock::new();
    C.get_or_init(|| std::sync::Mutex::new(None))
}

pub fn memory_budget_directive() -> Option<String> {
    if let Ok(g) = memory_budget_override_cell().lock() {
        if let Some(v) = g.as_ref() {
            return Some(v.clone());
        }
    }
    std::env::var("RUSTLLAMA_MEMORY_BUDGET").ok()
}

pub fn set_memory_budget_directive(directive: String) {
    if let Ok(mut g) = memory_budget_override_cell().lock() {
        *g = Some(directive);
    }
}

/// Debug-only forward-pass layer cap `RUSTLLAMA_MAX_LAYERS` — parsed ONCE
/// (was re-parsed in ~11 copy-pasted forward sites in `llama_arch`). `None`
/// ⇒ run every layer. Stays env-driven (a debug lever, not a config mirror);
/// this just de-duplicates the parse behind an `OnceLock`.
pub fn max_layers_cap() -> Option<usize> {
    static C: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("RUSTLLAMA_MAX_LAYERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
    })
}

thread_local! {
    /// T5d — early-exit draft depth for self-speculative decoding. When `Some(L)`,
    /// the DENSE single-token forward (`forward_one_with_scratch_inner`) runs only
    /// layers `0..L` then the usual final-norm + lm_head, producing draft logits
    /// from an intermediate hidden. `None` (default) ⇒ full depth, byte-identical
    /// to the classic forward. The engine sets it around each self-spec draft
    /// phase on the worker thread and clears it immediately after, so the
    /// full-depth verify forward (same thread, next closure) always sees `None`.
    /// Only the dense forward reads it — hybrid / MLA forwards ignore it.
    static EARLY_EXIT_LAYER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// T5d — set the early-exit draft depth (dense self-speculation). See
/// [`EARLY_EXIT_LAYER`]. `None` restores full depth.
pub fn set_early_exit_layer(layer: Option<usize>) {
    EARLY_EXIT_LAYER.with(|c| c.set(layer));
}

/// T5d — current early-exit draft depth, or `None` for full depth.
pub fn early_exit_layer() -> Option<usize> {
    EARLY_EXIT_LAYER.with(|c| c.get())
}

/// MoE tiered-expert engine: `true` once experts were promoted to device memory
/// this load (set by the trigger in the engine when `promote_experts_to_device`
/// moved ≥1 expert). Read by MoE-aware placement (`per_layer_weight_bytes`
/// excludes the per-expert weights from the VRAM-fit layer budget, since the
/// tier sizes them separately) and by the dispatch (`expert_forced_cpu` routes
/// NON-promoted expert views to CPU so a now-GPU-placed layer's un-promoted
/// experts don't cache-upload and blow the VRAM budget). Process-global;
/// default off, so non-tier runs behave exactly as before.
static MOE_TIER_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn moe_tier_active() -> bool {
    MOE_TIER_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_moe_tier_active(active: bool) {
    MOE_TIER_ACTIVE.store(active, std::sync::atomic::Ordering::Relaxed);
}

/// Route a NON-promoted MoE expert view to CPU when the tiered engine is active.
/// MoE-aware placement excludes expert weights from the layer VRAM budget, so a
/// MoE layer can be "GPU-placed" for its attention while most experts are NOT
/// in VRAM; those un-promoted experts must run on CPU rather than cache-upload
/// on demand (which would overrun the budget). A PROMOTED expert is
/// `Storage::Device` (residency != Cpu) → NOT forced (the device-resident fast
/// path runs it on GPU). Matches the per-expert view naming from
/// `moe::expert_view` (`…ffn_{gate,up,down}_exps.weight.e{idx}`). Inert unless
/// the tier is active, so default dispatch is unchanged.
#[inline]
fn expert_forced_cpu(w: &Tensor) -> bool {
    moe_tier_active()
        && w.storage.residency() == rustllama_tensor::DeviceBackend::Cpu
        && w.name.contains("_exps.weight.e")
}

/// Drain pending CUDA work on device 0 — including the async managed-memory
/// prefetches [`upload_bytes_to_cuda_managed`] issues during expert promotion —
/// so promoted expert pages are device-resident before inference rather than
/// fault-migrating during the first decode steps. Called once at the end of
/// `promote_experts_to_device`. No-op off CUDA.
pub fn cuda_sync_device() {
    if cuda_active() {
        let _ = ck::device_sync(0);
    }
}

/// True when the active GPU shares system RAM — an integrated SYCL GPU (Iris Xe: its USM
/// K/V mirror and weight copy are host memory) or an Apple GPU (unified memory) — so the
/// AUTO-context fit charges those copies to RAM. False on CUDA, a dedicated SYCL GPU, and
/// with no GPU dispatch at all.
pub fn unified_memory_gpu_active() -> bool {
    if cuda_active() {
        // A CUDA GPU without memory of its own (DGX Spark's GB10, Jetson / Thor): the
        // device mirror and the device copy of the weights come out of system RAM too.
        static UMA: OnceLock<bool> = OnceLock::new();
        return *UMA.get_or_init(|| ck::device_is_unified(0));
    }
    if mlx_active() {
        return true;
    }
    usm_attn_enabled()
        && first_enabled_sycl_device_index()
            .and_then(|i| sk::device_info(i).ok())
            .is_some_and(|d| d.is_integrated)
}

/// True where a model's f16 K/V cache is allocated in shared USM and the SYCL decode /
/// prefill blocks attend over it IN PLACE ([`HostKvRows::Dev16`]): an integrated SYCL GPU
/// (no CUDA / Metal device active), whose shared USM is the same host memory. Elsewhere
/// the blocks keep a device mirror of their own, seeded from the host cache and written
/// back to it — on an iGPU that was a second full copy of the K/V in the same RAM
/// (Qwen3-0.6B at 8K positions: ~0.9 GB) and a host write-back of every row.
/// `RUSTLLAMA_SYCL_UNIFIED_KV=0|1` overrides.
pub fn sycl_unified_kv() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(
        || match std::env::var("RUSTLLAMA_SYCL_UNIFIED_KV").as_deref() {
            Ok("0") => false,
            Ok("1") => !cuda_active() && !mlx_active() && usm_attn_enabled(),
            _ => !cuda_active() && !mlx_active() && unified_memory_gpu_active(),
        },
    )
}

/// True where a model's f32 / f16 K/V cache slabs are Metal-bindable host memory (no-copy
/// buffers over anonymous pages, `rustllama_kernels_mlx::MlxHostBuf`) and the Metal decode /
/// prefill blocks attend over them IN PLACE ([`HostKvRows::Dev32`] / [`HostKvRows::Dev16`]):
/// an Apple GPU shares the host's memory, so the f32 mirrors the blocks kept beside the host
/// cache were a second full copy of the K/V in the same RAM (allocated whole, at `max_ctx`
/// positions), seeded from it and written back to it a row at a time. Off every other GPU.
/// `RUSTLLAMA_MLX_UNIFIED_KV=0` keeps the mirrors.
pub fn mlx_unified_kv() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| std::env::var("RUSTLLAMA_MLX_UNIFIED_KV").map_or(true, |v| v != "0"))
        && mlx_active()
}

/// VRAM (bytes) of the first enabled DEDICATED (non-integrated) SYCL device, for
/// the MoE tier auto-enable on a SYCL box with no NVIDIA GPU (Intel Arc/PVC).
/// `None` on an integrated iGPU (Iris Xe — its "VRAM" is a shared-LPDDR aperture,
/// so promoting experts to USM there is a host-backed no-op), when no SYCL device
/// is enabled, or when the VRAM query fails. Total VRAM is used as the free-VRAM
/// proxy (no SYCL free query exists); promotion happens before the weight upload
/// so ~all of it is free, and USM device-alloc failure stops promotion
/// gracefully. WRITE-BLIND: no dedicated-SYCL hardware available to validate.
pub fn sycl_dedicated_vram_bytes() -> Option<u64> {
    let idx = first_enabled_sycl_device_index()?;
    let info = sk::device_info(idx).ok()?;
    if info.is_integrated {
        return None;
    }
    let bytes = info.vram_mb().saturating_mul(1024 * 1024);
    (bytes > 0).then_some(bytes)
}

/// Outcome of [`sycl_tier_self_check`].
#[derive(Debug, Clone)]
pub enum SyclTierCheck {
    /// Not applicable on this host — the detail says why. Never a failure: the
    /// tiered-expert engine promotes ONLY into dedicated SYCL VRAM, so it is a
    /// no-op on CUDA (validated separately), integrated iGPUs, Apple MLX
    /// unified memory, and CPU-only boxes.
    Skip(String),
    /// Ran: the promoted (device-resident) expert matvec matched the CPU
    /// reference within tolerance.
    Pass { cos: f64, max_rel: f64 },
    /// Ran but the promoted expert matvec DISAGREED with the CPU reference —
    /// a real bug in the SYCL promotion / device-resident dispatch plumbing.
    Miscompute { cos: f64, max_rel: f64 },
}

/// End-to-end self-check of the MoE tiered-expert PROMOTION path on a dedicated
/// SYCL GPU (Intel Arc / PVC) — the one tier backend with no hardware on the
/// author's box, so it ships WRITE-BLIND and this harness settles it on the
/// user's Arc. The kernel it runs (USM-resident packed matvec) is already
/// covered by `doctor --sycl-parity`; what this adds is the PLUMBING the tier
/// uniquely exercises: `upload_bytes_to_device` producing a `Storage::
/// Device(Sycl)` USM buffer, and the matvec dispatch auto-detecting that
/// promoted pointer and running it ABOVE the `n_gpu_layers` layer cutoff.
///
/// Method: synthesize a Q4_K expert weight, promote it exactly as the tier does,
/// run the real device-resident dispatch (`try_matvec_tensor_usm_f32`), and
/// grade vs a CPU reference dequantized from the SAME bytes — so the grade
/// reflects dispatch correctness, not quantization loss. SKIPs cleanly off
/// dedicated-SYCL hardware (the gate is the exact `sycl_dedicated_vram_bytes`
/// the tier auto-enables behind), so on an integrated / CUDA / MLX / CPU box it
/// reports why and does nothing.
pub fn sycl_tier_self_check() -> SyclTierCheck {
    // Gate on the EXACT condition the tier promotes behind. CUDA has its own
    // on-device validation (`--cuda-parity` + model runs); MLX unified and
    // integrated iGPUs promote nothing (host-backed USM), so there is no
    // device-resident path to check.
    if cuda_active() {
        return SyclTierCheck::Skip(
            "CUDA active — the tier's CUDA path is validated by --cuda-parity + model runs".into(),
        );
    }
    if sycl_dedicated_vram_bytes().is_none() {
        return SyclTierCheck::Skip(
            "no dedicated SYCL GPU (the tier is a no-op on integrated / MLX-unified / CPU)".into(),
        );
    }
    // Model-realistic per-expert gate matvec; Q4_K needs K % 256 == 0.
    let (m, k) = (512usize, 2048usize);
    let n = m * k;
    // Deterministic pseudo-random f32 weights + activation (small magnitude so
    // the reference stays finite); no RNG dependency.
    let w_f32: Vec<f32> = (0..n)
        .map(|i| (((i as i64).wrapping_mul(2_654_435_761) % 2000) as f32 - 1000.0) * 0.001)
        .collect();
    let x: Vec<f32> = (0..k)
        .map(|j| (((j as i64).wrapping_mul(40_503) % 1000) as f32 - 500.0) * 0.002)
        .collect();
    // Encode to Q4_K, then dequantize the SAME bytes for the reference so the
    // grade isolates kernel/plumbing correctness from quant loss.
    let mut w_bytes = vec![0u8; (n / 256) * 144];
    rustllama_gguf::encode_k::encode_q4_k(&w_f32, &mut w_bytes);
    let mut w_deq = vec![0f32; n];
    rustllama_gguf::dequant::dequant_q4_k(&w_bytes, &mut w_deq);
    let mut ref_out = vec![0f32; m];
    for mi in 0..m {
        let mut acc = 0f64;
        for kj in 0..k {
            acc += w_deq[mi * k + kj] as f64 * x[kj] as f64;
        }
        ref_out[mi] = acc as f32;
    }
    // Build the CPU Q4_K tensor, then promote it to the device via the REAL
    // tier producer (`upload_bytes_to_device` → `Storage::Device(Sycl)`).
    let shape: Vec<u64> = vec![m as u64, k as u64];
    let mut w = Tensor {
        device: rustllama_tensor::Device::Cpu,
        dtype: Dtype::Q4_KRaw,
        strides: rustllama_tensor::contiguous_strides(&shape),
        shape,
        storage: rustllama_tensor::Storage::CpuOwned(w_bytes.into()),
        name: "sycl-tier-probe".into(),
        // Physical row-major [out=m, in=k].
        dim_order: rustllama_tensor::DimOrder::RowMajor,
    };
    let Some(dev) = upload_bytes_to_device(w.storage.as_bytes()) else {
        return SyclTierCheck::Skip(
            "upload_bytes_to_device returned None (device USM alloc unavailable)".into(),
        );
    };
    w.storage = dev;
    if !matches!(
        w.storage.device_backend(),
        Some((rustllama_tensor::DeviceBackend::Sycl, _))
    ) {
        return SyclTierCheck::Skip("promoted storage is not Device(Sycl)".into());
    }
    // The device-resident matvec needs the thread-local USM context populated
    // first (it does not lazily init). Minimal dims — the matvec sizes its own
    // scratch; the cfg only sizes the (here unused) attention KV mirror.
    if !prepare_usm_context(1, 1, 1, 128, 16) {
        return SyclTierCheck::Skip(
            "prepare_usm_context failed (usm_attn disabled or SYCL context init failed)".into(),
        );
    }
    let mut gpu_out = vec![0f32; m];
    if !try_matvec_tensor_usm_f32(&w, &x, &mut gpu_out, m, k) {
        return SyclTierCheck::Skip(
            "device-resident matvec did not run (dispatch declined the promoted tensor)".into(),
        );
    }
    // Grade: cosine similarity + max relative error vs the CPU reference.
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    let mut max_rel = 0f64;
    for i in 0..m {
        let a = gpu_out[i] as f64;
        let b = ref_out[i] as f64;
        dot += a * b;
        na += a * a;
        nb += b * b;
        let denom = b.abs().max(1e-6);
        max_rel = max_rel.max((a - b).abs() / denom);
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    // Q4_K kernel vs an f32 reference over the SAME bytes is a faithful
    // dequant+FMA, so the agreement is tight (only FMA reassociation differs).
    if cos >= 0.999 && max_rel <= 0.05 {
        SyclTierCheck::Pass { cos, max_rel }
    } else {
        SyclTierCheck::Miscompute { cos, max_rel }
    }
}

/// Reset all process-global / per-thread GPU device state tied to the PREVIOUS
/// model, at the start of loading a new one. The matvec weight caches
/// (CUDA/MLX) key by the weight's HOST byte address, which the allocator reuses
/// across model reloads — so without this a new model can hit a stale cache
/// entry and run a kernel against the old model's (wrong-sized) device buffer →
/// illegal memory access, or the never-freed entries pile up until VRAM OOMs
/// (both observed on the `tune --kv-dtype` per-candidate reload). The
/// flash-attention KV mirrors (`CUDA_ATTN`/`MLX_ATTN`/`USM_ATTN` thread-locals)
/// hold per-layer device buffers for the old model's shape; free them too, bump
/// the KV staleness epoch, and clear the MoE-tier flag (this model re-arms it if
/// it promotes). Idempotent + cheap on a first/only load (empty caches). For a
/// concurrently-serving other model this evicts its cached weights, which it
/// simply re-uploads on its next matvec (correctness preserved; minor churn).
pub fn reset_device_caches_for_new_model() {
    apply_cpu_w8a8_verdicts();
    // EVERY device's cache, not just the default one: a cached weight is keyed by host
    // address + size, so a new model's tensor at an address the last one used would be
    // served the old weights on a pipeline stage's (or TP / EP) GPU.
    for cache in cuda_caches_built() {
        if let Ok(mut g) = cache.lock() {
            g.clear();
        }
    }
    if let Some(cache) = mlx_cache() {
        if let Ok(mut g) = cache.lock() {
            g.clear();
        }
    }
    clear_cuda_attn_context();
    clear_mlx_attn_context();
    clear_usm_attn_context();
    usm_attn_kv_epoch_bump();
    paged_mirror_reset();
    paged_sycl_mirror_reset();
    paged_mlx_mirror_reset();
    set_moe_tier_active(false);
    delta_net_reset_device();
    tp_row_slice_cache_reset();
}

/// Give the device memory of an UNLOADED model back (a server unloaded or idle-expired
/// it and its last request has finished). Device weight copies are keyed by host
/// address and were only cleared by the next load: until then an unloaded model's
/// weights — and, with nothing loaded, the K/V mirrors sized for it — kept their VRAM
/// (Qwen3-4B at a 32K window: 7.2 GB on an 8 GB card, after the unload).
///
/// `others_loaded`: every CUDA / MLX weight cache is cleared — the models still served
/// upload their weights again on their next request, as after any load — and the
/// mirrors stay for them. The caller must hold those models' requests off while this
/// runs (a captured graph or an in-flight kernel reads the weights it frees). With
/// nothing loaded, everything goes: weights, mirrors, scratch, captured graphs, the
/// paged / attention device state.
pub fn release_device_memory(others_loaded: bool) {
    for cache in cuda_caches_built() {
        if let Ok(mut g) = cache.lock() {
            if others_loaded {
                g.clear();
            } else {
                g.release_all();
            }
        }
    }
    if let Some(cache) = mlx_cache() {
        if let Ok(mut g) = cache.lock() {
            g.clear();
        }
    }
    if !others_loaded {
        reset_device_caches_for_new_model();
    }
}

// ===========================================================================
// GPU paged attention — Phase A: device-resident mirror of the paged KV pool.
//
// The paged KV store (`PagedKvStore.data`) is HOST RAM, so decode attention
// today gathers it to a host slab and runs on CPU (`gather_layer_shared`). This
// mirror is a CONTIGUOUS device slab with the EXACT same geometry as the host
// pool (`total_pages * page_stride` f32s), so `page → byte offset =
// page * page_stride * 4` is pure arithmetic and a shared (APC) prefix page is
// one slab slot — no copy-on-write, since KV is read-only during attention and a
// slot only ever writes its OWN freshly-allocated pages. The store's write path
// (`write_token` / `write_page`) syncs each written row/page here via an offset
// H2D copy — the same one-row H2D the contiguous decode mirror uses — so the
// device bytes stay byte-identical to the host pool. A later block-table
// flash-decode kernel (Phase B) reads directly from this slab.
//
// Fully INERT off-CUDA (the global stays `None`), so the host/SYCL path is
// byte-unchanged on a non-NVIDIA box. WRITE-BLIND here (no NVIDIA on the dev
// box) — validated on the pod.
// ===========================================================================
struct PagedKvDeviceMirror {
    slab: ck::CudaDeviceBuffer<'static>,
    // Reusable per-decode scratch (Phase C): the uploaded query, the sequence's
    // block table, and the attention output — lazily sized via `ensure_cuda_dev`
    // so the dispatch doesn't re-allocate per call. Declared before `stream`
    // (they borrow it) so field-drop order frees them before the stream.
    dev_q: Option<ck::CudaDeviceBuffer<'static>>,
    dev_block_table: Option<ck::CudaDeviceBuffer<'static>>,
    dev_out: Option<ck::CudaDeviceBuffer<'static>>,
    // Geometry mirror of `PagedKvStore` (paged_kv_store.rs): identical strides,
    // so a host cell and its device cell share the same element offset.
    page_stride: usize,
    layer_stride: usize,
    kv_stride: usize,
    head_stride: usize,
    head_dim: usize,
    n_kv_heads: u32,
    page_size: u32,
    n_layers: u32,
    total_pages: u32,
    // Owning stream, declared LAST so declaration-order field drop frees `slab`
    // (and the scratch buffers, which all borrow it) BEFORE the stream. HEAP-BOXED
    // so its address is PINNED across the moves of this mirror (into the struct
    // below, then into the global `Mutex`): `CudaDeviceBuffer` stores a back-
    // reference to the stream it was allocated against, and a by-value `CudaStream`
    // would be RELOCATED by those moves, dangling that reference → use-after-move
    // SIGSEGV on the first device copy. The box pins the stream so the ref survives.
    #[allow(dead_code)]
    stream: Box<ck::CudaStream>,
}

// SAFETY: like `CudaMatvecCache`, the mirror's raw device pointers are only ever
// touched under the `paged_mirror()` mutex (serialized access); the owned
// `CudaStream` is itself `Send`, and the device pointers never alias host
// memory — so moving the whole mirror across threads is sound.
unsafe impl Send for PagedKvDeviceMirror {}

fn paged_mirror() -> &'static Mutex<Option<PagedKvDeviceMirror>> {
    static M: OnceLock<Mutex<Option<PagedKvDeviceMirror>>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(None))
}

/// Allocate the device-resident paged-pool mirror (Phase A). Returns `false`
/// (⇒ the caller keeps the CPU gather path) off-CUDA, on a degenerate geometry,
/// or on alloc failure. The caller (the paged engine load) is expected to have
/// already free-VRAM-checked the slab and decided the mirror fits. Replaces any
/// prior mirror (so a reload re-sizes cleanly).
pub fn paged_mirror_init(
    total_pages: u32,
    n_layers: u32,
    n_kv_heads: u32,
    page_size: u32,
    head_dim: u32,
) -> bool {
    // Only where the block-table decode that reads it is on: the mirror costs a slab the
    // size of the host pool and 2 x n_kv_heads synchronous copies per token and layer, and
    // without the verdict nothing reads it (the SYCL / MLX mirrors gate the same way). The
    // parity probe drives the kernel directly, so the verdict does not need the mirror.
    if !cuda_active() || !dev_attn_paged_enabled() {
        return false;
    }
    if total_pages == 0 || n_layers == 0 || n_kv_heads == 0 || page_size == 0 || head_dim == 0 {
        return false;
    }
    let head_stride = (page_size as usize) * (head_dim as usize);
    let kv_stride = (n_kv_heads as usize) * head_stride;
    let layer_stride = 2usize * kv_stride;
    let page_stride = (n_layers as usize) * layer_stride;
    let Some(total_elems) = (total_pages as usize).checked_mul(page_stride) else {
        return false;
    };
    let Some(n_bytes) = total_elems.checked_mul(std::mem::size_of::<f32>()) else {
        return false;
    };
    let Some(stream) = ck::CudaStream::create(0) else {
        return false;
    };
    // HEAP-BOX the stream BEFORE allocating `slab` against it. `CudaDeviceBuffer`
    // stores a back-reference to the stream it was allocated on, and this mirror is
    // MOVED twice after construction (into the struct, then into the global
    // `Mutex`). A by-value `CudaStream` would be relocated by those moves, dangling
    // `slab`'s reference → SIGSEGV on the first H2D copy of the warmup prefill (the
    // Phase-A paged-mirror crash). The box's heap address survives every move.
    let stream = Box::new(stream);
    let Some(buf) = ck::CudaDeviceBuffer::alloc(&stream, n_bytes) else {
        return false;
    };
    // SAFETY: the `'_`→`'static` widening is sound because `buf` borrows the
    // HEAP-BOXED `stream` (a stable address), which this mirror owns and drops LAST
    // (declaration order) — so the stream outlives `slab` in BOTH address and
    // lifetime, across every move of the mirror.
    let slab = unsafe {
        std::mem::transmute::<ck::CudaDeviceBuffer<'_>, ck::CudaDeviceBuffer<'static>>(buf)
    };
    let mirror = PagedKvDeviceMirror {
        slab,
        dev_q: None,
        dev_block_table: None,
        dev_out: None,
        page_stride,
        layer_stride,
        kv_stride,
        head_stride,
        head_dim: head_dim as usize,
        n_kv_heads,
        page_size,
        n_layers,
        total_pages,
        stream,
    };
    match paged_mirror().lock() {
        Ok(mut g) => {
            *g = Some(mirror);
            true
        }
        Err(_) => false,
    }
}

/// Sync one freshly-written `(K, V)` token row into the device mirror (Phase A).
/// `k`/`v` are the full `n_kv_heads * head_dim` rows the store just wrote at
/// `(page, layer, pos_in_page)`; this does the matching per-head offset H2D
/// copies (byte-identical geometry to the host pool). INERT off-CUDA / when no
/// mirror is present. Called from `PagedKvStore::write_token`.
pub fn paged_mirror_write_token(layer: u32, page: u32, pos_in_page: u32, k: &[f32], v: &[f32]) {
    let Ok(mut g) = paged_mirror().lock() else {
        return;
    };
    let Some(m) = g.as_mut() else {
        return;
    };
    if page >= m.total_pages || layer >= m.n_layers || pos_in_page >= m.page_size {
        return;
    }
    let hd = m.head_dim;
    let nkv = m.n_kv_heads as usize;
    if k.len() != nkv * hd || v.len() != nkv * hd {
        return;
    }
    let base = (page as usize) * m.page_stride + (layer as usize) * m.layer_stride;
    let pos_off = (pos_in_page as usize) * hd;
    for h in 0..nkv {
        // kv_axis 0 = K, 1 = V (offset by `kv_stride`).
        let k_off = base + h * m.head_stride + pos_off;
        let v_off = base + m.kv_stride + h * m.head_stride + pos_off;
        let _ = m
            .slab
            .copy_from_host_at(k_off * 4, f32_slice_as_bytes(&k[h * hd..h * hd + hd]));
        let _ = m
            .slab
            .copy_from_host_at(v_off * 4, f32_slice_as_bytes(&v[h * hd..h * hd + hd]));
    }
}

/// Sync a whole promoted page (cold-tier promote via `write_page`) into the
/// mirror — `src` is exactly `page_stride` f32s. INERT off-CUDA / no mirror.
pub fn paged_mirror_write_page(page: u32, src: &[f32]) {
    let Ok(mut g) = paged_mirror().lock() else {
        return;
    };
    let Some(m) = g.as_mut() else {
        return;
    };
    if page >= m.total_pages || src.len() != m.page_stride {
        return;
    }
    let off = (page as usize) * m.page_stride;
    let _ = m.slab.copy_from_host_at(off * 4, f32_slice_as_bytes(src));
}

/// Drop the device mirror on model (re)load — mirrors the other
/// `reset_device_caches_for_new_model` resets so a reload never reuses a slab
/// sized/filled for the previous model.
pub fn paged_mirror_reset() {
    if let Ok(mut g) = paged_mirror().lock() {
        *g = None;
    }
}

// ===========================================================================
// GPU paged attention — unified mirror sync (Phases A/E/F).
//
// The paged KV store's write path calls these TWO functions (one per-token
// row, one per-promoted-page); each fans out to EVERY backend's device mirror
// of the pool: CUDA (the process-global slab from Phase A — it ignores the
// geometry args, having been sized at load), SYCL (a per-driver-thread USM
// slab lazily sized from the geometry on its first write — Phase E), and MLX
// (a per-driver-thread Metal slab — Phase F). Each arm is INERT unless its
// backend is active AND its paged-decode verdict passed, so on a box whose
// paged kernel isn't enabled this is a cheap no-op. The geometry args are
// byte-identical to `PagedKvStore`'s own strides, so every backend's slab is a
// 1:1 image of the host pool.
// ===========================================================================

/// Sync one freshly-written `(K, V)` token row into every backend's paged-pool
/// mirror. `k`/`v` are the full `n_kv_heads * head_dim` rows the store wrote at
/// `(page, layer, pos_in_page)`. See [`PagedKvStore::write_token`].
#[allow(clippy::too_many_arguments)]
pub fn paged_mirror_sync_row(
    total_pages: u32,
    n_layers: u32,
    n_kv_heads: u32,
    page_size: u32,
    head_dim: u32,
    layer: u32,
    page: u32,
    pos_in_page: u32,
    k: &[f32],
    v: &[f32],
) {
    // CUDA: the process-global mirror ignores the geometry (sized at load).
    paged_mirror_write_token(layer, page, pos_in_page, k, v);
    // SYCL: the thread-local USM mirror lazy-inits from the geometry.
    paged_sycl_mirror_sync_row(
        total_pages,
        n_layers,
        n_kv_heads,
        page_size,
        head_dim,
        layer,
        page,
        pos_in_page,
        k,
        v,
    );
    // MLX (Phase F): the thread-local Metal mirror lazy-inits from the geometry.
    paged_mlx_mirror_sync_row(
        total_pages,
        n_layers,
        n_kv_heads,
        page_size,
        head_dim,
        layer,
        page,
        pos_in_page,
        k,
        v,
    );
}

/// Sync a whole promoted page (cold-tier promote via `write_page`) into every
/// backend's paged-pool mirror. `src` is exactly `page_stride` f32s.
#[allow(clippy::too_many_arguments)]
pub fn paged_mirror_sync_page(
    total_pages: u32,
    n_layers: u32,
    n_kv_heads: u32,
    page_size: u32,
    head_dim: u32,
    page: u32,
    src: &[f32],
) {
    paged_mirror_write_page(page, src);
    paged_sycl_mirror_sync_page(
        total_pages,
        n_layers,
        n_kv_heads,
        page_size,
        head_dim,
        page,
        src,
    );
    paged_mlx_mirror_sync_page(
        total_pages,
        n_layers,
        n_kv_heads,
        page_size,
        head_dim,
        page,
        src,
    );
}

#[inline]
fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    // SAFETY: f32 is plain-old-data; reinterpret the slice's bytes read-only.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

/// Verdict gate for the CUDA block-table paged flash-decode (Phase C). On only
/// when CUDA is active AND `tune --validate-kernels` recorded a pass for
/// `attn:paged_decode_cuda` on this machine+model. Cached (`OnceLock`);
/// fail-closed (absent / false ⇒ the paged engine keeps the CPU gather path).
fn dev_attn_paged_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cuda_active() && verdict_enabled(rustllama_tuner::VERDICT_ATTN_PAGED_DECODE_CUDA)
    })
}

/// GPU paged attention (Phase C): run the block-table flash-decode for ONE
/// decode query of ONE layer against the device pool mirror, writing `[n_heads,
/// head_dim]` into `out`. Returns `false` (⇒ the caller keeps the CPU gather
/// path, byte-identical) when the verdict is off / CUDA inactive / a DEVICE_LOST
/// latched / no mirror present / a geometry mismatch / any alloc / upload /
/// launch / readback error. `q`/`out` are host `[n_heads*head_dim]`;
/// `block_table` is the sequence's physical page ids (`cache.pages()` as u32),
/// covering `ceil(kv_len / page_size)` logical blocks. `window`/`softcap` match
/// the CPU reference (0/0 = full causal, no cap).
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_decode_paged_cuda_f32(
    q: &[f32],
    out: &mut [f32],
    block_table: &[u32],
    layer_idx: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    window: i32,
    softcap: f32,
) -> bool {
    if !dev_attn_paged_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    let nh = n_heads as usize;
    let hd = head_dim as usize;
    if nh == 0 || hd == 0 || n_kv_heads == 0 || q.len() != nh * hd || out.len() != nh * hd {
        return false;
    }
    let Ok(mut g) = paged_mirror().lock() else {
        return false;
    };
    let Some(m) = g.as_mut() else {
        return false;
    };
    // Geometry must match the mirror the kernel indexes against.
    if layer_idx >= m.n_layers
        || hd != m.head_dim
        || n_kv_heads != m.n_kv_heads
        || n_heads % n_kv_heads != 0
    {
        return false;
    }
    let page_size = m.page_size as usize;
    let num_blocks = (kv_len as usize).div_ceil(page_size.max(1));
    if kv_len == 0 || block_table.len() < num_blocks {
        return false;
    }
    // Reusable scratch (lazily grown): Q, block table (i32), output.
    if !ensure_cuda_dev(&mut m.dev_q, &m.stream, nh * hd * 4)
        || !ensure_cuda_dev(&mut m.dev_out, &m.stream, nh * hd * 4)
        || !ensure_cuda_dev(&mut m.dev_block_table, &m.stream, num_blocks * 4)
    {
        return false;
    }
    // Upload Q.
    if m.dev_q
        .as_mut()
        .unwrap()
        .copy_from_host(f32_slice_as_bytes(q))
        .is_err()
    {
        return false;
    }
    // Upload the block table (u32 page ids reinterpreted as i32 — same bytes).
    let bt_bytes =
        unsafe { std::slice::from_raw_parts(block_table.as_ptr() as *const u8, num_blocks * 4) };
    if m.dev_block_table
        .as_mut()
        .unwrap()
        .copy_from_host(bt_bytes)
        .is_err()
    {
        return false;
    }
    // Gather raw device pointers (disjoint fields) and launch against the slab.
    let n_layers = m.n_layers as usize;
    let stream = &m.stream;
    let q_ptr = m.dev_q.as_ref().unwrap().as_ptr() as *const f32;
    let pool_ptr = m.slab.as_ptr() as *const f32;
    let bt_ptr = m.dev_block_table.as_ref().unwrap().as_ptr() as *const i32;
    let out_ptr = m.dev_out.as_mut().unwrap().as_mut_ptr() as *mut f32;
    // SAFETY: all four are live device pointers on `stream`, sized for the
    // shapes below; the wrapper synchronizes before returning, so the read-back
    // does not race the kernel.
    let launched = unsafe {
        ck::flash_attn_decode_paged_f32(
            stream,
            q_ptr,
            pool_ptr,
            bt_ptr,
            out_ptr,
            nh,
            n_kv_heads as usize,
            hd,
            layer_idx as usize,
            n_layers,
            page_size,
            kv_len as usize,
            window,
            softcap,
        )
    };
    // A launch error, or one the kernel latched (read and reset — the MLX twin does the
    // same): the caller keeps the CPU result.
    if launched.is_err() || ck::consume_error_count() != 0 {
        return false;
    }
    // Read the attention output back into the caller's host buffer.
    let out_bytes =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, nh * hd * 4) };
    m.dev_out.as_ref().unwrap().copy_to_host(out_bytes).is_ok()
}

// ===========================================================================
// GPU paged attention — Phase E (SYCL twin): a per-driver-thread USM mirror of
// the paged KV pool + its block-table flash-decode dispatch.
//
// The SYCL analogue of the CUDA `PagedKvDeviceMirror` above, with ONE structural
// difference forced by `sk::SyclStream` being `!Send`: this mirror CANNOT live
// behind a process-global `Mutex` like CUDA's. It is a `thread_local!` on the
// DRIVER thread (mirroring the existing `USM_ATTN` thread-local), lazy-built on
// the first `paged_mirror_sync_row` call — which carries the pool geometry — and
// read by the dispatch on that same thread (the paged engine's forward pass runs
// both the KV writes and the decode attention on one driver thread). The USM
// slab is `SyclSharedBuffer<f32>` (USM-shared ⇒ host-mapped), so a sync is a
// plain host slice write, no explicit H2D. BIT-EXACT f32 — byte-identical
// geometry to the host `PagedKvStore` AND to the CUDA slab. Fully INERT unless
// the SYCL paged verdict passed (fail-closed; no verdict ⇒ no slab, no cost).
// ===========================================================================
struct PagedKvSyclMirror {
    // whole-pool F32 USM slab; byte-identical geometry to `PagedKvStore`.
    slab: sk::SyclSharedBuffer<'static, f32>,
    // Reusable per-decode scratch (USM-shared ⇒ host-mapped): the uploaded
    // query, the sequence's block table (i32), and the attention output. Lazily
    // grown; declared before `stream` so field-drop order frees them first.
    dev_q: Option<sk::SyclSharedBuffer<'static, f32>>,
    dev_block_table: Option<sk::SyclSharedBuffer<'static, i32>>,
    dev_out: Option<sk::SyclSharedBuffer<'static, f32>>,
    // Geometry mirror of `PagedKvStore` (identical strides).
    page_stride: usize,
    layer_stride: usize,
    kv_stride: usize,
    head_stride: usize,
    head_dim: usize,
    n_kv_heads: u32,
    page_size: u32,
    n_layers: u32,
    total_pages: u32,
    // Owning stream declared LAST: declaration-order field drop frees the
    // buffers (which borrow it via the `'static` lifetime lie) before the stream.
    // HEAP-BOXED so its address is pinned across the move of this mirror into its
    // thread-local slot — a by-value stream would be relocated by that move,
    // dangling the buffers' back-references. (Same use-after-move the CUDA
    // `PagedKvDeviceMirror` had; see `paged_mirror_init`.)
    stream: Box<sk::SyclStream>,
}

impl PagedKvSyclMirror {
    /// Allocate the per-thread USM paged-pool mirror. `None` off-SYCL / on a
    /// degenerate geometry / on stream or alloc failure (⇒ the caller keeps the
    /// CPU gather path).
    fn try_new(
        total_pages: u32,
        n_layers: u32,
        n_kv_heads: u32,
        page_size: u32,
        head_dim: u32,
    ) -> Option<Self> {
        if total_pages == 0 || n_layers == 0 || n_kv_heads == 0 || page_size == 0 || head_dim == 0 {
            return None;
        }
        let head_stride = (page_size as usize) * (head_dim as usize);
        let kv_stride = (n_kv_heads as usize) * head_stride;
        let layer_stride = 2usize * kv_stride;
        let page_stride = (n_layers as usize) * layer_stride;
        let total_elems = (total_pages as usize).checked_mul(page_stride)?;
        // HEAP-BOX the stream before allocating `slab`: the buffer stores a back-
        // reference to it and the mirror is MOVED into its thread-local slot after
        // construction. A by-value stream would be relocated by that move, dangling
        // the reference → use-after-move on the first device access (the same bug
        // the CUDA `paged_mirror_init` had). The box's heap address survives it.
        let stream = Box::new(sk::create_stream(0).ok()?);
        let buf = sk::SyclSharedBuffer::<f32>::alloc(&stream, total_elems).ok()?;
        // SAFETY: the `'_`→`'static` widening is sound because `buf` borrows the
        // HEAP-BOXED `stream` (stable address), owned in this struct and declared
        // LAST, so it outlives `slab` in both address and lifetime across the move.
        let slab = unsafe {
            std::mem::transmute::<sk::SyclSharedBuffer<'_, f32>, sk::SyclSharedBuffer<'static, f32>>(
                buf,
            )
        };
        Some(Self {
            slab,
            dev_q: None,
            dev_block_table: None,
            dev_out: None,
            page_stride,
            layer_stride,
            kv_stride,
            head_stride,
            head_dim: head_dim as usize,
            n_kv_heads,
            page_size,
            n_layers,
            total_pages,
            stream,
        })
    }

    fn geometry_matches(
        &self,
        total_pages: u32,
        n_layers: u32,
        n_kv_heads: u32,
        page_size: u32,
        head_dim: u32,
    ) -> bool {
        self.total_pages == total_pages
            && self.n_layers == n_layers
            && self.n_kv_heads == n_kv_heads
            && self.page_size == page_size
            && self.head_dim == head_dim as usize
    }

    /// Write one `(K, V)` row into the USM slab (plain host slice write — the
    /// slab is USM-shared / host-mapped). Byte-identical geometry to the host
    /// pool, so this is a pure offset copy.
    fn sync_row(&mut self, layer: u32, page: u32, pos_in_page: u32, k: &[f32], v: &[f32]) {
        if page >= self.total_pages || layer >= self.n_layers || pos_in_page >= self.page_size {
            return;
        }
        let hd = self.head_dim;
        let nkv = self.n_kv_heads as usize;
        if k.len() != nkv * hd || v.len() != nkv * hd {
            return;
        }
        let base = (page as usize) * self.page_stride + (layer as usize) * self.layer_stride;
        let pos_off = (pos_in_page as usize) * hd;
        let slab = self.slab.as_mut_slice();
        for h in 0..nkv {
            // kv_axis 0 = K, 1 = V (offset by `kv_stride`).
            let k_off = base + h * self.head_stride + pos_off;
            let v_off = base + self.kv_stride + h * self.head_stride + pos_off;
            slab[k_off..k_off + hd].copy_from_slice(&k[h * hd..h * hd + hd]);
            slab[v_off..v_off + hd].copy_from_slice(&v[h * hd..h * hd + hd]);
        }
    }

    /// Write a whole promoted page (`src` = `page_stride` f32s) into the slab.
    fn sync_page(&mut self, page: u32, src: &[f32]) {
        if page >= self.total_pages || src.len() != self.page_stride {
            return;
        }
        let off = (page as usize) * self.page_stride;
        self.slab.as_mut_slice()[off..off + self.page_stride].copy_from_slice(src);
    }
}

thread_local! {
    /// Per-driver-thread SYCL paged-pool mirror (Phase E). Built lazily on the
    /// first `paged_sycl_mirror_sync_row` call once the SYCL paged verdict is
    /// enabled and the pool geometry is known; rebuilt on a geometry change.
    /// Independent of [`USM_ATTN`] — the paged mirror is its own USM slab.
    static PAGED_USM_MIRROR: std::cell::RefCell<Option<PagedKvSyclMirror>> =
        const { std::cell::RefCell::new(None) };
}

/// Ensure `slot` holds a USM i32 buffer of at least `min_len` elements on
/// `stream` (block-table scratch). Mirror of [`ensure_scratch_f32`] for i32.
fn ensure_scratch_i32(
    stream: &sk::SyclStream,
    slot: &mut Option<sk::SyclSharedBuffer<'static, i32>>,
    min_len: usize,
) -> bool {
    let needs_alloc = slot.as_ref().map_or(true, |b| b.len() < min_len);
    if !needs_alloc {
        return true;
    }
    *slot = None;
    match sk::SyclSharedBuffer::<i32>::alloc(stream, min_len) {
        Ok(buf) => {
            // SAFETY: same '_→'static transmute the other USM scratch uses; the
            // buffer borrows `stream`, owned in the mirror + dropped before it.
            *slot = Some(unsafe {
                std::mem::transmute::<
                    sk::SyclSharedBuffer<'_, i32>,
                    sk::SyclSharedBuffer<'static, i32>,
                >(buf)
            });
            true
        }
        Err(_) => false,
    }
}

/// Verdict gate for the SYCL block-table paged flash-decode (Phase E). On only
/// when the SYCL USM path is active (`usm_attn_enabled`) AND `tune
/// --validate-kernels` recorded a pass for `attn:paged_decode_sycl` on this
/// machine. Cached (`OnceLock`); fail-closed (absent / false ⇒ the paged engine
/// keeps the CPU gather path, and no USM slab is allocated at all).
fn dev_attn_paged_sycl_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        usm_attn_enabled() && verdict_enabled(rustllama_tuner::VERDICT_ATTN_PAGED_DECODE_SYCL)
    })
}

/// Sync one `(K, V)` row into the SYCL paged mirror (Phase E). Lazy-inits the
/// per-thread USM slab from the pool geometry on first use. INERT when the SYCL
/// paged verdict is off (no slab is ever allocated — fail-closed).
#[allow(clippy::too_many_arguments)]
fn paged_sycl_mirror_sync_row(
    total_pages: u32,
    n_layers: u32,
    n_kv_heads: u32,
    page_size: u32,
    head_dim: u32,
    layer: u32,
    page: u32,
    pos_in_page: u32,
    k: &[f32],
    v: &[f32],
) {
    if !dev_attn_paged_sycl_enabled() {
        return;
    }
    PAGED_USM_MIRROR.with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_rebuild = match slot.as_ref() {
            Some(m) => !m.geometry_matches(total_pages, n_layers, n_kv_heads, page_size, head_dim),
            None => true,
        };
        if needs_rebuild {
            *slot =
                PagedKvSyclMirror::try_new(total_pages, n_layers, n_kv_heads, page_size, head_dim);
        }
        if let Some(m) = slot.as_mut() {
            m.sync_row(layer, page, pos_in_page, k, v);
        }
    });
}

/// Sync a whole promoted page into the SYCL paged mirror (Phase E). INERT when
/// the verdict is off. Does NOT lazily allocate from a page-sync alone — a page
/// promote only matters once rows have been mirrored, so if no mirror exists yet
/// this is a no-op (the first row sync builds it).
#[allow(clippy::too_many_arguments)]
fn paged_sycl_mirror_sync_page(
    total_pages: u32,
    n_layers: u32,
    n_kv_heads: u32,
    page_size: u32,
    head_dim: u32,
    page: u32,
    src: &[f32],
) {
    if !dev_attn_paged_sycl_enabled() {
        return;
    }
    PAGED_USM_MIRROR.with(|cell| {
        let mut slot = cell.borrow_mut();
        if let Some(m) = slot.as_mut() {
            if m.geometry_matches(total_pages, n_layers, n_kv_heads, page_size, head_dim) {
                m.sync_page(page, src);
            }
        }
    });
}

/// Drop the SYCL paged mirror on model (re)load — the thread-local analogue of
/// [`paged_mirror_reset`], hooked into `reset_device_caches_for_new_model`.
pub fn paged_sycl_mirror_reset() {
    PAGED_USM_MIRROR.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

/// GPU paged attention (Phase E — SYCL twin): run the block-table flash-decode
/// for ONE decode query of ONE layer against the per-thread USM pool mirror,
/// writing `[n_heads, head_dim]` into `out`. Returns `false` (⇒ the caller keeps
/// the CPU gather path, byte-identical) when the verdict is off / SYCL inactive /
/// no mirror present (no rows mirrored yet) / a geometry mismatch / any alloc /
/// launch error. `q`/`out` are host `[n_heads*head_dim]`; `block_table` is the
/// sequence's physical page ids (`cache.pages()` as u32), covering
/// `ceil(kv_len / page_size)` logical blocks. `window`/`softcap` match the CPU
/// reference (0/0 = full causal, no cap). Mirror of
/// [`try_flash_attn_decode_paged_cuda_f32`].
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_decode_paged_sycl_f32(
    q: &[f32],
    out: &mut [f32],
    block_table: &[u32],
    layer_idx: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    window: i32,
    softcap: f32,
) -> bool {
    if !dev_attn_paged_sycl_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    let nh = n_heads as usize;
    let hd = head_dim as usize;
    if nh == 0 || hd == 0 || n_kv_heads == 0 || q.len() != nh * hd || out.len() != nh * hd {
        return false;
    }
    PAGED_USM_MIRROR.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(m) = slot.as_mut() else {
            return false;
        };
        // Geometry must match the mirror the kernel indexes against.
        if layer_idx >= m.n_layers
            || hd != m.head_dim
            || n_kv_heads != m.n_kv_heads
            || n_heads % n_kv_heads != 0
        {
            return false;
        }
        let page_size = m.page_size as usize;
        let num_blocks = (kv_len as usize).div_ceil(page_size.max(1));
        if kv_len == 0 || block_table.len() < num_blocks {
            return false;
        }
        // Reusable scratch (lazily grown): Q, block table (i32), output.
        if !ensure_scratch_f32(&m.stream, &mut m.dev_q, nh * hd)
            || !ensure_scratch_f32(&m.stream, &mut m.dev_out, nh * hd)
            || !ensure_scratch_i32(&m.stream, &mut m.dev_block_table, num_blocks)
        {
            return false;
        }
        // Write Q + the block table directly into USM (host-mapped).
        m.dev_q.as_mut().unwrap().as_mut_slice()[..nh * hd].copy_from_slice(q);
        {
            let bt = m.dev_block_table.as_mut().unwrap().as_mut_slice();
            for (dst, &p) in bt.iter_mut().zip(block_table[..num_blocks].iter()) {
                *dst = p as i32;
            }
        }
        // Gather raw USM pointers (disjoint fields) and launch against the slab.
        let n_layers = m.n_layers;
        let page_size_u = m.page_size;
        let stream = &m.stream;
        let q_ptr = m.dev_q.as_ref().unwrap().as_ptr();
        let pool_ptr = m.slab.as_ptr();
        let bt_ptr = m.dev_block_table.as_ref().unwrap().as_ptr();
        let out_ptr = m.dev_out.as_mut().unwrap().as_mut_ptr();
        // SAFETY: all four are live USM pointers on `stream`, sized for the
        // shapes below; the wrapper `.wait()`s before returning so the read-back
        // does not race the kernel.
        let launched = unsafe {
            sk::flash_attn_decode_paged_usm(
                stream,
                q_ptr,
                pool_ptr,
                bt_ptr,
                out_ptr,
                n_heads,
                n_kv_heads,
                head_dim,
                layer_idx,
                n_layers,
                page_size_u,
                kv_len,
                window.max(0) as u32,
                softcap,
            )
        }
        .is_ok();
        if !launched {
            return false;
        }
        // Read the attention output back into the caller's host buffer.
        out.copy_from_slice(&m.dev_out.as_ref().unwrap().as_slice()[..nh * hd]);
        true
    })
}

// ===========================================================================
// GPU paged attention — Phase F (MLX/Metal twin): a per-driver-thread Metal
// mirror of the paged KV pool + its block-table flash-decode dispatch.
//
// The MLX analogue of the SYCL `PagedKvSyclMirror` above. `mk::MlxStream` is the
// same thread-affine shape (the mirror is a `thread_local!` on the driver
// thread, lazy-built from the pool geometry on first sync — like the contiguous
// `MLX_ATTN`). The slab is a StorageModeShared `MlxDeviceBuffer` (F32, so a sync
// is an offset `copy_from_host_at`). BIT-EXACT f32 — byte-identical geometry to
// the host `PagedKvStore` AND the CUDA/SYCL slabs. Fully INERT off Apple
// (`mlx_active()` == false ⇒ never built) and fail-closed unless the MLX paged
// verdict passed. WRITE-BLIND here (no Mac) — validated on the user's Mac via
// `doctor --metal-parity`.
// ===========================================================================
struct PagedKvMlxMirror {
    // whole-pool F32 Metal slab; byte-identical geometry to `PagedKvStore`.
    slab: mk::MlxDeviceBuffer<'static>,
    // Reusable per-decode scratch: uploaded query, the sequence's block table
    // (i32), and the attention output. Declared before `stream` so field-drop
    // order frees them (they borrow it via the `'static` lie) before the stream.
    dev_q: Option<mk::MlxDeviceBuffer<'static>>,
    dev_block_table: Option<mk::MlxDeviceBuffer<'static>>,
    dev_out: Option<mk::MlxDeviceBuffer<'static>>,
    // Geometry mirror of `PagedKvStore` (in f32 elements).
    page_stride: usize,
    layer_stride: usize,
    kv_stride: usize,
    head_stride: usize,
    head_dim: usize,
    n_kv_heads: u32,
    page_size: u32,
    n_layers: u32,
    total_pages: u32,
    // Owning stream declared LAST (buffers borrow it; field-drop frees them first).
    // HEAP-BOXED so its address is pinned across the move of this mirror into its
    // thread-local slot: the buffers store a back-reference to it, and a by-value
    // stream would be relocated by that move, dangling the reference. (Same
    // use-after-move the CUDA `PagedKvDeviceMirror` had; see `paged_mirror_init`.)
    stream: Box<mk::MlxStream>,
}

impl PagedKvMlxMirror {
    /// Allocate the per-thread Metal paged-pool mirror. `None` off-Apple / on a
    /// degenerate geometry / on stream or alloc failure (⇒ the caller keeps the
    /// CPU gather path).
    fn try_new(
        total_pages: u32,
        n_layers: u32,
        n_kv_heads: u32,
        page_size: u32,
        head_dim: u32,
    ) -> Option<Self> {
        if total_pages == 0 || n_layers == 0 || n_kv_heads == 0 || page_size == 0 || head_dim == 0 {
            return None;
        }
        let head_stride = (page_size as usize) * (head_dim as usize);
        let kv_stride = (n_kv_heads as usize) * head_stride;
        let layer_stride = 2usize * kv_stride;
        let page_stride = (n_layers as usize) * layer_stride;
        let total_elems = (total_pages as usize).checked_mul(page_stride)?;
        let n_bytes = total_elems.checked_mul(std::mem::size_of::<f32>())?;
        // HEAP-BOX the stream before allocating `slab`: the buffer stores a back-
        // reference to it and the mirror is MOVED into its thread-local slot after
        // construction. A by-value stream would be relocated by that move, dangling
        // the reference → use-after-move on the first device copy (the same bug the
        // CUDA `paged_mirror_init` had). The box's heap address survives the move.
        let stream = Box::new(mk::MlxStream::create(0)?);
        let buf = mk::MlxDeviceBuffer::alloc(&stream, n_bytes)?;
        // SAFETY: the `'_`→`'static` widening is sound because `buf` borrows the
        // HEAP-BOXED `stream` (stable address), owned in this struct and declared
        // LAST, so it outlives `slab` in both address and lifetime across the move.
        let slab = unsafe {
            std::mem::transmute::<mk::MlxDeviceBuffer<'_>, mk::MlxDeviceBuffer<'static>>(buf)
        };
        Some(Self {
            slab,
            dev_q: None,
            dev_block_table: None,
            dev_out: None,
            page_stride,
            layer_stride,
            kv_stride,
            head_stride,
            head_dim: head_dim as usize,
            n_kv_heads,
            page_size,
            n_layers,
            total_pages,
            stream,
        })
    }

    fn geometry_matches(
        &self,
        total_pages: u32,
        n_layers: u32,
        n_kv_heads: u32,
        page_size: u32,
        head_dim: u32,
    ) -> bool {
        self.total_pages == total_pages
            && self.n_layers == n_layers
            && self.n_kv_heads == n_kv_heads
            && self.page_size == page_size
            && self.head_dim == head_dim as usize
    }

    /// Write one `(K, V)` row into the Metal slab via per-head offset copies
    /// (byte-identical geometry to the host pool).
    fn sync_row(&mut self, layer: u32, page: u32, pos_in_page: u32, k: &[f32], v: &[f32]) {
        if page >= self.total_pages || layer >= self.n_layers || pos_in_page >= self.page_size {
            return;
        }
        let hd = self.head_dim;
        let nkv = self.n_kv_heads as usize;
        if k.len() != nkv * hd || v.len() != nkv * hd {
            return;
        }
        let base = (page as usize) * self.page_stride + (layer as usize) * self.layer_stride;
        let pos_off = (pos_in_page as usize) * hd;
        for h in 0..nkv {
            // kv_axis 0 = K, 1 = V (offset by `kv_stride`).
            let k_off = base + h * self.head_stride + pos_off;
            let v_off = base + self.kv_stride + h * self.head_stride + pos_off;
            let _ = self
                .slab
                .copy_from_host_at(k_off * 4, f32_slice_as_bytes(&k[h * hd..h * hd + hd]));
            let _ = self
                .slab
                .copy_from_host_at(v_off * 4, f32_slice_as_bytes(&v[h * hd..h * hd + hd]));
        }
    }

    /// Write a whole promoted page (`src` = `page_stride` f32s) into the slab.
    fn sync_page(&mut self, page: u32, src: &[f32]) {
        if page >= self.total_pages || src.len() != self.page_stride {
            return;
        }
        let off = (page as usize) * self.page_stride;
        let _ = self
            .slab
            .copy_from_host_at(off * 4, f32_slice_as_bytes(src));
    }
}

thread_local! {
    /// Per-driver-thread MLX paged-pool mirror (Phase F). Built lazily on the
    /// first `paged_mlx_mirror_sync_row` call once the MLX paged verdict is
    /// enabled and the pool geometry is known; rebuilt on a geometry change.
    /// Independent of [`MLX_ATTN`] — the paged mirror is its own Metal slab.
    static PAGED_MLX_MIRROR: std::cell::RefCell<Option<PagedKvMlxMirror>> =
        const { std::cell::RefCell::new(None) };
}

/// Verdict gate for the MLX block-table paged flash-decode (Phase F). On only
/// when a Metal GPU is active (`mlx_active`) AND `tune --validate-kernels` /
/// `doctor --metal-parity` recorded a pass for `attn:paged_decode_mlx`. Cached
/// (`OnceLock`); fail-closed (absent / false ⇒ the paged engine keeps the CPU
/// gather path, and no Metal slab is allocated at all).
fn dev_attn_paged_mlx_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mlx_active() && verdict_enabled(rustllama_tuner::VERDICT_ATTN_PAGED_DECODE_MLX)
    })
}

/// Sync one `(K, V)` row into the MLX paged mirror (Phase F). Lazy-inits the
/// per-thread Metal slab from the pool geometry on first use. INERT when the MLX
/// paged verdict is off (no slab is ever allocated — fail-closed).
#[allow(clippy::too_many_arguments)]
fn paged_mlx_mirror_sync_row(
    total_pages: u32,
    n_layers: u32,
    n_kv_heads: u32,
    page_size: u32,
    head_dim: u32,
    layer: u32,
    page: u32,
    pos_in_page: u32,
    k: &[f32],
    v: &[f32],
) {
    if !dev_attn_paged_mlx_enabled() {
        return;
    }
    PAGED_MLX_MIRROR.with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_rebuild = match slot.as_ref() {
            Some(m) => !m.geometry_matches(total_pages, n_layers, n_kv_heads, page_size, head_dim),
            None => true,
        };
        if needs_rebuild {
            *slot =
                PagedKvMlxMirror::try_new(total_pages, n_layers, n_kv_heads, page_size, head_dim);
        }
        if let Some(m) = slot.as_mut() {
            m.sync_row(layer, page, pos_in_page, k, v);
        }
    });
}

/// Sync a whole promoted page into the MLX paged mirror (Phase F). INERT when
/// the verdict is off; a no-op if no mirror exists yet (the first row builds it).
#[allow(clippy::too_many_arguments)]
fn paged_mlx_mirror_sync_page(
    total_pages: u32,
    n_layers: u32,
    n_kv_heads: u32,
    page_size: u32,
    head_dim: u32,
    page: u32,
    src: &[f32],
) {
    if !dev_attn_paged_mlx_enabled() {
        return;
    }
    PAGED_MLX_MIRROR.with(|cell| {
        let mut slot = cell.borrow_mut();
        if let Some(m) = slot.as_mut() {
            if m.geometry_matches(total_pages, n_layers, n_kv_heads, page_size, head_dim) {
                m.sync_page(page, src);
            }
        }
    });
}

/// Drop the MLX paged mirror on model (re)load — the thread-local analogue of
/// [`paged_mirror_reset`], hooked into `reset_device_caches_for_new_model`.
pub fn paged_mlx_mirror_reset() {
    PAGED_MLX_MIRROR.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

/// GPU paged attention (Phase F — MLX twin): run the block-table flash-decode
/// for ONE decode query of ONE layer against the per-thread Metal pool mirror,
/// writing `[n_heads, head_dim]` into `out`. Returns `false` (⇒ the caller keeps
/// the CPU gather path, byte-identical) when the verdict is off / MLX inactive /
/// no mirror present / a geometry mismatch / any alloc / launch / readback error.
/// `q`/`out` are host `[n_heads*head_dim]`; `block_table` is the sequence's
/// physical page ids (`cache.pages()` as u32), covering `ceil(kv_len / page_size)`
/// logical blocks. Mirror of [`try_flash_attn_decode_paged_sycl_f32`].
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_decode_paged_mlx_f32(
    q: &[f32],
    out: &mut [f32],
    block_table: &[u32],
    layer_idx: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    window: i32,
    softcap: f32,
) -> bool {
    if !dev_attn_paged_mlx_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    let nh = n_heads as usize;
    let hd = head_dim as usize;
    if nh == 0 || hd == 0 || n_kv_heads == 0 || q.len() != nh * hd || out.len() != nh * hd {
        return false;
    }
    PAGED_MLX_MIRROR.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(m) = slot.as_mut() else {
            return false;
        };
        // Geometry must match the mirror the kernel indexes against.
        if layer_idx >= m.n_layers
            || hd != m.head_dim
            || n_kv_heads != m.n_kv_heads
            || n_heads % n_kv_heads != 0
        {
            return false;
        }
        let page_size = m.page_size as usize;
        let num_blocks = (kv_len as usize).div_ceil(page_size.max(1));
        if kv_len == 0 || block_table.len() < num_blocks {
            return false;
        }
        // Reusable scratch (lazily grown): Q, block table (i32), output.
        if !ensure_mlx_dev(&mut m.dev_q, &m.stream, nh * hd * 4)
            || !ensure_mlx_dev(&mut m.dev_out, &m.stream, nh * hd * 4)
            || !ensure_mlx_dev(&mut m.dev_block_table, &m.stream, num_blocks * 4)
        {
            return false;
        }
        // Upload Q.
        if m.dev_q
            .as_mut()
            .unwrap()
            .copy_from_host(f32_slice_as_bytes(q))
            .is_err()
        {
            return false;
        }
        // Upload the block table (u32 page ids reinterpreted as i32 — same bytes).
        let bt_bytes = unsafe {
            std::slice::from_raw_parts(block_table.as_ptr() as *const u8, num_blocks * 4)
        };
        if m.dev_block_table
            .as_mut()
            .unwrap()
            .copy_from_host(bt_bytes)
            .is_err()
        {
            return false;
        }
        // Gather raw device pointers (disjoint fields) and launch against the slab.
        let n_layers = m.n_layers as usize;
        let page_size_u = m.page_size as usize;
        let stream = &m.stream;
        let q_ptr = m.dev_q.as_ref().unwrap().as_ptr() as *const f32;
        let pool_ptr = m.slab.as_ptr() as *const f32;
        let bt_ptr = m.dev_block_table.as_ref().unwrap().as_ptr() as *const i32;
        let out_ptr = m.dev_out.as_mut().unwrap().as_mut_ptr() as *mut f32;
        // SAFETY: all four are live device pointers on `stream`, sized for the
        // shapes below; the wrapper synchronizes before returning so the read-back
        // does not race the kernel.
        let launched = unsafe {
            mk::flash_attn_decode_paged_f32(
                stream,
                q_ptr,
                pool_ptr,
                bt_ptr,
                out_ptr,
                nh,
                n_kv_heads as usize,
                hd,
                layer_idx as usize,
                n_layers,
                page_size_u,
                kv_len as usize,
                window,
                softcap,
            )
        }
        .is_ok();
        if !launched || mk::consume_error_count() != 0 {
            return false;
        }
        // Read the attention output back into the caller's host buffer.
        let out_bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, nh * hd * 4) };
        m.dev_out.as_ref().unwrap().copy_to_host(out_bytes).is_ok()
    })
}

/// GPU paged attention: block-table flash-decode tiered CUDA → MLX → SYCL →
/// (the caller's CPU gather path on `false`). The paged-engine analogue of
/// [`try_flash_attn_decode_gpu_f32`] for the device-pool-mirror decode path. Each
/// arm is self-gating (its paged verdict + its backend active + its own mirror
/// present), so on a single-backend host the `cuda_active()` / `mlx_active()`
/// short-circuits mean this behaves EXACTLY like calling that backend's helper
/// directly — no regression off any one backend. The single CPU fallback lives
/// at the call site (`if !try_flash_attn_decode_paged_gpu_f32(...) { gather+CPU }`),
/// so all three backends are covered without duplicating it per decode site.
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_decode_paged_gpu_f32(
    q: &[f32],
    out: &mut [f32],
    block_table: &[u32],
    layer_idx: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    // Per-layer SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off).
    window: i32,
    softcap: f32,
) -> bool {
    if cuda_active()
        && try_flash_attn_decode_paged_cuda_f32(
            q,
            out,
            block_table,
            layer_idx,
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            window,
            softcap,
        )
    {
        return true;
    }
    if mlx_active()
        && try_flash_attn_decode_paged_mlx_f32(
            q,
            out,
            block_table,
            layer_idx,
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            window,
            softcap,
        )
    {
        return true;
    }
    try_flash_attn_decode_paged_sycl_f32(
        q,
        out,
        block_table,
        layer_idx,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        window,
        softcap,
    )
}

/// `--cuda-parity` verdict-cache name for the grouped FFN kernel of `kind`, or
/// `None` for a kind without a grouped kernel (only the warp-cooperative quants
/// Q4_K/Q8_0/Q6_K have one).
fn moe_ffn_grouped_verdict_name(kind: PackedKind) -> Option<&'static str> {
    match kind {
        PackedKind::Q4_K => Some("moe:ffn_grouped_q4k"),
        PackedKind::Q8_0 => Some("moe:ffn_grouped_q8_0"),
        PackedKind::Q6_K => Some("moe:ffn_grouped_q6_k"),
        _ => None,
    }
}

/// Grouped routed-expert FFN decode path for `kind`: ON only where its on-device
/// self-check (`tune --validate-kernels` → the `moe:ffn_grouped_<fmt>` verdict)
/// matched the CPU reference. Fail-closed (off until validated, or for a kind
/// with no grouped kernel); the per-expert dispatch is the always-correct
/// fallback.
fn moe_ffn_grouped_enabled(kind: PackedKind) -> bool {
    cuda_active()
        && moe_ffn_grouped_verdict_name(kind)
            .map(kernel_verdict)
            .unwrap_or(false)
}

/// A MoE layer's FFN over a prefill chunk, device-resident on the layer's CUDA
/// device ([`ck::CudaMatvecCache::moe_ffn_prefill`]): `h` (`[n, d_model]`) and the
/// host routing go up once, every routed expert's GEMMs run back to back on the
/// device, one download of `out`. Routing as there: `perm` / `combine` / `wts`
/// (`n * top_k` each), `groups` = `(first row, rows, expert index)` rows ascending.
/// `false` (nothing written) when CUDA is off for this layer, the plan puts its
/// experts off CUDA, a matrix has no CUDA kind, or a launch fails — the caller runs
/// the host per-expert loop instead.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_ffn_prefill_cuda(
    h: &[f32],
    n: usize,
    d_model: usize,
    d_ff: usize,
    top_k: usize,
    perm: &[i32],
    combine: &[i32],
    wts: &[f32],
    groups: &[(usize, usize, usize)],
    gate: &[Tensor],
    up: &[Tensor],
    down: &[Tensor],
    shared: Option<(&Tensor, &Tensor, &Tensor)>,
    shared_scale: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    if !cuda_active() || !gpu_active_for_current_layer() || groups.is_empty() {
        return false;
    }
    let first = groups[0].2;
    if first >= gate.len() || weight_forced_to_cpu(&gate[first]) {
        return false;
    }
    let device = match plan_cuda_device(&gate[first].name) {
        None => CUDA_DEFAULT_DEVICE,
        Some(Some(d)) => d,
        Some(None) => return false,
    };
    let mut mats: Vec<(usize, usize, ck::MoeExpertMats<'_>)> = Vec::with_capacity(groups.len());
    for &(start, cnt, e) in groups {
        if e >= gate.len() || e >= up.len() || e >= down.len() {
            return false;
        }
        // Host views only (a tier-promoted expert lives in managed memory: its own
        // grouped device path takes it).
        if [&gate[e], &up[e], &down[e]]
            .iter()
            .any(|t| t.storage.residency() != rustllama_tensor::DeviceBackend::Cpu)
        {
            return false;
        }
        let (Some(g), Some(u), Some(dn)) = (
            packed_weight(&gate[e]),
            packed_weight(&up[e]),
            packed_weight(&down[e]),
        ) else {
            return false;
        };
        mats.push((start, cnt, (g, u, dn)));
    }
    let shared = match shared {
        Some((g, u, dn)) => Some((
            packed_weight(g),
            packed_weight(u),
            packed_weight(dn),
            crate::moe::shared_expert_width(g, d_model),
        )),
        None => None,
    };
    let shared = match shared {
        Some((Some(g), Some(u), Some(dn), w)) => Some((g, u, dn, w)),
        Some(_) => return false,
        None => None,
    };
    let Some(cache) = cuda_cache_for(device) else {
        return false;
    };
    let Ok(mut g) = cache.lock() else {
        return false;
    };
    // The prefill-GEMM selection every other prefill path makes.
    sync_cuda_prefill_flags(&mut g);
    g.moe_ffn_prefill(
        h,
        n,
        d_model,
        d_ff,
        top_k,
        perm,
        combine,
        wts,
        &mats,
        shared,
        shared_scale,
        out,
    )
}

/// Grouped routed-expert FFN — the MoE tiered-expert DECODE fast path. When
/// every routed (picked) expert's gate/up/down weights are promoted buffers of
/// ONE warp-cooperative quant (Q4_K/Q8_0/Q6_K) resident in CUDA device (managed)
/// memory, run the whole top-k FFN in ONE on-device pass
/// (`out = Σ_e w_e·(Wdown_e·silu(Wgate_e·x)⊙(Wup_e·x))`) instead of the
/// per-expert loop's ~17 host↔device round-trips per layer (the CPU silu between
/// each expert's matvecs forced a device→host→device managed migration — the
/// ~30%-SM decode profile). `out` is OVERWRITTEN with the routed-expert sum; the
/// caller adds any shared-expert contribution after. Returns false — caller runs
/// the per-expert path, `out` untouched — unless the kind's verdict is on AND all
/// picks are device-resident of that same kind + the FFN dims.
pub fn try_moe_ffn_grouped_dev_resident(
    hidden: &[f32],
    gate: &[Tensor],
    up: &[Tensor],
    down: &[Tensor],
    picks: &[(usize, f32)],
    d_model: usize,
    d_ff: usize,
    out: &mut [f32],
) -> bool {
    try_moe_ffn_grouped_dev_resident_on(0, hidden, gate, up, down, picks, d_model, d_ff, out)
}

/// EP (expert parallelism): the grouped routed-expert FFN run on a SPECIFIC CUDA
/// device. Identical to [`try_moe_ffn_grouped_dev_resident`] (device 0) except it
/// locks `cuda_cache_for(device)`, so the kernel launches on `device` and its stream.
/// The promoted expert weights are CUDA MANAGED memory (device-agnostic): accessing
/// expert `e` consistently from its owning device migrates its pages there once and
/// keeps them resident — so dispatching each device's pick-subset here settles the
/// experts across the GPUs (the EP split), with managed oversubscription as the
/// safety net for a model whose experts exceed one GPU. Callers sum the per-device
/// partials. `out` is OVERWRITTEN with THIS device's weighted expert sum.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_ffn_grouped_dev_resident_on(
    device: u32,
    hidden: &[f32],
    gate: &[Tensor],
    up: &[Tensor],
    down: &[Tensor],
    picks: &[(usize, f32)],
    d_model: usize,
    d_ff: usize,
    out: &mut [f32],
) -> bool {
    if !cuda_active() || picks.is_empty() || hidden.len() != d_model || out.len() != d_model {
        return false;
    }
    // The shared expert kind comes from the first pick's gate tensor; only the
    // warp-cooperative quants have a grouped kernel, and the per-kind verdict
    // must have passed.
    let first = picks[0].0;
    if first >= gate.len() {
        return false;
    }
    let Some(kind) = dtype_to_packed_kind(gate[first].dtype) else {
        return false;
    };
    if !moe_ffn_grouped_enabled(kind) {
        return false;
    }
    let align = kind.k_alignment();
    if d_model % align != 0 || d_ff % align != 0 {
        return false;
    }
    // Per-kind packed row bytes. A promoted per-expert view holds its own managed
    // copy of exactly its bytes, so the length identifies the exact weight shape
    // without depending on the view's `shape` encoding.
    let gate_up_bytes = d_ff * kind.row_bytes(d_model);
    let down_bytes = d_model * kind.row_bytes(d_ff);
    let want = |t: &Tensor, expected: usize| -> Option<*const core::ffi::c_void> {
        match (
            t.storage.device_backend(),
            t.storage.device_ptr(),
            dtype_to_packed_kind(t.dtype),
        ) {
            (Some((rustllama_tensor::DeviceBackend::Cuda, _)), Some(p), Some(k))
                if k == kind && t.storage.len_bytes() == expected =>
            {
                Some(p as *const core::ffi::c_void)
            }
            _ => None,
        }
    };
    let mut gate_ptrs = Vec::with_capacity(picks.len());
    let mut up_ptrs = Vec::with_capacity(picks.len());
    let mut down_ptrs = Vec::with_capacity(picks.len());
    let mut weights = Vec::with_capacity(picks.len());
    for (idx, w) in picks {
        let e = *idx;
        if e >= gate.len() || e >= up.len() || e >= down.len() {
            return false;
        }
        let (Some(g), Some(u), Some(d)) = (
            want(&gate[e], gate_up_bytes),
            want(&up[e], gate_up_bytes),
            want(&down[e], down_bytes),
        ) else {
            return false;
        };
        gate_ptrs.push(g);
        up_ptrs.push(u);
        down_ptrs.push(d);
        weights.push(*w);
    }
    let Some(cache) = cuda_cache_for(device) else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    // SAFETY: every ptr is a live managed buffer of `kind` (checked above) owned
    // by a promoted expert `Tensor` that outlives this call; dims validated.
    let ok = unsafe {
        guard.moe_ffn_grouped_dev_resident(
            kind, hidden, &gate_ptrs, &up_ptrs, &down_ptrs, &weights, out, d_model, d_ff,
        )
    };
    if ok {
        // One dev-resident "hit" per expert, matching the per-expert path's
        // accounting so the bench counter stays comparable.
        for _ in 0..picks.len() {
            note_moe_dev_resident_hit();
        }
    }
    ok
}

/// EP (expert parallelism) forward: dispatch a token's routed experts across the
/// usable CUDA devices by OWNER (expert `e` → device `e / ceil(n_experts/N)`), run
/// the per-device grouped FFN over each device's pick-subset, and SUM the partials
/// into `out`. The promoted experts are managed memory, so the consistent per-device
/// access settles each device's experts' pages there — splitting the expert weight
/// memory across the GPUs, the EP analog of PP's layer split. Returns false (the
/// caller runs its single-device grouped / per-expert path) unless EP mode is active,
/// CUDA has ≥2 usable devices, and EVERY non-empty device-group's grouped FFN
/// succeeded. `out` must be pre-zeroed; on success it holds the routed-expert sum,
/// on a mid-way decline it is re-zeroed so the fallback starts clean.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_ffn_ep(
    hidden: &[f32],
    gate: &[Tensor],
    up: &[Tensor],
    down: &[Tensor],
    picks: &[(usize, f32)],
    n_experts: usize,
    d_model: usize,
    d_ff: usize,
    out: &mut [f32],
) -> bool {
    if !cuda_active() || !multi_gpu_mode_is_expert() || picks.is_empty() {
        return false;
    }
    let n_dev = usable_cuda_device_count();
    if n_dev < 2 || n_experts == 0 || out.len() != d_model {
        return false;
    }
    let per_dev = n_experts.div_ceil(n_dev);
    if per_dev == 0 {
        return false;
    }
    static EP_DBG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let dbg = std::env::var("RUSTLLAMA_EP_DEBUG").ok().as_deref() == Some("1")
        && EP_DBG.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4;
    // PER-EXPERT dispatch (NOT the grouped FFN): the grouped kernel needs
    // d_ff % 256 == 0, which excludes models like Qwen1.5-MoE (expert d_ff 1408).
    // The device-resident per-matvec path handles any d_ff. Each routed expert's
    // gate/up/down run on its OWNER device (managed pages migrate + settle there),
    // the silu is on host, and `out` accumulates the weighted expert sum. A single
    // weight that is not a device-resident (promoted) managed buffer declines the
    // whole call → caller runs its single-device path (`out` reset to zero).
    let mut gate_buf = vec![0f32; d_ff];
    let mut up_buf = vec![0f32; d_ff];
    let mut ff_buf = vec![0f32; d_ff];
    let mut down_buf = vec![0f32; d_model];
    let dev_wptr = |t: &Tensor| -> Option<(PackedKind, *const core::ffi::c_void, usize)> {
        match (
            t.storage.device_backend(),
            t.storage.device_ptr(),
            dtype_to_packed_kind(t.dtype),
        ) {
            (Some((rustllama_tensor::DeviceBackend::Cuda, _)), Some(p), Some(k)) => {
                Some((k, p as *const core::ffi::c_void, t.storage.len_bytes()))
            }
            _ => None,
        }
    };
    for (expert_idx, weight) in picks {
        let e = *expert_idx;
        if e >= gate.len() || e >= up.len() || e >= down.len() {
            for v in out.iter_mut() {
                *v = 0.0;
            }
            return false;
        }
        let dev = ((e / per_dev) as u32).min(n_dev as u32 - 1);
        let (Some((kg, gp, gn)), Some((ku, upp, un)), Some((kd, dp, dn))) =
            (dev_wptr(&gate[e]), dev_wptr(&up[e]), dev_wptr(&down[e]))
        else {
            if dbg {
                eprintln!("[ep-dbg] e={e} dev={dev}: expert not device-resident → decline");
            }
            for v in out.iter_mut() {
                *v = 0.0;
            }
            return false;
        };
        // SAFETY: the pointers are live managed buffers of the given kind/bytes,
        // owned by the per-expert `Tensor`s that outlive this call.
        let ok = unsafe {
            try_matvec_packed_cuda_dev_resident(
                dev,
                kg,
                gp,
                gn,
                hidden,
                &mut gate_buf,
                d_ff,
                d_model,
            ) && try_matvec_packed_cuda_dev_resident(
                dev,
                ku,
                upp,
                un,
                hidden,
                &mut up_buf,
                d_ff,
                d_model,
            )
        };
        if !ok {
            if dbg {
                eprintln!("[ep-dbg] e={e} dev={dev}: gate/up matvec declined");
            }
            for v in out.iter_mut() {
                *v = 0.0;
            }
            return false;
        }
        rustllama_kernels_cpu::silu_mul_f32(&gate_buf, &up_buf, &mut ff_buf);
        let ok = unsafe {
            try_matvec_packed_cuda_dev_resident(
                dev,
                kd,
                dp,
                dn,
                &ff_buf,
                &mut down_buf,
                d_model,
                d_ff,
            )
        };
        if !ok {
            if dbg {
                eprintln!("[ep-dbg] e={e} dev={dev}: down matvec declined");
            }
            for v in out.iter_mut() {
                *v = 0.0;
            }
            return false;
        }
        if dbg {
            eprintln!("[ep-dbg] e={e} dev={dev}: ok");
        }
        for (o, db) in out.iter_mut().zip(down_buf.iter()) {
            *o += *weight * *db;
        }
    }
    true
}

// ============================================================
// MoE LRU expert-pin cache
// ============================================================
//
// On a model too big to keep fully resident (e.g. a 14 GB MoE on
// 16 GB RAM with zero-copy file-backed weights), the OS pager evicts
// expert pages by a MoE-blind global LRU and re-reads them from the
// GGUF on demand — ~20% of experts handle ~80% of tokens, but the OS
// doesn't know that, so hot experts get evicted and re-faulted.
//
// This cache `VirtualLock`s the *observed-hot* experts' weight ranges
// into RAM (so they stop re-faulting), evicting the LRU-coldest
// unreferenced expert when over the `RUSTLLAMA_MOE_EXPERT_CACHE_MB`
// budget. Only zero-copy `MmapBorrowed` experts are pinnable: their
// pages are clean + file-backed, so pinning prevents re-reads while
// the cold tail still streams cleanly from disk. (Pinning owned-heap
// experts would just shrink the pageable pool — counterproductive.)
//
// Budget 0 (default) => inactive (no behavior change). The cache is
// process-global behind a Mutex: concurrent-engine forks each drive
// their own worker thread but share one model (and one budget), so a
// per-thread cache would overcommit the budget N× and strand pins on
// idle threads. Lock cost is negligible — one touch/release pair per
// routed expert (~top-K × layers per token) vs. ms-scale matvecs.
// Pins persist until eviction, [`expert_pin_clear`] (called on model
// reload), or process exit (OS releases them).
//
// Alongside residency, the cache keeps per-(layer, expert) access
// counts — the raw material for the "learning cache": the engine
// persists them to a sidecar next to the GGUF and pre-pins the
// hottest experts at next load (Colibrì-style). Counts are keyed by
// (layer, expert) process-wide; with several MoE models loaded at
// once the counts mix — a documented limitation that can only skew
// perf hints, never correctness (residency keys stay address-based).

/// Raw `VirtualLock`/`VirtualUnlock` for the expert-pin cache. The
/// models crate has no `windows-sys` dep, so we declare the two calls
/// inline (matching the kernels-sycl `usm_pin` pattern). Linux/macOS
/// is a no-op (returns "not locked").
#[cfg(windows)]
mod expert_mem_lock {
    extern "system" {
        fn VirtualLock(addr: *const core::ffi::c_void, size: usize) -> i32;
        fn VirtualUnlock(addr: *const core::ffi::c_void, size: usize) -> i32;
    }
    pub fn lock(addr: usize, len: usize) -> bool {
        if addr == 0 || len == 0 {
            return false;
        }
        // SAFETY: addr/len describe a live file-backed weight sub-range
        // owned by the model mmap for the cache entry's lifetime.
        unsafe { VirtualLock(addr as *const core::ffi::c_void, len) != 0 }
    }
    pub fn unlock(addr: usize, len: usize) {
        if addr == 0 || len == 0 {
            return;
        }
        // SAFETY: same range previously locked via `lock`.
        unsafe {
            let _ = VirtualUnlock(addr as *const core::ffi::c_void, len);
        }
    }
}
#[cfg(not(windows))]
mod expert_mem_lock {
    pub fn lock(_addr: usize, _len: usize) -> bool {
        false
    }
    pub fn unlock(_addr: usize, _len: usize) {}
}

/// Identifier for one routed expert: `(layer, expert)`. Drives the
/// telemetry / learning-cache side of the expert-pin cache and the
/// prefetch registry. Residency itself stays keyed by the gate
/// weight's address (unique across models; keys never collide).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
}

impl ExpertKey {
    pub fn new(layer: u32, expert: u32) -> Self {
        Self { layer, expert }
    }
}

struct ExpertPin {
    /// (addr, len) for gate / up / down weight sub-ranges, all locked.
    ranges: [(usize, usize); 3],
    bytes: usize,
    /// In-flight matvec readers; eviction only when 0.
    refcount: u32,
    last_touched: u64,
}

struct ExpertPinCache {
    /// Keyed on the gate weight's start address (globally unique per
    /// (layer, expert) — distinct mmap offsets).
    resident: std::collections::HashMap<usize, ExpertPin>,
    pinned_bytes: usize,
    tick: u64,
    /// Pin-cache hit/miss counters (resident vs. not on touch).
    hits: u64,
    misses: u64,
    /// Per-(layer, expert) access counts since the last
    /// [`expert_access_take`] — the learning-cache raw material.
    access: std::collections::HashMap<ExpertKey, u64>,
}

impl ExpertPinCache {
    fn new() -> Self {
        Self {
            resident: std::collections::HashMap::new(),
            pinned_bytes: 0,
            tick: 0,
            hits: 0,
            misses: 0,
            access: std::collections::HashMap::new(),
        }
    }
}

/// Process-global pin cache (see the module comment above for why
/// this is not per-thread).
fn expert_pins() -> &'static std::sync::Mutex<ExpertPinCache> {
    static PINS: std::sync::OnceLock<std::sync::Mutex<ExpertPinCache>> = std::sync::OnceLock::new();
    PINS.get_or_init(|| std::sync::Mutex::new(ExpertPinCache::new()))
}

/// Evict-then-pin one expert into `c` under `budget` bytes. Assumes
/// the caller holds the cache lock and has verified the expert is not
/// already resident. Returns `false` (cache state unchanged) when the
/// expert can't fit or a `VirtualLock` fails.
fn pin_expert_locked(
    c: &mut ExpertPinCache,
    key: usize,
    ranges: [(usize, usize); 3],
    budget: usize,
    refcount: u32,
    last_touched: u64,
) -> bool {
    let need: usize = ranges.iter().map(|r| r.1).sum();
    if need > budget {
        return false; // single expert larger than the whole budget
    }
    // Evict LRU-cold (refcount 0) entries until `need` fits.
    while c.pinned_bytes + need > budget {
        let victim = c
            .resident
            .iter()
            .filter(|(_, p)| p.refcount == 0)
            .min_by_key(|(_, p)| p.last_touched)
            .map(|(k, _)| *k);
        let Some(vk) = victim else {
            return false; // everything resident is in-flight; just stream
        };
        let v = c.resident.remove(&vk).expect("victim present");
        // Opt-in: preserve the evicted expert in the secondary spill store
        // (optionally lower-bit) BEFORE unlocking, while its pages are still
        // resident. Default-off: `moe_spill_enabled()` is false → no-op, so
        // the eviction path stays byte-identical.
        if moe_spill_enabled() {
            spill_store_on_evict(vk, &v.ranges);
        }
        for (a, l) in v.ranges {
            expert_mem_lock::unlock(a, l);
        }
        c.pinned_bytes -= v.bytes;
    }
    // Pin all three ranges; roll back on partial failure.
    let mut locked = 0usize;
    let mut ok = true;
    for (a, l) in ranges {
        if expert_mem_lock::lock(a, l) {
            locked += 1;
        } else {
            ok = false;
            break;
        }
    }
    if !ok {
        for (a, l) in ranges.iter().take(locked) {
            expert_mem_lock::unlock(*a, *l);
        }
        return false;
    }
    c.pinned_bytes += need;
    c.resident.insert(
        key,
        ExpertPin {
            ranges,
            bytes: need,
            refcount,
            last_touched,
        },
    );
    static FIRST_PIN: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    FIRST_PIN.get_or_init(|| {
        tracing::info!(
            budget_mb = moe_expert_cache_max_bytes() / (1024 * 1024),
            "MoE expert-pin cache active — VirtualLock'ing hot experts in RAM"
        );
    });
    true
}

/// Touch the MoE expert defined by its three weight tensors before its
/// matvecs. When the expert-cache budget is set and the experts are
/// zero-copy file-backed, this pins (VirtualLock) the hot expert's
/// weight pages into RAM — evicting the LRU-coldest unreferenced expert
/// when over budget — so repeat accesses stop re-faulting from disk.
/// `expert_idx` + the TLS current-layer index feed the per-expert
/// access counts behind the learning cache.
///
/// Returns `Some(key)` when the expert is now pinned (pass it to
/// [`expert_pin_release`] after the matvecs to drop the refcount), or
/// `None` when the cache is inactive (budget 0), the experts aren't
/// file-backed, or it couldn't be pinned within budget (it just
/// streams as before — no release needed).
pub fn expert_pin_touch(
    expert_idx: usize,
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
) -> Option<usize> {
    let budget = moe_expert_cache_max_bytes() as usize;
    if budget == 0 {
        return None;
    }
    let ekey = ExpertKey::new(current_layer_idx(), expert_idx as u32);
    let (Some(g), Some(u), Some(d)) = (
        gate.storage.mmap_borrowed_ptr_len(),
        up.storage.mmap_borrowed_ptr_len(),
        down.storage.mmap_borrowed_ptr_len(),
    ) else {
        // Not file-backed → nothing to pin. Still count the access so
        // the learning cache observes routing even before zero-copy is
        // enabled (hit/miss stays untouched: nothing was cacheable).
        let mut c = expert_pins().lock().expect("expert-pin lock");
        *c.access.entry(ekey).or_insert(0) += 1;
        return None;
    };
    let key = g.0 as usize;
    let mut c = expert_pins().lock().expect("expert-pin lock");
    c.tick += 1;
    let now = c.tick;
    *c.access.entry(ekey).or_insert(0) += 1;
    if let Some(p) = c.resident.get_mut(&key) {
        p.refcount += 1;
        p.last_touched = now;
        c.hits += 1;
        return Some(key);
    }
    c.misses += 1;
    // Opt-in fault-in hook: note a resident miss the spill store may be able
    // to serve without a full-precision GGUF re-read (the integrator calls
    // `moe_spill_reconstruct(key)` to fetch the bytes). Default-off:
    // `moe_spill_enabled()` is false → no lock taken, no behavior change.
    if moe_spill_enabled() {
        spill_store_note_fault(key);
    }
    let ranges = [
        (g.0 as usize, g.1),
        (u.0 as usize, u.1),
        (d.0 as usize, d.1),
    ];
    if pin_expert_locked(&mut c, key, ranges, budget, 1, now) {
        Some(key)
    } else {
        None
    }
}

/// Record routed-expert usage for the tiered-expert engine's hottest-first
/// promotion learning. [`expert_pin_touch`] only counts when the LRU pin-cache
/// budget > 0, and it's never called on the grouped device-resident path — so
/// with the tier active + the (default-off) LRU cache the usage sidecar never
/// fills and promotion falls back to index order (`ranked=0`). This writes the
/// routed `(layer, expert)` hits into the SAME `access` map the `UsageLearner`
/// flush drains, gated to exactly that gap (tier active AND LRU off) so it never
/// double-counts `expert_pin_touch`. One lock per token (all top-k picks under
/// it); call only from the single-threaded decode path, so the Mutex is
/// uncontended (prefill's batched MoE variants don't call it).
pub fn record_routed_usage(picks: &[(usize, f32)]) {
    if !moe_tier_active() || moe_expert_cache_max_bytes() != 0 || synthetic_run() {
        return;
    }
    let layer = current_layer_idx();
    let mut c = expert_pins().lock().expect("expert-pin lock");
    for (expert_idx, _w) in picks {
        let ekey = ExpertKey::new(layer, *expert_idx as u32);
        *c.access.entry(ekey).or_insert(0) += 1;
    }
}

/// Set by `tune` / `model bench` so their SYNTHETIC decode (fixed pseudo-token
/// prompts) doesn't poison the real-usage learning sidecar. Real `serve` /
/// `generate` leave it false → routed usage is learned from real prompts.
static SYNTHETIC_RUN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Mark this process's decode as synthetic (benchmark/tune), so
/// [`record_routed_usage`] skips it.
pub fn set_synthetic_run(on: bool) {
    SYNTHETIC_RUN.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether this process is doing synthetic (benchmark/tune) decode.
pub fn synthetic_run() -> bool {
    SYNTHETIC_RUN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Process-wide override to force the P5b default-off GPU FUSIONS OFF regardless
/// of their on-device verdicts: the MoE gate+up fused matvec, the
/// mixed-precision (f16-activation) matvec, and the out-proj+norm fusion. These
/// paths COMBINE or BYPASS per-tensor `matvec_tensor_dispatch` calls, so the
/// imatrix command sets this before load → every quantizable tensor still routes
/// through the base dispatch recording hook exactly once. Replaces the old
/// `set_var("RUSTLLAMA_MOE_GATE_UP_FUSED"/…, "0")` now that the gates read
/// verdicts, not env vars.
static FUSIONS_DISABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Force all P5b GPU fusions OFF (see [`FUSIONS_DISABLED`]). Used by the imatrix
/// recording path. Re-exported as `rustllama_engine::set_fusions_disabled`.
pub fn set_fusions_disabled(disabled: bool) {
    FUSIONS_DISABLED.store(disabled, std::sync::atomic::Ordering::Relaxed);
    apply_cpu_w8a8_verdicts();
}

/// [`apply_cpu_w8a8_verdicts`] for a load that does not go through
/// [`reset_device_caches_for_new_model`] — the embedding and reranker encoders. Without it
/// an embeddings-only server ran every CPU projection on f32 activations whatever the
/// verdicts said (EmbeddingGemma-300M, 326 tokens on the 10-core Broadwell: 1815 ms, with
/// the int8 GEMMs 393).
pub fn apply_cpu_kernel_verdicts() {
    apply_cpu_w8a8_verdicts();
}

/// Turn the CPU int8-activation (W·A8) matvec on for exactly the weight formats whose
/// `cpu:w8a8:<fmt>` verdict passed on this host, and the W·A8 prefill GEMM for those whose
/// `cpu:w8a8_gemm:<fmt>` did (each: correct vs the fair W8A8 reference AND faster than the
/// f32 path it replaces — `tune --validate-kernels`); off for the rest, and for all while the
/// fusions are disabled (imatrix collection wants the reference arithmetic).
/// `RUSTLLAMA_CPU_W8A8=0|1` still overrides both inside `q8act`. Runs at every model load.
fn apply_cpu_w8a8_verdicts() {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        use rustllama_kernels_cpu::q8act;
        let (mut mask, mut gemm_mask) = (0u32, 0u32);
        if !fusions_disabled() {
            for f in q8act::Fmt::ALL {
                if kernel_verdict(&format!("cpu:w8a8:{}", f.name())) {
                    mask |= f.bit();
                }
                if kernel_verdict(&format!("cpu:w8a8_gemm:{}", f.name())) {
                    gemm_mask |= f.bit();
                }
            }
        }
        q8act::set_formats(mask);
        q8act::set_gemm_formats(gemm_mask);
    }
}

/// Whether the P5b fusions are force-disabled for this process.
fn fusions_disabled() -> bool {
    FUSIONS_DISABLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Drop the in-flight refcount on a pinned expert after its matvecs.
/// No-op for `None` (expert wasn't pinned).
pub fn expert_pin_release(key: Option<usize>) {
    let Some(key) = key else {
        return;
    };
    let mut c = expert_pins().lock().expect("expert-pin lock");
    if let Some(p) = c.resident.get_mut(&key) {
        p.refcount = p.refcount.saturating_sub(1);
    }
}

/// True when the expert whose gate weight is `w_gate_e` is currently
/// resident (pinned / hot) in the MoE pin cache.
///
/// This makes the disk-spill read-redirect residency-aware: a hot
/// expert's weight pages are VirtualLock'd in RAM, so reconstructing it
/// from the (possibly requantized) spill store is pure overhead —
/// reconstruct only on a residency MISS (a cold/evicted expert). Query
/// this BEFORE [`expert_pin_touch`], which pins (→ makes resident) the
/// expert it touches; querying after would always report a hit. A
/// non-file-backed gate weight was never spill-eligible, so it reports
/// `false` (the redirect no-ops on it anyway — no spill record). The
/// key is the gate weight's mmap start address, exactly as the pin
/// cache + spill store key their entries.
pub fn expert_resident_by_gate(w_gate_e: &Tensor) -> bool {
    let Some((addr, _)) = w_gate_e.storage.mmap_borrowed_ptr_len() else {
        return false;
    };
    let key = addr as usize;
    expert_pins()
        .lock()
        .map(|c| c.resident.contains_key(&key))
        .unwrap_or(false)
}

/// Unlock + drop all pinned experts and reset telemetry (model reload
/// / teardown). Safe to call when inactive. The engine calls this (with
/// [`expert_registry_clear`]) before loading a new model so stale pins
/// from the previous model never outlive their mmap.
pub fn expert_pin_clear() {
    let mut c = expert_pins().lock().expect("expert-pin lock");
    for (_, p) in c.resident.drain() {
        for (a, l) in p.ranges {
            expert_mem_lock::unlock(a, l);
        }
    }
    c.pinned_bytes = 0;
    c.tick = 0;
    c.hits = 0;
    c.misses = 0;
    c.access.clear();
    // Opt-in: also drop the disk-spill secondary store on model reload so
    // stale spilled bytes never outlive their source mmap. Default-off no-op.
    if moe_spill_enabled() {
        drop(c);
        spill_store_reset();
    }
}

/// Point-in-time expert-pin cache telemetry, cheap to snapshot.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExpertCacheStats {
    /// Touches that found the expert already pinned.
    pub hits: u64,
    /// Touches of a pinnable expert that wasn't resident.
    pub misses: u64,
    pub pinned_bytes: u64,
    pub budget_bytes: u64,
    pub resident_experts: usize,
    /// Distinct (layer, expert) pairs observed since the last clear /
    /// access-take.
    pub distinct_experts: usize,
}

impl ExpertCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Snapshot the pin-cache counters (does not reset anything).
pub fn expert_cache_stats() -> ExpertCacheStats {
    let c = expert_pins().lock().expect("expert-pin lock");
    ExpertCacheStats {
        hits: c.hits,
        misses: c.misses,
        pinned_bytes: c.pinned_bytes as u64,
        budget_bytes: moe_expert_cache_max_bytes(),
        resident_experts: c.resident.len(),
        distinct_experts: c.access.len(),
    }
}

/// Take-and-reset the per-(layer, expert) access counts accumulated
/// since the last take. The engine's learning cache merges these into
/// the model's usage sidecar; taking (rather than reading) keeps
/// repeated flushes from double-counting.
pub fn expert_access_take() -> Vec<(ExpertKey, u64)> {
    let mut c = expert_pins().lock().expect("expert-pin lock");
    c.access.drain().collect()
}

// ============================================================
// MoE disk-spill + lower-bit secondary expert store (opt-in)
// ============================================================
//
// Extends the pin cache's eviction path. Today an evicted expert's weight
// pages simply revert to on-demand re-faults from the *original GGUF*
// (native precision). With the store armed the bytes are instead copied —
// and, for a high-precision source, re-encoded to a compact GGUF-native
// block quant — into a process-local spill file, and reconstructed on the
// next routing hit, shrinking the re-read cost of a large MoE model's cold
// expert tail (a compact sequential copy vs. scattered GGUF re-faults).
//
// AUTOMATIC, no env var: [`set_moe_spill_plan`] arms the store from the
// engine's load-time memory planner (ON exactly when the routed-expert pool
// exceeds the LRU expert-cache budget, so eviction WILL happen). Default-OFF:
// with it disarmed every entry point below early-returns before touching any
// lock, file, or allocation, so behavior is byte-identical to a build
// without it. The store FORMAT is a per-expert near-lossless rule
// ([`spill_store_dtype_for`]): already-quantized experts spill native
// (lossless + compact), F16/F32/BF16 experts re-encode to GGUF Q8_0.
//
// Lock discipline: the store has its OWN mutex, always acquired *after*
// (never before) the expert-pin mutex, so the eviction seam — which runs
// while the caller holds the pin lock — is deadlock-free. Reconstruction and
// telemetry take only the store lock; the per-part metadata map (read at the
// eviction seam, written at load) is never held across the store lock.

/// Process-global enable for the MoE disk-spill cold-tier store, set by the
/// engine's load-time memory planner (NO env var): it turns ON exactly when
/// the routed-expert pool exceeds the LRU expert-cache budget (experts WILL
/// evict), so a compact, sequential, GGUF-native spill copy of the cold tier
/// beats re-faulting the scattered GGUF mmap. `false` (the default) makes the
/// whole feature inert — no files, no locks, no allocations.
static SPILL_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Arm or disarm the disk-spill store. Called once per load from the engine's
/// memory planner with its pool-vs-budget verdict. Replaces the former
/// `RUSTLLAMA_MOE_DISK_SPILL` / `RUSTLLAMA_MOE_STORE_BITS` env gates: the
/// enable is automatic and the store FORMAT is chosen per expert at spill
/// time by [`spill_store_dtype_for`] (near-lossless, GGUF-native).
pub fn set_moe_spill_plan(enabled: bool) {
    SPILL_ENABLED.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the MoE disk-spill store is enabled. The single gate every spill
/// entry point checks first; `false` (default) makes the feature inert (no
/// files, no locks, no allocations).
pub fn moe_spill_enabled() -> bool {
    SPILL_ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Pick the on-disk spill format for one expert weight part from its GGUF
/// source dtype (a pure, deterministic, near-lossless rule — no env var, no
/// measurement):
///
/// - **Already block-quantized** (Q* / IQ* / MX* / ternary / fp4): `None` →
///   spill the native bytes verbatim. They are both lossless AND already
///   compact; re-encoding would only add error for no size win.
/// - **High-precision** (F32 / F16 / BF16): [`Dtype::Q8_0Raw`] when the part
///   is a whole number of 32-wide blocks. Q8_0 is the near-reference 8-bit
///   GGUF weight format, so the cold-tier copy is near-lossless while halving
///   (F16) or quartering (F32) its re-read cost. Non-block geometry → `None`
///   (native).
///
/// Lossy *smaller* cold-tier formats (e.g. Q4_K) are deliberately NOT chosen
/// automatically — they are a measured, coherence-gated, on-device decision.
fn spill_store_dtype_for(src: Dtype, n_elems: usize) -> Option<Dtype> {
    match src {
        Dtype::F32 | Dtype::F16 | Dtype::Bf16 | Dtype::Bf16Raw => {
            if n_elems % 32 == 0 && n_elems > 0 {
                Some(Dtype::Q8_0Raw)
            } else {
                None
            }
        }
        // Already a compact block quant → native verbatim spill (lossless).
        _ => None,
    }
}

/// Encode f32 `values` to a GGUF block-quant payload of `target` (the
/// GGUF-native spill codec). Mirrors the engine's `transcode_f32_to_gguf`
/// sizing. Returns `None` for an unsupported target or non-block geometry —
/// the caller then spills native. Today only [`Dtype::Q8_0Raw`] is produced
/// (see [`spill_store_dtype_for`]); the match is the extension point for
/// lower-bit cold-tier formats once they are validated on-device.
fn spill_encode_gguf(values: &[f32], target: Dtype) -> Option<Vec<u8>> {
    match target {
        Dtype::Q8_0 | Dtype::Q8_0Raw => {
            if values.is_empty() || values.len() % 32 != 0 {
                return None;
            }
            // Q8_0: 34 B / 32-weight block (f16 scale + 32 × i8 codes).
            let mut dst = vec![0u8; (values.len() / 32) * 34];
            rustllama_gguf::encode::encode_q8_0(values, &mut dst);
            Some(dst)
        }
        _ => None,
    }
}

static SPILL_DIR: std::sync::OnceLock<std::sync::RwLock<Option<std::path::PathBuf>>> =
    std::sync::OnceLock::new();

/// Point the spill file at `dir` (the policy layer passes the runtime cache
/// dir). Consulted lazily on the first spill, so call it before the first
/// eviction. When unset, the store falls back to a `rustllama-moe-spill`
/// folder under the OS temp dir. Idempotent.
pub fn set_moe_spill_dir(dir: std::path::PathBuf) {
    let cell = SPILL_DIR.get_or_init(|| std::sync::RwLock::new(None));
    if let Ok(mut w) = cell.write() {
        *w = Some(dir);
    }
}

fn spill_dir() -> std::path::PathBuf {
    if let Some(cell) = SPILL_DIR.get() {
        if let Ok(r) = cell.read() {
            if let Some(d) = r.as_ref() {
                return d.clone();
            }
        }
    }
    std::env::temp_dir().join("rustllama-moe-spill")
}

/// Per-part source metadata for lower-bit requantization, keyed by the gate
/// weight's start address (the exact key the pin cache uses). Filled at load
/// by [`register_layer_experts`] ONLY when lower-bit spill is armed; empty
/// otherwise (native spill needs no dtype).
#[derive(Clone, Copy)]
struct SpillPartMeta {
    dtype: Dtype,
    n_elems: usize,
}

fn spill_part_meta(
) -> &'static std::sync::RwLock<std::collections::HashMap<usize, [SpillPartMeta; 3]>> {
    static M: std::sync::OnceLock<
        std::sync::RwLock<std::collections::HashMap<usize, [SpillPartMeta; 3]>>,
    > = std::sync::OnceLock::new();
    M.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
}

#[derive(Clone, Copy)]
enum SpillEncoding {
    /// Verbatim native bytes (exact round-trip).
    Native,
    /// Re-encoded to a GGUF block-quant format on spill (the GGUF-native
    /// codec). `dtype` is the STORED format (e.g. `Q8_0Raw`); reconstruction
    /// dequantizes it with the existing `rustllama_gguf::dequant` path.
    Gguf { dtype: Dtype },
}

#[derive(Clone, Copy)]
struct SpillPartRec {
    offset: u64,
    stored_len: usize,
    /// Original element count — needed to bound lower-bit decode.
    n_elems: usize,
    /// Original source dtype (carried through for the integrator's context).
    dtype: Dtype,
    encoding: SpillEncoding,
}

struct SpillStore {
    file: Option<std::fs::File>,
    write_off: u64,
    /// gate-addr key → the three (gate, up, down) part records.
    records: std::collections::HashMap<usize, [SpillPartRec; 3]>,
    spilled_bytes: u64,
    evictions_spilled: u64,
    faults_seen: u64,
    reconstructions: u64,
}

impl SpillStore {
    fn new() -> Self {
        Self {
            file: None,
            write_off: 0,
            records: std::collections::HashMap::new(),
            spilled_bytes: 0,
            evictions_spilled: 0,
            faults_seen: 0,
            reconstructions: 0,
        }
    }

    /// Lazily create (truncating) the spill file. Returns `None` on any I/O
    /// error — the caller then simply skips the record, so the expert
    /// re-faults from the GGUF exactly as it does today (never a
    /// correctness problem, only a lost optimization).
    fn ensure_file(&mut self) -> Option<&mut std::fs::File> {
        if self.file.is_none() {
            let dir = spill_dir();
            if std::fs::create_dir_all(&dir).is_err() {
                return None;
            }
            // PID-tagged so concurrent processes never share one store file.
            let path = dir.join(format!("moe-spill-{}.rlspill", std::process::id()));
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .ok()?;
            tracing::debug!(path = %path.display(), "MoE spill store file created");
            self.file = Some(f);
            self.write_off = 0;
        }
        self.file.as_mut()
    }

    fn reset(&mut self) {
        self.records.clear();
        self.spilled_bytes = 0;
        self.write_off = 0;
        if let Some(f) = self.file.as_mut() {
            use std::io::{Seek, SeekFrom};
            let _ = f.set_len(0);
            let _ = f.seek(SeekFrom::Start(0));
        }
    }
}

fn spill_store() -> &'static std::sync::Mutex<SpillStore> {
    static S: std::sync::OnceLock<std::sync::Mutex<SpillStore>> = std::sync::OnceLock::new();
    S.get_or_init(|| std::sync::Mutex::new(SpillStore::new()))
}

/// Dequantize `bytes` of source `dtype` (as stored in the GGUF mmap) to f32.
/// Returns `None` for dtypes we deliberately do NOT requantize (exotic IQ /
/// ternary / fp4 codebook formats, whose extra quant step would compound the
/// error without a size win worth the risk) — the caller then spills those
/// native. Covers the dtypes MoE routed-expert weights realistically use.
fn dtype_dequant_to_f32(dtype: Dtype, bytes: &[u8], n_elems: usize) -> Option<Vec<f32>> {
    use rustllama_gguf::dequant as dq;
    let mut out = vec![0f32; n_elems];
    match dtype {
        Dtype::F32 => {
            for (i, c) in bytes.chunks_exact(4).take(n_elems).enumerate() {
                out[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        Dtype::F16 => dq::dequant_f16(bytes, &mut out),
        Dtype::Bf16 | Dtype::Bf16Raw => dq::dequant_bf16(bytes, &mut out),
        Dtype::Q8_0 | Dtype::Q8_0Raw => dq::dequant_q8_0(bytes, &mut out),
        Dtype::Q4K | Dtype::Q4_KRaw => dq::dequant_q4_k(bytes, &mut out),
        Dtype::Q5K | Dtype::Q5_KRaw => dq::dequant_q5_k(bytes, &mut out),
        Dtype::Q6K | Dtype::Q6_KRaw => dq::dequant_q6_k(bytes, &mut out),
        Dtype::Q4_0Raw => dq::dequant_q4_0(bytes, &mut out),
        Dtype::Q5_0Raw => dq::dequant_q5_0(bytes, &mut out),
        Dtype::Q4_1Raw => dq::dequant_q4_1(bytes, &mut out),
        Dtype::Q5_1Raw => dq::dequant_q5_1(bytes, &mut out),
        Dtype::Q2_KRaw => dq::dequant_q2_k(bytes, &mut out),
        Dtype::Q3_KRaw => dq::dequant_q3_k(bytes, &mut out),
        Dtype::IQ4_XSRaw => dq::dequant_iq4_xs(bytes, &mut out),
        Dtype::IQ4_NLRaw => dq::dequant_iq4_nl(bytes, &mut out),
        // Exotic codebook / ternary / fp4 formats → spill native instead.
        _ => return None,
    }
    Some(out)
}

/// Eviction → spill. Copies (optionally requantizes) the victim expert's
/// three weight sub-ranges into the spill file and records where. Called from
/// [`pin_expert_locked`]'s eviction loop while the pin lock is held AND the
/// victim's pages are still resident, so the raw reads are valid. Best-effort:
/// any I/O failure just skips the record (the expert falls back to a GGUF
/// re-fault). Guarded by [`moe_spill_enabled`] at the call site.
fn spill_store_on_evict(gate_key: usize, ranges: &[(usize, usize); 3]) {
    // Per-part source metadata (dtype + element count), captured at load by
    // [`register_layer_experts`]. Needed to decide the spill format and to
    // dequantize the source for a GGUF re-encode; missing → native spill.
    let meta = spill_part_meta()
        .read()
        .ok()
        .and_then(|m| m.get(&gate_key).copied());
    let mut store = match spill_store().lock() {
        Ok(s) => s,
        Err(_) => return,
    };
    // Already spilled (re-eviction of a re-pinned expert)? The bytes are
    // identical across evictions, so keep the first record.
    if store.records.contains_key(&gate_key) {
        return;
    }
    let mut recs: [SpillPartRec; 3] = [SpillPartRec {
        offset: 0,
        stored_len: 0,
        n_elems: 0,
        dtype: Dtype::F32,
        encoding: SpillEncoding::Native,
    }; 3];
    let mut ok = true;
    for i in 0..3 {
        let (addr, len) = ranges[i];
        if addr == 0 || len == 0 {
            ok = false;
            break;
        }
        // SAFETY: the victim is resident (VirtualLock'd) at this seam and the
        // GGUF mmap outlives it; addr/len describe a live weight sub-range,
        // the same invariant `expert_mem_lock::unlock` relies on below.
        let src: &[u8] = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
        let pm = meta.map(|m| m[i]);
        // Format decision (GGUF-native, near-lossless): a high-precision
        // (F16/F32/BF16) source re-encodes to a compact GGUF block quant
        // (Q8_0) for a cheaper cold-tier re-read; everything else — and any
        // dequant/encode failure — spills the native bytes verbatim
        // (lossless, bit-identical to the mmap).
        let (payload, enc, dtype, n_elems): (std::borrow::Cow<[u8]>, SpillEncoding, Dtype, usize) =
            match pm.and_then(|pm| {
                let target = spill_store_dtype_for(pm.dtype, pm.n_elems)?;
                let f32s = dtype_dequant_to_f32(pm.dtype, src, pm.n_elems)?;
                let bytes = spill_encode_gguf(&f32s, target)?;
                Some((bytes, target, pm.dtype, pm.n_elems))
            }) {
                Some((bytes, target, orig_dtype, n_elems)) => (
                    std::borrow::Cow::Owned(bytes),
                    SpillEncoding::Gguf { dtype: target },
                    orig_dtype,
                    n_elems,
                ),
                None => (
                    std::borrow::Cow::Borrowed(src),
                    SpillEncoding::Native,
                    pm.map(|m| m.dtype).unwrap_or(Dtype::F32),
                    pm.map(|m| m.n_elems).unwrap_or(0),
                ),
            };
        let off = store.write_off;
        let stored = payload.len();
        let write_ok = {
            let payload_ref: &[u8] = &payload;
            match store.ensure_file() {
                Some(f) => {
                    use std::io::{Seek, SeekFrom, Write};
                    f.seek(SeekFrom::Start(off)).is_ok() && f.write_all(payload_ref).is_ok()
                }
                None => false,
            }
        };
        if !write_ok {
            ok = false;
            break;
        }
        store.write_off += stored as u64;
        store.spilled_bytes += stored as u64;
        recs[i] = SpillPartRec {
            offset: off,
            stored_len: stored,
            n_elems,
            dtype,
            encoding: enc,
        };
    }
    if ok {
        store.records.insert(gate_key, recs);
        store.evictions_spilled += 1;
    }
}

/// Routing-miss → fault-in telemetry hook. Called from the miss branch of
/// [`expert_pin_touch`] when the store is enabled: records that a resident
/// miss occurred for an expert we may hold a spilled copy of. The actual byte
/// reconstruction is [`moe_spill_reconstruct`], which the MoE forward /
/// integrator calls to obtain the expert's weights without a full-precision
/// GGUF re-read. Kept cheap (one lock + lookup) so the decode miss path isn't
/// burdened.
fn spill_store_note_fault(gate_key: usize) {
    if let Ok(mut store) = spill_store().lock() {
        if store.records.contains_key(&gate_key) {
            store.faults_seen += 1;
        }
    }
}

/// Drop all spilled records + truncate the spill file (model reload). Called
/// from [`expert_pin_clear`] under the same enable gate.
fn spill_store_reset() {
    if let Ok(mut store) = spill_store().lock() {
        store.reset();
    }
    if let Ok(mut m) = spill_part_meta().write() {
        m.clear();
    }
}

/// One reconstructed expert weight part, as handed back on fault-in.
pub enum SpilledPart {
    /// Verbatim native bytes (source `dtype` preserved) — blit straight back.
    Native { bytes: Vec<u8>, dtype: Dtype },
    /// Dequantized f32 values (the source was requantized to a lower
    /// bit-width on spill); `dtype` is the ORIGINAL source dtype.
    Dequant { values: Vec<f32>, dtype: Dtype },
}

/// A spilled expert reconstructed from the secondary store: gate, up, down in
/// that order.
pub struct SpilledExpert {
    pub parts: Vec<SpilledPart>,
}

/// Reconstruct a previously-spilled expert from the secondary store, keyed by
/// its gate weight's start address (`gate.storage.mmap_borrowed_ptr_len().0
/// as usize` — the same key the pin cache uses). Returns `None` when the
/// store is disabled, the expert was never spilled, or a read fails (the
/// caller then falls back to the GGUF as before). Reproduces the native bytes
/// exactly, or the source weights within one lower-bit quant step.
pub fn moe_spill_reconstruct(gate_key: usize) -> Option<SpilledExpert> {
    if !moe_spill_enabled() {
        return None;
    }
    let mut store = spill_store().lock().ok()?;
    let recs = *store.records.get(&gate_key)?;
    let mut parts = Vec::with_capacity(3);
    for rec in recs.iter() {
        let mut buf = vec![0u8; rec.stored_len];
        {
            use std::io::{Read, Seek, SeekFrom};
            let f = store.file.as_mut()?;
            if f.seek(SeekFrom::Start(rec.offset)).is_err() || f.read_exact(&mut buf).is_err() {
                return None;
            }
        }
        let part = match rec.encoding {
            SpillEncoding::Native => SpilledPart::Native {
                bytes: buf,
                dtype: rec.dtype,
            },
            // GGUF-native cold-tier copy: dequantize the STORED format with
            // the shared `rustllama_gguf::dequant` path (the same reference
            // the matvec kernels are parity-checked against), hand back f32.
            // `rec.dtype` is the ORIGINAL source dtype (integrator context).
            SpillEncoding::Gguf { dtype } => SpilledPart::Dequant {
                values: dtype_dequant_to_f32(dtype, &buf, rec.n_elems)
                    .unwrap_or_else(|| vec![0.0; rec.n_elems]),
                dtype: rec.dtype,
            },
        };
        parts.push(part);
    }
    store.reconstructions += 1;
    Some(SpilledExpert { parts })
}

/// Point-in-time spill-store telemetry (separate from [`ExpertCacheStats`] so
/// the existing struct's shape is untouched).
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeSpillStats {
    pub enabled: bool,
    pub records: usize,
    pub spilled_bytes: u64,
    pub evictions_spilled: u64,
    pub faults_seen: u64,
    pub reconstructions: u64,
}

/// Snapshot the spill-store counters. Cheap; takes no lock when disabled.
pub fn moe_spill_stats() -> MoeSpillStats {
    if !moe_spill_enabled() {
        return MoeSpillStats::default();
    }
    let store = spill_store().lock().expect("moe spill store lock");
    MoeSpillStats {
        enabled: true,
        records: store.records.len(),
        spilled_bytes: store.spilled_bytes,
        evictions_spilled: store.evictions_spilled,
        faults_seen: store.faults_seen,
        reconstructions: store.reconstructions,
    }
}

// ---------------------------------------------------------------
// Expert range registry + pre-pin + async readahead
// ---------------------------------------------------------------

/// The three locked-range candidates for one expert: gate/up/down
/// `(addr, len)` byte ranges inside the GGUF mmap.
type ExpertRangeTriple = [(usize, usize); 3];
type ExpertRangeMap = std::collections::HashMap<ExpertKey, ExpertRangeTriple>;

/// (layer, expert) → the three locked-range candidates. Filled at
/// model load by [`register_layer_experts`] when the expert views are
/// file-backed; consumed by [`expert_prepin`] (learning-cache
/// pre-pin) and the readahead thread (prefetch by key without
/// touching tensors).
fn expert_ranges() -> &'static std::sync::RwLock<ExpertRangeMap> {
    static RANGES: std::sync::OnceLock<std::sync::RwLock<ExpertRangeMap>> =
        std::sync::OnceLock::new();
    RANGES.get_or_init(|| std::sync::RwLock::new(ExpertRangeMap::new()))
}

/// Whole-layer expert-pool ranges: layer → the three *fused* tensor
/// spans (gate/up/down across every expert). Fed by
/// [`register_layer_experts`] (per-expert slices are consecutive
/// carves of the fused tensor, so the union is one contiguous span
/// per tensor); consumed by [`note_prefill_layer`] — prefill touches
/// (nearly) every expert of a layer, so the layer-ahead readahead
/// streams the whole pool in three coalesced ranges.
fn layer_pool_ranges(
) -> &'static std::sync::RwLock<std::collections::HashMap<u32, ExpertRangeTriple>> {
    static POOLS: std::sync::OnceLock<
        std::sync::RwLock<std::collections::HashMap<u32, ExpertRangeTriple>>,
    > = std::sync::OnceLock::new();
    POOLS.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
}

/// Register one MoE layer's per-expert weight ranges for prefetch /
/// pre-pin. Called from the model loader right after the per-expert
/// views are carved. No-ops per expert unless all three views are
/// zero-copy file-backed (`MmapBorrowed`) — owned-heap experts are
/// always resident and need neither service.
pub fn register_layer_experts(layer: u32, gate: &[Tensor], up: &[Tensor], down: &[Tensor]) {
    // Capture per-part source dtype/shape so the eviction seam can pick a
    // spill format and (for a GGUF re-encode) dequantize the source. The MoE
    // disk-spill enable is decided LATER (the engine's load-time memory
    // planner, after this runs), so the meta is captured unconditionally —
    // it's a few dozen bytes per expert and untouched when spill stays off.
    let mut spill_metas: Vec<(usize, [SpillPartMeta; 3])> = Vec::new();
    let mut map = expert_ranges().write().expect("expert-range lock");
    let n = gate.len().min(up.len()).min(down.len());
    // Whole-pool span accumulators: (min addr, max end) per tensor.
    let mut pool: Option<[(usize, usize); 3]> = None;
    let mut all_backed = true;
    for e in 0..n {
        let (Some(g), Some(u), Some(d)) = (
            gate[e].storage.mmap_borrowed_ptr_len(),
            up[e].storage.mmap_borrowed_ptr_len(),
            down[e].storage.mmap_borrowed_ptr_len(),
        ) else {
            all_backed = false;
            continue;
        };
        let triple = [
            (g.0 as usize, g.1),
            (u.0 as usize, u.1),
            (d.0 as usize, d.1),
        ];
        map.insert(ExpertKey::new(layer, e as u32), triple);
        spill_metas.push((
            g.0 as usize,
            [
                SpillPartMeta {
                    dtype: gate[e].dtype,
                    n_elems: gate[e].element_count() as usize,
                },
                SpillPartMeta {
                    dtype: up[e].dtype,
                    n_elems: up[e].element_count() as usize,
                },
                SpillPartMeta {
                    dtype: down[e].dtype,
                    n_elems: down[e].element_count() as usize,
                },
            ],
        ));
        pool = Some(match pool {
            None => triple.map(|(a, l)| (a, a + l)),
            Some(mut p) => {
                for i in 0..3 {
                    p[i].0 = p[i].0.min(triple[i].0);
                    p[i].1 = p[i].1.max(triple[i].0 + triple[i].1);
                }
                p
            }
        });
    }
    drop(map);
    if !spill_metas.is_empty() {
        let mut mm = spill_part_meta().write().expect("spill-meta lock");
        for (k, v) in spill_metas {
            mm.insert(k, v);
        }
    }
    if all_backed {
        if let Some(p) = pool {
            layer_pool_ranges()
                .write()
                .expect("layer-pool lock")
                .insert(layer, p.map(|(start, end)| (start, end - start)));
        }
    }
}

/// Number of (layer, expert) pairs currently registered. `0` with the
/// cache enabled means the experts aren't file-backed (zero-copy off)
/// — the engine warns on that combination at load.
pub fn expert_registry_len() -> usize {
    expert_ranges().read().expect("expert-range lock").len()
}

/// Total bytes across every registered expert's three weight ranges —
/// the size of the routed-expert pool the cache could ever hold.
/// Upper-bounds the useful expert-cache budget for the memory-budget
/// planner (pinning more than the pool is pure waste).
pub fn expert_registry_total_bytes() -> u64 {
    expert_ranges()
        .read()
        .expect("expert-range lock")
        .values()
        .map(|r| r.iter().map(|x| x.1 as u64).sum::<u64>())
        .sum()
}

/// Forget layer `layer`'s registered experts: their weights moved out of the file
/// mapping (`LlamaModel::relocate_moe_host_experts`), so the pre-pin and readahead must
/// not page in the mapped ranges nothing reads.
pub fn expert_registry_drop_layer(layer: u32) {
    expert_ranges()
        .write()
        .expect("expert-range lock")
        .retain(|k, _| k.layer != layer);
}

/// Drop all registered ranges (model reload / teardown).
/// Dense per-layer weight spans for layer-ahead readahead: the
/// coalesced file-backed (addr, len) ranges of every weight tensor
/// in one transformer layer. FreeToken's double-buffered prefill
/// streaming, applied to DENSE weights: unlike MoE experts there is
/// no usage pattern to learn (every weight is touched every token),
/// but the ACCESS ORDER is perfectly sequential by layer — so under
/// memory pressure, prefetching layer L+1's spans while L computes
/// converts random-eviction page-cache thrash into overlapped
/// sequential reads. Advisory and lossy, like the expert readahead.
fn dense_layer_ranges(
) -> &'static std::sync::RwLock<std::collections::HashMap<u32, Vec<(usize, usize)>>> {
    static M: std::sync::OnceLock<
        std::sync::RwLock<std::collections::HashMap<u32, Vec<(usize, usize)>>>,
    > = std::sync::OnceLock::new();
    M.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
}

/// Register one layer's dense weight tensors for layer-ahead
/// readahead. Non-file-backed tensors (owned copies) are skipped —
/// they can't be evicted, so there is nothing to prefetch. Adjacent
/// spans (gap <= 2 MiB) are coalesced so the prefetch call count
/// stays small.
pub fn register_layer_dense_ranges(layer: u32, tensors: &[&Tensor]) {
    let mut spans: Vec<(usize, usize)> = tensors
        .iter()
        .filter_map(|t| t.storage.mmap_borrowed_ptr_len())
        .map(|(p, l)| (p as usize, l))
        .collect();
    if spans.is_empty() {
        return;
    }
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (a, l) in spans {
        match merged.last_mut() {
            Some((ma, ml)) if a <= *ma + *ml + (2 << 20) => {
                let end = (a + l).max(*ma + *ml);
                *ml = end - *ma;
            }
            _ => merged.push((a, l)),
        }
    }
    dense_layer_ranges()
        .write()
        .expect("dense-range lock")
        .insert(layer, merged);
}

/// Number of layers with registered dense readahead spans.
pub fn dense_registry_len() -> usize {
    dense_layer_ranges().read().expect("dense-range lock").len()
}

/// `RUSTLLAMA_DENSE_READAHEAD=0` disables the dense layer-ahead
/// prefetch (default ON — advisory hints on resident pages are
/// near-free, and the win appears exactly when RAM pressure starts
/// evicting weight pages mid-sweep).
fn dense_readahead_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("RUSTLLAMA_DENSE_READAHEAD").as_deref() != Ok("0"))
}

pub fn expert_registry_clear() {
    dense_layer_ranges()
        .write()
        .expect("dense-range lock")
        .clear();
    expert_ranges().write().expect("expert-range lock").clear();
    layer_pool_ranges()
        .write()
        .expect("layer-pool lock")
        .clear();
    // The per-part spill meta is captured unconditionally at register, so
    // clear it here too (not only on the enable-gated spill_store_reset) —
    // otherwise stale gate-addr → (dtype, n_elems) entries from a prior model
    // would outlive their mmap across a reload.
    spill_part_meta().write().expect("spill-meta lock").clear();
}

/// Pre-pin `ranked` experts (hottest first) up to `max_bytes`,
/// resolving ranges through the registry. Called by the engine at
/// load with the learning-cache ranking, before the first prefill.
/// Pins are inserted refcount-0 (immediately evictable under
/// pressure) with LRU ticks ordered so the hottest expert is the
/// last eviction candidate. Returns `(experts_pinned, bytes_pinned)`.
pub fn expert_prepin(ranked: &[ExpertKey], max_bytes: u64) -> (usize, u64) {
    let budget = moe_expert_cache_max_bytes() as usize;
    let cap = (max_bytes as usize).min(budget);
    if cap == 0 || ranked.is_empty() {
        return (0, 0);
    }
    let ranges_map = expert_ranges().read().expect("expert-range lock");
    // Select the hottest prefix that fits the cap, then pin it in
    // reverse (coldest→hottest) so the hottest carries the highest
    // LRU tick and is evicted last.
    let mut selected: Vec<(usize, ExpertRangeTriple, usize)> = Vec::new();
    let mut planned = 0usize;
    for k in ranked {
        let Some(r) = ranges_map.get(k) else { continue };
        let need: usize = r.iter().map(|x| x.1).sum();
        if planned + need > cap {
            break; // experts are uniform-sized; the first overflow ends the fill
        }
        planned += need;
        selected.push((r[0].0, *r, need));
    }
    drop(ranges_map);
    let mut c = expert_pins().lock().expect("expert-pin lock");
    let mut pinned = 0usize;
    let mut bytes = 0u64;
    for (key, ranges, need) in selected.into_iter().rev() {
        if c.resident.contains_key(&key) {
            continue;
        }
        c.tick += 1;
        let now = c.tick;
        if pin_expert_locked(&mut c, key, ranges, budget, 0, now) {
            pinned += 1;
            bytes += need as u64;
        } else {
            // VirtualLock refusal here means the working-set quota is
            // exhausted — further attempts will fail the same way.
            break;
        }
    }
    (pinned, bytes)
}

/// Advisory `PrefetchVirtualMemory` for the readahead thread. The
/// models crate has no `windows-sys` dep, so the two calls are
/// declared inline (same pattern as `expert_mem_lock`). Linux/macOS
/// is a no-op.
#[cfg(windows)]
mod expert_prefetch_sys {
    #[repr(C)]
    struct Win32MemoryRangeEntry {
        virtual_address: *mut core::ffi::c_void,
        number_of_bytes: usize,
    }
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn PrefetchVirtualMemory(
            h_process: *mut core::ffi::c_void,
            number_of_entries: usize,
            virtual_addresses: *const Win32MemoryRangeEntry,
            flags: u32,
        ) -> i32;
    }
    /// Best-effort prefetch of the given ranges in one syscall. The
    /// kernel validates the ranges itself, so a stale entry (model
    /// unloaded mid-flight) fails the call harmlessly — nothing is
    /// dereferenced from user code.
    pub fn prefetch(regions: &[(usize, usize)]) {
        if regions.is_empty() {
            return;
        }
        let entries: Vec<Win32MemoryRangeEntry> = regions
            .iter()
            .map(|&(addr, len)| Win32MemoryRangeEntry {
                virtual_address: addr as *mut core::ffi::c_void,
                number_of_bytes: len,
            })
            .collect();
        // SAFETY: entries/count are consistent; the kernel validates
        // the addresses (advisory call, no user-side dereference).
        unsafe {
            let _ = PrefetchVirtualMemory(GetCurrentProcess(), entries.len(), entries.as_ptr(), 0);
        }
    }
}
#[cfg(not(windows))]
mod expert_prefetch_sys {
    pub fn prefetch(_regions: &[(usize, usize)]) {}
}

/// `RUSTLLAMA_MOE_EXPERT_READAHEAD` — default ON (the readahead only
/// runs when the expert cache itself is enabled). `0`/`false` opts out.
fn expert_readahead_enabled() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("RUSTLLAMA_MOE_EXPERT_READAHEAD")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .unwrap_or(true)
    })
}

/// Readahead request: either a set of specific experts (decode-time
/// routing hints) or a whole layer's fused expert pool (prefill
/// layer-ahead streaming — prefill touches nearly every expert of a
/// layer, so three coalesced whole-tensor ranges beat hundreds of
/// per-expert ones).
enum PrefetchReq {
    Experts(Vec<ExpertKey>),
    LayerPool(u32),
    DenseLayer(u32),
}

/// Sender to the readahead thread, spawned lazily on first use. The
/// channel is small and lossy on purpose: prefetch is advisory, so
/// when the disk can't keep up we drop requests instead of queueing
/// stale ones behind the decode loop.
fn expert_prefetch_tx() -> &'static std::sync::mpsc::SyncSender<PrefetchReq> {
    static TX: std::sync::OnceLock<std::sync::mpsc::SyncSender<PrefetchReq>> =
        std::sync::OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<PrefetchReq>(64);
        std::thread::Builder::new()
            .name("rl-expert-readahead".into())
            .spawn(move || {
                while let Ok(req) = rx.recv() {
                    match req {
                        PrefetchReq::Experts(keys) => {
                            // Resolve ranges for keys that aren't already
                            // pinned; the OS page cache dedupes repeat
                            // prefetches of resident pages cheaply.
                            let mut regions: Vec<(usize, usize)> =
                                Vec::with_capacity(keys.len() * 3);
                            {
                                let ranges_map = expert_ranges().read().expect("expert-range lock");
                                let pins = expert_pins().lock().expect("expert-pin lock");
                                for k in keys {
                                    let Some(r) = ranges_map.get(&k) else {
                                        continue;
                                    };
                                    if pins.resident.contains_key(&r[0].0) {
                                        continue; // pinned ⇒ already resident
                                    }
                                    regions.extend_from_slice(r);
                                }
                            }
                            expert_prefetch_sys::prefetch(&regions);
                        }
                        PrefetchReq::DenseLayer(layer) => {
                            let regions: Vec<(usize, usize)> = dense_layer_ranges()
                                .read()
                                .expect("dense-range lock")
                                .get(&layer)
                                .cloned()
                                .unwrap_or_default();
                            if !regions.is_empty() {
                                expert_prefetch_sys::prefetch(&regions);
                            }
                        }
                        PrefetchReq::LayerPool(layer) => {
                            let regions = layer_pool_ranges()
                                .read()
                                .expect("layer-pool lock")
                                .get(&layer)
                                .map(|r| r.to_vec());
                            if let Some(regions) = regions {
                                expert_prefetch_sys::prefetch(&regions);
                            }
                        }
                    }
                }
            })
            .expect("spawn expert readahead thread");
        tx
    })
}

/// Layer-ahead prefill readahead (FreeToken's double-buffered prefill
/// streaming, downgraded correctly for a shared-memory host: it's
/// disk → page cache, not RAM → VRAM). Called by the chunk-prefill
/// forward at the start of each MoE layer with `layer + 1`: the next
/// layer's whole expert pool starts faulting in from disk while this
/// layer computes — and it can start before that layer's routing is
/// known, because a big-enough chunk touches nearly every expert.
/// Advisory and lossy like every other readahead hint.
pub fn note_prefill_layer(layer: u32) {
    // Dense layer-ahead hint (prefill AND decode call sites): fires
    // whenever dense spans are registered, independent of the MoE
    // expert cache. Cheap early-outs keep this ~free per layer.
    if dense_readahead_enabled() && dense_registry_len() != 0 {
        let _ = expert_prefetch_tx().try_send(PrefetchReq::DenseLayer(layer));
    }
    if moe_expert_cache_max_bytes() == 0 || !expert_readahead_enabled() {
        return;
    }
    let _ = expert_prefetch_tx().try_send(PrefetchReq::LayerPool(layer));
}

/// Hint the readahead thread about this token's routed experts.
/// Called from the MoE forward right after routing, before the first
/// expert matvec: prefetches the picked experts for the current layer
/// (covers picks 2..K while pick 1 computes) plus the same expert
/// indices for the next two layers (routing correlates across
/// adjacent layers). Never blocks — a full channel drops the hint.
pub fn note_routed_experts(picks: &[(usize, f32)]) {
    if moe_expert_cache_max_bytes() == 0 || !expert_readahead_enabled() {
        return;
    }
    let layer = current_layer_idx();
    let mut keys: Vec<ExpertKey> = Vec::with_capacity(picks.len() * 3);
    for l in layer..layer.saturating_add(3) {
        for (e, _) in picks {
            keys.push(ExpertKey::new(l, *e as u32));
        }
    }
    let _ = expert_prefetch_tx().try_send(PrefetchReq::Experts(keys));
}

/// The host bytes of the routed experts that MoE expert placement keeps in HOST memory
/// — a model larger than the GPU: those layers' attention, router and shared expert run
/// on the GPU, the routed experts on the CPU (the decode step graph's host nodes, a short
/// prefill chunk's FFN after the device block) or streamed through the prefill staging
/// buffer (a long chunk) — never uploaded. Each loaded model registers its own for its
/// life ([`MoeHostExperts`]); by ADDRESS, since two loaded models share tensor names
/// (`blk.3.ffn_up_exps`). Entries: (registration id, start, end).
static MOE_HOST_RANGES: std::sync::RwLock<Vec<(u64, usize, usize)>> =
    std::sync::RwLock::new(Vec::new());
static MOE_HOST_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MOE_REG_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A model's host-expert byte ranges, registered while it lives (see `MOE_HOST_RANGES`).
pub struct MoeHostExperts {
    id: u64,
}

impl MoeHostExperts {
    /// Register `(ptr, len)` ranges of host-resident routed expert tensors.
    pub fn register(ranges: &[(usize, usize)]) -> Self {
        let id = MOE_REG_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut g = MOE_HOST_RANGES.write().unwrap_or_else(|e| e.into_inner());
        g.extend(
            ranges
                .iter()
                .filter(|&&(_, len)| len > 0)
                .map(|&(p, len)| (id, p, p + len)),
        );
        MOE_HOST_ANY.store(!g.is_empty(), std::sync::atomic::Ordering::Relaxed);
        Self { id }
    }
}

impl Drop for MoeHostExperts {
    fn drop(&mut self) {
        let mut g = MOE_HOST_RANGES.write().unwrap_or_else(|e| e.into_inner());
        g.retain(|r| r.0 != self.id);
        MOE_HOST_ANY.store(!g.is_empty(), std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether `t` is (a per-expert view of) a routed expert tensor a loaded model keeps in
/// host memory. Only host-addressable storage is looked at: device storage never is one.
fn moe_host_expert_weight(t: &Tensor) -> bool {
    use rustllama_tensor::Storage;
    if !MOE_HOST_ANY.load(std::sync::atomic::Ordering::Relaxed)
        || !is_moe_routed_expert_weight(&t.name)
    {
        return false;
    }
    let p = match &t.storage {
        s @ (Storage::CpuOwned(_)
        | Storage::CpuOwnedSlice { .. }
        | Storage::MmapBorrowed { .. }) => s.as_bytes().as_ptr() as usize,
        _ => return false,
    };
    MOE_HOST_RANGES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(_, s, e)| p >= s && p < e)
}

/// [`tensor_forced_to_cpu`] for a weight: also true for a routed expert that MoE expert
/// placement keeps in host memory (`MOE_HOST_RANGES`) — a CPU tensor whatever else
/// decides. The dispatch gates call this.
pub fn weight_forced_to_cpu(t: &Tensor) -> bool {
    moe_host_expert_weight(t) || tensor_forced_to_cpu(&t.name)
}

/// The prefill staging buffers' claims (`ck::CudaMatvecCache::reserve_moe_stage`): each
/// loaded model with host-expert layers holds one for its life — its largest layer's
/// staging bytes, whether its experts are page-locked, and the CUDA devices whose layers
/// stream them (one under the single-GPU placement; every pipeline stage that holds a
/// host-expert layer). Each device's buffer is the largest claim on it, its copies DMA'd
/// straight from host memory only where every claimant there is page-locked (else
/// through the stager's ring). Entries: (claim id, bytes, direct, device bit mask).
static MOE_STAGE_CLAIMS: Mutex<Vec<(u64, usize, bool, u64)>> = Mutex::new(Vec::new());

/// A model's claim on the prefill staging buffers (see `MOE_STAGE_CLAIMS`); dropping it
/// shrinks or frees each of its devices' buffers to the remaining claims.
pub struct MoeStageClaim {
    id: u64,
    mask: u64,
}

fn device_bit(device: u32) -> u64 {
    1u64 << device.min(63)
}

/// The staging size + direct mode the live claims need on CUDA `device`.
fn moe_stage_claimed(device: u32) -> (usize, bool) {
    let g = MOE_STAGE_CLAIMS.lock().unwrap_or_else(|e| e.into_inner());
    let on = || g.iter().filter(|c| c.3 & device_bit(device) != 0);
    (on().map(|c| c.1).max().unwrap_or(0), on().all(|c| c.2))
}

/// Size `device`'s staging buffer to its live claims: shrink (free, then re-reserve) or
/// grow. `false` = growing failed (no room).
fn moe_stage_settle(device: u32) -> bool {
    let (need, direct) = moe_stage_claimed(device);
    // Waits out any copy still in flight before a shrink frees the buffer.
    if need < cuda_moe_stage_bytes_on(device) {
        cuda_reserve_moe_stage(device, 0, false);
    }
    need == 0 || cuda_reserve_moe_stage(device, need, direct)
}

/// Claim `bytes` of a prefill staging buffer on each CUDA device in `devices` (`direct`:
/// the claimant's experts are page-locked), growing them if needed. `None` when a buffer
/// cannot be had (no CUDA, or no room on one of them): the claimant's host layers then
/// run their prefill FFN on the CPU.
pub fn cuda_claim_moe_stage(bytes: usize, direct: bool, devices: &[u32]) -> Option<MoeStageClaim> {
    if bytes == 0 || devices.is_empty() || !cuda_active() {
        return None;
    }
    let id = MOE_REG_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mask = devices.iter().fold(0u64, |m, &d| m | device_bit(d));
    MOE_STAGE_CLAIMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((id, bytes, direct, mask));
    if devices.iter().all(|&d| moe_stage_settle(d)) {
        return Some(MoeStageClaim { id, mask });
    }
    // Back out: every device returns to what the other claims need.
    drop(MoeStageClaim { id, mask });
    None
}

impl Drop for MoeStageClaim {
    fn drop(&mut self) {
        MOE_STAGE_CLAIMS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| c.0 != self.id);
        for d in (0..64u32).filter(|&d| self.mask & device_bit(d) != 0) {
            moe_stage_settle(d);
        }
    }
}

/// A routed expert tensor (or a per-expert view of one) — not the router.
fn is_moe_routed_expert_weight(tensor_name: &str) -> bool {
    tensor_name.contains("ffn_gate_exps")
        || tensor_name.contains("ffn_up_exps")
        || tensor_name.contains("ffn_down_exps")
}

/// G8: recognise MoE per-expert FFN tensor names. GGUF conventions
/// across Mixtral / Qwen-MoE / DeepSeek-MoE / Qwen3.5-MoE pin the
/// routed-expert weights to one of these substring patterns. Shared
/// expert and routing softmax stay on the GPU path.
fn is_moe_expert_weight(tensor_name: &str) -> bool {
    tensor_name.contains("ffn_gate_exps")
        || tensor_name.contains("ffn_up_exps")
        || tensor_name.contains("ffn_down_exps")
        || tensor_name.contains("ffn_gate_inp") // router gate (tiny matvec; CPU is fine)
}

/// Set the per-thread FlashAttention-decode flag. Engine generate
/// paths call this at the start of each request with the current
/// `[inference].flash_attention` config value. The previous value
/// is unused — callers don't need to restore it because the engine
/// always sets it explicitly per call.
pub fn set_flash_attention(enabled: bool) {
    FLASH_ATTENTION.with(|f| f.set(enabled));
}

/// Read the per-thread FlashAttention-decode flag. The attention
/// dispatch in `llama_arch::forward_one` consults this to choose
/// between [`rustllama_kernels_cpu::gqa_attention_one_step`] (the
/// standard 3-pass implementation) and
/// [`rustllama_kernels_cpu::gqa_attention_flash_decode`] (online
/// softmax, no scores scratch).
pub fn flash_attention_enabled() -> bool {
    FLASH_ATTENTION.with(|f| f.get())
}

// P19 — per-`kv_len`-bucket tuned KV_TILE winners for the SYCL flash-attn-v3
// decode kernel: `[short (<512), mid (512..4096), long (>=4096)]`. `0` = no
// tuned winner for that bucket → the kernel falls back to its built-in
// env+kv_len heuristic (byte-identical pre-P19). Set once at model load from the
// tuner cache (`TuningResult::flash_v3_kv_tile_by_bucket`) via
// [`set_flash_v3_kv_tiles`]; read per flash-decode call via [`fa_v3_tile_for`].
// Globals (not thread-local): the winner is a per-(system, model) constant
// shared across all generate threads.
static FLASH_V3_TILE_SHORT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static FLASH_V3_TILE_MID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static FLASH_V3_TILE_LONG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// P19: install the per-`kv_len`-bucket flash-v3 KV_TILE winners (`[short, mid,
/// long]`, each 0/16/32/64). Called at model load from
/// `TuningResult::flash_v3_kv_tile_by_bucket`. A `0` or out-of-set value leaves
/// that bucket on the kernel's built-in heuristic (so the default is
/// byte-identical to pre-P19).
pub fn set_flash_v3_kv_tiles(short: u32, mid: u32, long: u32) {
    use std::sync::atomic::Ordering;
    let norm = |v: u32| if matches!(v, 16 | 32 | 64) { v } else { 0 };
    FLASH_V3_TILE_SHORT.store(norm(short), Ordering::Relaxed);
    FLASH_V3_TILE_MID.store(norm(mid), Ordering::Relaxed);
    FLASH_V3_TILE_LONG.store(norm(long), Ordering::Relaxed);
}

/// P19: the tuned KV_TILE for this `kv_len`'s bucket, or `0` when untuned (→ the
/// kernel's built-in env+kv_len heuristic). Buckets match the kernel's
/// empirical crossover points (`<512`, `512..4096`, `>=4096`).
pub fn fa_v3_tile_for(kv_len: u32) -> u32 {
    use std::sync::atomic::Ordering;
    let a = if kv_len < 512 {
        &FLASH_V3_TILE_SHORT
    } else if kv_len >= 4096 {
        &FLASH_V3_TILE_LONG
    } else {
        &FLASH_V3_TILE_MID
    };
    a.load(Ordering::Relaxed)
}

/// RAII guard: installs a SYCL stream on the current thread on
/// construction and clears it on drop. Returns `None` if the SYCL
/// crate is in mock mode or no device is visible — callers then
/// just continue on the CPU path, no error to handle.
///
/// Holding multiple guards on the same thread is not supported;
/// the most recently installed guard wins, and dropping any guard
/// clears the slot. Generation paths only install one at a time so
/// this is fine in practice.
pub struct SyclStreamGuard {
    _marker: std::marker::PhantomData<*const ()>,
}

impl SyclStreamGuard {
    /// Try to install a SYCL stream for the given device index on
    /// the current thread. Returns `Some(guard)` on success, `None`
    /// if SYCL is unavailable (mock build, no device, etc.). The
    /// caller should treat `None` as "stay on CPU" — not an error.
    pub fn install(device_index: u32) -> Option<Self> {
        let stream = sk::create_stream(device_index).ok()?;
        SYCL_STREAM.with(|s| {
            *s.borrow_mut() = Some(stream);
        });
        Some(Self {
            _marker: std::marker::PhantomData,
        })
    }
}

impl Drop for SyclStreamGuard {
    fn drop(&mut self) {
        SYCL_STREAM.with(|s| {
            *s.borrow_mut() = None;
        });
    }
}

/// Returns `true` if a SYCL stream is currently installed on this
/// thread. Used by `cargo test` to skip the SYCL path in unit tests
/// without faking it out.
pub fn has_sycl_stream() -> bool {
    SYCL_STREAM.with(|s| s.borrow().is_some())
}

/// Try to run RMSNorm on the SYCL device installed on this thread.
/// Returns `true` if the kernel ran (and wrote `y`); `false` if
/// there's no stream installed or the kernel call failed. CPU
/// fallback is the caller's responsibility — pattern:
///
/// ```ignore
/// if !try_rmsnorm_f32(x, w, y, d, eps) {
///     k::rmsnorm_f32_row(x, w, y, eps);
/// }
/// ```
///
/// Conversion: f32 inputs are quantised to f16 bit patterns for the
/// kernel, then dequantised on output. The CPU kernel also operates
/// on f32 with the same f16-equivalent precision; `doctor
/// --sycl-parity` verifies the two paths agree within ~1e-2 for
/// d=4096.
///
/// `n_rows` is implicit: the function assumes `x.len() == y.len()`
/// and `x.len() % d == 0`, mirroring the CPU kernel's contract.
pub fn try_rmsnorm_f32(x: &[f32], w: &[f32], y: &mut [f32], d: usize, eps: f32) -> bool {
    if !sycl_healthy() {
        return false;
    }
    if d == 0 || x.len() != y.len() || x.len() % d != 0 || w.len() < d {
        return false;
    }
    let n_rows = x.len() / d;
    SYCL_STREAM.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(stream) = slot.as_mut() else {
            return false;
        };
        let x_bits: Vec<u16> = x.iter().map(|v| f16::from_f32(*v).to_bits()).collect();
        let w_bits: Vec<u16> = w[..d].iter().map(|v| f16::from_f32(*v).to_bits()).collect();
        let mut y_bits = vec![0u16; x.len()];
        if sk::rmsnorm(
            stream,
            &x_bits,
            &w_bits,
            &mut y_bits,
            n_rows as u32,
            d as u32,
            eps,
        )
        .is_err()
        {
            note_sycl_failure();
            return false;
        }
        for (i, bits) in y_bits.iter().enumerate() {
            y[i] = f16::from_bits(*bits).to_f32();
        }
        note_sycl_success();
        true
    })
}

/// Try to run half-split RoPE in-place on the SYCL device. Same
/// fall-back semantics: returns `true` only if the GPU wrote the
/// result. `qk` is `[n_heads, head_dim]`, `head_dim` must be even.
///
/// The CPU rope uses `cfg.rope_theta` as the base; the SYCL kernel
/// takes `inv_freq` as a pre-computed table, so the engine computes
/// it once per (head_dim, rope_theta) pair and passes the table in.
pub fn try_rope_f32(
    qk: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: u32,
    inv_freq: &[f32],
) -> bool {
    if !sycl_healthy() {
        return false;
    }
    if head_dim == 0 || head_dim % 2 != 0 {
        return false;
    }
    if qk.len() != n_heads * head_dim {
        return false;
    }
    let half = head_dim / 2;
    if inv_freq.len() < half {
        return false;
    }
    SYCL_STREAM.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(stream) = slot.as_mut() else {
            return false;
        };
        let mut qk_bits: Vec<u16> = qk.iter().map(|v| f16::from_f32(*v).to_bits()).collect();
        let freq_bits: Vec<u16> = inv_freq[..half]
            .iter()
            .map(|v| f16::from_f32(*v).to_bits())
            .collect();
        if sk::rope(
            stream,
            &mut qk_bits,
            n_heads as u32,
            head_dim as u32,
            pos,
            &freq_bits,
        )
        .is_err()
        {
            note_sycl_failure();
            return false;
        }
        for (i, bits) in qk_bits.iter().enumerate() {
            qk[i] = f16::from_bits(*bits).to_f32();
        }
        note_sycl_success();
        true
    })
}

/// Compute the RoPE inverse-frequency table for the given head
/// dimension and base. Matches the formula in
/// [`rustllama_kernels_cpu::rope_inplace_neox`] — used by callers
/// of [`try_rope_f32`] to pre-compute the table once per layer.
pub fn rope_inv_freq_table(head_dim: usize, rope_theta: f32) -> Vec<f32> {
    let half = head_dim / 2;
    (0..half)
        .map(|j| {
            let exponent = (2 * j) as f32 / head_dim as f32;
            1.0f32 / rope_theta.powf(exponent)
        })
        .collect()
}

/// RoPE inverse-frequency table with context-extension scaling applied
/// (`{arch}.rope.scaling.*`). `None` or [`RopeScalingKind::None`] returns the
/// unscaled [`rope_inv_freq_table`]. Linear = position interpolation (freqs /
/// factor); NTK = base-theta rescale; YaRN/LongRope = per-dimension
/// interpolation↔extrapolation ramp (llama.cpp convention). Compute once at
/// load and feed the table to every backend's RoPE kernel — this is the single
/// source of truth so the scalar-theta path can't disagree with it.
///
/// At `factor == 1.0` this is bit-identical to [`rope_inv_freq_table`] for every
/// scheme (the identity the parity test pins).
pub fn rope_inv_freq_table_scaled(
    head_dim: usize,
    rope_theta: f32,
    scaling: Option<&crate::llama_config::RopeScaling>,
) -> Vec<f32> {
    use crate::llama_config::RopeScalingKind;
    let base = rope_inv_freq_table(head_dim, rope_theta);
    let Some(s) = scaling else {
        return base;
    };
    // A per-frequency divisor table (GGUF `rope_freqs.weight`) is the scaling itself:
    // it replaces the formula of `s.kind` (a Llama-3.1+ file's is the llama3
    // smoothing, precomputed).
    if let Some(ff) = s.freq_factors.as_deref() {
        if ff.len() == base.len() {
            return base.iter().zip(ff).map(|(&b, &f)| b / f).collect();
        }
    }
    let factor = s.factor;
    // `factor <= 1.0` (or NaN) is "no context extension" for every scheme, so
    // return the base table verbatim — both correct AND bit-identical to the
    // scalar-theta path (the YaRN ramp's `interp·(1-r) + base·r` would otherwise
    // round away from `base` even at factor 1.0). This is the identity the
    // parity test pins.
    if !(factor > 1.0) {
        return base;
    }
    match s.kind {
        RopeScalingKind::None => base,
        // Position interpolation: every frequency slowed by `factor`.
        RopeScalingKind::Linear => base.iter().map(|f| f / factor).collect(),
        // NTK-aware: rescale the base so high freqs barely move, low freqs
        // interpolate. `theta' = theta * factor^(d/(d-2))`.
        RopeScalingKind::Ntk => {
            let d = head_dim as f32;
            let theta2 = rope_theta * factor.powf(d / (d - 2.0).max(1.0));
            rope_inv_freq_table(head_dim, theta2)
        }
        // Llama-3.1 piecewise frequency smoothing (Meta reference /
        // HF `_compute_llama3_parameters`): a dim's wavelength `2π/f` decides
        // whether it extrapolates (high freq → unchanged), interpolates (low
        // freq → f/factor), or blends linearly over the band between the
        // `low_freq_factor`/`high_freq_factor` wavelengths. At factor 1.0 this
        // is the identity (handled by the early-return above).
        RopeScalingKind::Llama3 => {
            let orig = s.orig_ctx as f32;
            if orig <= 0.0 {
                // No original context length → smoothing is undefined; fall back
                // to plain position interpolation (every freq ÷ factor).
                return base.iter().map(|f| f / factor).collect();
            }
            let low_ff = s.low_freq_factor;
            let high_ff = s.high_freq_factor;
            let low_freq_wavelen = orig / low_ff.max(f32::EPSILON);
            let high_freq_wavelen = orig / high_ff.max(f32::EPSILON);
            let band = (high_ff - low_ff).abs().max(f32::EPSILON);
            base.iter()
                .map(|&f| {
                    let wavelen = 2.0 * std::f32::consts::PI / f;
                    if wavelen < high_freq_wavelen {
                        f
                    } else if wavelen > low_freq_wavelen {
                        f / factor
                    } else {
                        let smooth = (orig / wavelen - low_ff) / band;
                        (1.0 - smooth) * (f / factor) + smooth * f
                    }
                })
                .collect()
        }
        // YaRN: per-dim ramp between interpolation (low-freq dims) and
        // extrapolation (high-freq dims), gated by beta_fast/beta_slow.
        RopeScalingKind::Yarn | RopeScalingKind::LongRope => {
            let half = head_dim / 2;
            let orig = s.orig_ctx as f32;
            if orig <= 0.0 || rope_theta <= 1.0 {
                // No original context → fall back to linear interpolation.
                return base.iter().map(|f| f / factor).collect();
            }
            // Pair index j where a dimension completes `n_rot` rotations over
            // `orig` tokens (llama.cpp `rope_yarn_corr_dim`).
            let corr = |n_rot: f32| -> f32 {
                head_dim as f32 * (orig / (n_rot * 2.0 * std::f32::consts::PI)).ln()
                    / (2.0 * rope_theta.ln())
            };
            let low = corr(s.beta_fast).floor().max(0.0);
            let high = corr(s.beta_slow).ceil().min((half.max(1) - 1) as f32);
            let denom = (high - low).max(0.001);
            base.iter()
                .enumerate()
                .map(|(j, &f)| {
                    let interp = f / factor;
                    // ramp_mix: 1 = extrapolate (high freq / small j), 0 = interpolate.
                    let ramp = 1.0 - ((j as f32 - low) / denom).clamp(0.0, 1.0);
                    interp * (1.0 - ramp) + f * ramp
                })
                .collect()
        }
    }
}

/// YaRN attention-temperature `mscale` to multiply attention scores by when
/// YaRN scaling is active: `(1 + 0.1·ln(factor)) · attn_factor`, or with a
/// `mscale_all_dim` m, `(1 + 0.1·ln f) / (1 + 0.1·m·ln f) · attn_factor` — EXACTLY
/// `attn_factor` at m == 1 (so a Ministral 3 keeps the device blocks). `1.0` for
/// every non-YaRN scheme (and YaRN at factor 1.0), so applying it unconditionally
/// is a no-op off YaRN.
pub fn rope_yarn_mscale(scaling: Option<&crate::llama_config::RopeScaling>) -> f32 {
    use crate::llama_config::RopeScalingKind;
    match scaling {
        Some(s) if matches!(s.kind, RopeScalingKind::Yarn | RopeScalingKind::LongRope) => {
            let f = s.factor.max(1.0);
            match s.mscale_all_dim {
                Some(m) if m == 1.0 => s.attn_factor,
                Some(m) if m > 0.0 => {
                    (1.0 + 0.1 * f.ln()) / (1.0 + 0.1 * m * f.ln()) * s.attn_factor
                }
                _ => (1.0 + 0.1 * f.ln()) * s.attn_factor,
            }
        }
        _ => 1.0,
    }
}

/// Try to run SwiGLU's elementwise `silu(x) * y` on the SYCL device
/// installed on this thread. Same fall-back semantics as
/// [`try_rmsnorm_f32`]: returns `true` only if the kernel actually
/// wrote `out`. `x`, `y`, `out` must all be the same length.
pub fn try_silu_mul_f32(x: &[f32], y: &[f32], out: &mut [f32]) -> bool {
    if !sycl_healthy() {
        return false;
    }
    if x.len() != y.len() || out.len() != x.len() {
        return false;
    }
    SYCL_STREAM.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(stream) = slot.as_mut() else {
            return false;
        };
        let x_bits: Vec<u16> = x.iter().map(|v| f16::from_f32(*v).to_bits()).collect();
        let y_bits: Vec<u16> = y.iter().map(|v| f16::from_f32(*v).to_bits()).collect();
        let mut out_bits = vec![0u16; x.len()];
        if sk::silu_mul(stream, &x_bits, &y_bits, &mut out_bits).is_err() {
            note_sycl_failure();
            return false;
        }
        for (i, bits) in out_bits.iter().enumerate() {
            out[i] = f16::from_bits(*bits).to_f32();
        }
        note_sycl_success();
        true
    })
}

#[cfg(test)]
mod tests;

// ============================================================
// USM-resident attention context
// ============================================================
//
// The accelerator context above (rmsnorm/silu/rope) does per-call
// H2D + compute + D2H over host-pointer kernels. That keeps the
// API ergonomic but pays the round-trip cost every dispatch — fine
// for correctness validation, but the big win on integrated GPUs
// (Iris Xe with shared LPDDR) only materializes when the K/V cache
// stays USM-resident across the entire forward pass.
//
// This module adds that path. A `UsmAttnContext` lazily allocates
// USM K/V caches sized to the model config plus Q/output scratch,
// keeps them alive across the whole `generate()` call via TLS, and
// hands the engine a function-call surface (`try_flash_attn_decode_usm_f32`)
// that:
//   1. Writes the new K/V row at position `pos` directly into the
//      USM cache (zero-copy on integrated GPUs).
//   2. Writes Q into USM scratch.
//   3. Calls `rsl_kernels_sycl::flash_attn_decode_usm`.
//   4. Reads the output back into a host-side `&mut [f32]`.
//
// The output read-back is the only remaining H2D-ish op; on
// integrated GPUs it's also page-mapped so it's effectively a
// memcpy from one part of LPDDR to another.

/// Sized parameters for the USM cache. Used as the key for
/// rebuilding the context when a different model is loaded —
/// any mismatch forces a re-allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UsmAttnConfig {
    n_layers: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    /// Hidden state size — input/output dim of rmsnorm. `0`
    /// signals "rmsnorm USM dispatch disabled" (e.g. when only
    /// the attention path opts in). The context still allocates
    /// the rmsnorm scratch fields below but at zero length.
    d: u32,
    /// FFN intermediate size — input/output dim of silu_mul.
    /// Same `0` = disabled semantics as `d`.
    d_ff: u32,
}

/// Per-thread USM context. Holds the stream + one K cache + one V
/// cache per layer + Q/out scratch sized to the per-call shape.
///
/// All buffers are sized in f16 elements (`u16`). The engine layer
/// converts f32 ↔ f16 on the slice-level when populating Q / reading
/// out, which mirrors the host-pointer kernel API.
struct UsmAttnContext {
    cfg: UsmAttnConfig,
    // SAFETY note: the `'static` lifetime on these buffers is a
    // lie — they actually borrow `self.stream` via shared ref (it is
    // boxed, so the address they hold survives the context's moves; see
    // the field's note at the end of the struct).
    // We rebind through a custom Drop impl that frees them before
    // `stream` is dropped, and we never expose these buffers
    // outside the context. The lifetime sleight-of-hand is what
    // lets us store the context in TLS without an outer borrow.
    k_caches: Vec<sk::SyclSharedBuffer<'static, u16>>,
    v_caches: Vec<sk::SyclSharedBuffer<'static, u16>>,
    /// Per-layer count of contiguous valid rows in `k_caches` /
    /// `v_caches`, starting at position 0. The decode entry writes
    /// only the row at `pos`, so attention over `0..=pos` is correct
    /// ONLY when every earlier row was also written into THIS
    /// thread's context for the CURRENT sequence. The context is
    /// thread-local; a generation whose prefill ran elsewhere (a
    /// different worker thread), or that restored a prefix snapshot
    /// into host KV without replaying prefill, would otherwise
    /// attend over zeros or another request's leftover rows —
    /// observed as the "first chat after load answers a phantom
    /// prompt" corruption. Rows validate contiguously; a write at
    /// `pos > valid` is a gap and the dispatcher declines (CPU
    /// attention over host KV is the correct fallback). Dropped to
    /// zero whenever `kv_epoch` falls behind the global
    /// [`USM_KV_EPOCH`] (host KV was reset or restored).
    kv_valid_len: Vec<u32>,
    /// The [`USM_KV_EPOCH`] value this mirror's rows were written
    /// under. `0` at build time so the first dispatch always
    /// re-syncs against the live epoch.
    kv_epoch: u64,
    q_scratch: Option<sk::SyclSharedBuffer<'static, u16>>,
    out_scratch: Option<sk::SyclSharedBuffer<'static, u16>>,
    // Lazy scratch for the non-attention USM kernels. Allocated
    // on first use of the matching `try_*_usm_f32` call, reused
    // across every later call from the same thread. Each
    // `Option` field stores at most one buffer sized to the
    // largest request seen so far — grows monotonically (a
    // larger d_ff request reallocates).
    // B1/F2: f32 (not f16-bits) — the rmsnorm / add_rmsnorm / silu_mul USM
    // paths now keep the activation + residual stream in f32 end-to-end, so
    // these scratch buffers hold raw f32 and the kernels are the f32 twins
    // (`rsl_{rmsnorm,add_rmsnorm,silu_mul}_f32_usm`). No F32→F16→F32 round-trip
    // — the f16 pack drifted the residual on every decode layer.
    rmsnorm_x: Option<sk::SyclSharedBuffer<'static, f32>>,
    rmsnorm_w: Option<sk::SyclSharedBuffer<'static, f32>>,
    rmsnorm_y: Option<sk::SyclSharedBuffer<'static, f32>>,
    /// Extra residual-branch USM slot for the fused
    /// `try_add_rmsnorm_usm_f32` path. Shares the same lazy-grow
    /// semantics as `rmsnorm_x`.
    rmsnorm_branch: Option<sk::SyclSharedBuffer<'static, f32>>,
    silu_x: Option<sk::SyclSharedBuffer<'static, f32>>,
    silu_y: Option<sk::SyclSharedBuffer<'static, f32>>,
    silu_out: Option<sk::SyclSharedBuffer<'static, f32>>,
    rope_qk: Option<sk::SyclSharedBuffer<'static, u16>>,
    /// RoPE `inv_freq` table cached + uploaded as USM. Keyed on
    /// `(head_dim, rope_theta_bits)` so it's only rebuilt when the
    /// model changes — same trick as `ForwardScratch::rope_inv_freq`.
    rope_inv_freq: Option<sk::SyclSharedBuffer<'static, u16>>,
    rope_inv_freq_key: Option<(u32, u32)>,
    /// Packed-layout weight USM cache. Keyed on the host weight
    /// bytes' starting address (`as_bytes(w).as_ptr() as usize`) —
    /// stable for the lifetime of the GGUF mmap, so the same model
    /// never re-uploads a weight tensor. Shared across all packed
    /// quant formats (Q8_0Raw, Q4_KRaw, future Q5_K/Q6_K/etc.): the
    /// cache only stores raw bytes, and the kernel called against
    /// the cached pointer depends on the source tensor's `dtype`.
    /// First call uploads, subsequent calls just hand the cached
    /// USM pointer to the kernel. Drops before `self.stream`.
    packed_weight_cache: HashMap<usize, PackedWeightBuf>,
    /// Bytes currently resident in the dedicated-VRAM (`malloc_device`)
    /// tier of `packed_weight_cache`. Tracked separately from
    /// `packed_weight_usm_bytes` because device memory is drawn from the
    /// VRAM aperture, not the shared-LPDDR / host-RAM pool the shared
    /// budget guards. Capped by `device_vram_budget_bytes()`.
    packed_weight_device_bytes: usize,
    /// Running total of bytes uploaded into `packed_weight_cache`,
    /// gated by `RUSTLLAMA_MATVEC_USM_MAX_MB`. On an integrated GPU,
    /// USM-shared memory *is* host RAM, so every weight copied here is
    /// resident twice (file-backed/owned original + this USM copy).
    /// Without a cap the cache grows until it exhausts RAM and the OS
    /// thrashes (file-backed weights + USM copies > physical RAM). When
    /// the cap would be exceeded, [`Self::cache_packed_weight`] declines
    /// the upload and the caller falls through to CPU matvec, which
    /// reads the file-backed bytes in place — single residency.
    packed_weight_usm_bytes: usize,
    /// Adaptive USM gate: resolved on first matvec upload.
    ///   - `None`     — undecided (compute on first cache_packed_weight call).
    ///   - `Some(0)`  — unlimited: the model fits in RAM with comfortable
    ///                  headroom (AvailPhys at first matvec > env_budget +
    ///                  safety), so the env cap would only hurt — bypass it
    ///                  to keep pure-GPU matmul on already-fitting models.
    ///   - `Some(n)`  — enforce the env-var budget `n` bytes (model is near
    ///                  the RAM limit; the cap prevents USM duplication
    ///                  from oversubscribing host memory).
    /// Resolved per-context (per-thread); cleared on engine teardown.
    effective_matvec_usm_budget: Option<usize>,
    /// AirLLM streaming (SYCL mirror of the CUDA cache LRU): group resident
    /// weight keys by layer tag for WHOLE-layer eviction, age them for the LRU,
    /// and remember each key's `(bytes, is_device)` so an eviction decrements the
    /// right tier counter. Empty/unused when streaming is off (byte-identical).
    stream_layer_keys: HashMap<u32, Vec<usize>>,
    stream_layer_last_used: HashMap<u32, u64>,
    stream_key_meta: HashMap<usize, (usize, bool)>,
    stream_tick: u64,
    /// Layers the SYCL decode block CHAINED this token (submitted with no sync, the
    /// residual left on the device): each one's K / V row still sits in its block
    /// slot and has to reach the host cache — [`sycl_decode_chain_drain`] (the end of
    /// the layer loop, a layer the chain cannot take, or [`DecodeKvDrainGuard`])
    /// waits for the queue and writes them.
    blk_pending: Vec<BlkChainPending>,
    /// Per-call activation scratch for Q8_0 packed matvec. Sized to
    /// the largest K seen so far; reused across calls. Same
    /// lazy-grow semantics as `rmsnorm_x`.
    matvec_x_f32: Option<sk::SyclSharedBuffer<'static, f32>>,
    /// `(host_ptr, len)` of the data currently sitting in
    /// `matvec_x_f32`. `None` if the buffer was just (re)allocated
    /// or if the previous call cleared it. Used to skip the
    /// host→USM copy when consecutive matvec calls feed the same
    /// input slab — common pattern in transformer forward passes:
    /// the same `h_norm` row drives Q/K/V projections; the same
    /// `n_row` slab drives gate + up. With this dedup the second
    /// and third calls in such a chain skip the memcpy entirely.
    ///
    /// The pointer is treated as an opaque key — we never
    /// dereference it. Equality is correct as long as the caller
    /// Per-call output scratch for Q8_0 packed matvec. Sized to the
    /// largest M seen so far; reused across calls.
    matvec_out_f32: Option<sk::SyclSharedBuffer<'static, f32>>,
    /// H4: secondary output scratch for the gate+up fused matvec
    /// (`try_matvec_tensor_gate_up_fused_usm_f32`). Holds the `up`
    /// projection while `matvec_out_f32` holds the `gate` projection.
    /// Sized to the largest M (== d_ff) seen so far; reused across
    /// calls.
    matvec_out2_f32: Option<sk::SyclSharedBuffer<'static, f32>>,
    /// H6: norm-weight scratch for the fused matvec+add+rmsnorm kernel
    /// (`try_matvec_out_proj_add_rmsnorm_usm_f32`). Holds the rmsnorm
    /// scale vector (`ffn_norm`, length d_model). Sized to the largest
    /// M seen; reused across calls.
    matvec_wnorm_f32: Option<sk::SyclSharedBuffer<'static, f32>>,
    /// H6: residual-stream scratch for the chained (matvec →
    /// add_rmsnorm_f32) dispatcher. Holds `hidden` (in/out for the
    /// add_rmsnorm pass). Separate from `matvec_out_f32` (which holds
    /// the matvec result == add_rmsnorm's `branch` input) so neither
    /// buffer aliases the other across the two kernel launches.
    matvec_hidden_f32: Option<sk::SyclSharedBuffer<'static, f32>>,
    /// B2 (Kindi rmsfold): device-resident folded-projection scratch — the
    /// Prism Hadamard rotation runs ON the GPU so a folded Bonsai projection's
    /// activation stays in USM across `rmsnorm → hadamard → matvec` (no CPU
    /// rotation, no host round-trip). `_hidden` holds the uploaded raw input
    /// (k), `_hnorm` the RMSNorm output (k), `_xrot` the rotated activation the
    /// matvec reads (k), `_out` the matvec result (m). `_wnorm` / `_signs`
    /// cache the per-layer norm weight + sign vector in USM, keyed by
    /// `(host_ptr, len)` so they upload ONCE (constant across a model's tokens),
    /// not per projection. All sized to the largest seen; reused across calls.
    rmsfold_hidden: Option<sk::SyclSharedBuffer<'static, f32>>,
    rmsfold_hnorm: Option<sk::SyclSharedBuffer<'static, f32>>,
    rmsfold_xrot: Option<sk::SyclSharedBuffer<'static, f32>>,
    rmsfold_out: Option<sk::SyclSharedBuffer<'static, f32>>,
    rmsfold_wnorm: Option<sk::SyclSharedBuffer<'static, f32>>,
    rmsfold_wnorm_key: Option<(usize, usize)>,
    rmsfold_signs: Option<sk::SyclSharedBuffer<'static, f32>>,
    rmsfold_signs_key: Option<(usize, usize)>,
    /// B2 (smfold): device-resident dense-FFN scratch. The width-`d` stages
    /// (hidden/hnorm/gate-up-input-rotated/down-output) reuse the `rmsfold_*`
    /// buffers above (qkv and the FFN never run concurrently within a layer);
    /// these are the width-`d_ff` legs + the FFN's own norm cache (kept separate
    /// from `rmsfold_wnorm` so the attn-norm and post-attn-norm don't thrash each
    /// other's key every layer) + the down-input (width-`d_ff`) sign cache.
    ffn_gate: Option<sk::SyclSharedBuffer<'static, f32>>,
    ffn_up: Option<sk::SyclSharedBuffer<'static, f32>>,
    ffn_act: Option<sk::SyclSharedBuffer<'static, f32>>,
    ffn_arot: Option<sk::SyclSharedBuffer<'static, f32>>,
    ffn_wnorm: Option<sk::SyclSharedBuffer<'static, f32>>,
    ffn_wnorm_key: Option<(usize, usize)>,
    ffn_signs_ff: Option<sk::SyclSharedBuffer<'static, f32>>,
    ffn_signs_ff_key: Option<(usize, usize)>,
    /// Per-call activation scratch for F16 GEMM matvec (the
    /// non-quantized weight path through `try_matvec_f16_usm_f32`).
    /// Sized to the largest K seen so far. F16 layout (`u16`)
    /// because `rsl_gemm_f16` wants F16 inputs end-to-end.
    matvec_f16_x: Option<sk::SyclSharedBuffer<'static, u16>>,
    /// Per-call output scratch for F16 GEMM matvec. Sized to the
    /// largest M seen so far. F16 → host converts on read-back.
    matvec_f16_out: Option<sk::SyclSharedBuffer<'static, u16>>,
    /// Per-call USM scratch for the F32 prefill flash-attention
    /// kernel (`try_flash_attn_prefill_usm_f32`). Sized lazily to
    /// the largest request seen, reused across calls. Four
    /// independent slabs: Q (`[n_new, n_heads, head_dim]`), K and V
    /// (`[n_kv_heads, max_ctx, head_dim]`), and output (same shape
    /// as Q). Shared across all transformer layers in a single
    /// forward pass — only one layer's prefill runs at a time, so
    /// per-layer caching is unnecessary at this layer of the stack.
    /// We re-upload K/V slabs on each call as a first-cut design;
    /// a per-layer USM K/V residency optimization is queued for a
    /// later pass (see roadmap: "GPU prefill attention").
    prefill_q_f32: Option<sk::SyclSharedBuffer<'static, f32>>,
    prefill_k_f32: Option<sk::SyclSharedBuffer<'static, f32>>,
    prefill_v_f32: Option<sk::SyclSharedBuffer<'static, f32>>,
    prefill_out_f32: Option<sk::SyclSharedBuffer<'static, f32>>,
    /// Per-call USM scratch for the QUANTIZED-KV prefill flash-attention
    /// kernels (`try_flash_attn_prefill_usm_quant`). Siblings of the F32
    /// prefill slabs above, but holding the format-specific PACKED bytes
    /// (Q4_0 blocks / Q8_0 i8 slab / NVFP4 blocks / TurboQuant levels) for
    /// the whole `[n_kv_heads, max_ctx, bytes_per_row]` slab. Prefill
    /// re-uploads the entire packed slab on every call (no incremental
    /// residency / valid-len gate — the same whole-slab model the F32
    /// prefill helper uses), so there is one shared pair reused across all
    /// layers of a forward pass rather than a per-layer mirror. The `_f32`
    /// Q / output scratch above is reused for the quant path's f32 Q/out.
    /// `*_scales` are allocated only for the formats that carry an
    /// out-of-band scale (Q8_0 per-row absmax, TurboQuant per-row scale),
    /// sized `[n_kv_heads * max_ctx]` and indexed `kv_h * max_ctx + t`.
    prefill_k_packed: Option<sk::SyclSharedBuffer<'static, u8>>,
    prefill_v_packed: Option<sk::SyclSharedBuffer<'static, u8>>,
    prefill_k_scales: Option<sk::SyclSharedBuffer<'static, f32>>,
    prefill_v_scales: Option<sk::SyclSharedBuffer<'static, f32>>,
    // -------- Quantized-KV flash-attention decode mirror --------
    //
    // A SECOND, fully independent per-layer KV mirror used by the
    // quantized-KV decode path (`try_flash_attn_decode_usm_quant`,
    // every packed K/V format). Where the f16 `k_caches` / `v_caches` above hold
    // an f16 copy of the KV rows for the F32 path, these hold the
    // format-specific PACKED bytes (Q4_0 blocks / Q8_0 i8 slab /
    // NVFP4 blocks / TurboQuant levels) that the quant kernels read
    // directly — the same bytes the engine's host slab holds, so the
    // GPU output matches the CPU reference bit-for-bit modulo the
    // fp-reduction-order tolerance the F32 path already carries.
    //
    // Design note — WHY a separate mirror + separate validity gate:
    // the two mirrors MUST NOT share staleness state. The F32 path
    // gates on `kv_valid_len` / `kv_epoch`; the quant path gates on
    // `kv_valid_len_q` / `kv_epoch_q`. A model uses exactly one KV
    // dtype per layer for the whole generation, so in practice only
    // one mirror is ever populated — but keeping the gates disjoint
    // means a stray call on the "wrong" path can never validate a row
    // it did not write, and the F32 helper stays byte-for-byte
    // unchanged. Buffers are lazily allocated PER LAYER on first use
    // (unlike the eager f16 caches) so hybrid stacks don't pay a full
    // KV mirror for their SSM / non-attention layers.
    q_k_packed: Vec<Option<sk::SyclSharedBuffer<'static, u8>>>,
    q_v_packed: Vec<Option<sk::SyclSharedBuffer<'static, u8>>>,
    /// Per-row f32 scale mirrors — allocated only for the formats that
    /// carry an out-of-band scale (Q8_0 per-row absmax, TurboQuant
    /// per-row max-abs). `[n_kv_heads * max_ctx]` when present, indexed
    /// `kv_h * max_ctx + t` to match the host slab + the kernel. Left
    /// `None` for Q4_0 / NVFP4 which embed their scale in the packed
    /// block bytes.
    q_k_scales: Vec<Option<sk::SyclSharedBuffer<'static, f32>>>,
    q_v_scales: Vec<Option<sk::SyclSharedBuffer<'static, f32>>>,
    /// `bytes_per_row` the layer's packed mirror was last allocated
    /// for. `0` = unallocated. A change (only possible if a layer's KV
    /// format changed mid-run, which never happens today) forces a
    /// re-alloc + a validity reset for that layer.
    q_bytes_per_row: Vec<u32>,
    /// Contiguous-valid-row tracker for the quant mirror, mirroring
    /// `kv_valid_len` for the f16 path (see its doc). Independent so a
    /// gap on one path can't mask a gap on the other.
    kv_valid_len_q: Vec<u32>,
    /// Epoch the quant mirror's rows were written under. Independent of
    /// the f16 mirror's `kv_epoch`; both track the global
    /// [`USM_KV_EPOCH`] but reset their own valid-lens separately.
    kv_epoch_q: u64,
    /// F32 Q / output scratch for the quant kernels. The quant flash
    /// kernels take an F32 `q` and write an F32 `out` (unlike the f16
    /// `q_scratch` / `out_scratch` the F32 path uses), so these are
    /// separate slabs. Shared across all quant layers — only one layer
    /// computes at a time. Sized `n_heads * head_dim`.
    q_scratch_f32: Option<sk::SyclSharedBuffer<'static, f32>>,
    out_scratch_f32: Option<sk::SyclSharedBuffer<'static, f32>>,
    /// The generic per-layer forward's (`gen_arch::GenModel`) f16 K/V mirrors (see
    /// [`SyclGenKv`]); `None` until a `GenModel` runs on the SYCL blocks.
    gen_kv: Option<SyclGenKv>,
    /// The hybrid (qwen35) device forward's data on this thread (`llama_arch/hybrid_sycl.rs`:
    /// one model's small tensors and scratch, one sequence's state). Its USM buffers borrow
    /// `stream`, so `Drop` clears it first.
    hyb: Option<Box<dyn std::any::Any>>,
    /// The queue every buffer above was allocated on (and is freed through). BOXED: a
    /// buffer keeps a pointer to the stream, and `try_new` allocates the K/V caches before
    /// the context moves into its thread-local — an inline stream left those pointers at
    /// the old stack slot, and freeing the caches (at thread exit, or on a context
    /// rebuild) read a dead queue (0xC0000005 in `sycl::free`). LAST field: fields drop in
    /// declaration order after `Drop::drop`, so the queue outlives every buffer.
    stream: Box<sk::SyclStream>,
}

impl UsmAttnContext {
    /// Try to build a fresh USM context for the given model
    /// dimensions. Returns `None` if SYCL is unavailable (mock
    /// build, no GPU, alloc failure) — callers fall back to the
    /// host-pointer or CPU path.
    fn try_new(cfg: UsmAttnConfig) -> Option<Self> {
        // Log thread id so a cross-thread mismatch (prepare on thread A,
        // matvec on thread B's USM_ATTN slot which is still None) is
        // immediately visible in the trace.
        let tid = std::thread::current().id();
        let stream = match sk::create_stream(0) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(
                    thread_id = ?tid,
                    error = ?e,
                    "UsmAttnContext::try_new — create_stream(0) failed",
                );
                return None;
            }
        };
        tracing::info!(
            thread_id = ?tid,
            n_layers = cfg.n_layers,
            n_kv_heads = cfg.n_kv_heads,
            max_ctx = cfg.max_ctx,
            head_dim = cfg.head_dim,
            "UsmAttnContext::try_new (K/V mirrors on first need)",
        );
        let mut ctx = UsmAttnContext {
            cfg,
            stream: Box::new(stream),
            k_caches: Vec::with_capacity(cfg.n_layers as usize),
            v_caches: Vec::with_capacity(cfg.n_layers as usize),
            kv_valid_len: vec![0; cfg.n_layers as usize],
            kv_epoch: 0,
            q_scratch: None,
            out_scratch: None,
            rmsnorm_x: None,
            rmsnorm_w: None,
            rmsnorm_y: None,
            rmsnorm_branch: None,
            silu_x: None,
            silu_y: None,
            silu_out: None,
            rope_qk: None,
            rope_inv_freq: None,
            rope_inv_freq_key: None,
            packed_weight_cache: HashMap::new(),
            packed_weight_device_bytes: 0,
            packed_weight_usm_bytes: 0,
            effective_matvec_usm_budget: None,
            stream_layer_keys: HashMap::new(),
            stream_layer_last_used: HashMap::new(),
            stream_key_meta: HashMap::new(),
            stream_tick: 0,
            blk_pending: Vec::new(),
            matvec_x_f32: None,
            matvec_out_f32: None,
            matvec_out2_f32: None,
            matvec_wnorm_f32: None,
            matvec_hidden_f32: None,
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
            matvec_f16_x: None,
            matvec_f16_out: None,
            prefill_q_f32: None,
            gen_kv: None,
            hyb: None,
            prefill_k_f32: None,
            prefill_v_f32: None,
            prefill_out_f32: None,
            prefill_k_packed: None,
            prefill_v_packed: None,
            prefill_k_scales: None,
            prefill_v_scales: None,
            // Quant-KV mirror: lazily allocated per layer, so start
            // every layer empty. `n_layers`-sized so `layer_idx` (the
            // same index used for the f16 caches) is always in range.
            q_k_packed: (0..cfg.n_layers).map(|_| None).collect(),
            q_v_packed: (0..cfg.n_layers).map(|_| None).collect(),
            q_k_scales: (0..cfg.n_layers).map(|_| None).collect(),
            q_v_scales: (0..cfg.n_layers).map(|_| None).collect(),
            q_bytes_per_row: vec![0; cfg.n_layers as usize],
            kv_valid_len_q: vec![0; cfg.n_layers as usize],
            kv_epoch_q: 0,
            q_scratch_f32: None,
            out_scratch_f32: None,
        };
        let q_len = (cfg.n_heads as usize) * (cfg.head_dim as usize);
        ctx.q_scratch = Some(unsafe {
            std::mem::transmute::<sk::SyclSharedBuffer<'_, u16>, sk::SyclSharedBuffer<'static, u16>>(
                sk::SyclSharedBuffer::alloc(&ctx.stream, q_len).ok()?,
            )
        });
        ctx.out_scratch = Some(unsafe {
            std::mem::transmute::<sk::SyclSharedBuffer<'_, u16>, sk::SyclSharedBuffer<'static, u16>>(
                sk::SyclSharedBuffer::alloc(&ctx.stream, q_len).ok()?,
            )
        });
        Some(ctx)
    }

    /// The per-layer f16 K/V mirrors, allocated (and zeroed) on first need: a context
    /// whose model's host K/V slabs ARE the mirror ([`HostKvRows::Dev16`], an integrated
    /// GPU) never allocates them — they were ~0.9 GB of a Qwen3-0.6B context at 8K
    /// positions, a second copy of the host K/V. `false` = an allocation failed (the
    /// caller declines to the host path); the context stays usable.
    fn ensure_kv_mirrors(&mut self) -> bool {
        let cfg = self.cfg;
        if self.k_caches.len() == cfg.n_layers as usize {
            return true;
        }
        self.k_caches.clear();
        self.v_caches.clear();
        let tid = std::thread::current().id();
        let kv_buf_len =
            (cfg.n_kv_heads as usize) * (cfg.max_ctx as usize) * (cfg.head_dim as usize);
        tracing::info!(
            thread_id = ?tid,
            n_layers = cfg.n_layers,
            n_kv_heads = cfg.n_kv_heads,
            max_ctx = cfg.max_ctx,
            head_dim = cfg.head_dim,
            kv_cache_mib = (2 * cfg.n_layers as usize * kv_buf_len * 2) >> 20,
            "UsmAttnContext — allocating the f16 K/V mirrors",
        );
        let ctx = self;
        // SAFETY: each alloc borrows `&ctx.stream` for `'static`,
        // which is a lie. The Drop impl below frees them before
        // ctx.stream is destroyed. We never lend these buffers
        // outside the context, and the context as a whole is
        // self-consistent at all observable points.
        for i in 0..cfg.n_layers {
            let k_raw = sk::SyclSharedBuffer::<u16>::alloc(&ctx.stream, kv_buf_len);
            let k_buf = match k_raw {
                Ok(b) => b,
                Err(e) => {
                    tracing::warn!(
                        thread_id = ?tid,
                        layer = i,
                        bytes = kv_buf_len * 2,
                        error = ?e,
                        "UsmAttnContext::try_new — K cache allocation failed",
                    );
                    ctx.k_caches.clear();
                    ctx.v_caches.clear();
                    return false;
                }
            };
            let k = unsafe {
                std::mem::transmute::<
                    sk::SyclSharedBuffer<'_, u16>,
                    sk::SyclSharedBuffer<'static, u16>,
                >(k_buf)
            };
            let v_raw = sk::SyclSharedBuffer::<u16>::alloc(&ctx.stream, kv_buf_len);
            let v_buf = match v_raw {
                Ok(b) => b,
                Err(e) => {
                    tracing::warn!(
                        thread_id = ?tid,
                        layer = i,
                        bytes = kv_buf_len * 2,
                        error = ?e,
                        "UsmAttnContext::try_new — V cache allocation failed",
                    );
                    ctx.k_caches.clear();
                    ctx.v_caches.clear();
                    return false;
                }
            };
            let v = unsafe {
                std::mem::transmute::<
                    sk::SyclSharedBuffer<'_, u16>,
                    sk::SyclSharedBuffer<'static, u16>,
                >(v_buf)
            };
            ctx.k_caches.push(k);
            ctx.v_caches.push(v);
        }
        // Zero the K/V caches so any unwritten positions don't
        // leak garbage into the attention output (the kernel
        // reads positions 0..kv_len; if kv_len > what we've
        // written it'd be undefined, but we control kv_len from
        // the call site so this is just defense-in-depth).
        for k in &mut ctx.k_caches {
            for slot in k.as_mut_slice() {
                *slot = 0;
            }
        }
        for v in &mut ctx.v_caches {
            for slot in v.as_mut_slice() {
                *slot = 0;
            }
        }
        true
    }

    /// AirLLM streaming (SYCL): record that `key` (`bytes` long, in the device
    /// or shared tier) was just admitted under layer `tag`, for whole-layer
    /// eviction + LRU aging. No-op unless streaming.
    fn stream_note_admit(&mut self, tag: u32, key: usize, bytes: usize, is_device: bool) {
        self.stream_tick += 1;
        self.stream_layer_last_used.insert(tag, self.stream_tick);
        self.stream_layer_keys.entry(tag).or_default().push(key);
        self.stream_key_meta.insert(key, (bytes, is_device));
    }

    /// AirLLM streaming (SYCL): evict the coldest whole layers (never `keep_tag`)
    /// until the TARGET tier has room for `need` bytes under `budget`. `is_device`
    /// selects the tier the admission targets; the other tier's bytes freed by an
    /// evicted layer still count (a layer's weights can span both tiers). Returns
    /// false if no evictable layer remains (window too small → caller declines,
    /// falls to CPU). `budget == 0` = uncapped ⇒ nothing to do.
    fn stream_evict(&mut self, keep_tag: u32, need: usize, budget: usize, is_device: bool) -> bool {
        if budget == 0 {
            return true;
        }
        loop {
            let used = if is_device {
                self.packed_weight_device_bytes
            } else {
                self.packed_weight_usm_bytes
            };
            if used.saturating_add(need) <= budget {
                return true;
            }
            let mut victim: Option<u32> = None;
            let mut victim_tick = u64::MAX;
            for (&t, &tick) in self.stream_layer_last_used.iter() {
                if t != keep_tag && tick < victim_tick {
                    victim_tick = tick;
                    victim = Some(t);
                }
            }
            let Some(victim) = victim else {
                return false;
            };
            if let Some(keys) = self.stream_layer_keys.remove(&victim) {
                for k in keys {
                    if let Some((bytes, was_device)) = self.stream_key_meta.remove(&k) {
                        self.packed_weight_cache.remove(&k);
                        if was_device {
                            self.packed_weight_device_bytes =
                                self.packed_weight_device_bytes.saturating_sub(bytes);
                        } else {
                            self.packed_weight_usm_bytes =
                                self.packed_weight_usm_bytes.saturating_sub(bytes);
                        }
                    }
                }
            }
            self.stream_layer_last_used.remove(&victim);
        }
    }

    /// Ensure weight tensor `key` (raw bytes `src`, `expected_bytes`
    /// long) is resident in the packed-USM weight cache. Returns:
    ///   - `true`  — already cached, or freshly uploaded; the caller
    ///     may use `packed_weight_cache[&key]` for the GPU matvec.
    ///   - `false` — declined: the `RUSTLLAMA_MATVEC_USM_MAX_MB` budget
    ///     would be exceeded, or the USM allocation failed. The caller
    ///     must fall through to the CPU matvec, which reads `src` (the
    ///     file-backed / owned bytes) in place — no USM copy, single
    ///     residency. This is the iGPU double-residency guard: on
    ///     shared-memory GPUs the USM copy duplicates host RAM, so we
    ///     cap how much weight data we duplicate before falling back.
    fn cache_packed_weight(
        &mut self,
        key: usize,
        expected_bytes: usize,
        src: &[u8],
        src_is_file_backed: bool,
    ) -> bool {
        if self.packed_weight_cache.contains_key(&key) {
            // Streaming: age this key's layer so the LRU keeps it hot.
            if stream_window() > 0 {
                let t = stream_layer_tag();
                self.stream_tick += 1;
                self.stream_layer_last_used.insert(t, self.stream_tick);
            }
            return true;
        }
        // AirLLM streaming (SYCL mirror): under a window, admissions EVICT the
        // coldest whole layer to make room instead of declining (the LRU bounds
        // residency), and we record each admit for whole-layer eviction.
        let streaming = stream_window() > 0;
        let stream_tag = stream_layer_tag();
        // Dedicated-VRAM (malloc_device) tier, tried first. On the
        // integrated Iris Xe this lands in the reserved VRAM aperture —
        // separate from the shared-LPDDR / system-RAM pool — so hot
        // weights fill dedicated VRAM AND relieve host-RAM pressure
        // (device memory is not double-resident in host RAM the way
        // malloc_shared is). Budget-capped by `device_vram_budget_bytes`;
        // on over-budget or an alloc/copy failure we fall through to the
        // shared tier below. Off by default (budget 0) until Phase 2.
        let dev_budget = device_vram_budget_bytes();
        if dev_budget != 0 {
            // Streaming: cycle the window — evict cold device-tier layers to make
            // room before the fit check, instead of spilling to the shared tier.
            if streaming {
                self.stream_evict(stream_tag, expected_bytes, dev_budget, true);
            }
            if self
                .packed_weight_device_bytes
                .saturating_add(expected_bytes)
                <= dev_budget
            {
                if let Some(dbuf) =
                    sk::SyclDeviceBuffer::alloc_from_host(&self.stream, &src[..expected_bytes])
                {
                    // SAFETY: same '_-to-'static pattern as the shared tier —
                    // `UsmAttnContext::drop` clears the cache before the
                    // stream is destroyed.
                    let dbuf = unsafe {
                        std::mem::transmute::<sk::SyclDeviceBuffer<'_>, sk::SyclDeviceBuffer<'static>>(
                            dbuf,
                        )
                    };
                    self.packed_weight_cache
                        .insert(key, PackedWeightBuf::Device(dbuf));
                    self.packed_weight_device_bytes = self
                        .packed_weight_device_bytes
                        .saturating_add(expected_bytes);
                    if streaming {
                        // Inlined `stream_note_admit` via direct field access: a
                        // `&mut self` method here would conflict with the
                        // `&self.stream` borrow the `if let Some(dbuf) =
                        // alloc_from_host(...)` temporary still holds; disjoint
                        // field writes are fine.
                        self.stream_tick += 1;
                        self.stream_layer_last_used
                            .insert(stream_tag, self.stream_tick);
                        self.stream_layer_keys
                            .entry(stream_tag)
                            .or_default()
                            .push(key);
                        self.stream_key_meta.insert(key, (expected_bytes, true));
                    }
                    static FIRST_DEVICE_UPLOAD: std::sync::OnceLock<()> =
                        std::sync::OnceLock::new();
                    FIRST_DEVICE_UPLOAD.get_or_init(|| {
                        tracing::info!(
                        bytes = expected_bytes,
                        "first packed-matvec DEVICE-VRAM weight upload — dedicated-VRAM tier live"
                    );
                    });
                    // The weight now lives in device VRAM; drop the redundant
                    // file-backed mmap pages to reclaim host RAM (the payoff
                    // of the device tier on a discrete GPU).
                    if src_is_file_backed && discard_mmap_enabled() {
                        discard_mmap_pages(src.as_ptr(), expected_bytes);
                    }
                    return true;
                }
                // Device alloc/copy failed — fall through to the shared tier.
            }
        }
        // Dynamic host-RAM safety floor for the shared-USM tier. On this
        // unified-memory iGPU shared USM *is* system LPDDR, so an
        // unbounded weight cache walks free RAM toward OOM. Keep filling
        // USM only while this upload would leave at least the floor free;
        // past that, spill this and subsequent weights to CPU-mmap. One
        // cheap GlobalMemoryStatusEx per *uncached* weight (~µs), and it
        // adapts as KV / activations grow. `floor == 0` disables it.
        // Streaming bounds residency via the LRU, so the unbounded-growth RAM
        // floor doesn't apply — bypass it (eviction manages host RAM instead).
        let floor = if streaming { 0 } else { usm_ram_floor_bytes() };
        if floor != 0 {
            // With mmap-discard on, uploading a file-backed weight is
            // ~RAM-neutral (its USM copy replaces the discarded mmap
            // pages), so it doesn't count against the floor. Heap-owned
            // weights, or discard disabled, cost their full size.
            let net_cost = if src_is_file_backed && discard_mmap_enabled() {
                0
            } else {
                expected_bytes as u64
            };
            let avail_after = avail_phys_bytes().saturating_sub(net_cost);
            if avail_after < floor {
                log_usm_ram_floor_once(self.packed_weight_usm_bytes, avail_after, floor);
                return false;
            }
        }
        // Resolve the gate budget lazily on first miss, then cache it
        // per-context. The adaptive resolver samples AvailPhys: if the
        // model fits with headroom (legacy small/medium models like
        // qwen2.5-coder), the cap is bypassed → pure GPU matmul, no
        // regression. If RAM is tight (the 14 GB-on-16 GB MoE case),
        // the cap is enforced → CPU fallback prevents thrash.
        let budget = match self.effective_matvec_usm_budget {
            Some(b) => b,
            None => {
                let env = matvec_usm_weight_budget_bytes();
                let eff = resolve_adaptive_matvec_budget(env);
                self.effective_matvec_usm_budget = Some(eff);
                eff
            }
        };
        // Streaming: evict cold shared-tier layers to make room before the
        // budget check, cycling the window instead of declining to CPU.
        if streaming {
            self.stream_evict(stream_tag, expected_bytes, budget, false);
        }
        if budget != 0 && self.packed_weight_usm_bytes.saturating_add(expected_bytes) > budget {
            log_usm_weight_budget_once();
            return false;
        }
        let Ok(buf) = sk::SyclSharedBuffer::<u8>::alloc(&self.stream, expected_bytes) else {
            return false;
        };
        // SAFETY: '_-to-'static transmute pattern — Drop on
        // UsmAttnContext clears the cache before dropping the stream.
        let mut buf = unsafe {
            std::mem::transmute::<sk::SyclSharedBuffer<'_, u8>, sk::SyclSharedBuffer<'static, u8>>(
                buf,
            )
        };
        buf.as_mut_slice()[..expected_bytes].copy_from_slice(&src[..expected_bytes]);
        self.packed_weight_cache
            .insert(key, PackedWeightBuf::Shared(buf));
        self.packed_weight_usm_bytes = self.packed_weight_usm_bytes.saturating_add(expected_bytes);
        if streaming {
            self.stream_note_admit(stream_tag, key, expected_bytes, false);
        }
        static FIRST_USM_UPLOAD: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        FIRST_USM_UPLOAD.get_or_init(|| {
            tracing::info!(
                bytes = expected_bytes,
                "first packed-matvec USM weight upload — GPU dispatch live"
            );
        });
        // The weight now has a shared-USM copy the GPU reads; drop the
        // redundant file-backed mmap pages so the weight is resident once
        // (USM) instead of twice (USM + hot mmap). Re-faults from the
        // GGUF only on a CPU fallback for this weight.
        if src_is_file_backed && discard_mmap_enabled() {
            discard_mmap_pages(src.as_ptr(), expected_bytes);
        }
        true
    }
}

/// Residency tier for a cached packed-quant weight. `Shared` =
/// `malloc_shared` USM (LPDDR, host+device — double-resident in host
/// RAM on an iGPU); `Device` = `malloc_device` USM (dedicated-VRAM
/// aperture, device-only, separate from system RAM). Both hand the
/// matvec kernel the same `*const u8`, so the dispatch path is
/// tier-agnostic.
enum PackedWeightBuf {
    Shared(sk::SyclSharedBuffer<'static, u8>),
    Device(sk::SyclDeviceBuffer<'static>),
}

impl PackedWeightBuf {
    #[inline]
    fn as_ptr(&self) -> *const u8 {
        match self {
            PackedWeightBuf::Shared(b) => b.as_ptr(),
            PackedWeightBuf::Device(b) => b.as_ptr(),
        }
    }
}

/// Budget in bytes for the dedicated-VRAM (`malloc_device`) weight
/// tier. `RUSTLLAMA_DEVICE_VRAM_MB` sets it; default 0 (tier OFF) until
/// Phase 2 sizes it from Sysman-measured device free VRAM. Process-wide
/// (the VRAM aperture is a single device resource shared by all worker
/// threads' contexts).
fn device_vram_budget_bytes() -> usize {
    static CELL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("RUSTLLAMA_DEVICE_VRAM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .saturating_mul(1024 * 1024)
    })
}

impl Drop for UsmAttnContext {
    fn drop(&mut self) {
        // Free the buffers BEFORE the stream is destroyed. The
        // `'static` lifetime on the buffer storage is a lie that
        // only holds while `self.stream` is alive, so we must
        // drop them first. Vec::clear runs each Drop impl which
        // calls usm_free(self.stream, ...). After this, the
        // stream is destroyed by SyclStream::Drop in the natural
        // field-order.
        self.k_caches.clear();
        self.v_caches.clear();
        self.q_scratch = None;
        self.out_scratch = None;
        // Non-attention scratch — same Drop-before-stream
        // ordering as the K/V cache.
        self.rmsnorm_x = None;
        self.rmsnorm_w = None;
        self.rmsnorm_y = None;
        self.rmsnorm_branch = None;
        self.silu_x = None;
        self.silu_y = None;
        self.silu_out = None;
        self.rope_qk = None;
        self.rope_inv_freq = None;
        self.rope_inv_freq_key = None;
        // Packed-quant weight cache + matvec scratch: same
        // Drop-before-stream ordering as the K/V cache. clear() runs
        // each buffer's Drop impl, which calls usm_free on `self.stream`.
        self.packed_weight_cache.clear();
        self.packed_weight_device_bytes = 0;
        self.packed_weight_usm_bytes = 0;
        self.effective_matvec_usm_budget = None;
        // Streaming residency bookkeeping is keyed to the cleared weight cache.
        self.stream_layer_keys.clear();
        self.stream_layer_last_used.clear();
        self.stream_key_meta.clear();
        self.stream_tick = 0;
        self.matvec_x_f32 = None;
        self.matvec_out_f32 = None;
        self.matvec_out2_f32 = None;
        self.matvec_wnorm_f32 = None;
        self.matvec_hidden_f32 = None;
        // B2 rmsfold device-resident scratch (+ cache keys).
        self.rmsfold_hidden = None;
        self.rmsfold_hnorm = None;
        self.rmsfold_xrot = None;
        self.rmsfold_out = None;
        self.rmsfold_wnorm = None;
        self.rmsfold_wnorm_key = None;
        self.rmsfold_signs = None;
        self.rmsfold_signs_key = None;
        self.ffn_gate = None;
        self.ffn_up = None;
        self.ffn_act = None;
        self.ffn_arot = None;
        self.ffn_wnorm = None;
        self.ffn_wnorm_key = None;
        self.ffn_signs_ff = None;
        self.ffn_signs_ff_key = None;
        self.matvec_f16_x = None;
        self.matvec_f16_out = None;
        // F32 prefill flash-attention scratch — same Drop-before-
        // stream ordering as everything else.
        self.prefill_q_f32 = None;
        self.gen_kv = None;
        self.hyb = None;
        self.prefill_k_f32 = None;
        self.prefill_v_f32 = None;
        self.prefill_out_f32 = None;
        // Quant-KV prefill packed scratch — same Drop-before-stream order.
        self.prefill_k_packed = None;
        self.prefill_v_packed = None;
        self.prefill_k_scales = None;
        self.prefill_v_scales = None;
        // Quantized-KV decode mirror — `Vec::clear()` runs each
        // buffer's Drop (usm_free on `self.stream`) before the stream
        // is destroyed, matching the K/V cache ordering above.
        self.q_k_packed.clear();
        self.q_v_packed.clear();
        self.q_k_scales.clear();
        self.q_v_scales.clear();
        self.q_scratch_f32 = None;
        self.out_scratch_f32 = None;
        // `self.stream` drops here.
    }
}

/// USM matvec weight-cache budget (`RUSTLLAMA_MATVEC_USM_MAX_MB`, MB).
/// `0` (default) = unlimited (legacy behavior). On an integrated GPU,
/// USM-shared memory is host RAM, so the packed-matvec weight cache
/// duplicates each weight tensor (file-backed/owned original + USM
/// copy). On a model whose weights approach physical RAM this double
/// residency thrashes the pager. Set a cap (e.g. 2048-3072 on a 16 GB
/// box) so only the hottest ~budget of weights get the GPU copy and
/// the rest stay single-resident via CPU matvec.
fn matvec_usm_weight_budget_bytes() -> usize {
    static MAX_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let cap = *MAX_MB.get_or_init(|| {
        std::env::var("RUSTLLAMA_MATVEC_USM_MAX_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
    });
    cap.saturating_mul(1024 * 1024) as usize
}

/// Optional minimum free physical RAM (bytes) to preserve while copying
/// packed weights into shared USM. **Off by default (0)** — with
/// mmap-discard on (the default), each file-backed weight's USM copy
/// replaces its discarded mmap pages, so uploading is ~RAM-neutral and
/// there is no double-residency to guard against; a naive floor here
/// instead *kills* GPU dispatch on a RAM-tight box, because `avail_phys`
/// already sits below any useful floor once the multi-GB GGUF mmap is
/// resident (that memory is reclaimable, but `ullAvailPhys` counts it as
/// unavailable). Set `RUSTLLAMA_USM_RAM_FLOOR_MB` to opt into a hard cap
/// (e.g. with mmap-discard disabled, or heap-owned weights); a weight
/// whose *net* RAM cost would drop free RAM below the floor then spills
/// to the CPU matvec path (single-residency).
fn usm_ram_floor_bytes() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("RUSTLLAMA_USM_RAM_FLOOR_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .saturating_mul(1024 * 1024)
    })
}

/// Whether to discard a weight's file-backed mmap pages after copying it
/// into USM / device memory. This cuts the double-residency: once the
/// GPU reads its USM/device copy, the redundant mmap pages can be
/// released and re-faulted from the GGUF only on the rare CPU fallback.
/// ON by default; `RUSTLLAMA_DISCARD_MMAP_AFTER_USM=0` disables it.
fn discard_mmap_enabled() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| {
        !matches!(
            std::env::var("RUSTLLAMA_DISCARD_MMAP_AFTER_USM")
                .ok()
                .as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Release the physical pages backing a file-backed mmap range that is
/// now redundant (its bytes have been copied into USM / device memory).
/// Best-effort and safe **only** for read-only file mappings: the caller
/// MUST have verified `Storage::mmap_borrowed_ptr_len().is_some()` — for
/// a file mapping the discarded pages simply re-fault from the GGUF on
/// next access, whereas discarding private/heap memory would re-zero it.
/// Aligns INWARD to whole 4 KiB pages so a page shared with an adjacent
/// tensor is never touched. No-op off Windows/Linux or on an empty range.
#[cfg(windows)]
fn discard_mmap_pages(ptr: *const u8, len: usize) {
    const PAGE: usize = 4096;
    let start = ptr as usize;
    let end = start.saturating_add(len);
    let aligned_start = (start + PAGE - 1) & !(PAGE - 1);
    let aligned_end = end & !(PAGE - 1);
    if aligned_end <= aligned_start {
        return;
    }
    extern "system" {
        fn DiscardVirtualMemory(addr: *mut core::ffi::c_void, size: usize) -> u32;
    }
    // SAFETY: [aligned_start, aligned_end) is a whole-page sub-range of a
    // live read-only file mapping; DiscardVirtualMemory only drops the
    // pages' resident copy (re-faulted from the file on next access).
    unsafe {
        let _ = DiscardVirtualMemory(
            aligned_start as *mut core::ffi::c_void,
            aligned_end - aligned_start,
        );
    }
}
#[cfg(target_os = "linux")]
fn discard_mmap_pages(ptr: *const u8, len: usize) {
    const PAGE: usize = 4096;
    const MADV_DONTNEED: i32 = 4;
    let start = ptr as usize;
    let end = start.saturating_add(len);
    let aligned_start = (start + PAGE - 1) & !(PAGE - 1);
    let aligned_end = end & !(PAGE - 1);
    if aligned_end <= aligned_start {
        return;
    }
    extern "C" {
        fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    // SAFETY: whole-page sub-range of a live read-only file mapping;
    // MADV_DONTNEED drops resident pages (re-read from the file on next
    // access for a file-backed mapping).
    unsafe {
        let _ = madvise(
            aligned_start as *mut core::ffi::c_void,
            aligned_end - aligned_start,
            MADV_DONTNEED,
        );
    }
}
#[cfg(not(any(windows, target_os = "linux")))]
fn discard_mmap_pages(_ptr: *const u8, _len: usize) {}

/// The raw SYCL device index to install for compute dispatch: the first
/// SYCL GPU (in the stable enumeration order the GUI shows) that is NOT
/// in the disable-list (`RUSTLLAMA_DISABLED_GPUS`). Intel/SYCL devices
/// enumerate first, so their unified index equals their SYCL position;
/// we replicate `gpus_probe`'s dedup-by-name so a unified index maps to
/// the correct raw SYCL index even when one physical GPU exposes several
/// SYCL backends. Returns `None` when every SYCL GPU is disabled (→ the
/// engine stays on the CPU path); `Some(0)` when the list is empty.
pub fn first_enabled_sycl_device_index() -> Option<u32> {
    let disabled: std::collections::HashSet<u32> = std::env::var("RUSTLLAMA_DISABLED_GPUS")
        .ok()
        .map(|s| {
            s.split(|c: char| c == ',' || c.is_whitespace())
                .filter_map(|t| t.trim().parse::<u32>().ok())
                .collect()
        })
        .unwrap_or_default();
    let n = sk::device_count().unwrap_or(0);
    if n == 0 {
        // Preserve the historical "empty list → Some(0)" contract so
        // callers that never had a device still behave as before.
        return if disabled.is_empty() { Some(0) } else { None };
    }
    // Group raw SYCL indices by physical GPU (name), in enumeration
    // order — one physical GPU can expose several backend views (the
    // Iris Xe: index 0 = Level Zero, index 1 = OpenCL). The unified
    // index (what the disable-list refers to) advances once per
    // physical GPU, matching `gpus_probe`'s dedup.
    let mut order: Vec<String> = Vec::new();
    let mut views_by_name: std::collections::HashMap<String, Vec<u32>> =
        std::collections::HashMap::new();
    for i in 0..n {
        let Ok(info) = sk::device_info(i) else {
            continue;
        };
        views_by_name
            .entry(info.name.clone())
            .or_insert_with(|| {
                order.push(info.name.clone());
                Vec::new()
            })
            .push(i);
    }
    // First non-disabled physical GPU wins; within it, prefer the
    // Level Zero backend view, then OpenCL, then whatever enumerates
    // first (the user's "always Level Zero if available, else OpenCL,
    // collapse accordingly" policy).
    for (unified, name) in order.iter().enumerate() {
        if disabled.contains(&(unified as u32)) {
            continue;
        }
        return Some(preferred_backend_view(&views_by_name[name]));
    }
    None
}

/// Pick the preferred SYCL device index among the backend views of one
/// physical GPU: Level Zero if present, else OpenCL, else the first
/// view. Probes each view's backend via an ephemeral stream (cheap,
/// once at engine setup).
fn preferred_backend_view(views: &[u32]) -> u32 {
    let mut opencl: Option<u32> = None;
    for &i in views {
        match sk::current_backend_name(i) {
            Some("level_zero") => return i,
            Some("opencl") if opencl.is_none() => opencl = Some(i),
            _ => {}
        }
    }
    opencl.or_else(|| views.first().copied()).unwrap_or(0)
}

/// Available physical RAM (bytes), per-platform:
///   * Windows — `GlobalMemoryStatusEx().ullAvailPhys` (raw `extern "system"`,
///     no libc).
///   * Linux — `/proc/meminfo` `MemAvailable:` (kernel's own reclaimable-RAM
///     estimate), falling back to `libc::sysinfo().freeram * mem_unit` when
///     `/proc` is unreadable.
///   * macOS — `host_statistics64(HOST_VM_INFO64)` → `(free + inactive)` pages
///     × page size, mirroring the engine's verified `pagelock.rs` `mem_status`
///     (same symbols / Mach ABI).
///   * Any other target — `u64::MAX`.
/// Any query failure returns `u64::MAX` (signal: "no limit known, assume
/// room" — matching the Windows arm, so a failed probe never accidentally
/// enforces the gate). Used by the adaptive USM gate to decide whether the
/// model fits in RAM with comfortable headroom (skip the cap) or not
/// (enforce it). Cheap — one OS query, only on first matvec touch.
///
/// WRITE-BLIND: the Linux + macOS arms are `cfg`'d out on this Windows dev
/// box, so they are NOT compiled/exercised in CI here — correctness is by
/// review (the macOS arm mirrors the already-verified `pagelock.rs`) and
/// on-device confirmation. The Windows arm is untouched / byte-identical.
#[cfg(windows)]
fn avail_phys_bytes() -> u64 {
    #[repr(C)]
    struct MEMORYSTATUSEX {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MEMORYSTATUSEX) -> i32;
    }
    let mut s: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    s.dw_length = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: zero-initialized buffer with the correct dwLength as the
    // API requires.
    if unsafe { GlobalMemoryStatusEx(&mut s) } == 0 {
        return u64::MAX; // failed → assume room, don't accidentally enforce gate
    }
    s.ull_avail_phys
}

/// Linux: the kernel's `MemAvailable:` estimate from `/proc/meminfo` (it
/// already accounts for reclaimable page-cache / slab, so it is a better
/// "what a new allocation can actually get" figure than free+cached). Falls
/// back to `sysinfo().freeram` when `/proc` is not mounted (containers).
#[cfg(target_os = "linux")]
fn avail_phys_bytes() -> u64 {
    // `/proc/meminfo` line is `MemAvailable:   <kB> kB`.
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb.parse::<u64>() {
                        return kb.saturating_mul(1024);
                    }
                }
            }
        }
    }
    // Fallback: sysinfo(2). `freeram` is in units of `mem_unit` bytes.
    // SAFETY: zeroed, correctly-sized out-struct; sysinfo writes it fully.
    let mut info: libc::sysinfo = unsafe { std::mem::zeroed() };
    if unsafe { libc::sysinfo(&mut info) } != 0 {
        return u64::MAX; // failed → assume room, don't enforce the gate
    }
    let unit = if info.mem_unit == 0 {
        1u64
    } else {
        info.mem_unit as u64
    };
    (info.freeram as u64).saturating_mul(unit)
}

/// macOS: readily-reclaimable RAM = `(free + inactive)` pages × page size via
/// `host_statistics64(HOST_VM_INFO64)`, mirroring the engine's verified
/// `pagelock.rs` `mem_status` (M7-mac-mem) — same symbols / Mach ABI. Any
/// query failure → `u64::MAX` (assume room), matching the Windows arm's
/// fail-soft rather than `pagelock.rs`'s "tight" default (this gate only
/// decides whether to CAP, so over-estimating free RAM just skips the cap).
#[cfg(target_os = "macos")]
fn avail_phys_bytes() -> u64 {
    // SAFETY: sysconf takes a constant resource id, no pointers.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page <= 0 {
        return u64::MAX;
    }
    let mut vm: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    // Element count of the out-struct in `integer_t` units — the canonical
    // value of `HOST_VM_INFO64_COUNT`, computed here so we do not depend on
    // libc exposing that particular constant.
    let mut count = (std::mem::size_of::<libc::vm_statistics64>()
        / std::mem::size_of::<libc::integer_t>())
        as libc::mach_msg_type_number_t;
    extern "C" {
        // libSystem's; the libc crate deprecates its own binding of it (pointing at the
        // mach2 crate), so it is declared here. `host_t` is a `c_uint` port name.
        fn mach_host_self() -> libc::c_uint;
    }
    // SAFETY: `mach_host_self()` yields a valid host port; `vm` is a zeroed,
    // correctly-sized out-struct and `count` its element count (matching the
    // HOST_VM_INFO64 flavor above).
    let kr = unsafe {
        libc::host_statistics64(
            mach_host_self(),
            libc::HOST_VM_INFO64,
            &mut vm as *mut libc::vm_statistics64 as libc::host_info64_t,
            &mut count,
        )
    };
    if kr != libc::KERN_SUCCESS {
        return u64::MAX;
    }
    (vm.free_count as u64)
        .saturating_add(vm.inactive_count as u64)
        .saturating_mul(page as u64)
}

/// Any other target (the BSDs, etc.): no portable query wired → `u64::MAX`
/// (no limit known, assume room), exactly as before.
#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn avail_phys_bytes() -> u64 {
    u64::MAX
}

/// Adaptive gate decision: given the env-var budget, decide whether to
/// actually enforce it on this matvec context. Sample AvailPhys once;
/// if there's comfortable headroom *above* the budget — i.e., even if
/// we duplicated `env_budget` bytes into USM there'd still be ≥ 2 GB
/// free — the model clearly fits and the cap would only hurt (it
/// forces a mixed GPU/CPU matvec path on already-fitting models like
/// qwen2.5-coder, which regresses speed *and* numerics from H6/H8's
/// mixed-precision fusion vs pure GPU). In that case return `0` =
/// unlimited (gate bypassed). Otherwise enforce the env budget.
///
/// `env_budget == 0` (user explicitly off) → return `0` (no gate).
fn resolve_adaptive_matvec_budget(env_budget: usize) -> usize {
    if env_budget == 0 {
        return 0;
    }
    let avail = avail_phys_bytes();
    // 2 GB safety margin above the projected USM duplication.
    let headroom: u64 = 2 * 1024 * 1024 * 1024;
    let projected_residual = avail.saturating_sub(env_budget as u64);
    if projected_residual > headroom {
        log_usm_gate_bypassed_once(avail, env_budget);
        return 0;
    }
    env_budget
}

/// One-time info log: the adaptive gate bypassed the env cap because
/// the model fits with headroom. Surfaces *why* the cap isn't enforced
/// even though the env var is set — diagnoses the qwen2.5-coder-style
/// "small model that previously fit fully on GPU" case.
fn log_usm_gate_bypassed_once(avail: u64, env_budget: usize) {
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        tracing::info!(
            avail_phys_mb = avail / (1024 * 1024),
            env_budget_mb = (env_budget as u64) / (1024 * 1024),
            "RUSTLLAMA_MATVEC_USM_MAX_MB set but RAM has headroom — adaptive gate \
             bypassed (model fits, pure GPU matmul stays active)"
        );
    });
}

/// One-time info log the first time the USM weight-cache budget is hit
/// (further matvec weights route to CPU). Surfaces the gate so a slow
/// run isn't a silent mystery.
fn log_usm_weight_budget_once() {
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        tracing::info!(
            budget_mb = matvec_usm_weight_budget_bytes() / (1024 * 1024),
            "RUSTLLAMA_MATVEC_USM_MAX_MB reached — further matvec weights run on CPU \
             (reading file-backed bytes in place) to avoid USM double-residency"
        );
    });
}

/// One-time info log the first time the dynamic RAM-safety floor stops
/// USM weight uploads (the automatic unified-pool guard; see
/// [`usm_ram_floor_bytes`]). Reports how much weight is USM-resident so
/// the GPU/CPU split is visible rather than a silent slowdown.
fn log_usm_ram_floor_once(usm_resident_bytes: usize, avail: u64, floor: u64) {
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        tracing::info!(
            usm_resident_mb = usm_resident_bytes / (1024 * 1024),
            avail_phys_mb = avail / (1024 * 1024),
            floor_mb = floor / (1024 * 1024),
            "USM weight residency hit the host-RAM safety floor — remaining weights run \
             on CPU (file-backed) to preserve host-RAM headroom (RUSTLLAMA_USM_RAM_FLOOR_MB)"
        );
    });
}

thread_local! {
    /// Per-thread USM attention context. Built lazily on the
    /// first `try_flash_attn_decode_usm_f32` call after the
    /// `RUSTLLAMA_USM_ATTN` env var is set and a matching
    /// config is presented. Rebuilt on config mismatch (e.g. a
    /// different model loaded in the same binary).
    static USM_ATTN: std::cell::RefCell<Option<UsmAttnContext>> =
        const { std::cell::RefCell::new(None) };
    /// Per-thread "weights pre-uploaded" flag. The engine drives
    /// generations on a pool of tokio blocking-pool threads, each
    /// with its own USM context. We want to pre-upload model
    /// weights once per thread (first time that thread sees a
    /// generation), not once per process. A `static OnceLock`
    /// would fire once globally and other threads would silently
    /// skip the preload + pay the lazy-upload cost on their first
    /// generation.
    static USM_WEIGHTS_PRELOADED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Has the calling thread completed the one-time packed-weight
/// pre-upload? Returns `false` until [`mark_packed_weights_preloaded`]
/// is called on this thread. Used by the engine to gate
/// `Model::preload_packed_weights_to_usm` so it runs once per
/// worker thread.
pub fn packed_weights_preloaded() -> bool {
    USM_WEIGHTS_PRELOADED.with(|c| c.get())
}

/// Mark the calling thread as having completed the packed-weight
/// pre-upload. Sets a per-thread flag — does not actually upload
/// anything. The engine calls this after a successful
/// `Model::preload_packed_weights_to_usm`.
pub fn mark_packed_weights_preloaded() {
    USM_WEIGHTS_PRELOADED.with(|c| c.set(true));
}

/// Invalidate the matvec-x dedup cache. Call between forward
/// passes (or any time the engine knows a host buffer that the
/// cache might reference is no longer guaranteed-fresh) so a
/// stale `(ptr, len)` key from the previous generation can't
/// produce a false hit against a re-allocated buffer that happens
/// to land at the same address.
///
/// The cache is also auto-invalidated on USM scratch re-alloc
/// (handled inside the matvec hooks). This function covers the
/// case where the host-side buffer changes without the USM side
/// changing — e.g. a new generation's `hidden` Vec lands at the
/// same heap address as the previous generation's.
/// One-time-per-process driver-acceptance probe for the Level Zero
/// host-pointer import path. Creates a tiny anonymous Win32 file
/// mapping, asks the L0 driver to import it via `zeMemAllocHost`
/// with `ze_external_memory_import_win32_handle_t`, and logs the
/// return code via `tracing::info!`.
///
/// We need this because the L0 spec describes `OPAQUE_WIN32` as
/// "Win32 NT handle" — file-mapping section handles qualify in
/// theory, but the Intel driver implementation may only accept
/// handles produced by other GPU APIs (D3D / Vulkan). The probe
/// tells us BEFORE we refactor `rustllama-gguf` whether the
/// mechanism works on this driver.
///
/// Return codes (matches `rsl_try_import_win32_handle_as_usm`):
///   0 = success → driver accepts the import; Step 1c/1d unblocked
///   2 = SYCL queue isn't L0 → backend selector issue
///   3 = L0 loader / symbol missing
///   4 = `zeMemAllocHost` returned non-success → driver rejects
///       this handle type; engine import path will need a different
///       primitive or to skip the import path entirely
///
/// Idempotent: only runs once per process. Safe to call on
/// Linux/macOS or with no USM context — both early-return.
pub fn probe_l0_import_once() {
    static PROBED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    PROBED.get_or_init(|| {
        #[cfg(target_os = "windows")]
        {
            // Probe order matters: baseline first to validate our
            // basic L0 call sequence (no import descriptor); then
            // anon + file-backed import attempts. If baseline
            // succeeds but imports fail, the issue is specifically
            // the import descriptor / handle origin — pivot away
            // from L0 import. If baseline ALSO fails, our struct
            // layout is wrong and we should fix it before deciding.
            probe_l0_baseline();
            probe_l0_anon_mapping();
            probe_l0_file_backed_mapping();
        }
        #[cfg(not(target_os = "windows"))]
        {
            tracing::debug!(
                "L0 import probe skipped: Linux/macOS target (Win32 file mapping path)"
            );
        }
    });
}

/// Baseline: `zeMemAllocHost` with no import descriptor. Verifies
/// our `ze_host_mem_alloc_desc` layout + L0 call sequence work.
#[cfg(target_os = "windows")]
fn probe_l0_baseline() {
    let result = USM_ATTN.with(|cell| -> Option<sk::Result<()>> {
        let slot = cell.borrow();
        let ctx = slot.as_ref()?;
        Some(sk::try_alloc_host_baseline(&ctx.stream, 64 * 1024))
    });
    match result {
        Some(Ok(())) => {
            tracing::info!(
                "L0 import probe (baseline): bare zeMemAllocHost SUCCESS \
                 (no import descriptor). Our struct layout + call sequence \
                 are correct; subsequent import failures are about the \
                 descriptor / handle origin, not our code."
            );
        }
        Some(Err(sk::SyclError::L0ImportUnsupported(code))) => {
            let l0_code = if code == 4 {
                sk::consume_last_l0_import_code()
            } else {
                0
            };
            tracing::warn!(
                code,
                l0_code = format!("0x{l0_code:08x}"),
                "L0 import probe (baseline): bare zeMemAllocHost FAILED. \
                 Our struct layout or call sequence is wrong; fix before \
                 evaluating the import path."
            );
        }
        Some(Err(e)) => {
            tracing::warn!(error = %e, "L0 import probe (baseline): unexpected error");
        }
        None => {
            tracing::debug!("L0 import probe (baseline): skipped (no context)");
        }
    }
}

// Hand-rolled Win32 surface so the engine doesn't take a
// `windows-sys` dependency for two probe calls.
#[cfg(target_os = "windows")]
type Win32Handle = *mut std::ffi::c_void;
#[cfg(target_os = "windows")]
const INVALID_HANDLE_VALUE: Win32Handle = usize::MAX as *mut _;
#[cfg(target_os = "windows")]
const PAGE_READWRITE: u32 = 0x04;
#[cfg(target_os = "windows")]
const GENERIC_READ: u32 = 0x80000000;
#[cfg(target_os = "windows")]
const GENERIC_WRITE: u32 = 0x40000000;
#[cfg(target_os = "windows")]
const CREATE_ALWAYS: u32 = 2;
#[cfg(target_os = "windows")]
const FILE_ATTRIBUTE_TEMPORARY: u32 = 0x100;
#[cfg(target_os = "windows")]
const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x04000000;

#[cfg(target_os = "windows")]
extern "system" {
    fn CreateFileMappingW(
        hFile: Win32Handle,
        lpAttrs: *mut std::ffi::c_void,
        flProtect: u32,
        dwMaximumSizeHigh: u32,
        dwMaximumSizeLow: u32,
        lpName: *const u16,
    ) -> Win32Handle;
    fn CreateFileW(
        lpFileName: *const u16,
        dwDesiredAccess: u32,
        dwShareMode: u32,
        lpSecurityAttributes: *mut std::ffi::c_void,
        dwCreationDisposition: u32,
        dwFlagsAndAttributes: u32,
        hTemplateFile: Win32Handle,
    ) -> Win32Handle;
    fn CloseHandle(h: Win32Handle) -> i32;
    fn GetTempPathW(nBufferLength: u32, lpBuffer: *mut u16) -> u32;
    fn GetTempFileNameW(
        lpPathName: *const u16,
        lpPrefixString: *const u16,
        uUnique: u32,
        lpTempFileName: *mut u16,
    ) -> u32;
}

/// L0 import probe variant: anonymous (page-file backed) mapping.
/// This is the "weakest case" — if the driver accepts arbitrary
/// Win32 NT handles, it must accept this. If it rejects this but
/// accepts file-backed, we'll learn that from the second probe.
#[cfg(target_os = "windows")]
fn probe_l0_anon_mapping() {
    let result = USM_ATTN.with(|cell| -> Option<sk::Result<*mut std::ffi::c_void>> {
        let slot = cell.borrow();
        let ctx = slot.as_ref()?;
        let size: usize = 64 * 1024;
        let mapping = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null_mut(),
                PAGE_READWRITE,
                0,
                size as u32,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return None;
        }
        let r = unsafe { sk::try_import_win32_handle_as_usm_raw(&ctx.stream, mapping, size) };
        if let Ok(ptr) = &r {
            unsafe { sk::release_imported_usm_raw(&ctx.stream, *ptr) };
        }
        unsafe { CloseHandle(mapping) };
        Some(r)
    });
    report_l0_probe("anon (page-file backed)", result);
}

/// L0 import probe variant: file-backed mapping over a temp file.
/// This matches the production case where the GGUF is a real file
/// on disk. If the anon probe failed but this succeeds, the driver
/// is being picky about NT handle kind — implies the import path
/// IS viable for real GGUFs.
#[cfg(target_os = "windows")]
fn probe_l0_file_backed_mapping() {
    let result = USM_ATTN.with(|cell| -> Option<sk::Result<*mut std::ffi::c_void>> {
        let slot = cell.borrow();
        let ctx = slot.as_ref()?;
        // Get a temp file path from the OS.
        let mut tmp_dir = [0u16; 260];
        let n = unsafe { GetTempPathW(tmp_dir.len() as u32, tmp_dir.as_mut_ptr()) };
        if n == 0 || n as usize >= tmp_dir.len() {
            tracing::warn!("L0 file-backed probe: GetTempPathW failed");
            return None;
        }
        let prefix: Vec<u16> = "rsl\0".encode_utf16().collect();
        let mut tmp_file = [0u16; 260];
        let n = unsafe {
            GetTempFileNameW(tmp_dir.as_ptr(), prefix.as_ptr(), 0, tmp_file.as_mut_ptr())
        };
        if n == 0 {
            tracing::warn!("L0 file-backed probe: GetTempFileNameW failed");
            return None;
        }
        // Open the temp file with DELETE_ON_CLOSE so it auto-cleans
        // when we drop the handle.
        let file = unsafe {
            CreateFileW(
                tmp_file.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                0,
                std::ptr::null_mut(),
                CREATE_ALWAYS,
                FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
                std::ptr::null_mut(),
            )
        };
        if file == INVALID_HANDLE_VALUE {
            tracing::warn!("L0 file-backed probe: CreateFileW failed");
            return None;
        }
        let size: usize = 64 * 1024;
        let mapping = unsafe {
            CreateFileMappingW(
                file,
                std::ptr::null_mut(),
                PAGE_READWRITE,
                0,
                size as u32,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            unsafe { CloseHandle(file) };
            return None;
        }
        let r = unsafe { sk::try_import_win32_handle_as_usm_raw(&ctx.stream, mapping, size) };
        if let Ok(ptr) = &r {
            unsafe { sk::release_imported_usm_raw(&ctx.stream, *ptr) };
        }
        unsafe { CloseHandle(mapping) };
        unsafe { CloseHandle(file) }; // triggers DELETE_ON_CLOSE
        Some(r)
    });
    report_l0_probe("file-backed (temp file)", result);
}

/// Format and log the result of a single L0 import probe variant.
/// Captures the exact `ze_result_t` from the side channel when the
/// probe fails with category code 4 ("driver rejected") so we can
/// distinguish UNSUPPORTED_FEATURE from INVALID_ARGUMENT and friends.
#[cfg(target_os = "windows")]
fn report_l0_probe(variant: &str, result: Option<sk::Result<*mut std::ffi::c_void>>) {
    match result {
        Some(Ok(_)) => {
            tracing::info!(
                variant,
                "L0 import probe: driver ACCEPTS this handle kind \
                 (zeMemAllocHost succeeded). GGUF zero-copy path viable \
                 with this mapping shape."
            );
        }
        Some(Err(sk::SyclError::L0ImportUnsupported(code))) => {
            let kind = match code {
                1 => "invalid args (programmer bug)",
                2 => "SYCL queue not on L0 backend (selector issue)",
                3 => "ze_loader.dll / zeMemAllocHost missing",
                4 => "driver rejected import (zeMemAllocHost returned error)",
                _ => "unknown",
            };
            // For category 4, drain the exact L0 result code so we
            // can decode WHAT the driver objected to.
            let l0_code = if code == 4 {
                sk::consume_last_l0_import_code()
            } else {
                0
            };
            let l0_name = match l0_code {
                0x78000001 => "ERROR_UNINITIALIZED",
                0x78000002 => "ERROR_DEVICE_LOST",
                0x78000003 => "ERROR_UNSUPPORTED_FEATURE",
                0x78000004 => "ERROR_INVALID_ARGUMENT",
                0x70000002 => "ERROR_OUT_OF_HOST_MEMORY",
                0x70000005 => "ERROR_OUT_OF_DEVICE_MEMORY",
                0x70010000..=0x70019fff => "ERROR_INVALID_NULL_*",
                _ if l0_code == 0 => "n/a (no L0 code recorded)",
                _ => "unknown L0 code",
            };
            tracing::warn!(
                variant,
                code,
                kind,
                l0_code = format!("0x{l0_code:08x}"),
                l0_name,
                "L0 import probe: driver does NOT accept this handle kind"
            );
        }
        Some(Err(e)) => {
            tracing::warn!(variant, error = %e, "L0 import probe: unexpected error");
        }
        None => {
            tracing::debug!(
                variant,
                "L0 import probe: skipped (no context or setup failure)"
            );
        }
    }
}

/// Look up the autotuner's preferred local-work-group size for a
/// `(kernel, M, K)` triple. Returns `0` when no tuned entry exists
/// — the C++ kernel TU treats `0` as "use the hand-picked default
/// (64)", so a miss falls through cleanly to pre-tuner behavior.
///
/// `kernel_name` is one of the constants in
/// `rustllama_tuner::PACKED_USM_KERNELS`. Using a typed constant
/// avoids both engine-side and tuner-CLI-side typos.
///
/// Cache pipeline:
///   1. [`load_lws_cache_for_device_once`] loads
///      `%LOCALAPPDATA%\rustllama\tuning\<fingerprint>.toml` once
///      per process, on the first matvec dispatch where SYCL is
///      active.
///   2. Cached entries are stored in a process-global `HashMap`
///      keyed on `(kernel_name, M, K)`. Reads are lock-free on the
///      hot path via an `OnceLock<HashMap<…>>`.
///   3. A miss is logged once per `(kernel, shape)` per process so
///      users see "shape X is untuned — running with default LWS"
///      in `gui.log` and can `rustllama tune` to fix it.
#[inline]
fn tuned_lws_for(kernel_name: &'static str, m: usize, k: usize) -> u32 {
    let cache = load_lws_cache_for_device_once();
    match cache.get(&(kernel_name, m, k)) {
        Some(&lws) => lws,
        None => {
            log_untuned_shape_once(kernel_name, m, k);
            0
        }
    }
}

/// Per-process LWS lookup table covering every packed USM matvec
/// kernel listed in `rustllama_tuner::PACKED_USM_KERNELS`. Populated
/// once from the on-disk autotuner cache. Empty when SYCL is mock-
/// mode, the device fingerprint fails, or the cache file is missing
/// — every lookup falls through to `0` (default LWS).
fn load_lws_cache_for_device_once(
) -> &'static std::collections::HashMap<(&'static str, usize, usize), u32> {
    static CACHE: std::sync::OnceLock<
        std::collections::HashMap<(&'static str, usize, usize), u32>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(load_lws_cache_impl)
}

fn load_lws_cache_impl() -> std::collections::HashMap<(&'static str, usize, usize), u32> {
    use std::collections::HashMap;
    // Cache key = whole-system fingerprint (resolves on SYCL/CUDA/CPU hosts).
    // On a non-SYCL host the file simply carries no kernel-LWS entries, so the
    // map ends up empty and every dispatch falls through to the default LWS.
    let key = rustllama_tuner::system_fingerprint();
    let dir = match rustllama_tuner::default_cache_dir() {
        Some(d) => d,
        None => {
            tracing::debug!("tuner: no default cache dir; LWS cache stays empty");
            return HashMap::new();
        }
    };
    let tuning = match rustllama_tuner::load_cache(&dir, &key) {
        Ok(Some(t)) => t,
        Ok(None) => {
            tracing::info!(
                fingerprint = %key,
                cache_path = %rustllama_tuner::cache_path_for(&dir, &key).display(),
                "tuner: no cache file for this system — run `rustllama tune` to populate"
            );
            return HashMap::new();
        }
        Err(e) => {
            tracing::warn!(
                fingerprint = %key,
                error = %e,
                "tuner: failed to read cache file; LWS cache stays empty"
            );
            return HashMap::new();
        }
    };
    let mut map: HashMap<(&'static str, usize, usize), u32> = HashMap::new();
    // Iterate every kernel entry in the cache. Each entry's bucket
    // string is parsed to extract `(M, K)`. Unknown bucket formats
    // are skipped with a one-time warning so a hand-edited cache
    // doesn't silently mis-tune.
    for (kname, bucket, lws) in rustllama_tuner::iter_tuned_lws(&tuning) {
        let interned: Option<&'static str> = rustllama_tuner::PACKED_USM_KERNELS
            .iter()
            .copied()
            .find(|&k| k == kname);
        let Some(kname_static) = interned else {
            tracing::warn!(
                kernel = kname,
                "tuner cache contains entry for unknown kernel; skipping"
            );
            continue;
        };
        match parse_q4k_shape_bucket(&bucket) {
            Some((m, k)) => {
                map.insert((kname_static, m, k), lws);
            }
            None => tracing::warn!(
                kernel = kname,
                bucket,
                "tuner cache entry has malformed shape bucket; skipping"
            ),
        }
    }
    tracing::info!(
        fingerprint = %key,
        entries = map.len(),
        "tuner: packed-USM LWS cache loaded"
    );
    map
}

/// Parse a `"M=<m>,K=<k>"` bucket string (see
/// `rustllama_tuner::q4k_usm_shape_bucket`) back into `(M, K)`.
/// Returns `None` on any deviation from the expected shape so a
/// malformed cache entry can't silently load as `(0, 0)`.
fn parse_q4k_shape_bucket(s: &str) -> Option<(usize, usize)> {
    let (m_part, k_part) = s.split_once(',')?;
    let m = m_part.strip_prefix("M=")?.parse::<usize>().ok()?;
    let k = k_part.strip_prefix("K=")?.parse::<usize>().ok()?;
    Some((m, k))
}

/// Log the first time a given `(kernel, M, K)` triple misses the
/// tuned LWS cache. Pinned per-process per-triple so a chat that
/// hits many distinct shapes doesn't spam `gui.log`. The aggregate
/// "you have N untuned shapes" picture comes from counting the
/// unique log lines.
fn log_untuned_shape_once(kernel: &'static str, m: usize, k: usize) {
    let is_new = {
        let mut g = untuned_shapes_lock().lock().unwrap();
        g.insert((kernel, m, k))
    };
    if is_new {
        tracing::debug!(
            kernel,
            m,
            k,
            "{kernel} matvec shape (M={m},K={k}) has no tuned LWS; using kernel default. \
             Run `rustllama tune` to record the winner for this device."
        );
    }
}

/// Per-process registry of "matvec shape (kernel, M, K) was dispatched
/// but the autotuner cache had no entry for it." This is the
/// pull-shaped counterpart to the plan's `TuningRecommended` event —
/// rather than broadcasting on every miss, we accumulate the set and
/// the server exposes a `/v1/tuning/recommendations` endpoint that the
/// GUI Status page polls to render the "N kernels untuned — Tune now"
/// banner.
fn untuned_shapes_lock(
) -> &'static std::sync::Mutex<std::collections::HashSet<(&'static str, usize, usize)>> {
    use std::sync::Mutex;
    static SEEN: std::sync::OnceLock<
        Mutex<std::collections::HashSet<(&'static str, usize, usize)>>,
    > = std::sync::OnceLock::new();
    SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()))
}

/// Snapshot the accumulated `(kernel, M, K)` triples that the engine
/// has seen *without* a cached LWS entry. The server exposes this via
/// `/v1/tuning/recommendations`. Returns an owned `Vec` so the lock
/// is held for the duration of the snapshot only.
///
/// Order is insertion-stable across reads (we sort lexicographically
/// here so the wire shape is deterministic and the GUI's "N kernels"
/// count is stable across polls even though the underlying HashSet's
/// iteration order isn't).
pub fn snapshot_untuned_shapes() -> Vec<(&'static str, usize, usize)> {
    let mut out: Vec<(&'static str, usize, usize)> = {
        let g = untuned_shapes_lock().lock().unwrap();
        g.iter().copied().collect()
    };
    out.sort();
    out
}

/// Reset the untuned-shape registry. Called by the server after a
/// successful tune so the GUI's "N kernels untuned" banner clears
/// without needing a full restart. The next dispatch with an actual
/// cache hit won't re-add the entry; a dispatch that still misses
/// will, which is the right surfaced behavior ("we tried, you still
/// have shapes we couldn't tune").
pub fn clear_untuned_shapes() {
    let mut g = untuned_shapes_lock().lock().unwrap();
    g.clear();
}

/// Eagerly upload a packed-quant weight tensor to the USM weight
/// cache. Returns `true` if the upload happened (or was already
/// cached), `false` if the tensor's dtype isn't a USM-supported
/// packed quant, USM isn't enabled / available, the host context
/// isn't ready, or allocation failed.
///
/// Used by [`preload_packed_weights_to_usm`] (and callable
/// standalone) to shift the first-prefill lazy-upload cost to
/// model-load time. On Iris Xe shared memory the upload is
/// effectively a memcpy + page-mapping setup; for a 7B Q4_K_M
/// model this adds ~1-2 s to load but makes the first chat as
/// fast as steady-state chats.
pub fn preload_packed_tensor_to_usm(w: &Tensor) -> bool {
    if !usm_attn_enabled() {
        return false;
    }
    let Some(kind) = packed_matvec_kind(w.dtype, None) else {
        return false;
    };
    // A3: size the upload by the weight's logical (out, in) via the
    // DimOrder-aware accessors — NOT raw shape[0]/shape[1]. A dense GGUF
    // weight is `[in, out]` (GgmlNe) while an expert_view / safetensors
    // weight is `[out, in]` (RowMajor); `out_dim()`/`in_dim()` read the
    // right axis for both. The prior `m=shape[0], k=shape[1]` took the
    // CONTRACTION dim as `m` for dense GGUF and then aligned on the
    // OUTPUT dim — which skipped e.g. a Q6_K LM head (vocab 151936, not
    // 256-aligned) whose real contraction dim (d_model) IS aligned, so it
    // never preloaded. `expected_bytes = out * row_bytes(in)` is symmetric
    // in the two dims, so this only fixes WHICH axis the alignment reads
    // (now the true contraction dim).
    let shape = &w.shape;
    if shape.len() < 2 {
        return false;
    }
    let m = w.out_dim();
    let k = w.in_dim();
    if k == 0 || m == 0 || k % kind.k_alignment() != 0 {
        return false;
    }
    let w_bytes = as_bytes(w);
    let expected_bytes = m * kind.row_bytes(k);
    if w_bytes.len() < expected_bytes {
        return false;
    }
    let weight_key = w_bytes.as_ptr() as usize;
    // Only file-backed (GGUF mmap) weights are safe to discard after the
    // USM copy — heap-owned/USM storage returns None and is left intact.
    let file_backed = w.storage.mmap_borrowed_ptr_len().is_some();
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        ctx.cache_packed_weight(weight_key, expected_bytes, w_bytes, file_backed)
    })
}

/// Pre-build the per-thread USM attention context using the
/// model's structural dims. Call this once at the start of every
/// generation request — before any forward pass — so the packed-
/// matvec USM hook can fire during *prefill* instead of having
/// to wait for the first `try_flash_attn_decode_usm_f32` call
/// (which only runs during decode).
///
/// Returns `true` on success or when a matching context already
/// exists; `false` when SYCL is unavailable, USM is opted out via
/// env, or the allocation fails. Callers MUST tolerate `false` —
/// the engine simply continues on the CPU path.
///
/// The `d` / `d_ff` knobs on `UsmAttnConfig` are left at zero
/// here; the rmsnorm / silu / matvec hooks each lazy-grow their
/// own scratch slots on first use, so we don't need to pre-size
/// them.
pub fn prepare_usm_context(
    n_layers: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
) -> bool {
    if !usm_attn_enabled() {
        tracing::info!("prepare_usm_context skipped: usm_attn_enabled() = false");
        return false;
    }
    let cfg = UsmAttnConfig {
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        d: 0,
        d_ff: 0,
    };
    let result = USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().map_or(false, |ctx| ctx.cfg == cfg) {
            return true;
        }
        *slot = UsmAttnContext::try_new(cfg);
        slot.is_some()
    });
    if result {
        // The f16 K/V mirrors come on first need (`ensure_kv_mirrors`; never where the
        // model's own slabs are the unified K/V).
        tracing::info!(
            unified_kv = sycl_unified_kv(),
            "USM attention context built (K/V mirrors on first need)"
        );
    } else {
        tracing::warn!("prepare_usm_context failed: USM allocator returned Err — engine will run on CPU/host-pointer SYCL path");
    }
    result
}

/// Global epoch for the host KV caches' identity. Bumped by
/// `KvCache::reset` / `KvCache::restore_prefix` (any wholesale
/// change of what the host KV holds). Every thread-local USM
/// attention mirror records the epoch it was valid under; on the
/// next dispatch with a stale epoch the mirror's `kv_valid_len`
/// drops to zero and rows re-validate contiguously from position 0.
/// This is what makes the thread-local mirror safe when requests
/// hop worker threads or when a prefix restore skips prefill: the
/// mirror can never present another sequence's rows as current.
static USM_KV_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Announce that the host KV caches' content identity changed
/// (reset, or restore from a prefix snapshot). Called by the KV
/// cache itself so every engine path is covered without per-site
/// wiring. Cheap: one relaxed atomic increment.
pub fn usm_attn_kv_epoch_bump() {
    USM_KV_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Rebuild the device K/V mirrors from the host cache before every whole-step
/// decode token (see [`set_kv_mirror_rebuild_probe`]).
static KV_MIRROR_REBUILD_PROBE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// While on, every whole-step decode token first rebuilds the device K/V mirrors
/// from the HOST cache. The device paths never read the host cache in an
/// uninterrupted sequence, so a host K/V type that stores less than the mirror
/// holds (packed 8-/4-bit rows) looks lossless there; what it costs shows only when
/// the mirror is rebuilt from it — a restored prefix, another model's turn — and
/// that can happen after any token. The tuner turns this on for the run it grades
/// a K/V type on, so every row the GPU attends over (prompt and generated) has been
/// through the candidate's storage: the worst case a server can reach.
pub fn set_kv_mirror_rebuild_probe(on: bool) {
    KV_MIRROR_REBUILD_PROBE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Pending truncation of each CUDA device's KV mirrors' valid length (`usize::MAX` =
/// none), one slot per device: under a pipeline split every GPU's cache holds the mirrors
/// of its own layers, and a single slot was taken by whichever synced first — the other
/// GPU kept rows past a rewind and attended over them.
static CUDA_KV_TRUNC: [std::sync::atomic::AtomicUsize; CUDA_KV_TRUNC_DEVICES] =
    [const { std::sync::atomic::AtomicUsize::new(usize::MAX) }; CUDA_KV_TRUNC_DEVICES];
const CUDA_KV_TRUNC_DEVICES: usize = 16;

/// Announce that the host KV cache kept only its first `len` positions of the live sequence
/// (prefix reuse / rewind). The CUDA device mirrors drop their valid length to `len` at the
/// next device attention block, so rows past it are re-seeded or rewritten, never trusted.
pub fn attn_kv_mirror_truncate(len: usize) {
    for t in &CUDA_KV_TRUNC {
        t.fetch_min(len, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Bind the CUDA device KV mirrors to the host KV's current identity before a device
/// attention block: the same epoch the USM mirrors use (bumped by `KvCache::reset` /
/// `restore_prefix`) plus any pending truncation. See `CudaMatvecCache::sync_attn_kv`.
/// Every caller follows it with `bind_attn_kv` for the layer(s) it runs, which ties the
/// mirror to the specific host slab (another loaded model has its own).
fn cuda_sync_attn_kv(g: &mut ck::CudaMatvecCache) {
    let epoch = USM_KV_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
    let slot = (g.device() as usize).min(CUDA_KV_TRUNC_DEVICES - 1);
    let cap = CUDA_KV_TRUNC[slot].swap(usize::MAX, std::sync::atomic::Ordering::Relaxed);
    g.sync_attn_kv(epoch, (cap != usize::MAX).then_some(cap));
}

/// After this many consecutive SYCL kernel failures, the per-thread
/// `SYCL_HEALTHY` flag flips to `false` and we stop trying SYCL for
/// the rest of this thread's lifetime. 8 is small enough that we
/// don't waste minutes on a broken driver, large enough to absorb
/// transient hiccups (one or two failed allocations during JIT warm-up).
const SYCL_FAIL_BUDGET: u32 = 8;

/// Per-thread circuit breaker. Returns `true` while SYCL is healthy
/// on this thread; `false` once it's been disabled by repeated
/// failures. Cheap atomic-load on the fast path.
pub fn sycl_healthy() -> bool {
    SYCL_HEALTHY.with(|h| h.get())
}

/// Record a SYCL kernel success on this thread. Resets the
/// consecutive-failure counter. Cheap; the engine hooks call this
/// after every successful kernel dispatch.
pub fn note_sycl_success() {
    SYCL_FAIL_COUNT.with(|c| c.set(0));
}

/// Record a SYCL kernel failure on this thread. Bumps the failure
/// counter; if it crosses [`SYCL_FAIL_BUDGET`] the breaker trips
/// and subsequent `sycl_healthy()` calls return `false`. Logs once
/// at warn level when the trip happens so the user sees a single
/// signal that "SYCL gave up — running on CPU" rather than an
/// undifferentiated stream of swallowed exceptions.
pub fn note_sycl_failure() {
    let tripped = SYCL_FAIL_COUNT.with(|c| {
        let n = c.get() + 1;
        c.set(n);
        n >= SYCL_FAIL_BUDGET
    });
    if tripped && SYCL_HEALTHY.with(|h| h.replace(false)) {
        tracing::warn!(
            failures = SYCL_FAIL_BUDGET,
            "SYCL dispatch produced repeated FFI failures on this thread \
             (e.g. `std::bad_alloc` from the runtime). Disabling SYCL on \
             this worker for the rest of its lifetime; falling back to \
             CPU. Restart the GUI to retry."
        );
    }
}

/// Whether the USM-resident attention / matvec hooks should route
/// to the SYCL kernels. On a real-SYCL build with a visible device,
/// this defaults to **enabled** — callers can opt out with
/// `RUSTLLAMA_USM_ATTN=0` (or `false`) for A/B testing against the
/// host-pointer SYCL path or pure CPU.
///
/// Mock builds and hosts with no SYCL device visible silently
/// return `false` (the underlying `device_count()` query returns
/// `Err(Unavailable)` or `Ok(0)`).
fn usm_attn_enabled() -> bool {
    if !sycl_healthy() {
        return false;
    }
    // Cache BOTH the env read and the device probe. This function is
    // consulted up to three times per matvec dispatch (~1300-2500
    // times per decoded token on a 41-layer MoE); the previous
    // uncached `std::env::var` here took the process-wide env lock
    // and allocated on every call — the single largest constant
    // overhead in the decode loop. A/B lever: set RUSTLLAMA_USM_ATTN
    // before the first forward; cached per process like every other
    // gate in this file.
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if let Ok(v) = std::env::var("RUSTLLAMA_USM_ATTN") {
            // Explicit setting wins either way — `=1` forces GPU
            // dispatch even on backends the auto-gate refuses.
            return !(v == "0" || v.eq_ignore_ascii_case("false"));
        }
        if !sk::device_count().ok().map(|n| n > 0).unwrap_or(false) {
            return false;
        }
        // Auto mode: GPU dispatch only when the SYCL runtime landed
        // on Level Zero. On the OpenCL fallback (Intel Compute
        // Runtime / ze_loader missing) the kernel suite is NOT
        // numerically trustworthy: on Iris Xe/OpenCL, 2026-09-06,
        // the flash-attention chain and the fused gate_up kernels
        // both produced garbage logits (mixed-script token soup at
        // greedy) while the same model was byte-exact correct on
        // CPU. Under memory pressure the same backend instead threw
        // UR OUT_OF_RESOURCES on every launch — so it was never
        // actually computing in earlier "working" GPU runs. CPU is
        // both correct and, in practice, what this backend silently
        // degraded to anyway.
        let backend = sk::current_backend_name(0);
        let ok = backend == Some("level_zero");
        if !ok {
            tracing::warn!(
                backend = backend.unwrap_or("none"),
                "USM GPU dispatch auto-disabled: SYCL backend is not \
                 Level Zero, and the OpenCL fallback computes wrong \
                 results for parts of the kernel suite on validated \
                 hardware. Running CPU kernels instead. Force GPU with \
                 RUSTLLAMA_USM_ATTN=1, or install the Intel Compute \
                 Runtime / Level Zero loader (ze_loader.dll) for the \
                 validated fast path."
            );
        }
        ok
    })
}

/// Cached flash-attention tier opt-outs (`RUSTLLAMA_FA_V3` /
/// `RUSTLLAMA_FA_V2`, default on). These are consulted on every
/// flash-attention dispatch — the previous per-call `env_on`
/// closures took the env lock twice per attention call. A/B levers:
/// set before the first forward.
// P19 (bench): optional per-process override of the FA-v2 / FA-v3 enable so the
// criterion-free `tune --flash-bench` can force a single FA generation and time
// it in-process (the env defaults are OnceLock-latched, so they can't be toggled
// after first read). Tri-state: 0 = unset → env default (BYTE-IDENTICAL to the
// pre-P19 behavior), 1 = forced on, 2 = forced off. Default 0, so nothing changes
// unless the bench installs an override via [`set_fa_v3`] / [`set_fa_v2`].
static FA_V3_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static FA_V2_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn fa_v3_env_default() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("RUSTLLAMA_FA_V3")
            .map(|v| {
                !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
            })
            .unwrap_or(true)
    })
}

fn fa_v2_env_default() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("RUSTLLAMA_FA_V2")
            .map(|v| {
                !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
            })
            .unwrap_or(true)
    })
}

fn fa_v3_enabled() -> bool {
    match FA_V3_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => fa_v3_env_default(),
    }
}

fn fa_v2_enabled() -> bool {
    match FA_V2_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => fa_v2_env_default(),
    }
}

/// P19 (bench): install/clear the FA-v3 enable override. `None` restores the env
/// default (byte-identical). Used only by `tune --flash-bench` to time each FA
/// generation in one process; production paths never call it.
pub fn set_fa_v3(on: Option<bool>) {
    FA_V3_OVERRIDE.store(
        match on {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// P19 (bench): install/clear the FA-v2 enable override. See [`set_fa_v3`].
pub fn set_fa_v2(on: Option<bool>) {
    FA_V2_OVERRIDE.store(
        match on {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Try to run F32 KV flash-attention decode on the USM-resident
/// kernel. Returns `true` if the GPU produced an output (written
/// to `out`); `false` for any reason — env var off, SYCL
/// unavailable, alloc failure, shape mismatch. The caller falls
/// back to the existing CPU path on `false`.
///
/// Inputs / outputs are f32 (matching the engine's native dtype);
/// the function performs the f32↔f16 conversion at the USM
/// boundary. Same f16-storage-precision tolerance as the existing
/// host-pointer SYCL kernels.
///
/// `k_row` and `v_row` are the NEW K and V rows for the current
/// position (the engine wrote them to its own scratch but the
/// USM cache is the source of truth on the SYCL path). This
/// function writes them to USM at position `pos` of layer
/// `layer_idx`, then runs the kernel against the cached history
/// at `[0, pos + 1)`.
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_decode_usm_f32(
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
    // (0=off). Threaded into the flash-decode kernels so a Mistral-SWA /
    // Gemma2 layer runs on the GPU bit-exact to the CPU capped+windowed path.
    window: u32,
    softcap: f32,
) -> bool {
    if !usm_attn_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    let cfg = UsmAttnConfig {
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        // `d` / `d_ff` are zero from this attention-only entry —
        // the rmsnorm / silu dispatchers populate them lazily via
        // their own `with_context` setup when first called. The
        // attention path doesn't need either.
        d: 0,
        d_ff: 0,
    };
    let q_len = (n_heads as usize) * (head_dim as usize);
    let kv_row_len = (n_kv_heads as usize) * (head_dim as usize);
    if q.len() != q_len
        || k_row.len() != kv_row_len
        || v_row.len() != kv_row_len
        || out.len() != q_len
        || layer_idx >= n_layers as usize
        || pos >= max_ctx
    {
        return false;
    }
    let kv_len = (pos + 1) as u32;
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        // Rebuild the context on first use or config change.
        let needs_rebuild = match slot.as_ref() {
            Some(ctx) => ctx.cfg != cfg,
            None => true,
        };
        if needs_rebuild {
            *slot = UsmAttnContext::try_new(cfg);
            if slot.is_none() {
                // Couldn't allocate (mock mode / no device / OOM).
                return false;
            }
        }
        let ctx = slot.as_mut().expect("usm ctx just built");

        // KV-mirror validity gate: attention below reads rows
        // 0..=pos from THIS thread's USM cache, but this call only
        // writes the row at `pos`. If the earlier rows were never
        // written here (prefill ran on another thread or through
        // the host-slab batched path, or a prefix snapshot was
        // restored into host KV without a replay), the kernel
        // would attend over zeros / another request's stale rows —
        // the model answers a phantom prompt. Decline instead; the
        // caller's CPU attention over host KV is always correct.
        // See `kv_valid_len` / `USM_KV_EPOCH`.
        let epoch = USM_KV_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if ctx.kv_epoch != epoch {
            for v in ctx.kv_valid_len.iter_mut() {
                *v = 0;
            }
            ctx.kv_epoch = epoch;
        }
        let valid = ctx.kv_valid_len[layer_idx];
        if pos > valid {
            log_usm_kv_gap_once(layer_idx, pos, valid);
            return false;
        }
        if !ctx.ensure_kv_mirrors() {
            return false;
        }

        // Write new K/V rows into the USM cache at this position.
        // USM-shared pages — host writes are page-mapped so no
        // memcpy beyond the slice-write itself.
        let k_cache = &mut ctx.k_caches[layer_idx];
        let v_cache = &mut ctx.v_caches[layer_idx];
        let pos_us = pos as usize;
        for h in 0..n_kv_heads as usize {
            let dst_off = (h * max_ctx as usize + pos_us) * head_dim as usize;
            let src_off = h * head_dim as usize;
            for d in 0..head_dim as usize {
                k_cache.as_mut_slice()[dst_off + d] =
                    half::f16::from_f32(k_row[src_off + d]).to_bits();
                v_cache.as_mut_slice()[dst_off + d] =
                    half::f16::from_f32(v_row[src_off + d]).to_bits();
            }
        }
        // Contiguous append extends the valid range; an in-place
        // overwrite (pos < valid, e.g. a new request re-prefilling
        // from position 0 after `usm_attn_kv_invalidate`) keeps it.
        if pos == valid {
            ctx.kv_valid_len[layer_idx] = pos + 1;
        }

        // Write Q into USM scratch.
        let q_scratch = ctx.q_scratch.as_mut().expect("q scratch");
        for (i, dst) in q_scratch.as_mut_slice().iter_mut().enumerate() {
            *dst = half::f16::from_f32(q[i]).to_bits();
        }

        // Run the kernel. Borrows: ctx.stream is shared; the four
        // SyclSharedBuffer values all hold &stream. Safe because
        // the kernel `.wait()`s before returning so no overlap
        // between host slice access and device kernel reads.
        let stream = &ctx.stream;
        let q_buf = ctx.q_scratch.as_ref().expect("q scratch");
        let k_buf = &ctx.k_caches[layer_idx];
        let v_buf = &ctx.v_caches[layer_idx];
        let out_buf_ptr =
            ctx.out_scratch.as_mut().expect("out scratch") as *mut sk::SyclSharedBuffer<u16>;
        // SAFETY: `out_buf_ptr` is taken via raw pointer to avoid
        // a borrow-checker conflict with the other shared
        // borrows of ctx; it points to a live field of the ctx
        // which outlives this call.
        let out_buf: &mut sk::SyclSharedBuffer<u16> = unsafe { &mut *out_buf_ptr };
        // P19 (DONE — was the H11 Tier-H follow-up): adaptive flash-attn V3 KV
        // tile sizing. The V3 kernel now takes an explicit `tile_size` param
        // (16/32/64, or 0 ⇒ its built-in env+kv_len heuristic). `tune
        // --flash-v3-kv-tile` sweeps the candidates at a short + a long context
        // and banks a winner PER kv_len BUCKET into
        // `TuningResult::flash_v3_kv_tile_by_bucket`; the engine-load path feeds
        // those to `set_flash_v3_kv_tiles`, and `fa_v3_tile_for(kv_len)` (below)
        // returns the bucket's winner (0 when untuned → byte-identical).
        //
        // FlashAttention dispatch chain: v3 → v2 → v1.
        //   - v3 (SLM K/V tiling + sub-group cooperation): default for
        //     shape-compatible head_dim. Best memory-access pattern.
        //   - v2 (sub-group cooperation, no SLM): fallback when v3 fails
        //     (driver regression, SLM alloc, etc.).
        //   - v1 (per-WI scalar): universal fallback. Always shape-compat.
        //
        // Env vars (default both on):
        //   RUSTLLAMA_FA_V3=0  → skip v3, start at v2
        //   RUSTLLAMA_FA_V2=0  → skip v2 in the chain too (forces v1)
        //
        // On shape mismatch v3/v2 return `InvalidShape` and we
        // transparently fall through to the next tier regardless of
        // the env vars.
        let want_v3 = fa_v3_enabled();
        let want_v2 = fa_v2_enabled();
        // P19: pass the per-kv_len-bucket tuned KV_TILE (0 ⇒ the kernel's
        // built-in env+heuristic, byte-identical pre-P19).
        let v3_tile = fa_v3_tile_for(kv_len);
        let v3_ok = want_v3
            && sk::flash_attn_decode_v3_usm(
                stream, q_buf, k_buf, v_buf, out_buf, n_heads, n_kv_heads, head_dim, max_ctx,
                kv_len, window, softcap, v3_tile,
            )
            .is_ok();
        let v2_ok = !v3_ok
            && want_v2
            && sk::flash_attn_decode_v2_usm(
                stream, q_buf, k_buf, v_buf, out_buf, n_heads, n_kv_heads, head_dim, max_ctx,
                kv_len, window, softcap,
            )
            .is_ok();
        if !v3_ok && !v2_ok {
            if sk::flash_attn_decode_usm(
                stream, q_buf, k_buf, v_buf, out_buf, n_heads, n_kv_heads, head_dim, max_ctx,
                kv_len, window, softcap,
            )
            .is_err()
            {
                return false;
            }
        }
        // Read the result back into the caller's f32 buffer.
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = half::f16::from_bits(out_buf.as_slice()[i]).to_f32();
        }
        true
    })
}

// ------------------------------------------------------------------
// Quantized-KV flash-attention decode (USM-resident)
// ------------------------------------------------------------------
//
// These mirror `try_flash_attn_decode_usm_f32` EXACTLY — same env +
// placement gate, same per-thread `UsmAttnContext`, same
// epoch/valid-len staleness gate, same "write the new row into the
// USM mirror at `pos`, run the kernel over `[0, pos+1)`, read `out`
// back" shape — with two differences:
//   1. The mirror holds format-specific PACKED bytes (+ per-row f32
//      scales for Q8_0 / TurboQuant) instead of f16, produced by the
//      SAME CPU quantizers the engine's host slab uses. That keeps
//      the mirror byte-identical to the host slab, so the GPU result
//      equals the CPU flash-decode result to the fp-reduction
//      tolerance the F32 path already tolerates.
//   2. Validity is tracked on `kv_valid_len_q` / `kv_epoch_q`, which
//      are disjoint from the f16 path's `kv_valid_len` / `kv_epoch`.
//      The quant path never writes the f16 mirror and vice-versa, so
//      the two can't corrupt each other's staleness gate.
//
// PREFILL (batched) is wired separately below in
// `try_flash_attn_prefill_usm_quant` / `try_flash_attn_prefill_cuda_quant`
// and their `try_flash_attn_prefill_gpu_*` combinators — same packed
// formats, but the whole-slab re-upload residency model rather than this
// decode path's per-row incremental mirror.

/// Which quantized KV format a decode call targets. Carries the
/// TurboQuant bit-width inline (the only format with a runtime
/// parameter). `Copy` so it threads through the helper cheaply.
#[derive(Clone, Copy)]
enum QuantKv {
    Q4_0,
    Q8_0,
    Nvfp4,
    Tq { bits: u8 },
    Mxfp4,
    Mxfp6,
    Mxfp8,
}

impl QuantKv {
    /// Packed bytes per KV row for this format — must match the
    /// engine host slab's `bytes_per_row` exactly.
    fn bytes_per_row(self, head_dim: usize) -> usize {
        use rustllama_kernels_cpu::{mxfp, nvfp4, q4_0_kv, turboquant};
        match self {
            QuantKv::Q4_0 => (head_dim / q4_0_kv::Q4_0_BLOCK_ELEMS) * q4_0_kv::Q4_0_BLOCK_BYTES,
            // Q8_0 KV is stored as a raw i8 slab (1 byte / element),
            // NOT ggml 34B/32 blocks — matching the CPU Q8_0 kernel.
            QuantKv::Q8_0 => head_dim,
            QuantKv::Nvfp4 => (head_dim / nvfp4::NVFP4_BLOCK_ELEMS) * nvfp4::NVFP4_BLOCK_BYTES,
            QuantKv::Tq { bits } => turboquant::bytes_per_block(head_dim, bits),
            QuantKv::Mxfp4 => (head_dim / mxfp::MXFP4_BLOCK_ELEMS) * mxfp::MXFP4_BLOCK_BYTES,
            QuantKv::Mxfp6 => (head_dim / mxfp::MXFP6_BLOCK_ELEMS) * mxfp::MXFP6_BLOCK_BYTES,
            QuantKv::Mxfp8 => (head_dim / mxfp::MXFP8_BLOCK_ELEMS) * mxfp::MXFP8_BLOCK_BYTES,
        }
    }

    /// Whether the format keeps per-row scales in a side buffer.
    fn has_scales(self) -> bool {
        matches!(self, QuantKv::Q8_0 | QuantKv::Tq { .. })
    }
}

/// Ensure `slot` holds a `u8` USM buffer of EXACTLY `len` bytes on
/// `stream`. Reallocates on a size mismatch (packed mirrors are sized
/// to the full `n_kv_heads * max_ctx * bytes_per_row` slab, so exact
/// sizing — not grow-only — keeps the layout the kernel expects).
/// Returns false on alloc failure so the caller can fall back to CPU.
fn ensure_u8_exact(
    stream: &sk::SyclStream,
    slot: &mut Option<sk::SyclSharedBuffer<'static, u8>>,
    len: usize,
) -> bool {
    if slot.as_ref().map_or(false, |b| b.len() == len) {
        return true;
    }
    // Free the mismatched buffer before allocating its replacement so
    // peak USM doesn't double.
    *slot = None;
    match sk::SyclSharedBuffer::<u8>::alloc(stream, len) {
        Ok(buf) => {
            // SAFETY: same '_-to-'static transmute the other scratch
            // uses — the UsmAttnContext Drop frees these before the
            // stream goes.
            *slot = Some(unsafe {
                std::mem::transmute::<sk::SyclSharedBuffer<'_, u8>, sk::SyclSharedBuffer<'static, u8>>(
                    buf,
                )
            });
            true
        }
        Err(_) => false,
    }
}

/// Shared body for every quantized-KV decode helper. See the module
/// comment above for the design. Returns `true` iff the GPU produced
/// the attention output (written to `out`); `false` for any gate /
/// shape / alloc / kernel failure, on which the caller runs its
/// existing CPU attention over the host slab.
///
/// `k_row` / `v_row` are the NEW (post-RoPE, post-whiten, post-bias)
/// f32 K/V rows for `pos`, length `n_kv_heads * head_dim`. They are
/// quantized here into the per-layer USM mirror with the SAME CPU
/// quantizer the engine used for the host slab, so the two stay
/// byte-identical.
#[allow(clippy::too_many_arguments)]
fn try_flash_attn_decode_usm_quant(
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
    if !usm_attn_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    let cfg = UsmAttnConfig {
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        // Attention-only entry (same as the F32 helper) — the
        // rmsnorm / silu dispatchers set `d` / `d_ff` lazily.
        d: 0,
        d_ff: 0,
    };
    let hd = head_dim as usize;
    let n_kv = n_kv_heads as usize;
    let mc = max_ctx as usize;
    let posu = pos as usize;
    let q_len = (n_heads as usize) * hd;
    let kv_row_len = n_kv * hd;
    // Shape gate. Same divisibility rules as the F32 kernel; decline
    // (→ CPU) on any mismatch rather than risk a kernel-side assert.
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
    // Per-format block constraint (matches each CPU quantizer's /
    // kernel's own asserts — we decline instead of panicking).
    //
    // D3: `head_dim <= 256` is a HARD cap for every quant format. The
    // `rsl_flash_attn_decode_<fmt>_usm` kernels size their per-head on-chip
    // scratch for `head_dim <= 256`; above that they `return;` without writing
    // `out_scratch_f32` (see `rsl_kernels.cpp`). This helper would then read
    // that stale scratch and report success, so a head_dim-512 model (some
    // large MoE / future arch) would silently serve garbage. Capping here makes
    // the helper decline so the caller uses the CPU reference instead. F3 makes
    // the kernels return a nonzero status as a second line of defense.
    let ok_shape = hd <= 256
        && match fmt {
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
    let mirror_len = n_kv * mc * bytes_per_row;
    let scales_len = n_kv * mc;
    let kv_len = pos + 1;
    let has_scales = fmt.has_scales();

    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        // Rebuild the context on first use or config change — same as
        // the F32 helper.
        let needs_rebuild = match slot.as_ref() {
            Some(ctx) => ctx.cfg != cfg,
            None => true,
        };
        if needs_rebuild {
            *slot = UsmAttnContext::try_new(cfg);
            if slot.is_none() {
                return false;
            }
        }
        let ctx = slot.as_mut().expect("usm ctx just built");

        // Quant-mirror staleness gate (independent of the f16 path).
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

        // A format change for this layer (never in practice) invalidates
        // the mirror + its valid range.
        if ctx.q_bytes_per_row[layer_idx] as usize != bytes_per_row {
            ctx.q_k_packed[layer_idx] = None;
            ctx.q_v_packed[layer_idx] = None;
            ctx.q_k_scales[layer_idx] = None;
            ctx.q_v_scales[layer_idx] = None;
            ctx.kv_valid_len_q[layer_idx] = 0;
            ctx.q_bytes_per_row[layer_idx] = bytes_per_row as u32;
        }

        // Lazily allocate this layer's mirror (+ scales) and the shared
        // f32 q / out scratch. Any failure → CPU.
        if !ensure_u8_exact(&ctx.stream, &mut ctx.q_k_packed[layer_idx], mirror_len)
            || !ensure_u8_exact(&ctx.stream, &mut ctx.q_v_packed[layer_idx], mirror_len)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.q_scratch_f32, q_len)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.out_scratch_f32, q_len)
        {
            return false;
        }
        if has_scales
            && (!ensure_scratch_f32(&ctx.stream, &mut ctx.q_k_scales[layer_idx], scales_len)
                || !ensure_scratch_f32(&ctx.stream, &mut ctx.q_v_scales[layer_idx], scales_len))
        {
            return false;
        }

        // Quantize the new K/V rows into the USM mirror at `pos`, using
        // the SAME quantizers the engine's host slab uses (byte-identical
        // mirror ⇒ GPU output == CPU output within fp-reduction order).
        // Disjoint struct-field borrows (packed vs scales are separate
        // Vecs) let K's packed + scale buffers be written together.
        match fmt {
            QuantKv::Q4_0 => {
                use rustllama_kernels_cpu::q4_0_kv;
                {
                    let kb = ctx.q_k_packed[layer_idx]
                        .as_mut()
                        .expect("k mirror")
                        .as_mut_slice();
                    for h in 0..n_kv {
                        let p = (h * mc + posu) * bytes_per_row;
                        q4_0_kv::quantize_row(
                            &k_row[h * hd..(h + 1) * hd],
                            &mut kb[p..p + bytes_per_row],
                        );
                    }
                }
                {
                    let vb = ctx.q_v_packed[layer_idx]
                        .as_mut()
                        .expect("v mirror")
                        .as_mut_slice();
                    for h in 0..n_kv {
                        let p = (h * mc + posu) * bytes_per_row;
                        q4_0_kv::quantize_row(
                            &v_row[h * hd..(h + 1) * hd],
                            &mut vb[p..p + bytes_per_row],
                        );
                    }
                }
            }
            QuantKv::Q8_0 => {
                {
                    let kb = ctx.q_k_packed[layer_idx]
                        .as_mut()
                        .expect("k mirror")
                        .as_mut_slice();
                    // The mirror stores i8; reinterpret the USM bytes as
                    // i8 for the quantizer (identical bit layout — the
                    // kernel reads them back as i8 internally).
                    let kb_i8: &mut [i8] = unsafe {
                        std::slice::from_raw_parts_mut(kb.as_mut_ptr() as *mut i8, kb.len())
                    };
                    let ks = ctx.q_k_scales[layer_idx]
                        .as_mut()
                        .expect("k scales")
                        .as_mut_slice();
                    for h in 0..n_kv {
                        let row_idx = h * mc + posu;
                        let dst = row_idx * hd;
                        ks[row_idx] = crate::llama_arch::quantize_row_q8_0(
                            &k_row[h * hd..(h + 1) * hd],
                            &mut kb_i8[dst..dst + hd],
                        );
                    }
                }
                {
                    let vb = ctx.q_v_packed[layer_idx]
                        .as_mut()
                        .expect("v mirror")
                        .as_mut_slice();
                    let vb_i8: &mut [i8] = unsafe {
                        std::slice::from_raw_parts_mut(vb.as_mut_ptr() as *mut i8, vb.len())
                    };
                    let vs = ctx.q_v_scales[layer_idx]
                        .as_mut()
                        .expect("v scales")
                        .as_mut_slice();
                    for h in 0..n_kv {
                        let row_idx = h * mc + posu;
                        let dst = row_idx * hd;
                        vs[row_idx] = crate::llama_arch::quantize_row_q8_0(
                            &v_row[h * hd..(h + 1) * hd],
                            &mut vb_i8[dst..dst + hd],
                        );
                    }
                }
            }
            QuantKv::Nvfp4 => {
                use rustllama_kernels_cpu::nvfp4;
                let blocks_per_row = hd / nvfp4::NVFP4_BLOCK_ELEMS;
                {
                    let kb = ctx.q_k_packed[layer_idx]
                        .as_mut()
                        .expect("k mirror")
                        .as_mut_slice();
                    for h in 0..n_kv {
                        let p = (h * mc + posu) * bytes_per_row;
                        for b in 0..blocks_per_row {
                            let elem_off = h * hd + b * nvfp4::NVFP4_BLOCK_ELEMS;
                            let blk_dst = p + b * nvfp4::NVFP4_BLOCK_BYTES;
                            nvfp4::quantize_block(
                                &k_row[elem_off..elem_off + nvfp4::NVFP4_BLOCK_ELEMS],
                                &mut kb[blk_dst..blk_dst + nvfp4::NVFP4_BLOCK_BYTES],
                            );
                        }
                    }
                }
                {
                    let vb = ctx.q_v_packed[layer_idx]
                        .as_mut()
                        .expect("v mirror")
                        .as_mut_slice();
                    for h in 0..n_kv {
                        let p = (h * mc + posu) * bytes_per_row;
                        for b in 0..blocks_per_row {
                            let elem_off = h * hd + b * nvfp4::NVFP4_BLOCK_ELEMS;
                            let blk_dst = p + b * nvfp4::NVFP4_BLOCK_BYTES;
                            nvfp4::quantize_block(
                                &v_row[elem_off..elem_off + nvfp4::NVFP4_BLOCK_ELEMS],
                                &mut vb[blk_dst..blk_dst + nvfp4::NVFP4_BLOCK_BYTES],
                            );
                        }
                    }
                }
            }
            QuantKv::Tq { bits } => {
                use rustllama_kernels_cpu::turboquant;
                // quantize_row does an in-place WHT, so copy each row
                // into scratch first (matches the engine host path).
                let mut tq_row = vec![0f32; hd];
                {
                    let kb = ctx.q_k_packed[layer_idx]
                        .as_mut()
                        .expect("k mirror")
                        .as_mut_slice();
                    let ks = ctx.q_k_scales[layer_idx]
                        .as_mut()
                        .expect("k scales")
                        .as_mut_slice();
                    for h in 0..n_kv {
                        let row_idx = h * mc + posu;
                        let p = row_idx * bytes_per_row;
                        tq_row.copy_from_slice(&k_row[h * hd..(h + 1) * hd]);
                        ks[row_idx] = turboquant::quantize_row(
                            &mut tq_row,
                            bits,
                            &mut kb[p..p + bytes_per_row],
                        );
                    }
                }
                {
                    let vb = ctx.q_v_packed[layer_idx]
                        .as_mut()
                        .expect("v mirror")
                        .as_mut_slice();
                    let vs = ctx.q_v_scales[layer_idx]
                        .as_mut()
                        .expect("v scales")
                        .as_mut_slice();
                    for h in 0..n_kv {
                        let row_idx = h * mc + posu;
                        let p = row_idx * bytes_per_row;
                        tq_row.copy_from_slice(&v_row[h * hd..(h + 1) * hd]);
                        vs[row_idx] = turboquant::quantize_row(
                            &mut tq_row,
                            bits,
                            &mut vb[p..p + bytes_per_row],
                        );
                    }
                }
            }
            QuantKv::Mxfp4 | QuantKv::Mxfp6 | QuantKv::Mxfp8 => {
                use rustllama_kernels_cpu::{mxfp, mxfp_kv};
                // Per-format block bytes + block quantizer; the (head,
                // block) row loop is shared. Scale is embedded per block,
                // so there is no side scales buffer (like NVFP4).
                let (blk_bytes, qfn): (usize, fn(&[f32], &mut [u8])) = match fmt {
                    QuantKv::Mxfp4 => (mxfp::MXFP4_BLOCK_BYTES, mxfp_kv::quantize_block_mxfp4),
                    QuantKv::Mxfp6 => (mxfp::MXFP6_BLOCK_BYTES, mxfp_kv::quantize_block_mxfp6),
                    _ => (mxfp::MXFP8_BLOCK_BYTES, mxfp_kv::quantize_block_mxfp8),
                };
                let blocks_per_row = hd / 32;
                {
                    let kb = ctx.q_k_packed[layer_idx]
                        .as_mut()
                        .expect("k mirror")
                        .as_mut_slice();
                    for h in 0..n_kv {
                        let p = (h * mc + posu) * bytes_per_row;
                        for b in 0..blocks_per_row {
                            let eo = h * hd + b * 32;
                            let bd = p + b * blk_bytes;
                            qfn(&k_row[eo..eo + 32], &mut kb[bd..bd + blk_bytes]);
                        }
                    }
                }
                {
                    let vb = ctx.q_v_packed[layer_idx]
                        .as_mut()
                        .expect("v mirror")
                        .as_mut_slice();
                    for h in 0..n_kv {
                        let p = (h * mc + posu) * bytes_per_row;
                        for b in 0..blocks_per_row {
                            let eo = h * hd + b * 32;
                            let bd = p + b * blk_bytes;
                            qfn(&v_row[eo..eo + 32], &mut vb[bd..bd + blk_bytes]);
                        }
                    }
                }
            }
        }

        // A contiguous append extends the valid range; an in-place
        // overwrite (pos < valid) leaves it. Same rule as the F32 path.
        if pos == valid {
            ctx.kv_valid_len_q[layer_idx] = pos + 1;
        }

        // Write Q into the f32 q-scratch.
        {
            let qs = ctx
                .q_scratch_f32
                .as_mut()
                .expect("q scratch")
                .as_mut_slice();
            qs[..q_len].copy_from_slice(q);
        }

        // Run the kernel via the raw FFI entries — the same raw-pointer
        // dance the rmsnorm helper uses to avoid simultaneous &mut
        // borrows across struct fields. All pointers reference live USM
        // on `stream`; the kernel `.wait()`s before returning, so the
        // read-back below doesn't race the device.
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let q_ptr = ctx.q_scratch_f32.as_ref().unwrap().as_ptr();
        let k_ptr = ctx.q_k_packed[layer_idx].as_ref().unwrap().as_ptr();
        let v_ptr = ctx.q_v_packed[layer_idx].as_ref().unwrap().as_ptr();
        let out_ptr = ctx.out_scratch_f32.as_mut().unwrap().as_mut_ptr();
        let (ks_ptr, vs_ptr) = if has_scales {
            (
                ctx.q_k_scales[layer_idx].as_ref().unwrap().as_ptr(),
                ctx.q_v_scales[layer_idx].as_ref().unwrap().as_ptr(),
            )
        } else {
            (std::ptr::null::<f32>(), std::ptr::null::<f32>())
        };
        let ok = unsafe {
            match fmt {
                QuantKv::Q4_0 => sk::flash_attn_decode_q4_0_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len,
                    window,
                    softcap,
                ),
                QuantKv::Q8_0 => sk::flash_attn_decode_q8_0_usm_raw(
                    &*stream_raw,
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
                    kv_len,
                    window,
                    softcap,
                ),
                QuantKv::Nvfp4 => sk::flash_attn_decode_nvfp4_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len,
                    window,
                    softcap,
                ),
                QuantKv::Tq { bits } => sk::flash_attn_decode_tq_usm_raw(
                    &*stream_raw,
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
                    kv_len,
                    window,
                    softcap,
                ),
                QuantKv::Mxfp4 => sk::flash_attn_decode_mxfp4_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len,
                    window,
                    softcap,
                ),
                QuantKv::Mxfp6 => sk::flash_attn_decode_mxfp6_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len,
                    window,
                    softcap,
                ),
                QuantKv::Mxfp8 => sk::flash_attn_decode_mxfp8_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len,
                    window,
                    softcap,
                ),
            }
        }
        .is_ok();
        if !ok {
            return false;
        }

        // Read the f32 result back into the caller's buffer.
        let out_buf = ctx.out_scratch_f32.as_ref().expect("out scratch");
        out.copy_from_slice(&out_buf.as_slice()[..q_len]);
        true
    })
}

// ==================================================================
// CUDA-resident flash-attention decode (F32 + 4 quant KV dtypes)
// ==================================================================
//
// The native-CUDA analogue of the SYCL `try_flash_attn_decode_usm_*`
// helpers above. It mirrors their DESIGN — a per-thread context that
// keeps K/V resident on the accelerator, an epoch/valid-len staleness
// gate, "write the new row, run the kernel over `[0, pos+1)`, read the
// output back" — but with the fundamental CUDA difference the matvec
// layer already lives with (see `CudaMatvecCache`): CUDA device memory
// is NOT host-accessible the way SYCL's shared USM is. The kernel reads
// device pointers, so every input has to be memcpy'd host→device and
// the result device→host.
//
// DEVICE-RESIDENT KV MIRROR (incremental, no host shadow):
//   Each layer keeps a PERSISTENT device-resident K/V mirror sized to
//   the full `[n_kv_heads, max_ctx, bytes_per_row]` slab, allocated
//   lazily on the layer's first decode step. Every step writes ONLY the
//   new row for `pos` into that mirror with an OFFSET H2D copy
//   (`CudaDeviceBuffer::copy_from_host_at`) — `bytes_per_row` at
//   `(h*max_ctx + pos)*bytes_per_row` per kv-head — then launches the
//   kernel over `[0, pos+1)` against the resident mirror. There is NO
//   per-step full-slab re-upload and NO host shadow of the KV history:
//     * F32 stages nothing — the mirror holds raw f32 identical to the
//       caller's `k_row`/`v_row`, so those rows upload straight in.
//     * The quant path quantizes the new row into a tiny reusable host
//       staging buffer (one position's worth, all kv-heads) with the
//       SAME CPU quantizers the engine's host slab uses, then offset-
//       copies that packed row (+ its per-row scale, for Q8_0 /
//       TurboQuant) into the packed mirror.
//   Cost is O(1) H2D per layer per token (a handful of per-kv-head row
//   copies) instead of the old O(context) re-upload, and the redundant
//   second host copy of the KV is gone. This is exactly the SYCL USM
//   decode's per-layer residency model; the only difference is CUDA
//   needs the explicit offset memcpy where SYCL writes the shared page
//   directly. The head-major layout (`h*max_ctx+pos`) means the kv-heads
//   of one new row are `max_ctx*bytes_per_row` apart, so each head is a
//   separate offset copy — still O(1) in the context length.
//
// The gate is fully INDEPENDENT of the SYCL context: its own thread-local
// (`CUDA_ATTN`), its own `kv_valid_len_*` / `kv_epoch_*`. The SYCL path is
// byte-for-byte unchanged; a stray call on one backend can never validate
// a row the other backend wrote.

/// The CUDA and Metal/MLX per-op attention contexts: one generic body (`dev_attn`).
mod dev_attn;
use dev_attn::MLX_ATTN;
type MlxAttnConfig = dev_attn::AttnConfig;
type MlxAttnContext = dev_attn::AttnContext<dev_attn::MlxAttn>;

/// [`dev_attn::ensure_dev`] on CUDA (the paged mirror's scratch too).
fn ensure_cuda_dev(
    slot: &mut Option<ck::CudaDeviceBuffer<'static>>,
    stream: &ck::CudaStream,
    need_bytes: usize,
) -> bool {
    dev_attn::ensure_dev::<dev_attn::CudaAttn>(slot, stream, need_bytes)
}

/// [`dev_attn::ensure_dev`] on Metal/MLX.
fn ensure_mlx_dev(
    slot: &mut Option<mk::MlxDeviceBuffer<'static>>,
    stream: &mk::MlxStream,
    need_bytes: usize,
) -> bool {
    dev_attn::ensure_dev::<dev_attn::MlxAttn>(slot, stream, need_bytes)
}

/// Ensure `buf` is a `len`-element zero-initialized `Vec<u8>`, allocating
/// fault-tolerantly (declines instead of aborting the process on OOM). A
/// size-match short-circuits WITHOUT re-zeroing — fine for the one-row
/// host STAGING buffer, whose contents are overwritten in full each decode
/// step. Returns false → caller falls back to CPU.
fn ensure_cuda_shadow_u8(buf: &mut Vec<u8>, len: usize) -> bool {
    if buf.len() == len {
        return true;
    }
    buf.clear();
    if buf.try_reserve_exact(len).is_err() {
        return false;
    }
    buf.resize(len, 0);
    true
}

/// F32 sibling of [`ensure_cuda_shadow_u8`] (used for the one-row scale
/// staging buffer).
fn ensure_cuda_shadow_f32(buf: &mut Vec<f32>, len: usize) -> bool {
    if buf.len() == len {
        return true;
    }
    buf.clear();
    if buf.try_reserve_exact(len).is_err() {
        return false;
    }
    buf.resize(len, 0.0);
    true
}

/// Quantize the NEW K/V row (`src_row`, `[n_kv, head_dim]` f32) into the
/// one-position host staging buffer, using the SAME CPU quantizers the
/// engine's host slab uses — so the staged bytes (and hence the device
/// mirror) are byte-identical to the host slab and the GPU result matches
/// the CPU reference. `stage_row` is `[n_kv, bytes_per_row]`; `stage_scales`
/// is `[n_kv]` (written only by the scale-carrying formats). Both hold ONE
/// position's worth of data (all kv-heads), packed contiguously per head so
/// the subsequent per-head offset upload can slice them cleanly.
fn cuda_quantize_row_into_stage(
    fmt: QuantKv,
    src_row: &[f32],
    stage_row: &mut [u8],
    stage_scales: &mut [f32],
    n_kv: usize,
    hd: usize,
    bytes_per_row: usize,
) {
    match fmt {
        QuantKv::Q4_0 => {
            use rustllama_kernels_cpu::q4_0_kv;
            for h in 0..n_kv {
                let p = h * bytes_per_row;
                q4_0_kv::quantize_row(
                    &src_row[h * hd..(h + 1) * hd],
                    &mut stage_row[p..p + bytes_per_row],
                );
            }
        }
        QuantKv::Q8_0 => {
            // Q8_0 KV stores a raw i8 slab (bytes_per_row == head_dim);
            // reinterpret the staging bytes as i8 for the quantizer (same
            // bit layout the kernel reads back).
            let row_i8: &mut [i8] = unsafe {
                std::slice::from_raw_parts_mut(stage_row.as_mut_ptr() as *mut i8, stage_row.len())
            };
            for h in 0..n_kv {
                let dst = h * hd;
                stage_scales[h] = crate::llama_arch::quantize_row_q8_0(
                    &src_row[h * hd..(h + 1) * hd],
                    &mut row_i8[dst..dst + hd],
                );
            }
        }
        QuantKv::Nvfp4 => {
            use rustllama_kernels_cpu::nvfp4;
            let blocks_per_row = hd / nvfp4::NVFP4_BLOCK_ELEMS;
            for h in 0..n_kv {
                let p = h * bytes_per_row;
                for b in 0..blocks_per_row {
                    let elem_off = h * hd + b * nvfp4::NVFP4_BLOCK_ELEMS;
                    let blk_dst = p + b * nvfp4::NVFP4_BLOCK_BYTES;
                    nvfp4::quantize_block(
                        &src_row[elem_off..elem_off + nvfp4::NVFP4_BLOCK_ELEMS],
                        &mut stage_row[blk_dst..blk_dst + nvfp4::NVFP4_BLOCK_BYTES],
                    );
                }
            }
        }
        QuantKv::Tq { bits } => {
            use rustllama_kernels_cpu::turboquant;
            // `quantize_row` does an in-place WHT, so copy each row into
            // scratch first (matches the engine host path + the SYCL helper).
            let mut tq_row = vec![0f32; hd];
            for h in 0..n_kv {
                let p = h * bytes_per_row;
                tq_row.copy_from_slice(&src_row[h * hd..(h + 1) * hd]);
                stage_scales[h] = turboquant::quantize_row(
                    &mut tq_row,
                    bits,
                    &mut stage_row[p..p + bytes_per_row],
                );
            }
        }
        QuantKv::Mxfp4 | QuantKv::Mxfp6 | QuantKv::Mxfp8 => {
            use rustllama_kernels_cpu::{mxfp, mxfp_kv};
            let (blk_bytes, qfn): (usize, fn(&[f32], &mut [u8])) = match fmt {
                QuantKv::Mxfp4 => (mxfp::MXFP4_BLOCK_BYTES, mxfp_kv::quantize_block_mxfp4),
                QuantKv::Mxfp6 => (mxfp::MXFP6_BLOCK_BYTES, mxfp_kv::quantize_block_mxfp6),
                _ => (mxfp::MXFP8_BLOCK_BYTES, mxfp_kv::quantize_block_mxfp8),
            };
            let blocks_per_row = hd / 32;
            for h in 0..n_kv {
                let p = h * bytes_per_row;
                for b in 0..blocks_per_row {
                    let eo = h * hd + b * 32;
                    let bd = p + b * blk_bytes;
                    qfn(&src_row[eo..eo + 32], &mut stage_row[bd..bd + blk_bytes]);
                }
            }
        }
    }
}

/// [`dev_attn::flash_attn_decode_f32`] on CUDA.
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_decode_cuda_f32(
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
    dev_attn::flash_attn_decode_f32::<dev_attn::CudaAttn>(
        q, k_row, v_row, out, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx, n_layers,
        window, softcap,
    )
}

/// Tuner-only runtime override for the `tune --dev-attn` A/B: -1 = unset (use
/// the verdict), 0 = force OFF, 1 = force ON. Lets the autotuner measure the
/// host arm then the device arm on ONE loaded engine (set per-arm via
/// [`set_dev_attn_force`]). NOT a user knob — serve/bench never touch it, so the
/// verdict path below is the real on/off decision. (There is no `RUSTLLAMA_DEV_ATTN`
/// env var: #2 is perf-gated auto, not env-gated.)
static DEV_ATTN_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
/// Count of decode tokens where the #2 device-resident attention block actually
/// ran (incremented per successful [`try_decode_attn_block_cuda_f32`]). The A/B
/// reads it to confirm the ON arm truly engaged (else the measurement is
/// meaningless and no verdict is persisted); 0 ⇒ the path never fired.
static DEV_ATTN_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Force the #2 device-resident attention path on/off for the current process
/// (the `tune --dev-attn` A/B harness only). `None` clears the override → the
/// verdict decides.
pub fn set_dev_attn_force(v: Option<bool>) {
    let code: i8 = match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    DEV_ATTN_FORCE.store(code, std::sync::atomic::Ordering::Relaxed);
}

/// How many decode tokens have run through the #2 device-resident attention
/// block so far (process-global). The A/B harness compares this before/after the
/// ON arm to confirm the path engaged.
pub fn dev_attn_hits() -> u64 {
    DEV_ATTN_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Feature-1b CUDA-graph force override, the graph twin of [`DEV_ATTN_FORCE`]:
/// -1 = verdict decides, 0 = force the graph path OFF (so the eager CUDA block
/// runs), 1 = force it ON. SEPARATE from `DEV_ATTN_FORCE` so `tune --dev-attn`
/// can hold the eager device block on while A/B-ing graph-vs-eager (arm A: this
/// = 0 → eager; arm B: this = 1 → graph). NOT a user knob.
static DEV_ATTN_GRAPH_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
/// Count of decode tokens where the Feature-1b CUDA-GRAPH attention block
/// actually ran (incremented per successful [`try_decode_attn_block_cuda_graph_f32`]).
/// The graph A/B reads it to confirm the graph arm engaged.
static DEV_ATTN_GRAPH_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Force the Feature-1b CUDA-graph attention path on/off for the current process
/// (the `tune --dev-attn` graph A/B only). `None` clears the override → the
/// verdict decides.
pub fn set_dev_attn_graph_force(v: Option<bool>) {
    let code: i8 = match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    DEV_ATTN_GRAPH_FORCE.store(code, std::sync::atomic::Ordering::Relaxed);
}

/// How many decode tokens have run through the Feature-1b CUDA-graph attention
/// block so far (process-global). The graph A/B compares this across its arm.
pub fn dev_attn_graph_hits() -> u64 {
    DEV_ATTN_GRAPH_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

/// PREFILL device-resident-block force override (the prefill twin of
/// [`DEV_ATTN_FORCE`]): -1 = verdict decides, 0 = force OFF, 1 = force ON. Set by
/// the `tune --dev-prefill` A/B per arm. NOT a user knob (the env override in
/// [`dev_prefill_enabled`] is the pod A/B lever instead).
static DEV_PREFILL_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
/// Count of prefill batches where the device-resident prefill block actually ran
/// (incremented per successful [`try_prefill_attn_block_cuda_f32`]). The A/B reads
/// it to confirm the ON arm engaged; 0 ⇒ the path never fired.
static DEV_PREFILL_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Force the device-resident PREFILL path on/off for the current process (the
/// `tune --dev-prefill` A/B harness only). `None` clears the override → the
/// verdict (or the `RUSTLLAMA_DEV_PREFILL` env) decides.
pub fn set_dev_prefill_force(v: Option<bool>) {
    let code: i8 = match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    DEV_PREFILL_FORCE.store(code, std::sync::atomic::Ordering::Relaxed);
}

/// How many prefill batches have run through the device-resident prefill block so
/// far (process-global). The A/B harness compares this before/after the ON arm.
pub fn dev_prefill_hits() -> u64 {
    DEV_PREFILL_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Transient A/B override for the whole-mirror f16 KV decision (the
/// `tune --kv-mirror-f16` harness only). `-1` = unset (env/verdict decide),
/// `0` = force off, `1` = force on. NOT a user knob — serve/bench never set it.
static KV_MIRROR_F16_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
/// Count of attention blocks that engaged an f16 KV mirror (incremented in
/// [`kv_mirror_f16_active`] when it returns true — prefill + decode blocks both).
/// The A/B reads it to confirm the ON arm actually ran with an f16 mirror.
static KV_MIRROR_F16_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Force the whole-mirror f16 KV path on/off for the current process (the
/// `tune --kv-mirror-f16` A/B harness only). `None` clears the override → the
/// `RUSTLLAMA_KV_MIRROR_F16` env / the `attn:kv_mirror_f16{,_faster}` verdicts
/// decide.
pub fn set_kv_mirror_f16_force(v: Option<bool>) {
    let code: i8 = match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    KV_MIRROR_F16_FORCE.store(code, std::sync::atomic::Ordering::Relaxed);
}

/// How many attention blocks have run with an f16 KV mirror so far
/// (process-global). The A/B harness compares this before/after the ON arm to
/// confirm the forced-on arm actually engaged f16 (else the A/B is meaningless).
pub fn kv_mirror_f16_hits() -> u64 {
    KV_MIRROR_F16_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Transient A/B override for the software-pipelined decode-flash decision (the
/// `tune --decode-pipeline` harness only). `-1` = unset (env/verdicts decide),
/// `0` = force base kernel, `1` = force the pipe kernel. NOT a user knob — serve/
/// bench never set it. Checked FIRST by [`decode_attn_pipeline_enabled`], so the
/// A/B drives both arms without disturbing the real env/verdict decision.
static DECODE_PIPE_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Force the software-pipelined decode-flash path on/off for the current process
/// (the `tune --decode-pipeline` A/B harness only). `None` clears the override → the
/// `RUSTLLAMA_DECODE_ATTN_PIPELINE` env / the `attn:decode_pipeline{,_faster}`
/// verdicts decide. Because the decode step graph re-captures on a model reload (it
/// drops `step_graph_exec`), the A/B sets this, reloads, and measures per arm.
pub fn set_decode_pipe_force(v: Option<bool>) {
    let code: i8 = match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    DECODE_PIPE_FORCE.store(code, std::sync::atomic::Ordering::Relaxed);
}

static DECODE_SPLIT_FUSED_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Force the split-KV FUSED decode-flash path on/off for the current process (the
/// `tune --decode-split-fused` A/B harness only). `None` clears the override → the
/// `RUSTLLAMA_DECODE_ATTN_SPLIT_FUSED` env / the `attn:decode_splitfused{,_faster}`
/// verdicts decide. Like the pipe force: the decode step graph re-captures on a model
/// reload (it drops `step_graph_exec`), so the A/B sets this, reloads, measures per arm.
pub fn set_decode_split_fused_force(v: Option<bool>) {
    let code: i8 = match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    DECODE_SPLIT_FUSED_FORCE.store(code, std::sync::atomic::Ordering::Relaxed);
}

static Q4K_DIRECT_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Force the fused direct-Q4_K MMQ (`Some(true)`) vs the int8-repack MMQ (`Some(false)`)
/// for the current process — the `tune --q4k-direct` A/B harness only. `None` clears the
/// override → `q4k_direct_enabled` falls back to the verdict / env default. Each arm sets
/// this, reloads, measures prefill ms (the repack's real cost is the ~3.3GB reclaim-thrash
/// a fresh load re-incurs).
pub fn set_q4k_direct_force(v: Option<bool>) {
    let code: i8 = match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    Q4K_DIRECT_FORCE.store(code, std::sync::atomic::Ordering::Relaxed);
}

/// Resolve the direct-vs-repack Q4_K prefill-GEMM decision. The `tune --q4k-direct` force
/// wins; otherwise the end-to-end A/B verdict `gemm:q4_k_direct_faster` decides, DEFAULTING
/// ON — direct is tied/faster at the real model shapes (per-shape ncu) AND frees the
/// repack's VRAM + cold pass, so unlike the fail-closed TC gates, an ABSENT verdict keeps
/// direct on; only a measured `Some(false)` (repack clearly faster, e.g. a VRAM-rich card
/// that never thrashes) falls back to the repack MMQ.
pub(crate) fn q4k_direct_enabled() -> bool {
    match Q4K_DIRECT_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    // Env escape hatch — also how the `tune --q4k-direct` subprocess A/B forces each arm
    // (it spawns `model bench` with RUSTLLAMA_GEMM_Q4K_DIRECT=0/1). Checked before the
    // cached verdict so it always wins; the C++ launcher honors the same env on its own,
    // but accel pushes the decision explicitly, so it must re-honor it here.
    // Read once (a child's env is fixed at spawn): this gate is asked on every GEMM call.
    static ENV: OnceLock<Option<bool>> = OnceLock::new();
    let env =
        *ENV.get_or_init(
            || match std::env::var("RUSTLLAMA_GEMM_Q4K_DIRECT").ok().as_deref() {
                Some("0") => Some(false),
                Some("1") => Some(true),
                _ => None,
            },
        );
    if let Some(on) = env {
        return on;
    }
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        // Raw-map read (not `kernel_verdict`, which collapses absent→false) so absence
        // keeps direct ON.
        !matches!(
            load_kernel_verdicts_once()
                .get(rustllama_tuner::VERDICT_GEMM_Q4K_DIRECT_FASTER)
                .copied(),
            Some(false)
        )
    })
}

static DECODE_FLASH_GQA_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Force the GQA-group-shared split-KV decode-flash path on/off for the current process
/// (the `tune --decode-flash-gqa` A/B harness only). `None` clears the override → the
/// `RUSTLLAMA_DECODE_FLASH_GQA` env / the `attn:decode_flash_gqa{,_faster}` verdicts
/// decide. Like the split-fused force: the decode step graph re-captures on a model
/// reload, so the A/B sets this, reloads, measures per arm.
pub fn set_decode_flash_gqa_force(v: Option<bool>) {
    let code: i8 = match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    DECODE_FLASH_GQA_FORCE.store(code, std::sync::atomic::Ordering::Relaxed);
}

static DECODE_FLASH_PIPE4_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Force the float4 + depth-2 pipelined split-KV decode-flash path on/off for the
/// current process (the `tune --decode-flash-pipe4` A/B harness only). `None` clears the
/// override → the `RUSTLLAMA_DECODE_FLASH_PIPE4` env / the `attn:decode_flash_pipe4{,_faster}`
/// verdicts decide. Like the split-fused force: the decode step graph re-captures on a
/// model reload, so the A/B sets this, reloads, measures per arm.
pub fn set_decode_flash_pipe4_force(v: Option<bool>) {
    let code: i8 = match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    DECODE_FLASH_PIPE4_FORCE.store(code, std::sync::atomic::Ordering::Relaxed);
}

/// Runtime override for the MoE tiered-expert VRAM MARGIN (bytes) — the headroom
/// reserved below free VRAM when `load_inner` projects the expert-promotion
/// budget (`budget = free_vram − non_expert_weights − margin`). `u64::MAX` =
/// unset → the load path uses the persisted per-model winner (from
/// `tune --moe-vram-margin`) or the static `kv_mirror.max(1 GiB)` heuristic.
/// Set by the margin A/B sweep per candidate (before each reload); serve/bench
/// leave it unset. A smaller margin promotes MORE experts to GPU (faster decode)
/// until UVM paging thrash — safe by construction (managed memory oversubscribes
/// to host-paged UVM rather than OOMing, so a too-small margin degrades to
/// "slower", which the sweep rejects).
static MOE_VRAM_MARGIN_OVERRIDE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);

/// Set (or clear with `None`) the MoE VRAM-margin override, in bytes.
pub fn set_moe_vram_margin_override(bytes: Option<u64>) {
    MOE_VRAM_MARGIN_OVERRIDE.store(
        bytes.unwrap_or(u64::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// The MoE VRAM-margin override in bytes, or `None` when unset.
pub fn moe_vram_margin_override() -> Option<u64> {
    match MOE_VRAM_MARGIN_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        u64::MAX => None,
        v => Some(v),
    }
}

/// Whether the #2 on-device activation-residency attention block is enabled.
/// **AUTOMATIC, no env var** — perf-gated exactly like the TC-GEMM paths: on
/// only where the `tune --dev-attn` A/B measured it FASTER than the host path on
/// this device+model (verdict [`VERDICT_ATTN_DEV_RESIDENT_BLOCK`]). Fail-closed:
/// unmeasured / not-a-win ⇒ off (the host attention path runs). The tuner's
/// per-arm force override short-circuits the verdict so the A/B itself can drive
/// both arms. (The block is already bit-exact/coherent; the gate is purely perf.)
fn dev_attn_enabled() -> bool {
    // PP-2: a multi-device pipeline split host-stages `hidden` between layers, so
    // the cross-layer-resident attention block (which pins `hidden` on device 0
    // across the layer) must stay off — even under a tuner force override.
    if pipeline_active() {
        return false;
    }
    match DEV_ATTN_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // RUSTLLAMA_DEV_ATTN forces the eager device-resident decode block on/off —
    // the lever for the decode-block phase profiler (run with DEV_STEP_GRAPH=0 so
    // the eager block runs instead of the whole-step graph). Else the verdict.
    *ON.get_or_init(|| {
        verdict_gate(
            "RUSTLLAMA_DEV_ATTN",
            rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK,
        )
    })
}

/// Whether the device-resident PREFILL block is enabled — the prefill twin of
/// [`dev_attn_enabled`]. Perf-gated on verdict
/// [`VERDICT_PREFILL_DEV_RESIDENT_BLOCK`] (persisted by `tune --dev-prefill` only
/// where it beat the host prefill path). `RUSTLLAMA_DEV_PREFILL=1` force-enables
/// (the on-pod A/B lever before the verdict is banked); `=0` force-disables. The
/// tuner per-arm force override wins over both. Fail-closed: unmeasured /
/// not-a-win ⇒ off (the host prefill path runs). Correctness is established by
/// coherence runs (the block is the batched twin of the parity-validated per-op
/// attention + matvec kernels; a dedicated `doctor --cuda-parity` prefill-block
/// probe is a follow-up), so the gate is purely perf.
pub fn dev_prefill_enabled() -> bool {
    // A pipeline split runs each layer's block on its stage's GPU (the caller picks the
    // device; `hidden` crosses stages through the host).
    match DEV_PREFILL_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        verdict_gate(
            "RUSTLLAMA_DEV_PREFILL",
            rustllama_tuner::VERDICT_PREFILL_DEV_RESIDENT_BLOCK,
        )
    })
}

/// Whether the FP16 tensor-core flash-attn prefill kernel runs (vs the scalar f32
/// one) inside the device-resident prefill block. Correctness+perf gated on verdict
/// [`VERDICT_ATTN_PREFILL_TC`] (banked by `tune --validate-kernels` where the TC
/// kernel matched the CPU reference within the fp16 tolerance AND measured faster
/// than the scalar kernel). `RUSTLLAMA_FLASH_PREFILL_TC=1` force-enables (the
/// on-pod A/B lever before the verdict is banked); `=0` force-disables. Fail-closed:
/// unmeasured / not-a-win ⇒ off (the scalar flash-prefill runs). Lossy (fp16), so
/// correctness is graded, not assumed (`doctor --cuda-parity attn:prefill_tc`).
pub fn prefill_flash_tc_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        verdict_gate(
            "RUSTLLAMA_FLASH_PREFILL_TC",
            rustllama_tuner::VERDICT_ATTN_PREFILL_TC,
        )
    })
}

/// Whether the software-pipelined decode-flash kernel runs (vs the base decode
/// kernel): it prefetches the NEXT position's K/V to overlap the load latency the
/// clock64 profiler found dominant (K 46% + V 41%). Gated on BOTH a correctness
/// verdict [`VERDICT_DECODE_ATTN_PIPELINE`] (bit-exact vs the CPU reference, banked by
/// `tune --validate-kernels`) AND a perf verdict [`VERDICT_DECODE_ATTN_PIPELINE_FASTER`]
/// (measured FASTER end-to-end at decode, banked by `tune --decode-pipeline`'s reload
/// A/B). The perf gate is a WHOLE-DECODE A/B, NOT an isolated-kernel one: the isolated
/// kernel A/B measures the WRONG signal — firing the flash kernel back-to-back keeps
/// K/V warm in L2, so there is no load latency to hide and the prefetch only costs
/// registers (looks ~11% slower); in the real step the FFN matvecs between attention
/// calls EVICT K/V, so each call pays cold-DRAM latency and the prefetch wins (+~6.6%
/// decode, bit-exact, measured on sm_120 MIG — alternating 3-round A/B). HW-adaptive:
/// re-measured per box, declined where it doesn't win. `RUSTLLAMA_DECODE_ATTN_PIPELINE=1`
/// force-enables (the on-pod A/B lever), `=0` disables. Fail-closed: unmeasured /
/// not-a-win ⇒ the base kernel. The decision is PUSHED into the CUDA decode entries
/// (`ck::set_decode_attn_pipeline`) so the base entry AND the capture-once device-pos
/// step graph both select the chosen kernel.
pub fn decode_attn_pipeline_enabled() -> bool {
    // Transient A/B override (`tune --decode-pipeline`) wins and does NOT touch the
    // OnceLock, so the env/verdict decision survives the force being cleared.
    match DECODE_PIPE_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = verdict_gate_all(
            "RUSTLLAMA_DECODE_ATTN_PIPELINE",
            &[
                rustllama_tuner::VERDICT_DECODE_ATTN_PIPELINE,
                rustllama_tuner::VERDICT_DECODE_ATTN_PIPELINE_FASTER,
            ],
        );
        // Push the decision to the CUDA decode entries ONCE, before the first decode
        // captures the device-pos step graph (idempotent cheap int store). Covers both
        // the eager and the graph path (the global is process-wide).
        ck::set_decode_attn_pipeline(Some(on));
        on
    })
}

/// Whether the split-KV FUSED decode-flash kernel runs inside the whole-decode-step
/// graph (vs the pipe/base kernel): it launches n_heads×n_splits blocks (each a KV-
/// chunk partial; the last block for a head atomically combines — ONE graph node) to
/// FILL a grid-starved slice. This is the fix the GQA-group regression pointed at —
/// 16 heads = 16 blocks badly underfills a ~48-SM slice, and going the OTHER way
/// (fewer, heavier blocks) lost −32%, so more/lighter blocks is the lever. Gated on
/// BOTH a correctness verdict [`VERDICT_DECODE_SPLIT_FUSED`] (the fused kernel matched
/// the CPU reference, banked by `tune --validate-kernels` via the `attn:decode_splitfused`
/// probe) AND a perf verdict [`VERDICT_DECODE_SPLIT_FUSED_FASTER`] (measured FASTER
/// end-to-end at decode than the current best — the pipe kernel — banked by
/// `tune --decode-split-fused`'s reload A/B). Like the pipe gate, the perf gate is a
/// WHOLE-DECODE A/B: an isolated-kernel A/B hides the starvation (K/V stays warm in
/// L2), while the real step's FFN matvecs evict K/V so the SM-fill win shows (+29%
/// decode, coherent, sm_120 MIG, n_splits=3 → 48 blocks). TAKES PRECEDENCE over the
/// pipe kernel when on (the `.cu` dpos entry orders the split branch first).
/// `RUSTLLAMA_DECODE_ATTN_SPLIT_FUSED=1` force-enables (the on-pod A/B lever), `=0`
/// disables. Fail-closed: unmeasured / not-a-win ⇒ the pipe/base kernel. The decision
/// is PUSHED into the CUDA decode entry (`ck::set_decode_attn_split_fused`) before the
/// first capture.
pub fn decode_attn_split_fused_enabled() -> bool {
    // Transient A/B override (`tune --decode-split-fused`) wins and does NOT touch the
    // OnceLock, so the env/verdict decision survives the force being cleared.
    match DECODE_SPLIT_FUSED_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        verdict_gate_all(
            "RUSTLLAMA_DECODE_ATTN_SPLIT_FUSED",
            &[
                rustllama_tuner::VERDICT_DECODE_SPLIT_FUSED,
                rustllama_tuner::VERDICT_DECODE_SPLIT_FUSED_FASTER,
            ],
        )
    })
}

/// Whether the GQA-group-shared split-KV decode flash is enabled. The kv-head-keyed
/// kernel loads each K/V position ONCE per GQA group (vs n_gqa× in the split-fused
/// body) — the decode-flash decomposition (vs llama.cpp, sm_120 MIG) attributed ~n_gqa
/// of the measured 4.5× per-KV-position flash gap to that redundant read. Bit-exact to
/// the split-fused body run n_gqa times. Gated on BOTH the correctness verdict
/// [`VERDICT_DECODE_FLASH_GQA`] (parity vs the CPU reference) AND the perf verdict
/// [`VERDICT_DECODE_FLASH_GQA_FASTER`] (measured faster than split-fused at decode).
/// Takes PRECEDENCE over the split-fused kernel when on. `RUSTLLAMA_DECODE_FLASH_GQA=1`
/// force-enables (the on-pod A/B lever), `=0` disables. The `.cu` launcher additionally
/// requires a real-GQA model (n_kv_heads < n_heads) with n_gqa ∈ {2,4,8}; other shapes
/// keep the split-fused path. Fail-closed: unmeasured / not-a-win ⇒ OFF.
pub fn decode_flash_gqa_enabled() -> bool {
    // Transient A/B override (`tune --decode-flash-gqa`) wins and does NOT touch the
    // OnceLock, so the env/verdict decision survives the force being cleared.
    match DECODE_FLASH_GQA_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        verdict_gate_all(
            "RUSTLLAMA_DECODE_FLASH_GQA",
            &[
                rustllama_tuner::VERDICT_DECODE_FLASH_GQA,
                rustllama_tuner::VERDICT_DECODE_FLASH_GQA_FASTER,
            ],
        )
    })
}

/// Whether the float4 + depth-2 pipelined split-KV decode flash is enabled. The
/// per-position decode-flash loop is 87% K/V LOAD-LATENCY-bound (clock64 phase profiler:
/// 46% Kload + 41% Vload, each scalar load stalling ~200+ cyc DRAM-or-L2), so this
/// kernel float4-vectorizes the loads (4 scalar → 1 wide transaction) and keeps a
/// depth-2 register prefetch (next positions' loads in flight during compute) to hide
/// that latency — the fix the profiler itself prints. Gated on BOTH the correctness
/// verdict [`VERDICT_DECODE_FLASH_PIPE4`] (parity within the split-fused reassociation
/// tolerance) AND the perf verdict [`VERDICT_DECODE_FLASH_PIPE4_FASTER`] (measured faster
/// than split-fused at decode). TOP precedence among the decode-flash kernels when on.
/// `RUSTLLAMA_DECODE_FLASH_PIPE4=1` force-enables (the on-pod A/B lever), `=0` disables.
/// The `.cu` launcher additionally requires head_dim % 128 == 0 (VC ∈ {1,2}); other
/// head_dims keep the split-fused path. Fail-closed: unmeasured / not-a-win ⇒ OFF.
pub fn decode_flash_pipe4_enabled() -> bool {
    match DECODE_FLASH_PIPE4_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        verdict_gate_all(
            "RUSTLLAMA_DECODE_FLASH_PIPE4",
            &[
                rustllama_tuner::VERDICT_DECODE_FLASH_PIPE4,
                rustllama_tuner::VERDICT_DECODE_FLASH_PIPE4_FASTER,
            ],
        )
    })
}

/// Whether the shared attention KV mirror is stored f16 (vs f32) — whole-mirror
/// f16 KV. Halves the KV bytes read by BOTH the prefill flash-TC and the decode
/// flash. Gated on BOTH the correctness verdict [`VERDICT_ATTN_KV_MIRROR_F16`]
/// (f16 KV is lossy → graded within an f16 tolerance by `doctor --cuda-parity
/// attn:kv_mirror_f16`) AND the perf verdict [`VERDICT_ATTN_KV_MIRROR_F16_FASTER`],
/// banked by `tune --kv-mirror-f16` (Stage 1e-b) where the f16 mirror measured
/// FASTER at decode than f32 on this box. HW-ADAPTIVE: f16 wins on grid-starved
/// attention (halving each starved block's byte-stream) and is declined otherwise,
/// so the accepted ~prefill cost is only paid where the decode gain justifies it
/// (the split-KV lesson: a HW-specific win must be measured per box, not assumed).
/// Fail-closed: unmeasured / not-a-win ⇒ f32. `RUSTLLAMA_KV_MIRROR_F16=1`
/// force-enables (the on-pod A/B lever), `=0` disables. The CALLER additionally
/// gates on head_dim % 16 == 0 AND
/// `prefill_flash_tc_enabled()` (the mirror is shared, so f16 is only safe when the
/// prefill path that reads it is the TC kernel — the scalar prefill has no f16
/// reader). On any model that doesn't meet those, the mirror stays f32.
pub fn kv_mirror_f16_enabled() -> bool {
    // Transient A/B override (`tune --kv-mirror-f16`) wins and does NOT touch the
    // OnceLock below, so the env/verdict decision stays intact once the force is
    // cleared (the override is per-arm; the real decision must survive it).
    match KV_MIRROR_F16_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        // Correctness AND perf verdict. The perf one (`attn:kv_mirror_f16_faster`)
        // is banked by `tune --kv-mirror-f16` (Stage 1e-b) only where the f16
        // decode A/B wins ⇒ default OFF until that stage measures a win.
        verdict_gate_all(
            "RUSTLLAMA_KV_MIRROR_F16",
            &[
                rustllama_tuner::VERDICT_ATTN_KV_MIRROR_F16,
                rustllama_tuner::VERDICT_ATTN_KV_MIRROR_F16_FASTER,
            ],
        )
    })
}

/// The effective per-model decision for storing the shared attention KV mirror as
/// f16, folding in the two hard preconditions: head_dim must be 16-aligned (the TC
/// prefill kernel's requirement) AND the TC prefill path must be on (the mirror is
/// shared prefill↔decode, and only the TC prefill kernel has an f16 reader — the
/// scalar prefill fallback reads f32). Called at EVERY attention-block cache-lock
/// site so the shared mirror's dtype is identical for prefill and decode. Stable
/// per model (both inner gates are process-global / dim-fixed), so no flag flip
/// mid-request that would realloc the mirror.
pub fn kv_mirror_f16_active(head_dim: usize) -> bool {
    let on = kv_mirror_f16_for(head_dim);
    if on {
        // Engagement confirmation for the `tune --kv-mirror-f16` A/B — counts every
        // prefill + decode attention block that runs with an f16 mirror (a "did the
        // ON arm fire" signal, not a precise per-decode count).
        KV_MIRROR_F16_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    on
}

/// Bytes per element of the shared device KV mirror for a model with this `head_dim`
/// (2 = f16, 4 = f32) — the same decision as [`kv_mirror_f16_active`] without its
/// engagement counter, for sizing code (the auto-context fit).
pub fn kv_mirror_elem_bytes(head_dim: usize) -> usize {
    if kv_mirror_f16_for(head_dim) {
        2
    } else {
        4
    }
}

/// The one f16-mirror decision both of the above read.
fn kv_mirror_f16_for(head_dim: usize) -> bool {
    kv_mirror_f16_enabled() && head_dim % 16 == 0 && prefill_flash_tc_enabled()
}

/// Available physical RAM in bytes (`u64::MAX` when it cannot be queried) — the
/// public face of `avail_phys_bytes` for sizing code outside this crate.
pub fn available_ram_bytes() -> u64 {
    avail_phys_bytes()
}

/// Bytes of `model_path`'s tensors whose content is already resident (shared with a
/// loaded model, see `rustllama_tensor::dedup`): what loading it will NOT add. An
/// estimate for pre-load sizing; 0 if the file cannot be opened.
pub fn weights_shared_with_loaded(model_path: &std::path::Path) -> u64 {
    rustllama_gguf::Gguf::open(model_path)
        .map(|g| rustllama_tensor::dedup_shared_bytes_in_gguf(&g))
        .unwrap_or(0)
}

/// Weight bytes of the models loaded right now, shared tensors counted once.
pub fn loaded_weight_bytes() -> u64 {
    rustllama_tensor::dedup_live_bytes()
}

/// Weight bytes this process currently holds in the primary CUDA weight cache (0
/// off CUDA). Sizing code adds it back to the device's free memory: those bytes are
/// ours, and a model load drops and re-uploads them.
pub fn cuda_weight_cache_bytes() -> u64 {
    cuda_cache()
        .and_then(|c| c.lock().ok().map(|g| g.used_bytes() as u64))
        .unwrap_or(0)
}

/// Whether the Feature-1b CUDA-graph attention block is enabled. **AUTOMATIC, no
/// env var** — the graph twin of [`dev_attn_enabled`], perf-gated on verdict
/// [`VERDICT_ATTN_DEV_RESIDENT_BLOCK_CUDA_GRAPH`] (persisted by `tune --dev-attn`
/// only where the graph path beat the eager CUDA block). Uses its OWN force
/// override ([`DEV_ATTN_GRAPH_FORCE`]) so the A/B can drive graph-vs-eager
/// independently of the eager device/host override. Fail-closed: unmeasured /
/// not-a-win ⇒ off (the eager CUDA block, itself gated, runs instead). The
/// captured chain is the same kernels as the eager block, so the gate is purely
/// perf (correctness via `doctor --cuda-parity`).
fn dev_attn_cuda_graph_enabled() -> bool {
    // PP-2: off under a multi-device pipeline split — the captured graph is a
    // device-0 chain, so a stage on another GPU must take the host-staged path.
    //
    // SPEC-SAFETY: also OFF under speculation. Like the whole-step graph + the
    // resident DeltaNet step (disabled under spec in `dev_step_cuda_graph_enabled` /
    // `delta_net_step_enabled`), this per-layer attention graph captures device
    // pointers and assumes a MONOTONIC decode position; a draft/verify ROLLBACK
    // (`set_seq_len` rewinds the KV) plus the between-run cache reset wedge its
    // REPLAY — the exact spec-strategy stage-9b hang seen on a Lookahead run (runs
    // 0/1 replayed fine, run 2 wedged mid-forward). 47c69ff disabled the step graph
    // but MISSED this one, and its "falls back to the proven per-layer graph" is
    // wrong — this per-layer graph is what hangs. Spec now falls back to the EAGER
    // device-resident block, which re-reads the cache's CURRENT device pointers
    // every call, so there is no captured graph to wedge (and it matches what spec
    // runs in production, where the graph is likewise unavailable under rollback).
    if pipeline_active() || spec_active() {
        return false;
    }
    match DEV_ATTN_GRAPH_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // `RUSTLLAMA_DEV_ATTN_GRAPH=0` forces the per-layer attention GRAPH off so the
    // EAGER device-resident decode block runs instead — the only path carrying the
    // `DB_*` per-phase (matvec/attn/glue/xfer) profiler marks, since a captured
    // graph can't be synced mid-replay. The diagnostic lever for decode-kernel
    // localization (pair with `RUSTLLAMA_PHASE_PROFILE=1`); `=1` forces it on.
    *ON.get_or_init(|| {
        verdict_gate(
            "RUSTLLAMA_DEV_ATTN_GRAPH",
            rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_CUDA_GRAPH,
        )
    })
}

/// Feature 1b WHOLE-LAYER gate: fuse the dense SwiGLU FFN *into* the captured
/// CUDA graph only where the whole-layer parity probe passed
/// (`layer:dev_resident_cuda_graph`) — a SEPARATE verdict from the attention-only
/// graph (`attn:dev_resident_block_cuda_graph`, [`dev_attn_cuda_graph_enabled`]).
/// Fail-closed: unmeasured / MISCOMPUTE ⇒ off, so the graph captures attention
/// only and the caller runs the host FFN. The FFN-in-graph arm failed its probe
/// on some NVIDIA HW (`cos=1.0` but one element past the allclose budget), so
/// without this gate it would have ridden on the attention-only verdict and run
/// unvalidated — this keeps it off until its own probe is green.
fn dev_layer_cuda_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // PP-2: off under a multi-device pipeline split (the captured FFN-in-graph
    // chain is a device-0 chain). SPEC-SAFETY: also off under speculation (it is
    // part of the same captured attention graph that wedges under rollback — see
    // `dev_attn_cuda_graph_enabled`); defensive, since that gate already declines
    // the whole graph block under spec.
    *ON.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_LAYER_DEV_RESIDENT_CUDA_GRAPH))
        && !pipeline_active()
        && !spec_active()
}

/// T2 (B1) WHOLE-DECODE-STEP graph gate — perf-gated on
/// [`rustllama_tuner::VERDICT_STEP_DEV_RESIDENT_CUDA_GRAPH`]. Fail-closed: OFF
/// unless the step parity+perf probe passed. `RUSTLLAMA_DEV_STEP_GRAPH=1` force-
/// enables it (for on-pod A/B before the verdict is banked); `=0` force-disables.
/// The caller ([`try_decode_step_cuda_graph_f32`]) AND's this with `cuda_active()`
/// + `stream_window()==0` only — the step graph is self-contained (its own probe
/// validates the whole attn+FFN step), so it does NOT require the per-layer
/// `attn:` / `layer:` verdicts. Any unmet precondition declines to the per-layer
/// ladder without corruption.
/// Whole-step-graph perf A/B force (the `tune --dev-attn` step arm drives it):
/// -1 = unset (env/verdict decide), 0 = force OFF, 1 = force ON. NOT a user knob.
static DEV_STEP_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
/// Count of decode tokens the whole-step graph actually ran (engagement check for
/// the A/B — a forced-ON arm that never engaged is a meaningless measurement).
static DEV_STEP_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Force the whole-step graph on/off for the current process (the `tune --dev-attn`
/// step A/B only). `None` clears → env/verdict decide.
pub fn set_dev_step_force(v: Option<bool>) {
    let code: i8 = match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    DEV_STEP_FORCE.store(code, std::sync::atomic::Ordering::Relaxed);
}

/// How many decode tokens ran through the whole-step graph (process-global).
pub fn dev_step_hits() -> u64 {
    DEV_STEP_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

/// T-prefill-graph: WHOLE-PREFILL-STEP graph perf A/B force (the `tune
/// --dev-prefill` step arm drives it): -1 = unset (env/verdict decide), 0 = force
/// OFF, 1 = force ON. NOT a user knob.
static PREFILL_STEP_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
/// Count of prefill CHUNKS the whole-prefill-step graph actually ran (engagement
/// check for the A/B — a forced-ON arm that never engaged is meaningless).
static DEV_PREFILL_STEP_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Force the whole-prefill-step graph on/off for the current process (the `tune
/// --dev-prefill` step A/B only). `None` clears → env/verdict decide.
pub fn set_prefill_step_force(v: Option<bool>) {
    let code: i8 = match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    PREFILL_STEP_FORCE.store(code, std::sync::atomic::Ordering::Relaxed);
}

/// How many prefill chunks ran through the whole-prefill-step graph (process-global).
pub fn prefill_step_hits() -> u64 {
    DEV_PREFILL_STEP_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Count one whole-prefill-step-graph chunk (called by `try_prefill_step_cuda_graph_f32`).
pub(crate) fn note_prefill_step_hit() {
    DEV_PREFILL_STEP_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// T-prefill-graph WHOLE-PREFILL-STEP graph gate — perf-gated on BOTH
/// [`rustllama_tuner::VERDICT_PREFILL_STEP_CUDA_GRAPH`] (correctness, banked by
/// `doctor --cuda-parity`/`--validate-kernels`) AND
/// [`rustllama_tuner::VERDICT_PREFILL_STEP_CUDA_GRAPH_FASTER`] (perf, banked by the
/// `tune --prefill-step-graph` arm, Stage 1e-c). Fail-closed: OFF unless BOTH passed — so until
/// the perf arm banks `_FASTER` this is OFF and prefill is byte-identical to today.
/// `RUSTLLAMA_PREFILL_STEP_GRAPH=1` force-enables it (for the on-pod A/B before the
/// verdict is banked); `=0` force-disables. The caller
/// ([`try_prefill_step_cuda_graph_f32`]) AND's this with `cuda_active()` +
/// `stream_window()==0`; any unmet precondition declines to the eager prefill block
/// without corruption. OFF while speculating / under a multi-device pipeline split
/// (same hazards as the decode step graph).
pub fn prefill_step_cuda_graph_enabled() -> bool {
    match PREFILL_STEP_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return !spec_active() && !pipeline_active(),
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let base = *ON.get_or_init(|| {
        {
            // PERF-GATED: the prefill graph is replayed once per chunk (vs the decode
            // step graph's hundreds of replays per token stream), so capture+
            // instantiate overhead can exceed the per-launch/sync saving unless the
            // exec is REUSED across same-shape chunks/requests. Require BOTH the
            // correctness AND the measured-faster verdicts; unmeasured ⇒ OFF (the
            // eager prefill block runs). `tune --prefill-step-graph` (Stage 1e-c)
            // banks `_FASTER` per (system,model) where it actually wins.
            verdict_gate_all(
                "RUSTLLAMA_PREFILL_STEP_GRAPH",
                &[
                    rustllama_tuner::VERDICT_PREFILL_STEP_CUDA_GRAPH,
                    rustllama_tuner::VERDICT_PREFILL_STEP_CUDA_GRAPH_FASTER,
                ],
            )
        }
    });
    base && !spec_active() && !pipeline_active()
}

/// Count one whole-step-graph decode (called by `try_decode_step_cuda_graph_f32`).
pub(crate) fn note_dev_step_hit() {
    DEV_STEP_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn dev_step_cuda_graph_enabled() -> bool {
    dev_step_cuda_graph_allowed() && !pipeline_active()
}

/// [`dev_step_cuda_graph_enabled`] without the pipeline exclusion: for the STAGED
/// driver, which runs one step graph per pipeline stage on that stage's own GPU.
pub fn dev_step_cuda_graph_allowed() -> bool {
    // Perf A/B force (set_dev_step_force) wins over env/verdict.
    match DEV_STEP_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return !spec_active(),
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let base = *ON.get_or_init(|| {
        // PERF-GATED (2026-10-26): the whole-step graph must be BOTH correct
        // AND measured FASTER than the per-layer path. It was a +34% decode
        // REGRESSION on the sm_120 MIG slice (101 vs 135 tok/s) — the
        // per-token exec_update/capture overhead exceeds the per-op launch
        // saving once the matvecs are fast (repack). Default (faster-verdict
        // unbanked) ⇒ OFF ⇒ the per-layer path. `tune --dev-attn` re-enables
        // it per (system,model) where it actually wins.
        verdict_gate_all(
            "RUSTLLAMA_DEV_STEP_GRAPH",
            &[
                rustllama_tuner::VERDICT_STEP_DEV_RESIDENT_CUDA_GRAPH,
                rustllama_tuner::VERDICT_STEP_DEV_RESIDENT_CUDA_GRAPH_FASTER,
            ],
        )
    });
    // Disable the whole-step graph while speculating — the captured graph assumes a
    // monotonic position and wedges/re-captures under draft/verify rollback. (Under a
    // multi-device pipeline split the single-device-0 step graph would run every
    // stage's layers on device 0 — `dev_step_cuda_graph_enabled` excludes that; the
    // staged driver runs one graph per stage on its own GPU instead.)
    base && !spec_active()
}

/// Run the WHOLE attention block for one decode token on the GPU, keeping the
/// activation resident on device (#2) — `CudaMatvecCache::decode_attn_block_f32`
/// behind the gate + weight/norm extraction + mirror seeding. On success `hidden`
/// is updated (residual done), `h_norm2` holds the post-attn RMSNorm (the FFN
/// input), and `k_buf`/`v_buf` hold the post-RoPE K/V (caller appends them to the
/// host KV cache). Returns false — caller runs the host attention path — unless:
/// the flag is on, CUDA is active, and q/k/v/o are all packed-quant dispatchable
/// (q/k/v biases ride the block). F32 KV only. `k_cache`/`v_cache` are the layer's
/// host KV slabs (head-major) for seeding the mirror's prefill history.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn try_decode_attn_block_cuda_f32(
    w_q: &Tensor,
    w_k: &Tensor,
    w_v: &Tensor,
    w_o: &Tensor,
    attn_norm: &[f32],
    post_norm: &[f32],
    q_norm: Option<&[f32]>,
    k_norm: Option<&[f32]>,
    // The layer's q / k / v biases (all three, or None).
    qkv_bias: Option<(&[f32], &[f32], &[f32])>,
    inv_freq: &[f32],
    hidden: &mut [f32],
    h_norm2: &mut [f32],
    k_buf: &mut [f32],
    v_buf: &mut [f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    // Optional dense SwiGLU FFN `(w_gate, w_up, w_down, d_ff)` to run
    // device-resident right after the attention block (#2 Phase 1 — dense FFN
    // residency). `None` ⇒ attention-only (MoE layers keep the host/grouped FFN).
    dense_ffn: Option<(&Tensor, &Tensor, &Tensor, usize)>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_model: usize,
    pos: usize,
    max_ctx: usize,
    n_layers: usize,
    layer_idx: usize,
    rms_eps: f32,
    // Per-layer SWA window (0=full causal) + Gemma2 attention-logit soft-cap
    // (0=off) for THIS layer's flash-decode inside the block. Passthrough no-ops
    // at 0, so a non-SWA / non-Gemma2 layer is byte-identical.
    window: u32,
    softcap: f32,
    // Cross-layer hidden residency (#2 Phase 2): `upload_hidden=false` ⇒ hidden
    // is already device-resident from the previous layer; `download_hidden=false`
    // ⇒ leave it resident for the next layer. Per-layer default is `(true, true)`.
    upload_hidden: bool,
    download_hidden: bool,
    // PP-2b — the CUDA device this layer runs on. `0` = the default device,
    // BYTE-IDENTICAL to the pre-PP-2b path (`cuda_cache_for(0)` delegates to
    // `cuda_cache()`). Under a pipeline split, a stage's layers pass their stage's
    // device so the block runs device-resident on THAT GPU (per-device KV mirror +
    // hidden residency live in that device's `CudaMatvecCache`).
    stage_device: u32,
    // PP-2b — set only on the pipeline-stage path, which BYPASSES the perf-only
    // `dev_attn_enabled()` gate: the block is bit-exact (that gate is purely a
    // perf A/B), and under a pipeline split we run it for cross-stage residency,
    // not because it measured faster. `false` on the normal single-device path
    // (the gate is honored → unchanged).
    pipeline: bool,
    // The RoPE pair layout of these layers' q / k rows: INTERLEAVED (2j, 2j + 1), a
    // llama-family GGUF's rows as stored (`LlamaConfig::rope_interleaved`), or half-split.
    rope_il: bool,
) -> (bool, bool) {
    if (!pipeline && !dev_attn_enabled()) || !cuda_active() {
        return (false, false);
    }
    let (Some(kq), Some(kk), Some(kv), Some(ko)) = (
        dtype_to_packed_kind(w_q.dtype),
        dtype_to_packed_kind(w_k.dtype),
        dtype_to_packed_kind(w_v.dtype),
        dtype_to_packed_kind(w_o.dtype),
    ) else {
        return (false, false);
    };
    let (qb, kb, vb, ob) = (
        w_q.storage.as_bytes(),
        w_k.storage.as_bytes(),
        w_v.storage.as_bytes(),
        w_o.storage.as_bytes(),
    );
    // Build the device dense-FFN arg only when the caller asked AND all three
    // weights are packed-dispatchable; any non-packed weight ⇒ attention-only
    // (the caller then runs the host FFN). The byte-slices borrow the Tensors,
    // which outlive this call.
    let ffn_dev: Option<(
        (PackedKind, usize, &[u8]),
        (PackedKind, usize, &[u8]),
        (PackedKind, usize, &[u8]),
        usize,
    )> = dense_ffn.and_then(|(wg, wu, wd, d_ff)| {
        let kg = dtype_to_packed_kind(wg.dtype)?;
        let ku = dtype_to_packed_kind(wu.dtype)?;
        let kd = dtype_to_packed_kind(wd.dtype)?;
        let gb = wg.storage.as_bytes();
        let ub = wu.storage.as_bytes();
        let db = wd.storage.as_bytes();
        Some((
            (kg, gb.as_ptr() as usize, gb),
            (ku, ub.as_ptr() as usize, ub),
            (kd, db.as_ptr() as usize, db),
            d_ff,
        ))
    });
    let ffn_requested = ffn_dev.is_some();
    // PP-2b: route to the stage's device cache (`cuda_cache_for(0)` == `cuda_cache()`).
    let Some(cache) = cuda_cache_for(stage_device) else {
        return (false, false);
    };
    let Ok(mut g) = cache.lock() else {
        return (false, false);
    };
    g.set_rope_il(rope_il);
    // Whole-mirror f16 KV: set BEFORE the seed (the seed allocs + fills the mirror
    // at this dtype). Shared with the prefill/graph paths via the same helper.
    g.set_kv_mirror_f16(kv_mirror_f16_active(head_dim));
    cuda_sync_attn_kv(&mut g);
    g.bind_attn_kv(layer_idx, k_cache.as_ptr() as usize);
    // SAFETY: weight byte-slices outlive the call; host buffers are sized to the
    // dims (caller contract); the cache owns the stream + mirror.
    // (These per-layer blocks write their K/V rows into an f32 host cache themselves;
    // only the seed goes through the dtype-generic slab view.)
    let seeded = unsafe {
        g.seed_attn_mirror_f32(
            layer_idx,
            ck::HostKvRef::F32(&k_cache[..]),
            ck::HostKvRef::F32(&v_cache[..]),
            pos,
            n_kv_heads,
            head_dim,
            max_ctx,
            n_layers,
        )
    };
    let ok = unsafe {
        seeded
            && g.decode_attn_block_f32(
                (kq, qb.as_ptr() as usize, qb),
                (kk, kb.as_ptr() as usize, kb),
                (kv, vb.as_ptr() as usize, vb),
                (ko, ob.as_ptr() as usize, ob),
                attn_norm,
                post_norm,
                q_norm,
                k_norm,
                qkv_bias,
                inv_freq,
                hidden,
                h_norm2,
                k_buf,
                v_buf,
                n_heads,
                n_kv_heads,
                head_dim,
                d_model,
                pos,
                max_ctx,
                n_layers,
                layer_idx,
                rms_eps,
                window as i32,
                softcap,
                ffn_dev,
                upload_hidden,
                download_hidden,
                q4k_w4a8_enabled(),
            )
    };
    if ok {
        // Append this token's post-RoPE K/V into the host KV cache at `pos`
        // (head-major), so the host cache stays coherent for a later fallback /
        // the next seed. The device block already wrote the mirror + flashed.
        for h in 0..n_kv_heads {
            let dst = (h * max_ctx + pos) * head_dim;
            let src = h * head_dim;
            k_cache[dst..dst + head_dim].copy_from_slice(&k_buf[src..src + head_dim]);
            v_cache[dst..dst + head_dim].copy_from_slice(&v_buf[src..src + head_dim]);
        }
        // Count the hit (the A/B's engagement check reads this) + log the first.
        if DEV_ATTN_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
            if ffn_requested {
                tracing::info!(
                    "#2 on-device activation-residency ENGAGED — the whole dense \
                     layer (attention + FFN) runs GPU-resident (perf-gated verdict \
                     attn:dev_resident_block) (logged once)"
                );
            } else {
                tracing::info!(
                    "#2 on-device activation-residency attention ENGAGED — the whole \
                     attention block runs GPU-resident (perf-gated verdict \
                     attn:dev_resident_block) (logged once)"
                );
            }
        }
    }
    // (attention ran on device, dense FFN ran on device)
    (ok, ok && ffn_requested)
}

/// Device-resident PREFILL block — the batched (n_new-row) twin of
/// [`try_decode_attn_block_cuda_f32`]. Runs a whole dense layer (attention + the
/// dense SwiGLU FFN) for `n_new` prefill tokens GPU-resident, deleting the
/// per-GEMM H2D(x)/D2H(out) transfers that dominate prefill. Keeps the host F32
/// KV cache coherent: on success the block has drained the post-RoPE K/V
/// (transposed to head-major on device) into the layer's head-major host cache at
/// `[kv_len_base, kv_len_base+n_new)`, so a following decode (or a fallback)
/// reads a correct cache.
///
/// REQUIRES the full dense FFN to be device-dispatchable — if `dense_ffn` is
/// `Some` but any of its weights can't map to a CUDA packed kind, it declines
/// entirely (`(false, false)`) rather than running attention-only, so the caller
/// can treat `true` as "the WHOLE layer ran on device" and skip its host body.
/// A MoE layer passes `moe` instead of `dense_ffn` (its routed + shared experts run
/// in the block); `qkv_bias` adds the projection biases on the device. Under a
/// pipeline split the block runs on the layer's own GPU. Declines on a
/// non-dispatchable attention weight, no CUDA, or the perf gate off. Fail-soft: the cache method leaves `hidden`
/// untouched on any failure, so the caller re-runs the host layer from a
/// coherent `hidden`.
#[allow(clippy::too_many_arguments)]
pub fn try_prefill_attn_block_cuda_f32(
    w_q: &Tensor,
    w_k: &Tensor,
    w_v: &Tensor,
    w_o: &Tensor,
    attn_norm: &[f32],
    post_norm: &[f32],
    q_norm: Option<&[f32]>,
    k_norm: Option<&[f32]>,
    qkv_bias: Option<(&[f32], &[f32], &[f32])>,
    inv_freq: &[f32],
    hidden: &mut [f32],  // [n_new * d_model]
    h_norm2: &mut [f32], // [n_new * d_model] scratch
    // The layer's host head-major K / V cache (new columns written), f32 or f16.
    k_cache: ck::HostKv<'_>,
    v_cache: ck::HostKv<'_>,
    dense_ffn: Option<(&Tensor, &Tensor, &Tensor, usize)>,
    // A MoE layer's FFN (from [`make_step_moe`]) in place of the dense one.
    moe: Option<ck::StepMoe<'_>>,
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
    window: u32,
    softcap: f32,
    upload_hidden: bool,
    download_hidden: bool,
    // As [`try_decode_step_cuda_graph_f32`]'s: the block may leave the chunk's K/V rows
    // in the mirror, owed to `k_cache` / `v_cache`.
    lazy_kv: bool,
    // The RoPE pair layout of these layers' q / k rows: INTERLEAVED (2j, 2j + 1), a
    // llama-family GGUF's rows as stored (`LlamaConfig::rope_interleaved`), or half-split.
    rope_il: bool,
) -> (bool, bool) {
    if !dev_prefill_enabled() || !cuda_active() {
        return (false, false);
    }
    let (Some(kq), Some(kk), Some(kv), Some(ko)) = (
        dtype_to_packed_kind(w_q.dtype),
        dtype_to_packed_kind(w_k.dtype),
        dtype_to_packed_kind(w_v.dtype),
        dtype_to_packed_kind(w_o.dtype),
    ) else {
        return (false, false);
    };
    let (qb, kb, vb, ob) = (
        w_q.storage.as_bytes(),
        w_k.storage.as_bytes(),
        w_v.storage.as_bytes(),
        w_o.storage.as_bytes(),
    );
    // Build the device dense-FFN arg; a non-dispatchable FFN weight ⇒ decline the
    // whole layer (prefill is whole-layer-or-nothing — see the doc note).
    let ffn_requested = dense_ffn.is_some();
    let ffn_dev: Option<(
        (PackedKind, usize, &[u8]),
        (PackedKind, usize, &[u8]),
        (PackedKind, usize, &[u8]),
        usize,
    )> = dense_ffn.and_then(|(wg, wu, wd, d_ff)| {
        let kg = dtype_to_packed_kind(wg.dtype)?;
        let ku = dtype_to_packed_kind(wu.dtype)?;
        let kd = dtype_to_packed_kind(wd.dtype)?;
        let gb = wg.storage.as_bytes();
        let ub = wu.storage.as_bytes();
        let db = wd.storage.as_bytes();
        Some((
            (kg, gb.as_ptr() as usize, gb),
            (ku, ub.as_ptr() as usize, ub),
            (kd, db.as_ptr() as usize, db),
            d_ff,
        ))
    });
    if ffn_requested && ffn_dev.is_none() {
        return (false, false);
    }
    // The layer's own GPU under a pipeline split (its weights and K/V mirror live
    // there), else the default device. `hidden` resident on another stage's GPU comes
    // over through the host.
    let device = pipeline_layer_cuda_device(layer_idx).unwrap_or(CUDA_DEFAULT_DEVICE);
    let mut upload_hidden = upload_hidden;
    if !upload_hidden && PREFILL_HIDDEN_DEV.load(std::sync::atomic::Ordering::Relaxed) != device {
        if !fetch_resident_prefill_hidden_cuda_f32(hidden, n_new, d_model) {
            return (false, false);
        }
        upload_hidden = true;
    }
    let Some(cache) = cuda_cache_for(device) else {
        return (false, false);
    };
    let Ok(mut g) = cache.lock() else {
        return (false, false);
    };
    g.set_rope_il(rope_il);
    // The per-model prefill-GEMM selection (the same one every batched path makes).
    sync_cuda_prefill_flags(&mut g);
    // Tensor-core (fp16) vs scalar flash-attn for this block's attention.
    g.set_prefill_flash_tc(prefill_flash_tc_enabled());
    // Whole-mirror f16 KV: store the shared mirror as f16 (prefill writes it, both
    // prefill-TC and decode read it). Gated to 16-aligned head_dim + TC prefill.
    g.set_kv_mirror_f16(kv_mirror_f16_active(head_dim));
    cuda_sync_attn_kv(&mut g);
    // This GPU's mirrors are numbered within its pipeline stage, as decode numbers them.
    let (mirror_idx, mirror_layers) = pipeline_stage_local(layer_idx, n_layers, device);
    g.bind_attn_kv(mirror_idx, k_cache.addr());
    g.set_kv_lazy(lazy_kv && host_kv_lazy_enabled());
    let mut hmark = ck::phase_prof::host_mark();
    // SAFETY: weight byte-slices outlive the call; host buffers are sized to the
    // dims (caller contract); the cache owns the stream + mirror.
    let ok = unsafe {
        g.prefill_attn_block_f32(
            (kq, qb.as_ptr() as usize, qb),
            (kk, kb.as_ptr() as usize, kb),
            (kv, vb.as_ptr() as usize, vb),
            (ko, ob.as_ptr() as usize, ob),
            attn_norm,
            post_norm,
            q_norm,
            k_norm,
            qkv_bias,
            inv_freq,
            hidden,
            h_norm2,
            k_cache,
            v_cache,
            ffn_dev,
            moe.as_ref(),
            n_heads,
            n_kv_heads,
            head_dim,
            d_model,
            kv_len_base,
            n_new,
            max_ctx,
            mirror_layers,
            mirror_idx,
            rms_eps,
            window as i32,
            softcap,
            upload_hidden,
            download_hidden,
        )
    };
    g.set_kv_lazy(false);
    ck::phase_prof::host_lap(&mut hmark, 2);
    // The block leaves its K/V drain running into the host slabs (the next block's
    // submit, or the prefill forward's DecodeKvDrainGuard, joins it). A failed block's
    // layer is redone on the host into those same slabs: join it now.
    if !ok {
        g.join_decode_drain();
    } else if g.decode_drain_pending() && device < 32 {
        DECODE_DRAIN_PENDING.fetch_or(1 << device, std::sync::atomic::Ordering::AcqRel);
    }
    if ok {
        if !download_hidden {
            PREFILL_HIDDEN_DEV.store(device, std::sync::atomic::Ordering::Relaxed);
        }
        // The expert-usage learning sees the device-routed picks like the host ones.
        if let Some(m) = moe.as_ref() {
            let mut picks: Vec<(usize, f32)> = Vec::with_capacity(m.routing.top_k);
            for row in g.moe_prefill_take_ids().chunks(m.routing.top_k) {
                picks.clear();
                picks.extend(row.iter().map(|&e| (e as usize, 0.0)));
                record_routed_usage(&picks);
            }
        }
        // The block already drained the post-RoPE K/V into the host head-major KV
        // cache at [kv_len_base, kv_len_base+n_new) (device-side transpose + one
        // strided D2H), so the host cache matches what a later decode / fallback /
        // prefix snapshot expects with no host re-scatter here.
        if DEV_PREFILL_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
            tracing::info!(
                "device-resident PREFILL block ENGAGED — the whole dense layer \
                 (attention + FFN) runs GPU-resident for the prefill batch, keeping \
                 activations on device across every op (perf-gated verdict \
                 prefill:dev_resident_block) (logged once)"
            );
        }
    }
    (ok, ok && (ffn_requested || moe.is_some()))
}

/// The CUDA device whose prefill activation slab holds the cross-layer-resident
/// `hidden` (the last device-resident prefill block that kept it there).
static PREFILL_HIDDEN_DEV: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(CUDA_DEFAULT_DEVICE);

/// Feature 1b: the CUDA-GRAPH twin of [`try_decode_attn_block_cuda_f32`]. Runs
/// the IDENTICAL device-resident attention block, but via
/// `CudaMatvecCache::decode_attn_block_f32_graph` — the whole per-layer kernel
/// chain is captured into a `cudaGraph` and replayed as ONE launch, collapsing
/// the eager block's per-op launch+sync cost. Gated on its OWN perf verdict
/// (`dev_attn_cuda_graph_enabled` → `attn:dev_resident_block_cuda_graph`) AND
/// `cuda_active()`; returns `(false, false)` otherwise so the caller falls to
/// the eager CUDA block (itself gated), then the SYCL block, then the host path.
/// FAIL-SOFT end to end: a failed capture / launch inside the cache method falls
/// back to the eager block internally and returns false here, host buffers
/// untouched. Same preconditions as the eager block: no qkv bias, packed-quant
/// q/k/v/o, f32 KV. On success `hidden`/`h_norm2`/`k_buf`/`v_buf` are updated
/// exactly as the eager path leaves them and the host KV cache is appended.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn try_decode_attn_block_cuda_graph_f32(
    w_q: &Tensor,
    w_k: &Tensor,
    w_v: &Tensor,
    w_o: &Tensor,
    attn_norm: &[f32],
    post_norm: &[f32],
    q_norm: Option<&[f32]>,
    k_norm: Option<&[f32]>,
    // The layer's q / k / v biases (all three, or None).
    qkv_bias: Option<(&[f32], &[f32], &[f32])>,
    inv_freq: &[f32],
    hidden: &mut [f32],
    h_norm2: &mut [f32],
    k_buf: &mut [f32],
    v_buf: &mut [f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    dense_ffn: Option<(&Tensor, &Tensor, &Tensor, usize)>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_model: usize,
    pos: usize,
    max_ctx: usize,
    n_layers: usize,
    layer_idx: usize,
    rms_eps: f32,
    // Per-layer SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off).
    window: u32,
    softcap: f32,
    upload_hidden: bool,
    download_hidden: bool,
    // The RoPE pair layout of these layers' q / k rows: INTERLEAVED (2j, 2j + 1), a
    // llama-family GGUF's rows as stored (`LlamaConfig::rope_interleaved`), or half-split.
    rope_il: bool,
) -> (bool, bool) {
    if !dev_attn_cuda_graph_enabled() || !cuda_active() {
        return (false, false);
    }
    // Fail-closed on the whole-layer verdict: only fuse the dense FFN into the
    // captured graph where `layer:dev_resident_cuda_graph` passed. Otherwise drop
    // it to `None` → capture attention-only (the validated `attn:` arm) and let
    // the caller run the host FFN (`ffn_ran=false`). This stops the unvalidated
    // FFN-in-graph from running on the attention-only verdict alone.
    let dense_ffn = if dev_layer_cuda_graph_enabled() {
        dense_ffn
    } else {
        None
    };
    let (Some(kq), Some(kk), Some(kv), Some(ko)) = (
        dtype_to_packed_kind(w_q.dtype),
        dtype_to_packed_kind(w_k.dtype),
        dtype_to_packed_kind(w_v.dtype),
        dtype_to_packed_kind(w_o.dtype),
    ) else {
        return (false, false);
    };
    let (qb, kb, vb, ob) = (
        w_q.storage.as_bytes(),
        w_k.storage.as_bytes(),
        w_v.storage.as_bytes(),
        w_o.storage.as_bytes(),
    );
    // Device dense-FFN arg: only when asked AND all three weights are packed
    // (else attention-only; the caller runs the host FFN). Mirrors the eager fn.
    let ffn_dev: Option<(
        (PackedKind, usize, &[u8]),
        (PackedKind, usize, &[u8]),
        (PackedKind, usize, &[u8]),
        usize,
    )> = dense_ffn.and_then(|(wg, wu, wd, d_ff)| {
        let kg = dtype_to_packed_kind(wg.dtype)?;
        let ku = dtype_to_packed_kind(wu.dtype)?;
        let kd = dtype_to_packed_kind(wd.dtype)?;
        let gb = wg.storage.as_bytes();
        let ub = wu.storage.as_bytes();
        let db = wd.storage.as_bytes();
        Some((
            (kg, gb.as_ptr() as usize, gb),
            (ku, ub.as_ptr() as usize, ub),
            (kd, db.as_ptr() as usize, db),
            d_ff,
        ))
    });
    let ffn_requested = ffn_dev.is_some();
    let Some(cache) = cuda_cache() else {
        return (false, false);
    };
    let Ok(mut g) = cache.lock() else {
        return (false, false);
    };
    g.set_rope_il(rope_il);
    // Whole-mirror f16 KV: set BEFORE the seed (same shared-mirror dtype as the
    // eager/prefill paths); the captured graph then reads/writes an f16 mirror.
    g.set_kv_mirror_f16(kv_mirror_f16_active(head_dim));
    cuda_sync_attn_kv(&mut g);
    g.bind_attn_kv(layer_idx, k_cache.as_ptr() as usize);
    // Per-system Q4_K MMVQ rows choice (matvec:q4_k_rows4, LOSSLESS): push the process-
    // global override BEFORE capture so the graph records the chosen rows kernel.
    ck::set_q4k_rows(Some(if q4k_rows4_enabled() { 4 } else { 2 }));
    // Q4_K W4A8 decode matvecs (lossy, verdict-gated) are graph-capturable now; push
    // the decision BEFORE capture so the graph records it.
    g.set_q4k_w4a8_allowed(q4k_w4a8_enabled());
    // SAFETY: weight byte-slices outlive the call; host buffers are sized to the
    // dims (caller contract); the cache owns the stream + mirror. The graph
    // method seeds the mirror's prefill history then captures + replays the block.
    // (These per-layer blocks write their K/V rows into an f32 host cache themselves;
    // only the seed goes through the dtype-generic slab view.)
    let seeded = unsafe {
        g.seed_attn_mirror_f32(
            layer_idx,
            ck::HostKvRef::F32(&k_cache[..]),
            ck::HostKvRef::F32(&v_cache[..]),
            pos,
            n_kv_heads,
            head_dim,
            max_ctx,
            n_layers,
        )
    };
    let ok = unsafe {
        seeded
            && g.decode_attn_block_f32_graph(
                (kq, qb.as_ptr() as usize, qb),
                (kk, kb.as_ptr() as usize, kb),
                (kv, vb.as_ptr() as usize, vb),
                (ko, ob.as_ptr() as usize, ob),
                attn_norm,
                post_norm,
                q_norm,
                k_norm,
                qkv_bias,
                inv_freq,
                hidden,
                h_norm2,
                k_buf,
                v_buf,
                n_heads,
                n_kv_heads,
                head_dim,
                d_model,
                pos,
                max_ctx,
                n_layers,
                layer_idx,
                rms_eps,
                window as i32,
                softcap,
                ffn_dev,
                upload_hidden,
                download_hidden,
            )
    };
    if ok {
        // Append this token's post-RoPE K/V into the host KV cache at `pos`
        // (head-major) — identical bookkeeping to the eager path.
        for h in 0..n_kv_heads {
            let dst = (h * max_ctx + pos) * head_dim;
            let src = h * head_dim;
            k_cache[dst..dst + head_dim].copy_from_slice(&k_buf[src..src + head_dim]);
            v_cache[dst..dst + head_dim].copy_from_slice(&v_buf[src..src + head_dim]);
        }
        if DEV_ATTN_GRAPH_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
            tracing::info!(
                "Feature 1b CUDA-graph on-device activation-residency attention \
                 ENGAGED — the whole decode attention block is captured into a \
                 cudaGraph and replayed as ONE launch per layer (perf-gated \
                 verdict attn:dev_resident_block_cuda_graph) (logged once)"
            );
        }
    }
    (ok, ok && ffn_requested)
}

/// T2 (B1) — build one dense layer's [`ck::StepLayer`] from its weight Tensors +
/// norm slices for the whole-decode-step graph. `None` if any weight isn't a
/// packed CUDA kind, or the dense FFN is absent (⇒ the caller declines the step
/// graph for this model). Borrows the Tensor bytes + norm slices for the call.
#[allow(clippy::too_many_arguments)]
pub fn make_step_layer<'a>(
    w_q: &'a Tensor,
    w_k: &'a Tensor,
    w_v: &'a Tensor,
    w_o: &'a Tensor,
    dense_ffn: Option<(&'a Tensor, &'a Tensor, &'a Tensor, usize)>,
    attn_norm: &'a [f32],
    post_norm: &'a [f32],
    q_norm: Option<&'a [f32]>,
    k_norm: Option<&'a [f32]>,
    inv_freq: &'a [f32],
    window: u32,
    softcap: f32,
) -> Option<ck::StepLayer<'a>> {
    let (wg, wu, wd, d_ff) = dense_ffn?;
    let dense = Some((
        packed_weight(wg)?,
        packed_weight(wu)?,
        packed_weight(wd)?,
        d_ff,
    ));
    make_step_layer_with(
        w_q, w_k, w_v, w_o, None, dense, None, attn_norm, post_norm, q_norm, k_norm, inv_freq,
        window, softcap,
    )
}

/// `(kind, key, bytes)` of a packed CUDA weight — the form the step graph takes —
/// or `None` for a dtype the CUDA matvecs don't take.
fn packed_weight(t: &Tensor) -> Option<(PackedKind, usize, &[u8])> {
    let b = t.storage.as_bytes();
    Some((dtype_to_packed_kind(t.dtype)?, b.as_ptr() as usize, b))
}

/// `(key, bytes)` of an f32 tensor (router rows, gate rows) for the step graph.
fn f32_weight(t: &Tensor) -> Option<(usize, &[u8])> {
    if t.dtype != Dtype::F32 {
        return None;
    }
    let b = t.storage.as_bytes();
    Some((b.as_ptr() as usize, b))
}

/// [`make_step_layer`] for any layer: the q/k/v biases (all three or none), and the FFN
/// as dense SwiGLU or MoE (exactly one). `None` for a weight the step graph can't take.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn make_step_layer_with<'a>(
    w_q: &'a Tensor,
    w_k: &'a Tensor,
    w_v: &'a Tensor,
    w_o: &'a Tensor,
    qkv_bias: Option<(&'a [f32], &'a [f32], &'a [f32])>,
    dense_ffn: Option<(
        (PackedKind, usize, &'a [u8]),
        (PackedKind, usize, &'a [u8]),
        (PackedKind, usize, &'a [u8]),
        usize,
    )>,
    moe: Option<ck::StepMoe<'a>>,
    attn_norm: &'a [f32],
    post_norm: &'a [f32],
    q_norm: Option<&'a [f32]>,
    k_norm: Option<&'a [f32]>,
    inv_freq: &'a [f32],
    window: u32,
    softcap: f32,
) -> Option<ck::StepLayer<'a>> {
    if dense_ffn.is_some() == moe.is_some() {
        return None;
    }
    Some(ck::StepLayer {
        wq: packed_weight(w_q)?,
        wk: packed_weight(w_k)?,
        wv: packed_weight(w_v)?,
        wo: packed_weight(w_o)?,
        dense_ffn,
        attn_norm,
        post_norm,
        q_norm,
        k_norm,
        qkv_bias,
        moe,
        inv_freq,
        window: window as i32,
        softcap,
    })
}

/// Whether the decode step graph takes MoE layers: the `step:moe` parity verdict
/// (fail-closed); `RUSTLLAMA_DEV_STEP_MOE=0|1` overrides it for A/B.
fn step_moe_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| verdict_gate("RUSTLLAMA_DEV_STEP_MOE", rustllama_tuner::VERDICT_STEP_MOE))
}

/// A MoE layer's FFN for the decode step graph ([`ck::StepMoe`]): the router (f32),
/// the whole `[n_exp, ..]` expert tensors (each expert goes to the device as its own
/// matrix — the copy the per-expert matvec path uses — so the step needs room for all
/// of them), the routing policy, and the shared expert with its optional sigmoid gate
/// row. `None` when something is outside what the device step takes — the `step:moe`
/// verdict off, group-limited routing, a non-f32 router or gate row, an expert kind
/// without a step kernel, ... — and the caller keeps the host path.
#[allow(clippy::too_many_arguments)]
pub fn make_step_moe<'a>(
    router: &'a Tensor,
    spec: &crate::moe::RouterSpec,
    sel_bias: Option<&'a [f32]>,
    gate_exps: &'a Tensor,
    up_exps: &'a Tensor,
    down_exps: &'a Tensor,
    n_exp: usize,
    top_k: usize,
    d_ff: usize,
    shared: Option<(&'a Tensor, &'a Tensor, &'a Tensor)>,
    shared_gate: Option<&'a Tensor>,
    d_model: usize,
    // `Some(layer)`: the layer's routed experts stay on the host (the model's
    // `LlamaModel::moe_host_expert_layer`): the decode step's host hook runs them; in
    // prefill they are staged (`cuda_moe_stream_prefill`).
    host: Option<u32>,
) -> Option<ck::StepMoe<'a>> {
    if !step_moe_enabled() {
        return None;
    }
    if spec.n_group > 1 && spec.topk_group >= 1 && spec.topk_group < spec.n_group {
        return None; // group-limited routing (DeepSeek-V3): host path
    }
    let shared = match shared {
        Some((g, u, d)) => {
            // The shared expert's width is its gate's row count (Qwen2-MoE: wider
            // than a routed expert).
            let w = crate::moe::shared_expert_width(g, d_model);
            Some((packed_weight(g)?, packed_weight(u)?, packed_weight(d)?, w))
        }
        None => None,
    };
    let sel_bias = sel_bias.map(|b| {
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(b.as_ptr() as *const u8, std::mem::size_of_val(b))
        };
        (bytes.as_ptr() as usize, bytes)
    });
    Some(ck::StepMoe {
        routing: ck::MoeRouting {
            n_exp,
            top_k,
            sigmoid: matches!(spec.gating, crate::moe::GatingFunc::Sigmoid),
            norm_topk: spec.norm_topk,
            weights_scale: spec.weights_scale,
        },
        router: f32_weight(router)?,
        sel_bias,
        gate_exps: packed_weight(gate_exps)?,
        up_exps: packed_weight(up_exps)?,
        down_exps: packed_weight(down_exps)?,
        d_ff,
        shared,
        shared_gate: match shared_gate {
            Some(t) => Some(f32_weight(t)?),
            None => None,
        },
        host,
    })
}

/// Rows from which a host-expert MoE layer's prefill streams the layer's experts to the
/// GPU instead of running them on the CPU (`RUSTLLAMA_MOE_STREAM_MIN_ROWS`, default 64;
/// 0 = always, a huge value = never). A layer's experts cross PCIe once a chunk
/// (Qwen1.5-MoE: 346 MB, ~29 ms at Gen3 x16) where the CPU's grouped expert GEMMs cost
/// ~0.4 ms a row at long chunks and more at short ones.
fn moe_stream_min_rows() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("RUSTLLAMA_MOE_STREAM_MIN_ROWS")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(64)
    })
}

/// Whether the device prefill block streams host-expert layer `m`'s experts
/// ([`ck::StepMoe::host`]) for a chunk of `n_rows`: enough rows, a CUDA device-resident
/// prefill, the staging buffer (the loaded models' claims, [`cuda_claim_moe_stage`]) and
/// every expert launch grouped + device-sorted under this process's verdicts. `false` =
/// the caller runs the layer's FFN on the host after the block's attention.
pub fn cuda_moe_stream_prefill(
    m: &ck::StepMoe<'_>,
    d_model: usize,
    n_rows: usize,
    layer_idx: usize,
) -> bool {
    if m.host.is_none() || n_rows < moe_stream_min_rows() || !dev_prefill_enabled() {
        return false;
    }
    if !cuda_active() {
        return false;
    }
    let device = pipeline_layer_cuda_device(layer_idx).unwrap_or(CUDA_DEFAULT_DEVICE);
    // Read before the cache lock (a claim takes them in the other order).
    let (claimed, direct) = moe_stage_claimed(device);
    let Some(cache) = cuda_cache_for(device) else {
        return false;
    };
    let Ok(mut g) = cache.lock() else {
        return false;
    };
    // A cache release with nothing loaded (`release_all`) frees the buffer; the live
    // claims get it back here.
    if g.moe_stage_bytes() < claimed && !g.reserve_moe_stage(claimed, direct) {
        return false;
    }
    // The flags the block sets before it runs (try_prefill_attn_block_cuda_f32).
    sync_cuda_prefill_flags(&mut g);
    g.moe_stage_ready(m, d_model)
}

/// Size CUDA `device`'s staging buffer for host-expert MoE layers' prefill (`bytes` =
/// the largest claim on it, [`ck::moe_stage_need`]; 0 frees it). `direct`: every
/// claimant's experts are page-locked (else a stager bounces them, see
/// `ck::CudaMatvecCache::reserve_moe_stage`). `false` = no room (or no CUDA).
fn cuda_reserve_moe_stage(device: u32, bytes: usize, direct: bool) -> bool {
    if !cuda_active() {
        return bytes == 0;
    }
    let Some(cache) = cuda_cache_for(device) else {
        return false;
    };
    let Ok(mut g) = cache.lock() else {
        return false;
    };
    g.reserve_moe_stage(bytes, direct)
}

/// CUDA `device`'s staging buffer bytes now held (0 = none; its cache is not created).
fn cuda_moe_stage_bytes_on(device: u32) -> usize {
    if !cuda_active() {
        return 0;
    }
    let cache = if device == CUDA_DEFAULT_DEVICE {
        cuda_cache()
    } else {
        CUDA_CACHE_MAP.get().and_then(|m| {
            m.lock()
                .ok()
                .and_then(|g| g.get(&device).copied().flatten())
        })
    };
    cache
        .and_then(|c| c.lock().ok().map(|g| g.moe_stage_bytes()))
        .unwrap_or(0)
}

/// CUDA `device`'s staging buffer bytes now held (0 = none): the engine's expert
/// placement counts them as free on that device, since a new claim reuses the buffer.
pub fn cuda_moe_stage_bytes(device: u32) -> usize {
    cuda_moe_stage_bytes_on(device)
}

/// Wait until no MoE staging copy reads host memory any more, on every CUDA device (see
/// `ck::CudaMatvecCache::moe_stage_quiesce`) — before a model whose experts were staged
/// goes away.
pub fn cuda_moe_stage_quiesce() {
    if !cuda_active() {
        return;
    }
    for c in cuda_caches_built() {
        if let Ok(mut g) = c.lock() {
            g.moe_stage_quiesce();
        }
    }
}

/// Devices (bit = CUDA index) whose last decode step left its K/V scatter running.
static DECODE_DRAIN_PENDING: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Wait for every decode step's K/V scatter into the host caches (see
/// [`try_decode_step_cuda_graph_f32`]'s `defer_kv_scatter`).
pub fn cuda_join_decode_drains() {
    let mut m = DECODE_DRAIN_PENDING.swap(0, std::sync::atomic::Ordering::AcqRel);
    while m != 0 {
        let dev = m.trailing_zeros();
        m &= m - 1;
        if let Some(c) = cuda_cache_for(dev) {
            if let Ok(mut g) = c.lock() {
                g.join_decode_drain();
            }
        }
    }
}

/// Held by a decode forward that lets its steps defer their K/V scatter, and by the
/// prefill forward whose device-resident blocks leave their K/V drain running: dropping
/// it (on every exit path) waits for them, so nothing outside the forward sees a host
/// cache being written.
pub struct DecodeKvDrainGuard;

impl Drop for DecodeKvDrainGuard {
    fn drop(&mut self) {
        cuda_join_decode_drains();
        // A forward that left the layer loop early with SYCL / Metal layers still
        // chained: their K / V rows reach the host cache here (the residual is dropped).
        sycl_decode_chain_drain(None);
        mlx_decode_chain_drain(None);
    }
}

/// T2 (B1) — drive the whole-decode-step CUDA graph for all dense `layers`. Gated
/// AND with the two per-layer graph verdicts + `cuda_active()` + no-streaming;
/// fail-closed ⇒ `false` ⇒ the caller runs the existing per-layer ladder. On
/// `true` the host KV caches + `hidden` are synced from the device (one launch +
/// one sync replaced the per-layer flood). Correctness is the per-layer graph's
/// (identical kernels), graded on-device by `doctor --cuda-parity`.
#[allow(clippy::too_many_arguments)]
pub fn try_decode_step_cuda_graph_f32(
    layers: &[ck::StepLayer],
    hidden: &mut [f32],
    k_caches: &mut [ck::HostKv<'_>],
    v_caches: &mut [ck::HostKv<'_>],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_model: usize,
    pos: usize,
    max_ctx: usize,
    rms_eps: f32,
    // The CUDA device that runs these layers, and whether this call is one stage of a
    // pipeline split (the staged driver: `layers` is the stage's run of layers, its
    // caches are that run's, and `device` is the stage's GPU). `(0, false)` = the
    // whole model on the default device.
    device: u32,
    staged: bool,
    // The caller holds a [`DecodeKvDrainGuard`] until it is done with the host caches:
    // the step may leave its K/V scatter into them running on the drain helper.
    defer_kv_scatter: bool,
    // The caller tracks host slabs that lag the device (see [`host_kv_lazy_enabled`]):
    // the step may leave this token's rows in the mirrors, owed to the slabs — the
    // caller marks them (`KvSlabs::mark_device_owed`) BEFORE the call, and its next
    // host reader brings the rows down (`cuda_kv_lazy_sync`).
    lazy_kv: bool,
    // The RoPE pair layout of these layers' q / k rows: INTERLEAVED (2j, 2j + 1), a
    // llama-family GGUF's rows as stored (`LlamaConfig::rope_interleaved`), or half-split.
    rope_il: bool,
    // The routed experts of the host-expert layers (`StepMoe::host`) — required when
    // any layer has them.
    host_moe: Option<ck::HostMoeFn<'_>>,
) -> bool {
    // Gate on the STEP verdict alone (+ cuda_active + not-streaming). The step
    // graph is SELF-CONTAINED — it captures the full attn+FFN chain itself
    // (`issue_layer_chain`) and its own `step:dev_resident_cuda_graph` parity+perf
    // probe validates the whole step, so the separate per-layer `attn:` / `layer:`
    // verdicts are redundant here. Requiring them also BLOCKED the on-pod A/B:
    // `dev_layer_cuda_graph_enabled()` has no force and its FFN-in-graph verdict is
    // fail-closed, so `RUSTLLAMA_DEV_STEP_GRAPH=1` could never actually engage.
    let gate = if staged {
        dev_step_cuda_graph_allowed()
    } else {
        dev_step_cuda_graph_enabled()
    };
    if !gate || !cuda_active() || stream_window() != 0 {
        return false;
    }
    let mut hmark = ck::phase_prof::host_mark();
    let Some(cache) = cuda_cache_for(device) else {
        return false;
    };
    let Ok(mut g) = cache.lock() else {
        return false;
    };
    g.set_rope_il(rope_il);
    // Whole-mirror f16 KV: same shared-mirror dtype as the other block paths (the
    // step graph seeds + writes + reads the mirror through `issue_layer_chain`).
    g.set_kv_mirror_f16(kv_mirror_f16_active(head_dim));
    if KV_MIRROR_REBUILD_PROBE.load(std::sync::atomic::Ordering::Relaxed) {
        // Tuner probe: treat the host cache as replaced, so every layer's mirror is
        // re-seeded from it below.
        usm_attn_kv_epoch_bump();
    }
    cuda_sync_attn_kv(&mut g);
    for (i, kc) in k_caches.iter().enumerate() {
        g.bind_attn_kv(i, kc.addr());
    }
    // Select the software-pipelined decode-flash kernel per the on-device verdict,
    // BEFORE the first capture so the graph records the chosen kernel (the pipe win
    // lands here, in the captured graph). Idempotent re-push each token; robust across
    // model reloads that re-capture the graph.
    ck::set_decode_attn_pipeline(Some(decode_attn_pipeline_enabled()));
    // Split-KV FUSED decode takes precedence over the pipe kernel when its verdicts
    // pass (the .cu dpos entry orders the split branch first); push it the same way,
    // BEFORE capture, so the graph records it (and `ensure_fd_scratch` — run inside
    // `decode_step_graph_f32` pre-capture — sees the override and allocates the scratch).
    ck::set_decode_attn_split_fused(Some(decode_attn_split_fused_enabled()));
    // GQA-group-shared split-KV decode flash takes precedence over the split-fused
    // kernel for a real-GQA model when its verdicts pass (the .cu dpos entry orders the
    // GQA branch first). Pushed the same way BEFORE capture so the graph records it and
    // `ensure_fd_scratch` sizes the (larger, kv-head-split) partials scratch.
    ck::set_decode_flash_gqa(Some(decode_flash_gqa_enabled()));
    // float4 + depth-2 pipelined split-KV decode flash: TOP precedence among the decode-
    // flash kernels (the .cu dpos entry orders the pipe4 branch first). Pushed before
    // capture so the graph records it; shares the split-fused scratch (no extra alloc).
    ck::set_decode_flash_pipe4(Some(decode_flash_pipe4_enabled()));
    // Per-system Q4_K MMVQ rows choice (matvec:q4_k_rows4, LOSSLESS): pushed before
    // capture so the graph records the chosen rows kernel.
    ck::set_q4k_rows(Some(if q4k_rows4_enabled() { 4 } else { 2 }));
    // Q4_K W4A8 decode matvecs (lossy, verdict-gated): pushed before capture likewise.
    g.set_q4k_w4a8_allowed(q4k_w4a8_enabled());
    g.set_decode_scatter_async(defer_kv_scatter);
    g.set_kv_lazy(lazy_kv && host_kv_lazy_enabled());
    let ok = unsafe {
        g.decode_step_graph_f32_host(
            layers, hidden, k_caches, v_caches, n_heads, n_kv_heads, head_dim, d_model, pos,
            max_ctx, rms_eps, host_moe,
        )
    };
    g.set_kv_lazy(false);
    g.set_decode_scatter_async(false);
    if g.decode_drain_pending() && device < 32 {
        DECODE_DRAIN_PENDING.fetch_or(1 << device, std::sync::atomic::Ordering::AcqRel);
    }
    ck::phase_prof::host_lap(&mut hmark, 9);
    if ok {
        note_dev_step_hit();
        static HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
            tracing::info!(
                "T2 whole-decode-step CUDA graph ENGAGED — all dense layers captured \
                 into ONE cudaGraph + replayed as ONE launch + ONE sync per token \
                 (verdict step:dev_resident_cuda_graph) (logged once)"
            );
        }
    }
    ok
}

/// T-prefill-graph: run the WHOLE PREFILL STEP (all dense layers of one chunk) via
/// the captured prefill CUDA graph — `CudaMatvecCache::prefill_step_graph_f32`
/// behind the gate. On success `hidden` holds the post-stack residual (all n_new
/// rows, drained to host) and every layer's host head-major KV cache is populated
/// (drained from the device mirror after the single launch), so the caller SKIPS
/// its per-layer prefill loop entirely. Returns `false` (caller runs the eager
/// per-layer prefill block / host path, buffers untouched) unless: the correctness
/// + perf verdicts (or the force/env) are on, CUDA is active, not streaming,
/// `kv_len_base == 0`, and every layer is dense + f32-KV-dispatchable. Fail-soft:
/// any capture/launch error inside the method returns false with no corruption.
#[allow(clippy::too_many_arguments)]
pub fn try_prefill_step_cuda_graph_f32(
    layers: &[ck::StepLayer],
    hidden: &mut [f32],
    k_caches: &mut [ck::HostKv<'_>],
    v_caches: &mut [ck::HostKv<'_>],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_model: usize,
    kv_len_base: usize,
    n_new: usize,
    max_ctx: usize,
    rms_eps: f32,
    // The RoPE pair layout of these layers' q / k rows: INTERLEAVED (2j, 2j + 1), a
    // llama-family GGUF's rows as stored (`LlamaConfig::rope_interleaved`), or half-split.
    rope_il: bool,
) -> bool {
    if !prefill_step_cuda_graph_enabled() || !cuda_active() || stream_window() != 0 {
        return false;
    }
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut g) = cache.lock() else {
        return false;
    };
    g.set_rope_il(rope_il);
    // Respect the active shared-mirror dtype: if an f16 KV mirror is active (the
    // decode path reads it as f16), the prefill graph DECLINES internally (it is
    // f32-mirror only) and the eager prefill block — which handles f16 — runs, so
    // the mirror dtype never mismatches what decode expects.
    g.set_kv_mirror_f16(kv_mirror_f16_active(head_dim));
    cuda_sync_attn_kv(&mut g);
    for (i, kc) in k_caches.iter().enumerate() {
        g.bind_attn_kv(i, kc.addr());
    }
    // Same batched device-I/O GEMM selection the eager prefill block makes, so the
    // captured GEMMs take the per-model-verdict-selected path, incl. the 64x128
    // fragment-direct tile (its override must be set before capture).
    sync_cuda_prefill_flags(&mut g);
    // And the FP16 tensor-core flash-attn selection — WITHOUT this the captured chain
    // would fall back to the ~2.7x-slower scalar flash while the eager block uses TC,
    // which alone made the graph a net prefill REGRESSION in the first on-pod A/B.
    g.set_prefill_flash_tc(prefill_flash_tc_enabled());
    let ok = unsafe {
        g.prefill_step_graph_f32(
            layers,
            hidden,
            k_caches,
            v_caches,
            n_heads,
            n_kv_heads,
            head_dim,
            d_model,
            kv_len_base,
            n_new,
            max_ctx,
            rms_eps,
        )
    };
    if ok {
        note_prefill_step_hit();
        static HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
            tracing::info!(
                "T-prefill-graph whole-PREFILL-step CUDA graph ENGAGED — all dense \
                 layers' batched attention+FFN chain captured into ONE cudaGraph + \
                 replayed as ONE launch + ONE sync for the chunk (verdict \
                 prefill:step_cuda_graph) (logged once)"
            );
        }
    }
    ok
}

/// Whether the Feature-1a SYCL device-resident DECODE attention block is enabled.
/// The SYCL twin of [`dev_attn_enabled`]: **AUTOMATIC, no env var** — perf-gated
/// on verdict [`VERDICT_ATTN_DEV_RESIDENT_BLOCK_SYCL`] (persisted by the SYCL arm
/// of `tune --dev-attn`). The tuner's per-arm force override (shared with the CUDA
/// block via `DEV_ATTN_FORCE`) short-circuits the verdict so the A/B drives both
/// arms. Fail-closed: unmeasured / not-a-win ⇒ off (the per-op SYCL path runs).
/// The block is already correctness-validated (`doctor --sycl-parity`), so the
/// gate is purely perf.
fn dev_attn_sycl_enabled() -> bool {
    // PP-2: off under a multi-device pipeline split (defense-in-depth for the
    // future SYCL pipeline phase — the resident block pins `hidden` on one USM
    // device across the layer).
    if pipeline_active() {
        return false;
    }
    match DEV_ATTN_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_SYCL))
}

/// Whether a device-resident DECODE attention block can run on this host at all
/// — read by `tune --dev-attn` to decide whether to load the model for the A/B.
/// True on an active NVIDIA GPU (the #2 CUDA block) OR an active SYCL/USM GPU
/// (the Feature-1a block) OR an active Apple Metal/MLX GPU (the Feature-1c
/// block). The `tune` arm forces the path on and confirms it engaged via
/// `dev_attn_hits`, so this only needs to gate "is any such path even possible
/// here".
pub fn dev_attn_capable() -> bool {
    cuda_active() || usm_attn_enabled() || mlx_active()
}

/// The device blocks' format of a weight dtype — one numbering for every backend
/// (`BlockFmt`, emitted to the kernels as `rsl_formats.h`).
fn block_fmt(dtype: Dtype) -> Option<BlockFmt> {
    dtype_to_packed_kind(dtype).and_then(BlockFmt::of_packed_kind)
}

/// The SYCL blocks' formats past Q4_K / Q8_0 / Q6_K (codes 3..): these run the generic
/// sub-group matvec (`RslMmvqGen`) and tiled GEMM (`rsl_gemm_tiled<RslDeq*>`), graded per
/// format by the `matvec:<fmt>` / `matvecb:<fmt>` probes (the same kernels the single-row /
/// batched FFIs run).
fn sycl_block_gen_formats() -> impl Iterator<Item = BlockFmt> {
    BlockFmt::ALL[BlockFmt::Q4_0 as usize..].iter().copied()
}

/// The C++ blocks' weight format code of a packed quant `Dtype` + its block length (the
/// K alignment), before any verdict: Q4_K / Q8_0 / Q6_K and [`sycl_block_gen_formats`].
fn sycl_block_weight_code(dtype: Dtype) -> Option<(i32, usize)> {
    block_fmt(dtype).map(|f| (f.code(), f.block_len()))
}

/// Bit `c` = block code `c` may run in the SYCL decode block (`prefill == false`: its
/// sub-group matvec passed `matvec:<fmt>`) or prefill block (its tiled GEMM passed
/// `matvecb:<fmt>`). Q4_K / Q8_0 / Q6_K are graded by the blocks' own probes. Fail-closed.
fn sycl_block_codes_ok(prefill: bool) -> u32 {
    static DEC: OnceLock<u32> = OnceLock::new();
    static PF: OnceLock<u32> = OnceLock::new();
    let (cell, probe) = if prefill {
        (&PF, "matvecb")
    } else {
        (&DEC, "matvec")
    };
    *cell.get_or_init(|| {
        sycl_block_gen_formats().fold(0b111, |m, f| {
            if kernel_verdict(&format!("{probe}:{}", f.name())) {
                m | (1 << f.code())
            } else {
                m
            }
        })
    })
}

/// Feature-1a weight-format support gate: the decode block's format code + K alignment
/// of a weight (`sycl_block_weight_code`, where its matvec is verdict-enabled). `None` =
/// a format the device-resident block doesn't dispatch (the caller then declines → the
/// per-op SYCL/CPU ladder runs).
fn sycl_block_weight_kind(dtype: Dtype) -> Option<(i32, usize)> {
    sycl_block_weight_code(dtype).filter(|&(c, _)| sycl_block_codes_ok(false) & (1 << c) != 0)
}

/// The prefill block's twin of [`sycl_block_weight_kind`] (its tiled GEMM's verdict).
fn sycl_prefill_weight_kind(dtype: Dtype) -> Option<(i32, usize)> {
    sycl_block_weight_code(dtype).filter(|&(c, _)| sycl_block_codes_ok(true) & (1 << c) != 0)
}

/// Resolve a weight tensor to a live USM pointer for the device-resident block:
/// a preloaded `SyclUsm` pointer when present, else a cached packed-USM upload
/// (keyed on the host bytes' address, uploaded once). `None` ⇒ the upload was
/// declined (budget / alloc) and the caller must fall back. Mirrors the pointer
/// resolution in `try_matvec_tensor_usm_f32`.
fn resolve_block_weight_usm(ctx: &mut UsmAttnContext, w: &Tensor) -> Option<*const u8> {
    if let Some(p) = w.storage.sycl_usm_ptr() {
        return Some(p);
    }
    let wb = as_bytes(w);
    let key = wb.as_ptr() as usize;
    let is_mmap = w.storage.mmap_borrowed_ptr_len().is_some();
    if !ctx.cache_packed_weight(key, wb.len(), wb, is_mmap) {
        return None;
    }
    Some(ctx.packed_weight_cache[&key].as_ptr())
}

/// One host K/V slab as a device block reads it: f32, or f16 bits (`kv_dtype = "f16"`).
#[derive(Clone, Copy)]
pub enum KvSrc<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
}

impl KvSrc<'_> {
    fn len(&self) -> usize {
        match self {
            KvSrc::F32(s) => s.len(),
            KvSrc::F16(s) => s.len(),
        }
    }
}

/// A layer's host K/V slabs (head-major `[n_kv_heads][max_ctx][head_dim]`), as the SYCL
/// and Metal per-layer device blocks seed their mirrors from them and write each token's
/// rows back: f32, or f16 bits (`KvLayer::Half { bf16: false }`). They took f32 alone, so
/// a model whose K/V type is f16 ran its attention on the CPU there (Qwen3-0.6B Q8_0 on
/// an Iris Xe: ~11 tok/s decode vs 33-37). An f16 row is written as `half`'s
/// round-to-nearest-even of the block's f32 row — what the host attention path writes,
/// and what the SYCL f16 mirror holds.
pub enum HostKvRows<'a> {
    F32 {
        k: &'a mut [f32],
        v: &'a mut [f32],
    },
    F16 {
        k: &'a mut [u16],
        v: &'a mut [u16],
    },
    /// f16 slabs the GPU blocks attend over IN PLACE — shared USM on an integrated SYCL GPU
    /// ([`sycl_unified_kv`]), or no-copy Metal buffers on Apple ([`mlx_unified_kv`]): the
    /// SYCL / Metal decode and prefill blocks take THESE as their K/V mirror and write each
    /// token's rows into them — no mirror of their own, no seed, no write-back. Every other
    /// reader takes them as [`Self::F16`] (host-addressable f16 memory).
    Dev16 {
        k: &'a mut [u16],
        v: &'a mut [u16],
    },
    /// f32 slabs the Metal blocks attend over in place ([`mlx_unified_kv`]), as
    /// [`Self::Dev16`]. Every other reader takes them as [`Self::F32`].
    Dev32 {
        k: &'a mut [f32],
        v: &'a mut [f32],
    },
}

/// [`HostKvRows`] as raw pointers, for a layer the SYCL decode chain writes back later.
#[derive(Clone, Copy)]
enum HostKvRaw {
    F32(*mut f32, *mut f32),
    F16(*mut u16, *mut u16),
    /// The rows are already in the slab (the block's mirror): nothing to write back.
    Dev,
}

impl HostKvRows<'_> {
    pub fn reborrow(&mut self) -> HostKvRows<'_> {
        match self {
            HostKvRows::F32 { k, v } => HostKvRows::F32 { k, v },
            HostKvRows::F16 { k, v } => HostKvRows::F16 { k, v },
            HostKvRows::Dev16 { k, v } => HostKvRows::Dev16 { k, v },
            HostKvRows::Dev32 { k, v } => HostKvRows::Dev32 { k, v },
        }
    }

    fn src(&self) -> (KvSrc<'_>, KvSrc<'_>) {
        match self {
            HostKvRows::F32 { k, v } | HostKvRows::Dev32 { k, v } => (KvSrc::F32(k), KvSrc::F32(v)),
            HostKvRows::F16 { k, v } | HostKvRows::Dev16 { k, v } => (KvSrc::F16(k), KvSrc::F16(v)),
        }
    }

    /// The slabs ARE the Metal blocks' K/V mirror ([`Self::Dev32`] / [`Self::Dev16`] under
    /// [`mlx_unified_kv`]): their pointers, and whether they are f16.
    fn mlx_mirror(&mut self) -> Option<(*mut std::ffi::c_void, *mut std::ffi::c_void, bool)> {
        if !mlx_unified_kv() {
            return None;
        }
        match self {
            HostKvRows::Dev32 { k, v } => {
                Some((k.as_mut_ptr().cast(), v.as_mut_ptr().cast(), false))
            }
            HostKvRows::Dev16 { k, v } => {
                Some((k.as_mut_ptr().cast(), v.as_mut_ptr().cast(), true))
            }
            _ => None,
        }
    }

    /// The slabs ARE the SYCL blocks' K/V mirror ([`Self::Dev16`] under
    /// [`sycl_unified_kv`]): their pointers.
    fn dev_mirror(&mut self) -> Option<(*mut u16, *mut u16)> {
        if !sycl_unified_kv() {
            return None;
        }
        match self {
            HostKvRows::Dev16 { k, v } => Some((k.as_mut_ptr(), v.as_mut_ptr())),
            _ => None,
        }
    }

    /// Both slabs hold at least `n` elements.
    fn holds(&self, n: usize) -> bool {
        let (k, v) = self.src();
        k.len() >= n && v.len() >= n
    }

    fn raw(&mut self) -> HostKvRaw {
        match self {
            HostKvRows::F32 { k, v } => HostKvRaw::F32(k.as_mut_ptr(), v.as_mut_ptr()),
            HostKvRows::F16 { k, v } => HostKvRaw::F16(k.as_mut_ptr(), v.as_mut_ptr()),
            HostKvRows::Dev16 { .. } | HostKvRows::Dev32 { .. } => HostKvRaw::Dev,
        }
    }

    /// Write one token's K and V rows (`k_row` / `v_row`: `n_kv_heads · head_dim`, head
    /// after head) at `pos`.
    fn write_token(
        &mut self,
        k_row: &[f32],
        v_row: &[f32],
        pos: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_ctx: usize,
    ) {
        for h in 0..n_kv_heads {
            let dst = (h * max_ctx + pos) * head_dim;
            let s = h * head_dim..(h + 1) * head_dim;
            match self {
                HostKvRows::F32 { k, v } | HostKvRows::Dev32 { k, v } => {
                    k[dst..dst + head_dim].copy_from_slice(&k_row[s.clone()]);
                    v[dst..dst + head_dim].copy_from_slice(&v_row[s]);
                }
                HostKvRows::F16 { k, v } | HostKvRows::Dev16 { k, v } => {
                    for (d, &x) in k[dst..dst + head_dim].iter_mut().zip(&k_row[s.clone()]) {
                        *d = half::f16::from_f32(x).to_bits();
                    }
                    for (d, &x) in v[dst..dst + head_dim].iter_mut().zip(&v_row[s]) {
                        *d = half::f16::from_f32(x).to_bits();
                    }
                }
            }
        }
    }
}

impl HostKvRows<'_> {
    /// Write rows `base .. base + n` of every kv head from f32 mirrors of the same layout
    /// (`[n_kv_heads][max_ctx][head_dim]`): one contiguous run a head. `Dev16` / `Dev32`
    /// slabs are the SYCL / Metal blocks' own mirror and are not written here.
    ///
    /// # Safety
    ///
    /// `km` / `vm` hold `n_kv_heads · max_ctx · head_dim` floats nothing writes during the
    /// call; `base + n <= max_ctx` and the slabs hold `n_kv_heads · max_ctx · head_dim`.
    unsafe fn write_rows_from_mirror(
        &mut self,
        km: *const f32,
        vm: *const f32,
        base: usize,
        n: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_ctx: usize,
    ) {
        let len = n * head_dim;
        for h in 0..n_kv_heads {
            let at = (h * max_ctx + base) * head_dim;
            let ks = std::slice::from_raw_parts(km.add(at), len);
            let vs = std::slice::from_raw_parts(vm.add(at), len);
            match self {
                HostKvRows::F32 { k, v } => {
                    k[at..at + len].copy_from_slice(ks);
                    v[at..at + len].copy_from_slice(vs);
                }
                HostKvRows::F16 { k, v } => {
                    for (d, &x) in k[at..at + len].iter_mut().zip(ks) {
                        *d = half::f16::from_f32(x).to_bits();
                    }
                    for (d, &x) in v[at..at + len].iter_mut().zip(vs) {
                        *d = half::f16::from_f32(x).to_bits();
                    }
                }
                HostKvRows::Dev16 { .. } | HostKvRows::Dev32 { .. } => {}
            }
        }
    }
}

/// Feature 1a: run the WHOLE DECODE attention block for one token on the SYCL
/// in-order queue as a single submit-chain (one sync per layer), the SYCL twin of
/// [`try_decode_attn_block_cuda_f32`]. Collapses the per-token flood of
/// independent `q.submit().wait()` dispatches (rmsnorm, 3 qkv matvecs, 2 RoPEs,
/// flash-decode, o matvec, residual+norm) into ONE FIFO on the shared stream with
/// the activation resident in USM across every op. On success `hidden` is updated
/// (residual done), `h_norm` holds the post-attn RMSNorm (the FFN input), the host
/// KV cache is appended + coherent, and the device f16 KV mirror + `kv_valid_len`
/// advanced — so the whole host attention path is skipped. Returns `false` (caller
/// runs the per-op SYCL/CPU ladder, host buffers untouched) unless: the perf
/// verdict is on, USM/SYCL is active, head_dim is a multiple of 16 up to 256 (the
/// sub-group flash-decode), and q/k/v/o are all Q4_K, Q8_0 or Q6_K. The q/k/v
/// biases (Qwen2) and the per-head q/k RMSNorm (Qwen3) run inside the block.
/// `host_kv` is the layer's host K/V slabs (f32 or f16), used to seed the mirror's
/// prefill history and given this token's rows.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn try_decode_attn_block_sycl_f32(
    w_q: &Tensor,
    w_k: &Tensor,
    w_v: &Tensor,
    w_o: &Tensor,
    attn_norm: &[f32],
    post_norm: &[f32],
    q_norm: Option<&[f32]>,
    k_norm: Option<&[f32]>,
    // q/k/v biases (Qwen2), each optional.
    qkv_bias: (Option<&[f32]>, Option<&[f32]>, Option<&[f32]>),
    inv_freq: &[f32],
    // q / k stored with interleaved rotation pairs (the llama family's GGUF layout).
    rope_interleaved: bool,
    hidden: &mut [f32],
    h_norm2: &mut [f32],
    k_buf: &mut [f32],
    v_buf: &mut [f32],
    mut host_kv: HostKvRows<'_>,
    // Optional dense SwiGLU FFN `(w_gate, w_up, w_down, d_ff)` to run
    // device-resident right after the attention block (#2 Phase 1, SYCL sibling
    // of the CUDA block). `None` ⇒ attention-only (MoE / hybrid layers keep the
    // host FFN). Mirrors `try_decode_attn_block_cuda_f32`'s `dense_ffn`.
    dense_ffn: Option<(&Tensor, &Tensor, &Tensor, usize)>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_model: usize,
    pos: usize,
    max_ctx: usize,
    n_layers: usize,
    layer_idx: usize,
    rms_eps: f32,
    // Per-layer SWA window (0=full causal) + Gemma2 attention-logit soft-cap
    // (0=off) for THIS layer's flash-decode inside the block. Passthrough no-ops
    // at 0 so a non-SWA / non-Gemma2 layer is byte-identical.
    window: u32,
    softcap: f32,
    // CHAINING. `hidden_resident`: the previous layer's block left the residual on
    // the device (this call returned `chained`), so `hidden` is stale and not read —
    // on a decline the caller must [`sycl_decode_chain_drain`] it back first.
    // `chain`: let this layer chain too when its FFN runs on the device — submitted
    // with no host sync, the residual left there for the next layer, `hidden` and
    // the host K/V row written only by the drain.
    hidden_resident: bool,
    chain: bool,
) -> (bool, bool, bool) {
    // Gates: perf verdict/force, USM+SYCL active, a head_dim the sub-group
    // flash-decode takes.
    if !dev_attn_sycl_enabled()
        || !usm_attn_enabled()
        || !gpu_active_for_current_layer()
        || head_dim % 16 != 0
        || head_dim > 256
    {
        return (false, false, false);
    }
    let d_q = n_heads * head_dim;
    let d_kv = n_kv_heads * head_dim;
    let (b_q, b_k, b_v) = qkv_bias;
    if q_norm.is_some_and(|w| w.len() != head_dim)
        || k_norm.is_some_and(|w| w.len() != head_dim)
        || b_q.is_some_and(|b| b.len() != d_q)
        || b_k.is_some_and(|b| b.len() != d_kv)
        || b_v.is_some_and(|b| b.len() != d_kv)
    {
        return (false, false, false);
    }
    let ptr = |v: Option<&[f32]>| v.map_or(std::ptr::null(), |v| v.as_ptr());
    let extras = sk::DecodeBlockExtras {
        q_norm: ptr(q_norm),
        k_norm: ptr(k_norm),
        b_q: ptr(b_q),
        b_k: ptr(b_k),
        b_v: ptr(b_v),
        rope_interleaved,
        w8a8_codes: sycl_decode_w8a8_codes(),
        ..Default::default()
    };
    if hidden.len() != d_model
        || h_norm2.len() != d_model
        || k_buf.len() != d_kv
        || v_buf.len() != d_kv
        || attn_norm.len() != d_model
        || post_norm.len() != d_model
        || inv_freq.len() != head_dim / 2
        || head_dim % 2 != 0
        || n_kv_heads == 0
        || n_heads % n_kv_heads != 0
        || layer_idx >= n_layers
        || pos >= max_ctx
        || !host_kv.holds(d_kv * max_ctx)
    {
        return (false, false, false);
    }
    // Weight-format gate: all four must be a supported code AND K-aligned. q/k/v
    // consume K = d_model; o consumes K = d_q.
    let (Some((kq, aq)), Some((kk, ak)), Some((kv_c, av)), Some((ko, ao))) = (
        sycl_block_weight_kind(w_q.dtype),
        sycl_block_weight_kind(w_k.dtype),
        sycl_block_weight_kind(w_v.dtype),
        sycl_block_weight_kind(w_o.dtype),
    ) else {
        return (false, false, false);
    };
    if d_model % aq != 0 || d_model % ak != 0 || d_model % av != 0 || d_q % ao != 0 {
        return (false, false, false);
    }
    // Dense-FFN format gate (mirrors the CUDA path: only build the device-FFN arg
    // when the caller asked AND all three FFN weights are a supported code AND
    // K-aligned). gate/up consume K = d_model; down consumes K = d_ff. Any failure
    // ⇒ FFN runs on the host (`None`), the block stays attention-only — the
    // attention still runs device-resident. `d_ff > 0` required.
    let ffn_fmt: Option<((i32, i32, i32), usize)> = dense_ffn.and_then(|(wg, wu, wd, d_ff)| {
        if d_ff == 0 {
            return None;
        }
        let (kg, ag) = sycl_block_weight_kind(wg.dtype)?;
        let (ku, au) = sycl_block_weight_kind(wu.dtype)?;
        let (kd, ad) = sycl_block_weight_kind(wd.dtype)?;
        if d_model % ag != 0 || d_model % au != 0 || d_ff % ad != 0 {
            return None;
        }
        Some(((kg, ku, kd), d_ff))
    });
    let cfg = UsmAttnConfig {
        n_layers: n_layers as u32,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv_heads as u32,
        head_dim: head_dim as u32,
        max_ctx: max_ctx as u32,
        d: 0,
        d_ff: 0,
    };
    // Seed the f16 KV mirror with the prefill history rows [valid..pos) from the
    // host KV cache (a no-op once resident) BEFORE borrowing the context below —
    // this call re-enters USM_ATTN itself, so it must not nest inside our own
    // borrow. After it, `kv_valid_len[layer_idx] == pos` (so the gap check passes)
    // and the context exists with the matching cfg. Identical to the seed the
    // per-op SYCL flash-decode path runs. Slabs that ARE the mirror (`Dev16`) hold
    // every row already: nothing to seed or to check.
    let unified = host_kv.dev_mirror();
    if unified.is_none() {
        let (k_src, v_src) = host_kv.src();
        usm_decode_seed_kv_rows(
            k_src,
            v_src,
            layer_idx,
            pos as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            max_ctx as u32,
            n_layers as u32,
        );
    }
    let kv_len = (pos + 1) as u32;
    // Returns `(ran, ffn_ran)`: `ran` = the device block handled this layer's
    // attention; `ffn_ran` = the fused dense FFN also ran on device (so the host
    // FFN must be skipped). `(false, _)` ⇒ decline to the per-op/CPU ladder.
    let (ran, ffn_ran, chained) = USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_rebuild = match slot.as_ref() {
            Some(ctx) => ctx.cfg != cfg,
            None => true,
        };
        if needs_rebuild {
            *slot = UsmAttnContext::try_new(cfg);
            if slot.is_none() {
                return (false, false, false);
            }
        }
        let ctx = slot.as_mut().expect("usm ctx just built");
        // Staleness + contiguous-validity gate (same as the per-op decode path):
        // the flash below reads rows 0..=pos from the mirror; a gap means the seed
        // couldn't fill the history (prefill ran elsewhere), so decline to the CPU
        // path which reads the host KV directly.
        let epoch = USM_KV_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if ctx.kv_epoch != epoch {
            for v in ctx.kv_valid_len.iter_mut() {
                *v = 0;
            }
            ctx.kv_epoch = epoch;
        }
        let valid = if unified.is_some() {
            pos as u32
        } else if ctx.ensure_kv_mirrors() {
            ctx.kv_valid_len[layer_idx]
        } else {
            return (false, false, false);
        };
        if pos as u32 > valid {
            return (false, false, false);
        }
        // Resolve the four weights to USM pointers (preloaded or cached upload).
        // Sequential (not a tuple) because each borrows `ctx` mutably to upload;
        // the returned `*const u8` points at the STABLE USM allocation, not into
        // the cache map, so a later insert's rehash can't invalidate it.
        let Some(wq_ptr) = resolve_block_weight_usm(ctx, w_q) else {
            return (false, false, false);
        };
        let Some(wk_ptr) = resolve_block_weight_usm(ctx, w_k) else {
            return (false, false, false);
        };
        let Some(wv_ptr) = resolve_block_weight_usm(ctx, w_v) else {
            return (false, false, false);
        };
        let Some(wo_ptr) = resolve_block_weight_usm(ctx, w_o) else {
            return (false, false, false);
        };
        // Resolve the dense-FFN weights the same way (only when the format gate
        // above accepted them). SEQUENTIAL `let`s (not one tuple expression) so
        // each reborrows `ctx` in turn — the returned USM pointer is a raw ptr
        // that does not hold the borrow. If any FFN weight fails to resolve
        // (alloc), drop to attention-only (`dense_ffn_raw = None`) rather than
        // declining the whole block — the attention still runs device-resident
        // and the host FFN takes over, so the layer stays correct.
        let dense_ffn_raw = if let Some(((kg, ku, kd), d_ff)) = ffn_fmt {
            // ffn_fmt is Some only when `dense_ffn` was Some (format gate above).
            let (wg_t, wu_t, wd_t) = dense_ffn.map(|t| (t.0, t.1, t.2)).unwrap();
            let rg = resolve_block_weight_usm(ctx, wg_t);
            let ru = resolve_block_weight_usm(ctx, wu_t);
            let rd = resolve_block_weight_usm(ctx, wd_t);
            if let (Some(wg), Some(wu), Some(wd)) = (rg, ru, rd) {
                Some((
                    wg as *const std::ffi::c_void,
                    kg,
                    wu as *const std::ffi::c_void,
                    ku,
                    wd as *const std::ffi::c_void,
                    kd,
                    d_ff as u32,
                ))
            } else {
                None
            }
        } else {
            None
        };
        // Chain only a layer whose FFN runs here too (nobody then reads `h_norm2`).
        let defer = chain && dense_ffn_raw.is_some();
        // Extract the remaining raw pointers (raw ptrs don't hold the borrow).
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let (kmir, vmir) = match unified {
            Some(m) => m,
            None => (
                ctx.k_caches[layer_idx].as_mut_ptr(),
                ctx.v_caches[layer_idx].as_mut_ptr(),
            ),
        };
        // SAFETY: weight USM pointers are live (cached on this ctx's stream or
        // preloaded); the host slices (`hidden`/`h_norm2`/`k_buf`/`v_buf`/norms/
        // `inv_freq`) are sized to the dims (validated above); `kmir`/`vmir` are
        // this ctx's f16 K/V caches, seeded to `pos`; the block syncs before
        // returning so there's no host/device overlap on the staged slab. The
        // dense-FFN USM pointers (when `Some`) are likewise stable cached uploads.
        let res = unsafe {
            sk::decode_attn_block_usm_raw(
                &*stream_raw,
                wq_ptr as *const std::ffi::c_void,
                kq,
                wk_ptr as *const std::ffi::c_void,
                kk,
                wv_ptr as *const std::ffi::c_void,
                kv_c,
                wo_ptr as *const std::ffi::c_void,
                ko,
                dense_ffn_raw,
                attn_norm.as_ptr(),
                post_norm.as_ptr(),
                inv_freq.as_ptr(),
                hidden.as_mut_ptr(),
                h_norm2.as_mut_ptr(),
                k_buf.as_mut_ptr(),
                v_buf.as_mut_ptr(),
                kmir,
                vmir,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                d_model as u32,
                pos as u32,
                max_ctx as u32,
                kv_len,
                rms_eps,
                window,
                softcap,
                extras,
                sk::DecodeBlockChain {
                    slot: layer_idx as u32,
                    n_slots: n_layers as u32,
                    hidden_resident,
                    defer,
                },
            )
        };
        match res {
            Ok((true, ffn)) => {
                // The device scatter wrote mirror row [pos]; advance the valid
                // range the same way the per-op decode path does.
                if unified.is_none() && pos as u32 == valid {
                    ctx.kv_valid_len[layer_idx] = pos as u32 + 1;
                }
                note_sycl_success();
                if defer {
                    // This layer's K / V row stays in its block slot until the drain.
                    ctx.blk_pending.push(BlkChainPending {
                        layer: layer_idx,
                        host: host_kv.raw(),
                        pos,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                    });
                } else if !ctx.blk_pending.is_empty() {
                    // This block synced the queue, so the layers chained before it
                    // are complete: their rows go to the host caches now.
                    sycl_blk_scatter_pending(ctx, None);
                }
                (true, ffn, defer)
            }
            Ok((false, _)) => (false, false, false),
            Err(_) => {
                note_sycl_failure();
                (false, false, false)
            }
        }
    });
    if ran && !chained && unified.is_none() {
        // Append this token's post-RoPE K / plain V (just written into k_buf/v_buf
        // by the block) into the host KV cache at `pos` (head-major), so the host
        // cache stays coherent for a later CPU fallback / the next mirror seed. (A
        // chained layer's row is written by the drain; slabs that are the mirror
        // already hold it.)
        host_kv.write_token(k_buf, v_buf, pos, n_kv_heads, head_dim, max_ctx);
    }
    // Chained or not, the block ran this layer (`tune --dev-attn` reads this count to
    // know its ON arm engaged).
    if ran && DEV_ATTN_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        if ffn_ran {
            tracing::info!(
                "Feature 1a SYCL on-device activation-residency ENGAGED — the \
                 whole DENSE layer (attention + SwiGLU FFN) runs USM-resident on \
                 one in-order submit-chain (perf-gated verdict \
                 attn:dev_resident_block_sycl) (logged once)"
            );
        } else {
            tracing::info!(
                "Feature 1a SYCL on-device activation-residency attention ENGAGED \
                 — the whole decode attention block runs USM-resident on one \
                 in-order submit-chain (perf-gated verdict \
                 attn:dev_resident_block_sycl) (logged once)"
            );
        }
    }
    // (attention ran on device, dense FFN ran on device, the layer is chained)
    (ran, ffn_ran, chained)
}

/// Whether consecutive dense layers may CHAIN on the SYCL decode block (submitted with no
/// host sync between them; see [`try_decode_attn_block_sycl_f32`]'s `chain`). Default on;
/// `RUSTLLAMA_SYCL_BLOCK_CHAIN=0` syncs every layer again. The same kernels either way —
/// `doctor --sycl-parity` checks two chained layers bit-identical to two unchained ones.
pub fn sycl_block_chain_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_SYCL_BLOCK_CHAIN").map_or(true, |v| v != "0"))
}

/// Whether a MoE layer's decode FFN runs on the SYCL device after the decode block ran
/// its attention ([`try_moe_ffn_sycl`]): the `moe:dev_ffn_sycl` parity verdict
/// (fail-closed), `RUSTLLAMA_SYCL_MOE_FFN=0|1` overriding.
pub fn sycl_moe_ffn_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        verdict_gate(
            "RUSTLLAMA_SYCL_MOE_FFN",
            rustllama_tuner::VERDICT_MOE_DEV_FFN_SYCL,
        )
    })
}

/// The device a MoE layer's decode FFN runs on after that device's decode block ran the
/// layer's attention alone ([`try_moe_ffn_sycl`], [`try_moe_ffn_mlx`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevMoe {
    Sycl,
    Mlx,
}

/// One set of experts for a device MoE decode FFN ([`try_moe_ffn_sycl`],
/// [`try_moe_ffn_mlx`]): each expert's `[d_ff][d_model]` gate and up and `[d_model][d_ff]`
/// down (gate / up one format, down one format) and its weight.
pub struct DevMoeExperts<'a> {
    pub gate: &'a [&'a Tensor],
    pub up: &'a [&'a Tensor],
    pub down: &'a [&'a Tensor],
    pub weights: &'a [f32],
    pub d_ff: usize,
}

/// A MoE layer for the Metal decode FFN ROUTED ON THE DEVICE ([`try_decode_attn_block_mlx_f32`]'s
/// `moe_routed`; built by [`crate::moe::mlx_routed_args`]): the router (`[n_exp][d_model]`,
/// f32 / f16) and its policy (gating, renormalization, scale, the selection bias), the
/// per-expert views of the stacked expert tensors (expert e's gate / up `[d_ff][d_model]`,
/// down `[d_model][d_ff]`), the shared expert `(gate, up, down, width)` and its sigmoid gate
/// row (`None`: weight 1).
pub struct DevMoeRouted<'a> {
    pub router: &'a Tensor,
    pub sel_bias: Option<&'a [f32]>,
    pub sigmoid: bool,
    pub norm_topk: bool,
    pub scale: f32,
    pub top_k: usize,
    pub d_ff: usize,
    pub gate: &'a [Tensor],
    pub up: &'a [Tensor],
    pub down: &'a [Tensor],
    pub shared: Option<(&'a Tensor, &'a Tensor, &'a Tensor, usize)>,
    pub shared_gate: Option<&'a Tensor>,
}

/// Whether a host feature reads each decode token's routed picks — the MoE tier's usage
/// learning ([`record_routed_usage`]), the expert cache / readahead
/// ([`note_routed_experts`]) — so the picks must be made on the host.
pub fn moe_host_picks_needed() -> bool {
    (moe_tier_active() && !synthetic_run()) || moe_expert_cache_max_bytes() != 0
}

/// The block format codes of a set of experts' gate / up and down, where the SYCL MoE FFN
/// takes them: every gate and up one format and every down one format, each a decode
/// block format whose matvec passed its verdict, K-aligned, at most
/// [`sk::MOE_FFN_MAX_EXPERTS`] experts.
fn sycl_moe_codes(e: &DevMoeExperts<'_>, d_model: usize) -> Option<(i32, i32)> {
    let n = e.gate.len();
    if n == 0
        || n > sk::MOE_FFN_MAX_EXPERTS
        || e.up.len() != n
        || e.down.len() != n
        || e.weights.len() != n
        || e.d_ff == 0
    {
        return None;
    }
    let dg = e.gate[0].dtype;
    let dd = e.down[0].dtype;
    if e.gate.iter().chain(e.up).any(|t| t.dtype != dg) || e.down.iter().any(|t| t.dtype != dd) {
        return None;
    }
    let (kgu, agu) = sycl_block_weight_kind(dg)?;
    let (kd, ad) = sycl_block_weight_kind(dd)?;
    (d_model % agu == 0 && e.d_ff % ad == 0).then_some((kgu, kd))
}

/// Whether [`try_moe_ffn_sycl`] can take a layer whose experts are of these formats and
/// widths — checked BEFORE the token is routed (routing records expert usage). `shared`:
/// the shared expert's gate / down formats and width.
pub fn sycl_moe_ffn_ready(
    expert_gu: Dtype,
    expert_down: Dtype,
    d_model: usize,
    d_ff: usize,
    top_k: usize,
    shared: Option<(Dtype, Dtype, usize)>,
) -> bool {
    let fits = |gu: Dtype, dn: Dtype, ff: usize| {
        matches!(
            (sycl_block_weight_kind(gu), sycl_block_weight_kind(dn)),
            (Some((_, agu)), Some((_, ad))) if d_model % agu == 0 && ff > 0 && ff % ad == 0
        )
    };
    sycl_moe_ffn_enabled()
        && usm_attn_enabled()
        && (1..=sk::MOE_FFN_MAX_EXPERTS).contains(&top_k)
        && fits(expert_gu, expert_down, d_ff)
        && shared.is_none_or(|(g, dn, ff)| fits(g, dn, ff))
}

/// What [`try_moe_ffn_sycl`] / [`try_moe_ffn_mlx`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevMoeOutcome {
    /// Nothing queued: run the host FFN (the device residual, if any, is unchanged).
    Declined,
    /// Every expert ran; the residual (FFN added) stays on the device, chained — the next
    /// layer's block reads it resident, [`sycl_decode_chain_drain`] fetches it.
    Chained,
    /// The routed experts ran but the shared expert could not be queued (an allocation
    /// failure): the residual is on the device without it — drain it, add the shared
    /// expert on the host.
    RoutedOnly,
}

/// A MoE layer's decode FFN on the SYCL device, queued right after
/// [`try_decode_attn_block_sycl_f32`] ran the layer's attention alone (which left the
/// post-attention residual in its slab and returned `x`, the FFN input, to the host for
/// routing): `routed` (the picked experts and their routing weights) in two launches —
/// every gate / up pair, then every weighted down summed into the residual — and `shared`
/// (one expert, its own width and weight) the same way over the same staged input. No
/// host sync: the next layer's block chains on the residual. The host path ran each
/// expert's three matvecs as their own submit + wait (`top_k · 3 + 3` syncs a layer).
/// Weights resolve like the block's (preloaded USM, else a cached upload).
pub fn try_moe_ffn_sycl(
    x: &[f32],
    d_model: usize,
    routed: &DevMoeExperts<'_>,
    shared: Option<&DevMoeExperts<'_>>,
) -> DevMoeOutcome {
    if x.len() != d_model || !sycl_moe_ffn_enabled() || !usm_attn_enabled() {
        return DevMoeOutcome::Declined;
    }
    let Some((kgu, kd)) = sycl_moe_codes(routed, d_model) else {
        return DevMoeOutcome::Declined;
    };
    let shared_codes = match shared {
        Some(s) => match sycl_moe_codes(s, d_model) {
            Some(c) => Some(c),
            None => return DevMoeOutcome::Declined,
        },
        None => None,
    };
    type Ptrs = (
        Vec<*const std::ffi::c_void>,
        Vec<*const std::ffi::c_void>,
        Vec<*const std::ffi::c_void>,
    );
    let resolve = |ctx: &mut UsmAttnContext, e: &DevMoeExperts<'_>| -> Option<Ptrs> {
        let mut out: Ptrs = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..e.gate.len() {
            out.0
                .push(resolve_block_weight_usm(ctx, e.gate[i])? as *const std::ffi::c_void);
            out.1
                .push(resolve_block_weight_usm(ctx, e.up[i])? as *const std::ffi::c_void);
            out.2
                .push(resolve_block_weight_usm(ctx, e.down[i])? as *const std::ffi::c_void);
        }
        Some(out)
    };
    let outcome = USM_ATTN.with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else {
            return DevMoeOutcome::Declined;
        };
        let Some(ctx) = slot.as_mut() else {
            return DevMoeOutcome::Declined;
        };
        // Every pointer before anything is queued: a half-run FFN cannot be undone.
        let Some(rp) = resolve(ctx, routed) else {
            return DevMoeOutcome::Declined;
        };
        let sp = match shared {
            Some(s) => match resolve(ctx, s) {
                Some(p) => Some(p),
                None => return DevMoeOutcome::Declined,
            },
            None => None,
        };
        // SAFETY: the pointers are this context's cached uploads (or preloaded USM) of
        // the experts' weights, in the formats and shapes `sycl_moe_codes` checked; they
        // live as long as the context, past the stream's next sync.
        let first = unsafe {
            sk::moe_ffn_usm(
                &ctx.stream,
                Some(x),
                d_model,
                routed.d_ff,
                &rp.0,
                &rp.1,
                kgu,
                &rp.2,
                kd,
                routed.weights,
            )
        };
        match first {
            Ok(true) => {}
            Ok(false) => return DevMoeOutcome::Declined,
            Err(_) => {
                note_sycl_failure();
                return DevMoeOutcome::Declined;
            }
        }
        let (Some(s), Some(sp), Some((sgu, sd))) = (shared, sp, shared_codes) else {
            return DevMoeOutcome::Chained;
        };
        // SAFETY: as above; `None` reuses the input the first call staged.
        let second = unsafe {
            sk::moe_ffn_usm(
                &ctx.stream,
                None,
                d_model,
                s.d_ff,
                &sp.0,
                &sp.1,
                sgu,
                &sp.2,
                sd,
                s.weights,
            )
        };
        match second {
            Ok(true) => DevMoeOutcome::Chained,
            Ok(false) => DevMoeOutcome::RoutedOnly,
            Err(_) => {
                note_sycl_failure();
                DevMoeOutcome::RoutedOnly
            }
        }
    });
    if outcome != DevMoeOutcome::Declined {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                "SYCL MoE decode FFN ENGAGED — a layer's picked experts run as two launches \
                 on the decode block's residual, no host sync (verdict moe:dev_ffn_sycl) \
                 (logged once)"
            );
        });
    }
    outcome
}

/// A layer a decode block chained (SYCL, Metal): where its K / V row (in the SYCL
/// block's slot `layer`, or at `pos` in the Metal layer's mirrors) goes in the host
/// caches once the device has run it.
struct BlkChainPending {
    layer: usize,
    host: HostKvRaw,
    pos: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
}

/// Complete the layers the SYCL decode block chained this token: wait for the queue,
/// copy the residual they left on the device into `hidden` (when given) and write
/// each chained layer's K / V row into its host cache. A no-op (returning `true`)
/// with nothing chained and no `hidden` asked for. `false` = the residual could not
/// be read back (an FFI error) — the host `hidden` is then stale.
pub fn sycl_decode_chain_drain(hidden: Option<&mut [f32]>) -> bool {
    USM_ATTN.with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else {
            return hidden.is_none();
        };
        let Some(ctx) = slot.as_mut() else {
            return hidden.is_none();
        };
        if ctx.blk_pending.is_empty() && hidden.is_none() {
            return true;
        }
        sycl_blk_scatter_pending(ctx, hidden)
    })
}

/// [`sycl_decode_chain_drain`] on a borrowed context.
fn sycl_blk_scatter_pending(ctx: &mut UsmAttnContext, hidden: Option<&mut [f32]>) -> bool {
    let want_hidden = hidden.is_some();
    // SAFETY: the stream is this context's; the slots are read below, before any
    // other block call.
    let res = unsafe { sk::decode_block_drain(&ctx.stream, hidden) };
    let pending = std::mem::take(&mut ctx.blk_pending);
    let (base, stride) = match res {
        Ok(Some(slots)) => slots,
        Ok(None) | Err(_) => {
            note_sycl_failure();
            if !pending.is_empty() {
                tracing::warn!(
                    "SYCL decode chain drain failed: {} layers' K/V rows did not reach the \
                     host cache",
                    pending.len()
                );
            }
            return !want_hidden;
        }
    };
    for p in &pending {
        let d_kv = p.n_kv_heads * p.head_dim;
        // SAFETY: the drain synced the queue, so slot `p.layer` holds that layer's
        // K row then V row (2·d_kv floats at `layer · stride`), valid until the next
        // block call. `k_cache` / `v_cache` are that layer's host caches (sized
        // `d_kv · max_ctx`, checked when the layer was chained); the forward that
        // chained it is still running (it drains before returning).
        unsafe {
            let src = std::slice::from_raw_parts(base.add(p.layer * stride), 2 * d_kv);
            let n = d_kv * p.max_ctx;
            let mut rows = match p.host {
                HostKvRaw::F32(k, v) => HostKvRows::F32 {
                    k: std::slice::from_raw_parts_mut(k, n),
                    v: std::slice::from_raw_parts_mut(v, n),
                },
                HostKvRaw::F16(k, v) => HostKvRows::F16 {
                    k: std::slice::from_raw_parts_mut(k, n),
                    v: std::slice::from_raw_parts_mut(v, n),
                },
                // the block wrote the row into the slab itself
                HostKvRaw::Dev => continue,
            };
            rows.write_token(
                &src[..d_kv],
                &src[d_kv..],
                p.pos,
                p.n_kv_heads,
                p.head_dim,
                p.max_ctx,
            );
        }
    }
    true
}

/// Whether the SYCL device-resident PREFILL block ([`try_prefill_block_sycl_f32`]) runs:
/// its parity verdict [`VERDICT_ATTN_DEV_PREFILL_BLOCK_SYCL`] (`tune --validate-kernels`)
/// AND its perf verdict [`VERDICT_PREFILL_DEV_RESIDENT_BLOCK_SYCL`] (`tune
/// --dev-prefill`). The tuner's A/B force (`set_dev_prefill_force`, shared with the CUDA
/// block) wins; `RUSTLLAMA_SYCL_PREFILL_BLOCK=0|1` overrides the verdicts. Fail-closed.
///
/// [`VERDICT_ATTN_DEV_PREFILL_BLOCK_SYCL`]: rustllama_tuner::VERDICT_ATTN_DEV_PREFILL_BLOCK_SYCL
/// [`VERDICT_PREFILL_DEV_RESIDENT_BLOCK_SYCL`]: rustllama_tuner::VERDICT_PREFILL_DEV_RESIDENT_BLOCK_SYCL
pub fn sycl_prefill_block_enabled() -> bool {
    if pipeline_active() {
        return false;
    }
    match DEV_PREFILL_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        verdict_gate_all(
            "RUSTLLAMA_SYCL_PREFILL_BLOCK",
            &[
                rustllama_tuner::VERDICT_ATTN_DEV_PREFILL_BLOCK_SYCL,
                rustllama_tuner::VERDICT_PREFILL_DEV_RESIDENT_BLOCK_SYCL,
            ],
        )
    })
}

/// Whether the SYCL prefill block runs its Q4_K / Q8_0 / Q6_K GEMMs in W8A8 — int8
/// activations quantized per 32, dp4a dots (`rsl_gemm_w8a8_submit`). LOSSY: on where the
/// [`VERDICT_ATTN_DEV_PREFILL_BLOCK_W8A8_SYCL`] probe found it matching the f32 path fed
/// the same int8 round-tripped activations AND faster; `RUSTLLAMA_SYCL_W8A8=0|1`
/// overrides. Fail-closed.
///
/// [`VERDICT_ATTN_DEV_PREFILL_BLOCK_W8A8_SYCL`]: rustllama_tuner::VERDICT_ATTN_DEV_PREFILL_BLOCK_W8A8_SYCL
pub fn sycl_prefill_w8a8_enabled() -> bool {
    sycl_prefill_w8a8_codes() & 0b111 != 0
}

/// The SYCL prefill block's W8A8 codes: bit `c` = the GEMMs of block code `c` on int8
/// activations. Q4_K / Q8_0 / Q6_K (bits 0..2) from the block's own W8A8 verdict (see
/// [`sycl_prefill_w8a8_enabled`]); every other format with an int8 form from its own
/// `gemm:w8a8_sycl:<fmt>` verdict — its GEMM matched the fair W8A8 reference AND beat the
/// f32 tiled GEMM. `RUSTLLAMA_SYCL_W8A8=1` = every format, `=0` = none. Fail-closed.
pub fn sycl_prefill_w8a8_codes() -> u32 {
    static CODES: OnceLock<u32> = OnceLock::new();
    *CODES.get_or_init(
        || match std::env::var("RUSTLLAMA_SYCL_W8A8").ok().as_deref() {
            Some("1") => BlockFmt::MASK,
            Some("0") => 0,
            _ => {
                let base =
                    if kernel_verdict(rustllama_tuner::VERDICT_ATTN_DEV_PREFILL_BLOCK_W8A8_SYCL) {
                        0b111
                    } else {
                        0
                    };
                sycl_block_gen_formats().fold(base, |m, f| {
                    if kernel_verdict(&format!("gemm:w8a8_sycl:{}", f.name())) {
                        m | (1 << f.code())
                    } else {
                        m
                    }
                })
            }
        },
    )
}

/// The SYCL DECODE matvecs' int8-activation codes: bit `c` = block code `c`'s matvecs
/// (decode block, the hybrid forward's single rows, the single-row dispatch) on int8
/// activations — the input quantized once per 32 into records and the format's int8
/// words dotted by dp4a (`RslMmvqW8`). LOSSY: each format from its own
/// `matvec:w8a8_sycl:<fmt>` verdict — graded vs the fair W8A8 reference AND faster than
/// the f32 lanes at the decode shapes. `RUSTLLAMA_SYCL_W8A8_DECODE=1` = every format,
/// `=0` = none. Fail-closed.
pub fn sycl_decode_w8a8_codes() -> u32 {
    static CODES: OnceLock<u32> = OnceLock::new();
    *CODES.get_or_init(
        || match std::env::var("RUSTLLAMA_SYCL_W8A8_DECODE").ok().as_deref() {
            Some("1") => BlockFmt::MASK,
            Some("0") => 0,
            _ => BlockFmt::ALL.iter().fold(0, |m, f| {
                if kernel_verdict(&format!("matvec:w8a8_sycl:{}", f.name())) {
                    m | (1 << f.code())
                } else {
                    m
                }
            }),
        },
    )
}

/// The per-op single-row SYCL matvec's flags for block format `f`: wait, and int8
/// activations where [`sycl_decode_w8a8_codes`] has the format.
fn sycl_decode_mv_flags(f: BlockFmt) -> i32 {
    if sycl_decode_w8a8_codes() & (1u32 << f.code()) != 0 {
        sk::BLOCK_WAIT | sk::BLOCK_W8A8
    } else {
        sk::BLOCK_WAIT
    }
}

/// Whether a device-resident PREFILL block can run on this host at all — the CUDA block
/// on an NVIDIA GPU, else the SYCL block on a USM GPU. Read by `tune --dev-prefill` to
/// decide whether to load the model for the A/B.
pub fn dev_prefill_capable() -> bool {
    cuda_active() || usm_attn_enabled()
}

/// Whether the device-resident prefill block on this host is the SYCL one (no CUDA GPU).
pub fn dev_prefill_is_sycl() -> bool {
    !cuda_active() && usm_attn_enabled()
}

/// Run one DENSE layer (attention + SwiGLU FFN) over an `n_new`-token prefill chunk on
/// the SYCL in-order queue — the prefill twin of [`try_decode_attn_block_sycl_f32`] and
/// the SYCL sibling of [`try_prefill_attn_block_cuda_f32`] (C++ `rsl_prefill_block_usm`:
/// the tiled GEMMs, the batched qkv post writing the f16 K/V mirror, the tiled flash
/// prefill over the mirror, one wait). On success `hidden` is the layer's output
/// residual (or, with `keep_hidden`, it stays on the device for the next layer — read
/// it back with [`fetch_resident_prefill_hidden_sycl_f32`]), the chunk's post-RoPE K / V
/// rows are in the host caches at `kv_len_base..`, and the mirror is valid through
/// `kv_len_base + n_new`. `false` = declined, host buffers unchanged (but with
/// `hidden_resident` the caller must fetch the residual back before the host path).
///
/// The host path ran each GEMM as its own staged call and its attention over an f32
/// K/V copy uploaded every layer. F32 or f16 host K/V, no tree.
///
/// `dense_ffn` `None` runs the layer's ATTENTION alone (a MoE layer; needs
/// `keep_hidden`): the residual stays on the device and the post-attention norm — the
/// FFN input — is left there for [`fetch_prefill_ffn_in_sycl`] (the router) and
/// [`try_moe_prefill_sycl`] (the experts).
#[allow(clippy::too_many_arguments)]
pub fn try_prefill_block_sycl_f32(
    w_q: &Tensor,
    w_k: &Tensor,
    w_v: &Tensor,
    w_o: &Tensor,
    attn_norm: &[f32],
    post_norm: &[f32],
    q_norm: Option<&[f32]>,
    k_norm: Option<&[f32]>,
    qkv_bias: (Option<&[f32]>, Option<&[f32]>, Option<&[f32]>),
    inv_freq: &[f32],
    rope_interleaved: bool,
    hidden: &mut [f32],
    mut host_kv: HostKvRows<'_>,
    dense_ffn: Option<(&Tensor, &Tensor, &Tensor, usize)>,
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
    window: u32,
    softcap: f32,
    hidden_resident: bool,
    keep_hidden: bool,
) -> bool {
    if !sycl_prefill_block_enabled()
        || cuda_active()
        || !usm_attn_enabled()
        || !gpu_active_for_current_layer()
        || head_dim % 16 != 0
        || head_dim > 256
        || n_new == 0
    {
        return false;
    }
    let d_q = n_heads * head_dim;
    let d_kv = n_kv_heads * head_dim;
    let (b_q, b_k, b_v) = qkv_bias;
    if dense_ffn.is_some_and(|f| f.3 == 0) || (dense_ffn.is_none() && !keep_hidden) {
        return false;
    }
    if q_norm.is_some_and(|w| w.len() != head_dim)
        || k_norm.is_some_and(|w| w.len() != head_dim)
        || b_q.is_some_and(|b| b.len() != d_q)
        || b_k.is_some_and(|b| b.len() != d_kv)
        || b_v.is_some_and(|b| b.len() != d_kv)
        || hidden.len() != n_new * d_model
        || attn_norm.len() != d_model
        || post_norm.len() != d_model
        || inv_freq.len() != head_dim / 2
        || n_kv_heads == 0
        || n_heads % n_kv_heads != 0
        || layer_idx >= n_layers
        || kv_len_base + n_new > max_ctx
        || !host_kv.holds(d_kv * max_ctx)
    {
        return false;
    }
    // Weight formats: q/k/v/gate/up consume K = d_model, o K = d_q, down K = d_ff.
    let kind =
        |t: &Tensor, k: usize| sycl_prefill_weight_kind(t.dtype).filter(|&(_, a)| k % a == 0);
    let (Some((kq, _)), Some((kk, _)), Some((kv_c, _)), Some((ko, _))) = (
        kind(w_q, d_model),
        kind(w_k, d_model),
        kind(w_v, d_model),
        kind(w_o, d_q),
    ) else {
        return false;
    };
    let ffn = match dense_ffn {
        Some((wg, wu, wd, d_ff)) => {
            let (Some((kg, _)), Some((ku, _)), Some((kd, _))) =
                (kind(wg, d_model), kind(wu, d_model), kind(wd, d_ff))
            else {
                return false;
            };
            Some(((wg, kg), (wu, ku), (wd, kd), d_ff))
        }
        None => None,
    };
    let cfg = UsmAttnConfig {
        n_layers: n_layers as u32,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv_heads as u32,
        head_dim: head_dim as u32,
        max_ctx: max_ctx as u32,
        d: 0,
        d_ff: 0,
    };
    // Mirror rows [valid, kv_len_base) from the host cache (a no-op once resident) —
    // before borrowing the context: the seed borrows it itself. Slabs that ARE the
    // mirror (`Dev16`) need none.
    let unified = host_kv.dev_mirror();
    if unified.is_none() {
        let (k_src, v_src) = host_kv.src();
        usm_decode_seed_kv_rows(
            k_src,
            v_src,
            layer_idx,
            kv_len_base as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            max_ctx as u32,
            n_layers as u32,
        );
    }
    let ptr = |v: Option<&[f32]>| v.map_or(std::ptr::null(), |v| v.as_ptr());
    let extras = sk::DecodeBlockExtras {
        q_norm: ptr(q_norm),
        k_norm: ptr(k_norm),
        b_q: ptr(b_q),
        b_k: ptr(b_k),
        b_v: ptr(b_v),
        rope_interleaved,
        ..Default::default()
    };
    let ran = USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        // A rebuilt context would be a new stream (and lose a resident residual):
        // only the seed above builds it — or, with no seed, this call where there is
        // no context of this shape and so no residual to lose.
        if unified.is_some() && !slot.as_ref().is_some_and(|c| c.cfg == cfg) {
            if hidden_resident {
                return false;
            }
            *slot = UsmAttnContext::try_new(cfg);
        }
        let Some(ctx) = slot.as_mut().filter(|c| c.cfg == cfg) else {
            return false;
        };
        let epoch = USM_KV_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if ctx.kv_epoch != epoch {
            for v in ctx.kv_valid_len.iter_mut() {
                *v = 0;
            }
            ctx.kv_epoch = epoch;
        }
        // The attention reads mirror rows [0, kv_len_base + n_new): the history must be
        // there (the seed fills it; a gap means it could not).
        if unified.is_none() {
            if !ctx.ensure_kv_mirrors() {
                return false;
            }
            let valid = ctx.kv_valid_len[layer_idx] as usize;
            if kv_len_base > valid {
                return false;
            }
        }
        let mut res = |t: &Tensor, kind: i32| {
            resolve_block_weight_usm(ctx, t).map(|p| sk::BlockWeight {
                ptr: p as *const std::ffi::c_void,
                kind,
            })
        };
        let (Some(q), Some(k), Some(v), Some(o)) =
            (res(w_q, kq), res(w_k, kk), res(w_v, kv_c), res(w_o, ko))
        else {
            return false;
        };
        // Attention only: no FFN weights (`d_ff` 0).
        let none = sk::BlockWeight {
            ptr: std::ptr::null(),
            kind: 0,
        };
        let (gate, up, down, d_ff) = match ffn {
            Some(((wg, kg), (wu, ku), (wd, kd), d_ff)) => {
                let (Some(g), Some(u), Some(dn)) = (res(wg, kg), res(wu, ku), res(wd, kd)) else {
                    return false;
                };
                (g, u, dn, d_ff)
            }
            None => (none, none, none, 0),
        };
        let weights = sk::PrefillBlockWeights {
            q,
            k,
            v,
            o,
            gate,
            up,
            down,
            d_ff: d_ff as u32,
        };
        let shape = sk::PrefillBlockShape {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            d_model: d_model as u32,
            kv_len_base: kv_len_base as u32,
            n_new: n_new as u32,
            max_ctx: max_ctx as u32,
            rms_eps,
            window,
            softcap,
        };
        let (kmir, vmir) = match unified {
            Some(m) => m,
            None => (
                ctx.k_caches[layer_idx].as_mut_ptr(),
                ctx.v_caches[layer_idx].as_mut_ptr(),
            ),
        };
        let w8a8 = sycl_prefill_w8a8_codes();
        // SAFETY: the weight pointers are this context's USM uploads (or preloaded USM
        // tensors) of the validated shapes; the norms / inv_freq / extras / `hidden` are
        // host slices sized above; the host K/V slabs hold `d_kv · max_ctx` elements;
        // the mirrors are this context's layer `layer_idx` f16 caches (same geometry),
        // seeded through `kv_len_base`. The call waits before returning.
        let r = unsafe {
            sk::prefill_block_usm_raw(
                &ctx.stream,
                &weights,
                attn_norm.as_ptr(),
                post_norm.as_ptr(),
                inv_freq.as_ptr(),
                extras,
                hidden.as_mut_ptr(),
                match host_kv.raw() {
                    HostKvRaw::F32(k, v) => sk::HostKvPtr::F32 { k, v },
                    HostKvRaw::F16(k, v) => sk::HostKvPtr::F16 { k, v },
                    // the mirror IS the host slab: no copy down
                    HostKvRaw::Dev => sk::HostKvPtr::None,
                },
                kmir,
                vmir,
                shape,
                hidden_resident,
                keep_hidden,
                w8a8,
            )
        };
        match r {
            Ok(true) => {
                let end = (kv_len_base + n_new) as u32;
                if unified.is_none() && end > ctx.kv_valid_len[layer_idx] {
                    ctx.kv_valid_len[layer_idx] = end;
                }
                note_sycl_success();
                true
            }
            Ok(false) => false,
            Err(_) => {
                note_sycl_failure();
                false
            }
        }
    });
    if ran && DEV_PREFILL_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        tracing::info!(
            "SYCL device-resident PREFILL block ENGAGED — each dense layer's prefill \
             chunk runs on one in-order chain (tiled GEMMs, flash prefill over the f16 \
             mirror, SwiGLU FFN), one wait a layer (verdicts attn:dev_prefill_block_sycl \
             + prefill:dev_resident_block_sycl); W8A8 GEMMs {} (logged once)",
            if sycl_prefill_w8a8_enabled() {
                "ON"
            } else {
                "off"
            }
        );
    }
    ran
}

/// Read back the residual [`try_prefill_block_sycl_f32`] kept on the device
/// (`keep_hidden`) into `hidden` (`n_new · d_model`). `false` = it could not be read (an
/// FFI error, or no kept residual of that size) — the host `hidden` is then stale.
pub fn fetch_resident_prefill_hidden_sycl_f32(hidden: &mut [f32]) -> bool {
    let ok = USM_ATTN.with(|cell| {
        let Ok(slot) = cell.try_borrow() else {
            return false;
        };
        let Some(ctx) = slot.as_ref() else {
            return false;
        };
        matches!(
            sk::prefill_block_fetch_hidden(&ctx.stream, hidden),
            Ok(true)
        )
    });
    if !ok {
        note_sycl_failure();
        tracing::warn!("SYCL prefill block: the device-resident residual could not be read back");
    }
    ok
}

// ---- the generic per-layer forward (`gen_arch::GenModel`) on the SYCL blocks ----------
//
// Gemma 1 / 2 / 3 and GLM-4's dense layers run through the same decode and prefill blocks
// as the llama path, with the generic forward's extras (`DecodeBlockExtras`: sandwich
// norms, GeGLU) — the SYCL counterpart of the CUDA per-layer device forward
// (`gen_arch/dev.rs`). The host forward drove the GPU one projection at a time, or (below
// the tuned crossover, as on an Iris Xe) not at all: Gemma 3 1B prefilled 512 tokens in
// ~5.7 s on the CPU there. Each K/V slot has its own f16 mirror here (head-major, every
// position); the host `KvStore` stays the source of truth — every block's rows are copied
// into it — so the host forward can take over at any layer.

/// `GenModel`'s f16 K/V mirrors in the thread's USM context: per K/V slot, head-major
/// `[n_kv][cap][hd]` K and V. `valid[s]`: rows `< valid[s]` of slot `s` hold the sequence
/// `tag`'s K/V.
struct SyclGenKv {
    k: Vec<sk::SyclSharedBuffer<'static, u16>>,
    v: Vec<sk::SyclSharedBuffer<'static, u16>>,
    geo: Vec<(usize, usize)>,
    cap: usize,
    tag: u64,
    valid: Vec<usize>,
}

/// Whether `GenModel` layers run on the SYCL device blocks: `RUSTLLAMA_GEN_SYCL=0|1`
/// off / forced, else where the SYCL prefill block's verdicts are on (the same parity and
/// perf verdicts the llama path's prefill block reads) and no CUDA GPU is active.
pub fn sycl_gen_enabled() -> bool {
    static ON: OnceLock<Option<bool>> = OnceLock::new();
    let forced = *ON.get_or_init(
        || match std::env::var("RUSTLLAMA_GEN_SYCL").ok().as_deref() {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        },
    );
    !cuda_active() && usm_attn_enabled() && forced.unwrap_or_else(sycl_prefill_block_enabled)
}

/// Whether a `GenModel` decode step runs on the SYCL decode block (the llama path's
/// decode-block verdicts; `RUSTLLAMA_GEN_SYCL=0` off).
pub fn sycl_gen_decode_enabled() -> bool {
    sycl_gen_enabled() && dev_attn_sycl_enabled()
}

/// The thread's USM context, built with minimal dims where there is none (the gen
/// mirrors are sized apart from the llama path's `cfg`).
fn with_gen_ctx<R>(f: impl FnOnce(&mut UsmAttnContext) -> Option<R>) -> Option<R> {
    USM_ATTN.with(|cell| {
        let mut slot = cell.try_borrow_mut().ok()?;
        if slot.is_none() {
            *slot = UsmAttnContext::try_new(UsmAttnConfig {
                n_layers: 1,
                n_heads: 1,
                n_kv_heads: 1,
                head_dim: 128,
                max_ctx: 16,
                d: 0,
                d_ff: 0,
            });
        }
        f(slot.as_mut()?)
    })
}

/// A sink for K/V rows of a `GenModel` slot: `(position, kv head, K row, V row)`, each row
/// `hd` f16 bits — how the shared block driver (`gen_arch/blocks.rs`) seeds a backend's
/// mirrors from the host store and reads the rows a block wrote back into it.
pub(crate) type GenRowSink<'a> = dyn FnMut(usize, usize, &[u16], &[u16]) + 'a;

/// Get the thread's gen mirrors ready for a call writing positions `[pos0, end)` of the
/// sequence `tag` with slot geometry `geo` (`(n_kv, hd)` per K/V slot): room for `end`
/// positions (a grown allocation starts empty), and every slot's rows `[0, pos0)` valid —
/// the rows it holds for `tag` stay (at most `prefix_ok`: the sequence may have been cut
/// back and rewritten since), the rest `seed(slot, from, sink)` hands in from the host K/V
/// (the rows of `[from, pos0)` it has; a windowed slot needs only its window). False = no
/// SYCL context, or an allocation failed.
pub(crate) fn sycl_gen_prepare(
    tag: u64,
    geo: &[(usize, usize)],
    prefix_ok: usize,
    pos0: usize,
    end: usize,
    seed: &mut dyn FnMut(usize, usize, &mut GenRowSink<'_>),
) -> bool {
    with_gen_ctx(|ctx| {
        let fits = ctx
            .gen_kv
            .as_ref()
            .is_some_and(|g| g.geo == geo && g.cap >= end);
        if !fits {
            let old_cap = ctx.gen_kv.as_ref().map_or(0, |g| g.cap);
            // Free the old mirrors first: on an iGPU they are host RAM.
            ctx.gen_kv = None;
            let cap = end.max(old_cap * 2).max(1024).next_multiple_of(256);
            let mut k = Vec::with_capacity(geo.len());
            let mut v = Vec::with_capacity(geo.len());
            for &(nkv, hd) in geo {
                let n = (nkv * hd * cap).max(1);
                // SAFETY: the `'static` is the context's lie (see `k_caches`): the buffers
                // live in `ctx.gen_kv`, which `Drop` clears before the stream.
                let kb = sk::SyclSharedBuffer::<u16>::alloc(&ctx.stream, n).ok()?;
                let vb = sk::SyclSharedBuffer::<u16>::alloc(&ctx.stream, n).ok()?;
                unsafe {
                    k.push(std::mem::transmute::<
                        sk::SyclSharedBuffer<'_, u16>,
                        sk::SyclSharedBuffer<'static, u16>,
                    >(kb));
                    v.push(std::mem::transmute::<
                        sk::SyclSharedBuffer<'_, u16>,
                        sk::SyclSharedBuffer<'static, u16>,
                    >(vb));
                }
            }
            ctx.gen_kv = Some(SyclGenKv {
                k,
                v,
                geo: geo.to_vec(),
                cap,
                tag,
                valid: vec![0; geo.len()],
            });
        }
        let g = ctx.gen_kv.as_mut()?;
        if g.tag != tag {
            g.tag = tag;
            g.valid.iter_mut().for_each(|v| *v = 0);
        }
        let cap = g.cap;
        for s in 0..geo.len() {
            let have = g.valid[s].min(prefix_ok);
            if have < pos0 {
                let hd = geo[s].1;
                let (k, v) = (g.k[s].as_mut_slice(), g.v[s].as_mut_slice());
                seed(s, have, &mut |p, hh, kr, vr| {
                    let at = (hh * cap + p) * hd;
                    k[at..at + hd].copy_from_slice(kr);
                    v[at..at + hd].copy_from_slice(vr);
                });
            }
            g.valid[s] = pos0;
        }
        Some(())
    })
    .is_some()
}

/// Hand K/V slot `slot`'s gen mirror rows `[pos0, pos0 + n)` to `sink` (read after the
/// blocks that wrote them synced). False where there are none.
pub(crate) fn sycl_gen_read_rows(
    slot: usize,
    pos0: usize,
    n: usize,
    sink: &mut GenRowSink<'_>,
) -> bool {
    USM_ATTN
        .with(|cell| {
            let mut slot_ref = cell.try_borrow_mut().ok()?;
            let g = slot_ref.as_mut()?.gen_kv.as_mut()?;
            let (nkv, hd) = *g.geo.get(slot)?;
            let (k, v) = (g.k.get(slot)?.as_slice(), g.v.get(slot)?.as_slice());
            for p in pos0..pos0 + n {
                for hh in 0..nkv {
                    let at = (hh * g.cap + p) * hd;
                    sink(p, hh, k.get(at..at + hd)?, v.get(at..at + hd)?);
                }
            }
            Some(())
        })
        .is_some()
}

/// One `GenModel` layer as the SYCL and Metal blocks take it (dense FFN; head norms,
/// biases, sandwich norms optional).
pub(crate) struct GenBlockLayer<'a> {
    pub wq: &'a Tensor,
    pub wk: &'a Tensor,
    pub wv: &'a Tensor,
    pub wo: &'a Tensor,
    pub gate: &'a Tensor,
    pub up: &'a Tensor,
    pub down: &'a Tensor,
    pub d_ff: usize,
    pub attn_norm: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub post_attn_norm: Option<&'a [f32]>,
    pub post_ffn_norm: Option<&'a [f32]>,
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    pub bias: (Option<&'a [f32]>, Option<&'a [f32]>, Option<&'a [f32]>),
    pub inv_freq: &'a [f32],
    pub n_heads: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub d_model: usize,
    pub eps: f32,
    /// Keys a query sees, itself included (0 = every earlier one).
    pub window: u32,
    pub softcap: f32,
    pub gelu: bool,
}

impl GenBlockLayer<'_> {
    fn extras(&self) -> sk::DecodeBlockExtras {
        let p = |v: Option<&[f32]>| v.map_or(std::ptr::null(), |v| v.as_ptr());
        sk::DecodeBlockExtras {
            q_norm: p(self.q_norm),
            k_norm: p(self.k_norm),
            b_q: p(self.bias.0),
            b_k: p(self.bias.1),
            b_v: p(self.bias.2),
            post_attn_norm: p(self.post_attn_norm),
            post_ffn_norm: p(self.post_ffn_norm),
            gelu: self.gelu,
            ..Default::default()
        }
    }

    /// The shapes every block checks again, so a decline here costs nothing queued.
    fn shapes_ok(&self) -> bool {
        let (d, nq, nk) = (self.d_model, self.n_heads * self.hd, self.n_kv * self.hd);
        let len_ok = |v: Option<&[f32]>, n: usize| v.is_none_or(|v| v.len() == n);
        self.hd % 16 == 0
            && self.hd <= 256
            && self.n_kv > 0
            && self.n_heads % self.n_kv == 0
            && self.d_ff > 0
            && self.attn_norm.len() == d
            && self.ffn_norm.len() == d
            && self.inv_freq.len() == self.hd / 2
            && len_ok(self.post_attn_norm, d)
            && len_ok(self.post_ffn_norm, d)
            && len_ok(self.q_norm, self.hd)
            && len_ok(self.k_norm, self.hd)
            && len_ok(self.bias.0, nq)
            && len_ok(self.bias.1, nk)
            && len_ok(self.bias.2, nk)
    }
}

/// Layer `l` over the `n` rows at positions `pos0..` on the SYCL prefill block, K/V into
/// slot `slot`'s gen mirror (rows `[0, pos0)` there: [`sycl_gen_prepare`]). The residual
/// stays on the device ([`fetch_resident_prefill_hidden_sycl_f32`]); `resident`: the
/// previous call left it there and `hidden` is not read. Waits before returning, so the
/// chunk's K/V rows can be read out ([`sycl_gen_read_rows`]). False = declined, nothing
/// changed (with `resident`, the residual is still the previous layer's).
pub(crate) fn sycl_gen_prefill(
    l: &GenBlockLayer,
    slot: usize,
    pos0: usize,
    n: usize,
    hidden: &mut [f32],
    resident: bool,
) -> bool {
    if n == 0 || !l.shapes_ok() || (!resident && hidden.len() != n * l.d_model) {
        return false;
    }
    let d = l.d_model;
    let kind =
        |t: &Tensor, k: usize| sycl_prefill_weight_kind(t.dtype).filter(|&(_, a)| k % a == 0);
    let fmts = [
        kind(l.wq, d),
        kind(l.wk, d),
        kind(l.wv, d),
        kind(l.wo, l.n_heads * l.hd),
        kind(l.gate, d),
        kind(l.up, d),
        kind(l.down, l.d_ff),
    ];
    if fmts.iter().any(|f| f.is_none()) {
        return false;
    }
    let ran = with_gen_ctx(|ctx| {
        let (cap, valid) = {
            let g = ctx.gen_kv.as_ref()?;
            (g.cap, *g.valid.get(slot)?)
        };
        if valid < pos0 || pos0 + n > cap {
            return None;
        }
        let mut w = [None; 7];
        for (i, t) in [l.wq, l.wk, l.wv, l.wo, l.gate, l.up, l.down]
            .into_iter()
            .enumerate()
        {
            let p = resolve_block_weight_usm(ctx, t)?;
            w[i] = Some(sk::BlockWeight {
                ptr: p as *const std::ffi::c_void,
                kind: fmts[i]?.0,
            });
        }
        let weights = sk::PrefillBlockWeights {
            q: w[0]?,
            k: w[1]?,
            v: w[2]?,
            o: w[3]?,
            gate: w[4]?,
            up: w[5]?,
            down: w[6]?,
            d_ff: l.d_ff as u32,
        };
        let shape = sk::PrefillBlockShape {
            n_heads: l.n_heads as u32,
            n_kv_heads: l.n_kv as u32,
            head_dim: l.hd as u32,
            d_model: d as u32,
            kv_len_base: pos0 as u32,
            n_new: n as u32,
            max_ctx: cap as u32,
            rms_eps: l.eps,
            window: l.window,
            softcap: l.softcap,
        };
        let g = ctx.gen_kv.as_mut()?;
        let (kmir, vmir) = (g.k[slot].as_mut_ptr(), g.v[slot].as_mut_ptr());
        // SAFETY: the weights are this context's USM uploads of the validated formats and
        // shapes; the norms / inv_freq / extras are host slices of the checked lengths;
        // `hidden` holds `n · d_model` floats (unread when resident); the mirrors are slot
        // `slot`'s `[n_kv][cap][hd]` f16 buffers on this stream, valid through `pos0`. No
        // host K/V is written. The call waits before returning.
        let r = unsafe {
            sk::prefill_block_usm_raw(
                &ctx.stream,
                &weights,
                l.attn_norm.as_ptr(),
                l.ffn_norm.as_ptr(),
                l.inv_freq.as_ptr(),
                l.extras(),
                hidden.as_mut_ptr(),
                sk::HostKvPtr::None,
                kmir,
                vmir,
                shape,
                resident,
                true,
                sycl_prefill_w8a8_codes(),
            )
        };
        match r {
            Ok(true) => {
                if let Some(g) = ctx.gen_kv.as_mut() {
                    g.valid[slot] = pos0 + n;
                }
                Some(true)
            }
            Ok(false) => Some(false),
            Err(_) => {
                note_sycl_failure();
                Some(false)
            }
        }
    })
    .unwrap_or(false);
    if ran {
        note_sycl_success();
    }
    ran
}

/// Layer `l` over the one row at `pos` on the SYCL decode block, CHAINED: submitted with
/// no sync, the residual left on the device for the next layer (`resident`: the previous
/// call left it there, `hidden` is not read) until [`sycl_gen_decode_drain`]. K/V into slot
/// `slot`'s gen mirror (valid through `pos`); `step` (`< n_steps`) is this layer's staging
/// slot in the token's chain. False = declined, nothing queued.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sycl_gen_decode(
    l: &GenBlockLayer,
    slot: usize,
    step: usize,
    n_steps: usize,
    pos: usize,
    hidden: &mut [f32],
    resident: bool,
) -> bool {
    let d = l.d_model;
    if !l.shapes_ok() || hidden.len() != d || step >= n_steps {
        return false;
    }
    let kind = |t: &Tensor, k: usize| sycl_block_weight_kind(t.dtype).filter(|&(_, a)| k % a == 0);
    let fmts = [
        kind(l.wq, d),
        kind(l.wk, d),
        kind(l.wv, d),
        kind(l.wo, l.n_heads * l.hd),
        kind(l.gate, d),
        kind(l.up, d),
        kind(l.down, l.d_ff),
    ];
    if fmts.iter().any(|f| f.is_none()) {
        return false;
    }
    let mut h_norm2 = vec![0f32; d];
    let mut k_row = vec![0f32; l.n_kv * l.hd];
    let mut v_row = vec![0f32; l.n_kv * l.hd];
    let ran = with_gen_ctx(|ctx| {
        let (cap, valid) = {
            let g = ctx.gen_kv.as_ref()?;
            (g.cap, *g.valid.get(slot)?)
        };
        if valid < pos || pos >= cap {
            return None;
        }
        let mut w = [std::ptr::null::<std::ffi::c_void>(); 7];
        for (i, t) in [l.wq, l.wk, l.wv, l.wo, l.gate, l.up, l.down]
            .into_iter()
            .enumerate()
        {
            w[i] = resolve_block_weight_usm(ctx, t)? as *const std::ffi::c_void;
        }
        let k = |i: usize| fmts[i].map_or(0, |f| f.0);
        let g = ctx.gen_kv.as_mut()?;
        let (kmir, vmir) = (g.k[slot].as_mut_ptr(), g.v[slot].as_mut_ptr());
        // SAFETY: as `sycl_gen_prefill`; the decode block stages the host vectors into its
        // slot `step` before returning, and `h_norm2` / `k_row` / `v_row` are only written
        // without `defer` (never here).
        let r = unsafe {
            sk::decode_attn_block_usm_raw(
                &ctx.stream,
                w[0],
                k(0),
                w[1],
                k(1),
                w[2],
                k(2),
                w[3],
                k(3),
                Some((w[4], k(4), w[5], k(5), w[6], k(6), l.d_ff as u32)),
                l.attn_norm.as_ptr(),
                l.ffn_norm.as_ptr(),
                l.inv_freq.as_ptr(),
                hidden.as_mut_ptr(),
                h_norm2.as_mut_ptr(),
                k_row.as_mut_ptr(),
                v_row.as_mut_ptr(),
                kmir,
                vmir,
                l.n_heads as u32,
                l.n_kv as u32,
                l.hd as u32,
                d as u32,
                pos as u32,
                cap as u32,
                pos as u32 + 1,
                l.eps,
                l.window,
                l.softcap,
                sk::DecodeBlockExtras {
                    w8a8_codes: sycl_decode_w8a8_codes(),
                    ..l.extras()
                },
                sk::DecodeBlockChain {
                    slot: step as u32,
                    n_slots: n_steps as u32,
                    hidden_resident: resident,
                    defer: true,
                },
            )
        };
        match r {
            Ok((true, true)) => {
                if let Some(g) = ctx.gen_kv.as_mut() {
                    g.valid[slot] = pos + 1;
                }
                Some(true)
            }
            Ok(_) => Some(false),
            Err(_) => {
                note_sycl_failure();
                Some(false)
            }
        }
    })
    .unwrap_or(false);
    if ran {
        note_sycl_success();
    }
    ran
}

/// Complete the layers [`sycl_gen_decode`] chained: wait, and copy the residual they left
/// on the device into `hidden`. False = it could not be read (`hidden` is then stale).
pub(crate) fn sycl_gen_decode_drain(hidden: &mut [f32]) -> bool {
    let ok = USM_ATTN
        .with(|cell| {
            let slot = cell.try_borrow().ok()?;
            let ctx = slot.as_ref()?;
            // SAFETY: `hidden` is a live host slice; the slots it returns are not read.
            unsafe { sk::decode_block_drain(&ctx.stream, Some(hidden)) }
                .ok()
                .flatten()
                .map(|_| ())
        })
        .is_some();
    if !ok {
        note_sycl_failure();
    }
    ok
}

// ---- `GenModel` layers on the Metal blocks ----
// The Metal twin of the SYCL path above (`gen_arch/blocks.rs` drives both): the decode block
// CHAINED across a token's layers (one wait, at the drain) and the prefill block a layer a
// call with the residual kept on the device, each with the generic forward's extras
// (`mk::GenExtras`: sandwich norms, GeGLU). The host forward ran Gemma on an M4 one
// projection at a time, each a command buffer and a wait, and attended on the CPU: Gemma 3
// 1B decoded 15 tok/s (llama.cpp 101). Each K/V slot has an f32 mirror of every position
// (head-major; the blocks attend over f32 mirrors) in a context of its own, with its own
// stream — the llama path's `MLX_ATTN` context is shaped by one layer geometry. The host
// `KvStore` (f16) stays the source of truth, as on SYCL.

/// The thread's Metal gen context: per K/V slot, head-major `[n_kv][cap][hd]` f32 K and V
/// mirrors (shared memory: the host reads and writes them in place between commands).
/// `valid[s]`: rows `< valid[s]` of slot `s` hold the sequence `tag`'s K/V.
struct MlxGenCtx {
    k: Vec<mk::MlxDeviceBuffer<'static>>,
    v: Vec<mk::MlxDeviceBuffer<'static>>,
    geo: Vec<(usize, usize)>,
    cap: usize,
    tag: u64,
    valid: Vec<usize>,
    /// The last decode layer left the stream's chain open (its residual on the device).
    chained: bool,
    /// LAST: every buffer above borrows it (the `'static` is this context's lie), so they
    /// drop first.
    stream: mk::MlxStream,
}

thread_local! {
    static MLX_GEN: std::cell::RefCell<Option<MlxGenCtx>> = const { std::cell::RefCell::new(None) };
}

/// Whether `GenModel` layers run on the Metal device blocks: `RUSTLLAMA_GEN_MLX=0|1` off /
/// forced, else where the Metal prefill block's verdict is on (its probe grades the
/// generic forward's layer too) and no CUDA GPU is active.
pub fn mlx_gen_enabled() -> bool {
    static ON: OnceLock<Option<bool>> = OnceLock::new();
    let forced = *ON.get_or_init(
        || match std::env::var("RUSTLLAMA_GEN_MLX").ok().as_deref() {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        },
    );
    !cuda_active() && mlx_active() && forced.unwrap_or_else(mlx_prefill_block_enabled)
}

/// Whether a `GenModel` decode step runs on the Metal decode block (the llama path's
/// decode-block verdict too; `RUSTLLAMA_GEN_MLX=0` off).
pub fn mlx_gen_decode_enabled() -> bool {
    mlx_gen_enabled() && dev_attn_mlx_enabled()
}

/// [`sycl_gen_prepare`] on the Metal gen context (created here on first use).
pub(crate) fn mlx_gen_prepare(
    tag: u64,
    geo: &[(usize, usize)],
    prefix_ok: usize,
    pos0: usize,
    end: usize,
    seed: &mut dyn FnMut(usize, usize, &mut GenRowSink<'_>),
) -> bool {
    MLX_GEN
        .with(|cell| {
            let mut slot = cell.try_borrow_mut().ok()?;
            if slot.is_none() {
                *slot = Some(MlxGenCtx {
                    k: Vec::new(),
                    v: Vec::new(),
                    geo: Vec::new(),
                    cap: 0,
                    tag: 0,
                    valid: Vec::new(),
                    chained: false,
                    stream: mk::MlxStream::create(mlx_device_index())?,
                });
            }
            let ctx = slot.as_mut()?;
            if ctx.chained {
                // (The driver drains every chain it opens; a leftover is abandoned.)
                ctx.chained = false;
                // SAFETY: this thread's own stream; no residual is wanted.
                let _ = unsafe { mk::decode_block_drain(&ctx.stream, None) };
            }
            if !(ctx.geo == geo && ctx.cap >= end) {
                let old_cap = ctx.cap;
                // Free the old mirrors first (unified memory: they are the host's RAM).
                ctx.k.clear();
                ctx.v.clear();
                ctx.geo.clear();
                ctx.cap = 0;
                let cap = end.max(old_cap * 2).max(1024).next_multiple_of(256);
                for &(nkv, hd) in geo {
                    let bytes = (nkv * hd * cap * 4).max(4);
                    use dev_attn::AttnDev;
                    // SAFETY: the buffers live in `ctx` beside the stream they borrow, which
                    // drops after them (field order).
                    let (kb, vb) = unsafe {
                        (
                            dev_attn::MlxAttn::alloc_static(&ctx.stream, bytes)?,
                            dev_attn::MlxAttn::alloc_static(&ctx.stream, bytes)?,
                        )
                    };
                    ctx.k.push(kb);
                    ctx.v.push(vb);
                }
                ctx.geo = geo.to_vec();
                ctx.cap = cap;
                ctx.valid = vec![0; geo.len()];
            }
            if ctx.tag != tag {
                ctx.tag = tag;
                ctx.valid.iter_mut().for_each(|v| *v = 0);
            }
            let cap = ctx.cap;
            for s in 0..geo.len() {
                let have = ctx.valid[s].min(prefix_ok);
                if have < pos0 {
                    let (nkv, hd) = geo[s];
                    let n = nkv * cap * hd;
                    // SAFETY: shared memory of `n` f32 (allocated above); no command buffer
                    // is using it (no chain is open and the prefill block waits).
                    let (k, v) = unsafe {
                        (
                            std::slice::from_raw_parts_mut(ctx.k[s].as_mut_ptr() as *mut f32, n),
                            std::slice::from_raw_parts_mut(ctx.v[s].as_mut_ptr() as *mut f32, n),
                        )
                    };
                    seed(s, have, &mut |p, hh, kr, vr| {
                        let at = (hh * cap + p) * hd;
                        for (d, x) in k[at..at + hd].iter_mut().zip(kr) {
                            *d = half::f16::from_bits(*x).to_f32();
                        }
                        for (d, x) in v[at..at + hd].iter_mut().zip(vr) {
                            *d = half::f16::from_bits(*x).to_f32();
                        }
                    });
                }
                ctx.valid[s] = pos0;
            }
            Some(())
        })
        .is_some()
}

/// [`sycl_gen_read_rows`] on the Metal gen mirrors (their f32 rows to f16 bits, as the host
/// store holds them).
pub(crate) fn mlx_gen_read_rows(
    slot: usize,
    pos0: usize,
    n: usize,
    sink: &mut GenRowSink<'_>,
) -> bool {
    MLX_GEN
        .with(|cell| {
            let r = cell.try_borrow().ok()?;
            let ctx = r.as_ref()?;
            let (nkv, hd) = *ctx.geo.get(slot)?;
            if pos0 + n > ctx.cap {
                return None;
            }
            let len = nkv * ctx.cap * hd;
            // SAFETY: shared memory of `len` f32 the finished command buffers wrote.
            let (k, v) = unsafe {
                (
                    std::slice::from_raw_parts(ctx.k.get(slot)?.as_ptr() as *const f32, len),
                    std::slice::from_raw_parts(ctx.v.get(slot)?.as_ptr() as *const f32, len),
                )
            };
            let (mut kh, mut vh) = (vec![0u16; hd], vec![0u16; hd]);
            for p in pos0..pos0 + n {
                for hh in 0..nkv {
                    let at = (hh * ctx.cap + p) * hd;
                    for (d, x) in kh.iter_mut().zip(&k[at..at + hd]) {
                        *d = half::f16::from_f32(*x).to_bits();
                    }
                    for (d, x) in vh.iter_mut().zip(&v[at..at + hd]) {
                        *d = half::f16::from_f32(*x).to_bits();
                    }
                    sink(p, hh, &kh, &vh);
                }
            }
            Some(())
        })
        .is_some()
}

impl GenBlockLayer<'_> {
    /// The Metal blocks' format codes of q, k, v, o, gate, up, down, each K-aligned
    /// (`mlx_block_weight_kind`), and their device pointers in the matvec cache.
    fn mlx_weights(&self) -> Option<[mk::PrefillWeight; 7]> {
        let d = self.d_model;
        let ts = [
            self.wq, self.wk, self.wv, self.wo, self.gate, self.up, self.down,
        ];
        let ks = [d, d, d, self.n_heads * self.hd, d, d, self.d_ff];
        let mut w = [mk::PrefillWeight {
            ptr: std::ptr::null(),
            code: 0,
        }; 7];
        let mut cache = mlx_cache()?.lock().ok()?;
        for i in 0..7 {
            let (code, align) = mlx_block_weight_kind(ts[i].dtype)?;
            if ks[i] % align != 0 {
                return None;
            }
            let wb = as_bytes(ts[i]);
            w[i] = mk::PrefillWeight {
                ptr: cache.weight_device_ptr(wb.as_ptr() as usize, wb)?,
                code,
            };
        }
        Some(w)
    }

    fn mlx_extras(&self) -> mk::GenExtras {
        let p = |v: Option<&[f32]>| v.map_or(std::ptr::null(), |v| v.as_ptr());
        mk::GenExtras {
            post_attn_norm: p(self.post_attn_norm),
            post_ffn_norm: p(self.post_ffn_norm),
            gelu: self.gelu,
            need_ffn: true,
            kv_f16: false,
            chain: false,
        }
    }
}

/// [`sycl_gen_prefill`] on the Metal prefill block: layer `l` over the `n` rows at `pos0..`,
/// K/V into slot `slot`'s gen mirror, the residual kept on the device
/// ([`mlx_gen_prefill_fetch`]; `resident`: the previous call kept it). Waits.
pub(crate) fn mlx_gen_prefill(
    l: &GenBlockLayer,
    slot: usize,
    pos0: usize,
    n: usize,
    hidden: &mut [f32],
    resident: bool,
) -> bool {
    if n == 0 || !l.shapes_ok() || (!resident && hidden.len() != n * l.d_model) {
        return false;
    }
    let Some(w) = l.mlx_weights() else {
        return false;
    };
    MLX_GEN
        .with(|cell| {
            let mut r = cell.try_borrow_mut().ok()?;
            let ctx = r.as_mut()?;
            let (cap, valid) = (ctx.cap, *ctx.valid.get(slot)?);
            if ctx.chained || valid < pos0 || pos0 + n > cap {
                return None;
            }
            let weights = mk::PrefillWeights {
                q: w[0],
                k: w[1],
                v: w[2],
                o: w[3],
                gate: w[4],
                up: w[5],
                down: w[6],
                d_ff: l.d_ff as u32,
            };
            let p = |v: Option<&[f32]>| v.map_or(std::ptr::null(), |v| v.as_ptr());
            let norms = mk::PrefillNorms {
                attn_norm: l.attn_norm.as_ptr(),
                ffn_norm: l.ffn_norm.as_ptr(),
                inv_freq: l.inv_freq.as_ptr(),
                q_norm: p(l.q_norm),
                k_norm: p(l.k_norm),
                bias: [p(l.bias.0), p(l.bias.1), p(l.bias.2)],
            };
            let shape = mk::PrefillShape {
                n_heads: l.n_heads as u32,
                n_kv_heads: l.n_kv as u32,
                head_dim: l.hd as u32,
                d_model: l.d_model as u32,
                kv_len_base: pos0 as u32,
                n_new: n as u32,
                max_ctx: cap as u32,
                rms_eps: l.eps,
                window: l.window,
                softcap: l.softcap,
                rope_interleaved: false,
            };
            let (kmir, vmir) = (ctx.k[slot].as_mut_ptr(), ctx.v[slot].as_mut_ptr());
            // SAFETY: the weights are the matvec cache's uploads of the validated formats and
            // shapes; the norms / inv_freq / extras are host slices of the checked lengths;
            // `hidden` holds `n · d_model` floats (unread when resident); the mirrors are
            // slot `slot`'s `[n_kv][cap][hd]` f32 buffers on this stream, valid through
            // `pos0`. The call waits before returning.
            let r = unsafe {
                mk::prefill_block_f32(
                    &ctx.stream,
                    &weights,
                    &norms,
                    l.mlx_extras(),
                    hidden.as_mut_ptr(),
                    kmir,
                    vmir,
                    shape,
                    resident,
                    true,
                )
            };
            match r {
                Ok(true) => {
                    ctx.valid[slot] = pos0 + n;
                    Some(true)
                }
                _ => Some(false),
            }
        })
        .unwrap_or(false)
}

/// The residual [`mlx_gen_prefill`] kept on the device, into `hidden`.
pub(crate) fn mlx_gen_prefill_fetch(hidden: &mut [f32]) -> bool {
    MLX_GEN
        .with(|cell| {
            let r = cell.try_borrow().ok()?;
            let ctx = r.as_ref()?;
            // SAFETY: this thread's own stream; `hidden` is the kept chunk's size.
            unsafe { mk::prefill_block_fetch(&ctx.stream, hidden) }.then_some(())
        })
        .is_some()
}

/// [`sycl_gen_decode`] on the Metal decode block: layer `l` over the one row at `pos`,
/// CHAINED into the stream's open command buffer (the residual stays on the device until
/// [`mlx_gen_decode_drain`]). K/V into slot `slot`'s gen mirror (valid through `pos`). False
/// = declined, nothing encoded (an open chain stays for the drain).
pub(crate) fn mlx_gen_decode(
    l: &GenBlockLayer,
    slot: usize,
    pos: usize,
    hidden: &mut [f32],
) -> bool {
    let d = l.d_model;
    if !l.shapes_ok() || hidden.len() != d {
        return false;
    }
    let Some(w) = l.mlx_weights() else {
        return false;
    };
    let mut h_norm2 = vec![0f32; d];
    let mut k_row = vec![0f32; l.n_kv * l.hd];
    let mut v_row = vec![0f32; l.n_kv * l.hd];
    MLX_GEN
        .with(|cell| {
            let mut r = cell.try_borrow_mut().ok()?;
            let ctx = r.as_mut()?;
            let (cap, valid) = (ctx.cap, *ctx.valid.get(slot)?);
            if valid < pos || pos >= cap {
                return None;
            }
            let p = |v: Option<&[f32]>| v.map_or(std::ptr::null(), |v| v.as_ptr());
            let (kmir, vmir) = (ctx.k[slot].as_mut_ptr(), ctx.v[slot].as_mut_ptr());
            // SAFETY: as `mlx_gen_prefill`; `hidden` / `h_norm2` / `k_row` / `v_row` are
            // sized to the dims (written only where the layer does not chain). `chain_in`
            // continues the chain the previous layer left open on this stream.
            let res = unsafe {
                mk::decode_attn_block_f32(
                    &ctx.stream,
                    w[0].ptr,
                    w[0].code,
                    w[1].ptr,
                    w[1].code,
                    w[2].ptr,
                    w[2].code,
                    w[3].ptr,
                    w[3].code,
                    Some((
                        w[4].ptr,
                        w[4].code,
                        w[5].ptr,
                        w[5].code,
                        w[6].ptr,
                        w[6].code,
                        l.d_ff as u32,
                    )),
                    l.attn_norm.as_ptr(),
                    l.ffn_norm.as_ptr(),
                    l.inv_freq.as_ptr(),
                    p(l.q_norm),
                    p(l.k_norm),
                    [p(l.bias.0), p(l.bias.1), p(l.bias.2)],
                    l.mlx_extras(),
                    hidden.as_mut_ptr(),
                    h_norm2.as_mut_ptr(),
                    k_row.as_mut_ptr(),
                    v_row.as_mut_ptr(),
                    kmir,
                    vmir,
                    l.n_heads as u32,
                    l.n_kv as u32,
                    l.hd as u32,
                    d as u32,
                    pos as u32,
                    cap as u32,
                    pos as u32 + 1,
                    l.eps,
                    l.window as i32,
                    l.softcap,
                    false,
                    ctx.chained,
                    true,
                )
            };
            match res {
                Ok((true, true, chained)) => {
                    // (Unchained, the block wrote `hidden` and this row into the mirror.)
                    ctx.chained = chained;
                    ctx.valid[slot] = pos + 1;
                    Some(true)
                }
                _ => Some(false),
            }
        })
        .unwrap_or(false)
}

/// Complete the layers [`mlx_gen_decode`] chained: wait, and copy the residual into `hidden`
/// (already there where the last layer did not chain). False = the GPU failed.
pub(crate) fn mlx_gen_decode_drain(hidden: &mut [f32]) -> bool {
    MLX_GEN
        .with(|cell| {
            let mut r = cell.try_borrow_mut().ok()?;
            let ctx = r.as_mut()?;
            if !std::mem::take(&mut ctx.chained) {
                return Some(());
            }
            // SAFETY: this thread's own stream; `hidden` is the model's width.
            unsafe { mk::decode_block_drain(&ctx.stream, Some(hidden)) }.ok()
        })
        .is_some()
}

/// Whether the hybrid (qwen35) forward runs device-resident on the SYCL GPU
/// (`llama_arch/hybrid_sycl.rs`): its own kernels' parity verdict (`hyb:dev_sycl`) and the
/// decode / prefill blocks' gates, whose matvecs, GEMMs and flash kernels it runs.
/// `RUSTLLAMA_HYBRID_DEVICE=0|1` overrides (as for the CUDA forward).
pub(crate) fn sycl_hyb_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    !cuda_active()
        && usm_attn_enabled()
        && *ON.get_or_init(|| {
            env_override("RUSTLLAMA_HYBRID_DEVICE").unwrap_or_else(|| {
                sycl_prefill_block_enabled()
                    && dev_attn_sycl_enabled()
                    && kernel_verdict(rustllama_tuner::VERDICT_HYB_DEV_SYCL)
            })
        })
}

/// Whether the SYCL hybrid forward runs `w` with K = `k` at every row count: a format both
/// the decode block's matvec and the prefill block's GEMM take, K a whole number of its
/// blocks.
pub(crate) fn sycl_hyb_fits(w: &Tensor, k: usize) -> bool {
    [
        sycl_block_weight_kind(w.dtype),
        sycl_prefill_weight_kind(w.dtype),
    ]
    .iter()
    .all(|kd| kd.is_some_and(|(_, bl)| k % bl == 0))
}

/// The SYCL hybrid forward's view of the thread's USM context: its stream and the weights'
/// USM copies.
pub(crate) struct SyclHybCtx<'a> {
    ctx: &'a mut UsmAttnContext,
}

impl SyclHybCtx<'_> {
    pub(crate) fn stream(&self) -> &sk::SyclStream {
        &self.ctx.stream
    }

    /// `w`'s USM bytes and block format code for a call over `n` rows of K = `k` (the decode
    /// block's matvec formats at one row, the prefill block's GEMM formats past it); `None`
    /// = a format or K the kernels do not take, or the upload was declined.
    pub(crate) fn weight(
        &mut self,
        w: &Tensor,
        k: usize,
        n: usize,
    ) -> Option<(*const std::ffi::c_void, i32)> {
        let (code, bl) = if n <= 1 {
            sycl_block_weight_kind(w.dtype)?
        } else {
            sycl_prefill_weight_kind(w.dtype)?
        };
        if k % bl != 0 {
            return None;
        }
        let p = resolve_block_weight_usm(self.ctx, w)?;
        Some((p as *const std::ffi::c_void, code))
    }
}

/// Run `f` over the thread's USM context (built where there is none) and its hybrid slot
/// (taken out for the call, put back after). `None` = no SYCL context.
pub(crate) fn with_sycl_hyb<R>(
    f: impl FnOnce(&mut SyclHybCtx<'_>, &mut Option<Box<dyn std::any::Any>>) -> Option<R>,
) -> Option<R> {
    with_gen_ctx(|ctx| {
        let mut slot = ctx.hyb.take();
        let r = f(&mut SyclHybCtx { ctx: &mut *ctx }, &mut slot);
        ctx.hyb = slot;
        r
    })
}

/// Whether the hybrid (qwen35) forward runs device-resident on the Metal GPU
/// (`llama_arch/hybrid_mlx.rs`): its kernels' parity verdict (`hyb:dev_mlx`, `doctor
/// --metal-parity`) and every hybrid pipeline built on the device. `RUSTLLAMA_HYBRID_DEVICE
/// =0|1` overrides the verdict (as for the CUDA / SYCL forwards). WRITE-BLIND.
pub(crate) fn mlx_hyb_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    !cuda_active()
        && mlx_active()
        && *ON.get_or_init(|| {
            env_override("RUSTLLAMA_HYBRID_DEVICE")
                .unwrap_or_else(|| kernel_verdict(rustllama_tuner::VERDICT_HYB_DEV_MLX))
                && mk::MlxStream::create(mlx_device_index()).is_some_and(|s| mk::hyb::available(&s))
        })
}

/// The Metal device the matvec cache (and so every weight upload) is on.
fn mlx_device_index() -> u32 {
    mlx_cache()
        .and_then(|c| c.lock().ok().map(|g| g.device()))
        .unwrap_or(0)
}

/// Whether the Metal hybrid forward runs `w` with K = `k`: a block format the base matvec
/// library has (the fast kernels are taken where they apply), K a whole number of blocks.
pub(crate) fn mlx_hyb_fits(w: &Tensor, k: usize) -> bool {
    mlx_block_weight_kind(w.dtype).is_some_and(|(_, bl)| k % bl == 0)
}

/// The Metal hybrid forward's view of its thread context: the stream it encodes on and the
/// weights' uploads (the matvec cache's, keyed on the host bytes).
pub(crate) struct MlxHybCtx<'a> {
    stream: &'a mk::MlxStream,
}

impl MlxHybCtx<'_> {
    pub(crate) fn stream(&self) -> &mk::MlxStream {
        self.stream
    }

    /// `w`'s device bytes and block format code for K = `k`; `None` = a format or K the
    /// kernels do not take, or the cache declined the upload.
    pub(crate) fn weight(
        &mut self,
        w: &Tensor,
        k: usize,
    ) -> Option<(*const std::ffi::c_void, i32)> {
        let (code, bl) = mlx_block_weight_kind(w.dtype)?;
        if k % bl != 0 {
            return None;
        }
        let wb = as_bytes(w);
        let p = mlx_cache()?
            .lock()
            .ok()?
            .weight_device_ptr(wb.as_ptr() as usize, wb)?;
        Some((p, code))
    }
}

/// The thread's Metal hybrid context: the forward's device data, then its stream (the data
/// drops first).
struct MlxHybSlot {
    hyb: Option<Box<dyn std::any::Any>>,
    stream: mk::MlxStream,
}

thread_local! {
    static MLX_HYB: std::cell::RefCell<Option<MlxHybSlot>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` over the thread's Metal hybrid context (built where there is none) and its
/// hybrid slot (taken out for the call, put back after). `None` = no Metal stream.
pub(crate) fn with_mlx_hyb<R>(
    f: impl FnOnce(&mut MlxHybCtx<'_>, &mut Option<Box<dyn std::any::Any>>) -> Option<R>,
) -> Option<R> {
    MLX_HYB.with(|cell| {
        let mut g = cell.try_borrow_mut().ok()?;
        if g.is_none() {
            *g = Some(MlxHybSlot {
                hyb: None,
                stream: mk::MlxStream::create(mlx_device_index())?,
            });
        }
        let sl = g.as_mut()?;
        let mut slot = sl.hyb.take();
        let r = f(&mut MlxHybCtx { stream: &sl.stream }, &mut slot);
        sl.hyb = slot;
        r
    })
}

/// Read the FFN input an attention-only [`try_prefill_block_sycl_f32`] call (`dense_ffn`
/// `None`) left on the device — the chunk's post-attention norm, `n_new · d_model` — into
/// `out`, for the router. Waits for the queue. `false` = no attention-only block left one
/// of that size (or an FFI error); the residual stays on the device either way.
pub fn fetch_prefill_ffn_in_sycl(out: &mut [f32]) -> bool {
    let ok = USM_ATTN.with(|cell| {
        let Ok(slot) = cell.try_borrow() else {
            return false;
        };
        let Some(ctx) = slot.as_ref() else {
            return false;
        };
        matches!(sk::prefill_block_fetch_ffn_in(&ctx.stream, out), Ok(true))
    });
    if !ok {
        note_sycl_failure();
    }
    ok
}

/// Whether a MoE layer's PREFILL runs on the SYCL device: the prefill block takes its
/// attention alone, [`try_moe_prefill_sycl`] its experts, the residual staying on the
/// device. `RUSTLLAMA_SYCL_MOE_PREFILL=0|1` off / forced, else the parity verdict
/// `moe:dev_prefill_sycl` (fail-closed); either way only where the prefill block itself
/// runs ([`sycl_prefill_block_enabled`]).
pub fn sycl_moe_prefill_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        verdict_gate(
            "RUSTLLAMA_SYCL_MOE_PREFILL",
            rustllama_tuner::VERDICT_MOE_DEV_PREFILL_SYCL,
        )
    }) && sycl_prefill_block_enabled()
}

/// Whether [`try_moe_prefill_sycl`] can take a layer whose experts are of these formats
/// and widths — checked BEFORE the attention-only block runs and the chunk is routed.
/// `shared`: the shared expert's gate / down formats and width.
pub fn sycl_moe_prefill_ready(
    expert_gu: Dtype,
    expert_down: Dtype,
    d_model: usize,
    d_ff: usize,
    shared: Option<(Dtype, Dtype, usize)>,
) -> bool {
    let fits = |gu: Dtype, dn: Dtype, ff: usize| {
        matches!(
            (sycl_prefill_weight_kind(gu), sycl_prefill_weight_kind(dn)),
            (Some((_, agu)), Some((_, ad))) if d_model % agu == 0 && ff > 0 && ff % ad == 0
        )
    };
    sycl_moe_prefill_enabled()
        && !cuda_active()
        && usm_attn_enabled()
        && fits(expert_gu, expert_down, d_ff)
        && shared.is_none_or(|(g, dn, ff)| fits(g, dn, ff))
}

/// A MoE layer's routed + shared experts over an `n_tok`-token prefill chunk on the SYCL
/// device, queued (no wait) on the residual an attention-only
/// [`try_prefill_block_sycl_f32`] call kept there, over the FFN input it left — the SYCL
/// twin of [`try_moe_ffn_prefill_cuda`], with the same routing arguments: the chunk's
/// `n_tok · top_k` (token, pick) rows sorted by expert (`perm`: sorted row → token;
/// `groups`: `(first row, rows, expert)`; `combine[t · top_k + j]`: token `t`'s pick `j`'s
/// sorted row; `wts`: its routing weight), `shared` with its per-token gate
/// `shared_scale` (else 1). Each expert's gate / up / down is one GEMM over its rows, the
/// SwiGLU and both activation quantizations one launch each, and one combine adds every
/// token's picks and shared expert into the residual. The host path ran each expert's
/// three GEMMs as staged calls with a wait each. `false` = nothing queued (formats, an
/// upload, or the C++ side declined): the residual is unchanged on the device.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_prefill_sycl(
    n_tok: usize,
    d_model: usize,
    d_ff: usize,
    top_k: usize,
    perm: &[i32],
    combine: &[i32],
    wts: &[f32],
    groups: &[(usize, usize, usize)],
    gate: &[Tensor],
    up: &[Tensor],
    down: &[Tensor],
    shared: Option<(&Tensor, &Tensor, &Tensor)>,
    shared_scale: Option<&[f32]>,
) -> bool {
    if !sycl_moe_prefill_enabled() || groups.is_empty() {
        return false;
    }
    // One format for every routed gate and up, one for every down.
    let e0 = groups[0].2;
    if e0 >= gate.len() || e0 >= down.len() {
        return false;
    }
    let (dg, dd) = (gate[e0].dtype, down[e0].dtype);
    if groups.iter().any(|&(_, _, e)| {
        e >= gate.len()
            || e >= up.len()
            || e >= down.len()
            || gate[e].dtype != dg
            || up[e].dtype != dg
            || down[e].dtype != dd
    }) {
        return false;
    }
    let (Some((kgu, agu)), Some((kd, ad))) =
        (sycl_prefill_weight_kind(dg), sycl_prefill_weight_kind(dd))
    else {
        return false;
    };
    if d_model % agu != 0 || d_ff % ad != 0 {
        return false;
    }
    let shared = match shared {
        Some((g, u, dn)) => {
            let ff = crate::moe::shared_expert_width(g, d_model);
            match (
                sycl_prefill_weight_kind(g.dtype),
                sycl_prefill_weight_kind(dn.dtype),
            ) {
                (Some((ks, a1)), Some((ksd, a2)))
                    if g.dtype == u.dtype && d_model % a1 == 0 && ff > 0 && ff % a2 == 0 =>
                {
                    Some((g, u, dn, ks, ksd, ff))
                }
                _ => return false,
            }
        }
        None => None,
    };
    let start: Vec<i32> = groups.iter().map(|g| g.0 as i32).collect();
    let cnt: Vec<i32> = groups.iter().map(|g| g.1 as i32).collect();
    let ran = USM_ATTN.with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else {
            return false;
        };
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        // Every pointer before anything is queued.
        let n = groups.len();
        let (mut pg, mut pu, mut pd) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for &(_, _, e) in groups {
            let (Some(g), Some(u), Some(d)) = (
                resolve_block_weight_usm(ctx, &gate[e]),
                resolve_block_weight_usm(ctx, &up[e]),
                resolve_block_weight_usm(ctx, &down[e]),
            ) else {
                return false;
            };
            pg.push(g as *const std::ffi::c_void);
            pu.push(u as *const std::ffi::c_void);
            pd.push(d as *const std::ffi::c_void);
        }
        let sh = match shared {
            Some((g, u, dn, ks, ksd, ff)) => {
                let (Some(gp), Some(up_), Some(dp)) = (
                    resolve_block_weight_usm(ctx, g),
                    resolve_block_weight_usm(ctx, u),
                    resolve_block_weight_usm(ctx, dn),
                ) else {
                    return false;
                };
                Some(sk::MoePrefillShared {
                    gate: gp as *const std::ffi::c_void,
                    up: up_ as *const std::ffi::c_void,
                    kgu: ks,
                    down: dp as *const std::ffi::c_void,
                    kd: ksd,
                    d_ff: ff,
                    scale: shared_scale,
                })
            }
            None => None,
        };
        let routed = sk::MoePrefillRouted {
            top_k,
            perm,
            combine,
            wts,
            start: &start,
            cnt: &cnt,
            gate: &pg,
            up: &pu,
            kgu,
            down: &pd,
            kd,
            d_ff,
        };
        // SAFETY: the pointers are this context's cached uploads (or preloaded USM) of
        // the experts' weights, in the formats and shapes checked above; they live as long
        // as the context, past the stream's next sync.
        let r = unsafe {
            sk::moe_prefill_usm(
                &ctx.stream,
                n_tok,
                d_model,
                &routed,
                sh.as_ref(),
                sycl_prefill_w8a8_codes(),
            )
        };
        match r {
            Ok(v) => v,
            Err(_) => {
                note_sycl_failure();
                false
            }
        }
    });
    if ran {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                "SYCL MoE PREFILL ENGAGED — a MoE layer's attention runs in the prefill block \
                 and its experts as one GEMM each over their sorted rows, the residual kept on \
                 the device (verdict moe:dev_prefill_sycl) (logged once)"
            );
        });
    }
    ran
}

/// Whether the Feature-1c Apple-Metal/MLX device-resident DECODE attention block
/// is enabled. The MLX twin of [`dev_attn_enabled`] / [`dev_attn_sycl_enabled`]:
/// **AUTOMATIC, no env var** — perf-gated on verdict
/// [`VERDICT_ATTN_DEV_RESIDENT_BLOCK_MLX`] (persisted by the MLX arm of
/// `tune --dev-attn`). The tuner's per-arm force override (shared with the
/// CUDA/SYCL blocks via `DEV_ATTN_FORCE`) short-circuits the verdict so the A/B
/// drives both arms. Fail-closed: unmeasured / not-a-win ⇒ off (the per-op MLX
/// path runs). The block is correctness-validated (`doctor --metal-parity`), so
/// the gate is purely perf.
fn dev_attn_mlx_enabled() -> bool {
    // PP-2: off under a multi-device pipeline split (defense-in-depth; in-box MLX
    // is single-GPU, so this is reachable only via the future multi-Mac phase).
    if pipeline_active() {
        return false;
    }
    match DEV_ATTN_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| kernel_verdict(rustllama_tuner::VERDICT_ATTN_DEV_RESIDENT_BLOCK_MLX))
}

/// Feature-1c weight-format support gate: the Metal decode block's format code
/// ([`block_fmt`], the codes every backend shares) + K alignment of a weight. `None` = a
/// format the device-resident block doesn't dispatch (the caller then declines → the
/// per-op MLX/CPU ladder runs). `mlx_block_matvec_kernel` in rsl_mlx.mm maps each code to
/// its base packed matvec; every base packed matvec shares the block's bindings.
fn mlx_block_weight_kind(dtype: Dtype) -> Option<(i32, usize)> {
    // codes past IQ1_M are GGUF layouts Metal re-lays at load (types 39 / 40 / 42)
    block_fmt(dtype)
        .filter(|f| f.code() <= BlockFmt::Iq1M.code())
        .map(|f| (f.code(), f.block_len()))
}

/// Resolve a weight tensor to a live MLX device pointer for the device-resident
/// block: the per-op matvec cache's upload of it (`MlxMatvecCache::weight_device_ptr`,
/// keyed on the host bytes' address) — the block kept a private upload of every
/// q/k/v/o weight before, a second, unbudgeted copy beside the cache's. `None` ⇒ the
/// cache declined (budget, layer streaming) and the caller falls back. The pointer is
/// a registry-owned buffer's base, stable until the cache clears (model unload /
/// reload, which drops this context too).
fn resolve_block_weight_mlx(
    _ctx: &mut MlxAttnContext,
    w: &Tensor,
) -> Option<*const std::ffi::c_void> {
    let wb = as_bytes(w);
    let mut guard = mlx_cache()?.lock().ok()?;
    guard.weight_device_ptr(wb.as_ptr() as usize, wb)
}

/// Feature 1c: run the WHOLE DECODE attention block for one token on the Apple
/// Metal GPU as ONE command buffer with ONE compute encoder (one sync per layer)
/// — the MLX twin of [`try_decode_attn_block_cuda_f32`] /
/// [`try_decode_attn_block_sycl_f32`]. Collapses the per-op `commit` +
/// `waitUntilCompleted` flood (rmsnorm, 3 qkv matvecs, 2 RoPEs, 2 KV-mirror
/// writes, flash-decode, o matvec, residual+norm) into ONE committed buffer that
/// syncs once, with the activation resident in a single MTLBuffer across every
/// op. On success `hidden` is updated (residual done), `h_norm2` holds the
/// post-attn RMSNorm (the FFN input), the host KV cache is appended + coherent,
/// and the device F32 KV mirror + `kv_valid_len_f32` advanced — so the whole host
/// attention path is skipped. Returns `false` (caller runs the per-op MLX/CPU
/// ladder, host buffers untouched) unless the perf verdict is on, MLX is active and
/// q/k/v/o are block formats the Metal block has a matvec for (`mlx_block_weight_kind`:
/// every GGUF block format). q/k/v biases and the Qwen3 q/k head RMSNorm run in the
/// block (bias, head norm, RoPE — the host order). `host_kv` is the layer's host K/V
/// slabs (f32 or f16), used to seed the mirror's prefill history and given this token's
/// rows. The mirror is f32: under f16 host K/V it holds the rows this sequence computed
/// unrounded and a rebuilt mirror their f16 copies — the same values to f16 rounding, as
/// a CUDA mirror rebuilt from packed host K/V. Optional fused dense SwiGLU FFN (`dense_ffn
/// = Some((w_gate, w_up, w_down, d_ff))`) runs the whole dense layer in the one
/// command buffer, matching the CUDA/SYCL blocks; `None` ⇒ attention-only (MoE /
/// hybrid layers keep the host FFN). Returns `(attn_ran, ffn_ran)`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn try_decode_attn_block_mlx_f32(
    w_q: &Tensor,
    w_k: &Tensor,
    w_v: &Tensor,
    w_o: &Tensor,
    attn_norm: &[f32],
    post_norm: &[f32],
    q_norm: Option<&[f32]>,
    k_norm: Option<&[f32]>,
    qkv_bias: [Option<&[f32]>; 3],
    inv_freq: &[f32],
    // q / k stored with interleaved rotation pairs (the llama family's GGUF layout).
    rope_interleaved: bool,
    hidden: &mut [f32],
    h_norm2: &mut [f32],
    k_buf: &mut [f32],
    v_buf: &mut [f32],
    mut host_kv: HostKvRows<'_>,
    // Optional dense SwiGLU FFN `(w_gate, w_up, w_down, d_ff)`; `None` ⇒
    // attention-only. Mirrors `try_decode_attn_block_cuda_f32`'s `dense_ffn`.
    dense_ffn: Option<(&Tensor, &Tensor, &Tensor, usize)>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_model: usize,
    pos: usize,
    max_ctx: usize,
    n_layers: usize,
    layer_idx: usize,
    rms_eps: f32,
    // Per-layer SWA window (0=full causal) + Gemma2 attention-logit soft-cap
    // (0=off) for THIS layer's flash-decode inside the block. Passthrough no-ops
    // at 0, so a non-SWA / non-Gemma2 layer is byte-identical.
    window: u32,
    softcap: f32,
    // CHAINING (the SYCL block's, [`try_decode_attn_block_sycl_f32`]). `hidden_resident`:
    // the previous layer's block returned `chained`, so the residual is in the Metal
    // stream's chain buffer and `hidden` is stale and not read — on a decline the caller
    // must [`mlx_decode_chain_drain`] it back first. `chain`: let this layer chain too
    // when its FFN runs on the device — encoded into the open command buffer, nothing
    // committed; `hidden` and the host K/V row are written only by the drain.
    hidden_resident: bool,
    chain: bool,
    // A MoE layer whose FFN may be ROUTED on the device right after this block (no
    // `dense_ffn`): where it resolves ([`mlx_routed_resolve`]) and `chain` is set, the block
    // chains with its attention alone and the router + picked experts are encoded into the
    // same chain — `(true, true, true)`, as a dense layer whose FFN ran here.
    moe_routed: Option<&DevMoeRouted<'_>>,
) -> (bool, bool, bool) {
    // Gates: perf verdict/force, MLX active for this layer.
    if !dev_attn_mlx_enabled() || !mlx_active() || !gpu_active_for_current_layer() {
        return (false, false, false);
    }
    let d_q = n_heads * head_dim;
    let d_kv = n_kv_heads * head_dim;
    // The optional head norms / biases must be the sizes the block stages.
    if q_norm.is_some_and(|w| w.len() != head_dim)
        || k_norm.is_some_and(|w| w.len() != head_dim)
        || qkv_bias
            .iter()
            .zip([d_q, d_kv, d_kv])
            .any(|(b, n)| b.is_some_and(|b| b.len() != n))
    {
        return (false, false, false);
    }
    if hidden.len() != d_model
        || h_norm2.len() != d_model
        || k_buf.len() != d_kv
        || v_buf.len() != d_kv
        || attn_norm.len() != d_model
        || post_norm.len() != d_model
        || inv_freq.len() != head_dim / 2
        || head_dim % 2 != 0
        || n_kv_heads == 0
        || n_heads % n_kv_heads != 0
        || layer_idx >= n_layers
        || pos >= max_ctx
        || !host_kv.holds(d_kv * max_ctx)
    {
        return (false, false, false);
    }
    // Weight-format gate: all four must be a supported code AND K-aligned. q/k/v
    // consume K = d_model; o consumes K = d_q.
    let (Some((kq, aq)), Some((kk, ak)), Some((kv_c, av)), Some((ko, ao))) = (
        mlx_block_weight_kind(w_q.dtype),
        mlx_block_weight_kind(w_k.dtype),
        mlx_block_weight_kind(w_v.dtype),
        mlx_block_weight_kind(w_o.dtype),
    ) else {
        return (false, false, false);
    };
    if d_model % aq != 0 || d_model % ak != 0 || d_model % av != 0 || d_q % ao != 0 {
        return (false, false, false);
    }
    // Dense-FFN format gate (mirrors the CUDA/SYCL paths): build the device-FFN
    // arg only when the caller asked AND all three FFN weights are supported +
    // K-aligned (gate/up consume K=d_model, down consumes K=d_ff). Any miss ⇒
    // FFN on the host (`None`), the block stays attention-only.
    let ffn_fmt: Option<((i32, i32, i32), usize)> = dense_ffn.and_then(|(wg, wu, wd, d_ff)| {
        if d_ff == 0 {
            return None;
        }
        let (kg, ag) = mlx_block_weight_kind(wg.dtype)?;
        let (ku, au) = mlx_block_weight_kind(wu.dtype)?;
        let (kd, ad) = mlx_block_weight_kind(wd.dtype)?;
        if d_model % ag != 0 || d_model % au != 0 || d_ff % ad != 0 {
            return None;
        }
        Some(((kg, ku, kd), d_ff))
    });
    let cfg = MlxAttnConfig {
        n_layers: n_layers as u32,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv_heads as u32,
        head_dim: head_dim as u32,
        max_ctx: max_ctx as u32,
    };
    // Unified memory ([`mlx_unified_kv`]): the host slabs ARE the mirror — the block writes
    // this token's row into them and attends over them; nothing is seeded or written back.
    let unified = host_kv.mlx_mirror();
    // Else seed the F32 KV mirror with the prefill history rows [valid..pos) from the
    // host KV cache (a no-op once resident) BEFORE borrowing the context below —
    // this call re-enters MLX_ATTN itself, so it must not nest inside our own
    // borrow. After it, `kv_valid_len_f32[layer_idx] == pos` (so the gap check
    // passes) and the context exists with the matching cfg. Identical to the seed
    // the per-op MLX flash-decode path runs.
    if unified.is_none() {
        let (k_src, v_src) = host_kv.src();
        dev_attn::decode_seed_kv_rows::<dev_attn::MlxAttn>(
            k_src,
            v_src,
            layer_idx,
            pos as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            max_ctx as u32,
            n_layers as u32,
        );
    }
    let kv_len = (pos + 1) as u32;
    let mirror_bytes = n_kv_heads * max_ctx * head_dim * 4;
    // Returns `(ran, ffn_ran)` like the SYCL path: `ran` = the device block
    // handled this layer's attention; `ffn_ran` = the fused dense FFN also ran on
    // device (host FFN skipped). `(false, _)` ⇒ decline to the per-op/CPU ladder.
    // The routed MoE FFN could not follow a block that chained for it: see below.
    let moe_recover = std::cell::Cell::new(false);
    let (ran, ffn_ran, chained) = MLX_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_rebuild = match slot.as_ref() {
            Some(ctx) => ctx.cfg != cfg,
            None => true,
        };
        if needs_rebuild {
            if hidden_resident {
                // The open chain lives on this context's stream: the caller drains it.
                return (false, false, false);
            }
            *slot = MlxAttnContext::try_new(cfg);
            if slot.is_none() {
                return (false, false, false);
            }
        }
        let ctx = slot.as_mut().expect("mlx ctx just built");
        // F32 staleness + contiguous-validity gate (same as the per-op decode
        // path): a new sequence (epoch bump) invalidates every layer's resident
        // length; the flash below reads rows [0, pos] from the mirror, so a gap
        // means the seed couldn't fill the history → decline to the CPU path.
        let epoch = USM_KV_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if ctx.kv_epoch_f32 != epoch {
            for v in ctx.kv_valid_len_f32.iter_mut() {
                *v = 0;
            }
            ctx.kv_epoch_f32 = epoch;
        }
        let valid = ctx.kv_valid_len_f32[layer_idx];
        if unified.is_none() {
            if pos as u32 > valid {
                return (false, false, false);
            }
            // Ensure the layer's persistent F32 K/V mirrors exist (the seed normally
            // allocated them already; this covers pos==0 with no history to seed).
            if !ensure_mlx_dev(&mut ctx.dev_k_mirror[layer_idx], &ctx.stream, mirror_bytes)
                || !ensure_mlx_dev(&mut ctx.dev_v_mirror[layer_idx], &ctx.stream, mirror_bytes)
            {
                return (false, false, false);
            }
        }
        // Resolve the four weights to device pointers (cached per-block upload).
        // Sequential (not a tuple) because each borrows `ctx` mutably to upload;
        // the returned `*const c_void` points at the STABLE device allocation.
        let Some(wq_ptr) = resolve_block_weight_mlx(ctx, w_q) else {
            return (false, false, false);
        };
        let Some(wk_ptr) = resolve_block_weight_mlx(ctx, w_k) else {
            return (false, false, false);
        };
        let Some(wv_ptr) = resolve_block_weight_mlx(ctx, w_v) else {
            return (false, false, false);
        };
        let Some(wo_ptr) = resolve_block_weight_mlx(ctx, w_o) else {
            return (false, false, false);
        };
        // Resolve the dense-FFN weights the same way (only when the format gate
        // accepted them). SEQUENTIAL `let`s so each reborrows `ctx` in turn (the
        // returned device pointer is a raw ptr that does not hold the borrow). A
        // resolve miss drops to attention-only (`None`) rather than declining the
        // whole block — the attention still runs device-resident and the host FFN
        // takes over.
        let dense_ffn_raw = if let Some(((kg, ku, kd), d_ff)) = ffn_fmt {
            // ffn_fmt is Some only when `dense_ffn` was Some (format gate above).
            let (wg_t, wu_t, wd_t) = dense_ffn.map(|t| (t.0, t.1, t.2)).unwrap();
            let rg = resolve_block_weight_mlx(ctx, wg_t);
            let ru = resolve_block_weight_mlx(ctx, wu_t);
            let rd = resolve_block_weight_mlx(ctx, wd_t);
            if let (Some(wg), Some(wu), Some(wd)) = (rg, ru, rd) {
                Some((wg, kg, wu, ku, wd, kd, d_ff as u32))
            } else {
                None
            }
        } else {
            None
        };
        // A MoE layer whose router and experts can follow on the device: the block chains
        // with its attention alone, leaving the FFN input for them.
        let moe_dev = match moe_routed {
            Some(m) if chain && dense_ffn_raw.is_none() => {
                mlx_routed_resolve(&ctx.stream, m, d_model)
            }
            _ => None,
        };
        if moe_dev.is_some() {
            mk::decode_block_next_moe(&ctx.stream);
        }
        // Chain only a layer whose FFN runs here too (nobody then reads `h_norm2`).
        let defer = chain && (dense_ffn_raw.is_some() || moe_dev.is_some());
        // Extract the remaining raw pointers (raw ptrs don't hold the borrow).
        let stream_raw: *const mk::MlxStream = &ctx.stream;
        let (kmir, vmir, kv_f16) = match unified {
            Some(m) => m,
            None => (
                ctx.dev_k_mirror[layer_idx].as_mut().unwrap().as_mut_ptr(),
                ctx.dev_v_mirror[layer_idx].as_mut().unwrap().as_mut_ptr(),
                false,
            ),
        };
        // SAFETY: weight device pointers are live (cached on this ctx's stream);
        // the host slices (`hidden`/`h_norm2`/`k_buf`/`v_buf`/norms/`inv_freq`)
        // are sized to the dims (validated above); `kmir`/`vmir` are this ctx's
        // F32 K/V mirrors, seeded to `pos`; the block syncs before returning so
        // there's no host/device overlap on the staged slab. The dense-FFN device
        // pointers (when `Some`) are likewise stable cached uploads.
        let res = unsafe {
            mk::decode_attn_block_f32(
                &*stream_raw,
                wq_ptr,
                kq,
                wk_ptr,
                kk,
                wv_ptr,
                kv_c,
                wo_ptr,
                ko,
                dense_ffn_raw,
                attn_norm.as_ptr(),
                post_norm.as_ptr(),
                inv_freq.as_ptr(),
                q_norm.map_or(std::ptr::null(), |w| w.as_ptr()),
                k_norm.map_or(std::ptr::null(), |w| w.as_ptr()),
                qkv_bias.map(|b| b.map_or(std::ptr::null(), |b| b.as_ptr())),
                mk::GenExtras {
                    kv_f16,
                    ..Default::default()
                },
                hidden.as_mut_ptr(),
                h_norm2.as_mut_ptr(),
                k_buf.as_mut_ptr(),
                v_buf.as_mut_ptr(),
                kmir,
                vmir,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                d_model as u32,
                pos as u32,
                max_ctx as u32,
                kv_len,
                rms_eps,
                window as i32,
                softcap,
                rope_interleaved,
                hidden_resident,
                defer,
            )
        };
        match res {
            Ok((true, mut ffn, chained)) => {
                // The device KV-write scattered mirror row [pos]; advance the
                // valid range the same way the per-op decode path does. (Unified: the row
                // went into the host slab — this context's own mirror holds nothing new.)
                if unified.is_none() && pos as u32 == valid {
                    ctx.kv_valid_len_f32[layer_idx] = pos as u32 + 1;
                }
                if let (true, false, Some(dev)) = (chained, ffn, moe_dev.as_ref()) {
                    // The routed MoE FFN, into the chain the attention-only block left.
                    // SAFETY: as the dry run's pointers; the chain is open on this stream.
                    let sel_bias = moe_routed.and_then(|m| m.sel_bias);
                    match unsafe { mk::moe_ffn_routed_f32(&ctx.stream, dev, sel_bias, false) } {
                        Ok(true) => ffn = true,
                        _ => moe_recover.set(true),
                    }
                }
                if chained {
                    // This layer's K / V row stays in its mirrors until the drain.
                    MLX_CHAIN_PENDING.with(|p| {
                        p.borrow_mut().push(BlkChainPending {
                            layer: layer_idx,
                            host: host_kv.raw(),
                            pos,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                        })
                    });
                } else if hidden_resident {
                    // This block committed the open chain with its own layer, so the
                    // layers chained before it are complete: their rows go to the host
                    // caches now.
                    mlx_chain_scatter_pending(ctx);
                    MLX_CHAIN_OPEN.set(false);
                }
                (true, ffn, chained)
            }
            _ => (false, false, false),
        }
    });
    if moe_recover.get() {
        // The block chained with its attention alone but the routed FFN was not encoded:
        // complete the chain (the residual into `hidden`, every chained layer's K / V row
        // into its host cache) and hand the host FFN its input, as an unchained
        // attention-only block would have.
        if !mlx_decode_chain_drain(Some(&mut *hidden)) {
            tracing::warn!("Metal routed MoE FFN declined and the chain drain failed");
        }
        let fetched = MLX_ATTN.with(|cell| {
            let Ok(slot) = cell.try_borrow() else {
                return false;
            };
            // SAFETY: the chain was drained above; `h_norm2` is d_model long (checked).
            slot.as_ref().is_some_and(|ctx| unsafe {
                mk::decode_block_fetch_ffn_in(&ctx.stream, &mut *h_norm2)
            })
        });
        if !fetched {
            rustllama_kernels_cpu::rmsnorm_f32_row(hidden, post_norm, h_norm2, rms_eps);
        }
        return (true, false, false);
    }
    if ran && chained && ffn_ran && moe_routed.is_some() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                "Metal device-routed MoE decode FFN ENGAGED — router, top-k and the picked \
                 experts run inside the decode chain, no host sync a layer (verdict \
                 moe:dev_route_mlx) (logged once)"
            );
        });
    }
    if ran && !chained {
        // Append this token's post-RoPE K / plain V (just written into k_buf/v_buf
        // by the block) into the host KV cache at `pos` (head-major), so the host
        // cache stays coherent for a later CPU fallback / the next mirror seed. (Unified:
        // the block wrote the row into the host slab itself.)
        if unified.is_none() {
            host_kv.write_token(k_buf, v_buf, pos, n_kv_heads, head_dim, max_ctx);
        }
        if DEV_ATTN_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
            if ffn_ran {
                tracing::info!(
                    "Feature 1c Metal/MLX on-device activation-residency ENGAGED — \
                     the whole DENSE layer (attention + SwiGLU FFN) runs in ONE \
                     Metal command buffer (one sync per layer) (perf-gated verdict \
                     attn:dev_resident_block_mlx) (logged once)"
                );
            } else {
                tracing::info!(
                    "Feature 1c Metal/MLX on-device activation-residency attention \
                     ENGAGED — the whole decode attention block runs in ONE Metal \
                     command buffer (one sync per layer) (perf-gated verdict \
                     attn:dev_resident_block_mlx) (logged once)"
                );
            }
        }
    }
    // (attention ran on device, dense FFN ran on device, the layer is chained)
    (ran, ffn_ran, chained)
}

thread_local! {
    /// The layers this thread's Metal decode-block chain holds (see
    /// [`mlx_decode_chain_drain`]).
    static MLX_CHAIN_PENDING: std::cell::RefCell<Vec<BlkChainPending>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// A Metal decode chain is open that no entry of `MLX_CHAIN_PENDING` stands for: a MoE
    /// FFN ([`try_moe_ffn_mlx`]) opened it. Cleared by the drain, or by the block that
    /// commits the chain with its own layer.
    static MLX_CHAIN_OPEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether consecutive dense layers may CHAIN on the Metal decode block (encoded into one
/// command buffer, committed once a token; see [`try_decode_attn_block_mlx_f32`]'s
/// `chain`). Default on; `RUSTLLAMA_MLX_BLOCK_CHAIN=0` commits and waits every layer
/// again. The same kernels either way — `doctor --metal-parity` checks two chained layers
/// bit-identical to two unchained ones.
pub fn mlx_block_chain_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_MLX_BLOCK_CHAIN").map_or(true, |v| v != "0"))
}

/// Complete the layers the Metal decode block chained this token: commit the open
/// command buffer, wait, copy the residual it left in the chain buffer into `hidden`
/// (when given) and write each chained layer's K / V row from its mirror into its host
/// cache. A no-op (returning `true`) with nothing chained. `false` = the GPU reported an
/// error — the host `hidden` is then stale.
pub fn mlx_decode_chain_drain(hidden: Option<&mut [f32]>) -> bool {
    let want_hidden = hidden.is_some();
    if MLX_CHAIN_PENDING.with(|p| p.borrow().is_empty()) && !MLX_CHAIN_OPEN.get() {
        // Nothing chained: no command buffer is open (only a chained layer or a MoE FFN
        // leaves one).
        return true;
    }
    MLX_CHAIN_OPEN.set(false);
    MLX_ATTN.with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else {
            return !want_hidden;
        };
        let Some(ctx) = slot.as_mut() else {
            return !want_hidden;
        };
        // SAFETY: the stream is this thread's context's; `hidden` is the model's width
        // (the forward's own residual buffer).
        if unsafe { mk::decode_block_drain(&ctx.stream, hidden) }.is_err() {
            let n = MLX_CHAIN_PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()).len());
            tracing::warn!(
                "Metal decode chain drain failed: {n} layers' K/V rows did not reach the \
                 host cache"
            );
            return !want_hidden;
        }
        mlx_chain_scatter_pending(ctx);
        true
    })
}

/// [`mlx_decode_chain_drain`] with the model's output RMSNorm and LM head encoded into the
/// chain's last command buffer (`mk::decode_chain_head`): the head starts as the last layer
/// ends — it had a command buffer of its own after the drain's wait, its norm on the host
/// (Qwen3-4B decode on an M4: the 151936-row Q6_K head ~3 ms of a ~27 ms token). Taken where
/// the per-op dispatch would have run the head on Metal (the same gates as
/// `try_matvec_tensor_usm_f32`'s Metal arm) and no hook wants it (imatrix, a LoRA on the
/// head). `Some(true)` = `hidden` and `logits` written; `Some(false)` = the chain drained
/// (`hidden` written, or stale after a GPU error, as the drain) but no logits — compute the
/// head as usual; `None` = nothing done — drain as usual. `RUSTLLAMA_MLX_CHAIN_HEAD=0`
/// turns it off.
pub fn mlx_decode_chain_head(
    hidden: &mut [f32],
    output_norm: &[f32],
    eps: f32,
    lm_head: &Tensor,
    logits: &mut [f32],
) -> Option<bool> {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("RUSTLLAMA_MLX_CHAIN_HEAD").map_or(true, |v| v != "0")) {
        return None;
    }
    if MLX_CHAIN_PENDING.with(|p| p.borrow().is_empty()) && !MLX_CHAIN_OPEN.get() {
        return None;
    }
    let d = hidden.len();
    if !mlx_active()
        || weight_forced_to_cpu(lm_head)
        || current_layer_idx() >= n_gpu_layers()
        || crate::imatrix_collect::is_collecting()
        || crate::lora::lora_adapts(&lm_head.name)
        || crate::lora::row_lora_adapts(&lm_head.name)
        || d == 0
        || logits.is_empty()
        || output_norm.len() < d
        || lm_head.element_count() as usize != logits.len() * d
    {
        return None;
    }
    let (code, _) = mlx_block_weight_kind(lm_head.dtype)?;
    MLX_ATTN.with(|cell| {
        let mut slot = cell.try_borrow_mut().ok()?;
        let ctx = slot.as_mut()?;
        let w = resolve_block_weight_mlx(ctx, lm_head)?;
        // SAFETY: the stream is this thread's context's; `w` is the cache's registered
        // device pointer for the head; `output_norm` holds `d` floats.
        let r = unsafe {
            mk::decode_chain_head(&ctx.stream, hidden, &output_norm[..d], eps, code, w, logits)
        };
        match r {
            Ok(mk::ChainHead::NotTaken) => None,
            Ok(h) => {
                MLX_CHAIN_OPEN.set(false);
                mlx_chain_scatter_pending(ctx);
                Some(h == mk::ChainHead::Logits)
            }
            Err(_) => {
                MLX_CHAIN_OPEN.set(false);
                let n = MLX_CHAIN_PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()).len());
                tracing::warn!(
                    "Metal decode chain drain failed: {n} layers' K/V rows did not reach the \
                     host cache"
                );
                Some(false)
            }
        }
    })
}

/// Whether a MoE layer's decode FFN runs on the Metal device after the decode block ran its
/// attention alone ([`try_moe_ffn_mlx`]): the `moe:dev_ffn_mlx` parity verdict (fail-closed),
/// `RUSTLLAMA_MLX_MOE_FFN=0|1` overriding.
pub fn mlx_moe_ffn_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        verdict_gate(
            "RUSTLLAMA_MLX_MOE_FFN",
            rustllama_tuner::VERDICT_MOE_DEV_FFN_MLX,
        )
    })
}

/// Most experts one Metal MoE FFN call takes (`rsl_mlx_moe_ffn_f32`).
const MLX_MOE_MAX_EXPERTS: usize = 64;

/// Whether a MoE layer's decode FFN may be ROUTED on the Metal device, inside the decode
/// chain ([`try_decode_attn_block_mlx_f32`]'s `moe_routed`): the `moe:dev_route_mlx` parity
/// verdict (fail-closed), `RUSTLLAMA_MLX_MOE_ROUTE=0|1` overriding.
pub fn mlx_moe_route_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        verdict_gate(
            "RUSTLLAMA_MLX_MOE_ROUTE",
            rustllama_tuner::VERDICT_MOE_DEV_ROUTE_MLX,
        )
    })
}

/// The bytes the views `ts` cover where they lie end to end at one stride inside one mapped
/// model file (the stacked expert tensor they were cut from, zero-copy) — and the stride.
fn mlx_stacked_span(ts: &[Tensor]) -> Option<(&[u8], u64)> {
    let first = as_bytes(ts.first()?);
    let stride = first.len();
    let base = first.as_ptr() as usize;
    if stride == 0 {
        return None;
    }
    for (i, t) in ts.iter().enumerate() {
        let b = as_bytes(t);
        if t.dtype != ts[0].dtype || b.len() != stride || b.as_ptr() as usize != base + i * stride {
            return None;
        }
    }
    let len = stride * ts.len();
    // One mapping holds the whole span (the views keep it alive): only then is it one
    // allocation the device can bind in place.
    rustllama_gguf::mapping_containing(first.as_ptr(), len)?;
    // SAFETY: [base, base + len) lies inside one live file mapping (checked above), which
    // the views borrowed for `ts`'s lifetime keep mapped.
    Some((
        unsafe { std::slice::from_raw_parts(first.as_ptr(), len) },
        stride as u64,
    ))
}

/// Resolve a MoE layer for the device-routed Metal FFN: its device pointers (the stacked
/// experts bound in place in their mapped file, the router / shared expert through the
/// matvec cache) and a dry run of `rsl_mlx_moe_ffn_routed_f32`'s checks. `None` = the host
/// routes this layer.
fn mlx_routed_resolve(
    stream: &mk::MlxStream,
    m: &DevMoeRouted<'_>,
    d_model: usize,
) -> Option<mk::MoeRoutedDev> {
    let n = m.gate.len();
    if !mlx_moe_route_enabled()
        || n == 0
        || n > mk::MOE_ROUTE_MAX_EXPERTS
        || m.up.len() != n
        || m.down.len() != n
        || m.top_k == 0
        || m.top_k > n
        || m.top_k > mk::MOE_ROUTE_MAX_TOPK
        || m.d_ff == 0
        || m.sel_bias.is_some_and(|b| b.len() != n)
    {
        return None;
    }
    let rows_f16 = |t: &Tensor, rows: usize| -> Option<bool> {
        let f16 = match t.dtype {
            Dtype::F32 => false,
            Dtype::F16 => true,
            _ => return None,
        };
        (as_bytes(t).len() == rows * d_model * if f16 { 2 } else { 4 }).then_some(f16)
    };
    let router_f16 = rows_f16(m.router, n)?;
    let shared_gate_f16 = match m.shared_gate {
        Some(t) => rows_f16(t, 1)?,
        None => false,
    };
    if m.up[0].dtype != m.gate[0].dtype {
        return None;
    }
    let (kgu, _) = mlx_block_weight_kind(m.gate[0].dtype)?;
    let (kd, _) = mlx_block_weight_kind(m.down[0].dtype)?;
    let (gs, stride_gu) = mlx_stacked_span(m.gate)?;
    let (us, stride_u) = mlx_stacked_span(m.up)?;
    let (ds, stride_down) = mlx_stacked_span(m.down)?;
    if stride_u != stride_gu {
        return None;
    }
    let shared_codes = match m.shared {
        Some((g, u, d, w)) => {
            if u.dtype != g.dtype || w == 0 {
                return None;
            }
            Some((
                mlx_block_weight_kind(g.dtype)?.0,
                mlx_block_weight_kind(d.dtype)?.0,
            ))
        }
        None => None,
    };
    let mut cache = mlx_cache()?.lock().ok()?;
    let mut dev_ptr = |t: &Tensor| {
        let b = as_bytes(t);
        cache.weight_device_ptr(b.as_ptr() as usize, b)
    };
    let router = dev_ptr(m.router)?;
    let shared_gate = match m.shared_gate {
        Some(t) => dev_ptr(t)?,
        None => std::ptr::null(),
    };
    let shared = match (m.shared, shared_codes) {
        (Some((g, u, d, w)), Some((code_gu, code_down))) => Some(mk::MoeSharedDev {
            d_ff: w,
            gate: dev_ptr(g)?,
            up: dev_ptr(u)?,
            code_gu,
            down: dev_ptr(d)?,
            code_down,
        }),
        _ => None,
    };
    let gate = cache.mapped_device_ptr(gs)?;
    let up = cache.mapped_device_ptr(us)?;
    let down = cache.mapped_device_ptr(ds)?;
    drop(cache);
    let dev = mk::MoeRoutedDev {
        d_model,
        n_exp: n,
        top_k: m.top_k,
        router,
        router_f16,
        sigmoid: m.sigmoid,
        norm_topk: m.norm_topk,
        scale: m.scale,
        d_ff: m.d_ff,
        gate,
        up,
        code_gu: kgu,
        stride_gu,
        down,
        code_down: kd,
        stride_down,
        shared,
        shared_gate,
        shared_gate_f16,
        gelu: false,
    };
    // SAFETY: a dry run — checks only, nothing encoded; every pointer is a live device
    // buffer (the cache's uploads, or wraps of the mapped file) in the format and shape the
    // checks above established.
    matches!(
        unsafe { mk::moe_ffn_routed_f32(stream, &dev, m.sel_bias, true) },
        Ok(true)
    )
    .then_some(dev)
}

/// The block format codes of a set of experts' gate / up and down where the Metal MoE FFN
/// takes them: every gate and up one format and every down one format, each a format the
/// Metal matvecs take, K-aligned.
fn mlx_moe_codes(e: &DevMoeExperts<'_>, d_model: usize) -> Option<(i32, i32)> {
    let n = e.gate.len();
    if n == 0
        || n > MLX_MOE_MAX_EXPERTS
        || e.up.len() != n
        || e.down.len() != n
        || e.weights.len() != n
        || e.d_ff == 0
    {
        return None;
    }
    let dg = e.gate[0].dtype;
    let dd = e.down[0].dtype;
    if e.gate.iter().chain(e.up).any(|t| t.dtype != dg) || e.down.iter().any(|t| t.dtype != dd) {
        return None;
    }
    let (kgu, agu) = mlx_block_weight_kind(dg)?;
    let (kd, ad) = mlx_block_weight_kind(dd)?;
    (d_model % agu == 0 && e.d_ff % ad == 0).then_some((kgu, kd))
}

/// Whether [`try_moe_ffn_mlx`] can take a layer whose experts are of these formats and
/// widths — checked BEFORE the token is routed (routing records expert usage). `shared`:
/// the shared expert's gate / down formats and width.
pub fn mlx_moe_ffn_ready(
    expert_gu: Dtype,
    expert_down: Dtype,
    d_model: usize,
    d_ff: usize,
    top_k: usize,
    shared: Option<(Dtype, Dtype, usize)>,
) -> bool {
    let fits = |gu: Dtype, dn: Dtype, ff: usize| {
        matches!(
            (mlx_block_weight_kind(gu), mlx_block_weight_kind(dn)),
            (Some((_, agu)), Some((_, ad))) if d_model % agu == 0 && ff > 0 && ff % ad == 0
        )
    };
    mlx_moe_ffn_enabled()
        && dev_attn_mlx_enabled()
        && mlx_active()
        && (1..=MLX_MOE_MAX_EXPERTS).contains(&top_k)
        && fits(expert_gu, expert_down, d_ff)
        && shared.is_none_or(|(g, dn, ff)| fits(g, dn, ff))
}

/// A MoE layer's decode FFN on the Metal device, right after
/// [`try_decode_attn_block_mlx_f32`] ran the layer's attention alone and returned `hidden`
/// (the post-attention residual) and `x` (the FFN input, which the host routed): `routed`
/// (the picked experts and their weights) and `shared` (one expert, its own width and
/// weight) as one encode — gate / up, SiLU · up, downs, one weighted combine into the
/// residual — opening a decode chain the next layer's block continues; no host sync. The
/// host path ran each expert's three matvecs as their own command buffer and wait. Weights
/// resolve like the block's (the matvec cache's uploads). `Chained` (the residual is in the
/// chain: drain it before reading `hidden`) or `Declined` (nothing encoded).
pub fn try_moe_ffn_mlx(
    x: &[f32],
    hidden: &[f32],
    d_model: usize,
    routed: &DevMoeExperts<'_>,
    shared: Option<&DevMoeExperts<'_>>,
) -> DevMoeOutcome {
    if x.len() != d_model || hidden.len() != d_model || !mlx_moe_ffn_enabled() || !mlx_active() {
        return DevMoeOutcome::Declined;
    }
    let Some((kgu, kd)) = mlx_moe_codes(routed, d_model) else {
        return DevMoeOutcome::Declined;
    };
    let shared_codes = match shared {
        Some(s) => match mlx_moe_codes(s, d_model) {
            Some(c) if s.gate.len() == 1 => Some(c),
            _ => return DevMoeOutcome::Declined,
        },
        None => None,
    };
    type Ptrs = (
        Vec<*const std::ffi::c_void>,
        Vec<*const std::ffi::c_void>,
        Vec<*const std::ffi::c_void>,
    );
    let resolve = |ctx: &mut MlxAttnContext, e: &DevMoeExperts<'_>| -> Option<Ptrs> {
        let mut out: Ptrs = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..e.gate.len() {
            out.0.push(resolve_block_weight_mlx(ctx, e.gate[i])?);
            out.1.push(resolve_block_weight_mlx(ctx, e.up[i])?);
            out.2.push(resolve_block_weight_mlx(ctx, e.down[i])?);
        }
        Some(out)
    };
    let outcome = MLX_ATTN.with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else {
            return DevMoeOutcome::Declined;
        };
        let Some(ctx) = slot.as_mut() else {
            return DevMoeOutcome::Declined;
        };
        // Every pointer before anything is encoded.
        let Some(rp) = resolve(ctx, routed) else {
            return DevMoeOutcome::Declined;
        };
        let sp = match shared {
            Some(s) => match resolve(ctx, s) {
                Some(p) => Some(p),
                None => return DevMoeOutcome::Declined,
            },
            None => None,
        };
        let rset = mk::MoeSet {
            gate: &rp.0,
            up: &rp.1,
            down: &rp.2,
            code_gu: kgu,
            code_down: kd,
            d_ff: routed.d_ff,
            weights: routed.weights,
        };
        let sset = match (shared, &sp, shared_codes) {
            (Some(s), Some(p), Some((sgu, sd))) => Some(mk::MoeSet {
                gate: &p.0,
                up: &p.1,
                down: &p.2,
                code_gu: sgu,
                code_down: sd,
                d_ff: s.d_ff,
                weights: s.weights,
            }),
            _ => None,
        };
        // SAFETY: the pointers are the matvec cache's uploads of the experts' weights, in
        // the formats and shapes `mlx_moe_codes` checked, alive until the cache clears (a
        // model unload, which drains first); the stream is this thread's context's.
        match unsafe { mk::moe_ffn_f32(&ctx.stream, x, hidden, &rset, sset.as_ref(), false) } {
            Ok(true) => DevMoeOutcome::Chained,
            Ok(false) | Err(_) => DevMoeOutcome::Declined,
        }
    });
    if outcome == DevMoeOutcome::Chained {
        MLX_CHAIN_OPEN.set(true);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                "Metal MoE decode FFN ENGAGED — a layer's picked experts run in one encode on \
                 the decode chain, no host sync before the next layer (verdict \
                 moe:dev_ffn_mlx) (logged once)"
            );
        });
    }
    outcome
}

/// Write the chained layers' K / V rows (complete: the chain's command buffer has run)
/// from their Metal mirrors into their host caches.
fn mlx_chain_scatter_pending(ctx: &mut MlxAttnContext) {
    let pending = MLX_CHAIN_PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()));
    for p in &pending {
        let d_kv = p.n_kv_heads * p.head_dim;
        let (Some(Some(km)), Some(Some(vm))) =
            (ctx.dev_k_mirror.get(p.layer), ctx.dev_v_mirror.get(p.layer))
        else {
            continue;
        };
        // The mirrors are [n_kv_heads][max_ctx][head_dim] f32 in shared memory (the
        // buffer's host-visible contents); gather row `pos` head-major.
        let (kb, vb) = (km.as_ptr() as *const f32, vm.as_ptr() as *const f32);
        let mut k_row = vec![0f32; d_kv];
        let mut v_row = vec![0f32; d_kv];
        for h in 0..p.n_kv_heads {
            let src = (h * p.max_ctx + p.pos) * p.head_dim;
            // SAFETY: the mirror holds n_kv_heads x max_ctx x head_dim floats (the
            // layer's chained call checked the shape) and the GPU work writing it is done.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    kb.add(src),
                    k_row[h * p.head_dim..].as_mut_ptr(),
                    p.head_dim,
                );
                std::ptr::copy_nonoverlapping(
                    vb.add(src),
                    v_row[h * p.head_dim..].as_mut_ptr(),
                    p.head_dim,
                );
            }
        }
        let n = d_kv * p.max_ctx;
        // SAFETY: `host` is that layer's host K/V slabs (sized `d_kv · max_ctx`, checked
        // when the layer was chained); the forward that chained it is still running (it
        // drains before returning).
        unsafe {
            let mut rows = match p.host {
                HostKvRaw::F32(k, v) => HostKvRows::F32 {
                    k: std::slice::from_raw_parts_mut(k, n),
                    v: std::slice::from_raw_parts_mut(v, n),
                },
                HostKvRaw::F16(k, v) => HostKvRows::F16 {
                    k: std::slice::from_raw_parts_mut(k, n),
                    v: std::slice::from_raw_parts_mut(v, n),
                },
                HostKvRaw::Dev => continue,
            };
            rows.write_token(&k_row, &v_row, p.pos, p.n_kv_heads, p.head_dim, p.max_ctx);
        }
    }
}

/// Whether the Metal device-resident PREFILL block ([`try_prefill_block_mlx_f32`]) runs:
/// its parity verdict [`VERDICT_ATTN_DEV_PREFILL_BLOCK_MLX`] (`doctor --metal-parity` /
/// `tune --validate-kernels`) — a RULE, not a perf A/B: the block runs the per-op path's
/// own kernels (the same GEMMs, a fused form of its norms / RoPE / K/V writes, the same
/// tiled flash prefill) without that path's seven commit + waits a layer and its host
/// copies of q, the mirrors' rows and the attention output. The tuner's A/B force
/// (`set_dev_prefill_force`) wins; `RUSTLLAMA_MLX_PREFILL_BLOCK=0|1` overrides the
/// verdict. Fail-closed.
///
/// [`VERDICT_ATTN_DEV_PREFILL_BLOCK_MLX`]: rustllama_tuner::VERDICT_ATTN_DEV_PREFILL_BLOCK_MLX
pub fn mlx_prefill_block_enabled() -> bool {
    if pipeline_active() {
        return false;
    }
    match DEV_PREFILL_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        verdict_gate_all(
            "RUSTLLAMA_MLX_PREFILL_BLOCK",
            &[rustllama_tuner::VERDICT_ATTN_DEV_PREFILL_BLOCK_MLX],
        )
    })
}

/// Run one DENSE layer (attention + SwiGLU FFN) over an `n_new`-token prefill chunk on
/// the Metal GPU as ONE command buffer — the Metal twin of [`try_prefill_block_sycl_f32`]
/// (C side `rsl_mlx_prefill_block_f32`). On success `hidden` is the layer's output residual
/// (or, with `keep_hidden`, it stays in the stream's buffer for the next layer — read it
/// back with [`fetch_resident_prefill_hidden_mlx_f32`]), the chunk's post-RoPE K / V rows
/// are in the host caches at `kv_len_base..` (copied from the f32 mirrors the block wrote
/// them into), and the mirrors are valid through `kv_len_base + n_new`. `false` = declined
/// (with `hidden_resident` the caller must fetch the residual back before the host path).
/// F32 or f16 host K/V, no tree. `dense_ffn` `None` runs the layer's ATTENTION alone (a MoE
/// layer, whose experts [`try_moe_prefill_mlx`] runs): its last stage is the residual add +
/// post-attention norm, whose output stays on the device ([`fetch_prefill_ffn_in_mlx`]).
/// Over the unified host K/V with `keep_hidden` the block CHAINS: committed, not waited (the
/// GPU runs it while the host encodes the next layer); the K / V rows land in the host slabs
/// by the next fetch or [`settle_prefill_mlx`] — read them only after one.
#[allow(clippy::too_many_arguments)]
pub fn try_prefill_block_mlx_f32(
    w_q: &Tensor,
    w_k: &Tensor,
    w_v: &Tensor,
    w_o: &Tensor,
    attn_norm: &[f32],
    post_norm: &[f32],
    q_norm: Option<&[f32]>,
    k_norm: Option<&[f32]>,
    qkv_bias: (Option<&[f32]>, Option<&[f32]>, Option<&[f32]>),
    inv_freq: &[f32],
    rope_interleaved: bool,
    hidden: &mut [f32],
    mut host_kv: HostKvRows<'_>,
    dense_ffn: Option<(&Tensor, &Tensor, &Tensor, usize)>,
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
    window: u32,
    softcap: f32,
    hidden_resident: bool,
    keep_hidden: bool,
) -> bool {
    if !mlx_prefill_block_enabled()
        || !mlx_active()
        || !gpu_active_for_current_layer()
        || head_dim % 2 != 0
        || head_dim > 256
        || d_model % 4 != 0
        || n_new == 0
    {
        return false;
    }
    let d_ff = dense_ffn.map_or(0, |f| f.3);
    let d_q = n_heads * head_dim;
    let d_kv = n_kv_heads * head_dim;
    let (b_q, b_k, b_v) = qkv_bias;
    if dense_ffn.is_some_and(|f| f.3 == 0)
        || q_norm.is_some_and(|w| w.len() != head_dim)
        || k_norm.is_some_and(|w| w.len() != head_dim)
        || b_q.is_some_and(|b| b.len() != d_q)
        || b_k.is_some_and(|b| b.len() != d_kv)
        || b_v.is_some_and(|b| b.len() != d_kv)
        || hidden.len() != n_new * d_model
        || attn_norm.len() != d_model
        || post_norm.len() != d_model
        || inv_freq.len() != head_dim / 2
        || n_kv_heads == 0
        || n_heads % n_kv_heads != 0
        || layer_idx >= n_layers
        || kv_len_base + n_new > max_ctx
        || !host_kv.holds(d_kv * max_ctx)
        || host_kv.dev_mirror().is_some()
    {
        return false;
    }
    // Weight formats: q/k/v/gate/up consume K = d_model, o K = d_q, down K = d_ff.
    let kind = |t: &Tensor, k: usize| mlx_block_weight_kind(t.dtype).filter(|&(_, a)| k % a == 0);
    let (Some((kq, _)), Some((kk, _)), Some((kv_c, _)), Some((ko, _))) = (
        kind(w_q, d_model),
        kind(w_k, d_model),
        kind(w_v, d_model),
        kind(w_o, d_q),
    ) else {
        return false;
    };
    let ffn_codes = match dense_ffn {
        Some((wg, wu, wd, _)) => match (kind(wg, d_model), kind(wu, d_model), kind(wd, d_ff)) {
            (Some((kg, _)), Some((ku, _)), Some((kd, _))) => Some((kg, ku, kd)),
            _ => return false,
        },
        None => None,
    };
    let cfg = MlxAttnConfig {
        n_layers: n_layers as u32,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv_heads as u32,
        head_dim: head_dim as u32,
        max_ctx: max_ctx as u32,
    };
    // Unified memory ([`mlx_unified_kv`]): the host slabs ARE the mirror — the block writes
    // the chunk's rows into them and attends over them; nothing is seeded or copied back.
    let unified = host_kv.mlx_mirror();
    // Else mirror rows [valid, kv_len_base) from the host cache (a no-op once resident) —
    // before borrowing the context: the seed borrows it itself.
    if unified.is_none() {
        let (k_src, v_src) = host_kv.src();
        dev_attn::decode_seed_kv_rows::<dev_attn::MlxAttn>(
            k_src,
            v_src,
            layer_idx,
            kv_len_base as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            max_ctx as u32,
            n_layers as u32,
        );
    }
    let mirror_bytes = n_kv_heads * max_ctx * head_dim * 4;
    let ran = MLX_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        if !slot.as_ref().is_some_and(|c| c.cfg == cfg) {
            if hidden_resident {
                // The kept residual lives on the old context's stream.
                return false;
            }
            *slot = MlxAttnContext::try_new(cfg);
        }
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        let epoch = USM_KV_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if ctx.kv_epoch_f32 != epoch {
            for v in ctx.kv_valid_len_f32.iter_mut() {
                *v = 0;
            }
            ctx.kv_epoch_f32 = epoch;
        }
        // The attention reads mirror rows [0, kv_len_base + n_new): the history must be
        // there (the seed fills it; a gap means it could not). Unified: the host slab.
        if unified.is_none() {
            let valid = ctx.kv_valid_len_f32[layer_idx] as usize;
            if kv_len_base > valid {
                return false;
            }
            if !ensure_mlx_dev(&mut ctx.dev_k_mirror[layer_idx], &ctx.stream, mirror_bytes)
                || !ensure_mlx_dev(&mut ctx.dev_v_mirror[layer_idx], &ctx.stream, mirror_bytes)
            {
                return false;
            }
        }
        let mut res = |t: &Tensor, code: i32| {
            resolve_block_weight_mlx(ctx, t).map(|ptr| mk::PrefillWeight { ptr, code })
        };
        let (Some(q), Some(k), Some(v), Some(o)) =
            (res(w_q, kq), res(w_k, kk), res(w_v, kv_c), res(w_o, ko))
        else {
            return false;
        };
        // Attention only: the FFN weights null, `d_ff` 0.
        let none = mk::PrefillWeight {
            ptr: std::ptr::null(),
            code: 0,
        };
        let (gate, up, down) = match (dense_ffn, ffn_codes) {
            (Some((wg, wu, wd, _)), Some((kg, ku, kd))) => {
                let (Some(gate), Some(up), Some(down)) = (res(wg, kg), res(wu, ku), res(wd, kd))
                else {
                    return false;
                };
                (gate, up, down)
            }
            _ => (none, none, none),
        };
        let weights = mk::PrefillWeights {
            q,
            k,
            v,
            o,
            gate,
            up,
            down,
            d_ff: d_ff as u32,
        };
        let ptr = |v: Option<&[f32]>| v.map_or(std::ptr::null(), |v| v.as_ptr());
        let norms = mk::PrefillNorms {
            attn_norm: attn_norm.as_ptr(),
            ffn_norm: post_norm.as_ptr(),
            inv_freq: inv_freq.as_ptr(),
            q_norm: ptr(q_norm),
            k_norm: ptr(k_norm),
            bias: [ptr(b_q), ptr(b_k), ptr(b_v)],
        };
        let shape = mk::PrefillShape {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            d_model: d_model as u32,
            kv_len_base: kv_len_base as u32,
            n_new: n_new as u32,
            max_ctx: max_ctx as u32,
            rms_eps,
            window,
            softcap,
            rope_interleaved,
        };
        let (kmir, vmir, kv_f16) = match unified {
            Some(m) => m,
            None => (
                ctx.dev_k_mirror[layer_idx].as_mut().unwrap().as_mut_ptr(),
                ctx.dev_v_mirror[layer_idx].as_mut().unwrap().as_mut_ptr(),
                false,
            ),
        };
        // CHAIN where nothing is copied out after the call: the K / V are the host's own
        // unified slabs and the residual stays on the device — the block commits and
        // returns, the GPU runs it while the host encodes the next layer, and the fetch
        // after the last layer (or `settle_prefill_mlx`) waits for them all.
        let chain = unified.is_some() && keep_hidden;
        // SAFETY: the weight pointers are the matvec cache's uploads of the validated
        // shapes; the norms / inv_freq / head norms / biases and `hidden` are host slices
        // sized above (copied in before the call returns); the mirrors are this context's
        // layer `layer_idx` f32 buffers (n_kv_heads x max_ctx x head_dim), seeded through
        // `kv_len_base`, or the host's unified slabs, which outlive the prefill (the forward
        // settles before it returns). Unchained, the call waits before returning.
        let r = unsafe {
            mk::prefill_block_f32(
                &ctx.stream,
                &weights,
                &norms,
                mk::GenExtras {
                    kv_f16,
                    chain,
                    ..Default::default()
                },
                hidden.as_mut_ptr(),
                kmir,
                vmir,
                shape,
                hidden_resident,
                keep_hidden,
            )
        };
        match r {
            Ok(true) if unified.is_some() => true,
            Ok(true) => {
                let end = (kv_len_base + n_new) as u32;
                if end > ctx.kv_valid_len_f32[layer_idx] {
                    ctx.kv_valid_len_f32[layer_idx] = end;
                }
                // SAFETY: the mirrors are shared memory the finished command buffer wrote
                // (host-visible), n_kv_heads x max_ctx x head_dim f32; the host slabs hold
                // `d_kv · max_ctx` (checked above).
                unsafe {
                    host_kv.write_rows_from_mirror(
                        kmir as *const f32,
                        vmir as *const f32,
                        kv_len_base,
                        n_new,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                    );
                }
                true
            }
            Ok(false) => false,
            Err(e) => {
                tracing::warn!(
                    "Metal prefill block failed on layer {layer_idx} ({e}); the host path \
                     takes the layer"
                );
                false
            }
        }
    });
    if ran && DEV_PREFILL_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        tracing::info!(
            "Metal device-resident PREFILL block ENGAGED — each dense layer's prefill chunk \
             runs in one command buffer (GEMMs, fused q/k/v post, tiled flash prefill over \
             the f32 mirror, SwiGLU FFN), the residual kept on the device between layers \
             (verdict attn:dev_prefill_block_mlx) (logged once)"
        );
    }
    ran
}

/// Wait for this thread's chained Metal prefill blocks / MoE prefill calls (committed, not
/// waited) — before anything on the host reads or frees the K / V they write. A no-op where
/// none are pending (or no context exists). `false` = one failed (latched).
pub fn settle_prefill_mlx() -> bool {
    MLX_ATTN.with(|cell| {
        let Ok(slot) = cell.try_borrow() else {
            return true;
        };
        let Some(ctx) = slot.as_ref() else {
            return true;
        };
        // SAFETY: this thread's context's stream.
        unsafe { mk::prefill_settle(&ctx.stream) }
    })
}

/// Read back the residual [`try_prefill_block_mlx_f32`] kept on the device
/// (`keep_hidden`) into `hidden` (`n_new · d_model`). `false` = no kept residual of that
/// size — the host `hidden` is then stale.
pub fn fetch_resident_prefill_hidden_mlx_f32(hidden: &mut [f32]) -> bool {
    MLX_ATTN.with(|cell| {
        let Ok(slot) = cell.try_borrow() else {
            return false;
        };
        let Some(ctx) = slot.as_ref() else {
            return false;
        };
        // SAFETY: this thread's context's stream; `hidden` is a host slice.
        unsafe { mk::prefill_block_fetch(&ctx.stream, hidden) }
    })
}

/// Read the FFN input an attention-only [`try_prefill_block_mlx_f32`] call (`dense_ffn`
/// `None`) left on the device — the chunk's post-attention norm, `n_new · d_model` — into
/// `out`, for the router. `false` = none of that size; the residual stays on the device
/// either way.
pub fn fetch_prefill_ffn_in_mlx(out: &mut [f32]) -> bool {
    MLX_ATTN.with(|cell| {
        let Ok(slot) = cell.try_borrow() else {
            return false;
        };
        let Some(ctx) = slot.as_ref() else {
            return false;
        };
        // SAFETY: this thread's context's stream; `out` is a host slice.
        unsafe { mk::prefill_block_fetch_ffn_in(&ctx.stream, out) }
    })
}

/// Whether a MoE layer's PREFILL runs on the Metal device: the prefill block takes its
/// attention alone, [`try_moe_prefill_mlx`] its experts, the residual staying on the device.
/// `RUSTLLAMA_MLX_MOE_PREFILL=0|1` off / forced, else the parity verdict
/// `moe:dev_prefill_mlx` (fail-closed); either way only where the prefill block itself runs
/// ([`mlx_prefill_block_enabled`]).
pub fn mlx_moe_prefill_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        verdict_gate(
            "RUSTLLAMA_MLX_MOE_PREFILL",
            rustllama_tuner::VERDICT_MOE_DEV_PREFILL_MLX,
        )
    }) && mlx_prefill_block_enabled()
}

/// Whether [`try_moe_prefill_mlx`] can take a layer whose experts are of these formats and
/// widths — checked BEFORE the attention-only block runs and the chunk is routed.
/// `shared`: the shared expert's gate / down formats and width.
pub fn mlx_moe_prefill_ready(
    expert_gu: Dtype,
    expert_down: Dtype,
    d_model: usize,
    d_ff: usize,
    shared: Option<(Dtype, Dtype, usize)>,
) -> bool {
    let fits = |gu: Dtype, dn: Dtype, ff: usize| {
        matches!(
            (mlx_block_weight_kind(gu), mlx_block_weight_kind(dn)),
            (Some((_, agu)), Some((_, ad))) if d_model % agu == 0 && ff > 0 && ff % ad == 0
        )
    };
    mlx_moe_prefill_enabled()
        && mlx_active()
        && !cuda_active()
        && d_model % 4 == 0
        && fits(expert_gu, expert_down, d_ff)
        && shared.is_none_or(|(g, dn, ff)| fits(g, dn, ff))
}

/// A MoE layer's routed + shared experts over an `n_tok`-token prefill chunk on the Metal
/// device, after an attention-only [`try_prefill_block_mlx_f32`] call kept the residual and
/// the FFN input there — the Metal twin of [`try_moe_prefill_sycl`], with the same routing
/// arguments (`perm`: sorted row → token; `groups`: `(first row, rows, expert)`;
/// `combine[t · top_k + j]`: token `t`'s pick `j`'s sorted row; `wts`: its routing weight;
/// `shared` gated per token by `shared_scale`, else 1). ONE command buffer: the rows
/// gathered by expert, each expert's gate / up / down GEMM over its rows, one SiLU, the
/// shared expert, one combine into the residual, which stays on the device for the next
/// layer's block. The host path ran every expert's three GEMMs as their own command buffer
/// and wait. `false` = nothing ran (formats, an upload, or the C side declined): the
/// residual is unchanged on the device — unless the GPU failed (logged), which loses it.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_prefill_mlx(
    n_tok: usize,
    d_model: usize,
    d_ff: usize,
    top_k: usize,
    perm: &[i32],
    combine: &[i32],
    wts: &[f32],
    groups: &[(usize, usize, usize)],
    gate: &[Tensor],
    up: &[Tensor],
    down: &[Tensor],
    shared: Option<(&Tensor, &Tensor, &Tensor)>,
    shared_scale: Option<&[f32]>,
) -> bool {
    if !mlx_moe_prefill_enabled() || !mlx_active() || groups.is_empty() {
        return false;
    }
    // One format for every routed gate and up, one for every down.
    let e0 = groups[0].2;
    if e0 >= gate.len() || e0 >= down.len() {
        return false;
    }
    let (dg, dd) = (gate[e0].dtype, down[e0].dtype);
    if groups.iter().any(|&(_, _, e)| {
        e >= gate.len()
            || e >= up.len()
            || e >= down.len()
            || gate[e].dtype != dg
            || up[e].dtype != dg
            || down[e].dtype != dd
    }) {
        return false;
    }
    let (Some((kgu, agu)), Some((kd, ad))) = (mlx_block_weight_kind(dg), mlx_block_weight_kind(dd))
    else {
        return false;
    };
    if d_model % agu != 0 || d_ff % ad != 0 {
        return false;
    }
    let shared = match shared {
        Some((g, u, dn)) => {
            let ff = crate::moe::shared_expert_width(g, d_model);
            match (
                mlx_block_weight_kind(g.dtype),
                mlx_block_weight_kind(dn.dtype),
            ) {
                (Some((ks, a1)), Some((ksd, a2)))
                    if g.dtype == u.dtype && d_model % a1 == 0 && ff > 0 && ff % a2 == 0 =>
                {
                    Some((g, u, dn, ks, ksd, ff))
                }
                _ => return false,
            }
        }
        None => None,
    };
    let first: Vec<i32> = groups.iter().map(|g| g.0 as i32).collect();
    let rows: Vec<i32> = groups.iter().map(|g| g.1 as i32).collect();
    // The experts as their stacked tensors where they lie at one stride inside the mapped file
    // (zero-copy): every expert's GEMM of a stage then runs as ONE launch. None = a launch per
    // expert and matrix.
    let expert: Vec<i32> = groups.iter().map(|g| g.2 as i32).collect();
    let stacked_ptrs = (|| {
        let (gs, stride_gu) = mlx_stacked_span(gate)?;
        let (us, stride_u) = mlx_stacked_span(up)?;
        let (ds, stride_down) = mlx_stacked_span(down)?;
        if stride_u != stride_gu {
            return None;
        }
        let mut cache = mlx_cache()?.lock().ok()?;
        Some((
            cache.mapped_device_ptr(gs)?,
            cache.mapped_device_ptr(us)?,
            cache.mapped_device_ptr(ds)?,
            stride_gu,
            stride_down,
        ))
    })();
    let stacked = stacked_ptrs.map(|(g, u, d, stride_gu, stride_down)| mk::MoeStacked {
        gate: g,
        up: u,
        down: d,
        stride_gu,
        stride_down,
        n_exp: gate.len(),
        expert: &expert,
    });
    let ran = MLX_ATTN.with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else {
            return false;
        };
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        // Every pointer before anything runs.
        let n = groups.len();
        let (mut wg, mut wu, mut wd) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for &(_, _, e) in groups {
            let (Some(g), Some(u), Some(d)) = (
                resolve_block_weight_mlx(ctx, &gate[e]),
                resolve_block_weight_mlx(ctx, &up[e]),
                resolve_block_weight_mlx(ctx, &down[e]),
            ) else {
                return false;
            };
            wg.push(g);
            wu.push(u);
            wd.push(d);
        }
        let sp = match shared {
            Some((g, u, dn, ..)) => {
                let (Some(a), Some(b), Some(c)) = (
                    resolve_block_weight_mlx(ctx, g),
                    resolve_block_weight_mlx(ctx, u),
                    resolve_block_weight_mlx(ctx, dn),
                ) else {
                    return false;
                };
                Some(([a], [b], [c]))
            }
            None => None,
        };
        let rset = mk::MoeSet {
            gate: &wg,
            up: &wu,
            down: &wd,
            code_gu: kgu,
            code_down: kd,
            d_ff,
            weights: &[],
        };
        let sset = match (shared, &sp) {
            (Some((_, _, _, ks, ksd, ff)), Some(p)) => Some(mk::MoeSet {
                gate: &p.0,
                up: &p.1,
                down: &p.2,
                code_gu: ks,
                code_down: ksd,
                d_ff: ff,
                weights: &[],
            }),
            _ => None,
        };
        let routing = mk::MoeChunkRouting {
            perm,
            combine,
            wts,
            first: &first,
            rows: &rows,
            top_k,
        };
        // SAFETY: the pointers are the matvec cache's uploads of the experts' weights (the
        // stacked ones its no-copy wraps of the mapped expert tensors, `gate.len()` experts at
        // the strides `mlx_stacked_span` measured), in the formats and shapes checked above,
        // alive until the cache clears (a model unload); the stream is this thread's
        // context's, whose attention-only block left the residual and the FFN input; the call
        // copies the routing into its own buffer before returning, and the command buffer it
        // leaves pending reads only device buffers (settled by the next block or fetch).
        match unsafe {
            mk::moe_prefill_f32(
                &ctx.stream,
                n_tok,
                d_model,
                &routing,
                &rset,
                sset.as_ref(),
                shared.and(shared_scale),
                false,
                stacked.as_ref(),
            )
        } {
            Ok(r) => r,
            Err(e) => {
                tracing::error!(
                    "Metal MoE prefill failed ({e}); the layer's residual on the device is lost"
                );
                false
            }
        }
    });
    if ran {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                "Metal MoE PREFILL ENGAGED — a MoE layer's experts run over the chunk's rows \
                 sorted by expert in one command buffer after the attention-only prefill \
                 block, the residual kept on the device (verdict moe:dev_prefill_mlx) (logged \
                 once)"
            );
        });
    }
    ran
}

/// Drain the cross-layer-resident `hidden` (#2 Phase 2) from the CUDA activation
/// slab to the host. The caller uses this when a dense model finishes its
/// device-resident layer run (before the final norm / LM head) or must fall back
/// to the host path mid-stream (so the stale host `hidden` is refreshed first).
/// Returns false (caller keeps the host `hidden` it has) when CUDA is inactive,
/// the cache is unavailable, or the copy failed.
pub fn fetch_resident_hidden_cuda_f32(hidden: &mut [f32], d_model: usize, device: u32) -> bool {
    if !cuda_active() {
        return false;
    }
    // PP-2b: fetch from the stage's device cache (`cuda_cache_for(0)` == the
    // default `cuda_cache()`), since under a pipeline split the resident `hidden`
    // lives on that stage's GPU, not necessarily device 0.
    let Some(cache) = cuda_cache_for(device) else {
        return false;
    };
    let Ok(g) = cache.lock() else {
        return false;
    };
    g.download_resident_hidden_f32(hidden, d_model)
}

/// PREFILL twin of [`fetch_resident_hidden_cuda_f32`] — drain the cross-layer-
/// resident prefill `hidden` (`[n_new, d_model]`) from the device activation slab
/// to the host. The device-resident prefill loop uses it when the resident run
/// ends (before the final norm / LM head) or must fall back to a host layer.
/// Returns false (caller keeps its host `hidden`) when CUDA is inactive, the
/// cache is unavailable, or the copy failed.
pub fn fetch_resident_prefill_hidden_cuda_f32(
    hidden: &mut [f32],
    n_new: usize,
    d_model: usize,
) -> bool {
    if !cuda_active() {
        return false;
    }
    let dev = PREFILL_HIDDEN_DEV.load(std::sync::atomic::Ordering::Relaxed);
    let Some(cache) = cuda_cache_for(dev) else {
        return false;
    };
    let Ok(mut g) = cache.lock() else {
        return false;
    };
    g.download_prefill_resident_hidden_f32(hidden, n_new, d_model)
}

/// [`dev_attn::decode_seed_kv_f32`] on CUDA.
#[allow(clippy::too_many_arguments)]
pub fn cuda_decode_seed_kv_f32(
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
    dev_attn::decode_seed_kv_f32::<dev_attn::CudaAttn>(
        k, v, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx, n_layers,
    )
}

/// [`dev_attn::decode_seed_kv_quant`] on CUDA.
#[allow(clippy::too_many_arguments)]
fn cuda_decode_seed_kv_quant(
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
    dev_attn::decode_seed_kv_quant::<dev_attn::CudaAttn>(
        fmt, k_packed, v_packed, k_scales, v_scales, layer_idx, pos, n_heads, n_kv_heads, head_dim,
        max_ctx, n_layers,
    )
}

/// Seed the CUDA Q8_0 (per-row int8 + per-row f32 scale) decode mirror. See
/// [`cuda_decode_seed_kv_quant`]. `k_q`/`v_q` are the host int8 slabs,
/// `k_scales`/`v_scales` the host per-row f32 scales.
#[allow(clippy::too_many_arguments)]
pub fn cuda_decode_seed_kv_q8_0(
    k_q: &[u8],
    v_q: &[u8],
    k_scales: &[f32],
    v_scales: &[f32],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    cuda_decode_seed_kv_quant(
        QuantKv::Q8_0,
        k_q,
        v_q,
        Some(k_scales),
        Some(v_scales),
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// Seed the CUDA Q4_0 (ggml 18-byte blocks, embedded scale) decode mirror. See
/// [`cuda_decode_seed_kv_quant`]. No separate scales.
#[allow(clippy::too_many_arguments)]
pub fn cuda_decode_seed_kv_q4_0(
    k_q: &[u8],
    v_q: &[u8],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    cuda_decode_seed_kv_quant(
        QuantKv::Q4_0,
        k_q,
        v_q,
        None,
        None,
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// Seed the CUDA NVFP4 decode mirror (embedded block scales). See
/// [`cuda_decode_seed_kv_quant`].
#[allow(clippy::too_many_arguments)]
pub fn cuda_decode_seed_kv_nvfp4(
    k_packed: &[u8],
    v_packed: &[u8],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    cuda_decode_seed_kv_quant(
        QuantKv::Nvfp4,
        k_packed,
        v_packed,
        None,
        None,
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// Seed the CUDA MXFP4 decode mirror (embedded E8M0 block scales). See
/// [`cuda_decode_seed_kv_quant`].
#[allow(clippy::too_many_arguments)]
pub fn cuda_decode_seed_kv_mxfp4(
    k_packed: &[u8],
    v_packed: &[u8],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    cuda_decode_seed_kv_quant(
        QuantKv::Mxfp4,
        k_packed,
        v_packed,
        None,
        None,
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// Seed the CUDA MXFP6 decode mirror (embedded E8M0 block scales). See
/// [`cuda_decode_seed_kv_quant`].
#[allow(clippy::too_many_arguments)]
pub fn cuda_decode_seed_kv_mxfp6(
    k_packed: &[u8],
    v_packed: &[u8],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    cuda_decode_seed_kv_quant(
        QuantKv::Mxfp6,
        k_packed,
        v_packed,
        None,
        None,
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// Seed the CUDA MXFP8 decode mirror (embedded E8M0 block scales). See
/// [`cuda_decode_seed_kv_quant`].
#[allow(clippy::too_many_arguments)]
pub fn cuda_decode_seed_kv_mxfp8(
    k_packed: &[u8],
    v_packed: &[u8],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    cuda_decode_seed_kv_quant(
        QuantKv::Mxfp8,
        k_packed,
        v_packed,
        None,
        None,
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// Seed the CUDA TurboQuant decode mirror (low-bit packed codes + per-row
/// scales). See [`cuda_decode_seed_kv_quant`].
#[allow(clippy::too_many_arguments)]
pub fn cuda_decode_seed_kv_tq(
    bits: u8,
    k_packed: &[u8],
    v_packed: &[u8],
    k_scales: &[f32],
    v_scales: &[f32],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    cuda_decode_seed_kv_quant(
        QuantKv::Tq { bits },
        k_packed,
        v_packed,
        Some(k_scales),
        Some(v_scales),
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

// ===========================================================================
// SYCL (USM) + MLX decode-KV seeds — parity twins of the CUDA seeds above.
//
// The USM and MLX quant/F32 decode paths carry the SAME `pos > valid` gap the
// CUDA path had before its seed: after a batched-host prefill, the per-step
// decode call writes only the row at `pos`, so the thread-local device mirror
// holds no history and the dispatcher declines to CPU for the whole
// generation. These seeds fill the missing rows `[valid..pos)` from the host
// KV cache once, at the prefill->decode boundary, so the GPU flash-decode
// engages. The `decode_seed_kv_*` combinators pick the active backend
// (CUDA -> MLX -> SYCL), exactly like `try_flash_attn_decode_gpu_*`. CPU needs
// no seed — its attention reads the host KV slab directly.
// ===========================================================================

/// SYCL (USM) twin of [`cuda_decode_seed_kv_f32`]: fill the f16 USM mirror
/// rows `[valid..pos)` from the host f32 KV slab. The USM F32 mirror stores
/// f16 (`UsmAttnContext::k_caches`), so this CONVERTS per element rather than
/// byte-copying (the one structural difference from the CUDA f32 seed).
#[allow(clippy::too_many_arguments)]
pub fn usm_decode_seed_kv_f32(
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
    usm_decode_seed_kv_rows(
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

/// [`usm_decode_seed_kv_f32`] from f32 or f16 host slabs: an f16 slab's rows are the
/// mirror's bits already (copied), an f32 slab's are rounded.
#[allow(clippy::too_many_arguments)]
fn usm_decode_seed_kv_rows(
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
    if !usm_attn_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    let cfg = UsmAttnConfig {
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        d: 0,
        d_ff: 0,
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
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_rebuild = match slot.as_ref() {
            Some(ctx) => ctx.cfg != cfg,
            None => true,
        };
        if needs_rebuild {
            *slot = UsmAttnContext::try_new(cfg);
            if slot.is_none() {
                return false;
            }
        }
        let ctx = slot.as_mut().expect("usm ctx just built");
        // Same f16-path staleness gate as the decode entry.
        let epoch = USM_KV_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if ctx.kv_epoch != epoch {
            for vl in ctx.kv_valid_len.iter_mut() {
                *vl = 0;
            }
            ctx.kv_epoch = epoch;
        }
        let valid = ctx.kv_valid_len[layer_idx] as usize;
        if valid >= posu {
            return true; // already resident up to here — nothing to seed
        }
        if !ctx.ensure_kv_mirrors() {
            return false;
        }
        // Mirror layout == host layout ((h*mc+row)*hd + d), so src and dst
        // indices coincide and a head's rows [valid, pos) are one run; f32 is
        // converted to f16 bits the same way the per-pos decode fill does.
        let fill = |dst: &mut [u16], src: KvSrc<'_>| {
            for h in 0..n_kv {
                let r = (h * mc + valid) * hd..(h * mc + posu) * hd;
                match src {
                    KvSrc::F16(s) => dst[r.clone()].copy_from_slice(&s[r]),
                    KvSrc::F32(s) => {
                        for (d, &x) in dst[r.clone()].iter_mut().zip(&s[r]) {
                            *d = half::f16::from_f32(x).to_bits();
                        }
                    }
                }
            }
        };
        fill(ctx.k_caches[layer_idx].as_mut_slice(), k);
        fill(ctx.v_caches[layer_idx].as_mut_slice(), v);
        ctx.kv_valid_len[layer_idx] = pos;
        true
    })
}

/// SYCL (USM) twin of [`cuda_decode_seed_kv_quant`]: byte-copy the host packed
/// KV rows `[valid..pos)` (+ per-row scales) into the USM mirror. The USM
/// mirror's packed layout is byte-identical to the host slab (same quantizer,
/// same `(h*mc+pos)*bytes_per_row` layout), so this is a direct slice copy.
#[allow(clippy::too_many_arguments)]
fn usm_decode_seed_kv_quant(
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
    if !usm_attn_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    let cfg = UsmAttnConfig {
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        d: 0,
        d_ff: 0,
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
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_rebuild = match slot.as_ref() {
            Some(ctx) => ctx.cfg != cfg,
            None => true,
        };
        if needs_rebuild {
            *slot = UsmAttnContext::try_new(cfg);
            if slot.is_none() {
                return false;
            }
        }
        let ctx = slot.as_mut().expect("usm ctx just built");
        let epoch = USM_KV_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if ctx.kv_epoch_q != epoch {
            for vl in ctx.kv_valid_len_q.iter_mut() {
                *vl = 0;
            }
            ctx.kv_epoch_q = epoch;
        }
        // A format change for this layer re-allocates the packed mirror (+
        // scales) and resets its valid range — mirrors the decode gate so the
        // decode call that follows won't realloc and wipe the seeded rows.
        if ctx.q_bytes_per_row[layer_idx] as usize != bytes_per_row {
            ctx.q_k_packed[layer_idx] = None;
            ctx.q_v_packed[layer_idx] = None;
            ctx.q_k_scales[layer_idx] = None;
            ctx.q_v_scales[layer_idx] = None;
            ctx.kv_valid_len_q[layer_idx] = 0;
            ctx.q_bytes_per_row[layer_idx] = bytes_per_row as u32;
        }
        let valid = ctx.kv_valid_len_q[layer_idx] as usize;
        if valid >= posu {
            return true; // already resident up to here
        }
        if !ensure_u8_exact(&ctx.stream, &mut ctx.q_k_packed[layer_idx], mirror_len)
            || !ensure_u8_exact(&ctx.stream, &mut ctx.q_v_packed[layer_idx], mirror_len)
        {
            return false;
        }
        if has_scales
            && (!ensure_scratch_f32(&ctx.stream, &mut ctx.q_k_scales[layer_idx], scales_len)
                || !ensure_scratch_f32(&ctx.stream, &mut ctx.q_v_scales[layer_idx], scales_len))
        {
            return false;
        }
        let nrows = posu - valid;
        // Head-major layout ⇒ a head's missing rows are contiguous: one slice
        // copy per kv-head, packed bytes then per-row scales.
        {
            let kb = ctx.q_k_packed[layer_idx]
                .as_mut()
                .expect("k mirror")
                .as_mut_slice();
            for h in 0..n_kv {
                let off = (h * mc + valid) * bytes_per_row;
                let len = nrows * bytes_per_row;
                kb[off..off + len].copy_from_slice(&k_packed[off..off + len]);
            }
        }
        {
            let vb = ctx.q_v_packed[layer_idx]
                .as_mut()
                .expect("v mirror")
                .as_mut_slice();
            for h in 0..n_kv {
                let off = (h * mc + valid) * bytes_per_row;
                let len = nrows * bytes_per_row;
                vb[off..off + len].copy_from_slice(&v_packed[off..off + len]);
            }
        }
        if has_scales {
            let ks = k_scales.unwrap();
            let vs = v_scales.unwrap();
            {
                let kscale = ctx.q_k_scales[layer_idx]
                    .as_mut()
                    .expect("k scales")
                    .as_mut_slice();
                for h in 0..n_kv {
                    let off = h * mc + valid;
                    kscale[off..off + nrows].copy_from_slice(&ks[off..off + nrows]);
                }
            }
            {
                let vscale = ctx.q_v_scales[layer_idx]
                    .as_mut()
                    .expect("v scales")
                    .as_mut_slice();
                for h in 0..n_kv {
                    let off = h * mc + valid;
                    vscale[off..off + nrows].copy_from_slice(&vs[off..off + nrows]);
                }
            }
        }
        ctx.kv_valid_len_q[layer_idx] = pos;
        true
    })
}

/// [`dev_attn::decode_seed_kv_f32`] on Metal/MLX.
#[allow(clippy::too_many_arguments)]
pub fn mlx_decode_seed_kv_f32(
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
    dev_attn::decode_seed_kv_f32::<dev_attn::MlxAttn>(
        k, v, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx, n_layers,
    )
}

/// [`dev_attn::decode_seed_kv_quant`] on Metal/MLX.
#[allow(clippy::too_many_arguments)]
fn mlx_decode_seed_kv_quant(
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
    dev_attn::decode_seed_kv_quant::<dev_attn::MlxAttn>(
        fmt, k_packed, v_packed, k_scales, v_scales, layer_idx, pos, n_heads, n_kv_heads, head_dim,
        max_ctx, n_layers,
    )
}

// ---- Backend-selecting decode-KV seed combinators -------------------------
//
// CUDA -> MLX -> SYCL. Each backend seed self-gates (returns false off its
// backend / on the gpu-inactive layer), so the `||` chain runs exactly one
// real seed and short-circuits. A seed that fails (OOM / H2D error) returns
// false too — the decode then simply falls to CPU, as it did before any seed.

/// F32 decode-KV seed across backends. Call once per layer at the
/// prefill->decode boundary; a no-op once the mirror is resident.
#[allow(clippy::too_many_arguments)]
pub fn decode_seed_kv_f32(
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
    cuda_decode_seed_kv_f32(
        k, v, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx, n_layers,
    ) || mlx_decode_seed_kv_f32(
        k, v, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx, n_layers,
    ) || usm_decode_seed_kv_f32(
        k, v, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx, n_layers,
    )
}

/// Quantized-KV decode seed across backends (fmt-taking shared body).
#[allow(clippy::too_many_arguments)]
fn decode_seed_kv_quant(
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
    cuda_decode_seed_kv_quant(
        fmt, k_packed, v_packed, k_scales, v_scales, layer_idx, pos, n_heads, n_kv_heads, head_dim,
        max_ctx, n_layers,
    ) || mlx_decode_seed_kv_quant(
        fmt, k_packed, v_packed, k_scales, v_scales, layer_idx, pos, n_heads, n_kv_heads, head_dim,
        max_ctx, n_layers,
    ) || usm_decode_seed_kv_quant(
        fmt, k_packed, v_packed, k_scales, v_scales, layer_idx, pos, n_heads, n_kv_heads, head_dim,
        max_ctx, n_layers,
    )
}

/// Q8_0 decode seed across backends. See [`decode_seed_kv_quant`].
#[allow(clippy::too_many_arguments)]
pub fn decode_seed_kv_q8_0(
    k_q: &[u8],
    v_q: &[u8],
    k_scales: &[f32],
    v_scales: &[f32],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    decode_seed_kv_quant(
        QuantKv::Q8_0,
        k_q,
        v_q,
        Some(k_scales),
        Some(v_scales),
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// Q4_0 decode seed across backends. See [`decode_seed_kv_quant`].
#[allow(clippy::too_many_arguments)]
pub fn decode_seed_kv_q4_0(
    k_q: &[u8],
    v_q: &[u8],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    decode_seed_kv_quant(
        QuantKv::Q4_0,
        k_q,
        v_q,
        None,
        None,
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// NVFP4 decode seed across backends. See [`decode_seed_kv_quant`].
#[allow(clippy::too_many_arguments)]
pub fn decode_seed_kv_nvfp4(
    k_packed: &[u8],
    v_packed: &[u8],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    decode_seed_kv_quant(
        QuantKv::Nvfp4,
        k_packed,
        v_packed,
        None,
        None,
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// MXFP4 decode seed across backends. See [`decode_seed_kv_quant`].
#[allow(clippy::too_many_arguments)]
pub fn decode_seed_kv_mxfp4(
    k_packed: &[u8],
    v_packed: &[u8],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    decode_seed_kv_quant(
        QuantKv::Mxfp4,
        k_packed,
        v_packed,
        None,
        None,
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// MXFP6 decode seed across backends. See [`decode_seed_kv_quant`].
#[allow(clippy::too_many_arguments)]
pub fn decode_seed_kv_mxfp6(
    k_packed: &[u8],
    v_packed: &[u8],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    decode_seed_kv_quant(
        QuantKv::Mxfp6,
        k_packed,
        v_packed,
        None,
        None,
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// MXFP8 decode seed across backends. See [`decode_seed_kv_quant`].
#[allow(clippy::too_many_arguments)]
pub fn decode_seed_kv_mxfp8(
    k_packed: &[u8],
    v_packed: &[u8],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    decode_seed_kv_quant(
        QuantKv::Mxfp8,
        k_packed,
        v_packed,
        None,
        None,
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// TurboQuant decode seed across backends. See [`decode_seed_kv_quant`].
#[allow(clippy::too_many_arguments)]
pub fn decode_seed_kv_tq(
    bits: u8,
    k_packed: &[u8],
    v_packed: &[u8],
    k_scales: &[f32],
    v_scales: &[f32],
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
) -> bool {
    decode_seed_kv_quant(
        QuantKv::Tq { bits },
        k_packed,
        v_packed,
        Some(k_scales),
        Some(v_scales),
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
    )
}

/// [`dev_attn::flash_attn_decode_quant`] on CUDA.
#[allow(clippy::too_many_arguments)]
fn try_flash_attn_decode_cuda_quant(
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
    dev_attn::flash_attn_decode_quant::<dev_attn::CudaAttn>(
        fmt, q, k_row, v_row, out, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx,
        n_layers, window, softcap,
    )
}

/// [`dev_attn::clear_attn_context`] on CUDA.
pub fn clear_cuda_attn_context() {
    dev_attn::clear_attn_context::<dev_attn::CudaAttn>()
}

// ==================================================================
// MLX-resident flash-attention decode + prefill (Apple Metal)
// ==================================================================
//
// The Apple-Metal analogue of the CUDA-resident flash-attention path above —
// the SAME code: `dev_attn`'s generic context and entry points instantiated for
// `MlxAttn` (a per-thread context keeping K/V resident on the accelerator, an
// epoch / valid-len staleness gate, "write the new row, run the kernel over
// `[0, pos+1)`, read the output back"). It keeps CUDA's explicit H2D/D2H shape
// even though Apple Silicon is UNIFIED MEMORY; a later step may collapse the
// offset copies into direct writes of the shared MTLBuffer page (like the SYCL
// USM path). Its staleness gate is its own (`MLX_ATTN`). Everything is INERT
// off Apple Silicon (`mlx_active()` == false → never called).

/// [`dev_attn::flash_attn_decode_f32`] on Metal/MLX.
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_decode_mlx_f32(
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
    dev_attn::flash_attn_decode_f32::<dev_attn::MlxAttn>(
        q, k_row, v_row, out, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx, n_layers,
        window, softcap,
    )
}

/// [`dev_attn::flash_attn_decode_quant`] on Metal/MLX.
#[allow(clippy::too_many_arguments)]
fn try_flash_attn_decode_mlx_quant(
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
    dev_attn::flash_attn_decode_quant::<dev_attn::MlxAttn>(
        fmt, q, k_row, v_row, out, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx,
        n_layers, window, softcap,
    )
}

/// [`dev_attn::clear_attn_context`] on Metal/MLX.
pub fn clear_mlx_attn_context() {
    dev_attn::clear_attn_context::<dev_attn::MlxAttn>()
}

// ------------------------------------------------------------------
// GPU flash-attention decode dispatchers (CUDA → SYCL → CPU)
// ------------------------------------------------------------------
//
// One combinator per KV dtype. Each tries the native CUDA backend first
// when a CUDA device is present (`cuda_active()`), else the SYCL-USM path,
// returning `true` iff a GPU produced the output. The CPU fallback lives
// at the single call site (`if !try_flash_attn_decode_gpu_*(...) { CPU }`),
// so both backends are covered without duplicating it per site. On a
// SYCL-only / CPU-only host the `cuda_active()` short-circuit means these
// behave EXACTLY like calling the SYCL helper directly — no F32/SYCL/CPU
// regression.

/// F32 KV flash-attention decode: CUDA → SYCL → (caller's CPU on `false`).
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_decode_gpu_f32(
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
    // Threaded into whichever backend runs (CUDA/MLX/SYCL) so a Mistral-SWA /
    // Gemma2 layer runs on the GPU bit-exact to the CPU capped+windowed path.
    window: u32,
    softcap: f32,
) -> bool {
    if cuda_active()
        && try_flash_attn_decode_cuda_f32(
            q, k_row, v_row, out, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx, n_layers,
            window, softcap,
        )
    {
        return true;
    }
    if mlx_active()
        && try_flash_attn_decode_mlx_f32(
            q, k_row, v_row, out, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx, n_layers,
            window, softcap,
        )
    {
        return true;
    }
    try_flash_attn_decode_usm_f32(
        q, k_row, v_row, out, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx, n_layers,
        window, softcap,
    )
}

/// A quantized-K/V flash-attention decode on the active GPU: CUDA, else Metal, else SYCL
/// (`false`: none ran it — the caller takes the CPU path). Each K/V format's public entry
/// (`try_flash_attn_decode_gpu_<fmt>`) is this with its [`QuantKv`].
#[allow(clippy::too_many_arguments)]
fn try_flash_attn_decode_gpu_quant(
    kv: QuantKv,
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
    // Per-layer SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off), threaded
    // into whichever backend runs. Passthrough no-ops at 0.
    window: u32,
    softcap: f32,
) -> bool {
    (cuda_active()
        && try_flash_attn_decode_cuda_quant(
            kv, q, k_row, v_row, out, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx,
            n_layers, window, softcap,
        ))
        || (mlx_active()
            && try_flash_attn_decode_mlx_quant(
                kv, q, k_row, v_row, out, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx,
                n_layers, window, softcap,
            ))
        || try_flash_attn_decode_usm_quant(
            kv, q, k_row, v_row, out, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx,
            n_layers, window, softcap,
        )
}

/// The public quantized-K/V decode entries, one a format (packed K/V rows: Q4_0 blocks,
/// Q8_0 as a raw i8 slab + per-row absmax, NVFP4, OCP MXFP4/6/8).
macro_rules! quant_decode_gpu_entry {
    ($(#[$doc:meta])* $name:ident, $kv:expr) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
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
            window: u32,
            softcap: f32,
        ) -> bool {
            try_flash_attn_decode_gpu_quant($kv, q, k_row, v_row, out, layer_idx, pos, n_heads, n_kv_heads, head_dim, max_ctx, n_layers, window, softcap)
        }
    };
}
quant_decode_gpu_entry!(
    /// Q4_0 K/V flash-attention decode on the active GPU.
    try_flash_attn_decode_gpu_q4_0,
    QuantKv::Q4_0
);
quant_decode_gpu_entry!(
    /// Q8_0 K/V (i8 slab + per-row absmax) flash-attention decode on the active GPU.
    try_flash_attn_decode_gpu_q8_0,
    QuantKv::Q8_0
);
quant_decode_gpu_entry!(
    /// NVFP4 K/V flash-attention decode on the active GPU.
    try_flash_attn_decode_gpu_nvfp4,
    QuantKv::Nvfp4
);
quant_decode_gpu_entry!(try_flash_attn_decode_gpu_mxfp4, QuantKv::Mxfp4);
quant_decode_gpu_entry!(try_flash_attn_decode_gpu_mxfp6, QuantKv::Mxfp6);
quant_decode_gpu_entry!(try_flash_attn_decode_gpu_mxfp8, QuantKv::Mxfp8);

/// TurboQuant KV flash-attention decode: CUDA → SYCL → (caller's CPU).
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_decode_gpu_tq(
    q: &[f32],
    k_row: &[f32],
    v_row: &[f32],
    out: &mut [f32],
    bits: u8,
    layer_idx: usize,
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    n_layers: u32,
    // Per-layer SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off),
    // threaded into whichever backend runs. Passthrough no-ops at 0.
    window: u32,
    softcap: f32,
) -> bool {
    try_flash_attn_decode_gpu_quant(
        QuantKv::Tq { bits },
        q,
        k_row,
        v_row,
        out,
        layer_idx,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        n_layers,
        window,
        softcap,
    )
}

/// Diagnostic: clear the per-thread USM attention context.
/// Useful for tests that want to drop the cached resources without
/// having to spin up a new thread.
pub fn clear_usm_attn_context() {
    USM_ATTN.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

// ---------------------------------------------------------------
//
// USM-resident dispatch for rmsnorm / silu_mul / rope. These reuse
// the same stream the USM attention context owns, falling back to
// `false` (CPU fallback) when:
//   - `RUSTLLAMA_USM_ATTN` is not set (no context exists)
//   - the context exists but allocation of a per-op scratch fails
//   - the shape doesn't match the existing scratch
//
// Each function lazily grows its dedicated scratch buffer on the
// existing context's stream; reuse across subsequent calls makes
// the per-call cost a host-side memcpy (f32→f16 / f16→f32) into
// USM-shared pages instead of the alloc+memcpy+memcpy+free
// envelope the host-pointer SYCL kernels pay.

/// Ensure `slot` holds a USM buffer of at least `min_len` u16
/// elements on `stream`. Reallocates if too small. Returns false
/// on alloc failure so callers can short-circuit to CPU.
fn ensure_scratch(
    stream: &sk::SyclStream,
    slot: &mut Option<sk::SyclSharedBuffer<'static, u16>>,
    min_len: usize,
) -> bool {
    let needs_alloc = slot.as_ref().map_or(true, |b| b.len() < min_len);
    if !needs_alloc {
        return true;
    }
    // Free any too-small previous buffer before allocating its
    // replacement so peak USM doesn't double.
    *slot = None;
    let alloc = sk::SyclSharedBuffer::alloc(stream, min_len);
    match alloc {
        Ok(buf) => {
            // SAFETY: same '_-to-'static transmute used by the
            // attention scratch — the Drop impl on UsmAttnContext
            // frees these before the stream goes.
            *slot = Some(unsafe {
                std::mem::transmute::<
                    sk::SyclSharedBuffer<'_, u16>,
                    sk::SyclSharedBuffer<'static, u16>,
                >(buf)
            });
            true
        }
        Err(_) => false,
    }
}

/// Same as [`ensure_scratch`] but for `f32` (the Q8_0 packed
/// matvec uses f32 activations + outputs). Identical reallocate-on-
/// grow / free-before-alloc semantics; isolated as a second
/// function to keep the type-juggling local.
///
/// Returns `Ok(reallocated)` where `reallocated == true` iff the
/// buffer was freed + re-allocated (i.e. its USM address changed).
/// Callers tracking pointer-identity caches (e.g. the matvec_x_f32
/// upload dedup cache) use this to invalidate.
fn ensure_scratch_f32_grow(
    stream: &sk::SyclStream,
    slot: &mut Option<sk::SyclSharedBuffer<'static, f32>>,
    min_len: usize,
) -> Result<bool, ()> {
    let needs_alloc = slot.as_ref().map_or(true, |b| b.len() < min_len);
    if !needs_alloc {
        return Ok(false);
    }
    *slot = None;
    let alloc = sk::SyclSharedBuffer::alloc(stream, min_len);
    match alloc {
        Ok(buf) => {
            // SAFETY: same '_-to-'static transmute pattern.
            *slot = Some(unsafe {
                std::mem::transmute::<
                    sk::SyclSharedBuffer<'_, f32>,
                    sk::SyclSharedBuffer<'static, f32>,
                >(buf)
            });
            Ok(true)
        }
        Err(_) => Err(()),
    }
}

/// Convenience wrapper around [`ensure_scratch_f32_grow`] that
/// returns the original `bool` shape: `true` on success regardless
/// of whether a re-alloc happened. Used by call sites that don't
/// care about pointer-identity caches.
fn ensure_scratch_f32(
    stream: &sk::SyclStream,
    slot: &mut Option<sk::SyclSharedBuffer<'static, f32>>,
    min_len: usize,
) -> bool {
    ensure_scratch_f32_grow(stream, slot, min_len).is_ok()
}

/// Try to run RMSNorm on the USM context's persistent stream.
/// `x` / `y` are length `n_rows * d`; `w` is length `d`. Returns
/// `true` if the GPU produced output (in `y`); `false` to fall
/// back to CPU. Mirrors [`try_rmsnorm_f32`] but bypasses the
/// per-call alloc+memcpy envelope by reusing USM scratch.
pub fn try_rmsnorm_usm_f32(x: &[f32], w: &[f32], y: &mut [f32], d: usize, eps: f32) -> bool {
    if !usm_attn_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    if d == 0 || x.len() != y.len() || x.len() % d != 0 || w.len() < d {
        return false;
    }
    let n_rows = x.len() / d;
    let total = n_rows * d;
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        if !ensure_scratch_f32(&ctx.stream, &mut ctx.rmsnorm_x, total)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.rmsnorm_w, d)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.rmsnorm_y, total)
        {
            return false;
        }
        // B1/F2: write f32 straight into USM (no F32→F16 pack). Page-mapped on
        // iGPU so the store goes straight to shared memory.
        {
            let x_buf = ctx.rmsnorm_x.as_mut().expect("just allocated");
            x_buf.as_mut_slice()[..total].copy_from_slice(x);
        }
        {
            let w_buf = ctx.rmsnorm_w.as_mut().expect("just allocated");
            w_buf.as_mut_slice()[..d].copy_from_slice(&w[..d]);
        }
        // Run the kernel via the raw FFI entry — the safe wrapper
        // would require simultaneous &mut borrows the borrow
        // checker won't accept across struct fields.
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let x_ptr = ctx.rmsnorm_x.as_ref().unwrap().as_ptr();
        let w_ptr = ctx.rmsnorm_w.as_ref().unwrap().as_ptr();
        let y_ptr = ctx.rmsnorm_y.as_mut().unwrap().as_mut_ptr();
        // SAFETY: all three buffers are USM allocations on the same
        // stream we pass; sizes validated above; ctx outlives the
        // call (we hold the borrow). The kernel `.wait()`s before
        // returning so host reads below don't race the device.
        let ok = unsafe {
            sk::rmsnorm_f32_usm_raw(
                &*stream_raw,
                x_ptr,
                w_ptr,
                y_ptr,
                n_rows as u32,
                d as u32,
                eps,
            )
        }
        .is_ok();
        if !ok {
            return false;
        }
        // Copy the f32 result straight back (no F16 unpack).
        let y_buf = ctx.rmsnorm_y.as_ref().expect("just used");
        y.copy_from_slice(&y_buf.as_slice()[..total]);
        true
    })
}

/// Fused "add residual + RMSNorm" USM dispatch. Computes
///   `hidden[i] = hidden[i] + branch[i]`     (residual add, in-place)
///   `y_norm[i] = rmsnorm(hidden_row)[i] * w[i]`
/// in one kernel pass via [`sk::add_rmsnorm_usm_raw`]. Replaces the
/// (CPU `add_inplace_f32` → `try_rmsnorm_usm_f32`) pair at the post-
/// attn and post-FFN norm sites in `llama_arch.rs`. On a 32-layer
/// decode this eliminates ~64 kernel barriers + 64 host-side add
/// loops per generated token.
///
/// Returns `true` if the GPU produced output (in `hidden` AND
/// `y_norm`); `false` to fall back to the unfused path. Same
/// fall-back contract as [`try_rmsnorm_usm_f32`].
pub fn try_add_rmsnorm_usm_f32(
    hidden: &mut [f32],
    branch: &[f32],
    w: &[f32],
    y_norm: &mut [f32],
    d: usize,
    eps: f32,
) -> bool {
    if !usm_attn_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    if d == 0
        || hidden.len() != branch.len()
        || hidden.len() != y_norm.len()
        || hidden.len() % d != 0
        || w.len() < d
    {
        return false;
    }
    let n_rows = hidden.len() / d;
    let total = n_rows * d;
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        if !ensure_scratch_f32(&ctx.stream, &mut ctx.rmsnorm_x, total)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.rmsnorm_branch, total)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.rmsnorm_w, d)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.rmsnorm_y, total)
        {
            return false;
        }
        // B1: write f32 straight into USM — NO F32→F16 pack. The residual
        // stream (`hidden`) is f32 throughout; packing it to f16 here and
        // unpacking on readback drifted the running residual on every decode
        // layer (the bug this fixes).
        {
            let h_buf = ctx.rmsnorm_x.as_mut().expect("just allocated");
            h_buf.as_mut_slice()[..total].copy_from_slice(hidden);
        }
        {
            let b_buf = ctx.rmsnorm_branch.as_mut().expect("just allocated");
            b_buf.as_mut_slice()[..total].copy_from_slice(branch);
        }
        {
            let w_buf = ctx.rmsnorm_w.as_mut().expect("just allocated");
            w_buf.as_mut_slice()[..d].copy_from_slice(&w[..d]);
        }
        // Dispatch the fused F32 kernel via the raw FFI (the safe wrapper
        // would require overlapping &mut borrows the borrow checker
        // refuses; same pattern as `try_rmsnorm_usm_f32`).
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let hidden_ptr = ctx.rmsnorm_x.as_mut().unwrap().as_mut_ptr();
        let branch_ptr = ctx.rmsnorm_branch.as_ref().unwrap().as_ptr();
        let w_ptr = ctx.rmsnorm_w.as_ref().unwrap().as_ptr();
        let y_ptr = ctx.rmsnorm_y.as_mut().unwrap().as_mut_ptr();
        // SAFETY: four USM allocations on the same stream we pass,
        // all sized correctly per the checks above. The kernel
        // `.wait()`s before returning.
        let ok = unsafe {
            sk::add_rmsnorm_f32_usm_raw(
                &*stream_raw,
                hidden_ptr,
                branch_ptr,
                w_ptr,
                y_ptr,
                n_rows as u32,
                d as u32,
                eps,
            )
        }
        .is_ok();
        if !ok {
            return false;
        }
        // Copy f32 results straight back: the residual sum (now in USM
        // `rmsnorm_x`) overwrites `hidden`; the normalized output → `y_norm`.
        let h_after = ctx.rmsnorm_x.as_ref().expect("just used");
        hidden.copy_from_slice(&h_after.as_slice()[..total]);
        let y_buf = ctx.rmsnorm_y.as_ref().expect("just used");
        y_norm.copy_from_slice(&y_buf.as_slice()[..total]);
        true
    })
}

/// USM-resident SwiGLU: `out[i] = silu(x[i]) * y[i]`. All three
/// slices are the same length. Same fall-back semantics as
/// [`try_rmsnorm_usm_f32`].
pub fn try_silu_mul_usm_f32(x: &[f32], y: &[f32], out: &mut [f32]) -> bool {
    if !gpu_active_for_current_layer() {
        return false;
    }
    if !usm_attn_enabled() {
        return false;
    }
    if x.len() != y.len() || out.len() != x.len() || x.is_empty() {
        return false;
    }
    let n = x.len();
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        if !ensure_scratch_f32(&ctx.stream, &mut ctx.silu_x, n)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.silu_y, n)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.silu_out, n)
        {
            return false;
        }
        {
            // F2: write f32 straight into USM — no F32→F16 round-trip of the
            // SwiGLU activation.
            let x_buf = ctx.silu_x.as_mut().unwrap();
            x_buf.as_mut_slice()[..n].copy_from_slice(x);
        }
        {
            let y_buf = ctx.silu_y.as_mut().unwrap();
            y_buf.as_mut_slice()[..n].copy_from_slice(y);
        }
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let x_ptr = ctx.silu_x.as_ref().unwrap().as_ptr();
        let y_ptr = ctx.silu_y.as_ref().unwrap().as_ptr();
        let out_ptr = ctx.silu_out.as_mut().unwrap().as_mut_ptr();
        let ok =
            // SAFETY: USM allocations on this stream, sized; kernel waits.
            unsafe { sk::silu_mul_f32_usm_raw(&*stream_raw, x_ptr, y_ptr, out_ptr, n as u32) }
                .is_ok();
        if !ok {
            return false;
        }
        let out_buf = ctx.silu_out.as_ref().unwrap();
        out.copy_from_slice(&out_buf.as_slice()[..n]);
        true
    })
}

/// P6-fusions: whether the RMSNorm-of-input + matvec fusion
/// (`fused:rmsnorm_matvec`) is verdict-enabled on this device. Fail-closed:
/// absent / `false` ⇒ OFF, so the forward keeps the separate rmsnorm + matvec
/// BYTE-IDENTICAL. Banked by the SYCL `fused:rmsnorm_matvec` parity probe (vs
/// CPU `rmsnorm_f32_row` then `matvec_f32`). No env gate.
pub fn rmsnorm_matvec_fused_enabled() -> bool {
    kernel_verdict(rustllama_tuner::VERDICT_FUSED_RMSNORM_MATVEC)
}

/// P6-fusions: whether the FFN down-projection + residual-add fusion
/// (`fused:down_residual`) is verdict-enabled on this device. Fail-closed.
/// Banked by the SYCL `fused:down_residual` parity probe (vs CPU `matvec_f32`
/// then `add_inplace_f32`). No env gate.
pub fn down_residual_fused_enabled() -> bool {
    kernel_verdict(rustllama_tuner::VERDICT_FUSED_DOWN_RESIDUAL)
}

/// B2 (Kindi rmsfold): whether the device-resident folded-projection path (GPU
/// RMSNorm → GPU Hadamard → GPU matvec, the activation kept in USM) is
/// verdict-enabled on this device. Fail-closed: absent / `false` ⇒ OFF, so the
/// forward keeps the CPU RMSNorm + CPU Hadamard + GPU matvec BYTE-IDENTICAL.
/// Banked by the SYCL `fused:rmsfold` parity probe. No env gate.
pub fn rmsfold_fused_enabled() -> bool {
    kernel_verdict(rustllama_tuner::VERDICT_FUSED_RMSFOLD)
}

/// B2 (Kindi smfold): whether the device-resident dense-FFN down-rotation is
/// verdict-enabled. The FFN device path needs this AND [`rmsfold_fused_enabled`]
/// (gate/up rotation). Fail-closed: absent ⇒ OFF ⇒ CPU `dense_ffn_one_into`.
/// Banked by the SYCL `fused:smfold` parity probe. No env gate.
pub fn smfold_fused_enabled() -> bool {
    kernel_verdict(rustllama_tuner::VERDICT_FUSED_SMFOLD)
}

/// B2: dispatch the folded-weight USM matvec by dtype — the shared picker for
/// the device-resident rmsfold / smfold chains. PTQ1_0 (autotuned LWS) and PQ2_0
/// (the 2-bit Prism sibling; direct LWS=0, no tuner const) are the folded Bonsai
/// formats. `w_usm` is the weight's USM pointer; `x` / `out` are resident f32.
/// Returns `false` on an unsupported dtype or a kernel error (⇒ CPU fallback).
///
/// # Safety
/// `w_usm` / `x` / `out` must be live USM buffers on `stream` sized `(m,k)`.
unsafe fn matvec_folded_usm(
    stream: &sk::SyclStream,
    dtype: Dtype,
    w_usm: *const u8,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> bool {
    match dtype {
        Dtype::PTQ1_0Raw => {
            let lws = tuned_lws_for(rustllama_tuner::KERNEL_PTQ1_0_PACKED_USM, m, k);
            sk::matvec_ptq1_0_packed_f32_usm_raw(stream, w_usm, x, out, m as u32, k as u32, lws)
                .is_ok()
        }
        Dtype::PQ2_0Raw => {
            sk::matvec_pq2_0_packed_f32_usm_raw(stream, w_usm, x, out, m as u32, k as u32, 0)
                .is_ok()
        }
        _ => false,
    }
}

/// B2 (Kindi rmsfold): device-resident folded Q/K/V projection for a hybrid
/// attention layer (Bonsai PTQ1_0). The pre-attention RMSNorm + the Prism
/// block-Hadamard rotation run ON the GPU and the rotated activation STAYS in
/// USM while all THREE projections (`w_q`/`w_k`/`w_v`) read it — eliminating
/// the per-projection CPU rotation AND the host round-trip the CPU path pays
/// (today: CPU `rmsnorm_f32_row` → CPU `hadamard_forward` → upload → GPU matvec,
/// ×3). q/k/v share one input + one rotation (the WHT depends only on the input
/// + its width), mirroring the B1 CPU rotate-once dedup.
///
/// `hidden` is the raw d_model input; `norm_weight` the attn-norm weights (k);
/// `signs` the per-width sign vector (k); `block` the Hadamard block size; the
/// three `out_*` receive the projections (`mq` = `2·d_q` for qwen35moe's
/// gated q, `mkv` = `d_kv`). Returns `true` iff the GPU produced all three
/// outputs; `false` (verdict off, no USM context, CPU-resident layer, a
/// non-PTQ1_0 / non-USM-resident weight, shape mismatch, or any kernel miss) ⇒
/// the caller runs the BYTE-IDENTICAL CPU rmsnorm + rotate + matvec path. The
/// `fused:rmsfold` verdict (fail-closed) is the only enable.
///
/// Scope: PTQ1_0 weights preloaded to USM (`preload_weights_to_usm`), SYCL
/// active. Other formats / non-preloaded weights decline (CPU path). The down
/// projection (`smfold`) and the CUDA / MLX backends are follow-ons.
#[allow(clippy::too_many_arguments)]
pub fn try_folded_qkv_rmsfold_usm_f32(
    hidden: &[f32],
    norm_weight: &[f32],
    signs: &[f32],
    block: usize,
    eps: f32,
    wq: &Tensor,
    wk: &Tensor,
    wv: &Tensor,
    out_q: &mut [f32],
    out_k: &mut [f32],
    out_v: &mut [f32],
    mq: usize,
    mkv: usize,
    k: usize,
) -> bool {
    if !rmsfold_fused_enabled() || !usm_attn_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    // PTQ1_0 or PQ2_0 (the folded Bonsai formats), weights already USM-preloaded,
    // all three the same dtype, and the shapes the device chain assumes. Anything
    // else ⇒ CPU path.
    if !matches!(wq.dtype, Dtype::PTQ1_0Raw | Dtype::PQ2_0Raw)
        || wk.dtype != wq.dtype
        || wv.dtype != wq.dtype
    {
        return false;
    }
    if k == 0 || block == 0 || k % block != 0 || k % 128 != 0 {
        return false;
    }
    if hidden.len() != k
        || norm_weight.len() < k
        || signs.len() < k
        || out_q.len() != mq
        || out_k.len() != mkv
        || out_v.len() != mkv
    {
        return false;
    }
    let (Some(wq_usm), Some(wk_usm), Some(wv_usm)) = (
        wq.storage.sycl_usm_ptr(),
        wk.storage.sycl_usm_ptr(),
        wv.storage.sycl_usm_ptr(),
    ) else {
        return false;
    };
    let wnorm_key = (norm_weight.as_ptr() as usize, k);
    let signs_key = (signs.as_ptr() as usize, k);
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            log_matvec_skip_once("rmsfold: USM_ATTN slot is None (prepare_usm_context failed)");
            return false;
        };
        // Grow scratch to this call's dims (output sized to the largest m).
        if ensure_scratch_f32_grow(&ctx.stream, &mut ctx.rmsfold_hidden, k).is_err()
            || ensure_scratch_f32_grow(&ctx.stream, &mut ctx.rmsfold_hnorm, k).is_err()
            || ensure_scratch_f32_grow(&ctx.stream, &mut ctx.rmsfold_xrot, k).is_err()
            || ensure_scratch_f32_grow(&ctx.stream, &mut ctx.rmsfold_out, mq.max(mkv)).is_err()
        {
            return false;
        }
        // Cache the per-layer norm weight + sign vector in USM — upload only on a
        // (re)alloc or a host-ptr/len change (both are constant across tokens).
        match ensure_scratch_f32_grow(&ctx.stream, &mut ctx.rmsfold_wnorm, k) {
            Ok(realloced) => {
                if realloced || ctx.rmsfold_wnorm_key != Some(wnorm_key) {
                    ctx.rmsfold_wnorm.as_mut().unwrap().as_mut_slice()[..k]
                        .copy_from_slice(&norm_weight[..k]);
                    ctx.rmsfold_wnorm_key = Some(wnorm_key);
                }
            }
            Err(_) => return false,
        }
        match ensure_scratch_f32_grow(&ctx.stream, &mut ctx.rmsfold_signs, k) {
            Ok(realloced) => {
                if realloced || ctx.rmsfold_signs_key != Some(signs_key) {
                    ctx.rmsfold_signs.as_mut().unwrap().as_mut_slice()[..k]
                        .copy_from_slice(&signs[..k]);
                    ctx.rmsfold_signs_key = Some(signs_key);
                }
            }
            Err(_) => return false,
        }
        // Upload the raw hidden row (the ONE host→USM copy per layer; the CPU
        // path instead uploads a rotated activation per projection, i.e. ×3).
        ctx.rmsfold_hidden.as_mut().unwrap().as_mut_slice()[..k].copy_from_slice(&hidden[..k]);

        // Raw stream handle: the FFI entries below take `&stream` while we also
        // hold `&mut` borrows of the scratch fields (same pattern as
        // `try_rmsnorm_usm_f32`). The kernels `.wait()` before returning.
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        // Stage 1 — GPU RMSNorm: hidden → hnorm.
        {
            let x_ptr = ctx.rmsfold_hidden.as_ref().unwrap().as_ptr();
            let w_ptr = ctx.rmsfold_wnorm.as_ref().unwrap().as_ptr();
            let y_ptr = ctx.rmsfold_hnorm.as_mut().unwrap().as_mut_ptr();
            if unsafe {
                sk::rmsnorm_f32_usm_raw(&*stream_raw, x_ptr, w_ptr, y_ptr, 1, k as u32, eps)
            }
            .is_err()
            {
                return false;
            }
        }
        // Stage 2 — GPU Hadamard: hnorm → xrot (stays resident; no host copy).
        {
            let x_ptr = ctx.rmsfold_hnorm.as_ref().unwrap().as_ptr();
            let s_ptr = ctx.rmsfold_signs.as_ref().unwrap().as_ptr();
            let o_ptr = ctx.rmsfold_xrot.as_mut().unwrap().as_mut_ptr();
            if unsafe {
                sk::hadamard_forward_usm_raw(
                    &*stream_raw,
                    x_ptr,
                    s_ptr,
                    o_ptr,
                    k as u32,
                    block as u32,
                )
            }
            .is_err()
            {
                return false;
            }
        }
        // Stage 3 — three PTQ1_0 matvecs read the SAME resident rotated
        // activation. `xrot_ptr` aliases `ctx.rmsfold_xrot` (read-only to the
        // kernel) while each matvec writes `ctx.rmsfold_out` (a disjoint buffer).
        let xrot_ptr = ctx.rmsfold_xrot.as_ref().unwrap().as_ptr();
        for (w_usm, out, m) in [
            (wq_usm, &mut *out_q, mq),
            (wk_usm, &mut *out_k, mkv),
            (wv_usm, &mut *out_v, mkv),
        ] {
            let out_ptr = ctx.rmsfold_out.as_mut().unwrap().as_mut_ptr();
            // PTQ1_0 (autotuned LWS) or PQ2_0 (direct) — the folded Bonsai formats.
            if !unsafe { matvec_folded_usm(&*stream_raw, wq.dtype, w_usm, xrot_ptr, out_ptr, m, k) }
            {
                return false;
            }
            out.copy_from_slice(&ctx.rmsfold_out.as_ref().unwrap().as_slice()[..m]);
        }
        true
    })
}

/// B2 (Kindi rmsfold + smfold): device-resident dense FFN for a folded hybrid
/// layer (Bonsai PTQ1_0 / PQ2_0). The activation stays in USM across the WHOLE
/// FFN — RMSNorm → Hadamard (gate/up input) → gate/up matvec → SiLU-gate →
/// Hadamard (down input) → down matvec — eliminating the CPU RMSNorm + the two
/// CPU Hadamard passes + the host round-trips the CPU `dense_ffn_one_into` pays.
///
/// Writes `out = w_down(silu(w_gate(x))·w_up(x))` — the ffn_out ONLY; the CALLER
/// adds the residual (`hidden += out`), exactly matching `dense_ffn_one_into`'s
/// contract (no double add). `signs_in` is the width-`d` sign vector (gate/up
/// input, "rmsfold"); `signs_ff` the width-`d_ff` one (down input, "smfold").
///
/// Returns `true` iff the GPU produced `out`; `false` (either verdict off, no USM
/// context, CPU-resident layer, a non-PTQ1_0/PQ2_0 or non-USM-resident weight, or
/// a shape mismatch) ⇒ the caller runs the BYTE-IDENTICAL CPU rmsnorm +
/// `dense_ffn_one_into` path. Needs BOTH `fused:rmsfold` AND `fused:smfold`.
#[allow(clippy::too_many_arguments)]
pub fn try_folded_ffn_rmsfold_smfold_usm_f32(
    hidden: &[f32],
    norm_weight: &[f32],
    signs_in: &[f32],
    signs_ff: &[f32],
    block: usize,
    eps: f32,
    w_gate: &Tensor,
    w_up: &Tensor,
    w_down: &Tensor,
    out: &mut [f32],
    d: usize,
    d_ff: usize,
) -> bool {
    if !rmsfold_fused_enabled()
        || !smfold_fused_enabled()
        || !usm_attn_enabled()
        || !gpu_active_for_current_layer()
    {
        return false;
    }
    // PTQ1_0 or PQ2_0 (folded Bonsai formats), all three the same dtype.
    let dt = w_gate.dtype;
    if !matches!(dt, Dtype::PTQ1_0Raw | Dtype::PQ2_0Raw) || w_up.dtype != dt || w_down.dtype != dt {
        return false;
    }
    if d == 0
        || d_ff == 0
        || block == 0
        || d % block != 0
        || d_ff % block != 0
        || d % 128 != 0
        || d_ff % 128 != 0
    {
        return false;
    }
    if hidden.len() != d
        || norm_weight.len() < d
        || signs_in.len() < d
        || signs_ff.len() < d_ff
        || out.len() != d
    {
        return false;
    }
    let (Some(wg_usm), Some(wu_usm), Some(wd_usm)) = (
        w_gate.storage.sycl_usm_ptr(),
        w_up.storage.sycl_usm_ptr(),
        w_down.storage.sycl_usm_ptr(),
    ) else {
        return false;
    };
    let wnorm_key = (norm_weight.as_ptr() as usize, d);
    let signs_in_key = (signs_in.as_ptr() as usize, d);
    let signs_ff_key = (signs_ff.as_ptr() as usize, d_ff);
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            log_matvec_skip_once("smfold: USM_ATTN slot is None (prepare_usm_context failed)");
            return false;
        };
        // Width-`d` stages reuse the rmsfold scratch (qkv + FFN never run
        // concurrently in a layer); the width-`d_ff` legs get their own buffers.
        if ensure_scratch_f32_grow(&ctx.stream, &mut ctx.rmsfold_hidden, d).is_err()
            || ensure_scratch_f32_grow(&ctx.stream, &mut ctx.rmsfold_hnorm, d).is_err()
            || ensure_scratch_f32_grow(&ctx.stream, &mut ctx.rmsfold_xrot, d).is_err()
            || ensure_scratch_f32_grow(&ctx.stream, &mut ctx.rmsfold_out, d).is_err()
            || ensure_scratch_f32_grow(&ctx.stream, &mut ctx.ffn_gate, d_ff).is_err()
            || ensure_scratch_f32_grow(&ctx.stream, &mut ctx.ffn_up, d_ff).is_err()
            || ensure_scratch_f32_grow(&ctx.stream, &mut ctx.ffn_act, d_ff).is_err()
            || ensure_scratch_f32_grow(&ctx.stream, &mut ctx.ffn_arot, d_ff).is_err()
        {
            return false;
        }
        // FFN norm weight cache — SEPARATE from `rmsfold_wnorm` (the attn-norm and
        // post-attn-norm alternate every layer; a shared key would thrash).
        match ensure_scratch_f32_grow(&ctx.stream, &mut ctx.ffn_wnorm, d) {
            Ok(realloced) => {
                if realloced || ctx.ffn_wnorm_key != Some(wnorm_key) {
                    ctx.ffn_wnorm.as_mut().unwrap().as_mut_slice()[..d]
                        .copy_from_slice(&norm_weight[..d]);
                    ctx.ffn_wnorm_key = Some(wnorm_key);
                }
            }
            Err(_) => return false,
        }
        // Gate/up-input signs (width `d`) reuse the rmsfold_signs cache — the same
        // width-`d` sign vector qkv uses, so the key never thrashes between them.
        match ensure_scratch_f32_grow(&ctx.stream, &mut ctx.rmsfold_signs, d) {
            Ok(realloced) => {
                if realloced || ctx.rmsfold_signs_key != Some(signs_in_key) {
                    ctx.rmsfold_signs.as_mut().unwrap().as_mut_slice()[..d]
                        .copy_from_slice(&signs_in[..d]);
                    ctx.rmsfold_signs_key = Some(signs_in_key);
                }
            }
            Err(_) => return false,
        }
        // Down-input signs (width `d_ff`).
        match ensure_scratch_f32_grow(&ctx.stream, &mut ctx.ffn_signs_ff, d_ff) {
            Ok(realloced) => {
                if realloced || ctx.ffn_signs_ff_key != Some(signs_ff_key) {
                    ctx.ffn_signs_ff.as_mut().unwrap().as_mut_slice()[..d_ff]
                        .copy_from_slice(&signs_ff[..d_ff]);
                    ctx.ffn_signs_ff_key = Some(signs_ff_key);
                }
            }
            Err(_) => return false,
        }
        // Upload the raw hidden row once (the CPU path instead rmsnorms on the host
        // then uploads a rotated activation per projection).
        ctx.rmsfold_hidden.as_mut().unwrap().as_mut_slice()[..d].copy_from_slice(&hidden[..d]);

        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        // Stage 1 — GPU RMSNorm: hidden → hnorm (d).
        {
            let x = ctx.rmsfold_hidden.as_ref().unwrap().as_ptr();
            let w = ctx.ffn_wnorm.as_ref().unwrap().as_ptr();
            let y = ctx.rmsfold_hnorm.as_mut().unwrap().as_mut_ptr();
            if unsafe { sk::rmsnorm_f32_usm_raw(&*stream_raw, x, w, y, 1, d as u32, eps) }.is_err()
            {
                return false;
            }
        }
        // Stage 2 — rmsfold: hnorm → xrot (d; the gate/up input, resident).
        {
            let x = ctx.rmsfold_hnorm.as_ref().unwrap().as_ptr();
            let s = ctx.rmsfold_signs.as_ref().unwrap().as_ptr();
            let o = ctx.rmsfold_xrot.as_mut().unwrap().as_mut_ptr();
            if unsafe {
                sk::hadamard_forward_usm_raw(&*stream_raw, x, s, o, d as u32, block as u32)
            }
            .is_err()
            {
                return false;
            }
        }
        // Stage 3 — gate + up matvecs read the SAME resident xrot (d → d_ff).
        let xrot = ctx.rmsfold_xrot.as_ref().unwrap().as_ptr();
        {
            let g = ctx.ffn_gate.as_mut().unwrap().as_mut_ptr();
            if !unsafe { matvec_folded_usm(&*stream_raw, dt, wg_usm, xrot, g, d_ff, d) } {
                return false;
            }
        }
        {
            let u = ctx.ffn_up.as_mut().unwrap().as_mut_ptr();
            if !unsafe { matvec_folded_usm(&*stream_raw, dt, wu_usm, xrot, u, d_ff, d) } {
                return false;
            }
        }
        // Stage 4 — SiLU-gate: act = silu(gate)·up (d_ff; resident).
        {
            let g = ctx.ffn_gate.as_ref().unwrap().as_ptr();
            let u = ctx.ffn_up.as_ref().unwrap().as_ptr();
            let a = ctx.ffn_act.as_mut().unwrap().as_mut_ptr();
            if unsafe { sk::silu_mul_f32_usm_raw(&*stream_raw, g, u, a, d_ff as u32) }.is_err() {
                return false;
            }
        }
        // Stage 5 — smfold: act → arot (d_ff; the down-proj input, resident).
        {
            let a = ctx.ffn_act.as_ref().unwrap().as_ptr();
            let s = ctx.ffn_signs_ff.as_ref().unwrap().as_ptr();
            let o = ctx.ffn_arot.as_mut().unwrap().as_mut_ptr();
            if unsafe {
                sk::hadamard_forward_usm_raw(&*stream_raw, a, s, o, d_ff as u32, block as u32)
            }
            .is_err()
            {
                return false;
            }
        }
        // Stage 6 — down matvec: arot → out (d_ff → d).
        {
            let arot = ctx.ffn_arot.as_ref().unwrap().as_ptr();
            let o = ctx.rmsfold_out.as_mut().unwrap().as_mut_ptr();
            if !unsafe { matvec_folded_usm(&*stream_raw, dt, wd_usm, arot, o, d, d_ff) } {
                return false;
            }
        }
        out.copy_from_slice(&ctx.rmsfold_out.as_ref().unwrap().as_slice()[..d]);
        true
    })
}

/// B2 (Kindi rmsfold+smfold) — CUDA sibling of [`try_folded_ffn_rmsfold_smfold_usm_f32`]:
/// the device-resident dense FFN (GPU RMSNorm → Hadamard → gate/up matvec → SiLU
/// → Hadamard → down matvec, the activation resident) runs inside the CUDA matvec
/// cache on its ONE stream + resident weight cache. PTQ1_0 only — CUDA has no
/// device-pointer PQ2_0 matvec, so a PQ2_0 FFN declines to the CPU path (the SYCL
/// backend does cover PQ2_0). Returns false ⇒ CPU `dense_ffn_one_into`.
#[allow(clippy::too_many_arguments)]
fn try_folded_ffn_rmsfold_smfold_cuda(
    hidden: &[f32],
    norm_weight: &[f32],
    signs_in: &[f32],
    signs_ff: &[f32],
    block: usize,
    eps: f32,
    w_gate: &Tensor,
    w_up: &Tensor,
    w_down: &Tensor,
    out: &mut [f32],
    d: usize,
    d_ff: usize,
) -> bool {
    if !rmsfold_fused_enabled()
        || !smfold_fused_enabled()
        || !cuda_active()
        || !gpu_active_for_current_layer()
    {
        return false;
    }
    // Folded Bonsai formats PTQ1_0 or PQ2_0 (both have a CUDA device-ptr matvec);
    // gate/up/down must agree on dtype. Anything else ⇒ CPU path.
    let dt = w_gate.dtype;
    let Some(kind) = dtype_to_packed_kind(dt) else {
        return false;
    };
    if !matches!(kind, PackedKind::Ptq1_0 | PackedKind::Pq2_0)
        || w_up.dtype != dt
        || w_down.dtype != dt
    {
        return false;
    }
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    let wg_b = as_bytes(w_gate);
    let wu_b = as_bytes(w_up);
    let wd_b = as_bytes(w_down);
    guard.matvec_ptq1_0_ffn_rmsfold_smfold(
        kind,
        hidden,
        norm_weight,
        signs_in,
        signs_ff,
        block,
        eps,
        wg_b.as_ptr() as usize,
        wg_b,
        wu_b.as_ptr() as usize,
        wu_b,
        wd_b.as_ptr() as usize,
        wd_b,
        out,
        d,
        d_ff,
    )
}

/// B2 (Kindi rmsfold+smfold) — MLX/Metal sibling of
/// [`try_folded_ffn_rmsfold_smfold_cuda`]: the device-resident dense FFN on the
/// MLX stream (GPU RMSNorm → Hadamard → gate/up matvec → SiLU-gate → Hadamard →
/// down matvec, the activation kept resident). Fail-closed behind BOTH
/// `fused:rmsfold` + `fused:smfold`; any miss ⇒ `false` ⇒ CPU `dense_ffn_one_into`.
///
/// PTQ1_0 only — like the CUDA sibling: the MLX FFN cache method calls the
/// PTQ1_0 matvec, so a PQ2_0 Bonsai FFN falls to the byte-identical CPU path.
/// (MLX DOES have a device-ptr `matvec_pq2_0_packed_f32`, so relaxing to PQ2_0
/// is a small follow-up — add a per-dtype matvec picker to the MLX cache's
/// qkv/ffn methods, mirroring the SYCL `matvec_folded_usm`.)
#[allow(clippy::too_many_arguments)]
fn try_folded_ffn_rmsfold_smfold_mlx(
    hidden: &[f32],
    norm_weight: &[f32],
    signs_in: &[f32],
    signs_ff: &[f32],
    block: usize,
    eps: f32,
    w_gate: &Tensor,
    w_up: &Tensor,
    w_down: &Tensor,
    out: &mut [f32],
    d: usize,
    d_ff: usize,
) -> bool {
    if !rmsfold_fused_enabled()
        || !smfold_fused_enabled()
        || !mlx_active()
        || !gpu_active_for_current_layer()
    {
        return false;
    }
    // Folded Bonsai formats PTQ1_0 or PQ2_0 (both have an MLX device-ptr matvec);
    // gate/up/down must agree on dtype. Anything else ⇒ CPU path.
    let dt = w_gate.dtype;
    let Some(kind) = dtype_to_packed_kind(dt) else {
        return false;
    };
    if !matches!(kind, PackedKind::Ptq1_0 | PackedKind::Pq2_0)
        || w_up.dtype != dt
        || w_down.dtype != dt
    {
        return false;
    }
    let Some(cache) = mlx_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    let wg_b = as_bytes(w_gate);
    let wu_b = as_bytes(w_up);
    let wd_b = as_bytes(w_down);
    guard.matvec_ptq1_0_ffn_rmsfold_smfold(
        kind,
        hidden,
        norm_weight,
        signs_in,
        signs_ff,
        block,
        eps,
        wg_b.as_ptr() as usize,
        wg_b,
        wu_b.as_ptr() as usize,
        wu_b,
        wd_b.as_ptr() as usize,
        wd_b,
        out,
        d,
        d_ff,
    )
}

/// B2 (Kindi rmsfold+smfold) backend dispatcher for the device-resident dense
/// FFN: CUDA when a usable NVIDIA GPU is active, else MLX on Apple, else the SYCL
/// USM path. Each backend is independently fail-closed behind BOTH the
/// `fused:rmsfold` + `fused:smfold` verdicts; a `false` ⇒ the caller runs the
/// BYTE-IDENTICAL CPU `dense_ffn_one_into`. The forward calls ONLY this dispatcher.
#[allow(clippy::too_many_arguments)]
pub fn try_folded_ffn_rmsfold_smfold(
    hidden: &[f32],
    norm_weight: &[f32],
    signs_in: &[f32],
    signs_ff: &[f32],
    block: usize,
    eps: f32,
    w_gate: &Tensor,
    w_up: &Tensor,
    w_down: &Tensor,
    out: &mut [f32],
    d: usize,
    d_ff: usize,
) -> bool {
    if cuda_active() {
        try_folded_ffn_rmsfold_smfold_cuda(
            hidden,
            norm_weight,
            signs_in,
            signs_ff,
            block,
            eps,
            w_gate,
            w_up,
            w_down,
            out,
            d,
            d_ff,
        )
    } else if mlx_active() {
        try_folded_ffn_rmsfold_smfold_mlx(
            hidden,
            norm_weight,
            signs_in,
            signs_ff,
            block,
            eps,
            w_gate,
            w_up,
            w_down,
            out,
            d,
            d_ff,
        )
    } else {
        try_folded_ffn_rmsfold_smfold_usm_f32(
            hidden,
            norm_weight,
            signs_in,
            signs_ff,
            block,
            eps,
            w_gate,
            w_up,
            w_down,
            out,
            d,
            d_ff,
        )
    }
}

/// B2 (Kindi rmsfold) — CUDA sibling of [`try_folded_qkv_rmsfold_usm_f32`]: the
/// device-resident folded Q/K/V chain (GPU RMSNorm → GPU Hadamard → 3 PTQ1_0
/// matvecs, the rotated activation kept resident) runs inside the CUDA matvec
/// cache so it rides the cache's ONE stream + its resident weight cache — no
/// cross-stream race, no per-call weight re-upload. Weights are host-addr-keyed
/// exactly like [`try_matvec_packed_cuda`]. Returns false ⇒ CPU path.
#[allow(clippy::too_many_arguments)]
fn try_folded_qkv_rmsfold_cuda(
    hidden: &[f32],
    norm_weight: &[f32],
    signs: &[f32],
    block: usize,
    eps: f32,
    wq: &Tensor,
    wk: &Tensor,
    wv: &Tensor,
    out_q: &mut [f32],
    out_k: &mut [f32],
    out_v: &mut [f32],
    mq: usize,
    mkv: usize,
    k: usize,
) -> bool {
    if !rmsfold_fused_enabled() || !cuda_active() || !gpu_active_for_current_layer() {
        return false;
    }
    // Folded Bonsai formats PTQ1_0 or PQ2_0 (both have a CUDA device-ptr matvec);
    // q/k/v must agree on dtype. Anything else ⇒ CPU path.
    let Some(kind) = dtype_to_packed_kind(wq.dtype) else {
        return false;
    };
    if !matches!(kind, PackedKind::Ptq1_0 | PackedKind::Pq2_0)
        || wk.dtype != wq.dtype
        || wv.dtype != wq.dtype
    {
        return false;
    }
    let Some(cache) = cuda_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    // Host-addr weight keys mirror `try_matvec_packed_cuda`'s `weight_key`, so the
    // qkv weights share the cache's resident entries with the ordinary matvec path.
    let wq_b = as_bytes(wq);
    let wk_b = as_bytes(wk);
    let wv_b = as_bytes(wv);
    guard.matvec_ptq1_0_qkv_rmsfold(
        kind,
        hidden,
        norm_weight,
        signs,
        block,
        eps,
        wq_b.as_ptr() as usize,
        wq_b,
        wk_b.as_ptr() as usize,
        wk_b,
        wv_b.as_ptr() as usize,
        wv_b,
        out_q,
        out_k,
        out_v,
        mq,
        mkv,
        k,
    )
}

/// B2 (Kindi rmsfold) backend dispatcher: the device-resident folded Q/K/V
/// projection, routed to CUDA when a usable NVIDIA GPU is active, else the SYCL
/// USM path. (MLX/Metal is a later arm.) Each backend is independently
/// fail-closed behind the `fused:rmsfold` verdict; a `false` from the active
/// backend ⇒ the caller runs the BYTE-IDENTICAL CPU rmsnorm + rotate + matvec
/// path. The forward calls ONLY this dispatcher.
#[allow(clippy::too_many_arguments)]
pub fn try_folded_qkv_rmsfold(
    hidden: &[f32],
    norm_weight: &[f32],
    signs: &[f32],
    block: usize,
    eps: f32,
    wq: &Tensor,
    wk: &Tensor,
    wv: &Tensor,
    out_q: &mut [f32],
    out_k: &mut [f32],
    out_v: &mut [f32],
    mq: usize,
    mkv: usize,
    k: usize,
) -> bool {
    if cuda_active() {
        try_folded_qkv_rmsfold_cuda(
            hidden,
            norm_weight,
            signs,
            block,
            eps,
            wq,
            wk,
            wv,
            out_q,
            out_k,
            out_v,
            mq,
            mkv,
            k,
        )
    } else if mlx_active() {
        try_folded_qkv_rmsfold_mlx(
            hidden,
            norm_weight,
            signs,
            block,
            eps,
            wq,
            wk,
            wv,
            out_q,
            out_k,
            out_v,
            mq,
            mkv,
            k,
        )
    } else {
        try_folded_qkv_rmsfold_usm_f32(
            hidden,
            norm_weight,
            signs,
            block,
            eps,
            wq,
            wk,
            wv,
            out_q,
            out_k,
            out_v,
            mq,
            mkv,
            k,
        )
    }
}

/// B2 (Kindi rmsfold) — MLX/Metal sibling of [`try_folded_qkv_rmsfold_cuda`]: the
/// Prism block-Hadamard rotation + the pre-attention RMSNorm run on the Apple
/// GPU and the rotated activation stays in an MLX device buffer while all three
/// folded projections (`wq`/`wk`/`wv`) read it. Reuses the existing MLX device
/// RMSNorm (`rmsnorm_dev_f32`) + `hadamard_forward` + `matvec_ptq1_0_packed_f32`
/// via [`mk::MlxMatvecCache::matvec_ptq1_0_qkv_rmsfold`]. Returns `true` iff the
/// GPU produced all three outputs; `false` (verdict off, no MLX device, non-
/// PTQ1_0, shape mismatch, or any kernel miss) ⇒ the caller runs the BYTE-
/// IDENTICAL CPU rmsnorm + rotate + matvec path. (MLX is UNIFIED memory, so the
/// host round-trip this eliminates is cheap — the win is marginal here, but the
/// path keeps 3-backend parity + fail-closed behavior identical to CUDA/SYCL.)
#[allow(clippy::too_many_arguments)]
fn try_folded_qkv_rmsfold_mlx(
    hidden: &[f32],
    norm_weight: &[f32],
    signs: &[f32],
    block: usize,
    eps: f32,
    wq: &Tensor,
    wk: &Tensor,
    wv: &Tensor,
    out_q: &mut [f32],
    out_k: &mut [f32],
    out_v: &mut [f32],
    mq: usize,
    mkv: usize,
    k: usize,
) -> bool {
    if !rmsfold_fused_enabled() || !mlx_active() || !gpu_active_for_current_layer() {
        return false;
    }
    // Folded Bonsai formats PTQ1_0 or PQ2_0 (both have an MLX device-ptr matvec);
    // q/k/v must agree on dtype. Anything else ⇒ CPU path.
    let Some(kind) = dtype_to_packed_kind(wq.dtype) else {
        return false;
    };
    if !matches!(kind, PackedKind::Ptq1_0 | PackedKind::Pq2_0)
        || wk.dtype != wq.dtype
        || wv.dtype != wq.dtype
    {
        return false;
    }
    let Some(cache) = mlx_cache() else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    // Host-addr weight keys mirror the ordinary MLX matvec path, so the qkv
    // weights share the cache's resident entries.
    let wq_b = as_bytes(wq);
    let wk_b = as_bytes(wk);
    let wv_b = as_bytes(wv);
    guard.matvec_ptq1_0_qkv_rmsfold(
        kind,
        hidden,
        norm_weight,
        signs,
        block,
        eps,
        wq_b.as_ptr() as usize,
        wq_b,
        wk_b.as_ptr() as usize,
        wk_b,
        wv_b.as_ptr() as usize,
        wv_b,
        out_q,
        out_k,
        out_v,
        mq,
        mkv,
        k,
    )
}

/// P6-fusions: fused RMSNorm(input)+matvec dispatch for an f32 weight. Computes
/// `y[r,o] = Σ_i (x[r,i]·rms_scale(x_row)·w_norm[i]) · w_mat[o,i]` on the USM
/// stream in one kernel — no host round-trip of the normalized activation.
/// `x` is `[n_rows,k]`, `w_norm` is `[k]`, `w_mat` is `[m,k]` (out-major, f32),
/// `y` is `[n_rows,m]`. Returns `true` on GPU success; `false` (verdict off,
/// no USM context, layer CPU-resident, shape mismatch, or kernel miss) ⇒ the
/// caller runs the separate `rmsnorm` + `matvec` ops, BYTE-IDENTICAL. The
/// `fused:rmsnorm_matvec` verdict (fail-closed) is the only enable.
#[allow(clippy::too_many_arguments)]
pub fn try_rmsnorm_matvec_usm_f32(
    x: &[f32],
    w_norm: &[f32],
    w_mat: &[f32],
    y: &mut [f32],
    n_rows: usize,
    k: usize,
    m: usize,
    eps: f32,
) -> bool {
    if !rmsnorm_matvec_fused_enabled() || !usm_attn_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    if n_rows == 0
        || k == 0
        || m == 0
        || x.len() != n_rows * k
        || w_norm.len() < k
        || w_mat.len() != m * k
        || y.len() != n_rows * m
    {
        return false;
    }
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        let stream = &ctx.stream;
        let (Ok(mut xb), Ok(mut wnb), Ok(mut wmb), Ok(mut yb)) = (
            sk::SyclSharedBuffer::<f32>::alloc(stream, n_rows * k),
            sk::SyclSharedBuffer::<f32>::alloc(stream, k),
            sk::SyclSharedBuffer::<f32>::alloc(stream, m * k),
            sk::SyclSharedBuffer::<f32>::alloc(stream, n_rows * m),
        ) else {
            return false;
        };
        xb.as_mut_slice().copy_from_slice(x);
        wnb.as_mut_slice().copy_from_slice(&w_norm[..k]);
        wmb.as_mut_slice().copy_from_slice(w_mat);
        yb.as_mut_slice().fill(0.0);
        // SAFETY: four USM allocations on `stream`, sized exactly to the kernel's
        // derived extents; the kernel `.wait()`s before returning.
        let ok = unsafe {
            sk::rmsnorm_matvec_f32_usm_raw(
                stream,
                xb.as_ptr(),
                wnb.as_ptr(),
                wmb.as_ptr(),
                yb.as_mut_ptr(),
                n_rows as u32,
                k as u32,
                m as u32,
                eps,
            )
        }
        .is_ok();
        if !ok {
            return false;
        }
        y.copy_from_slice(&yb.as_slice()[..n_rows * m]);
        true
    })
}

/// P6-fusions: fused FFN down-projection + residual-add dispatch for an f32
/// weight. Computes `y[r,o] = resid[r,o] + Σ_i ff[r,i]·w_mat[o,i]` in one USM
/// kernel — no host round-trip of the matvec output. `ff` is `[n_rows,k]`,
/// `w_mat` is `[m,k]` (out-major, f32), `resid`/`y` are `[n_rows,m]`. Same
/// fail-closed fall-back contract as [`try_rmsnorm_matvec_usm_f32`]; the
/// `fused:down_residual` verdict is the only enable.
#[allow(clippy::too_many_arguments)]
pub fn try_matvec_down_residual_usm_f32(
    ff: &[f32],
    w_mat: &[f32],
    resid: &[f32],
    y: &mut [f32],
    n_rows: usize,
    k: usize,
    m: usize,
) -> bool {
    if !down_residual_fused_enabled() || !usm_attn_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    if n_rows == 0
        || k == 0
        || m == 0
        || ff.len() != n_rows * k
        || w_mat.len() != m * k
        || resid.len() != n_rows * m
        || y.len() != n_rows * m
    {
        return false;
    }
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        let stream = &ctx.stream;
        let (Ok(mut ffb), Ok(mut wmb), Ok(mut rb), Ok(mut yb)) = (
            sk::SyclSharedBuffer::<f32>::alloc(stream, n_rows * k),
            sk::SyclSharedBuffer::<f32>::alloc(stream, m * k),
            sk::SyclSharedBuffer::<f32>::alloc(stream, n_rows * m),
            sk::SyclSharedBuffer::<f32>::alloc(stream, n_rows * m),
        ) else {
            return false;
        };
        ffb.as_mut_slice().copy_from_slice(ff);
        wmb.as_mut_slice().copy_from_slice(w_mat);
        rb.as_mut_slice().copy_from_slice(resid);
        yb.as_mut_slice().fill(0.0);
        // SAFETY: four USM allocations on `stream`, sized exactly; kernel waits.
        let ok = unsafe {
            sk::down_residual_f32_usm_raw(
                stream,
                ffb.as_ptr(),
                wmb.as_ptr(),
                rb.as_ptr(),
                yb.as_mut_ptr(),
                n_rows as u32,
                k as u32,
                m as u32,
            )
        }
        .is_ok();
        if !ok {
            return false;
        }
        y.copy_from_slice(&yb.as_slice()[..n_rows * m]);
        true
    })
}

/// USM-resident half-split RoPE applied in-place on `qk`.
/// `qk.len() == n_heads * head_dim`. `head_dim` must be even.
/// `rope_theta` is the base used to build the cached inv-freq
/// table; the table is only recomputed when `(head_dim,
/// rope_theta)` differs from the cached key.
pub fn try_rope_usm_f32(
    qk: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: u32,
    rope_theta: f32,
) -> bool {
    if !usm_attn_enabled() || !gpu_active_for_current_layer() {
        return false;
    }
    if head_dim == 0 || head_dim % 2 != 0 {
        return false;
    }
    let total = n_heads * head_dim;
    if qk.len() != total {
        return false;
    }
    let half = head_dim / 2;
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        if !ensure_scratch(&ctx.stream, &mut ctx.rope_qk, total) {
            return false;
        }
        // inv_freq table: cached + keyed on (head_dim, rope_theta).
        let key = (head_dim as u32, rope_theta.to_bits());
        let needs_table = ctx.rope_inv_freq_key != Some(key)
            || ctx.rope_inv_freq.as_ref().map_or(true, |b| b.len() < half);
        if needs_table {
            // Drop old before allocating new — keeps peak USM flat.
            ctx.rope_inv_freq = None;
            ctx.rope_inv_freq_key = None;
            let Ok(buf) = sk::SyclSharedBuffer::alloc(&ctx.stream, half) else {
                return false;
            };
            // SAFETY: same '_-to-'static transmute pattern.
            let mut buf = unsafe {
                std::mem::transmute::<
                    sk::SyclSharedBuffer<'_, u16>,
                    sk::SyclSharedBuffer<'static, u16>,
                >(buf)
            };
            for j in 0..half {
                let exponent = (2 * j) as f32 / head_dim as f32;
                let v = 1.0f32 / rope_theta.powf(exponent);
                buf.as_mut_slice()[j] = f16::from_f32(v).to_bits();
            }
            ctx.rope_inv_freq = Some(buf);
            ctx.rope_inv_freq_key = Some(key);
        }
        // Upload qk to USM.
        {
            // F3: SIMD F32 → F16-bits upload (F16C-accelerated).
            let qk_buf = ctx.rope_qk.as_mut().unwrap();
            rustllama_kernels_cpu::f32_to_f16_bits(qk, &mut qk_buf.as_mut_slice()[..total]);
        }
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let qk_ptr = ctx.rope_qk.as_mut().unwrap().as_mut_ptr();
        let inv_ptr = ctx.rope_inv_freq.as_ref().unwrap().as_ptr();
        let ok =
            // SAFETY: USM allocations on this stream, sized; kernel waits.
            unsafe {
                sk::rope_usm_raw(
                    &*stream_raw,
                    qk_ptr,
                    n_heads as u32,
                    head_dim as u32,
                    pos,
                    inv_ptr,
                )
            }
            .is_ok();
        if !ok {
            return false;
        }
        // Read qk back (in-place semantics).
        let qk_buf = ctx.rope_qk.as_ref().unwrap();
        for (i, dst) in qk.iter_mut().enumerate() {
            *dst = f16::from_bits(qk_buf.as_slice()[i]).to_f32();
        }
        true
    })
}

/// Which packed-layout USM matvec kernel to dispatch against the
/// cached weight bytes (and the failure latch's slot). The GGUF block
/// formats (`block_fmt`) all run the generic block FFIs
/// (`sk::block_mv_usm_raw` / `block_mm_usm_raw`); the rest — PTQ1_0,
/// Q8_K, PQ2_0, MXFP4/6/8 — their own kernels.
#[allow(non_camel_case_types)] // names mirror the GGUF / Dtype naming.
#[derive(Clone, Copy)]
enum PackedMatvecKind {
    /// Q8_0Raw: 34 bytes per 32-weight block, K%32==0.
    Q8_0,
    /// Q4_KRaw: 144 bytes per 256-weight super-block, K%256==0.
    Q4_K,
    /// Q5_KRaw: 176 bytes per 256-weight super-block (Q4_K plus a
    /// 32-byte high-bit `qh` stream), K%256==0.
    Q5_K,
    /// Q6_KRaw: 210 bytes per 256-weight super-block (128 ql + 64
    /// qh + 16 scales + f16 d), K%256==0. Used as the LM head's
    /// storage in Q4_K_M variant GGUFs.
    Q6_K,
    /// F4: IQ4_NLRaw — 18 bytes per 32-weight block, K%32==0.
    /// Simpler-blocked sibling of IQ4_XS; single per-block f16
    /// scale, 16-entry codebook.
    IQ4_NL,
    /// F4: IQ4_XSRaw — 136 bytes per 256-weight super-block,
    /// K%256==0. Eight sub-blocks of 32 weights with 6-bit signed
    /// scales (low 4 bits in `scales_l`, high 2 in `scales_h`).
    /// Widely shipped on Llama 3 / Qwen2 IQ4 variants.
    IQ4_XS,
    /// F4 inference: IQ1_SRaw — 50 bytes per 256-weight super-
    /// block (f16 d + 32-byte qs + 16-byte qh). 11-bit grid index
    /// per chunk into the embedded 2048-entry codebook.
    /// Decompresses to ~1.5 bpw — the format the APEX-nano recipe
    /// uses for expert FFN tensors on big MoE models.
    IQ1_S,
    /// IQ2_XXS — 66 bytes per 256-weight super-block (f16 d +
    /// 64-byte qs). 8-bit grid index into a 256-entry codebook,
    /// 7-bit sign-table index, 4-bit sub-block scale shift.
    /// Decompresses to ~2.1 bpw — one of the most common i-quant
    /// formats for 70B-class models that need to fit in modest
    /// VRAM/RAM budgets.
    IQ2_XXS,
    /// IQ1_M — 56 bytes per 256-weight super-block (32-byte qs +
    /// 16-byte qh + 8-byte scales). Same 2048-entry codebook as
    /// IQ1_S but with per-half sub-block scales (dl1/dl2) +
    /// per-lane delta-sign flip via qh bits. Decompresses to
    /// ~1.75 bpw — a middle ground between IQ1_S (~1.5 bpw) and
    /// the IQ2 family.
    IQ1_M,
    /// IQ2_XS — 74 bytes per 256-weight super-block (f16 d +
    /// 32 × u16 qs + 8-byte scales). 9-bit grid index into the
    /// 512-entry codebook + 7-bit sign-table index per chunk.
    /// Decompresses to ~2.3 bpw — common alongside IQ2_XXS for
    /// 70B-class models.
    IQ2_XS,
    /// IQ2_S — 82 bytes per 256-weight super-block (f16 d +
    /// 32-byte qs_lo + 32-byte signs + 8-byte qh + 8-byte
    /// scales). 10-bit grid index into the 1024-entry codebook;
    /// sign mask stored inline per chunk. Decompresses to ~2.5
    /// bpw — the highest-quality IQ2 variant.
    IQ2_S,
    /// IQ3_XXS — 98 bytes per 256-weight super-block (f16 d +
    /// 64-byte qs_grid + 32-byte qs_sas). 8-bit grid index into
    /// the 256-entry u32 codebook (4 packed u8 grid coords per
    /// entry). Each 8-weight chunk uses two grid lookups (low-4
    /// and high-4 halves). Decompresses to ~3.1 bpw.
    IQ3_XXS,
    /// IQ3_S — 110 bytes per 256-weight super-block (f16 d +
    /// 64-byte qs + 8-byte qh + 32-byte signs + 4-byte scales).
    /// 9-bit grid index into the 512-entry u32 codebook; inline
    /// sign mask; scales packed two-per-byte. Decompresses to
    /// ~3.5 bpw — highest-quality IQ3 variant.
    IQ3_S,
    /// PrismML PTQ1_0 (Bonsai ternary) — 28 bytes per 128-weight
    /// block (24-byte base-3 qs, 2-byte qh, f16 d), K%128==0. The
    /// dtype the Bonsai 2 27B ships every projection/FFN/LM-head
    /// tensor in; decode value = (trit − 1)·d with the 8-bit
    /// multiply-high trit extraction.
    PTQ1_0,
    /// Q4_0Raw: 18 bytes per 32-weight block, K%32==0. Legacy
    /// symmetric 4-bit baseline (pre-K-quant, no min/high-bit).
    Q4_0,
    /// Q5_0Raw: 22 bytes per 32-weight block, K%32==0. Symmetric
    /// 5-bit (Q4_0 plus a 4-byte `qh` high-bit stream).
    Q5_0,
    /// Q4_1Raw: 20 bytes per 32-weight block, K%32==0. Asymmetric
    /// 4-bit (per-block `(d, m)` min/offset).
    Q4_1,
    /// Q5_1Raw: 24 bytes per 32-weight block, K%32==0. Asymmetric
    /// 5-bit sibling of Q4_1 (extra `qh` + a second f16 for `m`).
    Q5_1,
    /// Q2_KRaw: 84 bytes per 256-weight super-block, K%256==0. The
    /// smallest K-quant (2.625 bpw).
    Q2_K,
    /// Q3_KRaw: 110 bytes per 256-weight super-block, K%256==0.
    /// 3-bit K-quant (3.4375 bpw).
    Q3_K,
    /// Q8_KRaw: 292 bytes per 256-weight super-block, K%256==0. The
    /// largest quant (9.125 bpw); usually an activation dtype but we
    /// accept it on the weight side too.
    Q8_K,
    /// PQ2_0Raw (PrismML Bonsai 2-bit): 34 bytes per 128-weight
    /// block, K%128==0. Group-128 sibling of Prism's Q2_0.
    PQ2_0,
    /// MXFP4Raw (OCP Microscaling): 17 bytes per 32-weight block,
    /// K%32==0. Two E2M1 nibbles per byte + one trailing E8M0 scale.
    Mxfp4,
    /// MXFP6Raw (OCP Microscaling, E3M2): 25 bytes per 32-weight
    /// block, K%32==0. LE 6-bit code bitstream + one E8M0 scale.
    Mxfp6,
    /// MXFP8Raw (OCP Microscaling, E4M3): 33 bytes per 32-weight
    /// block, K%32==0. One E4M3 byte per element + one E8M0 scale.
    Mxfp8,
    /// GGUF type 39 MXFP4 as stored (17-byte blocks of 32): the generic block path
    /// (`BlockFmt::Mxfp4G`).
    Mxfp4G,
    /// GGUF type 40 NVFP4 as stored (36-byte blocks of 64; `BlockFmt::Nvfp4G`).
    Nvfp4G,
    /// GGUF type 42 Q2_0 (18-byte blocks of 64; `BlockFmt::Q2_0`).
    Q2_0,
}

/// Number of [`PackedMatvecKind`] variants (sizes the failure-latch
/// array below; `kind as usize` indexes it). New variants MUST be
/// appended at the end of the enum so existing discriminants (= array
/// indices) stay stable, and the count below names the LAST variant.
const PACKED_KIND_COUNT: usize = PackedMatvecKind::Q2_0 as usize + 1;

/// Consecutive failures before a packed kind stops dispatching.
const PACKED_KIND_DISABLE_AFTER: u32 = 3;

/// While a kind is disabled, re-probe it once every this many skipped
/// dispatch checks. This keeps a *transient* failure (e.g. a USM-alloc
/// blip under momentary memory pressure — say during a big prefill)
/// from disabling a working kernel for the rest of the process: once the
/// pressure eases, the next re-probe succeeds and fully re-enables it. A
/// genuinely-broken kernel (fails every launch) just re-disables on the
/// re-probe, so the amortized failure cost stays ~1 in `RETRY_AFTER`.
const PACKED_KIND_RETRY_AFTER: u32 = 2048;

/// Consecutive-failure counters for the packed USM matvec kernels,
/// indexed by `PackedMatvecKind as usize`. On backends whose driver
/// can't run a packed kernel at all — the OpenCL fallback on Iris Xe
/// throws UR_RESULT_ERROR_OUT_OF_RESOURCES for every launch — each
/// failed dispatch costs a C++ exception, a stderr line, and the CPU
/// fallback work anyway; observed at ~200K failed launches in one
/// short chat session. After [`PACKED_KIND_DISABLE_AFTER`] consecutive
/// failures a kind stops dispatching; a success resets its counter, and
/// [`PACKED_KIND_RETRY_AFTER`] drives a periodic re-probe so a transient
/// failure under memory pressure doesn't permanently disable a working
/// kernel.
static PACKED_KIND_FAILS: [std::sync::atomic::AtomicU32; PACKED_KIND_COUNT] =
    [const { std::sync::atomic::AtomicU32::new(0) }; PACKED_KIND_COUNT];

/// Skipped-dispatch counter per kind while disabled, driving the
/// periodic re-probe (see [`PACKED_KIND_RETRY_AFTER`]).
static PACKED_KIND_SKIPS: [std::sync::atomic::AtomicU32; PACKED_KIND_COUNT] =
    [const { std::sync::atomic::AtomicU32::new(0) }; PACKED_KIND_COUNT];

#[inline]
fn packed_kind_disabled(kind: PackedMatvecKind) -> bool {
    use std::sync::atomic::Ordering;
    // A DEVICE_LOST is terminal — the SYCL context is gone. Disable every
    // packed kind permanently (no re-probe) so we stop hammering the dead
    // device and just use the CPU kernels for the rest of the session.
    if rustllama_kernels_sycl::device_lost() {
        return true;
    }
    if PACKED_KIND_FAILS[kind as usize].load(Ordering::Relaxed) < PACKED_KIND_DISABLE_AFTER {
        return false;
    }
    // Disabled. Count the skip; every RETRY_AFTER skips, drop the fail
    // count just below the threshold so the NEXT dispatch re-probes the
    // kernel. A success there resets to 0 (re-enabled); another failure
    // pushes it back over the threshold (re-disabled) — see
    // `note_packed_kind_result`.
    let skips = PACKED_KIND_SKIPS[kind as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if skips >= PACKED_KIND_RETRY_AFTER {
        PACKED_KIND_SKIPS[kind as usize].store(0, Ordering::Relaxed);
        PACKED_KIND_FAILS[kind as usize].store(PACKED_KIND_DISABLE_AFTER - 1, Ordering::Relaxed);
        return false;
    }
    true
}

/// Record a packed-kernel launch outcome for the failure latch. The
/// launch that trips the latch logs one WARN; afterwards the kind's
/// dispatchers return `false` immediately (CPU fallback) without
/// touching the backend.
fn note_packed_kind_result(kind: PackedMatvecKind, ok: bool) {
    use std::sync::atomic::Ordering;
    let slot = &PACKED_KIND_FAILS[kind as usize];
    if ok {
        slot.store(0, Ordering::Relaxed);
        return;
    }
    let now = slot.fetch_add(1, Ordering::Relaxed) + 1;
    if now == PACKED_KIND_DISABLE_AFTER {
        tracing::warn!(
            kind = kind.name(),
            failures = now,
            "packed GPU matvec kernel disabled for this session after repeated \
             backend failures — this dtype now always uses the CPU kernels"
        );
    }
}

/// The per-op SYCL paths' kind of a packed weight dtype (`None` = no SYCL kernel; the
/// caller runs the CPU kernel). One table for the single-row, batched and preload paths.
/// The GGUF layouts SYCL runs as stored (types 39 / 40 / 42: block codes past IQ1_M) map
/// only where their kernel passed its probe — `matvec:<fmt>` for the decode-shaped calls
/// (`batched == Some(false)`), `matvecb:<fmt>` for the batched one, either for the weight
/// preload (`None`). Fail-closed: else the CPU kernel, which reads them in place, and no
/// USM copy of the weight.
fn packed_matvec_kind(dtype: Dtype, batched: Option<bool>) -> Option<PackedMatvecKind> {
    if let Some(f) = block_fmt(dtype).filter(|f| f.code() > BlockFmt::Iq1M.code()) {
        let ok = match batched {
            Some(b) => sycl_block_codes_ok(b),
            None => sycl_block_codes_ok(false) | sycl_block_codes_ok(true),
        };
        if ok & (1 << f.code()) == 0 {
            return None;
        }
    }
    Some(match dtype {
        Dtype::Q8_0Raw => PackedMatvecKind::Q8_0,
        Dtype::Q4_KRaw => PackedMatvecKind::Q4_K,
        Dtype::Q5_KRaw => PackedMatvecKind::Q5_K,
        Dtype::Q6_KRaw => PackedMatvecKind::Q6_K,
        Dtype::IQ4_NLRaw => PackedMatvecKind::IQ4_NL,
        Dtype::IQ4_XSRaw => PackedMatvecKind::IQ4_XS,
        Dtype::IQ1_SRaw => PackedMatvecKind::IQ1_S,
        Dtype::IQ2_XXSRaw => PackedMatvecKind::IQ2_XXS,
        Dtype::IQ1_MRaw => PackedMatvecKind::IQ1_M,
        Dtype::IQ2_XSRaw => PackedMatvecKind::IQ2_XS,
        Dtype::IQ2_SRaw => PackedMatvecKind::IQ2_S,
        Dtype::IQ3_XXSRaw => PackedMatvecKind::IQ3_XXS,
        Dtype::IQ3_SRaw => PackedMatvecKind::IQ3_S,
        Dtype::PTQ1_0Raw => PackedMatvecKind::PTQ1_0,
        Dtype::Q4_0Raw => PackedMatvecKind::Q4_0,
        Dtype::Q5_0Raw => PackedMatvecKind::Q5_0,
        Dtype::Q4_1Raw => PackedMatvecKind::Q4_1,
        Dtype::Q5_1Raw => PackedMatvecKind::Q5_1,
        Dtype::Q2_KRaw => PackedMatvecKind::Q2_K,
        Dtype::Q3_KRaw => PackedMatvecKind::Q3_K,
        Dtype::Q8_KRaw => PackedMatvecKind::Q8_K,
        Dtype::PQ2_0Raw => PackedMatvecKind::PQ2_0,
        Dtype::Mxfp4Raw => PackedMatvecKind::Mxfp4,
        Dtype::Mxfp6Raw => PackedMatvecKind::Mxfp6,
        Dtype::Mxfp8Raw => PackedMatvecKind::Mxfp8,
        Dtype::Mxfp4GgmlRaw => PackedMatvecKind::Mxfp4G,
        Dtype::Nvfp4GgmlRaw => PackedMatvecKind::Nvfp4G,
        Dtype::Q2_0Raw => PackedMatvecKind::Q2_0,
        _ => return None,
    })
}

impl PackedMatvecKind {
    /// Kernel-family name for logs.
    fn name(self) -> &'static str {
        match self {
            PackedMatvecKind::Q8_0 => "q8_0",
            PackedMatvecKind::Q4_K => "q4_k",
            PackedMatvecKind::Q5_K => "q5_k",
            PackedMatvecKind::Q6_K => "q6_k",
            PackedMatvecKind::IQ4_NL => "iq4_nl",
            PackedMatvecKind::IQ4_XS => "iq4_xs",
            PackedMatvecKind::IQ1_S => "iq1_s",
            PackedMatvecKind::IQ2_XXS => "iq2_xxs",
            PackedMatvecKind::IQ1_M => "iq1_m",
            PackedMatvecKind::IQ2_XS => "iq2_xs",
            PackedMatvecKind::IQ2_S => "iq2_s",
            PackedMatvecKind::IQ3_XXS => "iq3_xxs",
            PackedMatvecKind::IQ3_S => "iq3_s",
            PackedMatvecKind::PTQ1_0 => "ptq1_0",
            PackedMatvecKind::Q4_0 => "q4_0",
            PackedMatvecKind::Q5_0 => "q5_0",
            PackedMatvecKind::Q4_1 => "q4_1",
            PackedMatvecKind::Q5_1 => "q5_1",
            PackedMatvecKind::Q2_K => "q2_k",
            PackedMatvecKind::Q3_K => "q3_k",
            PackedMatvecKind::Q8_K => "q8_k",
            PackedMatvecKind::PQ2_0 => "pq2_0",
            PackedMatvecKind::Mxfp4 => "mxfp4",
            PackedMatvecKind::Mxfp6 => "mxfp6",
            PackedMatvecKind::Mxfp8 => "mxfp8",
            PackedMatvecKind::Mxfp4G => "mxfp4g",
            PackedMatvecKind::Nvfp4G => "nvfp4g",
            PackedMatvecKind::Q2_0 => "q2_0",
        }
    }

    /// Bytes per row of weights given an inner dim `k`. Used both
    /// for the size of the cache entry and as a sanity check
    /// against the tensor's actual byte length.
    fn row_bytes(self, k: usize) -> usize {
        match self {
            PackedMatvecKind::Q8_0 => (k / 32) * 34,
            PackedMatvecKind::Q4_K => (k / 256) * 144,
            PackedMatvecKind::Q5_K => (k / 256) * 176,
            PackedMatvecKind::Q6_K => (k / 256) * 210,
            PackedMatvecKind::IQ4_NL => (k / 32) * 18,
            PackedMatvecKind::IQ4_XS => (k / 256) * 136,
            PackedMatvecKind::IQ1_S => (k / 256) * 50,
            PackedMatvecKind::IQ2_XXS => (k / 256) * 66,
            PackedMatvecKind::IQ1_M => (k / 256) * 56,
            PackedMatvecKind::IQ2_XS => (k / 256) * 74,
            PackedMatvecKind::IQ2_S => (k / 256) * 82,
            PackedMatvecKind::IQ3_XXS => (k / 256) * 98,
            PackedMatvecKind::IQ3_S => (k / 256) * 110,
            PackedMatvecKind::PTQ1_0 => (k / 128) * 28,
            PackedMatvecKind::Q4_0 => (k / 32) * 18,
            PackedMatvecKind::Q5_0 => (k / 32) * 22,
            PackedMatvecKind::Q4_1 => (k / 32) * 20,
            PackedMatvecKind::Q5_1 => (k / 32) * 24,
            PackedMatvecKind::Q2_K => (k / 256) * 84,
            PackedMatvecKind::Q3_K => (k / 256) * 110,
            PackedMatvecKind::Q8_K => (k / 256) * 292,
            PackedMatvecKind::PQ2_0 => (k / 128) * 34,
            PackedMatvecKind::Mxfp4 => (k / 32) * 17,
            PackedMatvecKind::Mxfp6 => (k / 32) * 25,
            PackedMatvecKind::Mxfp8 => (k / 32) * 33,
            PackedMatvecKind::Mxfp4G => (k / 32) * 17,
            PackedMatvecKind::Nvfp4G => (k / 64) * 36,
            PackedMatvecKind::Q2_0 => (k / 64) * 18,
        }
    }

    /// K alignment requirement for the format's block size.
    fn k_alignment(self) -> usize {
        match self {
            PackedMatvecKind::Q8_0
            | PackedMatvecKind::IQ4_NL
            | PackedMatvecKind::Q4_0
            | PackedMatvecKind::Q5_0
            | PackedMatvecKind::Q4_1
            | PackedMatvecKind::Q5_1
            | PackedMatvecKind::Mxfp4
            | PackedMatvecKind::Mxfp6
            | PackedMatvecKind::Mxfp8
            | PackedMatvecKind::Mxfp4G => 32,
            PackedMatvecKind::Nvfp4G | PackedMatvecKind::Q2_0 => 64,
            PackedMatvecKind::Q4_K
            | PackedMatvecKind::Q5_K
            | PackedMatvecKind::Q6_K
            | PackedMatvecKind::IQ4_XS
            | PackedMatvecKind::IQ1_S
            | PackedMatvecKind::IQ2_XXS
            | PackedMatvecKind::IQ1_M
            | PackedMatvecKind::IQ2_XS
            | PackedMatvecKind::IQ2_S
            | PackedMatvecKind::IQ3_XXS
            | PackedMatvecKind::IQ3_S
            | PackedMatvecKind::Q2_K
            | PackedMatvecKind::Q3_K
            | PackedMatvecKind::Q8_K => 256,
            PackedMatvecKind::PTQ1_0 | PackedMatvecKind::PQ2_0 => 128,
        }
    }
}

/// P6 — whether the full attn-output-proj + residual + post-attn-norm fusion is
/// enabled. The fusion is a two-kernel chain orchestrated in `accel` (packed
/// matvec → `add_rmsnorm_f32`, see [`try_matvec_out_proj_add_rmsnorm_usm_f32`]);
/// P6 re-introduces the gate P5b removed (`RUSTLLAMA_FUSED_OUT_PROJ_NORM`, which
/// was default-off) as the `fused:out_proj_norm` VERDICT — the `probe_out_proj_norm`
/// parity probe runs the EXACT chained kernels vs the CPU
/// (matvec → add → rmsnorm) reference and `tune --validate-kernels` banks a
/// pass/fail. Fail-closed: absent / `false` ⇒ OFF, so the forward keeps the
/// separate out-proj matvec + the unfused add_rmsnorm ladder BYTE-IDENTICAL
/// until a device proves the chained path correct. No env gate. Also gated by
/// `usm_attn_enabled()` so a host without the USM path never engages it.
fn fused_out_proj_norm_enabled() -> bool {
    kernel_verdict(rustllama_tuner::VERDICT_FUSED_OUT_PROJ_NORM)
}

/// USM-resident weight matvec dispatch with per-dtype routing. The
/// v1-locked quants (Q8_0Raw, Q4_KRaw, Q5_KRaw) are wired to USM
/// kernels; other quant formats return `false` so the caller falls
/// back to the CPU `matvec_tensor`. Adding a new packed quant is a
/// `PackedMatvecKind` variant + a match arm in the kernel-launch
/// block — the call-site fallback chain in `llama_arch.rs` stays
/// unchanged.
///
/// Q4_K_M is the v1 default quant for almost every coding-model GGUF
/// (Qwen2.5-Coder, DeepSeek-Coder, Mistral, Llama-3.x), so when
/// `RUSTLLAMA_USM_ATTN=1` and a Q4_K_M model is loaded, every
/// projection matvec + LM head routes through this hook for the
/// duration of generation.
///
/// The weight buffer is uploaded to USM once per `(host-pointer,
/// byte-len)` pair and cached for the lifetime of the USM context.
/// Subsequent calls against the same weight tensor pay only the
/// small `x` upload + kernel dispatch + small `out` readback.
pub fn try_matvec_tensor_usm_f32(
    w: &Tensor,
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    // Phase 4 cross-GPU routing (INERT unless a heat plan is installed — one
    // atomic load; `false` on the single-GPU/CPU box → skipped entirely and the
    // path below is byte-identical). Only a NON-default CUDA device is handled
    // here; CPU tensors are already caught by `tensor_forced_to_cpu` (the plan
    // is folded into it above), and default-device-CUDA / active-SYCL targets
    // fall through to the existing blocks. A routed miss also falls through.
    if multi_gpu_plan_active() {
        if let Some(plan) = multi_gpu_plan() {
            if let Some(t) = plan.device_for(&w.name, current_layer_idx()) {
                if t.backend == GpuBackend::Cuda
                    && t.device_index != CUDA_DEFAULT_DEVICE
                    && m != 0
                    && k != 0
                    && x.len() == k
                    && out.len() == m
                    && matvec_above_min_flops(2u64 * m as u64 * k as u64)
                {
                    if let Some(ck_kind) = dtype_to_packed_kind(w.dtype) {
                        let wb = as_bytes(w);
                        if try_matvec_packed_cuda_dev(
                            t.device_index,
                            ck_kind,
                            wb.as_ptr() as usize,
                            wb,
                            x,
                            out,
                            m,
                            k,
                        ) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    // MoE-aware placement: a NON-promoted expert view runs on CPU when the tier
    // is active (promoted experts, `Storage::Device`, pass through to the
    // device-resident path below). Prevents un-promoted experts of a
    // GPU-placed MoE layer from cache-uploading and overrunning the VRAM budget.
    if expert_forced_cpu(w) {
        return false;
    }
    // MoE tiered-expert device-resident fast path (Phase 2) — lifted ABOVE the
    // `n_gpu_layers` layer cutoff on purpose. A tensor explicitly promoted to
    // CUDA device memory (`Storage::Device` tagged Cuda, via
    // `LlamaWeights::promote_experts_to_device`) carries a PER-TENSOR placement
    // decision that composes with — and overrides — the layer-granular plan: an
    // expert of an otherwise-CPU-placed layer still runs on the GPU. That's the
    // whole point of the device tier for MoE (gap #3). Feed the resident device
    // pointer straight to the kernel — no `as_bytes` (which would migrate the
    // managed pages back to host every call) and no per-call re-upload. Still
    // honors an explicit CPU pin (`tensor_forced_to_cpu` wins) and the
    // shape/flops floor. Inert unless something has promoted experts (the
    // producer is CUDA-only today), so byte-identical on every non-promoted run.
    if !weight_forced_to_cpu(&w)
        && m != 0
        && k != 0
        && x.len() == k
        && out.len() == m
        && matvec_above_min_flops(2u64 * m as u64 * k as u64)
    {
        if let Some((rustllama_tensor::DeviceBackend::Cuda, _dev)) = w.storage.device_backend() {
            if let Some(dptr) = w.storage.device_ptr() {
                if let Some(ck_kind) = dtype_to_packed_kind(w.dtype) {
                    let w_nbytes = w.storage.len_bytes();
                    let dptr = dptr as *const core::ffi::c_void;
                    // Q4_K decode: lossy W4A8 int8-activation matvec FIRST where
                    // its verdict/perf gate passed (same choice the uploading arm
                    // makes), so a promoted expert isn't stuck on the slower
                    // bit-exact f32 matvec. A miss falls through to f32 below.
                    // SAFETY: the `Storage::Device` allocation backing `w`
                    // outlives this call; `len_bytes()` is its true length.
                    if matches!(ck_kind, PackedKind::Q4_K)
                        && q4k_w4a8_enabled()
                        && unsafe { try_matvec_q4k_w4a8_dev_resident(dptr, w_nbytes, x, out, m, k) }
                    {
                        return true;
                    }
                    // SAFETY: as above.
                    if unsafe {
                        try_matvec_packed_cuda_dev_resident(
                            0, ck_kind, dptr, w_nbytes, x, out, m, k,
                        )
                    } {
                        return true;
                    }
                }
            }
        }
    }
    // Native CUDA backend FIRST (before the SYCL-specific gates below —
    // `usm_attn_enabled` is false on a SYCL-less NVIDIA host, so CUDA
    // must not sit behind it). Universal gates only: placement override,
    // the n_gpu_layers layer cutoff, shape, and the tiny-matvec floor.
    // Inert on non-NVIDIA hosts (`cuda_active` == false). A miss falls
    // through to the SYCL/CPU ladder.
    if cuda_active()
        && !weight_forced_to_cpu(&w)
        && current_layer_idx() < n_gpu_layers()
        && m != 0
        && k != 0
        && x.len() == k
        && out.len() == m
        && matvec_above_min_flops(2u64 * m as u64 * k as u64)
        && !plan_routes_off_default(&w.name)
    {
        if let Some(ck_kind) = dtype_to_packed_kind(w.dtype) {
            let wb = as_bytes(w);
            // Q4_K decode: try the lossy W4A8 int8-activation matvec FIRST where
            // its verdict+perf gate passed (faster than the bit-exact f32 warp
            // matvec); a miss falls straight through to that f32 matvec below.
            if matches!(ck_kind, PackedKind::Q4_K)
                && q4k_w4a8_enabled()
                && try_matvec_q4k_w4a8_cuda(wb.as_ptr() as usize, wb, x, out, m, k)
            {
                return true;
            }
            // Q8_0 decode: the lossy W8A8 int8-activation matvec FIRST where its
            // verdict+perf gate passed (T3a, MMVQ-style); a miss falls straight
            // through to the bit-exact f32 warp matvec below. K % 32 handled by
            // the kernel wrapper.
            if matches!(ck_kind, PackedKind::Q8_0)
                && q8_0_w8a8_enabled()
                && try_matvec_q8_0_w8a8_cuda(wb.as_ptr() as usize, wb, x, out, m, k)
            {
                return true;
            }
            // Q4_0 / Q5_0 decode: the lossy W8A8 int-dot matvecs (T3b) FIRST where
            // their verdict+perf gate passed; a miss falls through to the f32 warp
            // matvec below. K % 32 handled by the kernel wrapper.
            if matches!(ck_kind, PackedKind::Q4_0)
                && q4_0_w8a8_enabled()
                && try_matvec_q4_0_w8a8_cuda(wb.as_ptr() as usize, wb, x, out, m, k)
            {
                return true;
            }
            if matches!(ck_kind, PackedKind::Q5_0)
                && q5_0_w8a8_enabled()
                && try_matvec_q5_0_w8a8_cuda(wb.as_ptr() as usize, wb, x, out, m, k)
            {
                return true;
            }
            // Multi-GPU tensor parallelism (column-parallel): split the M output
            // rows across ≥2 usable CUDA devices for a large matvec (LM head /
            // big projection). Self-check-gated + fail-closed → inert on a
            // single-GPU box; a miss falls through to the single-device matvec,
            // which overwrites `out` fully.
            // TP column-split is mutually exclusive with a PP stage split: under
            // pipeline mode this layer is already pinned to one device, so don't
            // also shard its matvec across GPUs (that would double-book device 1
            // against the next stage's work).
            if m >= TP_MIN_ROWS
                && !pipeline_active()
                && multi_gpu_tp_allowed()
                && tp_cuda_usable()
                && try_matvec_tp_cuda(ck_kind, wb.as_ptr() as usize, wb, x, out, m, k)
            {
                return true;
            }
            // Multi-GPU tensor parallelism (ROW-parallel / K-split): for a large
            // CONTRACTION dim, split K across ≥2 GPUs — each computes a partial,
            // summed into `out`. Complements the column-split above (output-row
            // split); the standard TP choice for the O- / down-projections. Its own
            // self-check gate (K-split == single-device on Q8_0) → inert on a
            // single-GPU box; mutually exclusive with a PP stage split. A miss falls
            // through to the single-device matvec below.
            if k >= TP_MIN_K_SPLIT
                && !pipeline_active()
                && multi_gpu_tp_allowed()
                && tp_row_cuda_usable()
                && try_matvec_tp_row_cuda(ck_kind, wb.as_ptr() as usize, wb, x, out, m, k)
            {
                return true;
            }
            if try_matvec_packed_cuda(ck_kind, wb.as_ptr() as usize, wb, x, out, m, k) {
                return true;
            }
        }
    }
    // Native MLX (Apple Metal) backend — the 4th GPU tier. Same universal
    // gates as the CUDA arm above; inert off Apple Silicon (`mlx_active`
    // == false → skipped entirely, path byte-identical). On a Mac this is
    // chosen in place of CUDA/SYCL (mutually exclusive in practice). A miss
    // falls through to the SYCL/CPU ladder.
    if mlx_active()
        && !weight_forced_to_cpu(&w)
        && current_layer_idx() < n_gpu_layers()
        && m != 0
        && k != 0
        && x.len() == k
        && out.len() == m
        && matvec_above_min_flops(2u64 * m as u64 * k as u64)
    {
        if let Some(mk_kind) = dtype_to_packed_kind(w.dtype) {
            let wb = as_bytes(w);
            if try_matvec_packed_mlx(mk_kind, wb.as_ptr() as usize, wb, x, out, m, k) {
                return true;
            }
        }
    }
    if !usm_attn_enabled() {
        log_matvec_skip_once("usm_attn_enabled = false");
        return false;
    }
    if weight_forced_to_cpu(&w) {
        // Per-tensor override: user pinned this weight to CPU via
        // `[inference].placement.overrides`. Skip USM, let the
        // caller's CPU matvec fire.
        return false;
    }
    // A promoted SYCL expert (`Storage::Device` tagged Sycl) carries an explicit
    // per-tensor placement that OVERRIDES the layer cutoff — the SYCL twin of
    // the CUDA tiered-expert path. DISTINCT from a preloaded dense `SyclUsm`
    // weight (which still respects the cutoff), so dense placement is unchanged.
    let sycl_dev_resident = matches!(
        w.storage.device_backend(),
        Some((rustllama_tensor::DeviceBackend::Sycl, _))
    );
    if !gpu_active_for_current_layer() && !sycl_dev_resident {
        // CPU-resident layer per `[inference].n_gpu_layers` cutoff —
        // skip USM matvec, let the caller fall through to CPU. No
        // log: this is the configured-behavior path, not a failure.
        return false;
    }
    if m == 0 || k == 0 || x.len() != k || out.len() != m {
        log_matvec_skip_once("shape check failed");
        return false;
    }
    // G5: size-based gate. Skip GPU dispatch for tiny matvecs where
    // Level Zero launch + USM marshaling overhead dominates the
    // compute. FLOPs ≈ 2 * M * K (one FMA per output × per weight).
    if !matvec_above_min_flops(2u64 * m as u64 * k as u64) {
        return false;
    }
    let Some(kind) = packed_matvec_kind(w.dtype, Some(false)) else {
        log_unmatched_dtype(w.dtype);
        return false;
    };
    if packed_kind_disabled(kind) {
        // Failure latch tripped for this kind (see PACKED_KIND_FAILS)
        // — skip the backend entirely, caller runs the CPU kernel.
        return false;
    }
    if k % kind.k_alignment() != 0 {
        log_matvec_skip_once("K alignment check failed");
        return false;
    }
    let w_bytes = as_bytes(w);
    let expected_bytes = m * kind.row_bytes(k);
    if w_bytes.len() < expected_bytes {
        log_matvec_skip_once("w_bytes too small");
        return false;
    }
    // Fast path: weight storage is already `Storage::SyclUsm` (the
    // model was loaded with `preload_weights_to_usm`), OR a promoted
    // `Device(Sycl)` expert whose `device_ptr` is a USM pointer. Skip
    // the host→device upload entirely; the kernel reads the USM pointer
    // directly. `weight_key` falls back to the host-pointer key when
    // storage is `CpuOwned`, preserving the cached-upload behavior for
    // tensors that didn't preload.
    let preloaded_usm: Option<*const u8> = w.storage.sycl_usm_ptr().or_else(|| {
        if sycl_dev_resident {
            w.storage.device_ptr()
        } else {
            None
        }
    });
    let weight_key = w_bytes.as_ptr() as usize;
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            log_matvec_skip_once("USM_ATTN slot is None (prepare_usm_context failed)");
            return false;
        };
        // Ensure activation + output scratch.
        if ensure_scratch_f32_grow(&ctx.stream, &mut ctx.matvec_x_f32, k).is_err() {
            log_matvec_skip_once("ensure_scratch_f32 (x) failed");
            return false;
        }
        if !ensure_scratch_f32(&ctx.stream, &mut ctx.matvec_out_f32, m) {
            log_matvec_skip_once("ensure_scratch_f32 (out) failed");
            return false;
        }
        // Weight: cached USM upload keyed on host pointer. First
        // call uploads + memcpy's the raw GGUF bytes; subsequent
        // calls just hand the cached pointer to the kernel.
        // Preloaded SyclUsm weights skip this branch entirely — the
        // pointer is already on the GPU.
        if preloaded_usm.is_none()
            && !ctx.cache_packed_weight(
                weight_key,
                expected_bytes,
                w_bytes,
                w.storage.mmap_borrowed_ptr_len().is_some(),
            )
        {
            // Over the USM weight-cache budget (or alloc failed) — fall
            // through to CPU matvec, which reads the file-backed bytes
            // in place (no USM copy → no iGPU double-residency).
            return false;
        }
        // Upload the activation UNCONDITIONALLY. A `(ptr, len)`
        // skip-if-same-slab dedup used to live here (and in the
        // fused + batched twins); it saved an ~8 KB host→USM memcpy
        // when Q/K/V read the same `h_norm` row, but the key says
        // nothing about CONTENT — engine scratch lives at stable
        // addresses and is refilled every layer and every request,
        // so any same-pointer-new-content call sequence silently fed
        // the kernel stale activations. This exact class produced
        // "silent gibberish" at the H6 site once before, and the
        // 2026-09-07 parity harness proved every kernel bit-clean in
        // isolation while end-to-end GPU output was garbage — the
        // corruption lived HERE. The unconditional copy costs ~2 µs
        // on shared LPDDR; the bug class is not worth it.
        ctx.matvec_x_f32.as_mut().unwrap().as_mut_slice()[..k].copy_from_slice(x);
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        // Pick the weight pointer: preloaded USM if storage is
        // already SyclUsm; otherwise the cached-upload's pointer.
        let w_ptr = match preloaded_usm {
            Some(p) => p,
            None => ctx.packed_weight_cache[&weight_key].as_ptr(),
        };
        let x_ptr = ctx.matvec_x_f32.as_ref().unwrap().as_ptr();
        let out_ptr = ctx.matvec_out_f32.as_mut().unwrap().as_mut_ptr();
        let ok = if let Some(f) = block_fmt(w.dtype) {
            // SAFETY: all USM pointers on `stream`; sizes validated above; `BLOCK_WAIT`
            // waits before returning.
            unsafe {
                sk::block_mv_usm_raw(
                    &*stream_raw,
                    f.code(),
                    w_ptr,
                    std::ptr::null(),
                    x_ptr,
                    out_ptr,
                    std::ptr::null_mut(),
                    m as u32,
                    k as u32,
                    sycl_decode_mv_flags(f),
                )
            }
            .unwrap_or(false)
        } else {
            match kind {
                PackedMatvecKind::PTQ1_0 => unsafe {
                    let lws = tuned_lws_for(rustllama_tuner::KERNEL_PTQ1_0_PACKED_USM, m, k);
                    sk::matvec_ptq1_0_packed_f32_usm_raw(
                        &*stream_raw,
                        w_ptr,
                        x_ptr,
                        out_ptr,
                        m as u32,
                        k as u32,
                        lws,
                    )
                }
                .is_ok(),
                PackedMatvecKind::Q8_K => unsafe {
                    sk::matvec_q8_k_packed_f32_usm_raw(
                        &*stream_raw,
                        w_ptr,
                        x_ptr,
                        out_ptr,
                        m as u32,
                        k as u32,
                        0,
                    )
                }
                .is_ok(),
                PackedMatvecKind::PQ2_0 => unsafe {
                    sk::matvec_pq2_0_packed_f32_usm_raw(
                        &*stream_raw,
                        w_ptr,
                        x_ptr,
                        out_ptr,
                        m as u32,
                        k as u32,
                        0,
                    )
                }
                .is_ok(),
                PackedMatvecKind::Mxfp4 => unsafe {
                    sk::matvec_mxfp4_packed_f32_usm_raw(
                        &*stream_raw,
                        w_ptr,
                        x_ptr,
                        out_ptr,
                        m as u32,
                        k as u32,
                        0,
                    )
                }
                .is_ok(),
                PackedMatvecKind::Mxfp6 => unsafe {
                    sk::matvec_mxfp6_packed_f32_usm_raw(
                        &*stream_raw,
                        w_ptr,
                        x_ptr,
                        out_ptr,
                        m as u32,
                        k as u32,
                        0,
                    )
                }
                .is_ok(),
                PackedMatvecKind::Mxfp8 => unsafe {
                    sk::matvec_mxfp8_packed_f32_usm_raw(
                        &*stream_raw,
                        w_ptr,
                        x_ptr,
                        out_ptr,
                        m as u32,
                        k as u32,
                        0,
                    )
                }
                .is_ok(),
                // The block formats took the `if` above.
                _ => false,
            }
        };
        note_packed_kind_result(kind, ok);
        if !ok {
            log_matvec_skip_once("kernel call returned Err");
            return false;
        }
        // Read out back to host.
        let out_buf = ctx.matvec_out_f32.as_ref().unwrap();
        out.copy_from_slice(&out_buf.as_slice()[..m]);
        true
    })
}

/// Fused gate+up matvec on the native CUDA backend — the CUDA twin of
/// [`try_matvec_tensor_gate_up_fused_usm_f32`]. One launch computes both FFN
/// projections (reusing the parity-validated per-format row_dot, so bit-exact
/// to two separate matvecs). Universal gates only (placement / layer cutoff /
/// shape / tiny-matvec floor), mirroring the single-matvec CUDA arm; inert off
/// NVIDIA (`cuda_active` == false). A miss (incl. a dtype without a fused
/// kernel) returns false and the caller runs the two-matvec fallback.
pub fn try_matvec_tensor_gate_up_fused_cuda_f32(
    w_gate: &Tensor,
    w_up: &Tensor,
    x: &[f32],
    gate_out: &mut [f32],
    up_out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    if !moe_gate_up_fused_enabled(w_gate.dtype) || !cuda_active() {
        return false;
    }
    if weight_forced_to_cpu(&w_gate) || weight_forced_to_cpu(&w_up) {
        return false;
    }
    if current_layer_idx() >= n_gpu_layers() {
        return false;
    }
    if m == 0 || k == 0 || x.len() != k || gate_out.len() != m || up_out.len() != m {
        return false;
    }
    if w_gate.dtype != w_up.dtype {
        return false;
    }
    if !matvec_above_min_flops(4u64 * m as u64 * k as u64) {
        return false;
    }
    let Some(kind) = dtype_to_packed_kind(w_gate.dtype) else {
        return false;
    };
    // The GPU the plan puts this layer's weights on (the default device without a
    // plan); a non-CUDA assignment declines to the two-matvec dispatch.
    let device = match plan_cuda_device(&w_gate.name) {
        None => CUDA_DEFAULT_DEVICE,
        Some(Some(d)) => d,
        Some(None) => return false,
    };
    let g_bytes = as_bytes(w_gate);
    let u_bytes = as_bytes(w_up);
    try_matvec_gate_up_fused_cuda(
        device,
        kind,
        g_bytes.as_ptr() as usize,
        g_bytes,
        u_bytes.as_ptr() as usize,
        u_bytes,
        x,
        gate_out,
        up_out,
        m,
        k,
    )
}

/// Fused gate+up matvec on the native MLX (Apple Metal) backend — the MLX twin
/// of [`try_matvec_tensor_gate_up_fused_cuda_f32`]. Inert off Apple Silicon
/// (`mlx_active` == false). A miss returns false → two-matvec fallback.
pub fn try_matvec_tensor_gate_up_fused_mlx_f32(
    w_gate: &Tensor,
    w_up: &Tensor,
    x: &[f32],
    gate_out: &mut [f32],
    up_out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    if !moe_gate_up_fused_enabled(w_gate.dtype) || !mlx_active() {
        return false;
    }
    if weight_forced_to_cpu(&w_gate) || weight_forced_to_cpu(&w_up) {
        return false;
    }
    if current_layer_idx() >= n_gpu_layers() {
        return false;
    }
    if m == 0 || k == 0 || x.len() != k || gate_out.len() != m || up_out.len() != m {
        return false;
    }
    if w_gate.dtype != w_up.dtype {
        return false;
    }
    if !matvec_above_min_flops(4u64 * m as u64 * k as u64) {
        return false;
    }
    let Some(kind) = dtype_to_packed_kind(w_gate.dtype) else {
        return false;
    };
    let g_bytes = as_bytes(w_gate);
    let u_bytes = as_bytes(w_up);
    try_matvec_gate_up_fused_mlx(
        kind,
        g_bytes.as_ptr() as usize,
        g_bytes,
        u_bytes.as_ptr() as usize,
        u_bytes,
        x,
        gate_out,
        up_out,
        m,
        k,
    )
}

/// H4: Fused gate + up matvec — one USM dispatch computes both
/// `gate_out = gate_w @ x` and `up_out = up_w @ x` in a single
/// kernel that loads each `x[d]` once and accumulates into both
/// dot products. Saves half the activation-cache pressure plus one
/// kernel launch per FFN expert.
///
/// Returns `true` on successful GPU dispatch. Returns `false` when
/// the dtype isn't covered yet (caller falls back to two separate
/// `try_matvec_tensor_usm_f32` calls or the CPU path), the USM
/// context is unavailable, the layer is CPU-resident, or any
/// shape/alignment check fails.
///
/// Currently covers Q4_K and Q8_0; remaining packed dtypes are
/// handled by the dual-matvec fallback path until their fused
/// kernels land. Both weight tensors must share the same dtype and
/// the same `(m, k)` shape.
pub fn try_matvec_tensor_gate_up_fused_usm_f32(
    w_gate: &Tensor,
    w_up: &Tensor,
    x: &[f32],
    gate_out: &mut [f32],
    up_out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    if !moe_gate_up_fused_enabled(w_gate.dtype) {
        return false;
    }
    if !usm_attn_enabled() {
        return false;
    }
    // C-A fail-closed: never fuse on the OpenCL-fallback backend — the exact
    // 2026-09-06 token-soup incident backend. This is independent of the
    // verdict AND of the RUSTLLAMA_USM_ATTN force, so the fused path (the
    // incident path) can never run on the incident conditions.
    if !sycl_fused_backend_trustworthy() {
        return false;
    }
    if weight_forced_to_cpu(&w_gate) || weight_forced_to_cpu(&w_up) {
        return false;
    }
    // A promoted expert's gate+up are both `Storage::Device(Sycl)` — an explicit
    // per-tensor placement that overrides the layer cutoff (the SYCL tiered twin
    // of the single-row path). Both must be device-resident to fuse; otherwise
    // the cutoff still applies (preloaded dense SyclUsm is unchanged).
    let gate_sycl_dev = matches!(
        w_gate.storage.device_backend(),
        Some((rustllama_tensor::DeviceBackend::Sycl, _))
    );
    let up_sycl_dev = matches!(
        w_up.storage.device_backend(),
        Some((rustllama_tensor::DeviceBackend::Sycl, _))
    );
    if !gpu_active_for_current_layer() && !(gate_sycl_dev && up_sycl_dev) {
        return false;
    }
    if m == 0 || k == 0 || x.len() != k || gate_out.len() != m || up_out.len() != m {
        return false;
    }
    if w_gate.dtype != w_up.dtype {
        return false;
    }
    // FLOPs ≈ 2 ops × 2 * M * K (two FMAs per output × per weight).
    if !matvec_above_min_flops(4u64 * m as u64 * k as u64) {
        return false;
    }
    // Only dtypes with a fused kernel land here: every GGUF block format
    // (one generic launch for both matrices) and PTQ1_0. The rest return
    // false (caller dispatches via two `try_matvec_tensor_usm_f32`).
    let Some(kind) = packed_matvec_kind(w_gate.dtype, Some(false)) else {
        return false;
    };
    if packed_kind_disabled(kind) {
        return false;
    }
    if k % kind.k_alignment() != 0 {
        return false;
    }
    let g_bytes = as_bytes(w_gate);
    let u_bytes = as_bytes(w_up);
    let expected = m * kind.row_bytes(k);
    if g_bytes.len() < expected || u_bytes.len() < expected {
        return false;
    }
    // Resident USM pointer per weight: preloaded `SyclUsm`, or a promoted
    // `Device(Sycl)` expert (its `device_ptr` is a USM pointer). Either skips
    // the host→device cache upload.
    let g_preloaded: Option<*const u8> = w_gate.storage.sycl_usm_ptr().or_else(|| {
        if gate_sycl_dev {
            w_gate.storage.device_ptr()
        } else {
            None
        }
    });
    let u_preloaded: Option<*const u8> = w_up.storage.sycl_usm_ptr().or_else(|| {
        if up_sycl_dev {
            w_up.storage.device_ptr()
        } else {
            None
        }
    });
    let g_key = g_bytes.as_ptr() as usize;
    let u_key = u_bytes.as_ptr() as usize;
    // File-backed (GGUF mmap) weights are safe to discard after the USM
    // copy; heap/USM storage → None → left intact.
    let g_file_backed = w_gate.storage.mmap_borrowed_ptr_len().is_some();
    let u_file_backed = w_up.storage.mmap_borrowed_ptr_len().is_some();
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        if ensure_scratch_f32_grow(&ctx.stream, &mut ctx.matvec_x_f32, k).is_err() {
            return false;
        }
        if !ensure_scratch_f32(&ctx.stream, &mut ctx.matvec_out_f32, m) {
            return false;
        }
        if !ensure_scratch_f32(&ctx.stream, &mut ctx.matvec_out2_f32, m) {
            return false;
        }
        // Cache each weight pointer separately. The same gate
        // tensor is read on every token at this layer; same for up.
        for (key, bytes, preloaded, fb) in [
            (g_key, g_bytes, g_preloaded, g_file_backed),
            (u_key, u_bytes, u_preloaded, u_file_backed),
        ] {
            if preloaded.is_some() {
                continue;
            }
            // Over budget on either gate/up weight → CPU matvec for both.
            if !ctx.cache_packed_weight(key, expected, bytes, fb) {
                return false;
            }
        }
        // Unconditional activation upload — the (ptr, len) dedup that
        // lived here fed kernels stale activations; see the comment
        // in `try_matvec_tensor_usm_f32`.
        ctx.matvec_x_f32.as_mut().unwrap().as_mut_slice()[..k].copy_from_slice(x);
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let g_ptr = match g_preloaded {
            Some(p) => p,
            None => ctx.packed_weight_cache[&g_key].as_ptr(),
        };
        let u_ptr = match u_preloaded {
            Some(p) => p,
            None => ctx.packed_weight_cache[&u_key].as_ptr(),
        };
        let x_ptr = ctx.matvec_x_f32.as_ref().unwrap().as_ptr();
        let gate_ptr = ctx.matvec_out_f32.as_mut().unwrap().as_mut_ptr();
        let up_ptr = ctx.matvec_out2_f32.as_mut().unwrap().as_mut_ptr();
        let ok = if let Some(f) = block_fmt(w_gate.dtype) {
            // SAFETY: as the single-row call; gate and up are one format and shape.
            unsafe {
                sk::block_mv_usm_raw(
                    &*stream_raw,
                    f.code(),
                    g_ptr,
                    u_ptr,
                    x_ptr,
                    gate_ptr,
                    up_ptr,
                    m as u32,
                    k as u32,
                    sycl_decode_mv_flags(f),
                )
            }
            .unwrap_or(false)
        } else {
            match kind {
                // PTQ1_0 (Bonsai ternary) fused gate+up (its tuned LWS). Q8_K /
                // PQ2_0 have no fused kernel and fall to `_ => return false`
                // (the caller runs two separate matvecs).
                PackedMatvecKind::PTQ1_0 => unsafe {
                    let lws = tuned_lws_for(rustllama_tuner::KERNEL_PTQ1_0_PACKED_USM, m, k);
                    sk::matvec_ptq1_0_gate_up_fused_usm_raw(
                        &*stream_raw,
                        g_ptr,
                        u_ptr,
                        x_ptr,
                        gate_ptr,
                        up_ptr,
                        m as u32,
                        k as u32,
                        lws,
                    )
                }
                .is_ok(),
                _ => return false,
            }
        };
        note_packed_kind_result(kind, ok);
        if !ok {
            return false;
        }
        let g_buf = ctx.matvec_out_f32.as_ref().unwrap();
        let u_buf = ctx.matvec_out2_f32.as_ref().unwrap();
        gate_out.copy_from_slice(&g_buf.as_slice()[..m]);
        up_out.copy_from_slice(&u_buf.as_slice()[..m]);
        true
    })
}

/// H6: Fused output-projection matvec + residual-add + rmsnorm — one
/// GPU dispatch does `y_norm = rmsnorm(hidden + W·attn) * w_norm` and
/// writes the residual sum back into `hidden`. Replaces the
/// (`matvec_tensor_dispatch(W_o)` → `try_add_rmsnorm_usm_f32`) pair at
/// the post-attention norm site.
///
/// `attn` is the attention output (length `k` == d_q); `W` is the
/// output-projection weight (`[m × k]` packed, m == d_model); `hidden`
/// is the running residual stream (read + written); `w_norm` is the
/// ffn_norm scale; `y_norm` receives the normalized output (next
/// block's gate/up input).
///
/// P5b: gated by `fused_out_proj_norm_enabled()`, which is fail-closed OFF until
/// the composite `fused:out_proj_norm` verdict lands (P6); the old
/// `RUSTLLAMA_FUSED_OUT_PROJ_NORM` env gate was removed.
///
/// Implementation (post-bisect rewrite, 2026-05-29): chains two
/// proven kernels instead of a single fused one. The original
/// single-workgroup SLM-staged kernel
/// (`matvec_X_add_rmsnorm_usm`) produced gibberish on
/// qwen2.5-coder-1.5B Q4_K_M — its 1-workgroup topology was the only
/// meaningful divergence from the unfused matvec, and removing it
/// fixed the regression. The dispatcher now does:
///   1. Existing multi-workgroup `matvec_packed_X_f32_usm` (identical
///      kernel as the unfused path → bit-equal matvec result).
///   2. New `add_rmsnorm_f32_usm` (multi-workgroup, F32 precision —
///      skips the F32→F16→F32 round-trip that the legacy
///      `try_add_rmsnorm_usm_f32` requires).
/// One extra kernel launch vs. the legacy single-kernel design, but
/// the matvec topology is now proven-good and F32 throughout.
/// Returns `false` when the gate is off, the dtype has no kernel, the
/// layer is CPU-resident, or any shape check fails — caller falls
/// through to the legacy unfused matvec + F16 add_rmsnorm pair.
#[allow(clippy::too_many_arguments)]
pub fn try_matvec_out_proj_add_rmsnorm_usm_f32(
    w: &Tensor,
    attn: &[f32],
    hidden: &mut [f32],
    w_norm: &[f32],
    y_norm: &mut [f32],
    m: usize,
    k: usize,
    eps: f32,
) -> bool {
    if !fused_out_proj_norm_enabled() {
        return false;
    }
    if !usm_attn_enabled() {
        return false;
    }
    if weight_forced_to_cpu(&w) {
        return false;
    }
    if !gpu_active_for_current_layer() {
        return false;
    }
    if m == 0
        || k == 0
        || attn.len() != k
        || hidden.len() != m
        || w_norm.len() < m
        || y_norm.len() != m
    {
        return false;
    }
    // rmsnorm reduces over a single row of length m — the fused
    // kernel uses one workgroup, so very large m would overflow SLM.
    // Cap at 16K (64 KB SLM); above that, fall back to the unfused
    // path (the SLM-staged design doesn't apply).
    if m > 16384 {
        return false;
    }
    let Some(kind) = packed_matvec_kind(w.dtype, Some(false)) else {
        return false;
    };
    if packed_kind_disabled(kind) {
        return false;
    }
    if k % kind.k_alignment() != 0 {
        return false;
    }
    let w_bytes = as_bytes(w);
    let expected = m * kind.row_bytes(k);
    if w_bytes.len() < expected {
        return false;
    }
    let preloaded_usm: Option<*const u8> = w.storage.sycl_usm_ptr();
    let weight_key = w_bytes.as_ptr() as usize;
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        if ensure_scratch_f32_grow(&ctx.stream, &mut ctx.matvec_x_f32, k).is_err() {
            return false;
        }
        // Scratch layout for the chained (matvec → add_rmsnorm_f32):
        //   matvec_x_f32      ← attn input (K)
        //   matvec_out_f32    ← matvec output dot[m] == add_rmsnorm's `branch` (M)
        //   matvec_hidden_f32 ← residual stream `hidden`, in/out (M)
        //   matvec_wnorm_f32  ← rmsnorm scale w_norm (M)
        //   matvec_out2_f32   ← normalized output y_norm (M)
        if !ensure_scratch_f32(&ctx.stream, &mut ctx.matvec_out_f32, m)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.matvec_out2_f32, m)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.matvec_wnorm_f32, m)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.matvec_hidden_f32, m)
        {
            return false;
        }
        // Weight upload (cached on host-pointer key; preloaded USM
        // weights skip this).
        if preloaded_usm.is_none()
            && !ctx.cache_packed_weight(
                weight_key,
                expected,
                w_bytes,
                w.storage.mmap_borrowed_ptr_len().is_some(),
            )
        {
            return false;
        }
        // Upload attn input. This site always re-uploaded from day
        // one (its comment documented "silent gibberish" from the
        // (ptr, len) dedup); as of 2026-09-07 every path uploads
        // unconditionally — see `try_matvec_tensor_usm_f32`.
        ctx.matvec_x_f32.as_mut().unwrap().as_mut_slice()[..k].copy_from_slice(attn);
        // Upload hidden into its dedicated scratch and w_norm.
        ctx.matvec_hidden_f32.as_mut().unwrap().as_mut_slice()[..m].copy_from_slice(hidden);
        ctx.matvec_wnorm_f32.as_mut().unwrap().as_mut_slice()[..m].copy_from_slice(&w_norm[..m]);
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let w_ptr = match preloaded_usm {
            Some(p) => p,
            None => ctx.packed_weight_cache[&weight_key].as_ptr(),
        };
        let x_ptr = ctx.matvec_x_f32.as_ref().unwrap().as_ptr();
        let dot_ptr = ctx.matvec_out_f32.as_mut().unwrap().as_mut_ptr();
        let hidden_ptr = ctx.matvec_hidden_f32.as_mut().unwrap().as_mut_ptr();
        let wnorm_ptr = ctx.matvec_wnorm_f32.as_ref().unwrap().as_ptr();
        let y_ptr = ctx.matvec_out2_f32.as_mut().unwrap().as_mut_ptr();
        // Fused H6 path, Stage 1: run the packed matvec, writing `w · x`
        // into the dot buffer. Any kernel miss signals `false` so the
        // caller falls back to the unfused CPU/USM ladder.
        macro_rules! h6_matvec {
            ($f:path, $kc:expr) => {
                unsafe {
                    let lws = tuned_lws_for($kc, m, k);
                    $f(&*stream_raw, w_ptr, x_ptr, dot_ptr, m as u32, k as u32, lws)
                }
                .is_ok()
            };
        }
        let ok_matvec = if let Some(f) = block_fmt(w.dtype) {
            // SAFETY: as the single-row call, into the dot buffer.
            unsafe {
                sk::block_mv_usm_raw(
                    &*stream_raw,
                    f.code(),
                    w_ptr,
                    std::ptr::null(),
                    x_ptr,
                    dot_ptr,
                    std::ptr::null_mut(),
                    m as u32,
                    k as u32,
                    sycl_decode_mv_flags(f),
                )
            }
            .unwrap_or(false)
        } else {
            match kind {
                // PTQ1_0 stage-1 matvec — as the block formats' (packed
                // matvec into `dot`, then the SHARED stage-2
                // `add_rmsnorm_f32_usm` below). We deliberately route through
                // `matvec_ptq1_0_packed_f32_usm_raw`, NOT the single-kernel
                // `matvec_ptq1_0_add_rmsnorm_usm`: this function was rewritten
                // (2026-05-29) to chain two proven kernels precisely because
                // the 1-workgroup fused `matvec_X_add_rmsnorm_usm` topology
                // produced gibberish on Q4_K. The packed matvec keeps PTQ1_0
                // on that proven two-stage path.
                PackedMatvecKind::PTQ1_0 => h6_matvec!(
                    sk::matvec_ptq1_0_packed_f32_usm_raw,
                    rustllama_tuner::KERNEL_PTQ1_0_PACKED_USM
                ),
                // Q8_K / PQ2_0 have no H6 arm — signal miss so the caller
                // takes the unfused ladder.
                _ => return false,
            }
        };
        note_packed_kind_result(kind, ok_matvec);
        if !ok_matvec {
            return false;
        }
        // Stage 2: F32 add+rmsnorm — `hidden += dot`, then
        // `y_norm = rmsnorm(hidden) * w_norm`. Multi-workgroup,
        // one-row-per-work-item topology proven on the unfused path;
        // F32 precision (no F32→F16→F32 round-trip that the legacy
        // `try_add_rmsnorm_usm_f32` requires).
        let ok_norm = unsafe {
            sk::add_rmsnorm_f32_usm_raw(
                &*stream_raw,
                hidden_ptr,
                dot_ptr,
                wnorm_ptr,
                y_ptr,
                1,
                m as u32,
                eps,
            )
        }
        .is_ok();
        let _ = (preloaded_usm, weight_key);
        if !ok_norm {
            return false;
        }
        // Copy back: residual sum → hidden, normalized → y_norm.
        hidden.copy_from_slice(&ctx.matvec_hidden_f32.as_ref().unwrap().as_slice()[..m]);
        y_norm.copy_from_slice(&ctx.matvec_out2_f32.as_ref().unwrap().as_slice()[..m]);
        true
    })
}

/// Non-quantized analogue of [`try_matvec_tensor_usm_f32`] for F16
/// weights. The packed-matvec path matches only `Q*Raw` dtypes;
/// this path picks up `Dtype::F16` tensors and dispatches via the
/// generic `rsl_gemm_f16` kernel with `N=1`. Activation + output
/// scratch live in their own `matvec_f16_*` slots (separate from
/// the F32 scratch the quantized path uses) so the two helpers
/// don't fight over the same buffers.
///
/// Returns `false` on:
///   - USM opted out (`usm_attn_enabled() = false`)
///   - per-tensor CPU pinning via `placement.overrides`
///   - the layer's `n_gpu_layers` cutoff puts it on CPU
///   - shape mismatch (caller validates earlier; this is a guard)
///   - `w.dtype != Dtype::F16` (the only dtype this helper handles)
///   - kernel / alloc failure
///
/// On success: kernel-launch overhead dominates for tiny matvecs
/// on integrated GPUs (~50-200 µs on Iris Xe), so this is a real
/// win only for the larger projections (Q/K/V/O at d_model = 4096
/// and the LM head). The caller doesn't need to know that — falls
/// back cleanly to CPU when this returns `false`.
/// GPU embedding-table lookup for F16 tables. Mirrors the existing
/// [`try_matvec_f16_usm_f32`] pattern: caches the F16 table in USM
/// keyed by host pointer, gathers rows into a per-call USM output
/// scratch, then converts the F16 output back to host F32.
///
/// Skip + return `false` (caller falls back to CPU [`k::embed_lookup_tensor`]) when:
///   - USM isn't enabled / no SYCL device
///   - the table isn't F16 (Q-table embeddings still dequant on CPU)
///   - `gpu_active_for_current_layer()` is false (embedding sits at
///     layer 0 conceptually; we honor the `n_gpu_layers` cutoff)
///   - any shape check or alloc fails
///
/// `d` is the embedding dimension (one row per id). Output `out` is
/// laid out `[ids.len(), d]` row-major, matching the CPU path's
/// convention so the caller's downstream code is identical.
/// Upload a host byte slice into a fresh SYCL USM allocation on the
/// engine's thread-local stream, and return it wrapped in a
/// [`rustllama_tensor::Storage::SyclUsm`] variant. Used by the
/// load-time path to pre-resident large/hot weights on the GPU,
/// eliminating the upload-per-call cost in [`try_matvec_f16_usm_f32`]
/// and [`try_embedding_lookup_usm_f32`].
///
/// Returns `None` when:
///   - USM isn't enabled / no SYCL device is visible
///   - The host context isn't ready (engine startup hasn't bound a
///     stream yet on this thread)
///   - The USM allocation itself failed (out of memory, runtime error)
///
/// The closure that frees the allocation captures the stream as a
/// raw `usize` pointer. SAFETY: the caller MUST ensure the stream
/// outlives every [`rustllama_tensor::Storage::SyclUsm`] clone — in
/// practice this is automatic because the engine's `UsmAttnContext`
/// owns both, and the context's `Drop` runs the cache + stream
/// teardown in the right order.
pub fn upload_bytes_to_usm(bytes: &[u8]) -> Option<rustllama_tensor::Storage> {
    if !usm_attn_enabled() || bytes.is_empty() {
        return None;
    }
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return None;
        };
        let n = bytes.len();
        // Allocate USM on the engine's stream.
        let raw = sk::usm_alloc_shared_raw(&ctx.stream, n);
        if raw.is_null() {
            return None;
        }
        // Copy host bytes into the USM allocation. The pointer is
        // shared (CPU + GPU both see it), so this is just a memcpy
        // — no special staging buffer needed.
        // SAFETY: `raw` is a valid USM allocation of `n` bytes per
        // the SYCL runtime contract.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), raw as *mut u8, n);
        }
        // Capture the stream as an opaque `usize` so the closure is
        // `Send + Sync`. The closure runs on the last Arc drop —
        // typically thread-local context teardown, on the same
        // thread that owns the stream.
        let stream_addr = &*ctx.stream as *const sk::SyclStream as usize;
        let free_fn: Box<dyn FnOnce(*mut u8) + Send + Sync> = Box::new(move |p| {
            // SAFETY: `stream_addr` points to a `SyclStream` that
            // the engine's `UsmAttnContext` owns and that outlives
            // any `Storage::SyclUsm` allocation it produced. See
            // upload_bytes_to_usm doc comment for the lifetime
            // contract.
            unsafe {
                let stream_ref = &*(stream_addr as *const sk::SyclStream);
                sk::usm_free_raw(stream_ref, p as *mut std::ffi::c_void);
            }
        });
        // SAFETY: `raw` is non-null (checked above) and points to a
        // `n`-byte USM allocation; the closure frees exactly that.
        let storage =
            unsafe { rustllama_tensor::Storage::sycl_usm_from_raw(raw as *mut u8, n, free_fn) };
        Some(storage)
    })
}

/// Promote `bytes` into SYCL USM, returning a `Storage::Device` tagged `Sycl`
/// (the MoE tiered-expert SYCL producer). Allocation + free are identical to
/// [`upload_bytes_to_usm`]; the ONLY difference is the storage VARIANT —
/// `Device(Sycl)` instead of `SyclUsm`. That distinction matters: on a
/// unified-memory host the dense weights are *also* preloaded to `SyclUsm`, so
/// "is USM" can't tell a promoted expert from a preloaded dense weight. The
/// `Device(Sycl)` tag marks an EXPLICIT per-tensor promotion, which the SYCL
/// dispatch honors above the `n_gpu_layers` layer cutoff (like the CUDA tier).
/// USM-shared memory is CPU-coherent, so `cpu_readable = true` and `as_bytes`
/// stays valid. `None` unless the USM context is live (`usm_attn_enabled`).
pub fn upload_bytes_to_sycl_device(bytes: &[u8]) -> Option<rustllama_tensor::Storage> {
    if !usm_attn_enabled() || bytes.is_empty() {
        return None;
    }
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let ctx = slot.as_mut()?;
        let n = bytes.len();
        let raw = sk::usm_alloc_shared_raw(&ctx.stream, n);
        if raw.is_null() {
            return None;
        }
        // SAFETY: `raw` is a valid USM allocation of `n` bytes; USM shared is
        // CPU-coherent so a plain memcpy fills it.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), raw as *mut u8, n);
        }
        // Same stream-lifetime contract as `upload_bytes_to_usm`'s free closure.
        let stream_addr = &*ctx.stream as *const sk::SyclStream as usize;
        let free_fn: Box<dyn FnOnce(*mut u8) + Send + Sync> = Box::new(move |p| {
            // SAFETY: `stream_addr` points to the engine's `UsmAttnContext`
            // stream, which outlives any promotion it produced.
            unsafe {
                let stream_ref = &*(stream_addr as *const sk::SyclStream);
                sk::usm_free_raw(stream_ref, p as *mut std::ffi::c_void);
            }
        });
        // SAFETY: `raw` is non-null (checked) + a `n`-byte USM allocation; the
        // closure frees exactly it; USM shared is CPU-mappable (`cpu_readable`).
        let storage = unsafe {
            rustllama_tensor::Storage::device_from_raw(
                raw as *mut u8,
                n,
                rustllama_tensor::DeviceBackend::Sycl,
                0,
                true,
                free_fn,
            )
        };
        Some(storage)
    })
}

/// Promote `bytes` into CUDA **managed** memory, returning a `Storage::Device`
/// (backend Cuda). The CUDA analogue of [`upload_bytes_to_usm`] — managed memory
/// is CPU-mappable, so `as_bytes` stays valid while the GPU reads the raw
/// `device_ptr` (migrating on first access). Used by the MoE tiered-expert tier
/// to promote a hot expert into VRAM. `None` off-NVIDIA or on alloc failure.
/// The free closure captures just the device index (managed memory is
/// device-global, no stream to keep alive — simpler than the USM path).
pub fn upload_bytes_to_cuda_managed(bytes: &[u8]) -> Option<rustllama_tensor::Storage> {
    if !cuda_active() || bytes.is_empty() {
        return None;
    }
    let device = 0u32; // single active CUDA device (mirrors the dispatch)
    let n = bytes.len();
    let raw = ck::malloc_managed(device, n)?;
    // Managed memory is host-accessible — a plain memcpy (the pages start
    // host-resident).
    // SAFETY: `raw` is a live managed allocation of exactly `n` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), raw, n);
    }
    // Prefetch the just-filled pages onto the GPU so they are device-resident
    // before the first decode kernel, instead of fault-migrating CPU→GPU lazily
    // during generation (which otherwise stalls the SM — the promoted 30B
    // showed the framebuffer filling 6→14 GB *through* decode at ~30% SM). The
    // async migration runs on the NULL stream during the remaining load; the
    // promotion driver (`promote_experts_to_device`) calls `cuda_sync_device`
    // once at the end to drain them. Best-effort — ignored where unsupported.
    // SAFETY: `raw` is a live managed allocation of `n` bytes on `device`.
    unsafe {
        let _ = ck::prefetch_managed(device, raw, n);
    }
    let free_fn: Box<dyn FnOnce(*mut u8) + Send + Sync> =
        Box::new(move |p| unsafe { ck::free_managed(device, p) });
    // SAFETY: `raw` is non-null (checked) + a `n`-byte managed alloc on
    // `device`; the closure frees exactly it; managed memory is CPU-mappable.
    let storage = unsafe {
        rustllama_tensor::Storage::device_from_raw(
            raw,
            n,
            rustllama_tensor::DeviceBackend::Cuda,
            device,
            true,
            free_fn,
        )
    };
    Some(storage)
}

/// Promote `bytes` to the ACTIVE GPU backend's device memory — the generic
/// cross-backend producer the MoE tiered-expert tier routes promotions through.
/// Both backends return a backend-tagged `Storage::Device`: CUDA → managed
/// memory; SYCL → USM (`Device(Sycl)`, DISTINCT from the preloaded-dense
/// `SyclUsm` so the dispatch can honor it above the layer cutoff). `None` off
/// GPU. (MLX unified joins when its managed producer lands — write-blind.)
pub fn upload_bytes_to_device(bytes: &[u8]) -> Option<rustllama_tensor::Storage> {
    if cuda_active() {
        return upload_bytes_to_cuda_managed(bytes);
    }
    upload_bytes_to_sycl_device(bytes)
}

pub fn try_embedding_lookup_usm_f32(
    table: &Tensor,
    ids: &[i32],
    out: &mut [f32],
    d: usize,
) -> bool {
    use half::f16;

    if !usm_attn_enabled() {
        return false;
    }
    if table.dtype != Dtype::F16 {
        return false;
    }
    if weight_forced_to_cpu(&table) {
        return false;
    }
    if !gpu_active_for_current_layer() {
        return false;
    }
    if ids.is_empty() || d == 0 {
        return false;
    }
    let n_ids = ids.len();
    if out.len() != n_ids * d {
        log_matvec_skip_once("embedding_lookup: out shape mismatch");
        return false;
    }
    let table_bytes = as_bytes(table);
    // Table size in F16 entries = bytes / 2. The kernel takes `d`
    // (row stride) and relies on the caller having sized the table
    // to at least `max(ids)*d` rows — the GGUF token_embd tensor
    // shape `[vocab, d]` always satisfies this.
    if table_bytes.len() < d * 2 {
        log_matvec_skip_once("embedding_lookup: table too small");
        return false;
    }

    // Fast path: the table's storage is already SyclUsm (preloaded
    // via `LlamaModel::preload_weights_to_usm`). Skip the cache
    // lookup + host→device upload entirely — the kernel reads the
    // USM pointer directly. Falls through to the cached-upload path
    // when storage is the default `CpuOwned`.
    if let Some(usm_ptr) = table.storage.sycl_usm_ptr() {
        return USM_ATTN.with(|cell| {
            let mut slot = cell.borrow_mut();
            let Some(ctx) = slot.as_mut() else {
                return false;
            };
            if !ensure_scratch(&ctx.stream, &mut ctx.matvec_f16_out, n_ids * d) {
                log_matvec_skip_once("embedding_lookup: output scratch alloc failed");
                return false;
            }
            let stream_raw: *const sk::SyclStream = &*ctx.stream;
            let out_ptr = ctx.matvec_f16_out.as_mut().unwrap().as_mut_ptr();
            // SAFETY: usm_ptr is a USM allocation on this same
            // stream (the engine's preload path bound them together
            // through `upload_bytes_to_usm`).
            let ok = unsafe {
                sk::embedding_lookup_usm_raw(
                    &*stream_raw,
                    usm_ptr as *const u16,
                    ids.as_ptr(),
                    out_ptr,
                    n_ids as u32,
                    d as u32,
                )
            }
            .is_ok();
            if !ok {
                log_matvec_skip_once("embedding_lookup_usm_raw (preloaded) returned Err");
                return false;
            }
            let out_buf = ctx.matvec_f16_out.as_ref().expect("just used");
            let out_slice = &out_buf.as_slice()[..n_ids * d];
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = f16::from_bits(out_slice[i]).to_f32();
            }
            true
        });
    }

    // G4: USM-budget gate. Iris Xe iGPUs share host RAM; a Qwen2.5
    // 152K × 4K F16 token-embedding table is ~600 MB — ~7.5% of the
    // 8 GB iGPU budget before the model proper loads. The gate
    // `RUSTLLAMA_EMBED_GPU_MAX_MB` (default 1024) keeps the cache
    // off-GPU for big-vocab/big-d models that would otherwise eat
    // the budget on a one-time upload. Set `=0` to disable USM
    // upload entirely; fall back to the CPU embedding-lookup path.
    if !embed_cache_fits_budget(table_bytes.len()) {
        log_matvec_skip_once("embedding_lookup: table size exceeds RUSTLLAMA_EMBED_GPU_MAX_MB");
        return false;
    }

    let table_key = table_bytes.as_ptr() as usize;

    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        // Cache the F16 table in USM. The token-embedding tensor
        // never changes between forward passes within a model load,
        // so the upload happens once on the first call and every
        // subsequent lookup is a pure GPU gather.
        if !ctx.packed_weight_cache.contains_key(&table_key) {
            let Ok(buf) =
                sk::SyclSharedBuffer::<u8>::alloc(&ctx.stream, table_bytes.len())
            else {
                return false;
            };
            // SAFETY: same '_-to-'static transmute pattern as the
            // F16 matvec weight cache. Drop on UsmAttnContext clears
            // the cache before the stream drops.
            let mut buf = unsafe {
                std::mem::transmute::<
                    sk::SyclSharedBuffer<'_, u8>,
                    sk::SyclSharedBuffer<'static, u8>,
                >(buf)
            };
            buf.as_mut_slice().copy_from_slice(table_bytes);
            // Windows: VirtualLock the embedding table into RAM so the
            // OS can't page this fixed-size, every-token-hot USM region
            // to disk. Self-gated by RUSTLLAMA_LOCK_USM (+ _MB budget);
            // no-op when disabled.
            let pinned = buf.pin();
            // Embedding table stays in the SHARED tier: it's VirtualLock-
            // pinned (host-mapped) and gathered every token, so it must
            // remain host-addressable — the device tier is weight-only.
            ctx.packed_weight_cache
                .insert(table_key, PackedWeightBuf::Shared(buf));
            static FIRST_EMB_UPLOAD: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            FIRST_EMB_UPLOAD.get_or_init(|| {
                tracing::info!(
                    bytes = table_bytes.len(),
                    usm_pinned = pinned,
                    "first embedding-table USM upload — GPU lookup live{}",
                    if pinned {
                        " (VirtualLock'd into RAM)"
                    } else {
                        " (not pinned: RUSTLLAMA_LOCK_USM off / over budget)"
                    }
                );
            });
        }
        // Per-call output scratch sized to n_ids*d (F16).
        if !ensure_scratch(&ctx.stream, &mut ctx.matvec_f16_out, n_ids * d) {
            log_matvec_skip_once("embedding_lookup: output scratch alloc failed");
            return false;
        }
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let table_ptr = ctx.packed_weight_cache[&table_key].as_ptr() as *const u16;
        let out_ptr = ctx.matvec_f16_out.as_mut().unwrap().as_mut_ptr();
        // SAFETY: USM pointers on `stream`; shape validated; ctx
        // outlives the call.
        let ok = unsafe {
            sk::embedding_lookup_usm_raw(
                &*stream_raw,
                table_ptr,
                ids.as_ptr(),
                out_ptr,
                n_ids as u32,
                d as u32,
            )
        }
        .is_ok();
        if !ok {
            log_matvec_skip_once("embedding_lookup_usm_raw returned Err");
            return false;
        }
        // Convert USM F16 → host F32. Length = n_ids * d.
        let out_buf = ctx.matvec_f16_out.as_ref().expect("just used");
        let out_slice = &out_buf.as_slice()[..n_ids * d];
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = f16::from_bits(out_slice[i]).to_f32();
        }
        true
    })
}

/// G5: Size-based matvec dispatch gate. Returns `true` if the matvec
/// has enough FLOPs to justify the GPU launch overhead (Level Zero
/// dispatch + USM marshaling). Reads `RUSTLLAMA_MATVEC_MIN_FLOPS`
/// (default 0 = no gate, always try GPU). The plan calls for a
/// bench-driven default (~64K FLOPs likely); leaving 0 by default so
/// the gate has zero behavioral effect until a user benchmarks their
/// hardware. Sub-threshold matvecs return `false` and fall through
/// to the CPU SIMD path.
/// The GPU-vs-CPU matvec FLOP crossover, when no autotune winner is cached AND
/// `RUSTLLAMA_MATVEC_MIN_FLOPS` is unset. `0` = no threshold (every matvec is
/// GPU-eligible — the historical behavior), so a bare load stays byte-identical.
pub const MATVEC_MIN_FLOPS_DEFAULT: u64 = 0;

/// P16: the matvec GPU/CPU FLOP crossover is now a settable autotune axis
/// (`tune --matvec-min-flops`). The cell INITIALIZES from
/// `RUSTLLAMA_MATVEC_MIN_FLOPS` on first read (so a user-set env var wins on a
/// bare load), defaulting to [`MATVEC_MIN_FLOPS_DEFAULT`] (0). The sweep winner +
/// the serve/HTTP load (via `LoadOptions`) store the per-host value with
/// [`set_matvec_min_flops`]; env-overrides-win is resolved in
/// `LoadOptions::from_input`.
fn matvec_min_flops_cell() -> &'static std::sync::atomic::AtomicU64 {
    static MIN_FLOPS: std::sync::OnceLock<std::sync::atomic::AtomicU64> =
        std::sync::OnceLock::new();
    MIN_FLOPS.get_or_init(|| {
        std::sync::atomic::AtomicU64::new(
            std::env::var("RUSTLLAMA_MATVEC_MIN_FLOPS")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(MATVEC_MIN_FLOPS_DEFAULT),
        )
    })
}

/// Read the current matvec GPU/CPU FLOP crossover (for the autotune sweep's
/// save/restore around its candidate arms).
pub fn matvec_min_flops() -> u64 {
    matvec_min_flops_cell().load(std::sync::atomic::Ordering::Relaxed)
}

/// Store the autotuned matvec GPU/CPU FLOP crossover. `0` = no threshold (every
/// matvec is GPU-eligible); a positive value keeps a matvec below that FLOP
/// count on CPU. A process that never calls this keeps the env/default value, so
/// defaults stay byte-identical.
pub fn set_matvec_min_flops(min: u64) {
    matvec_min_flops_cell().store(min, std::sync::atomic::Ordering::Relaxed);
}

fn matvec_above_min_flops(flops: u64) -> bool {
    let min = matvec_min_flops();
    if min == 0 {
        return true;
    }
    flops >= min
}

/// G4: Embedding-cache USM-budget gate. Returns `true` if
/// `table_bytes` fits within `RUSTLLAMA_EMBED_GPU_MAX_MB` (default
/// 1024 MB), `false` otherwise. The cap exists because the
/// integrated iGPU's ~8 GB USM-shared budget is the same memory the
/// host CPU also needs — a 1 GB Llama-3 70B embedding table eats
/// 12.5% of the iGPU budget on a one-time upload, leaving less for
/// KV cache, scratch, and matvec workspace. Set `RUSTLLAMA_EMBED_GPU_MAX_MB=0`
/// to force the CPU embedding-lookup path entirely.
fn embed_cache_fits_budget(table_bytes_len: usize) -> bool {
    static MAX_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let cap = *MAX_MB.get_or_init(|| {
        std::env::var("RUSTLLAMA_EMBED_GPU_MAX_MB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1024)
    });
    if cap == 0 {
        return false;
    }
    let bytes_cap = cap.saturating_mul(1024 * 1024);
    (table_bytes_len as u64) <= bytes_cap
}

pub fn try_matvec_f16_usm_f32(w: &Tensor, x: &[f32], out: &mut [f32], m: usize, k: usize) -> bool {
    use half::f16;

    if !usm_attn_enabled() {
        return false;
    }
    if w.dtype != Dtype::F16 {
        return false;
    }
    if weight_forced_to_cpu(&w) {
        return false;
    }
    if !gpu_active_for_current_layer() {
        return false;
    }
    if m == 0 || k == 0 || x.len() != k || out.len() != m {
        log_matvec_skip_once("F16 matvec shape check failed");
        return false;
    }
    let w_bytes = as_bytes(w);
    let expected_bytes = m * k * 2; // F16 = 2 bytes per element.
    if w_bytes.len() < expected_bytes {
        log_matvec_skip_once("F16 w_bytes too small");
        return false;
    }
    // Fast path: preloaded `Storage::SyclUsm`. Same shape as the
    // packed-matvec fast path — skip the cache + upload entirely
    // when the weight is already on the GPU.
    let preloaded_usm: Option<*const u8> = w.storage.sycl_usm_ptr();
    let weight_key = w_bytes.as_ptr() as usize;
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            return false;
        };
        // Activation scratch: F16, sized to K. Reuses the
        // monotonically-growing `matvec_f16_x` slot.
        if !ensure_scratch(&ctx.stream, &mut ctx.matvec_f16_x, k) {
            log_matvec_skip_once("F16 activation scratch alloc failed");
            return false;
        }
        // Output scratch: F16, sized to M.
        if !ensure_scratch(&ctx.stream, &mut ctx.matvec_f16_out, m) {
            log_matvec_skip_once("F16 output scratch alloc failed");
            return false;
        }
        // Weight cache: reuse the packed_weight_cache (it's just
        // u8 bytes — F16 GGUF storage IS consecutive 2-byte values,
        // bit-identical to `half::f16` round-tripped through
        // `to_bits()`). The kernel pointer is cast to `*const u16`
        // at the call site. Preloaded SyclUsm weights skip this
        // branch entirely.
        if preloaded_usm.is_none()
            && !ctx.cache_packed_weight(
                weight_key,
                expected_bytes,
                w_bytes,
                w.storage.mmap_borrowed_ptr_len().is_some(),
            )
        {
            return false;
        }
        // Convert host F32 activation → USM F16. No dedup-by-ptr
        // (unlike the F32 packed path) — F32→F16 conversion is
        // ~K floats of arithmetic which is negligible against the
        // kernel launch.
        {
            let x_buf = ctx.matvec_f16_x.as_mut().expect("just allocated");
            // F3: SIMD F32 → F16-bits packing for the matvec activation
            // upload. Runs on every layer's matvec call (Q/K/V/W_o/up/
            // gate/down/lm_head); the cumulative saving across all layers
            // is significant on Iris Xe.
            let slice = x_buf.as_mut_slice();
            rustllama_kernels_cpu::f32_to_f16_bits(x, &mut slice[..x.len()]);
        }
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let w_ptr = match preloaded_usm {
            Some(p) => p as *const u16,
            None => ctx.packed_weight_cache[&weight_key].as_ptr() as *const u16,
        };
        let x_ptr = ctx.matvec_f16_x.as_ref().unwrap().as_ptr();
        let out_ptr = ctx.matvec_f16_out.as_mut().unwrap().as_mut_ptr();
        // gemm_f16: C[M,N] = A[M,K] @ B[K,N]. For matvec, N=1,
        // A=weights (lda=K), B=activation (ldb=N=1), C=output
        // (ldc=N=1). Kernel `.wait()`s before returning.
        // SAFETY: all USM pointers on `stream`; sizes validated
        // above; ctx outlives the call.
        let ok = unsafe {
            sk::gemm_f16_usm_raw(
                &*stream_raw,
                w_ptr,
                x_ptr,
                out_ptr,
                m as u32,
                1u32,
                k as u32,
                k as u32, // lda = K (row-major, stride between rows)
                1u32,     // ldb = N = 1
                1u32,     // ldc = N = 1
            )
        }
        .is_ok();
        if !ok {
            log_matvec_skip_once("F16 gemm kernel call returned Err");
            return false;
        }
        // Convert USM F16 output → host F32.
        let out_buf = ctx.matvec_f16_out.as_ref().expect("just used");
        let out_slice = out_buf.as_slice();
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = f16::from_bits(out_slice[i]).to_f32();
        }
        true
    })
}

/// Push the per-model prefill-GEMM verdicts into a CUDA cache, with the process-wide GEMM
/// overrides — the ONE selection every prefill path makes: the device-resident prefill
/// block and its captured graph, the MoE layer, the MoE staging, and the host-in /
/// host-out batched matvec every per-layer forward prefills through (all of which route
/// through the cache's one batched ladder).
fn sync_cuda_prefill_flags(g: &mut ck::CudaMatvecCache) {
    // The 64x128 fragment-direct Q8_0 tile and the Q4_K direct-vs-repack choice:
    // capture-safe overrides, resolved before any launch.
    ck::set_gemm_64x128(Some(gemm_q8_0_64x128_enabled()));
    ck::set_q4k_direct(Some(q4k_direct_enabled()));
    g.set_prefill_gemm(
        q8_0_w8a8_tc_enabled(),
        q8_0_gemm_f32_enabled(),
        q4k_w8a8_tc_enabled(),
        q4k_gemm_f32_enabled(),
    );
    g.set_prefill_q6k(q6_k_via_q8_0_tc_enabled());
    g.set_prefill_q5_0(q5_0_gemm_f32_enabled());
    g.set_prefill_q5_k(q5k_w8a8_tc_enabled());
    g.set_prefill_raw_w8a8(raw_w8a8_tc_enabled());
    g.set_prefill_moe_grouped(moe_grouped_enabled());
    g.set_prefill_moe_down_w8a8(moe_down_w8a8_enabled());
    g.set_prefill_moe_dev_sort(moe_dev_sort_enabled());
    ck::set_attn_wide_tc(Some(attn_wide_tc_enabled()));
    ck::set_attn_pvh(Some(attn_pvh_enabled()));
    ck::set_hyb_delta_chunk(Some(hyb_delta_chunk_enabled()));
    ck::set_hyb_delta_col(Some(hyb_delta_col_enabled()));
}

/// A per-layer forward's hold on the default CUDA device for one forward pass
/// (`gen_arch`'s device-resident path): the cache's lock, its prefill-GEMM verdicts
/// pushed, and the per-launch device sync off on this thread — the forward syncs once,
/// when it reads its logits. Weights are the cache's own uploads, keyed by host address
/// as the host dispatch keys them, so the two share one device copy.
pub(crate) struct CudaSeq {
    g: Option<(
        std::sync::MutexGuard<'static, ck::CudaMatvecCache>,
        ck::NoSyncScope,
    )>,
}

/// The default CUDA device's [`CudaSeq`], or `None` without one.
pub(crate) fn cuda_seq() -> Option<CudaSeq> {
    let mut s = CudaSeq { g: None };
    s.relock().then_some(s)
}

impl CudaSeq {
    fn relock(&mut self) -> bool {
        let Some(cache) = cuda_cache() else {
            return false;
        };
        let Ok(mut g) = cache.lock() else {
            return false;
        };
        sync_cuda_prefill_flags(&mut g);
        let ns = g.no_sync_scope();
        self.g = Some((g, ns));
        true
    }

    /// The locked cache (its stream orders every launch of the forward).
    pub(crate) fn cache(&mut self) -> &mut ck::CudaMatvecCache {
        &mut self.g.as_mut().expect("CudaSeq used while unlocked").0
    }

    /// Run `f` with the device released — a host step that dispatches through the cache
    /// itself (it would deadlock on the held lock) — after the stream drained, and the
    /// lock taken again after it. False if the device could not be taken back.
    pub(crate) fn unlocked<R>(&mut self, f: impl FnOnce() -> R) -> (R, bool) {
        if let Some((g, _)) = &self.g {
            g.dev_sync();
        }
        self.g = None;
        let r = f();
        let ok = self.relock();
        (r, ok)
    }
}

/// How a weight runs in the per-layer CUDA device forwards: a packed quant the cache has
/// kernels for, or a dense f32 / f16 / bf16 matrix (the unquantized tensors a quantized
/// GGUF keeps — Gemma 3n's AltUp / LAuReL projections, Gemma 4's per-layer projection).
#[derive(Clone, Copy, Debug)]
pub(crate) enum CudaW {
    Packed(PackedKind),
    Dense(ck::DenseKind),
}

/// `y[n][m] = W x[n][k]` on the device (`x` / `y` device rows of `g`'s stream): the
/// single-row matvec at `n == 1`, else the cache's batched ladder (the prefill GEMMs); a
/// dense weight through the cache's dense kernels. False where `w` is not a host tensor
/// the cache takes, or the launch missed.
pub(crate) fn cuda_mm(
    g: &mut ck::CudaMatvecCache,
    w: &Tensor,
    x: *const f32,
    y: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(kind) = cuda_dev_w(w) else {
        return false;
    };
    let b = w.storage.as_bytes();
    let key = b.as_ptr() as usize;
    let t = crate::dev_seq::prof::begin(g);
    // SAFETY: x / y are live device rows of the cache's stream (the caller's), sized
    // n * k / n * m; the weight bytes are the tensor's own host storage.
    let ok = unsafe {
        match kind {
            CudaW::Dense(d) => g.matvec_dense_dev_io(d, key, b, x, y, m, k, n),
            CudaW::Packed(p) if n == 1 => g.matvec_packed_dev_io(p, key, b, x, y, m, k),
            CudaW::Packed(p) => g.matvec_packed_batched_dev_io(p, key, b, x, y, m, k, n),
        }
    };
    crate::dev_seq::prof::end(g, t, || format!("mm {kind:?} {m}x{k}"));
    ok
}

/// One decode row through up to three matrices that read the same input `x` (q / k / v,
/// gate / up): ONE fused MMVQ launch where their formats have one, else a launch each.
pub(crate) fn cuda_mm_multi(
    g: &mut ck::CudaMatvecCache,
    mats: &[(&Tensor, *mut f32, usize)],
    x: *const f32,
    k: usize,
) -> bool {
    let mut v: Vec<(PackedKind, usize, &[u8], *mut f32, usize)> = Vec::with_capacity(mats.len());
    for &(w, y, m) in mats {
        match cuda_dev_w(w) {
            Some(CudaW::Packed(kind)) => {
                let b = w.storage.as_bytes();
                v.push((kind, b.as_ptr() as usize, b, y, m));
            }
            // A dense matrix among them: a launch each.
            Some(CudaW::Dense(_)) => {
                return mats.iter().all(|&(w, y, m)| cuda_mm(g, w, x, y, m, k, 1))
            }
            None => return false,
        }
    }
    let t = crate::dev_seq::prof::begin(g);
    // SAFETY: as `cuda_mm`, for each matrix.
    let ok = unsafe { g.matvec_packed_dev_io_multi(&v, x, k) };
    crate::dev_seq::prof::end(g, t, || {
        let ms: Vec<String> = v.iter().map(|m| format!("{:?} {}", m.0, m.4)).collect();
        format!("mm-multi [{}]x{k}", ms.join(", "))
    });
    ok
}

/// `n` rows of device `x` through several matrices that read it (q / k / v, DeltaNet's
/// qkv / z / alpha / beta, gate / up), each `(weight, out, rows)`: one decode row through
/// [`cuda_mm_multi`]; a batch, every matrix packed, through the cache's shared-input group
/// (`shared_input_dev_io`: one activation quantization, a grouped launch where the formats
/// have one — the prefill block's q / k / v routing); else a launch each.
pub(crate) fn cuda_mm_shared(
    g: &mut ck::CudaMatvecCache,
    mats: &[(&Tensor, *mut f32, usize)],
    x: *const f32,
    k: usize,
    n: usize,
) -> bool {
    if n == 1 {
        return cuda_mm_multi(g, mats, x, k);
    }
    let mut v: Vec<((PackedKind, usize, &[u8]), *mut f32, usize)> = Vec::with_capacity(mats.len());
    for &(w, y, m) in mats {
        match cuda_dev_w(w) {
            Some(CudaW::Packed(kind)) => {
                let b = w.storage.as_bytes();
                v.push(((kind, b.as_ptr() as usize, b), y, m));
            }
            Some(CudaW::Dense(_)) => {
                return mats.iter().all(|&(w, y, m)| cuda_mm(g, w, x, y, m, k, n))
            }
            None => return false,
        }
    }
    let t = crate::dev_seq::prof::begin(g);
    // SAFETY: as `cuda_mm`, for each matrix.
    let ok = unsafe { g.shared_input_dev_io(&v, x, k, n) };
    crate::dev_seq::prof::end(g, t, || {
        let ms: Vec<String> = v.iter().map(|m| format!("{:?} {}", m.0 .0, m.2)).collect();
        format!("mm-shared [{}]x{k}", ms.join(", "))
    });
    ok
}

/// A gated FFN on the device: `out = W_down (act(W_gate x) * (W_up x))` over `n` rows of
/// `x` (`[n, d]`), `act` SiLU or, with `gelu`, gelu_tanh (GeGLU: Gemma); `up` (`[n, ff]`)
/// left holding the product and `gt` (`[n, ff]`) scratch. A batch of packed matrices runs
/// as the prefill block's FFN (`swiglu_ffn_dev_io`: gate / up as one launch storing the
/// product where the formats have one, the down projection under the same activation
/// quantization); a decode row as the fused gate / up matvec, the product, and the down
/// matvec.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cuda_swiglu_ffn(
    g: &mut ck::CudaMatvecCache,
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
    x: *const f32,
    gt: *mut f32,
    act: *mut f32,
    out: *mut f32,
    ff: usize,
    d: usize,
    n: usize,
    gelu: bool,
) -> bool {
    fn packed(w: &Tensor) -> Option<(PackedKind, usize, &[u8])> {
        match cuda_dev_w(w) {
            Some(CudaW::Packed(kind)) => {
                let b = w.storage.as_bytes();
                Some((kind, b.as_ptr() as usize, b))
            }
            _ => None,
        }
    }
    if n > 1 {
        if let (Some(wg), Some(wu), Some(wd)) = (packed(gate), packed(up), packed(down)) {
            let t = crate::dev_seq::prof::begin(g);
            // SAFETY: x / gt / act / out are live device rows of the cache's stream, sized
            // as documented; the weight bytes are the tensors' own host storage.
            let ok = unsafe { g.swiglu_ffn_dev_io(wg, wu, wd, x, gt, act, out, ff, d, n, gelu) };
            crate::dev_seq::prof::end(g, t, || {
                let a = if gelu { "geglu" } else { "swiglu" };
                format!("{a} ffn [{:?} {:?} {:?}] {ff}x{d}", wg.0, wu.0, wd.0)
            });
            return ok;
        }
    }
    cuda_mm_shared(g, &[(gate, gt, ff), (up, act, ff)], x, d, n)
        // SAFETY: gt / act are this call's device rows, n * ff each.
        && if gelu {
            unsafe { ck::gelu_mul_f32(g.stream(), gt, act, act, n * ff) }.is_ok()
        } else {
            unsafe { ck::silu_mul_f32(g.stream(), gt, act, act, n * ff) }.is_ok()
        }
        && cuda_mm(g, down, act, out, d, ff, n)
}

/// Whether `w` can run through [`cuda_mm`], and how: a packed quant the CUDA cache has a
/// kernel for, or a dense f32 / f16 / bf16 matrix, in host-addressable storage (the cache
/// uploads it once).
pub(crate) fn cuda_dev_w(w: &Tensor) -> Option<CudaW> {
    use rustllama_tensor::Storage;
    match &w.storage {
        Storage::CpuOwned(_) | Storage::CpuOwnedSlice { .. } | Storage::MmapBorrowed { .. } => {
            match w.dtype {
                Dtype::F32 => Some(CudaW::Dense(ck::DenseKind::F32)),
                Dtype::F16 => Some(CudaW::Dense(ck::DenseKind::F16)),
                // Bf16Raw: BF16's bytes kept as stored (Gemma 4's per-layer projection).
                Dtype::Bf16 | Dtype::Bf16Raw => Some(CudaW::Dense(ck::DenseKind::Bf16)),
                d => dtype_to_packed_kind(d).map(CudaW::Packed),
            }
        }
        _ => None,
    }
}

/// Whether `w`, `k` columns wide, runs through [`cuda_mm`]: a packed quant whose blocks
/// tile `k`, or a dense matrix with `k` a multiple of 8.
pub(crate) fn cuda_dev_fits(w: &Tensor, k: usize) -> bool {
    match cuda_dev_w(w) {
        Some(CudaW::Packed(p)) => k % p.k_alignment() == 0,
        Some(CudaW::Dense(_)) => k % 8 == 0,
        None => false,
    }
}

/// The attention kernels a device-resident per-layer forward needs on CUDA passed their
/// verdicts: the f16 tensor-core prefill and the f16 K/V decode.
pub(crate) fn cuda_seq_attn_verdicts() -> bool {
    prefill_flash_tc_enabled() && kernel_verdict(rustllama_tuner::VERDICT_ATTN_KV_MIRROR_F16)
}

/// [`cuda_seq_attn_verdicts`] for the generic per-layer forward
/// (`RUSTLLAMA_GEN_DEVICE=0|1` overrides).
pub(crate) fn cuda_seq_attn_ok() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_override("RUSTLLAMA_GEN_DEVICE").unwrap_or_else(cuda_seq_attn_verdicts))
}

/// The CUDA batched (prefill) path on `device`: the cache's one batched routing
/// (`CudaMatvecCache::matvec_packed_batched` — the verdict-gated prefill GEMMs for the
/// weight's kind, then the re-streaming batched matvec) with this model's prefill-GEMM
/// verdicts pushed first. The default device and a multi-GPU plan's other devices run
/// the same routing, so a pipeline stage on GPU 1 gets the same prefill GEMMs as GPU 0,
/// and a per-layer forward (`gen_arch` and kin) the same as the device-resident block.
#[allow(clippy::too_many_arguments)]
fn cuda_batched_ladder(
    device: u32,
    ck_kind: PackedKind,
    wb: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(cache) = cuda_cache_for(device) else {
        return false;
    };
    let Ok(mut guard) = cache.lock() else {
        return false;
    };
    sync_cuda_prefill_flags(&mut guard);
    guard.matvec_packed_batched(ck_kind, wb.as_ptr() as usize, wb, x, out, m, k, n)
}

/// Batched analogue of [`try_matvec_tensor_usm_f32`] — computes
/// `out[n, m] = sum_k W[m, k] * x[n, k]` for `n in 0..N`, `m in
/// 0..M` in a single kernel launch. Inputs are contiguous row-major:
///   - `x`:   `[N, K]` f32  → `x[n*K + k]`
///   - `out`: `[N, M]` f32  → `out[n*M + m]`
///
/// Used by the engine's `forward_prefill_batched_*` paths to replace
/// the per-token loop of `try_matvec_tensor_usm_f32(...)` calls. The
/// win over N single-row launches is amortizing per-launch overhead
/// (≈50-200 µs on Iris Xe) across all N tokens — for a 7B model with
/// ~6 projections × 28 layers × N=64 tokens that's >10000 launches
/// collapsed to ≈160.
///
/// Returns `false` if USM is opted out, if the weight dtype isn't a
/// supported packed-quant format, on shape mismatch, or on any
/// internal alloc / kernel failure — the caller falls back to the
/// per-row loop for this projection (CPU or single-row USM
/// depending on what the per-row path itself chooses).
///
/// Shares `packed_weight_cache` + `matvec_x_f32` + `matvec_out_f32`
/// with the single-row hook: the scratch buffers grow monotonically
/// to `max(N*K, K)` and `max(N*M, M)` so prefill and decode reuse
/// the same allocations without re-alloc churn.
pub fn try_matvec_tensor_batched_usm_f32(
    w: &Tensor,
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    // Phase 4 cross-GPU routing (batched twin — see the single-row hook).
    // INERT unless a heat plan is installed; only a NON-default CUDA device is
    // handled here, and a routed miss falls through.
    if multi_gpu_plan_active() {
        if let Some(plan) = multi_gpu_plan() {
            if let Some(t) = plan.device_for(&w.name, current_layer_idx()) {
                if t.backend == GpuBackend::Cuda
                    && t.device_index != CUDA_DEFAULT_DEVICE
                    && m != 0
                    && k != 0
                    && n != 0
                    && x.len() == n * k
                    && out.len() == n * m
                    && matvec_above_min_flops(2u64 * n as u64 * m as u64 * k as u64)
                {
                    if let Some(ck_kind) = dtype_to_packed_kind(w.dtype) {
                        if cuda_batched_ladder(
                            t.device_index,
                            ck_kind,
                            as_bytes(w),
                            x,
                            out,
                            m,
                            k,
                            n,
                        ) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    // MoE-aware placement (batched twin): a NON-promoted expert view runs on
    // CPU when the tier is active; promoted experts fall through to the
    // device-resident prefill path below.
    if expert_forced_cpu(w) {
        return false;
    }
    // MoE tiered-expert device-resident fast path (Phase 2, batched/prefill twin
    // of the single-row hook) — lifted ABOVE the layer cutoff AND the TC/GEMM
    // gates. A promoted expert (`Storage::Device` tagged Cuda) runs prefill
    // GPU-resident regardless of its layer placement, consistent with its decode
    // path. Q4_K gets its FULL prefill ladder device-resident — lossy int8
    // W8A8-TC GEMM, then bit-exact f32 weight-reuse GEMM — the same order the
    // uploading arm uses. The TC formats (NVFP4/MXFP4 FP4-TC, MXFP8 Hopper
    // wgmma / Blackwell block-scaled, MXFP6) then get their device-resident TC
    // GEMMs next, again mirroring the uploading dispatch's gates + order; any
    // remaining format falls to the device-resident batched matvec. So a
    // promoted expert of ANY format is never slower than a non-promoted one on
    // a GPU-placed layer — the batched tradeoff is closed. All skip the
    // re-upload AND the `as_bytes` host migration of managed pages. Honors an
    // explicit CPU pin + shape/flops floor. Inert (byte-identical) until
    // something promotes experts — on non-CUDA / non-promoted runs the device
    // tag is never Cuda; the TC GEMMs stay verdict-gated (fail-closed).
    if !weight_forced_to_cpu(&w)
        && m != 0
        && k != 0
        && n != 0
        && x.len() == n * k
        && out.len() == n * m
        && matvec_above_min_flops(2u64 * n as u64 * m as u64 * k as u64)
    {
        if let Some((rustllama_tensor::DeviceBackend::Cuda, _dev)) = w.storage.device_backend() {
            if let Some(dptr) = w.storage.device_ptr() {
                if let Some(ck_kind) = dtype_to_packed_kind(w.dtype) {
                    let w_nbytes = w.storage.len_bytes();
                    let dptr = dptr as *const core::ffi::c_void;
                    // Tensor-core prefill GEMMs for the TC formats, same gates +
                    // order as the uploading arm — so a promoted NVFP4/MXFP4/
                    // MXFP8/MXFP6 expert on a GPU-placed layer keeps its TC GEMM
                    // (closes the last batched tradeoff). All verdict-gated
                    // (fail-closed) + batch-gated (n>=16); a miss falls through
                    // to the cache's batched routing below. SAFETY (each call): the
                    // Device(Cuda) allocation backing `w` outlives this call;
                    // `len_bytes()` is its true length.
                    if n >= 16 {
                        if let Some(tc_kind) = dtype_to_fp4_tc_kind(w.dtype) {
                            if fp4_tc_enabled()
                                && k % 64 == 0
                                && unsafe {
                                    try_gemm_fp4_tc_batched_dev_resident(
                                        tc_kind, dptr, w_nbytes, x, out, m, k, n,
                                    )
                                }
                            {
                                return true;
                            }
                        }
                        if matches!(w.dtype, Dtype::Mxfp8Raw) && k % 32 == 0 {
                            // Hopper wgmma first, then Blackwell block-scaled —
                            // mutually exclusive by device, mirroring dispatch.
                            if hopper_tc_enabled()
                                && unsafe {
                                    try_gemm_fp8_wgmma_batched_dev_resident(
                                        dptr, w_nbytes, x, out, m, k, n,
                                    )
                                }
                            {
                                return true;
                            }
                            if mxfp8_tc_enabled()
                                && unsafe {
                                    try_gemm_mxfp8_tc_batched_dev_resident(
                                        dptr, w_nbytes, x, out, m, k, n,
                                    )
                                }
                            {
                                return true;
                            }
                        }
                        if matches!(w.dtype, Dtype::Mxfp6Raw)
                            && k % 32 == 0
                            && mxfp6_tc_enabled()
                            && unsafe {
                                try_gemm_mxfp6_tc_batched_dev_resident(
                                    dptr, w_nbytes, x, out, m, k, n,
                                )
                            }
                        {
                            return true;
                        }
                    }
                    // The cache's batched routing — the prefill GEMMs for the weight's kind
                    // (Q4_K / Q5_K / Q5_0 / Q8_0 f32 / the raw-block int8 formats; not the
                    // two that keep a repacked copy), then the batched matvec — so a
                    // promoted expert gets the same prefill a non-promoted one would, minus
                    // the re-upload. SAFETY: as the TC GEMMs above.
                    if unsafe {
                        try_matvec_packed_cuda_batched_dev_resident(
                            ck_kind, dptr, w_nbytes, x, out, m, k, n,
                        )
                    } {
                        return true;
                    }
                }
            }
        }
    }
    // Blackwell SM12x FP4 tensor-core GEMM (W4A4) — tried BEFORE the scalar
    // CUDA packed path. OPT-IN and inert unless RUSTLLAMA_FP4_TC=1 on a real
    // SM12x Blackwell TC build (`fp4_tc_enabled()` folds both). Only for the
    // prefill-size batches that amortize the tensor core (n >= 16) with
    // K % 64 == 0; decode-size N and other K stay on the scalar GEMV. A TC
    // miss (returns false) falls straight through to the scalar block below —
    // byte-identical behavior on every non-opted-in / non-Blackwell host.
    if fp4_tc_enabled()
        && !weight_forced_to_cpu(&w)
        && current_layer_idx() < n_gpu_layers()
        && m != 0
        && k != 0
        && n >= 16
        && (k % 64 == 0)
        && x.len() == n * k
        && out.len() == n * m
    {
        if let Some(tc_kind) = dtype_to_fp4_tc_kind(w.dtype) {
            let wb = as_bytes(w);
            if try_gemm_fp4_tc_batched(tc_kind, wb.as_ptr() as usize, wb, x, out, m, k, n) {
                return true;
            }
        }
    }
    // Hopper SM90a FP8 wgmma tensor-core GEMM (W8A8) for MXFP8 weights — the
    // Hopper twin of the Blackwell FP4 TC block above, same prefill-batch gate
    // (n >= 16, K % 32 == 0 for the wgmma k-dim), tried BEFORE the scalar CUDA
    // packed path. OPT-IN + inert unless RUSTLLAMA_FP8_WGMMA=1 on a real sm_90
    // Hopper TC build (`hopper_tc_enabled()` folds both). A miss falls straight
    // through to the scalar block below — byte-identical on every other host.
    if hopper_tc_enabled()
        && !weight_forced_to_cpu(&w)
        && current_layer_idx() < n_gpu_layers()
        && m != 0
        && k != 0
        && n >= 16
        && (k % 32 == 0)
        && x.len() == n * k
        && out.len() == n * m
        && matches!(w.dtype, Dtype::Mxfp8Raw)
    {
        let wb = as_bytes(w);
        if try_gemm_fp8_wgmma_batched(wb.as_ptr() as usize, wb, x, out, m, k, n) {
            return true;
        }
    }
    // Blackwell SM12x MXFP8 / MXFP6 block-scaled tensor-core GEMM (W8A8 / W6A6)
    // — the 8-/6-bit siblings of the FP4 TC block above, over the same sm_120
    // block-scaled MMA. Their kernels (gemm_mxfp8_tc / gemm_mxfp6_tc) passed the
    // SAME on-device `--validate-kernels` probe as the FP4/Q4_K TC paths, so they
    // auto-enable per their verdicts (fail-closed) — closing the gap where an
    // MXFP8/MXFP6 WEIGHT on Blackwell silently stayed on the scalar packed matvec
    // even though its TC kernel was validated. DISTINCT from the Hopper block
    // above (sm_90 `wgmma`, gated off on Blackwell): an MXFP8 weight lands here on
    // Blackwell and there on Hopper. Same prefill-batch gate (n >= 16, K % 32 ==
    // 0 for the 32-elem microscale blocks). A miss falls through to the scalar
    // packed path below — byte-identical on every non-Blackwell host.
    if (mxfp8_tc_enabled() || mxfp6_tc_enabled())
        && !weight_forced_to_cpu(&w)
        && current_layer_idx() < n_gpu_layers()
        && m != 0
        && k != 0
        && n >= 16
        && (k % 32 == 0)
        && x.len() == n * k
        && out.len() == n * m
    {
        let wb = as_bytes(w);
        match w.dtype {
            Dtype::Mxfp8Raw if mxfp8_tc_enabled() => {
                if try_gemm_mxfp8_tc_batched(wb.as_ptr() as usize, wb, x, out, m, k, n) {
                    return true;
                }
            }
            Dtype::Mxfp6Raw if mxfp6_tc_enabled() => {
                if try_gemm_mxfp6_tc_batched(wb.as_ptr() as usize, wb, x, out, m, k, n) {
                    return true;
                }
            }
            _ => {}
        }
    }
    // Intel XMX/DPAS bf16 tensor-core GEMM — the SYCL twin of the CUDA TC gates
    // above. Dequantizes W→f32 and runs a joint_matrix GEMM for prefill-size
    // batches (n >= 16 amortizes the dequant + tensor core); the kernel
    // zero-pads M/N/K tails so no dim alignment is needed. OPT-IN + inert
    // unless RUSTLLAMA_SYCL_XMX=1 on an XMX-capable Arc/PVC device (probed
    // per-stream inside try_gemm_xmx_batched). A miss falls straight through to
    // the scalar SYCL/CPU ladder — byte-identical on Iris Xe / non-opted-in
    // hosts. CUDA-first doctrine preserved: the CUDA gates above win when a
    // CUDA GPU is also present (XMX only engages on a SYCL-active host).
    if xmx_enabled()
        && !weight_forced_to_cpu(&w)
        && current_layer_idx() < n_gpu_layers()
        && m != 0
        && k != 0
        && n >= 16
        && x.len() == n * k
        && out.len() == n * m
    {
        if try_gemm_xmx_batched(w, x, out, m, k, n) {
            return true;
        }
    }
    // Intel NPU compute offload (Phase 5): a batched f32 GEMM on the NPU via
    // OpenVINO. `npu_offload_enabled()` now requires the MEASURED perf verdict
    // (`npu:faster_than_gpu`) on top of correctness, so it fires only where the
    // NPU actually beats the GPU/CPU at this GEMM — no hardcoded CUDA-first gate.
    // The probe-suppress short-circuits during `npu_perf_probe` so it can time
    // the non-NPU path. Verdict-gated + fail-closed → INERT (byte-identical)
    // until `tune --validate-kernels` passes BOTH verdicts on real NPU hardware.
    if npu_offload_enabled()
        && !NPU_PROBE_SUPPRESS.load(std::sync::atomic::Ordering::Relaxed)
        && !weight_forced_to_cpu(&w)
    {
        if try_npu_gemm_f32(w, x, out, m, k, n) {
            return true;
        }
    }
    // AMD Ryzen AI NPU compute offload (Phase 5, whole-graph via ONNX Runtime +
    // VitisAI). Same measured-verdict + probe-suppress gating as the Intel path;
    // mutually exclusive in practice (a host has one NPU vendor). Fail-closed →
    // INERT until `tune --validate-kernels` passes both AMD verdicts on HW.
    if amd_npu_offload_enabled()
        && !NPU_PROBE_SUPPRESS.load(std::sync::atomic::Ordering::Relaxed)
        && !weight_forced_to_cpu(&w)
    {
        if try_amd_npu_gemm_f32(w, x, out, m, k, n) {
            return true;
        }
    }
    // Native CUDA backend FIRST (batched twin — see the single-row
    // hook). Universal gates only; inert on non-NVIDIA hosts.
    if cuda_active()
        && !weight_forced_to_cpu(&w)
        && current_layer_idx() < n_gpu_layers()
        && m != 0
        && k != 0
        && n != 0
        && x.len() == n * k
        && out.len() == n * m
        && matvec_above_min_flops(2u64 * n as u64 * m as u64 * k as u64)
        && !plan_routes_off_default(&w.name)
    {
        if let Some(ck_kind) = dtype_to_packed_kind(w.dtype) {
            if cuda_batched_ladder(CUDA_DEFAULT_DEVICE, ck_kind, as_bytes(w), x, out, m, k, n) {
                return true;
            }
        }
    }
    // Native MLX (Apple Metal) backend — batched twin of the single-row
    // hook. Universal gates only; inert off Apple Silicon.
    if mlx_active()
        && !weight_forced_to_cpu(&w)
        && current_layer_idx() < n_gpu_layers()
        && m != 0
        && k != 0
        && n != 0
        && x.len() == n * k
        && out.len() == n * m
        && matvec_above_min_flops(2u64 * n as u64 * m as u64 * k as u64)
    {
        if let Some(mk_kind) = dtype_to_packed_kind(w.dtype) {
            let wb = as_bytes(w);
            if try_matvec_packed_mlx_batched(mk_kind, wb.as_ptr() as usize, wb, x, out, m, k, n) {
                return true;
            }
        }
    }
    if !usm_attn_enabled() {
        log_matvec_batched_skip_once("usm_attn_enabled = false");
        return false;
    }
    if weight_forced_to_cpu(&w) {
        // Per-tensor override (same as the single-row variant).
        return false;
    }
    // A promoted `Device(Sycl)` expert overrides the layer cutoff (SYCL tiered
    // twin of the single-row/prefill path); preloaded dense SyclUsm still
    // respects it.
    let sycl_dev_resident = matches!(
        w.storage.device_backend(),
        Some((rustllama_tensor::DeviceBackend::Sycl, _))
    );
    if !gpu_active_for_current_layer() && !sycl_dev_resident {
        // Same placement-cutoff path as the single-row variant —
        // CPU-resident layer falls through to the CPU batched
        // matvec.
        return false;
    }
    if m == 0 || k == 0 || n == 0 || x.len() != n * k || out.len() != n * m {
        log_matvec_batched_skip_once("shape check failed");
        return false;
    }
    // G5: size-based gate. Batched FLOPs ≈ 2 * N * M * K.
    if !matvec_above_min_flops(2u64 * n as u64 * m as u64 * k as u64) {
        return false;
    }
    let Some(kind) = packed_matvec_kind(w.dtype, Some(true)) else {
        log_unmatched_dtype(w.dtype);
        return false;
    };
    if packed_kind_disabled(kind) {
        return false;
    }
    if k % kind.k_alignment() != 0 {
        log_matvec_batched_skip_once("K alignment check failed");
        return false;
    }
    let w_bytes = as_bytes(w);
    let expected_bytes = m * kind.row_bytes(k);
    if w_bytes.len() < expected_bytes {
        log_matvec_batched_skip_once("w_bytes too small");
        return false;
    }
    // Same SyclUsm fast-path as the single-row hook. Preloaded
    // weights skip the per-call cache lookup + upload — the kernel
    // reads the USM pointer directly. A promoted `Device(Sycl)` expert's
    // `device_ptr` is a USM pointer too, so it takes the same fast path.
    let preloaded_usm: Option<*const u8> = w.storage.sycl_usm_ptr().or_else(|| {
        if sycl_dev_resident {
            w.storage.device_ptr()
        } else {
            None
        }
    });
    let weight_key = w_bytes.as_ptr() as usize;
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            log_matvec_batched_skip_once("USM_ATTN slot is None (prepare_usm_context failed)");
            return false;
        };
        // Activation + output scratch sized to N*K and N*M. Grows
        // monotonically; subsequent smaller calls (single-row decode)
        // reuse without realloc.
        if ensure_scratch_f32_grow(&ctx.stream, &mut ctx.matvec_x_f32, n * k).is_err() {
            log_matvec_batched_skip_once("ensure_scratch_f32 (x) failed");
            return false;
        }
        if !ensure_scratch_f32(&ctx.stream, &mut ctx.matvec_out_f32, n * m) {
            log_matvec_batched_skip_once("ensure_scratch_f32 (out) failed");
            return false;
        }
        // Weight: cached USM upload keyed on host pointer — same
        // cache as the single-row hook, so the second prefill in a
        // session (or any later decode) reuses the same USM weight.
        // Preloaded SyclUsm weights skip this branch entirely.
        if preloaded_usm.is_none()
            && !ctx.cache_packed_weight(
                weight_key,
                expected_bytes,
                w_bytes,
                w.storage.mmap_borrowed_ptr_len().is_some(),
            )
        {
            return false;
        }
        // Unconditional [N, K] activation upload — the (ptr, len)
        // dedup that lived here fed kernels stale activations; see
        // the comment in `try_matvec_tensor_usm_f32`.
        ctx.matvec_x_f32.as_mut().unwrap().as_mut_slice()[..n * k].copy_from_slice(x);
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let w_ptr = match preloaded_usm {
            Some(p) => p,
            None => ctx.packed_weight_cache[&weight_key].as_ptr(),
        };
        let x_ptr = ctx.matvec_x_f32.as_ref().unwrap().as_ptr();
        let out_ptr = ctx.matvec_out_f32.as_mut().unwrap().as_mut_ptr();
        let ok = if let Some(f) = block_fmt(w.dtype) {
            // The prefill block's GEMMs — int8 where this format's W8A8 verdict is on, else
            // its tiled f32 GEMM: every per-layer forward's prefill projections and a
            // pipeline stage's take the block's whole ladder.
            let w8 = if sycl_prefill_w8a8_codes() & (1u32 << f.code()) != 0 {
                sk::BLOCK_W8A8
            } else {
                0
            };
            // SAFETY: all USM pointers on `stream`; sizes validated above; `BLOCK_WAIT`
            // waits before returning.
            unsafe {
                sk::block_mm_usm_raw(
                    &*stream_raw,
                    f.code(),
                    w_ptr,
                    x_ptr,
                    out_ptr,
                    m as u32,
                    k as u32,
                    n as u32,
                    sk::BLOCK_WAIT | w8,
                )
            }
            .unwrap_or(false)
        } else {
            match kind {
                // G1: the non-block formats' batched USM kernels — the
                // single-row arithmetic over N input activations a launch.
                PackedMatvecKind::PTQ1_0 => unsafe {
                    let lws = tuned_lws_for(rustllama_tuner::KERNEL_PTQ1_0_PACKED_USM, m, k);
                    sk::matvec_ptq1_0_packed_f32_batched_usm_raw(
                        &*stream_raw,
                        w_ptr,
                        x_ptr,
                        out_ptr,
                        m as u32,
                        k as u32,
                        n as u32,
                        lws,
                    )
                }
                .is_ok(),
                PackedMatvecKind::Q8_K => unsafe {
                    sk::matvec_q8_k_packed_f32_batched_usm_raw(
                        &*stream_raw,
                        w_ptr,
                        x_ptr,
                        out_ptr,
                        m as u32,
                        k as u32,
                        n as u32,
                        0,
                    )
                }
                .is_ok(),
                PackedMatvecKind::PQ2_0 => unsafe {
                    sk::matvec_pq2_0_packed_f32_batched_usm_raw(
                        &*stream_raw,
                        w_ptr,
                        x_ptr,
                        out_ptr,
                        m as u32,
                        k as u32,
                        n as u32,
                        0,
                    )
                }
                .is_ok(),
                PackedMatvecKind::Mxfp4 => unsafe {
                    sk::matvec_mxfp4_packed_f32_batched_usm_raw(
                        &*stream_raw,
                        w_ptr,
                        x_ptr,
                        out_ptr,
                        m as u32,
                        k as u32,
                        n as u32,
                        0,
                    )
                }
                .is_ok(),
                PackedMatvecKind::Mxfp6 => unsafe {
                    sk::matvec_mxfp6_packed_f32_batched_usm_raw(
                        &*stream_raw,
                        w_ptr,
                        x_ptr,
                        out_ptr,
                        m as u32,
                        k as u32,
                        n as u32,
                        0,
                    )
                }
                .is_ok(),
                PackedMatvecKind::Mxfp8 => unsafe {
                    sk::matvec_mxfp8_packed_f32_batched_usm_raw(
                        &*stream_raw,
                        w_ptr,
                        x_ptr,
                        out_ptr,
                        m as u32,
                        k as u32,
                        n as u32,
                        0,
                    )
                }
                .is_ok(),
                // The block formats took the `if` above.
                _ => false,
            }
        };
        note_packed_kind_result(kind, ok);
        if !ok {
            log_matvec_batched_skip_once("kernel call returned Err");
            return false;
        }
        // Read out back to host — full [N, M] slab.
        let out_buf = ctx.matvec_out_f32.as_ref().unwrap();
        out.copy_from_slice(&out_buf.as_slice()[..n * m]);
        true
    })
}

/// Try to run the F32 prefill flash-attention kernel on the bound
/// SYCL device. On success the output is written into `out` and the
/// function returns `true` — the caller skips the CPU prefill call.
/// On any failure (USM disabled, no GPU, scratch alloc failure,
/// shape mismatch, kernel error) returns `false` and the caller
/// runs the CPU prefill path as the fallback. Shapes mirror
/// [`rustllama_kernels_cpu::gqa_attention_flash_prefill`]:
///   - `q`:       `[n_new, n_heads, head_dim]`        f32 row-major
///   - `k_cache`: `[n_kv_heads, max_ctx, head_dim]`   f32
///   - `v_cache`: `[n_kv_heads, max_ctx, head_dim]`   f32
///   - `out`:     `[n_new, n_heads, head_dim]`        f32 row-major
///
/// The caller must have appended the `n_new` new K/V rows to the
/// cache at positions `[kv_len_base, kv_len_base + n_new)` BEFORE
/// invoking — the kernel walks `t in [0, kv_len_base + q_pos]`
/// (causal mask, query sees own position).
///
/// V1 design caveat: this re-uploads the full K/V cache slab on
/// every call. On Iris Xe (shared LPDDR USM) the copy cost is small,
/// but on dGPUs we'll want a per-layer USM K/V residency pool to
/// avoid the PCIe transfer per attention call. Captured in the
/// roadmap; not blocking this first cut.
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_prefill_usm_f32(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // Per-layer SWA window (0=full causal) + Gemma2 attention-logit soft-cap
    // (0=off), threaded into the prefill kernels (bit-exact to the CPU
    // capped+windowed reference). Passthrough no-ops at 0.
    window: u32,
    softcap: f32,
) -> bool {
    if !usm_attn_enabled() {
        log_prefill_attn_skip_once("usm_attn_enabled = false");
        return false;
    }
    if !gpu_active_for_current_layer() {
        // CPU-resident layer per `[inference].n_gpu_layers` —
        // caller falls back to `k::gqa_attention_flash_prefill`
        // on CPU. No skip-once log: this is the intended path.
        return false;
    }
    if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || max_ctx == 0 || n_new == 0 {
        log_prefill_attn_skip_once("zero-dim shape");
        return false;
    }
    if n_heads % n_kv_heads != 0 {
        log_prefill_attn_skip_once("n_heads not divisible by n_kv_heads");
        return false;
    }
    if kv_len_base + n_new > max_ctx {
        log_prefill_attn_skip_once("kv_len_base + n_new > max_ctx");
        return false;
    }
    let need_q = n_new * n_heads * head_dim;
    let need_kv = n_kv_heads * max_ctx * head_dim;
    let need_out = need_q;
    if q.len() != need_q
        || k_cache.len() != need_kv
        || v_cache.len() != need_kv
        || out.len() != need_out
    {
        log_prefill_attn_skip_once("input slice length mismatch");
        return false;
    }
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            log_prefill_attn_skip_once("USM_ATTN slot is None (prepare_usm_context failed)");
            return false;
        };
        if !ensure_scratch_f32(&ctx.stream, &mut ctx.prefill_q_f32, need_q)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.prefill_k_f32, need_kv)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.prefill_v_f32, need_kv)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.prefill_out_f32, need_out)
        {
            log_prefill_attn_skip_once("prefill scratch alloc failed");
            return false;
        }
        // Re-upload Q / K / V on every call. K/V residency across
        // calls is a follow-up optimization (see fn doc). Only each kv
        // head's live rows go up — the kernels read keys [0, kv_len_base +
        // n_new) and nothing past them; the whole max_ctx slab was 2 x 16 MB
        // a layer for Qwen3-0.6B at a 4K context, whatever the prompt.
        ctx.prefill_q_f32.as_mut().unwrap().as_mut_slice()[..need_q].copy_from_slice(q);
        let live = (kv_len_base + n_new) * head_dim;
        let head_stride = max_ctx * head_dim;
        for (dst, src) in [
            (ctx.prefill_k_f32.as_mut().unwrap(), k_cache),
            (ctx.prefill_v_f32.as_mut().unwrap(), v_cache),
        ] {
            let d = dst.as_mut_slice();
            for h in 0..n_kv_heads {
                let o = h * head_stride;
                d[o..o + live].copy_from_slice(&src[o..o + live]);
            }
        }
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let q_ptr = ctx.prefill_q_f32.as_ref().unwrap().as_ptr();
        let k_ptr = ctx.prefill_k_f32.as_ref().unwrap().as_ptr();
        let v_ptr = ctx.prefill_v_f32.as_ref().unwrap().as_ptr();
        let out_ptr = ctx.prefill_out_f32.as_mut().unwrap().as_mut_ptr();
        // FlashAttention prefill: v3 (key tiles, one reduction a tile) for every
        // head_dim % 16 == 0 up to 256, else v1. The per-key v2 prefill was removed
        // (1.5x slower than v3 at 512 tokens). `RUSTLLAMA_FA_V3=0` still forces v1.
        // SAFETY for all calls below: USM pointers come from
        // `ctx.stream`'s allocator; sizes validated by
        // ensure_scratch_f32 above; the kernel `.wait()`s before
        // returning.
        let v3_ok = fa_v3_enabled()
            && unsafe {
                sk::flash_attn_prefill_v3_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    max_ctx as u32,
                    kv_len_base as u32,
                    n_new as u32,
                    window,
                    softcap,
                )
            }
            .is_ok();
        if !v3_ok {
            let result = unsafe {
                sk::flash_attn_prefill_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    max_ctx as u32,
                    kv_len_base as u32,
                    n_new as u32,
                    window,
                    softcap,
                )
            };
            if result.is_err() {
                log_prefill_attn_skip_once("kernel call returned Err");
                return false;
            }
        }
        out.copy_from_slice(&ctx.prefill_out_f32.as_ref().unwrap().as_slice()[..need_out]);
        static FIRST_PREFILL_DISPATCH: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        FIRST_PREFILL_DISPATCH.get_or_init(|| {
            tracing::info!(
                n_new,
                kv_len_base,
                n_heads,
                n_kv_heads,
                head_dim,
                "first GPU prefill attention dispatch — kernel live"
            );
        });
        true
    })
}

// ==================================================================
// Quantized-KV FlashAttention PREFILL (SYCL-USM + native CUDA)
// ==================================================================
//
// The batched-prefill analogue of the quantized-KV decode helpers. Where
// decode writes ONE new row into a persistent per-layer mirror and walks
// `[0, pos+1)`, prefill re-uploads the WHOLE packed K/V slab the engine
// already holds (`[n_kv_heads, max_ctx, bytes_per_row]`) and the kernel
// walks each query `q_pos in [0, n_new)` over its causal window
// `[0, kv_len_base + q_pos]`. This mirrors `try_flash_attn_prefill_usm_f32`
// exactly (whole-slab re-upload, no incremental valid-len gate) — so there
// is no staleness epoch here: the caller hands us the full, current slab.
//
// KEY DEVIATION FROM DECODE (intentional, flagged in the task report): the
// decode helper receives the NEW f32 K/V rows and re-quantizes them into
// its own mirror. Prefill CANNOT do that — the raw f32 K/V for earlier
// rows is long gone by the time the sub-chunk attends (only the packed
// cache survives), so re-quantizing would not be byte-exact with the CPU
// reference. Instead prefill takes the ALREADY-PACKED slab (+ optional
// per-row scales) straight from the engine's `KvLayer`, uploads it
// verbatim, and runs the kernel — byte-identical to what the CPU prefill
// kernel reads, so GPU == CPU within the fp-reduction-order tolerance the
// F32 path already carries. The f32 Q / output scratch is shared with the
// F32 prefill helper (only one prefill runs at a time).

/// Shared body for every SYCL-USM quantized-KV prefill helper. `q` / `out`
/// are f32 `[n_new, n_heads, head_dim]`; `k_packed` / `v_packed` are the
/// packed slab `[n_kv_heads, max_ctx, bytes_per_row]`; `k_scales` /
/// `v_scales` are `[n_kv_heads * max_ctx]` per-row f32 scales (empty slices
/// for the formats that embed their scale in the packed bytes). Returns
/// `true` iff the GPU produced the output (in `out`); `false` (→ caller's
/// CPU prefill) for any gate / shape / alloc / kernel failure. Relies on
/// the USM context already being built by `prepare_usm_context` (same as
/// the F32 prefill helper); if it is not, declines to CPU.
#[allow(clippy::too_many_arguments)]
fn try_flash_attn_prefill_usm_quant(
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
    if !usm_attn_enabled() {
        log_prefill_attn_skip_once("usm_attn_enabled = false");
        return false;
    }
    if !gpu_active_for_current_layer() {
        return false;
    }
    if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || max_ctx == 0 || n_new == 0 {
        log_prefill_attn_skip_once("zero-dim shape");
        return false;
    }
    if n_heads % n_kv_heads != 0 {
        log_prefill_attn_skip_once("n_heads not divisible by n_kv_heads");
        return false;
    }
    if kv_len_base + n_new > max_ctx {
        log_prefill_attn_skip_once("kv_len_base + n_new > max_ctx");
        return false;
    }
    // Per-format block constraint (same rules as the quant decode helper +
    // each kernel's own asserts — decline instead of risking a device-side
    // assert).
    let ok_shape = match fmt {
        QuantKv::Q4_0 => head_dim % 32 == 0,
        QuantKv::Q8_0 => true,
        QuantKv::Nvfp4 => head_dim % 16 == 0,
        QuantKv::Tq { bits } => matches!(bits, 1 | 2 | 4 | 8) && head_dim.is_power_of_two(),
        QuantKv::Mxfp4 | QuantKv::Mxfp6 | QuantKv::Mxfp8 => head_dim % 32 == 0,
    };
    if !ok_shape {
        log_prefill_attn_skip_once("quant prefill block-shape constraint");
        return false;
    }
    let bytes_per_row = fmt.bytes_per_row(head_dim);
    let need_q = n_new * n_heads * head_dim;
    let need_kv = n_kv_heads * max_ctx * bytes_per_row;
    let need_scales = n_kv_heads * max_ctx;
    let need_out = need_q;
    let has_scales = fmt.has_scales();
    if q.len() != need_q
        || k_packed.len() != need_kv
        || v_packed.len() != need_kv
        || out.len() != need_out
    {
        log_prefill_attn_skip_once("quant prefill input slice length mismatch");
        return false;
    }
    if has_scales && (k_scales.len() != need_scales || v_scales.len() != need_scales) {
        log_prefill_attn_skip_once("quant prefill scales length mismatch");
        return false;
    }
    USM_ATTN.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(ctx) = slot.as_mut() else {
            log_prefill_attn_skip_once("USM_ATTN slot is None (prepare_usm_context failed)");
            return false;
        };
        // f32 Q/out reuse the F32 prefill slabs; packed K/V + scales use
        // the dedicated quant-prefill scratch.
        if !ensure_scratch_f32(&ctx.stream, &mut ctx.prefill_q_f32, need_q)
            || !ensure_scratch_f32(&ctx.stream, &mut ctx.prefill_out_f32, need_out)
            || !ensure_u8_exact(&ctx.stream, &mut ctx.prefill_k_packed, need_kv)
            || !ensure_u8_exact(&ctx.stream, &mut ctx.prefill_v_packed, need_kv)
        {
            log_prefill_attn_skip_once("quant prefill scratch alloc failed");
            return false;
        }
        if has_scales
            && (!ensure_scratch_f32(&ctx.stream, &mut ctx.prefill_k_scales, need_scales)
                || !ensure_scratch_f32(&ctx.stream, &mut ctx.prefill_v_scales, need_scales))
        {
            log_prefill_attn_skip_once("quant prefill scales alloc failed");
            return false;
        }
        // Upload Q + the whole packed K/V slab (+ scales) on every call —
        // the prefill residency model (see the F32 prefill helper's doc).
        ctx.prefill_q_f32.as_mut().unwrap().as_mut_slice()[..need_q].copy_from_slice(q);
        ctx.prefill_k_packed.as_mut().unwrap().as_mut_slice()[..need_kv].copy_from_slice(k_packed);
        ctx.prefill_v_packed.as_mut().unwrap().as_mut_slice()[..need_kv].copy_from_slice(v_packed);
        if has_scales {
            ctx.prefill_k_scales.as_mut().unwrap().as_mut_slice()[..need_scales]
                .copy_from_slice(k_scales);
            ctx.prefill_v_scales.as_mut().unwrap().as_mut_slice()[..need_scales]
                .copy_from_slice(v_scales);
        }
        // Raw-pointer dance to avoid simultaneous &mut borrows across
        // fields — the same pattern the F32 prefill helper uses. SAFETY:
        // all USM pointers come from `ctx.stream`'s allocator, sized by the
        // ensure_* calls above; the kernel `.wait()`s before returning.
        let stream_raw: *const sk::SyclStream = &*ctx.stream;
        let q_ptr = ctx.prefill_q_f32.as_ref().unwrap().as_ptr();
        let k_ptr = ctx.prefill_k_packed.as_ref().unwrap().as_ptr();
        let v_ptr = ctx.prefill_v_packed.as_ref().unwrap().as_ptr();
        let out_ptr = ctx.prefill_out_f32.as_mut().unwrap().as_mut_ptr();
        let (ks_ptr, vs_ptr) = if has_scales {
            (
                ctx.prefill_k_scales.as_ref().unwrap().as_ptr(),
                ctx.prefill_v_scales.as_ref().unwrap().as_ptr(),
            )
        } else {
            (std::ptr::null::<f32>(), std::ptr::null::<f32>())
        };
        let ok = unsafe {
            match fmt {
                QuantKv::Q4_0 => sk::flash_attn_prefill_q4_0_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    max_ctx as u32,
                    kv_len_base as u32,
                    n_new as u32,
                    window,
                    softcap,
                ),
                QuantKv::Q8_0 => sk::flash_attn_prefill_q8_0_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    ks_ptr,
                    vs_ptr,
                    out_ptr,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    max_ctx as u32,
                    kv_len_base as u32,
                    n_new as u32,
                    window,
                    softcap,
                ),
                QuantKv::Nvfp4 => sk::flash_attn_prefill_nvfp4_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    max_ctx as u32,
                    kv_len_base as u32,
                    n_new as u32,
                    window,
                    softcap,
                ),
                QuantKv::Tq { bits } => sk::flash_attn_prefill_tq_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    ks_ptr,
                    vs_ptr,
                    bits as u32,
                    out_ptr,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    max_ctx as u32,
                    kv_len_base as u32,
                    n_new as u32,
                    window,
                    softcap,
                ),
                QuantKv::Mxfp4 => sk::flash_attn_prefill_mxfp4_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    max_ctx as u32,
                    kv_len_base as u32,
                    n_new as u32,
                    window,
                    softcap,
                ),
                QuantKv::Mxfp6 => sk::flash_attn_prefill_mxfp6_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    max_ctx as u32,
                    kv_len_base as u32,
                    n_new as u32,
                    window,
                    softcap,
                ),
                QuantKv::Mxfp8 => sk::flash_attn_prefill_mxfp8_usm_raw(
                    &*stream_raw,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    max_ctx as u32,
                    kv_len_base as u32,
                    n_new as u32,
                    window,
                    softcap,
                ),
            }
        }
        .is_ok();
        if !ok {
            log_prefill_attn_skip_once("quant prefill kernel call returned Err");
            return false;
        }
        out.copy_from_slice(&ctx.prefill_out_f32.as_ref().unwrap().as_slice()[..need_out]);
        true
    })
}

/// [`dev_attn::flash_attn_prefill_f32`] on CUDA.
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_prefill_cuda_f32(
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
    dev_attn::flash_attn_prefill_f32::<dev_attn::CudaAttn>(
        q,
        k,
        v,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        kv_len_base,
        n_new,
        window,
        softcap,
    )
}

/// [`dev_attn::flash_attn_prefill_quant`] on CUDA.
#[allow(clippy::too_many_arguments)]
fn try_flash_attn_prefill_cuda_quant(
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
    dev_attn::flash_attn_prefill_quant::<dev_attn::CudaAttn>(
        fmt,
        q,
        k_packed,
        v_packed,
        k_scales,
        v_scales,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        kv_len_base,
        n_new,
        window,
        softcap,
    )
}

/// [`dev_attn::flash_attn_prefill_f32`] on Metal/MLX.
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_prefill_mlx_f32(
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
    dev_attn::flash_attn_prefill_f32::<dev_attn::MlxAttn>(
        q,
        k,
        v,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        kv_len_base,
        n_new,
        window,
        softcap,
    )
}

/// [`dev_attn::flash_attn_prefill_quant`] on Metal/MLX.
#[allow(clippy::too_many_arguments)]
fn try_flash_attn_prefill_mlx_quant(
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
    dev_attn::flash_attn_prefill_quant::<dev_attn::MlxAttn>(
        fmt,
        q,
        k_packed,
        v_packed,
        k_scales,
        v_scales,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        kv_len_base,
        n_new,
        window,
        softcap,
    )
}

// ------------------------------------------------------------------
// GPU flash-attention PREFILL dispatchers (CUDA → SYCL → CPU)
// ------------------------------------------------------------------
//
// One combinator per KV dtype, mirroring the decode dispatchers: try native
// CUDA first when a CUDA device is present, else the SYCL-USM path, else
// (on `false`) the caller's CPU prefill kernel. On a SYCL-only / CPU-only
// host the `cuda_active()` short-circuit makes these behave exactly like
// the SYCL helper — no F32 / SYCL / CPU regression.

/// F32 KV flash-attention prefill: CUDA → SYCL → (caller's CPU on `false`).
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_prefill_gpu_f32(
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
    // Per-layer SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off),
    // threaded into whichever backend runs. Passthrough no-ops at 0.
    window: u32,
    softcap: f32,
) -> bool {
    if cuda_active()
        && try_flash_attn_prefill_cuda_f32(
            q,
            k,
            v,
            out,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            kv_len_base,
            n_new,
            window,
            softcap,
        )
    {
        return true;
    }
    if mlx_active()
        && try_flash_attn_prefill_mlx_f32(
            q,
            k,
            v,
            out,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            kv_len_base,
            n_new,
            window,
            softcap,
        )
    {
        return true;
    }
    try_flash_attn_prefill_usm_f32(
        q,
        k,
        v,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        kv_len_base,
        n_new,
        window,
        softcap,
    )
}

/// Q8_0 KV flash-attention prefill: CUDA → SYCL → (caller's CPU). The i8
/// KV slabs are reinterpreted as raw bytes (identical layout — the kernels
/// read them back as i8 internally).
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_prefill_gpu_q8_0(
    q: &[f32],
    k_q: &[i8],
    k_scales: &[f32],
    v_q: &[i8],
    v_scales: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // Per-layer SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off),
    // threaded into whichever backend runs. Passthrough no-ops at 0.
    window: u32,
    softcap: f32,
) -> bool {
    // The i8 slabs as raw bytes (the same layout; the kernels read them back as i8).
    let k_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(k_q.as_ptr() as *const u8, k_q.len()) };
    let v_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(v_q.as_ptr() as *const u8, v_q.len()) };
    try_flash_attn_prefill_gpu_quant(
        QuantKv::Q8_0,
        q,
        k_bytes,
        v_bytes,
        k_scales,
        v_scales,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        kv_len_base,
        n_new,
        window,
        softcap,
    )
}

/// A quantized-K/V flash-attention prefill on the active GPU: CUDA, else Metal, else SYCL
/// (`false`: none ran it — the caller takes the CPU path). `k` / `v` are the packed K/V
/// slabs, `k_scales` / `v_scales` the per-row scales of the formats that keep them apart
/// (Q8_0, TurboQuant; empty otherwise). Each format's public entry
/// (`try_flash_attn_prefill_gpu_<fmt>`) is this with its [`QuantKv`].
#[allow(clippy::too_many_arguments)]
fn try_flash_attn_prefill_gpu_quant(
    kv: QuantKv,
    q: &[f32],
    k: &[u8],
    v: &[u8],
    k_scales: &[f32],
    v_scales: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // Per-layer SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off), threaded
    // into whichever backend runs. Passthrough no-ops at 0.
    window: u32,
    softcap: f32,
) -> bool {
    (cuda_active()
        && try_flash_attn_prefill_cuda_quant(
            kv,
            q,
            k,
            v,
            k_scales,
            v_scales,
            out,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            kv_len_base,
            n_new,
            window,
            softcap,
        ))
        || (mlx_active()
            && try_flash_attn_prefill_mlx_quant(
                kv,
                q,
                k,
                v,
                k_scales,
                v_scales,
                out,
                n_heads,
                n_kv_heads,
                head_dim,
                max_ctx,
                kv_len_base,
                n_new,
                window,
                softcap,
            ))
        || try_flash_attn_prefill_usm_quant(
            kv,
            q,
            k,
            v,
            k_scales,
            v_scales,
            out,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            kv_len_base,
            n_new,
            window,
            softcap,
        )
}

/// The public prefill entries of the packed K/V formats with no separate scales.
macro_rules! quant_prefill_gpu_entry {
    ($(#[$doc:meta])* $name:ident, $kv:expr) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            q: &[f32],
            k_packed: &[u8],
            v_packed: &[u8],
            out: &mut [f32],
            n_heads: usize,
            n_kv_heads: usize,
            head_dim: usize,
            max_ctx: usize,
            kv_len_base: usize,
            n_new: usize,
            window: u32,
            softcap: f32,
        ) -> bool {
            try_flash_attn_prefill_gpu_quant($kv, q, k_packed, v_packed, &[], &[], out, n_heads, n_kv_heads, head_dim, max_ctx, kv_len_base, n_new, window, softcap)
        }
    };
}
quant_prefill_gpu_entry!(
    /// Q4_0 K/V flash-attention prefill on the active GPU.
    try_flash_attn_prefill_gpu_q4_0,
    QuantKv::Q4_0
);
quant_prefill_gpu_entry!(
    /// NVFP4 K/V flash-attention prefill on the active GPU.
    try_flash_attn_prefill_gpu_nvfp4,
    QuantKv::Nvfp4
);
quant_prefill_gpu_entry!(try_flash_attn_prefill_gpu_mxfp4, QuantKv::Mxfp4);
quant_prefill_gpu_entry!(try_flash_attn_prefill_gpu_mxfp6, QuantKv::Mxfp6);
quant_prefill_gpu_entry!(try_flash_attn_prefill_gpu_mxfp8, QuantKv::Mxfp8);

/// TurboQuant KV flash-attention prefill: CUDA → SYCL → (caller's CPU).
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_prefill_gpu_tq(
    q: &[f32],
    k_packed: &[u8],
    k_scales: &[f32],
    v_packed: &[u8],
    v_scales: &[f32],
    bits: u8,
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
    // Per-layer SWA window (0=full) + Gemma2 attention-logit soft-cap (0=off),
    // threaded into whichever backend runs. Passthrough no-ops at 0.
    window: u32,
    softcap: f32,
) -> bool {
    try_flash_attn_prefill_gpu_quant(
        QuantKv::Tq { bits },
        q,
        k_packed,
        v_packed,
        k_scales,
        v_scales,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        max_ctx,
        kv_len_base,
        n_new,
        window,
        softcap,
    )
}

/// The benign SYCL/USM short-circuit reason: the Intel USM subsystem simply is
/// not the active path on this host — no usable Intel GPU, or a CUDA/MLX/CPU
/// host. The call sites pass this exact string; the skip-once loggers match on
/// it to stay quiet (debug-only) rather than emit an alarming "CPU fallback"
/// WARN that reads as a global verdict when it is only the Intel path bowing
/// out of a single call (the CUDA/MLX arm above it does the GPU work).
const USM_REASON_INACTIVE: &str = "usm_attn_enabled = false";

/// Name the active non-SYCL GPU backend, if any. When CUDA or MLX is live the
/// SYCL/USM hooks declining is fully expected — that backend does the GPU work
/// — so the USM skip notices drop to debug level and never read as a global
/// CPU fallback. `None` ⇒ no GPU backend at all (a legitimate CPU-tier host).
fn active_non_sycl_gpu_backend() -> Option<&'static str> {
    if cuda_active() {
        Some("CUDA")
    } else if mlx_active() {
        Some("MLX")
    } else {
        None
    }
}

/// Log the FIRST time the USM attention KV-mirror validity gate
/// declines a GPU dispatch on this process. One line is enough to
/// see the mechanism in `gui.log` (which thread pattern produced a
/// gap); afterwards the declines stay silent — they are the correct,
/// intended CPU fallback, not an error. On a CUDA/MLX host this SYCL
/// attention path is simply unused, so the notice drops to debug.
fn log_usm_kv_gap_once(layer_idx: usize, pos: u32, valid: u32) {
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        if let Some(be) = active_non_sycl_gpu_backend() {
            tracing::debug!(
                layer = layer_idx,
                pos,
                valid,
                backend = be,
                "SYCL/USM attention KV-mirror gap — {} is this host's GPU \
                 backend, this SYCL attention path is unused (logged once)",
                be
            );
        } else {
            tracing::info!(
                layer = layer_idx,
                pos,
                valid,
                thread_id = ?std::thread::current().id(),
                "USM attention KV mirror has a row gap on this thread — \
                 declining GPU attention, CPU path takes over (logged once; \
                 this protects against attending over rows another thread or \
                 request wrote)"
            );
        }
    });
}

/// Log the FIRST reason the prefill attention USM hook short-
/// circuited on this process. Separate from the matvec skip-once
/// channels so the user can disambiguate which path fell back when
/// reading `gui.log`.
fn log_prefill_attn_skip_once(reason: &str) {
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        if reason == USM_REASON_INACTIVE {
            match active_non_sycl_gpu_backend() {
                Some(be) => tracing::debug!(
                    "SYCL/USM flash-prefill hook inactive — {} is this host's \
                     GPU backend and handles prefill; this SYCL path is unused \
                     (logged once)",
                    be
                ),
                None => tracing::debug!(
                    "SYCL/USM flash-prefill hook inactive — no GPU backend on \
                     this host, using the CPU prefill path (logged once)"
                ),
            }
        } else {
            tracing::warn!(
                reason,
                "SYCL/USM flash-prefill hook short-circuited — CPU prefill for \
                 the affected calls (logged once)"
            );
        }
    });
}

/// Log the FIRST reason the batched matvec USM hook short-circuited
/// on this process. Separate from `log_matvec_skip_once` so the user
/// sees both per-row and batched paths' failure reasons independently.
fn log_matvec_batched_skip_once(reason: &str) {
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        if reason == USM_REASON_INACTIVE {
            match active_non_sycl_gpu_backend() {
                Some(be) => tracing::debug!(
                    "SYCL/USM batched-matvec hook inactive — {} is this host's \
                     GPU backend and handles matvec; this SYCL path is unused \
                     (logged once)",
                    be
                ),
                None => tracing::debug!(
                    "SYCL/USM batched-matvec hook inactive — no GPU backend on \
                     this host (logged once)"
                ),
            }
        } else {
            tracing::warn!(
                reason,
                "SYCL/USM batched-matvec hook short-circuited — falling back to \
                 per-row dispatch (logged once)"
            );
        }
    });
}

/// Log the FIRST reason the matvec USM hook short-circuited on this
/// process. Subsequent skip events with the same OR different
/// reasons stay silent — we just want one diagnostic line in
/// `gui.log` per process to confirm what's happening when the user
/// reports "GPU% spiked but Shared GPU memory stayed flat".
/// MoE tiered-expert device-resident dispatch counter: how many matvecs ran
/// against a promoted (device-resident) expert weight this process.
static MOE_DEV_RESIDENT_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Record one device-resident expert matvec (the promoted-expert fast path).
/// Cheap (one relaxed add); the FIRST hit also logs once, so a MoE model run
/// can confirm — from the log alone — that promoted experts actually dispatch
/// to the (auto-enabled) device tier instead of silently falling back to the
/// upload path / CPU. Pairs with the promotion log
/// ("promoted N experts") emitted at load.
fn note_moe_dev_resident_hit() {
    MOE_DEV_RESIDENT_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        tracing::info!(
            "MoE tiered-expert: device-resident expert matvec engaged — promoted \
             experts are dispatching to GPU device memory (logged once)"
        );
    });
}

/// Total device-resident expert matvecs dispatched this process (MoE
/// tiered-expert tier). `0` ⇒ the tier never engaged — either nothing was
/// promoted, or every promoted matvec fell back. A diagnostic hook for bench /
/// pod validation.
pub fn moe_dev_resident_hits() -> u64 {
    MOE_DEV_RESIDENT_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

fn log_matvec_skip_once(reason: &str) {
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        if reason == USM_REASON_INACTIVE {
            match active_non_sycl_gpu_backend() {
                Some(be) => tracing::debug!(
                    "SYCL/USM matvec hook inactive — {} is this host's GPU \
                     matvec backend; only non-offloaded calls (f32 tensors, \
                     CPU-placed layers) use CPU (logged once)",
                    be
                ),
                None => tracing::debug!(
                    "SYCL/USM matvec hook inactive — no GPU matvec backend on \
                     this host, using the CPU path (logged once)"
                ),
            }
        } else {
            tracing::warn!(
                reason,
                "SYCL/USM matvec hook short-circuited — CPU matvec for the \
                 affected calls (logged once)"
            );
        }
    });
}

/// Log each unique `Dtype` that falls through the matvec USM hook's
/// dtype-match to CPU, exactly once per dtype per process. The
/// resulting `gui.log` paints a full picture of the model's weight
/// dtype distribution — useful when a "Q4_K_M" GGUF turns out to
/// contain a mix of `Q4_K` projection weights + `Q6_K` or `F16`
/// for output / specific layers (common variant patterns).
fn log_unmatched_dtype(dt: Dtype) {
    use std::sync::Mutex;
    static SEEN: std::sync::OnceLock<Mutex<std::collections::HashSet<String>>> =
        std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    let key = format!("{:?}", dt);
    let is_new = {
        let mut g = seen.lock().unwrap();
        g.insert(key.clone())
    };
    if is_new {
        tracing::warn!(
            dtype = %key,
            "matvec weight with non-packed-USM dtype — CPU dispatch (each \
             unique dtype logged once per process)"
        );
    }
}
