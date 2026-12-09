//! The SYCL ops of the hybrid forward (Gated DeltaNet + gated attention: `qwen35`, dense
//! FFN) — the layers of [`LlamaModel::hyb_layers`] (`hybrid_ops.rs`, shared with the CUDA
//! forward) as ops on the SYCL queue: the decode / prefill blocks' matvecs, GEMMs (int8
//! where their verdicts say) and flash kernels, plus the hybrid's own kernels (`rsl_hyb_*`
//! in rsl_kernels.cpp: conv + SiLU, the delta rule a row at a time or as 32-row chunks, the
//! gated norm, the attention's partial RoPE and output gate). A forward queues every op of a
//! chunk on the in-order queue and syncs once. The run, the device data and the state's
//! round trip are `hybrid_hv.rs`'s, shared with Metal.
//!
//! The host forward ran a SYCL GPU one projection at a time, with host I/O around each and
//! the conv, delta rule, norms and attention on the CPU: Qwen3.5-4B Q4_K_S on an Iris Xe
//! prefilled 512 tokens in ~14 s and decoded ~3.6 tok/s that way (llama.cpp SYCL: ~7.1 s,
//! ~6.9 tok/s).

use std::any::Any;
use std::sync::OnceLock;

use rustllama_kernels_sycl as sk;
use rustllama_tensor::Tensor;

use super::hybrid_hv::{HvBackend, HvBuf, HvModel, HvPtrs};
use super::hybrid_ops::{AttnPostArgs, DeltaArgs, HybLayout, HybOps, HybPlan};
use super::LlamaModel;
use crate::accel::{self, SyclHybCtx};
use crate::dev_seq::{prof, Off};

/// The SYCL backend of the host-visible hybrid forward.
pub(super) struct Sycl;

type Buf<T> = sk::SyclSharedBuffer<'static, T>;

impl<T: Copy + 'static> HvBuf<T> for Buf<T> {
    fn as_slice(&self) -> &[T] {
        sk::SyclSharedBuffer::as_slice(self)
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        sk::SyclSharedBuffer::as_mut_slice(self)
    }

    fn ptr(&mut self) -> *mut T {
        self.as_mut_ptr()
    }
}

impl HvBackend for Sycl {
    type Buf<T: Copy + 'static> = Buf<T>;
    type Ctx<'c> = SyclHybCtx<'c>;
    const NAME: &'static str = "sycl";

    fn enabled() -> bool {
        accel::sycl_hyb_enabled()
    }

    fn fits(w: &Tensor, k: usize) -> bool {
        accel::sycl_hyb_fits(w, k)
    }

    fn cell(m: &LlamaModel) -> &OnceLock<Option<HvModel>> {
        &m.hyb_sycl
    }

    fn with_ctx<R>(
        f: impl FnOnce(&mut SyclHybCtx<'_>, &mut Option<Box<dyn Any>>) -> Option<R>,
    ) -> Option<R> {
        accel::with_sycl_hyb(f)
    }

    fn alloc<T: Copy + 'static>(cx: &mut SyclHybCtx<'_>, n: usize) -> Option<Buf<T>> {
        let b = sk::SyclSharedBuffer::<T>::alloc(cx.stream(), n.max(1)).ok()?;
        // SAFETY: the `'static` is the context's lie (see `accel::with_sycl_hyb`): the buffer
        // lives in the context's hybrid slot, which is dropped before the context's stream.
        Some(unsafe { std::mem::transmute::<sk::SyclSharedBuffer<'_, T>, Buf<T>>(b) })
    }

    fn part_floats(nh: usize, hd: usize) -> usize {
        sk::hyb_attn_part_floats(nh, hd)
    }

    fn qscr_bytes(kmax: usize, rows: usize) -> usize {
        sk::hyb_qscr_bytes(kmax, rows)
    }

    fn layers(
        cx: &mut SyclHybCtx<'_>,
        m: &LlamaModel,
        plan: &HybPlan,
        p: &HvPtrs,
        lay: &HybLayout,
        rows: usize,
        at: usize,
        head: bool,
    ) -> bool {
        let mut ops = SyclOps {
            cx,
            p,
            w8a8: accel::sycl_prefill_w8a8_codes(),
            w8a8_dec: accel::sycl_decode_w8a8_codes(),
            chunk_min: chunk_min(),
        };
        m.hyb_layers(plan, &mut ops, lay, rows, at, head)
    }

    fn finish(cx: &mut SyclHybCtx<'_>) -> bool {
        sk::hyb_wait(cx.stream()).is_ok()
    }

    fn note(ok: bool) {
        if ok {
            accel::note_sycl_success();
        } else {
            accel::note_sycl_failure();
        }
    }
}

/// The ops of [`HybOps`] on one forward's queue.
struct SyclOps<'a, 'c> {
    cx: &'a mut SyclHybCtx<'c>,
    p: &'a HvPtrs,
    /// Int8-activation codes of the GEMMs (two rows or more) and of the one-row
    /// matvecs (`sycl_prefill_w8a8_codes` / `sycl_decode_w8a8_codes`).
    w8a8: u32,
    w8a8_dec: u32,
    chunk_min: usize,
}

impl SyclOps<'_, '_> {
    fn ok(r: sk::Result<bool>) -> bool {
        match r {
            Ok(q) => q,
            Err(e) => {
                tracing::warn!(error = %e, "hybrid: SYCL op failed");
                false
            }
        }
    }

    fn w(&mut self, t: &Tensor, k: usize, n: usize) -> Option<(*const std::ffi::c_void, i32)> {
        self.cx.weight(t, k, n)
    }

    /// `f`'s ops timed under `label` (`RUSTLLAMA_PHASE_PROFILE=1`: the queue drained before
    /// and after them; otherwise just `f`).
    fn prof_op(
        &mut self,
        label: impl FnOnce() -> String,
        f: impl FnOnce(&mut Self) -> bool,
    ) -> bool {
        let t = prof::begin_with(|| {
            let _ = sk::hyb_wait(self.cx.stream());
        });
        let ok = f(self);
        prof::end_with(
            || {
                let _ = sk::hyb_wait(self.cx.stream());
            },
            t,
            label,
        );
        ok
    }
}

impl HybOps for SyclOps<'_, '_> {
    fn small(&self, off: Off) -> *const f32 {
        self.p.small(off)
    }

    fn sp(&self, off: Off) -> *mut f32 {
        self.p.sp(off)
    }

    fn ssm(&self, idx: usize) -> (*mut f32, *mut f32) {
        self.p.ssm(idx)
    }

    fn kv(&self, slot: usize) -> (*mut u16, *mut u16, usize) {
        self.p.kv(slot)
    }

    fn rmsnorm(
        &mut self,
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        n: usize,
        d: usize,
        eps: f32,
    ) -> bool {
        // SAFETY (every op below): pointers into this forward's USM buffers, sized for the
        // shapes the shared forward passes.
        self.prof_op(
            || "rmsnorm".into(),
            |o| {
                Self::ok(unsafe {
                    sk::hyb_rmsnorm(
                        o.cx.stream(),
                        x as *mut f32,
                        std::ptr::null(),
                        w,
                        y,
                        n,
                        d,
                        eps,
                    )
                })
            },
        )
    }

    fn add_rmsnorm(
        &mut self,
        h: *mut f32,
        x: *mut f32,
        w: *const f32,
        n: usize,
        d: usize,
        eps: f32,
    ) -> bool {
        self.prof_op(
            || "add + rmsnorm".into(),
            |o| Self::ok(unsafe { sk::hyb_rmsnorm(o.cx.stream(), h, x, w, x, n, d, eps) }),
        )
    }

    fn add(&mut self, h: *mut f32, x: *const f32, len: usize) -> bool {
        self.prof_op(
            || "add".into(),
            |o| Self::ok(unsafe { sk::hyb_add(o.cx.stream(), h, x, len) }),
        )
    }

    fn mm(&mut self, w: &Tensor, x: *const f32, y: *mut f32, m: usize, k: usize, n: usize) -> bool {
        self.mm_group(&[(w, y, m)], x, k, n)
    }

    fn mm_group(
        &mut self,
        mats: &[(&Tensor, *mut f32, usize)],
        x: *const f32,
        k: usize,
        n: usize,
    ) -> bool {
        let mut v = Vec::with_capacity(mats.len());
        for &(t, y, m) in mats {
            let Some((p, kind)) = self.w(t, k, n) else {
                return false;
            };
            v.push(sk::HybMat {
                w: p,
                kind,
                y,
                m: m as i32,
            });
        }
        let label = || {
            let ms: Vec<String> = mats.iter().map(|m| m.2.to_string()).collect();
            format!("mm {}x{k}", ms.join("+"))
        };
        self.prof_op(label, |o| {
            Self::ok(unsafe {
                sk::hyb_mm(
                    o.cx.stream(),
                    &v,
                    x,
                    k,
                    n,
                    false,
                    if n == 1 { o.w8a8_dec } else { o.w8a8 },
                    o.p.qscr as *mut std::ffi::c_void,
                    o.p.qbytes,
                )
            })
        })
    }

    fn swiglu_ffn(
        &mut self,
        gate: &Tensor,
        up: &Tensor,
        down: &Tensor,
        x: *mut f32,
        g: *mut f32,
        u: *mut f32,
        ff: usize,
        d: usize,
        n: usize,
    ) -> bool {
        let (Some(wg), Some(wu), Some(wd)) =
            (self.w(gate, d, n), self.w(up, d, n), self.w(down, ff, n))
        else {
            return false;
        };
        self.prof_op(
            || format!("swiglu ffn {ff}x{d}"),
            |o| {
                Self::ok(unsafe {
                    sk::hyb_swiglu(
                        o.cx.stream(),
                        wg,
                        wu,
                        wd,
                        x,
                        g,
                        u,
                        x,
                        ff,
                        d,
                        n,
                        if n == 1 { o.w8a8_dec } else { o.w8a8 },
                        o.p.qscr as *mut std::ffi::c_void,
                        o.p.qbytes,
                    )
                })
            },
        )
    }

    fn conv_silu(
        &mut self,
        x: *const f32,
        w: *const f32,
        state: *mut f32,
        out: *mut f32,
        n: usize,
        c: usize,
        k: usize,
    ) -> bool {
        Self::ok(unsafe { sk::hyb_conv_silu(self.cx.stream(), x, w, state, out, n, c, k) })
    }

    fn delta_rule(&mut self, a: &DeltaArgs) -> bool {
        Self::ok(unsafe {
            sk::hyb_delta_rule(
                self.cx.stream(),
                a.qkv,
                a.al,
                a.be,
                a.ssm_a,
                a.dt_bias,
                a.state,
                a.o,
                a.n,
                a.n_v,
                a.n_qk,
                a.qk,
                a.c,
                a.vd,
                a.scr,
                a.scr_floats,
                self.chunk_min,
            )
        })
    }

    fn gated_rmsnorm(
        &mut self,
        o: *mut f32,
        z: *const f32,
        w: *const f32,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> bool {
        Self::ok(unsafe { sk::hyb_gated_rmsnorm(self.cx.stream(), o, z, w, rows, width, eps) })
    }

    fn attn_post(&mut self, a: &AttnPostArgs) -> bool {
        let null = std::ptr::null();
        Self::ok(unsafe {
            sk::hyb_attn_post(
                self.cx.stream(),
                a.qg,
                a.k,
                a.v,
                a.qn.unwrap_or(null),
                a.kn.unwrap_or(null),
                a.inv,
                a.q,
                a.km,
                a.vm,
                a.kst,
                a.vst,
                a.sst,
                a.shs,
                a.n,
                a.nh,
                a.nkv,
                a.hd,
                a.rd,
                a.cap,
                a.pos0,
                a.eps,
            )
        })
    }

    fn attn(
        &mut self,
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
        Self::ok(unsafe {
            sk::hyb_attn(
                self.cx.stream(),
                q,
                km,
                vm,
                out,
                self.p.part,
                nh,
                nkv,
                hd,
                cap,
                pos0,
                n,
            )
        })
    }

    fn attn_gate(&mut self, a: *mut f32, qg: *const f32, n: usize, nh: usize, hd: usize) -> bool {
        Self::ok(unsafe { sk::hyb_attn_gate(self.cx.stream(), a, qg, n, nh, hd) })
    }

    fn timed(&mut self, label: &'static str, f: impl FnOnce(&mut Self) -> bool) -> bool {
        self.prof_op(|| label.into(), f)
    }
}

/// Rows from which the delta rule runs as 32-row chunks (`RUSTLLAMA_HYB_DELTA_CHUNK=0`
/// never, `RUSTLLAMA_HYB_DELTA_CHUNK_MIN=<n>` moves it; default 64, the CUDA forward's).
fn chunk_min() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        if accel::env_override("RUSTLLAMA_HYB_DELTA_CHUNK") == Some(false) {
            return 0;
        }
        std::env::var("RUSTLLAMA_HYB_DELTA_CHUNK_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64)
    })
}
