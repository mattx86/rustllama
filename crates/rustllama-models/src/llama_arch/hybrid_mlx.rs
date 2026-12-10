//! The Metal ops of the hybrid forward (Gated DeltaNet + gated attention: `qwen35`, dense
//! FFN) — the layers of [`LlamaModel::hyb_layers`] (`hybrid_ops.rs`) encoded into one
//! command buffer a chunk (`rsl_mlx_hyb_*` in rsl_mlx.mm, the hybrid's kernels in
//! rsl_mlx_hyb.metal: conv + SiLU, the delta rule a row at a time, the gated norm, the
//! attention's q / k / v post, flash attention over the f16 mirrors and the output gate;
//! projections through the base / fast block-format matvecs and GEMMs). The run, the device
//! data and the state's round trip are `hybrid_hv.rs`'s, shared with SYCL: Metal's shared
//! buffers are host-addressable as SYCL's shared USM is.
//!
//! WRITE-BLIND: never compiled with `xcrun metal` or run; `doctor --metal-parity`'s
//! `hyb:dev_mlx` probe grades the kernels and gates the forward (fail-closed).

use std::any::Any;
use std::marker::PhantomData;
use std::sync::OnceLock;

use rustllama_kernels_mlx as mk;
use rustllama_tensor::Tensor;

use super::hybrid_hv::{HvBackend, HvBuf, HvModel, HvPtrs};
use super::hybrid_ops::{AttnPostArgs, DeltaArgs, HybLayout, HybOps, HybPlan};
use super::LlamaModel;
use crate::accel::{self, MlxHybCtx};
use crate::dev_seq::{prof, Off};

/// The Metal backend of the host-visible hybrid forward.
pub(super) struct Mlx;

/// A shared `MTLBuffer` of `n` `T`s.
pub(super) struct MlxBuf<T> {
    b: mk::MlxDeviceBuffer<'static>,
    n: usize,
    _t: PhantomData<T>,
}

impl<T: Copy + 'static> HvBuf<T> for MlxBuf<T> {
    fn as_slice(&self) -> &[T] {
        // SAFETY: a shared buffer's contents (host-addressable, page-aligned) of `n` T's;
        // read only between forwards (after the command buffer completed).
        unsafe { std::slice::from_raw_parts(self.b.as_ptr() as *const T, self.n) }
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as above, written only while no command buffer is in flight.
        unsafe { std::slice::from_raw_parts_mut(self.b.as_mut_ptr() as *mut T, self.n) }
    }

    fn ptr(&mut self) -> *mut T {
        self.b.as_mut_ptr() as *mut T
    }
}

impl HvBackend for Mlx {
    type Buf<T: Copy + 'static> = MlxBuf<T>;
    type Ctx<'c> = MlxHybCtx<'c>;
    const NAME: &'static str = "metal";

    fn enabled() -> bool {
        accel::mlx_hyb_enabled()
    }

    fn fits(w: &Tensor, k: usize) -> bool {
        accel::mlx_hyb_fits(w, k)
    }

    fn cell(m: &LlamaModel) -> &OnceLock<Option<HvModel>> {
        &m.hyb_mlx
    }

    fn with_ctx<R>(
        f: impl FnOnce(&mut MlxHybCtx<'_>, &mut Option<Box<dyn Any>>) -> Option<R>,
    ) -> Option<R> {
        accel::with_mlx_hyb(f)
    }

    fn alloc<T: Copy + 'static>(cx: &mut MlxHybCtx<'_>, n: usize) -> Option<MlxBuf<T>> {
        let n = n.max(1);
        let b = mk::MlxDeviceBuffer::alloc(cx.stream(), n * std::mem::size_of::<T>())?;
        // SAFETY: the `'static` is the context's lie (see `accel::with_mlx_hyb`): the buffer
        // lives in the context's hybrid slot, which is dropped before the context's stream.
        let b = unsafe {
            std::mem::transmute::<mk::MlxDeviceBuffer<'_>, mk::MlxDeviceBuffer<'static>>(b)
        };
        Some(MlxBuf {
            b,
            n,
            _t: PhantomData,
        })
    }

    fn part_floats(_nh: usize, _hd: usize) -> usize {
        0
    }

    fn qscr_bytes(_kmax: usize, _rows: usize) -> usize {
        0
    }

    fn layers(
        cx: &mut MlxHybCtx<'_>,
        m: &LlamaModel,
        plan: &HybPlan,
        p: &HvPtrs,
        lay: &HybLayout,
        rows: usize,
        at: usize,
        head: bool,
    ) -> bool {
        if !mk::hyb::begin(cx.stream()) {
            return false;
        }
        let mut ops = MlxOps { cx, p };
        m.hyb_layers(plan, &mut ops, lay, rows, at, head)
    }

    fn finish(cx: &mut MlxHybCtx<'_>) -> bool {
        mk::hyb::end(cx.stream())
    }
}

/// The ops of [`HybOps`] encoded into one forward's command buffer.
struct MlxOps<'a, 'c> {
    cx: &'a mut MlxHybCtx<'c>,
    p: &'a HvPtrs,
}

impl MlxOps<'_, '_> {
    fn s(&self) -> &mk::MlxStream {
        self.cx.stream()
    }

    /// Run what the forward has encoded so far and open a new command buffer: the profiler's
    /// drain (`RUSTLLAMA_PHASE_PROFILE`), so an op's time is its own command buffer's.
    fn cut(&self) {
        let _ = mk::hyb::end(self.s()) && mk::hyb::begin(self.s());
    }

    /// `y = W x` (`W` `[m][k]`, `n` rows).
    fn mm1(
        &mut self,
        w: &Tensor,
        x: *const f32,
        y: *mut f32,
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        let Some((wp, code)) = self.cx.weight(w, k) else {
            return false;
        };
        // SAFETY: `wp` a live cached upload of `w`; `x` / `y` this forward's buffers.
        unsafe { mk::hyb::mm(self.s(), wp, code, x, y, m, k, n) }
    }
}

// SAFETY (every op below): pointers into this forward's shared buffers (or the matvec
// cache's weight uploads), sized for the shapes the shared forward passes.
impl HybOps for MlxOps<'_, '_> {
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
        unsafe { mk::hyb::rmsnorm(self.s(), x as *mut f32, std::ptr::null(), w, y, n, d, eps) }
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
        unsafe { mk::hyb::rmsnorm(self.s(), h, x, w, x, n, d, eps) }
    }

    fn add(&mut self, h: *mut f32, x: *const f32, len: usize) -> bool {
        unsafe { mk::hyb::add(self.s(), h, x, len) }
    }

    fn mm(&mut self, w: &Tensor, x: *const f32, y: *mut f32, m: usize, k: usize, n: usize) -> bool {
        self.mm1(w, x, y, m, k, n)
    }

    fn mm_group(
        &mut self,
        mats: &[(&Tensor, *mut f32, usize)],
        x: *const f32,
        k: usize,
        n: usize,
    ) -> bool {
        // One input, outputs apart: no barrier between them on the concurrent encoder.
        mk::hyb::group(self.s(), true);
        let ok = mats.iter().all(|&(w, y, m)| self.mm1(w, x, y, m, k, n));
        mk::hyb::group(self.s(), false);
        ok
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
        // Gate and up as a group; the SiLU product and the down projection (which
        // overwrites `x` after gate / up have read it) each after a barrier.
        mk::hyb::group(self.s(), true);
        let gu = self.mm1(gate, x, g, ff, d, n) && self.mm1(up, x, u, ff, d, n);
        mk::hyb::group(self.s(), false);
        gu && unsafe { mk::hyb::silu_mul(self.s(), g, u, g, n * ff) }
            && self.mm1(down, g, x, d, ff, n)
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
        unsafe { mk::hyb::conv_silu(self.s(), x, w, state, out, n, c, k) }
    }

    fn delta_rule(&mut self, a: &DeltaArgs) -> bool {
        unsafe {
            mk::hyb::delta_rule(
                self.s(),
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
            )
        }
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
        unsafe { mk::hyb::gated_rmsnorm(self.s(), o, z, w, rows, width, eps) }
    }

    fn attn_post(&mut self, a: &AttnPostArgs) -> bool {
        let null = std::ptr::null();
        unsafe {
            mk::hyb::attn_post(
                self.s(),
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
        }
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
        unsafe { mk::hyb::attn(self.s(), q, km, vm, out, nh, nkv, hd, cap, pos0, n) }
    }

    fn attn_gate(&mut self, a: *mut f32, qg: *const f32, n: usize, nh: usize, hd: usize) -> bool {
        unsafe { mk::hyb::attn_gate(self.s(), a, qg, n, nh, hd) }
    }

    fn timed(&mut self, label: &'static str, f: impl FnOnce(&mut Self) -> bool) -> bool {
        let t = prof::begin_with(|| self.cut());
        let ok = f(self);
        prof::end_with(|| self.cut(), t, || label.into());
        ok
    }
}
