//! The hybrid forward (Gated DeltaNet + gated attention: `qwen35`, dense FFN) on a device
//! whose memory the host can address — SYCL shared USM (`hybrid_sycl.rs`) and Metal shared
//! buffers (`hybrid_mlx.rs`). The layers are [`LlamaModel::hyb_layers`] (`hybrid_ops.rs`,
//! shared with the CUDA forward); this is what the two host-visible backends share around
//! them: the per-model plan, the device data, the run over chunks of rows, seeding the
//! device copy from the host and writing the state back. A backend provides its context,
//! buffers and ops ([`HvBackend`]).
//!
//! State: the device data lives in a per-thread context (the SYCL context is per thread,
//! and a server request may run on any blocking thread). The attention layers' K/V rows go
//! into the host cache after every chunk. The recurrent and conv state does after every
//! chunk but a run's last: that one stays in the context's device memory, OWED to the
//! host [`DeltaNetCache`] ([`HvOwed`], shared by the cache and the context) — it is ~2 MiB
//! a DeltaNet layer (Qwen3.5-4B: 48 MiB), and copying it back after every decode token
//! cost the Iris Xe, whose GPU shares the memory bus, ~5% of its decode. The cache takes
//! it back where the host needs it ([`sync_to_host`]: `DeltaNetCache::sync_from_device`
//! before a snapshot, `take_to_host` before the host forward, another context's seed),
//! reading the device memory directly — the buffers are host-visible from any thread —
//! and a context that is about to overwrite or free that memory (another sequence, another
//! model, thread exit) first copies it out into the [`HvOwed`] ("spills"). Until a forward
//! has succeeded on the model, every chunk's state is written back (a failed chunk leaves
//! the host at the last whole one). The device copy is reused by the next call where it
//! continues exactly the cache's state on the same thread ([`SeqTag`]: the cache's id, a
//! generation bumped by every host write, the position and the K/V cache); else it is
//! re-seeded from the host. Scope as the CUDA forward's (`hybrid_dev.rs`).

use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rustllama_tensor::Tensor;

use super::hybrid_ops::{HybLayout, HybPlan};
use super::{
    debug_hybrid_enabled, dump_acts_dir, no_qgate_enabled, no_rope_enabled, DeltaNetCache, KvCache,
    LlamaModel,
};
use crate::accel;
use crate::dev_seq::{prof, Off};

/// Rows a forward runs at a time (the CUDA forward's 512 would be ~170 MB of scratch for
/// Qwen3.5-4B in an iGPU's shared memory; at 256 the prefill GEMMs still read each weight
/// once a few hundred tokens).
const ROWS: usize = 256;

/// A [`DeltaNetCache`]'s identity for a host-visible device forward's copy: the cache's id
/// and a generation every host write bumps; and the state a context owes it, if any.
#[derive(Debug)]
pub struct SeqTag {
    id: u64,
    gen: u64,
    owed: Option<Arc<HvOwed>>,
}

impl SeqTag {
    pub(super) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        SeqTag {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            gen: 0,
            owed: None,
        }
    }

    /// The host state changed (or is about to): a device copy no longer continues it, and
    /// one owed is dropped (the caller has synced first where it wanted it).
    pub(super) fn host_wrote(&mut self) {
        self.gen += 1;
        self.owed = None;
    }
}

/// A sequence's recurrent + conv state that runs ahead of its host cache in a per-thread
/// device context (every DeltaNet layer's, `sf` floats apart): in that context's device
/// memory until the context spills it here.
pub(super) struct HvOwed {
    st: Mutex<OwedAt>,
    /// Floats a DeltaNet layer, and the layers.
    sf: usize,
    n_ssm: usize,
}

enum OwedAt {
    /// The owning context's (host-addressable) device memory.
    Device(*const f32),
    /// A host copy (the context let the memory go).
    Spilled(Vec<f32>),
}

// SAFETY: the pointer is read only under the mutex, and the owning context spills (under
// the mutex) before it overwrites or frees the memory; nothing writes it meanwhile — the
// device only runs a forward of this sequence through `&mut` of its cache.
unsafe impl Send for OwedAt {}

impl std::fmt::Debug for HvOwed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HvOwed")
            .field("n_ssm", &self.n_ssm)
            .finish()
    }
}

impl HvOwed {
    /// The context is about to overwrite or free the memory: copy it out first.
    fn spill(&self) {
        let mut g = self.st.lock().unwrap_or_else(|e| e.into_inner());
        if let OwedAt::Device(p) = *g {
            // SAFETY: still the owner's live memory (see `OwedAt`), n_ssm * sf floats.
            let v = unsafe { std::slice::from_raw_parts(p, self.n_ssm * self.sf) }.to_vec();
            *g = OwedAt::Spilled(v);
        }
    }
}

/// Bring a state a device context owes `dn` back into it (a no-op where none is owed). The
/// context's copy stays valid: the two are equal after.
pub(super) fn sync_to_host(dn: &mut DeltaNetCache) {
    let Some(o) = dn.hv.owed.take() else {
        return;
    };
    let g = o.st.lock().unwrap_or_else(|e| e.into_inner());
    let src: &[f32] = match &*g {
        // SAFETY: as in `HvOwed::spill`.
        OwedAt::Device(p) => unsafe { std::slice::from_raw_parts(*p, o.n_ssm * o.sf) },
        OwedAt::Spilled(v) => v,
    };
    hyb_hv_state_out(src, dn, o.sf, o.n_ssm);
}

/// A backend's per-model data (decided once).
pub(crate) struct HvModel {
    /// Unique per instance: the per-thread device data is keyed by it (an address could
    /// be reused by the next model loaded).
    id: u64,
    plan: HybPlan,
    /// A forward failed on the device: later requests stay on the host.
    failed: AtomicBool,
    /// A forward succeeded: from then on a run's final state is owed, not written back.
    proven: AtomicBool,
}

/// A host-visible device buffer of `T`.
pub(super) trait HvBuf<T: Copy>: 'static {
    fn as_slice(&self) -> &[T];
    fn as_mut_slice(&mut self) -> &mut [T];
    fn ptr(&mut self) -> *mut T;
}

/// What a chunk's ops address: the device data's pointers.
pub(super) struct HvPtrs {
    small: *const f32,
    scr: *mut f32,
    ssm: *mut f32,
    ssm_floats: usize,
    conv_floats: usize,
    km: Vec<*mut u16>,
    vm: Vec<*mut u16>,
    cap: usize,
    /// The activation-quantization scratch (SYCL's int8 GEMMs) and its size.
    pub(super) qscr: *mut u8,
    pub(super) qbytes: usize,
    /// The attention's split partials (SYCL).
    pub(super) part: *mut f32,
}

impl HvPtrs {
    /// Float `off` of the small-tensor buffer.
    pub(super) fn small(&self, off: Off) -> *const f32 {
        // SAFETY: `off` is a plan offset into the uploaded small buffer.
        unsafe { self.small.add(off) }
    }

    /// Float `off` of the scratch.
    pub(super) fn sp(&self, off: Off) -> *mut f32 {
        // SAFETY: `off` is a layout offset into the scratch.
        unsafe { self.scr.add(off) }
    }

    /// DeltaNet layer `idx`'s conv and recurrent state.
    pub(super) fn ssm(&self, idx: usize) -> (*mut f32, *mut f32) {
        // SAFETY: `idx` < n_ssm, the buffer holds n_ssm states.
        unsafe {
            let base = self.ssm.add(idx * self.ssm_floats);
            (base, base.add(self.conv_floats))
        }
    }

    /// Attention slot `slot`'s K / V mirrors and their capacity.
    pub(super) fn kv(&self, slot: usize) -> (*mut u16, *mut u16, usize) {
        (self.km[slot], self.vm[slot], self.cap)
    }
}

/// A host-visible device backend of the hybrid forward.
pub(super) trait HvBackend: 'static {
    type Buf<T: Copy + 'static>: HvBuf<T>;
    /// The thread's device context, as the forward sees it.
    type Ctx<'c>;
    /// For logs.
    const NAME: &'static str;
    /// Whether the forward runs on this backend (gates + verdicts).
    fn enabled() -> bool;
    /// Whether its ops take `w` with K = `k` at every row count.
    fn fits(w: &Tensor, k: usize) -> bool;
    /// The model's per-backend data cell.
    fn cell(m: &LlamaModel) -> &OnceLock<Option<HvModel>>;
    /// Run `f` over the thread's context and its hybrid slot; `None` = no context.
    fn with_ctx<R>(
        f: impl FnOnce(&mut Self::Ctx<'_>, &mut Option<Box<dyn Any>>) -> Option<R>,
    ) -> Option<R>;
    /// `n` elements (at least one) on the context's device.
    fn alloc<T: Copy + 'static>(cx: &mut Self::Ctx<'_>, n: usize) -> Option<Self::Buf<T>>;
    /// The attention partials' floats for `nh` heads of `hd`.
    fn part_floats(nh: usize, hd: usize) -> usize;
    /// The quantization scratch for inputs of K up to `kmax` over `rows`.
    fn qscr_bytes(kmax: usize, rows: usize) -> usize;
    /// Queue the layers over `rows` rows at `at` (and the head where `head`).
    #[allow(clippy::too_many_arguments)]
    fn layers(
        cx: &mut Self::Ctx<'_>,
        m: &LlamaModel,
        plan: &HybPlan,
        p: &HvPtrs,
        lay: &HybLayout,
        rows: usize,
        at: usize,
        head: bool,
    ) -> bool;
    /// Wait for what was queued; false = the device failed.
    fn finish(cx: &mut Self::Ctx<'_>) -> bool;
    /// A forward ran (true) or failed before any row did (false).
    fn note(_ok: bool) {}
}

/// The device data in the thread's context: one model's small tensors and scratch, and one
/// sequence's state.
struct Dev<B: HvBackend> {
    /// The [`HvModel::id`] whose data this is.
    model: u64,
    small: B::Buf<f32>,
    part: B::Buf<f32>,
    scratch: Option<(B::Buf<f32>, HybLayout)>,
    qscr: Option<B::Buf<u8>>,
    /// Every DeltaNet layer's conv then recurrent state, `ssm_floats` apart.
    ssm: B::Buf<f32>,
    /// Per attention slot: the f16 K and V mirrors, head-major `[nkv][cap][hd]`.
    km: Vec<B::Buf<u16>>,
    vm: Vec<B::Buf<u16>>,
    cap: usize,
    /// The sequence state `ssm` / the mirrors hold: (cache id, generation, positions,
    /// K/V cache address).
    seq: Option<(u64, u64, usize, usize)>,
    /// `ssm` as owed to that sequence's cache (shared with it).
    owed: Option<Arc<HvOwed>>,
}

impl<B: HvBackend> Dev<B> {
    /// `ssm` is about to be overwritten or freed: a cache still owed it gets a copy.
    fn release_owed(&mut self) {
        if let Some(o) = self.owed.take() {
            // One holder = no cache points at it (and only this context makes clones).
            if Arc::strong_count(&o) > 1 {
                o.spill();
            }
        }
    }
}

impl<B: HvBackend> Drop for Dev<B> {
    fn drop(&mut self) {
        self.release_owed();
    }
}

impl LlamaModel {
    /// Run the hybrid forward of `tokens` (or the pre-embedded `embeds` rows) at `pos0` on
    /// a host-visible device (SYCL, then Metal), the last row's logits into `logits`; false
    /// where neither applies (nothing changed: the host forward runs instead, from the same
    /// state).
    pub(super) fn hybrid_hv_forward(
        &self,
        tokens: &[i32],
        embeds: Option<&[f32]>,
        pos0: usize,
        kv: &mut KvCache,
        dn: &mut DeltaNetCache,
        logits: &mut [f32],
    ) -> bool {
        self.hybrid_hv_forward_on::<super::hybrid_sycl::Sycl>(tokens, embeds, pos0, kv, dn, logits)
            || self.hybrid_hv_forward_on::<super::hybrid_mlx::Mlx>(
                tokens, embeds, pos0, kv, dn, logits,
            )
    }

    fn hybrid_hv_forward_on<B: HvBackend>(
        &self,
        tokens: &[i32],
        embeds: Option<&[f32]>,
        pos0: usize,
        kv: &mut KvCache,
        dn: &mut DeltaNetCache,
        logits: &mut [f32],
    ) -> bool {
        let d = self.cfg.d_model;
        let n = embeds.map_or(tokens.len(), |e| e.len() / d);
        if n == 0
            || pos0 + n > kv.max_ctx
            || !B::enabled()
            || accel::spec_active()
            || accel::pipeline_active()
            || debug_hybrid_enabled()
            || dump_acts_dir().is_some()
            || no_rope_enabled()
            || no_qgate_enabled()
        {
            return false;
        }
        let Some(model) = B::cell(self)
            .get_or_init(|| {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                let plan = self.hyb_plan(B::fits)?;
                tracing::info!(
                    arch = %self.cfg.arch,
                    backend = B::NAME,
                    layers = plan.n_main,
                    deltanet_layers = plan.n_ssm,
                    "hybrid: device-resident forward"
                );
                Some(HvModel {
                    id: NEXT.fetch_add(1, Ordering::Relaxed),
                    plan,
                    failed: AtomicBool::new(false),
                    proven: AtomicBool::new(false),
                })
            })
            .as_ref()
        else {
            return false;
        };
        let plan = &model.plan;
        if model.failed.load(Ordering::Relaxed)
            || (accel::n_gpu_layers() as usize) < plan.n_main
            || !self.hyb_host_kv_ok(plan, kv)
        {
            return false;
        }
        // The rows are embedded (and a head the device does not take runs) out here: those
        // may use the device through the thread's context, which the forward holds.
        let own;
        let rows = match embeds {
            Some(e) => e,
            None => {
                own = self.embed_tokens(tokens);
                &own[..]
            }
        };
        // `model bench --no-head`: a prompt's prefill computes no logits.
        let _nh = accel::no_head_scope(n);
        if accel::head_skipped() {
            logits.fill(0.0);
        }
        let mut last_x = Vec::new();
        let r = B::with_ctx(|cx, slot| {
            self.hyb_hv_run::<B>(model, cx, slot, rows, pos0, kv, dn, logits, &mut last_x)
        });
        match r {
            Some(Ok(head_done)) => {
                model.proven.store(true, Ordering::Relaxed);
                if !head_done && !accel::head_skipped() {
                    let v = self.cfg.vocab_size;
                    let head_w = self
                        .weights
                        .output
                        .as_ref()
                        .unwrap_or(&self.weights.token_embd);
                    super::matvec_tensor_dispatch(head_w, &last_x, &mut logits[..v], v, d);
                }
                B::note(true);
                true
            }
            Some(Err(done)) if done > 0 => {
                // Part ran (its state and K/V are on the host): the host runs the rest.
                model.failed.store(true, Ordering::Relaxed);
                dn.hv.owed = None;
                tracing::warn!(
                    arch = %self.cfg.arch,
                    backend = B::NAME,
                    pos = pos0 + done,
                    "hybrid: device forward failed; the sequence continues on the host"
                );
                let rest_tokens = if embeds.is_none() {
                    &tokens[done..]
                } else {
                    &[][..]
                };
                let rest_embeds = embeds.map(|e| &e[done * d..]);
                let l = self.forward_prefill_hybrid_impl(
                    rest_tokens,
                    rest_embeds,
                    (pos0 + done) as u32,
                    kv,
                    dn,
                    None,
                );
                logits[..l.len()].copy_from_slice(&l);
                true
            }
            Some(Err(_)) => {
                model.failed.store(true, Ordering::Relaxed);
                B::note(false);
                // Still owed = the failed chunk continued a state that ran ahead on the
                // device, and may have changed it: the host holds it as of its last sync.
                if dn.hv.owed.take().is_some() {
                    tracing::warn!(
                        backend = B::NAME,
                        "hybrid: device state lost with the failed forward; the sequence \
                         continues from its last host copy"
                    );
                }
                tracing::warn!(
                    arch = %self.cfg.arch,
                    backend = B::NAME,
                    "hybrid: device forward failed; running on the host"
                );
                false
            }
            None => false,
        }
    }

    /// The forward of the embedded `rows` on the thread's device data (`slot`): `Ok` = every
    /// row ran (state and K/V written back) and the logits are in `logits` (`true`) or the
    /// last row's hidden state in `last_x` for the host head (`false`); `Err(done)` = the
    /// first `done` rows ran and are on the host.
    #[allow(clippy::too_many_arguments)]
    fn hyb_hv_run<B: HvBackend>(
        &self,
        model: &HvModel,
        cx: &mut B::Ctx<'_>,
        slot: &mut Option<Box<dyn Any>>,
        rows_in: &[f32],
        pos0: usize,
        kv: &mut KvCache,
        dn: &mut DeltaNetCache,
        logits: &mut [f32],
        last_x: &mut Vec<f32>,
    ) -> Option<Result<bool, usize>> {
        let plan = &model.plan;
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let n = rows_in.len() / d;
        // This model's device data, (re)built where the slot holds another's.
        if slot
            .as_ref()
            .and_then(|b| b.downcast_ref::<Dev<B>>())
            .is_none_or(|dv| dv.model != model.id)
        {
            *slot = None;
            let mut small = B::alloc::<f32>(cx, plan.small.len())?;
            small.as_mut_slice()[..plan.small.len()].copy_from_slice(&plan.small);
            let part = B::alloc::<f32>(cx, B::part_floats(cfg.n_heads, cfg.head_dim))?;
            let ssm = B::alloc::<f32>(cx, plan.n_ssm * plan.ssm_floats)?;
            *slot = Some(Box::new(Dev::<B> {
                model: model.id,
                small,
                part,
                scratch: None,
                qscr: None,
                ssm,
                km: Vec::new(),
                vm: Vec::new(),
                cap: 0,
                seq: None,
                owed: None,
            }));
        }
        let dev = slot.as_mut()?.downcast_mut::<Dev<B>>()?;
        // Scratch for this call's rows (one row, or up to ROWS).
        let rows = if n <= 1 { 1 } else { ROWS };
        if dev.scratch.as_ref().is_none_or(|(_, l)| l.rows < rows) {
            dev.scratch = None;
            dev.qscr = None;
            let lay = self.hyb_layout(plan, rows);
            let buf = B::alloc::<f32>(cx, lay.total)?;
            let kmax = d
                .max(cfg.d_ff)
                .max(plan.n_v * plan.vd)
                .max(cfg.n_heads * cfg.head_dim);
            dev.qscr = Some(B::alloc::<u8>(cx, B::qscr_bytes(kmax, rows))?);
            dev.scratch = Some((buf, lay));
        }
        // K/V mirrors with room for `pos0 + n` (a grown one starts empty: re-seeded below).
        let need = pos0 + n;
        if !plan.slot_geo.is_empty() && dev.cap < need {
            let cap = need.max(dev.cap * 2).max(1024).min(kv.max_ctx).max(need);
            // Empty until every slot is allocated (a failure leaves no partial set).
            dev.km.clear();
            dev.vm.clear();
            dev.cap = 0;
            dev.seq = None;
            for &(nkv, hd) in &plan.slot_geo {
                dev.km.push(B::alloc::<u16>(cx, nkv * cap * hd)?);
                dev.vm.push(B::alloc::<u16>(cx, nkv * cap * hd)?);
            }
            dev.cap = cap;
        }
        let kv_addr = kv as *const KvCache as usize;
        if dev.seq != Some((dn.hv.id, dn.hv.gen, pos0, kv_addr)) {
            dev.seq = None;
            // The latest state to the host (another context's, or this one's from another
            // position), then this context's memory let go of, then seeded.
            sync_to_host(dn);
            dev.release_owed();
            if !self.hyb_hv_seed::<B>(plan, dev, kv, dn, pos0) {
                return None;
            }
        }
        let lazy = model.proven.load(Ordering::Relaxed);
        let head_w = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let (buf, lay) = dev.scratch.as_mut()?;
        let lay = *lay;
        let p = HvPtrs {
            small: dev.small.ptr(),
            scr: buf.ptr(),
            ssm: dev.ssm.ptr(),
            ssm_floats: plan.ssm_floats,
            conv_floats: (plan.conv_k - 1) * plan.c,
            km: dev.km.iter_mut().map(|b| b.ptr()).collect(),
            vm: dev.vm.iter_mut().map(|b| b.ptr()).collect(),
            cap: dev.cap,
            qbytes: dev.qscr.as_ref().map_or(0, |q| q.as_slice().len()),
            qscr: dev.qscr.as_mut().map_or(std::ptr::null_mut(), |q| q.ptr()),
            part: dev.part.ptr(),
        };
        let mut done = 0;
        let mut head_done = false;
        while done < n {
            let m = (n - done).min(lay.rows);
            let last = done + m == n;
            let at = pos0 + done;
            // The chunk's rows into the residual.
            buf.as_mut_slice()[lay.h..lay.h + m * d]
                .copy_from_slice(&rows_in[done * d..(done + m) * d]);
            let head = last && !accel::head_skipped() && B::fits(head_w, d);
            let tf = prof::fwd_begin_with(
                || {
                    B::finish(cx);
                },
                B::NAME,
                m,
            );
            let queued = B::layers(cx, self, plan, &p, &lay, m, at, head);
            // Whatever was queued runs to the end before anything here is read or reused.
            let synced = B::finish(cx);
            prof::finish_with(|| {}, tf, B::NAME, m);
            if !(queued && synced) {
                dev.seq = None;
                return Some(Err(done));
            }
            let sl = buf.as_slice();
            // K/V rows into the host cache, the state into the host DeltaNet cache.
            self.hyb_drain(
                plan,
                kv,
                &sl[lay.st..lay.st + m * lay.sst],
                &vec![false; plan.slot_geo.len()],
                m,
                at,
            );
            if last && lazy {
                // Owed: the cache takes it back where the host needs it (`sync_to_host`).
                let p = dev.ssm.as_slice().as_ptr();
                let o = dev.owed.get_or_insert_with(|| {
                    Arc::new(HvOwed {
                        st: Mutex::new(OwedAt::Device(p)),
                        sf: plan.ssm_floats,
                        n_ssm: plan.n_ssm,
                    })
                });
                dn.hv.owed = Some(o.clone());
            } else {
                hyb_hv_state_out(dev.ssm.as_slice(), dn, plan.ssm_floats, plan.n_ssm);
                dn.hv.owed = None;
            }
            done += m;
            kv.seq_len = pos0 + done;
            if last {
                let v = cfg.vocab_size;
                if head {
                    logits[..v].copy_from_slice(&sl[lay.logits..lay.logits + v]);
                    head_done = true;
                } else if !accel::head_skipped() {
                    *last_x = sl[lay.x..lay.x + d].to_vec();
                }
            }
        }
        dev.seq = Some((dn.hv.id, dn.hv.gen, pos0 + n, kv_addr));
        Some(Ok(head_done))
    }

    /// Seed the device copy from the host: every DeltaNet layer's conv and recurrent
    /// state, and the attention layers' K/V rows `< len` into the mirrors.
    fn hyb_hv_seed<B: HvBackend>(
        &self,
        plan: &HybPlan,
        dev: &mut Dev<B>,
        kv: &mut KvCache,
        dn: &DeltaNetCache,
        len: usize,
    ) -> bool {
        let ssm = dev.ssm.as_mut_slice();
        let mut at = 0usize;
        for l in dn.layers.iter().take(plan.n_main) {
            if l.recurrent_state.is_empty() {
                continue;
            }
            let (c, r) = (l.conv_state.len(), l.recurrent_state.len());
            if c + r != plan.ssm_floats || at + c + r > ssm.len() {
                return false;
            }
            ssm[at..at + c].copy_from_slice(&l.conv_state);
            ssm[at + c..at + c + r].copy_from_slice(&l.recurrent_state);
            at += plan.ssm_floats;
        }
        if len == 0 || plan.slot_geo.is_empty() {
            return true;
        }
        let cap = dev.cap;
        let (km, vm) = (&mut dev.km, &mut dev.vm);
        self.hyb_seed_kv(plan, kv, len, |slot, half, h, rows| {
            let hd = plan.slot_geo[slot].1;
            let dst = if half == 0 {
                &mut km[slot]
            } else {
                &mut vm[slot]
            };
            let o = h * cap * hd;
            match dst.as_mut_slice().get_mut(o..o + rows.len()) {
                Some(d) => {
                    d.copy_from_slice(rows);
                    true
                }
                None => false,
            }
        })
    }
}

/// A device state (`ssm`: `n_ssm` layers `sf` floats apart, after a sync) into the host
/// DeltaNet cache: 2 MiB a Qwen3.5-4B layer, so a layer a task across the pool. Each
/// layer's state sits at `i * sf` (the seed's layout; it checks `c + r == sf`).
fn hyb_hv_state_out(ssm: &[f32], dn: &mut DeltaNetCache, sf: usize, n_ssm: usize) {
    use rayon::prelude::*;
    let layers: Vec<_> = dn
        .layers
        .iter_mut()
        .filter(|l| !l.recurrent_state.is_empty())
        .take(n_ssm)
        .collect();
    layers.into_par_iter().enumerate().for_each(|(i, l)| {
        let at = i * sf;
        let (c, r) = (l.conv_state.len(), l.recurrent_state.len());
        if c + r == sf && at + sf <= ssm.len() {
            l.conv_state.copy_from_slice(&ssm[at..at + c]);
            l.recurrent_state.copy_from_slice(&ssm[at + c..at + sf]);
        }
    });
}
