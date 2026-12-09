//! The SYCL device-resident form of the hybrid forward (Gated DeltaNet + gated attention:
//! `qwen35`, dense FFN) — the layers of [`LlamaModel::hyb_layers`] (`hybrid_ops.rs`, shared
//! with the CUDA forward) as ops on the SYCL queue: the decode / prefill blocks' matvecs,
//! GEMMs (int8 where their verdicts say) and flash kernels, plus the hybrid's own kernels
//! (`rsl_hyb_*` in rsl_kernels.cpp: conv + SiLU, the delta rule a row at a time or as
//! 32-row chunks, the gated norm, the attention's partial RoPE and output gate). A forward
//! queues every op of a chunk on the in-order queue and syncs once.
//!
//! The host forward ran a SYCL GPU one projection at a time, with host I/O around each and
//! the conv, delta rule, norms and attention on the CPU: Qwen3.5-4B Q4_K_S on an Iris Xe
//! prefilled 512 tokens in ~14 s and decoded ~3.6 tok/s that way (llama.cpp SYCL: ~7.1 s,
//! ~6.9 tok/s).
//!
//! State: the device data lives in the thread's USM context (the SYCL context is per
//! thread, and a server request may run on any blocking thread), so the device is never
//! the only holder of a sequence's state: after every chunk the recurrent and conv state
//! is copied back into the host [`DeltaNetCache`] and the attention layers' K/V rows into
//! the host cache. The device copy is kept for the next call, which reuses it where it
//! continues exactly that state on the same thread ([`SeqTag`]: the cache's id, a
//! generation bumped by every host write, the position and the K/V cache); else it is
//! re-seeded from the host. Scope as the CUDA forward's (`hybrid_dev.rs`).

use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rustllama_kernels_sycl as sk;
use rustllama_tensor::Tensor;

use super::hybrid_ops::{AttnPostArgs, DeltaArgs, HybLayout, HybOps, HybPlan};
use super::{
    debug_hybrid_enabled, dump_acts_dir, no_qgate_enabled, no_rope_enabled, DeltaNetCache, KvCache,
    LlamaModel,
};
use crate::accel::{self, SyclHybCtx};
use crate::dev_seq::Off;

/// Rows a forward runs at a time (the CUDA forward's 512 would be ~170 MB of scratch for
/// Qwen3.5-4B in an iGPU's shared memory; at 256 the prefill GEMMs still read each weight
/// once a few hundred tokens).
const ROWS: usize = 256;

/// A [`DeltaNetCache`]'s identity for the SYCL forward's device copy: the cache's id and
/// a generation every host write bumps.
#[derive(Debug)]
pub struct SeqTag {
    id: u64,
    gen: u64,
}

impl SeqTag {
    pub(super) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        SeqTag {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            gen: 0,
        }
    }

    /// The host state changed (or is about to): a device copy no longer continues it.
    pub(super) fn host_wrote(&mut self) {
        self.gen += 1;
    }
}

/// The SYCL forward's per-model data (decided once).
pub(crate) struct SyclHybModel {
    plan: HybPlan,
    /// A forward failed on the device: later requests stay on the host.
    failed: AtomicBool,
}

type Buf<T> = sk::SyclSharedBuffer<'static, T>;

/// The device data in the thread's USM context: one model's small tensors and scratch,
/// and one sequence's state.
struct Dev {
    /// The [`SyclHybModel`] (address) whose data this is.
    model: usize,
    small: Buf<f32>,
    part: Buf<f32>,
    scratch: Option<(Buf<f32>, HybLayout)>,
    qscr: Option<Buf<u8>>,
    /// Every DeltaNet layer's conv then recurrent state, `ssm_floats` apart.
    ssm: Buf<f32>,
    /// Per attention slot: the f16 K and V mirrors, head-major `[nkv][cap][hd]`.
    km: Vec<Buf<u16>>,
    vm: Vec<Buf<u16>>,
    cap: usize,
    /// The sequence state `ssm` / the mirrors hold: (cache id, generation, positions,
    /// K/V cache address).
    seq: Option<(u64, u64, usize, usize)>,
}

/// Allocate `n` shared-USM elements on `stream`.
fn alloc<T: Copy>(stream: &sk::SyclStream, n: usize) -> Option<Buf<T>> {
    let b = sk::SyclSharedBuffer::<T>::alloc(stream, n.max(1)).ok()?;
    // SAFETY: the `'static` is the context's lie (see `accel::with_sycl_hyb`): the buffer
    // lives in the context's hybrid slot, which is dropped before the context's stream.
    Some(unsafe { std::mem::transmute::<sk::SyclSharedBuffer<'_, T>, Buf<T>>(b) })
}

/// The ops of [`HybOps`] on one forward's queue.
struct SyclOps<'a, 'c> {
    cx: &'a mut SyclHybCtx<'c>,
    small: *const f32,
    scr: *mut f32,
    ssm: *mut f32,
    ssm_floats: usize,
    conv_floats: usize,
    km: Vec<*mut u16>,
    vm: Vec<*mut u16>,
    cap: usize,
    qscr: *mut std::ffi::c_void,
    qbytes: usize,
    part: *mut f32,
    w8a8: u32,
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
}

impl HybOps for SyclOps<'_, '_> {
    fn small(&self, off: Off) -> *const f32 {
        // SAFETY: `off` is a plan offset into the uploaded small buffer.
        unsafe { self.small.add(off) }
    }

    fn sp(&self, off: Off) -> *mut f32 {
        // SAFETY: `off` is a layout offset into the scratch.
        unsafe { self.scr.add(off) }
    }

    fn ssm(&self, idx: usize) -> (*mut f32, *mut f32) {
        // SAFETY: `idx` < n_ssm, the buffer holds n_ssm states.
        unsafe {
            let base = self.ssm.add(idx * self.ssm_floats);
            (base, base.add(self.conv_floats))
        }
    }

    fn kv(&self, slot: usize) -> (*mut u16, *mut u16, usize) {
        (self.km[slot], self.vm[slot], self.cap)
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
        Self::ok(unsafe {
            sk::hyb_rmsnorm(
                self.cx.stream(),
                x as *mut f32,
                std::ptr::null(),
                w,
                y,
                n,
                d,
                eps,
            )
        })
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
        Self::ok(unsafe { sk::hyb_rmsnorm(self.cx.stream(), h, x, w, x, n, d, eps) })
    }

    fn add(&mut self, h: *mut f32, x: *const f32, len: usize) -> bool {
        Self::ok(unsafe { sk::hyb_add(self.cx.stream(), h, x, len) })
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
        Self::ok(unsafe {
            sk::hyb_mm(
                self.cx.stream(),
                &v,
                x,
                k,
                n,
                false,
                self.w8a8,
                self.qscr,
                self.qbytes,
            )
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
        Self::ok(unsafe {
            sk::hyb_swiglu(
                self.cx.stream(),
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
                self.w8a8,
                self.qscr,
                self.qbytes,
            )
        })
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
                self.part,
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

impl LlamaModel {
    /// Run the hybrid forward of `tokens` (or the pre-embedded `embeds` rows) at `pos0` on
    /// the SYCL device, the last row's logits into `logits`; false where it does not apply
    /// (nothing changed: the host forward runs instead, from the same state).
    pub(super) fn hybrid_sycl_forward(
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
            || !accel::sycl_hyb_enabled()
            || accel::spec_active()
            || accel::pipeline_active()
            || debug_hybrid_enabled()
            || dump_acts_dir().is_some()
            || no_rope_enabled()
            || no_qgate_enabled()
        {
            return false;
        }
        let Some(model) = self
            .hyb_sycl
            .get_or_init(|| {
                let plan = self.hyb_plan(accel::sycl_hyb_fits)?;
                tracing::info!(
                    arch = %self.cfg.arch,
                    layers = plan.n_main,
                    deltanet_layers = plan.n_ssm,
                    "hybrid: SYCL device-resident forward"
                );
                Some(SyclHybModel {
                    plan,
                    failed: AtomicBool::new(false),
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
        // may use the SYCL device through the thread's USM context, which the forward holds.
        let own;
        let rows = match embeds {
            Some(e) => e,
            None => {
                own = self.embed_tokens(tokens);
                &own[..]
            }
        };
        let mut last_x = Vec::new();
        let r = accel::with_sycl_hyb(|cx, slot| {
            self.hyb_sycl_run(model, cx, slot, rows, pos0, kv, dn, logits, &mut last_x)
        });
        match r {
            Some(Ok(head_done)) => {
                if !head_done {
                    let v = self.cfg.vocab_size;
                    let head_w = self
                        .weights
                        .output
                        .as_ref()
                        .unwrap_or(&self.weights.token_embd);
                    super::matvec_tensor_dispatch(head_w, &last_x, &mut logits[..v], v, d);
                }
                accel::note_sycl_success();
                true
            }
            Some(Err(done)) if done > 0 => {
                // Part ran (its state and K/V are on the host): the host runs the rest.
                model.failed.store(true, Ordering::Relaxed);
                tracing::warn!(
                    arch = %self.cfg.arch,
                    pos = pos0 + done,
                    "hybrid: SYCL device forward failed; the sequence continues on the host"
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
                accel::note_sycl_failure();
                tracing::warn!(arch = %self.cfg.arch, "hybrid: SYCL device forward failed; running on the host");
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
    fn hyb_sycl_run(
        &self,
        model: &SyclHybModel,
        cx: &mut SyclHybCtx<'_>,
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
        let maddr = model as *const SyclHybModel as usize;
        // This model's device data, (re)built where the slot holds another's.
        if slot
            .as_ref()
            .and_then(|b| b.downcast_ref::<Dev>())
            .is_none_or(|dv| dv.model != maddr)
        {
            *slot = None;
            let stream = cx.stream();
            let mut small = alloc::<f32>(stream, plan.small.len())?;
            small.as_mut_slice().copy_from_slice(&plan.small);
            let part = alloc::<f32>(stream, sk::hyb_attn_part_floats(cfg.n_heads, cfg.head_dim))?;
            let ssm = alloc::<f32>(stream, plan.n_ssm * plan.ssm_floats)?;
            *slot = Some(Box::new(Dev {
                model: maddr,
                small,
                part,
                scratch: None,
                qscr: None,
                ssm,
                km: Vec::new(),
                vm: Vec::new(),
                cap: 0,
                seq: None,
            }));
        }
        let dev = slot.as_mut()?.downcast_mut::<Dev>()?;
        let stream = cx.stream();
        // Scratch for this call's rows (one row, or up to ROWS).
        let rows = if n <= 1 { 1 } else { ROWS };
        if dev.scratch.as_ref().is_none_or(|(_, l)| l.rows < rows) {
            dev.scratch = None;
            dev.qscr = None;
            let lay = self.hyb_layout(plan, rows);
            let buf = alloc::<f32>(stream, lay.total)?;
            let kmax = d
                .max(cfg.d_ff)
                .max(plan.n_v * plan.vd)
                .max(cfg.n_heads * cfg.head_dim);
            let qb = sk::hyb_qscr_bytes(kmax, rows);
            dev.qscr = Some(alloc::<u8>(stream, qb)?);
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
                dev.km.push(alloc::<u16>(stream, nkv * cap * hd)?);
                dev.vm.push(alloc::<u16>(stream, nkv * cap * hd)?);
            }
            dev.cap = cap;
        }
        let kv_addr = kv as *const KvCache as usize;
        if dev.seq != Some((dn.sycl.id, dn.sycl.gen, pos0, kv_addr)) {
            dev.seq = None;
            if !self.hyb_sycl_seed(plan, dev, kv, dn, pos0) {
                return None;
            }
        }
        let (buf, lay) = dev.scratch.as_mut()?;
        let lay = *lay;
        let scr = buf.as_mut_ptr();
        let w8a8 = accel::sycl_prefill_w8a8_codes();
        let qbytes = dev.qscr.as_ref().map_or(0, |q| q.len());
        let mut done = 0;
        let mut head_done = false;
        while done < n {
            let m = (n - done).min(lay.rows);
            let last = done + m == n;
            let at = pos0 + done;
            // The chunk's rows into the residual.
            buf.as_mut_slice()[lay.h..lay.h + m * d]
                .copy_from_slice(&rows_in[done * d..(done + m) * d]);
            let head_w = self
                .weights
                .output
                .as_ref()
                .unwrap_or(&self.weights.token_embd);
            let head = last && accel::sycl_hyb_fits(head_w, d);
            let mut ops = SyclOps {
                cx: &mut *cx,
                small: dev.small.as_ptr(),
                scr,
                ssm: dev.ssm.as_mut_ptr(),
                ssm_floats: plan.ssm_floats,
                conv_floats: (plan.conv_k - 1) * plan.c,
                km: dev.km.iter_mut().map(|b| b.as_mut_ptr()).collect(),
                vm: dev.vm.iter_mut().map(|b| b.as_mut_ptr()).collect(),
                cap: dev.cap,
                qscr: dev.qscr.as_mut().map_or(std::ptr::null_mut(), |q| {
                    q.as_mut_ptr() as *mut std::ffi::c_void
                }),
                qbytes,
                part: dev.part.as_mut_ptr(),
                w8a8,
                chunk_min: chunk_min(),
            };
            let queued = self.hyb_layers(plan, &mut ops, &lay, m, at, head);
            // Whatever was queued runs to the end before anything here is read or reused.
            let synced = sk::hyb_wait(cx.stream()).is_ok();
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
            hyb_sycl_state_out(dev.ssm.as_slice(), dn, plan);
            done += m;
            kv.seq_len = pos0 + done;
            if last {
                let v = cfg.vocab_size;
                if head {
                    logits[..v].copy_from_slice(&sl[lay.logits..lay.logits + v]);
                    head_done = true;
                } else {
                    *last_x = sl[lay.x..lay.x + d].to_vec();
                }
            }
        }
        dev.seq = Some((dn.sycl.id, dn.sycl.gen, pos0 + n, kv_addr));
        Some(Ok(head_done))
    }

    /// Seed the device copy from the host: every DeltaNet layer's conv and recurrent
    /// state, and the attention layers' K/V rows `< len` into the mirrors.
    fn hyb_sycl_seed(
        &self,
        plan: &HybPlan,
        dev: &mut Dev,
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

/// The device state (`ssm`, after a sync) into the host DeltaNet cache.
fn hyb_sycl_state_out(ssm: &[f32], dn: &mut DeltaNetCache, plan: &HybPlan) {
    let mut at = 0usize;
    for l in dn
        .layers
        .iter_mut()
        .filter(|l| !l.recurrent_state.is_empty())
        .take(plan.n_ssm)
    {
        let (c, r) = (l.conv_state.len(), l.recurrent_state.len());
        l.conv_state.copy_from_slice(&ssm[at..at + c]);
        l.recurrent_state.copy_from_slice(&ssm[at + c..at + c + r]);
        at += c + r;
    }
}
