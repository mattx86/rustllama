//! The CUDA device-resident form of the hybrid forward (Gated DeltaNet + gated attention:
//! `qwen35`, dense FFN). The host forward ([`LlamaModel::forward_one_hybrid`] /
//! `forward_prefill_hybrid_impl`) runs every projection through the GPU dispatch with host
//! I/O around each and the delta rule on the CPU, a token at a time over a ~2 MiB state a
//! head: Qwen3.5-4B Q4_K_S on an RTX 3070 Ti prefilled 512 tokens in ~5.5 s and decoded
//! ~48 tok/s that way (llama.cpp: ~91 ms, ~146 tok/s). Here the residual, every layer's
//! projections, the conv, the delta rule, the norms, RoPE and attention stay on the GPU,
//! and the host embeds the tokens and reads the last row's logits. The layers themselves
//! are [`LlamaModel::hyb_layers`] (`hybrid_ops.rs`, shared with the SYCL and Metal
//! forwards, `hybrid_hv.rs`); this file holds the CUDA ops under them ([`CudaHyb`]), the
//! sequence's device state, the decode step graph and the async K/V drain.
//!
//! State lives with the sequence's caches. A [`HybState`] in the [`DeltaNetCache`] holds
//! each DeltaNet layer's conv and recurrent state on the device, and an f16 mirror of the
//! attention layers' K/V. The recurrent state is the device's while it runs ahead of the
//! host copy ([`HybState::owns`]): [`DeltaNetCache::sync_from_device`] (every snapshot /
//! anchor point the engines have) brings it back, and the host forward takes it back
//! before it runs ([`take_to_host`]). K/V rows go to the host cache in each forward (a
//! hybrid has few attention layers: Qwen3.5-4B's eight write 64 KB a token), so the host
//! K/V cache is always current when it returns: in decode after the step, in prefill each
//! attention layer's rows as the next layers run (the main path's async drain,
//! `CudaMatvecCache::drain_kv_rows_async`: a side stream into a pinned bounce, a helper
//! thread into the slabs, joined before the forward returns — the in-line drain after the
//! chunk was ~11 ms of a 512-token prefill). A forward whose caches the state does not continue
//! (another position, another K/V cache, a host write since) re-seeds the device from the
//! host first.
//!
//! The delta rule runs a block a (v head, 32 state columns), each warp holding 32 rows of
//! those columns in registers across the chunk's rows (`hyb_delta_rule_mw_kernel`), so the
//! state is read and written once a launch, not once a token; a row's norms and scalars
//! are computed a row ahead, off the state's dependency chain. In prefill (64+ rows, the
//! `hyb:delta_chunked` verdict) it runs as 32-row chunks instead (`hyb_dr_prep_kernel` +
//! `hyb_dr_scan_kernel`, the UT / WY form, scratch in the FFN's dead gate / up rows): the
//! per-row kernel waited on a barrier and two reductions every row.
//!
//! Scope: dense-FFN hybrids without the Prism Hadamard rotation, every matrix a packed
//! quant the CUDA cache runs, key heads of 64 or 128, attention heads up to 256 wide (a
//! multiple of 32), a conv of 2..=5 taps, an f32 or f16 host K/V cache. Everything else
//! (MoE hybrids, the speculative / MTP paths, a pipeline split, partial offload) stays on
//! the host forward. `RUSTLLAMA_HYBRID_DEVICE=0|1` overrides the gate (default: the f16
//! tensor-core prefill and f16 K/V decode verdicts, as the generic per-layer forward's).

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use rustllama_kernels_cuda as ck;
use rustllama_tensor::Tensor;

use super::hybrid_ops::{AttnPostArgs, DeltaArgs, HybLayout, HybOps, HybPlan, ROWS};
use super::{
    debug_hybrid_enabled, dump_acts_dir, no_qgate_enabled, no_rope_enabled, DeltaNetCache, KvCache,
    KvLayer, LlamaModel,
};
use crate::accel::{self, CudaSeq};
use crate::dev_seq::{
    bytes_of, bytes_of_mut, graph_on, head_after_step, head_logits, prof, upload_rows, DevKv, Off,
    StepGraph,
};

/// A chunk's input rows: already embedded (an image's, a caller's), or token ids whose
/// rows are looked up on the device.
#[derive(Clone, Copy)]
enum HybIn<'a> {
    Rows(&'a [f32]),
    Tokens(&'a [i32]),
}

/// A prefill's per-attention-layer K/V hand-off: `(cache, layer, slot, staging)` once a
/// layer's rows are staged (head-major K then V, `[heads][n][head_dim]` each).
type KvDrainFn<'a> = &'a mut dyn FnMut(&mut ck::CudaMatvecCache, usize, usize, *const f32);

/// The model's device-side constants and scratch.
pub(crate) struct HybDev {
    plan: HybPlan,
    /// The plan's small tensors on the device.
    small: ck::DevBuf,
    head_dev: bool,
    scratch: Mutex<Option<Scratch>>,
    /// A forward failed on the device: later requests stay on the host.
    failed: AtomicBool,
    /// A prefill / a decode step ran through once: a later failure is a device fault, not
    /// a launch the device refuses, so the state is not backed up before each.
    proven: [AtomicBool; 2],
}

/// Activation scratch for up to `lay.rows` rows.
struct Scratch {
    buf: ck::DevBuf,
    lay: HybLayout,
}

impl Scratch {
    fn p(&self, off: Off) -> *mut f32 {
        self.buf.at::<f32>(off)
    }
}

/// A sequence's device state (in its [`DeltaNetCache`]).
pub struct HybState {
    /// The attention layers' f16 K/V mirror (a slot each).
    kv: DevKv,
    /// Each DeltaNet layer's conv state then recurrent state, [`HybPlan::ssm_floats`] apart.
    ssm: Option<ck::DevBuf>,
    /// A copy of `ssm` from before a forward not yet proven on this model, restored if it
    /// fails part-way (the state is not append-only, as K/V is).
    backup: Option<ck::DevBuf>,
    /// DeltaNet layers in `ssm` (the first that many of the host cache's).
    n_ssm: usize,
    /// Positions the device state has consumed.
    len: usize,
    /// The host K/V cache whose rows the mirror holds (its address).
    kv_addr: usize,
    /// The device state equals the host's, or runs ahead of it.
    valid: bool,
    /// The device's recurrent state runs ahead of the host copy.
    owns: bool,
}

impl std::fmt::Debug for HybState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HybState")
            .field("len", &self.len)
            .field("valid", &self.valid)
            .field("owns", &self.owns)
            .finish()
    }
}

/// Whether the device forward may run (`RUSTLLAMA_HYBRID_DEVICE=0|1` overrides).
fn hybrid_device_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        accel::env_override("RUSTLLAMA_HYBRID_DEVICE").unwrap_or_else(accel::cuda_seq_attn_verdicts)
    })
}

/// The host is about to read or write `dn`'s state: bring a device state that runs ahead
/// back first, and mark the device copy stale (it is re-seeded before the next device
/// forward).
pub(super) fn take_to_host(dn: &mut DeltaNetCache) {
    super::hybrid_hv::sync_to_host(dn);
    dn.hv.host_wrote();
    sync_to_host(dn);
    if let Some(st) = dn.dev.as_mut() {
        st.valid = false;
    }
}

/// The host's state was overwritten (reset, restore): the device copy is stale.
pub(super) fn host_wrote(dn: &mut DeltaNetCache) {
    dn.hv.host_wrote();
    if let Some(st) = dn.dev.as_mut() {
        st.valid = false;
        st.owns = false;
    }
}

/// Bring a device state that runs ahead of the host copy back into it (the device copy
/// stays valid: the two are equal after). A device that cannot be read back loses the
/// sequence.
pub(super) fn sync_to_host(dn: &mut DeltaNetCache) {
    let Some(st) = dn.dev.as_mut() else {
        return;
    };
    if !st.owns {
        return;
    }
    let Some(buf) = st.ssm.as_ref() else {
        st.owns = false;
        return;
    };
    let Some(mut seq) = accel::cuda_seq() else {
        panic!("hybrid: the sequence's DeltaNet state is on a CUDA device that cannot be reached");
    };
    let g = seq.cache();
    let mut at = 0usize;
    for l in dn
        .layers
        .iter_mut()
        .filter(|l| !l.recurrent_state.is_empty())
        .take(st.n_ssm)
    {
        let ok = g.dev_download(buf, at * 4, bytes_of_mut(&mut l.conv_state))
            && g.dev_download(
                buf,
                (at + l.conv_state.len()) * 4,
                bytes_of_mut(&mut l.recurrent_state),
            );
        if !ok {
            panic!(
                "hybrid: the sequence's DeltaNet state could not be read back from the CUDA device"
            );
        }
        at += l.conv_state.len() + l.recurrent_state.len();
    }
    st.owns = false;
    // The host copy changed under the resident decode step's device copy.
    accel::delta_net_invalidate_device();
}

impl LlamaModel {
    /// Whether this model's layers are ones the device forward runs (see the module doc),
    /// and their small tensors uploaded.
    fn hyb_dev_build(&self, seq: &mut CudaSeq) -> Option<HybDev> {
        let cfg = &self.cfg;
        // A packed quant the CUDA cache runs, its K a whole number of the format's blocks.
        let plan = self.hyb_plan(accel::cuda_dev_fits)?;
        let g = seq.cache();
        let small = g.dev_alloc(plan.small.len() * 4)?;
        if !g.dev_upload(&small, 0, bytes_of(&plan.small))
            || (!plan.slot_geo.is_empty()
                && !g.ensure_decode_attn_scratch(cfg.n_heads, cfg.head_dim))
        {
            return None;
        }
        let head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let head_dev = accel::cuda_dev_fits(head, cfg.d_model);
        tracing::info!(
            arch = %cfg.arch,
            layers = plan.n_main,
            deltanet_layers = plan.n_ssm,
            head_on_device = head_dev,
            "hybrid: CUDA device-resident forward"
        );
        Some(HybDev {
            plan,
            small,
            head_dev,
            scratch: Mutex::new(None),
            failed: AtomicBool::new(false),
            proven: [AtomicBool::new(false), AtomicBool::new(false)],
        })
    }

    /// The scratch for `n` rows (grown to [`ROWS`] on the first multi-row call).
    fn hyb_scratch<'s>(
        &self,
        dev: &HybDev,
        seq: &mut CudaSeq,
        sc: &'s mut Option<Scratch>,
        n: usize,
    ) -> Option<&'s Scratch> {
        if sc.as_ref().is_none_or(|s| s.lay.rows < n) {
            *sc = None;
            let lay = self.hyb_layout(&dev.plan, if n <= 1 { 1 } else { ROWS });
            let buf = seq.cache().dev_alloc(lay.total * 4)?;
            *sc = Some(Scratch { buf, lay });
        }
        sc.as_ref()
    }

    /// Run the hybrid forward of `tokens` (or the pre-embedded `embeds` rows) at `pos0` on
    /// the device, the last row's logits into `logits`; false where it does not apply (the
    /// host forward runs instead, from the same state).
    pub(super) fn hybrid_dev_forward(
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
            || !hybrid_device_on()
            || !accel::cuda_active()
            || accel::spec_active()
            || accel::pipeline_active()
            || debug_hybrid_enabled()
            || dump_acts_dir().is_some()
            || no_rope_enabled()
            || no_qgate_enabled()
        {
            return false;
        }
        let Some(mut seq) = accel::cuda_seq() else {
            return false;
        };
        let Some(dev) = self
            .hyb_dev
            .get_or_init(|| self.hyb_dev_build(&mut seq))
            .as_ref()
        else {
            return false;
        };
        if dev.failed.load(Ordering::Relaxed)
            || (accel::n_gpu_layers() as usize) < dev.plan.n_main
            || !self.hyb_host_kv_ok(&dev.plan, kv)
        {
            return false;
        }
        let mut st = dn.dev.take().unwrap_or_else(|| {
            Box::new(HybState {
                kv: DevKv::new(),
                ssm: None,
                backup: None,
                n_ssm: dev.plan.n_ssm,
                len: 0,
                kv_addr: 0,
                valid: false,
                owns: false,
            })
        });
        let kv_addr = kv as *const KvCache as usize;
        if !(st.valid && st.len == pos0 && st.kv_addr == kv_addr) {
            // Whatever the device ran ahead goes back to the host first (the host forward
            // would have continued from it), then the device starts over from the host.
            if st.owns {
                dn.dev = Some(st);
                sync_to_host(dn);
                st = dn.dev.take().expect("just put back");
            }
            if !self.hyb_seed(dev, &mut seq, &mut st, kv, dn, pos0) {
                st.valid = false;
                dn.dev = Some(st);
                return false;
            }
            st.len = pos0;
            st.kv_addr = kv_addr;
            st.valid = true;
        }
        // `model bench --no-head`: a prompt's prefill computes no logits.
        let _nh = accel::no_head_scope(n);
        let no_head = accel::head_skipped();
        if no_head {
            logits.fill(0.0);
        }
        let mut sc = dev.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut done = 0;
        let mut ok = true;
        while done < n {
            let m = (n - done).min(ROWS);
            let last = done + m == n;
            // Token rows go up raw and are embedded on the device (`upload_rows`; as the
            // host forwards embed, no Granite-style scale on a hybrid).
            let rows = match embeds {
                Some(e) => HybIn::Rows(&e[done * d..(done + m) * d]),
                None => HybIn::Tokens(&tokens[done..done + m]),
            };
            ok = self.hyb_rows(
                dev,
                &mut seq,
                &mut sc,
                &mut st,
                kv,
                rows,
                pos0 + done,
                (last && !no_head).then_some(&mut *logits),
            );
            if !ok {
                break;
            }
            done += m;
            st.len = pos0 + done;
            st.owns = true;
            kv.seq_len = pos0 + done;
        }
        if !ok {
            tracing::warn!(
                arch = %self.cfg.arch,
                pos = pos0 + done,
                "hybrid: device forward failed; the sequence continues on the host"
            );
            dev.failed.store(true, Ordering::Relaxed);
            // A refused launch leaves its error latched: the host forward's own GPU
            // matvecs would read it as theirs.
            ck::clear_last_error();
            let _ = ck::consume_error_count();
            dn.dev = Some(st);
            drop(sc);
            drop(seq);
            // The state as of the last whole chunk (restored from the backup where the
            // failed one had begun to change it) goes to the host, which runs the rest.
            sync_to_host(dn);
            if let Some(s) = dn.dev.as_mut() {
                s.valid = false;
            }
            if done == 0 {
                return false;
            }
            // Part ran: the host forward runs the rest (and computes the logits).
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
            return true;
        }
        dn.dev = Some(st);
        true
    }

    /// Seed the device state from the host: the attention layers' K/V rows `< len` into the
    /// mirror and every DeltaNet layer's conv and recurrent state.
    fn hyb_seed(
        &self,
        dev: &HybDev,
        seq: &mut CudaSeq,
        st: &mut HybState,
        kv: &mut KvCache,
        dn: &DeltaNetCache,
        len: usize,
    ) -> bool {
        let plan = &dev.plan;
        if st.ssm.is_none() {
            st.ssm = seq.cache().dev_alloc(plan.n_ssm * plan.ssm_floats * 4);
        }
        let Some(ssm) = st.ssm.as_ref() else {
            return false;
        };
        let mut at = 0usize;
        for l in dn.layers.iter().take(plan.n_main) {
            if l.recurrent_state.is_empty() {
                continue;
            }
            if l.conv_state.len() + l.recurrent_state.len() != plan.ssm_floats {
                return false;
            }
            let g = seq.cache();
            if !g.dev_upload(ssm, at * 4, bytes_of(&l.conv_state))
                || !g.dev_upload(
                    ssm,
                    (at + l.conv_state.len()) * 4,
                    bytes_of(&l.recurrent_state),
                )
            {
                return false;
            }
            at += plan.ssm_floats;
        }
        if plan.slot_geo.is_empty() {
            return true;
        }
        if !st.kv.reserve(seq, &plan.slot_geo, 0, len.max(1)) {
            return false;
        }
        if len == 0 {
            return true;
        }
        let dkv = &st.kv;
        self.hyb_seed_kv(plan, kv, len, |slot, half, h, rows| {
            // SAFETY: u16 has no padding; same memory, byte view.
            let bytes =
                unsafe { std::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 2) };
            let off = dkv.row_off(&plan.slot_geo, slot, half, h, 0);
            seq.cache()
                .dev_upload(dkv.buf.as_ref().expect("reserved"), off, bytes)
        })
    }

    /// One run of `rows.len() / d` rows at `pos0`: uploaded, the layers, the K/V rows into
    /// the host cache, and (with `logits`) the last row's logits.
    #[allow(clippy::too_many_arguments)]
    fn hyb_rows(
        &self,
        dev: &HybDev,
        seq: &mut CudaSeq,
        sc: &mut Option<Scratch>,
        st: &mut HybState,
        kv: &mut KvCache,
        rows: HybIn<'_>,
        pos0: usize,
        logits: Option<&mut [f32]>,
    ) -> bool {
        let d = self.cfg.d_model;
        let n = match rows {
            HybIn::Rows(r) => r.len() / d,
            HybIn::Tokens(t) => t.len(),
        };
        if !dev.plan.slot_geo.is_empty() && !st.kv.reserve(seq, &dev.plan.slot_geo, pos0, pos0 + n)
        {
            return false;
        }
        let Some(s) = self.hyb_scratch(dev, seq, sc, n) else {
            return false;
        };
        let dec = n == 1;
        let proven = &dev.proven[dec as usize];
        let backup = !proven.load(Ordering::Relaxed);
        let bytes = dev.plan.n_ssm * dev.plan.ssm_floats * 4;
        if backup && st.backup.is_none() {
            st.backup = seq.cache().dev_alloc(bytes);
        }
        let (Some(ssm), true) = (st.ssm.as_ref(), !backup || st.backup.is_some()) else {
            return false;
        };
        // The profile (RUSTLLAMA_PHASE_PROFILE) covers the whole call: the host work around
        // the forward (rows up, K/V down) as well.
        let tf = prof::fwd_begin(seq.cache(), "hybrid", n);
        {
            let g = seq.cache();
            let tu = prof::begin(g);
            // Token rows staged raw in `x` (the first layer's norm writes it after).
            let up = match rows {
                HybIn::Rows(r) => g.dev_upload(&s.buf, s.lay.h * 4, bytes_of(r)),
                HybIn::Tokens(t) => upload_rows(
                    g,
                    &s.buf,
                    s.lay.h,
                    s.lay.x,
                    s.lay.rows * d,
                    &self.weights.token_embd,
                    t,
                    d,
                    None,
                ),
            };
            if !up
                || !g.dev_upload(&s.buf, s.lay.pos * 4, &(pos0 as i32).to_ne_bytes())
                || (backup && !g.dev_copy(st.backup.as_ref().expect("allocated"), 0, ssm, 0, bytes))
            {
                return false;
            }
            prof::end(g, tu, || "host rows up".into());
        }
        let head = logits.is_some() && dev.head_dev;
        // A large packed head runs after the step with its logits' download overlapped
        // (head_logits); else it is the step's last launch, one download after.
        let head_w = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let head_after = head && head_after_step(head_w, self.cfg.vocab_size);
        let head_in = head && !head_after;
        // Which attention slots' K/V rows went down on the drain helper (the rest in line).
        let mut async_drained = vec![false; dev.plan.slot_geo.len()];
        let ok = {
            let g = seq.cache();
            let ok = if dec && graph_on() {
                let parts = [
                    st.kv.buf.as_ref().map_or(0, |b| b.ptr() as usize),
                    st.kv.cap,
                    ssm.ptr() as usize,
                    s.buf.ptr() as usize,
                    head_in as usize,
                ];
                let key = StepGraph::key(g, &parts);
                let mut graph = std::mem::take(&mut st.kv.graph);
                let kvr = &st.kv;
                let ok = graph.run(g, key, |g| {
                    self.hyb_body(dev, g, s, kvr, ssm, 1, 0, head_in, None)
                });
                st.kv.graph = graph;
                ok
            } else if dec || dev.plan.slot_geo.is_empty() {
                self.hyb_body(dev, g, s, &st.kv, ssm, n, pos0, head_in, None)
            } else {
                // A prefill run: each attention layer's K/V go down on the drain helper while
                // the later layers run (they were one 33 MB download and a single-threaded
                // scatter after the forward at 511 rows of Qwen3.5-4B: ~11 ms of ~118).
                let max_ctx = kv.max_ctx;
                let host = kv.layers.host();
                let drained = &mut async_drained;
                let mut dr = |g: &mut ck::CudaMatvecCache,
                              li: usize,
                              slot: usize,
                              stg: *const f32| {
                    let (nkv, hd) = dev.plan.slot_geo[slot];
                    if let KvLayer::F32 { k, v } = &mut host[li] {
                        // SAFETY: `stg` is this slot's staging (2 nkv n hd floats of the
                        // scratch, untouched until the join below); the slabs are this
                        // forward's host K/V, not touched by the host until that join.
                        if unsafe { g.drain_kv_rows_async(stg, k, v, nkv, hd, max_ctx, pos0, n) } {
                            drained[slot] = true;
                        }
                    }
                };
                self.hyb_body(dev, g, s, &st.kv, ssm, n, pos0, head_in, Some(&mut dr))
            };
            // Every drain still running ends here, whatever the forward's outcome: the host
            // slabs and the staging are free again.
            if !g.join_kv_rows_drain() {
                async_drained.iter_mut().for_each(|d| *d = false);
            }
            ok
        };
        if !ok {
            if backup {
                let g = seq.cache();
                if !g.dev_copy(ssm, 0, st.backup.as_ref().expect("allocated"), 0, bytes)
                    || !g.dev_sync()
                {
                    panic!("hybrid: the CUDA device failed and the sequence's DeltaNet state cannot be restored");
                }
            }
            return false;
        }
        // K/V rows the drain helper did not take (a decode row, a chunk under its floor, a
        // failed copy) into the host cache in line (the stream drains first: a download
        // syncs it).
        if async_drained.iter().any(|d| !d) {
            let mut stg = vec![0f32; n * s.lay.sst];
            let td = prof::begin(seq.cache());
            if !seq
                .cache()
                .dev_download(&s.buf, s.lay.st * 4, bytes_of_mut(&mut stg))
            {
                return false;
            }
            prof::end(seq.cache(), td, || "K/V drain: download".into());
            let td = prof::begin(seq.cache());
            self.hyb_drain(&dev.plan, kv, &stg, &async_drained, n, pos0);
            prof::end(seq.cache(), td, || "K/V drain: host rows".into());
        }
        let Some(logits) = logits else {
            if !seq.cache().dev_sync() {
                return false;
            }
            prof::finish(seq.cache(), tf, "hybrid", n);
            proven.store(true, Ordering::Relaxed);
            return true;
        };
        let v = self.cfg.vocab_size;
        if head_after {
            if !head_logits(
                seq.cache(),
                head_w,
                &s.buf,
                s.lay.x,
                s.lay.logits,
                logits,
                v,
                d,
                None,
            ) {
                return false;
            }
        } else if head {
            if !seq
                .cache()
                .dev_download(&s.buf, s.lay.logits * 4, bytes_of_mut(&mut logits[..v]))
            {
                return false;
            }
        } else {
            let mut x = vec![0f32; d];
            if !seq
                .cache()
                .dev_download(&s.buf, s.lay.x * 4, bytes_of_mut(&mut x))
            {
                return false;
            }
            let ((), ok) =
                seq.unlocked(|| super::matvec_tensor_dispatch(head_w, &x, &mut logits[..v], v, d));
            if !ok {
                return false;
            }
        }
        prof::finish(seq.cache(), tf, "hybrid", n);
        proven.store(true, Ordering::Relaxed);
        true
    }

    /// The forward of the scratch's `n` rows as launches on `g`'s stream
    /// ([`LlamaModel::hyb_layers`] over [`CudaHyb`]). At `n == 1` nothing depends on the
    /// position but the device int (`pos0` is unused), so a decode step captured once
    /// replays at every position.
    #[allow(clippy::too_many_arguments)]
    fn hyb_body(
        &self,
        dev: &HybDev,
        g: &mut ck::CudaMatvecCache,
        s: &Scratch,
        kv: &DevKv,
        ssm: &ck::DevBuf,
        n: usize,
        pos0: usize,
        head: bool,
        // A prefill run's per-layer K/V drain (layer index, slot, the slot's staging),
        // called right after the staging kernel is queued; not in a captured decode step.
        drain: Option<KvDrainFn<'_>>,
    ) -> bool {
        let mut ops = CudaHyb {
            g,
            plan: &dev.plan,
            small: &dev.small,
            s,
            kv,
            ssm,
            dpos: s.p(s.lay.pos) as *const c_int,
            drain,
        };
        self.hyb_layers(&dev.plan, &mut ops, &s.lay, n, pos0, head)
    }
}

/// The CUDA ops under the shared hybrid forward: launches on the cache's stream (the
/// packed projections through the dispatch's helpers, so their GEMM / MMVQ choices and
/// fusions are the dense forward's). A decode row reads its position from the device int
/// (`dpos`), so a captured step replays at every position.
struct CudaHyb<'a, 'd> {
    g: &'a mut ck::CudaMatvecCache,
    plan: &'a HybPlan,
    small: &'a ck::DevBuf,
    s: &'a Scratch,
    kv: &'a DevKv,
    ssm: &'a ck::DevBuf,
    dpos: *const c_int,
    drain: Option<KvDrainFn<'d>>,
}

// SAFETY (every launch below): the pointers are rows of this forward's own device buffers
// on the cache's stream, sized for the shapes the shared forward passes (the scratch for
// its layout's rows, the K/V mirror for `kv.cap >= pos0 + n` positions, the state for
// every DeltaNet layer).
impl HybOps for CudaHyb<'_, '_> {
    fn small(&self, off: Off) -> *const f32 {
        self.small.at::<f32>(off) as *const f32
    }

    fn sp(&self, off: Off) -> *mut f32 {
        self.s.p(off)
    }

    fn ssm(&self, idx: usize) -> (*mut f32, *mut f32) {
        let at = idx * self.plan.ssm_floats;
        (
            self.ssm.at::<f32>(at),
            self.ssm
                .at::<f32>(at + (self.plan.conv_k - 1) * self.plan.c),
        )
    }

    fn kv(&self, slot: usize) -> (*mut u16, *mut u16, usize) {
        let (km, vm) = self.kv.kv(&self.plan.slot_geo, slot);
        (km, vm, self.kv.cap)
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
        unsafe { ck::rmsnorm_dev_f32(self.g.stream(), x, w, y, n, d, eps) }.is_ok()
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
        unsafe { ck::add_rmsnorm_f32(self.g.stream(), h, x, w, x, n, d, eps) }.is_ok()
    }

    fn add(&mut self, h: *mut f32, x: *const f32, len: usize) -> bool {
        unsafe { ck::add_f32(self.g.stream(), h, x, len) }.is_ok()
    }

    fn mm(&mut self, w: &Tensor, x: *const f32, y: *mut f32, m: usize, k: usize, n: usize) -> bool {
        accel::cuda_mm(self.g, w, x, y, m, k, n)
    }

    fn mm_group(
        &mut self,
        mats: &[(&Tensor, *mut f32, usize)],
        x: *const f32,
        k: usize,
        n: usize,
    ) -> bool {
        if n == 1 {
            accel::cuda_mm_multi(self.g, mats, x, k)
        } else {
            accel::cuda_mm_shared(self.g, mats, x, k, n)
        }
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
        accel::cuda_swiglu_ffn(self.g, gate, up, down, x, g, u, x, ff, d, n, false)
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
        unsafe { ck::hyb_conv_silu(self.g.stream(), x, w, state, out, n, c, k) }.is_ok()
    }

    fn delta_rule(&mut self, a: &DeltaArgs) -> bool {
        unsafe {
            ck::hyb_delta_rule(
                self.g.stream(),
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
            )
        }
        .is_ok()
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
        unsafe { ck::hyb_gated_rmsnorm(self.g.stream(), o, z, w, rows, width, eps) }.is_ok()
    }

    fn attn_post(&mut self, a: &AttnPostArgs) -> bool {
        let dpos = if a.n == 1 {
            self.dpos
        } else {
            std::ptr::null()
        };
        unsafe {
            ck::hyb_attn_post(
                self.g.stream(),
                a.qg,
                a.k,
                a.v,
                a.qn,
                a.kn,
                a.inv,
                a.q,
                a.km as *mut c_void,
                a.vm as *mut c_void,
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
                dpos,
                a.pos0,
                a.eps,
            )
        }
        .is_ok()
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
        if n == 1 {
            unsafe {
                ck::flash_attn_decode_f16_dpos(
                    self.g.stream(),
                    q,
                    km as *const c_void,
                    vm as *const c_void,
                    out,
                    nh,
                    nkv,
                    hd,
                    cap,
                    self.dpos,
                    0,
                    0.0,
                )
            }
            .is_ok()
        } else {
            unsafe {
                ck::flash_attn_prefill_f16_tc(
                    self.g.stream(),
                    q,
                    km as *const f32,
                    vm as *const f32,
                    out,
                    nh,
                    nkv,
                    hd,
                    cap,
                    pos0,
                    n,
                    0,
                    0.0,
                    true,
                )
            }
            .is_ok()
        }
    }

    fn attn_gate(&mut self, a: *mut f32, qg: *const f32, n: usize, nh: usize, hd: usize) -> bool {
        unsafe { ck::hyb_attn_gate(self.g.stream(), a, qg, n, nh, hd) }.is_ok()
    }

    fn kv_staged(&mut self, li: usize, slot: usize, kst: *const f32) {
        if let Some(dr) = self.drain.as_deref_mut() {
            dr(self.g, li, slot, kst);
        }
    }

    fn timed(&mut self, label: &'static str, f: impl FnOnce(&mut Self) -> bool) -> bool {
        let tp = prof::begin(self.g);
        let ok = f(self);
        prof::end(self.g, tp, || label.into());
        ok
    }
}
