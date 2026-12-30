//! The CUDA device-resident form of [`GenModel`]'s forward: every layer's projections,
//! norms, RoPE, K/V writes and attention stay on the GPU, the residual with them, and the
//! host only embeds the tokens and reads the last row's logits. The host forward drives
//! the GPU one op at a time with host I/O around each and attends on the CPU: Gemma 3 1B
//! Q4_K_M on an RTX 3070 Ti prefilled 512 tokens in ~930 ms and decoded ~52 tok/s that
//! way (llama.cpp: ~30 ms, ~320 tok/s).
//!
//! Scope: the dense layers (Gemma 1 / 2 / 3 / 3n / 4 E2B-E4B, GLM-4 dense, Ouro, the
//! `RUSTLLAMA_GEN_FORWARD` dense models) — every matrix a packed quant the CUDA cache has
//! kernels for or an F32 / F16 / BF16 one (`rsl_cuda_dense_mm`: Gemma 3n / 4 keep some
//! projections in F16 / BF16, and one such matrix kept the whole model on the host), head widths up to 512 (a multiple of 16), per-layer inputs, K/V sharing,
//! Gemma 3n's AltUp streams, LAuReL and sparse gate; no MoE, sinks, chunked attention or
//! NoPE temperature (those models stay on the host forward). Attention runs over a head-major
//! f16 K/V mirror of every position (a windowed layer too: the kernels mask by window),
//! decode through the split-KV f16 flash decode, prefill through the f16 tensor-core flash
//! prefill — the same kernels, and so the same verdicts, as the main path's device blocks
//! (`attn:prefill_tc`, `attn:kv_mirror_f16`; `RUSTLLAMA_GEN_DEVICE=0|1` overrides). A head
//! wider than 256 (Gemma 4's global layers) attends through `flash_attn_rows_f16`, a block
//! a query row and head.
//! The flash kernels scale scores by `1/sqrt(head_dim)`; this forward's own scale
//! (Gemma's `query_pre_attn_scalar`) is folded into q.
//!
//! A launch that fails part-way (a weight the cache cannot place, an allocation) moves the
//! request's K/V to the host stores and the host forward continues from there.
//!
//! A bidirectional encoder (EmbeddingGemma) runs the same layers over its whole input in one
//! pass (`encode_dev`), attention through the GQA prefill kernel's bidirectional form.

use std::sync::Mutex;

use half::f16;
use rustllama_kernels_cuda as ck;
use rustllama_tensor::Tensor;

use super::{Act, GenFfn, GenModel, GenState, Step, PREFILL_ROWS};
use crate::accel::{self, CudaSeq};
use crate::dev_seq::{
    align, bytes_of, bytes_of_mut, graph_on as dev_graph_on, head_after_step, head_logits, prof,
    upload_rows, DevKv, Off, Packer, StepGraph,
};

/// One layer's small device tensors (offsets into [`GenDev::small`]).
struct LayerDev {
    attn_norm: Off,
    /// q's head norm, times [`Self::q_scale`]'s factor where both exist.
    q_norm: Option<Off>,
    k_norm: Option<Off>,
    bq: Option<Off>,
    bk: Option<Off>,
    bv: Option<Off>,
    post_attn_norm: Option<Off>,
    ffn_norm: Off,
    post_ffn_norm: Option<Off>,
    /// The per-layer-input block's post norm (Gemma 4 E2B / E4B, Gemma 3n).
    ple_post: Option<Off>,
    /// Gemma 3n's AltUp coefficients.
    au: Option<AuDev>,
    /// Gemma 3n's LAuReL post norm.
    laurel_post: Option<Off>,
    /// Multiplies q where no head norm carries it: the forward's attention scale over
    /// the flash kernels' `1/sqrt(head_dim)` (1 for Gemma, whose scalar is the width).
    q_scale: f32,
}

/// One Gemma 3n layer's AltUp tensors (offsets into [`GenDev::small`]): the router rows
/// times the router norm `[ni][d]`, predict `ni^3`, correct `ni^2`, the correct scale `d`.
struct AuDev {
    rw: Off,
    p: Off,
    c: Off,
    cs: Off,
}

/// The model's device-side state: its small tensors packed into one allocation (a
/// cudaMalloc each would take a page apiece), per-slot K/V geometry, and the activation
/// scratch.
pub(in crate::gen_arch) struct GenDev {
    small: ck::DevBuf,
    layers: Vec<LayerDev>,
    output_norm: Off,
    /// [`GenModel::rope_tables`], uploaded.
    ropes: Vec<Off>,
    /// `max head_dim` ones: the weightless V norm's weight.
    ones: Off,
    /// The per-layer inputs' norm ([`super::PleInput`]), where the model has them.
    ple_norm: Option<Off>,
    /// AltUp streams (Gemma 3n), 0 without.
    ni: usize,
    /// The widest LAuReL rank, 0 without.
    max_rank: usize,
    /// Per K/V slot: (kv heads, head width) of the layer that writes it; (0, 0) if none.
    slot_geo: Vec<(usize, usize)>,
    /// The LM head is a packed matrix the device runs.
    head_dev: bool,
    max_nq: usize,
    max_nk: usize,
    max_ff: usize,
    scratch: Mutex<Option<Scratch>>,
    /// A bidirectional encoder's K/V (`encode_dev`): no request outlives its call, so one
    /// grow-only mirror serves them all (taken under the scratch lock).
    enc_kv: Mutex<DevKv>,
    /// A forward failed on the device: later requests start on the host.
    failed: std::sync::atomic::AtomicBool,
}

/// Activation scratch for up to `rows` rows: offsets into `buf`.
struct Scratch {
    buf: ck::DevBuf,
    rows: usize,
    h: Off,
    x: Off,
    q: Off,
    k: Off,
    v: Off,
    a: Off,
    g: Off,
    u: Off,
    logits: Off,
    /// One i32: the decode row's position (the flash decode reads it on the device).
    pos: Off,
    /// The rows' per-layer inputs `[rows][layers * dim]`, their token-table part as
    /// uploaded, and one layer's gate `[rows][dim]` (Gemma 4 E2B / E4B; 0-wide otherwise).
    pin: Off,
    ptok: Off,
    pt: Off,
    /// Gemma 3n: the AltUp streams and their prediction `[ni][rows][d]`, the router's
    /// `[rows][ni]`, a `[rows][d]` temporary (LAuReL, the PLE block, the collapse) and
    /// LAuReL's `[rows][rank]`.
    st: Off,
    pred: Off,
    modal: Off,
    lu: Off,
    lt: Off,
}

impl Scratch {
    fn p(&self, off: Off) -> *mut f32 {
        self.buf.at::<f32>(off)
    }
}

impl GenModel {
    /// Why this model's layers are not ones the device forward runs (see the module
    /// doc), or `None` where they are.
    fn dev_unsupported(&self) -> Option<String> {
        if !accel::cuda_seq_attn_ok() {
            return Some("attention verdicts off".into());
        }
        if (self.gpu_layers as usize) < self.layers.len() {
            return Some(format!(
                "{} of {} layers fit the GPU",
                self.gpu_layers,
                self.layers.len()
            ));
        }
        let d = self.d_model;
        let fits = |w: &Tensor, k: usize| accel::cuda_dev_fits(w, k);
        if let Some(p) = &self.ple {
            if !fits(&p.proj, d) {
                return Some(format!("per-layer projection {:?}", p.proj.dtype));
            }
        }
        // AltUp: every layer's streams the model's, at most 8.
        let ni = match &self.altup {
            Some(a) => {
                let ni = a.proj.len() + 1;
                if ni > 8
                    || a.unembd.len() != a.proj.len()
                    || !a.proj.iter().chain(&a.unembd).all(|w| fits(w, d))
                {
                    return Some("AltUp streams".into());
                }
                ni
            }
            None => 0,
        };
        let bad_layer = self.layers.iter().position(|l| {
            let (nh, nkv, hd) = (l.n_heads, l.n_kv, l.hd);
            let GenFfn::Dense(m) = &l.ffn else {
                return true;
            };
            !(nkv > 0
                && nh % nkv == 0
                && hd <= 512
                && hd % 16 == 0
                && l.altup.as_ref().map_or(0, |a| a.n_in) == ni
                && l.laurel
                    .as_ref()
                    .is_none_or(|lr| fits(&lr.l, d) && fits(&lr.r, lr.rank))
                && match (&l.ple, &self.ple) {
                    (None, _) => true,
                    (Some(p), Some(pl)) => fits(&p.inp_gate, d) && fits(&p.proj, pl.dim),
                    (Some(_), None) => false,
                }
                && !l.qk_l2
                && l.nope_temp.is_none()
                && l.chunk.is_none()
                && l.sinks.is_none()
                && l.rope.is_none_or(|r| self.rope_tables[r].len() >= hd / 2)
                && fits(&l.wq, d)
                && fits(&l.wo, nh * hd)
                && l.wk.as_ref().is_none_or(|w| fits(w, d))
                && l.wv.as_ref().is_none_or(|w| fits(w, d))
                && (!l.writes_kv || l.wk.is_some())
                && fits(&m.gate, d)
                && fits(&m.up, d)
                && fits(&m.down, m.d_ff))
        });
        if let Some(i) = bad_layer {
            let l = &self.layers[i];
            return Some(format!(
                "layer {i} (heads {}/{} x {}, weights {:?} / {:?})",
                l.n_heads, l.n_kv, l.hd, l.wq.dtype, l.wo.dtype
            ));
        }
        // Every slot's readers have its writer's geometry.
        let mut geo = vec![None; self.slots.len()];
        for s in &self.steps {
            if let Step::Layer { layer, kv } = *s {
                let l = &self.layers[layer];
                match geo[kv] {
                    None => geo[kv] = Some((l.n_kv, l.hd)),
                    Some(g) if g != (l.n_kv, l.hd) => {
                        return Some(format!("K/V slot {kv} read with another geometry"))
                    }
                    _ => {}
                }
            }
        }
        None
    }

    /// Upload the small tensors and size the decode attention's scratch; `None` where
    /// the device forward does not apply or the upload failed.
    fn dev_build(&self, seq: &mut CudaSeq) -> Option<GenDev> {
        if let Some(why) = self.dev_unsupported() {
            tracing::info!(arch = %self.arch, "gen_arch: CUDA device-resident forward declined: {why}");
            return None;
        }
        let mut pk = Packer(Vec::new());
        let mut max_hd = 0;
        let (mut max_nq, mut max_nk, mut max_ff, mut max_nh) = (0, 0, 0, 0);
        let layers: Vec<LayerDev> = self
            .layers
            .iter()
            .map(|l| {
                let hd = l.hd;
                max_hd = max_hd.max(hd);
                max_nh = max_nh.max(l.n_heads);
                max_nq = max_nq.max(l.n_heads * hd);
                max_nk = max_nk.max(l.n_kv * hd);
                if let GenFfn::Dense(m) = &l.ffn {
                    max_ff = max_ff.max(m.d_ff);
                }
                // The flash kernels scale by 1/sqrt(hd); this forward by `attn_scale`.
                let alpha = self.attn_scale * (hd as f32).sqrt();
                let alpha = if (alpha - 1.0).abs() < 1e-6 {
                    1.0
                } else {
                    alpha
                };
                let q_norm = l.q_norm.as_ref().map(|w| {
                    let s: Vec<f32> = w.iter().map(|x| x * alpha).collect();
                    pk.push(&s)
                });
                LayerDev {
                    attn_norm: pk.push(&l.attn_norm),
                    q_scale: if q_norm.is_some() { 1.0 } else { alpha },
                    q_norm,
                    k_norm: pk.opt(l.k_norm.as_deref()),
                    bq: pk.opt(l.bq.as_deref()),
                    bk: pk.opt(l.bk.as_deref()),
                    bv: pk.opt(l.bv.as_deref()),
                    post_attn_norm: pk.opt(l.post_attn_norm.as_deref()),
                    ffn_norm: pk.push(&l.ffn_norm),
                    post_ffn_norm: pk.opt(l.post_ffn_norm.as_deref()),
                    ple_post: l.ple.as_ref().map(|p| pk.push(&p.post_norm)),
                    au: l.altup.as_ref().map(|a| {
                        let rw: Vec<f32> = a
                            .router
                            .chunks(self.d_model)
                            .flat_map(|r| r.iter().zip(&a.router_norm).map(|(w, n)| w * n))
                            .collect();
                        AuDev {
                            rw: pk.push(&rw),
                            p: pk.push(&a.predict),
                            c: pk.push(&a.correct),
                            cs: pk.push(&a.correct_scale),
                        }
                    }),
                    laurel_post: l.laurel.as_ref().map(|lr| pk.push(&lr.post_norm)),
                }
            })
            .collect();
        let output_norm = pk.push(&self.output_norm);
        let ple_norm = self.ple.as_ref().map(|p| pk.push(&p.norm));
        let ropes = self.rope_tables.iter().map(|t| pk.push(t)).collect();
        let ones = pk.push(&vec![1.0f32; max_hd]);
        let g = seq.cache();
        let small = g.dev_alloc(pk.0.len() * 4)?;
        // The split-KV decode's scratch, for the widest layer (a 512-wide one's
        // GQA-shared kernel splits into it too).
        let split_hd = self
            .layers
            .iter()
            .map(|l| l.hd)
            .filter(|&h| h <= 256 || h == 512)
            .max()
            .unwrap_or(0);
        if !g.dev_upload(&small, 0, bytes_of(&pk.0))
            || (split_hd > 0 && !g.ensure_decode_attn_scratch(max_nh, split_hd))
        {
            return None;
        }
        let mut slot_geo = vec![(0, 0); self.slots.len()];
        for s in &self.steps {
            if let Step::Layer { layer, kv } = *s {
                let l = &self.layers[layer];
                slot_geo[kv] = (l.n_kv, l.hd);
            }
        }
        let head_dev = self.head_on_gpu && accel::cuda_dev_fits(&self.output, self.d_model);
        tracing::info!(
            arch = %self.arch,
            layers = self.layers.len(),
            head_on_device = head_dev,
            "gen_arch: CUDA device-resident forward"
        );
        Some(GenDev {
            small,
            layers,
            output_norm,
            ropes,
            ones,
            ple_norm,
            ni: self.altup.as_ref().map_or(0, |a| a.proj.len() + 1),
            max_rank: self
                .layers
                .iter()
                .filter_map(|l| l.laurel.as_ref().map(|lr| lr.rank))
                .max()
                .unwrap_or(0),
            slot_geo,
            head_dev,
            max_nq,
            max_nk,
            max_ff,
            scratch: Mutex::new(None),
            enc_kv: Mutex::new(DevKv::new()),
            failed: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Run as much of `ids` as the device forward takes (all of it, or none where it
    /// does not apply — a request the host forward began stays there). On a failure
    /// part-way, the K/V of every position done is moved to the host stores first, and
    /// the count done returned.
    pub(super) fn forward_dev(&self, ids: &[i32], st: &mut GenState, logits: &mut [f32]) -> usize {
        eprintln!("[DEBUG-DEV-FWD] Checking if device forward applies...");
        if (st.dev.is_none() && st.len > 0) || matches!(self.dev.get(), Some(None)) {
            eprintln!("[DEBUG-DEV-FWD] Device state invalid, returning 0");
            return 0;
        }
        if super::trace_on() || super::mm_check().is_some() || !accel::cuda_active() {
            eprintln!("[DEBUG-DEV-FWD] trace/mm_check/cuda_active check failed: trace={} mm_check={} cuda_active={}", 
                super::trace_on(), super::mm_check().is_some(), accel::cuda_active());
            return 0;
        }
        let Some(mut seq) = accel::cuda_seq() else {
            return 0;
        };
        let Some(dev) = self.dev.get_or_init(|| self.dev_build(&mut seq)).as_ref() else {
            return 0;
        };
        if st.dev.is_none() && dev.failed.load(std::sync::atomic::Ordering::Relaxed) {
            return 0;
        }
        let mut sc = dev.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut kv = st.dev.take().unwrap_or_else(DevKv::new);
        let n_chunks = ids.len().div_ceil(PREFILL_ROWS);
        let mut done = 0;
        for (ci, chunk) in ids.chunks(PREFILL_ROWS).enumerate() {
            let last = ci + 1 == n_chunks;
            let ok = self.run_rows_dev(
                dev,
                &mut seq,
                &mut sc,
                &mut kv,
                chunk,
                st.len,
                last.then_some(&mut *logits),
            );
            if !ok {
                tracing::warn!(
                    arch = %self.arch,
                    pos = st.len,
                    "gen_arch: device forward failed; the request continues on the host"
                );
                dev.failed.store(true, std::sync::atomic::Ordering::Relaxed);
                // A launch refused (not a device fault) leaves its error latched: the host
                // forward's own GPU matvecs would read it as theirs and fall back to the
                // CPU.
                ck::clear_last_error();
                let _ = ck::consume_error_count();
                self.dev_kv_to_host(dev, &mut seq, &kv, st);
                return done;
            }
            st.len += chunk.len();
            done += chunk.len();
        }
        st.dev = Some(kv);
        done
    }

    /// [`GenModel::encode`] on the device (a bidirectional encoder: EmbeddingGemma): every
    /// row of `ids` through the layers in ONE pass — a layer's attention needs every row's
    /// K/V first — then every row's output norm, downloaded `[n][d]`. `None` where the
    /// device forward does not apply or a launch fails (the host encoder runs instead).
    pub(super) fn encode_dev(&self, ids: &[i32]) -> Option<Vec<f32>> {
        let n = ids.len();
        if n == 0
            || !self.encoder
            || self.tail_from.is_some()
            || self.altup.is_some()
            || self.ple.is_some()
        {
            return None;
        }
        if super::trace_on() || super::mm_check().is_some() || !accel::cuda_active() {
            return None;
        }
        let mut seq = accel::cuda_seq()?;
        let dev = self.dev.get_or_init(|| self.dev_build(&mut seq)).as_ref()?;
        if dev.failed.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let mut sc = dev.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut kv = dev.enc_kv.lock().unwrap_or_else(|e| e.into_inner());
        let y = self.encode_rows_dev(dev, &mut seq, &mut sc, &mut kv, ids);
        if y.is_none() {
            // As forward_dev: a refused launch leaves its error latched for the host
            // forward's own GPU matvecs to misread.
            dev.failed.store(true, std::sync::atomic::Ordering::Relaxed);
            ck::clear_last_error();
            let _ = ck::consume_error_count();
            tracing::warn!(arch = %self.arch, n, "gen_arch: device encoder failed; inputs run on the host from here");
        }
        y
    }

    fn encode_rows_dev(
        &self,
        dev: &GenDev,
        seq: &mut CudaSeq,
        sc: &mut Option<Scratch>,
        kv: &mut DevKv,
        ids: &[i32],
    ) -> Option<Vec<f32>> {
        let (n, d) = (ids.len(), self.d_model);
        kv.reserve(seq, &dev.slot_geo, 0, n).then_some(())?;
        let s = self.dev_scratch(dev, seq, sc, n)?;
        let g = seq.cache();
        let w = |o: Off| dev.small.at::<f32>(o) as *const f32;
        let pos = [0i32.to_ne_bytes(), ((n - 1) as i32).to_ne_bytes()].concat();
        let ok = upload_rows(
            g,
            &s.buf,
            s.h,
            s.x,
            s.rows * d,
            &self.token_embd,
            ids,
            d,
            self.embd_scale,
        ) && g.dev_upload(&s.buf, s.pos * 4, &pos)
            && self.body(dev, g, s, kv, n, 0, false, true)
            // SAFETY: the scratch's first `n` rows of `h` and `x`, on the cache's stream.
            && unsafe {
                ck::rmsnorm_dev_f32(
                    g.stream(),
                    s.p(s.h),
                    w(dev.output_norm),
                    s.p(s.x),
                    n,
                    d,
                    self.eps,
                )
            }
            .is_ok();
        let mut y = vec![0f32; n * d];
        (ok && g.dev_download(&s.buf, s.x * 4, bytes_of_mut(&mut y))).then_some(y)
    }

    /// The scratch for `n` rows (grown to a whole prefill chunk on the first multi-row
    /// call).
    fn dev_scratch<'s>(
        &self,
        dev: &GenDev,
        seq: &mut CudaSeq,
        sc: &'s mut Option<Scratch>,
        n: usize,
    ) -> Option<&'s Scratch> {
        if sc.as_ref().is_none_or(|s| s.rows < n) {
            *sc = None;
            // An encoder's input runs whole (`encode_dev`), past a prefill chunk.
            let rows = if n <= 1 { 1 } else { n.max(PREFILL_ROWS) };
            let d = self.d_model;
            let mut at = 0;
            let mut take = |len: usize| {
                let o = at;
                at += align(len);
                o
            };
            let (h, x) = (take(rows * d), take(rows * d));
            let (q, k, v) = (
                take(rows * dev.max_nq),
                take(rows * dev.max_nk),
                take(rows * dev.max_nk),
            );
            let a = take(rows * dev.max_nq);
            let (g, u) = (take(rows * dev.max_ff), take(rows * dev.max_ff));
            let logits = take(self.vocab);
            let pos = take(2); // the chunk's first position, its last row's
            let (pw, pd) = self
                .ple
                .as_ref()
                .map_or((0, 0), |p| (self.layers.len() * p.dim, p.dim));
            let (pin, ptok, pt) = (take(rows * pw), take(rows * pw), take(rows * pd));
            let (st, pred) = (take(rows * dev.ni * d), take(rows * dev.ni * d));
            let modal = take(rows * 8);
            let lu = take(if dev.ni > 0 || dev.max_rank > 0 {
                rows * d
            } else {
                0
            });
            let lt = take(rows * dev.max_rank);
            let buf = seq.cache().dev_alloc(at * 4)?;
            *sc = Some(Scratch {
                buf,
                rows,
                h,
                x,
                q,
                k,
                v,
                a,
                g,
                u,
                logits,
                pos,
                pin,
                ptok,
                pt,
                st,
                pred,
                modal,
                lu,
                lt,
            });
        }
        sc.as_ref()
    }

    /// One chunk of rows at positions `pos0..` on the device; the last row's logits into
    /// `logits`. False on any failure (nothing of the request's host state changed).
    #[allow(clippy::too_many_arguments)]
    fn run_rows_dev(
        &self,
        dev: &GenDev,
        seq: &mut CudaSeq,
        sc: &mut Option<Scratch>,
        kv: &mut DevKv,
        ids: &[i32],
        pos0: usize,
        logits: Option<&mut [f32]>,
    ) -> bool {
        let n = ids.len();
        let d = self.d_model;
        if !kv.reserve(seq, &dev.slot_geo, pos0, pos0 + n) {
            return false;
        }
        let Some(s) = self.dev_scratch(dev, seq, sc, n) else {
            return false;
        };
        let g = seq.cache();
        // The token rows (staged raw in `x`, free until the first layer's norm) and the
        // token-table part of the per-layer inputs, `tok[id] * sqrt(dim)` (staged in `pin`,
        // which the per-layer projection writes after the decode): the tables stay in host
        // memory, the rows go up raw and are decoded on the device (`upload_rows`).
        if !upload_rows(
            g,
            &s.buf,
            s.h,
            s.x,
            s.rows * d,
            &self.token_embd,
            ids,
            d,
            self.embd_scale,
        ) || !g.dev_upload(
            &s.buf,
            s.pos * 4,
            &[
                (pos0 as i32).to_ne_bytes(),
                ((pos0 + n - 1) as i32).to_ne_bytes(),
            ]
            .concat(),
        ) {
            return false;
        }
        if let Some((t, p)) = self
            .ple
            .as_ref()
            .and_then(|p| p.tok.as_ref().map(|t| (t, p)))
        {
            let w = self.layers.len() * p.dim;
            let rows = t.element_count() as usize / w;
            let ids: Vec<i32> = ids
                .iter()
                .map(|&i| if (i as usize) < rows { i } else { 0 })
                .collect();
            let ts = (p.dim as f32).sqrt();
            if !upload_rows(g, &s.buf, s.ptok, s.pin, s.rows * w, t, &ids, w, Some(ts)) {
                return false;
            }
        }
        let head = logits.is_some() && dev.head_dev && !accel::head_skipped();
        // A large packed head runs after the step, its logits copied down a quarter at a
        // time behind the next quarter's kernel (head_logits, which applies a final
        // soft-cap on the device too); else it is the step's last launch and the logits
        // come down in one copy.
        let head_after = head && head_after_step(&self.output, self.vocab);
        let head_in = head && !head_after;
        let tf = prof::fwd_begin(g, "gen_arch", n);
        let ok = if n == 1 && dev_graph_on() {
            self.decode_step(dev, g, s, kv, head_in)
        } else {
            self.body(dev, g, s, kv, n, pos0, head_in, logits.is_some())
        };
        prof::finish(g, tf, "gen_arch", n);
        if !ok {
            return false;
        }
        let Some(logits) = logits.filter(|_| !accel::head_skipped()) else {
            return seq.cache().dev_sync();
        };
        let v = self.vocab;
        if head_after {
            if !head_logits(
                seq.cache(),
                &self.output,
                &s.buf,
                s.x,
                s.logits,
                logits,
                v,
                d,
                self.final_softcap,
            ) {
                return false;
            }
        } else if head {
            if !seq
                .cache()
                .dev_download(&s.buf, s.logits * 4, bytes_of_mut(&mut logits[..v]))
            {
                return false;
            }
        } else {
            // The head is not a matrix the device runs: the normed last row goes down.
            let mut x = vec![0f32; d];
            if !seq
                .cache()
                .dev_download(&s.buf, s.x * 4, bytes_of_mut(&mut x))
            {
                return false;
            }
            let ((), ok) = seq.unlocked(|| {
                let prev = accel::n_gpu_layers();
                accel::set_n_gpu_layers(if self.head_on_gpu { u32::MAX } else { 0 });
                crate::llama_arch::matvec_tensor_dispatch(&self.output, &x, &mut logits[..v], v, d);
                accel::set_n_gpu_layers(prev);
            });
            if !ok {
                return false;
            }
        }
        // A head inside the step, or after it, applied the soft-cap on the device.
        if let Some(c) = self.final_softcap.filter(|_| !head_in && !head_after) {
            logits[..v]
                .iter_mut()
                .for_each(|z| *z = c * (*z / c).tanh());
        }
        true
    }

    /// A decode step: replayed from the request's captured graph where the key of what it
    /// baked still holds, captured on the SECOND step at a key (the first runs eagerly, so
    /// every weight is uploaded and every lazily sized scratch exists before a capture),
    /// eager where a capture failed. A replay is the same launches, so the same values.
    fn decode_step(
        &self,
        dev: &GenDev,
        g: &mut ck::CudaMatvecCache,
        s: &Scratch,
        kv: &mut DevKv,
        head: bool,
    ) -> bool {
        let buf = kv.buf.as_ref().map_or(0, |b| b.ptr() as usize);
        let key = StepGraph::key(g, &[buf, kv.cap, s.buf.ptr() as usize, head as usize]);
        let mut graph = std::mem::take(&mut kv.graph);
        let ok = graph.run(g, key, |g| self.body(dev, g, s, kv, 1, 0, head, true));
        kv.graph = graph;
        ok
    }

    /// The forward of the scratch's `n` rows as launches on `g`'s stream: the steps, the
    /// last row's output norm into `x`, and (with `head`) the LM head into `logits`. At
    /// `n == 1` nothing depends on the position but the device int (`pos0` is unused), so
    /// a decode step captured once replays at every position. Without `want` (no logits)
    /// the K/V-sharing tail is not run at all; with it, a multi-row chunk runs the tail for
    /// its last row alone (`GenModel::tail_from`), as one-row decode-form layers at the
    /// last row's device position (`s.pos + 1`).
    #[allow(clippy::too_many_arguments)]
    fn body(
        &self,
        dev: &GenDev,
        g: &mut ck::CudaMatvecCache,
        s: &Scratch,
        kv: &DevKv,
        n: usize,
        pos0: usize,
        head: bool,
        want: bool,
    ) -> bool {
        let (mut n, mut pos0, mut dslot) = (n, pos0, 0usize);
        let d = self.d_model;
        let eps = self.eps;
        let w = |o: Off| dev.small.at::<f32>(o) as *const f32;
        if let (Some(p), Some(pn)) = (&self.ple, dev.ple_norm) {
            // The per-layer inputs: `norm(proj(h) / sqrt(d))` per layer, averaged with the
            // token-table part (`(a + tok * sqrt(dim)) * 2^-1/2`) — ple_inputs' order.
            let pw = self.layers.len() * p.dim;
            let pin = s.p(s.pin);
            if !accel::cuda_mm(g, &p.proj, s.p(s.h), pin, pw, d, n) {
                return false;
            }
            // SAFETY: device rows of the scratch, `n * pw` floats each.
            let r = unsafe {
                ck::scale_f32(g.stream(), pin, 1.0 / (d as f32).sqrt(), n * pw)
                    .and_then(|_| {
                        ck::rmsnorm_dev_f32(
                            g.stream(),
                            pin,
                            w(pn),
                            pin,
                            n * self.layers.len(),
                            p.dim,
                            eps,
                        )
                    })
                    .and_then(|_| match p.tok {
                        Some(_) => {
                            ck::add_f32(g.stream(), pin, s.p(s.ptok), n * pw).and_then(|_| {
                                ck::scale_f32(
                                    g.stream(),
                                    pin,
                                    std::f32::consts::FRAC_1_SQRT_2,
                                    n * pw,
                                )
                            })
                        }
                        None => Ok(()),
                    })
            };
            if r.is_err() {
                return false;
            }
        }
        // Gemma 3n: the AltUp streams — the embedding, then each projection of it rescaled
        // row by row to its RMS.
        if let Some(a) = &self.altup {
            let nd = n * d;
            if !g.dev_copy(&s.buf, s.st * 4, &s.buf, s.h * 4, nd * 4) {
                return false;
            }
            for (i, pw) in a.proj.iter().enumerate() {
                let si = s.p(s.st + (i + 1) * nd);
                if !accel::cuda_mm(g, pw, s.p(s.h), si, d, d, n) {
                    return false;
                }
                // SAFETY: device rows of the scratch.
                if unsafe { ck::rescale_rows_f32(g.stream(), si, s.p(s.h), n, d) }.is_err() {
                    return false;
                }
            }
        }
        // `x` holds the next layer's attention norm of `h` (a layer's last add computes it).
        let mut normed = false;
        for (i, st) in self.steps.iter().enumerate() {
            if Some(i) == self.tail_from {
                if !want {
                    return true;
                }
                if n > 1 {
                    if !self.tail_rows_dev(dev, g, s, n) {
                        return false;
                    }
                    pos0 += n - 1;
                    n = 1;
                    dslot = 1;
                    normed = false;
                }
            }
            match *st {
                Step::Norm => {
                    // SAFETY: device rows of the scratch; in place is per-element safe.
                    let r = unsafe {
                        ck::rmsnorm_dev_f32(
                            g.stream(),
                            s.p(s.h),
                            w(dev.output_norm),
                            s.p(s.h),
                            n,
                            d,
                            eps,
                        )
                    };
                    if r.is_err() {
                        return false;
                    }
                    normed = false;
                }
                Step::Layer { layer, kv: slot } if self.altup.is_some() => {
                    if !self.layer_altup_dev(dev, g, s, kv, layer, slot, n, pos0, dslot) {
                        return false;
                    }
                }
                Step::Layer { layer, kv: slot } => {
                    if !normed {
                        let an = w(dev.layers[layer].attn_norm);
                        // SAFETY: as above.
                        if unsafe {
                            ck::rmsnorm_dev_f32(g.stream(), s.p(s.h), an, s.p(s.x), n, d, eps)
                        }
                        .is_err()
                        {
                            return false;
                        }
                    }
                    let next = match self.steps.get(i + 1) {
                        Some(&Step::Layer { layer: m, .. })
                            if self.layers[layer].out_scale.is_none() =>
                        {
                            Some(dev.layers[m].attn_norm)
                        }
                        _ => None,
                    };
                    if !self.layer_dev(dev, g, s, kv, layer, slot, n, pos0, dslot, next) {
                        return false;
                    }
                    normed = next.is_some();
                }
            }
        }
        let last = s.p(s.h + (n - 1) * d);
        if let Some(a) = &self.altup {
            // Back to one residual (the last row only: nothing else reads it): stream 0
            // plus each other stream's unembedding rescaled to stream 0's RMS, averaged.
            let nd = n * d;
            let s0 = s.st + (n - 1) * d;
            if !g.dev_copy(&s.buf, (s.h + (n - 1) * d) * 4, &s.buf, s0 * 4, d * 4) {
                return false;
            }
            for (i, uw) in a.unembd.iter().enumerate() {
                let si = s.p(s0 + (i + 1) * nd);
                if !accel::cuda_mm(g, uw, si, s.p(s.lu), d, d, 1) {
                    return false;
                }
                // SAFETY: device rows of the scratch.
                let r = unsafe {
                    ck::rescale_rows_f32(g.stream(), s.p(s.lu), s.p(s0), 1, d)
                        .and_then(|_| ck::add_f32(g.stream(), last, s.p(s.lu), d))
                };
                if r.is_err() {
                    return false;
                }
            }
            // SAFETY: as above.
            if unsafe { ck::scale_f32(g.stream(), last, 1.0 / (a.unembd.len() + 1) as f32, d) }
                .is_err()
            {
                return false;
            }
        }
        // SAFETY: device rows of the scratch.
        if unsafe { ck::rmsnorm_dev_f32(g.stream(), last, w(dev.output_norm), s.p(s.x), 1, d, eps) }
            .is_err()
        {
            return false;
        }
        if !head {
            return true;
        }
        if !accel::cuda_mm(g, &self.output, s.p(s.x), s.p(s.logits), self.vocab, d, 1) {
            return false;
        }
        // The final soft-cap before the logits go down (Gemma 2).
        // SAFETY: the scratch's `vocab` logits on the cache's stream.
        self.final_softcap.is_none_or(|c| {
            unsafe { ck::softcap_f32(g.stream(), s.p(s.logits), self.vocab, c) }.is_ok()
        })
    }

    /// The K/V-sharing tail's rows: the last of the chunk's `n` rows of every per-row
    /// state the tail reads moved to row 0 — the residual, the per-layer inputs, the AltUp
    /// streams (stream i's to `i * d`, in order: no copy overwrites a later one's source).
    fn tail_rows_dev(
        &self,
        dev: &GenDev,
        g: &mut ck::CudaMatvecCache,
        s: &Scratch,
        n: usize,
    ) -> bool {
        let d = self.d_model;
        let mv = |g: &mut ck::CudaMatvecCache, dst: usize, src: usize, len: usize| {
            g.dev_copy(&s.buf, dst * 4, &s.buf, src * 4, len * 4)
        };
        if !mv(g, s.h, s.h + (n - 1) * d, d) {
            return false;
        }
        if let (Some(p), Some(_)) = (&self.ple, dev.ple_norm) {
            let pw = self.layers.len() * p.dim;
            if !mv(g, s.pin, s.pin + (n - 1) * pw, pw) {
                return false;
            }
        }
        if self.altup.is_some() {
            for i in 0..dev.ni {
                if !mv(g, s.st + i * d, s.st + i * n * d + (n - 1) * d, d) {
                    return false;
                }
            }
        }
        true
    }

    /// Layer `li` over the scratch's `n` rows, its K/V in slot `slot`. On entry `x` holds
    /// `attn_norm(h)`; on exit `h` has the layer added, and `x` holds `next`'s norm of it
    /// where `next` names the following layer's attention norm (the add and the norm one
    /// launch). A one-row layer (decode form) reads its position from the device int
    /// `s.pos + dslot`.
    #[allow(clippy::too_many_arguments)]
    fn layer_dev(
        &self,
        dev: &GenDev,
        g: &mut ck::CudaMatvecCache,
        s: &Scratch,
        kv: &DevKv,
        li: usize,
        slot: usize,
        n: usize,
        pos0: usize,
        dslot: usize,
        next: Option<Off>,
    ) -> bool {
        let l = &self.layers[li];
        let ld = &dev.layers[li];
        let GenFfn::Dense(m) = &l.ffn else {
            return false;
        };
        let d = self.d_model;
        let eps = self.eps;
        let (nh, nkv, hd) = (l.n_heads, l.n_kv, l.hd);
        let (nq, nk, ff) = (nh * hd, nkv * hd, m.d_ff);
        let w = |o: Off| dev.small.at::<f32>(o) as *const f32;
        let (h, x, q, k, v, a, gt, up) = (
            s.p(s.h),
            s.p(s.x),
            s.p(s.q),
            s.p(s.k),
            s.p(s.v),
            s.p(s.a),
            s.p(s.g),
            s.p(s.u),
        );
        let dpos = s.p(s.pos + dslot) as *const std::ffi::c_int;
        let inv = l.rope.map(|r| w(dev.ropes[r]));
        let window = l.window.map_or(0, |w| w as i32);
        let softcap = self.attn_softcap.unwrap_or(0.0);
        let writes = l.wk.as_ref().filter(|_| l.writes_kv);
        let (km, vm) = kv.kv(&dev.slot_geo, slot);
        let cap = kv.cap;
        let dec = n == 1;
        macro_rules! ok {
            ($e:expr) => {
                if $e.is_err() {
                    return false;
                }
            };
        }
        macro_rules! mm {
            ($w:expr, $x:expr, $y:expr, $m:expr, $k:expr) => {
                if !accel::cuda_mm(g, $w, $x, $y, $m, $k, n) {
                    return false;
                }
            };
        }
        // SAFETY (every launch below): the pointers are rows of this forward's own device
        // buffers on the cache's stream, sized for `n` rows of these widths (the scratch
        // for `max_*` widths, the K/V for `kv.cap >= pos0 + n` positions).
        unsafe {
            // Gemma 3n's LAuReL beside the attention, of the same normed input:
            // `x + norm(r(l(x)))` into `lu`.
            if let (Some(lr), Some(lp)) = (&l.laurel, ld.laurel_post) {
                let (lt, lu) = (s.p(s.lt), s.p(s.lu));
                mm!(&lr.l, x, lt, lr.rank, d);
                mm!(&lr.r, lt, lu, d, lr.rank);
                ok!(ck::rmsnorm_dev_f32(g.stream(), lu, w(lp), lu, n, d, eps));
                ok!(ck::add_f32(g.stream(), lu, x, n * d));
            }
            // q / k / v: one fused launch in decode where the formats have one, one
            // activation quantization (and a grouped launch) in prefill.
            {
                let mut mats = vec![(&l.wq, q, nq)];
                if let Some(wk) = writes {
                    mats.push((wk, k, nk));
                    if let Some(wv) = &l.wv {
                        mats.push((wv, v, nk));
                    }
                }
                if !accel::cuda_mm_shared(g, &mats, x, d, n) {
                    return false;
                }
            }
            if writes.is_some() && l.wv.is_none() {
                // Gemma 4's full layers: V is the RAW K projection.
                if !g.dev_copy(&s.buf, s.v * 4, &s.buf, s.k * 4, n * nk * 4) {
                    return false;
                }
            }
            if let Some(b) = ld.bq {
                ok!(ck::add_bias_rows_f32(g.stream(), q, w(b), n, nq));
            }
            if writes.is_some() {
                if let Some(b) = ld.bk {
                    ok!(ck::add_bias_rows_f32(g.stream(), k, w(b), n, nk));
                }
                if let Some(b) = ld.bv {
                    ok!(ck::add_bias_rows_f32(g.stream(), v, w(b), n, nk));
                }
            }
            // Head norms, RoPE, the K/V writes.
            let tp = prof::begin(g);
            let ok = if dec {
                self.qkv_post_dec(
                    dev,
                    g,
                    li,
                    q,
                    k,
                    v,
                    inv,
                    km,
                    vm,
                    cap,
                    dpos,
                    writes.is_some(),
                )
            } else {
                self.qkv_post_rows(
                    dev,
                    g,
                    li,
                    q,
                    k,
                    v,
                    inv,
                    km,
                    vm,
                    cap,
                    n,
                    pos0,
                    writes.is_some(),
                )
            };
            prof::end(g, tp, || "qkv-post".into());
            if !ok {
                return false;
            }
            if ld.q_scale != 1.0 {
                ok!(ck::scale_f32(g.stream(), q, ld.q_scale, n * nq));
            }
            let tp = prof::begin(g);
            if self.encoder && !dec {
                // A bidirectional encoder: the window's band each side, or every key.
                let future = self.future(l).min(i32::MAX as usize) as i32;
                ok!(ck::flash_attn_prefill_bidir_f16(
                    g.stream(),
                    q,
                    km as *const std::ffi::c_void,
                    vm as *const std::ffi::c_void,
                    a,
                    nh,
                    nkv,
                    hd,
                    cap,
                    pos0,
                    n,
                    window,
                    future,
                    softcap
                ));
            } else if hd > 256 {
                ok!(ck::flash_attn_rows_f16(
                    g.stream(),
                    q,
                    km as *const std::ffi::c_void,
                    vm as *const std::ffi::c_void,
                    a,
                    nh,
                    nkv,
                    hd,
                    cap,
                    if dec { dpos } else { std::ptr::null() },
                    if dec { 0 } else { pos0 },
                    n,
                    window,
                    softcap
                ));
            } else if dec {
                ok!(ck::flash_attn_decode_f16_dpos(
                    g.stream(),
                    q,
                    km as *const std::ffi::c_void,
                    vm as *const std::ffi::c_void,
                    a,
                    nh,
                    nkv,
                    hd,
                    cap,
                    dpos,
                    window,
                    softcap
                ));
            } else {
                ok!(ck::flash_attn_prefill_f16_tc(
                    g.stream(),
                    q,
                    km as *const f32,
                    vm as *const f32,
                    a,
                    nh,
                    nkv,
                    hd,
                    cap,
                    pos0,
                    n,
                    window,
                    softcap,
                    true
                ));
            }
            prof::end(g, tp, || format!("attn hd{hd} {nh}/{nkv} w{window}"));
            // The output projection into `x` (the normed input is spent), then the
            // residual add and the FFN norm in one launch.
            mm!(&l.wo, a, x, d, nq);
            if let (Some(pn), None) = (ld.post_attn_norm, &ld.laurel_post) {
                // The sandwich norm, the residual add and the FFN norm in one launch.
                ok!(ck::norm_add_rmsnorm_f32(
                    g.stream(),
                    h,
                    x,
                    w(pn),
                    w(ld.ffn_norm),
                    x,
                    n,
                    d,
                    eps
                ));
            } else if let Some(pn) = ld.post_attn_norm {
                ok!(ck::rmsnorm_dev_f32(g.stream(), x, w(pn), x, n, d, eps));
            }
            if ld.laurel_post.is_some() {
                // h = (h + attn + laurel) * 2^-1/2, the host's order.
                ok!(ck::add_f32(g.stream(), h, x, n * d));
                ok!(ck::add_f32(g.stream(), h, s.p(s.lu), n * d));
                ok!(ck::scale_f32(
                    g.stream(),
                    h,
                    std::f32::consts::FRAC_1_SQRT_2,
                    n * d
                ));
                ok!(ck::rmsnorm_dev_f32(
                    g.stream(),
                    h,
                    w(ld.ffn_norm),
                    x,
                    n,
                    d,
                    eps
                ));
            } else if ld.post_attn_norm.is_none() {
                ok!(ck::add_rmsnorm_f32(
                    g.stream(),
                    h,
                    x,
                    w(ld.ffn_norm),
                    x,
                    n,
                    d,
                    eps
                ));
            }

            // FFN. A plain SwiGLU / GeGLU as the prefill block runs it (gate / up storing
            // the product, the down projection under one activation quantization).
            if l.sparsity.is_none() {
                let gelu = matches!(self.act, Act::GeluTanh);
                if !accel::cuda_swiglu_ffn(g, &m.gate, &m.up, &m.down, x, gt, up, x, ff, d, n, gelu)
                {
                    return false;
                }
            } else {
                if !accel::cuda_mm_shared(g, &[(&m.gate, gt, ff), (&m.up, up, ff)], x, d, n) {
                    return false;
                }
                if let Some(z) = l.sparsity {
                    ok!(ck::gauss_topk_rows_f32(g.stream(), gt, n, ff, z));
                }
                match self.act {
                    Act::Silu => ok!(ck::silu_mul_f32(g.stream(), gt, up, gt, n * ff)),
                    Act::GeluTanh => ok!(ck::gelu_mul_f32(g.stream(), gt, up, gt, n * ff)),
                }
                mm!(&m.down, gt, x, d, ff);
            }
            // The post-FFN norm, the residual add and the next norm in one launch, where
            // no per-layer input (Gemma 4 E2B / E4B) comes between the add and that norm.
            let ple_here = l.ple.is_some() && self.ple.is_some() && self.altup.is_none();
            let fused_end = match (ld.post_ffn_norm, next) {
                (Some(pn), Some(nw)) if !ple_here => Some((pn, nw)),
                _ => None,
            };
            if let Some((pn, nw)) = fused_end {
                ok!(ck::norm_add_rmsnorm_f32(
                    g.stream(),
                    h,
                    x,
                    w(pn),
                    w(nw),
                    x,
                    n,
                    d,
                    eps
                ));
            } else if let Some(pn) = ld.post_ffn_norm {
                ok!(ck::rmsnorm_dev_f32(g.stream(), x, w(pn), x, n, d, eps));
            }
            // Per-layer input (Gemma 4 E2B / E4B), after the FFN's add:
            // `post_norm(proj(gelu(inp_gate h) * this layer's inputs))` into `x`.
            // (Gemma 3n's goes into the AltUp streams instead: `layer_altup_dev`.)
            if let (Some(p), Some(pl), Some(pp), None) =
                (&l.ple, &self.ple, ld.ple_post, &self.altup)
            {
                let pd = pl.dim;
                let pt = s.p(s.pt);
                ok!(ck::add_f32(g.stream(), h, x, n * d));
                mm!(&p.inp_gate, h, pt, pd, d);
                ok!(ck::gelu_mul_strided_f32(
                    g.stream(),
                    pt,
                    s.p(s.pin + li * pd),
                    pt,
                    n,
                    pd,
                    self.layers.len() * pd
                ));
                mm!(&p.proj, pt, x, d, pd);
                ok!(ck::rmsnorm_dev_f32(g.stream(), x, w(pp), x, n, d, eps));
            }
            match (fused_end, next) {
                (Some(_), _) => {}
                (None, Some(nw)) => {
                    ok!(ck::add_rmsnorm_f32(g.stream(), h, x, w(nw), x, n, d, eps))
                }
                (None, None) => ok!(ck::add_f32(g.stream(), h, x, n * d)),
            }
            if let Some(sc) = l.out_scale {
                ok!(ck::scale_f32(g.stream(), h, sc, n * d));
            }
        }
        true
    }

    /// One Gemma 3n layer over the AltUp streams (`layer_altup`'s order): predict from
    /// the router on stream 0, the layer on the predicted stream 0 (in `h`), correct from
    /// the router on its output, and the PLE block of the scaled corrected stream 0 added
    /// to the other streams.
    #[allow(clippy::too_many_arguments)]
    fn layer_altup_dev(
        &self,
        dev: &GenDev,
        g: &mut ck::CudaMatvecCache,
        s: &Scratch,
        kv: &DevKv,
        li: usize,
        slot: usize,
        n: usize,
        pos0: usize,
        dslot: usize,
    ) -> bool {
        let (d, eps, ni) = (self.d_model, self.eps, dev.ni);
        let ld = &dev.layers[li];
        let Some(au) = &ld.au else {
            return false;
        };
        let w = |o: Off| dev.small.at::<f32>(o) as *const f32;
        let nd = n * d;
        let (st, pred, modal, h, x) = (s.p(s.st), s.p(s.pred), s.p(s.modal), s.p(s.h), s.p(s.x));
        // SAFETY: device rows of the scratch on the cache's stream, sized for `n` rows.
        let r = unsafe {
            ck::altup_router(g.stream(), st, w(au.rw), modal, n, d, ni, eps)
                .and_then(|_| ck::altup_predict(g.stream(), st, pred, modal, w(au.p), n, d, ni))
        };
        if r.is_err() || !g.dev_copy(&s.buf, s.h * 4, &s.buf, s.pred * 4, nd * 4) {
            return false;
        }
        // SAFETY: as above.
        if unsafe { ck::rmsnorm_dev_f32(g.stream(), h, w(ld.attn_norm), x, n, d, eps) }.is_err() {
            return false;
        }
        if !self.layer_dev(dev, g, s, kv, li, slot, n, pos0, dslot, None) {
            return false;
        }
        // SAFETY: as above.
        let r = unsafe {
            ck::altup_router(g.stream(), h, w(au.rw), modal, n, d, ni, eps)
                .and_then(|_| ck::altup_correct(g.stream(), st, pred, h, modal, w(au.c), n, d, ni))
        };
        if r.is_err() {
            return false;
        }
        let l = &self.layers[li];
        if let (Some(p), Some(pl), Some(pp)) = (&l.ple, &self.ple, ld.ple_post) {
            let (pd, pt, e) = (pl.dim, s.p(s.pt), s.p(s.lu));
            // SAFETY: as above.
            let r = unsafe { ck::mul_cols_f32(g.stream(), st, w(au.cs), x, n, d) };
            if r.is_err() || !accel::cuda_mm(g, &p.inp_gate, x, pt, pd, d, n) {
                return false;
            }
            // SAFETY: as above.
            let r = unsafe {
                ck::gelu_mul_strided_f32(
                    g.stream(),
                    pt,
                    s.p(s.pin + li * pd),
                    pt,
                    n,
                    pd,
                    self.layers.len() * pd,
                )
            };
            if r.is_err() || !accel::cuda_mm(g, &p.proj, pt, e, d, pd, n) {
                return false;
            }
            // SAFETY: as above.
            if unsafe { ck::rmsnorm_dev_f32(g.stream(), e, w(pp), e, n, d, eps) }.is_err() {
                return false;
            }
            for i in 1..ni {
                // SAFETY: as above.
                if unsafe { ck::add_f32(g.stream(), s.p(s.st + i * nd), e, nd) }.is_err() {
                    return false;
                }
            }
        }
        true
    }

    /// Decode's q / k / v after the projections: head norms, RoPE at the device position
    /// and the K / V mirror writes — ONE launch where the layer has both head norms or
    /// neither and no V norm (the main decode step's fused kernels), else a few.
    #[allow(clippy::too_many_arguments)]
    unsafe fn qkv_post_dec(
        &self,
        dev: &GenDev,
        g: &mut ck::CudaMatvecCache,
        li: usize,
        q: *mut f32,
        k: *mut f32,
        v: *mut f32,
        inv: Option<*const f32>,
        km: *mut u16,
        vm: *mut u16,
        cap: usize,
        dpos: *const std::ffi::c_int,
        writes: bool,
    ) -> bool {
        let l = &self.layers[li];
        let ld = &dev.layers[li];
        let (nh, nkv, hd, eps) = (l.n_heads, l.n_kv, l.hd, self.eps);
        let w = |o: Off| dev.small.at::<f32>(o) as *const f32;
        let (kmv, vmv) = (km as *mut std::ffi::c_void, vm as *mut std::ffi::c_void);
        if let (Some(inv), true, false) = (inv, writes, l.v_norm) {
            match (ld.q_norm, ld.k_norm) {
                (Some(qn), Some(kn)) => {
                    return ck::qkv_norm_rope_scatter_dpos(
                        g.stream(),
                        q,
                        k,
                        v,
                        w(qn),
                        w(kn),
                        inv,
                        nh,
                        nkv,
                        hd,
                        dpos,
                        eps,
                        kmv,
                        vmv,
                        cap,
                        false,
                    )
                    .is_ok();
                }
                (None, None) => {
                    return ck::qkv_rope_scatter_dpos(
                        g.stream(),
                        q,
                        k,
                        v,
                        inv,
                        nh,
                        nkv,
                        hd,
                        dpos,
                        kmv,
                        vmv,
                        cap,
                        false,
                    )
                    .is_ok();
                }
                _ => {}
            }
        }
        let r = match (inv, ld.q_norm) {
            (Some(inv), Some(qn)) => ck::qk_norm_rope_f32_dpos(
                g.stream(),
                q,
                w(qn),
                inv,
                nh,
                hd,
                dpos,
                eps,
                std::ptr::null_mut(),
                cap,
                false,
            ),
            (Some(inv), None) => ck::rope_f32_dpos(g.stream(), q, nh, hd, dpos, inv, false),
            (None, Some(qn)) => ck::qk_head_norm_f32(g.stream(), q, w(qn), nh, hd, eps),
            (None, None) => Ok(()),
        };
        if r.is_err() {
            return false;
        }
        if !writes {
            return true;
        }
        let r = match (inv, ld.k_norm) {
            // The K mirror write rides the norm + RoPE launch.
            (Some(inv), Some(kn)) => ck::qk_norm_rope_f32_dpos(
                g.stream(),
                k,
                w(kn),
                inv,
                nkv,
                hd,
                dpos,
                eps,
                kmv,
                cap,
                false,
            ),
            (Some(inv), None) => ck::rope_f32_dpos(g.stream(), k, nkv, hd, dpos, inv, false)
                .and_then(|_| ck::kv_scatter_rows_f16_dpos(g.stream(), kmv, k, nkv, hd, cap, dpos)),
            (None, Some(kn)) => ck::qk_head_norm_f32(g.stream(), k, w(kn), nkv, hd, eps)
                .and_then(|_| ck::kv_scatter_rows_f16_dpos(g.stream(), kmv, k, nkv, hd, cap, dpos)),
            (None, None) => ck::kv_scatter_rows_f16_dpos(g.stream(), kmv, k, nkv, hd, cap, dpos),
        };
        if r.is_err() {
            return false;
        }
        if l.v_norm && ck::qk_head_norm_f32(g.stream(), v, w(dev.ones), nkv, hd, eps).is_err() {
            return false;
        }
        ck::kv_scatter_rows_f16_dpos(g.stream(), vmv, v, nkv, hd, cap, dpos).is_ok()
    }

    /// Prefill's twin of [`Self::qkv_post_dec`] over `n` rows at positions `pos0..`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn qkv_post_rows(
        &self,
        dev: &GenDev,
        g: &mut ck::CudaMatvecCache,
        li: usize,
        q: *mut f32,
        k: *mut f32,
        v: *mut f32,
        inv: Option<*const f32>,
        km: *mut u16,
        vm: *mut u16,
        cap: usize,
        n: usize,
        pos0: usize,
        writes: bool,
    ) -> bool {
        let l = &self.layers[li];
        let ld = &dev.layers[li];
        let (nh, nkv, hd, eps) = (l.n_heads, l.n_kv, l.hd, self.eps);
        let w = |o: Off| dev.small.at::<f32>(o) as *const f32;
        let post =
            |g: &mut ck::CudaMatvecCache, buf: *mut f32, norm: Option<Off>, heads: usize| match (
                inv, norm,
            ) {
                (Some(inv), norm) => ck::qk_norm_rope_rows_f32(
                    g.stream(),
                    buf,
                    norm.map(w),
                    n,
                    heads,
                    hd,
                    pos0,
                    inv,
                    eps,
                    false,
                ),
                (None, Some(nw)) => {
                    ck::qk_head_norm_f32(g.stream(), buf, w(nw), n * heads, hd, eps)
                }
                (None, None) => Ok(()),
            };
        if post(g, q, ld.q_norm, nh).is_err() {
            return false;
        }
        if !writes {
            return true;
        }
        if post(g, k, ld.k_norm, nkv).is_err() {
            return false;
        }
        if l.v_norm && ck::qk_head_norm_f32(g.stream(), v, w(dev.ones), n * nkv, hd, eps).is_err() {
            return false;
        }
        ck::kv_scatter_rows_f16(g.stream(), km, k, n, nkv, hd, cap, pos0).is_ok()
            && ck::kv_scatter_rows_f16(g.stream(), vm, v, n, nkv, hd, cap, pos0).is_ok()
    }

    /// Move the device K/V of every position `st` has run into its host stores (each
    /// windowed slot only the positions its ring keeps), so the host forward can go on
    /// from there. A device that cannot be read back loses the request.
    fn dev_kv_to_host(&self, dev: &GenDev, seq: &mut CudaSeq, kv: &DevKv, st: &mut GenState) {
        let len = st.len;
        if len == 0 {
            return;
        }
        let Some(buf) = kv.buf.as_ref() else {
            return;
        };
        if !seq.cache().dev_sync() {
            panic!("gen_arch: the CUDA device failed and the request's K/V cannot be read back");
        }
        let offs = &kv.offs;
        for (i, &(nkv, hd)) in dev.slot_geo.iter().enumerate() {
            if nkv == 0 {
                continue;
            }
            let hs = &mut st.kv[i];
            hs.reserve(len);
            let (ring, row) = (hs.ring, hs.row);
            let lo = ring.map_or(0, |c| len.saturating_sub(c));
            let mut tmp = vec![0u8; (len - lo) * hd * 2];
            for half in 0..2 {
                for hh in 0..nkv {
                    let off = offs[i] + ((half * nkv + hh) * kv.cap + lo) * hd * 2;
                    if !seq.cache().dev_download(buf, off, &mut tmp) {
                        panic!("gen_arch: the request's K/V could not be read back from the CUDA device");
                    }
                    let dst = if half == 0 { &mut hs.k } else { &mut hs.v };
                    for p in lo..len {
                        let o = ring.map_or(p, |c| p % c) * row + hh * hd;
                        let src = &tmp[(p - lo) * hd * 2..(p - lo + 1) * hd * 2];
                        for (t, c) in dst[o..o + hd].iter_mut().zip(src.chunks_exact(2)) {
                            *t = f16::from_bits(u16::from_ne_bytes([c[0], c[1]]));
                        }
                    }
                }
            }
        }
    }
}
