//! The CUDA device-resident form of the hybrid forward (Gated DeltaNet + gated attention:
//! `qwen35`, dense FFN). The host forward ([`LlamaModel::forward_one_hybrid`] /
//! `forward_prefill_hybrid_impl`) runs every projection through the GPU dispatch with host
//! I/O around each and the delta rule on the CPU, a token at a time over a ~2 MiB state a
//! head: Qwen3.5-4B Q4_K_S on an RTX 3070 Ti prefilled 512 tokens in ~5.5 s and decoded
//! ~48 tok/s that way (llama.cpp: ~91 ms, ~146 tok/s). Here the residual, every layer's
//! projections, the conv, the delta rule, the norms, RoPE and attention stay on the GPU,
//! and the host embeds the tokens and reads the last row's logits.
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
//! are computed a row ahead, off the state's dependency chain.
//!
//! Scope: dense-FFN hybrids without the Prism Hadamard rotation, every matrix a packed
//! quant the CUDA cache runs, key heads of 64 or 128, attention heads up to 256 wide (a
//! multiple of 32), a conv of 2..=5 taps, an f32 or f16 host K/V cache. Everything else
//! (MoE hybrids, the speculative / MTP paths, a pipeline split, partial offload) stays on
//! the host forward. `RUSTLLAMA_HYBRID_DEVICE=0|1` overrides the gate (default: the f16
//! tensor-core prefill and f16 K/V decode verdicts, as the generic per-layer forward's).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use half::f16;
use rustllama_kernels_cuda as ck;
use rustllama_tensor::Tensor;

use super::{
    debug_hybrid_enabled, dump_acts_dir, include_mtp_layers, no_qgate_enabled, no_rope_enabled,
    DeltaNetCache, HybridFfn, HybridLayer, KvCache, KvLayer, LlamaModel,
};
use crate::accel::{self, CudaSeq};
use crate::dev_seq::{
    align, bytes_of, bytes_of_mut, graph_on, head_after_step, head_logits, prof, upload_rows,
    DevKv, Off, Packer, StepGraph,
};

/// Rows a device forward runs at a time (a longer prefill chunk runs as several).
const ROWS: usize = 512;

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

/// One layer's small device tensors (offsets into [`HybDev::small`]).
enum LayerDev {
    Ssm {
        attn_norm: Off,
        conv_w: Off,
        ssm_a: Off,
        dt_bias: Off,
        ssm_norm: Off,
        post_norm: Off,
        /// Index among the DeltaNet layers (its state's place in [`HybState::ssm`]).
        idx: usize,
    },
    Attn {
        attn_norm: Off,
        q_norm: Option<Off>,
        k_norm: Option<Off>,
        post_norm: Off,
        /// Index among the attention layers (its K/V mirror slot, its staging rows).
        slot: usize,
    },
}

/// The model's device-side constants and scratch.
pub(crate) struct HybDev {
    small: ck::DevBuf,
    layers: Vec<LayerDev>,
    output_norm: Off,
    /// The partial RoPE's inverse frequencies (`rd / 2`), the host's `theta^(-2i / rd)`.
    inv: Off,
    /// Per attention layer: (kv heads, head width).
    slot_geo: Vec<(usize, usize)>,
    head_dev: bool,
    n_main: usize,
    n_ssm: usize,
    /// DeltaNet geometry: conv channels (the fused q|k|v width), conv taps, v heads, key
    /// heads, key / value head widths.
    c: usize,
    conv_k: usize,
    n_v: usize,
    n_qk: usize,
    qk: usize,
    vd: usize,
    /// Floats of one DeltaNet layer's state: the conv's `(k - 1) c`, then `n_v qk vd`.
    ssm_floats: usize,
    scratch: Mutex<Option<Scratch>>,
    /// A forward failed on the device: later requests stay on the host.
    failed: AtomicBool,
    /// A prefill / a decode step ran through once: a later failure is a device fault, not
    /// a launch the device refuses, so the state is not backed up before each.
    proven: [AtomicBool; 2],
}

/// Activation scratch for up to `rows` rows (offsets into `buf`).
struct Scratch {
    buf: ck::DevBuf,
    rows: usize,
    h: Off,
    x: Off,
    qkv: Off,
    cv: Off,
    z: Off,
    al: Off,
    be: Off,
    o: Off,
    qg: Off,
    q: Off,
    k: Off,
    v: Off,
    a: Off,
    g: Off,
    u: Off,
    logits: Off,
    /// One i32: the decode row's position.
    pos: Off,
    /// The attention layers' K and V rows for the host cache, a run of `n` rows: slot s's
    /// at `st + 2 s n w` (`w = nkv hd`), K head-major `[nkv][n][hd]`, its V `n w` after —
    /// what [`ck::CudaMatvecCache::drain_kv_rows_async`] copies (a decode row: every slot's
    /// K then V, one after another). `sst` (`2 slots w`) floats a row of capacity.
    st: Off,
    sst: usize,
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
    /// Each DeltaNet layer's conv state then recurrent state, [`HybDev::ssm_floats`] apart.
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
    sync_to_host(dn);
    if let Some(st) = dn.dev.as_mut() {
        st.valid = false;
    }
}

/// The host's state was overwritten (reset, restore): the device copy is stale.
pub(super) fn host_wrote(dn: &mut DeltaNetCache) {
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
    /// and their geometry.
    fn hyb_dev_build(&self, seq: &mut CudaSeq) -> Option<HybDev> {
        let cfg = &self.cfg;
        let hyb = cfg.hybrid.as_ref()?;
        let layers = self.weights.hybrid_layers.as_ref()?;
        if self.weights.hadamard.is_some() {
            return None;
        }
        let n_mtp = hyb.nextn_predict_layers as usize;
        let n_main = if include_mtp_layers() {
            cfg.n_layers
        } else {
            cfg.n_layers.saturating_sub(n_mtp)
        };
        let d = cfg.d_model;
        let (nh, nkv, hd, rd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.rope_dim);
        let inner = hyb.ssm_inner_size as usize;
        let conv_k = hyb.ssm_conv_kernel as usize;
        let first = layers.iter().find_map(|l| match l {
            HybridLayer::Ssm(s) => Some(s),
            _ => None,
        })?;
        let n_v = first.ssm_a.len();
        if n_v == 0 || inner % n_v != 0 {
            return None;
        }
        let vd = inner / n_v;
        let qk = vd;
        let n_qk = if hyb.ssm_group_count > 1 {
            hyb.ssm_group_count as usize
        } else {
            d / qk
        };
        let c = 2 * n_qk * qk + inner;
        let geo_ok = (qk == 64 || qk == 128)
            && vd % 32 == 0
            && n_qk > 0
            && n_v % n_qk == 0
            // Its delta rule reads key head h % n_qk (TILED value heads).
            && !hyb.v_grouped
            && (2..=5).contains(&conv_k)
            && hd % 32 == 0
            && hd <= 256
            && rd <= hd
            && rd % 2 == 0
            && d % 4 == 0;
        if !geo_ok {
            return None;
        }
        let d_ff = cfg.d_ff;
        let (nq, inner_k) = (nh * hd, inner);
        // A packed quant the CUDA cache runs, its K a whole number of the format's blocks.
        let fits = |w: &Tensor, k: usize| accel::cuda_dev_fits(w, k);
        let mut pk = Packer(Vec::new());
        let (mut n_ssm, mut n_attn) = (0, 0);
        let mut devs = Vec::with_capacity(n_main);
        for l in layers.iter().take(n_main) {
            let ffn_ok = |f: &HybridFfn| match f {
                HybridFfn::Dense {
                    w_gate,
                    w_up,
                    w_down,
                } => fits(w_gate, d) && fits(w_up, d) && fits(w_down, d_ff),
                HybridFfn::Moe { .. } => false,
            };
            match l {
                HybridLayer::Ssm(b) => {
                    let ok = ffn_ok(&b.ffn)
                        && [&b.attn_qkv, &b.attn_gate, &b.ssm_alpha, &b.ssm_beta]
                            .iter()
                            .all(|w| fits(w, d))
                        && fits(&b.ssm_out, inner_k)
                        && b.ssm_conv1d_f32.len() == conv_k * c
                        && b.ssm_a.len() == n_v
                        && b.ssm_dt_bias.len() == n_v
                        && b.ssm_norm.len() == vd;
                    if !ok {
                        return None;
                    }
                    devs.push(LayerDev::Ssm {
                        attn_norm: pk.push(&b.attn_norm),
                        conv_w: pk.push(&b.ssm_conv1d_f32),
                        ssm_a: pk.push(&b.ssm_a),
                        dt_bias: pk.push(&b.ssm_dt_bias),
                        ssm_norm: pk.push(&b.ssm_norm),
                        post_norm: pk.push(&b.post_attention_norm),
                        idx: n_ssm,
                    });
                    n_ssm += 1;
                }
                HybridLayer::FullAttention(b) => {
                    let ok = ffn_ok(&b.ffn)
                        && [&b.w_q, &b.w_k, &b.w_v].iter().all(|w| fits(w, d))
                        && fits(&b.w_o, nq)
                        && b.q_norm.as_ref().is_none_or(|w| w.len() == hd)
                        && b.k_norm.as_ref().is_none_or(|w| w.len() == hd);
                    if !ok {
                        return None;
                    }
                    devs.push(LayerDev::Attn {
                        attn_norm: pk.push(&b.attn_norm),
                        q_norm: pk.opt(b.q_norm.as_deref()),
                        k_norm: pk.opt(b.k_norm.as_deref()),
                        post_norm: pk.push(&b.post_attention_norm),
                        slot: n_attn,
                    });
                    n_attn += 1;
                }
            }
        }
        if n_ssm == 0 {
            return None;
        }
        let output_norm = pk.push(&self.weights.output_norm);
        let inv: Vec<f32> = (0..rd / 2)
            .map(|i| cfg.rope_theta.powf(-(2.0 * i as f32) / rd as f32))
            .collect();
        let inv = pk.push(&inv);
        let g = seq.cache();
        let small = g.dev_alloc(pk.0.len() * 4)?;
        if !g.dev_upload(&small, 0, bytes_of(&pk.0))
            || (n_attn > 0 && !g.ensure_decode_attn_scratch(nh, hd))
        {
            return None;
        }
        let head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let head_dev = fits(head, d);
        tracing::info!(
            arch = %cfg.arch,
            layers = n_main,
            deltanet_layers = n_ssm,
            head_on_device = head_dev,
            "hybrid: CUDA device-resident forward"
        );
        Some(HybDev {
            small,
            layers: devs,
            output_norm,
            inv,
            slot_geo: vec![(nkv, hd); n_attn],
            head_dev,
            n_main,
            n_ssm,
            c,
            conv_k,
            n_v,
            n_qk,
            qk,
            vd,
            ssm_floats: (conv_k - 1) * c + n_v * qk * vd,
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
        if sc.as_ref().is_none_or(|s| s.rows < n) {
            *sc = None;
            let rows = if n <= 1 { 1 } else { ROWS };
            let cfg = &self.cfg;
            let d = cfg.d_model;
            let (nq, nk) = (cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim);
            let inner = dev.n_v * dev.vd;
            let mut at = 0;
            let mut take = |len: usize| {
                let o = at;
                at += align(len);
                o
            };
            let (h, x) = (take(rows * d), take(rows * d));
            let (qkv, cv, z) = (take(rows * dev.c), take(rows * dev.c), take(rows * inner));
            let (al, be, o) = (
                take(rows * dev.n_v),
                take(rows * dev.n_v),
                take(rows * inner),
            );
            let (qg, q, k, v, a) = (
                take(rows * 2 * nq),
                take(rows * nq),
                take(rows * nk),
                take(rows * nk),
                take(rows * nq),
            );
            let (g, u) = (take(rows * cfg.d_ff), take(rows * cfg.d_ff));
            let logits = take(cfg.vocab_size);
            let pos = take(1);
            let sst = 2 * dev.slot_geo.len() * nk;
            let st = take(rows * sst);
            let buf = seq.cache().dev_alloc(at * 4)?;
            *sc = Some(Scratch {
                buf,
                rows,
                h,
                x,
                qkv,
                cv,
                z,
                al,
                be,
                o,
                qg,
                q,
                k,
                v,
                a,
                g,
                u,
                logits,
                pos,
                st,
                sst,
            });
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
            || (accel::n_gpu_layers() as usize) < dev.n_main
            || !self.hyb_host_kv_ok(dev, kv)
        {
            return false;
        }
        let mut st = dn.dev.take().unwrap_or_else(|| {
            Box::new(HybState {
                kv: DevKv::new(),
                ssm: None,
                backup: None,
                n_ssm: dev.n_ssm,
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
                last.then_some(&mut *logits),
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

    /// Whether `kv`'s attention layers are host types the device forward reads and writes
    /// (f32 or f16 / bf16, full-length slabs).
    fn hyb_host_kv_ok(&self, dev: &HybDev, kv: &KvCache) -> bool {
        let layers = kv.layers.shape();
        self.weights.hybrid_layers.as_ref().is_some_and(|hl| {
            hl.iter()
                .take(dev.n_main)
                .enumerate()
                .all(|(li, l)| match l {
                    HybridLayer::FullAttention(_) => {
                        !kv.is_ring_layer(li)
                            && matches!(
                                layers.get(li),
                                Some(KvLayer::F32 { .. } | KvLayer::Half { .. })
                            )
                    }
                    HybridLayer::Ssm(_) => true,
                })
        })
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
        if st.ssm.is_none() {
            st.ssm = seq.cache().dev_alloc(dev.n_ssm * dev.ssm_floats * 4);
        }
        let Some(ssm) = st.ssm.as_ref() else {
            return false;
        };
        let mut at = 0usize;
        for l in dn.layers.iter().take(dev.n_main) {
            if l.recurrent_state.is_empty() {
                continue;
            }
            if l.conv_state.len() + l.recurrent_state.len() != dev.ssm_floats {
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
            at += dev.ssm_floats;
        }
        if dev.slot_geo.is_empty() {
            return true;
        }
        if !st.kv.reserve(seq, &dev.slot_geo, 0, len.max(1)) {
            return false;
        }
        if len == 0 {
            return true;
        }
        let max_ctx = kv.max_ctx;
        let host = kv.layers.host();
        let layers = self.weights.hybrid_layers.as_ref().expect("hybrid");
        let mut tmp: Vec<u16> = Vec::new();
        for (li, l) in layers.iter().take(dev.n_main).enumerate() {
            let HybridLayer::FullAttention(_) = l else {
                continue;
            };
            let Some(LayerDev::Attn { slot, .. }) = dev.layers.get(li) else {
                return false;
            };
            let (nkv, hd) = dev.slot_geo[*slot];
            for half in 0..2 {
                for h in 0..nkv {
                    let lo = h * max_ctx * hd;
                    let hi = lo + len * hd;
                    tmp.clear();
                    match &host[li] {
                        KvLayer::F32 { k, v } => {
                            let src = if half == 0 { &k[lo..hi] } else { &v[lo..hi] };
                            tmp.extend(src.iter().map(|x| f16::from_f32(*x).to_bits()));
                        }
                        KvLayer::Half { bf16, k, v } => {
                            let src = if half == 0 { &k[lo..hi] } else { &v[lo..hi] };
                            if *bf16 {
                                tmp.extend(src.iter().map(|b| {
                                    f16::from_f32(half::bf16::from_bits(*b).to_f32()).to_bits()
                                }));
                            } else {
                                tmp.extend_from_slice(src);
                            }
                        }
                        _ => return false,
                    }
                    // SAFETY: u16 has no padding; same memory, byte view.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(tmp.as_ptr() as *const u8, tmp.len() * 2)
                    };
                    let off = st.kv.row_off(&dev.slot_geo, *slot, half, h, 0);
                    if !seq
                        .cache()
                        .dev_upload(st.kv.buf.as_ref().expect("reserved"), off, bytes)
                    {
                        return false;
                    }
                }
            }
        }
        true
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
        if !dev.slot_geo.is_empty() && !st.kv.reserve(seq, &dev.slot_geo, pos0, pos0 + n) {
            return false;
        }
        let Some(s) = self.hyb_scratch(dev, seq, sc, n) else {
            return false;
        };
        let dec = n == 1;
        let proven = &dev.proven[dec as usize];
        let backup = !proven.load(Ordering::Relaxed);
        let bytes = dev.n_ssm * dev.ssm_floats * 4;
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
                HybIn::Rows(r) => g.dev_upload(&s.buf, s.h * 4, bytes_of(r)),
                HybIn::Tokens(t) => upload_rows(
                    g,
                    &s.buf,
                    s.h,
                    s.x,
                    s.rows * d,
                    &self.weights.token_embd,
                    t,
                    d,
                    None,
                ),
            };
            if !up
                || !g.dev_upload(&s.buf, s.pos * 4, &(pos0 as i32).to_ne_bytes())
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
        let mut async_drained = vec![false; dev.slot_geo.len()];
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
            } else if dec || dev.slot_geo.is_empty() {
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
                    let (nkv, hd) = dev.slot_geo[slot];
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
            let mut stg = vec![0f32; n * s.sst];
            let td = prof::begin(seq.cache());
            if !seq
                .cache()
                .dev_download(&s.buf, s.st * 4, bytes_of_mut(&mut stg))
            {
                return false;
            }
            prof::end(seq.cache(), td, || "K/V drain: download".into());
            let td = prof::begin(seq.cache());
            self.hyb_drain(dev, kv, &stg, &async_drained, n, pos0);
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
                s.x,
                s.logits,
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
                .dev_download(&s.buf, s.logits * 4, bytes_of_mut(&mut logits[..v]))
            {
                return false;
            }
        } else {
            let mut x = vec![0f32; d];
            if !seq
                .cache()
                .dev_download(&s.buf, s.x * 4, bytes_of_mut(&mut x))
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

    /// The staged K/V rows of a run (`stg`, laid out as [`Scratch::st`]) into the host
    /// cache's attention layers at `pos0..`, but for the slots already `done`.
    fn hyb_drain(
        &self,
        dev: &HybDev,
        kv: &mut KvCache,
        stg: &[f32],
        done: &[bool],
        n: usize,
        pos0: usize,
    ) {
        let max_ctx = kv.max_ctx;
        let host = kv.layers.host();
        for (li, ld) in dev.layers.iter().enumerate() {
            let LayerDev::Attn { slot, .. } = ld else {
                continue;
            };
            if done[*slot] {
                continue;
            }
            let (nkv, hd) = dev.slot_geo[*slot];
            let w = nkv * hd;
            let base = 2 * slot * n * w;
            for r in 0..n {
                let p = pos0 + r;
                for h in 0..nkv {
                    let ko = base + (h * n + r) * hd;
                    let ks = &stg[ko..ko + hd];
                    let vs = &stg[ko + n * w..ko + n * w + hd];
                    let o = (h * max_ctx + p) * hd;
                    match &mut host[li] {
                        KvLayer::F32 { k, v } => {
                            k[o..o + hd].copy_from_slice(ks);
                            v[o..o + hd].copy_from_slice(vs);
                        }
                        KvLayer::Half { bf16, k, v } => {
                            let enc = |x: f32| {
                                if *bf16 {
                                    half::bf16::from_f32(x).to_bits()
                                } else {
                                    f16::from_f32(x).to_bits()
                                }
                            };
                            for (t, x) in k[o..o + hd].iter_mut().zip(ks) {
                                *t = enc(*x);
                            }
                            for (t, x) in v[o..o + hd].iter_mut().zip(vs) {
                                *t = enc(*x);
                            }
                        }
                        _ => unreachable!("hyb_host_kv_ok"),
                    }
                }
            }
        }
    }

    /// The forward of the scratch's `n` rows as launches on `g`'s stream: every layer, the
    /// last row's output norm into `x`, and (with `head`) the LM head into `logits`. At
    /// `n == 1` nothing depends on the position but the device int (`pos0` is unused), so
    /// a decode step captured once replays at every position.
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
        mut drain: Option<KvDrainFn<'_>>,
    ) -> bool {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let eps = cfg.rms_eps;
        let (nh, nkv, hd, rd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.rope_dim);
        let (nq, nk, ff) = (nh * hd, nkv * hd, cfg.d_ff);
        let inner = dev.n_v * dev.vd;
        let layers = self.weights.hybrid_layers.as_ref().expect("hybrid");
        let w = |o: Off| dev.small.at::<f32>(o) as *const f32;
        let (h, x) = (s.p(s.h), s.p(s.x));
        let dec = n == 1;
        let dpos = s.p(s.pos) as *const std::ffi::c_int;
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
        let attn_norm = |ld: &LayerDev| match ld {
            LayerDev::Ssm { attn_norm, .. } | LayerDev::Attn { attn_norm, .. } => *attn_norm,
        };
        // SAFETY (every launch below): the pointers are rows of this forward's own device
        // buffers on the cache's stream, sized for `n` rows of these widths (the scratch
        // for ROWS rows, the K/V mirror for `kv.cap >= pos0 + n` positions, the state for
        // every DeltaNet layer).
        unsafe {
            ok!(ck::rmsnorm_dev_f32(
                g.stream(),
                h,
                w(attn_norm(&dev.layers[0])),
                x,
                n,
                d,
                eps
            ));
            for (li, ld) in dev.layers.iter().enumerate() {
                let (ffn, post_norm) = match (ld, &layers[li]) {
                    (
                        &LayerDev::Ssm {
                            conv_w,
                            ssm_a,
                            dt_bias,
                            ssm_norm,
                            post_norm,
                            idx,
                            ..
                        },
                        HybridLayer::Ssm(b),
                    ) => {
                        let (qkv, cv, z, al, be, o) = (
                            s.p(s.qkv),
                            s.p(s.cv),
                            s.p(s.z),
                            s.p(s.al),
                            s.p(s.be),
                            s.p(s.o),
                        );
                        if dec {
                            if !accel::cuda_mm_multi(
                                g,
                                &[(&b.attn_qkv, qkv, dev.c), (&b.attn_gate, z, inner)],
                                x,
                                d,
                            ) || !accel::cuda_mm_multi(
                                g,
                                &[(&b.ssm_alpha, al, dev.n_v), (&b.ssm_beta, be, dev.n_v)],
                                x,
                                d,
                            ) {
                                return false;
                            }
                        } else if !accel::cuda_mm_shared(
                            g,
                            &[
                                (&b.attn_qkv, qkv, dev.c),
                                (&b.attn_gate, z, inner),
                                (&b.ssm_alpha, al, dev.n_v),
                                (&b.ssm_beta, be, dev.n_v),
                            ],
                            x,
                            d,
                            n,
                        ) {
                            return false;
                        }
                        let conv = ssm.at::<f32>(idx * dev.ssm_floats);
                        let state = ssm.at::<f32>(idx * dev.ssm_floats + (dev.conv_k - 1) * dev.c);
                        let tp = prof::begin(g);
                        ok!(ck::hyb_conv_silu(
                            g.stream(),
                            qkv,
                            w(conv_w),
                            conv,
                            cv,
                            n,
                            dev.c,
                            dev.conv_k
                        ));
                        prof::end(g, tp, || "conv".into());
                        let tp = prof::begin(g);
                        ok!(ck::hyb_delta_rule(
                            g.stream(),
                            cv,
                            al,
                            be,
                            w(ssm_a),
                            w(dt_bias),
                            state,
                            o,
                            n,
                            dev.n_v,
                            dev.n_qk,
                            dev.qk,
                            dev.c,
                            dev.vd
                        ));
                        ok!(ck::hyb_gated_rmsnorm(
                            g.stream(),
                            o,
                            z,
                            w(ssm_norm),
                            n * dev.n_v,
                            dev.vd,
                            eps
                        ));
                        prof::end(g, tp, || "delta rule + gated norm".into());
                        mm!(&b.ssm_out, o, x, d, inner);
                        (&b.ffn, post_norm)
                    }
                    (
                        &LayerDev::Attn {
                            q_norm,
                            k_norm,
                            post_norm,
                            slot,
                            ..
                        },
                        HybridLayer::FullAttention(b),
                    ) => {
                        let (qg, q, k, v, a) = (s.p(s.qg), s.p(s.q), s.p(s.k), s.p(s.v), s.p(s.a));
                        if !accel::cuda_mm_shared(
                            g,
                            &[(&b.w_q, qg, 2 * nq), (&b.w_k, k, nk), (&b.w_v, v, nk)],
                            x,
                            d,
                            n,
                        ) {
                            return false;
                        }
                        let (km, vm) = kv.kv(&dev.slot_geo, slot);
                        let kst = s.p(s.st + 2 * slot * n * nk);
                        let tp = prof::begin(g);
                        ok!(ck::hyb_attn_post(
                            g.stream(),
                            qg,
                            k,
                            v,
                            q_norm.map(w),
                            k_norm.map(w),
                            w(dev.inv),
                            q,
                            km as *mut std::ffi::c_void,
                            vm as *mut std::ffi::c_void,
                            kst,
                            kst.add(n * nk),
                            hd,
                            n * hd,
                            n,
                            nh,
                            nkv,
                            hd,
                            rd,
                            kv.cap,
                            if dec { dpos } else { std::ptr::null() },
                            pos0,
                            eps
                        ));
                        // This layer's rows start down to the host now, beside the layers
                        // that follow.
                        if let Some(dr) = drain.as_deref_mut() {
                            dr(g, li, slot, kst);
                        }
                        if dec {
                            ok!(ck::flash_attn_decode_f16_dpos(
                                g.stream(),
                                q,
                                km as *const std::ffi::c_void,
                                vm as *const std::ffi::c_void,
                                a,
                                nh,
                                nkv,
                                hd,
                                kv.cap,
                                dpos,
                                0,
                                0.0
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
                                kv.cap,
                                pos0,
                                n,
                                0,
                                0.0,
                                true
                            ));
                        }
                        ok!(ck::hyb_attn_gate(g.stream(), a, qg, n, nh, hd));
                        prof::end(g, tp, || "attn post + flash + gate".into());
                        mm!(&b.w_o, a, x, d, nq);
                        (&b.ffn, post_norm)
                    }
                    _ => return false,
                };
                // The branch's residual add and the FFN norm in one launch, the FFN, then its
                // add with the next layer's attention norm.
                ok!(ck::add_rmsnorm_f32(
                    g.stream(),
                    h,
                    x,
                    w(post_norm),
                    x,
                    n,
                    d,
                    eps
                ));
                let HybridFfn::Dense {
                    w_gate,
                    w_up,
                    w_down,
                } = ffn
                else {
                    return false;
                };
                let (gt, up) = (s.p(s.g), s.p(s.u));
                if !accel::cuda_swiglu_ffn(g, w_gate, w_up, w_down, x, gt, up, x, ff, d, n, false) {
                    return false;
                }
                match dev.layers.get(li + 1) {
                    Some(nl) => ok!(ck::add_rmsnorm_f32(
                        g.stream(),
                        h,
                        x,
                        w(attn_norm(nl)),
                        x,
                        n,
                        d,
                        eps
                    )),
                    None => ok!(ck::add_f32(g.stream(), h, x, n * d)),
                }
            }
            let last = s.p(s.h + (n - 1) * d);
            ok!(ck::rmsnorm_dev_f32(
                g.stream(),
                last,
                w(dev.output_norm),
                x,
                1,
                d,
                eps
            ));
        }
        let head_w = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        !head || accel::cuda_mm(g, head_w, x, s.p(s.logits), cfg.vocab_size, d, 1)
    }
}
