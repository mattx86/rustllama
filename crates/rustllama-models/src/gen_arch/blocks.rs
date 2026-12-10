//! [`GenModel`]'s dense layers on the device blocks of the backends whose blocks take
//! them — SYCL (`rsl_decode_attn_block_usm` / `rsl_prefill_block_usm`) and Metal
//! (`rsl_mlx_decode_attn_block_f32` / `rsl_mlx_prefill_block_f32`) — with the generic
//! forward's extras: sandwich norms, GeGLU, per-layer RoPE tables, windows and the
//! attention soft-cap. The counterpart of the CUDA device forward (`dev.rs`), written once:
//! a backend provides the half-dozen calls of [`GenBlocks`] (accel's `sycl_gen_*` /
//! `mlx_gen_*`), this driver the plan, the layer walk, the fall-back and the K/V traffic.
//!
//! The host forward ran a SYCL GPU one projection at a time, or — below the tuned matvec
//! crossover, as on an Iris Xe — not at all: Gemma 3 1B prefilled 512 tokens in ~5.7 s on
//! the CPU there (llama.cpp SYCL ~1.4 s). On an Apple M4 it ran each projection as a
//! command buffer and a wait and attended on the CPU: decode 15 tok/s (llama.cpp 101).
//! Here a prefill chunk runs a layer per block call with the residual kept on the device,
//! and a decode step chains every layer with one wait.
//!
//! K/V: each slot has a mirror of every position on the device (head-major, in the
//! backend's per-thread context — f16 on both); the host `KvStore` (f16) stays the source
//! of truth. Every call's rows are copied into it once the call's layers are done (Metal's
//! prefill blocks chain: each is committed without a wait), and rows the mirror lacks (a
//! host decode, another thread, a cut-back sequence) are seeded from it, so the host
//! forward can take over at any layer and the device again at the next call. A decode
//! step that ran every layer may take the output norm and LM head into the chain too.
//!
//! Scope: Gemma 1 / 2 / 3, GLM-4 dense and the `RUSTLLAMA_GEN_FORWARD` dense models —
//! layers with their own K / V projections, RoPE, a dense FFN, head widths to 256; no
//! per-layer inputs, AltUp, LAuReL, sparse gate, V norm, K/V sharing, sinks, chunked
//! attention or NoPE temperature, and no Ouro loop norm (those stay on the host).
//! `RUSTLLAMA_GEN_SYCL=0|1` / `RUSTLLAMA_GEN_MLX=0|1` override the gates (default: the
//! backend's prefill block verdicts; decode also its decode block's).

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use half::slice::HalfFloatSliceExt;

use super::{Act, GenFfn, GenModel, GenState, KvStore, Step};
use crate::accel::{self, GenBlockLayer, GenRowSink};

/// What the block path needs of a model, decided once: each K/V slot's `(n_kv, hd)`, and
/// each layer's q head norm with this forward's attention scale folded in where it is not
/// the blocks' `1/sqrt(hd)`.
pub(in crate::gen_arch) struct BlockPlan {
    geo: Vec<(usize, usize)>,
    q_norm: Vec<Option<Vec<f32>>>,
}

/// The backends whose first block run has been logged.
static ENGAGED: AtomicU8 = AtomicU8::new(0);

/// A fresh [`GenState`]'s mirror identity (see `accel::sycl_gen_prepare`).
pub(in crate::gen_arch) fn next_tag() -> u64 {
    static TAG: AtomicU64 = AtomicU64::new(1);
    TAG.fetch_add(1, Ordering::Relaxed)
}

/// A backend's device blocks as this driver runs them. Each call works on the calling
/// thread's context; see the accel functions each forwards to.
trait GenBlocks {
    /// The backend's name in the log, and its bit in [`ENGAGED`].
    const NAME: &'static str;
    const BIT: u8;
    /// The gate: prefill, or a one-row decode step.
    fn enabled(decode: bool) -> bool;
    /// Mirrors with room for `end` positions, rows `[0, pos0)` valid for `tag` (at most
    /// `prefix_ok` of them kept; the rest from `seed(slot, from, sink)`).
    fn prepare(
        tag: u64,
        geo: &[(usize, usize)],
        prefix_ok: usize,
        pos0: usize,
        end: usize,
        seed: &mut dyn FnMut(usize, usize, &mut GenRowSink<'_>),
    ) -> bool;
    /// One layer over `n` rows at `pos0`; the residual kept on the device (`resident`: the
    /// previous call kept it). May return before the GPU is done (Metal chains): the K/V
    /// it writes is read only after [`GenBlocks::prefill_fetch`] or [`GenBlocks::settle`].
    fn prefill(
        l: &GenBlockLayer,
        slot: usize,
        pos0: usize,
        n: usize,
        h: &mut [f32],
        resident: bool,
    ) -> bool;
    /// The kept residual into `h` (waits for every layer).
    fn prefill_fetch(h: &mut [f32]) -> bool;
    /// Wait for the layers [`GenBlocks::prefill`] left running (none on SYCL).
    fn settle() {}
    /// One layer of a decode step (`step` of `n_steps`), CHAINED: nothing is waited for
    /// until [`GenBlocks::decode_drain`]. A decline leaves the chain for the drain.
    #[allow(clippy::too_many_arguments)]
    fn decode(
        l: &GenBlockLayer,
        slot: usize,
        step: usize,
        n_steps: usize,
        pos: usize,
        h: &mut [f32],
        resident: bool,
    ) -> bool;
    /// Complete the chained layers, the residual into `h`.
    fn decode_drain(h: &mut [f32]) -> bool;
    /// [`GenBlocks::decode_drain`] with the output norm and LM head in the chain:
    /// `Some(Ok(true))` = `h` and `logits` written, `Some(Ok(false))` = drained without
    /// logits, `Some(Err(()))` = the GPU failed (`h` stale), `None` = nothing done (drain as
    /// usual).
    fn decode_drain_head(
        _h: &mut [f32],
        _norm: &[f32],
        _eps: f32,
        _head: &rustllama_tensor::Tensor,
        _logits: &mut [f32],
    ) -> Option<Result<bool, ()>> {
        None
    }
    /// Slot `slot`'s mirror rows `[pos0, pos0 + n)` as f16 bits, a (position, kv head) a call.
    fn read_rows(slot: usize, pos0: usize, n: usize, sink: &mut GenRowSink<'_>) -> bool;
}

struct Sycl;

impl GenBlocks for Sycl {
    const NAME: &'static str = "SYCL";
    const BIT: u8 = 1;
    fn enabled(decode: bool) -> bool {
        if decode {
            accel::sycl_gen_decode_enabled()
        } else {
            accel::sycl_gen_enabled()
        }
    }
    fn prepare(
        tag: u64,
        geo: &[(usize, usize)],
        prefix_ok: usize,
        pos0: usize,
        end: usize,
        seed: &mut dyn FnMut(usize, usize, &mut GenRowSink<'_>),
    ) -> bool {
        accel::sycl_gen_prepare(tag, geo, prefix_ok, pos0, end, seed)
    }
    fn prefill(
        l: &GenBlockLayer,
        slot: usize,
        pos0: usize,
        n: usize,
        h: &mut [f32],
        resident: bool,
    ) -> bool {
        accel::sycl_gen_prefill(l, slot, pos0, n, h, resident)
    }
    fn prefill_fetch(h: &mut [f32]) -> bool {
        accel::fetch_resident_prefill_hidden_sycl_f32(h)
    }
    fn decode(
        l: &GenBlockLayer,
        slot: usize,
        step: usize,
        n_steps: usize,
        pos: usize,
        h: &mut [f32],
        resident: bool,
    ) -> bool {
        accel::sycl_gen_decode(l, slot, step, n_steps, pos, h, resident)
    }
    fn decode_drain(h: &mut [f32]) -> bool {
        accel::sycl_gen_decode_drain(h)
    }
    fn read_rows(slot: usize, pos0: usize, n: usize, sink: &mut GenRowSink<'_>) -> bool {
        accel::sycl_gen_read_rows(slot, pos0, n, sink)
    }
}

struct Mlx;

impl GenBlocks for Mlx {
    const NAME: &'static str = "Metal";
    const BIT: u8 = 2;
    fn enabled(decode: bool) -> bool {
        if decode {
            accel::mlx_gen_decode_enabled()
        } else {
            accel::mlx_gen_enabled()
        }
    }
    fn prepare(
        tag: u64,
        geo: &[(usize, usize)],
        prefix_ok: usize,
        pos0: usize,
        end: usize,
        seed: &mut dyn FnMut(usize, usize, &mut GenRowSink<'_>),
    ) -> bool {
        accel::mlx_gen_prepare(tag, geo, prefix_ok, pos0, end, seed)
    }
    fn prefill(
        l: &GenBlockLayer,
        slot: usize,
        pos0: usize,
        n: usize,
        h: &mut [f32],
        resident: bool,
    ) -> bool {
        accel::mlx_gen_prefill(l, slot, pos0, n, h, resident)
    }
    fn prefill_fetch(h: &mut [f32]) -> bool {
        accel::mlx_gen_prefill_fetch(h)
    }
    fn settle() {
        accel::mlx_gen_prefill_settle();
    }
    fn decode(
        l: &GenBlockLayer,
        slot: usize,
        _step: usize,
        _n_steps: usize,
        pos: usize,
        h: &mut [f32],
        _resident: bool,
    ) -> bool {
        // (The Metal context tracks its own open chain.)
        accel::mlx_gen_decode(l, slot, pos, h)
    }
    fn decode_drain(h: &mut [f32]) -> bool {
        accel::mlx_gen_decode_drain(h)
    }
    fn decode_drain_head(
        h: &mut [f32],
        norm: &[f32],
        eps: f32,
        head: &rustllama_tensor::Tensor,
        logits: &mut [f32],
    ) -> Option<Result<bool, ()>> {
        accel::mlx_gen_decode_drain_head(h, norm, eps, head, logits)
    }
    fn read_rows(slot: usize, pos0: usize, n: usize, sink: &mut GenRowSink<'_>) -> bool {
        accel::mlx_gen_read_rows(slot, pos0, n, sink)
    }
}

impl GenModel {
    /// [`BlockPlan`], or `None` where some layer is outside the scope (module doc).
    fn block_plan_build(&self) -> Option<BlockPlan> {
        if self.ple.is_some() || self.altup.is_some() || self.tail_from.is_some() {
            return None;
        }
        let mut geo = vec![(0usize, 0usize); self.n_kv_slots];
        for s in &self.steps {
            let Step::Layer { layer, kv } = *s else {
                return None;
            };
            let l = &self.layers[layer];
            if !l.writes_kv || geo[kv] != (0, 0) {
                return None;
            }
            geo[kv] = (l.n_kv, l.hd);
        }
        if geo.contains(&(0, 0)) {
            return None;
        }
        let mut q_norm = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let simple = l.wk.is_some()
                && l.wv.is_some()
                && !l.v_norm
                && l.out_scale.is_none()
                && l.ple.is_none()
                && l.altup.is_none()
                && l.laurel.is_none()
                && !l.qk_l2
                && l.rope.is_some()
                && l.chunk.is_none()
                && l.sinks.is_none()
                && l.nope_temp.is_none()
                && l.sparsity.is_none()
                && matches!(l.ffn, GenFfn::Dense(_))
                && l.hd % 16 == 0
                && l.hd <= 256
                && l.n_kv > 0
                && l.n_heads % l.n_kv == 0;
            if !simple {
                return None;
            }
            // The blocks scale scores by 1/sqrt(hd); this forward's own scale (Gemma's
            // `query_pre_attn_scalar`) rides q's head norm, where there is one.
            let qs = self.attn_scale * (l.hd as f32).sqrt();
            let qn = if (qs - 1.0).abs() <= 1e-6 {
                l.q_norm.clone()
            } else {
                Some(l.q_norm.as_ref()?.iter().map(|w| w * qs).collect())
            };
            q_norm.push(qn);
        }
        Some(BlockPlan { geo, q_norm })
    }

    /// Layer `li` as the device blocks take it.
    fn block_layer<'a>(&'a self, plan: &'a BlockPlan, li: usize) -> Option<GenBlockLayer<'a>> {
        let l = &self.layers[li];
        let GenFfn::Dense(m) = &l.ffn else {
            return None;
        };
        Some(GenBlockLayer {
            wq: &l.wq,
            wk: l.wk.as_ref()?,
            wv: l.wv.as_ref()?,
            wo: &l.wo,
            gate: &m.gate,
            up: &m.up,
            down: &m.down,
            d_ff: m.d_ff,
            attn_norm: &l.attn_norm,
            ffn_norm: &l.ffn_norm,
            post_attn_norm: l.post_attn_norm.as_deref(),
            post_ffn_norm: l.post_ffn_norm.as_deref(),
            q_norm: plan.q_norm[li].as_deref(),
            k_norm: l.k_norm.as_deref(),
            bias: (l.bq.as_deref(), l.bk.as_deref(), l.bv.as_deref()),
            inv_freq: &self.rope_tables[l.rope?],
            n_heads: l.n_heads,
            n_kv: l.n_kv,
            hd: l.hd,
            d_model: self.d_model,
            eps: self.eps,
            window: l.window.unwrap_or(0) as u32,
            softcap: self.attn_softcap.unwrap_or(0.0),
            gelu: self.act == Act::GeluTanh,
        })
    }

    /// Run the leading layers of a chunk (`n` rows at `pos0`, the embedded residual in
    /// `h`) on a backend's device blocks — Metal where its gate is on, else SYCL:
    /// `Some((i, head))` = steps `[0, i)` ran and `h` is the residual after them (the host
    /// takes over at step `i`), and where `head` the output norm and LM head ran too, into
    /// `logits` (the last row's, before any final soft-cap) — offered only for a one-row
    /// step that ran every layer; `None` = nothing ran, `h` is as it was.
    pub(super) fn block_rows(
        &self,
        st: &mut GenState,
        h: &mut [f32],
        n: usize,
        pos0: usize,
        logits: Option<&mut [f32]>,
    ) -> Option<(usize, bool)> {
        if super::trace_on() || super::mm_check().is_some() {
            return None;
        }
        let decode = n == 1;
        if Mlx::enabled(decode) {
            self.rows_on::<Mlx>(st, h, n, pos0, logits)
        } else if Sycl::enabled(decode) {
            self.rows_on::<Sycl>(st, h, n, pos0, logits)
        } else {
            None
        }
    }

    fn rows_on<B: GenBlocks>(
        &self,
        st: &mut GenState,
        h: &mut [f32],
        n: usize,
        pos0: usize,
        logits: Option<&mut [f32]>,
    ) -> Option<(usize, bool)> {
        let decode = n == 1;
        let plan = self
            .blocks
            .get_or_init(|| self.block_plan_build())
            .as_ref()?;
        let end = pos0 + n;
        let kv = &st.kv;
        let prepared = B::prepare(
            st.blk_tag,
            &plan.geo,
            st.blk_ok,
            pos0,
            end,
            &mut |s, from, sink| seed_rows(&kv[s], plan.geo[s], from, pos0, sink),
        );
        if !prepared {
            return None;
        }
        // From here the mirrors past `pos0` may hold this call's rows, which a failure
        // below leaves to the host to rewrite: trust them only once it succeeds.
        st.blk_ok = st.blk_ok.min(pos0);
        let n_steps = self.steps.len();
        let mut done = 0;
        for (i, s) in self.steps.iter().enumerate() {
            let Step::Layer { layer, kv } = *s else {
                break;
            };
            let Some(l) = self.block_layer(plan, layer) else {
                break;
            };
            crate::accel::set_current_layer_idx(layer as u32);
            let ran = if decode {
                B::decode(&l, kv, i, n_steps, pos0, h, i > 0)
            } else {
                B::prefill(&l, kv, pos0, n, h, i > 0)
            };
            if !ran {
                break;
            }
            done = i + 1;
        }
        if done == 0 {
            // (A first layer that declines leaves nothing open; a GPU failure inside it may
            // have left earlier work to wait for.)
            B::settle();
            return None;
        }
        // The output norm and LM head in the decode chain, where every layer ran.
        let mut head = false;
        let fetched = if decode {
            let in_chain = match logits {
                Some(lg) if done == n_steps => {
                    B::decode_drain_head(h, &self.output_norm, self.eps, &self.output, lg)
                }
                _ => None,
            };
            match in_chain {
                Some(Ok(l)) => {
                    head = l;
                    true
                }
                Some(Err(())) => false,
                None => B::decode_drain(h),
            }
        } else {
            B::prefill_fetch(h)
        };
        if !fetched {
            // `h` is still the input; the host reruns the chunk from the first layer.
            B::settle();
            return None;
        }
        // Every layer's rows go to the host store now that the GPU is done with them.
        for s in &self.steps[..done] {
            if let Step::Layer { kv, .. } = *s {
                copy_rows_out::<B>(&mut st.kv[kv], kv, pos0, n);
            }
        }
        if done == n_steps {
            st.blk_ok = end;
        }
        if ENGAGED.fetch_or(B::BIT, Ordering::Relaxed) & B::BIT == 0 {
            tracing::info!(
                "{} device blocks ENGAGED for the generic forward — {done} of {n_steps} layers \
                 of a {n}-row call (sandwich norms / GeGLU in the blocks; logged once)",
                B::NAME
            );
        }
        Some((done, head))
    }
}

/// Hand rows `[from, pos0)` of one slot's host store to `sink` (each (position, kv head)'s
/// `hd` f16 bits) — a windowed slot's ring holds only its last positions, all its attention
/// reads.
fn seed_rows(
    kv: &KvStore,
    (nkv, hd): (usize, usize),
    from: usize,
    pos0: usize,
    sink: &mut GenRowSink<'_>,
) {
    let lo = match kv.ring {
        Some(c) => from.max(pos0.saturating_sub(c)),
        None => from,
    };
    let (ks, vs): (&[u16], &[u16]) = (kv.k.reinterpret_cast(), kv.v.reinterpret_cast());
    for p in lo..pos0 {
        let o = kv.slot(p) * kv.row;
        if o + kv.row > ks.len() {
            break;
        }
        for hh in 0..nkv {
            let at = o + hh * hd;
            sink(p, hh, &ks[at..at + hd], &vs[at..at + hd]);
        }
    }
}

/// Copy rows `[pos0, pos0 + n)` of slot `slot`'s device mirror into its host store.
fn copy_rows_out<B: GenBlocks>(kv: &mut KvStore, slot: usize, pos0: usize, n: usize) {
    kv.reserve(pos0 + n);
    let row = kv.row;
    let offs: Vec<usize> = (pos0..pos0 + n).map(|p| kv.slot(p) * row).collect();
    let (kd, vd) = (&mut kv.k, &mut kv.v);
    let (kd, vd): (&mut [u16], &mut [u16]) = (kd.reinterpret_cast_mut(), vd.reinterpret_cast_mut());
    B::read_rows(slot, pos0, n, &mut |p, hh, kr, vr| {
        let hd = kr.len();
        let dst = offs[p - pos0] + hh * hd;
        kd[dst..dst + hd].copy_from_slice(kr);
        vd[dst..dst + hd].copy_from_slice(vr);
    });
}
