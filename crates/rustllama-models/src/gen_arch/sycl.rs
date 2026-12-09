//! [`GenModel`]'s dense layers on the SYCL device blocks — the decode and prefill blocks
//! the llama path runs (`rsl_decode_attn_block_usm` / `rsl_prefill_block_usm`), with the
//! generic forward's extras: sandwich norms, GeGLU, per-layer RoPE tables, windows and
//! the attention soft-cap. The SYCL counterpart of the CUDA device forward (`dev.rs`).
//!
//! The host forward ran a SYCL GPU one projection at a time, or — below the tuned matvec
//! crossover, as on an Iris Xe — not at all: Gemma 3 1B prefilled 512 tokens in ~5.7 s on
//! the CPU there (llama.cpp SYCL ~1.4 s). Here a prefill chunk runs a layer per block call
//! with the residual kept on the device, and a decode step chains every layer with one
//! sync.
//!
//! K/V: each slot has an f16 mirror of every position on the device (head-major, in the
//! thread's USM context — `accel::sycl_gen_prepare`); the host `KvStore` stays the source
//! of truth. Every block's rows are copied into it, and rows the mirror lacks (a host
//! decode, another thread, a cut-back sequence) are seeded from it, so the host forward
//! can take over at any layer and the device again at the next call.
//!
//! Scope: Gemma 1 / 2 / 3, GLM-4 dense and the `RUSTLLAMA_GEN_FORWARD` dense models —
//! layers with their own K / V projections, RoPE, a dense FFN, head widths to 256; no
//! per-layer inputs, AltUp, LAuReL, sparse gate, V norm, K/V sharing, sinks, chunked
//! attention or NoPE temperature, and no Ouro loop norm (those stay on the host).
//! `RUSTLLAMA_GEN_SYCL=0|1` overrides the gate (default: the SYCL prefill block's
//! verdicts; decode also the decode block's).

use std::sync::atomic::{AtomicU64, Ordering};

use half::slice::HalfFloatSliceExt;

use super::{Act, GenFfn, GenModel, GenState, KvStore, Step};
use crate::accel::{self, SyclGenLayer};

/// What the SYCL path needs of a model, decided once: each K/V slot's `(n_kv, hd)`, and
/// each layer's q head norm with this forward's attention scale folded in where it is not
/// the blocks' `1/sqrt(hd)`.
pub(in crate::gen_arch) struct SyclPlan {
    geo: Vec<(usize, usize)>,
    q_norm: Vec<Option<Vec<f32>>>,
}

/// A fresh [`GenState`]'s mirror identity (see `accel::sycl_gen_prepare`).
pub(in crate::gen_arch) fn next_tag() -> u64 {
    static TAG: AtomicU64 = AtomicU64::new(1);
    TAG.fetch_add(1, Ordering::Relaxed)
}

impl GenModel {
    /// [`SyclPlan`], or `None` where some layer is outside the scope (module doc).
    fn sycl_plan_build(&self) -> Option<SyclPlan> {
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
        Some(SyclPlan { geo, q_norm })
    }

    /// Layer `li` as the SYCL blocks take it.
    fn sycl_layer<'a>(&'a self, plan: &'a SyclPlan, li: usize) -> Option<SyclGenLayer<'a>> {
        let l = &self.layers[li];
        let GenFfn::Dense(m) = &l.ffn else {
            return None;
        };
        Some(SyclGenLayer {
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
    /// `h`) on the SYCL blocks: `Some(i)` = steps `[0, i)` ran and `h` is the residual
    /// after them (the host takes over at step `i`); `None` = nothing ran, `h` is as it
    /// was.
    pub(super) fn sycl_rows(
        &self,
        st: &mut GenState,
        h: &mut [f32],
        n: usize,
        pos0: usize,
    ) -> Option<usize> {
        let decode = n == 1;
        let on = if decode {
            accel::sycl_gen_decode_enabled()
        } else {
            accel::sycl_gen_enabled()
        };
        if !on || super::trace_on() || super::mm_check().is_some() {
            return None;
        }
        let plan = self.sycl.get_or_init(|| self.sycl_plan_build()).as_ref()?;
        let end = pos0 + n;
        let kv = &st.kv;
        let prepared = accel::sycl_gen_prepare(
            st.sycl_tag,
            &plan.geo,
            st.sycl_ok,
            pos0,
            end,
            |s, from, k, v, cap| seed_slot(&kv[s], plan.geo[s], from, pos0, k, v, cap),
        );
        if !prepared {
            return None;
        }
        // From here the mirrors past `pos0` may hold this call's rows, which a failure
        // below leaves to the host to rewrite: trust them only once it succeeds.
        st.sycl_ok = st.sycl_ok.min(pos0);
        let n_steps = self.steps.len();
        let mut done = 0;
        for (i, s) in self.steps.iter().enumerate() {
            let Step::Layer { layer, kv } = *s else {
                break;
            };
            let Some(l) = self.sycl_layer(plan, layer) else {
                break;
            };
            crate::accel::set_current_layer_idx(layer as u32);
            let ran = if decode {
                accel::sycl_gen_decode(&l, kv, i, n_steps, pos0, h, i > 0)
            } else {
                accel::sycl_gen_prefill(&l, kv, pos0, n, h, i > 0)
            };
            if !ran {
                break;
            }
            done = i + 1;
            if !decode {
                // The block synced: its rows go to the host store now.
                copy_rows_out(&mut st.kv[kv], kv, plan.geo[kv], pos0, n);
            }
        }
        if done == 0 {
            return None;
        }
        let fetched = if decode {
            accel::sycl_gen_decode_drain(h)
        } else {
            accel::fetch_resident_prefill_hidden_sycl_f32(h)
        };
        if !fetched {
            // `h` is still the input; the host reruns the chunk from the first layer.
            return None;
        }
        if decode {
            for s in &self.steps[..done] {
                if let Step::Layer { kv, .. } = *s {
                    copy_rows_out(&mut st.kv[kv], kv, plan.geo[kv], pos0, 1);
                }
            }
        }
        if done == n_steps {
            st.sycl_ok = end;
        }
        Some(done)
    }
}

/// Seed mirror rows `[from, pos0)` of one slot (`k` / `v`: `[n_kv][cap][hd]` f16 bits)
/// from its host store — a windowed slot's ring holds only its last positions, all its
/// attention reads.
fn seed_slot(
    kv: &KvStore,
    (nkv, hd): (usize, usize),
    from: usize,
    pos0: usize,
    k: &mut [u16],
    v: &mut [u16],
    cap: usize,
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
            let src = o + hh * hd;
            let dst = (hh * cap + p) * hd;
            k[dst..dst + hd].copy_from_slice(&ks[src..src + hd]);
            v[dst..dst + hd].copy_from_slice(&vs[src..src + hd]);
        }
    }
}

/// Copy rows `[pos0, pos0 + n)` of slot `slot`'s mirror into its host store.
fn copy_rows_out(kv: &mut KvStore, slot: usize, (nkv, hd): (usize, usize), pos0: usize, n: usize) {
    kv.reserve(pos0 + n);
    let row = kv.row;
    let offs: Vec<usize> = (pos0..pos0 + n).map(|p| kv.slot(p) * row).collect();
    let (kd, vd) = (&mut kv.k, &mut kv.v);
    let (kd, vd): (&mut [u16], &mut [u16]) = (kd.reinterpret_cast_mut(), vd.reinterpret_cast_mut());
    accel::sycl_gen_mirror(slot, |km, vm, cap| {
        for (t, &o) in offs.iter().enumerate() {
            let p = pos0 + t;
            for hh in 0..nkv {
                let src = (hh * cap + p) * hd;
                let dst = o + hh * hd;
                kd[dst..dst + hd].copy_from_slice(&km[src..src + hd]);
                vd[dst..dst + hd].copy_from_slice(&vm[src..src + hd]);
            }
        }
    });
}
