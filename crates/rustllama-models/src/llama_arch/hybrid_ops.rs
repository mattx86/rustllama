//! What the hybrid (Gated DeltaNet + gated attention: `qwen35`, dense FFN) device forwards
//! share across backends: the model's device plan (which layers, their small tensors packed
//! into one buffer, the DeltaNet geometry), the activation scratch's layout, and the
//! forward itself — every layer's ops in the host forward's order — written once over
//! [`HybOps`], the handful of device operations a backend provides. The CUDA forward
//! (`hybrid_dev.rs`: step graphs, the async K/V drain) keeps its own buffers and sequence
//! state; the SYCL and Metal ones (`hybrid_sycl.rs`, `hybrid_mlx.rs`: one in-order queue or
//! command buffer, one sync a chunk) share theirs (`hybrid_hv.rs`: host-visible memory, the
//! state written back after every chunk). Each runs [`LlamaModel::hyb_layers`].

use half::f16;
use rustllama_tensor::Tensor;

use super::{include_mtp_layers, HybridFfn, HybridLayer, KvCache, KvLayer, LlamaModel};
use crate::dev_seq::{align, Off, Packer};

/// Rows a device forward runs at a time (a longer prefill chunk runs as several).
pub(super) const ROWS: usize = 512;

/// One layer's small device tensors (offsets into the plan's packed buffer).
pub(super) enum LayerDev {
    Ssm {
        attn_norm: Off,
        conv_w: Off,
        ssm_a: Off,
        dt_bias: Off,
        ssm_norm: Off,
        post_norm: Off,
        /// Index among the DeltaNet layers (its state's place in the state buffer).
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

/// What a device forward needs of the model, decided once: the layers it runs, the small
/// tensors (norms, conv taps, decay constants, the RoPE table) packed in `small` for one
/// upload, and the geometry.
pub(super) struct HybPlan {
    pub(super) layers: Vec<LayerDev>,
    pub(super) output_norm: Off,
    /// The partial RoPE's inverse frequencies (`rd / 2`), the host's `theta^(-2i / rd)`.
    pub(super) inv: Off,
    pub(super) small: Vec<f32>,
    /// Per attention layer: (kv heads, head width).
    pub(super) slot_geo: Vec<(usize, usize)>,
    pub(super) n_main: usize,
    pub(super) n_ssm: usize,
    /// DeltaNet geometry: conv channels (the fused q|k|v width), conv taps, v heads, key
    /// heads, key / value head widths.
    pub(super) c: usize,
    pub(super) conv_k: usize,
    pub(super) n_v: usize,
    pub(super) n_qk: usize,
    pub(super) qk: usize,
    pub(super) vd: usize,
    /// Floats of one DeltaNet layer's state: the conv's `(k - 1) c`, then `n_v qk vd`.
    pub(super) ssm_floats: usize,
}

/// The activation scratch for up to `rows` rows: float offsets into one buffer.
#[derive(Clone, Copy)]
pub(super) struct HybLayout {
    pub(super) rows: usize,
    pub(super) h: Off,
    pub(super) x: Off,
    pub(super) qkv: Off,
    pub(super) cv: Off,
    pub(super) z: Off,
    pub(super) al: Off,
    pub(super) be: Off,
    pub(super) o: Off,
    pub(super) qg: Off,
    pub(super) q: Off,
    pub(super) k: Off,
    pub(super) v: Off,
    pub(super) a: Off,
    pub(super) g: Off,
    pub(super) u: Off,
    pub(super) logits: Off,
    /// One i32: the decode row's position (the CUDA step graph reads it on the device).
    pub(super) pos: Off,
    /// The attention layers' K and V rows for the host cache, a run of `n` rows: slot s's
    /// at `st + 2 s n w` (`w = nkv hd`), K head-major `[nkv][n][hd]`, its V `n w` after.
    /// `sst` (`2 slots w`) floats a row of capacity.
    pub(super) st: Off,
    pub(super) sst: usize,
    /// Floats in all.
    pub(super) total: usize,
}

/// The device operations the shared forward is written over. Pointers are device
/// addresses on the backend's queue / stream (USM on SYCL); every op is queued in order
/// and false means it could not be (the forward then fails and the host runs the rest).
pub(super) trait HybOps {
    /// Float `off` of the plan's small-tensor buffer.
    fn small(&self, off: Off) -> *const f32;
    /// Float `off` of the activation scratch.
    fn sp(&self, off: Off) -> *mut f32;
    /// DeltaNet layer `idx`'s conv state (`(k - 1) c`) and recurrent state.
    fn ssm(&self, idx: usize) -> (*mut f32, *mut f32);
    /// Attention slot `slot`'s K and V mirrors (f16, head-major) and their capacity.
    fn kv(&self, slot: usize) -> (*mut u16, *mut u16, usize);
    /// `y = rmsnorm(x) w` over `n` rows of `d`.
    fn rmsnorm(
        &mut self,
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        n: usize,
        d: usize,
        eps: f32,
    ) -> bool;
    /// `h += x; x = rmsnorm(h) w`.
    fn add_rmsnorm(
        &mut self,
        h: *mut f32,
        x: *mut f32,
        w: *const f32,
        n: usize,
        d: usize,
        eps: f32,
    ) -> bool;
    /// `h += x` over `len` floats.
    fn add(&mut self, h: *mut f32, x: *const f32, len: usize) -> bool;
    /// `y = W x` over `n` rows (`W` `[m][k]`).
    fn mm(&mut self, w: &Tensor, x: *const f32, y: *mut f32, m: usize, k: usize, n: usize) -> bool;
    /// Several matrices over one input: at one row the fused multi-matrix launch, else one
    /// activation quantization for the group.
    fn mm_group(
        &mut self,
        mats: &[(&Tensor, *mut f32, usize)],
        x: *const f32,
        k: usize,
        n: usize,
    ) -> bool;
    /// `x = W_down (silu(W_gate x) * (W_up x))` over `n` rows (`g` / `u`: `[n][ff]`
    /// scratch).
    #[allow(clippy::too_many_arguments)]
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
    ) -> bool;
    /// The causal depthwise conv + SiLU over `n` rows of `c` channels, `k` taps.
    #[allow(clippy::too_many_arguments)]
    fn conv_silu(
        &mut self,
        x: *const f32,
        w: *const f32,
        state: *mut f32,
        out: *mut f32,
        n: usize,
        c: usize,
        k: usize,
    ) -> bool;
    /// The gated delta rule over `n` conv'd rows (`scr`: dead FFN rows, `scr_floats` of
    /// them, for the chunked form).
    fn delta_rule(&mut self, a: &DeltaArgs) -> bool;
    /// `o = rmsnorm(o) w silu(z)` over `rows` rows of `width`.
    fn gated_rmsnorm(
        &mut self,
        o: *mut f32,
        z: *const f32,
        w: *const f32,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> bool;
    /// The gated attention's q / k / v after their projections: head norms, the partial
    /// RoPE, q into `q`, k / v into the mirrors and the host staging.
    fn attn_post(&mut self, a: &AttnPostArgs) -> bool;
    /// Causal attention of `n` rows at `pos0` over slot mirrors `km` / `vm`.
    #[allow(clippy::too_many_arguments)]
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
    ) -> bool;
    /// `a *= sigmoid(gate)`, the gate the second half of each `qg` head.
    fn attn_gate(&mut self, a: *mut f32, qg: *const f32, n: usize, nh: usize, hd: usize) -> bool;
    /// Attention layer `li`'s rows (slot `slot`) are staged at `kst` for the host cache.
    fn kv_staged(&mut self, _li: usize, _slot: usize, _kst: *const f32) {}
    /// `f` timed under `label` where the backend profiles (`RUSTLLAMA_PHASE_PROFILE`).
    fn timed(&mut self, _label: &'static str, f: impl FnOnce(&mut Self) -> bool) -> bool
    where
        Self: Sized,
    {
        f(self)
    }
}

/// [`HybOps::delta_rule`]'s operands.
pub(super) struct DeltaArgs {
    pub(super) qkv: *const f32,
    pub(super) al: *const f32,
    pub(super) be: *const f32,
    pub(super) ssm_a: *const f32,
    pub(super) dt_bias: *const f32,
    pub(super) state: *mut f32,
    pub(super) o: *mut f32,
    pub(super) n: usize,
    pub(super) n_v: usize,
    pub(super) n_qk: usize,
    pub(super) qk: usize,
    pub(super) c: usize,
    pub(super) vd: usize,
    pub(super) scr: *mut f32,
    pub(super) scr_floats: usize,
}

/// [`HybOps::attn_post`]'s operands.
pub(super) struct AttnPostArgs {
    pub(super) qg: *const f32,
    pub(super) k: *const f32,
    pub(super) v: *const f32,
    pub(super) qn: Option<*const f32>,
    pub(super) kn: Option<*const f32>,
    pub(super) inv: *const f32,
    pub(super) q: *mut f32,
    pub(super) km: *mut u16,
    pub(super) vm: *mut u16,
    pub(super) kst: *mut f32,
    pub(super) vst: *mut f32,
    /// Staging strides: row, head.
    pub(super) sst: usize,
    pub(super) shs: usize,
    pub(super) n: usize,
    pub(super) nh: usize,
    pub(super) nkv: usize,
    pub(super) hd: usize,
    pub(super) rd: usize,
    pub(super) cap: usize,
    pub(super) pos0: usize,
    pub(super) eps: f32,
}

impl LlamaModel {
    /// The plan of a device forward, or `None` where some layer is outside its scope
    /// (`hybrid_dev.rs`'s module doc). `fits(w, k)`: the backend runs `w` with that K.
    pub(super) fn hyb_plan(&self, fits: impl Fn(&Tensor, usize) -> bool) -> Option<HybPlan> {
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
        let nq = nh * hd;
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
                        && fits(&b.ssm_out, inner)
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
        Some(HybPlan {
            layers: devs,
            output_norm,
            inv,
            small: pk.0,
            slot_geo: vec![(nkv, hd); n_attn],
            n_main,
            n_ssm,
            c,
            conv_k,
            n_v,
            n_qk,
            qk,
            vd,
            ssm_floats: (conv_k - 1) * c + n_v * qk * vd,
        })
    }

    /// The scratch layout for `rows` rows.
    pub(super) fn hyb_layout(&self, plan: &HybPlan, rows: usize) -> HybLayout {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let (nq, nk) = (cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim);
        let inner = plan.n_v * plan.vd;
        let mut at = 0;
        let mut take = |len: usize| {
            let o = at;
            at += align(len);
            o
        };
        let (h, x) = (take(rows * d), take(rows * d));
        let (qkv, cv, z) = (take(rows * plan.c), take(rows * plan.c), take(rows * inner));
        let (al, be, o) = (
            take(rows * plan.n_v),
            take(rows * plan.n_v),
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
        let sst = 2 * plan.slot_geo.len() * nk;
        let st = take(rows * sst);
        HybLayout {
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
            total: at,
        }
    }

    /// The forward of the scratch's `n` rows at `pos0` (the residual in `s.h`) as ops on
    /// `o`: every layer, the last row's output norm into `s.x`, and (with `head`) the LM
    /// head into `s.logits`.
    pub(super) fn hyb_layers<O: HybOps>(
        &self,
        plan: &HybPlan,
        o: &mut O,
        s: &HybLayout,
        n: usize,
        pos0: usize,
        head: bool,
    ) -> bool {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let eps = cfg.rms_eps;
        let (nh, nkv, hd, rd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.rope_dim);
        let (nq, nk, ff) = (nh * hd, nkv * hd, cfg.d_ff);
        let inner = plan.n_v * plan.vd;
        let layers = self.weights.hybrid_layers.as_ref().expect("hybrid");
        let (h, x) = (o.sp(s.h), o.sp(s.x));
        let dec = n == 1;
        let attn_norm = |ld: &LayerDev| match ld {
            LayerDev::Ssm { attn_norm, .. } | LayerDev::Attn { attn_norm, .. } => *attn_norm,
        };
        if !o.rmsnorm(h, o.small(attn_norm(&plan.layers[0])), x, n, d, eps) {
            return false;
        }
        for (li, ld) in plan.layers.iter().enumerate() {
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
                    let (qkv, cv, z, al, be, ob) = (
                        o.sp(s.qkv),
                        o.sp(s.cv),
                        o.sp(s.z),
                        o.sp(s.al),
                        o.sp(s.be),
                        o.sp(s.o),
                    );
                    let proj = o.timed("dn in-proj", |o| {
                        if dec {
                            o.mm_group(
                                &[(&b.attn_qkv, qkv, plan.c), (&b.attn_gate, z, inner)],
                                x,
                                d,
                                1,
                            ) && o.mm_group(
                                &[(&b.ssm_alpha, al, plan.n_v), (&b.ssm_beta, be, plan.n_v)],
                                x,
                                d,
                                1,
                            )
                        } else {
                            o.mm_group(
                                &[
                                    (&b.attn_qkv, qkv, plan.c),
                                    (&b.attn_gate, z, inner),
                                    (&b.ssm_alpha, al, plan.n_v),
                                    (&b.ssm_beta, be, plan.n_v),
                                ],
                                x,
                                d,
                                n,
                            )
                        }
                    });
                    if !proj {
                        return false;
                    }
                    let (conv, state) = o.ssm(idx);
                    let cw = o.small(conv_w);
                    if !o.timed("conv", |o| {
                        o.conv_silu(qkv, cw, conv, cv, n, plan.c, plan.conv_k)
                    }) {
                        return false;
                    }
                    // The FFN's gate / up rows (g, then u) are dead here: the chunked form's
                    // scratch in prefill.
                    let da = DeltaArgs {
                        qkv: cv,
                        al,
                        be,
                        ssm_a: o.small(ssm_a),
                        dt_bias: o.small(dt_bias),
                        state,
                        o: ob,
                        n,
                        n_v: plan.n_v,
                        n_qk: plan.n_qk,
                        qk: plan.qk,
                        c: plan.c,
                        vd: plan.vd,
                        scr: o.sp(s.g),
                        scr_floats: s.u - s.g + s.rows * ff,
                    };
                    let sn = o.small(ssm_norm);
                    if !o.timed("delta rule + gated norm", |o| {
                        o.delta_rule(&da) && o.gated_rmsnorm(ob, z, sn, n * plan.n_v, plan.vd, eps)
                    }) {
                        return false;
                    }
                    if !o.timed("ssm_out", |o| o.mm(&b.ssm_out, ob, x, d, inner, n)) {
                        return false;
                    }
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
                    let (qg, q, k, v, a) = (o.sp(s.qg), o.sp(s.q), o.sp(s.k), o.sp(s.v), o.sp(s.a));
                    if !o.timed("attn q/k/v proj", |o| {
                        o.mm_group(
                            &[(&b.w_q, qg, 2 * nq), (&b.w_k, k, nk), (&b.w_v, v, nk)],
                            x,
                            d,
                            n,
                        )
                    }) {
                        return false;
                    }
                    let (km, vm, cap) = o.kv(slot);
                    let kst = o.sp(s.st + 2 * slot * n * nk);
                    let pa = AttnPostArgs {
                        qg,
                        k,
                        v,
                        qn: q_norm.map(|w| o.small(w)),
                        kn: k_norm.map(|w| o.small(w)),
                        inv: o.small(plan.inv),
                        q,
                        km,
                        vm,
                        kst,
                        // SAFETY: the staging slot holds 2 n nk floats (`HybLayout::st`).
                        vst: unsafe { kst.add(n * nk) },
                        sst: hd,
                        shs: n * hd,
                        n,
                        nh,
                        nkv,
                        hd,
                        rd,
                        cap,
                        pos0,
                        eps,
                    };
                    if !o.timed("attn post + flash + gate", |o| {
                        if !o.attn_post(&pa) {
                            return false;
                        }
                        // This layer's rows start down to the host now, beside the layers
                        // that follow.
                        o.kv_staged(li, slot, kst);
                        o.attn(q, km, vm, a, nh, nkv, hd, cap, pos0, n)
                            && o.attn_gate(a, qg, n, nh, hd)
                    }) {
                        return false;
                    }
                    if !o.timed("attn o", |o| o.mm(&b.w_o, a, x, d, nq, n)) {
                        return false;
                    }
                    (&b.ffn, post_norm)
                }
                _ => return false,
            };
            // The branch's residual add and the FFN norm in one op, the FFN, then its add
            // with the next layer's attention norm.
            let pn = o.small(post_norm);
            if !o.timed("norms + adds", |o| o.add_rmsnorm(h, x, pn, n, d, eps)) {
                return false;
            }
            let HybridFfn::Dense {
                w_gate,
                w_up,
                w_down,
            } = ffn
            else {
                return false;
            };
            let (gt, up) = (o.sp(s.g), o.sp(s.u));
            if !o.timed("ffn", |o| {
                o.swiglu_ffn(w_gate, w_up, w_down, x, gt, up, ff, d, n)
            }) {
                return false;
            }
            let next = o.timed("norms + adds", |o| match plan.layers.get(li + 1) {
                Some(nl) => o.add_rmsnorm(h, x, o.small(attn_norm(nl)), n, d, eps),
                None => o.add(h, x, n * d),
            });
            if !next {
                return false;
            }
        }
        // SAFETY: row n - 1 of the `rows`-row residual.
        let last = unsafe { h.add((n - 1) * d) };
        if !o.rmsnorm(last, o.small(plan.output_norm), x, 1, d, eps) {
            return false;
        }
        let head_w = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        !head || o.mm(head_w, x, o.sp(s.logits), cfg.vocab_size, d, 1)
    }

    /// Whether `kv`'s attention layers are host types the device forwards read and write
    /// (f32 or f16 / bf16, full-length slabs).
    pub(super) fn hyb_host_kv_ok(&self, plan: &HybPlan, kv: &KvCache) -> bool {
        let layers = kv.layers.shape();
        self.weights.hybrid_layers.as_ref().is_some_and(|hl| {
            hl.iter()
                .take(plan.n_main)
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

    /// The host K/V rows `< len` of every attention layer, as the f16 bits a mirror holds:
    /// `put(slot, half, head, rows)` (half 0 = K, 1 = V; `rows` = `len · hd` values).
    /// False = a host type the mirrors cannot take, or `put` refused.
    pub(super) fn hyb_seed_kv(
        &self,
        plan: &HybPlan,
        kv: &mut KvCache,
        len: usize,
        mut put: impl FnMut(usize, usize, usize, &[u16]) -> bool,
    ) -> bool {
        let max_ctx = kv.max_ctx;
        let host = kv.layers.host();
        let layers = self.weights.hybrid_layers.as_ref().expect("hybrid");
        let mut tmp: Vec<u16> = Vec::new();
        for (li, l) in layers.iter().take(plan.n_main).enumerate() {
            let HybridLayer::FullAttention(_) = l else {
                continue;
            };
            let Some(LayerDev::Attn { slot, .. }) = plan.layers.get(li) else {
                return false;
            };
            let (nkv, hd) = plan.slot_geo[*slot];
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
                    if !put(*slot, half, h, &tmp) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// The staged K/V rows of a run (`stg`, laid out as [`HybLayout::st`]) into the host
    /// cache's attention layers at `pos0..`, but for the slots already `done`.
    pub(super) fn hyb_drain(
        &self,
        plan: &HybPlan,
        kv: &mut KvCache,
        stg: &[f32],
        done: &[bool],
        n: usize,
        pos0: usize,
    ) {
        let max_ctx = kv.max_ctx;
        let host = kv.layers.host();
        for (li, ld) in plan.layers.iter().enumerate() {
            let LayerDev::Attn { slot, .. } = ld else {
                continue;
            };
            if done[*slot] {
                continue;
            }
            let (nkv, hd) = plan.slot_geo[*slot];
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
}
