//! The PIPELINED decode: an engine-facing capability a backend implements.
//!
//! A synchronous decode step runs the forward, waits for the device, reads the logits,
//! samples on the host and only then starts the next step: the device idles through the
//! wait's wake-up, the read-back, the sampling, the next token's embedding and the encode of
//! its first layers — on an Apple M4 ~0.36 ms of a Qwen3-0.6B token. A pipelined step keeps
//! its token ON THE DEVICE: the step ends with a device pick of the token into a slot and the
//! next step starts from that slot, so the host can submit step t + 1 before it reads token t.
//! The engine drives it through [`PipelinedDecode`] (`submit`, `collect`, `discard`); where a
//! stop (EOS, a stop string, max_tokens) ends generation, the one step submitted past it is
//! discarded and its K/V row dropped.
//!
//! [`DevicePipe`] implements it over the dense / MoE llama forward and the accel hooks
//! (`accel::pipe_*`): Metal's decode chain takes them (the device embedding gather opens the
//! chain, the in-chain head closes it with the argmax). Any step the device does not take
//! (a declined layer, a head on the host) computes its logits on the host and is sampled
//! there — the same token, just synchronous.
//!
//! A SAMPLED decode (temperature, top-k up to 64, top-p, min-p) runs the same way with the
//! step's uniform drawn ahead on the host ([`PipePicker`]): the device draws the token from
//! it, and the engine, while the next step runs, samples step t's logits with its OWN sampler
//! — the synchronous decode's exact token, RNG stream included. Where the two part (a
//! rounding at a cut or a draw boundary), the step submitted from the device's token is
//! discarded and resubmitted from the engine's: the output is the synchronous decode's.
//!
//! The repetition / frequency / presence penalties ride the draw too ([`PenArgs`]): the
//! window is the last [`PEN_WIN`] tokens of the history the token is sampled after — the
//! host's part, plus the step's input token where that is still on the device (the device
//! reads it from its slot). Every serve request carries some penalty (an arch table's
//! presence 1.0 or the default repetition 1.1), so without them no request pipelined, greedy
//! ones included: a greedy decode with penalties draws with top-k 1, no uniform. The device
//! penalizes the head's logits in place and keeps the raw values, which the host's read puts
//! back — the engine verifies against the head's own logits.

use crate::llama_arch::{KvCache, LlamaModel};
use std::sync::atomic::{AtomicU64, Ordering};

/// Decode steps (process-wide) whose token stayed on the device.
static DEVICE_STEPS: AtomicU64 = AtomicU64::new(0);
/// Sampled steps (process-wide) whose device draw the engine's sampler overruled.
static REDRAWS: AtomicU64 = AtomicU64::new(0);

/// How many pipelined decode steps kept their token on the device so far (this process):
/// `model bench` reports it, and `tune --pipe-decode` reads it to tell an arm that engaged.
pub fn device_steps() -> u64 {
    DEVICE_STEPS.load(Ordering::Relaxed)
}

/// How many sampled pipelined steps drew a token the engine's sampler did not (this
/// process): each cost the step submitted after it.
pub fn redraws() -> u64 {
    REDRAWS.load(Ordering::Relaxed)
}

/// The largest top-k a sampled pipelined step takes (the device draw keeps the top-k
/// candidates).
pub const PIPE_TOP_K_MAX: u32 = 64;

/// A sampled step's draw: the engine sampler's uniform for the step, 1 / temperature, top-k
/// (1..=[`PIPE_TOP_K_MAX`]), top-p (1 = off) and min-p (0 = off), after the penalties `pen`
/// (where `Some`). A greedy decode with penalties draws with top-k 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleArgs {
    pub u: f32,
    pub inv_temp: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub pen: Option<PenArgs>,
}

/// The penalty window's length (the engine's `PENALTY_LAST_N`).
pub const PEN_WIN: usize = 64;

/// A step's repetition / frequency / presence penalties (`sampling::apply_all_penalties`):
/// over the last [`PEN_WIN`] tokens of the history the step's token is sampled after — the
/// `win[..n]` the host knows, then the step's INPUT token, appended where it is known (by the
/// device, where it is still there).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenArgs {
    pub repeat: f32,
    pub frequency: f32,
    pub presence: f32,
    pub n: u8,
    pub win: [u32; PEN_WIN - 1],
}

impl PenArgs {
    /// The penalties over the last `PEN_WIN - 1` tokens of `before` (the history before the
    /// step's input token).
    pub fn new(repeat: f32, frequency: f32, presence: f32, before: &[u32]) -> Self {
        let tail = &before[before.len().saturating_sub(PEN_WIN - 1)..];
        let mut win = [0u32; PEN_WIN - 1];
        win[..tail.len()].copy_from_slice(tail);
        Self {
            repeat,
            frequency,
            presence,
            n: tail.len() as u8,
            win,
        }
    }
}

/// `sampling::apply_all_penalties` over `window` (at most [`PEN_WIN`] tokens): each distinct
/// token once, repetition `v >= 0 ? v / repeat : v * repeat`, then `- (frequency * count +
/// presence)`.
pub fn apply_penalties_ref(logits: &mut [f32], window: &[u32], p: &PenArgs) {
    let window = &window[window.len().saturating_sub(PEN_WIN)..];
    for (i, &t) in window.iter().enumerate() {
        let idx = t as usize;
        if idx >= logits.len() || window[..i].contains(&t) {
            continue;
        }
        let mut v = logits[idx];
        if p.repeat != 1.0 {
            v = if v >= 0.0 { v / p.repeat } else { v * p.repeat };
        }
        if p.frequency != 0.0 || p.presence != 0.0 {
            let c = window.iter().filter(|&&u| u == t).count();
            v -= p.frequency * c as f32 + p.presence;
        }
        logits[idx] = v;
    }
}

/// A pipelined step's input token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipeInput {
    /// A token the host knows (the last prompt token, a host-sampled token).
    Host(u32),
    /// The token the previous submitted step picks.
    Prev,
}

/// How a pipelined step picks its token. Grammar, logprobs, logit bias, DRY, a top-k past
/// [`PIPE_TOP_K_MAX`] (or none) and the other samplers stay synchronous.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PipeSample {
    /// `sampling::argmax` of the logits: the largest, ties to the lower index.
    Greedy,
    /// A draw ([`sample_ref`]'s semantics), verified by the engine.
    Sample(SampleArgs),
}

/// A submitted step, to [`PipelinedDecode::collect`] or [`PipelinedDecode::discard`].
#[derive(Debug)]
#[must_use]
pub struct PipeTicket {
    step: u64,
    pos: u32,
}

impl PipeTicket {
    /// The position the step decoded.
    pub fn pos(&self) -> u32 {
        self.pos
    }
}

/// A device failure inside a pipelined step: the sequence's state past the last collected
/// token is not valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipeError;

impl std::fmt::Display for PipeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("pipelined decode step failed on the device")
    }
}

impl std::error::Error for PipeError {}

/// The engine-facing pipelined decode. At most ONE step may be in flight when `submit` is
/// called (the engine submits step t + 1, then collects step t).
pub trait PipelinedDecode {
    /// Run the decode step at `pos` from `input`, leaving it running where the backend can.
    fn submit(
        &mut self,
        input: PipeInput,
        pos: u32,
        sample: PipeSample,
    ) -> Result<PipeTicket, PipeError>;
    /// The token step `t` picked (waits for it), and where `logits` is given (`vocab` long),
    /// the step's logits into it — the synchronous forward's, bit for bit.
    fn collect(&mut self, t: PipeTicket, logits: Option<&mut [f32]>) -> Result<u32, PipeError>;
    /// Drop a submitted step nobody wants: wait for it and cut the sequence back to its
    /// position (its K/V row is no longer part of the sequence).
    fn discard(&mut self, t: PipeTicket);
    /// Steps whose token stayed on the device / steps sampled on the host.
    fn counts(&self) -> (u64, u64);
    /// The length of a step's logits.
    fn vocab(&self) -> usize;
}

/// What ended a [`run_greedy`] run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipeEnd {
    /// `emit` asked to stop (a stop token or string, a closed stream). The one step
    /// submitted past it was discarded.
    Stopped,
    /// `max_new` tokens were emitted.
    Exhausted,
    /// Continue synchronously with `input` at `pos`: the context window's end (the caller
    /// may shift it), or a device failure — then the sequence's state past `pos` is not
    /// valid and the caller cuts its cache back to `pos`.
    Continue { input: u32, pos: u32 },
}

/// How the engine picks a pipelined run's tokens ([`run_pipelined`]).
pub trait PipePicker {
    /// The pick of the next step to be submitted. A sampled picker draws the step's uniform
    /// ahead of its own sampler (a look-ahead copy of its RNG). `host_input`: the step's input
    /// token is one the picker already took (the run's first input, or its own pick after a
    /// redraw) — else it is the device's pick of the step before, not yet verified (a penalty
    /// window then ends before it: the device appends it).
    fn next_sample(&mut self, host_input: bool) -> PipeSample;
    /// Whether each collected step's token is the engine's own pick from its logits
    /// ([`Self::verify`]) rather than the device's.
    fn verifies(&self) -> bool;
    /// The engine's token for a collected step from its logits (its sampler, consuming its
    /// RNG as the synchronous decode does). Only where [`Self::verifies`].
    fn verify(&mut self, logits: &mut [f32]) -> u32;
    /// A step was discarded or the device drew another token: the look-ahead restarts from
    /// the sampler's own state.
    fn resync(&mut self);
}

/// The greedy picker: the device argmax is the engine's pick, nothing to verify.
pub struct GreedyPicker;

impl PipePicker for GreedyPicker {
    fn next_sample(&mut self, _host_input: bool) -> PipeSample {
        PipeSample::Greedy
    }
    fn verifies(&self) -> bool {
        false
    }
    fn verify(&mut self, logits: &mut [f32]) -> u32 {
        argmax(logits)
    }
    fn resync(&mut self) {}
}

/// The engine's pipelined greedy decode loop: [`run_pipelined`] with [`GreedyPicker`].
pub fn run_greedy(
    pipe: &mut dyn PipelinedDecode,
    input: u32,
    pos: u32,
    max_new: usize,
    max_ctx: usize,
    emit: &mut dyn FnMut(u32) -> bool,
) -> PipeEnd {
    run_pipelined(pipe, &mut GreedyPicker, input, pos, max_new, max_ctx, emit)
}

/// The engine's pipelined decode loop, over any backend's [`PipelinedDecode`]: from `input`
/// at `pos`, emit up to `max_new` tokens through `emit` (`false` = stop), never decoding at
/// `max_ctx` or past it. Step t + 1 is submitted before token t is collected, so a backend
/// that keeps the token on the device runs it while the host reads token t and emits it; at
/// a stop, step t + 1 is discarded (its K/V row dropped). Where `picker` verifies, token t is
/// the picker's pick from step t's logits; where that is not the device's, step t + 1 (which
/// ran from the device's) is discarded and resubmitted from the picker's.
pub fn run_pipelined(
    pipe: &mut dyn PipelinedDecode,
    picker: &mut dyn PipePicker,
    input: u32,
    pos: u32,
    max_new: usize,
    max_ctx: usize,
    emit: &mut dyn FnMut(u32) -> bool,
) -> PipeEnd {
    if max_new == 0 {
        return PipeEnd::Exhausted;
    }
    if pos as usize >= max_ctx {
        return PipeEnd::Continue { input, pos };
    }
    // Collect step `t`: the engine's token and whether it is the one the device drew.
    fn take(
        pipe: &mut dyn PipelinedDecode,
        picker: &mut dyn PipePicker,
        t: PipeTicket,
        logits: &mut [f32],
    ) -> Result<(u32, bool), PipeError> {
        if !picker.verifies() {
            return pipe.collect(t, None).map(|tok| (tok, true));
        }
        let dev = pipe.collect(t, Some(logits))?;
        let tok = picker.verify(logits);
        Ok((tok, tok == dev))
    }
    let mut logits: Vec<f32> = Vec::new();
    if picker.verifies() {
        logits.resize(pipe.vocab(), 0.0);
    }
    // The last token known on the host and the position it is decoded at: where a device
    // failure leaves the run, the synchronous decode restarts from it.
    let mut known = (input, pos);
    let mut cur = match pipe.submit(PipeInput::Host(input), pos, picker.next_sample(true)) {
        Ok(t) => t,
        Err(_) => {
            picker.resync();
            return PipeEnd::Continue { input, pos };
        }
    };
    let mut n = 0usize;
    loop {
        let p = cur.pos();
        let next = if n + 1 < max_new && (p as usize + 1) < max_ctx {
            match pipe.submit(PipeInput::Prev, p + 1, picker.next_sample(false)) {
                Ok(t) => Some(t),
                Err(_) => {
                    // Step p + 1 failed: take step p's token, then go on synchronously.
                    let r = take(pipe, picker, cur, &mut logits);
                    picker.resync();
                    return match r {
                        Ok((tok, _)) => {
                            if !emit(tok) {
                                PipeEnd::Stopped
                            } else if n + 1 >= max_new {
                                PipeEnd::Exhausted
                            } else {
                                PipeEnd::Continue {
                                    input: tok,
                                    pos: p + 1,
                                }
                            }
                        }
                        Err(_) => PipeEnd::Continue {
                            input: known.0,
                            pos: known.1,
                        },
                    };
                }
            }
        } else {
            None
        };
        let (tok, agreed) = match take(pipe, picker, cur, &mut logits) {
            Ok(r) => r,
            Err(_) => {
                if let Some(t) = next {
                    pipe.discard(t);
                }
                picker.resync();
                return PipeEnd::Continue {
                    input: known.0,
                    pos: known.1,
                };
            }
        };
        n += 1;
        if !emit(tok) {
            if let Some(t) = next {
                pipe.discard(t);
            }
            return PipeEnd::Stopped;
        }
        known = (tok, p + 1);
        if !agreed {
            // Step p + 1 ran from the device's draw: redo it from the engine's.
            REDRAWS.fetch_add(1, Ordering::Relaxed);
            if let Some(t) = next {
                pipe.discard(t);
            }
            picker.resync();
            if n >= max_new {
                return PipeEnd::Exhausted;
            }
            if (p as usize + 1) >= max_ctx {
                return PipeEnd::Continue {
                    input: tok,
                    pos: p + 1,
                };
            }
            cur = match pipe.submit(PipeInput::Host(tok), p + 1, picker.next_sample(true)) {
                Ok(t) => t,
                Err(_) => {
                    picker.resync();
                    return PipeEnd::Continue {
                        input: tok,
                        pos: p + 1,
                    };
                }
            };
            continue;
        }
        match next {
            Some(t) => cur = t,
            None if n >= max_new => return PipeEnd::Exhausted,
            None => {
                return PipeEnd::Continue {
                    input: tok,
                    pos: p + 1,
                }
            }
        }
    }
}

/// Where a submitted step's token is.
#[derive(Clone, Copy, Debug)]
enum StepTok {
    /// On the device: `handle`'s pick in token slot `slot`, its logits in the device's head
    /// buffer.
    Device { handle: usize, slot: usize },
    /// A device step already waited for (the next step's forward needed its token).
    Waited { handle: usize, tok: u32 },
    /// Sampled on the host (the step's logits were on the host; a sampled step's are kept in
    /// `host_logits[handle]`).
    Host { handle: usize, tok: u32 },
}

/// [`PipelinedDecode`] over the llama forward and the accel hooks.
pub struct DevicePipe<'a> {
    model: &'a LlamaModel,
    kv: &'a mut KvCache,
    logits: Vec<f32>,
    /// A host-sampled sampled step's logits, by `step % 4` (for the engine's verify).
    host_logits: [Vec<f32>; 4],
    next: u64,
    /// The last submitted step's token (the input of a `Prev` step).
    last: Option<StepTok>,
    /// Each in-flight step's token, by `step % 4`.
    toks: [Option<StepTok>; 4],
    device_steps: u64,
    host_steps: u64,
}

impl LlamaModel {
    /// The pipelined decode over `kv`, where this model's forward and the active backend
    /// can run it (`accel::pipe_decode_enabled`, for a greedy or a `sampled` decode): a dense
    /// or MoE transformer (not MLA, not hybrid) with no final logit soft-cap. `None` = decode
    /// synchronously.
    pub fn pipelined_decode<'a>(
        &'a self,
        kv: &'a mut KvCache,
        sampled: bool,
    ) -> Option<Box<dyn PipelinedDecode + 'a>> {
        if !crate::accel::pipe_decode_enabled(sampled)
            || self.weights.is_mla()
            || self.weights.is_hybrid()
            || self.cfg.final_logit_softcapping.is_some_and(|c| c != 0.0)
            || kv.mla.is_some()
        {
            return None;
        }
        Some(Box::new(DevicePipe {
            model: self,
            kv,
            logits: vec![0f32; self.cfg.vocab_size],
            host_logits: Default::default(),
            next: 0,
            last: None,
            toks: [None; 4],
            device_steps: 0,
            host_steps: 0,
        }))
    }
}

/// The device draw's semantics on the host ([`PipeSample::Sample`]; a step the device does
/// not take is drawn here, and the parity probe grades the device against it): the top-k of
/// `logits` (largest first, ties to the lower index, a NaN never taken), weights
/// `exp(x * inv_temp - max)`, min-p (keep weights >= min_p), top-p (the smallest prefix whose
/// renormalized mass reaches top_p), then the kept tokens walked in INDEX order until their
/// renormalized mass passes `u` — the engine sampler's cuts and draw (`sampling.rs`) over the
/// same uniform.
pub fn sample_ref(logits: &[f32], a: &SampleArgs) -> u32 {
    let k = (a.top_k.clamp(1, PIPE_TOP_K_MAX) as usize).min(logits.len());
    if k == 0 {
        return 0;
    }
    // The top-k, by repeated selection (k <= 64).
    let mut cand: Vec<(f32, usize)> = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best: Option<(f32, usize)> = None;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            // After the last candidate in (value desc, index asc) order.
            if let Some(&(lv, li)) = cand.last() {
                if !(v < lv || (v == lv && i > li)) {
                    continue;
                }
            }
            if best.is_none_or(|(bv, bi)| v > bv || (v == bv && i < bi)) {
                best = Some((v, i));
            }
        }
        match best {
            Some(b) => cand.push(b),
            None => break,
        }
    }
    if cand.is_empty() {
        return 0;
    }
    let m = cand[0].0 * a.inv_temp;
    let mut w: Vec<(usize, f32)> = cand
        .iter()
        .map(|&(v, i)| {
            let x = if v == f32::NEG_INFINITY {
                0.0
            } else {
                (v * a.inv_temp - m).exp()
            };
            (i, x)
        })
        .collect();
    let mut nk = w.len();
    if a.min_p > 0.0 {
        let mut c = 1;
        while c < nk && w[c].1 >= a.min_p {
            c += 1;
        }
        nk = c;
    }
    if a.top_p > 0.0 && a.top_p < 1.0 {
        let s: f32 = w[..nk].iter().map(|x| x.1).sum();
        let mut cum = 0.0f32;
        for r in 0..nk {
            cum += w[r].1 / s;
            if cum >= a.top_p {
                nk = r + 1;
                break;
            }
        }
    }
    w.truncate(nk);
    w.sort_by_key(|x| x.0);
    let s2: f32 = w.iter().map(|x| x.1).sum();
    let mut cum = 0.0f32;
    for &(i, x) in &w {
        cum += x / s2;
        if a.u < cum {
            return i as u32;
        }
    }
    w.last().map_or(0, |x| x.0 as u32)
}

/// [`sample_ref`] after the draw's penalties (where it has them) over its window and the
/// step's `input` token.
pub fn sample_ref_pen(logits: &[f32], a: &SampleArgs, input: Option<u32>) -> u32 {
    let Some(p) = a.pen else {
        return sample_ref(logits, a);
    };
    let mut l = logits.to_vec();
    let mut w: Vec<u32> = p.win[..(p.n as usize).min(p.win.len())].to_vec();
    w.extend(input);
    apply_penalties_ref(&mut l, &w, &p);
    sample_ref(&l, a)
}

impl DevicePipe<'_> {
    fn host_sample(&self, sample: PipeSample, input: Option<u32>) -> u32 {
        match sample {
            PipeSample::Greedy => argmax(&self.logits),
            PipeSample::Sample(a) => sample_ref_pen(&self.logits, &a, input),
        }
    }

    /// A waited device step's logits into `out`, finalized as the synchronous forward's.
    fn device_logits(&self, handle: usize, out: &mut [f32]) -> Result<(), PipeError> {
        if !crate::accel::pipe_logits(handle, self.model.cfg.d_model, out) {
            return Err(PipeError);
        }
        self.model.finalize_logits(out);
        Ok(())
    }
}

/// `sampling::argmax`'s semantics (the engine's greedy pick): the largest logit, ties to
/// the lower index, a NaN never taken; where nothing is above -inf, 0.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

impl PipelinedDecode for DevicePipe<'_> {
    fn submit(
        &mut self,
        input: PipeInput,
        pos: u32,
        sample: PipeSample,
    ) -> Result<PipeTicket, PipeError> {
        let step = self.next;
        self.next += 1;
        let handle = (step % 4) as usize;
        let out_slot = (step % 2) as usize;
        let (host_tok, in_slot, prev) = match input {
            PipeInput::Host(t) => (Some(t), crate::accel::PIPE_HOST_SLOT, None),
            PipeInput::Prev => match self.last.ok_or(PipeError)? {
                StepTok::Host { tok, .. } | StepTok::Waited { tok, .. } => {
                    (Some(tok), crate::accel::PIPE_HOST_SLOT, None)
                }
                StepTok::Device { handle: h, slot } => (None, slot, Some(h)),
            },
        };
        let draw = match sample {
            PipeSample::Greedy => None,
            PipeSample::Sample(a) => Some(a),
        };
        crate::accel::pipe_step_begin(crate::accel::PipeStep {
            host_tok,
            in_slot,
            prev,
            out_slot,
            handle,
            bank: (step % 2) as usize,
            sample: draw,
        });
        // A device input's id is unknown here: the forward's embedding hook gathers it on the
        // device (or waits for the previous step and looks it up).
        self.model.forward_one(
            host_tok.map_or(0, |t| t as i32),
            pos,
            self.kv,
            &mut self.logits,
        );
        let out = crate::accel::pipe_step_end();
        if let (Some(t), Some(h)) = (out.materialized, prev) {
            // The forward waited for the previous step itself.
            if let Some(slot) = self.toks.get_mut(h) {
                if let Some(StepTok::Device { handle, .. }) = *slot {
                    *slot = Some(StepTok::Waited { handle, tok: t });
                }
            }
        }
        if out.failed {
            self.last = None;
            return Err(PipeError);
        }
        let tok = if out.submitted {
            self.device_steps += 1;
            DEVICE_STEPS.fetch_add(1, Ordering::Relaxed);
            StepTok::Device {
                handle,
                slot: out_slot,
            }
        } else {
            self.host_steps += 1;
            if draw.is_some() {
                // Kept for the engine's verify of this step.
                let keep = &mut self.host_logits[handle];
                keep.clear();
                keep.extend_from_slice(&self.logits);
            }
            StepTok::Host {
                handle,
                tok: self.host_sample(sample, host_tok.or(out.materialized)),
            }
        };
        self.toks[handle] = Some(tok);
        self.last = Some(tok);
        Ok(PipeTicket { step, pos })
    }

    fn collect(&mut self, t: PipeTicket, logits: Option<&mut [f32]>) -> Result<u32, PipeError> {
        let handle = (t.step % 4) as usize;
        match self.toks[handle].take().ok_or(PipeError)? {
            StepTok::Host { handle, tok } => {
                if let Some(out) = logits {
                    let keep = &self.host_logits[handle];
                    if keep.len() != out.len() {
                        return Err(PipeError);
                    }
                    out.copy_from_slice(keep);
                }
                Ok(tok)
            }
            StepTok::Waited { handle, tok } => {
                if let Some(out) = logits {
                    self.device_logits(handle, out)?;
                }
                Ok(tok)
            }
            StepTok::Device { handle, slot } => {
                let tok = crate::accel::pipe_wait(handle, Some(slot)).map_err(|_| PipeError)?;
                if let Some(out) = logits {
                    self.device_logits(handle, out)?;
                }
                Ok(tok)
            }
        }
    }

    fn discard(&mut self, t: PipeTicket) {
        let handle = (t.step % 4) as usize;
        if let Some(StepTok::Device { handle, .. }) = self.toks[handle].take() {
            let _ = crate::accel::pipe_wait(handle, None);
        }
        self.last = None;
        self.kv.truncate_to(t.pos as usize);
    }

    fn counts(&self) -> (u64, u64) {
        (self.device_steps, self.host_steps)
    }

    fn vocab(&self) -> usize {
        self.model.cfg.vocab_size
    }
}

impl Drop for DevicePipe<'_> {
    fn drop(&mut self) {
        // Never leave a step running past the pipe's borrow of the cache.
        for (h, t) in self.toks.iter_mut().enumerate() {
            if let Some(StepTok::Device { .. }) = t.take() {
                let _ = crate::accel::pipe_wait(h, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model whose next token is a function of its input and position.
    fn next_tok(input: u32, pos: u32) -> u32 {
        (input * 31 + pos) % 1009
    }

    /// A backend whose steps resolve their `Prev` input only when collected, as a device
    /// would: a `Prev` step remembers the step it reads, never its token.
    #[derive(Default)]
    struct Mock {
        /// step -> (input step or host token, pos)
        steps: Vec<(Result<u32, u64>, u32)>,
        in_flight: Vec<u64>,
        discarded: Vec<u32>,
        max_in_flight_at_submit: usize,
        fail_submit_at: Option<u32>,
    }

    impl Mock {
        fn resolve(&self, step: u64) -> u32 {
            let (input, pos) = self.steps[step as usize];
            let input = match input {
                Ok(t) => t,
                Err(prev) => self.resolve(prev),
            };
            next_tok(input, pos)
        }
    }

    impl PipelinedDecode for Mock {
        fn submit(
            &mut self,
            input: PipeInput,
            pos: u32,
            _sample: PipeSample,
        ) -> Result<PipeTicket, PipeError> {
            if self.fail_submit_at == Some(pos) {
                return Err(PipeError);
            }
            self.max_in_flight_at_submit = self.max_in_flight_at_submit.max(self.in_flight.len());
            let step = self.steps.len() as u64;
            let input = match input {
                PipeInput::Host(t) => Ok(t),
                PipeInput::Prev => Err(step.checked_sub(1).ok_or(PipeError)?),
            };
            self.steps.push((input, pos));
            self.in_flight.push(step);
            Ok(PipeTicket { step, pos })
        }
        fn collect(&mut self, t: PipeTicket, _l: Option<&mut [f32]>) -> Result<u32, PipeError> {
            self.in_flight.retain(|&s| s != t.step);
            Ok(self.resolve(t.step))
        }
        fn discard(&mut self, t: PipeTicket) {
            self.in_flight.retain(|&s| s != t.step);
            self.discarded.push(t.pos);
        }
        fn counts(&self) -> (u64, u64) {
            (self.steps.len() as u64, 0)
        }
        fn vocab(&self) -> usize {
            4
        }
    }

    /// A sampled step's model part of the next token (what its "logits" carry) and the draw
    /// that adds its uniform's index (the RNG stream).
    fn base(input: u32, pos: u32) -> u32 {
        (input * 31 + pos) % 1009
    }
    fn draw(b: u32, d: u32) -> u32 {
        (b + 7 * d) % 1009
    }

    /// A sampled backend: a step draws from the uniform index it was submitted with, from its
    /// device input (a `Prev` step reads the previous step's DEVICE draw), and its draw parts
    /// from the engine's at every position p % 5 == 3.
    #[derive(Default)]
    struct SampMock {
        /// step -> (input step or host token, pos, uniform index)
        steps: Vec<(Result<u32, u64>, u32, u32)>,
        in_flight: Vec<u64>,
        discarded: Vec<u32>,
    }

    impl SampMock {
        fn input_of(&self, step: u64) -> u32 {
            match self.steps[step as usize].0 {
                Ok(t) => t,
                Err(prev) => self.dev_tok(prev),
            }
        }
        fn dev_tok(&self, step: u64) -> u32 {
            let (_, pos, d) = self.steps[step as usize];
            let t = draw(base(self.input_of(step), pos), d);
            if pos % 5 == 3 {
                (t + 1) % 1009
            } else {
                t
            }
        }
    }

    impl PipelinedDecode for SampMock {
        fn submit(
            &mut self,
            input: PipeInput,
            pos: u32,
            sample: PipeSample,
        ) -> Result<PipeTicket, PipeError> {
            let PipeSample::Sample(a) = sample else {
                return Err(PipeError);
            };
            let step = self.steps.len() as u64;
            let input = match input {
                PipeInput::Host(t) => Ok(t),
                PipeInput::Prev => Err(step.checked_sub(1).ok_or(PipeError)?),
            };
            self.steps.push((input, pos, a.u as u32));
            self.in_flight.push(step);
            Ok(PipeTicket { step, pos })
        }
        fn collect(&mut self, t: PipeTicket, l: Option<&mut [f32]>) -> Result<u32, PipeError> {
            self.in_flight.retain(|&s| s != t.step);
            let l = l.ok_or(PipeError)?;
            let pos = self.steps[t.step as usize].1;
            l[0] = base(self.input_of(t.step), pos) as f32;
            Ok(self.dev_tok(t.step))
        }
        fn discard(&mut self, t: PipeTicket) {
            self.in_flight.retain(|&s| s != t.step);
            self.discarded.push(t.pos);
        }
        fn counts(&self) -> (u64, u64) {
            (self.steps.len() as u64, 0)
        }
        fn vocab(&self) -> usize {
            4
        }
    }

    /// The engine's sampler over the mock: `real` draws taken, `look` the look-ahead's.
    #[derive(Default)]
    struct CountPicker {
        real: u32,
        look: u32,
    }

    impl PipePicker for CountPicker {
        fn next_sample(&mut self, _host_input: bool) -> PipeSample {
            let d = self.look;
            self.look += 1;
            PipeSample::Sample(SampleArgs {
                u: d as f32,
                inv_temp: 1.0,
                top_k: 1,
                top_p: 1.0,
                min_p: 0.0,
                pen: None,
            })
        }
        fn verifies(&self) -> bool {
            true
        }
        fn verify(&mut self, logits: &mut [f32]) -> u32 {
            let t = draw(logits[0] as u32, self.real);
            self.real += 1;
            t
        }
        fn resync(&mut self) {
            self.look = self.real;
        }
    }

    #[test]
    fn sampled_tokens_are_the_engine_samplers_and_a_parted_draw_is_redone() {
        let mut m = SampMock::default();
        let mut p = CountPicker::default();
        let mut got = Vec::new();
        let end = run_pipelined(&mut m, &mut p, 7, 10, 12, 4096, &mut |t| {
            got.push(t);
            true
        });
        assert_eq!(end, PipeEnd::Exhausted);
        let mut want = Vec::new();
        let mut t = 7;
        for k in 0..12u32 {
            t = draw(base(t, 10 + k), k);
            want.push(t);
        }
        assert_eq!(got, want);
        // The device parted at 13 and 18: the steps at 14 and 19 ran from its draws.
        assert_eq!(m.discarded, vec![14, 19]);
        assert_eq!(p.real, 12);
        assert!(m.in_flight.is_empty());
    }

    fn sync_chain(input: u32, pos: u32, n: usize) -> Vec<u32> {
        let mut out = Vec::new();
        let mut t = input;
        for k in 0..n {
            t = next_tok(t, pos + k as u32);
            out.push(t);
        }
        out
    }

    #[test]
    fn pipelined_tokens_match_the_synchronous_chain() {
        let mut m = Mock::default();
        let mut got = Vec::new();
        let end = run_greedy(&mut m, 7, 10, 12, 4096, &mut |t| {
            got.push(t);
            true
        });
        assert_eq!(end, PipeEnd::Exhausted);
        assert_eq!(got, sync_chain(7, 10, 12));
        assert!(m.discarded.is_empty());
        // Never more than one step in flight when another is submitted.
        assert_eq!(m.max_in_flight_at_submit, 1);
        assert!(m.in_flight.is_empty());
    }

    #[test]
    fn a_stop_discards_the_one_step_past_it() {
        let mut m = Mock::default();
        let mut got = Vec::new();
        let end = run_greedy(&mut m, 7, 10, 100, 4096, &mut |t| {
            got.push(t);
            got.len() < 3
        });
        assert_eq!(end, PipeEnd::Stopped);
        assert_eq!(got, sync_chain(7, 10, 3));
        // The third token came from the step at 12; the step at 13 was in flight.
        assert_eq!(m.discarded, vec![13]);
        assert!(m.in_flight.is_empty());
    }

    #[test]
    fn the_context_end_hands_back_to_the_synchronous_decode() {
        let mut m = Mock::default();
        let mut got = Vec::new();
        let end = run_greedy(&mut m, 7, 20, 100, 22, &mut |t| {
            got.push(t);
            true
        });
        let want = sync_chain(7, 20, 2);
        assert_eq!(got, want);
        assert_eq!(
            end,
            PipeEnd::Continue {
                input: want[1],
                pos: 22
            }
        );
        assert!(m.discarded.is_empty());
    }

    #[test]
    fn a_failed_submit_continues_from_the_last_collected_token() {
        let mut m = Mock {
            fail_submit_at: Some(14),
            ..Mock::default()
        };
        let mut got = Vec::new();
        let end = run_greedy(&mut m, 7, 10, 100, 4096, &mut |t| {
            got.push(t);
            true
        });
        // Steps 10..=13 ran; the token of the step at 13 is taken, then the synchronous
        // decode goes on from it at 14.
        let want = sync_chain(7, 10, 4);
        assert_eq!(got, want);
        assert_eq!(
            end,
            PipeEnd::Continue {
                input: want[3],
                pos: 14
            }
        );
    }

    #[test]
    fn sample_ref_cuts_and_draws_as_the_engine_sampler() {
        let a = |u: f32, top_k: u32, top_p: f32, min_p: f32| SampleArgs {
            u,
            inv_temp: 1.0,
            top_k,
            top_p,
            min_p,
            pen: None,
        };
        // Weights 1/3 (index 0) and 1 (index 1); the draw walks index 0 first: 0.25 of the mass.
        let l = [1.0f32, 1.0 + 3f32.ln(), f32::NAN, -5.0];
        assert_eq!(sample_ref(&l, &a(0.2, 2, 1.0, 0.0)), 0);
        assert_eq!(sample_ref(&l, &a(0.3, 2, 1.0, 0.0)), 1);
        assert_eq!(sample_ref(&l, &a(0.0, 1, 1.0, 0.0)), 1);
        // min-p 0.5 drops index 0; top-p 0.7 is reached by index 1 alone.
        assert_eq!(sample_ref(&l, &a(0.2, 2, 1.0, 0.5)), 1);
        assert_eq!(sample_ref(&l, &a(0.2, 2, 0.7, 0.0)), 1);
        // Index 3 joins at top-k 3 (a NaN is never a candidate) — the walk reaches it last.
        assert_eq!(sample_ref(&l, &a(0.9999, 3, 1.0, 0.0)), 3);
    }

    #[test]
    fn penalties_apply_once_per_distinct_token_over_the_window_and_the_input() {
        // Repetition 2 halves a positive logit and doubles a negative one, once per distinct
        // token; frequency 0.5 per occurrence plus presence 0.25.
        let p = PenArgs::new(2.0, 0.5, 0.25, &[1, 1, 3]);
        assert_eq!(p.n, 3);
        let mut l = [4.0f32, 4.0, 4.0, -1.0, 9.0];
        let mut w = p.win[..3].to_vec();
        w.push(0); // the step's input token
        apply_penalties_ref(&mut l, &w, &p);
        assert_eq!(
            l,
            [4.0 / 2.0 - 0.75, 4.0 / 2.0 - 1.25, 4.0, -2.0 - 0.75, 9.0]
        );
        // Only the last PEN_WIN - 1 of the history before the input are kept.
        let long: Vec<u32> = (0..100).collect();
        let p = PenArgs::new(1.1, 0.0, 0.0, &long);
        assert_eq!(p.n as usize, PEN_WIN - 1);
        assert_eq!(p.win[0], 100 - (PEN_WIN as u32 - 1));
        // Greedy with a penalty: top-k 1 after the penalty.
        let a = SampleArgs {
            u: 0.0,
            inv_temp: 1.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            pen: Some(PenArgs::new(1.0, 0.0, 6.0, &[4])),
        };
        let l = [4.0f32, 4.0, 4.0, -1.0, 9.0];
        assert_eq!(sample_ref_pen(&l, &a, None), 0);
        assert_eq!(sample_ref_pen(&l, &a, Some(0)), 1);
    }

    #[test]
    fn argmax_matches_the_engine_semantics() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NAN, 0.5, f32::NAN, 0.75]), 3);
        assert_eq!(argmax(&[f32::NEG_INFINITY; 4]), 0);
        assert_eq!(argmax(&[]), 0);
        assert_eq!(argmax(&[-2.0, f32::INFINITY, f32::INFINITY]), 1);
    }
}
