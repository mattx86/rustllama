//! The CUDA device-resident PREFILL of [`Qwen4Model`]. A chunk's four residual streams
//! (`[n][hc][d]`) stay on the GPU through every layer of a pipeline stage: the
//! hyper-connection mixes and injections, the PLE block, DeltaNet (the hybrid forward's conv,
//! delta rule and gated norm kernels, `llama_arch/hybrid_dev.rs` — Qwen4's value heads are
//! tiled `h % n_k` as Qwen3.5's), the gated attention (its q / k / v post into an f16 K/V
//! mirror, the tensor-core flash prefill, and for the rows the QSA indexer restricts a
//! sparse kernel over the picked keys, `q4_attn_keys`), and the MoE FFN (router, sort and
//! the grouped expert GEMMs on the device, a host-expert layer's experts streamed there:
//! [`accel::cuda_moe_prefill_dev`]). The host forward ran every op with a host round trip
//! around it and attended on the CPU, a (row, head) a task: a 2030-token prefill of
//! Qwen4-35B-A3B Q4_K_M over two RTX 3070 Ti took ~120 s, half of it the attention.
//!
//! What stays on the host: the PLE n-gram hashing and its table rows (IQ4_NL has no device
//! row decode), the indexer's group scores and top-k (each attention layer's index keys and
//! queries come down, the picks go up), the last row's head, and decode (a row at a time
//! through the host forward, attending over the tiled CPU kernels). The host K/V and index
//! keys stay the truth: each attention layer's new K/V rows come down as the forward runs,
//! and the mirrors ([`DevSt`], one per GPU) are a cache of them, re-seeded from the host
//! past what they hold. The DeltaNet and PLE states go up before a chunk and come back
//! after it. A chunk that fails part-way is undone (the host state as it was before it) and
//! the host forward runs it; a failed launch keeps every later chunk on the host.
//!
//! Over two GPUs the layers run as their pipeline stages do in the host dispatch
//! (`pipeline_layer_cuda_device`, so both share one device copy of each weight), the
//! streams crossing between stages through the host. `RUSTLLAMA_QWEN4_DEVICE=0|1` overrides
//! the gate (default: the f16 tensor-core prefill and f16 K/V verdicts, as the other
//! per-layer device forwards'); `RUSTLLAMA_QWEN4_DEV_MIN_ROWS` (default 64) is the shortest
//! chunk it takes.

use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use half::f16;
use rustllama_kernels_cuda as ck;
use rustllama_tensor::Tensor;

use super::{
    AttnLayer, AttnState, DnDims, DnLayer, HcMix, LayerState, Mixer, Moe, Ple, Qwen4Model,
    Qwen4State, PREFILL_ROWS,
};
use crate::accel::{self, CudaSeq};
use crate::dev_seq::{align, bytes_of, bytes_of_mut, prof, upload_rows, DevKv, Off, Packer};

/// Whether the device prefill may run (`RUSTLLAMA_QWEN4_DEVICE=0|1` overrides).
fn device_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        accel::env_override("RUSTLLAMA_QWEN4_DEVICE").unwrap_or_else(accel::cuda_seq_attn_verdicts)
    })
}

/// The shortest chunk the device prefill takes (`RUSTLLAMA_QWEN4_DEV_MIN_ROWS`, default 1:
/// decode runs through the same device path as prefill, reusing all its kernels; the states'
/// round trip is small relative to the GPU matvec win at n=1).
fn min_rows() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("RUSTLLAMA_QWEN4_DEV_MIN_ROWS")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(1)
            .max(1)
    })
}

/// The CUDA device layer `li` runs on: its pipeline stage's, else the default device — the
/// host dispatch's routing.
fn layer_device(li: usize) -> u32 {
    accel::pipeline_layer_cuda_device(li).unwrap_or(0)
}

fn u16_bytes(v: &[u16]) -> &[u8] {
    // SAFETY: u16 has no padding; same memory, byte view.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// The model's device-side constants, built on the first device prefill.
pub(super) struct Q4Dev {
    /// One per run of consecutive layers on one GPU.
    parts: Vec<Part>,
    /// Each part's activation scratch (allocated on first use); the lock also keeps one
    /// device prefill of the model at a time.
    scratch: Mutex<Vec<Option<Scratch>>>,
    /// A launch failed: later chunks stay on the host forward.
    failed: AtomicBool,
}

/// A run of layers on one GPU and their small tensors there.
struct Part {
    device: u32,
    layers: Range<usize>,
    /// The norms, conv taps, decay constants and RoPE table, packed.
    small: ck::DevBuf,
    /// Per layer of the part.
    lay: Vec<LayDev>,
    inv: Off,
    ple: Option<PleDev>,
    /// Per attention layer of the part: (kv heads, head width) — its K/V mirror slot.
    geo: Vec<(usize, usize)>,
    n_dn: usize,
}

impl Part {
    fn small(&self, off: Off) -> *const f32 {
        self.small.at::<f32>(off) as *const f32
    }
}

struct LayDev {
    attn_norm: Off,
    ffn_norm: Off,
    kind: Kind,
}

#[derive(Clone, Copy)]
enum Kind {
    Dn {
        conv: Off,
        a: Off,
        dt: Off,
        norm: Off,
        /// Index among the part's DeltaNet layers (its state's place in the scratch).
        idx: usize,
    },
    Attn {
        qn: Off,
        kn: Off,
        /// The indexer's per-head query norm (one head's `ix_dim` floats), `None` when
        /// this layer has no indexer.
        ix_qn: Option<Off>,
        /// Index among the part's attention layers (its mirror slot).
        slot: usize,
    },
}

struct PleDev {
    nq: Off,
    nk: Off,
    nc: Off,
    conv: Off,
}

/// A request's device state: each part's f16 K/V mirror, holding the first `kv_len`
/// positions of the host K/V.
pub(super) struct DevSt {
    kv: Vec<DevKv>,
    pub(super) kv_len: usize,
    /// The QSA indexer's device scratch, one per part (only touched when that part has an
    /// attention layer with an indexer).
    ix: Vec<DevIx>,
}

/// The QSA indexer's device scratch for one part: a copy of the current layer's complete
/// group keys (`comp`, re-uploaded every layer) and the restricted rows' group scores. Both
/// grow on demand — a grow never needs to copy, since the comp is re-uploaded by the caller
/// and the scores are overwritten by every layer's `q4_ix_score`.
struct DevIx {
    comp: Option<ck::DevBuf>,
    comp_floats: usize,
    scores: Option<ck::DevBuf>,
    scores_floats: usize,
}

impl DevIx {
    fn new() -> Self {
        Self {
            comp: None,
            comp_floats: 0,
            scores: None,
            scores_floats: 0,
        }
    }

    /// Grow the two buffers to at least `comp_floats` group keys and `scores_floats` scores.
    fn reserve(
        &mut self,
        g: &ck::CudaMatvecCache,
        comp_floats: usize,
        scores_floats: usize,
    ) -> bool {
        if comp_floats > self.comp_floats {
            let cap = comp_floats
                .max(self.comp_floats * 2)
                .max(256)
                .next_multiple_of(256);
            let Some(nb) = g.dev_alloc(cap * 4) else {
                return false;
            };
            self.comp = Some(nb);
            self.comp_floats = cap;
        }
        if scores_floats > self.scores_floats {
            let cap = scores_floats
                .max(self.scores_floats * 2)
                .max(256)
                .next_multiple_of(256);
            let Some(nb) = g.dev_alloc(cap * 4) else {
                return false;
            };
            self.scores = Some(nb);
            self.scores_floats = cap;
        }
        true
    }

    fn comp(&self) -> *const f32 {
        self.comp.as_ref().expect("comp reserved").at::<f32>(0) as *const f32
    }

    fn comp_buf(&self) -> &ck::DevBuf {
        self.comp.as_ref().expect("comp reserved")
    }

    fn scores(&self) -> *mut f32 {
        self.scores.as_ref().expect("scores reserved").at::<f32>(0)
    }
}

/// A part's activation scratch for up to `lay.rows` rows.
struct Scratch {
    buf: ck::DevBuf,
    lay: Lay,
}

impl Scratch {
    fn p(&self, off: Off) -> *mut f32 {
        self.buf.at::<f32>(off)
    }
}

/// Float offsets into a part's scratch. Regions are reused across a layer's steps: `hn` the
/// stream norms, then DeltaNet's q|k|v rows or attention's q|gate rows (and the embedding
/// rows' upload staging); `up` the mix's up-projection, then the conv'd rows or the
/// attention queries; `x` the mix (and the PLE table rows); `y` a block's output; `z`
/// DeltaNet's gate or attention's output; `o` the delta rule's output or attention's k / v
/// rows, their host staging and the index keys / queries.
#[derive(Clone, Copy)]
struct Lay {
    rows: usize,
    h: Off,
    hn: Off,
    up: Off,
    x: Off,
    y: Off,
    z: Off,
    o: Off,
    dn: Off,
    ij: Off,
    al: Off,
    be: Off,
    /// The sparse rows' picked positions (i32) and each row's start in them.
    keys: Off,
    koff: Off,
    /// Each DeltaNet layer's conv state then recurrent state, `ssm_stride` apart.
    ssm: Off,
    ssm_stride: usize,
    /// The PLE convolution's history.
    hist: Off,
    /// Floats a row of `hn`.
    wh: usize,
    total: usize,
}

/// Why a part did not run.
enum Fail {
    /// Before anything was launched (no device, no memory): nothing is wrong with it.
    Decline,
    /// A launch or copy failed.
    Launch,
}

/// What the parts bring back for the commit: each DeltaNet layer's states, the PLE history
/// (and, under the check, the streams' sampled rows at each check point).
#[derive(Default)]
struct Outcome {
    dn: Vec<(usize, Vec<f32>, Vec<f32>)>,
    ple_hist: Option<Vec<f32>>,
    points: CheckPoints,
}

/// `RUSTLLAMA_QWEN4_DEV_CHECK=1` (a parity check, slow): every device chunk is first run by
/// the host forward from the same state, which is then undone, and stderr gets the device
/// run's distance from it — the streams after each PLE / mixer / FFN injection (sampled
/// rows), each attention layer's new K / V rows, each DeltaNet layer's states and the last
/// row's logits, as relative L2 errors. Both runs' activation quantization and rounding
/// differ (W8A8 on either side, fp16 attention on the device): compare with
/// `RUSTLLAMA_CPU_W8A8=0` and the device's int8 GEMM verdicts off for a tight baseline.
/// `=2` also ISOLATES each block: the device's mixer and FFN read the host run's inputs
/// (every row of each mix), so each `out` point is that block's own difference.
fn check_level() -> u8 {
    static L: OnceLock<u8> = OnceLock::new();
    *L.get_or_init(|| {
        std::env::var("RUSTLLAMA_QWEN4_DEV_CHECK")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

fn check_on() -> bool {
    check_level() > 0
}

/// Tagged rows of a check: (point, the rows' values).
type CheckPoints = Vec<(String, Vec<f32>)>;

thread_local! {
    /// The host forward's check points while a check runs it.
    static CHECK_REC: std::cell::RefCell<Option<CheckPoints>> =
        const { std::cell::RefCell::new(None) };
    /// Under `=2`, the host run's block inputs (every row), fed to the device's blocks.
    static CHECK_FEED: std::cell::RefCell<CheckPoints> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The rows of an `n`-row chunk a check compares.
fn check_rows(n: usize) -> impl Iterator<Item = usize> {
    (0..n)
        .step_by((n / 32).max(1))
        .chain(std::iter::once(n - 1))
}

/// A check point's name: its layer and what it holds.
pub(super) fn ck_tag(li: usize, what: &str) -> String {
    format!("{li:>2} {what}")
}

/// The host forward's rows `h` (`[n][w]`) at the check point `tag`, while a check runs it.
pub(super) fn check_point(tag: impl FnOnce() -> String, h: &[f32], n: usize, w: usize) {
    if !check_on() {
        return;
    }
    CHECK_REC.with(|r| {
        if let Some(v) = r.borrow_mut().as_mut() {
            let rows = check_rows(n)
                .flat_map(|i| h[i * w..(i + 1) * w].iter().copied())
                .collect();
            let tag = tag();
            if check_level() >= 2 && tag.ends_with("mix") {
                CHECK_FEED.with(|f| f.borrow_mut().push((tag.clone(), h[..n * w].to_vec())));
            }
            v.push((tag, rows));
        }
    });
}

fn rel_l2(a: impl Iterator<Item = f32>, b: impl Iterator<Item = f32>) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.zip(b) {
        num += (x as f64 - y as f64).powi(2);
        den += (y as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

/// What the host forward made of a chunk, for the check.
struct HostRef {
    points: CheckPoints,
    /// Each attention layer's K/V rows before the chunk.
    kv0: Vec<(usize, usize)>,
    kv: Vec<(usize, Vec<f16>, Vec<f16>)>,
    dn: Vec<(usize, Vec<f32>, Vec<f32>)>,
    logits: Vec<f32>,
}

/// The host state a device chunk changes as it runs (the attention layers' K/V and index
/// keys, the PLE context), as it was: put back where the chunk fails.
struct Snap {
    attn: Vec<(usize, usize, usize, Vec<f32>)>,
    ple_prev: Vec<u64>,
}

impl Snap {
    fn take(st: &Qwen4State) -> Self {
        let attn = st
            .layers
            .iter()
            .enumerate()
            .filter_map(|(li, l)| match l {
                LayerState::Attn(a) => Some((li, a.k.len(), a.comp.len(), a.raw.clone())),
                LayerState::Dn { .. } => None,
            })
            .collect();
        Snap {
            attn,
            ple_prev: st.ple_prev.clone(),
        }
    }

    fn restore(self, st: &mut Qwen4State) {
        for (li, kv, comp, raw) in self.attn {
            if let LayerState::Attn(a) = &mut st.layers[li] {
                a.k.truncate(kv);
                a.v.truncate(kv);
                a.comp.truncate(comp);
                a.raw = raw;
            }
        }
        st.ple_prev = self.ple_prev;
    }
}

impl Qwen4Model {
    /// Run the chunk `ids` after everything `st` has seen on the GPU(s), the last row's
    /// logits into `logits`. False where it does not run or failed — `st` as it was, for
    /// the host forward to run the chunk.
    pub(super) fn run_rows_dev(
        &self,
        ids: &[i32],
        st: &mut Qwen4State,
        logits: Option<&mut [f32]>,
    ) -> bool {
        let n = ids.len();
        let gate = n < min_rows()
            || n > PREFILL_ROWS
            || !device_on()
            || !accel::cuda_active()
            || crate::gen_arch::trace_on()
            || crate::imatrix_collect::is_collecting()
            // A split the engine has not installed yet: the layers' devices are not known.
            || (self.plan.is_some() && !accel::pipeline_active());
        eprintln!(
            "[QWEN4-DEV] run_rows_dev n={} min_rows={} device_on={} cuda_active={} pipeline_active={} plan={:?} -> gate={}",
            n,
            min_rows(),
            device_on(),
            accel::cuda_active(),
            accel::pipeline_active(),
            self.plan.is_some(),
            gate
        );
        if gate {
            return false;
        }
        let Some(dev) = self.dev.get_or_init(|| self.dev_build()).as_ref() else {
            return false;
        };
        if dev.failed.load(Ordering::Relaxed)
            || !dev
                .parts
                .iter()
                .all(|p| p.layers.clone().all(|li| layer_device(li) == p.device))
        {
            return false;
        }
        let host = check_on().then(|| self.check_host(ids, st));
        let mut scratch = dev.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let pos0 = st.len;
        let snap = Snap::take(st);
        let mut ds = st.dev.take().unwrap_or_else(|| {
            Box::new(DevSt {
                kv: Vec::new(),
                kv_len: 0,
                ix: Vec::new(),
            })
        });
        if ds.kv.len() != dev.parts.len() {
            ds.kv = dev.parts.iter().map(|_| DevKv::new()).collect();
            ds.ix = dev.parts.iter().map(|_| DevIx::new()).collect();
            ds.kv_len = 0;
        }
        let kv_from = ds.kv_len.min(pos0);
        let ple_rows = self.ple.as_ref().map(|p| self.ple_ids(p, st, ids));
        accel::set_n_gpu_layers(self.gpu_dense);
        let mut out = Outcome::default();
        let mut h: Vec<f32> = Vec::new();
        let mut res = Ok(());
        for (pi, p) in dev.parts.iter().enumerate() {
            let last = pi + 1 == dev.parts.len();
            let r = self.part_run(
                p,
                &mut scratch[pi],
                &mut ds.kv[pi],
                &mut ds.ix[pi],
                st,
                ids,
                ple_rows.as_deref(),
                (pi > 0).then_some(h.as_slice()),
                (pos0, kv_from),
                last,
                &mut out,
            );
            match r {
                Ok(next) => h = next,
                Err(f) => {
                    res = Err(f);
                    break;
                }
            }
        }
        drop(scratch);
        if let Err(f) = res {
            snap.restore(st);
            // A refused launch leaves its error latched: the host forward's own GPU
            // matvecs would read it as theirs.
            ck::clear_last_error();
            let _ = ck::consume_error_count();
            match f {
                Fail::Launch => {
                    tracing::warn!(
                        arch = %self.arch,
                        pos = pos0,
                        rows = n,
                        "Qwen4: device prefill failed; the host forward runs from here on"
                    );
                    dev.failed.store(true, Ordering::Relaxed);
                }
                // The mirrors hold what they held (`kv_len` unchanged).
                Fail::Decline => st.dev = Some(ds),
            }
            return false;
        }
        if let Some(hr) = host {
            self.check_report(&hr, &out, st, &h, pos0, n);
            CHECK_FEED.with(|f| f.borrow_mut().clear());
        }
        for (li, c, r) in out.dn {
            if let LayerState::Dn { conv, s } = &mut st.layers[li] {
                conv.copy_from_slice(&c);
                s.copy_from_slice(&r);
            }
        }
        if let Some(hist) = out.ple_hist {
            st.ple_hist = hist;
        }
        st.len += n;
        ds.kv_len = pos0 + n;
        st.dev = Some(ds);
        eprintln!(
            "[QWEN4-DEV] run_rows_dev DONE n={} parts={} h_len={} logits_wanted={}",
            n,
            dev.parts.len(),
            h.len(),
            logits.is_some()
        );
        self.head(&h, logits);
        true
    }

    /// The check's host run of the chunk `ids` (`check_on`): what it made, `st` as before.
    fn check_host(&self, ids: &[i32], st: &mut Qwen4State) -> HostRef {
        let snap = Snap::take(st);
        let kv0: Vec<(usize, usize)> = snap.attn.iter().map(|a| (a.0, a.1)).collect();
        let dn0: Vec<Option<(Vec<f32>, Vec<f32>)>> = st
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Dn { conv, s } => Some((conv.clone(), s.clone())),
                LayerState::Attn(_) => None,
            })
            .collect();
        let (len0, hist0) = (st.len, st.ple_hist.clone());
        CHECK_REC.with(|r| *r.borrow_mut() = Some(Vec::new()));
        CHECK_FEED.with(|f| f.borrow_mut().clear());
        let mut logits = vec![0f32; self.vocab];
        self.run_rows(ids, st, Some(&mut logits));
        let points = CHECK_REC
            .with(|r| r.borrow_mut().take())
            .unwrap_or_default();
        let kv = kv0
            .iter()
            .filter_map(|&(li, k0)| match &st.layers[li] {
                LayerState::Attn(a) => Some((li, a.k[k0..].to_vec(), a.v[k0..].to_vec())),
                LayerState::Dn { .. } => None,
            })
            .collect();
        let dn = st
            .layers
            .iter()
            .enumerate()
            .filter_map(|(li, l)| match l {
                LayerState::Dn { conv, s } => Some((li, conv.clone(), s.clone())),
                LayerState::Attn(_) => None,
            })
            .collect();
        snap.restore(st);
        for (l, s0) in st.layers.iter_mut().zip(dn0) {
            if let (LayerState::Dn { conv, s }, Some((c, r))) = (l, s0) {
                *conv = c;
                *s = r;
            }
        }
        st.len = len0;
        st.ple_hist = hist0;
        HostRef {
            points,
            kv0,
            kv,
            dn,
            logits,
        }
    }

    /// The check's report: the device run (`out`, the K/V rows it left in `st`, the last
    /// row's streams `hrow`) against the host's.
    fn check_report(
        &self,
        hr: &HostRef,
        out: &Outcome,
        st: &Qwen4State,
        hrow: &[f32],
        pos0: usize,
        n: usize,
    ) {
        let w = self.hc * self.d;
        let nr = check_rows(n).count();
        eprintln!(
            "qwen4 dev check: rows {pos0}..{} (rel L2, all sampled rows / last row)",
            pos0 + n
        );
        for ((tag, dv), (htag, hv)) in out.points.iter().zip(&hr.points) {
            let all = rel_l2(dv.iter().copied(), hv.iter().copied());
            let at = dv.len() / nr * (nr - 1);
            let lr = rel_l2(dv[at..].iter().copied(), hv[at..].iter().copied());
            let same = if tag == htag {
                ""
            } else {
                " (MISMATCHED POINTS)"
            };
            eprintln!("  {tag:<18} {all:.3e} / {lr:.3e}{same}");
        }
        if out.points.len() != hr.points.len() {
            eprintln!(
                "  points: device {} vs host {}",
                out.points.len(),
                hr.points.len()
            );
        }
        for (&(li, k0), (_, hk, hv)) in hr.kv0.iter().zip(&hr.kv) {
            if let LayerState::Attn(a) = &st.layers[li] {
                let f = |v: &[f16]| v.iter().map(|x| x.to_f32()).collect::<Vec<f32>>();
                let (dk, dvv) = (f(&a.k[k0..]), f(&a.v[k0..]));
                let ek = rel_l2(dk.iter().copied(), f(hk).into_iter());
                let ev = rel_l2(dvv.iter().copied(), f(hv).into_iter());
                eprintln!("  {li:>2} attn K {ek:.3e}  V {ev:.3e}");
            }
        }
        for (li, c, r) in &out.dn {
            if let Some((_, hc, hs)) = hr.dn.iter().find(|x| x.0 == *li) {
                let ec = rel_l2(c.iter().copied(), hc.iter().copied());
                let es = rel_l2(r.iter().copied(), hs.iter().copied());
                eprintln!("  {li:>2} dn conv {ec:.3e}  state {es:.3e}");
            }
        }
        let mut dl = vec![0f32; self.vocab];
        self.head(hrow, Some(&mut dl));
        let top = |l: &[f32]| {
            let mut ix: Vec<usize> = (0..l.len()).collect();
            ix.sort_unstable_by(|&a, &b| l[b].total_cmp(&l[a]));
            ix.truncate(5);
            ix.iter()
                .map(|&i| format!("{i}:{:.3}", l[i]))
                .collect::<Vec<_>>()
                .join(" ")
        };
        eprintln!(
            "  logits {:.3e}  device [{}]  host [{}]",
            rel_l2(dl.iter().copied(), hr.logits.iter().copied()),
            top(&dl),
            top(&hr.logits)
        );
        // Every sampled row's next-token log-probabilities from the last point's streams:
        // the teacher-forced comparison, device against host.
        let (Some((_, dv)), Some((_, hv))) = (out.points.last(), hr.points.last()) else {
            return;
        };
        let logp = |row: &[f32]| {
            let mut l = vec![0f32; self.vocab];
            self.head(row, Some(&mut l));
            let m = l.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x));
            let s = l.iter().map(|&x| ((x - m) as f64).exp()).sum::<f64>().ln() as f32 + m;
            l.iter_mut().for_each(|x| *x -= s);
            l
        };
        let (mut agree, mut rows, mut d1, mut d5, mut dmax) = (0, 0, 0f64, 0f64, 0f64);
        for (a, b) in dv.chunks(w).zip(hv.chunks(w)) {
            let (la, lb) = (logp(a), logp(b));
            let mut ix: Vec<usize> = (0..lb.len()).collect();
            ix.select_nth_unstable_by(4, |&x, &y| lb[y].total_cmp(&lb[x]));
            ix.truncate(5);
            ix.sort_unstable_by(|&x, &y| lb[y].total_cmp(&lb[x]));
            let ta = (0..la.len()).max_by(|&x, &y| la[x].total_cmp(&la[y]));
            agree += usize::from(ta == Some(ix[0]));
            let e1 = (la[ix[0]] - lb[ix[0]]).abs() as f64;
            d1 += e1;
            dmax = dmax.max(e1);
            d5 += ix
                .iter()
                .map(|&i| (la[i] - lb[i]).abs() as f64)
                .sum::<f64>()
                / 5.0;
            rows += 1;
        }
        let r = rows.max(1) as f64;
        eprintln!(
            "  rows' next token: top-1 {agree} / {rows}, |d logprob| host's top token mean {:.3} \
             max {:.3}, host's top 5 mean {:.3}",
            d1 / r,
            dmax,
            d5 / r
        );
    }

    /// Why the device prefill does not apply to this model, if it does not.
    fn dev_unsupported(&self) -> Option<&'static str> {
        if self.plan.is_none() && (self.gpu_dense as usize) < self.layers.len() {
            return Some("not every layer's dense weights fit the GPU");
        }
        let (nh, nkv, hd) = (self.n_heads, self.n_kv, self.hd);
        if !matches!(hd, 64 | 128 | 256)
            || !nh.is_multiple_of(nkv)
            || nh / nkv > 32
            || self.rope_dim > hd
        {
            return Some("attention geometry");
        }
        let DnDims {
            n_k,
            n_v,
            dk,
            dv,
            conv_k,
        } = self.dn;
        if !(dk == 64 || dk == 128)
            || dk != dv
            || !n_v.is_multiple_of(n_k)
            || !(2..=5).contains(&conv_k)
        {
            return Some("DeltaNet geometry");
        }
        let d = self.d;
        let w = self.hc * d;
        let fits = accel::cuda_dev_fits;
        let mix_ok = |m: &HcMix| {
            fits(&m.down, w) && m.inj.as_ref().is_some_and(|t| fits(t, w)) && fits(&m.up, m.rank)
        };
        for l in &self.layers {
            if !mix_ok(&l.attn_hc) || !mix_ok(&l.ffn_hc) {
                return Some("a hyper-connection matrix");
            }
            let ok = match &l.mixer {
                Mixer::Dn(m) => {
                    [&m.qkv, &m.z, &m.beta, &m.alpha].iter().all(|t| fits(t, d))
                        && fits(&m.out, n_v * dv)
                }
                Mixer::Attn(m) => {
                    [&m.wq, &m.wk, &m.wv].iter().all(|t| fits(t, d))
                        && fits(&m.wo, nh * hd)
                        && m.q_norm.len() == hd
                        && m.k_norm.len() == hd
                        && m.indexer
                            .as_ref()
                            .is_none_or(|ix| fits(&ix.wq, d) && fits(&ix.wk, d))
                }
            };
            if !ok {
                return Some("a mixer matrix");
            }
        }
        if let Some(p) = &self.ple {
            let ed = p.hash.heads() * p.dim;
            if !fits(&p.key, ed) || !fits(&p.value, ed) {
                return Some("a PLE projection");
            }
        }
        None
    }

    /// The device constants: the layers' runs per GPU and their small tensors there.
    fn dev_build(&self) -> Option<Q4Dev> {
        if let Some(why) = self.dev_unsupported() {
            tracing::info!(arch = %self.arch, reason = why, "Qwen4: no CUDA device prefill");
            return None;
        }
        let nl = self.layers.len();
        let mut parts = Vec::new();
        let mut start = 0;
        while start < nl {
            let device = layer_device(start);
            let mut end = start + 1;
            while end < nl && layer_device(end) == device {
                end += 1;
            }
            parts.push(self.part_build(device, start..end)?);
            start = end;
        }
        let stages: Vec<String> = parts
            .iter()
            .map(|p| format!("cuda:{} x{}", p.device, p.layers.len()))
            .collect();
        tracing::info!(
            arch = %self.arch,
            stages = %stages.join(", "),
            "Qwen4: CUDA device-resident prefill"
        );
        let scratch = Mutex::new(parts.iter().map(|_| None).collect());
        Some(Q4Dev {
            parts,
            scratch,
            failed: AtomicBool::new(false),
        })
    }

    fn part_build(&self, device: u32, layers: Range<usize>) -> Option<Part> {
        let mut pk = Packer(Vec::new());
        let mut lay = Vec::with_capacity(layers.len());
        let (mut n_dn, mut n_attn) = (0, 0);
        for li in layers.clone() {
            let l = &self.layers[li];
            let attn_norm = pk.push(&l.attn_hc.norm);
            let ffn_norm = pk.push(&l.ffn_hc.norm);
            let kind = match &l.mixer {
                Mixer::Dn(m) => {
                    n_dn += 1;
                    Kind::Dn {
                        conv: pk.push(&m.conv),
                        a: pk.push(&m.a),
                        dt: pk.push(&m.dt_bias),
                        norm: pk.push(&m.norm),
                        idx: n_dn - 1,
                    }
                }
                Mixer::Attn(m) => {
                    n_attn += 1;
                    Kind::Attn {
                        qn: pk.push(&m.q_norm),
                        kn: pk.push(&m.k_norm),
                        ix_qn: m.indexer.as_ref().map(|ix| pk.push(&ix.q_norm)),
                        slot: n_attn - 1,
                    }
                }
            };
            lay.push(LayDev {
                attn_norm,
                ffn_norm,
                kind,
            });
        }
        let ple = self
            .ple
            .as_ref()
            .filter(|p| layers.contains(&p.layer))
            .map(|p| PleDev {
                nq: pk.push(&p.norm_query),
                nk: pk.push(&p.norm_key),
                nc: pk.push(&p.norm_conv),
                conv: pk.push(&p.conv),
            });
        let inv = pk.push(&self.inv_freq);
        let mut seq = accel::cuda_seq_on(device)?;
        let g = seq.cache();
        let small = g.dev_alloc(pk.0.len() * 4)?;
        if !g.dev_upload(&small, 0, bytes_of(&pk.0)) {
            return None;
        }
        Some(Part {
            device,
            layers,
            small,
            lay,
            inv,
            ple,
            geo: vec![(self.n_kv, self.hd); n_attn],
            n_dn,
        })
    }

    /// A part's scratch layout for `rows` rows.
    fn dev_layout(&self, p: &Part, rows: usize) -> Lay {
        let (d, hc) = (self.d, self.hc);
        let w = hc * d;
        let DnDims {
            n_k,
            n_v,
            dk,
            dv,
            conv_k,
        } = self.dn;
        let (qk, vd) = (n_k * dk, n_v * dv);
        let ch = 2 * qk + vd;
        let (nq, nk) = (self.n_heads * self.hd, self.n_kv * self.hd);
        let (ih, idim) = (self.ix_heads, self.ix_dim);
        let ed = self.ple.as_ref().map_or(0, |p| p.hash.heads() * p.dim);
        let rank = self
            .layers
            .iter()
            .flat_map(|l| [l.attn_hc.rank, l.ffn_hc.rank])
            .max()
            .unwrap_or(0);
        let kmax = self.ix_groups * self.ix_ratio + self.ix_ratio;
        let wh = w.max(ch).max(2 * nq);
        let mut at = 0;
        let mut take = |len: usize| {
            let o = at;
            at += align(len);
            o
        };
        let h = take(rows * w);
        let hn = take(rows * wh);
        let up = take(rows * w.max(ch).max(nq));
        let x = take(rows * d.max(ed));
        let y = take(rows * d);
        let z = take(rows * vd.max(nq));
        let o = take((rows * vd).max(4 * align(rows * nk) + align(rows * idim) + rows * ih * idim));
        let dn = take(rows * rank);
        let ij = take(rows * hc);
        let al = take(rows * n_v);
        let be = take(rows * n_v);
        let keys = take(rows * kmax);
        let koff = take(rows + 1);
        let ssm_stride = align((conv_k - 1) * ch + n_v * dk * dv);
        let ssm = take(p.n_dn * ssm_stride);
        let hist = take(
            self.ple
                .as_ref()
                .filter(|pl| p.layers.contains(&pl.layer))
                .map_or(0, |pl| (pl.kernel - 1) * pl.dilation * w),
        );
        Lay {
            rows,
            h,
            hn,
            up,
            x,
            y,
            z,
            o,
            dn,
            ij,
            al,
            be,
            keys,
            koff,
            ssm,
            ssm_stride,
            hist,
            wh,
            total: at,
        }
    }

    /// One part's layers over the chunk: the streams in (the embedded tokens, or the
    /// previous part's), the layers, the states and the streams (all rows, or the last
    /// row after the last part) back.
    #[allow(clippy::too_many_arguments)]
    fn part_run(
        &self,
        p: &Part,
        sc: &mut Option<Scratch>,
        kv: &mut DevKv,
        ix: &mut DevIx,
        st: &mut Qwen4State,
        ids: &[i32],
        ple_rows: Option<&[i32]>,
        h_in: Option<&[f32]>,
        (pos0, kv_from): (usize, usize),
        last: bool,
        out: &mut Outcome,
    ) -> Result<Vec<f32>, Fail> {
        let n = ids.len();
        let (d, hc) = (self.d, self.hc);
        let w = hc * d;
        // Read before the device's lock (a claim takes the two in the other order).
        let claim = accel::cuda_moe_stage_claim(p.device);
        let mut seq = accel::cuda_seq_on(p.device).ok_or(Fail::Decline)?;
        if sc.as_ref().is_none_or(|s| s.lay.rows < n) {
            *sc = None;
            let lay = self.dev_layout(p, PREFILL_ROWS);
            let buf = seq.cache().dev_alloc(lay.total * 4).ok_or(Fail::Decline)?;
            *sc = Some(Scratch { buf, lay });
        }
        let s = sc.as_ref().expect("allocated");
        let lay = s.lay;
        if !p.geo.is_empty()
            && (!kv.reserve(&mut seq, &p.geo, kv_from, pos0 + n)
                || !self.seed_kv(p, &mut seq, kv, st, kv_from, pos0))
        {
            return Err(Fail::Decline);
        }
        // The indexer's device scratch: the complete groups' keys and the restricted rows'
        // group scores, sized for this chunk's window.
        if p.lay
            .iter()
            .any(|ld| matches!(ld.kind, Kind::Attn { ix_qn: Some(_), .. }))
        {
            let groups = (pos0 + n) / self.ix_ratio;
            let s0 = self.sparse_from(pos0, n);
            if !ix.reserve(seq.cache(), groups * self.ix_dim, (n - s0) * groups) {
                return Err(Fail::Decline);
            }
        }
        let tf = prof::fwd_begin(seq.cache(), "qwen4", n);
        {
            let g = seq.cache();
            let t = prof::begin(g);
            let rows_in = match h_in {
                // The token rows decoded on the device where the table's format has it
                // (`upload_rows`, staged in `hn`), then copied into every stream.
                None => {
                    upload_rows(
                        g,
                        &s.buf,
                        lay.x,
                        lay.hn,
                        lay.rows * lay.wh,
                        &self.token_embd,
                        ids,
                        d,
                        None,
                    )
                    // SAFETY: `h` holds n * hc * d floats, `x` n * d (the layout's rows).
                    && unsafe { ck::q4_bcast(g.stream(), s.p(lay.h), s.p(lay.x), n, hc, d) }
                        .is_ok()
                }
                Some(h) => g.dev_upload(&s.buf, lay.h * 4, bytes_of(h)),
            };
            let ok = rows_in && self.states_up(g, p, s, st);
            prof::end(g, t, || "streams + states up".into());
            if !ok {
                return Err(Fail::Launch);
            }
        }
        for (i, li) in p.layers.clone().enumerate() {
            let l = &self.layers[li];
            let ld = &p.lay[i];
            accel::set_current_layer_idx(li as u32);
            if let (Some(pd), Some(pl), Some(rows)) = (
                &p.ple,
                self.ple.as_ref().filter(|pl| pl.layer == li),
                ple_rows,
            ) {
                if !self.dev_ple(seq.cache(), p, s, pd, pl, rows, n)
                    || !Self::dev_check_point(
                        seq.cache(),
                        s,
                        lay.h,
                        n,
                        w,
                        || ck_tag(li, "ple"),
                        out,
                    )
                {
                    return Err(Fail::Launch);
                }
            }
            if !self.dev_mix(seq.cache(), p, s, &l.attn_hc, ld.attn_norm, n)
                || !Self::dev_check_point(seq.cache(), s, lay.x, n, d, || ck_tag(li, "mix"), out)
                || !Self::dev_check_feed(seq.cache(), s, lay.x, &ck_tag(li, "mix"))
            {
                return Err(Fail::Launch);
            }
            let ok = match (&l.mixer, ld.kind, &mut st.layers[li]) {
                (
                    Mixer::Dn(m),
                    Kind::Dn {
                        conv,
                        a,
                        dt,
                        norm,
                        idx,
                    },
                    _,
                ) => self.dev_dn(seq.cache(), p, s, m, [conv, a, dt, norm], idx, n),
                (
                    Mixer::Attn(m),
                    Kind::Attn {
                        qn,
                        kn,
                        ix_qn,
                        slot,
                    },
                    LayerState::Attn(a),
                ) => self.dev_attn(
                    seq.cache(),
                    p,
                    s,
                    kv,
                    ix,
                    m,
                    a,
                    [qn, kn],
                    ix_qn,
                    slot,
                    n,
                    pos0,
                ),
                _ => false,
            };
            let kind = if matches!(ld.kind, Kind::Dn { .. }) {
                "dn"
            } else {
                "attn"
            };
            if !ok
                || !Self::dev_check_point(
                    seq.cache(),
                    s,
                    lay.y,
                    n,
                    d,
                    || ck_tag(li, &format!("{kind} out")),
                    out,
                )
                || !self.dev_inject(seq.cache(), s, n)
                || !Self::dev_check_point(seq.cache(), s, lay.h, n, w, || ck_tag(li, kind), out)
                || !self.dev_mix(seq.cache(), p, s, &l.ffn_hc, ld.ffn_norm, n)
                || !Self::dev_check_point(
                    seq.cache(),
                    s,
                    lay.x,
                    n,
                    d,
                    || ck_tag(li, "ffn mix"),
                    out,
                )
                || !Self::dev_check_feed(seq.cache(), s, lay.x, &ck_tag(li, "ffn mix"))
                || !self.dev_moe(&mut seq, claim, s, li, &l.moe, n)
                || !Self::dev_check_point(
                    seq.cache(),
                    s,
                    lay.y,
                    n,
                    d,
                    || ck_tag(li, "ffn out"),
                    out,
                )
                || !self.dev_inject(seq.cache(), s, n)
                || !Self::dev_check_point(seq.cache(), s, lay.h, n, w, || ck_tag(li, "ffn"), out)
            {
                return Err(Fail::Launch);
            }
        }
        // The states back (each DeltaNet layer's conv and recurrent state, the PLE
        // history), then the streams. Skipped when RUSTLLAMA_QWEN4_SKIP_DN_DOWNLOAD=1
        // (decode optimization: states stay on device, no host round-trip per token).
        let g = seq.cache();
        let t = prof::begin(g);
        if std::env::var("RUSTLLAMA_QWEN4_SKIP_DN_DOWNLOAD").is_err() {
            for (i, li) in p.layers.clone().enumerate() {
                let Kind::Dn { idx, .. } = p.lay[i].kind else {
                    continue;
                };
                let LayerState::Dn { conv, s: rs } = &st.layers[li] else {
                    return Err(Fail::Launch);
                };
                let at = lay.ssm + idx * lay.ssm_stride;
                let mut c = vec![0f32; conv.len()];
                let mut r = vec![0f32; rs.len()];
                if !g.dev_download(&s.buf, at * 4, bytes_of_mut(&mut c))
                    || !g.dev_download(&s.buf, (at + c.len()) * 4, bytes_of_mut(&mut r))
                {
                    return Err(Fail::Launch);
                }
                out.dn.push((li, c, r));
            }
            if p.ple.is_some() {
                let mut hist = vec![0f32; st.ple_hist.len()];
                if !g.dev_download(&s.buf, lay.hist * 4, bytes_of_mut(&mut hist)) {
                    return Err(Fail::Launch);
                }
                out.ple_hist = Some(hist);
            }
        }
        let rows = if last { 1 } else { n };
        let mut h = vec![0f32; rows * w];
        if !g.dev_download(&s.buf, (lay.h + (n - rows) * w) * 4, bytes_of_mut(&mut h)) {
            return Err(Fail::Launch);
        }
        prof::end(g, t, || "states + streams down".into());
        prof::finish(g, tf, "qwen4", n);
        Ok(h)
    }

    /// Under the isolating check (`=2`), the host run's input `tag` (every row) into the
    /// scratch rows at `at`, in place of the device's own.
    fn dev_check_feed(g: &mut ck::CudaMatvecCache, s: &Scratch, at: Off, tag: &str) -> bool {
        if check_level() < 2 {
            return true;
        }
        CHECK_FEED.with(|f| {
            let f = f.borrow();
            match f.iter().find(|(t, _)| t == tag) {
                Some((_, v)) => g.dev_upload(&s.buf, at * 4, bytes_of(v)),
                None => true,
            }
        })
    }

    /// Under the check, the sampled rows (`check_rows`) of the `[n][w]` scratch rows at
    /// `at` (the streams, a mix, a block's output) as the point `tag` into `out`.
    fn dev_check_point(
        g: &mut ck::CudaMatvecCache,
        s: &Scratch,
        at: Off,
        n: usize,
        w: usize,
        tag: impl FnOnce() -> String,
        out: &mut Outcome,
    ) -> bool {
        if !check_on() {
            return true;
        }
        let mut v = Vec::new();
        let mut row = vec![0f32; w];
        for i in check_rows(n) {
            if !g.dev_download(&s.buf, (at + i * w) * 4, bytes_of_mut(&mut row)) {
                return false;
            }
            v.extend_from_slice(&row);
        }
        out.points.push((tag(), v));
        true
    }

    /// The part's DeltaNet states and PLE history from the host into the scratch.
    fn states_up(
        &self,
        g: &mut ck::CudaMatvecCache,
        p: &Part,
        s: &Scratch,
        st: &Qwen4State,
    ) -> bool {
        for (i, li) in p.layers.clone().enumerate() {
            let Kind::Dn { idx, .. } = p.lay[i].kind else {
                continue;
            };
            let LayerState::Dn { conv, s: rs } = &st.layers[li] else {
                return false;
            };
            let at = s.lay.ssm + idx * s.lay.ssm_stride;
            if !g.dev_upload(&s.buf, at * 4, bytes_of(conv))
                || !g.dev_upload(&s.buf, (at + conv.len()) * 4, bytes_of(rs))
            {
                return false;
            }
        }
        p.ple.is_none() || g.dev_upload(&s.buf, s.lay.hist * 4, bytes_of(&st.ple_hist))
    }

    /// The host K/V rows `from..to` of the part's attention layers into their mirrors.
    fn seed_kv(
        &self,
        p: &Part,
        seq: &mut CudaSeq,
        kv: &DevKv,
        st: &Qwen4State,
        from: usize,
        to: usize,
    ) -> bool {
        if from >= to {
            return true;
        }
        let (nkv, hd) = (self.n_kv, self.hd);
        let Some(buf) = kv.buf.as_ref() else {
            return false;
        };
        let mut tmp: Vec<u16> = Vec::with_capacity((to - from) * hd);
        for (i, li) in p.layers.clone().enumerate() {
            let Kind::Attn { slot, .. } = p.lay[i].kind else {
                continue;
            };
            let LayerState::Attn(a) = &st.layers[li] else {
                return false;
            };
            if a.k.len() < to * nkv * hd || a.v.len() < to * nkv * hd {
                return false;
            }
            // Host rows are `[pos][nkv][hd]`, a mirror head-major `[nkv][cap][hd]`.
            for (half, src) in [&a.k, &a.v].into_iter().enumerate() {
                for hh in 0..nkv {
                    tmp.clear();
                    for pos in from..to {
                        let o = (pos * nkv + hh) * hd;
                        tmp.extend(src[o..o + hd].iter().map(|x| x.to_bits()));
                    }
                    let off = kv.row_off(&p.geo, slot, half, hh, from);
                    if !seq.cache().dev_upload(buf, off, u16_bytes(&tmp)) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// A hyper-connection mix of the streams `h` into `x` (`[n][d]`), its injection weights
    /// into `ij` (`[n][hc]`): [`super::hc_mix`]'s steps.
    fn dev_mix(
        &self,
        g: &mut ck::CudaMatvecCache,
        p: &Part,
        s: &Scratch,
        m: &HcMix,
        norm: Off,
        n: usize,
    ) -> bool {
        let (d, hc) = (self.d, self.hc);
        let w = hc * d;
        let lay = &s.lay;
        let (h, hn, dn, ij, up, x) = (
            s.p(lay.h),
            s.p(lay.hn),
            s.p(lay.dn),
            s.p(lay.ij),
            s.p(lay.up),
            s.p(lay.x),
        );
        let t = prof::begin(g);
        // SAFETY (every launch here): rows of this part's scratch, sized by its layout for
        // the chunk's n rows; the norm is the part's small buffer's.
        let ok = unsafe {
            ck::q4_groups_rmsnorm(
                g.stream(),
                h,
                p.small(norm),
                hn,
                n * hc,
                m.norm.len() / d,
                d,
                self.eps,
            )
        }
        .is_ok();
        prof::end(g, t, || "hc mix: stream norms".into());
        // The down rows and the injection rows over one quantization of `hn`.
        let ok = ok
            && match &m.inj {
                Some(wi) => {
                    accel::cuda_mm_shared(g, &[(&m.down, dn, m.rank), (wi, ij, hc)], hn, w, n)
                }
                None => accel::cuda_mm(g, &m.down, hn, dn, m.rank, w, n),
            };
        if !ok {
            return false;
        }
        let t = prof::begin(g);
        let ijp = if m.inj.is_some() {
            ij
        } else {
            std::ptr::null_mut()
        };
        let ok = unsafe { ck::q4_hc_act(g.stream(), dn, ijp, n, m.rank, hc) }.is_ok();
        prof::end(g, t, || "hc mix: activations".into());
        if !ok || !accel::cuda_mm(g, &m.up, dn, up, w, m.rank, n) {
            return false;
        }
        let t = prof::begin(g);
        let ok = unsafe { ck::q4_hc_combine(g.stream(), up, hn, x, n, hc, d) }.is_ok();
        prof::end(g, t, || "hc mix: combine".into());
        ok
    }

    /// The block's output `y` into every stream, by `ij`.
    fn dev_inject(&self, g: &mut ck::CudaMatvecCache, s: &Scratch, n: usize) -> bool {
        let t = prof::begin(g);
        let lay = &s.lay;
        // SAFETY: rows of the scratch, sized for n rows.
        let ok = unsafe {
            ck::q4_hc_inject(
                g.stream(),
                s.p(lay.h),
                s.p(lay.ij),
                s.p(lay.y),
                n,
                self.hc,
                self.d,
            )
        }
        .is_ok();
        prof::end(g, t, || "hc inject".into());
        ok
    }

    /// The PLE block over the streams ([`super::Qwen4Model::ple_block`]'s steps): the table
    /// rows `rows` (`heads` a token) projected to a key per stream and a value, the gate,
    /// the conv, both adds into `h`.
    #[allow(clippy::too_many_arguments)]
    fn dev_ple(
        &self,
        g: &mut ck::CudaMatvecCache,
        p: &Part,
        s: &Scratch,
        pd: &PleDev,
        pl: &Ple,
        rows: &[i32],
        n: usize,
    ) -> bool {
        let (d, hc, eps) = (self.d, self.hc, self.eps);
        let w = hc * d;
        let ed = pl.hash.heads() * pl.dim;
        let lay = &s.lay;
        let (h, hn, up, x, y) = (s.p(lay.h), s.p(lay.hn), s.p(lay.up), s.p(lay.x), s.p(lay.y));
        let t = prof::begin(g);
        let ok = upload_rows(
            g,
            &s.buf,
            lay.x,
            lay.hn,
            lay.rows * lay.wh,
            &pl.table,
            rows,
            pl.dim,
            None,
        );
        prof::end(g, t, || "ple: table rows up".into());
        if !ok || !accel::cuda_mm_shared(g, &[(&pl.key, up, w), (&pl.value, y, d)], x, ed, n) {
            return false;
        }
        let t = prof::begin(g);
        let groups = n * hc;
        // SAFETY: rows of the scratch for n rows (key / gate / its norm `[n][hc][d]` in `up`
        // and `hn`, the value `[n][d]` in `y`); norms and taps of the part's small buffer.
        // The gate is written over the key's norm (the kernel reads a group whole first).
        let ok = unsafe {
            ck::q4_groups_rmsnorm(
                g.stream(),
                up,
                p.small(pd.nk),
                up,
                groups,
                pl.norm_key.len() / d,
                d,
                eps,
            )
            .is_ok()
                && ck::q4_groups_rmsnorm(
                    g.stream(),
                    h,
                    p.small(pd.nq),
                    hn,
                    groups,
                    pl.norm_query.len() / d,
                    d,
                    eps,
                )
                .is_ok()
                && ck::q4_ple_gate(g.stream(), up, hn, y, up, n, hc, d, 1.0 / (d as f32).sqrt())
                    .is_ok()
                && ck::q4_groups_rmsnorm(
                    g.stream(),
                    up,
                    p.small(pd.nc),
                    hn,
                    groups,
                    pl.norm_conv.len() / d,
                    d,
                    eps,
                )
                .is_ok()
                && ck::q4_ple_conv(
                    g.stream(),
                    h,
                    up,
                    hn,
                    p.small(pd.conv),
                    s.p(lay.hist),
                    n,
                    w,
                    pl.kernel,
                    pl.dilation,
                )
                .is_ok()
        };
        prof::end(g, t, || "ple: norms + gate + conv".into());
        ok
    }

    /// A DeltaNet layer over the mix `x`, its output into `y` ([`super::Qwen4Model::delta_net`]'s
    /// steps; `small` the conv taps, `-exp(A_log)`, `dt_bias`, the output norm).
    #[allow(clippy::too_many_arguments)]
    fn dev_dn(
        &self,
        g: &mut ck::CudaMatvecCache,
        p: &Part,
        s: &Scratch,
        m: &DnLayer,
        [conv, a, dt, norm]: [Off; 4],
        idx: usize,
        n: usize,
    ) -> bool {
        let d = self.d;
        let DnDims {
            n_k,
            n_v,
            dk,
            dv,
            conv_k,
        } = self.dn;
        let (qk, vd) = (n_k * dk, n_v * dv);
        let ch = 2 * qk + vd;
        let lay = &s.lay;
        let (x, qkv, cv, z, o, al, be, y) = (
            s.p(lay.x),
            s.p(lay.hn),
            s.p(lay.up),
            s.p(lay.z),
            s.p(lay.o),
            s.p(lay.al),
            s.p(lay.be),
            s.p(lay.y),
        );
        let at = lay.ssm + idx * lay.ssm_stride;
        let (cst, rst) = (s.p(at), s.p(at + (conv_k - 1) * ch));
        // The four in-projections over one quantization of `x`.
        if !accel::cuda_mm_shared(
            g,
            &[
                (&m.qkv, qkv, ch),
                (&m.z, z, vd),
                (&m.beta, be, n_v),
                (&m.alpha, al, n_v),
            ],
            x,
            d,
            n,
        ) {
            return false;
        }
        let t = prof::begin(g);
        // SAFETY (each launch): rows of the scratch for n rows, the layer's states at its
        // place in the scratch, its small tensors in the part's buffer. The delta rule's
        // chunked-form scratch is `hn`, dead once the conv has read the q|k|v rows.
        let ok = unsafe {
            ck::hyb_conv_silu(g.stream(), qkv, p.small(conv), cst, cv, n, ch, conv_k).is_ok()
                && ck::hyb_delta_rule(
                    g.stream(),
                    cv,
                    al,
                    be,
                    p.small(a),
                    p.small(dt),
                    rst,
                    o,
                    n,
                    n_v,
                    n_k,
                    dk,
                    ch,
                    dv,
                    qkv,
                    lay.rows * lay.wh,
                )
                .is_ok()
                && ck::hyb_gated_rmsnorm_sig(g.stream(), o, z, p.small(norm), n * n_v, dv, self.eps)
                    .is_ok()
        };
        prof::end(g, t, || "deltanet: conv + delta rule + gated norm".into());
        ok && accel::cuda_mm(g, &m.out, o, y, d, vd, n)
    }

    /// A gated attention layer over the mix `x`, its output into `y`
    /// ([`super::Qwen4Model::attention`]'s steps), the new K/V rows and index keys into the
    /// host state `a` as well. Rows the indexer leaves dense run the flash prefill over the
    /// mirror; the rest attend their picked positions alone.
    #[allow(clippy::too_many_arguments)]
    fn dev_attn(
        &self,
        g: &mut ck::CudaMatvecCache,
        p: &Part,
        s: &Scratch,
        kv: &DevKv,
        ixd: &DevIx,
        m: &AttnLayer,
        a: &mut AttnState,
        [qn, kn]: [Off; 2],
        ix_qn: Option<Off>,
        slot: usize,
        n: usize,
        pos0: usize,
    ) -> bool {
        let d = self.d;
        let (nh, nkv, hd) = (self.n_heads, self.n_kv, self.hd);
        let (nq, nk) = (nh * hd, nkv * hd);
        let (ih, idim) = (self.ix_heads, self.ix_dim);
        let lay = &s.lay;
        let (x, qg, q, att, y) = (s.p(lay.x), s.p(lay.hn), s.p(lay.up), s.p(lay.z), s.p(lay.y));
        let kk = lay.o;
        let vv = kk + align(n * nk);
        let kst = vv + align(n * nk);
        let vst = kst + align(n * nk);
        let ik = vst + align(n * nk);
        let iq = ik + align(n * idim);
        // q | gate, k, v and the raw index keys over one quantization of `x`.
        let mut mats: Vec<(&Tensor, *mut f32, usize)> = vec![
            (&m.wq, qg, 2 * nq),
            (&m.wk, s.p(kk), nk),
            (&m.wv, s.p(vv), nk),
        ];
        if let Some(ix) = &m.indexer {
            mats.push((&ix.wk, s.p(ik), idim));
        }
        if !accel::cuda_mm_shared(g, &mats, x, d, n) {
            return false;
        }
        let (km, vm) = kv.kv(&p.geo, slot);
        let t = prof::begin(g);
        // SAFETY: rows of the scratch for n rows; the mirror holds `kv.cap >= pos0 + n`
        // positions (reserved by the caller). The host staging is row-major `[n][nkv][hd]`,
        // the host K/V's own layout.
        let ok = unsafe {
            ck::hyb_attn_post(
                g.stream(),
                qg,
                s.p(kk),
                s.p(vv),
                Some(p.small(qn)),
                Some(p.small(kn)),
                p.small(p.inv),
                q,
                km as *mut c_void,
                vm as *mut c_void,
                s.p(kst),
                s.p(vst),
                nk,
                hd,
                n,
                nh,
                nkv,
                hd,
                self.rope_dim,
                kv.cap,
                std::ptr::null(),
                pos0,
                self.eps,
            )
        }
        .is_ok();
        prof::end(g, t, || "attn: q/k/v post".into());
        if !ok {
            return false;
        }
        // The host's K/V rows (what decode and a later mirror seed read) and index keys.
        let t = prof::begin(g);
        let mut kb = vec![0f32; n * nk];
        let mut vb = vec![0f32; n * nk];
        let mut ib = vec![0f32; if m.indexer.is_some() { n * idim } else { 0 }];
        if !g.dev_download(&s.buf, kst * 4, bytes_of_mut(&mut kb))
            || !g.dev_download(&s.buf, vst * 4, bytes_of_mut(&mut vb))
            || (!ib.is_empty() && !g.dev_download(&s.buf, ik * 4, bytes_of_mut(&mut ib)))
        {
            return false;
        }
        a.k.extend(kb.iter().map(|&z| f16::from_f32(z)));
        a.v.extend(vb.iter().map(|&z| f16::from_f32(z)));
        let s0 = match &m.indexer {
            Some(ix) => {
                self.index_extend(ix, a, &ib, n, pos0);
                self.sparse_from(pos0, n)
            }
            None => n,
        };
        prof::end(g, t, || "attn: K/V + index keys down".into());
        // The restricted rows' index queries, scored and picked on the device against the
        // complete groups' keys (the host's cumulative `comp`, mirrored to the device here).
        let mut ok = true;
        if let (Some(ix), true) = (&m.indexer, s0 < n) {
            let Some(ix_qn) = ix_qn else {
                return false;
            };
            let wq = ih * idim;
            // SAFETY: row s0 of the chunk's n rows of `x`.
            if !accel::cuda_mm(g, &ix.wq, unsafe { x.add(s0 * d) }, s.p(iq), wq, d, n - s0) {
                return false;
            }
            let t = prof::begin(g);
            let groups = (pos0 + n) / self.ix_ratio;
            // The complete groups' keys, mirrored from the host's cumulative `comp`; then the
            // restricted rows' queries normalized + roped in place, scored against every
            // complete group, and the top `ix_groups` per row written as CSR straight into
            // the scratch regions `q4_attn_keys` below reads.
            ok = g.dev_upload(ixd.comp_buf(), 0, bytes_of(&a.comp))
                && unsafe {
                    ck::q4_ix_post(
                        g.stream(),
                        s.p(iq),
                        p.small(ix_qn),
                        p.small(p.inv),
                        n - s0,
                        wq,
                        ih,
                        idim,
                        self.rope_dim,
                        pos0 + s0,
                        self.eps,
                    )
                }
                .is_ok()
                && unsafe {
                    ck::q4_ix_score(
                        g.stream(),
                        s.p(iq),
                        ixd.comp(),
                        ixd.scores(),
                        n - s0,
                        wq,
                        ih,
                        idim,
                        groups,
                        pos0 + s0,
                        self.ix_ratio,
                        1.0 / (idim as f32).sqrt(),
                    )
                }
                .is_ok()
                && unsafe {
                    ck::q4_ix_pick_scan(
                        g.stream(),
                        s.buf.at::<i32>(lay.koff),
                        pos0 + s0,
                        self.ix_ratio,
                        self.ix_groups,
                        n - s0,
                    )
                }
                .is_ok()
                && unsafe {
                    ck::q4_ix_pick(
                        g.stream(),
                        ixd.scores(),
                        s.buf.at::<i32>(lay.keys),
                        s.buf.at::<i32>(lay.koff),
                        n - s0,
                        groups,
                        pos0 + s0,
                        self.ix_ratio,
                        self.ix_groups,
                    )
                }
                .is_ok();
            prof::end(g, t, || "attn: index picks (device)".into());
        }
        let t = prof::begin(g);
        // SAFETY (each launch): the scratch rows for n rows; the mirror's positions up to
        // pos0 + n are written (seeded before, this chunk's by the post above), every pick
        // is one of them.
        ok = ok
            && (s0 == 0
                || unsafe {
                    ck::flash_attn_prefill_f16_tc(
                        g.stream(),
                        q,
                        km as *const f32,
                        vm as *const f32,
                        att,
                        nh,
                        nkv,
                        hd,
                        kv.cap,
                        pos0,
                        s0,
                        0,
                        0.0,
                        true,
                    )
                }
                .is_ok());
        if ok && s0 < n {
            ok = unsafe {
                ck::q4_attn_keys(
                    g.stream(),
                    q.add(s0 * nq),
                    km as *const c_void,
                    vm as *const c_void,
                    att.add(s0 * nq),
                    s.buf.at::<i32>(lay.keys),
                    s.buf.at::<i32>(lay.koff),
                    n - s0,
                    nh,
                    nkv,
                    hd,
                    kv.cap,
                    1.0 / (hd as f32).sqrt(),
                )
            }
            .is_ok();
        }
        // SAFETY: the scratch rows for n rows (the gate the second half of each `qg` head).
        ok = ok && unsafe { ck::hyb_attn_gate(g.stream(), att, qg, n, nh, hd) }.is_ok();
        prof::end(g, t, || "attn: flash + sparse + gate".into());
        ok && accel::cuda_mm(g, &m.wo, att, y, d, nq, n)
    }

    /// A layer's MoE FFN over the mix `x` into `y`: on the device
    /// ([`accel::cuda_moe_prefill_dev`]), else (no step kernel for its experts, too few rows
    /// for a host-expert layer's staging, no staging room) the host's FFN between a download
    /// and an upload.
    #[allow(clippy::too_many_arguments)]
    fn dev_moe(
        &self,
        seq: &mut CudaSeq,
        claim: (usize, bool),
        s: &Scratch,
        li: usize,
        m: &Moe,
        n: usize,
    ) -> bool {
        let d = self.d;
        let (x, y) = (s.p(s.lay.x), s.p(s.lay.y));
        let spec = crate::moe::RouterSpec {
            norm_topk: m.norm,
            ..Default::default()
        };
        let host = self
            .host_experts
            .get(li)
            .copied()
            .unwrap_or(true)
            .then_some(li as u32);
        let sm = accel::make_step_moe(
            &m.router,
            &spec,
            None,
            m.gate_exps.as_ref().unwrap(),
            m.up_exps.as_ref().unwrap(),
            m.down_exps.as_ref().unwrap(),
            m.gate.len(),
            m.top_k,
            m.d_ff,
            Some((&m.sh_gate, &m.sh_up, &m.sh_down)),
            Some(&m.sh_scale_t),
            d,
            host,
        );
        let t = prof::begin(seq.cache());
        let ran = sm
            .as_ref()
            .is_some_and(|sm| accel::cuda_moe_prefill_dev(seq, claim, sm, x, y, n, d));
        prof::end(seq.cache(), t, || "moe (device)".into());
        if ran {
            return true;
        }
        ck::clear_last_error();
        let _ = ck::consume_error_count();
        let t = prof::begin(seq.cache());
        let mut xh = vec![0f32; n * d];
        if !seq
            .cache()
            .dev_download(&s.buf, s.lay.x * 4, bytes_of_mut(&mut xh))
        {
            return false;
        }
        let (yh, ok) = seq.unlocked(|| self.moe(li, m, &xh, n));
        let ok = ok && seq.cache().dev_upload(&s.buf, s.lay.y * 4, bytes_of(&yh));
        prof::end(seq.cache(), t, || "moe (host)".into());
        ok
    }
}
