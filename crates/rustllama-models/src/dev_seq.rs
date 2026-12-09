//! What the per-layer CUDA device-resident forwards share — `gen_arch`'s [`GenModel`]
//! (`gen_arch/dev.rs`) and the hybrid [`LlamaModel`]'s (`llama_arch/hybrid_dev.rs`):
//! offsets into one device allocation, the packing of a model's small tensors into it, a
//! request's head-major f16 K/V mirror, and the decode step's captured graph.
//!
//! [`GenModel`]: crate::gen_arch::GenModel
//! [`LlamaModel`]: crate::llama_arch::LlamaModel

use rustllama_kernels_cuda as ck;
use rustllama_tensor::Tensor;

use crate::accel::{self, CudaSeq};

/// A float offset into one of a forward's device buffers.
pub(crate) type Off = usize;

/// Device floats are kept 256-byte aligned (the vector kernels' loads want 16).
pub(crate) const ALIGN: usize = 64;

pub(crate) fn align(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}

/// Device tensors packed host-side, then uploaded as one buffer (a cudaMalloc each would
/// take a page apiece).
pub(crate) struct Packer(pub(crate) Vec<f32>);

impl Packer {
    pub(crate) fn push(&mut self, v: &[f32]) -> Off {
        let o = self.0.len();
        self.0.extend_from_slice(v);
        self.0.resize(align(self.0.len()), 0.0);
        o
    }
    pub(crate) fn opt(&mut self, v: Option<&[f32]>) -> Option<Off> {
        v.map(|v| self.push(v))
    }
}

pub(crate) fn bytes_of(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding or invalid bit patterns; same memory, byte view.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

pub(crate) fn bytes_of_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: as `bytes_of`; every byte pattern is a valid f32.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}

/// Decode steps replay a captured graph (`RUSTLLAMA_GEN_DEVICE_GRAPH=0`: every step
/// eager; so is every step under the profiler, [`prof`]).
pub(crate) fn graph_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        accel::env_override("RUSTLLAMA_GEN_DEVICE_GRAPH") != Some(false) && !prof::on()
    })
}

/// `RUSTLLAMA_PHASE_PROFILE=1` for the per-layer device forwards: each timed op drains the
/// stream before and after it (slow: a diagnostic, and decode steps run eagerly under
/// it), the times summed by label and printed to stderr after every prefill forward and
/// every 64 decode steps, with the forward's whole time and the part no label covers.
/// The `*_with` forms take the backend's drain (the SYCL hybrid forward's queue wait); the
/// others drain a CUDA cache's stream.
pub(crate) mod prof {
    use std::cell::RefCell;
    use std::time::Instant;

    use rustllama_kernels_cuda as ck;

    pub(crate) fn on() -> bool {
        ck::phase_prof::enabled()
    }

    #[derive(Default)]
    struct Acc {
        ops: Vec<(String, f64, u32)>,
        total: f64,
        steps: u32,
    }

    thread_local! {
        static ACC: RefCell<Acc> = RefCell::new(Acc::default());
    }

    /// Start timing an op: the stream drained first. `None` when off.
    pub(crate) fn begin(g: &ck::CudaMatvecCache) -> Option<Instant> {
        begin_with(|| g.dev_sync())
    }

    /// [`begin`] with the backend's own drain.
    pub(crate) fn begin_with<R>(sync: impl FnOnce() -> R) -> Option<Instant> {
        on().then(|| {
            let _ = sync();
            Instant::now()
        })
    }

    /// End an op [`begin`] started (`t`), under `label`.
    pub(crate) fn end(g: &ck::CudaMatvecCache, t: Option<Instant>, label: impl FnOnce() -> String) {
        end_with(|| g.dev_sync(), t, label)
    }

    /// [`end`] with the backend's own drain.
    pub(crate) fn end_with<R>(
        sync: impl FnOnce() -> R,
        t: Option<Instant>,
        label: impl FnOnce() -> String,
    ) {
        let Some(t) = t else {
            return;
        };
        let _ = sync();
        let us = t.elapsed().as_secs_f64() * 1e6;
        let label = label();
        ACC.with(|a| {
            let mut a = a.borrow_mut();
            match a.ops.iter_mut().find(|o| o.0 == label) {
                Some(o) => {
                    o.1 += us;
                    o.2 += 1;
                }
                None => a.ops.push((label, us, 1)),
            }
        });
    }

    /// Start timing a forward of `rows` rows: a prefill first prints the decode steps
    /// accumulated since the last table, so its own table holds its ops alone.
    pub(crate) fn fwd_begin(g: &ck::CudaMatvecCache, tag: &str, rows: usize) -> Option<Instant> {
        fwd_begin_with(|| g.dev_sync(), tag, rows)
    }

    /// [`fwd_begin`] with the backend's own drain.
    pub(crate) fn fwd_begin_with<R>(
        sync: impl FnOnce() -> R,
        tag: &str,
        rows: usize,
    ) -> Option<Instant> {
        if on() && rows > 1 {
            ACC.with(|a| {
                let mut a = a.borrow_mut();
                if a.steps > 0 {
                    print(tag, 1, &mut a);
                }
            });
        }
        begin_with(sync)
    }

    /// A forward of `rows` rows that [`fwd_begin`] started (`t`) is done: print the table
    /// after a prefill, and after every 64th decode step.
    pub(crate) fn finish(g: &ck::CudaMatvecCache, t: Option<Instant>, tag: &str, rows: usize) {
        finish_with(|| g.dev_sync(), t, tag, rows)
    }

    /// [`finish`] with the backend's own drain.
    pub(crate) fn finish_with<R>(
        sync: impl FnOnce() -> R,
        t: Option<Instant>,
        tag: &str,
        rows: usize,
    ) {
        let Some(t) = t else {
            return;
        };
        let _ = sync();
        let us = t.elapsed().as_secs_f64() * 1e6;
        ACC.with(|a| {
            let mut a = a.borrow_mut();
            a.total += us;
            a.steps += 1;
            if rows == 1 && a.steps < 64 {
                return;
            }
            print(tag, rows, &mut a);
        });
    }

    fn print(tag: &str, rows: usize, a: &mut Acc) {
        let covered: f64 = a.ops.iter().map(|o| o.1).sum();
        eprintln!(
            "[{tag} profile] {} forward(s) of {rows} row(s): {:.0} us, {:.0} us outside the ops below",
            a.steps,
            a.total,
            a.total - covered
        );
        let mut ops = std::mem::take(&mut a.ops);
        ops.sort_by(|x, y| y.1.total_cmp(&x.1));
        for (l, us, c) in ops {
            eprintln!(
                "  {us:10.0} us {:5.1}% {c:6}  {l}",
                100.0 * us / a.total.max(1e-9)
            );
        }
        *a = Acc::default();
    }
}

/// A request's K/V on the device: every slot's head-major f16 K then V, `cap` positions
/// a head, in one allocation. A slot's geometry is `(kv heads, head width)`; `(0, 0)` is
/// a slot nothing writes.
pub(crate) struct DevKv {
    pub(crate) buf: Option<ck::DevBuf>,
    pub(crate) cap: usize,
    /// [`kv_layout`]'s slot offsets for `cap`.
    pub(crate) offs: Vec<usize>,
    /// The request's captured decode step.
    pub(crate) graph: StepGraph,
}

/// Byte offsets of each slot's K (its V follows) for `cap` positions, and the total.
fn kv_layout(geo: &[(usize, usize)], cap: usize) -> (Vec<usize>, usize) {
    let mut offs = Vec::with_capacity(geo.len());
    let mut at = 0usize;
    for &(nkv, hd) in geo {
        offs.push(at);
        at += (2 * nkv * cap * hd * 2).div_ceil(256) * 256;
    }
    (offs, at)
}

impl DevKv {
    pub(crate) fn new() -> Self {
        DevKv {
            buf: None,
            cap: 0,
            offs: Vec::new(),
            graph: StepGraph::default(),
        }
    }

    /// Room for positions `< end`, keeping the first `len` of every slot.
    pub(crate) fn reserve(
        &mut self,
        seq: &mut CudaSeq,
        geo: &[(usize, usize)],
        len: usize,
        end: usize,
    ) -> bool {
        if end <= self.cap {
            return true;
        }
        let cap = end.max(self.cap * 2).max(256).next_multiple_of(256);
        let (new_offs, total) = kv_layout(geo, cap);
        let Some(nb) = seq.cache().dev_alloc(total) else {
            return false;
        };
        if let Some(old) = &self.buf {
            let old_offs = &self.offs;
            for (i, &(nkv, hd)) in geo.iter().enumerate() {
                // K's heads, then V's: head h of K at h * cap * hd, V after nkv heads.
                for h in 0..2 * nkv {
                    let row = hd * 2;
                    let (src, dst) = (
                        old_offs[i] + h * self.cap * row,
                        new_offs[i] + h * cap * row,
                    );
                    if len > 0 && !seq.cache().dev_copy(&nb, dst, old, src, len * row) {
                        return false;
                    }
                }
            }
        }
        self.buf = Some(nb);
        self.cap = cap;
        self.offs = new_offs;
        true
    }

    /// Slot `i`'s K and V mirrors (head-major f16, `cap` positions a head).
    pub(crate) fn kv(&self, geo: &[(usize, usize)], i: usize) -> (*mut u16, *mut u16) {
        let buf = self.buf.as_ref().expect("K/V reserved");
        let (nkv, hd) = geo[i];
        let k = self.offs[i];
        (
            buf.at::<u8>(k) as *mut u16,
            buf.at::<u8>(k + nkv * self.cap * hd * 2) as *mut u16,
        )
    }

    /// Byte offset of slot `i`'s head `h` of K (`half` 0) or V (`half` 1) at position `p`.
    pub(crate) fn row_off(
        &self,
        geo: &[(usize, usize)],
        i: usize,
        half: usize,
        h: usize,
        p: usize,
    ) -> usize {
        let (nkv, hd) = geo[i];
        self.offs[i] + ((half * nkv + h) * self.cap + p) * hd * 2
    }
}

/// How [`ck::rows_dequant`] reads rows of `t` `width` values wide, and one row's bytes: the
/// layouts embedding tables come in (an F32 table, or another format, is looked up on the
/// host — the same bytes either way, or a format the kernel lacks).
fn rows_layout(t: &Tensor, width: usize) -> Option<(ck::RowsLayout, usize)> {
    use rustllama_kernels_common::BlockFmt;
    use rustllama_tensor::Dtype;
    let dense = |kind: i32| {
        Some((
            ck::RowsLayout {
                dense: kind,
                fmt: 0,
            },
            width * 2,
        ))
    };
    let blk = |f: BlockFmt, qk: usize, bytes: usize| {
        (width % qk == 0).then(|| {
            let l = ck::RowsLayout {
                dense: -1,
                fmt: f.code(),
            };
            (l, width / qk * bytes)
        })
    };
    match t.dtype {
        Dtype::F16 => dense(1),
        Dtype::Bf16Raw => dense(2),
        Dtype::Q8_0Raw => blk(BlockFmt::Q8_0, 32, 34),
        Dtype::Q4_0Raw => blk(BlockFmt::Q4_0, 32, 18),
        Dtype::Q4_KRaw => blk(BlockFmt::Q4K, 256, 144),
        Dtype::Q5_KRaw => blk(BlockFmt::Q5K, 256, 176),
        Dtype::Q6_KRaw => blk(BlockFmt::Q6K, 256, 210),
        _ => None,
    }
}

/// The rows `ids` of `table` (`[rows][width]`), each value times `scale`, into the device
/// floats at `dst` of `buf`: where the table's layout has a device decode the rows go up
/// RAW — staged at float offset `stage` of `buf`, which holds `stage_floats` and is free
/// until the decode has run (stream order) — and are decoded there; else the host lookup
/// and an f32 upload. Gemma 4 E2B's per-layer table is 8960 wide: a 512-token prompt was
/// 4.6M values dequantized on one host core and 18 MB of f32 uploaded (its Q4_0 rows: 2.6
/// MB). The device decode is the scalar host lookup's arithmetic (the same bits).
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_rows(
    g: &mut ck::CudaMatvecCache,
    buf: &ck::DevBuf,
    dst: Off,
    stage: Off,
    stage_floats: usize,
    table: &Tensor,
    ids: &[i32],
    width: usize,
    scale: Option<f32>,
) -> bool {
    let n = ids.len();
    let rows = if width == 0 {
        0
    } else {
        table.element_count() as usize / width
    };
    let raw = rustllama_tensor::as_bytes(table);
    let dev = rows_layout(table, width).filter(|&(_, rb)| {
        n * rb <= stage_floats * 4
            && raw.len() >= rows * rb
            && ids.iter().all(|&i| i >= 0 && (i as usize) < rows)
    });
    let Some((layout, rb)) = dev else {
        let mut h = vec![0f32; n * width];
        rustllama_kernels_cpu::embed_lookup_tensor(table, ids, &mut h, width);
        if let Some(sc) = scale {
            h.iter_mut().for_each(|x| *x *= sc);
        }
        return g.dev_upload(buf, dst * 4, bytes_of(&h));
    };
    // Gathered straight into the cache's page-locked staging (`dev_upload_with`).
    let gather = |(c, &i): (&mut [u8], &i32)| {
        let o = i as usize * rb;
        c.copy_from_slice(&raw[o..o + rb]);
    };
    let fill = |staged: &mut [u8]| {
        if n >= 64 {
            use rayon::prelude::*;
            staged
                .par_chunks_mut(rb)
                .zip(ids.par_iter())
                .for_each(gather);
        } else {
            staged.chunks_mut(rb).zip(ids.iter()).for_each(gather);
        }
    };
    if !g.dev_upload_with(buf, stage * 4, n * rb, fill) {
        return false;
    }
    // SAFETY: `stage` holds the `n * rb` bytes just uploaded and `dst` `n * width` floats
    // of `buf`, both on the cache's device (the callers size them).
    unsafe {
        ck::rows_dequant(
            g.stream(),
            buf.at::<f32>(stage) as *const std::ffi::c_void,
            layout,
            n,
            width,
            rb,
            scale.unwrap_or(1.0),
            buf.at::<f32>(dst),
        )
    }
    .is_ok()
}

/// Whether a device forward runs its LM head `w` (`v` rows) AFTER its step, through
/// [`head_logits`] — a packed head large enough for the overlapped download — rather than
/// as the step's last launch followed by one download of every logit.
pub(crate) fn head_after_step(w: &Tensor, v: usize) -> bool {
    matches!(accel::cuda_dev_w(w), Some(accel::CudaW::Packed(_))) && ck::head_matvec_d2h_applies(v)
}

/// The LM head of a device forward over its normed last row (`x`, an offset into `buf`)
/// into `logits` (`v` floats), queued after the step: four row-chunk kernels each copied
/// down behind the next (`head_matvec_d2h`), else the head into `buf` at `lo` and one
/// download. A 256K-row head's 1 MB pageable download after the step was ~0.2-0.3 ms of a
/// Gemma 2B token. A `softcap` (Gemma 2's final cap) is applied on the device either way.
#[allow(clippy::too_many_arguments)]
pub(crate) fn head_logits(
    g: &mut ck::CudaMatvecCache,
    w: &Tensor,
    buf: &ck::DevBuf,
    x: Off,
    lo: Off,
    logits: &mut [f32],
    v: usize,
    d: usize,
    softcap: Option<f32>,
) -> bool {
    let t = prof::begin(g);
    let (xp, op) = (buf.at::<f32>(x), buf.at::<f32>(lo));
    let chunked = match accel::cuda_dev_w(w) {
        Some(accel::CudaW::Packed(kind)) => {
            let b = w.storage.as_bytes();
            // SAFETY: xp (d floats) / op (v floats) are rows of the forward's scratch on
            // the cache's stream.
            unsafe {
                g.head_matvec_d2h(
                    kind,
                    b.as_ptr() as usize,
                    b,
                    xp,
                    op,
                    logits,
                    v,
                    d,
                    softcap.unwrap_or(0.0),
                )
            }
        }
        _ => None,
    };
    let ok = match chunked {
        Some(ok) => ok,
        None => {
            accel::cuda_mm(g, w, xp, op, v, d, 1)
                // SAFETY: `op` holds the `v` logits just computed on the cache's stream.
                && softcap.is_none_or(|c| unsafe { ck::softcap_f32(g.stream(), op, v, c) }.is_ok())
                && g.dev_download(buf, lo * 4, bytes_of_mut(&mut logits[..v]))
        }
    };
    prof::end(g, t, || format!("head + logits down {v}x{d}"));
    ok
}

/// A decode step's captured graph: replayed where the key of what it baked still holds,
/// captured on the SECOND step at a key (the first runs eagerly, so every weight is
/// uploaded and every lazily sized scratch exists before a capture), eager where a
/// capture failed. A replay is the same launches, so the same values.
#[derive(Default)]
pub(crate) struct StepGraph {
    graph: Option<(u64, ck::SeqGraph)>,
    /// The key of the last eager step (a second at the same key captures).
    seen: Option<u64>,
    /// A key whose capture failed: stays eager.
    nograph: Option<u64>,
}

impl StepGraph {
    /// The key of a step: the cache's graph epoch (frees, dispatch settings) and the
    /// addresses / sizes the step's launches bake in.
    pub(crate) fn key(g: &ck::CudaMatvecCache, parts: &[usize]) -> u64 {
        let mut h = g.graph_epoch();
        for &v in parts {
            h = (h ^ v as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Run the step `body` (its launches on `g`'s stream) at `key`.
    pub(crate) fn run(
        &mut self,
        g: &mut ck::CudaMatvecCache,
        key: u64,
        body: impl Fn(&mut ck::CudaMatvecCache) -> bool,
    ) -> bool {
        if let Some((k, gr)) = &self.graph {
            if *k == key {
                return g.launch_seq(gr);
            }
        }
        if self.seen == Some(key) && self.nograph != Some(key) {
            match g.capture_seq(&body) {
                Some(gr) => {
                    let ok = g.launch_seq(&gr);
                    self.graph = Some((key, gr));
                    return ok;
                }
                None => self.nograph = Some(key),
            }
        }
        self.seen = Some(key);
        body(g)
    }
}
