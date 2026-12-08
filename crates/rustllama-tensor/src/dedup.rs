//! Process-wide de-duplication of loaded tensor bytes.
//!
//! Two tensors with identical bytes — the same model loaded under two names, a
//! fine-tune that left a tensor untouched, tied input/output embeddings stored
//! twice, an adapter-merged variant next to its base — are loaded ONCE: the second
//! load gets a clone of the first's [`Storage`] instead of its own.
//!
//! That halves more than host RAM. The GPU weight caches key a device buffer on the
//! host address of the bytes it was uploaded from, so shared host storage is also
//! ONE device buffer: two copies of a 2.5 GB model resident in one server cost
//! 2.5 GB of VRAM, not 5.
//!
//! It covers both ways a tensor reaches host memory, and matches across them: owned
//! heap copies ([`Storage::CpuOwned`], [`intern_owned`]) and zero-copy borrows from a
//! memory-mapped model file ([`Storage::MmapBorrowed`], [`intern_storage`]). A mapped
//! tensor that matches a live one simply points at the live one's bytes; its own
//! file pages are then never touched.
//!
//! The granularity is the whole tensor on purpose. Inside a quantized tensor there
//! is nothing to share (a Q4_K model measures ~7.9 bits of entropy per byte, 0.005%
//! duplicate 4 KB pages, 3% under zstd), and an indexed layout would cost the
//! kernels their fixed stride.
//!
//! Matching is EXACT: a cheap signature (length, dtype/shape tag, sampled content)
//! finds candidates and a full byte comparison against the live candidate decides.
//! Sharing is sound because tensor storage is immutable after load — code that
//! changes a weight (LoRA merge, device promotion) installs new storage, it never
//! writes through shared storage. Entries are weak: the table never keeps a tensor
//! (or a file mapping) alive, and a dropped tensor is never handed out again. But a
//! weak entry of OWNED storage keeps its MEMORY: an `Arc<[u8]>`'s bytes sit inside the
//! Arc's own allocation, which is freed only once the weak count is zero too. So dead
//! entries are swept — every [`SWEEP_EVERY`] registrations, past [`SWEEP_AT`] keys, and
//! by [`dedup_sweep`] after a model load or unload. (Llama-3.2-3B's q / k projections,
//! loaded owned and dropped once reordered for RoPE, held ~190 MiB this way.)
//!
//! `RUSTLLAMA_TENSOR_DEDUP=0` turns it off (every tensor gets its own storage).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::Storage;

/// Tensors smaller than this keep their own storage: a table entry and a lock round
/// trip are not worth a few kilobytes (norm vectors, biases).
const MIN_BYTES: usize = 64 << 10;
/// Content is hashed in full up to this size; larger tensors are sampled.
const FULL_HASH_MAX: usize = 256 << 10;
/// Sampling: this many evenly spaced windows of `WINDOW` bytes (plus the tail).
const WINDOWS: usize = 64;
const WINDOW: usize = 4 << 10;
/// Sweep dead entries out of the table when it grows past this many keys...
const SWEEP_AT: usize = 8192;
/// ...and after this many registrations: a dead owned entry pins its allocation, so
/// the sweep cannot wait for the table to grow (one load registers a few hundred).
const SWEEP_EVERY: usize = 64;

/// A weak handle on registered storage (never keeps it alive).
enum Live {
    Owned(Weak<[u8]>),
    Mapped {
        backing: Weak<dyn AsRef<[u8]> + Send + Sync>,
        offset: usize,
        len: usize,
    },
}

impl Live {
    fn of(s: &Storage) -> Option<Self> {
        match s {
            Storage::CpuOwned(a) => Some(Self::Owned(Arc::downgrade(a))),
            Storage::MmapBorrowed {
                backing,
                offset,
                len,
            } => Some(Self::Mapped {
                backing: Arc::downgrade(backing),
                offset: *offset,
                len: *len,
            }),
            // Views into a parent buffer and device allocations are not registered.
            _ => None,
        }
    }
    fn upgrade(&self) -> Option<Storage> {
        match self {
            Self::Owned(w) => w.upgrade().map(Storage::CpuOwned),
            Self::Mapped {
                backing,
                offset,
                len,
            } => backing.upgrade().map(|backing| Storage::MmapBorrowed {
                backing,
                offset: *offset,
                len: *len,
            }),
        }
    }
    fn alive(&self) -> bool {
        match self {
            Self::Owned(w) => w.strong_count() > 0,
            Self::Mapped { backing, .. } => backing.strong_count() > 0,
        }
    }
}

/// (content signature, length). The dtype/shape tag is kept WITH each entry rather
/// than hashed into the key, so [`dedup_probe`] can ask "is this content resident?"
/// from the raw file bytes alone, before a loader has decided how to interpret them.
type Key = (u64, usize);
type Table = HashMap<Key, Vec<(u64, Live)>>;

static TABLE: OnceLock<Mutex<Table>> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static SINCE_SWEEP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static BYTES_SHARED: AtomicU64 = AtomicU64::new(0);

fn table() -> &'static Mutex<Table> {
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_TENSOR_DEDUP").map_or(true, |v| v != "0"))
}

/// Candidate-finding signature: the length and the content (all of it for a small
/// tensor, evenly spaced windows + the tail for a large one). Never decides a match
/// on its own — see [`find`].
fn signature(bytes: &[u8]) -> u64 {
    // `DefaultHasher::new()` is SipHash with fixed keys: stable within a process,
    // which is all a process-local table needs.
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.len().hash(&mut h);
    if bytes.len() <= FULL_HASH_MAX {
        h.write(bytes);
    } else {
        let stride = (bytes.len() - WINDOW) / (WINDOWS - 1);
        for i in 0..WINDOWS {
            let at = i * stride;
            h.write(&bytes[at..at + WINDOW]);
        }
        h.write(&bytes[bytes.len() - WINDOW..]);
    }
    h.finish()
}

/// A tag for the interning calls from anything hashable that describes how the bytes
/// are interpreted (dtype, shape). Tensors only share storage under the same tag.
pub fn dedup_tag<T: Hash>(desc: &T) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    desc.hash(&mut h);
    h.finish()
}

/// Live storage holding exactly `bytes` under `tag`, if any; else the key to
/// register new storage under.
fn find(tag: u64, bytes: &[u8]) -> Result<Storage, Key> {
    let key = (signature(bytes), bytes.len());
    // Live candidates for this signature and tag, collected under the lock; the full
    // comparison (hundreds of megabytes for a big tensor) runs outside it.
    let candidates: Vec<Storage> = {
        let t = table().lock().unwrap_or_else(|e| e.into_inner());
        t.get(&key)
            .map(|v| {
                v.iter()
                    .filter(|(t2, _)| *t2 == tag)
                    .filter_map(|(_, l)| l.upgrade())
                    .collect()
            })
            .unwrap_or_default()
    };
    for c in candidates {
        if c.as_bytes() == bytes {
            HITS.fetch_add(1, Ordering::Relaxed);
            BYTES_SHARED.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            return Ok(c);
        }
    }
    Err(key)
}

fn register(key: Key, tag: u64, s: &Storage) {
    let Some(live) = Live::of(s) else {
        return;
    };
    let mut t = table().lock().unwrap_or_else(|e| e.into_inner());
    if t.len() >= SWEEP_AT || SINCE_SWEEP.fetch_add(1, Ordering::Relaxed) + 1 >= SWEEP_EVERY {
        sweep(&mut t);
    }
    let slot = t.entry(key).or_default();
    slot.retain(|(_, l)| l.alive());
    slot.push((tag, live));
}

fn sweep(t: &mut Table) {
    SINCE_SWEEP.store(0, Ordering::Relaxed);
    t.retain(|_, v| {
        v.retain(|(_, l)| l.alive());
        !v.is_empty()
    });
}

/// Drop the table's entries for storage that is no longer alive, releasing the memory
/// a dead OWNED entry's weak handle still pins (see the module doc). Call after a load
/// (which may drop intermediate copies) and after a model is dropped.
pub fn dedup_sweep() {
    let mut t = table().lock().unwrap_or_else(|e| e.into_inner());
    sweep(&mut t);
}

/// Whether content identical to `bytes` is (very probably) resident right now, under
/// any tag: a live table entry with the same length and sampled-content signature.
/// An ESTIMATE for sizing code that runs before a load — it does no full comparison
/// and touches only the sampled windows of `bytes` — never a sharing decision.
pub fn dedup_probe(bytes: &[u8]) -> bool {
    if bytes.len() < MIN_BYTES || !enabled() {
        return false;
    }
    let key = (signature(bytes), bytes.len());
    let t = table().lock().unwrap_or_else(|e| e.into_inner());
    t.get(&key)
        .is_some_and(|v| v.iter().any(|(_, l)| l.alive()))
}

/// Storage for freshly loaded OWNED tensor bytes: a clone of live storage with the
/// same `tag` and byte-for-byte the same content if there is one (and `bytes` is
/// dropped), else `bytes` moved into a new allocation that later loads can share.
/// Small tensors and `RUSTLLAMA_TENSOR_DEDUP=0` bypass the table.
pub fn intern_owned(tag: u64, bytes: Vec<u8>) -> Storage {
    intern_copy(tag, &bytes)
}

/// [`intern_owned`] from borrowed bytes: shares live storage with identical content
/// if there is one (nothing copied), else copies `src` into owned memory on 2 MiB
/// pages ([`crate::huge`]) and registers it. A `Vec` turned into an `Arc<[u8]>` is
/// copied anyway (the `Arc` keeps its counts in front of the bytes), so this is the
/// one copy either way.
pub fn intern_copy(tag: u64, src: &[u8]) -> Storage {
    if src.len() < MIN_BYTES || !enabled() {
        return Storage::CpuOwned(crate::huge::copy(src));
    }
    match find(tag, src) {
        Ok(shared) => shared,
        Err(key) => {
            let s = Storage::CpuOwned(crate::huge::copy(src));
            register(key, tag, &s);
            s
        }
    }
}

/// The same for storage that already exists without a copy — a zero-copy borrow
/// from a mapped model file: returns live storage with identical content if there
/// is one (the borrow is dropped, its pages never touched again), else `s` itself,
/// registered so later loads can share it.
pub fn intern_storage(tag: u64, s: Storage) -> Storage {
    if s.len_bytes() < MIN_BYTES || !enabled() {
        return s;
    }
    match find(tag, s.as_bytes()) {
        Ok(shared) => shared,
        Err(key) => {
            register(key, tag, &s);
            s
        }
    }
}

/// Bytes of distinct tensor content resident right now (live table entries): what
/// the loaded models' weights add up to with shared tensors counted once. For sizing
/// code — e.g. how much device memory the already-loaded models will want.
pub fn dedup_live_bytes() -> u64 {
    let t = table().lock().unwrap_or_else(|e| e.into_inner());
    t.iter()
        .map(|((_, len), v)| v.iter().filter(|(_, l)| l.alive()).count() as u64 * *len as u64)
        .sum()
}

/// `(tensors shared, bytes not loaded a second time)` since process start. A load
/// path snapshots this before and after to report what a model shared.
pub fn dedup_stats() -> (u64, u64) {
    (
        HITS.load(Ordering::Relaxed),
        BYTES_SHARED.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob(seed: u8, len: usize) -> Vec<u8> {
        // Deterministic, non-repeating-enough content (LCG bytes).
        let mut x = 0x9E37_79B9u32 ^ seed as u32;
        (0..len)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 24) as u8
            })
            .collect()
    }

    fn same(a: &Storage, b: &Storage) -> bool {
        a.as_bytes().as_ptr() == b.as_bytes().as_ptr()
    }

    /// A stand-in for a mapped model file: `pad` bytes of header, then the tensor.
    fn mapped(pad: usize, body: Vec<u8>) -> (Arc<dyn AsRef<[u8]> + Send + Sync>, Storage) {
        let len = body.len();
        let mut file = vec![0xA5u8; pad];
        file.extend_from_slice(&body);
        let backing: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(file);
        let s = Storage::MmapBorrowed {
            backing: backing.clone(),
            offset: pad,
            len,
        };
        (backing, s)
    }

    #[test]
    fn identical_tensors_share_one_allocation() {
        let a = intern_owned(1, blob(1, 1 << 20));
        let b = intern_owned(1, blob(1, 1 << 20));
        assert!(same(&a, &b), "same tag + same bytes must share");
    }

    #[test]
    fn different_content_or_tag_does_not_share() {
        let a = intern_owned(2, blob(2, 1 << 20));
        let b = intern_owned(2, blob(3, 1 << 20));
        assert!(!same(&a, &b), "different bytes must not share");
        let c = intern_owned(99, blob(2, 1 << 20));
        assert!(!same(&a, &c), "different tag must not share");
    }

    #[test]
    fn a_difference_outside_the_sampled_windows_is_caught() {
        // Larger than FULL_HASH_MAX, so the signature only samples it: flip one byte
        // between two windows. Same signature, different bytes -> must NOT share.
        let len = 4 << 20;
        let base = blob(4, len);
        let stride = (len - WINDOW) / (WINDOWS - 1);
        let mut other = base.clone();
        let hole = WINDOW + (stride - WINDOW) / 2; // between window 0 and window 1
        assert!(stride > WINDOW && hole < stride);
        other[hole] ^= 0xFF;
        assert_eq!(signature(&base), signature(&other));
        let a = intern_owned(7, base);
        let b = intern_owned(7, other);
        assert!(!same(&a, &b));
        assert_ne!(a.as_bytes()[hole], b.as_bytes()[hole]);
    }

    #[test]
    fn small_tensors_are_not_shared() {
        let a = intern_owned(5, blob(5, MIN_BYTES - 1));
        let b = intern_owned(5, blob(5, MIN_BYTES - 1));
        assert!(!same(&a, &b));
    }

    #[test]
    fn a_dropped_tensor_is_not_handed_out_again() {
        let a = intern_owned(6, blob(6, 1 << 20));
        let Storage::CpuOwned(arc) = &a else {
            panic!("owned load must be CpuOwned");
        };
        let weak = Arc::downgrade(arc);
        drop(a);
        assert!(weak.upgrade().is_none(), "the table must not keep it alive");
        // A fresh identical load gets fresh, valid storage.
        let b = intern_owned(6, blob(6, 1 << 20));
        assert_eq!(&b.as_bytes()[..16], &blob(6, 16)[..]);
        let c = intern_owned(6, blob(6, 1 << 20));
        assert!(same(&b, &c));
    }

    #[test]
    fn mapped_tensors_share_across_files_and_with_owned() {
        // Two "files" with the same tensor at different offsets.
        let (_f1, m1) = mapped(4096, blob(10, 1 << 20));
        let (_f2, m2) = mapped(8192, blob(10, 1 << 20));
        let a = intern_storage(10, m1);
        let b = intern_storage(10, m2);
        assert!(
            same(&a, &b),
            "the second file's tensor points at the first's bytes"
        );
        assert!(matches!(b, Storage::MmapBorrowed { offset: 4096, .. }));
        // An owned load of the same bytes shares the mapped storage too.
        let c = intern_owned(10, blob(10, 1 << 20));
        assert!(same(&a, &c));
        // And the other way round: mapped after owned.
        let d = intern_owned(11, blob(11, 1 << 20));
        let (_f3, m3) = mapped(64, blob(11, 1 << 20));
        let e = intern_storage(11, m3);
        assert!(same(&d, &e));
        assert!(matches!(e, Storage::CpuOwned(_)));
    }

    #[test]
    fn a_dropped_mapping_is_not_handed_out_again() {
        let (file, m) = mapped(128, blob(12, 1 << 20));
        let a = intern_storage(12, m);
        let weak = Arc::downgrade(&file);
        drop(a);
        drop(file);
        assert!(
            weak.upgrade().is_none(),
            "the table must not keep the mapping alive"
        );
        let b = intern_owned(12, blob(12, 1 << 20));
        assert!(
            matches!(b, Storage::CpuOwned(_)),
            "nothing live to share with"
        );
        assert_eq!(&b.as_bytes()[..16], &blob(12, 16)[..]);
    }

    #[test]
    fn probe_sees_resident_content_under_any_tag_and_forgets_dropped() {
        assert!(!dedup_probe(&blob(13, 1 << 20)), "nothing resident yet");
        let a = intern_owned(13, blob(13, 1 << 20));
        assert!(dedup_probe(&blob(13, 1 << 20)));
        assert!(!dedup_probe(&blob(14, 1 << 20)));
        assert!(
            !dedup_probe(&blob(13, MIN_BYTES - 1)),
            "small tensors never share"
        );
        drop(a);
        assert!(
            !dedup_probe(&blob(13, 1 << 20)),
            "dropped content is not resident"
        );
    }

    #[test]
    fn live_bytes_counts_resident_content() {
        // Other tests add and drop entries concurrently, so only a lower bound holds.
        let _a = intern_owned(15, blob(15, 3 << 20));
        let _b = intern_owned(15, blob(15, 3 << 20)); // shared: counted once
        assert!(dedup_live_bytes() >= 3 << 20);
    }

    #[test]
    fn stats_count_shared_bytes() {
        let (h0, b0) = dedup_stats();
        let _a = intern_owned(8, blob(8, 1 << 20));
        let _b = intern_owned(8, blob(8, 1 << 20));
        let (h1, b1) = dedup_stats();
        // Other tests run concurrently and may add their own hits.
        assert!(h1 > h0);
        assert!(b1 >= b0 + (1 << 20));
    }
}
