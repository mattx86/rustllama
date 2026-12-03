//! Process-wide de-duplication of loaded tensor bytes.
//!
//! Two tensors with identical bytes — the same model loaded under two names, a
//! fine-tune that left a tensor untouched, tied input/output embeddings stored
//! twice, an adapter-merged variant next to its base — are loaded ONCE: the second
//! load gets an `Arc` clone of the first's allocation instead of its own copy.
//!
//! That halves more than host RAM. The GPU weight caches key a device buffer on the
//! host address of the bytes it was uploaded from, so a shared host allocation is
//! also ONE device buffer: two copies of a 2.5 GB model resident in one server cost
//! 2.5 GB of VRAM, not 5.
//!
//! The granularity is the whole tensor on purpose. Inside a quantized tensor there
//! is nothing to share (a Q4_K model measures ~7.9 bits of entropy per byte, 0.04%
//! duplicate 4 KB blocks, 3% under zstd), and an indexed layout would cost the
//! kernels their fixed stride.
//!
//! Matching is EXACT: a cheap signature (length, dtype/shape tag, sampled content)
//! finds candidates and a full byte comparison against the live candidate decides.
//! Sharing is sound because tensor storage is immutable after load — code that
//! changes a weight (LoRA merge, device promotion) installs new storage, it never
//! writes through the shared `Arc`. Entries are weak: the table never keeps a
//! tensor alive, and a dropped tensor is never handed out again.
//!
//! `RUSTLLAMA_TENSOR_DEDUP=0` turns it off (every tensor gets its own copy).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Tensors smaller than this get their own copy: a table entry and a lock round
/// trip are not worth a few kilobytes (norm vectors, biases).
const MIN_BYTES: usize = 64 << 10;
/// Content is hashed in full up to this size; larger tensors are sampled.
const FULL_HASH_MAX: usize = 256 << 10;
/// Sampling: this many evenly spaced windows of `WINDOW` bytes (plus the tail).
const WINDOWS: usize = 64;
const WINDOW: usize = 4 << 10;
/// Sweep dead entries out of the table when it grows past this many keys.
const SWEEP_AT: usize = 8192;

type Table = HashMap<(u64, usize), Vec<Weak<[u8]>>>;

static TABLE: OnceLock<Mutex<Table>> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static BYTES_SHARED: AtomicU64 = AtomicU64::new(0);

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_TENSOR_DEDUP").map_or(true, |v| v != "0"))
}

/// Candidate-finding signature: `tag`, the length, and the content (all of it for a
/// small tensor, evenly spaced windows + the tail for a large one). Never decides a
/// match on its own — see [`intern_bytes`].
fn signature(tag: u64, bytes: &[u8]) -> u64 {
    // `DefaultHasher::new()` is SipHash with fixed keys: stable within a process,
    // which is all a process-local table needs.
    let mut h = std::collections::hash_map::DefaultHasher::new();
    tag.hash(&mut h);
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

/// A tag for [`intern_bytes`] from anything hashable that describes how the bytes
/// are interpreted (dtype, shape). Tensors only share storage under the same tag.
pub fn dedup_tag<T: Hash>(desc: &T) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    desc.hash(&mut h);
    h.finish()
}

/// Turn freshly loaded tensor bytes into shared storage: if a live tensor with the
/// same `tag` and byte-for-byte the same content exists, return a clone of ITS
/// allocation (and drop `bytes`); otherwise move `bytes` into a new allocation and
/// remember it. Small tensors and `RUSTLLAMA_TENSOR_DEDUP=0` bypass the table.
pub fn intern_bytes(tag: u64, bytes: Vec<u8>) -> Arc<[u8]> {
    if bytes.len() < MIN_BYTES || !enabled() {
        return bytes.into();
    }
    let key = (signature(tag, &bytes), bytes.len());
    let table = TABLE.get_or_init(|| Mutex::new(HashMap::new()));
    // Live candidates for this signature, collected under the lock; the full
    // comparison (hundreds of megabytes for a big tensor) runs outside it.
    let candidates: Vec<Arc<[u8]>> = {
        let t = table.lock().unwrap_or_else(|e| e.into_inner());
        t.get(&key)
            .map(|v| v.iter().filter_map(Weak::upgrade).collect())
            .unwrap_or_default()
    };
    for c in candidates {
        if *c == *bytes {
            HITS.fetch_add(1, Ordering::Relaxed);
            BYTES_SHARED.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            return c;
        }
    }
    let arc: Arc<[u8]> = bytes.into();
    let mut t = table.lock().unwrap_or_else(|e| e.into_inner());
    if t.len() >= SWEEP_AT {
        t.retain(|_, v| {
            v.retain(|w| w.strong_count() > 0);
            !v.is_empty()
        });
    }
    let slot = t.entry(key).or_default();
    slot.retain(|w| w.strong_count() > 0);
    slot.push(Arc::downgrade(&arc));
    arc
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

    #[test]
    fn identical_tensors_share_one_allocation() {
        let a = intern_bytes(1, blob(1, 1 << 20));
        let b = intern_bytes(1, blob(1, 1 << 20));
        assert!(Arc::ptr_eq(&a, &b), "same tag + same bytes must share");
        assert_eq!(a.as_ptr(), b.as_ptr());
    }

    #[test]
    fn different_content_or_tag_does_not_share() {
        let a = intern_bytes(2, blob(2, 1 << 20));
        let b = intern_bytes(2, blob(3, 1 << 20));
        assert!(!Arc::ptr_eq(&a, &b), "different bytes must not share");
        let c = intern_bytes(99, blob(2, 1 << 20));
        assert!(!Arc::ptr_eq(&a, &c), "different tag must not share");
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
        assert_eq!(signature(7, &base), signature(7, &other));
        let a = intern_bytes(7, base);
        let b = intern_bytes(7, other);
        assert!(!Arc::ptr_eq(&a, &b));
        assert_ne!(a[hole], b[hole]);
    }

    #[test]
    fn small_tensors_are_not_shared() {
        let a = intern_bytes(5, blob(5, MIN_BYTES - 1));
        let b = intern_bytes(5, blob(5, MIN_BYTES - 1));
        assert!(!Arc::ptr_eq(&a, &b));
    }

    #[test]
    fn a_dropped_tensor_is_not_handed_out_again() {
        let a = intern_bytes(6, blob(6, 1 << 20));
        let weak = Arc::downgrade(&a);
        drop(a);
        assert!(weak.upgrade().is_none(), "the table must not keep it alive");
        // A fresh identical load gets a fresh, valid allocation.
        let b = intern_bytes(6, blob(6, 1 << 20));
        assert_eq!(&b[..16], &blob(6, 16)[..]);
        let c = intern_bytes(6, blob(6, 1 << 20));
        assert!(Arc::ptr_eq(&b, &c));
    }

    #[test]
    fn stats_count_shared_bytes() {
        let (h0, b0) = dedup_stats();
        let _a = intern_bytes(8, blob(8, 1 << 20));
        let _b = intern_bytes(8, blob(8, 1 << 20));
        let (h1, b1) = dedup_stats();
        // Other tests run concurrently and may add their own hits.
        assert!(h1 > h0);
        assert!(b1 >= b0 + (1 << 20));
    }
}
