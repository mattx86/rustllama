//! Small, byte-budgeted caches for results that are a pure function of their input.
//!
//! An embedding or a reranker score depends only on the model and the token ids, and
//! callers resend the same inputs constantly — RAG re-embeds an unchanged corpus and
//! the same queries, a reranker sees the same (query, document) pairs across pages.
//! Recomputing them is a full encoder forward each; remembering them is a few
//! kilobytes each.
//!
//! The rule for anything cached here: it must not become a space hog. Each cache
//! has a hard byte budget (default 32 MiB per kind, `[server].result_cache_mb`,
//! `0` = off) and evicts least-recently-used entries past it. Entries are exact —
//! the token ids are stored and compared, a hash only finds the bucket — and a
//! cache belongs to ONE loaded model: when a different model shows up (or the old
//! one was dropped) it starts empty.
//!
//! What is deliberately NOT here: weights and K/V (those are shared and mapped, not
//! cached — see `rustllama_tensor::dedup` and zero-copy loading; the cross-request
//! K/V prefix pool has its own byte budget in the engine).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Default byte budget of one result cache.
pub const DEFAULT_RESULT_CACHE_MB: u32 = 32;

static BUDGET_BYTES: AtomicU64 = AtomicU64::new((DEFAULT_RESULT_CACHE_MB as u64) << 20);

/// Set the per-cache byte budget (`[server].result_cache_mb`; `0` disables caching).
/// `RUSTLLAMA_RESULT_CACHE_MB` in the environment wins.
pub fn set_budget_mb(mb: u32) {
    let mb = std::env::var("RUSTLLAMA_RESULT_CACHE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(mb);
    BUDGET_BYTES.store((mb as u64) << 20, Ordering::Relaxed);
}

fn budget_bytes() -> u64 {
    BUDGET_BYTES.load(Ordering::Relaxed)
}

struct Entry<V> {
    tokens: Vec<i32>,
    value: V,
    bytes: u64,
    last_used: u64,
}

struct Inner<M, V> {
    /// The model these results belong to. Weak, so the cache never keeps a model
    /// alive; while it exists the allocation's address cannot be reused, so
    /// `Weak::ptr_eq` is a sound identity check.
    owner: Weak<M>,
    /// Bucketed by a hash of the tokens; the tokens themselves decide a hit.
    map: HashMap<u64, Vec<Entry<V>>>,
    bytes: u64,
    tick: u64,
    hits: u64,
    misses: u64,
}

/// A byte-budgeted LRU from token ids to a result of one model `M`.
pub struct ResultCache<M, V> {
    inner: Mutex<Inner<M, V>>,
    /// Payload bytes of one value (beyond the entry's fixed overhead).
    value_bytes: fn(&V) -> u64,
}

/// Fixed per-entry overhead charged against the budget (struct + bucket slot).
const ENTRY_OVERHEAD: u64 = 64;

fn token_hash(tokens: &[i32]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    tokens.hash(&mut h);
    h.finish()
}

impl<M, V: Clone> ResultCache<M, V> {
    pub fn new(value_bytes: fn(&V) -> u64) -> Self {
        Self {
            inner: Mutex::new(Inner {
                owner: Weak::new(),
                map: HashMap::new(),
                bytes: 0,
                tick: 0,
                hits: 0,
                misses: 0,
            }),
            value_bytes,
        }
    }

    /// Bind the cache to `model`: results of any other model are dropped.
    fn bind(inner: &mut Inner<M, V>, model: &Arc<M>) {
        if !Weak::ptr_eq(&inner.owner, &Arc::downgrade(model)) {
            inner.map.clear();
            inner.bytes = 0;
            inner.owner = Arc::downgrade(model);
        }
    }

    /// The cached result of `model` on `tokens`, if any.
    pub fn get(&self, model: &Arc<M>, tokens: &[i32]) -> Option<V> {
        if budget_bytes() == 0 {
            return None;
        }
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::bind(&mut g, model);
        g.tick += 1;
        let tick = g.tick;
        let hit = g
            .map
            .get_mut(&token_hash(tokens))
            .and_then(|b| b.iter_mut().find(|e| e.tokens == tokens))
            .map(|e| {
                e.last_used = tick;
                e.value.clone()
            });
        if hit.is_some() {
            g.hits += 1;
        } else {
            g.misses += 1;
        }
        hit
    }

    /// Remember `model`'s result on `tokens`, evicting least-recently-used entries
    /// to stay inside the byte budget. A result larger than the whole budget is not
    /// stored.
    pub fn put(&self, model: &Arc<M>, tokens: &[i32], value: &V) {
        let budget = budget_bytes();
        if budget == 0 {
            return;
        }
        let bytes = ENTRY_OVERHEAD + 4 * tokens.len() as u64 + (self.value_bytes)(value);
        if bytes > budget {
            return;
        }
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::bind(&mut g, model);
        g.tick += 1;
        let tick = g.tick;
        let key = token_hash(tokens);
        if let Some(e) = g
            .map
            .get_mut(&key)
            .and_then(|b| b.iter_mut().find(|e| e.tokens == tokens))
        {
            e.last_used = tick; // already cached (a concurrent request computed it too)
            return;
        }
        if g.bytes + bytes > budget {
            // Evict down to 7/8 of the budget in one pass, oldest first, so a full
            // cache does not rescan on every insert.
            let target = (budget - budget / 8).saturating_sub(bytes);
            let mut by_age: Vec<(u64, u64)> = g
                .map
                .values()
                .flat_map(|b| b.iter().map(|e| (e.last_used, e.bytes)))
                .collect();
            by_age.sort_unstable();
            let mut left = g.bytes;
            let mut cutoff = 0u64;
            for (age, b) in by_age {
                if left <= target {
                    break;
                }
                cutoff = age;
                left -= b;
            }
            let mut removed = 0u64;
            g.map.retain(|_, b| {
                b.retain(|e| {
                    let keep = e.last_used > cutoff;
                    if !keep {
                        removed += e.bytes;
                    }
                    keep
                });
                !b.is_empty()
            });
            g.bytes -= removed;
        }
        g.bytes += bytes;
        g.map.entry(key).or_default().push(Entry {
            tokens: tokens.to_vec(),
            value: value.clone(),
            bytes,
            last_used: tick,
        });
    }

    /// `(hits, misses, bytes held)`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn stats(&self) -> (u64, u64, u64) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (g.hits, g.misses, g.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_bytes(v: &Vec<f32>) -> u64 {
        4 * v.len() as u64
    }

    // The budget is process-global; these tests set it, so they run under one lock.
    static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn hit_is_exact_and_per_model() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        BUDGET_BYTES.store(1 << 20, Ordering::Relaxed);
        let cache: ResultCache<String, Vec<f32>> = ResultCache::new(vec_bytes);
        let a = Arc::new("model a".to_string());
        assert!(cache.get(&a, &[1, 2, 3]).is_none());
        cache.put(&a, &[1, 2, 3], &vec![0.5; 8]);
        assert_eq!(cache.get(&a, &[1, 2, 3]), Some(vec![0.5; 8]));
        assert!(cache.get(&a, &[1, 2, 4]).is_none(), "different tokens");
        assert!(cache.get(&a, &[1, 2]).is_none(), "a prefix is not a hit");
        // Another model: nothing carries over, and model a's entries are gone.
        let b = Arc::new("model b".to_string());
        assert!(cache.get(&b, &[1, 2, 3]).is_none());
        assert!(cache.get(&a, &[1, 2, 3]).is_none());
    }

    #[test]
    fn stays_inside_the_byte_budget_and_keeps_recent_entries() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let budget = 64 << 10;
        BUDGET_BYTES.store(budget, Ordering::Relaxed);
        let cache: ResultCache<String, Vec<f32>> = ResultCache::new(vec_bytes);
        let m = Arc::new("m".to_string());
        // Each entry: 64 + 4*4 + 4*256 = 1104 bytes; 400 of them is ~6.7x the budget.
        for i in 0..400i32 {
            cache.put(&m, &[i, i, i, i], &vec![i as f32; 256]);
            let (_, _, bytes) = cache.stats();
            assert!(bytes <= budget, "over budget at {i}: {bytes}");
        }
        assert_eq!(
            cache.get(&m, &[399; 4]),
            Some(vec![399.0; 256]),
            "newest kept"
        );
        assert!(cache.get(&m, &[0; 4]).is_none(), "oldest evicted");
        // A value larger than the whole budget is not stored.
        cache.put(&m, &[7, 7], &vec![1.0; 100_000]);
        assert!(cache.get(&m, &[7, 7]).is_none());
    }

    #[test]
    fn zero_budget_disables() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        BUDGET_BYTES.store(0, Ordering::Relaxed);
        let cache: ResultCache<String, Vec<f32>> = ResultCache::new(vec_bytes);
        let m = Arc::new("m".to_string());
        cache.put(&m, &[1], &vec![1.0]);
        assert!(cache.get(&m, &[1]).is_none());
        BUDGET_BYTES.store((DEFAULT_RESULT_CACHE_MB as u64) << 20, Ordering::Relaxed);
    }
}
