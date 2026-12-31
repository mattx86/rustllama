// Expert caching for GGUF-loaded MoE models.
//
// This caches frequently-used experts in RAM to avoid repeated CPU matvec operations.
// Unlike the .strata-based ExpertCache, this works with pre-loaded GGUF tensors and
// tracks routing patterns to keep hot experts resident.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use rustllama_tensor::Tensor;

/// Cached expert: gate/up/down tensors for one (layer, expert_idx) pair
struct CachedExpert {
    gate: Tensor,
    up: Option<Tensor>,
    down: Tensor,
    last_access: u64, // LRU timestamp
}

/// Expert cache for GGUF-loaded models with routing pattern tracking
pub struct GgufExpertCache {
    // Cache storage: (layer, expert_idx) -> CachedExpert
    cache: Mutex<HashMap<(usize, usize), CachedExpert>>,
    
    // Routing frequency tracking: (layer, expert_idx) -> count
    routing_counts: Mutex<HashMap<(usize, usize), u64>>,
    
    // LRU counter
    access_counter: Mutex<u64>,
    
    // Cache budget in bytes (approximate)
    max_cache_bytes: usize,
    current_cache_bytes: Mutex<usize>,
    
    // Model dimensions for size estimation
    d: usize,
    d_ff: usize,
}

impl GgufExpertCache {
    /// Create a new cache with given budget and dimensions
    pub fn new(d: usize, d_ff: usize, max_cache_bytes: usize) -> Self {
        Self {
            cache: Mutex::new(HashMap::new()),
            routing_counts: Mutex::new(HashMap::new()),
            access_counter: Mutex::new(0),
            max_cache_bytes,
            current_cache_bytes: Mutex::new(0),
            d,
            d_ff,
        }
    }
    
    /// Record that expert (layer, expert_idx) was routed
    pub fn record_routing(&self, layer: usize, expert_idx: usize) {
        let mut counts = self.routing_counts.lock().unwrap();
        *counts.entry((layer, expert_idx)).or_insert(0) += 1;
    }
    
    /// Get expert tensors, caching if not already present
    pub fn get_or_cache(
        &self,
        layer: usize,
        expert_idx: usize,
        gate: &Tensor,
        up: Option<&Tensor>,
        down: &Tensor,
    ) -> (Tensor, Option<Tensor>, Tensor) {
        // Check if already cached
        {
            let mut cache = self.cache.lock().unwrap();
            if let Some(entry) = cache.get_mut(&(layer, expert_idx)) {
                // Update LRU timestamp
                let mut counter = self.access_counter.lock().unwrap();
                *counter += 1;
                entry.last_access = *counter;
                
                return (
                    entry.gate.clone(),
                    entry.up.clone(),
                    entry.down.clone(),
                );
            }
        }
        
        // Not cached: cache it and return clones
        let gate_clone = gate.clone();
        let up_clone = up.cloned();
        let down_clone = down.clone();
        
        // Estimate size (rough approximation)
        let expert_bytes = Self::estimate_tensor_bytes(gate)
            + up.as_ref().map_or(0, |u| Self::estimate_tensor_bytes(u))
            + Self::estimate_tensor_bytes(down);
        
        // Check if we need to evict (do NOT hold current_cache_bytes across
        // evict_lru — it re-locks that same Mutex, and std::sync::Mutex is not
        // reentrant, so holding it here self-deadlocks the thread).
        {
            let needs_evict = {
                let current = self.current_cache_bytes.lock().unwrap();
                *current + expert_bytes > self.max_cache_bytes
            };
            if needs_evict {
                self.evict_lru(expert_bytes);
            }
            let mut current = self.current_cache_bytes.lock().unwrap();
            *current += expert_bytes;
        }
        
        // Insert into cache
        {
            let mut cache = self.cache.lock().unwrap();
            let mut counter = self.access_counter.lock().unwrap();
            *counter += 1;
            
            cache.insert(
                (layer, expert_idx),
                CachedExpert {
                    gate: gate_clone.clone(),
                    up: up_clone.clone(),
                    down: down_clone.clone(),
                    last_access: *counter,
                },
            );
        }
        
        (gate_clone, up_clone, down_clone)
    }
    
    /// Evict least recently used experts to make room
    fn evict_lru(&self, needed_bytes: usize) {
        let mut cache = self.cache.lock().unwrap();
        let mut current = self.current_cache_bytes.lock().unwrap();
        
        // Sort by last_access and evict oldest until we have enough space
        let mut entries: Vec<_> = cache.iter().map(|(k, v)| (*k, v.last_access)).collect();
        entries.sort_by_key(|(_, ts)| *ts);
        
        for (key, _) in entries {
            if *current <= self.max_cache_bytes.saturating_sub(needed_bytes) {
                break;
            }
            
            if let Some(entry) = cache.remove(&key) {
                let freed = Self::estimate_tensor_bytes(&entry.gate)
                    + entry.up.as_ref().map_or(0, |u| Self::estimate_tensor_bytes(u))
                    + Self::estimate_tensor_bytes(&entry.down);
                *current -= freed;
            }
        }
    }
    
    /// Estimate tensor size in bytes (rough approximation for cache budgeting)
    fn estimate_tensor_bytes(t: &Tensor) -> usize {
        // Assume f32 storage as approximation
        (t.element_count() as usize) * std::mem::size_of::<f32>()
    }
    
    /// Get statistics about cache usage
    pub fn stats(&self) -> (usize, usize, usize) {
        let cache = self.cache.lock().unwrap();
        let current = self.current_cache_bytes.lock().unwrap();
        
        (cache.len(), *current, self.max_cache_bytes)
    }
    
    /// Get the hottest experts based on routing counts
    pub fn hot_experts(&self, top_n: usize) -> Vec<(usize, usize, u64)> {
        let counts = self.routing_counts.lock().unwrap();
        let mut sorted: Vec<_> = counts.iter().map(|(k, v)| (k.0, k.1, *v)).collect();
        sorted.sort_by(|a, b| b.2.cmp(&a.2));
        sorted.into_iter().take(top_n).collect()
    }
}