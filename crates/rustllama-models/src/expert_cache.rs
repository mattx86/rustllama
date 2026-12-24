// Dynamic expert cache with on-demand decoding from .strata file.
//
// Architecture:
// - mmap the .strata file at startup (no copy, OS page cache handles it)
// - Load top-K hottest experts into Q8_0 RAM cache based on routing frequency profile
// - On inference: if expert is in cache, use cached tensor; else decode on-demand
// - LRU eviction when cache exceeds budget
//
// This mirrors Strata's approach but without custom GPU kernels.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use rayon::prelude::*;
use rustllama_strata::StrataFileReader;
use rustllama_tensor::{Dtype, Tensor, Device, Storage, DimOrder, contiguous_strides};
use rustllama_gguf::encode::encode_q8_0;

/// Q8_0 block geometry
const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

/// Expert cache entry: decoded Q8_0 weights for one expert
struct CachedExpert {
    gate: Tensor,
    up: Option<Tensor>,
    down: Tensor,
    last_access: u64, // for LRU
}

/// Dynamic expert cache with on-demand decoding
pub struct ExpertCache {
    reader: Arc<StrataFileReader>,
    d: usize,
    d_ff: usize,
    n_experts: usize,
    
    // Cache storage: (layer, expert) -> CachedExpert
    cache: Mutex<HashMap<(usize, usize), CachedExpert>>,
    
    // Routing frequency tracking: (layer, expert) -> count
    routing_counts: Mutex<HashMap<(usize, usize), u64>>,
    
    // LRU counter
    access_counter: Mutex<u64>,
    
    // Cache budget in bytes
    max_cache_bytes: usize,
    current_cache_bytes: Mutex<usize>,
    
    // Pre-loaded hot experts (loaded at startup based on profile)
    preloaded: HashSet<(usize, usize)>,
}

impl ExpertCache {
    /// Open cache with .strata file and dimension info
    pub fn open(
        strata_path: &str,
        d: usize,
        d_ff: usize,
        n_experts: usize,
        max_cache_bytes: usize,
    ) -> Result<Self, String> {
        let reader = StrataFileReader::open(std::path::Path::new(strata_path))
            .map_err(|e| format!("Failed to open .strata: {}", e))?;
        
        Ok(Self {
            reader: Arc::new(reader),
            d,
            d_ff,
            n_experts,
            cache: Mutex::new(HashMap::new()),
            routing_counts: Mutex::new(HashMap::new()),
            access_counter: Mutex::new(0),
            max_cache_bytes,
            current_cache_bytes: Mutex::new(0),
            preloaded: HashSet::new(),
        })
    }
    
    /// Record that expert (layer, expert_idx) was routed
    pub fn record_routing(&self, layer: usize, expert_idx: usize) {
        let mut counts = self.routing_counts.lock().unwrap();
        *counts.entry((layer, expert_idx)).or_insert(0) += 1;
    }
    
    /// Get expert tensors, decoding on-demand if not cached
    pub fn get_expert(&self, layer: usize, expert_idx: usize) -> Result<(Tensor, Option<Tensor>, Tensor), String> {
        // Only log if RUSTLLAMA_STRATA_DEBUG is set (avoid flooding logs during generation)
        if std::env::var("RUSTLLAMA_STRATA_DEBUG").is_ok() {
            eprintln!("expert_cache::get_expert(layer={}, expert={})", layer, expert_idx);
        }
        
        // Check if already cached
        {
            let mut cache = self.cache.lock().unwrap();
            if let Some(entry) = cache.get_mut(&(layer, expert_idx)) {
                // Update LRU timestamp
                let mut counter = self.access_counter.lock().unwrap();
                *counter += 1;
                entry.last_access = *counter;
                
                // Only log if RUSTLLAMA_STRATA_DEBUG is set (avoid flooding logs during generation)
                if std::env::var("RUSTLLAMA_STRATA_DEBUG").is_ok() {
                    eprintln!("expert_cache: HIT (layer={}, expert={})", layer, expert_idx);
                }
                
                return Ok((
                    entry.gate.clone(),
                    entry.up.clone(),
                    entry.down.clone(),
                ));
            }
        }
        
        // Not cached: decode on-demand
        let dir_index = layer * self.n_experts + expert_idx;
        
        // Only log if RUSTLLAMA_STRATA_DEBUG is set (avoid flooding logs during generation)
        if std::env::var("RUSTLLAMA_STRATA_DEBUG").is_ok() {
            eprintln!("expert_cache: MISS, decoding expert {} from .strata", dir_index);
        }
        
        // Decode from .strata file
        let (gate_up, down) = self.reader.decode_expert(dir_index, self.d, self.d_ff)
            .map_err(|e| format!("Failed to decode expert {}: {}", dir_index, e))?;
        
        // Debug: print statistics about decoded tensors
        let gate_stats = Self::tensor_stats(&gate_up[..self.d_ff * self.d]);
        let up_stats = Self::tensor_stats(&gate_up[self.d_ff * self.d..]);
        let down_stats = Self::tensor_stats(&down);
        
        // Only log if RUSTLLAMA_STRATA_DEBUG is set (avoid flooding logs during generation)
        if std::env::var("RUSTLLAMA_STRATA_DEBUG").is_ok() {
            eprintln!(
                "expert_cache: decoded expert {} - gate[min={:.4}, max={:.4}, mean={:.4}], up[min={:.4}, max={:.4}, mean={:.4}], down[min={:.4}, max={:.4}, mean={:.4}]",
                dir_index,
                gate_stats.min, gate_stats.max, gate_stats.mean,
                up_stats.min, up_stats.max, up_stats.mean,
                down_stats.min, down_stats.max, down_stats.mean
            );
        }
        
        // Encode gate and up separately as Q8_0
        let gate_src = &gate_up[..self.d_ff * self.d];
        let mut gate_enc = vec![0u8; (gate_src.len() + Q8_0_BLOCK_ELEMS - 1) / Q8_0_BLOCK_ELEMS * Q8_0_BLOCK_BYTES];
        encode_q8_0(gate_src, &mut gate_enc);
        
        let up_src = &gate_up[self.d_ff * self.d..];
        let mut up_enc = vec![0u8; (up_src.len() + Q8_0_BLOCK_ELEMS - 1) / Q8_0_BLOCK_ELEMS * Q8_0_BLOCK_BYTES];
        encode_q8_0(up_src, &mut up_enc);
        
        // Encode down as Q8_0
        let mut down_enc = vec![0u8; (down.len() + Q8_0_BLOCK_ELEMS - 1) / Q8_0_BLOCK_ELEMS * Q8_0_BLOCK_BYTES];
        encode_q8_0(&down, &mut down_enc);
        
        // Create tensors
        let gate = Tensor {
            device: Device::Cpu,
            dtype: Dtype::Q8_0Raw,
            strides: contiguous_strides(&vec![self.d_ff as u64, self.d as u64]),
            shape: vec![self.d_ff as u64, self.d as u64],
            storage: Storage::CpuOwned(gate_enc.into()),
            name: format!("qwen4exp.{}.gate.e{}", layer, expert_idx),
            dim_order: DimOrder::RowMajor,
        };
        
        let up = Tensor {
            device: Device::Cpu,
            dtype: Dtype::Q8_0Raw,
            strides: contiguous_strides(&vec![self.d_ff as u64, self.d as u64]),
            shape: vec![self.d_ff as u64, self.d as u64],
            storage: Storage::CpuOwned(up_enc.into()),
            name: format!("qwen4exp.{}.up.e{}", layer, expert_idx),
            dim_order: DimOrder::RowMajor,
        };
        
        let down = Tensor {
            device: Device::Cpu,
            dtype: Dtype::Q8_0Raw,
            strides: contiguous_strides(&vec![self.d as u64, self.d_ff as u64]),
            shape: vec![self.d as u64, self.d_ff as u64],
            storage: Storage::CpuOwned(down_enc.into()),
            name: format!("qwen4exp.{}.down.e{}", layer, expert_idx),
            dim_order: DimOrder::RowMajor,
        };
        
        // Calculate cache size for this expert
        let expert_bytes = gate.storage.len_bytes() + up.storage.len_bytes() + down.storage.len_bytes();
        
        // Check if we need to evict
        let mut current = self.current_cache_bytes.lock().unwrap();
        if *current + expert_bytes > self.max_cache_bytes {
            self.evict_lru(expert_bytes)?;
        }
        *current += expert_bytes;
        
        // Insert into cache
        let mut cache = self.cache.lock().unwrap();
        let mut counter = self.access_counter.lock().unwrap();
        *counter += 1;
        
        cache.insert(
            (layer, expert_idx),
            CachedExpert {
                gate: gate.clone(),
                up: Some(up.clone()),
                down: down.clone(),
                last_access: *counter,
            },
        );
        
        Ok((gate, Some(up), down))
    }
    
    /// Evict least recently used experts to make room
    fn evict_lru(&self, needed_bytes: usize) -> Result<(), String> {
        let mut cache = self.cache.lock().unwrap();
        let mut current = self.current_cache_bytes.lock().unwrap();
        
        // Sort by last_access (oldest first)
        let mut entries: Vec<_> = cache.iter().map(|(k, v)| (*k, v.last_access)).collect();
        entries.sort_by_key(|(_, ts)| *ts);
        
        // Evict until we have enough room
        for (key, _) in entries {
            if *current + needed_bytes <= self.max_cache_bytes {
                break;
            }
            
            if let Some(entry) = cache.remove(&key) {
                let evicted_bytes = entry.gate.storage.len_bytes() + 
                    entry.up.as_ref().map_or(0, |u| u.storage.len_bytes()) + 
                    entry.down.storage.len_bytes();
                *current -= evicted_bytes;
            }
        }
        
        Ok(())
    }
    
    /// Pre-load hot experts based on routing frequency profile
    pub fn preload_hot(&mut self, profile: &[(usize, usize, u64)], max_experts: usize) -> Result<(), String> {
        // Sort by frequency (descending)
        let mut sorted: Vec<_> = profile.iter().cloned().collect();
        sorted.sort_by(|a, b| b.2.cmp(&a.2));
        
        // Pre-load top N experts in parallel using rayon
        let to_preload: Vec<(usize, usize)> = sorted.iter().take(max_experts)
            .map(|&(layer, expert_idx, _)| (layer, expert_idx))
            .collect();
        
        // Decode all experts in parallel (decode is CPU-bound, mmap reads are thread-safe)
        let results: Vec<Result<(Tensor, Option<Tensor>, Tensor), String>> = to_preload
            .par_iter()
            .map(|&(layer, expert_idx)| self.get_expert(layer, expert_idx))
            .collect();
        
        // Insert successful results into preloaded set
        for ((layer, expert_idx), result) in to_preload.iter().zip(results.iter()) {
            if result.is_ok() {
                self.preloaded.insert((*layer, *expert_idx));
            }
        }
        
        Ok(())
    }
    
    /// Pre-load a fixed set of experts (layer, expert_idx pairs) in parallel.
    /// Used at startup to warm the cache without a routing profile.
    pub fn preload_parallel(&mut self, indices: &[(usize, usize)]) -> Result<(), String> {
        // Decode all experts in parallel
        let results: Vec<Result<(Tensor, Option<Tensor>, Tensor), String>> = indices
            .par_iter()
            .map(|&(layer, expert_idx)| self.get_expert(layer, expert_idx))
            .collect();
        
        // Track successful preloads
        for ((layer, expert_idx), result) in indices.iter().zip(results.iter()) {
            if result.is_ok() {
                self.preloaded.insert((*layer, *expert_idx));
            }
        }
        
        Ok(())
    }
    
    /// Get cache statistics
    pub fn stats(&self) -> (usize, usize, usize) {
        let cache = self.cache.lock().unwrap();
        let current = self.current_cache_bytes.lock().unwrap();
        (cache.len(), *current, self.max_cache_bytes)
    }
    
    /// Calculate statistics about a tensor slice for debugging
    fn tensor_stats(data: &[f32]) -> TensorStats {
        if data.is_empty() {
            return TensorStats { min: 0.0, max: 0.0, mean: 0.0 };
        }
        
        let mut min = f32::MAX;
        let mut max = f32::MIN;
        let mut sum = 0.0f64;
        
        for &val in data {
            if val < min { min = val; }
            if val > max { max = val; }
            sum += val as f64;
        }
        
        TensorStats {
            min,
            max,
            mean: (sum / data.len() as f64) as f32,
        }
    }
}

struct TensorStats {
    min: f32,
    max: f32,
    mean: f32,
}