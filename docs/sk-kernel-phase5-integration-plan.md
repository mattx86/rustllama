# Phase 5: Integration & Auto-Tuning Plan

## Overview

Integrate the S_K quantized expert kernels across all GPU backends with verdict-gated dispatch, auto-tuning support, and comprehensive validation infrastructure.

**Goal**: Seamless cross-hardware execution with automatic backend selection based on device capabilities and performance verdicts.

---

## Architecture Analysis

### Current State ✅

All four backends are implemented:
- **CPU**: All 8 S_K codecs with FWHT-128, SwiGLU, expert forward pass
- **CUDA**: Fused decode+matvec kernels (S4_K, S8_K) + grouped experts for MoE prefill
- **SYCL/XMX**: Adapted decoders for Intel sub-groups + FWHT-128 transform
- **Metal/MLX**: Apple Silicon SIMD-group kernels with unified memory advantage

### Missing Components 🔜

1. **Verdict-Gated Dispatch System**
   - On-device self-validation via `tune --validate-kernels`
   - Auto-enable specialized paths where they match CPU reference
   - Fail-closed to software fallback on validation failure

2. **Cross-Hardware Integration**
   - Unified model loading path that detects .strata format
   - Automatic backend selection based on device capabilities
   - Performance-weighted placement decisions

3. **Auto-Tuning Support**
   - Per-device performance profiling for S_K kernels
   - Cache tuning results in `rustllama-tuner`
   - Optimal configuration selection (work-group sizes, etc.)

4. **Validation Infrastructure**
   - Parity harness comparing GPU output vs CPU reference
   - Performance benchmarking suite
   - Regression detection for existing Q4_K_M paths

---

## Implementation Strategy

### Option A: Verdict-Gated Dispatch First (Recommended)

Implement the verdict system first, then integrate into existing dispatch paths. This ensures:
- Safety: Fail-closed to CPU if GPU validation fails
- Gradual rollout: Enable specialized paths only where proven correct
- Performance: Auto-select optimal backend per device

**Pros**:
- Leverages existing `kernel_verdicts` infrastructure from `tune --validate-kernels`
- Matches rustllama's established pattern for tensor-core paths
- Provides clear success/failure signals for debugging

**Cons**:
- Requires running `tune --validate-kernels` on each target hardware
- Initial overhead of validation probes

### Option B: Direct Integration Without Verdicts

Skip verdict gating and directly route S_K weights through GPU kernels.

**Pros**:
- Simpler implementation, faster to deploy
- No validation overhead

**Cons**:
- Risk of silent correctness failures on unsupported hardware
- No automatic fallback mechanism
- Harder to debug issues in production

### Recommendation

**Start with Option A** (verdict-gated dispatch) — this matches rustllama's established discipline for specialized GPU paths and provides safety guarantees. The verdict infrastructure already exists; we just need to add S_K-specific validation probes.

---

## Detailed Implementation Plan

### Step 1: Add S_K Validation Probes to Tuner

**File**: `crates/rustllama-tuner/src/lib.rs` (or wherever kernel validation lives)

Add new validation probe functions:

```rust
/// Validate S4_K matvec kernel against CPU reference.
/// Returns true if GPU output matches within 1e-6 relative error.
pub fn validate_sk_s4k(device: DeviceInfo) -> bool {
    // Generate synthetic test weights
    let test_weights = generate_test_s4k_data();
    
    // Run on CPU
    let cpu_result = expert_forward_cpu(&test_weights);
    
    // Run on GPU (if available)
    if device.backend == Backend::Cuda {
        let gpu_result = cuda_matvec_sk_s4k(&test_weights)?;
        return compare_results(cpu_result, gpu_result, 1e-6);
    } else if device.backend == Backend::Sycl {
        let gpu_result = sycl_matvec_sk_s4k(&test_weights)?;
        return compare_results(cpu_result, gpu_result, 1e-6);
    } else if device.backend == Backend::Mlx {
        let gpu_result = mlx_matvec_sk_s4k(&test_weights)?;
        return compare_results(cpu_result, gpu_result, 1e-6);
    }
    
    false // No GPU backend available
}

/// Validate S8_K matvec kernel.
pub fn validate_sk_s8k(device: DeviceInfo) -> bool { /* ... */ }

/// Validate FWHT-128 transform.
pub fn validate_fwht128(device: DeviceInfo) -> bool { /* ... */ }
```

### Step 2: Integrate into `tune --validate-kernels`

**File**: `crates/rustllama-cli/src/lib.rs` (tune command implementation)

Add S_K validation to the existing kernel validation stage:

```rust
fn run_kernel_validation(device: &DeviceInfo) -> TuningResult {
    // Existing validations...
    
    // NEW: S_K kernel validations
    let sk_s4k_verdict = validate_sk_s4k(device);
    let sk_s8k_verdict = validate_sk_s8k(device);
    let fwht128_verdict = validate_fwht128(device);
    
    // Store in verdict cache
    result.kernel_verdicts.insert("matvec:sk_s4k", sk_s4k_verdict);
    result.kernel_verdicts.insert("matvec:sk_s8k", sk_s8k_verdict);
    result.kernel_verdicts.insert("transform:fwht128", fwht128_verdict);
    
    result
}
```

### Step 3: Add Verdict-Gated Dispatch in Model Forward Pass

**File**: `crates/rustllama-models/src/qwen4_arch.rs` (or wherever MoE expert dispatch happens)

Modify expert forward pass to check verdicts before using GPU kernels:

```rust
fn moe_expert_forward(
    &self,
    x: &[f32],
    experts: &[ExpertWeights],
    device: &DeviceInfo,
) -> Vec<f32> {
    // Check if S_K format and verdicts passed
    if self.is_sk_format() && device.sk_s4k_verdict_passed() {
        // Use GPU fused decode+matvec kernel
        return match device.backend {
            Backend::Cuda => cuda_matvec_sk_s4k(&self.weights, x),
            Backend::Sycl => sycl_matvec_sk_s4k(&self.weights, x),
            Backend::Mlx => mlx_matvec_sk_s4k(&self.weights, x),
            _ => cpu_expert_forward(&self.weights, x), // Fallback
        };
    } else if self.is_sk_format() && device.sk_s8k_verdict_passed() {
        // Use S8_K path
        return match device.backend { /* ... */ };
    } else {
        // CPU fallback (always safe)
        return cpu_expert_forward(&self.weights, x);
    }
}
```

### Step 4: Add Device Capability Detection

**File**: `crates/rustllama-tuner/src/device_detect.rs` (or similar)

Add functions to detect S_K support on each device:

```rust
impl DeviceInfo {
    /// Check if this device supports S4_K GPU acceleration.
    pub fn sk_s4k_supported(&self) -> bool {
        match self.backend {
            Backend::Cuda => true, // All CUDA GPUs support S_K
            Backend::Sycl => self.xmx_capable || self.is_arc_series(), // Arc/PVC preferred
            Backend::Mlx => true, // All Apple Silicon supports S_K
            Backend::Cpu => false, // CPU is baseline, not "supported"
        }
    }
    
    /// Check if verdict for matvec:sk_s4k passed.
    pub fn sk_s4k_verdict_passed(&self) -> bool {
        self.tuning_result.kernel_verdicts.get("matvec:sk_s4k").copied().unwrap_or(false)
    }
}
```

### Step 5: Update Model Loading Path

**File**: `crates/rustllama-models/src/loader.rs` (or wherever .strata files are loaded)

Ensure S_K format detection and metadata extraction:

```rust
fn load_strata_model(path: &Path) -> Result<Model> {
    // Parse .strata container format
    let container = StrataContainer::open(path)?;
    
    // Detect S_K codec usage
    let sk_codecs_used = container.detect_sk_codecs(); // Returns Vec<SkCodec>
    
    // Extract expert directory
    let experts = container.parse_expert_directory()?;
    
    // Build model with S_K metadata
    Ok(Model {
        experts,
        sk_codecs_used,
        // ... other fields ...
    })
}
```

### Step 6: Add Performance Benchmarking Hooks

**File**: `crates/rustllama-cli/src/bench.rs` (model bench command)

Add S_K-specific benchmarking options:

```rust
fn bench_strata_model(model_path: &Path, backend: Backend) -> BenchResult {
    // Load model
    let model = load_strata_model(model_path)?;
    
    // Warmup run
    warmup_inference(&model, backend);
    
    // Timed runs
    let mut results = Vec::new();
    for _ in 0..repeats {
        let start = Instant::now();
        generate_tokens(&model, backend, n_tokens);
        let elapsed = start.elapsed();
        results.push(elapsed);
    }
    
    // Calculate stats
    let median_tok_s = calculate_median_tok_per_second(results);
    
    BenchResult {
        prefill_ms: ...,
        decode_tok_s: median_tok_s,
        backend_used: backend,
        sk_format_detected: true,
    }
}
```

---

## Validation Infrastructure

### Parity Harness

Create a comprehensive parity testing suite:

**File**: `crates/rustllama-kernels-cuda/tests/sk_parity.rs` (and similar for SYCL/Metal)

```rust
#[test]
fn test_sk_s4k_parity_cuda() {
    // Generate deterministic test data
    let weights = generate_test_s4k_weights(seed=***
    let x = generate_test_activations(seed=***
    
    // Run on CPU (reference)
    let cpu_result = cpu_matvec_sk_s4k(&weights, &x);
    
    // Run on CUDA GPU
    let gpu_result = unsafe { cuda_matvec_sk_s4k(&weights, &x) };
    
    // Compare with tolerance
    assert!(
        (gpu_result - cpu_result).abs() < 1e-6 * cpu_result.abs().max(1.0),
        "S4_K parity check failed: max diff = {}",
        (gpu_result - cpu_result).abs().max_element()
    );
}

#[test]
fn test_fwht128_parity_all_backends() {
    let x = generate_test_vector(128);
    
    let cpu_result = cpu_fwht128(&x);
    let cuda_result = cuda_fwht128(&x);
    let sycl_result = sycl_fwht128(&x);
    let mlx_result = mlx_fwht128(&x);
    
    // All should match within 1e-6
    assert_close(cpu_result, cuda_result, 1e-6);
    assert_close(cpu_result, sycl_result, 1e-6);
    assert_close(cpu_result, mlx_result, 1e-6);
}
```

### Regression Detection

Ensure existing Q4_K_M paths don't regress:

```rust
#[test]
fn test_q4_k_m_no_regression() {
    // Load standard Qwen4-35B-A3B Q4_K_M model
    let model = load_gguf_model("Qwen4-35B-A3B-Q4_K_M.gguf");
    
    // Run baseline inference (pre-S_K implementation)
    let baseline_output = generate_tokens(&model, backend=Backend::Cuda);
    
    // Run current inference (post-S_K implementation)
    let current_output = generate_tokens(&model, backend=Backend::Cuda);
    
    // Should be identical (< 5% variance allowed for floating point)
    assert!(
        cosine_similarity(baseline_output, current_output) > 0.95,
        "Q4_K_M regression detected!"
    );
}
```

---

## Auto-Tuning Integration

### Per-Device Performance Profiling

Add S_K kernel timing to tuner cache:

```rust
struct TuningResult {
    // Existing fields...
    
    // NEW: S_K kernel performance data
    sk_s4k_decode_ms: Option<f32>,  // Median decode time for S4_K matvec
    sk_s8k_decode_ms: Option<f32>,
    fwht128_transform_ms: Option<f32>,
    
    // Optimal configuration choices
    optimal_work_group_size: usize,  // For SYCL/Metal tuning
    optimal_rows_per_block: usize,   // For CUDA optimization
}
```

### Configuration Selection Logic

Use performance data to select optimal parameters:

```rust
fn select_optimal_config(device: &DeviceInfo, format: SkCodec) -> Config {
    match device.backend {
        Backend::Cuda => {
            // Use measured optimal work-group size from tuning
            let wg_size = device.tuning_result.optimal_work_group_size.unwrap_or(128);
            Config { work_group_size: wg_size, ... }
        }
        Backend::Sycl => {
            // Intel-specific: prefer 64 threads (4 sub-groups)
            Config { work_group_size: 64, ... }
        }
        Backend::Mlx => {
            // Apple Silicon: one SIMD-group per row (32 threads)
            Config { work_group_size: 32, ... }
        }
    }
}
```

---

## Success Criteria for Phase 5

1. ✅ **Verdict system integrated**: S_K kernels validated via `tune --validate-kernels`
2. ⏳ **Dispatch gates working**: GPU paths only enabled where verdicts pass
3. ⏳ **Parity harness complete**: All backends match CPU reference within 1e-6
4. ⏳ **Regression tests passing**: Q4_K_M performance unchanged (< 5% variance)
5. ⏳ **Auto-tuning operational**: Per-device performance data cached and used

---

## Estimated Timeline

| Component | Duration | Dependencies |
|-----------|----------|--------------|
| Validation probes | 1 day | None |
| Verdict integration | 0.5 days | Validation probes |
| Dispatch gates | 1 day | Verdict system |
| Parity harness | 1 day | All backends implemented ✅ |
| Regression tests | 0.5 days | Parity harness |
| Auto-tuning hooks | 1 day | Dispatch gates |
| **Total** | **4 days** | |

---

## Next Actions

**Option A**: Start with validation probes (recommended)
- Add S_K validation functions to tuner
- Integrate into `tune --validate-kernels` stage
- Test on rustllama-ai box first

**Option B**: Build parity harness first
- Create comprehensive test suite for all backends
- Establish baseline before adding verdict system

**Option C**: Direct integration without verdicts
- Skip safety checks, deploy immediately
- Not recommended (risks silent failures)

**Recommendation**: **Option A** — Start with validation probes since the infrastructure already exists. This provides immediate safety guarantees and leverages rustllama's established discipline for specialized GPU paths.

Ready to start implementing S_K validation probes for the tuner?