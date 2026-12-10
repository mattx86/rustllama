//! `doctor --kernel-bench`: each weight format's decode matvec (one token) and prefill
//! GEMM (a chunk of tokens) on synthetic weights, timed through the same dispatch the
//! forward pass uses ([`crate::llama_arch`]'s matvec dispatch: CUDA, else SYCL, else
//! Metal, else the CPU kernels — whichever the process has enabled), plus the CPU GQA
//! attention kernels. Reports µs a call, weight bytes / s and int/float ops / s, so a
//! format's kernel on one machine can be set beside the same kernel on another — an AVX2
//! Xeon, a Raptor Lake laptop, a DGX Spark's Cortex-X925, an Ampere or Blackwell GPU.
//!
//! What a GPU row measures: the HOST-dispatch path (activations uploaded, outputs
//! downloaded, weights resident after the warm-up) — the route a layer outside the
//! device-resident blocks takes. The device-resident decode / prefill blocks a fully
//! offloaded model runs are measured end to end by `model bench`.

use crate::accel;
use rustllama_gguf::GgmlType as G;
use rustllama_tensor::{Dtype, Tensor};

/// One measurement.
#[derive(Clone, Debug)]
pub struct KernelBenchRow {
    /// Weight format (`q4_k`, …) or `attn`.
    pub format: String,
    /// `matvec` (one token), `matvec-cold` (one token, the weights streamed from DRAM: a
    /// CPU row only), `gemm` (`n` tokens), `attn-decode`, `attn-prefill`.
    pub op: &'static str,
    /// Shape: rows × columns × tokens (attention: heads × head_dim × context).
    pub m: usize,
    pub k: usize,
    pub n: usize,
    /// Best of the timed calls, µs.
    pub us: f64,
    /// Weight (or K/V) bytes read a call / time, GB/s.
    pub gbps: f64,
    /// 2·m·k·n / time (attention: 4·heads·head_dim·context), G op / s.
    pub gops: f64,
    /// Where it ran: `gpu`, `gpu/row` (no batched GPU kernel for the format: the GEMM went
    /// row by row through the GPU matvec) or `cpu` (the GPU dispatch declined the format,
    /// or a CPU run) — a GPU run never passes a CPU figure off as the device's.
    pub device: &'static str,
}

/// The formats the bench knows how to synthesize, in a stable order: (name, GGUF type,
/// the raw tensor dtype the loader keeps it in).
const FORMATS: &[(&str, G, Dtype)] = &[
    ("f16", G::F16, Dtype::F16),
    ("q8_0", G::Q8_0, Dtype::Q8_0Raw),
    ("q4_0", G::Q4_0, Dtype::Q4_0Raw),
    ("q4_1", G::Q4_1, Dtype::Q4_1Raw),
    ("q5_0", G::Q5_0, Dtype::Q5_0Raw),
    ("q5_1", G::Q5_1, Dtype::Q5_1Raw),
    ("q2_k", G::Q2_K, Dtype::Q2_KRaw),
    ("q3_k", G::Q3_K, Dtype::Q3_KRaw),
    ("q4_k", G::Q4_K, Dtype::Q4_KRaw),
    ("q5_k", G::Q5_K, Dtype::Q5_KRaw),
    ("q6_k", G::Q6_K, Dtype::Q6_KRaw),
    ("iq4_nl", G::IQ4_NL, Dtype::IQ4_NLRaw),
    ("iq4_xs", G::IQ4_XS, Dtype::IQ4_XSRaw),
    ("iq3_s", G::IQ3_S, Dtype::IQ3_SRaw),
    ("iq3_xxs", G::IQ3_XXS, Dtype::IQ3_XXSRaw),
    ("iq2_s", G::IQ2_S, Dtype::IQ2_SRaw),
    ("iq2_xs", G::IQ2_XS, Dtype::IQ2_XSRaw),
    ("iq2_xxs", G::IQ2_XXS, Dtype::IQ2_XXSRaw),
    ("iq1_s", G::IQ1_S, Dtype::IQ1_SRaw),
    ("iq1_m", G::IQ1_M, Dtype::IQ1_MRaw),
    ("mxfp4", G::Mxfp4, Dtype::Mxfp4Raw),
    ("mxfp4g", G::Mxfp4Ggml, Dtype::Mxfp4GgmlRaw),
    ("nvfp4", G::Nvfp4, Dtype::Nvfp4Raw),
    ("nvfp4g", G::Nvfp4Ggml, Dtype::Nvfp4GgmlRaw),
    ("ma2", G::Ma2, Dtype::Ma2Raw),
    ("ma3", G::Ma3, Dtype::Ma3Raw),
    ("ma4", G::Ma4, Dtype::Ma4Raw),
    ("ma5", G::Ma5, Dtype::Ma5Raw),
    ("ma6", G::Ma6, Dtype::Ma6Raw),
    ("ma8", G::Ma8, Dtype::Ma8Raw),
];

/// Names [`run`] accepts in its format filter.
pub fn format_names() -> Vec<&'static str> {
    FORMATS.iter().map(|f| f.0).collect()
}

/// Shapes and repetition of a run.
#[derive(Clone, Debug)]
pub struct KernelBenchOpts {
    /// Formats to run (names from [`format_names`]); empty = all.
    pub formats: Vec<String>,
    /// Weight rows / columns (default 4096 × 4096 — a 7-8B model's attention projection).
    pub m: usize,
    pub k: usize,
    /// Tokens of the prefill GEMM (default 512).
    pub n: usize,
    /// Timed calls a measurement (the best is reported).
    pub reps: usize,
    /// Also time the CPU attention kernels.
    pub attention: bool,
}

impl Default for KernelBenchOpts {
    fn default() -> Self {
        KernelBenchOpts {
            formats: Vec::new(),
            m: 4096,
            k: 4096,
            n: 512,
            reps: 5,
            attention: true,
        }
    }
}

/// Deterministic, roughly normal values (sum of uniforms) — weights quantize like a real
/// layer's rather than like uniform noise.
fn synth_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut u = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    (0..n).map(|_| (u() + u() + u() + u()) * 0.05).collect()
}

fn weight_tensor(name: &str, ty: G, dtype: Dtype, m: usize, k: usize) -> Tensor {
    let seed = name
        .bytes()
        .fold(0x5eedu64, |s, b| s.rotate_left(7) ^ b as u64);
    let mut bytes = vec![0u8; ty.byte_size((m * k) as u64) as usize];
    if ty == G::Nvfp4 {
        // NVFP4's encoder takes a per-tensor scale, not this per-chunk path: random E2M1
        // codes under E4M3 block scales of 1/8 .. 1.875 (`{codes[8], scale}`, 9 bytes a 16)
        // — the kernels' work does not depend on the values.
        let mut s = seed | 1;
        for blk in bytes.chunks_exact_mut(9) {
            for b in blk.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (s >> 56) as u8;
            }
            blk[8] = 0x20 + (blk[8] & 0x1F);
        }
    } else if ty == G::Nvfp4Ggml {
        // Type 40 (36 bytes a 64: four E4M3 scales, then four 8-byte code runs), as stored
        // — no encoder writes it: random codes under scales of 1/8 .. 1.875 likewise.
        let mut s = seed | 1;
        for blk in bytes.chunks_exact_mut(36) {
            for b in blk.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (s >> 56) as u8;
            }
            for sc in &mut blk[..4] {
                *sc = 0x20 + (*sc & 0x1F);
            }
        }
    } else if ty == G::Mxfp4Ggml {
        // Type 39 (17 bytes a 32: an E8M0 scale, then 16 code bytes), as stored — no encoder
        // writes it: random codes under scales of 2^-7 .. 1.
        let mut s = seed | 1;
        for blk in bytes.chunks_exact_mut(17) {
            for b in blk.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (s >> 56) as u8;
            }
            blk[0] = 120 + (blk[0] & 7);
        }
    } else {
        let src = synth_f32(m * k, seed);
        rustllama_gguf::quantize::encode_tensor_from_f32(ty, &src, &mut bytes);
    }
    let shape: Vec<u64> = vec![m as u64, k as u64];
    Tensor {
        device: rustllama_tensor::Device::Cpu,
        dtype,
        strides: rustllama_tensor::contiguous_strides(&shape),
        shape,
        storage: rustllama_tensor::Storage::CpuOwned(bytes.into()),
        name: format!("kernel-bench.{name}"),
        dim_order: rustllama_tensor::DimOrder::RowMajor,
    }
}

/// Best wall time of `reps` calls after one warm-up, µs.
fn best_us(reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    (0..reps.max(1))
        .map(|_| {
            let t = std::time::Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e6
        })
        .fold(f64::INFINITY, f64::min)
}

/// Run the bench, handing each row to `emit` as it completes (a full run takes a while
/// on a CPU; the caller prints as it goes).
pub fn run(opts: &KernelBenchOpts, mut emit: impl FnMut(&KernelBenchRow)) {
    let (m, k, n) = (opts.m, opts.k, opts.n);
    // GPU dispatch gates on the layer cutoff: make every call eligible.
    accel::set_n_gpu_layers(u32::MAX);
    accel::set_current_layer_idx(0);
    // the SYCL dispatch runs through a stream installed on the calling thread
    let _sycl = (!std::env::var("RUSTLLAMA_SYCL_DISPATCH").is_ok_and(|v| v == "0"))
        .then(accel::first_enabled_sycl_device_index)
        .flatten()
        .filter(|_| rustllama_kernels_sycl::device_count().unwrap_or(0) > 0)
        .and_then(accel::SyclStreamGuard::install);
    // the SYCL matvec hooks run through the thread's USM context (they do not create it;
    // and the per-format cache reset below drops it): minimal dims — the matvecs size their
    // own scratch, the cfg only sizes the K/V mirror
    let usm_ctx = || {
        if _sycl.is_some() && !accel::prepare_usm_context(1, 1, 1, 128, 16) {
            tracing::warn!(
                "kernel bench: SYCL USM context unavailable; SYCL rows will run on the CPU"
            );
        }
    };
    let x1 = synth_f32(k, 7);
    let xn = synth_f32(k * n, 11);
    let mut o1 = vec![0f32; m];
    let mut on = vec![0f32; m * n];
    for &(name, ty, dtype) in FORMATS {
        if !opts.formats.is_empty() && !opts.formats.iter().any(|f| f.eq_ignore_ascii_case(name)) {
            continue;
        }
        // A row must be whole blocks of the format (every block size here divides 256, so
        // whole blocks iff k's bytes times 256 are 256 k's bytes).
        if ty.byte_size(k as u64) * 256 != ty.byte_size(256 * k as u64) {
            continue;
        }
        // device caches are keyed by the weight's host address: a freed weight's address
        // can come back for the next format, so start each format clean
        accel::reset_device_caches_for_new_model();
        usm_ctx();
        let w = weight_tensor(name, ty, dtype, m, k);
        let wbytes = ty.byte_size((m * k) as u64) as f64;
        // which device takes the format (each probe call is also a warm-up)
        let dev1 = accel::try_matvec_tensor_usm_f32(&w, &x1, &mut o1, m, k)
            || accel::try_matvec_f16_usm_f32(&w, &x1, &mut o1, m, k);
        let devn = accel::try_matvec_tensor_batched_usm_f32(&w, &xn, &mut on, m, k, n);
        let us = best_us(opts.reps * 4, || {
            crate::llama_arch::matvec_tensor_dispatch(&w, &x1, &mut o1, m, k)
        });
        emit(&KernelBenchRow {
            format: name.to_string(),
            op: "matvec",
            m,
            k,
            n: 1,
            us,
            gbps: wbytes / us / 1e3,
            gops: 2.0 * (m * k) as f64 / us / 1e3,
            device: if dev1 { "gpu" } else { "cpu" },
        });
        if !dev1 {
            // COLD: the forward pass reads each weight once a token, from DRAM — the warm
            // row above re-reads one matrix out of the last-level cache. Copies of it
            // (separate allocations) adding up to >= 256 MiB, cycled, time the kernel
            // streaming from memory: a format can be fast in cache and still stream slowly.
            // On 2 MiB pages where the OS gives them, as the loader's weights are.
            let copies = ((256usize << 20) / (wbytes as usize).max(1)).clamp(4, 512);
            let ws: Vec<Tensor> = (0..copies)
                .map(|_| Tensor {
                    storage: rustllama_tensor::Storage::CpuOwned(rustllama_tensor::huge::copy(
                        w.storage.as_bytes(),
                    )),
                    ..w.clone()
                })
                .collect();
            let us = best_us(opts.reps, || {
                for wc in &ws {
                    crate::llama_arch::matvec_tensor_dispatch(wc, &x1, &mut o1, m, k);
                }
            }) / copies as f64;
            emit(&KernelBenchRow {
                format: name.to_string(),
                op: "matvec-cold",
                m,
                k,
                n: 1,
                us,
                gbps: wbytes / us / 1e3,
                gops: 2.0 * (m * k) as f64 / us / 1e3,
                device: "cpu",
            });
        }
        let us = best_us(opts.reps, || {
            crate::llama_arch::matvec_tensor_batched_dispatch(&w, &xn, &mut on, m, k, n)
        });
        emit(&KernelBenchRow {
            format: name.to_string(),
            op: "gemm",
            m,
            k,
            n,
            us,
            gbps: wbytes / us / 1e3,
            gops: 2.0 * (m * k * n) as f64 / us / 1e3,
            device: match (devn, dev1) {
                (true, _) => "gpu",
                (false, true) => "gpu/row",
                _ => "cpu",
            },
        });
    }
    accel::reset_device_caches_for_new_model();
    if opts.attention {
        attention(opts.reps, &mut emit);
    }
}

/// The CPU GQA attention kernels at a Qwen3-4B / Llama-3-8B head layout (32 query heads,
/// 8 KV heads, head_dim 128): one decode step at a 512- and a 4096-token context, and a
/// 512-token prefill chunk from empty.
fn attention(reps: usize, emit: &mut impl FnMut(&KernelBenchRow)) {
    let (nh, nkv, hd) = (32usize, 8usize, 128usize);
    let max_ctx = 4096usize;
    let kc = synth_f32(nkv * max_ctx * hd, 3);
    let vc = synth_f32(nkv * max_ctx * hd, 5);
    let q1 = synth_f32(nh * hd, 13);
    let mut o1 = vec![0f32; nh * hd];
    for ctx in [512usize, 4096] {
        let us = best_us(reps * 4, || {
            rustllama_kernels_cpu::gqa_attention_flash_decode(
                &q1, &kc, &vc, &mut o1, nh, nkv, hd, max_ctx, ctx,
            )
        });
        let kv_bytes = (2 * nkv * ctx * hd * 4) as f64;
        emit(&KernelBenchRow {
            format: "attn-f32".into(),
            op: "attn-decode",
            m: nh,
            k: hd,
            n: ctx,
            us,
            gbps: kv_bytes / us / 1e3,
            gops: (4 * nh * hd * ctx) as f64 / us / 1e3,
            device: "cpu",
        });
    }
    let n_new = 512usize;
    let qn = synth_f32(n_new * nh * hd, 17);
    let mut on = vec![0f32; n_new * nh * hd];
    let us = best_us(reps, || {
        rustllama_kernels_cpu::gqa_attention_flash_prefill(
            &qn, &kc, &vc, &mut on, nh, nkv, hd, max_ctx, 0, n_new,
        )
    });
    // causal: on average half the window per query row
    let ops = (4 * nh * hd) as f64 * (n_new * (n_new + 1) / 2) as f64;
    emit(&KernelBenchRow {
        format: "attn-f32".into(),
        op: "attn-prefill",
        m: nh,
        k: hd,
        n: n_new,
        us,
        gbps: (2 * nkv * n_new * hd * 4) as f64 / us / 1e3,
        gops: ops / us / 1e3,
        device: "cpu",
    });
}
