//! SYCL kernel parity + stability harness (`rustllama doctor --sycl-parity`).
//!
//! Runs every GPU kernel family against its CPU reference on identical
//! inputs and reports a per-kernel verdict. Born from the 2026-09-06
//! debugging session where two kernel classes shipped wrong silently:
//! on the OpenCL fallback backend several kernels computed garbage
//! while returning `Ok` (the engine's failure latch can't catch
//! wrong-but-successful launches), and on Level Zero the IQ2/IQ3
//! packed matvecs crashed the iGPU outright (UR DEVICE_LOST → TDR).
//!
//! **Subprocess isolation**: a kernel that kills the device poisons
//! the whole SYCL context — an in-process loop would die with its
//! patient and never report the rest of the matrix. So the parent
//! spawns `rustllama doctor --sycl-parity-probe <name>` per kernel:
//! the child prints one `PARITY <name> <verdict> ...` line; a crash
//! or hang is the child's problem and becomes a CRASH / HANG verdict
//! in the parent's table.
//!
//! Verdicts:
//!   OK          GPU output matches the CPU reference within tolerance
//!   MISCOMPUTE  kernel returned Ok but the numbers are wrong — the
//!               dangerous class; never enable this kernel here
//!   KERNEL_ERR  kernel returned Err (clean refusal — the engine's
//!               fallback path handles this safely at runtime)
//!   CRASH       child process died (device lost / TDR / abort)
//!   HANG        child exceeded the per-probe timeout and was killed
//!   SKIP        no SYCL device (mock build or no GPU)
//!
//! Run it once per backend: the plain launch PATH lands on OpenCL;
//! prepending `%ONEAPI_ROOT%\2026.0\bin` makes Level Zero visible
//! (see the plan file — the L0 adapter needs umf.dll's deps from
//! that directory).

use std::io::Write as _;
use std::time::{Duration, Instant};

use rustllama_kernels_cpu as k;
use rustllama_kernels_cuda as ck;
use rustllama_kernels_mlx as mk;
use rustllama_kernels_sycl as sk;

// ---------------------------------------------------------------
// Quant block layouts — enough structure to synthesize valid raw
// bytes: arbitrary quant bits are fine (all IQ codebook indices are
// power-of-two sized, so no out-of-bounds lookups), but f16 scale
// slots must hold sane values or NaN/Inf poisons the comparison.
// ---------------------------------------------------------------

struct QuantLayout {
    name: &'static str,
    block_elems: usize,
    block_bytes: usize,
    /// Byte offsets of f16 scale fields within each block, stamped
    /// with small deterministic values. Layouts whose scales are
    /// packed into quant words (IQ1_M) list none and rely on the
    /// finite-reference retry guard below.
    f16_scales: &'static [usize],
}

/// GGUF type-40 NVFP4 as stored (36-byte blocks of 64: four E4M3 scales, then four 8-byte
/// code runs) — CUDA's generic W8A8 decode format 15 only, so not in [`LAYOUTS`] (whose
/// every entry each backend's matvec probes run).
const NVFP4G_LAYOUT: QuantLayout = QuantLayout {
    name: "nvfp4g",
    block_elems: 64,
    block_bytes: 36,
    f16_scales: &[],
};

/// GGUF type-39 MXFP4 as stored (17-byte blocks of 32: the E8M0 scale, then IQ4_NL's nibble
/// order) — CUDA's generic decode format 16 and raw int8 GEMM only, so not in [`LAYOUTS`].
const MXFP4G_LAYOUT: QuantLayout = QuantLayout {
    name: "mxfp4g",
    block_elems: 32,
    block_bytes: 17,
    f16_scales: &[],
};

/// [`LAYOUTS`]' entry `name`, or one of the CUDA-only layouts above.
fn layout_of(name: &str) -> &'static QuantLayout {
    match name {
        "nvfp4g" => &NVFP4G_LAYOUT,
        "mxfp4g" => &MXFP4G_LAYOUT,
        _ => LAYOUTS.iter().find(|l| l.name == name).expect("layout"),
    }
}

const LAYOUTS: &[QuantLayout] = &[
    QuantLayout {
        name: "q8_0",
        block_elems: 32,
        block_bytes: 34,
        f16_scales: &[0],
    },
    // Legacy GGML Q4_0: 18 bytes / 32 elems = f16 d + 16 nibble bytes;
    // value = d·(nibble − 8). Single-row + batched SYCL kernels both ship
    // (`matvec_q4_0_packed_f32{,_batched}_usm`); listed here so the matvec +
    // batched-matvec probes exercise them against the CPU reference.
    QuantLayout {
        name: "q4_0",
        block_elems: 32,
        block_bytes: 18,
        f16_scales: &[0],
    },
    QuantLayout {
        name: "q4_k",
        block_elems: 256,
        block_bytes: 144,
        f16_scales: &[0, 2],
    },
    QuantLayout {
        name: "q5_k",
        block_elems: 256,
        block_bytes: 176,
        f16_scales: &[0, 2],
    },
    QuantLayout {
        name: "q6_k",
        block_elems: 256,
        block_bytes: 210,
        f16_scales: &[208],
    },
    QuantLayout {
        name: "iq4_nl",
        block_elems: 32,
        block_bytes: 18,
        f16_scales: &[0],
    },
    QuantLayout {
        name: "iq4_xs",
        block_elems: 256,
        block_bytes: 136,
        f16_scales: &[0],
    },
    QuantLayout {
        name: "iq1_s",
        block_elems: 256,
        block_bytes: 50,
        f16_scales: &[0],
    },
    QuantLayout {
        name: "iq1_m",
        block_elems: 256,
        block_bytes: 56,
        f16_scales: &[],
    },
    QuantLayout {
        name: "iq2_xxs",
        block_elems: 256,
        block_bytes: 66,
        f16_scales: &[0],
    },
    QuantLayout {
        name: "iq2_xs",
        block_elems: 256,
        block_bytes: 74,
        f16_scales: &[0],
    },
    QuantLayout {
        name: "iq2_s",
        block_elems: 256,
        block_bytes: 82,
        f16_scales: &[0],
    },
    QuantLayout {
        name: "iq3_xxs",
        block_elems: 256,
        block_bytes: 98,
        f16_scales: &[0],
    },
    QuantLayout {
        name: "iq3_s",
        block_elems: 256,
        block_bytes: 110,
        f16_scales: &[0],
    },
    // PrismML PTQ1_0 (Bonsai ternary): 24B base-3 qs + 2B qh + f16 d
    // at the tail. Trit extraction is total over arbitrary bytes.
    QuantLayout {
        name: "ptq1_0",
        block_elems: 128,
        block_bytes: 28,
        f16_scales: &[26],
    },
    // OCP Microscaling: 32-elem blocks, trailing E8M0 (1-byte) scale.
    // No f16 scales — `gen_quant_bytes` stamps a sane E8M0 byte (and
    // masks E4M3 NaN element bytes for mxfp8) by name below.
    QuantLayout {
        name: "mxfp4",
        block_elems: 32,
        block_bytes: 17,
        f16_scales: &[],
    },
    QuantLayout {
        name: "mxfp6",
        block_elems: 32,
        block_bytes: 25,
        f16_scales: &[],
    },
    QuantLayout {
        name: "mxfp8",
        block_elems: 32,
        block_bytes: 33,
        f16_scales: &[],
    },
    // CPU-parity legacy + K-quant + PrismML formats: single-row AND batched
    // SYCL matvec kernels ship for each (`matvec_<fmt>_packed_f32{,_batched}_
    // usm`); listed here so both the matvec + matvecb probes exercise them.
    // Q5_0: 22B/32 = f16 d + u32 qh + 16 nibbles.
    QuantLayout {
        name: "q5_0",
        block_elems: 32,
        block_bytes: 22,
        f16_scales: &[0],
    },
    // Q4_1: 20B/32 = f16 d + f16 min + 16 nibbles.
    QuantLayout {
        name: "q4_1",
        block_elems: 32,
        block_bytes: 20,
        f16_scales: &[0, 2],
    },
    // Q5_1: 24B/32 = f16 d + f16 min + u32 qh + 16 nibbles.
    QuantLayout {
        name: "q5_1",
        block_elems: 32,
        block_bytes: 24,
        f16_scales: &[0, 2],
    },
    // Q2_K: 84B/256 = 16 scale bytes + 64 qs + f16 d + f16 dmin (at 80/82).
    QuantLayout {
        name: "q2_k",
        block_elems: 256,
        block_bytes: 84,
        f16_scales: &[80, 82],
    },
    // Q3_K: 110B/256 = 32 hmask + 64 qs + 12 scales + f16 d (at 108).
    QuantLayout {
        name: "q3_k",
        block_elems: 256,
        block_bytes: 110,
        f16_scales: &[108],
    },
    // Q8_K: 292B/256 = F32 d (at 0) + 256 i8 qs + 16 i16 bsums. The scale is
    // F32, not f16 — `gen_quant_bytes` stamps it by name (see below).
    QuantLayout {
        name: "q8_k",
        block_elems: 256,
        block_bytes: 292,
        f16_scales: &[],
    },
    // PQ2_0 (PrismML Bonsai): 34B/128 = f16 d + 32 packed 2-bit codes.
    QuantLayout {
        name: "pq2_0",
        block_elems: 128,
        block_bytes: 34,
        f16_scales: &[0],
    },
];

type CpuMatvec = fn(&[u8], &[f32], &mut [f32], usize, usize);
type GpuMatvecRaw =
    unsafe fn(&sk::SyclStream, *const u8, *const f32, *mut f32, u32, u32, u32) -> sk::Result<()>;
type GpuFusedRaw = unsafe fn(
    &sk::SyclStream,
    *const u8,
    *const u8,
    *const f32,
    *mut f32,
    *mut f32,
    u32,
    u32,
    u32,
) -> sk::Result<()>;
// Batched packed matvec: the prefill twin of `GpuMatvecRaw` with an extra `N`
// (input-row count) before the `lws`. `out[n*M + m] = W[m,:]·x[n,:]`.
type GpuMatvecBatchedRaw = unsafe fn(
    &sk::SyclStream,
    *const u8,
    *const f32,
    *mut f32,
    u32,
    u32,
    u32,
    u32,
) -> sk::Result<()>;

fn cpu_matvec_for(name: &str) -> CpuMatvec {
    match name {
        "q8_0" => k::matvec_q8_0_w_f32_a,
        "q4_0" => k::matvec_q4_0_w_f32_a,
        "q4_k" => k::matvec_q4_k_w_f32_a,
        "q5_k" => k::matvec_q5_k_w_f32_a,
        "q6_k" => k::matvec_q6_k_w_f32_a,
        "iq4_nl" => k::matvec_iq4_nl_w_f32_a,
        "iq4_xs" => k::matvec_iq4_xs_w_f32_a,
        "iq1_s" => k::matvec_iq1_s_w_f32_a,
        "iq1_m" => k::matvec_iq1_m_w_f32_a,
        "iq2_xxs" => k::matvec_iq2_xxs_w_f32_a,
        "iq2_xs" => k::matvec_iq2_xs_w_f32_a,
        "iq2_s" => k::matvec_iq2_s_w_f32_a,
        "iq3_xxs" => k::matvec_iq3_xxs_w_f32_a,
        "iq3_s" => k::matvec_iq3_s_w_f32_a,
        "ptq1_0" => k::matvec_ptq1_0_w_f32_a,
        "mxfp4" => k::mxfp::matvec_mxfp4_w_f32_a,
        "mxfp6" => k::mxfp::matvec_mxfp6_w_f32_a,
        "mxfp8" => k::mxfp::matvec_mxfp8_w_f32_a,
        "q5_0" => k::matvec_q5_0_w_f32_a,
        "q4_1" => k::matvec_q4_1_w_f32_a,
        "q5_1" => k::matvec_q5_1_w_f32_a,
        "q2_k" => k::matvec_q2_k_w_f32_a,
        "q3_k" => k::matvec_q3_k_w_f32_a,
        "q8_k" => k::matvec_q8_k_w_f32_a,
        "pq2_0" => k::matvec_pq2_0_w_f32_a,
        "nvfp4g" => k::nvfp4::matvec_nvfp4_ggml_w_f32_a,
        "mxfp4g" => k::mxfp::matvec_mxfp4_ggml_w_f32_a,
        _ => unreachable!("unknown dtype {name}"),
    }
}

/// The generic block-format FFI shim `$shim` (`sk::block_matvec_raw` / `_batched_raw` /
/// `_fused_raw`) for block format `$f`: every GGUF block format runs one kernel family
/// (the decode block's MMVQ lanes, the prefill block's tiled GEMM), selected by code.
macro_rules! block_shim {
    ($shim:ident, $f:ident) => {
        sk::$shim::<{ sk::BlockFmt::$f as i32 }>
    };
}

fn gpu_matvec_for(name: &str) -> GpuMatvecRaw {
    match name {
        "q8_0" => block_shim!(block_matvec_raw, Q8_0),
        "q4_0" => block_shim!(block_matvec_raw, Q4_0),
        "q4_k" => block_shim!(block_matvec_raw, Q4K),
        "q5_k" => block_shim!(block_matvec_raw, Q5K),
        "q6_k" => block_shim!(block_matvec_raw, Q6K),
        "iq4_nl" => block_shim!(block_matvec_raw, Iq4Nl),
        "iq4_xs" => block_shim!(block_matvec_raw, Iq4Xs),
        "iq1_s" => block_shim!(block_matvec_raw, Iq1S),
        "iq1_m" => block_shim!(block_matvec_raw, Iq1M),
        "iq2_xxs" => block_shim!(block_matvec_raw, Iq2Xxs),
        "iq2_xs" => block_shim!(block_matvec_raw, Iq2Xs),
        "iq2_s" => block_shim!(block_matvec_raw, Iq2S),
        "iq3_xxs" => block_shim!(block_matvec_raw, Iq3Xxs),
        "iq3_s" => block_shim!(block_matvec_raw, Iq3S),
        "ptq1_0" => sk::matvec_ptq1_0_packed_f32_usm_raw,
        "mxfp4" => sk::matvec_mxfp4_packed_f32_usm_raw,
        "mxfp6" => sk::matvec_mxfp6_packed_f32_usm_raw,
        "mxfp8" => sk::matvec_mxfp8_packed_f32_usm_raw,
        "q5_0" => block_shim!(block_matvec_raw, Q5_0),
        "q4_1" => block_shim!(block_matvec_raw, Q4_1),
        "q5_1" => block_shim!(block_matvec_raw, Q5_1),
        "q2_k" => block_shim!(block_matvec_raw, Q2K),
        "q3_k" => block_shim!(block_matvec_raw, Q3K),
        "q8_k" => sk::matvec_q8_k_packed_f32_usm_raw,
        "pq2_0" => sk::matvec_pq2_0_packed_f32_usm_raw,
        _ => unreachable!("unknown dtype {name}"),
    }
}

/// The batched (prefill) packed-matvec kernel for `name`, or `None` for a
/// format that has only the single-row kernel (so the batched prefill path
/// falls to CPU). Drives the `matvecb:` probes — the ONLY parity coverage of
/// the batched kernels (the matvec probes above exercise the single-row path).
fn gpu_matvec_batched_for(name: &str) -> Option<GpuMatvecBatchedRaw> {
    Some(match name {
        "q8_0" => block_shim!(block_batched_raw, Q8_0),
        "q4_0" => block_shim!(block_batched_raw, Q4_0),
        "q4_k" => block_shim!(block_batched_raw, Q4K),
        "q5_k" => block_shim!(block_batched_raw, Q5K),
        "q6_k" => block_shim!(block_batched_raw, Q6K),
        "iq4_nl" => block_shim!(block_batched_raw, Iq4Nl),
        "iq4_xs" => block_shim!(block_batched_raw, Iq4Xs),
        "iq1_s" => block_shim!(block_batched_raw, Iq1S),
        "iq1_m" => block_shim!(block_batched_raw, Iq1M),
        "iq2_xxs" => block_shim!(block_batched_raw, Iq2Xxs),
        "iq2_xs" => block_shim!(block_batched_raw, Iq2Xs),
        "iq2_s" => block_shim!(block_batched_raw, Iq2S),
        "iq3_xxs" => block_shim!(block_batched_raw, Iq3Xxs),
        "iq3_s" => block_shim!(block_batched_raw, Iq3S),
        "ptq1_0" => sk::matvec_ptq1_0_packed_f32_batched_usm_raw,
        "q5_0" => block_shim!(block_batched_raw, Q5_0),
        "q4_1" => block_shim!(block_batched_raw, Q4_1),
        "q5_1" => block_shim!(block_batched_raw, Q5_1),
        "q2_k" => block_shim!(block_batched_raw, Q2K),
        "q3_k" => block_shim!(block_batched_raw, Q3K),
        "q8_k" => sk::matvec_q8_k_packed_f32_batched_usm_raw,
        "pq2_0" => sk::matvec_pq2_0_packed_f32_batched_usm_raw,
        "mxfp4" => sk::matvec_mxfp4_packed_f32_batched_usm_raw,
        "mxfp6" => sk::matvec_mxfp6_packed_f32_batched_usm_raw,
        "mxfp8" => sk::matvec_mxfp8_packed_f32_batched_usm_raw,
        _ => return None,
    })
}

fn gpu_fused_for(name: &str) -> Option<GpuFusedRaw> {
    Some(match name {
        "q8_0" => block_shim!(block_fused_raw, Q8_0),
        "q4_k" => block_shim!(block_fused_raw, Q4K),
        "q5_k" => block_shim!(block_fused_raw, Q5K),
        "q6_k" => block_shim!(block_fused_raw, Q6K),
        "iq4_nl" => block_shim!(block_fused_raw, Iq4Nl),
        "iq4_xs" => block_shim!(block_fused_raw, Iq4Xs),
        "iq1_s" => block_shim!(block_fused_raw, Iq1S),
        "iq1_m" => block_shim!(block_fused_raw, Iq1M),
        "iq2_xxs" => block_shim!(block_fused_raw, Iq2Xxs),
        "iq2_xs" => block_shim!(block_fused_raw, Iq2Xs),
        "iq2_s" => block_shim!(block_fused_raw, Iq2S),
        "iq3_xxs" => block_shim!(block_fused_raw, Iq3Xxs),
        "iq3_s" => block_shim!(block_fused_raw, Iq3S),
        "q4_0" => block_shim!(block_fused_raw, Q4_0),
        "q4_1" => block_shim!(block_fused_raw, Q4_1),
        "q5_0" => block_shim!(block_fused_raw, Q5_0),
        "q5_1" => block_shim!(block_fused_raw, Q5_1),
        "q2_k" => block_shim!(block_fused_raw, Q2K),
        "q3_k" => block_shim!(block_fused_raw, Q3K),
        _ => return None,
    })
}

/// All probe names, in execution order. Attention probes go FIRST:
/// on backends where a later matvec kernel wedges the driver, the
/// attention verdicts are already banked (the parent survives either
/// way, but device resets can leave the driver flaky for a while).
fn probe_names() -> Vec<String> {
    let mut v = vec![
        "attn:decode_v1".to_string(),
        "attn:decode_v2".to_string(),
        "attn:decode_v3".to_string(),
        "attn:prefill_v1".to_string(),
        "attn:prefill_v3".to_string(),
    ];
    // Quantized-KV FlashAttention: the MXFP4/6/8 + NVFP4 flash decode +
    // prefill kernels (F32 Q/out, packed K/V dequantized on the fly) vs
    // the full-precision CPU reference. These are NOT driven by LAYOUTS
    // (that table's block bytes describe the *weight* matvec probes; the
    // KV blocks differ — e.g. NVFP4 is a 16-elem/9-byte KV block, not the
    // matvec layout) so they're listed from QUANT_KV_FORMATS explicitly.
    // Kept adjacent to the f32 attention probes so all attention verdicts
    // bank before the matvec families that can wedge the driver.
    for f in QUANT_KV_FORMATS {
        v.push(format!("attn:decode_{}", f.name));
    }
    for f in QUANT_KV_FORMATS {
        v.push(format!("attn:prefill_{}", f.name));
    }
    // Q8_0 + TQ KV flash (per-row-scale layouts; not QUANT_KV_FORMATS blocks).
    v.push("attn:decode_q8_0".to_string());
    v.push("attn:prefill_q8_0".to_string());
    v.push("attn:decode_tq".to_string());
    v.push("attn:prefill_tq".to_string());
    // Feature 1a: the WHOLE device-resident DECODE attention block (rmsnorm ->
    // q/k/v matvec -> RoPE -> f16-mirror write -> flash -> o matvec -> residual+
    // norm) as one in-order submit-chain, vs the CPU reference end to end. The one
    // orchestration probe that isn't covered by the per-op kernels above.
    v.push("attn:dev_resident_block_sycl".to_string());
    // The MoE decode FFN on the block's residual (`rsl_moe_ffn_usm`: every picked
    // expert's gate / up in one launch, their weighted downs summed into the residual in
    // another, a wider shared expert after them), vs the CPU reference, over several
    // format pairs. Backs `accel::sycl_moe_ffn_enabled`.
    v.push("moe:dev_ffn_sycl".to_string());
    v.push("moe:dev_prefill_sycl".to_string());
    // The device-resident PREFILL layer block (tiled GEMMs, batched qkv post into the
    // f16 mirror, flash prefill over it, SwiGLU FFN) over a chunk with a seeded history,
    // vs the CPU reference; two layers with the residual kept on the device must be
    // bit-identical to two with a host round trip. Backs
    // `accel::sycl_prefill_block_enabled` (with the `tune --dev-prefill` perf verdict).
    v.push("attn:dev_prefill_block_sycl".to_string());
    // The same block with its GEMMs in W8A8 (int8 activations, dp4a): graded against the
    // reference fed the same int8 round-tripped activations, and SLOW unless it beats the
    // f32 GEMMs at a 128-token chunk. Backs `accel::sycl_prefill_w8a8_enabled`.
    v.push("attn:dev_prefill_block_w8a8_sycl".to_string());
    // The prefill block's int8 GEMM for each other format with an int8 form (Q4_0 ..
    // IQ1_M): graded per format, so a format takes int8 in the block only where its own
    // GEMM matched the fair W8A8 reference AND beat the f32 tiled GEMM. Backs
    // `accel::sycl_prefill_w8a8_codes`.
    for l in LAYOUTS {
        if sycl_block_w8_code(l.name).is_some() {
            v.push(format!("gemm:w8a8_sycl:{}", l.name));
        }
    }
    // The DECODE matvecs on int8 activations, per block format (Q4_K / Q8_0 / Q6_K too):
    // graded vs the fair W8A8 reference, one matrix and the gate/up pair, and SLOW unless
    // faster than the f32 lanes at two decode shapes. Backs
    // `accel::sycl_decode_w8a8_codes` (the decode block, the hybrid forward's single rows,
    // the per-op single-row dispatch).
    for l in LAYOUTS {
        if sycl_block_code(l.name).is_some() {
            v.push(format!("matvec:w8a8_sycl:{}", l.name));
        }
    }
    // GPU paged attention (Phase E): the SYCL block-table flash-decode against a
    // whole-pool USM mirror via a SCATTERED block table, graded vs the CPU gather
    // + flash-decode reference. Backs `accel::dev_attn_paged_sycl_enabled`.
    v.push("attn:paged_decode_sycl".to_string());
    // B1/F2: the F32-precision residual/norm/activation USM fusions vs their
    // CPU references. These keep the residual stream in f32 (no F16 round-trip),
    // which is the correctness fix B1 lands. Small elementwise kernels — safe to
    // bank alongside the attention probes before the matvec families.
    v.push("fused:add_rmsnorm_f32".to_string());
    v.push("fused:rmsnorm_f32".to_string());
    v.push("fused:silu_mul_f32".to_string());
    // P6-fusions: the three forward-path fusions graded vs their two-op CPU
    // references (bit-tolerant f32). `rmsnorm_matvec` / `down_residual` are the
    // new single f32 kernels; `out_proj_norm` is the EXACT chained path the
    // `try_matvec_out_proj_add_rmsnorm_usm_f32` dispatcher runs (packed q4_k
    // matvec → add_rmsnorm_f32). Banked before the matvec families.
    v.push("fused:rmsnorm_matvec".to_string());
    v.push("fused:down_residual".to_string());
    v.push("fused:out_proj_norm".to_string());
    // B2 (Kindi rmsfold): the device-resident folded-projection chain
    // (`rmsnorm_f32_usm` → `hadamard_forward_usm`) vs CPU `rmsnorm_f32_row` then
    // `hadamard::hadamard_forward`. Banks `fused:rmsfold`.
    v.push("fused:rmsfold".to_string());
    // B2 (Kindi smfold): the device-resident FFN down-rotation chain
    // (`silu_mul_usm` → `hadamard_forward_usm`) vs CPU `silu_mul_f32` then
    // `hadamard::hadamard_forward`. Banks `fused:smfold`.
    v.push("fused:smfold".to_string());
    // P17: GPU Gated-DeltaNet chunked-prefill recurrence (the hybrid-model tok/s
    // ceiling) vs the CPU chunked reference. f32 end to end; banked before the
    // matvec families like the other small f32 USM kernels.
    v.push("ssm:delta_net".to_string());
    // The SYCL hybrid (qwen35) device forward's own kernels vs a CPU reference of the host
    // forward's arithmetic. Banks `hyb:dev_sycl`.
    v.push(rustllama_tuner::VERDICT_HYB_DEV_SYCL.to_string());
    for l in LAYOUTS {
        v.push(format!("matvec:{}", l.name));
    }
    // Batched (prefill) packed matvecs: the N>1 twin of the matvec probes
    // above. The single-row probes never touch these kernels, so this is
    // their only parity coverage. Only formats with a batched kernel
    // (`gpu_matvec_batched_for`) are listed; the rest fall to CPU on prefill.
    for l in LAYOUTS {
        if gpu_matvec_batched_for(l.name).is_some() {
            v.push(format!("matvecb:{}", l.name));
        }
    }
    for l in LAYOUTS {
        // Only the formats with a fused gate/up kernel (`gpu_fused_for`); the
        // rest (PTQ1_0, Q4_0, the legacy/K-quant/PQ/MXFP formats) have no fused
        // kernel — their FFN dispatch uses two separate single-row matvecs.
        if gpu_fused_for(l.name).is_some() {
            v.push(format!("fused:{}", l.name));
        }
    }
    // C-A: real-MoE-forward coherence probe per fused dtype — the per-expert FFN
    // (several experts, non-512 shapes, SwiGLU, routing sum) graded fused ≡
    // separate ≡ CPU. `accel::moe_gate_up_fused_enabled` ANDs this with the bare
    // `fused:` parity above, so the generic-GEMM pass alone can't re-enable the
    // 2026-09-06 incident path. Adjacent to `fused:` so both bank together.
    for l in LAYOUTS {
        if gpu_fused_for(l.name).is_some() {
            v.push(format!("moe:gate_up_coherent:{}", l.name));
        }
    }
    // XMX/DPAS bf16 tensor-core GEMM (Arc Xe-HPG / PVC Xe-HPC). SKIPs unless
    // the device is XMX-capable AND the DLL was built -DRSL_SYCL_XMX; on Iris
    // Xe (Xe-LP) it reports SKIP. Last so it banks after the matvec families.
    v.push("xmx:gemm".to_string());
    // F17 — IQ1_S GPU quant-ENCODER parity. The opt-in `RUSTLLAMA_IQ_GPU=1`
    // quantizer's 8-element delta grid search (`SyclIqEncoder`) vs the CPU
    // reference encoder on identical target blocks. Validates the GPU quantizer,
    // not a forward kernel; SKIPs cleanly when the `encoder` feature is off (slim
    // server build). No dispatch verdict reads it (the quantize path tries the
    // GPU encoder and falls back to CPU on error), so it's excluded from the
    // banked verdicts in `collect_sycl_verdicts`.
    v.push("encoder:iq1_s".to_string());
    // PP-0s — SYCL cross-device USM peer-copy transport. On a single SYCL GPU the
    // round-trip is src==dst (a device-local copy), validating the API + byte
    // fidelity; the real cross-device transfer runs the identical call on
    // multi-Arc/PVC HW. WRITE-BLIND. Banked by `collect_sycl_verdicts`.
    v.push("peer:copy_sycl".to_string());
    v
}

// ---------------------------------------------------------------
// Deterministic data generation
// ---------------------------------------------------------------

struct XorShift(u32);
impl XorShift {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn f32_pm(&mut self, scale: f32) -> f32 {
        ((self.next() >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0 * scale
    }
}

fn gen_quant_bytes(layout: &QuantLayout, rows: usize, k_dim: usize, seed: u32) -> Vec<u8> {
    assert_eq!(k_dim % layout.block_elems, 0);
    let blocks_per_row = k_dim / layout.block_elems;
    let row_bytes = blocks_per_row * layout.block_bytes;
    let mut rng = XorShift(seed | 1);
    let mut bytes: Vec<u8> = (0..rows * row_bytes)
        .map(|_| (rng.next() >> 13) as u8)
        .collect();
    // Stamp sane f16 scales so dequant magnitudes stay small + finite.
    for b in 0..rows * blocks_per_row {
        let off = b * layout.block_bytes;
        for (i, &s) in layout.f16_scales.iter().enumerate() {
            let val = 0.004 + 0.002 * ((b + i) % 5) as f32;
            bytes[off + s..off + s + 2].copy_from_slice(&half::f16::from_f32(val).to_le_bytes());
        }
        if layout.name == "mxfp4g" {
            // Type 39: the E8M0 scale byte at the block HEAD (2^-2 .. 2^2).
            bytes[off] = (125 + (b % 5)) as u8;
        } else if layout.name.starts_with("mxfp") {
            // OCP MX: one E8M0 scale byte at the block tail. Random fill
            // could leave it 0xFF (the E8M0 NaN); stamp a sane exponent
            // near 2^0 so block magnitudes stay O(1) and finite. For
            // mxfp8, also mask the two E4M3 NaN element encodings
            // (0x7F / 0xFF) that random bytes can produce — a NaN weight
            // would poison the cosine comparison for both backends.
            let scale_off = off + layout.block_bytes - 1;
            bytes[scale_off] = (125 + (b % 5)) as u8; // 2^-2 .. 2^2
            if layout.name == "mxfp8" {
                for byte in bytes[off..off + 32].iter_mut() {
                    if *byte == 0x7F || *byte == 0xFF {
                        *byte = 0x38;
                    }
                }
            }
        } else if layout.name == "q8_k" {
            // Q8_K's shared scale is a leading F32 (not f16); random bytes
            // there could be a huge/NaN float and poison the comparison.
            // Stamp a small sane magnitude so d·i8 stays O(1) and finite.
            let val = 0.004 + 0.002 * (b % 5) as f32;
            bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
        } else if layout.name == "nvfp4g" {
            // Four E4M3 run scales at the block head: 0x30..0x34 = 0.5 .. 1.0 (random bytes
            // could be the 0x7F / 0xFF NaN slot).
            for s in 0..4 {
                bytes[off + s] = 0x30 + ((b + s) % 5) as u8;
            }
        } else if layout.f16_scales.is_empty() {
            // IQ1_M: scales live packed inside the 8-byte scale words
            // (including the split f16 delta). A fixed moderate bit
            // pattern keeps the implied delta finite; the retry guard
            // below catches pathological combinations.
            let sc = layout.block_bytes - 8;
            for byte in bytes[off + sc..off + layout.block_bytes].iter_mut() {
                *byte = 0x32;
            }
        }
    }
    bytes
}

fn gen_x(k_dim: usize, seed: u32) -> Vec<f32> {
    let mut rng = XorShift(seed.wrapping_mul(2654435761) | 1);
    (0..k_dim).map(|_| rng.f32_pm(0.7)).collect()
}

/// Cosine similarity + worst relative error between GPU and CPU.
fn compare(gpu: &[f32], cpu: &[f32]) -> (f64, f64) {
    let mut dot = 0f64;
    let mut ng = 0f64;
    let mut nc = 0f64;
    let mut max_rel = 0f64;
    for (&g, &c) in gpu.iter().zip(cpu.iter()) {
        dot += g as f64 * c as f64;
        ng += (g as f64).powi(2);
        nc += (c as f64).powi(2);
        let rel = ((g - c).abs() as f64) / ((c.abs() as f64) + 1e-3);
        max_rel = max_rel.max(rel);
    }
    let cos = if ng == 0.0 || nc == 0.0 {
        // Both all-zero counts as agreement; one-sided zero doesn't.
        if ng == nc {
            1.0
        } else {
            0.0
        }
    } else {
        dot / (ng.sqrt() * nc.sqrt())
    };
    (cos, max_rel)
}

/// Worst absolute error relative to the reference's largest magnitude:
/// `max |g-c| / max |c|` (0 when both are all-zero). For outputs whose elements
/// span orders of magnitude, where `compare`'s per-element relative error is
/// dominated by near-zero references.
fn scale_err(gpu: &[f32], cpu: &[f32]) -> f64 {
    let mut worst = 0f64;
    let mut scale = 0f64;
    for (&g, &c) in gpu.iter().zip(cpu.iter()) {
        worst = worst.max((g - c).abs() as f64);
        scale = scale.max(c.abs() as f64);
    }
    if scale == 0.0 {
        if worst == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        worst / scale
    }
}

/// The INTERLEAVED-RoPE layout of half-split head-major data (the llama family's stored q
/// / k layout): within each `hd`-wide group of `unit`-element rows, row j·hd/2 + i moves to
/// 2i + j. `unit` = a packed weight row's bytes for a matrix, 1 for a bias / norm / K row.
fn rope_il_perm<T: Copy>(v: &[T], unit: usize, hd: usize) -> Vec<T> {
    let half = hd / 2;
    let mut out = v.to_vec();
    for r in 0..v.len() / unit {
        let d = r % hd;
        let dst = r - d + if d < half { 2 * d } else { 2 * (d - half) + 1 };
        out[dst * unit..(dst + 1) * unit].copy_from_slice(&v[r * unit..(r + 1) * unit]);
    }
    out
}

/// Absolute-error floor for the whole-layer / whole-block CUDA-graph grade.
/// Sits comfortably ABOVE the f32 device parallel-reduce noise floor (a few
/// 1e-4 per reduced element) and well BELOW any real kernel error, so a true
/// bug still fails while a near-zero-reference artifact passes.
const GRAPH_ALLCLOSE_ABS_TOL: f64 = 5e-3;

/// numpy-`allclose`-style grade for a WHOLE-LAYER / whole-BLOCK output
/// (attention + FFN) whose reference legitimately contains near-zero elements.
///
/// `compare()`'s bare `max_rel = max |g-c| / (|c| + 1e-3)` is a FALSE-POSITIVE
/// trap for these probes: one element with reference ≈ 0 and a ~1e-3 device-
/// reduce difference yields `rel ≈ 1e-3 / 1e-3 ≈ 0.999` even though `cos = 1.0`
/// proves the output is correct — exactly the `max_rel=0.9990` MISCOMPUTE seen
/// on real NVIDIA HW. Instead each element is graded with an absolute floor:
/// it is within tolerance iff `|g-c| <= abs_tol + rel_tol*|c|` (the numpy
/// `allclose` predicate). A genuine kernel bug still fails — a direction change
/// drops `cos`, and a large absolute error exceeds `abs_tol + rel_tol*|c|`.
///
/// Returns `(cos, every_within, worst_abs, worst_tol_frac)`:
///   - `cos` — cosine similarity (the caller still applies the per-probe bar),
///   - `every_within` — true iff EVERY element satisfies the allclose predicate,
///   - `worst_abs` — the largest `|g-c|` (a reportable absolute error),
///   - `worst_tol_frac` — the largest `|g-c| / (abs_tol + rel_tol*|c|)`: the
///     fraction of each element's tolerance budget actually used (`> 1.0` ⇒ out
///     of tolerance). `abs_tol > 0`, so the denominator is never zero.
///
/// Does NOT touch the shared [`compare`] used by every other probe.
fn allclose_grade(gpu: &[f32], cpu: &[f32], abs_tol: f64, rel_tol: f64) -> (f64, bool, f64, f64) {
    let mut dot = 0f64;
    let mut ng = 0f64;
    let mut nc = 0f64;
    let mut worst_abs = 0f64;
    let mut worst_tol_frac = 0f64;
    let mut every_within = true;
    for (&g, &c) in gpu.iter().zip(cpu.iter()) {
        let (g, c) = (g as f64, c as f64);
        dot += g * c;
        ng += g * g;
        nc += c * c;
        let abs = (g - c).abs();
        worst_abs = worst_abs.max(abs);
        let allowed = abs_tol + rel_tol * c.abs();
        if abs > allowed {
            every_within = false;
        }
        worst_tol_frac = worst_tol_frac.max(abs / allowed);
    }
    let cos = if ng == 0.0 || nc == 0.0 {
        if ng == nc {
            1.0
        } else {
            0.0
        }
    } else {
        dot / (ng.sqrt() * nc.sqrt())
    };
    (cos, every_within, worst_abs, worst_tol_frac)
}

// --- Probe-result recording (for `tune --validate-kernels`) -----------
//
// Both emit() (SYCL) and cu_emit() (CUDA) funnel every probe's verdict
// line through here. Normally recording is OFF and they just print. The
// `tune --validate-kernels` stage turns it ON around a probe run, then
// drains the recorded `(probe_name, status)` pairs into on-device
// auto-enable verdicts. No behavior change for `doctor --*-parity`.
thread_local! {
    static PROBE_REC: std::cell::RefCell<Option<Vec<(String, String)>>> =
        const { std::cell::RefCell::new(None) };
}

fn probe_rec_push(name: &str, verdict: &str) {
    PROBE_REC.with(|r| {
        if let Some(v) = r.borrow_mut().as_mut() {
            // Canonical verdict key: drop any "(W4A4)"-style presentational
            // suffix on the probe name (e.g. "gemm:mxfp8_tc(W8A8)") so the
            // recorded key matches the bare `rustllama_tuner::VERDICT_*`
            // constants the dispatch gates look up. The printed doctor line
            // keeps the full label.
            let key = name.split('(').next().unwrap_or(name).trim_end();
            v.push((key.to_string(), verdict.to_string()));
        }
    });
}

fn probe_rec_begin() {
    PROBE_REC.with(|r| *r.borrow_mut() = Some(Vec::new()));
}

fn probe_rec_take() -> Vec<(String, String)> {
    PROBE_REC.with(|r| r.borrow_mut().take().unwrap_or_default())
}

/// Map a probe status string to an auto-enable verdict: `Some(true)` =
/// matched the CPU reference (and, for a perf-gated probe, was also faster),
/// `Some(false)` = miscomputed, failed to run, or correct-but-not-faster
/// (`"SLOW"`) — all fail-closed, `None` = SKIP (capability absent — leave
/// unset so the gate's own capability check decides).
fn probe_status_to_verdict(status: &str) -> Option<bool> {
    match status {
        "OK" => Some(true),
        "MISCOMPUTE" | "KERNEL_ERR" | "SLOW" => Some(false),
        _ => None, // "SKIP" and anything unexpected
    }
}

/// Run the CUDA kernel parity probes and return per-probe auto-enable
/// verdicts (prints the same report as `doctor --cuda-parity`). Used by
/// `tune --validate-kernels` to populate the on-device verdict cache.
pub fn collect_cuda_verdicts() -> anyhow::Result<Vec<(String, Option<bool>)>> {
    probe_rec_begin();
    let r = run_cuda_parity();
    let recorded = probe_rec_take();
    r?;
    Ok(recorded
        .into_iter()
        .map(|(name, status)| (name, probe_status_to_verdict(&status)))
        .collect())
}

/// Run the Metal (MLX) kernel parity probes and return per-probe auto-enable
/// verdicts (prints the same report as `doctor --metal-parity`). Used by
/// `tune --validate-kernels` so metal verdicts (e.g. `attn:paged_decode_mlx`)
/// are banked like the CUDA/SYCL ones — closing the gap where metal CORRECTNESS
/// verdicts had no validate-kernels collector. Off Apple every probe SKIPs (no
/// Metal device) → no verdict recorded → nothing persisted (inert). In-process
/// (the Metal harness is not subprocessed).
pub fn collect_metal_verdicts() -> anyhow::Result<Vec<(String, Option<bool>)>> {
    probe_rec_begin();
    let r = run_metal_parity();
    let recorded = probe_rec_take();
    r?;
    Ok(recorded
        .into_iter()
        .map(|(name, status)| (name, probe_status_to_verdict(&status)))
        .collect())
}

/// The CPU W·A8 probes (`k::q8act::validate`), printed as they run: per format, correct vs
/// the fair W8A8 reference, the decode-shaped matvec and the prefill-shaped GEMM each timed
/// against the f32 path. Returns the format's name with its verdict.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn cpu_w8a8_probes() -> Vec<(&'static str, Option<k::q8act::Verdict>)> {
    k::q8act::Fmt::ALL
        .iter()
        .map(|&f| {
            let name = format!("cpu:w8a8:{}", f.name());
            let v = k::q8act::validate(f);
            let off = |pass: bool| if pass { "" } else { "  -> stays off" };
            match v {
                None => println!("  {name:<24} SKIP        no int8-dot ISA on this CPU"),
                Some(v) => {
                    println!(
                        "  {name:<24} {:<11} matvec: w8a8 {:.0} us vs f32 {:.0} us ({:.2}x){}",
                        if v.correct { "OK" } else { "MISCOMPUTE" },
                        v.w8a8_us,
                        v.f32_us,
                        v.f32_us / v.w8a8_us.max(1e-9),
                        off(v.pass())
                    );
                    println!(
                        "  {:<24} {:<11} gemm:   w8a8 {:.0} us vs f32 {:.0} us ({:.2}x){}",
                        format!("cpu:w8a8_gemm:{}", f.name()),
                        "",
                        v.gemm_w8a8_us,
                        v.gemm_f32_us,
                        v.gemm_f32_us / v.gemm_w8a8_us.max(1e-9),
                        off(v.gemm_pass())
                    );
                }
            }
            (f.name(), v)
        })
        .collect()
}

/// `cpu:w8a8:<fmt>` (matvec) and `cpu:w8a8_gemm:<fmt>` (prefill GEMM) verdicts for `tune
/// --validate-kernels`: each ON only where the int8 kernel matches the fair W8A8 reference
/// AND beat the f32 path on this CPU; SKIP (no verdict, off) where the ISA is absent.
pub fn collect_cpu_verdicts() -> Vec<(String, Option<bool>)> {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        cpu_w8a8_probes()
            .into_iter()
            .flat_map(|(n, v)| {
                [
                    (format!("cpu:w8a8:{n}"), v.map(|v| v.pass())),
                    (format!("cpu:w8a8_gemm:{n}"), v.map(|v| v.gemm_pass())),
                ]
            })
            .collect()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Vec::new()
    }
}

/// Run the SYCL XMX/DPAS GEMM parity probe and return its verdict. Empty
/// when there is no usable SYCL device (no verdict recorded → XMX stays
/// off). WRITE-BLIND note: in-process here (no XMX HW in play); if a real
/// XMX device ever risks DEVICE_LOST this should move to the subprocess
/// model the other SYCL probes use.
pub fn collect_xmx_verdict() -> Vec<(String, Option<bool>)> {
    let stream = match sk::create_stream(0) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    probe_rec_begin();
    probe_xmx(&stream, "xmx:gemm", Instant::now());
    probe_rec_take()
        .into_iter()
        .map(|(name, status)| (name, probe_status_to_verdict(&status)))
        .collect()
}

/// P5b — bank the `sampler:gpu` verdict: ON only where the GPU sampler chain
/// both MATCHES the CPU sampler AND is FASTER. Runs in-process (like
/// [`collect_xmx_verdict`]); returns empty off SYCL (no verdict → the sampler
/// stays on CPU). Replaces the removed `RUSTLLAMA_SAMPLER_GPU` env gate.
///
/// Correctness: the whole-vocab temp+softmax kernel vs the CPU reference, plus
/// the argmax kernel vs a scalar argmax. Perf: the GPU temp+softmax+argmax (what
/// a greedy sample runs) vs the CPU path over a realistic vocab. The per-kernel
/// host wrappers transfer per call (the engine's `SamplerGpuContext` keeps logits
/// resident across the chain), so this perf read is CONSERVATIVE — it biases
/// toward OFF, never toward wrongly enabling a slow path (fail-closed).
pub fn collect_sampler_gpu_verdict() -> Vec<(String, Option<bool>)> {
    let stream = match sk::create_stream(0) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let key = rustllama_tuner::VERDICT_SAMPLER_GPU.to_string();
    const VOCAB: usize = 32_000;
    let base = gen_x(VOCAB, 0x5A17);
    let inv_temp = 1.0f32 / 0.7;
    // Correctness #1: GPU temp+softmax vs CPU reference.
    let mut cpu = base.clone();
    k::fused_temp_softmax_inplace(&mut cpu, inv_temp);
    let mut gpu = base.clone();
    match sk::sampler_temp_softmax_host(&stream, &mut gpu, inv_temp) {
        Ok(()) => {}
        // No sampler kernel on this device → SKIP (capability absent).
        Err(_) => return vec![(key, None)],
    }
    let (cos, max_rel) = compare(&gpu, &cpu);
    let softmax_ok = cos > 0.999 && max_rel < 0.02;
    // Correctness #2: GPU argmax vs scalar argmax (over the softmaxed probs).
    let cpu_argmax = cpu
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0);
    let argmax_ok = matches!(sk::sampler_argmax_host(&stream, &cpu), Ok(idx) if idx == cpu_argmax);
    if !(softmax_ok && argmax_ok) {
        return vec![(key, Some(false))];
    }
    // Perf: GPU temp+softmax+argmax vs the CPU equivalent over the same vocab.
    const ITERS: usize = 50;
    let t0 = Instant::now();
    for _ in 0..ITERS {
        let mut c = base.clone();
        k::fused_temp_softmax_inplace(&mut c, inv_temp);
        let _ = c.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    }
    let t_cpu = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    for _ in 0..ITERS {
        let mut g = base.clone();
        if sk::sampler_temp_softmax_host(&stream, &mut g, inv_temp).is_ok() {
            let _ = sk::sampler_argmax_host(&stream, &g);
        }
    }
    let t_gpu = t1.elapsed().as_secs_f64();
    let faster = t_gpu < t_cpu;
    let status = if faster { "OK" } else { "SLOW" };
    emit(
        &key,
        status,
        &format!(
            "cos={cos:.6} gpu={:.2}ms cpu={:.2}ms",
            t_gpu * 1e3,
            t_cpu * 1e3
        ),
    );
    vec![(key, Some(faster))]
}

/// P6 — bank the `kv:usm` verdict: ON only on a DEDICATED SYCL GPU (Arc/PVC)
/// where keeping the KV cache in a persistent USM-resident buffer across
/// decodes is BOTH correct AND faster than re-staging it from host each call.
/// Gates `llama_arch::try_open_usm_kv_stream` (the `VERDICT_KV_USM` reader).
///
/// HW-gated (fail-closed): on an integrated iGPU (Iris Xe), Apple, CUDA, or no
/// SYCL, [`rustllama_engine::sycl_dedicated_vram_bytes`] is `None` and we SKIP
/// (no verdict) — USM there is host-backed, so there is no per-decode H2D to
/// avoid and the host-KV path is already optimal. This is the exact reason a
/// raw-bandwidth micro-bench was rejected: it would mis-read the win. WRITE-
/// BLIND: no discrete Intel GPU here, so this SKIPs locally; the A/B + verdict
/// are validated on a real Arc/PVC.
///
/// A/B: the SAME `flash_attn_decode_usm` kernel runs over a KV cache that is
/// (A) allocated USM-resident ONCE and reused each iteration, vs (B) re-
/// allocated + re-uploaded from host every iteration — so B pays the per-
/// decode KV migration/H2D that A avoids (on a dGPU; on an iGPU shared USM is
/// host memory, so A≈B — a second, implicit fail-closed guard under the HW
/// gate). Correctness: A's output vs the CPU reference (cos/max_rel, as the
/// `attn:decode_*` probes). Perf: A-loop < B-loop. Bank ON only if correct AND
/// faster; else `Some(false)` (fail-closed).
pub fn collect_kv_usm_verdict() -> Vec<(String, Option<bool>)> {
    let key = rustllama_tuner::VERDICT_KV_USM.to_string();
    // HW gate — dedicated SYCL VRAM only (Some ⇒ Arc/PVC; None ⇒ iGPU / no SYCL).
    if rustllama_engine::sycl_dedicated_vram_bytes().is_none() {
        return vec![(key, None)];
    }
    let stream = match sk::create_stream(0) {
        Ok(s) => s,
        Err(_) => return vec![(key, None)],
    };

    // Synthesize KV + query at the real target-model attention geometry.
    let kv_elems = AT_KV_HEADS * AT_MAX_CTX * AT_HEAD_DIM;
    let mut rng = XorShift(0xC0FFEE11);
    let fill_kv = |rng: &mut XorShift| -> Vec<f32> {
        let mut v = vec![0f32; kv_elems];
        for h in 0..AT_KV_HEADS {
            for t in 0..AT_KV_LEN {
                for d in 0..AT_HEAD_DIM {
                    v[(h * AT_MAX_CTX + t) * AT_HEAD_DIM + d] = rng.f32_pm(0.6);
                }
            }
        }
        v
    };
    let kcache = fill_kv(&mut rng);
    let vcache = fill_kv(&mut rng);
    let q: Vec<f32> = (0..AT_HEADS * AT_HEAD_DIM)
        .map(|_| rng.f32_pm(0.6))
        .collect();
    // Full-attn passthrough (no window / softcap) — isolates the KV-residency
    // effect from the windowed/softcap paths graded elsewhere.
    let (window, softcap) = (0u32, 0.0f32);

    // CPU reference.
    let mut cpu_out = vec![0f32; AT_HEADS * AT_HEAD_DIM];
    k::gqa_attention_one_step_capped_windowed(
        &q,
        &kcache,
        &vcache,
        &mut cpu_out,
        AT_HEADS,
        AT_KV_HEADS,
        AT_HEAD_DIM,
        AT_MAX_CTX,
        AT_KV_LEN,
        window as usize,
        softcap,
    );

    // (A) persistent USM-resident buffers. q + out are reused across both
    // loops; only KV is re-staged in (B), isolating the KV transfer cost.
    let resident = (|| -> sk::Result<_> {
        let qb = to_f16_buf(&stream, &q)?;
        let kb = to_f16_buf(&stream, &kcache)?;
        let vb = to_f16_buf(&stream, &vcache)?;
        let ob = sk::SyclSharedBuffer::<u16>::alloc(&stream, AT_HEADS * AT_HEAD_DIM)?;
        Ok((qb, kb, vb, ob))
    })();
    let (qb, kb, vb, mut ob) = match resident {
        Ok(t) => t,
        Err(_) => return vec![(key, None)], // can't alloc → capability SKIP
    };

    let decode = |kb: &sk::SyclSharedBuffer<u16>,
                  vb: &sk::SyclSharedBuffer<u16>,
                  ob: &mut sk::SyclSharedBuffer<u16>|
     -> sk::Result<()> {
        sk::flash_attn_decode_usm(
            &stream,
            &qb,
            kb,
            vb,
            ob,
            AT_HEADS as u32,
            AT_KV_HEADS as u32,
            AT_HEAD_DIM as u32,
            AT_MAX_CTX as u32,
            AT_KV_LEN as u32,
            window,
            softcap,
        )
    };

    // Correctness: resident-path output vs CPU reference.
    if let Err(e) = decode(&kb, &vb, &mut ob) {
        emit(&key, "KERNEL_ERR", &format!("{e}"));
        return vec![(key, Some(false))];
    }
    let gpu_out: Vec<f32> = ob
        .as_slice()
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();
    let (cos, max_rel) = compare(&gpu_out, &cpu_out);
    if !(cos > 0.99 && max_rel < 0.05) {
        emit(
            &key,
            "MISCOMPUTE",
            &format!("cos={cos:.6} max_rel={max_rel:.4}"),
        );
        return vec![(key, Some(false))];
    }

    const ITERS: usize = 64;
    // Warm up (first dispatch pays JIT + initial migration).
    for _ in 0..4 {
        let _ = decode(&kb, &vb, &mut ob);
    }
    // Perf A: reuse the resident KV each iteration — only the kernel runs.
    let ta = Instant::now();
    for _ in 0..ITERS {
        let _ = decode(&kb, &vb, &mut ob);
    }
    let t_resident = ta.elapsed().as_secs_f64();

    // Perf B: re-stage KV (alloc + host→USM write) each iteration, then run
    // the same kernel — the per-decode KV transfer the resident buffer avoids.
    let tb = Instant::now();
    for _ in 0..ITERS {
        let restaged = (|| -> sk::Result<_> {
            let kb2 = to_f16_buf(&stream, &kcache)?;
            let vb2 = to_f16_buf(&stream, &vcache)?;
            Ok((kb2, vb2))
        })();
        let (kb2, vb2) = match restaged {
            Ok(t) => t,
            Err(_) => return vec![(key, None)],
        };
        let _ = decode(&kb2, &vb2, &mut ob);
    }
    let t_restage = tb.elapsed().as_secs_f64();

    let faster = t_resident < t_restage;
    let status = if faster { "OK" } else { "SLOW" };
    emit(
        &key,
        status,
        &format!(
            "cos={cos:.6} resident={:.2}ms restage={:.2}ms",
            t_resident * 1e3,
            t_restage * 1e3
        ),
    );
    vec![(key, Some(faster))]
}

/// Intel NPU compute-offload verdicts for `tune --validate-kernels`:
///   - `npu:matmul_f32` — CORRECTNESS: the NPU MatMul (Phase 5, OpenVINO) matched
///     the CPU reference (parity).
///   - `npu:faster_than_gpu` — PERF: the NPU beat the GPU/CPU at a representative
///     prefill GEMM (`rustllama_engine::npu_perf_probe`). Only measured
///     when the NPU is present AND correct (a slow or broken NPU shouldn't be
///     perf-ranked). The accel dispatch ANDs both, so the NPU auto-enables only
///     where it's correct AND the fastest matrix engine — the measured NPU-vs-GPU
///     decision that replaces the old hardcoded CUDA-first gate.
/// `None` (SKIP) on either when no NPU is present → nothing persisted → the
/// dispatch stays off (fail-closed).
pub fn collect_npu_verdict() -> Vec<(String, Option<bool>)> {
    // Intel (OpenVINO).
    let r = rustllama_npu::npu_matmul_parity();
    let correct = if r.supported { Some(r.pass) } else { None };
    let perf = if matches!(correct, Some(true)) {
        rustllama_engine::npu_perf_probe()
    } else {
        None
    };
    // AMD (ONNX Runtime + VitisAI). Mutually exclusive with Intel in practice;
    // both probed — the absent one SKIPs (None) and persists nothing.
    let amd = rustllama_npu::amd_npu_matmul_parity();
    let amd_correct = if amd.supported { Some(amd.pass) } else { None };
    let amd_perf = if matches!(amd_correct, Some(true)) {
        rustllama_engine::amd_npu_perf_probe()
    } else {
        None
    };
    vec![
        ("npu:matmul_f32".to_string(), correct),
        ("npu:faster_than_gpu".to_string(), perf),
        ("npu:amd_matmul_f32".to_string(), amd_correct),
        ("npu:amd_faster_than_gpu".to_string(), amd_perf),
    ]
}

fn emit(name: &str, verdict: &str, detail: &str) {
    probe_rec_push(name, verdict);
    // Single-line machine-readable protocol; the parent greps for it.
    println!("PARITY {name} {verdict} {detail}");
    let _ = std::io::stdout().flush();
}

// ---------------------------------------------------------------
// Child: run one probe and print its PARITY line.
// ---------------------------------------------------------------

pub fn run_probe(name: &str) -> anyhow::Result<()> {
    let stream = match sk::create_stream(0) {
        Ok(s) => s,
        Err(_) => {
            emit(name, "SKIP", "no-sycl-device");
            return Ok(());
        }
    };
    let started = Instant::now();
    let (kind, rest) = name
        .split_once(':')
        .ok_or_else(|| anyhow::anyhow!("bad probe name {name}"))?;
    match kind {
        "matvec" => match rest.strip_prefix("w8a8_sycl:") {
            Some(dt) => probe_block_mv_w8a8(&stream, name, dt, started),
            None => probe_matvec(&stream, name, rest, started),
        },
        "matvecb" => probe_matvec_batched(&stream, name, rest, started),
        "gemm" => match rest.strip_prefix("w8a8_sycl:") {
            Some(dt) => probe_block_gemm_w8a8(&stream, name, dt, started),
            None => emit(name, "SKIP", "unknown-gemm-probe"),
        },
        "fused" => probe_fused(&stream, name, rest, started),
        // C-A: `moe:gate_up_coherent:<dtype>` — real-MoE-forward coherence.
        "moe" => match rest.strip_prefix("gate_up_coherent:") {
            Some(dt) => probe_moe_gate_up_coherent(&stream, name, dt, started),
            None if rest == "dev_ffn_sycl" => probe_moe_ffn_sycl(&stream, name, started),
            None if rest == "dev_prefill_sycl" => probe_moe_prefill_sycl(&stream, name, started),
            None => emit(name, "SKIP", "unknown-moe-probe"),
        },
        "attn" => probe_attn(&stream, name, rest, started),
        "xmx" => probe_xmx(&stream, name, started),
        // P17: GPU DeltaNet chunked-prefill recurrence.
        "ssm" => probe_delta_net(&stream, name, rest, started),
        "hyb" => probe_hyb_sycl(&stream, name, started),
        // F17: IQ1_S GPU quant-encoder vs CPU reference.
        "encoder" => probe_iq_encoder(&stream, name, rest, started),
        // PP-0s: SYCL cross-device USM peer-copy transport.
        "peer" => probe_peer_copy_sycl(&stream, name, started),
        _ => anyhow::bail!("unknown probe kind {kind}"),
    }
    Ok(())
}

/// PP-0s — grade the SYCL peer-copy transport: round-trip a buffer through
/// `sycl_memcpy_peer` on this device and check byte fidelity. On one SYCL GPU
/// src==dst (device-local copy); the real cross-device transfer is validated on
/// multi-Arc/PVC HW. WRITE-BLIND.
fn probe_peer_copy_sycl(stream: &sk::SyclStream, name: &str, started: Instant) {
    let ms = started.elapsed().as_millis();
    match sk::peer_copy_self_check(stream) {
        None => emit(name, "SKIP", "usm-alloc-failed-or-no-sycl"),
        Some((passed, worst)) => emit(
            name,
            if passed { "OK" } else { "MISCOMPUTE" },
            &format!(
                "worst_abs={worst:.5} ms={ms} (single-GPU self-copy; cross-device USM on multi-GPU HW)"
            ),
        ),
    }
}

/// Model-realistic shape: the per-expert gate/up matvec of the target
/// MoE (512×2048) — the exact shape that produced DEVICE_LOST on
/// Level Zero for the IQ2/IQ3 families.
const MV_M: usize = 512;
const MV_K: usize = 2048;

/// Deterministic weights whose CPU-reference output is fully finite;
/// bumps the seed on pathological quant-bit combinations.
fn finite_ref(layout: &QuantLayout, cpu: CpuMatvec, x: &[f32]) -> Option<(Vec<u8>, Vec<f32>)> {
    for attempt in 0..8u32 {
        let w = gen_quant_bytes(layout, MV_M, MV_K, 0xC0FFEE ^ (attempt * 7919));
        let mut r = vec![0f32; MV_M];
        cpu(&w, x, &mut r, MV_M, MV_K);
        if r.iter().all(|v| v.is_finite()) {
            return Some((w, r));
        }
    }
    None
}

// ---------------------------------------------------------------
// C-A — real-MoE-forward coherence probe shapes/structure.
//
// The bare `fused:` probe grades ONE 512×2048 GEMM vs the CPU matvec. The
// 2026-09-06 token-soup incident was a FULL-MODEL MoE decode (Qwen3.6-35B,
// IQ2_XXS experts) — several experts per layer, non-512 `[d_ff, d_model]`
// shapes, the SwiGLU nonlinearity, routing-weighted summed. These constants
// reproduce that forward structure on-device so the coherence verdict exercises
// the path the model actually runs, not a generic single GEMM.
// ---------------------------------------------------------------

/// Realistic per-expert gate/up shapes `(d_ff rows = M, d_model cols = K)`,
/// deliberately NON-512 and spanning real MoE experts. `K` is a multiple of 256
/// so every K-quant (256-block) and legacy (32-block) fused format tiles.
const MOE_COH_SHAPES: &[(usize, usize)] = &[(768, 2048), (1536, 1024), (256, 1536)];
/// How many routed experts the coherence probe sums per shape (top-k structure).
const MOE_COH_EXPERTS: usize = 3;
/// Deterministic router weights for the summed experts. The absolute scale is
/// irrelevant to a cosine/relative grade; only that the sum mixes experts.
const MOE_COH_ROUTE_W: [f32; MOE_COH_EXPERTS] = [0.6, 0.3, 0.1];

/// SwiGLU gate activation: `silu(v) = v·sigmoid(v)` — the FFN nonlinearity the
/// fused gate output feeds through before the elementwise `·up`.
fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// GeGLU gate activation (the tanh form Gemma uses).
fn gelu_tanh(g: f32) -> f32 {
    0.5 * g * (1.0 + (0.797_884_6 * (g + 0.044_715 * g * g * g)).tanh())
}

/// Generate a quant weight tensor of shape `(m, k)` whose CPU-reference matvec
/// output over `x` is fully finite, bumping the seed on pathological quant-bit
/// combinations (the `(m, k)`-parametric twin of [`finite_ref`]). Returns the
/// packed bytes + the CPU reference output, or `None` after 8 failed attempts.
fn coh_gen_finite(
    layout: &QuantLayout,
    cpu: CpuMatvec,
    m: usize,
    k: usize,
    x: &[f32],
    seed: u32,
) -> Option<(Vec<u8>, Vec<f32>)> {
    for attempt in 0..8u32 {
        let w = gen_quant_bytes(layout, m, k, seed ^ (attempt.wrapping_mul(2654435761) | 1));
        let mut r = vec![0f32; m];
        cpu(&w, x, &mut r, m, k);
        if r.iter().all(|v| v.is_finite()) {
            return Some((w, r));
        }
    }
    None
}

/// Per-32 symmetric int8 round-trip of activations (scale = absmax/127, round-
/// to-nearest, clamp ±127), matching the CUDA int8 activation quant. The fair
/// reference for int8-activation kernels: because the integer tensor-core dot is
/// exact, dequantizing x back to f32 and running the normal f32-activation Q4_K
/// matvec reproduces the kernel's `d·sc·Σ(q·xq) − dmin·mn·Σxq` identity up to f32
/// accumulation order, so the probe grades kernel correctness — not quant loss.
fn int8_act_roundtrip(x: &[f32]) -> Vec<f32> {
    int8_act_roundtrip_by(x, 32)
}

/// [`int8_act_roundtrip`] with one scale a `group` elements (the generic-format W8A8
/// decode matvecs quantize per 128).
fn int8_act_roundtrip_by(x: &[f32], group: usize) -> Vec<f32> {
    let mut xr = vec![0f32; x.len()];
    for (bi, blk) in x.chunks(group).enumerate() {
        let amax = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let scale = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        for (j, &v) in blk.iter().enumerate() {
            let q = (v * inv).round().clamp(-127.0, 127.0);
            xr[bi * group + j] = q * scale;
        }
    }
    xr
}

/// F17 — IQ1_S SYCL GPU-ENCODER parity probe. Grades the GPU 8-element delta
/// grid search (`SyclIqEncoder::iq_8elt_delta_batched` — the opt-in
/// `RUSTLLAMA_IQ_GPU=1` quantizer behind the CLI `encoder` feature) against the
/// CPU reference encoder (`CpuFallbackEncoder`, the AVX2/scalar
/// `best_iq1s_grid_for_chunk`) on identical target blocks. Both maximize the SAME
/// objective — `dot²/norm` over the 2048-entry IQ1_S grid (`grid point + delta`)
/// — so a correct GPU search reaches each chunk's optimum. Graded on that
/// objective (the quant-optimality criterion, robust to a legitimate lowest-lane
/// tie-break picking an equally-good grid index) with the exact grid-index match
/// rate reported as detail. Validatable HERE on Iris Xe.
///
/// SKIPs when the `encoder` feature is off (slim server build) or no SYCL encoder
/// can be constructed. This proves the GPU quantizer ≡ the CPU quantizer; it is
/// NOT a forward-path kernel and banks no dispatch verdict.
#[cfg(feature = "encoder")]
fn probe_iq_encoder(_stream: &sk::SyclStream, name: &str, rest: &str, started: Instant) {
    use rustllama_gguf::iq_gpu::{CpuFallbackEncoder, Iq8EltDeltaPick, IqGpuEncoder};
    if rest != "iq1_s" {
        emit(name, "SKIP", "unknown-encoder-probe");
        return;
    }
    // The GPU encoder owns its own SYCL queue + the uploaded IQ1_S grid; build it
    // on device 0 (the same device `_stream` enumerated). A construction failure
    // (no Intel SYCL device, USM upload refused) is a clean SKIP.
    let gpu_enc = match sk::iq_encoder::SyclIqEncoder::new(0) {
        Ok(e) => e,
        Err(e) => {
            emit(name, "SKIP", &format!("no-gpu-encoder ({e})"));
            return;
        }
    };
    let cpu_enc = CpuFallbackEncoder;

    const N: usize = 256; // chunks per delta
                          // IQ1_M uses ±delta sub-block scaling; include a zero and an IQ1_S-style
                          // positive delta so the sweep exercises the sign of the grid offset.
    let deltas = [-0.0625f32, 0.0, 0.125];
    let zero = Iq8EltDeltaPick {
        grid_idx: 0,
        signed_score: 0.0,
        norm_sq: 0.0,
    };
    let mut obj_gpu: Vec<f32> = Vec::with_capacity(N * deltas.len());
    let mut obj_cpu: Vec<f32> = Vec::with_capacity(N * deltas.len());
    let mut idx_match = 0usize;
    let mut total = 0usize;
    for (di, &delta) in deltas.iter().enumerate() {
        let targets = gen_x(N * 8, 0xA1C0 ^ ((di as u32).wrapping_mul(2654435761) | 1));
        let mut g = vec![zero; N];
        let mut c = vec![zero; N];
        if let Err(e) = gpu_enc.iq_8elt_delta_batched(&targets, delta, &mut g) {
            emit(
                name,
                "KERNEL_ERR",
                &format!(
                    "gpu encode failed: {e} ms={}",
                    started.elapsed().as_millis()
                ),
            );
            return;
        }
        if cpu_enc
            .iq_8elt_delta_batched(&targets, delta, &mut c)
            .is_err()
        {
            emit(name, "KERNEL_ERR", "cpu reference encode failed");
            return;
        }
        for i in 0..N {
            let og = if g[i].norm_sq > 0.0 {
                g[i].signed_score * g[i].signed_score / g[i].norm_sq
            } else {
                0.0
            };
            let oc = if c[i].norm_sq > 0.0 {
                c[i].signed_score * c[i].signed_score / c[i].norm_sq
            } else {
                0.0
            };
            obj_gpu.push(og);
            obj_cpu.push(oc);
            if g[i].grid_idx == c[i].grid_idx {
                idx_match += 1;
            }
            total += 1;
        }
    }
    let (cos, max_rel) = compare(&obj_gpu, &obj_cpu);
    let ok = cos > 0.9999 && max_rel < 2e-3;
    let ms = started.elapsed().as_millis();
    emit(
        name,
        if ok { "OK" } else { "MISCOMPUTE" },
        &format!("idx_match={idx_match}/{total} cos={cos:.6} max_rel={max_rel:.5} ms={ms}"),
    );
}

/// `encoder` feature off (slim server build): the GPU IQ encoder isn't compiled
/// in, so the probe SKIPs cleanly.
#[cfg(not(feature = "encoder"))]
fn probe_iq_encoder(_stream: &sk::SyclStream, name: &str, _rest: &str, _started: Instant) {
    emit(name, "SKIP", "no-encoder-feature");
}

/// XMX/DPAS bf16 tensor-core GEMM probe. SKIP unless the device is XMX-capable
/// AND the DLL was built with the XMX path (`-DRSL_SYCL_XMX`; otherwise the host
/// wrapper's kernel returns -2 → Ok(false)). bf16 compute vs an f32 CPU
/// reference, so the gate is deliberately loose — it catches a wrong
/// joint_matrix fragment/scale layout (cos→0), not bf16 rounding.
/// `out[n*M + m] = Σ_k W[m,k]·x[n,k]`. WRITE-BLIND (no XMX GPU here); on-Arc
/// numbers settle the real tolerance.
fn probe_xmx(stream: &sk::SyclStream, name: &str, started: Instant) {
    if !sk::xmx_available(stream) {
        emit(name, "SKIP", "device-not-xmx-capable-or-no-xmx-build");
        return;
    }
    let (m, kd, n) = (64usize, 128usize, 16usize); // K % 16 (TK) == 0
    let w = gen_x(m * kd, 71);
    let x = gen_x(n * kd, 73);
    let mut cpu = vec![0f32; n * m];
    for ni in 0..n {
        for mi in 0..m {
            let mut acc = 0f32;
            for ki in 0..kd {
                acc += w[mi * kd + ki] * x[ni * kd + ki];
            }
            cpu[ni * m + mi] = acc;
        }
    }
    let mut gpu = vec![0f32; n * m];
    let res = sk::gemm_bf16_xmx_f32_host(stream, &w, &x, &mut gpu, m, kd, n);
    let ms = started.elapsed().as_millis();
    match res {
        Ok(true) => {
            let (cos, max_rel) = compare(&gpu, &cpu);
            let ok = cos > 0.98 && max_rel < 0.10;
            emit(
                name,
                if ok { "OK" } else { "MISCOMPUTE" },
                &format!("cos={cos:.6} max_rel={max_rel:.4} ms={ms}"),
            );
        }
        Ok(false) => emit(name, "SKIP", &format!("xmx-gemm-unavailable ms={ms}")),
        Err(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
    }
}

fn probe_matvec(stream: &sk::SyclStream, name: &str, dtype: &str, started: Instant) {
    let layout = LAYOUTS.iter().find(|l| l.name == dtype).expect("layout");
    let x = gen_x(MV_K, 42);
    let Some((w, cpu_out)) = finite_ref(layout, cpu_matvec_for(dtype), &x) else {
        emit(name, "SKIP", "no-finite-reference");
        return;
    };
    let (mut wb, mut xb, mut ob) = match (
        sk::SyclSharedBuffer::<u8>::alloc(stream, w.len()),
        sk::SyclSharedBuffer::<f32>::alloc(stream, MV_K),
        sk::SyclSharedBuffer::<f32>::alloc(stream, MV_M),
    ) {
        (Ok(a), Ok(b), Ok(c)) => (a, b, c),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    wb.as_mut_slice().copy_from_slice(&w);
    xb.as_mut_slice().copy_from_slice(&x);
    ob.as_mut_slice().fill(f32::NAN);
    let gpu = gpu_matvec_for(dtype);
    // SAFETY: all pointers are live USM allocations on `stream` of
    // the exact lengths the kernel derives from (m, k); the kernel
    // waits before returning.
    let res = unsafe {
        gpu(
            stream,
            wb.as_ptr(),
            xb.as_ptr(),
            ob.as_mut_ptr(),
            MV_M as u32,
            MV_K as u32,
            0,
        )
    };
    let ms = started.elapsed().as_millis();
    match res {
        Err(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
        Ok(()) => {
            let (cos, max_rel) = compare(ob.as_slice(), &cpu_out);
            let verdict = if cos > 0.999 && max_rel < 0.02 {
                "OK"
            } else {
                "MISCOMPUTE"
            };
            emit(
                name,
                verdict,
                &format!("cos={cos:.6} max_rel={max_rel:.4} ms={ms}"),
            );
        }
    }
}

/// Prefill micro-batch width for the batched-matvec probe. The accel.rs
/// batched-GEMM dispatch engages at `n >= 16`, so 16 is the realistic smallest
/// batch and keeps buffers modest (16×2048 f32 x, 16×512 f32 out).
const MV_N: usize = 16;

/// The SYCL prefill / decode blocks' weight code (`accel::sycl_block_weight_kind`) of a
/// format whose int8 prefill GEMM is graded per format — every block format past Q4_K /
/// Q8_0 / Q6_K.
fn sycl_block_w8_code(dtype: &str) -> Option<i32> {
    Some(match dtype {
        "q4_0" => 3,
        "q4_1" => 4,
        "q5_0" => 5,
        "q5_1" => 6,
        "iq4_nl" => 7,
        "iq4_xs" => 8,
        "q5_k" => 9,
        "q3_k" => 10,
        "q2_k" => 11,
        "iq3_s" => 12,
        "iq3_xxs" => 13,
        "iq2_xxs" => 14,
        "iq2_xs" => 15,
        "iq2_s" => 16,
        "iq1_s" => 17,
        "iq1_m" => 18,
        _ => return None,
    })
}

/// Every GGUF block format's code (`sk::BlockFmt`), for the generic block FFIs.
fn sycl_block_code(dtype: &str) -> Option<sk::BlockFmt> {
    sk::BlockFmt::ALL
        .iter()
        .copied()
        .find(|f| f.name() == dtype)
}

/// `matvec:w8a8_sycl:<fmt>` — the SYCL DECODE matvec on int8 activations for one format
/// (`block_mv_usm_raw` with `BLOCK_W8A8`: the input quantized once per 32 into 48-byte
/// records, the format's int8 words dotted by dp4a — the decode block's own launch).
/// LOSSY, so graded against the CPU matvec over the int8 round-tripped input (the fair
/// W8A8 reference), one matrix and the two-matrix (gate / up) form; then timed against
/// the f32 lanes at five decode shapes (a 4B model's K = 4096, a 0.6B's K = 1024 / 3072):
/// SLOW (verdict off) unless the int8 form is at least 3% faster summed AND no shape is
/// more than 2% slower.
fn probe_block_mv_w8a8(stream: &sk::SyclStream, name: &str, dtype: &str, started: Instant) {
    let (Some(fmt), Some(layout)) = (
        sycl_block_code(dtype),
        LAYOUTS.iter().find(|l| l.name == dtype),
    ) else {
        emit(name, "SKIP", "not-a-block-format");
        return;
    };
    let code = fmt.code();
    let cpu = cpu_matvec_for(dtype);
    let x = gen_x(MV_K, 44);
    let xr = int8_act_roundtrip(&x);
    let Some((w, ref0)) = finite_ref(layout, cpu, &xr) else {
        emit(name, "SKIP", "no-finite-reference");
        return;
    };
    let w1 = gen_quant_bytes(layout, MV_M, MV_K, 0xBEEF);
    let mut ref1 = vec![0f32; MV_M];
    cpu(&w1, &xr, &mut ref1, MV_M, MV_K);
    if !ref1.iter().all(|v| v.is_finite()) {
        emit(name, "SKIP", "no-finite-reference");
        return;
    }
    let (mut wb, mut w1b, mut xb, mut ob, mut o1b) = match (
        sk::SyclSharedBuffer::<u8>::alloc(stream, w.len()),
        sk::SyclSharedBuffer::<u8>::alloc(stream, w1.len()),
        sk::SyclSharedBuffer::<f32>::alloc(stream, MV_K),
        sk::SyclSharedBuffer::<f32>::alloc(stream, MV_M),
        sk::SyclSharedBuffer::<f32>::alloc(stream, MV_M),
    ) {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    wb.as_mut_slice().copy_from_slice(&w);
    w1b.as_mut_slice().copy_from_slice(&w1);
    xb.as_mut_slice().copy_from_slice(&x);
    let flags = sk::BLOCK_W8A8 | sk::BLOCK_WAIT;
    let mut worst_cos = 1f64;
    let mut worst_nerr = 0f64;
    for pair in [false, true] {
        ob.as_mut_slice().fill(f32::NAN);
        o1b.as_mut_slice().fill(f32::NAN);
        // SAFETY: live USM allocations on `stream` sized (M,K) / K / M; the call waits.
        let r = unsafe {
            sk::block_mv_usm_raw(
                stream,
                code,
                wb.as_ptr(),
                if pair { w1b.as_ptr() } else { std::ptr::null() },
                xb.as_ptr(),
                ob.as_mut_ptr(),
                if pair {
                    o1b.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                MV_M as u32,
                MV_K as u32,
                flags,
            )
        };
        match r {
            Ok(true) => {}
            Ok(false) => {
                emit(name, "KERNEL_ERR", &format!("declined pair={pair}"));
                return;
            }
            Err(e) => {
                emit(name, "KERNEL_ERR", &format!("{e} pair={pair}"));
                return;
            }
        }
        let mut grade = |g: &[f32], c: &[f32]| {
            let (cos, _) = compare(g, c);
            worst_cos = worst_cos.min(cos);
            worst_nerr = worst_nerr.max(scale_err(g, c));
        };
        grade(ob.as_slice(), &ref0);
        if pair {
            grade(o1b.as_slice(), &ref1);
        }
    }
    // A rounding tie can land one activation code apart from the reference's, so the
    // grade is near-exact, not bit-exact (as the prefill GEMM's).
    let correct = worst_cos > 0.99999 && worst_nerr < 2e-3;
    // perf: each shape best of 3 rounds of 16 queued launches + one waiting launch. The
    // shapes span a 4B model's (K 4096) and a 0.6B's (K 1024 / 3072): at a short row the
    // activation quantization's launch is a larger share, and Q5_K, 3% faster summed over
    // the two K = 4096 shapes alone, decoded Qwen3-0.6B Q5_K 8-23% SLOWER on the Iris Xe.
    // As the CUDA `matvec:gen_w8a8` rule: >= 3% faster summed, no shape > 2% slower.
    let mut f32_ms = 0f64;
    let mut w8_ms = 0f64;
    let mut worst_shape = 0f64;
    let mut per_shape = String::new();
    for (m, k) in [
        (4096usize, 4096usize),
        (1024, 4096),
        (2048, 1024),
        (3072, 1024),
        (1024, 3072),
    ] {
        let wbig = gen_quant_bytes(layout, m, k, 0x5EED);
        let (mut wb, mut xb, mut ob) = match (
            sk::SyclSharedBuffer::<u8>::alloc(stream, wbig.len()),
            sk::SyclSharedBuffer::<f32>::alloc(stream, k),
            sk::SyclSharedBuffer::<f32>::alloc(stream, m),
        ) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            _ => {
                emit(name, "KERNEL_ERR", "usm-alloc-failed (perf)");
                return;
            }
        };
        wb.as_mut_slice().copy_from_slice(&wbig);
        xb.as_mut_slice().copy_from_slice(&gen_x(k, 45));
        // SAFETY: live USM allocations on `stream` sized (m,k) / k / m; the last call of
        // each round waits, so nothing queued outlives the buffers.
        let mut call = |f: i32| unsafe {
            sk::block_mv_usm_raw(
                stream,
                code,
                wb.as_ptr(),
                std::ptr::null(),
                xb.as_ptr(),
                ob.as_mut_ptr(),
                std::ptr::null_mut(),
                m as u32,
                k as u32,
                f,
            )
            .unwrap_or(false)
        };
        let mut time = |w8: i32| -> Option<f64> {
            if !call(w8 | sk::BLOCK_WAIT) {
                return None;
            }
            let mut best = f64::MAX;
            for _ in 0..3 {
                let t = Instant::now();
                for _ in 0..16 {
                    if !call(w8) {
                        return None;
                    }
                }
                if !call(w8 | sk::BLOCK_WAIT) {
                    return None;
                }
                best = best.min(t.elapsed().as_secs_f64() * 1e3 / 17.0);
            }
            Some(best)
        };
        match (time(0), time(sk::BLOCK_W8A8)) {
            (Some(a), Some(b)) => {
                f32_ms += a;
                w8_ms += b;
                worst_shape = worst_shape.max(b / a);
                per_shape.push_str(&format!(" {m}x{k}:{:.3}", b / a));
            }
            _ => {
                let ms = started.elapsed().as_millis();
                emit(
                    name,
                    "KERNEL_ERR",
                    &format!("timing run failed m={m} ms={ms}"),
                );
                return;
            }
        }
    }
    let ms = started.elapsed().as_millis();
    let verdict = if !correct {
        "MISCOMPUTE"
    } else if w8_ms < 0.97 * f32_ms && worst_shape <= 1.02 {
        "OK"
    } else {
        "SLOW"
    };
    emit(
        name,
        verdict,
        &format!(
            "cos={worst_cos:.6} scale_err={worst_nerr:.2e} f32_ms={f32_ms:.4} w8a8_ms={w8_ms:.4} w8/f32{per_shape} ms={ms}"
        ),
    );
}

/// `gemm:w8a8_sycl:<fmt>` — the SYCL prefill block's int8 GEMM for one format: the
/// activations quantized per 32, dp4a dots over the format's int8 codes
/// (`rsl_block_gemm_probe_usm`, the block's own launch). LOSSY, so graded against the
/// CPU matvec over the int8 round-tripped activations (the fair W8A8 reference) at a
/// 16-token and a 128-token chunk, then timed against the f32 tiled GEMM at 128 tokens:
/// SLOW (verdict off) unless it is faster.
fn probe_block_gemm_w8a8(stream: &sk::SyclStream, name: &str, dtype: &str, started: Instant) {
    const N: usize = 128;
    let (Some(code), Some(layout)) = (
        sycl_block_w8_code(dtype),
        LAYOUTS.iter().find(|l| l.name == dtype),
    ) else {
        emit(name, "SKIP", "no-int8-form");
        return;
    };
    let cpu = cpu_matvec_for(dtype);
    let x = gen_x(N * MV_K, 43);
    let xr = int8_act_roundtrip(&x);
    let Some((w, _)) = finite_ref(layout, cpu, &xr[0..MV_K]) else {
        emit(name, "SKIP", "no-finite-reference");
        return;
    };
    let mut cpu_out = vec![0f32; N * MV_M];
    for n in 0..N {
        let xn = &xr[n * MV_K..(n + 1) * MV_K];
        cpu(&w, xn, &mut cpu_out[n * MV_M..(n + 1) * MV_M], MV_M, MV_K);
    }
    if !cpu_out.iter().all(|v| v.is_finite()) {
        emit(name, "SKIP", "no-finite-reference");
        return;
    }
    let (mut wb, mut xb, mut ob) = match (
        sk::SyclSharedBuffer::<u8>::alloc(stream, w.len()),
        sk::SyclSharedBuffer::<f32>::alloc(stream, N * MV_K),
        sk::SyclSharedBuffer::<f32>::alloc(stream, N * MV_M),
    ) {
        (Ok(a), Ok(b), Ok(c)) => (a, b, c),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    wb.as_mut_slice().copy_from_slice(&w);
    xb.as_mut_slice().copy_from_slice(&x);
    // SAFETY (every call below): three live USM allocations on `stream` sized (M,K) /
    // (N,K) / (N,M); the call derives its extents from (m, k, n <= N) and waits.
    let run = |ob: &mut sk::SyclSharedBuffer<f32>, n: usize, w8a8: bool, iters: u32| unsafe {
        sk::block_gemm_probe_usm_raw(
            stream,
            code,
            wb.as_ptr(),
            xb.as_ptr(),
            ob.as_mut_ptr(),
            MV_M as u32,
            MV_K as u32,
            n as u32,
            w8a8,
            iters,
        )
    };
    let mut worst_cos = 1f64;
    let mut worst_nerr = 0f64;
    for n in [16usize, N] {
        ob.as_mut_slice().fill(f32::NAN);
        match run(&mut ob, n, true, 1) {
            Ok(true) => {}
            Ok(false) => {
                emit(name, "KERNEL_ERR", &format!("declined n={n}"));
                return;
            }
            Err(e) => {
                emit(name, "KERNEL_ERR", &format!("{e} n={n}"));
                return;
            }
        }
        let (g, c) = (&ob.as_slice()[..n * MV_M], &cpu_out[..n * MV_M]);
        let (cos, _) = compare(g, c);
        worst_cos = worst_cos.min(cos);
        worst_nerr = worst_nerr.max(scale_err(g, c));
    }
    // A rounding tie can land one activation code apart from the reference's
    // (1/d vs 127/max), so the grade is near-exact, not bit-exact.
    let correct = worst_cos > 0.99999 && worst_nerr < 2e-3;
    // perf: best of 3 rounds of 8 back-to-back runs each (the int8 side includes its
    // activation quantization, as in the block)
    let time = |ob: &mut sk::SyclSharedBuffer<f32>, w8a8: bool| -> Option<f64> {
        let _ = run(ob, N, w8a8, 1).ok()?;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            if !run(ob, N, w8a8, 8).ok()? {
                return None;
            }
            best = best.min(t.elapsed().as_secs_f64() * 1e3 / 8.0);
        }
        Some(best)
    };
    let (f32_ms, w8_ms) = (time(&mut ob, false), time(&mut ob, true));
    let ms = started.elapsed().as_millis();
    let (Some(f32_ms), Some(w8_ms)) = (f32_ms, w8_ms) else {
        emit(name, "KERNEL_ERR", &format!("timing run failed ms={ms}"));
        return;
    };
    let verdict = if !correct {
        "MISCOMPUTE"
    } else if w8_ms < f32_ms {
        "OK"
    } else {
        "SLOW"
    };
    emit(
        name,
        verdict,
        &format!(
            "cos={worst_cos:.6} scale_err={worst_nerr:.2e} f32_ms={f32_ms:.3} w8a8_ms={w8_ms:.3} n={N} ms={ms}"
        ),
    );
}

/// Batched (prefill) packed-matvec probe: `out[n*M + m] = W[m,:]·x[n,:]` over N
/// activation rows in one launch, graded against the CPU matvec run per-row.
/// The single-row `probe_matvec` never touches the batched kernels, so this is
/// their only parity check.
fn probe_matvec_batched(stream: &sk::SyclStream, name: &str, dtype: &str, started: Instant) {
    let layout = LAYOUTS.iter().find(|l| l.name == dtype).expect("layout");
    let Some(gpu) = gpu_matvec_batched_for(dtype) else {
        emit(name, "SKIP", "no-batched-kernel");
        return;
    };
    let cpu = cpu_matvec_for(dtype);
    // N distinct activation rows; reuse finite_ref (on row 0) to pick a weight
    // whose CPU output is finite, then run the CPU reference for every row.
    let x = gen_x(MV_N * MV_K, 42);
    let Some((w, _)) = finite_ref(layout, cpu, &x[0..MV_K]) else {
        emit(name, "SKIP", "no-finite-reference");
        return;
    };
    let mut cpu_out = vec![0f32; MV_N * MV_M];
    for n in 0..MV_N {
        let xr = &x[n * MV_K..(n + 1) * MV_K];
        cpu(&w, xr, &mut cpu_out[n * MV_M..(n + 1) * MV_M], MV_M, MV_K);
    }
    if !cpu_out.iter().all(|v| v.is_finite()) {
        emit(name, "SKIP", "no-finite-reference");
        return;
    }
    let (mut wb, mut xb, mut ob) = match (
        sk::SyclSharedBuffer::<u8>::alloc(stream, w.len()),
        sk::SyclSharedBuffer::<f32>::alloc(stream, MV_N * MV_K),
        sk::SyclSharedBuffer::<f32>::alloc(stream, MV_N * MV_M),
    ) {
        (Ok(a), Ok(b), Ok(c)) => (a, b, c),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    wb.as_mut_slice().copy_from_slice(&w);
    xb.as_mut_slice().copy_from_slice(&x);
    ob.as_mut_slice().fill(f32::NAN);
    // SAFETY: three live USM allocations on `stream` sized (M,K)/(N,K)/(N,M);
    // the kernel derives all extents from (m, k, n) and waits before returning.
    let res = unsafe {
        gpu(
            stream,
            wb.as_ptr(),
            xb.as_ptr(),
            ob.as_mut_ptr(),
            MV_M as u32,
            MV_K as u32,
            MV_N as u32,
            0,
        )
    };
    let ms = started.elapsed().as_millis();
    match res {
        Err(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
        Ok(()) => {
            let (cos, max_rel) = compare(ob.as_slice(), &cpu_out);
            let verdict = if cos > 0.999 && max_rel < 0.02 {
                "OK"
            } else {
                "MISCOMPUTE"
            };
            emit(
                name,
                verdict,
                &format!("cos={cos:.6} max_rel={max_rel:.4} ms={ms} n={MV_N}"),
            );
        }
    }
}

/// B1: parity for the fused residual-add + RMSNorm F32 kernel
/// (`rsl_add_rmsnorm_f32_usm`) vs the CPU reference (`add_inplace_f32` then
/// per-row `rmsnorm_f32_row`). F32 end-to-end — the fix for the f16 round-trip
/// that drifted the residual stream on every SYCL decode layer. Grades BOTH the
/// written-back residual (`hidden`) and the normalized output (`y_norm`).
fn probe_add_rmsnorm_f32(stream: &sk::SyclStream, name: &str, started: Instant) {
    const D: usize = 256;
    const N: usize = 3;
    const EPS: f32 = 1e-5;
    let total = N * D;
    let hidden = gen_x(total, 61);
    let branch = gen_x(total, 62);
    let w = gen_x(D, 63);
    let mut cpu_hidden = hidden.clone();
    k::add_inplace_f32(&mut cpu_hidden, &branch);
    let mut cpu_y = vec![0f32; total];
    for r in 0..N {
        k::rmsnorm_f32_row(
            &cpu_hidden[r * D..(r + 1) * D],
            &w,
            &mut cpu_y[r * D..(r + 1) * D],
            EPS,
        );
    }
    let bufs = (
        sk::SyclSharedBuffer::<f32>::alloc(stream, total),
        sk::SyclSharedBuffer::<f32>::alloc(stream, total),
        sk::SyclSharedBuffer::<f32>::alloc(stream, D),
        sk::SyclSharedBuffer::<f32>::alloc(stream, total),
    );
    let (mut hb, mut bb, mut wb, mut yb) = match bufs {
        (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    hb.as_mut_slice().copy_from_slice(&hidden);
    bb.as_mut_slice().copy_from_slice(&branch);
    wb.as_mut_slice().copy_from_slice(&w);
    yb.as_mut_slice().fill(f32::NAN);
    let res = sk::add_rmsnorm_f32_usm_raw(
        stream,
        hb.as_mut_ptr(),
        bb.as_ptr(),
        wb.as_ptr(),
        yb.as_mut_ptr(),
        N as u32,
        D as u32,
        EPS,
    );
    let ms = started.elapsed().as_millis();
    match res {
        Err(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
        Ok(()) => {
            let (ch, rh) = compare(hb.as_slice(), &cpu_hidden);
            let (cy, ry) = compare(yb.as_slice(), &cpu_y);
            let (cos, max_rel) = (ch.min(cy), rh.max(ry));
            let verdict = if cos > 0.9999 && max_rel < 0.01 {
                "OK"
            } else {
                "MISCOMPUTE"
            };
            emit(
                name,
                verdict,
                &format!("cos={cos:.6} max_rel={max_rel:.4} ms={ms}"),
            );
        }
    }
}

/// F2: parity for the F32 RMSNorm USM kernel (`rsl_rmsnorm_f32_usm`) vs CPU
/// `rmsnorm_f32_row`. No f16 round-trip of the normalized activation.
fn probe_rmsnorm_f32(stream: &sk::SyclStream, name: &str, started: Instant) {
    const D: usize = 256;
    const N: usize = 3;
    const EPS: f32 = 1e-5;
    let total = N * D;
    let x = gen_x(total, 64);
    let w = gen_x(D, 65);
    let mut cpu_y = vec![0f32; total];
    for r in 0..N {
        k::rmsnorm_f32_row(
            &x[r * D..(r + 1) * D],
            &w,
            &mut cpu_y[r * D..(r + 1) * D],
            EPS,
        );
    }
    let bufs = (
        sk::SyclSharedBuffer::<f32>::alloc(stream, total),
        sk::SyclSharedBuffer::<f32>::alloc(stream, D),
        sk::SyclSharedBuffer::<f32>::alloc(stream, total),
    );
    let (mut xb, mut wb, mut yb) = match bufs {
        (Ok(a), Ok(b), Ok(c)) => (a, b, c),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    xb.as_mut_slice().copy_from_slice(&x);
    wb.as_mut_slice().copy_from_slice(&w);
    yb.as_mut_slice().fill(f32::NAN);
    // SAFETY: three USM allocations on `stream`, sized above; kernel waits.
    let res = unsafe {
        sk::rmsnorm_f32_usm_raw(
            stream,
            xb.as_ptr(),
            wb.as_ptr(),
            yb.as_mut_ptr(),
            N as u32,
            D as u32,
            EPS,
        )
    };
    let ms = started.elapsed().as_millis();
    match res {
        Err(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
        Ok(()) => {
            let (cos, max_rel) = compare(yb.as_slice(), &cpu_y);
            let verdict = if cos > 0.9999 && max_rel < 0.01 {
                "OK"
            } else {
                "MISCOMPUTE"
            };
            emit(
                name,
                verdict,
                &format!("cos={cos:.6} max_rel={max_rel:.4} ms={ms}"),
            );
        }
    }
}

/// F2: parity for the F32 SwiGLU `silu(x)*y` USM kernel
/// (`rsl_silu_mul_f32_usm`) vs CPU `silu_mul_f32`. No f16 round-trip.
fn probe_silu_mul_f32(stream: &sk::SyclStream, name: &str, started: Instant) {
    const N: usize = 512;
    let x = gen_x(N, 66);
    let y = gen_x(N, 67);
    let mut cpu_out = vec![0f32; N];
    k::silu_mul_f32(&x, &y, &mut cpu_out);
    let bufs = (
        sk::SyclSharedBuffer::<f32>::alloc(stream, N),
        sk::SyclSharedBuffer::<f32>::alloc(stream, N),
        sk::SyclSharedBuffer::<f32>::alloc(stream, N),
    );
    let (mut xb, mut yb, mut ob) = match bufs {
        (Ok(a), Ok(b), Ok(c)) => (a, b, c),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    xb.as_mut_slice().copy_from_slice(&x);
    yb.as_mut_slice().copy_from_slice(&y);
    ob.as_mut_slice().fill(f32::NAN);
    // SAFETY: three USM allocations on `stream`, sized above; kernel waits.
    let res = unsafe {
        sk::silu_mul_f32_usm_raw(stream, xb.as_ptr(), yb.as_ptr(), ob.as_mut_ptr(), N as u32)
    };
    let ms = started.elapsed().as_millis();
    match res {
        Err(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
        Ok(()) => {
            let (cos, max_rel) = compare(ob.as_slice(), &cpu_out);
            let verdict = if cos > 0.9999 && max_rel < 0.01 {
                "OK"
            } else {
                "MISCOMPUTE"
            };
            emit(
                name,
                verdict,
                &format!("cos={cos:.6} max_rel={max_rel:.4} ms={ms}"),
            );
        }
    }
}

/// P17: the GPU Gated-DeltaNet chunked prefill (`rsl_delta_net_chunk_f32_usm`) vs the CPU
/// chunked reference (`delta_rule_prefill_chunked_with_chunk`), batched over all V-heads.
/// Grades BOTH the per-token outputs and the final recurrent state (the recurrence carries
/// state across chunks, so a boundary bug shows in the state even when the early tokens
/// look right), at a ragged shape (T = 100: three full 32-row chunks and a part one) and at
/// Qwen 3.5 4B's (32 heads, 128 x 128 state, 512 rows). PERF-gated: OK only where the GPU
/// call — the dispatch's own copies into and out of USM included — beats the CPU path the
/// forward runs otherwise (each head's chunked scan, heads across every core); on an
/// integrated GPU it may not, and the forward then stays on the CPU.
fn probe_delta_net(stream: &sk::SyclStream, name: &str, _rest: &str, started: Instant) {
    struct Case {
        h: usize,
        t: usize,
        qk: usize,
        vd: usize,
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        g: Vec<f32>,
        beta: Vec<f32>,
    }
    fn case(h: usize, t: usize, qk: usize, vd: usize, seed: u32) -> Case {
        // Head-major packed inputs, identical for CPU and GPU. q/k L2-normed per token (as
        // the real call site does before packing); g <= 0; beta in (0.1, 0.9).
        let mut q = gen_x(h * t * qk, seed);
        let mut k = gen_x(h * t * qk, seed + 1);
        let v = gen_x(h * t * vd, seed + 2);
        for row in 0..h * t {
            k::delta_net::l2norm_f32_inplace(&mut q[row * qk..(row + 1) * qk], 1e-6);
            k::delta_net::l2norm_f32_inplace(&mut k[row * qk..(row + 1) * qk], 1e-6);
        }
        let g = gen_x(h * t, seed + 3)
            .iter()
            .map(|x| -0.05 - 0.25 * x.abs())
            .collect();
        let beta = gen_x(h * t, seed + 4)
            .iter()
            .map(|x| 0.1 + 0.8 * x.abs())
            .collect();
        Case {
            h,
            t,
            qk,
            vd,
            q,
            k,
            v,
            g,
            beta,
        }
    }
    // The CPU path: each head's chunked scan, heads spread over the cores (the forward's
    // rayon split). Returns (out, state).
    fn cpu(c: &Case) -> (Vec<f32>, Vec<f32>) {
        let (h, t, qk, vd) = (c.h, c.t, c.qk, c.vd);
        let mut out = vec![0f32; h * t * vd];
        let mut state = vec![0f32; h * qk * vd];
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(h);
        let per = h.div_ceil(threads);
        std::thread::scope(|sc| {
            for ((hi, o), st) in out
                .chunks_mut(per * t * vd)
                .enumerate()
                .zip(state.chunks_mut(per * qk * vd))
            {
                sc.spawn(move || {
                    for (j, (oh, sh)) in
                        o.chunks_mut(t * vd).zip(st.chunks_mut(qk * vd)).enumerate()
                    {
                        let hd = hi * per + j;
                        k::delta_net::delta_rule_prefill_chunked(
                            &c.q[hd * t * qk..(hd + 1) * t * qk],
                            &c.k[hd * t * qk..(hd + 1) * t * qk],
                            &c.v[hd * t * vd..(hd + 1) * t * vd],
                            &c.g[hd * t..(hd + 1) * t],
                            &c.beta[hd * t..(hd + 1) * t],
                            sh,
                            oh,
                            t,
                            qk,
                            vd,
                        );
                    }
                });
            }
        });
        (out, state)
    }
    // The GPU call as the dispatch makes it: seven USM buffers, the inputs copied in, the
    // kernel, the outputs copied out. Returns (out, state).
    fn gpu(stream: &sk::SyclStream, c: &Case) -> Result<(Vec<f32>, Vec<f32>), String> {
        let (h, t, qk, vd) = (c.h, c.t, c.qk, c.vd);
        let bufs = (
            sk::SyclSharedBuffer::<f32>::alloc(stream, h * t * qk),
            sk::SyclSharedBuffer::<f32>::alloc(stream, h * t * qk),
            sk::SyclSharedBuffer::<f32>::alloc(stream, h * t * vd),
            sk::SyclSharedBuffer::<f32>::alloc(stream, h * t),
            sk::SyclSharedBuffer::<f32>::alloc(stream, h * t),
            sk::SyclSharedBuffer::<f32>::alloc(stream, h * qk * vd),
            sk::SyclSharedBuffer::<f32>::alloc(stream, h * t * vd),
        );
        let (mut qb, mut kb, mut vb, mut gb, mut bb, mut sb, mut ob) = match bufs {
            (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f), Ok(gg)) => (a, b, c, d, e, f, gg),
            _ => return Err("usm-alloc-failed".into()),
        };
        qb.as_mut_slice().copy_from_slice(&c.q);
        kb.as_mut_slice().copy_from_slice(&c.k);
        vb.as_mut_slice().copy_from_slice(&c.v);
        gb.as_mut_slice().copy_from_slice(&c.g);
        bb.as_mut_slice().copy_from_slice(&c.beta);
        sb.as_mut_slice().fill(0.0); // state starts at zero
        ob.as_mut_slice().fill(f32::NAN);
        // SAFETY: seven USM allocations on `stream`, sized above; the kernel waits.
        unsafe {
            sk::delta_net_chunk_f32_usm_raw(
                stream,
                qb.as_ptr(),
                kb.as_ptr(),
                vb.as_ptr(),
                gb.as_ptr(),
                bb.as_ptr(),
                sb.as_mut_ptr(),
                ob.as_mut_ptr(),
                h as u32,
                t as u32,
                qk as u32,
                vd as u32,
                0,
            )
        }
        .map_err(|e| format!("{e}"))?;
        Ok((ob.as_slice().to_vec(), sb.as_slice().to_vec()))
    }
    let mut cos_min = 1.0f64;
    let mut rel_max = 0.0f64;
    let (mut cpu_ms, mut gpu_ms) = (0.0f64, 0.0f64);
    for (ci, c) in [case(4, 100, 64, 64, 71), case(32, 512, 128, 128, 81)]
        .iter()
        .enumerate()
    {
        let (cpu_out, cpu_state) = cpu(c);
        let (gpu_out, gpu_state) = match gpu(stream, c) {
            Ok(r) => r,
            Err(e) => {
                let ms = started.elapsed().as_millis();
                emit(name, "KERNEL_ERR", &format!("{e} ms={ms}"));
                return;
            }
        };
        let (co, ro) = compare(&gpu_out, &cpu_out);
        let (cs, rs) = compare(&gpu_state, &cpu_state);
        cos_min = cos_min.min(co.min(cs));
        rel_max = rel_max.max(ro.max(rs));
        if ci == 1 {
            // best of 3 each, after the run above warmed both
            let (mut bc, mut bg) = (f64::MAX, f64::MAX);
            for _ in 0..3 {
                let t0 = Instant::now();
                let _ = cpu(c);
                bc = bc.min(t0.elapsed().as_secs_f64() * 1e3);
                let t0 = Instant::now();
                let _ = gpu(stream, c);
                bg = bg.min(t0.elapsed().as_secs_f64() * 1e3);
            }
            cpu_ms = bc;
            gpu_ms = bg;
        }
    }
    let ms = started.elapsed().as_millis();
    let verdict = if !(cos_min > 0.999 && rel_max < 0.02) {
        "MISCOMPUTE"
    } else if gpu_ms < cpu_ms {
        "OK"
    } else {
        "SLOW"
    };
    emit(
        name,
        verdict,
        &format!(
            "cos={cos_min:.6} max_rel={rel_max:.4} cpu_ms={cpu_ms:.2} gpu_ms={gpu_ms:.2} ms={ms}"
        ),
    );
}

/// A backend's hybrid (qwen35) forward kernels, for [`hyb_kernel_check`]: buffers the host
/// reads after [`sync`](HybProbeDev::sync), and the ops queued on the device.
trait HybProbeDev {
    type F;
    type H;
    fn up(&self, v: &[f32]) -> Result<Self::F, String>;
    fn up16(&self, v: &[u16]) -> Result<Self::H, String>;
    fn fp(b: &Self::F) -> *const f32;
    fn fm(b: &mut Self::F) -> *mut f32;
    fn hp(b: &Self::H) -> *const u16;
    fn hm(b: &mut Self::H) -> *mut u16;
    fn read(b: &Self::F) -> Vec<f32>;
    fn read16(b: &Self::H) -> Vec<u16>;
    /// The chunked delta rule's scratch floats for these shapes; 0 = no chunked form.
    fn delta_floats(&self, n: usize, n_v: usize, qk: usize) -> usize;
    /// Wait for what was queued.
    fn sync(&self) -> Result<(), String>;
    /// The causal conv + SiLU; `dims`: n, c, k.
    unsafe fn conv(
        &self,
        x: *const f32,
        w: *const f32,
        st: *mut f32,
        out: *mut f32,
        dims: [usize; 3],
    ) -> Result<(), String>;
    /// The delta rule; `io`: qkv, alpha, beta, ssm_a, dt bias in; `dims`: n, n_v, n_qk, qk,
    /// row width, vd; `chunk_min` > 0: the chunked form (scratch `scr`) from that many rows.
    #[allow(clippy::too_many_arguments)]
    unsafe fn delta(
        &self,
        io: [*const f32; 5],
        st: *mut f32,
        o: *mut f32,
        dims: [usize; 6],
        scr: *mut f32,
        scr_n: usize,
        chunk_min: usize,
    ) -> Result<(), String>;
    /// `o = rmsnorm(o) w silu(z)`; `dims`: rows, width.
    unsafe fn gated(
        &self,
        o: *mut f32,
        z: *const f32,
        w: *const f32,
        dims: [usize; 2],
        eps: f32,
    ) -> Result<(), String>;
    /// The attention post; `inp`: qg, k, v, q norm (or null), k norm (or null), inv freq;
    /// `out`: q, K staging, V staging; `dims`: sst, shs, n, nh, nkv, hd, rd, cap, pos0.
    unsafe fn post(
        &self,
        inp: [*const f32; 6],
        out: [*mut f32; 3],
        mirrors: [*mut u16; 2],
        dims: [usize; 9],
        eps: f32,
    ) -> Result<(), String>;
    /// `a *= sigmoid(gate)`; `dims`: n, nh, hd.
    unsafe fn gate(&self, a: *mut f32, qg: *const f32, dims: [usize; 3]) -> Result<(), String>;
    /// Causal attention over f16 mirrors; `dims`: nh, nkv, hd, cap, pos0, n.
    unsafe fn attn(
        &self,
        q: *const f32,
        mirrors: [*const u16; 2],
        out: *mut f32,
        dims: [usize; 6],
    ) -> Result<(), String>;
}

/// The hybrid (qwen35) device forward's own kernels against a CPU reference written from the
/// host forward's arithmetic, on random inputs: the causal conv + SiLU (output and the
/// carried state), the gated delta rule a row at a time and, where the backend has it, as
/// 32-row chunks (every output row and the final state; one row, a tail chunk, several
/// chunks; key dims 128 and 64), the gated RMSNorm, the attention's q / k / v post (head
/// norms, the partial RoPE, the f16 mirror rows and the f32 staging), the output gate and
/// causal attention over the f16 mirrors (prefill rows and a decode row, GQA). Then the
/// delta rule timed at Qwen3.5-4B's shape over 256 rows (per row, and chunked where the
/// backend has it) — reported, not gated. Returns the worst cosine, the worst scale error
/// and the timing line. Shared by `hyb:dev_sycl` and `hyb:dev_mlx`.
fn hyb_kernel_check<D: HybProbeDev>(dev: &D) -> Result<(f64, f64, String), String> {
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }
    fn silu(x: f32) -> f32 {
        x * sigmoid(x)
    }
    fn softplus(x: f32) -> f32 {
        if x > 20.0 {
            x
        } else if x < -20.0 {
            x.exp()
        } else {
            (1.0 + x.exp()).ln()
        }
    }
    fn unf16(v: &[u16]) -> Vec<f32> {
        v.iter()
            .map(|&x| half::f16::from_bits(x).to_f32())
            .collect()
    }
    // The worst (cos, scale error) over every compared pair.
    let mut cos_min = 1.0f64;
    let mut err_max = 0.0f64;
    let mut note = |g: &[f32], c: &[f32]| {
        cos_min = cos_min.min(compare(g, c).0);
        err_max = err_max.max(scale_err(g, c));
    };
    // --- conv + SiLU (K 4 and 2; a chunk shorter than K - 1 rows) ---------------------
    for &(n, c, kk, seed) in &[
        (77usize, 96usize, 4usize, 401u32),
        (2, 40, 4, 411),
        (33, 64, 2, 421),
    ] {
        let x = gen_x(n * c, seed);
        let w = gen_x(c * kk, seed + 1);
        let st0 = gen_x((kk - 1) * c, seed + 2);
        let mut cpu_out = vec![0f32; n * c];
        let mut cpu_st = st0.clone();
        for ch in 0..c {
            let mut win: Vec<f32> = (0..kk - 1).map(|k| st0[k * c + ch]).collect();
            for t in 0..n {
                let xt = x[t * c + ch];
                let mut acc = 0f32;
                for k in 0..kk - 1 {
                    acc += w[ch * kk + k] * win[k];
                }
                acc += w[ch * kk + kk - 1] * xt;
                cpu_out[t * c + ch] = silu(acc);
                win.remove(0);
                win.push(xt);
            }
            for k in 0..kk - 1 {
                cpu_st[k * c + ch] = win[k];
            }
        }
        let (xb, wb, mut sb, mut ob) = (
            dev.up(&x)?,
            dev.up(&w)?,
            dev.up(&st0)?,
            dev.up(&vec![f32::NAN; n * c])?,
        );
        // SAFETY: device buffers of the sizes the op reads / writes.
        unsafe {
            dev.conv(
                D::fp(&xb),
                D::fp(&wb),
                D::fm(&mut sb),
                D::fm(&mut ob),
                [n, c, kk],
            )?
        };
        dev.sync()?;
        note(&D::read(&ob), &cpu_out);
        note(&D::read(&sb), &cpu_st);
    }
    // --- the gated delta rule: per row and chunked ------------------------------------
    // (rows, v heads, key heads, key dim, value dim, seed)
    let cases: [(usize, usize, usize, usize, usize, u32); 4] = [
        (1, 4, 2, 128, 64, 431),
        (77, 4, 2, 128, 64, 441),
        (100, 6, 3, 64, 32, 451),
        (200, 4, 4, 128, 128, 461),
    ];
    for &(n, n_v, n_qk, qk, vd, seed) in &cases {
        let qb_w = n_qk * qk;
        let cw = 2 * qb_w + n_v * vd;
        let qkv: Vec<f32> = gen_x(n * cw, seed).iter().map(|x| x * 2.0).collect();
        let al = gen_x(n * n_v, seed + 1);
        let be: Vec<f32> = gen_x(n * n_v, seed + 2).iter().map(|x| x * 4.0).collect();
        let ssm_a: Vec<f32> = gen_x(n_v, seed + 3)
            .iter()
            .map(|x| -(0.05 + 2.8 * (x + 0.7)))
            .collect();
        let dt = gen_x(n_v, seed + 4);
        let st0: Vec<f32> = gen_x(n_v * qk * vd, seed + 5)
            .iter()
            .map(|x| x * 0.3)
            .collect();
        // CPU: the host forward's per-row arithmetic (f64 accumulation).
        let mut s = st0.clone();
        let mut cpu_o = vec![0f32; n * n_v * vd];
        for t in 0..n {
            let row = &qkv[t * cw..(t + 1) * cw];
            for h in 0..n_v {
                let kh = h % n_qk;
                let qv = &row[kh * qk..(kh + 1) * qk];
                let kv = &row[qb_w + kh * qk..qb_w + (kh + 1) * qk];
                let qn = 1.0 / (qv.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                let kn = 1.0 / (kv.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                let qs: Vec<f32> = qv.iter().map(|x| x * qn / (qk as f32).sqrt()).collect();
                let ks: Vec<f32> = kv.iter().map(|x| x * kn).collect();
                let g = (ssm_a[h] * softplus(al[t * n_v + h] + dt[h])).exp();
                let b = sigmoid(be[t * n_v + h]);
                let sh = &mut s[h * qk * vd..(h + 1) * qk * vd];
                sh.iter_mut().for_each(|x| *x *= g);
                for j in 0..vd {
                    let sk_j: f64 = (0..qk).map(|i| sh[i * vd + j] as f64 * ks[i] as f64).sum();
                    let vt = (row[2 * qb_w + h * vd + j] - sk_j as f32) * b;
                    for i in 0..qk {
                        sh[i * vd + j] += ks[i] * vt;
                    }
                    let o: f64 = (0..qk).map(|i| sh[i * vd + j] as f64 * qs[i] as f64).sum();
                    cpu_o[(t * n_v + h) * vd + j] = o as f32;
                }
            }
        }
        for chunk_min in [0usize, 1] {
            let scr_need = dev.delta_floats(n, n_v, qk);
            if chunk_min > 0 && scr_need == 0 {
                continue;
            }
            let scr_n = scr_need.max(1);
            let (qb, ab, bb, sab, dtb) = (
                dev.up(&qkv)?,
                dev.up(&al)?,
                dev.up(&be)?,
                dev.up(&ssm_a)?,
                dev.up(&dt)?,
            );
            let (mut sb, mut ob, mut scr) = (
                dev.up(&st0)?,
                dev.up(&vec![f32::NAN; n * n_v * vd])?,
                dev.up(&vec![0f32; scr_n])?,
            );
            // SAFETY: device buffers of the sizes the op reads / writes.
            unsafe {
                dev.delta(
                    [D::fp(&qb), D::fp(&ab), D::fp(&bb), D::fp(&sab), D::fp(&dtb)],
                    D::fm(&mut sb),
                    D::fm(&mut ob),
                    [n, n_v, n_qk, qk, cw, vd],
                    D::fm(&mut scr),
                    scr_n,
                    chunk_min,
                )?
            };
            dev.sync()?;
            note(&D::read(&ob), &cpu_o);
            note(&D::read(&sb), &s);
        }
    }
    // --- gated RMSNorm ---------------------------------------------------------------
    {
        let (rows, width, eps) = (37usize, 128usize, 1e-6f32);
        let o = gen_x(rows * width, 471);
        let z = gen_x(rows * width, 472);
        let w = gen_x(width, 473);
        let mut cpu = o.clone();
        for r in 0..rows {
            let x = &mut cpu[r * width..(r + 1) * width];
            let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / width as f32 + eps).sqrt();
            for i in 0..width {
                x[i] = x[i] * inv * w[i] * silu(z[r * width + i]);
            }
        }
        let (mut ob, zb, wb) = (dev.up(&o)?, dev.up(&z)?, dev.up(&w)?);
        // SAFETY: device buffers of the sizes the op reads / writes.
        unsafe { dev.gated(D::fm(&mut ob), D::fp(&zb), D::fp(&wb), [rows, width], eps)? };
        dev.sync()?;
        note(&D::read(&ob), &cpu);
    }
    // --- attention q / k / v post + output gate (Qwen3.5's 256-wide heads, rope 64) ----
    for &(n, pos0, norms) in &[(5usize, 3usize, true), (1, 40, true), (9, 0, false)] {
        let (nh, nkv, hd, rd, cap, eps) = (4usize, 2usize, 256usize, 64usize, 64usize, 1e-6f32);
        let qg = gen_x(n * nh * 2 * hd, 481);
        let kx = gen_x(n * nkv * hd, 482);
        let vx = gen_x(n * nkv * hd, 483);
        let qn: Vec<f32> = gen_x(hd, 484).iter().map(|x| 1.0 + x).collect();
        let kn: Vec<f32> = gen_x(hd, 485).iter().map(|x| 1.0 + x).collect();
        let inv: Vec<f32> = (0..rd / 2)
            .map(|i| 1e7f32.powf(-(2.0 * i as f32) / rd as f32))
            .collect();
        let post = |src: &[f32], nw: Option<&[f32]>, pos: usize| -> Vec<f32> {
            let mut x = src.to_vec();
            if let Some(w) = nw {
                let ss = x.iter().map(|v| v * v).sum::<f32>();
                let r = 1.0 / (ss / hd as f32 + eps).sqrt();
                for i in 0..hd {
                    x[i] = x[i] * r * w[i];
                }
            }
            let h = rd / 2;
            let y = x.clone();
            for i in 0..h {
                let a = pos as f32 * inv[i];
                let (sn, cs) = a.sin_cos();
                x[i] = y[i] * cs - y[i + h] * sn;
                x[i + h] = y[i] * sn + y[i + h] * cs;
            }
            x
        };
        let (mut cq, mut ckm, mut cvm, mut ckst) = (
            vec![0f32; n * nh * hd],
            vec![0f32; nkv * cap * hd],
            vec![0f32; nkv * cap * hd],
            vec![0f32; 2 * n * nkv * hd],
        );
        for r in 0..n {
            for j in 0..nh {
                let s0 = (r * nh + j) * 2 * hd;
                let y = post(&qg[s0..s0 + hd], norms.then_some(&qn[..]), pos0 + r);
                cq[(r * nh + j) * hd..(r * nh + j + 1) * hd].copy_from_slice(&y);
            }
            for j in 0..nkv {
                let s0 = (r * nkv + j) * hd;
                let y = post(&kx[s0..s0 + hd], norms.then_some(&kn[..]), pos0 + r);
                let mo = (j * cap + pos0 + r) * hd;
                for i in 0..hd {
                    // the mirrors hold f16: compare at f16
                    ckm[mo + i] = half::f16::from_f32(y[i]).to_f32();
                    cvm[mo + i] = half::f16::from_f32(vx[s0 + i]).to_f32();
                    // staging: K head-major [nkv][n][hd], V n nkv hd after
                    ckst[(j * n + r) * hd + i] = y[i];
                    ckst[n * nkv * hd + (j * n + r) * hd + i] = vx[s0 + i];
                }
            }
        }
        let (qgb, kb, vb, qnb, knb, ib) = (
            dev.up(&qg)?,
            dev.up(&kx)?,
            dev.up(&vx)?,
            dev.up(&qn)?,
            dev.up(&kn)?,
            dev.up(&inv)?,
        );
        let mut qo = dev.up(&vec![f32::NAN; n * nh * hd])?;
        let mut stg = dev.up(&vec![f32::NAN; 2 * n * nkv * hd])?;
        let mut km = dev.up16(&vec![0u16; nkv * cap * hd])?;
        let mut vm = dev.up16(&vec![0u16; nkv * cap * hd])?;
        let kst = D::fm(&mut stg);
        let null = std::ptr::null();
        // SAFETY: device buffers of the sizes the op reads / writes (the staging 2 n nkv hd).
        unsafe {
            dev.post(
                [
                    D::fp(&qgb),
                    D::fp(&kb),
                    D::fp(&vb),
                    if norms { D::fp(&qnb) } else { null },
                    if norms { D::fp(&knb) } else { null },
                    D::fp(&ib),
                ],
                [D::fm(&mut qo), kst, kst.add(n * nkv * hd)],
                [D::hm(&mut km), D::hm(&mut vm)],
                [hd, n * hd, n, nh, nkv, hd, rd, cap, pos0],
                eps,
            )?
        };
        // The output gate over the post's q rows (as attention output stand-ins).
        let mut cgate = cq.clone();
        for r in 0..n {
            for j in 0..nh {
                for i in 0..hd {
                    cgate[(r * nh + j) * hd + i] *= sigmoid(qg[(r * nh + j) * 2 * hd + hd + i]);
                }
            }
        }
        dev.sync()?;
        note(&D::read(&qo), &cq);
        note(&D::read(&stg), &ckst);
        note(&unf16(&D::read16(&km)), &ckm);
        note(&unf16(&D::read16(&vm)), &cvm);
        // SAFETY: as above.
        unsafe { dev.gate(D::fm(&mut qo), D::fp(&qgb), [n, nh, hd])? };
        dev.sync()?;
        note(&D::read(&qo), &cgate);
    }
    // --- causal attention over the f16 mirrors (GQA; prefill rows and a decode row) ----
    // (rows, start position, q heads, kv heads, head dim, seed)
    for &(n, pos0, nh, nkv, hd, seed) in &[
        (5usize, 20usize, 8usize, 2usize, 256usize, 501u32),
        (1, 40, 8, 2, 256, 511),
        (37, 0, 4, 4, 128, 521),
    ] {
        let cap = 64usize;
        let q = gen_x(n * nh * hd, seed);
        let to16 = |v: Vec<f32>| -> Vec<u16> {
            v.iter()
                .map(|&x| half::f16::from_f32(x).to_bits())
                .collect()
        };
        let kh = to16(gen_x(nkv * cap * hd, seed + 1));
        let vh = to16(gen_x(nkv * cap * hd, seed + 2));
        let (kr, vr) = (unf16(&kh), unf16(&vh));
        let scale = 1.0 / (hd as f64).sqrt();
        let g = nh / nkv;
        let mut cpu = vec![0f32; n * nh * hd];
        for r in 0..n {
            let nk = pos0 + r + 1;
            for h in 0..nh {
                let kvh = h / g;
                let qr = &q[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                let sc: Vec<f64> = (0..nk)
                    .map(|t| {
                        let kt = &kr[(kvh * cap + t) * hd..(kvh * cap + t + 1) * hd];
                        (0..hd).map(|i| qr[i] as f64 * kt[i] as f64).sum::<f64>() * scale
                    })
                    .collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let sum: f64 = ex.iter().sum();
                for i in 0..hd {
                    let a: f64 = (0..nk)
                        .map(|t| ex[t] * vr[(kvh * cap + t) * hd + i] as f64)
                        .sum();
                    cpu[(r * nh + h) * hd + i] = (a / sum) as f32;
                }
            }
        }
        let (qb, kb, vb) = (dev.up(&q)?, dev.up16(&kh)?, dev.up16(&vh)?);
        let mut ob = dev.up(&vec![f32::NAN; n * nh * hd])?;
        // SAFETY: device buffers of the sizes the op reads / writes.
        unsafe {
            dev.attn(
                D::fp(&qb),
                [D::hp(&kb), D::hp(&vb)],
                D::fm(&mut ob),
                [nh, nkv, hd, cap, pos0, n],
            )?
        };
        dev.sync()?;
        note(&D::read(&ob), &cpu);
    }
    // --- timing: the delta rule at Qwen3.5-4B's shape, 256 rows -------------------------
    let (n, n_v, n_qk, qk, vd) = (256usize, 32usize, 16usize, 128usize, 128usize);
    let cw = 2 * n_qk * qk + n_v * vd;
    let qkv: Vec<f32> = gen_x(n * cw, 491).iter().map(|x| x * 2.0).collect();
    let al = gen_x(n * n_v, 492);
    let be = gen_x(n * n_v, 493);
    let ssm_a: Vec<f32> = gen_x(n_v, 494)
        .iter()
        .map(|x| -(0.05 + 2.8 * (x + 0.7)))
        .collect();
    let dt = gen_x(n_v, 495);
    let scr_need = dev.delta_floats(n, n_v, qk);
    let scr_n = scr_need.max(1);
    let (qb, ab, bb, sab, dtb) = (
        dev.up(&qkv)?,
        dev.up(&al)?,
        dev.up(&be)?,
        dev.up(&ssm_a)?,
        dev.up(&dt)?,
    );
    let (mut sb, mut ob, mut scr) = (
        dev.up(&vec![0f32; n_v * qk * vd])?,
        dev.up(&vec![0f32; n * n_v * vd])?,
        dev.up(&vec![0f32; scr_n])?,
    );
    let forms: &[(usize, &str)] = if scr_need > 0 {
        &[(0, "per row"), (64, "chunked")]
    } else {
        &[(0, "per row")]
    };
    let mut timing = String::from("delta rule 256 rows x 32 heads:");
    for &(chunk_min, label) in forms {
        let mut best = f64::MAX;
        for it in 0..4 {
            let t0 = Instant::now();
            // SAFETY: device buffers of the sizes the op reads / writes.
            unsafe {
                dev.delta(
                    [D::fp(&qb), D::fp(&ab), D::fp(&bb), D::fp(&sab), D::fp(&dtb)],
                    D::fm(&mut sb),
                    D::fm(&mut ob),
                    [n, n_v, n_qk, qk, cw, vd],
                    D::fm(&mut scr),
                    scr_n,
                    chunk_min,
                )?
            };
            dev.sync()?;
            if it > 0 {
                best = best.min(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        timing.push_str(&format!(" {label} {best:.2} ms"));
    }
    Ok((cos_min, err_max, timing))
}

/// The hybrid check's verdict: every compared pair within float noise of the reference.
fn hyb_check_ok(cos: f64, err: f64) -> bool {
    cos > 0.9999 && err < 2e-3
}

/// SYCL shared USM under [`hyb_kernel_check`]. `keep` holds per-call scratch (the attention
/// partials) until the next sync.
struct SyclHybProbe<'s> {
    stream: &'s sk::SyclStream,
    keep: std::cell::RefCell<Vec<sk::SyclSharedBuffer<'s, f32>>>,
}

fn sycl_ok(r: sk::Result<bool>, what: &str) -> Result<(), String> {
    match r {
        Ok(true) => Ok(()),
        Ok(false) => Err(format!("{what} declined")),
        Err(e) => Err(format!("{what}: {e}")),
    }
}

impl<'s> SyclHybProbe<'s> {
    fn buf<T: Copy>(&self, v: &[T]) -> Result<sk::SyclSharedBuffer<'s, T>, String> {
        let mut b = sk::SyclSharedBuffer::<T>::alloc(self.stream, v.len().max(1))
            .map_err(|e| format!("{e}"))?;
        b.as_mut_slice()[..v.len()].copy_from_slice(v);
        Ok(b)
    }
}

impl<'s> HybProbeDev for SyclHybProbe<'s> {
    type F = sk::SyclSharedBuffer<'s, f32>;
    type H = sk::SyclSharedBuffer<'s, u16>;
    fn up(&self, v: &[f32]) -> Result<Self::F, String> {
        self.buf(v)
    }
    fn up16(&self, v: &[u16]) -> Result<Self::H, String> {
        self.buf(v)
    }
    fn fp(b: &Self::F) -> *const f32 {
        b.as_ptr()
    }
    fn fm(b: &mut Self::F) -> *mut f32 {
        b.as_mut_ptr()
    }
    fn hp(b: &Self::H) -> *const u16 {
        b.as_ptr()
    }
    fn hm(b: &mut Self::H) -> *mut u16 {
        b.as_mut_ptr()
    }
    fn read(b: &Self::F) -> Vec<f32> {
        b.as_slice().to_vec()
    }
    fn read16(b: &Self::H) -> Vec<u16> {
        b.as_slice().to_vec()
    }
    fn delta_floats(&self, n: usize, n_v: usize, qk: usize) -> usize {
        sk::hyb_delta_floats(n, n_v, qk)
    }
    fn sync(&self) -> Result<(), String> {
        let r = sk::hyb_wait(self.stream).map_err(|e| format!("{e}"));
        self.keep.borrow_mut().clear();
        r
    }
    unsafe fn conv(
        &self,
        x: *const f32,
        w: *const f32,
        st: *mut f32,
        out: *mut f32,
        [n, c, k]: [usize; 3],
    ) -> Result<(), String> {
        sycl_ok(
            sk::hyb_conv_silu(self.stream, x, w, st, out, n, c, k),
            "conv",
        )
    }
    unsafe fn delta(
        &self,
        [qkv, al, be, ssm_a, dt]: [*const f32; 5],
        st: *mut f32,
        o: *mut f32,
        [n, n_v, n_qk, qk, cw, vd]: [usize; 6],
        scr: *mut f32,
        scr_n: usize,
        chunk_min: usize,
    ) -> Result<(), String> {
        sycl_ok(
            sk::hyb_delta_rule(
                self.stream,
                qkv,
                al,
                be,
                ssm_a,
                dt,
                st,
                o,
                n,
                n_v,
                n_qk,
                qk,
                cw,
                vd,
                scr,
                scr_n,
                chunk_min,
            ),
            "delta rule",
        )
    }
    unsafe fn gated(
        &self,
        o: *mut f32,
        z: *const f32,
        w: *const f32,
        [rows, width]: [usize; 2],
        eps: f32,
    ) -> Result<(), String> {
        sycl_ok(
            sk::hyb_gated_rmsnorm(self.stream, o, z, w, rows, width, eps),
            "gated norm",
        )
    }
    unsafe fn post(
        &self,
        [qg, k, v, qn, kn, inv]: [*const f32; 6],
        [q, kst, vst]: [*mut f32; 3],
        [km, vm]: [*mut u16; 2],
        [sst, shs, n, nh, nkv, hd, rd, cap, pos0]: [usize; 9],
        eps: f32,
    ) -> Result<(), String> {
        sycl_ok(
            sk::hyb_attn_post(
                self.stream,
                qg,
                k,
                v,
                qn,
                kn,
                inv,
                q,
                km,
                vm,
                kst,
                vst,
                sst,
                shs,
                n,
                nh,
                nkv,
                hd,
                rd,
                cap,
                pos0,
                eps,
            ),
            "attn post",
        )
    }
    unsafe fn gate(
        &self,
        a: *mut f32,
        qg: *const f32,
        [n, nh, hd]: [usize; 3],
    ) -> Result<(), String> {
        sycl_ok(
            sk::hyb_attn_gate(self.stream, a, qg, n, nh, hd),
            "attn gate",
        )
    }
    unsafe fn attn(
        &self,
        q: *const f32,
        [km, vm]: [*const u16; 2],
        out: *mut f32,
        [nh, nkv, hd, cap, pos0, n]: [usize; 6],
    ) -> Result<(), String> {
        let mut part = self.buf(&vec![0f32; sk::hyb_attn_part_floats(nh, hd)])?;
        let pp = part.as_mut_ptr();
        self.keep.borrow_mut().push(part);
        sycl_ok(
            sk::hyb_attn(self.stream, q, km, vm, out, pp, nh, nkv, hd, cap, pos0, n),
            "attention",
        )
    }
}

/// `hyb:dev_sycl`: [`hyb_kernel_check`] on the SYCL device. The forward's matvecs / GEMMs
/// are the decode / prefill blocks', graded by their own probes.
fn probe_hyb_sycl(stream: &sk::SyclStream, name: &str, started: Instant) {
    let dev = SyclHybProbe {
        stream,
        keep: Default::default(),
    };
    let r = hyb_kernel_check(&dev);
    let ms = started.elapsed().as_millis();
    match r {
        Err(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
        Ok((cos, err, timing)) => emit(
            name,
            if hyb_check_ok(cos, err) {
                "OK"
            } else {
                "MISCOMPUTE"
            },
            &format!(
                "cos={cos:.6} err={err:.1e} (conv, delta rule per row + chunked, gated norm, attn post / gate / flash); {timing}; ms={ms}"
            ),
        ),
    }
}

/// Metal shared buffers under [`hyb_kernel_check`]: an op opens the command buffer if none
/// is, `sync` commits and waits.
struct MlxHybProbe<'s> {
    s: &'s mk::MlxStream,
    open: std::cell::Cell<bool>,
}

/// A shared `MTLBuffer` holding `n` `T`s.
struct MlxProbeBuf<'s, T> {
    b: mk::MlxDeviceBuffer<'s>,
    n: usize,
    _t: std::marker::PhantomData<T>,
}

impl<T: Copy> MlxProbeBuf<'_, T> {
    fn to_vec(&self) -> Vec<T> {
        // SAFETY: a shared buffer's host-addressable contents of `n` T's, read after a sync.
        unsafe { std::slice::from_raw_parts(self.b.as_ptr() as *const T, self.n) }.to_vec()
    }
}

impl<'s> MlxHybProbe<'s> {
    fn buf<T: Copy>(&self, v: &[T]) -> Result<MlxProbeBuf<'s, T>, String> {
        let bytes = v.len().max(1) * std::mem::size_of::<T>();
        let mut b =
            mk::MlxDeviceBuffer::alloc(self.s, bytes).ok_or("Metal buffer allocation failed")?;
        // SAFETY: the buffer's contents hold at least `v.len()` T's; nothing is in flight.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), b.as_mut_ptr() as *mut T, v.len());
        }
        Ok(MlxProbeBuf {
            b,
            n: v.len(),
            _t: std::marker::PhantomData,
        })
    }

    fn op(&self, what: &str, f: impl FnOnce() -> bool) -> Result<(), String> {
        if !self.open.get() {
            if !mk::hyb::begin(self.s) {
                return Err(format!("{what}: no command buffer"));
            }
            self.open.set(true);
        }
        if f() {
            Ok(())
        } else {
            Err(format!("{what} declined"))
        }
    }
}

impl<'s> HybProbeDev for MlxHybProbe<'s> {
    type F = MlxProbeBuf<'s, f32>;
    type H = MlxProbeBuf<'s, u16>;
    fn up(&self, v: &[f32]) -> Result<Self::F, String> {
        self.buf(v)
    }
    fn up16(&self, v: &[u16]) -> Result<Self::H, String> {
        self.buf(v)
    }
    fn fp(b: &Self::F) -> *const f32 {
        b.b.as_ptr() as *const f32
    }
    fn fm(b: &mut Self::F) -> *mut f32 {
        b.b.as_mut_ptr() as *mut f32
    }
    fn hp(b: &Self::H) -> *const u16 {
        b.b.as_ptr() as *const u16
    }
    fn hm(b: &mut Self::H) -> *mut u16 {
        b.b.as_mut_ptr() as *mut u16
    }
    fn read(b: &Self::F) -> Vec<f32> {
        b.to_vec()
    }
    fn read16(b: &Self::H) -> Vec<u16> {
        b.to_vec()
    }
    fn delta_floats(&self, _n: usize, _n_v: usize, _qk: usize) -> usize {
        0
    }
    fn sync(&self) -> Result<(), String> {
        if !self.open.replace(false) || mk::hyb::end(self.s) {
            Ok(())
        } else {
            Err("command buffer failed".to_string())
        }
    }
    unsafe fn conv(
        &self,
        x: *const f32,
        w: *const f32,
        st: *mut f32,
        out: *mut f32,
        [n, c, k]: [usize; 3],
    ) -> Result<(), String> {
        self.op("conv", || {
            mk::hyb::conv_silu(self.s, x, w, st, out, n, c, k)
        })
    }
    unsafe fn delta(
        &self,
        [qkv, al, be, ssm_a, dt]: [*const f32; 5],
        st: *mut f32,
        o: *mut f32,
        [n, n_v, n_qk, qk, cw, vd]: [usize; 6],
        _scr: *mut f32,
        _scr_n: usize,
        _chunk_min: usize,
    ) -> Result<(), String> {
        self.op("delta rule", || {
            mk::hyb::delta_rule(
                self.s, qkv, al, be, ssm_a, dt, st, o, n, n_v, n_qk, qk, cw, vd,
            )
        })
    }
    unsafe fn gated(
        &self,
        o: *mut f32,
        z: *const f32,
        w: *const f32,
        [rows, width]: [usize; 2],
        eps: f32,
    ) -> Result<(), String> {
        self.op("gated norm", || {
            mk::hyb::gated_rmsnorm(self.s, o, z, w, rows, width, eps)
        })
    }
    unsafe fn post(
        &self,
        [qg, k, v, qn, kn, inv]: [*const f32; 6],
        [q, kst, vst]: [*mut f32; 3],
        [km, vm]: [*mut u16; 2],
        [sst, shs, n, nh, nkv, hd, rd, cap, pos0]: [usize; 9],
        eps: f32,
    ) -> Result<(), String> {
        self.op("attn post", || {
            mk::hyb::attn_post(
                self.s, qg, k, v, qn, kn, inv, q, km, vm, kst, vst, sst, shs, n, nh, nkv, hd, rd,
                cap, pos0, eps,
            )
        })
    }
    unsafe fn gate(
        &self,
        a: *mut f32,
        qg: *const f32,
        [n, nh, hd]: [usize; 3],
    ) -> Result<(), String> {
        self.op("attn gate", || mk::hyb::attn_gate(self.s, a, qg, n, nh, hd))
    }
    unsafe fn attn(
        &self,
        q: *const f32,
        [km, vm]: [*const u16; 2],
        out: *mut f32,
        [nh, nkv, hd, cap, pos0, n]: [usize; 6],
    ) -> Result<(), String> {
        self.op("attention", || {
            mk::hyb::attn(self.s, q, km, vm, out, nh, nkv, hd, cap, pos0, n)
        })
    }
}

/// P6-fusions: parity for the fused RMSNorm(input)+matvec f32 kernel
/// (`rsl_rmsnorm_matvec_f32_usm`) vs CPU `rmsnorm_f32_row` then `matvec_f32`,
/// per row. Bit-tolerant (f32, ~1e-4).
fn probe_rmsnorm_matvec(stream: &sk::SyclStream, name: &str, started: Instant) {
    const N: usize = 2; // rows
    const K: usize = 256; // input dim
    const M: usize = 128; // output dim
    const EPS: f32 = 1e-5;
    let x = gen_x(N * K, 81);
    let wnorm = gen_x(K, 82);
    let wmat = gen_x(M * K, 83);
    let mut cpu = vec![0f32; N * M];
    for r in 0..N {
        let mut xn = vec![0f32; K];
        k::rmsnorm_f32_row(&x[r * K..(r + 1) * K], &wnorm, &mut xn, EPS);
        k::matvec_f32(&wmat, &xn, &mut cpu[r * M..(r + 1) * M], M, K);
    }
    let bufs = (
        sk::SyclSharedBuffer::<f32>::alloc(stream, N * K),
        sk::SyclSharedBuffer::<f32>::alloc(stream, K),
        sk::SyclSharedBuffer::<f32>::alloc(stream, M * K),
        sk::SyclSharedBuffer::<f32>::alloc(stream, N * M),
    );
    let (mut xb, mut wnb, mut wmb, mut yb) = match bufs {
        (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    xb.as_mut_slice().copy_from_slice(&x);
    wnb.as_mut_slice().copy_from_slice(&wnorm);
    wmb.as_mut_slice().copy_from_slice(&wmat);
    yb.as_mut_slice().fill(f32::NAN);
    // SAFETY: four USM allocations on `stream`, sized above; kernel waits.
    let res = unsafe {
        sk::rmsnorm_matvec_f32_usm_raw(
            stream,
            xb.as_ptr(),
            wnb.as_ptr(),
            wmb.as_ptr(),
            yb.as_mut_ptr(),
            N as u32,
            K as u32,
            M as u32,
            EPS,
        )
    };
    let ms = started.elapsed().as_millis();
    match res {
        Err(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
        Ok(()) => {
            let (cos, max_rel) = compare(yb.as_slice(), &cpu);
            let verdict = if cos > 0.9999 && max_rel < 0.01 {
                "OK"
            } else {
                "MISCOMPUTE"
            };
            emit(
                name,
                verdict,
                &format!("cos={cos:.6} max_rel={max_rel:.4} ms={ms}"),
            );
        }
    }
}

/// B2 (Kindi rmsfold): parity for the device-resident folded-projection chain —
/// `rmsnorm_f32_usm` → `hadamard_forward_usm` (the rotated-normed activation kept
/// in USM, which the matvec then reads) — vs the CPU reference `rmsnorm_f32_row`
/// then `hadamard::hadamard_forward` on identical inputs. Single row (decode
/// shape). Bit-tolerant f32: the WHT adds reduction depth + produces near-zero
/// (cancelling) elements, so the gate is cos-dominant with a loose rel bound.
fn probe_rmsfold(stream: &sk::SyclStream, name: &str, started: Instant) {
    const K: usize = 256; // input dim — multiple of BLOCK and of 128 (PTQ1_0)
    const BLOCK: usize = 64;
    const EPS: f32 = 1e-5;
    let x = gen_x(K, 86);
    let wnorm = gen_x(K, 87);
    // ±1 sign vector (the shape metadata-load validates for a real model).
    let signs: Vec<f32> = (0..K)
        .map(|i| {
            if (i * 2654435761usize) & 0x10 == 0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect();
    // CPU reference: RMSNorm then the forward Hadamard rotation.
    let mut xn = vec![0f32; K];
    k::rmsnorm_f32_row(&x, &wnorm, &mut xn, EPS);
    let mut cpu = vec![0f32; K];
    k::hadamard::hadamard_forward(&xn, &signs, BLOCK, &mut cpu);
    let bufs = (
        sk::SyclSharedBuffer::<f32>::alloc(stream, K), // x
        sk::SyclSharedBuffer::<f32>::alloc(stream, K), // wnorm
        sk::SyclSharedBuffer::<f32>::alloc(stream, K), // hnorm
        sk::SyclSharedBuffer::<f32>::alloc(stream, K), // signs
        sk::SyclSharedBuffer::<f32>::alloc(stream, K), // y (rotated)
    );
    let (mut xb, mut wnb, mut hnb, mut sgb, mut yb) = match bufs {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    xb.as_mut_slice().copy_from_slice(&x);
    wnb.as_mut_slice().copy_from_slice(&wnorm);
    sgb.as_mut_slice().copy_from_slice(&signs);
    hnb.as_mut_slice().fill(f32::NAN);
    yb.as_mut_slice().fill(f32::NAN);
    // SAFETY: five USM allocations on `stream`, sized above; each kernel waits
    // before returning, so the hnorm written by stage 1 is readable by stage 2
    // and the host read below doesn't race the device.
    let rms = unsafe {
        sk::rmsnorm_f32_usm_raw(
            stream,
            xb.as_ptr(),
            wnb.as_ptr(),
            hnb.as_mut_ptr(),
            1,
            K as u32,
            EPS,
        )
    };
    if let Err(e) = rms {
        emit(name, "KERNEL_ERR", &format!("rmsnorm {e}"));
        return;
    }
    let had = unsafe {
        sk::hadamard_forward_usm_raw(
            stream,
            hnb.as_ptr(),
            sgb.as_ptr(),
            yb.as_mut_ptr(),
            K as u32,
            BLOCK as u32,
        )
    };
    let ms = started.elapsed().as_millis();
    match had {
        Err(e) => emit(name, "KERNEL_ERR", &format!("hadamard {e} ms={ms}")),
        Ok(()) => {
            let (cos, max_rel) = compare(yb.as_slice(), &cpu);
            let verdict = if cos > 0.999 && max_rel < 0.05 {
                "OK"
            } else {
                "MISCOMPUTE"
            };
            emit(
                name,
                verdict,
                &format!("cos={cos:.6} max_rel={max_rel:.4} ms={ms}"),
            );
        }
    }
}

/// B2 (Kindi smfold): parity for the device-resident FFN DOWN-rotation chain —
/// `silu_mul_usm` → `hadamard_forward_usm` (the SiLU-gate output rotated + kept
/// in USM for the down matvec) — vs the CPU reference `k::silu_mul_f32` then
/// `hadamard::hadamard_forward` on identical inputs. Single row (decode shape).
/// Bit-tolerant f32 like `probe_rmsfold` (device reduce noise ~1e-5 against the
/// 1e-3 denom floor ⇒ cos-dominant). Banks `fused:smfold`.
fn probe_smfold(stream: &sk::SyclStream, name: &str, started: Instant) {
    const K: usize = 256; // d_ff — multiple of BLOCK and of 128
    const BLOCK: usize = 64;
    let g = gen_x(K, 88);
    let u = gen_x(K, 89);
    let signs: Vec<f32> = (0..K)
        .map(|i| {
            if (i * 2654435761usize) & 0x10 == 0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect();
    // CPU reference: SiLU-gate then the forward Hadamard rotation.
    let mut act = vec![0f32; K];
    k::silu_mul_f32(&g, &u, &mut act);
    let mut cpu = vec![0f32; K];
    k::hadamard::hadamard_forward(&act, &signs, BLOCK, &mut cpu);
    let bufs = (
        sk::SyclSharedBuffer::<f32>::alloc(stream, K), // gate
        sk::SyclSharedBuffer::<f32>::alloc(stream, K), // up
        sk::SyclSharedBuffer::<f32>::alloc(stream, K), // act (silu output)
        sk::SyclSharedBuffer::<f32>::alloc(stream, K), // signs
        sk::SyclSharedBuffer::<f32>::alloc(stream, K), // y (rotated)
    );
    let (mut gb, mut ub, mut ab, mut sgb, mut yb) = match bufs {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    gb.as_mut_slice().copy_from_slice(&g);
    ub.as_mut_slice().copy_from_slice(&u);
    sgb.as_mut_slice().copy_from_slice(&signs);
    ab.as_mut_slice().fill(f32::NAN);
    yb.as_mut_slice().fill(f32::NAN);
    // SAFETY: five USM allocations on `stream`, sized above; each kernel waits
    // before returning, so stage 1's `act` is readable by stage 2 and the host
    // read below doesn't race the device.
    let silu = unsafe {
        sk::silu_mul_f32_usm_raw(stream, gb.as_ptr(), ub.as_ptr(), ab.as_mut_ptr(), K as u32)
    };
    if let Err(e) = silu {
        emit(name, "KERNEL_ERR", &format!("silu_mul {e}"));
        return;
    }
    let had = unsafe {
        sk::hadamard_forward_usm_raw(
            stream,
            ab.as_ptr(),
            sgb.as_ptr(),
            yb.as_mut_ptr(),
            K as u32,
            BLOCK as u32,
        )
    };
    let ms = started.elapsed().as_millis();
    match had {
        Err(e) => emit(name, "KERNEL_ERR", &format!("hadamard {e} ms={ms}")),
        Ok(()) => {
            let (cos, max_rel) = compare(yb.as_slice(), &cpu);
            let verdict = if cos > 0.999 && max_rel < 0.05 {
                "OK"
            } else {
                "MISCOMPUTE"
            };
            emit(
                name,
                verdict,
                &format!("cos={cos:.6} max_rel={max_rel:.4} ms={ms}"),
            );
        }
    }
}

/// P6-fusions: parity for the fused FFN down-proj + residual-add f32 kernel
/// (`rsl_down_residual_f32_usm`) vs CPU `matvec_f32` then `add_inplace_f32`,
/// per row. Bit-tolerant (f32, ~1e-4).
fn probe_down_residual(stream: &sk::SyclStream, name: &str, started: Instant) {
    const N: usize = 2;
    const K: usize = 256;
    const M: usize = 128;
    let ff = gen_x(N * K, 84);
    let wmat = gen_x(M * K, 85);
    let resid = gen_x(N * M, 86);
    let mut cpu = resid.clone();
    for r in 0..N {
        let mut dot = vec![0f32; M];
        k::matvec_f32(&wmat, &ff[r * K..(r + 1) * K], &mut dot, M, K);
        k::add_inplace_f32(&mut cpu[r * M..(r + 1) * M], &dot);
    }
    let bufs = (
        sk::SyclSharedBuffer::<f32>::alloc(stream, N * K),
        sk::SyclSharedBuffer::<f32>::alloc(stream, M * K),
        sk::SyclSharedBuffer::<f32>::alloc(stream, N * M),
        sk::SyclSharedBuffer::<f32>::alloc(stream, N * M),
    );
    let (mut ffb, mut wmb, mut rb, mut yb) = match bufs {
        (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    ffb.as_mut_slice().copy_from_slice(&ff);
    wmb.as_mut_slice().copy_from_slice(&wmat);
    rb.as_mut_slice().copy_from_slice(&resid);
    yb.as_mut_slice().fill(f32::NAN);
    // SAFETY: four USM allocations on `stream`, sized above; kernel waits.
    let res = unsafe {
        sk::down_residual_f32_usm_raw(
            stream,
            ffb.as_ptr(),
            wmb.as_ptr(),
            rb.as_ptr(),
            yb.as_mut_ptr(),
            N as u32,
            K as u32,
            M as u32,
        )
    };
    let ms = started.elapsed().as_millis();
    match res {
        Err(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
        Ok(()) => {
            let (cos, max_rel) = compare(yb.as_slice(), &cpu);
            let verdict = if cos > 0.9999 && max_rel < 0.01 {
                "OK"
            } else {
                "MISCOMPUTE"
            };
            emit(
                name,
                verdict,
                &format!("cos={cos:.6} max_rel={max_rel:.4} ms={ms}"),
            );
        }
    }
}

/// P6-fusions: parity for the out-proj + residual + post-attn-norm fusion. Runs
/// the EXACT chained kernels the `try_matvec_out_proj_add_rmsnorm_usm_f32`
/// dispatcher uses — a packed Q4_K matvec (the generic block matvec, `block_mv_usm_raw`) into a
/// dot buffer, then `add_rmsnorm_f32_usm` (`hidden += dot`; `y = rmsnorm(hidden)
/// · w_norm`) — vs the CPU reference (Q4_K matvec, `add_inplace_f32`,
/// `rmsnorm_f32_row`). Grades BOTH the normalized output AND the written-back
/// residual. This is the composite verdict the P5b gate was waiting on.
fn probe_out_proj_norm(stream: &sk::SyclStream, name: &str, started: Instant) {
    const M: usize = 256; // d_model (out), %256 for Q4_K
    const K: usize = 256; // attn dim (in), %256 for Q4_K
    const EPS: f32 = 1e-5;
    let Some(layout) = LAYOUTS.iter().find(|l| l.name == "q4_k") else {
        emit(name, "SKIP", "no-q4_k-layout");
        return;
    };
    let attn = gen_x(K, 87);
    let cpu_mv = cpu_matvec_for("q4_k");
    let Some((wbytes, cpu_dot)) = coh_gen_finite(layout, cpu_mv, M, K, &attn, 0x0F6F0001) else {
        emit(name, "SKIP", "no-finite-reference");
        return;
    };
    let hidden = gen_x(M, 88);
    let wnorm = gen_x(M, 89);
    // CPU reference: hidden += dot; y = rmsnorm(hidden) * wnorm.
    let mut cpu_hidden = hidden.clone();
    k::add_inplace_f32(&mut cpu_hidden, &cpu_dot);
    let mut cpu_y = vec![0f32; M];
    k::rmsnorm_f32_row(&cpu_hidden, &wnorm, &mut cpu_y, EPS);
    // GPU chained path.
    let bufs = (
        sk::SyclSharedBuffer::<u8>::alloc(stream, wbytes.len()),
        sk::SyclSharedBuffer::<f32>::alloc(stream, K),
        sk::SyclSharedBuffer::<f32>::alloc(stream, M),
        sk::SyclSharedBuffer::<f32>::alloc(stream, M),
        sk::SyclSharedBuffer::<f32>::alloc(stream, M),
        sk::SyclSharedBuffer::<f32>::alloc(stream, M),
    );
    let (mut wb, mut ab, mut dotb, mut hb, mut wnb, mut yb) = match bufs {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f)) => (a, b, c, d, e, f),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    wb.as_mut_slice().copy_from_slice(&wbytes);
    ab.as_mut_slice().copy_from_slice(&attn);
    hb.as_mut_slice().copy_from_slice(&hidden);
    wnb.as_mut_slice().copy_from_slice(&wnorm);
    dotb.as_mut_slice().fill(f32::NAN);
    yb.as_mut_slice().fill(f32::NAN);
    // Stage 1: packed Q4_K matvec → dot. SAFETY: USM allocations on `stream`.
    let r1 = unsafe {
        sk::block_matvec_raw::<{ sk::BlockFmt::Q4K as i32 }>(
            stream,
            wb.as_ptr(),
            ab.as_ptr(),
            dotb.as_mut_ptr(),
            M as u32,
            K as u32,
            0,
        )
    };
    if let Err(e) = r1 {
        emit(name, "KERNEL_ERR", &format!("matvec {e}"));
        return;
    }
    // Stage 2: F32 add+rmsnorm (1 row of width M). SAFETY: as above.
    let r2 = sk::add_rmsnorm_f32_usm_raw(
        stream,
        hb.as_mut_ptr(),
        dotb.as_ptr(),
        wnb.as_ptr(),
        yb.as_mut_ptr(),
        1,
        M as u32,
        EPS,
    );
    let ms = started.elapsed().as_millis();
    match r2 {
        Err(e) => emit(name, "KERNEL_ERR", &format!("add_rmsnorm {e} ms={ms}")),
        Ok(()) => {
            let (cy, ry) = compare(yb.as_slice(), &cpu_y);
            let (ch, rh) = compare(hb.as_slice(), &cpu_hidden);
            let (cos, max_rel) = (cy.min(ch), ry.max(rh));
            let verdict = if cos > 0.999 && max_rel < 0.02 {
                "OK"
            } else {
                "MISCOMPUTE"
            };
            emit(
                name,
                verdict,
                &format!("cos={cos:.6} max_rel={max_rel:.4} ms={ms}"),
            );
        }
    }
}

fn probe_fused(stream: &sk::SyclStream, name: &str, dtype: &str, started: Instant) {
    // B1/F2: the F32 residual/norm/activation fusions are not dtype-keyed
    // gate/up matvecs — dispatch them before the LAYOUTS lookup (which would
    // panic on these names).
    match dtype {
        "add_rmsnorm_f32" => return probe_add_rmsnorm_f32(stream, name, started),
        "rmsnorm_f32" => return probe_rmsnorm_f32(stream, name, started),
        "silu_mul_f32" => return probe_silu_mul_f32(stream, name, started),
        // P6-fusions.
        "rmsnorm_matvec" => return probe_rmsnorm_matvec(stream, name, started),
        "down_residual" => return probe_down_residual(stream, name, started),
        "out_proj_norm" => return probe_out_proj_norm(stream, name, started),
        // B2 (Kindi rmsfold): the device-resident rmsnorm→Hadamard chain.
        "rmsfold" => return probe_rmsfold(stream, name, started),
        "smfold" => return probe_smfold(stream, name, started),
        _ => {}
    }
    let layout = LAYOUTS.iter().find(|l| l.name == dtype).expect("layout");
    let x = gen_x(MV_K, 43);
    let cpu = cpu_matvec_for(dtype);
    let Some((wg, cpu_gate)) = finite_ref(layout, cpu, &x) else {
        emit(name, "SKIP", "no-finite-reference");
        return;
    };
    // Second, distinct weight tensor for `up`.
    let wu = gen_quant_bytes(layout, MV_M, MV_K, 0xBEEF0007);
    let mut cpu_up = vec![0f32; MV_M];
    cpu(&wu, &x, &mut cpu_up, MV_M, MV_K);
    if !cpu_up.iter().all(|v| v.is_finite()) {
        emit(name, "SKIP", "no-finite-reference");
        return;
    }
    let bufs = (
        sk::SyclSharedBuffer::<u8>::alloc(stream, wg.len()),
        sk::SyclSharedBuffer::<u8>::alloc(stream, wu.len()),
        sk::SyclSharedBuffer::<f32>::alloc(stream, MV_K),
        sk::SyclSharedBuffer::<f32>::alloc(stream, MV_M),
        sk::SyclSharedBuffer::<f32>::alloc(stream, MV_M),
    );
    let (mut gb, mut ub, mut xb, mut gob, mut uob) = match bufs {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
        _ => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    gb.as_mut_slice().copy_from_slice(&wg);
    ub.as_mut_slice().copy_from_slice(&wu);
    xb.as_mut_slice().copy_from_slice(&x);
    gob.as_mut_slice().fill(f32::NAN);
    uob.as_mut_slice().fill(f32::NAN);
    let Some(gpu) = gpu_fused_for(dtype) else {
        emit(name, "SKIP", "no-fused-kernel");
        return;
    };
    // SAFETY: as in `probe_matvec`; two weight tensors, two outputs.
    let res = unsafe {
        gpu(
            stream,
            gb.as_ptr(),
            ub.as_ptr(),
            xb.as_ptr(),
            gob.as_mut_ptr(),
            uob.as_mut_ptr(),
            MV_M as u32,
            MV_K as u32,
            0,
        )
    };
    let ms = started.elapsed().as_millis();
    match res {
        Err(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
        Ok(()) => {
            let (cg, rg) = compare(gob.as_slice(), &cpu_gate);
            let (cu, ru) = compare(uob.as_slice(), &cpu_up);
            let (cos, max_rel) = (cg.min(cu), rg.max(ru));
            let verdict = if cos > 0.999 && max_rel < 0.02 {
                "OK"
            } else {
                "MISCOMPUTE"
            };
            emit(
                name,
                verdict,
                &format!("cos={cos:.6} max_rel={max_rel:.4} ms={ms}"),
            );
        }
    }
}

/// C-A — real-MoE-forward coherence probe (verdict `moe:gate_up_coherent:<dtype>`).
/// For each realistic expert shape in [`MOE_COH_SHAPES`], builds
/// [`MOE_COH_EXPERTS`] distinct experts and runs the per-expert FFN the model
/// executes — `silu(gate)·up`, routing-weighted summed — THREE ways: the GPU
/// FUSED gate/up kernel, the GPU SEPARATE two-matvec path, and the CPU
/// reference. It then grades the fused intermediate against BOTH the separate
/// path (does fusing perturb the answer? — the exact thing the enabled vs
/// disabled dispatch differs by) AND the CPU reference (is the fused math right
/// at all?). `OK` only if every shape passes both; `MISCOMPUTE` otherwise —
/// which is the correct fail-closed verdict for a device/shape where fusing
/// diverges, the 2026-09-06 failure mode the bare `fused:` GEMM probe misses.
fn probe_moe_gate_up_coherent(stream: &sk::SyclStream, name: &str, dtype: &str, started: Instant) {
    let layout = LAYOUTS.iter().find(|l| l.name == dtype).expect("layout");
    let cpu = cpu_matvec_for(dtype);
    let Some(gpu_fused) = gpu_fused_for(dtype) else {
        emit(name, "SKIP", "no-fused-kernel");
        return;
    };
    let gpu_mv = gpu_matvec_for(dtype);

    // Worst case across all shapes: OK iff every shape agrees on both axes.
    let mut worst_cos_cpu = 1.0f64;
    let mut worst_rel_cpu = 0.0f64;
    let mut worst_cos_sep = 1.0f64;
    let mut worst_rel_sep = 0.0f64;

    for (si, &(m, k)) in MOE_COH_SHAPES.iter().enumerate() {
        let x = gen_x(k, 0x5EED_0001 ^ (si as u32).wrapping_mul(7919));
        // Device activation buffer (shared by every expert's 3 dispatches).
        let Ok(mut xb) = sk::SyclSharedBuffer::<f32>::alloc(stream, k) else {
            emit(name, "KERNEL_ERR", "usm-alloc-failed(x)");
            return;
        };
        xb.as_mut_slice().copy_from_slice(&x);

        let mut inter_cpu = vec![0f32; m];
        let mut inter_sep = vec![0f32; m];
        let mut inter_fused = vec![0f32; m];

        for e in 0..MOE_COH_EXPERTS {
            let w_route = MOE_COH_ROUTE_W[e];
            let sg = 0xC0DE_0000u32 ^ ((si * 97 + e * 13) as u32);
            let su = 0xBEEF_0000u32 ^ ((si * 131 + e * 17) as u32);
            let Some((wg, cpu_g)) = coh_gen_finite(layout, cpu, m, k, &x, sg) else {
                emit(name, "SKIP", "no-finite-reference(gate)");
                return;
            };
            let Some((wu, cpu_u)) = coh_gen_finite(layout, cpu, m, k, &x, su) else {
                emit(name, "SKIP", "no-finite-reference(up)");
                return;
            };
            // Device weight + output buffers for this expert.
            let (mut gb, mut ub, mut sep_g_b, mut sep_u_b, mut fus_g_b, mut fus_u_b) = match (
                sk::SyclSharedBuffer::<u8>::alloc(stream, wg.len()),
                sk::SyclSharedBuffer::<u8>::alloc(stream, wu.len()),
                sk::SyclSharedBuffer::<f32>::alloc(stream, m),
                sk::SyclSharedBuffer::<f32>::alloc(stream, m),
                sk::SyclSharedBuffer::<f32>::alloc(stream, m),
                sk::SyclSharedBuffer::<f32>::alloc(stream, m),
            ) {
                (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e_), Ok(f)) => (a, b, c, d, e_, f),
                _ => {
                    emit(name, "KERNEL_ERR", "usm-alloc-failed(expert)");
                    return;
                }
            };
            gb.as_mut_slice().copy_from_slice(&wg);
            ub.as_mut_slice().copy_from_slice(&wu);
            sep_g_b.as_mut_slice().fill(f32::NAN);
            sep_u_b.as_mut_slice().fill(f32::NAN);
            fus_g_b.as_mut_slice().fill(f32::NAN);
            fus_u_b.as_mut_slice().fill(f32::NAN);

            // SEPARATE path: two independent single-row matvecs.
            // SAFETY: live USM buffers sized (M,K)/(K)/(M); kernel waits before return.
            let sep = unsafe {
                gpu_mv(
                    stream,
                    gb.as_ptr(),
                    xb.as_ptr(),
                    sep_g_b.as_mut_ptr(),
                    m as u32,
                    k as u32,
                    0,
                )
                .and_then(|()| {
                    gpu_mv(
                        stream,
                        ub.as_ptr(),
                        xb.as_ptr(),
                        sep_u_b.as_mut_ptr(),
                        m as u32,
                        k as u32,
                        0,
                    )
                })
            };
            if let Err(e_) = sep {
                emit(name, "KERNEL_ERR", &format!("separate-matvec {e_}"));
                return;
            }
            // FUSED path: one dispatch computes both projections.
            // SAFETY: as above; two weights, two outputs.
            let fus = unsafe {
                gpu_fused(
                    stream,
                    gb.as_ptr(),
                    ub.as_ptr(),
                    xb.as_ptr(),
                    fus_g_b.as_mut_ptr(),
                    fus_u_b.as_mut_ptr(),
                    m as u32,
                    k as u32,
                    0,
                )
            };
            if let Err(e_) = fus {
                emit(name, "KERNEL_ERR", &format!("fused {e_}"));
                return;
            }

            // Accumulate the routing-weighted SwiGLU intermediate for each path.
            let (sg_out, su_out) = (sep_g_b.as_slice(), sep_u_b.as_slice());
            let (fg_out, fu_out) = (fus_g_b.as_slice(), fus_u_b.as_slice());
            for j in 0..m {
                inter_cpu[j] += w_route * silu(cpu_g[j]) * cpu_u[j];
                inter_sep[j] += w_route * silu(sg_out[j]) * su_out[j];
                inter_fused[j] += w_route * silu(fg_out[j]) * fu_out[j];
            }
        }

        let (cos_cpu, rel_cpu) = compare(&inter_fused, &inter_cpu);
        let (cos_sep, rel_sep) = compare(&inter_fused, &inter_sep);
        worst_cos_cpu = worst_cos_cpu.min(cos_cpu);
        worst_rel_cpu = worst_rel_cpu.max(rel_cpu);
        worst_cos_sep = worst_cos_sep.min(cos_sep);
        worst_rel_sep = worst_rel_sep.max(rel_sep);
    }

    let ms = started.elapsed().as_millis();
    // fused≡CPU (correctness, SwiGLU-amplified so looser) AND fused≡separate
    // (fusion must not perturb the answer; both GPU, so tighter).
    let cpu_ok = worst_cos_cpu > 0.999 && worst_rel_cpu < 0.05;
    let sep_ok = worst_cos_sep > 0.9995 && worst_rel_sep < 0.02;
    let verdict = if cpu_ok && sep_ok { "OK" } else { "MISCOMPUTE" };
    let backend = sk::current_backend_name(0).unwrap_or("none");
    emit(
        name,
        verdict,
        &format!(
            "backend={backend} cos_cpu={worst_cos_cpu:.6} rel_cpu={worst_rel_cpu:.4} \
             cos_sep={worst_cos_sep:.6} rel_sep={worst_rel_sep:.4} ms={ms}"
        ),
    );
}

fn to_f16_buf<'s>(
    stream: &'s sk::SyclStream,
    data: &[f32],
) -> sk::Result<sk::SyclSharedBuffer<'s, u16>> {
    let mut b = sk::SyclSharedBuffer::<u16>::alloc(stream, data.len())?;
    for (dst, &s) in b.as_mut_slice().iter_mut().zip(data.iter()) {
        *dst = half::f16::from_f32(s).to_bits();
    }
    Ok(b)
}

/// Real target-model attention geometry (Qwen3.6 full-attn layers).
const AT_HEADS: usize = 16;
const AT_KV_HEADS: usize = 2;
const AT_HEAD_DIM: usize = 256;
const AT_MAX_CTX: usize = 512;
const AT_KV_LEN: usize = 333;
const AT_PREFILL_BASE: usize = 64;
const AT_PREFILL_NEW: usize = 32;

// ---------------------------------------------------------------
// Quantized-KV FlashAttention formats (shared by the SYCL + CUDA
// harnesses). Each row carries the per-block geometry needed to pack an
// f32 KV cache into the exact `[n_kv_heads, max_ctx, bytes_per_row]`
// layout the GPU flash kernels (and their CPU references in
// `mxfp_kv.rs` / `nvfp4.rs`) dequantize, plus the grading tolerance.
//
// WHY per-format tolerances (the matvec probes use one fixed gate):
// the matvec probes quantize the weight and feed the SAME bytes to both
// the GPU kernel and the CPU reference, so the quant noise cancels and a
// tight 0.999/0.02 gate isolates the kernel. Here we deliberately grade
// the quant-KV GPU output against the FULL-PRECISION f32 reference (the
// un-quantized K/V), so the gate must absorb the format's KV round-trip
// error — 4-bit MXFP4 loosest, E4M3 MXFP8 tightest, NVFP4 tighter than
// MXFP4 because its finer per-16-elem E4M3 block scale beats MXFP4's
// per-32-elem power-of-two scale. These bounds are conservative starting
// points; on-device runs on the user's HW settle the final numbers.
struct QuantKvFormat {
    name: &'static str,
    /// Elements per quant block: 32 for MXFP*, 16 for NVFP4.
    block_elems: usize,
    /// Bytes per quant block: MXFP4 17, MXFP6 25, MXFP8 33, NVFP4 9.
    block_bytes: usize,
    /// Minimum cosine similarity vs the f32 reference for an OK verdict.
    cos_min: f64,
    /// Maximum worst-element relative error for an OK verdict.
    rel_max: f64,
}

const QUANT_KV_FORMATS: &[QuantKvFormat] = &[
    QuantKvFormat {
        name: "mxfp4",
        block_elems: 32,
        block_bytes: 17,
        cos_min: 0.930,
        rel_max: 0.60,
    },
    QuantKvFormat {
        name: "mxfp6",
        block_elems: 32,
        block_bytes: 25,
        cos_min: 0.980,
        rel_max: 0.25,
    },
    QuantKvFormat {
        name: "mxfp8",
        block_elems: 32,
        block_bytes: 33,
        cos_min: 0.995,
        rel_max: 0.10,
    },
    QuantKvFormat {
        name: "nvfp4",
        block_elems: 16,
        block_bytes: 9,
        cos_min: 0.970,
        rel_max: 0.30,
    },
    // Q4_0 KV (ggml 18B/32 block, embedded f16 scale) — live on all three GPU
    // flash-decode/prefill backends but previously ungraded. 4-bit, so the same
    // tolerance band as mxfp4. Formats with SEPARATE per-row scales (Q8_0 / TQ)
    // don't fit this block struct and are a follow-up (they need a scales
    // buffer threaded through the probe + the kernel call).
    QuantKvFormat {
        name: "q4_0",
        block_elems: 32,
        block_bytes: 18,
        cos_min: 0.930,
        rel_max: 0.60,
    },
];

/// Look up a quant-KV format by the suffix of an `attn:{decode,prefill}_*`
/// probe name (e.g. `"mxfp4"`); `None` for the f32 `v1/v2/v3` variants.
fn quant_kv_format(name: &str) -> Option<&'static QuantKvFormat> {
    QUANT_KV_FORMATS.iter().find(|f| f.name == name)
}

/// Pack an f32 KV cache `[n_kv_heads, max_ctx, head_dim]` (only the first
/// `upto` timesteps populated) into `fmt`'s block layout
/// `[n_kv_heads, max_ctx, bytes_per_row]`, using the SAME per-block CPU
/// quantizers the production KV-cache writer uses — so the bytes are
/// bit-identical to what the engine hands the GPU flash kernels.
fn quantize_kv_cache(
    fmt: &QuantKvFormat,
    cache: &[f32],
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    upto: usize,
) -> Vec<u8> {
    let blocks_per_row = head_dim / fmt.block_elems;
    let bytes_per_row = blocks_per_row * fmt.block_bytes;
    let mut packed = vec![0u8; n_kv_heads * max_ctx * bytes_per_row];
    for h in 0..n_kv_heads {
        for t in 0..upto {
            let src = (h * max_ctx + t) * head_dim;
            let dst = (h * max_ctx + t) * bytes_per_row;
            for b in 0..blocks_per_row {
                let e = &cache[src + b * fmt.block_elems..src + (b + 1) * fmt.block_elems];
                let o = &mut packed[dst + b * fmt.block_bytes..dst + (b + 1) * fmt.block_bytes];
                match fmt.name {
                    "mxfp4" => k::mxfp_kv::quantize_block_mxfp4(e, o),
                    "mxfp6" => k::mxfp_kv::quantize_block_mxfp6(e, o),
                    "mxfp8" => k::mxfp_kv::quantize_block_mxfp8(e, o),
                    "nvfp4" => k::nvfp4::quantize_block(e, o),
                    // One 32-elem Q4_0 block (quantize_row handles exactly a
                    // multiple of 32 → here, a single 18B block).
                    "q4_0" => k::q4_0_kv::quantize_row(e, o),
                    _ => unreachable!("unknown quant-KV format {}", fmt.name),
                }
            }
        }
    }
    packed
}

/// Inverse of [`quantize_kv_cache`]: dequantize a packed KV cache back to the
/// f32 `[n_kv_heads, max_ctx, head_dim]` layout, using the SAME per-block CPU
/// decoders the production KV reader uses. Feeds the SAME-QUANT flash reference
/// (quantize → dequantize round-trip of the original cache) so the parity probe
/// measures the kernel's correctness, not the KV quantization loss.
fn dequant_kv_cache(
    fmt: &QuantKvFormat,
    packed: &[u8],
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    upto: usize,
) -> Vec<f32> {
    let blocks_per_row = head_dim / fmt.block_elems;
    let bytes_per_row = blocks_per_row * fmt.block_bytes;
    let mut out = vec![0f32; n_kv_heads * max_ctx * head_dim];
    for h in 0..n_kv_heads {
        for t in 0..upto {
            let src = (h * max_ctx + t) * bytes_per_row;
            let dst = (h * max_ctx + t) * head_dim;
            let prow = &packed[src..src + bytes_per_row];
            let orow = &mut out[dst..dst + head_dim];
            match fmt.name {
                "mxfp4" => k::mxfp_kv::dequantize_row_mxfp4(prow, orow),
                "mxfp6" => k::mxfp_kv::dequantize_row_mxfp6(prow, orow),
                "mxfp8" => k::mxfp_kv::dequantize_row_mxfp8(prow, orow),
                "nvfp4" => {
                    // nvfp4 exposes a per-BLOCK decoder; loop the row's blocks.
                    for b in 0..blocks_per_row {
                        k::nvfp4::dequantize_block(
                            &prow[b * fmt.block_bytes..(b + 1) * fmt.block_bytes],
                            &mut orow[b * fmt.block_elems..(b + 1) * fmt.block_elems],
                        );
                    }
                }
                // q4_0 decodes a whole row (dequantize_row handles head_dim/32
                // blocks), inverse of the quantize_row used above.
                "q4_0" => k::q4_0_kv::dequantize_row(prow, orow),
                _ => unreachable!("unknown quant-KV format {}", fmt.name),
            }
        }
    }
    out
}

// ---- Per-row-scale KV quantizers (Q8_0) ----
// Q8_0 KV does NOT use `QuantKvFormat`'s block layout: the engine's
// `KvLayer::Q8_0` stores K/V as a PLAIN i8 slab [n_kv_heads, max_ctx, head_dim]
// (one byte/element) + a SEPARATE per-row absmax f32 scale in a parallel buffer
// [n_kv_heads*max_ctx] (indexed `kv_h*max_ctx + t`). The flash kernels take the
// slab + scales as distinct arguments, so this needs its own quantizer/dequant
// + probe path. `code = round(val*127/absmax)` (symmetric), `scale = absmax/127`
// — the probe's same-quant reference dequantizes the IDENTICAL slab+scales, so
// it measures kernel correctness independent of the exact quant formula.

/// Quantize a KV cache to the Q8_0 per-row-scale layout. Returns
/// `(i8 slab [n_kv_heads*max_ctx*head_dim], f32 scales [n_kv_heads*max_ctx])`.
fn quantize_kv_q8_0(
    cache: &[f32],
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    upto: usize,
) -> (Vec<i8>, Vec<f32>) {
    let mut slab = vec![0i8; n_kv_heads * max_ctx * head_dim];
    let mut scales = vec![0f32; n_kv_heads * max_ctx];
    for h in 0..n_kv_heads {
        for t in 0..upto {
            let row = (h * max_ctx + t) * head_dim;
            let r = &cache[row..row + head_dim];
            let absmax = r.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let (scale, inv) = if absmax > 0.0 {
                (absmax / 127.0, 127.0 / absmax)
            } else {
                (0.0, 0.0)
            };
            scales[h * max_ctx + t] = scale;
            for i in 0..head_dim {
                slab[row + i] = (r[i] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    (slab, scales)
}

/// Same-quant dequant of a Q8_0 KV slab: `val = code * scale` (per row). The
/// exact inverse of [`quantize_kv_q8_0`], for the same-quant flash reference.
fn dequant_kv_q8_0(
    slab: &[i8],
    scales: &[f32],
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    upto: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; n_kv_heads * max_ctx * head_dim];
    for h in 0..n_kv_heads {
        for t in 0..upto {
            let row = (h * max_ctx + t) * head_dim;
            let scale = scales[h * max_ctx + t];
            for i in 0..head_dim {
                out[row + i] = slab[row + i] as f32 * scale;
            }
        }
    }
    out
}

/// Reinterpret an `&[i8]` slab as the `&[u8]` byte view the device-buffer
/// uploaders expect (i8 and u8 have identical layout; the kernels read the
/// bytes as signed).
fn i8_as_bytes(slab: &[i8]) -> &[u8] {
    // SAFETY: i8 and u8 are both 1-byte, same alignment; reinterpreting the
    // slice for a read-only H2D copy is sound.
    unsafe { std::slice::from_raw_parts(slab.as_ptr() as *const u8, slab.len()) }
}

// ---- Per-row-scale KV quantizers (TQ / TurboQuant) ----
// TQ KV is the engine's KvLayer::Tq: each head_dim row is WHT-rotated + packed
// to `bits`-per-element level codes (`turboquant::bytes_per_block(head_dim,
// bits)` bytes/row) with a SEPARATE per-row f32 scale [n_kv_heads*max_ctx]. The
// flash kernels take the packed slab + scales + a runtime `bits` arg. Same probe
// shape as Q8_0, plus `bits`. Parity is bits-independent (same-quant reference
// uses the identical `dequantize_row`, which reverses the WHT + scale).

/// Quantize a KV cache to the TQ per-row layout at `bits`. Returns
/// `(packed slab [n_kv_heads*max_ctx*bytes_per_block], f32 scales
/// [n_kv_heads*max_ctx])`.
fn quantize_kv_tq(
    cache: &[f32],
    bits: u8,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    upto: usize,
) -> (Vec<u8>, Vec<f32>) {
    let bpr = k::turboquant::bytes_per_block(head_dim, bits);
    let mut slab = vec![0u8; n_kv_heads * max_ctx * bpr];
    let mut scales = vec![0f32; n_kv_heads * max_ctx];
    let mut row = vec![0f32; head_dim];
    for h in 0..n_kv_heads {
        for t in 0..upto {
            let ridx = h * max_ctx + t;
            let src = ridx * head_dim;
            row.copy_from_slice(&cache[src..src + head_dim]);
            let p = ridx * bpr;
            // quantize_row WHT-rotates `row` in place + returns the per-row scale.
            scales[ridx] = k::turboquant::quantize_row(&mut row, bits, &mut slab[p..p + bpr]);
        }
    }
    (slab, scales)
}

/// Same-quant dequant of a TQ KV slab (inverse WHT + per-row scale): the exact
/// inverse of [`quantize_kv_tq`], for the same-quant flash reference.
fn dequant_kv_tq(
    slab: &[u8],
    scales: &[f32],
    bits: u8,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    upto: usize,
) -> Vec<f32> {
    let bpr = k::turboquant::bytes_per_block(head_dim, bits);
    let mut out = vec![0f32; n_kv_heads * max_ctx * head_dim];
    for h in 0..n_kv_heads {
        for t in 0..upto {
            let ridx = h * max_ctx + t;
            let p = ridx * bpr;
            let dst = ridx * head_dim;
            k::turboquant::dequantize_row(
                &slab[p..p + bpr],
                scales[ridx],
                bits,
                &mut out[dst..dst + head_dim],
            );
        }
    }
    out
}

/// Representative TQ bit-width for the parity probes. Parity is bits-independent
/// (same-quant reference), so one value exercises the pack/unpack + kernel path;
/// 2-bit is the mid-range sub-byte case (avoids tq1's sign-only + tq8's
/// byte-aligned edges).
const TQ_PROBE_BITS: u8 = 2;

/// Feature 1a parity probe: the WHOLE device-resident DECODE attention block
/// (`rsl_decode_attn_block_usm`) vs a CPU reference computing the identical
/// sequence on identical inputs. This is the only orchestration probe — the
/// individual kernels (matvec / flash / rmsnorm) are already covered above — so
/// it validates the CHAINING, the f32-activation residency, and the f16 KV-mirror
/// scatter/read. Q4_K weights, a small realistic shape, a short pre-seeded KV
/// history (so the flash spans multiple positions). cos ~1.0 / small max_rel:
/// the chain is f32 end-to-end, the only lossy step is the f16 KV mirror (same
/// rounding the per-op decode path carries), so the gate matches the f32 flash
/// probe's (cos > 0.995, max_rel < 0.10).
///
/// This probe exercises the FFN-INCLUSIVE path: it passes the dense SwiGLU FFN
/// weights (gate/up/down) so the block runs gate/up→silu→down→residual on-device
/// too, and grades the FINAL `hidden` (attention residual + FFN residual) against
/// a CPU reference that computes attention AND the same SwiGLU FFN. (When the FFN
/// runs, `h_norm2` is an unread intermediate, so it is not graded — the device
/// doesn't copy it back.) The attention-only path is covered by production decode
/// + is the fallback; this validates the bigger per-layer win.
///
/// It also passes q/k/v biases (Qwen2) and per-head q/k RMSNorm weights (Qwen3), so
/// the reference applies them in the forward's order — projection, bias, head
/// norm, RoPE — and the block's handling of both is graded with everything else.
/// `moe:dev_ffn_sycl` — the MoE decode FFN (`sk::moe_ffn_usm`) on the residual an
/// attention-only decode block left on the device: `top_k` routed experts (gate / up one
/// format, down another) and then a WIDER shared expert over the same staged input (its
/// call grows the slab, which must keep that input), the residual read back by the drain.
/// Graded as the layer's FFN DELTA against the CPU reference `Σ_e w_e · W_down_e ·
/// (silu(W_gate_e x) ⊙ W_up_e x)` over the block's own returned `h_norm2`, for several
/// format pairs and a single-expert call.
fn probe_moe_ffn_sycl(stream: &sk::SyclStream, name: &str, started: Instant) {
    use std::ffi::c_void;
    const HEAD_DIM: usize = 64;
    const N_HEADS: usize = 4;
    const N_KV: usize = 2;
    const D_MODEL: usize = 512;
    const D_FF: usize = 512;
    const D_FF_SHARED: usize = 2560;
    const TOP_K: usize = 4;
    const MAX_CTX: usize = 8;
    const EPS: f32 = 1e-5;
    let d_q = N_HEADS * HEAD_DIM;
    let d_kv = N_KV * HEAD_DIM;
    let code = |n: &str| match n {
        "q4_k" => Some(0),
        "q8_0" => Some(1),
        "q6_k" => Some(2),
        o => sycl_block_w8_code(o),
    };
    let layout = |n: &str| LAYOUTS.iter().find(|l| l.name == n).expect("layout");
    // Attention weights (Q4_K) for the block that leaves the residual on the device.
    let q4k = layout("q4_k");
    let wq = gen_quant_bytes(q4k, d_q, D_MODEL, 0x0101);
    let wk = gen_quant_bytes(q4k, d_kv, D_MODEL, 0x0202);
    let wv = gen_quant_bytes(q4k, d_kv, D_MODEL, 0x0303);
    let wo = gen_quant_bytes(q4k, D_MODEL, d_q, 0x0404);
    let mut rng = XorShift(0x0E0F);
    let hidden0: Vec<f32> = (0..D_MODEL).map(|_| rng.f32_pm(0.6)).collect();
    let attn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let ffn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let inv_freq: Vec<f32> = (0..HEAD_DIM / 2)
        .map(|j| 1.0f32 / 10000f32.powf(2.0 * j as f32 / HEAD_DIM as f32))
        .collect();
    let up = |b: &[u8]| -> sk::Result<sk::SyclSharedBuffer<u8>> {
        let mut x = sk::SyclSharedBuffer::<u8>::alloc(stream, b.len())?;
        x.as_mut_slice().copy_from_slice(b);
        Ok(x)
    };
    let attn = (|| -> sk::Result<_> {
        Ok((
            up(&wq)?,
            up(&wk)?,
            up(&wv)?,
            up(&wo)?,
            sk::SyclSharedBuffer::<u16>::alloc(stream, N_KV * MAX_CTX * HEAD_DIM)?,
            sk::SyclSharedBuffer::<u16>::alloc(stream, N_KV * MAX_CTX * HEAD_DIM)?,
        ))
    })();
    let Ok((wqb, wkb, wvb, wob, mut kmir, mut vmir)) = attn else {
        emit(name, "KERNEL_ERR", "usm-alloc-failed");
        return;
    };
    // (gate / up format, down format): the K-quant pair real MoE GGUFs ship, the legacy
    // pairs (Qwen1.5-MoE's Q5_0 / Q8_0 downs) and a generic-lane format.
    let pairs: [(&str, &str); 4] = [
        ("q4_k", "q6_k"),
        ("q4_k", "q5_0"),
        ("q8_0", "q8_0"),
        ("iq4_xs", "q4_k"),
    ];
    let mut worst_cos = 1.0f64;
    let mut worst_rel = 0.0f64;
    let mut ok_all = true;
    let mut cases = 0usize;
    for (pi, &(fgu, fd)) in pairs.iter().enumerate() {
        let (Some(kgu), Some(kd)) = (code(fgu), code(fd)) else {
            emit(name, "KERNEL_ERR", &format!("no-block-code {fgu}/{fd}"));
            return;
        };
        let (lgu, ld) = (layout(fgu), layout(fd));
        let (mv_gu, mv_d) = (cpu_matvec_for(fgu), cpu_matvec_for(fd));
        let seed = 0x1000 * (pi as u32 + 1);
        let n_exp = TOP_K + 1;
        let g: Vec<Vec<u8>> = (0..n_exp)
            .map(|e| {
                let ff = if e == TOP_K { D_FF_SHARED } else { D_FF };
                gen_quant_bytes(lgu, ff, D_MODEL, seed + 3 * e as u32)
            })
            .collect();
        let u: Vec<Vec<u8>> = (0..n_exp)
            .map(|e| {
                let ff = if e == TOP_K { D_FF_SHARED } else { D_FF };
                gen_quant_bytes(lgu, ff, D_MODEL, seed + 3 * e as u32 + 1)
            })
            .collect();
        let dn: Vec<Vec<u8>> = (0..n_exp)
            .map(|e| {
                let ff = if e == TOP_K { D_FF_SHARED } else { D_FF };
                gen_quant_bytes(ld, D_MODEL, ff, seed + 3 * e as u32 + 2)
            })
            .collect();
        let bufs = (|| -> sk::Result<Vec<_>> {
            (0..n_exp)
                .map(|e| Ok((up(&g[e])?, up(&u[e])?, up(&dn[e])?)))
                .collect()
        })();
        let Ok(bufs) = bufs else {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        };
        let routed_w: Vec<f32> = (0..TOP_K).map(|e| 0.1 + 0.2 * e as f32).collect();
        let shared_w = 0.7f32;
        // Every routed expert, then one alone (a top-1 call).
        for n_routed in [TOP_K, 1] {
            kmir.as_mut_slice().fill(0);
            vmir.as_mut_slice().fill(0);
            let mut hidden = hidden0.clone();
            let mut hnorm2 = vec![0f32; D_MODEL];
            let (mut k_row, mut v_row) = (vec![0f32; d_kv], vec![0f32; d_kv]);
            // SAFETY: the weights and mirrors are USM on `stream`; the host slices are
            // sized to the dims; the unchained block syncs before returning.
            let res = unsafe {
                sk::decode_attn_block_usm_raw(
                    stream,
                    wqb.as_ptr() as *const c_void,
                    0,
                    wkb.as_ptr() as *const c_void,
                    0,
                    wvb.as_ptr() as *const c_void,
                    0,
                    wob.as_ptr() as *const c_void,
                    0,
                    None,
                    attn_norm.as_ptr(),
                    ffn_norm.as_ptr(),
                    inv_freq.as_ptr(),
                    hidden.as_mut_ptr(),
                    hnorm2.as_mut_ptr(),
                    k_row.as_mut_ptr(),
                    v_row.as_mut_ptr(),
                    kmir.as_mut_ptr(),
                    vmir.as_mut_ptr(),
                    N_HEADS as u32,
                    N_KV as u32,
                    HEAD_DIM as u32,
                    D_MODEL as u32,
                    0,
                    MAX_CTX as u32,
                    1,
                    EPS,
                    0,
                    0.0,
                    sk::DecodeBlockExtras::default(),
                    sk::DecodeBlockChain {
                        slot: 0,
                        n_slots: 1,
                        hidden_resident: false,
                        defer: false,
                    },
                )
            };
            match res {
                Ok((true, _)) => {}
                Ok((false, _)) => {
                    emit(name, "SKIP", "attention-block-declined");
                    return;
                }
                Err(e) => {
                    emit(name, "KERNEL_ERR", &format!("attn-block {e}"));
                    return;
                }
            }
            let hidden_a = hidden.clone();
            let ptrs = |sel: usize, r: std::ops::Range<usize>| -> Vec<*const c_void> {
                r.map(|e| {
                    let b = match sel {
                        0 => &bufs[e].0,
                        1 => &bufs[e].1,
                        _ => &bufs[e].2,
                    };
                    b.as_ptr() as *const c_void
                })
                .collect()
            };
            // SAFETY: every pointer is a USM weight of its stated format and shape on
            // `stream`, alive until the drain below syncs.
            let ran = unsafe {
                sk::moe_ffn_usm(
                    stream,
                    Some(&hnorm2),
                    D_MODEL,
                    D_FF,
                    &ptrs(0, 0..n_routed),
                    &ptrs(1, 0..n_routed),
                    kgu,
                    &ptrs(2, 0..n_routed),
                    kd,
                    &routed_w[..n_routed],
                )
                .and_then(|a| {
                    Ok(a && sk::moe_ffn_usm(
                        stream,
                        None,
                        D_MODEL,
                        D_FF_SHARED,
                        &ptrs(0, TOP_K..TOP_K + 1),
                        &ptrs(1, TOP_K..TOP_K + 1),
                        kgu,
                        &ptrs(2, TOP_K..TOP_K + 1),
                        kd,
                        &[shared_w],
                    )?)
                })
            };
            match ran {
                Ok(true) => {}
                Ok(false) => {
                    emit(name, "SKIP", &format!("moe-ffn-declined {fgu}/{fd}"));
                    return;
                }
                Err(e) => {
                    emit(name, "KERNEL_ERR", &format!("moe-ffn {e}"));
                    return;
                }
            }
            // SAFETY: the stream's block slab holds the residual (the calls above).
            match unsafe { sk::decode_block_drain(stream, Some(&mut hidden)) } {
                Ok(Some(_)) => {}
                Ok(None) => {
                    emit(name, "KERNEL_ERR", "drain-no-residual");
                    return;
                }
                Err(e) => {
                    emit(name, "KERNEL_ERR", &format!("drain {e}"));
                    return;
                }
            }
            // CPU reference over the block's own h_norm2.
            let mut delta_ref = vec![0f32; D_MODEL];
            let experts = (0..n_routed)
                .map(|e| (e, routed_w[e], D_FF))
                .chain(std::iter::once((TOP_K, shared_w, D_FF_SHARED)));
            for (e, w, ff) in experts {
                let (mut gv, mut uv, mut av) = (vec![0f32; ff], vec![0f32; ff], vec![0f32; ff]);
                mv_gu(&g[e], &hnorm2, &mut gv, ff, D_MODEL);
                mv_gu(&u[e], &hnorm2, &mut uv, ff, D_MODEL);
                k::silu_mul_f32(&gv, &uv, &mut av);
                let mut o = vec![0f32; D_MODEL];
                mv_d(&dn[e], &av, &mut o, D_MODEL, ff);
                for (d, x) in delta_ref.iter_mut().zip(&o) {
                    *d += w * x;
                }
            }
            if !delta_ref.iter().all(|v| v.is_finite()) {
                emit(name, "SKIP", "cpu-reference-nonfinite");
                return;
            }
            let delta_dev: Vec<f32> = hidden.iter().zip(&hidden_a).map(|(h, a)| h - a).collect();
            // Only the f32 summation order differs from the reference: scale-relative.
            let (cos, _) = compare(&delta_dev, &delta_ref);
            let rel = scale_err(&delta_dev, &delta_ref);
            cases += 1;
            worst_cos = worst_cos.min(cos);
            worst_rel = worst_rel.max(rel);
            if !(cos > 0.99999 && rel < 1e-3) {
                ok_all = false;
            }
        }
    }
    let ms = started.elapsed().as_millis();
    emit(
        name,
        if ok_all { "OK" } else { "MISCOMPUTE" },
        &format!(
            "cos={worst_cos:.6} scale_err={worst_rel:.2e} cases={cases} \
             (q4_k/q6_k q4_k/q5_0 q8_0/q8_0 iq4_xs/q4_k, top{TOP_K}+top1, shared {D_FF_SHARED}) ms={ms}"
        ),
    );
}

/// `moe:dev_prefill_sycl`: a MoE layer's prefill on the SYCL device — the prefill block
/// run ATTENTION-ONLY (`d_ff = 0`) keeps the residual on the device, its FFN input is
/// fetched for routing, and `moe_prefill_usm` runs the sorted (token, pick) rows' expert
/// GEMMs, the shared expert and the combine into the kept residual. Graded on the FFN's
/// delta (the residual after minus before) against the CPU reference over the block's own
/// FFN input: f32 activations (summation order only) and W8A8 (every format's int8 GEMM:
/// lossy, a looser bound — what it checks is the quantized rows' offsets per group).
fn probe_moe_prefill_sycl(stream: &sk::SyclStream, name: &str, started: Instant) {
    use std::ffi::c_void;
    const HEAD_DIM: usize = 64;
    const N_HEADS: usize = 4;
    const N_KV: usize = 2;
    const D_MODEL: usize = 512;
    const D_FF: usize = 512;
    const D_FF_SHARED: usize = 1024;
    const N_EXP: usize = 6;
    const TOP_K: usize = 2;
    const MAX_CTX: usize = 64;
    const EPS: f32 = 1e-5;
    let d_q = N_HEADS * HEAD_DIM;
    let d_kv = N_KV * HEAD_DIM;
    let code = |n: &str| match n {
        "q4_k" => Some(0),
        "q8_0" => Some(1),
        "q6_k" => Some(2),
        o => sycl_block_w8_code(o),
    };
    let layout = |n: &str| LAYOUTS.iter().find(|l| l.name == n).expect("layout");
    let q4k = layout("q4_k");
    let wq = gen_quant_bytes(q4k, d_q, D_MODEL, 0x2101);
    let wk = gen_quant_bytes(q4k, d_kv, D_MODEL, 0x2202);
    let wv = gen_quant_bytes(q4k, d_kv, D_MODEL, 0x2303);
    let wo = gen_quant_bytes(q4k, D_MODEL, d_q, 0x2404);
    let mut rng = XorShift(0x2E0F);
    let attn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let ffn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let inv_freq: Vec<f32> = (0..HEAD_DIM / 2)
        .map(|j| 1.0f32 / 10000f32.powf(2.0 * j as f32 / HEAD_DIM as f32))
        .collect();
    let up = |b: &[u8]| -> sk::Result<sk::SyclSharedBuffer<u8>> {
        let mut x = sk::SyclSharedBuffer::<u8>::alloc(stream, b.len())?;
        x.as_mut_slice().copy_from_slice(b);
        Ok(x)
    };
    let attn = (|| -> sk::Result<_> {
        Ok((
            up(&wq)?,
            up(&wk)?,
            up(&wv)?,
            up(&wo)?,
            sk::SyclSharedBuffer::<u16>::alloc(stream, N_KV * MAX_CTX * HEAD_DIM)?,
            sk::SyclSharedBuffer::<u16>::alloc(stream, N_KV * MAX_CTX * HEAD_DIM)?,
        ))
    })();
    let Ok((wqb, wkb, wvb, wob, mut kmir, mut vmir)) = attn else {
        emit(name, "KERNEL_ERR", "usm-alloc-failed");
        return;
    };
    let pairs: [(&str, &str); 4] = [
        ("q4_k", "q6_k"),
        ("q4_k", "q5_0"),
        ("q8_0", "q8_0"),
        ("iq4_xs", "q4_k"),
    ];
    let mut worst = [(1.0f64, 0.0f64); 2]; // (cos, scale_err): f32, W8A8
    let mut ok_all = true;
    let mut cases = 0usize;
    for (pi, &(fgu, fd)) in pairs.iter().enumerate() {
        let (Some(kgu), Some(kd)) = (code(fgu), code(fd)) else {
            emit(name, "KERNEL_ERR", &format!("no-block-code {fgu}/{fd}"));
            return;
        };
        let (lgu, ld) = (layout(fgu), layout(fd));
        let (mv_gu, mv_d) = (cpu_matvec_for(fgu), cpu_matvec_for(fd));
        let seed = 0x3000 * (pi as u32 + 1);
        // Experts 0..N_EXP routed, N_EXP the shared one.
        let ff_of = |e: usize| if e == N_EXP { D_FF_SHARED } else { D_FF };
        let g: Vec<Vec<u8>> = (0..=N_EXP)
            .map(|e| gen_quant_bytes(lgu, ff_of(e), D_MODEL, seed + 3 * e as u32))
            .collect();
        let u: Vec<Vec<u8>> = (0..=N_EXP)
            .map(|e| gen_quant_bytes(lgu, ff_of(e), D_MODEL, seed + 3 * e as u32 + 1))
            .collect();
        let dn: Vec<Vec<u8>> = (0..=N_EXP)
            .map(|e| gen_quant_bytes(ld, D_MODEL, ff_of(e), seed + 3 * e as u32 + 2))
            .collect();
        let bufs = (|| -> sk::Result<Vec<_>> {
            (0..=N_EXP)
                .map(|e| Ok((up(&g[e])?, up(&u[e])?, up(&dn[e])?)))
                .collect()
        })();
        let Ok(bufs) = bufs else {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        };
        // 24 tokens (the 2-fragment tile) and 40 (the 4-fragment one); f32 and W8A8.
        for (n_tok, w8) in [(24usize, false), (40, false), (24, true), (40, true)] {
            kmir.as_mut_slice().fill(0);
            vmir.as_mut_slice().fill(0);
            let mut hidden: Vec<f32> = (0..n_tok * D_MODEL).map(|_| rng.f32_pm(0.6)).collect();
            let weights = sk::PrefillBlockWeights {
                q: sk::BlockWeight {
                    ptr: wqb.as_ptr() as *const c_void,
                    kind: 0,
                },
                k: sk::BlockWeight {
                    ptr: wkb.as_ptr() as *const c_void,
                    kind: 0,
                },
                v: sk::BlockWeight {
                    ptr: wvb.as_ptr() as *const c_void,
                    kind: 0,
                },
                o: sk::BlockWeight {
                    ptr: wob.as_ptr() as *const c_void,
                    kind: 0,
                },
                gate: sk::BlockWeight {
                    ptr: std::ptr::null(),
                    kind: 0,
                },
                up: sk::BlockWeight {
                    ptr: std::ptr::null(),
                    kind: 0,
                },
                down: sk::BlockWeight {
                    ptr: std::ptr::null(),
                    kind: 0,
                },
                d_ff: 0,
            };
            let mut kc = vec![0f32; d_kv * MAX_CTX];
            let mut vc = vec![0f32; d_kv * MAX_CTX];
            let shape = sk::PrefillBlockShape {
                n_heads: N_HEADS as u32,
                n_kv_heads: N_KV as u32,
                head_dim: HEAD_DIM as u32,
                d_model: D_MODEL as u32,
                kv_len_base: 0,
                n_new: n_tok as u32,
                max_ctx: MAX_CTX as u32,
                rms_eps: EPS,
                window: 0,
                softcap: 0.0,
            };
            // SAFETY: the weights and mirrors are USM on `stream`; the host slices are
            // sized to the dims; the block waits before returning.
            let res = unsafe {
                sk::prefill_block_usm_raw(
                    stream,
                    &weights,
                    attn_norm.as_ptr(),
                    ffn_norm.as_ptr(),
                    inv_freq.as_ptr(),
                    sk::DecodeBlockExtras::default(),
                    hidden.as_mut_ptr(),
                    sk::HostKvPtr::F32 {
                        k: kc.as_mut_ptr(),
                        v: vc.as_mut_ptr(),
                    },
                    kmir.as_mut_ptr(),
                    vmir.as_mut_ptr(),
                    shape,
                    false,
                    true,
                    0,
                )
            };
            match res {
                Ok(true) => {}
                Ok(false) => {
                    emit(name, "SKIP", "attention-only-block-declined");
                    return;
                }
                Err(e) => {
                    emit(name, "KERNEL_ERR", &format!("attn-block {e}"));
                    return;
                }
            }
            let mut hn = vec![0f32; n_tok * D_MODEL];
            let mut hidden_a = vec![0f32; n_tok * D_MODEL];
            match (
                sk::prefill_block_fetch_ffn_in(stream, &mut hn),
                sk::prefill_block_fetch_hidden(stream, &mut hidden_a),
            ) {
                (Ok(true), Ok(true)) => {}
                (a, b) => {
                    emit(
                        name,
                        "KERNEL_ERR",
                        &format!("fetch ffn_in={a:?} hidden={b:?}"),
                    );
                    return;
                }
            }
            // Picks: two distinct experts a token, weights in (0.1, 0.9).
            let picks: Vec<[(usize, f32); TOP_K]> = (0..n_tok)
                .map(|t| {
                    let e0 = t % N_EXP;
                    let e1 = (e0 + 1 + t % (N_EXP - 1)) % N_EXP;
                    [(e0, 0.5 + rng.f32_pm(0.4)), (e1, 0.5 + rng.f32_pm(0.4))]
                })
                .collect();
            let shared_scale: Vec<f32> = (0..n_tok).map(|_| 0.5 + rng.f32_pm(0.4)).collect();
            // Sort the (token, pick) rows by expert (moe.rs' grouping).
            let mut perm = Vec::with_capacity(n_tok * TOP_K);
            let mut combine = vec![0i32; n_tok * TOP_K];
            let mut wts = vec![0f32; n_tok * TOP_K];
            let (mut start, mut cnt, mut ge) = (Vec::new(), Vec::new(), Vec::new());
            for e in 0..N_EXP {
                let s0 = perm.len();
                for (t, p) in picks.iter().enumerate() {
                    for (j, &(pe, w)) in p.iter().enumerate() {
                        if pe == e {
                            combine[t * TOP_K + j] = perm.len() as i32;
                            wts[t * TOP_K + j] = w;
                            perm.push(t as i32);
                        }
                    }
                }
                if perm.len() > s0 {
                    start.push(s0 as i32);
                    cnt.push((perm.len() - s0) as i32);
                    ge.push(e);
                }
            }
            let ptrs = |sel: usize| -> Vec<*const c_void> {
                ge.iter()
                    .map(|&e| {
                        let b = match sel {
                            0 => &bufs[e].0,
                            1 => &bufs[e].1,
                            _ => &bufs[e].2,
                        };
                        b.as_ptr() as *const c_void
                    })
                    .collect()
            };
            let (pg, pu, pd) = (ptrs(0), ptrs(1), ptrs(2));
            let routed = sk::MoePrefillRouted {
                top_k: TOP_K,
                perm: &perm,
                combine: &combine,
                wts: &wts,
                start: &start,
                cnt: &cnt,
                gate: &pg,
                up: &pu,
                kgu,
                down: &pd,
                kd,
                d_ff: D_FF,
            };
            let shared = sk::MoePrefillShared {
                gate: bufs[N_EXP].0.as_ptr() as *const c_void,
                up: bufs[N_EXP].1.as_ptr() as *const c_void,
                kgu,
                down: bufs[N_EXP].2.as_ptr() as *const c_void,
                kd,
                d_ff: D_FF_SHARED,
                scale: Some(shared_scale.as_slice()),
            };
            let codes = if w8 { 0x7FFFF } else { 0 };
            // SAFETY: every pointer is a USM weight of its stated format and shape on
            // `stream`, alive until the fetch below syncs.
            let ran = unsafe {
                sk::moe_prefill_usm(stream, n_tok, D_MODEL, &routed, Some(&shared), codes)
            };
            match ran {
                Ok(true) => {}
                Ok(false) => {
                    emit(name, "SKIP", &format!("moe-prefill-declined {fgu}/{fd}"));
                    return;
                }
                Err(e) => {
                    emit(name, "KERNEL_ERR", &format!("moe-prefill {e}"));
                    return;
                }
            }
            let mut hidden_b = vec![0f32; n_tok * D_MODEL];
            match sk::prefill_block_fetch_hidden(stream, &mut hidden_b) {
                Ok(true) => {}
                r => {
                    emit(name, "KERNEL_ERR", &format!("fetch hidden {r:?}"));
                    return;
                }
            }
            // CPU reference over the block's own FFN input, every token's picks + shared.
            let mut delta_ref = vec![0f32; n_tok * D_MODEL];
            for t in 0..n_tok {
                let x = &hn[t * D_MODEL..(t + 1) * D_MODEL];
                let experts = picks[t]
                    .iter()
                    .copied()
                    .chain(std::iter::once((N_EXP, shared_scale[t])));
                for (e, w) in experts {
                    let ff = ff_of(e);
                    let (mut gv, mut uv, mut av) = (vec![0f32; ff], vec![0f32; ff], vec![0f32; ff]);
                    mv_gu(&g[e], x, &mut gv, ff, D_MODEL);
                    mv_gu(&u[e], x, &mut uv, ff, D_MODEL);
                    k::silu_mul_f32(&gv, &uv, &mut av);
                    let mut o = vec![0f32; D_MODEL];
                    mv_d(&dn[e], &av, &mut o, D_MODEL, ff);
                    for (d, v) in delta_ref[t * D_MODEL..(t + 1) * D_MODEL].iter_mut().zip(&o) {
                        *d += w * v;
                    }
                }
            }
            if !delta_ref.iter().all(|v| v.is_finite()) {
                emit(name, "SKIP", "cpu-reference-nonfinite");
                return;
            }
            let delta_dev: Vec<f32> = hidden_b.iter().zip(&hidden_a).map(|(b, a)| b - a).collect();
            let (cos, _) = compare(&delta_dev, &delta_ref);
            let rel = scale_err(&delta_dev, &delta_ref);
            cases += 1;
            let wi = w8 as usize;
            worst[wi].0 = worst[wi].0.min(cos);
            worst[wi].1 = worst[wi].1.max(rel);
            let pass = if w8 {
                cos > 0.999
            } else {
                cos > 0.99999 && rel < 1e-3
            };
            if !pass {
                ok_all = false;
            }
        }
    }
    let ms = started.elapsed().as_millis();
    emit(
        name,
        if ok_all { "OK" } else { "MISCOMPUTE" },
        &format!(
            "f32 cos={:.6} scale_err={:.2e} | w8a8 cos={:.6} scale_err={:.2e} cases={cases} \
             (q4_k/q6_k q4_k/q5_0 q8_0/q8_0 iq4_xs/q4_k, {N_EXP} experts top{TOP_K} + shared \
             {D_FF_SHARED}, 24 + 40 tokens) ms={ms}",
            worst[0].0, worst[0].1, worst[1].0, worst[1].1
        ),
    );
}

fn probe_decode_block(stream: &sk::SyclStream, name: &str, started: Instant) {
    use std::ffi::c_void;
    const HEAD_DIM: usize = 128;
    const N_HEADS: usize = 8;
    const N_KV: usize = 2;
    const D_MODEL: usize = 1024;
    const D_FF: usize = 2048; // SwiGLU FFN inner dim (256-aligned for Q4_K)
    const MAX_CTX: usize = 64;
    // 37 seeded history rows + this token => kv_len = 38: three splits of 13 positions, so the
    // flash decode's split merge and its 4-position steps' masked tail are both graded
    const POS: usize = 37;
    const EPS: f32 = 1e-5;
    const THETA: f32 = 10000.0;
    let d_q = N_HEADS * HEAD_DIM;
    let d_kv = N_KV * HEAD_DIM;
    let half = HEAD_DIM / 2;
    let kv_len = POS + 1;

    // Q4_K weights (M x K packed bytes): Wq [d_q x D_MODEL], Wk/Wv [d_kv x
    // D_MODEL], Wo [D_MODEL x d_q]. Same synthesis + CPU reference matvec the
    // matvec probes use, so the per-row dequant matches the device kernel. The
    // dense-FFN weights: Wgate/Wup [D_FF x D_MODEL], Wdown [D_MODEL x D_FF].
    let layout = LAYOUTS
        .iter()
        .find(|l| l.name == "q4_k")
        .expect("q4_k layout");
    let cpu_mv = cpu_matvec_for("q4_k");
    let wq = gen_quant_bytes(layout, d_q, D_MODEL, 0x1111);
    let wk = gen_quant_bytes(layout, d_kv, D_MODEL, 0x2222);
    let wv = gen_quant_bytes(layout, d_kv, D_MODEL, 0x3333);
    let wo = gen_quant_bytes(layout, D_MODEL, d_q, 0x4444);
    let wgate = gen_quant_bytes(layout, D_FF, D_MODEL, 0x5555);
    let wup = gen_quant_bytes(layout, D_FF, D_MODEL, 0x6666);
    let wdown = gen_quant_bytes(layout, D_MODEL, D_FF, 0x7777);

    // Norms, hidden, inv_freq, and the synthetic KV history.
    let mut rng = XorShift(0xDEC0DE);
    let hidden0: Vec<f32> = (0..D_MODEL).map(|_| rng.f32_pm(0.6)).collect();
    let attn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let ffn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let inv_freq: Vec<f32> = (0..half)
        .map(|j| 1.0f32 / THETA.powf(2.0 * j as f32 / HEAD_DIM as f32))
        .collect();
    // History rows [0, POS) per kv-head (head-major), as f32 then f16-rounded.
    let hist_elems = N_KV * MAX_CTX * HEAD_DIM;
    let mut k_hist_f16 = vec![0u16; hist_elems];
    let mut v_hist_f16 = vec![0u16; hist_elems];
    for h in 0..N_KV {
        for t in 0..POS {
            for d in 0..HEAD_DIM {
                let idx = (h * MAX_CTX + t) * HEAD_DIM + d;
                k_hist_f16[idx] = half::f16::from_f32(rng.f32_pm(0.6)).to_bits();
                v_hist_f16[idx] = half::f16::from_f32(rng.f32_pm(0.6)).to_bits();
            }
        }
    }
    let b_q: Vec<f32> = (0..d_q).map(|_| rng.f32_pm(0.3)).collect();
    let b_k: Vec<f32> = (0..d_kv).map(|_| rng.f32_pm(0.3)).collect();
    let b_v: Vec<f32> = (0..d_kv).map(|_| rng.f32_pm(0.3)).collect();
    let q_norm: Vec<f32> = (0..HEAD_DIM).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let k_norm: Vec<f32> = (0..HEAD_DIM).map(|_| 0.5 + rng.f32_pm(0.2)).collect();

    // ---- CPU reference (identical op sequence) ----
    let rope = |qk: &mut [f32], nh: usize| {
        for hh in 0..nh {
            let base = hh * HEAD_DIM;
            for j in 0..half {
                let angle = POS as f32 * inv_freq[j];
                let (s, c) = angle.sin_cos();
                let x0 = qk[base + j];
                let x1 = qk[base + j + half];
                qk[base + j] = x0 * c - x1 * s;
                qk[base + j + half] = x0 * s + x1 * c;
            }
        }
    };
    let mut hnorm = vec![0f32; D_MODEL];
    k::rmsnorm_f32_row(&hidden0, &attn_norm, &mut hnorm, EPS);
    let mut q_ref = vec![0f32; d_q];
    let mut k_ref = vec![0f32; d_kv];
    let mut v_ref = vec![0f32; d_kv];
    cpu_mv(&wq, &hnorm, &mut q_ref, d_q, D_MODEL);
    cpu_mv(&wk, &hnorm, &mut k_ref, d_kv, D_MODEL);
    cpu_mv(&wv, &hnorm, &mut v_ref, d_kv, D_MODEL);
    for (x, b) in q_ref.iter_mut().zip(&b_q) {
        *x += b;
    }
    for (x, b) in k_ref.iter_mut().zip(&b_k) {
        *x += b;
    }
    for (x, b) in v_ref.iter_mut().zip(&b_v) {
        *x += b;
    }
    let head_norm = |x: &mut [f32], w: &[f32]| {
        for row in x.chunks_exact_mut(HEAD_DIM) {
            let src = row.to_vec();
            k::rmsnorm_f32_row(&src, w, row, EPS);
        }
    };
    head_norm(&mut q_ref, &q_norm);
    head_norm(&mut k_ref, &k_norm);
    rope(&mut q_ref, N_HEADS);
    rope(&mut k_ref, N_KV);
    // Build the full f32 KV cache the reference flash reads: the f16-rounded
    // history for [0,POS) + the f16-rounded new (post-RoPE K / plain V) at POS —
    // matching exactly what the device mirror holds.
    let mut kcache = vec![0f32; hist_elems];
    let mut vcache = vec![0f32; hist_elems];
    for h in 0..N_KV {
        for t in 0..POS {
            for d in 0..HEAD_DIM {
                let idx = (h * MAX_CTX + t) * HEAD_DIM + d;
                kcache[idx] = half::f16::from_bits(k_hist_f16[idx]).to_f32();
                vcache[idx] = half::f16::from_bits(v_hist_f16[idx]).to_f32();
            }
        }
        for d in 0..HEAD_DIM {
            let idx = (h * MAX_CTX + POS) * HEAD_DIM + d;
            kcache[idx] = half::f16::from_f32(k_ref[h * HEAD_DIM + d]).to_f32();
            vcache[idx] = half::f16::from_f32(v_ref[h * HEAD_DIM + d]).to_f32();
        }
    }
    // ---- Device: upload weights + allocate the F32 KV mirror ONCE ----
    // Weights / norms / RoPE'd Q/K/V (q_ref…vcache above) don't depend on the
    // SWA window or Gemma2 softcap, so they're computed once; the per-case loop
    // below only recomputes the attention + downstream reference, re-seeds the
    // mirror history, and resets `hidden_dev` for an independent run.
    let alloc = (|| -> sk::Result<_> {
        let mut wqb = sk::SyclSharedBuffer::<u8>::alloc(stream, wq.len())?;
        wqb.as_mut_slice().copy_from_slice(&wq);
        let mut wkb = sk::SyclSharedBuffer::<u8>::alloc(stream, wk.len())?;
        wkb.as_mut_slice().copy_from_slice(&wk);
        let mut wvb = sk::SyclSharedBuffer::<u8>::alloc(stream, wv.len())?;
        wvb.as_mut_slice().copy_from_slice(&wv);
        let mut wob = sk::SyclSharedBuffer::<u8>::alloc(stream, wo.len())?;
        wob.as_mut_slice().copy_from_slice(&wo);
        let mut wgb = sk::SyclSharedBuffer::<u8>::alloc(stream, wgate.len())?;
        wgb.as_mut_slice().copy_from_slice(&wgate);
        let mut wub = sk::SyclSharedBuffer::<u8>::alloc(stream, wup.len())?;
        wub.as_mut_slice().copy_from_slice(&wup);
        let mut wdb = sk::SyclSharedBuffer::<u8>::alloc(stream, wdown.len())?;
        wdb.as_mut_slice().copy_from_slice(&wdown);
        let kmir = sk::SyclSharedBuffer::<u16>::alloc(stream, hist_elems)?;
        let vmir = sk::SyclSharedBuffer::<u16>::alloc(stream, hist_elems)?;
        Ok((wqb, wkb, wvb, wob, wgb, wub, wdb, kmir, vmir))
    })();
    let (wqb, wkb, wvb, wob, wgb, wub, wdb, mut kmir, mut vmir) = match alloc {
        Ok(t) => t,
        Err(_) => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    // The same layer with q / k stored INTERLEAVED (rows, biases, head norms, the K
    // history), run with `rope_interleaved` — graded after the cases below.
    let q4k_row = D_MODEL / layout.block_elems * layout.block_bytes;
    let (wq_il, wk_il) = (
        rope_il_perm(&wq, q4k_row, HEAD_DIM),
        rope_il_perm(&wk, q4k_row, HEAD_DIM),
    );
    let (b_q_il, b_k_il) = (
        rope_il_perm(&b_q, 1, HEAD_DIM),
        rope_il_perm(&b_k, 1, HEAD_DIM),
    );
    let (q_norm_il, k_norm_il) = (
        rope_il_perm(&q_norm, 1, HEAD_DIM),
        rope_il_perm(&k_norm, 1, HEAD_DIM),
    );
    let k_hist_il = rope_il_perm(&k_hist_f16, 1, HEAD_DIM);
    let alloc_il = (|| -> sk::Result<_> {
        let mut q = sk::SyclSharedBuffer::<u8>::alloc(stream, wq_il.len())?;
        q.as_mut_slice().copy_from_slice(&wq_il);
        let mut k = sk::SyclSharedBuffer::<u8>::alloc(stream, wk_il.len())?;
        k.as_mut_slice().copy_from_slice(&wk_il);
        Ok((q, k))
    })();
    let Ok((wqb_il, wkb_il)) = alloc_il else {
        emit(name, "KERNEL_ERR", "usm-alloc-failed");
        return;
    };
    let extras_hs = sk::DecodeBlockExtras {
        q_norm: q_norm.as_ptr(),
        k_norm: k_norm.as_ptr(),
        b_q: b_q.as_ptr(),
        b_k: b_k.as_ptr(),
        b_v: b_v.as_ptr(),
        rope_interleaved: false,
        ..Default::default()
    };
    let extras_il = sk::DecodeBlockExtras {
        q_norm: q_norm_il.as_ptr(),
        k_norm: k_norm_il.as_ptr(),
        b_q: b_q_il.as_ptr(),
        b_k: b_k_il.as_ptr(),
        b_v: b_v.as_ptr(),
        rope_interleaved: true,
        ..Default::default()
    };
    // The generic per-layer forward's extras (Gemma 2 / 3, GLM-4): the sandwich norms on
    // the attention and FFN outputs, and GeGLU.
    let post_attn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let post_ffn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let extras_gen = sk::DecodeBlockExtras {
        post_attn_norm: post_attn_norm.as_ptr(),
        post_ffn_norm: post_ffn_norm.as_ptr(),
        gelu: true,
        ..extras_hs
    };

    // Three cases drive the ONE `attn:dev_resident_block_sycl` verdict:
    //   (0, 0.0)          passthrough — MUST stay bit-identical to the
    //                     pre-feature block (window=0/softcap=0 fold away).
    //   (DEV_WINDOW, 0.0) sliding-window — a small window=3 of the 38 positions
    //                     (one partly masked 4-position step).
    //   (0, 50.0)         Gemma2 attention-logit softcap (the real value).
    // The CPU reference applies the SAME (window, softcap) via the fused
    // `gqa_attention_one_step_capped_windowed`, so a block whose internal
    // flash-decode ignores either uniform fails the combined verdict
    // (fail-closed). A latent-bug guard: before this feature an SWA model reaching
    // the device block attended the FULL history (no window arg) — the window
    // case here would MISCOMPUTE on that pre-fix path.
    // A fourth runs the generic forward's extras (`extras_gen`) on the passthrough case.
    const DEV_WINDOW: usize = 3;
    let cases: [(u32, f32, bool); 4] = [
        (0, 0.0, false),
        (DEV_WINDOW as u32, 0.0, false),
        (0, 50.0, false),
        (0, 0.0, true),
    ];
    // One block call on the probe's layer. Raw mirror pointers so the mirrors can be
    // re-seeded between calls.
    let (kmir_p, vmir_p) = (kmir.as_mut_ptr(), vmir.as_mut_ptr());
    let solo = |slot: u32, n_slots: u32| sk::DecodeBlockChain {
        slot,
        n_slots,
        hidden_resident: false,
        defer: false,
    };
    let call_il = |hidden: &mut [f32],
                   hnorm2: &mut [f32],
                   k_row: &mut [f32],
                   v_row: &mut [f32],
                   window: u32,
                   softcap: f32,
                   chain: sk::DecodeBlockChain,
                   extras: sk::DecodeBlockExtras| {
        let (wq_p, wk_p) = if extras.rope_interleaved {
            (wqb_il.as_ptr(), wkb_il.as_ptr())
        } else {
            (wqb.as_ptr(), wkb.as_ptr())
        };
        // SAFETY: all USM buffers (weights, FFN weights, mirrors) live on `stream`;
        // the norm / hidden / inv_freq / out slices are host-sized to the dims; an
        // unchained block syncs before returning (a chained one is completed by
        // `decode_block_drain` before anything is read). kq/kk/kv/ko + FFN codes =
        // 0 (Q4_K). Passing the dense-FFN tuple exercises the FFN-inclusive path.
        unsafe {
            sk::decode_attn_block_usm_raw(
                stream,
                wq_p as *const c_void,
                0,
                wk_p as *const c_void,
                0,
                wvb.as_ptr() as *const c_void,
                0,
                wob.as_ptr() as *const c_void,
                0,
                Some((
                    wgb.as_ptr() as *const c_void,
                    0,
                    wub.as_ptr() as *const c_void,
                    0,
                    wdb.as_ptr() as *const c_void,
                    0,
                    D_FF as u32,
                )),
                attn_norm.as_ptr(),
                ffn_norm.as_ptr(),
                inv_freq.as_ptr(),
                hidden.as_mut_ptr(),
                hnorm2.as_mut_ptr(),
                k_row.as_mut_ptr(),
                v_row.as_mut_ptr(),
                kmir_p,
                vmir_p,
                N_HEADS as u32,
                N_KV as u32,
                HEAD_DIM as u32,
                D_MODEL as u32,
                POS as u32,
                MAX_CTX as u32,
                kv_len as u32,
                EPS,
                window,
                softcap,
                extras,
                chain,
            )
        }
    };
    let call = |hidden: &mut [f32],
                hnorm2: &mut [f32],
                k_row: &mut [f32],
                v_row: &mut [f32],
                window: u32,
                softcap: f32,
                chain: sk::DecodeBlockChain| {
        call_il(
            hidden, hnorm2, k_row, v_row, window, softcap, chain, extras_hs,
        )
    };
    let mut ok_all = true;
    let mut worst_cos = 1.0f64;
    let mut worst_rel = 0.0f64;
    let mut any_decline = false;
    let mut ffn_ran_all = true;
    let mut kernel_err: Option<String> = None;
    for (window, softcap, gen) in cases {
        // CPU reference attention + o-proj + residual + post-norm + dense FFN for
        // THIS (window, softcap). Only the attention step depends on the uniforms.
        let mut attn_ref = vec![0f32; d_q];
        k::gqa_attention_one_step_capped_windowed(
            &q_ref,
            &kcache,
            &vcache,
            &mut attn_ref,
            N_HEADS,
            N_KV,
            HEAD_DIM,
            MAX_CTX,
            kv_len,
            window as usize,
            softcap,
        );
        let mut o_ref = vec![0f32; D_MODEL];
        cpu_mv(&wo, &attn_ref, &mut o_ref, D_MODEL, d_q);
        if gen {
            let src = o_ref.clone();
            k::rmsnorm_f32_row(&src, &post_attn_norm, &mut o_ref, EPS);
        }
        let mut hidden_ref = hidden0.clone();
        for i in 0..D_MODEL {
            hidden_ref[i] += o_ref[i];
        }
        let mut hnorm2_ref = vec![0f32; D_MODEL];
        k::rmsnorm_f32_row(&hidden_ref, &ffn_norm, &mut hnorm2_ref, EPS);
        // Dense SwiGLU FFN reference: gate/up = W·hnorm2, act = silu(gate)⊙up,
        // ffn_out = Wdown·act, hidden += ffn_out — the same op sequence the device
        // FFN leg runs. `hidden_ref` becomes the FINAL post-FFN residual we grade.
        let mut gate_ref = vec![0f32; D_FF];
        let mut up_ref = vec![0f32; D_FF];
        cpu_mv(&wgate, &hnorm2_ref, &mut gate_ref, D_FF, D_MODEL);
        cpu_mv(&wup, &hnorm2_ref, &mut up_ref, D_FF, D_MODEL);
        let mut act_ref = vec![0f32; D_FF];
        if gen {
            for ((a, g), u) in act_ref.iter_mut().zip(&gate_ref).zip(&up_ref) {
                *a = gelu_tanh(*g) * u;
            }
        } else {
            k::silu_mul_f32(&gate_ref, &up_ref, &mut act_ref);
        }
        let mut ffn_out_ref = vec![0f32; D_MODEL];
        cpu_mv(&wdown, &act_ref, &mut ffn_out_ref, D_MODEL, D_FF);
        if gen {
            let src = ffn_out_ref.clone();
            k::rmsnorm_f32_row(&src, &post_ffn_norm, &mut ffn_out_ref, EPS);
        }
        for i in 0..D_MODEL {
            hidden_ref[i] += ffn_out_ref[i];
        }
        if !hidden_ref.iter().all(|v| v.is_finite()) {
            emit(name, "SKIP", "cpu-reference-nonfinite");
            return;
        }
        // Re-seed the mirror history [0,POS) + reset hidden for an independent
        // run (the block overwrites only row POS, but reset for clarity/safety).
        kmir.as_mut_slice().copy_from_slice(&k_hist_f16);
        vmir.as_mut_slice().copy_from_slice(&v_hist_f16);
        let mut hidden_dev = hidden0.clone();
        let mut hnorm2_dev = vec![0f32; D_MODEL];
        let mut k_row_dev = vec![0f32; d_kv];
        let mut v_row_dev = vec![0f32; d_kv];
        // `window`/`softcap` are this case's SWA / Gemma2 uniforms.
        let res = call_il(
            &mut hidden_dev,
            &mut hnorm2_dev,
            &mut k_row_dev,
            &mut v_row_dev,
            window,
            softcap,
            solo(0, 1),
            if gen { extras_gen } else { extras_hs },
        );
        match res {
            // `ffn_ran` must be true — the probe always supplies dispatchable Q4_K
            // FFN weights, so the device FFN leg ran. Grade the per-layer residual
            // DELTA (`hidden - hidden0`) so the large shared input residual can't
            // mask a miscompute (cosine of two near-equal big vectors is ~1).
            Ok((true, ffn_ran)) => {
                let gpu_delta: Vec<f32> = hidden_dev
                    .iter()
                    .zip(&hidden0)
                    .map(|(h, h0)| h - h0)
                    .collect();
                let cpu_delta: Vec<f32> = hidden_ref
                    .iter()
                    .zip(&hidden0)
                    .map(|(h, h0)| h - h0)
                    .collect();
                let (cos, max_rel) = compare(&gpu_delta, &cpu_delta);
                if !(cos > 0.995 && max_rel < 0.10 && ffn_ran) {
                    ok_all = false;
                }
                if !ffn_ran {
                    ffn_ran_all = false;
                }
                if cos < worst_cos {
                    worst_cos = cos;
                }
                if max_rel > worst_rel {
                    worst_rel = max_rel;
                }
            }
            Ok((false, _)) => {
                any_decline = true;
            }
            Err(e) => {
                kernel_err = Some(format!("{e}"));
                break;
            }
        }
    }
    // CHAINING: two layers back to back with no host sync between them — the
    // residual left on the device, each layer's K / V row in its slot until the
    // drain — must be BIT-IDENTICAL to the same two layers run one at a time.
    let mut chain_exact = true;
    if kernel_err.is_none() && !any_decline {
        let rows = || (vec![0f32; D_MODEL], vec![0f32; d_kv], vec![0f32; d_kv]);
        let chained = |h: &mut Vec<f32>| -> sk::Result<Option<Vec<f32>>> {
            let (mut hn, mut k, mut v) = rows();
            let mut flow = sk::DecodeBlockChain {
                slot: 0,
                n_slots: 2,
                hidden_resident: false,
                defer: true,
            };
            if call(h, &mut hn, &mut k, &mut v, 0, 0.0, flow)? != (true, true) {
                return Ok(None);
            }
            flow.slot = 1;
            flow.hidden_resident = true;
            if call(h, &mut hn, &mut k, &mut v, 0, 0.0, flow)? != (true, true) {
                return Ok(None);
            }
            // SAFETY: both layers ran on `stream`; the slots are read before the
            // next block call.
            let Some((base, stride)) =
                (unsafe { sk::decode_block_drain(stream, Some(h.as_mut_slice())) })?
            else {
                return Ok(None);
            };
            let mut kv = Vec::with_capacity(4 * d_kv);
            for slot in 0..2 {
                // SAFETY: slot `slot`'s K and V rows, 2·d_kv floats at slot·stride.
                kv.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(base.add(slot * stride), 2 * d_kv)
                });
            }
            Ok(Some(kv))
        };
        kmir.as_mut_slice().copy_from_slice(&k_hist_f16);
        vmir.as_mut_slice().copy_from_slice(&v_hist_f16);
        let mut h_solo = hidden0.clone();
        let mut kv_solo = Vec::with_capacity(4 * d_kv);
        let mut solo_ok = true;
        for slot in 0..2 {
            let (mut hn, mut k, mut v) = rows();
            match call(&mut h_solo, &mut hn, &mut k, &mut v, 0, 0.0, solo(slot, 2)) {
                Ok((true, true)) => {
                    kv_solo.extend_from_slice(&k);
                    kv_solo.extend_from_slice(&v);
                }
                Ok(_) => solo_ok = false,
                Err(e) => {
                    kernel_err = Some(format!("{e}"));
                    solo_ok = false;
                }
            }
        }
        if solo_ok {
            kmir.as_mut_slice().copy_from_slice(&k_hist_f16);
            vmir.as_mut_slice().copy_from_slice(&v_hist_f16);
            let mut h_chain = hidden0.clone();
            match chained(&mut h_chain) {
                Ok(Some(kv_chain)) => {
                    let bits = |a: &[f32], b: &[f32]| {
                        a.len() == b.len()
                            && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
                    };
                    chain_exact = bits(&h_chain, &h_solo) && bits(&kv_chain, &kv_solo);
                }
                Ok(None) => any_decline = true,
                Err(e) => kernel_err = Some(format!("{e}")),
            }
        } else if kernel_err.is_none() {
            any_decline = true;
        }
    }
    // INTERLEAVED RoPE: the K row the interleaved layer writes is the half-split one's,
    // permuted, bit for bit (every work-item holds the same rotation pair in both
    // layouts), and the residual matches to float order (the attention's dots run over
    // the permuted dims).
    let mut il_k_exact = true;
    let mut il_err = 0f64;
    if kernel_err.is_none() && !any_decline {
        let mut run = |il: bool| -> sk::Result<Option<(Vec<f32>, Vec<f32>)>> {
            kmir.as_mut_slice()
                .copy_from_slice(if il { &k_hist_il } else { &k_hist_f16 });
            vmir.as_mut_slice().copy_from_slice(&v_hist_f16);
            let mut h = hidden0.clone();
            let (mut hn, mut k, mut v) = (vec![0f32; D_MODEL], vec![0f32; d_kv], vec![0f32; d_kv]);
            let extras = if il { extras_il } else { extras_hs };
            if call_il(&mut h, &mut hn, &mut k, &mut v, 0, 0.0, solo(0, 1), extras)? != (true, true)
            {
                return Ok(None);
            }
            Ok(Some((h, k)))
        };
        match (run(false), run(true)) {
            (Ok(Some((h_hs, k_hs))), Ok(Some((h_il, k_il)))) => {
                il_k_exact = rope_il_perm(&k_hs, 1, HEAD_DIM)
                    .iter()
                    .zip(&k_il)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                let delta = |h: &[f32]| -> Vec<f32> {
                    h.iter().zip(&hidden0).map(|(a, b)| a - b).collect()
                };
                il_err = scale_err(&delta(&h_il), &delta(&h_hs));
            }
            (Err(e), _) | (_, Err(e)) => kernel_err = Some(format!("{e}")),
            _ => any_decline = true,
        }
    }
    let il_ok = il_k_exact && il_err < 1e-4;
    let ms = started.elapsed().as_millis();
    if let Some(e) = kernel_err {
        emit(name, "KERNEL_ERR", &format!("{e} ms={ms}"));
    } else if any_decline {
        emit(name, "SKIP", &format!("block-declined ms={ms}"));
    } else {
        let verdict = if ok_all && chain_exact && il_ok {
            "OK"
        } else {
            "MISCOMPUTE"
        };
        emit(
            name,
            verdict,
            &format!(
                "cos={worst_cos:.6} max_rel={worst_rel:.4} ffn_ran={ffn_ran_all} \
                 chain_exact={chain_exact} il_k_exact={il_k_exact} il_err={il_err:.1e} \
                 (pass+swa{DEV_WINDOW}+cap50+il+gen) ms={ms}"
            ),
        );
    }
}

/// The device-resident PREFILL layer block (`rsl_prefill_block_usm`) vs a CPU reference
/// of the same dense layer over the same chunk: rmsnorm, q/k/v (+ bias, head norm, RoPE
/// at `base + t`), causal flash prefill over a seeded f16 history plus the chunk's own
/// f16-rounded K/V (what the mirror holds), o, residual + norm, SwiGLU FFN, residual.
/// The seven weights mix Q4_K / Q8_0 / Q6_K so all three GEMM decoders run, and the
/// cases cover the GEMM's 16 / 32 / 64-token tiles, a chunk at position 0, the SWA
/// window and the Gemma2 soft-cap. Graded on the layer's residual DELTA (cos > 0.995,
/// max_rel < 0.10, as the decode block) and on the K / V rows written into the host
/// caches (post-RoPE K, biased V — head-major at `base..`). Then two layers with the
/// residual KEPT on the device in between must be bit-identical to two with it read
/// back and handed in again.
fn probe_prefill_block(stream: &sk::SyclStream, name: &str, started: Instant, w8a8: bool) {
    use std::ffi::c_void;
    const HEAD_DIM: usize = 128;
    const N_HEADS: usize = 8;
    const N_KV: usize = 2;
    const D_MODEL: usize = 1024;
    const D_FF: usize = 2048;
    // room for the W8A8 timing chunk (128 tokens at position 0)
    const MAX_CTX: usize = 128;
    const EPS: f32 = 1e-5;
    const THETA: f32 = 10000.0;
    let d_q = N_HEADS * HEAD_DIM;
    let d_kv = N_KV * HEAD_DIM;
    let half = HEAD_DIM / 2;
    let layout = |n: &str| LAYOUTS.iter().find(|l| l.name == n).expect("probe layout");
    let code = |n: &str| match n {
        "q4_k" => 0,
        "q8_0" => 1,
        _ => 2,
    };
    // (format, rows, K, seed) of q, k, v, o, gate, up, down.
    let specs: [(&str, usize, usize, u32); 7] = [
        ("q4_k", d_q, D_MODEL, 0x1111),
        ("q8_0", d_kv, D_MODEL, 0x2222),
        ("q6_k", d_kv, D_MODEL, 0x3333),
        ("q6_k", D_MODEL, d_q, 0x4444),
        ("q4_k", D_FF, D_MODEL, 0x5555),
        ("q8_0", D_FF, D_MODEL, 0x6666),
        ("q6_k", D_MODEL, D_FF, 0x7777),
    ];
    let wbytes: Vec<Vec<u8>> = specs
        .iter()
        .map(|&(f, m, kd, seed)| gen_quant_bytes(layout(f), m, kd, seed))
        .collect();
    // The W8A8 path's activation rounding, for its fair reference: each 32-block as
    // round(x / d)·d, d = max|x| / 127 (the device quantizer's arithmetic).
    let rt8 = |x: &[f32]| -> Vec<f32> {
        let mut y = x.to_vec();
        for b in y.chunks_exact_mut(32) {
            let amax = b.iter().fold(0f32, |a, v| a.max(v.abs()));
            let d = amax / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            for v in b.iter_mut() {
                *v = (*v * id).round() * d;
            }
        }
        y
    };
    // out[t·M + m] = W[m,:]·x[t,:] on the CPU reference matvec of the weight's format
    // (over the int8 round-tripped activations when grading W8A8).
    let mv = |i: usize, x: &[f32], n: usize| -> Vec<f32> {
        let rx;
        let x = if w8a8 {
            rx = rt8(x);
            &rx[..]
        } else {
            x
        };
        let (f, m, kd, _) = specs[i];
        let f_mv = cpu_matvec_for(f);
        let mut out = vec![0f32; n * m];
        for t in 0..n {
            f_mv(
                &wbytes[i],
                &x[t * kd..(t + 1) * kd],
                &mut out[t * m..(t + 1) * m],
                m,
                kd,
            );
        }
        out
    };
    let mut rng = XorShift(0x9E37_79B9);
    let attn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let ffn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let inv_freq: Vec<f32> = (0..half)
        .map(|j| 1.0f32 / THETA.powf(2.0 * j as f32 / HEAD_DIM as f32))
        .collect();
    let b_q: Vec<f32> = (0..d_q).map(|_| rng.f32_pm(0.3)).collect();
    let b_k: Vec<f32> = (0..d_kv).map(|_| rng.f32_pm(0.3)).collect();
    let b_v: Vec<f32> = (0..d_kv).map(|_| rng.f32_pm(0.3)).collect();
    let q_norm: Vec<f32> = (0..HEAD_DIM).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let k_norm: Vec<f32> = (0..HEAD_DIM).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    // The generic per-layer forward's sandwich norms (with GeGLU: `gen` below).
    let post_attn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let post_ffn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
    let hist_elems = N_KV * MAX_CTX * HEAD_DIM;
    // The seeded history (f16 values, as the mirror holds them) for rows [0, base).
    let mut k_hist = vec![0u16; hist_elems];
    let mut v_hist = vec![0u16; hist_elems];
    for i in 0..hist_elems {
        k_hist[i] = half::f16::from_f32(rng.f32_pm(0.6)).to_bits();
        v_hist[i] = half::f16::from_f32(rng.f32_pm(0.6)).to_bits();
    }
    let f16r = |x: f32| half::f16::from_f32(x).to_f32();
    // The CPU reference layer over `n` tokens at `base`: (output residual, K rows, V
    // rows), K / V token-major, post-RoPE / biased. `gen`: the generic forward's layer
    // (sandwich norms on the attention and FFN outputs, GeGLU).
    let reference =
        |hidden0: &[f32], base: usize, n: usize, window: usize, softcap: f32, gen: bool| {
            let mut hn = vec![0f32; n * D_MODEL];
            for t in 0..n {
                let r = t * D_MODEL..(t + 1) * D_MODEL;
                k::rmsnorm_f32_row(&hidden0[r.clone()], &attn_norm, &mut hn[r], EPS);
            }
            let mut q = mv(0, &hn, n);
            let mut kk = mv(1, &hn, n);
            let mut vv = mv(2, &hn, n);
            let post = |x: &mut [f32], b: &[f32], w: Option<&[f32]>, width: usize| {
                for t in 0..n {
                    let row = &mut x[t * width..(t + 1) * width];
                    for (e, bb) in row.iter_mut().zip(b) {
                        *e += bb;
                    }
                    let Some(w) = w else { continue };
                    for hrow in row.chunks_exact_mut(HEAD_DIM) {
                        let src = hrow.to_vec();
                        k::rmsnorm_f32_row(&src, w, hrow, EPS);
                        for j in 0..half {
                            let (s, c) = ((base + t) as f32 * inv_freq[j]).sin_cos();
                            let (x0, x1) = (hrow[j], hrow[j + half]);
                            hrow[j] = x0 * c - x1 * s;
                            hrow[j + half] = x0 * s + x1 * c;
                        }
                    }
                }
            };
            post(&mut q, &b_q, Some(&q_norm), d_q);
            post(&mut kk, &b_k, Some(&k_norm), d_kv);
            post(&mut vv, &b_v, None, d_kv);
            let mut kc = vec![0f32; hist_elems];
            let mut vc = vec![0f32; hist_elems];
            for h in 0..N_KV {
                for p in 0..base {
                    for e in 0..HEAD_DIM {
                        let i = (h * MAX_CTX + p) * HEAD_DIM + e;
                        kc[i] = half::f16::from_bits(k_hist[i]).to_f32();
                        vc[i] = half::f16::from_bits(v_hist[i]).to_f32();
                    }
                }
                for t in 0..n {
                    for e in 0..HEAD_DIM {
                        let i = (h * MAX_CTX + base + t) * HEAD_DIM + e;
                        kc[i] = f16r(kk[t * d_kv + h * HEAD_DIM + e]);
                        vc[i] = f16r(vv[t * d_kv + h * HEAD_DIM + e]);
                    }
                }
            }
            let mut attn = vec![0f32; n * d_q];
            k::gqa_attention_flash_prefill_capped_windowed(
                &q, &kc, &vc, &mut attn, N_HEADS, N_KV, HEAD_DIM, MAX_CTX, base, n, window, softcap,
            );
            let mut o = mv(3, &attn, n);
            if gen {
                for row in o.chunks_exact_mut(D_MODEL) {
                    let src = row.to_vec();
                    k::rmsnorm_f32_row(&src, &post_attn_norm, row, EPS);
                }
            }
            let mut h = hidden0.to_vec();
            let mut hn2 = vec![0f32; n * D_MODEL];
            for t in 0..n {
                let r = t * D_MODEL..(t + 1) * D_MODEL;
                for (x, y) in h[r.clone()].iter_mut().zip(&o[r.clone()]) {
                    *x += y;
                }
                k::rmsnorm_f32_row(&h[r.clone()], &ffn_norm, &mut hn2[r], EPS);
            }
            let g = mv(4, &hn2, n);
            let u = mv(5, &hn2, n);
            let mut act = vec![0f32; n * D_FF];
            if gen {
                for ((a, gg), uu) in act.iter_mut().zip(&g).zip(&u) {
                    *a = gelu_tanh(*gg) * uu;
                }
            } else {
                k::silu_mul_f32(&g, &u, &mut act);
            }
            let mut dn = mv(6, &act, n);
            if gen {
                for row in dn.chunks_exact_mut(D_MODEL) {
                    let src = row.to_vec();
                    k::rmsnorm_f32_row(&src, &post_ffn_norm, row, EPS);
                }
            }
            for (x, y) in h.iter_mut().zip(&dn) {
                *x += y;
            }
            (h, kk, vv)
        };
    // ---- device: weights + mirrors once ----
    let alloc = (|| -> sk::Result<_> {
        let mut bufs = Vec::with_capacity(7);
        for wb in &wbytes {
            let mut b = sk::SyclSharedBuffer::<u8>::alloc(stream, wb.len())?;
            b.as_mut_slice().copy_from_slice(wb);
            bufs.push(b);
        }
        let kmir = sk::SyclSharedBuffer::<u16>::alloc(stream, hist_elems)?;
        let vmir = sk::SyclSharedBuffer::<u16>::alloc(stream, hist_elems)?;
        Ok((bufs, kmir, vmir))
    })();
    let (bufs, mut kmir, mut vmir) = match alloc {
        Ok(t) => t,
        Err(_) => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    // q / k stored INTERLEAVED (rows, biases, head norms, the K history) for the
    // `rope_interleaved` check below.
    let row_bytes = |i: usize| {
        let l = layout(specs[i].0);
        specs[i].2 / l.block_elems * l.block_bytes
    };
    let (wq_il, wk_il) = (
        rope_il_perm(&wbytes[0], row_bytes(0), HEAD_DIM),
        rope_il_perm(&wbytes[1], row_bytes(1), HEAD_DIM),
    );
    let (b_q_il, b_k_il) = (
        rope_il_perm(&b_q, 1, HEAD_DIM),
        rope_il_perm(&b_k, 1, HEAD_DIM),
    );
    let (q_norm_il, k_norm_il) = (
        rope_il_perm(&q_norm, 1, HEAD_DIM),
        rope_il_perm(&k_norm, 1, HEAD_DIM),
    );
    let k_hist_il = rope_il_perm(&k_hist, 1, HEAD_DIM);
    let alloc_il = (|| -> sk::Result<_> {
        let mut q = sk::SyclSharedBuffer::<u8>::alloc(stream, wq_il.len())?;
        q.as_mut_slice().copy_from_slice(&wq_il);
        let mut k = sk::SyclSharedBuffer::<u8>::alloc(stream, wk_il.len())?;
        k.as_mut_slice().copy_from_slice(&wk_il);
        Ok((q, k))
    })();
    let Ok((wqb_il, wkb_il)) = alloc_il else {
        emit(name, "KERNEL_ERR", "usm-alloc-failed");
        return;
    };
    let bw = |i: usize| sk::BlockWeight {
        ptr: bufs[i].as_ptr() as *const c_void,
        kind: code(specs[i].0),
    };
    let weights = sk::PrefillBlockWeights {
        q: bw(0),
        k: bw(1),
        v: bw(2),
        o: bw(3),
        gate: bw(4),
        up: bw(5),
        down: bw(6),
        d_ff: D_FF as u32,
    };
    let weights_il = sk::PrefillBlockWeights {
        q: sk::BlockWeight {
            ptr: wqb_il.as_ptr() as *const c_void,
            kind: code(specs[0].0),
        },
        k: sk::BlockWeight {
            ptr: wkb_il.as_ptr() as *const c_void,
            kind: code(specs[1].0),
        },
        ..weights
    };
    let extras = sk::DecodeBlockExtras {
        q_norm: q_norm.as_ptr(),
        k_norm: k_norm.as_ptr(),
        b_q: b_q.as_ptr(),
        b_k: b_k.as_ptr(),
        b_v: b_v.as_ptr(),
        rope_interleaved: false,
        ..Default::default()
    };
    let extras_il = sk::DecodeBlockExtras {
        q_norm: q_norm_il.as_ptr(),
        k_norm: k_norm_il.as_ptr(),
        b_q: b_q_il.as_ptr(),
        b_k: b_k_il.as_ptr(),
        b_v: b_v.as_ptr(),
        rope_interleaved: true,
        ..Default::default()
    };
    let extras_gen = sk::DecodeBlockExtras {
        post_attn_norm: post_attn_norm.as_ptr(),
        post_ffn_norm: post_ffn_norm.as_ptr(),
        gelu: true,
        ..extras
    };
    let (kmir_p, vmir_p) = (kmir.as_mut_ptr(), vmir.as_mut_ptr());
    // (chunk, flags): `(base, n, window, softcap)` + (residual resident, keep it).
    type Chunk = (usize, usize, u32, f32);
    let f32_host = |kc: &mut [f32], vc: &mut [f32]| sk::HostKvPtr::F32 {
        k: kc.as_mut_ptr(),
        v: vc.as_mut_ptr(),
    };
    let call_il = |hidden: &mut [f32],
                   host: sk::HostKvPtr,
                   (base, n, window, softcap): Chunk,
                   (resident, keep): (bool, bool),
                   w8: bool,
                   ex: sk::DecodeBlockExtras| {
        let w = if ex.rope_interleaved {
            &weights_il
        } else {
            &weights
        };
        // SAFETY: the weights and mirrors are USM on `stream`, sized to the shapes;
        // norms / inv_freq / extras / `hidden` (n·D_MODEL) / caches (N_KV·MAX_CTX·
        // HEAD_DIM elements, live across the call) are host slices of their sizes;
        // the call waits before returning.
        unsafe {
            sk::prefill_block_usm_raw(
                stream,
                w,
                attn_norm.as_ptr(),
                ffn_norm.as_ptr(),
                inv_freq.as_ptr(),
                ex,
                hidden.as_mut_ptr(),
                host,
                kmir_p,
                vmir_p,
                sk::PrefillBlockShape {
                    n_heads: N_HEADS as u32,
                    n_kv_heads: N_KV as u32,
                    head_dim: HEAD_DIM as u32,
                    d_model: D_MODEL as u32,
                    kv_len_base: base as u32,
                    n_new: n as u32,
                    max_ctx: MAX_CTX as u32,
                    rms_eps: EPS,
                    window,
                    softcap,
                },
                resident,
                keep,
                if w8 { 0x1FFF } else { 0 },
            )
        }
    };
    let call =
        |hidden: &mut [f32], host: sk::HostKvPtr, chunk: Chunk, flags: (bool, bool), w8: bool| {
            call_il(hidden, host, chunk, flags, w8, extras)
        };
    // The 64-token tile with a partial tile, a chunk at position 0 on the 32-token tile,
    // the SWA window, and the soft-cap on the 16-token tile.
    let cases: [Chunk; 4] = [
        (5, 37, 0, 0.0),
        (0, 20, 0, 0.0),
        (5, 37, 7, 0.0),
        (5, 9, 0, 50.0),
    ];
    let mut ok_all = true;
    let mut worst_cos = 1.0f64;
    let mut worst_rel = 0.0f64;
    let mut worst_nerr = 0.0f64;
    let mut kv_cos = 1.0f64;
    let mut kv_rel = 0.0f64;
    let mut any_decline = false;
    let mut kernel_err: Option<String> = None;
    // f16 host caches (kv_dtype f16): the same chunk again, the residual bit-identical
    // and each host row the f32 row's round-to-nearest-even f16.
    let mut f16_host_exact = true;
    for case in cases {
        let (base, n, window, softcap) = case;
        let mut hrng = XorShift(0xDEC0DE ^ (n as u32 * 977 + base as u32));
        let hidden0: Vec<f32> = (0..n * D_MODEL).map(|_| hrng.f32_pm(0.6)).collect();
        let (h_ref, k_ref, v_ref) = reference(&hidden0, base, n, window as usize, softcap, false);
        if !h_ref.iter().all(|v| v.is_finite()) {
            emit(name, "SKIP", "cpu-reference-nonfinite");
            return;
        }
        kmir.as_mut_slice().copy_from_slice(&k_hist);
        vmir.as_mut_slice().copy_from_slice(&v_hist);
        let mut h_dev = hidden0.clone();
        let mut kc = vec![0f32; hist_elems];
        let mut vc = vec![0f32; hist_elems];
        match call(
            &mut h_dev,
            f32_host(&mut kc, &mut vc),
            case,
            (false, false),
            w8a8,
        ) {
            Ok(true) => {
                kmir.as_mut_slice().copy_from_slice(&k_hist);
                vmir.as_mut_slice().copy_from_slice(&v_hist);
                let mut h16 = hidden0.clone();
                let mut kc16 = vec![0u16; hist_elems];
                let mut vc16 = vec![0u16; hist_elems];
                let host16 = sk::HostKvPtr::F16 {
                    k: kc16.as_mut_ptr(),
                    v: vc16.as_mut_ptr(),
                };
                match call(&mut h16, host16, case, (false, false), w8a8) {
                    Ok(true) => {
                        let rows = |c32: &[f32], c16: &[u16]| {
                            (0..N_KV).all(|h| {
                                let r = (h * MAX_CTX + base) * HEAD_DIM
                                    ..(h * MAX_CTX + base + n) * HEAD_DIM;
                                c32[r.clone()]
                                    .iter()
                                    .zip(&c16[r])
                                    .all(|(&x, &b)| half::f16::from_f32(x).to_bits() == b)
                            })
                        };
                        f16_host_exact &= h16
                            .iter()
                            .zip(&h_dev)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                            && rows(&kc, &kc16)
                            && rows(&vc, &vc16);
                    }
                    Ok(false) => any_decline = true,
                    Err(e) => {
                        kernel_err = Some(format!("{e}"));
                        break;
                    }
                }
                let delta = |h: &[f32]| -> Vec<f32> {
                    h.iter().zip(&hidden0).map(|(a, b)| a - b).collect()
                };
                let (gd, cd) = (delta(&h_dev), delta(&h_ref));
                let (cos, rel) = compare(&gd, &cd);
                // Graded on the error against the delta's own scale: the delta is a
                // ~1e3-magnitude sum, so `compare`'s per-element `|c| + 1e-3` relative
                // error flags float-reordering noise on its near-zero elements
                // (max_rel 6.6 at cos 1.000000 on an Iris Xe) — reported, not graded.
                let nerr = scale_err(&gd, &cd);
                // The host-cache rows the block wrote, back in token-major order.
                let mut k_dev = vec![0f32; n * d_kv];
                let mut v_dev = vec![0f32; n * d_kv];
                for t in 0..n {
                    for h in 0..N_KV {
                        let src = (h * MAX_CTX + base + t) * HEAD_DIM;
                        let dst = t * d_kv + h * HEAD_DIM;
                        k_dev[dst..dst + HEAD_DIM].copy_from_slice(&kc[src..src + HEAD_DIM]);
                        v_dev[dst..dst + HEAD_DIM].copy_from_slice(&vc[src..src + HEAD_DIM]);
                    }
                }
                let (kcs, krel) = compare(&k_dev, &k_ref);
                let (vcs, vrel) = compare(&v_dev, &v_ref);
                // W8A8: the int8 GEMMs alone match the fair reference to ~3e-7, but over a
                // whole layer a code that rounds the other way (an activation a hair from a
                // .5 step, the device's rmsnorm / silu differing in the last ulp) moves that
                // GEMM's output by a full int8 step, and the next GEMM re-quantizes it: the
                // layer lands ~1e-2 of its largest output off at cos 0.99999. A real fault
                // (wrong row, block, scale) is O(1) and drops cos well below this.
                let (cos_min, nerr_max) = if w8a8 { (0.9999, 2e-2) } else { (0.995, 2e-3) };
                if !(cos > cos_min && nerr < nerr_max && kcs > 0.9999 && vcs > 0.9999) {
                    ok_all = false;
                }
                worst_cos = worst_cos.min(cos);
                worst_rel = worst_rel.max(rel);
                worst_nerr = worst_nerr.max(nerr);
                kv_cos = kv_cos.min(kcs.min(vcs));
                kv_rel = kv_rel.max(krel.max(vrel));
            }
            Ok(false) => any_decline = true,
            Err(e) => {
                kernel_err = Some(format!("{e}"));
                break;
            }
        }
    }
    // Residency: layer A then layer B with the residual kept on the device, vs the same
    // two layers with it read back and handed in again — bit-identical.
    let mut resident_exact = true;
    if kernel_err.is_none() && !any_decline {
        let chunk: Chunk = (5, 37, 0, 0.0);
        let mut hrng = XorShift(0x00C0_FFEE);
        let hidden0: Vec<f32> = (0..chunk.1 * D_MODEL).map(|_| hrng.f32_pm(0.6)).collect();
        let mut run = |kept: bool| -> sk::Result<Option<Vec<f32>>> {
            kmir.as_mut_slice().copy_from_slice(&k_hist);
            vmir.as_mut_slice().copy_from_slice(&v_hist);
            let mut h = hidden0.clone();
            let mut kc = vec![0f32; hist_elems];
            let mut vc = vec![0f32; hist_elems];
            if !call(
                &mut h,
                f32_host(&mut kc, &mut vc),
                chunk,
                (false, kept),
                w8a8,
            )? {
                return Ok(None);
            }
            if !call(
                &mut h,
                f32_host(&mut kc, &mut vc),
                chunk,
                (kept, false),
                w8a8,
            )? {
                return Ok(None);
            }
            h.extend_from_slice(&kc);
            h.extend_from_slice(&vc);
            Ok(Some(h))
        };
        let a = run(false);
        let b = run(true);
        match (a, b) {
            (Ok(Some(a)), Ok(Some(b))) => {
                resident_exact =
                    a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits());
            }
            (Err(e), _) | (_, Err(e)) => kernel_err = Some(format!("{e}")),
            _ => any_decline = true,
        }
    }
    // INTERLEAVED RoPE: the chunk's host K rows of the interleaved layer are the
    // half-split one's, permuted, bit for bit; the residual matches to float order.
    let mut il_k_exact = true;
    let mut il_err = 0f64;
    if kernel_err.is_none() && !any_decline {
        let chunk: Chunk = (5, 37, 0, 0.0);
        let mut hrng = XorShift(0x0001_1EAF);
        let hidden0: Vec<f32> = (0..chunk.1 * D_MODEL).map(|_| hrng.f32_pm(0.6)).collect();
        let mut run = |il: bool| -> sk::Result<Option<(Vec<f32>, Vec<f32>)>> {
            kmir.as_mut_slice()
                .copy_from_slice(if il { &k_hist_il } else { &k_hist });
            vmir.as_mut_slice().copy_from_slice(&v_hist);
            let mut h = hidden0.clone();
            let mut kc = vec![0f32; hist_elems];
            let mut vc = vec![0f32; hist_elems];
            let host = f32_host(&mut kc, &mut vc);
            let ex = if il { extras_il } else { extras };
            if !call_il(&mut h, host, chunk, (false, false), w8a8, ex)? {
                return Ok(None);
            }
            // The chunk's rows only (the rest of the host cache is never written).
            let mut rows = Vec::with_capacity(N_KV * chunk.1 * HEAD_DIM);
            for hh in 0..N_KV {
                let r = (hh * MAX_CTX + chunk.0) * HEAD_DIM;
                rows.extend_from_slice(&kc[r..r + chunk.1 * HEAD_DIM]);
            }
            Ok(Some((h, rows)))
        };
        match (run(false), run(true)) {
            (Ok(Some((h_hs, k_hs))), Ok(Some((h_il, k_il)))) => {
                il_k_exact = rope_il_perm(&k_hs, 1, HEAD_DIM)
                    .iter()
                    .zip(&k_il)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                let delta = |h: &[f32]| -> Vec<f32> {
                    h.iter().zip(&hidden0).map(|(a, b)| a - b).collect()
                };
                il_err = scale_err(&delta(&h_il), &delta(&h_hs));
            }
            (Err(e), _) | (_, Err(e)) => kernel_err = Some(format!("{e}")),
            _ => any_decline = true,
        }
    }
    // W8A8: the permuted attention output can round an activation the other way.
    let il_ok = il_k_exact && il_err < if w8a8 { 2e-2 } else { 1e-4 };
    // The generic per-layer forward's layer (sandwich norms + GeGLU) with NO host K/V
    // (`HostKvPtr::None`: its K/V live in the mirror alone): the residual vs the CPU
    // reference, and the chunk's mirror rows vs its K / V rows rounded to f16.
    let mut gen_cos = 1.0f64;
    let mut gen_err = 0.0f64;
    let mut gen_kv_cos = 1.0f64;
    if kernel_err.is_none() && !any_decline {
        let chunk: Chunk = (5, 37, 7, 0.0);
        let (base, n) = (chunk.0, chunk.1);
        let mut hrng = XorShift(0x0006_E0E0);
        let hidden0: Vec<f32> = (0..n * D_MODEL).map(|_| hrng.f32_pm(0.6)).collect();
        let (h_ref, k_ref, v_ref) = reference(&hidden0, base, n, chunk.2 as usize, 0.0, true);
        kmir.as_mut_slice().copy_from_slice(&k_hist);
        vmir.as_mut_slice().copy_from_slice(&v_hist);
        let mut h = hidden0.clone();
        match call_il(
            &mut h,
            sk::HostKvPtr::None,
            chunk,
            (false, false),
            w8a8,
            extras_gen,
        ) {
            Ok(true) => {
                let delta = |h: &[f32]| -> Vec<f32> {
                    h.iter().zip(&hidden0).map(|(a, b)| a - b).collect()
                };
                let (gd, cd) = (delta(&h), delta(&h_ref));
                gen_cos = compare(&gd, &cd).0;
                gen_err = scale_err(&gd, &cd);
                let mirror_rows = |m: &[u16]| -> Vec<f32> {
                    let mut out = vec![0f32; n * d_kv];
                    for t in 0..n {
                        for hh in 0..N_KV {
                            let src = (hh * MAX_CTX + base + t) * HEAD_DIM;
                            let dst = t * d_kv + hh * HEAD_DIM;
                            for e in 0..HEAD_DIM {
                                out[dst + e] = half::f16::from_bits(m[src + e]).to_f32();
                            }
                        }
                    }
                    out
                };
                let rnd = |x: &[f32]| -> Vec<f32> { x.iter().map(|&v| f16r(v)).collect() };
                let kcs = compare(&mirror_rows(kmir.as_mut_slice()), &rnd(&k_ref)).0;
                let vcs = compare(&mirror_rows(vmir.as_mut_slice()), &rnd(&v_ref)).0;
                gen_kv_cos = kcs.min(vcs);
            }
            Ok(false) => any_decline = true,
            Err(e) => kernel_err = Some(format!("{e}")),
        }
    }
    let gen_ok = if w8a8 {
        gen_cos > 0.9999 && gen_err < 2e-2
    } else {
        gen_cos > 0.995 && gen_err < 2e-3
    } && gen_kv_cos > 0.9999;
    // W8A8 perf: a 128-token chunk at position 0, the f32 GEMMs vs W8A8, alternating,
    // best of five each (the call's host staging and wait are the same in both).
    let mut speed = String::new();
    let mut faster = true;
    if w8a8 && kernel_err.is_none() && !any_decline && ok_all {
        let chunk: Chunk = (0, 128, 0, 0.0);
        let mut hrng = XorShift(0x5EED);
        let hidden0: Vec<f32> = (0..chunk.1 * D_MODEL).map(|_| hrng.f32_pm(0.6)).collect();
        let mut best = [f64::INFINITY; 2];
        'timing: for _ in 0..5 {
            for (slot, w8) in [(0usize, false), (1, true)] {
                let mut h = hidden0.clone();
                let mut kc = vec![0f32; hist_elems];
                let mut vc = vec![0f32; hist_elems];
                let t0 = Instant::now();
                match call(
                    &mut h,
                    f32_host(&mut kc, &mut vc),
                    chunk,
                    (false, false),
                    w8,
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        any_decline = true;
                        break 'timing;
                    }
                    Err(e) => {
                        kernel_err = Some(format!("{e}"));
                        break 'timing;
                    }
                }
                best[slot] = best[slot].min(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        faster = best[1] < best[0];
        speed = format!(" f32_ms={:.2} w8a8_ms={:.2}", best[0], best[1]);
    }
    let ms = started.elapsed().as_millis();
    if let Some(e) = kernel_err {
        emit(name, "KERNEL_ERR", &format!("{e} ms={ms}"));
    } else if any_decline {
        emit(name, "SKIP", &format!("block-declined ms={ms}"));
    } else {
        let verdict = if !(ok_all && resident_exact && f16_host_exact && il_ok && gen_ok) {
            "MISCOMPUTE"
        } else if !faster {
            "SLOW"
        } else {
            "OK"
        };
        emit(
            name,
            verdict,
            &format!(
                "cos={worst_cos:.6} scale_err={worst_nerr:.2e} max_rel={worst_rel:.4} \
                 kv_cos={kv_cos:.6} kv_rel={kv_rel:.4} resident_exact={resident_exact} \
                 f16_host_exact={f16_host_exact} il_k_exact={il_k_exact} il_err={il_err:.1e} \
                 gen_cos={gen_cos:.6} gen_err={gen_err:.1e} gen_kv_cos={gen_kv_cos:.6} \
                 (n37+n20@0+swa7+cap50@n9+il+gen){speed} ms={ms}"
            ),
        );
    }
}

/// GPU paged attention (Phase E — SYCL): the block-table flash-decode graded vs
/// the SAME CPU reference as the CUDA twin, with a SCATTERED block table so the
/// page indirection is genuinely exercised. The synthetic paged pool stores
/// logical position t at page=block_table[t/page_size], in_page=t%page_size (the
/// Phase A/E geometry), so a kernel that mis-maps blocks fails the verdict. F32
/// pool ⇒ BIT-EXACT; locally validatable on the Iris Xe.
fn probe_attn_paged(stream: &sk::SyclStream, name: &str, started: Instant) {
    let (n_heads, n_kv_heads, head_dim, kv_len) = (8usize, 2usize, 128usize, 40usize);
    let (layer_idx, n_layers, page_size) = (1usize, 3usize, 16usize);
    let max_ctx = kv_len; // CPU reference attends [0, kv_len)
    let num_blocks = kv_len.div_ceil(page_size); // ceil(40/16) = 3
    let total_pages = 8usize;
    // Scattered logical-block -> physical-page map (distinct pages).
    let block_table: Vec<i32> = (0..num_blocks)
        .map(|i| ((i * 3 + 2) % total_pages) as i32)
        .collect();
    let q = gen_x(n_heads * head_dim, 61);
    let kc = gen_x(n_kv_heads * max_ctx * head_dim, 63);
    let vc = gen_x(n_kv_heads * max_ctx * head_dim, 67);
    // Scatter (t, h) K/V into the physical page the block table points at,
    // byte-identical to the host `PagedKvStore` geometry.
    let head_stride = page_size * head_dim;
    let kv_stride = n_kv_heads * head_stride;
    let layer_stride = 2 * kv_stride;
    let page_stride = n_layers * layer_stride;
    let mut pool = vec![0f32; total_pages * page_stride];
    for t in 0..kv_len {
        let page = block_table[t / page_size] as usize;
        let in_page = t % page_size;
        for h in 0..n_kv_heads {
            let src = (h * max_ctx + t) * head_dim;
            let base = page * page_stride
                + layer_idx * layer_stride
                + h * head_stride
                + in_page * head_dim;
            pool[base..base + head_dim].copy_from_slice(&kc[src..src + head_dim]);
            pool[base + kv_stride..base + kv_stride + head_dim]
                .copy_from_slice(&vc[src..src + head_dim]);
        }
    }
    // Allocate USM (host-mapped) and fill it.
    let alloc = (|| -> sk::Result<_> {
        let mut qb = sk::SyclSharedBuffer::<f32>::alloc(stream, q.len())?;
        qb.as_mut_slice().copy_from_slice(&q);
        let mut poolb = sk::SyclSharedBuffer::<f32>::alloc(stream, pool.len())?;
        poolb.as_mut_slice().copy_from_slice(&pool);
        let mut btb = sk::SyclSharedBuffer::<i32>::alloc(stream, block_table.len())?;
        btb.as_mut_slice().copy_from_slice(&block_table);
        let ob = sk::SyclSharedBuffer::<f32>::alloc(stream, n_heads * head_dim)?;
        Ok((qb, poolb, btb, ob))
    })();
    let (qb, poolb, btb, mut ob) = match alloc {
        Ok(t) => t,
        Err(_) => {
            emit(name, "KERNEL_ERR", "usm-alloc-failed");
            return;
        }
    };
    let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
    let mut worst_cos = 1.0f64;
    let mut worst_rel = 0.0f64;
    let mut kernel_err: Option<String> = None;
    for (window, softcap) in dec_cases {
        let mut cpu = vec![0f32; n_heads * head_dim];
        k::gqa_attention_flash_decode_capped_windowed(
            &q,
            &kc,
            &vc,
            &mut cpu,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            kv_len,
            window as usize,
            softcap,
        );
        // SAFETY: q/out [n_heads*head_dim] f32 USM; pool = the slab;
        // block_table = [num_blocks] i32 USM — all live on `stream`.
        let res = unsafe {
            sk::flash_attn_decode_paged_usm(
                stream,
                qb.as_ptr(),
                poolb.as_ptr(),
                btb.as_ptr(),
                ob.as_mut_ptr(),
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                layer_idx as u32,
                n_layers as u32,
                page_size as u32,
                kv_len as u32,
                window,
                softcap,
            )
        };
        if let Err(e) = res {
            kernel_err = Some(format!("{e}"));
            break;
        }
        let (cos, max_rel) = compare(ob.as_slice(), &cpu);
        worst_cos = worst_cos.min(cos);
        worst_rel = worst_rel.max(max_rel);
    }
    let ms = started.elapsed().as_millis();
    match kernel_err {
        Some(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
        None => {
            let verdict = if worst_cos > 0.999 && worst_rel < 0.02 {
                "OK"
            } else {
                "MISCOMPUTE"
            };
            emit(
                name,
                verdict,
                &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50) ms={ms}"),
            );
        }
    }
}

fn probe_attn(stream: &sk::SyclStream, name: &str, variant: &str, started: Instant) {
    // Quant-KV variants (decode_mxfp4 … prefill_nvfp4) run the F32-Q /
    // packed-K/V flash kernels and grade against the full-precision CPU
    // reference; the f32 variants (v1/v2/v3) below stay on the f16 path.
    // Split here so each keeps its own buffer setup (f16 vs f32 + packed).
    // Q8_0 KV first: its per-row-scale layout isn't a `QuantKvFormat`, so it has
    // its own probe (routed before the block-format check, which would miss it).
    if variant == "dev_resident_block_sycl" {
        probe_decode_block(stream, name, started);
        return;
    }
    if variant == "dev_prefill_block_sycl" {
        probe_prefill_block(stream, name, started, false);
        return;
    }
    if variant == "dev_prefill_block_w8a8_sycl" {
        probe_prefill_block(stream, name, started, true);
        return;
    }
    if variant == "paged_decode_sycl" {
        probe_attn_paged(stream, name, started);
        return;
    }
    if variant == "decode_q8_0" {
        probe_attn_q8_0(stream, name, "decode", started);
        return;
    }
    if variant == "prefill_q8_0" {
        probe_attn_q8_0(stream, name, "prefill", started);
        return;
    }
    if variant == "decode_tq" {
        probe_attn_tq(stream, name, "decode", started);
        return;
    }
    if variant == "prefill_tq" {
        probe_attn_tq(stream, name, "prefill", started);
        return;
    }
    if let Some(fmt) = variant.strip_prefix("decode_").and_then(quant_kv_format) {
        probe_attn_quant_kv(stream, name, "decode", fmt, started);
        return;
    }
    if let Some(fmt) = variant.strip_prefix("prefill_").and_then(quant_kv_format) {
        probe_attn_quant_kv(stream, name, "prefill", fmt, started);
        return;
    }
    let kv_elems = AT_KV_HEADS * AT_MAX_CTX * AT_HEAD_DIM;
    let mut rng = XorShift(0xA77E17);
    let fill_kv = |rng: &mut XorShift, upto: usize| -> Vec<f32> {
        let mut v = vec![0f32; kv_elems];
        for h in 0..AT_KV_HEADS {
            for t in 0..upto {
                for d in 0..AT_HEAD_DIM {
                    v[(h * AT_MAX_CTX + t) * AT_HEAD_DIM + d] = rng.f32_pm(0.6);
                }
            }
        }
        v
    };
    if let Some(v) = variant.strip_prefix("decode_") {
        let kcache = fill_kv(&mut rng, AT_KV_LEN);
        let vcache = fill_kv(&mut rng, AT_KV_LEN);
        let q: Vec<f32> = (0..AT_HEADS * AT_HEAD_DIM)
            .map(|_| rng.f32_pm(0.6))
            .collect();
        let alloc = (|| -> sk::Result<_> {
            let qb = to_f16_buf(stream, &q)?;
            let kb = to_f16_buf(stream, &kcache)?;
            let vb = to_f16_buf(stream, &vcache)?;
            let ob = sk::SyclSharedBuffer::<u16>::alloc(stream, AT_HEADS * AT_HEAD_DIM)?;
            Ok((qb, kb, vb, ob))
        })();
        let (qb, kb, vb, mut ob) = match alloc {
            Ok(t) => t,
            Err(_) => {
                emit(name, "KERNEL_ERR", "usm-alloc-failed");
                return;
            }
        };
        // Three cases drive the ONE `attn:decode_{v1,v2,v3}` verdict:
        //   (0, 0.0)   passthrough — must stay bit-identical to the pre-feature
        //              kernel (window=0/softcap=0 fold away).
        //   (16, 0.0)  sliding-window — AT_KV_LEN=333 so window=16 genuinely
        //              trims to the last 16 cached positions.
        //   (0, 50.0)  Gemma2 attention-logit softcap (the real value).
        // The CPU reference applies the SAME (window, softcap) via the fused
        // `gqa_attention_one_step_capped_windowed` ((0,0.0) delegates to the full
        // kernel bit-identically), so a kernel that ignores either uniform fails
        // the combined verdict (fail-closed).
        let cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
        let mut ok_all = true;
        let mut worst_cos = 1.0f64;
        let mut worst_rel = 0.0f64;
        let mut kernel_err: Option<String> = None;
        for (window, softcap) in cases {
            let mut cpu_out = vec![0f32; AT_HEADS * AT_HEAD_DIM];
            k::gqa_attention_one_step_capped_windowed(
                &q,
                &kcache,
                &vcache,
                &mut cpu_out,
                AT_HEADS,
                AT_KV_HEADS,
                AT_HEAD_DIM,
                AT_MAX_CTX,
                AT_KV_LEN,
                window as usize,
                softcap,
            );
            for b in ob.as_mut_slice().iter_mut() {
                *b = 0;
            }
            let res = match v {
                "v1" => sk::flash_attn_decode_usm(
                    stream,
                    &qb,
                    &kb,
                    &vb,
                    &mut ob,
                    AT_HEADS as u32,
                    AT_KV_HEADS as u32,
                    AT_HEAD_DIM as u32,
                    AT_MAX_CTX as u32,
                    AT_KV_LEN as u32,
                    window,
                    softcap,
                ),
                "v2" => sk::flash_attn_decode_v2_usm(
                    stream,
                    &qb,
                    &kb,
                    &vb,
                    &mut ob,
                    AT_HEADS as u32,
                    AT_KV_HEADS as u32,
                    AT_HEAD_DIM as u32,
                    AT_MAX_CTX as u32,
                    AT_KV_LEN as u32,
                    window,
                    softcap,
                ),
                "v3" => sk::flash_attn_decode_v3_usm(
                    stream,
                    &qb,
                    &kb,
                    &vb,
                    &mut ob,
                    AT_HEADS as u32,
                    AT_KV_HEADS as u32,
                    AT_HEAD_DIM as u32,
                    AT_MAX_CTX as u32,
                    AT_KV_LEN as u32,
                    window,
                    softcap,
                    0, // P19: tile_size 0 ⇒ the kernel's built-in heuristic
                ),
                _ => {
                    emit(name, "SKIP", "unknown-variant");
                    return;
                }
            };
            if let Err(e) = res {
                kernel_err = Some(format!("{e}"));
                break;
            }
            let gpu_out: Vec<f32> = ob
                .as_slice()
                .iter()
                .map(|&b| half::f16::from_bits(b).to_f32())
                .collect();
            // f16 I/O + online softmax reordering: looser gate than f32 matvec.
            let (cos, max_rel) = compare(&gpu_out, &cpu_out);
            if !(cos > 0.995 && max_rel < 0.10) {
                ok_all = false;
            }
            if cos < worst_cos {
                worst_cos = cos;
            }
            if max_rel > worst_rel {
                worst_rel = max_rel;
            }
        }
        let ms = started.elapsed().as_millis();
        match kernel_err {
            Some(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
            None => {
                let verdict = if ok_all { "OK" } else { "MISCOMPUTE" };
                emit(
                    name,
                    verdict,
                    &format!(
                        "cos={worst_cos:.6} max_rel={worst_rel:.4} \
                         (pass+swa16+cap50) ms={ms}"
                    ),
                );
            }
        }
        return;
    }

    if let Some(v) = variant.strip_prefix("prefill_") {
        let upto = AT_PREFILL_BASE + AT_PREFILL_NEW;
        let kcache = fill_kv(&mut rng, upto);
        let vcache = fill_kv(&mut rng, upto);
        let q: Vec<f32> = (0..AT_PREFILL_NEW * AT_HEADS * AT_HEAD_DIM)
            .map(|_| rng.f32_pm(0.6))
            .collect();
        let alloc = (|| -> sk::Result<_> {
            let mut qb = sk::SyclSharedBuffer::<f32>::alloc(stream, q.len())?;
            qb.as_mut_slice().copy_from_slice(&q);
            let mut kb = sk::SyclSharedBuffer::<f32>::alloc(stream, kcache.len())?;
            kb.as_mut_slice().copy_from_slice(&kcache);
            let mut vb = sk::SyclSharedBuffer::<f32>::alloc(stream, vcache.len())?;
            vb.as_mut_slice().copy_from_slice(&vcache);
            let ob = sk::SyclSharedBuffer::<f32>::alloc(stream, q.len())?;
            Ok((qb, kb, vb, ob))
        })();
        let (qb, kb, vb, mut ob) = match alloc {
            Ok(t) => t,
            Err(_) => {
                emit(name, "KERNEL_ERR", "usm-alloc-failed");
                return;
            }
        };
        // Three cases drive the ONE `attn:prefill_{v1,v2,v3}` verdict:
        //   (0, 0.0)   passthrough — must stay bit-identical to the pre-feature
        //              kernel (window=0/softcap=0 fold away).
        //   (16, 0.0)  sliding-window — queries at abs pos 64..95 each attend
        //              their last 16 positions (window=16 genuinely trims).
        //   (0, 50.0)  Gemma2 attention-logit softcap (the real value).
        // The CPU reference applies the SAME (window, softcap) via the fused
        // `gqa_attention_flash_prefill_capped_windowed`, so a kernel that ignores
        // either uniform fails the combined verdict (fail-closed).
        let cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
        let mut ok_all = true;
        let mut worst_cos = 1.0f64;
        let mut worst_rel = 0.0f64;
        let mut kernel_err: Option<String> = None;
        for (window, softcap) in cases {
            let mut cpu_out = vec![0f32; q.len()];
            k::gqa_attention_flash_prefill_capped_windowed(
                &q,
                &kcache,
                &vcache,
                &mut cpu_out,
                AT_HEADS,
                AT_KV_HEADS,
                AT_HEAD_DIM,
                AT_MAX_CTX,
                AT_PREFILL_BASE,
                AT_PREFILL_NEW,
                window as usize,
                softcap,
            );
            ob.as_mut_slice().fill(f32::NAN);
            // SAFETY: USM pointers live on `stream`, lengths match the shape
            // arguments; kernels wait before returning. window/softcap = this case.
            let res = unsafe {
                match v {
                    "v1" => sk::flash_attn_prefill_usm_raw(
                        stream,
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ob.as_mut_ptr(),
                        AT_HEADS as u32,
                        AT_KV_HEADS as u32,
                        AT_HEAD_DIM as u32,
                        AT_MAX_CTX as u32,
                        AT_PREFILL_BASE as u32,
                        AT_PREFILL_NEW as u32,
                        window,
                        softcap,
                    ),
                    "v3" => sk::flash_attn_prefill_v3_usm_raw(
                        stream,
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ob.as_mut_ptr(),
                        AT_HEADS as u32,
                        AT_KV_HEADS as u32,
                        AT_HEAD_DIM as u32,
                        AT_MAX_CTX as u32,
                        AT_PREFILL_BASE as u32,
                        AT_PREFILL_NEW as u32,
                        window,
                        softcap,
                    ),
                    _ => {
                        emit(name, "SKIP", "unknown-variant");
                        return;
                    }
                }
            };
            if let Err(e) = res {
                kernel_err = Some(format!("{e}"));
                break;
            }
            let (cos, max_rel) = compare(ob.as_slice(), &cpu_out);
            if !(cos > 0.999 && max_rel < 0.05) {
                ok_all = false;
            }
            if cos < worst_cos {
                worst_cos = cos;
            }
            if max_rel > worst_rel {
                worst_rel = max_rel;
            }
        }
        let ms = started.elapsed().as_millis();
        match kernel_err {
            Some(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
            None => {
                let verdict = if ok_all { "OK" } else { "MISCOMPUTE" };
                emit(
                    name,
                    verdict,
                    &format!(
                        "cos={worst_cos:.6} max_rel={worst_rel:.4} \
                         (pass+swa16+cap50) ms={ms}"
                    ),
                );
            }
        }
        return;
    }

    emit(name, "SKIP", "unknown-variant");
}

/// Quant-KV FlashAttention parity (SYCL). Mirrors `probe_attn`'s f32 body
/// but for the packed-KV kernels: generate the SAME f32 Q/K/V the f32
/// probe uses, quantize K/V into `fmt`'s block layout, run the GPU
/// quant-KV flash decode/prefill (F32 Q/out, packed U8 K/V), and grade
/// against the FULL-PRECISION CPU reference (`k::gqa_attention_one_step`
/// / `..._flash_prefill`). The per-`fmt` tolerance absorbs the KV
/// round-trip error, since only the GPU side sees the quantized cache.
fn probe_attn_quant_kv(
    stream: &sk::SyclStream,
    name: &str,
    dir: &str,
    fmt: &QuantKvFormat,
    started: Instant,
) {
    // The flash kernels require head_dim to be a whole number of quant
    // blocks. AT_HEAD_DIM=256 satisfies both 32 (MXFP*) and 16 (NVFP4);
    // guard anyway so a future geometry change fails loud, not silent.
    if AT_HEAD_DIM % fmt.block_elems != 0 {
        emit(name, "SKIP", "head-dim-not-block-aligned");
        return;
    }
    let kv_elems = AT_KV_HEADS * AT_MAX_CTX * AT_HEAD_DIM;
    // Identical RNG seed + fill order to `probe_attn` so the quant probe
    // sees byte-for-byte the same f32 Q/K/V as the f32 attention probe.
    let mut rng = XorShift(0xA77E17);
    let fill_kv = |rng: &mut XorShift, upto: usize| -> Vec<f32> {
        let mut v = vec![0f32; kv_elems];
        for h in 0..AT_KV_HEADS {
            for t in 0..upto {
                for d in 0..AT_HEAD_DIM {
                    v[(h * AT_MAX_CTX + t) * AT_HEAD_DIM + d] = rng.f32_pm(0.6);
                }
            }
        }
        v
    };

    if dir == "decode" {
        let kcache = fill_kv(&mut rng, AT_KV_LEN);
        let vcache = fill_kv(&mut rng, AT_KV_LEN);
        let q: Vec<f32> = (0..AT_HEADS * AT_HEAD_DIM)
            .map(|_| rng.f32_pm(0.6))
            .collect();
        // Quantize K/V into the packed block layout the kernel decodes.
        let kp = quantize_kv_cache(
            fmt,
            &kcache,
            AT_KV_HEADS,
            AT_HEAD_DIM,
            AT_MAX_CTX,
            AT_KV_LEN,
        );
        let vp = quantize_kv_cache(
            fmt,
            &vcache,
            AT_KV_HEADS,
            AT_HEAD_DIM,
            AT_MAX_CTX,
            AT_KV_LEN,
        );
        // SAME-QUANT reference (Phase 2): dequantize the IDENTICAL packed K/V and
        // run the f32 attention on THAT, so max_rel isolates the kernel's
        // FMA/expf reassociation from the KV QUANTIZATION LOSS. The old
        // full-precision f32-KV reference measured the quant loss instead, which
        // flagged every SYCL quant-KV format as a false MISCOMPUTE (cos > 0.99,
        // large max_rel). Matches the CUDA probe's reference.
        let kc_dq = dequant_kv_cache(fmt, &kp, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, AT_KV_LEN);
        let vc_dq = dequant_kv_cache(fmt, &vp, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, AT_KV_LEN);
        let alloc = (|| -> sk::Result<_> {
            let mut qb = sk::SyclSharedBuffer::<f32>::alloc(stream, q.len())?;
            qb.as_mut_slice().copy_from_slice(&q);
            let mut kb = sk::SyclSharedBuffer::<u8>::alloc(stream, kp.len())?;
            kb.as_mut_slice().copy_from_slice(&kp);
            let mut vb = sk::SyclSharedBuffer::<u8>::alloc(stream, vp.len())?;
            vb.as_mut_slice().copy_from_slice(&vp);
            let ob = sk::SyclSharedBuffer::<f32>::alloc(stream, AT_HEADS * AT_HEAD_DIM)?;
            Ok((qb, kb, vb, ob))
        })();
        let (qb, kb, vb, mut ob) = match alloc {
            Ok(t) => t,
            Err(_) => {
                emit(name, "KERNEL_ERR", "usm-alloc-failed");
                return;
            }
        };
        // F1: fold three cases into the ONE attn:decode_<fmt> verdict (same
        // pattern as the f32 probe): passthrough (0,0.0) must stay bit-identical,
        // a sliding-window case (16,0.0) — AT_KV_LEN trims to the last 16 — and
        // the Gemma2 softcap (0,50.0). The CPU reference runs the SAME (window,
        // softcap) over the IDENTICAL dequantized K/V, so a cap/window-blind
        // kernel fails the combined verdict (fail-closed).
        let cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
        let mut ok_all = true;
        let mut worst_cos = 1.0f64;
        let mut worst_rel = 0.0f64;
        let mut kernel_err: Option<String> = None;
        for (window, softcap) in cases {
            let mut cpu_out = vec![0f32; AT_HEADS * AT_HEAD_DIM];
            k::gqa_attention_one_step_capped_windowed(
                &q,
                &kc_dq,
                &vc_dq,
                &mut cpu_out,
                AT_HEADS,
                AT_KV_HEADS,
                AT_HEAD_DIM,
                AT_MAX_CTX,
                AT_KV_LEN,
                window as usize,
                softcap,
            );
            ob.as_mut_slice().fill(f32::NAN);
            // SAFETY: all four are live USM allocations on `stream`; q/out are
            // F32 [n_heads*head_dim], k/v packed U8 [n_kv_heads*max_ctx*
            // bytes_per_row] (built by quantize_kv_cache); the kernels wait.
            let res = unsafe {
                match fmt.name {
                    "mxfp4" => sk::flash_attn_decode_mxfp4_usm_raw(
                        stream,
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ob.as_mut_ptr(),
                        AT_HEADS as u32,
                        AT_KV_HEADS as u32,
                        AT_HEAD_DIM as u32,
                        AT_MAX_CTX as u32,
                        AT_KV_LEN as u32,
                        window,
                        softcap,
                    ),
                    "mxfp6" => sk::flash_attn_decode_mxfp6_usm_raw(
                        stream,
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ob.as_mut_ptr(),
                        AT_HEADS as u32,
                        AT_KV_HEADS as u32,
                        AT_HEAD_DIM as u32,
                        AT_MAX_CTX as u32,
                        AT_KV_LEN as u32,
                        window,
                        softcap,
                    ),
                    "mxfp8" => sk::flash_attn_decode_mxfp8_usm_raw(
                        stream,
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ob.as_mut_ptr(),
                        AT_HEADS as u32,
                        AT_KV_HEADS as u32,
                        AT_HEAD_DIM as u32,
                        AT_MAX_CTX as u32,
                        AT_KV_LEN as u32,
                        window,
                        softcap,
                    ),
                    "nvfp4" => sk::flash_attn_decode_nvfp4_usm_raw(
                        stream,
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ob.as_mut_ptr(),
                        AT_HEADS as u32,
                        AT_KV_HEADS as u32,
                        AT_HEAD_DIM as u32,
                        AT_MAX_CTX as u32,
                        AT_KV_LEN as u32,
                        window,
                        softcap,
                    ),
                    "q4_0" => sk::flash_attn_decode_q4_0_usm_raw(
                        stream,
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ob.as_mut_ptr(),
                        AT_HEADS as u32,
                        AT_KV_HEADS as u32,
                        AT_HEAD_DIM as u32,
                        AT_MAX_CTX as u32,
                        AT_KV_LEN as u32,
                        window,
                        softcap,
                    ),
                    _ => {
                        emit(name, "SKIP", "unknown-format");
                        return;
                    }
                }
            };
            if let Err(e) = res {
                kernel_err = Some(format!("{e}"));
                break;
            }
            let (cos, max_rel) = compare(ob.as_slice(), &cpu_out);
            if !(cos > fmt.cos_min && max_rel < fmt.rel_max) {
                ok_all = false;
            }
            if cos < worst_cos {
                worst_cos = cos;
            }
            if max_rel > worst_rel {
                worst_rel = max_rel;
            }
        }
        let ms = started.elapsed().as_millis();
        match kernel_err {
            Some(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
            None => {
                let verdict = if ok_all { "OK" } else { "MISCOMPUTE" };
                emit(
                    name,
                    verdict,
                    &format!(
                        "cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50) ms={ms}"
                    ),
                );
            }
        }
        return;
    }

    if dir == "prefill" {
        let upto = AT_PREFILL_BASE + AT_PREFILL_NEW;
        let kcache = fill_kv(&mut rng, upto);
        let vcache = fill_kv(&mut rng, upto);
        let q: Vec<f32> = (0..AT_PREFILL_NEW * AT_HEADS * AT_HEAD_DIM)
            .map(|_| rng.f32_pm(0.6))
            .collect();
        let kp = quantize_kv_cache(fmt, &kcache, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, upto);
        let vp = quantize_kv_cache(fmt, &vcache, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, upto);
        // SAME-QUANT reference (Phase 2) — see the decode arm above: grade the
        // kernel against a dequantized round-trip of the identical packed K/V so
        // max_rel reflects kernel reassociation, not quantization loss.
        let kc_dq = dequant_kv_cache(fmt, &kp, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, upto);
        let vc_dq = dequant_kv_cache(fmt, &vp, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, upto);
        let alloc = (|| -> sk::Result<_> {
            let mut qb = sk::SyclSharedBuffer::<f32>::alloc(stream, q.len())?;
            qb.as_mut_slice().copy_from_slice(&q);
            let mut kb = sk::SyclSharedBuffer::<u8>::alloc(stream, kp.len())?;
            kb.as_mut_slice().copy_from_slice(&kp);
            let mut vb = sk::SyclSharedBuffer::<u8>::alloc(stream, vp.len())?;
            vb.as_mut_slice().copy_from_slice(&vp);
            let ob = sk::SyclSharedBuffer::<f32>::alloc(stream, q.len())?;
            Ok((qb, kb, vb, ob))
        })();
        let (qb, kb, vb, mut ob) = match alloc {
            Ok(t) => t,
            Err(_) => {
                emit(name, "KERNEL_ERR", "usm-alloc-failed");
                return;
            }
        };
        // F1: three cases into the ONE attn:prefill_<fmt> verdict (see the decode
        // arm): passthrough (0,0.0), a sliding window (16,0.0), the Gemma2 softcap
        // (0,50.0); CPU `..._flash_prefill_capped_windowed` applies the SAME over
        // the identical dequantized K/V.
        let cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
        let mut ok_all = true;
        let mut worst_cos = 1.0f64;
        let mut worst_rel = 0.0f64;
        let mut kernel_err: Option<String> = None;
        for (window, softcap) in cases {
            let mut cpu_out = vec![0f32; q.len()];
            k::gqa_attention_flash_prefill_capped_windowed(
                &q,
                &kc_dq,
                &vc_dq,
                &mut cpu_out,
                AT_HEADS,
                AT_KV_HEADS,
                AT_HEAD_DIM,
                AT_MAX_CTX,
                AT_PREFILL_BASE,
                AT_PREFILL_NEW,
                window as usize,
                softcap,
            );
            ob.as_mut_slice().fill(f32::NAN);
            // SAFETY: as in the decode arm; q/out are F32 [n_new*n_heads*
            // head_dim], k/v packed U8; kernels wait before returning.
            let res = unsafe {
                match fmt.name {
                    "mxfp4" => sk::flash_attn_prefill_mxfp4_usm_raw(
                        stream,
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ob.as_mut_ptr(),
                        AT_HEADS as u32,
                        AT_KV_HEADS as u32,
                        AT_HEAD_DIM as u32,
                        AT_MAX_CTX as u32,
                        AT_PREFILL_BASE as u32,
                        AT_PREFILL_NEW as u32,
                        window,
                        softcap,
                    ),
                    "mxfp6" => sk::flash_attn_prefill_mxfp6_usm_raw(
                        stream,
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ob.as_mut_ptr(),
                        AT_HEADS as u32,
                        AT_KV_HEADS as u32,
                        AT_HEAD_DIM as u32,
                        AT_MAX_CTX as u32,
                        AT_PREFILL_BASE as u32,
                        AT_PREFILL_NEW as u32,
                        window,
                        softcap,
                    ),
                    "mxfp8" => sk::flash_attn_prefill_mxfp8_usm_raw(
                        stream,
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ob.as_mut_ptr(),
                        AT_HEADS as u32,
                        AT_KV_HEADS as u32,
                        AT_HEAD_DIM as u32,
                        AT_MAX_CTX as u32,
                        AT_PREFILL_BASE as u32,
                        AT_PREFILL_NEW as u32,
                        window,
                        softcap,
                    ),
                    "nvfp4" => sk::flash_attn_prefill_nvfp4_usm_raw(
                        stream,
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ob.as_mut_ptr(),
                        AT_HEADS as u32,
                        AT_KV_HEADS as u32,
                        AT_HEAD_DIM as u32,
                        AT_MAX_CTX as u32,
                        AT_PREFILL_BASE as u32,
                        AT_PREFILL_NEW as u32,
                        window,
                        softcap,
                    ),
                    "q4_0" => sk::flash_attn_prefill_q4_0_usm_raw(
                        stream,
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ob.as_mut_ptr(),
                        AT_HEADS as u32,
                        AT_KV_HEADS as u32,
                        AT_HEAD_DIM as u32,
                        AT_MAX_CTX as u32,
                        AT_PREFILL_BASE as u32,
                        AT_PREFILL_NEW as u32,
                        window,
                        softcap,
                    ),
                    _ => {
                        emit(name, "SKIP", "unknown-format");
                        return;
                    }
                }
            };
            if let Err(e) = res {
                kernel_err = Some(format!("{e}"));
                break;
            }
            let (cos, max_rel) = compare(ob.as_slice(), &cpu_out);
            if !(cos > fmt.cos_min && max_rel < fmt.rel_max) {
                ok_all = false;
            }
            if cos < worst_cos {
                worst_cos = cos;
            }
            if max_rel > worst_rel {
                worst_rel = max_rel;
            }
        }
        let ms = started.elapsed().as_millis();
        match kernel_err {
            Some(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
            None => {
                let verdict = if ok_all { "OK" } else { "MISCOMPUTE" };
                emit(
                    name,
                    verdict,
                    &format!(
                        "cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50) ms={ms}"
                    ),
                );
            }
        }
        return;
    }

    emit(name, "SKIP", "unknown-direction");
}

/// Q8_0 KV FlashAttention probe (per-row-scale layout). Unlike
/// `probe_attn_quant_kv` (block-embedded scales), Q8_0 KV is a plain i8 slab +
/// a SEPARATE per-row f32 scale buffer, so the kernel takes `k_scales`/
/// `v_scales` args. Graded against the SAME-QUANT reference (dequantize the
/// identical slab+scales, run the f32 flash reference) so the metric isolates
/// kernel reassociation from KV quant loss. Iris-Xe-validatable (not write-blind).
fn probe_attn_q8_0(stream: &sk::SyclStream, name: &str, dir: &str, started: Instant) {
    let mut rng = XorShift(0xA77E17);
    let fill_kv = |rng: &mut XorShift, upto: usize| -> Vec<f32> {
        let mut v = vec![0f32; AT_KV_HEADS * AT_MAX_CTX * AT_HEAD_DIM];
        for h in 0..AT_KV_HEADS {
            for t in 0..upto {
                for d in 0..AT_HEAD_DIM {
                    v[(h * AT_MAX_CTX + t) * AT_HEAD_DIM + d] = rng.f32_pm(0.6);
                }
            }
        }
        v
    };
    // Build the 6 USM buffers (q F32, k/v i8 slabs, k/v f32 scales, out F32).
    let run = |q: &[f32],
               kslab: &[i8],
               ksc: &[f32],
               vslab: &[i8],
               vsc: &[f32],
               out_len: usize|
     -> sk::Result<(
        sk::SyclSharedBuffer<f32>,
        sk::SyclSharedBuffer<u8>,
        sk::SyclSharedBuffer<u8>,
        sk::SyclSharedBuffer<f32>,
        sk::SyclSharedBuffer<f32>,
        sk::SyclSharedBuffer<f32>,
    )> {
        let mut qb = sk::SyclSharedBuffer::<f32>::alloc(stream, q.len())?;
        qb.as_mut_slice().copy_from_slice(q);
        let mut kb = sk::SyclSharedBuffer::<u8>::alloc(stream, kslab.len())?;
        kb.as_mut_slice().copy_from_slice(i8_as_bytes(kslab));
        let mut vb = sk::SyclSharedBuffer::<u8>::alloc(stream, vslab.len())?;
        vb.as_mut_slice().copy_from_slice(i8_as_bytes(vslab));
        let mut ksb = sk::SyclSharedBuffer::<f32>::alloc(stream, ksc.len())?;
        ksb.as_mut_slice().copy_from_slice(ksc);
        let mut vsb = sk::SyclSharedBuffer::<f32>::alloc(stream, vsc.len())?;
        vsb.as_mut_slice().copy_from_slice(vsc);
        let mut ob = sk::SyclSharedBuffer::<f32>::alloc(stream, out_len)?;
        ob.as_mut_slice().fill(f32::NAN);
        Ok((qb, kb, vb, ksb, vsb, ob))
    };

    if dir == "decode" {
        let kcache = fill_kv(&mut rng, AT_KV_LEN);
        let vcache = fill_kv(&mut rng, AT_KV_LEN);
        let q: Vec<f32> = (0..AT_HEADS * AT_HEAD_DIM)
            .map(|_| rng.f32_pm(0.6))
            .collect();
        let (kslab, ksc) =
            quantize_kv_q8_0(&kcache, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, AT_KV_LEN);
        let (vslab, vsc) =
            quantize_kv_q8_0(&vcache, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, AT_KV_LEN);
        let kdq = dequant_kv_q8_0(
            &kslab,
            &ksc,
            AT_KV_HEADS,
            AT_HEAD_DIM,
            AT_MAX_CTX,
            AT_KV_LEN,
        );
        let vdq = dequant_kv_q8_0(
            &vslab,
            &vsc,
            AT_KV_HEADS,
            AT_HEAD_DIM,
            AT_MAX_CTX,
            AT_KV_LEN,
        );
        let (qb, kb, vb, ksb, vsb, mut ob) =
            match run(&q, &kslab, &ksc, &vslab, &vsc, AT_HEADS * AT_HEAD_DIM) {
                Ok(t) => t,
                Err(_) => {
                    emit(name, "KERNEL_ERR", "usm-alloc-failed");
                    return;
                }
            };
        // F1: passthrough (0,0.0) + sliding-window (16,0.0) + Gemma2 softcap
        // (0,50.0) fold into the ONE attn:decode_q8_0 verdict; CPU reference
        // caps/windows the identical dequantized K/V.
        let cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
        let mut ok_all = true;
        let mut worst_cos = 1.0f64;
        let mut worst_rel = 0.0f64;
        let mut kernel_err: Option<String> = None;
        for (window, softcap) in cases {
            let mut cpu_out = vec![0f32; AT_HEADS * AT_HEAD_DIM];
            k::gqa_attention_one_step_capped_windowed(
                &q,
                &kdq,
                &vdq,
                &mut cpu_out,
                AT_HEADS,
                AT_KV_HEADS,
                AT_HEAD_DIM,
                AT_MAX_CTX,
                AT_KV_LEN,
                window as usize,
                softcap,
            );
            ob.as_mut_slice().fill(f32::NAN);
            // SAFETY: all USM buffers live on `stream`, sized to the geometry;
            // the kernel waits before returning.
            let res = unsafe {
                sk::flash_attn_decode_q8_0_usm_raw(
                    stream,
                    qb.as_ptr(),
                    kb.as_ptr(),
                    vb.as_ptr(),
                    ksb.as_ptr(),
                    vsb.as_ptr(),
                    ob.as_mut_ptr(),
                    AT_HEADS as u32,
                    AT_KV_HEADS as u32,
                    AT_HEAD_DIM as u32,
                    AT_MAX_CTX as u32,
                    AT_KV_LEN as u32,
                    window,
                    softcap,
                )
            };
            if let Err(e) = res {
                kernel_err = Some(format!("{e}"));
                break;
            }
            let (cos, max_rel) = compare(ob.as_slice(), &cpu_out);
            if !(cos > 0.999 && max_rel < 0.05) {
                ok_all = false;
            }
            if cos < worst_cos {
                worst_cos = cos;
            }
            if max_rel > worst_rel {
                worst_rel = max_rel;
            }
        }
        let ms = started.elapsed().as_millis();
        match kernel_err {
            Some(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
            None => {
                let verdict = if ok_all { "OK" } else { "MISCOMPUTE" };
                emit(
                    name,
                    verdict,
                    &format!(
                        "cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50) ms={ms}"
                    ),
                );
            }
        }
    } else if dir == "prefill" {
        let upto = AT_PREFILL_BASE + AT_PREFILL_NEW;
        let kcache = fill_kv(&mut rng, upto);
        let vcache = fill_kv(&mut rng, upto);
        let q: Vec<f32> = (0..AT_PREFILL_NEW * AT_HEADS * AT_HEAD_DIM)
            .map(|_| rng.f32_pm(0.6))
            .collect();
        let (kslab, ksc) = quantize_kv_q8_0(&kcache, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, upto);
        let (vslab, vsc) = quantize_kv_q8_0(&vcache, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, upto);
        let kdq = dequant_kv_q8_0(&kslab, &ksc, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, upto);
        let vdq = dequant_kv_q8_0(&vslab, &vsc, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, upto);
        let (qb, kb, vb, ksb, vsb, mut ob) = match run(&q, &kslab, &ksc, &vslab, &vsc, q.len()) {
            Ok(t) => t,
            Err(_) => {
                emit(name, "KERNEL_ERR", "usm-alloc-failed");
                return;
            }
        };
        // F1: passthrough + sliding-window + Gemma2 softcap into the ONE verdict.
        let cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
        let mut ok_all = true;
        let mut worst_cos = 1.0f64;
        let mut worst_rel = 0.0f64;
        let mut kernel_err: Option<String> = None;
        for (window, softcap) in cases {
            let mut cpu_out = vec![0f32; q.len()];
            k::gqa_attention_flash_prefill_capped_windowed(
                &q,
                &kdq,
                &vdq,
                &mut cpu_out,
                AT_HEADS,
                AT_KV_HEADS,
                AT_HEAD_DIM,
                AT_MAX_CTX,
                AT_PREFILL_BASE,
                AT_PREFILL_NEW,
                window as usize,
                softcap,
            );
            ob.as_mut_slice().fill(f32::NAN);
            // SAFETY: as the decode arm, q/out sized for AT_PREFILL_NEW queries.
            let res = unsafe {
                sk::flash_attn_prefill_q8_0_usm_raw(
                    stream,
                    qb.as_ptr(),
                    kb.as_ptr(),
                    vb.as_ptr(),
                    ksb.as_ptr(),
                    vsb.as_ptr(),
                    ob.as_mut_ptr(),
                    AT_HEADS as u32,
                    AT_KV_HEADS as u32,
                    AT_HEAD_DIM as u32,
                    AT_MAX_CTX as u32,
                    AT_PREFILL_BASE as u32,
                    AT_PREFILL_NEW as u32,
                    window,
                    softcap,
                )
            };
            if let Err(e) = res {
                kernel_err = Some(format!("{e}"));
                break;
            }
            let (cos, max_rel) = compare(ob.as_slice(), &cpu_out);
            if !(cos > 0.999 && max_rel < 0.05) {
                ok_all = false;
            }
            if cos < worst_cos {
                worst_cos = cos;
            }
            if max_rel > worst_rel {
                worst_rel = max_rel;
            }
        }
        let ms = started.elapsed().as_millis();
        match kernel_err {
            Some(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
            None => {
                let verdict = if ok_all { "OK" } else { "MISCOMPUTE" };
                emit(
                    name,
                    verdict,
                    &format!(
                        "cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50) ms={ms}"
                    ),
                );
            }
        }
    } else {
        emit(name, "SKIP", "unknown-direction");
    }
}

/// TQ (TurboQuant) KV FlashAttention probe. Like `probe_attn_q8_0` but the slab
/// is WHT-packed `bits`-per-element level codes (`turboquant`) and the kernel
/// takes a runtime `bits` arg. Graded same-quant (identical slab+scales
/// dequantized via the inverse WHT) at a representative `TQ_PROBE_BITS`.
fn probe_attn_tq(stream: &sk::SyclStream, name: &str, dir: &str, started: Instant) {
    let bits = TQ_PROBE_BITS;
    let mut rng = XorShift(0xA77E17);
    let fill_kv = |rng: &mut XorShift, upto: usize| -> Vec<f32> {
        let mut v = vec![0f32; AT_KV_HEADS * AT_MAX_CTX * AT_HEAD_DIM];
        for h in 0..AT_KV_HEADS {
            for t in 0..upto {
                for d in 0..AT_HEAD_DIM {
                    v[(h * AT_MAX_CTX + t) * AT_HEAD_DIM + d] = rng.f32_pm(0.6);
                }
            }
        }
        v
    };
    let run = |q: &[f32],
               kslab: &[u8],
               ksc: &[f32],
               vslab: &[u8],
               vsc: &[f32],
               out_len: usize|
     -> sk::Result<(
        sk::SyclSharedBuffer<f32>,
        sk::SyclSharedBuffer<u8>,
        sk::SyclSharedBuffer<u8>,
        sk::SyclSharedBuffer<f32>,
        sk::SyclSharedBuffer<f32>,
        sk::SyclSharedBuffer<f32>,
    )> {
        let mut qb = sk::SyclSharedBuffer::<f32>::alloc(stream, q.len())?;
        qb.as_mut_slice().copy_from_slice(q);
        let mut kb = sk::SyclSharedBuffer::<u8>::alloc(stream, kslab.len())?;
        kb.as_mut_slice().copy_from_slice(kslab);
        let mut vb = sk::SyclSharedBuffer::<u8>::alloc(stream, vslab.len())?;
        vb.as_mut_slice().copy_from_slice(vslab);
        let mut ksb = sk::SyclSharedBuffer::<f32>::alloc(stream, ksc.len())?;
        ksb.as_mut_slice().copy_from_slice(ksc);
        let mut vsb = sk::SyclSharedBuffer::<f32>::alloc(stream, vsc.len())?;
        vsb.as_mut_slice().copy_from_slice(vsc);
        let mut ob = sk::SyclSharedBuffer::<f32>::alloc(stream, out_len)?;
        ob.as_mut_slice().fill(f32::NAN);
        Ok((qb, kb, vb, ksb, vsb, ob))
    };

    if dir == "decode" {
        let kcache = fill_kv(&mut rng, AT_KV_LEN);
        let vcache = fill_kv(&mut rng, AT_KV_LEN);
        let q: Vec<f32> = (0..AT_HEADS * AT_HEAD_DIM)
            .map(|_| rng.f32_pm(0.6))
            .collect();
        let (kslab, ksc) = quantize_kv_tq(
            &kcache,
            bits,
            AT_KV_HEADS,
            AT_HEAD_DIM,
            AT_MAX_CTX,
            AT_KV_LEN,
        );
        let (vslab, vsc) = quantize_kv_tq(
            &vcache,
            bits,
            AT_KV_HEADS,
            AT_HEAD_DIM,
            AT_MAX_CTX,
            AT_KV_LEN,
        );
        let kdq = dequant_kv_tq(
            &kslab,
            &ksc,
            bits,
            AT_KV_HEADS,
            AT_HEAD_DIM,
            AT_MAX_CTX,
            AT_KV_LEN,
        );
        let vdq = dequant_kv_tq(
            &vslab,
            &vsc,
            bits,
            AT_KV_HEADS,
            AT_HEAD_DIM,
            AT_MAX_CTX,
            AT_KV_LEN,
        );
        let (qb, kb, vb, ksb, vsb, mut ob) =
            match run(&q, &kslab, &ksc, &vslab, &vsc, AT_HEADS * AT_HEAD_DIM) {
                Ok(t) => t,
                Err(_) => {
                    emit(name, "KERNEL_ERR", "usm-alloc-failed");
                    return;
                }
            };
        // F1: passthrough + sliding-window + Gemma2 softcap into the ONE verdict.
        let cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
        let mut ok_all = true;
        let mut worst_cos = 1.0f64;
        let mut worst_rel = 0.0f64;
        let mut kernel_err: Option<String> = None;
        for (window, softcap) in cases {
            let mut cpu_out = vec![0f32; AT_HEADS * AT_HEAD_DIM];
            k::gqa_attention_one_step_capped_windowed(
                &q,
                &kdq,
                &vdq,
                &mut cpu_out,
                AT_HEADS,
                AT_KV_HEADS,
                AT_HEAD_DIM,
                AT_MAX_CTX,
                AT_KV_LEN,
                window as usize,
                softcap,
            );
            ob.as_mut_slice().fill(f32::NAN);
            // SAFETY: all USM buffers live on `stream`, sized to the geometry;
            // the kernel waits before returning.
            let res = unsafe {
                sk::flash_attn_decode_tq_usm_raw(
                    stream,
                    qb.as_ptr(),
                    kb.as_ptr(),
                    vb.as_ptr(),
                    ksb.as_ptr(),
                    vsb.as_ptr(),
                    bits as u32,
                    ob.as_mut_ptr(),
                    AT_HEADS as u32,
                    AT_KV_HEADS as u32,
                    AT_HEAD_DIM as u32,
                    AT_MAX_CTX as u32,
                    AT_KV_LEN as u32,
                    window,
                    softcap,
                )
            };
            if let Err(e) = res {
                kernel_err = Some(format!("{e}"));
                break;
            }
            let (cos, max_rel) = compare(ob.as_slice(), &cpu_out);
            if !(cos > 0.999 && max_rel < 0.05) {
                ok_all = false;
            }
            if cos < worst_cos {
                worst_cos = cos;
            }
            if max_rel > worst_rel {
                worst_rel = max_rel;
            }
        }
        let ms = started.elapsed().as_millis();
        match kernel_err {
            Some(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
            None => {
                let verdict = if ok_all { "OK" } else { "MISCOMPUTE" };
                emit(name, verdict, &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50) ms={ms} bits={bits}"));
            }
        }
    } else if dir == "prefill" {
        let upto = AT_PREFILL_BASE + AT_PREFILL_NEW;
        let kcache = fill_kv(&mut rng, upto);
        let vcache = fill_kv(&mut rng, upto);
        let q: Vec<f32> = (0..AT_PREFILL_NEW * AT_HEADS * AT_HEAD_DIM)
            .map(|_| rng.f32_pm(0.6))
            .collect();
        let (kslab, ksc) =
            quantize_kv_tq(&kcache, bits, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, upto);
        let (vslab, vsc) =
            quantize_kv_tq(&vcache, bits, AT_KV_HEADS, AT_HEAD_DIM, AT_MAX_CTX, upto);
        let kdq = dequant_kv_tq(
            &kslab,
            &ksc,
            bits,
            AT_KV_HEADS,
            AT_HEAD_DIM,
            AT_MAX_CTX,
            upto,
        );
        let vdq = dequant_kv_tq(
            &vslab,
            &vsc,
            bits,
            AT_KV_HEADS,
            AT_HEAD_DIM,
            AT_MAX_CTX,
            upto,
        );
        let (qb, kb, vb, ksb, vsb, mut ob) = match run(&q, &kslab, &ksc, &vslab, &vsc, q.len()) {
            Ok(t) => t,
            Err(_) => {
                emit(name, "KERNEL_ERR", "usm-alloc-failed");
                return;
            }
        };
        // F1: passthrough + sliding-window + Gemma2 softcap into the ONE verdict.
        let cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
        let mut ok_all = true;
        let mut worst_cos = 1.0f64;
        let mut worst_rel = 0.0f64;
        let mut kernel_err: Option<String> = None;
        for (window, softcap) in cases {
            let mut cpu_out = vec![0f32; q.len()];
            k::gqa_attention_flash_prefill_capped_windowed(
                &q,
                &kdq,
                &vdq,
                &mut cpu_out,
                AT_HEADS,
                AT_KV_HEADS,
                AT_HEAD_DIM,
                AT_MAX_CTX,
                AT_PREFILL_BASE,
                AT_PREFILL_NEW,
                window as usize,
                softcap,
            );
            ob.as_mut_slice().fill(f32::NAN);
            // SAFETY: as the decode arm, q/out sized for AT_PREFILL_NEW queries.
            let res = unsafe {
                sk::flash_attn_prefill_tq_usm_raw(
                    stream,
                    qb.as_ptr(),
                    kb.as_ptr(),
                    vb.as_ptr(),
                    ksb.as_ptr(),
                    vsb.as_ptr(),
                    bits as u32,
                    ob.as_mut_ptr(),
                    AT_HEADS as u32,
                    AT_KV_HEADS as u32,
                    AT_HEAD_DIM as u32,
                    AT_MAX_CTX as u32,
                    AT_PREFILL_BASE as u32,
                    AT_PREFILL_NEW as u32,
                    window,
                    softcap,
                )
            };
            if let Err(e) = res {
                kernel_err = Some(format!("{e}"));
                break;
            }
            let (cos, max_rel) = compare(ob.as_slice(), &cpu_out);
            if !(cos > 0.999 && max_rel < 0.05) {
                ok_all = false;
            }
            if cos < worst_cos {
                worst_cos = cos;
            }
            if max_rel > worst_rel {
                worst_rel = max_rel;
            }
        }
        let ms = started.elapsed().as_millis();
        match kernel_err {
            Some(e) => emit(name, "KERNEL_ERR", &format!("{e} ms={ms}")),
            None => {
                let verdict = if ok_all { "OK" } else { "MISCOMPUTE" };
                emit(name, verdict, &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50) ms={ms} bits={bits}"));
            }
        }
    } else {
        emit(name, "SKIP", "unknown-direction");
    }
}

// ---------------------------------------------------------------
// Parent: spawn one child per probe, classify, print the matrix.
// ---------------------------------------------------------------

const PROBE_TIMEOUT: Duration = Duration::from_secs(90);

/// Drive every SYCL parity probe (one isolated subprocess each) and return a row
/// `(name, verdict, detail)` per probe, printing the per-probe matrix as it goes.
/// `verdict` is the probe's status string: `OK` / `MISCOMPUTE` / `KERNEL_ERR` /
/// `SKIP` / `SLOW` (from the child's `PARITY` line) or `CRASH` / `HANG` (the
/// parent's classification of a dead/timed-out child). Shared by [`run_parent`]
/// (prints the summary) and [`collect_sycl_verdicts`] (P5a: banks the verdicts).
fn run_parent_rows() -> anyhow::Result<Vec<(String, String, String)>> {
    let exe = std::env::current_exe()?;
    let names = probe_names();
    // Fast path: no SYCL device visible at all (a CUDA-only or CPU-only box).
    // Every probe would just spawn a child that fails `create_stream(0)` and
    // emits `SKIP no-sycl-device` — N subprocess spawns + N near-identical SKIP
    // lines of pure noise. Short-circuit: synthesize the SKIP rows (banked as
    // `None` capability-absent, identical to the per-probe result) and print ONE
    // line. (`collect_xmx_verdict` / `collect_sampler_gpu_verdict` already
    // short-circuit silently the same way.)
    let backend = sk::current_backend_name(0);
    if backend.is_none() {
        println!(
            "SYCL kernel parity: no SYCL device visible — skipping all {} SYCL \
             probes (capability-absent; banked as unset).",
            names.len()
        );
        return Ok(names
            .into_iter()
            .map(|n| (n, "SKIP".to_string(), "no-sycl-device".to_string()))
            .collect());
    }
    println!(
        "SYCL kernel parity harness — {} probes, one subprocess each \
         (a probe that crashes or hangs the device only takes its child down)",
        names.len()
    );
    println!("SYCL backend: {}", backend.unwrap());
    println!();
    let mut rows: Vec<(String, String, String)> = Vec::new();
    for name in &names {
        let mut child = std::process::Command::new(&exe)
            .args(["doctor", "--sycl-parity-probe", name])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()?;
        let started = Instant::now();
        let status = loop {
            match child.try_wait()? {
                Some(s) => break Some(s),
                None if started.elapsed() > PROBE_TIMEOUT => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                None => std::thread::sleep(Duration::from_millis(200)),
            }
        };
        let mut out = String::new();
        if let Some(mut so) = child.stdout.take() {
            use std::io::Read as _;
            let _ = so.read_to_string(&mut out);
        }
        let parsed = out
            .lines()
            .rev()
            .find_map(|l| l.strip_prefix(&format!("PARITY {name} ")))
            .map(|rest| {
                let (verdict, detail) = rest.split_once(' ').unwrap_or((rest, ""));
                (verdict.to_string(), detail.to_string())
            });
        let (verdict, detail) = match (status, parsed) {
            (Some(s), Some((v, d))) if s.success() => (v, d),
            (Some(s), _) => (
                "CRASH".to_string(),
                format!("child exit {:?} (device lost / abort)", s.code()),
            ),
            (None, _) => (
                "HANG".to_string(),
                format!("killed after {}s", PROBE_TIMEOUT.as_secs()),
            ),
        };
        println!("  {name:<24} {verdict:<11} {detail}");
        rows.push((name.clone(), verdict, detail));
    }
    Ok(rows)
}

pub fn run_parent() -> anyhow::Result<()> {
    let rows = run_parent_rows()?;
    let mut counts: std::collections::BTreeMap<&'static str, usize> = Default::default();
    for (_, verdict, _) in &rows {
        let key: &'static str = match verdict.as_str() {
            "OK" => "OK",
            "MISCOMPUTE" => "MISCOMPUTE",
            "KERNEL_ERR" => "KERNEL_ERR",
            "SLOW" => "SLOW",
            "CRASH" => "CRASH",
            "HANG" => "HANG",
            _ => "SKIP",
        };
        *counts.entry(key).or_default() += 1;
    }
    println!();
    let summary: Vec<String> = counts.iter().map(|(k, v)| format!("{k}={v}")).collect();
    println!("summary: {}", summary.join("  "));
    let bad: Vec<&(String, String, String)> = rows
        .iter()
        .filter(|(_, v, _)| matches!(v.as_str(), "MISCOMPUTE" | "CRASH" | "HANG"))
        .collect();
    if !bad.is_empty() {
        println!(
            "\n{} kernel(s) are NOT safe on this backend (MISCOMPUTE = wrong \
             numbers returned as Ok; CRASH/HANG = device loss). Keep GPU \
             dispatch gated off for these.",
            bad.len()
        );
    } else if counts.get("OK").copied().unwrap_or(0) > 0 {
        println!("\nall exercised kernels match their CPU references on this backend.");
    }
    Ok(())
}

/// P5a — bank the SYCL parity verdicts into the tuner cache. Runs the full probe
/// matrix ([`run_parent_rows`]) and maps each row's status to an auto-enable
/// verdict: `SKIP` ⇒ `None` (capability absent; leave unset so the gate's own
/// capability check decides), `CRASH` / `HANG` ⇒ `Some(false)` (device loss ⇒
/// fail-closed; `probe_status_to_verdict` leaves those `None`, so they are forced
/// here), everything else through [`probe_status_to_verdict`] (`OK` ⇒
/// `Some(true)`; `MISCOMPUTE` / `KERNEL_ERR` / `SLOW` ⇒ `Some(false)`). This is
/// what finally banks the SYCL `fused:*` / `matvec:*` / `matvecb:*` / `attn:*`
/// verdicts — previously the SYCL harness printed them but
/// nothing persisted them. `xmx:gemm` is intentionally skipped: it is banked by
/// the dedicated in-process [`collect_xmx_verdict`], so excluding it here keeps a
/// single source of truth for that key.
pub fn collect_sycl_verdicts() -> anyhow::Result<Vec<(String, Option<bool>)>> {
    let rows = run_parent_rows()?;
    Ok(rows
        .into_iter()
        // `xmx:gemm` is banked by the dedicated in-process `collect_xmx_verdict`.
        // `encoder:iq1_s` (F17) is a quantize-time GPU-encoder parity diagnostic
        // that no forward dispatch gate reads, so it banks no verdict either.
        .filter(|(name, _, _)| name != "xmx:gemm" && name != "encoder:iq1_s")
        .map(|(name, status, _detail)| {
            let v = match status.as_str() {
                "CRASH" | "HANG" => Some(false),
                other => probe_status_to_verdict(other),
            };
            (name, v)
        })
        .collect())
}

// ===============================================================
// CUDA parity (`rustllama doctor --cuda-parity`)
// ===============================================================
//
// The NVIDIA analogue of the SYCL harness above: run each native CUDA
// kernel against its CPU reference on identical inputs and report a
// per-kernel verdict. Run in-process — the simple element-wise/attention
// kernels here don't carry the SYCL harness's device-loss risk (which
// forced its subprocess-per-probe design), and the target is real
// NVIDIA hardware where a launch failure surfaces cleanly through the
// error latch (`ck::consume_error_count`) rather than a TDR.
//
// Reuses the quant-byte synthesis + CPU matvec references from the SYCL
// harness; the forward-pass kernels get small inline references that
// mirror the ported kernel math (see cuda/rsl_cuda.cu).

/// Upload an f32 slice into a fresh device buffer (bytes reinterpret).
fn cu_upload_f32<'s>(stream: &'s ck::CudaStream, data: &[f32]) -> Option<ck::CudaDeviceBuffer<'s>> {
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    ck::CudaDeviceBuffer::from_host(stream, bytes)
}

/// Upload an i32 slice into a fresh device buffer (bytes reinterpret).
fn cu_upload_i32<'s>(stream: &'s ck::CudaStream, data: &[i32]) -> Option<ck::CudaDeviceBuffer<'s>> {
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    ck::CudaDeviceBuffer::from_host(stream, bytes)
}

/// Download `n` f32 from a device buffer.
fn cu_download_f32(buf: &ck::CudaDeviceBuffer<'_>, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    let bytes: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
    let _ = buf.copy_to_host(bytes);
    out
}

/// Upload an f32 slice to an MLX device buffer (the Metal analogue of
/// [`cu_upload_f32`]). `None` on alloc/copy failure.
fn mk_upload_f32<'s>(stream: &'s mk::MlxStream, data: &[f32]) -> Option<mk::MlxDeviceBuffer<'s>> {
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    mk::MlxDeviceBuffer::from_host(stream, bytes)
}

/// Upload an i32 slice into a fresh MLX device buffer (bytes reinterpret).
fn mk_upload_i32<'s>(stream: &'s mk::MlxStream, data: &[i32]) -> Option<mk::MlxDeviceBuffer<'s>> {
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    mk::MlxDeviceBuffer::from_host(stream, bytes)
}

/// Download `n` f32 from an MLX device buffer.
fn mk_download_f32(buf: &mk::MlxDeviceBuffer<'_>, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    let bytes: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
    let _ = buf.copy_to_host(bytes);
    out
}

/// The separate decode matvec (`out = W·x`) of a generic-family format or Q4_K.
///
/// # Safety
/// As [`ck::launch_packed_matvec`]: `w` a live (m, k) device matrix of `kind`, `x` k f32,
/// `out` m f32, all on `stream`'s device.
unsafe fn gen_sep_matvec(
    stream: &ck::CudaStream,
    kind: ck::CudaPackedKind,
    w: *const std::ffi::c_void,
    x: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), ck::CudaError> {
    unsafe { ck::launch_packed_matvec(stream, kind, w, x, out, m, k) }
}

/// One format of the `matvec:gen_w8a8:<fmt>` probe → (verdict, detail). Sets the backend's
/// generic W8A8 mask as it goes; the caller restores it.
///
/// (1) With the format's bit set, at K = 2560, 4096 and 9728 (Q3_K: both thread layouts):
/// the separate matvecs graded vs the FAIR reference — x round-tripped through int8 per 128,
/// then the CPU f32 matvec (the integer dot is exact; only rounding ties and f32 order
/// differ) — the fused one-format group and `out += W·x` bit-identical to them, and the
/// mixed q/k + Q4_K v group bit-identical to its separate launches. (2) A Qwen3-4B layer's
/// decode shapes of these
/// models — q/k + a Q4_K v (one mixed launch), gate/up (fused), o (K 4096) and down (K 9728,
/// accumulating) — timed queued, W8 vs f32, interleaved, min of 3: OK only where the sum is
/// at least 3% faster and no shape more than 2% slower, else SLOW. The int8-only formats
/// (IQ3_XXS / IQ2_* / IQ1_*) have no f32 body: off, their fused and accumulating launches
/// decline and the dispatch runs the row-dot kernel a matrix at a time — what "f32" times.
fn gen_w8a8_probe(stream: &ck::CudaStream, dt: &str, fmt_bit: u32) -> (&'static str, String) {
    use std::ffi::c_void;
    let kind = match dt {
        "q3_k" => ck::CudaPackedKind::Q3_K,
        "iq3_s" => ck::CudaPackedKind::Iq3_S,
        "iq3_xxs" => ck::CudaPackedKind::Iq3_Xxs,
        "iq2_xxs" => ck::CudaPackedKind::Iq2_Xxs,
        "iq2_xs" => ck::CudaPackedKind::Iq2_Xs,
        "iq2_s" => ck::CudaPackedKind::Iq2_S,
        "iq1_s" => ck::CudaPackedKind::Iq1_S,
        "iq1_m" => ck::CudaPackedKind::Iq1_M,
        "nvfp4g" => ck::CudaPackedKind::Nvfp4Ggml,
        _ => ck::CudaPackedKind::Q2_K,
    };
    let Some(fmt) = ck::gen_mmvq_fmt(kind) else {
        return ("SKIP", "no generic MMVQ format".into());
    };
    let layout = if dt == "nvfp4g" {
        &NVFP4G_LAYOUT
    } else {
        LAYOUTS.iter().find(|l| l.name == dt).expect("layout")
    };
    let q4k = LAYOUTS.iter().find(|l| l.name == "q4_k").expect("layout");
    let w8 = |on: bool| ck::set_gen_w8a8_mask(if on { 1 << fmt_bit } else { 0 });

    // ---- (1) correctness, W8 on ----
    w8(true);
    let mut worst = (1f64, 0f64);
    for &fk in &[2560usize, 4096, 9728] {
        const SHAPES: [usize; 3] = [193, 64, 96];
        const VM: usize = 97;
        let total: usize = SHAPES.iter().sum();
        let x = gen_x(fk, 6161);
        let xr = int8_act_roundtrip_by(&x, 128);
        let mut ws = Vec::new();
        let mut cpu_all = Vec::new();
        for (si, &m) in SHAPES.iter().enumerate() {
            let w = gen_quant_bytes(layout, m, fk, 0xA8A8 ^ (si as u32 * 7919));
            let mut r = vec![0f32; m];
            cpu_matvec_for(dt)(&w, &xr, &mut r, m, fk);
            cpu_all.extend_from_slice(&r);
            ws.push(w);
        }
        if !cpu_all.iter().all(|v| v.is_finite()) {
            return ("SKIP", format!("nonfinite reference @{fk}"));
        }
        let wv = gen_quant_bytes(q4k, VM, fk, 0xA8A9);
        let base = gen_x(SHAPES[0], 6162);
        let bufs: Option<Vec<_>> = ws
            .iter()
            .map(|w| ck::CudaDeviceBuffer::from_host(stream, w))
            .collect();
        let (Some(bufs), Some(vb), Some(xb), Some(mut fo), Some(mut so), Some(mut ab)) = (
            bufs,
            ck::CudaDeviceBuffer::from_host(stream, &wv),
            cu_upload_f32(stream, &x),
            ck::CudaDeviceBuffer::alloc(stream, (total + VM) * 4),
            ck::CudaDeviceBuffer::alloc(stream, (total + VM) * 4),
            cu_upload_f32(stream, &base),
        ) else {
            return ("KERNEL_ERR", "device-alloc-failed".into());
        };
        let (Some(mut mo), Some(mut vo)) = (
            ck::CudaDeviceBuffer::alloc(stream, (SHAPES[0] + SHAPES[1] + VM) * 4),
            ck::CudaDeviceBuffer::alloc(stream, VM * 4),
        ) else {
            return ("KERNEL_ERR", "device-alloc-failed".into());
        };
        let xp = xb.as_ptr() as *const f32;
        let fp = fo.as_mut_ptr() as *mut f32;
        let sp = so.as_mut_ptr() as *mut f32;
        let mp = mo.as_mut_ptr() as *mut f32;
        let w0 = bufs[0].as_ptr();
        let w1 = bufs[1].as_ptr();
        // SAFETY: every weight buffer is (m, fk) of its kind; fo / so hold total + VM f32s,
        // ab SHAPES[0], mo SHAPES[0] + SHAPES[1] + VM, vo VM; all live on `stream`. The
        // launches write disjoint row ranges.
        let res = unsafe {
            let mut mats = Vec::new();
            let mut off = 0usize;
            let mut r: Result<(), ck::CudaError> = Ok(());
            for (si, &m) in SHAPES.iter().enumerate() {
                let wp = bufs[si].as_ptr();
                mats.push((wp, fp.add(off), m));
                if r.is_ok() {
                    r = gen_sep_matvec(stream, kind, wp, xp, sp.add(off), m, fk);
                }
                off += m;
            }
            r.and_then(|()| {
                gen_sep_matvec(
                    stream,
                    ck::CudaPackedKind::Q4_K,
                    vb.as_ptr(),
                    xp,
                    vo.as_mut_ptr() as *mut f32,
                    VM,
                    fk,
                )
            })
            .and_then(|()| {
                let f = ck::matvec_gen_multi_f32(stream, fmt, &mats, xp, fk)?;
                let a = ck::matvec_gen_accum_f32(
                    stream,
                    fmt,
                    w0,
                    xp,
                    ab.as_mut_ptr() as *mut f32,
                    SHAPES[0],
                    fk,
                )?;
                let mixed: [(ck::CudaPackedKind, *const c_void, *mut f32, usize); 3] = [
                    (kind, w0, mp, SHAPES[0]),
                    (kind, w1, mp.add(SHAPES[0]), SHAPES[1]),
                    (
                        ck::CudaPackedKind::Q4_K,
                        vb.as_ptr(),
                        mp.add(SHAPES[0] + SHAPES[1]),
                        VM,
                    ),
                ];
                let x3 = ck::matvec_gen_mixed_multi_f32(stream, &mixed, xp, fk)?;
                Ok((f, a, x3))
            })
        };
        let (fused_on, accum_on, mixed_on) = match res {
            Err(e) => return ("KERNEL_ERR", format!("{e} @{fk}")),
            Ok(t) => t,
        };
        if !fused_on || !accum_on {
            return (
                "SKIP",
                format!("fusion off / not applicable @{fk} (RUSTLLAMA_MMVQ_FUSE=0)"),
            );
        }
        let sep = cu_download_f32(&so, total);
        let fused = cu_download_f32(&fo, total);
        let acc = cu_download_f32(&ab, SHAPES[0]);
        let ndiff = fused
            .iter()
            .zip(&sep)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let adiff = acc
            .iter()
            .zip(base.iter().zip(&sep))
            .filter(|(a, (b, s))| a.to_bits() != (*b + *s).to_bits())
            .count();
        let mdiff = if mixed_on {
            let mixed = cu_download_f32(&mo, SHAPES[0] + SHAPES[1] + VM);
            let vsep = cu_download_f32(&vo, VM);
            mixed
                .iter()
                .zip(sep[..SHAPES[0] + SHAPES[1]].iter().chain(vsep.iter()))
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
        } else {
            0
        };
        if ndiff != 0 || adiff != 0 || mdiff != 0 {
            return (
                "MISCOMPUTE",
                format!(
                    "@{fk}: {ndiff}/{total} fused, {adiff}/{} accum, {mdiff} mixed rows differ \
                     from the separate matvecs",
                    SHAPES[0]
                ),
            );
        }
        let (cos, max_rel) = compare(&sep, &cpu_all);
        if !(cos > 0.999 && max_rel < 0.05) {
            return (
                "MISCOMPUTE",
                format!("@{fk} vs the per-128 W8A8 reference: cos={cos:.6} max_rel={max_rel:.4}"),
            );
        }
        worst = (worst.0.min(cos), worst.1.max(max_rel));
    }
    // Type-40 NVFP4 has no raw-block GEMM: its batched (prefill) matvec runs the same body a
    // token a grid row (rsl_gen_try_batched). 5 tokens of a 193 x 2560 matrix, each graded
    // against its own per-128 W8A8 reference.
    if dt == "nvfp4g" {
        const BM: usize = 193;
        const BK: usize = 2560;
        const BN: usize = 5;
        let w = gen_quant_bytes(layout, BM, BK, 0xB40B);
        let xs: Vec<f32> = (0..BN).flat_map(|t| gen_x(BK, 0xB410 + t as u32)).collect();
        let mut cpu = vec![0f32; BN * BM];
        for t in 0..BN {
            let xr = int8_act_roundtrip_by(&xs[t * BK..(t + 1) * BK], 128);
            cpu_matvec_for(dt)(&w, &xr, &mut cpu[t * BM..(t + 1) * BM], BM, BK);
        }
        let (Some(wb), Some(xb), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(stream, &w),
            cu_upload_f32(stream, &xs),
            ck::CudaDeviceBuffer::alloc(stream, BN * BM * 4),
        ) else {
            return ("KERNEL_ERR", "device-alloc-failed (batched)".into());
        };
        // SAFETY: wb holds (BM, BK) type-40 bytes, xb BN x BK f32s, ob BN x BM f32s.
        let r = unsafe {
            ck::launch_packed_matvec_batched(
                stream,
                kind,
                wb.as_ptr(),
                xb.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                BM,
                BK,
                BN,
            )
        };
        if let Err(e) = r {
            return ("KERNEL_ERR", format!("batched: {e}"));
        }
        let gpu = cu_download_f32(&ob, BN * BM);
        let (cos, max_rel) = compare(&gpu, &cpu);
        if !(cos > 0.999 && max_rel < 0.05) {
            return (
                "MISCOMPUTE",
                format!("batched x{BN} vs the per-128 W8A8 reference: cos={cos:.6} max_rel={max_rel:.4}"),
            );
        }
        worst = (worst.0.min(cos), worst.1.max(max_rel));
    }

    // ---- (2) perf: a Qwen3-4B layer's decode shapes, W8 vs f32 ----
    const D: usize = 2560;
    const ITERS: usize = 200;
    let up = |l: &QuantLayout, m: usize, k: usize, seed: u32| {
        ck::CudaDeviceBuffer::from_host(stream, &gen_quant_bytes(l, m, k, seed))
    };
    let (Some(wq), Some(wk), Some(wv), Some(wg), Some(wu), Some(wo), Some(wd)) = (
        up(layout, 4096, D, 0x5101),
        up(layout, 1024, D, 0x5102),
        up(q4k, 1024, D, 0x5103),
        up(layout, 9728, D, 0x5104),
        up(layout, 9728, D, 0x5105),
        up(layout, D, 4096, 0x5106),
        up(layout, D, 9728, 0x5107),
    ) else {
        return ("SLOW", "perf-shape device alloc failed".into());
    };
    let (Some(xd), Some(xo), Some(xf), Some(mut ob)) = (
        cu_upload_f32(stream, &gen_x(D, 0x5111)),
        cu_upload_f32(stream, &gen_x(4096, 0x5112)),
        cu_upload_f32(stream, &gen_x(9728, 0x5113)),
        ck::CudaDeviceBuffer::alloc(stream, 2 * 9728 * 4),
    ) else {
        return ("SLOW", "perf-shape device alloc failed".into());
    };
    let op = ob.as_mut_ptr() as *mut f32;
    let (xdp, xop, xfp) = (
        xd.as_ptr() as *const f32,
        xo.as_ptr() as *const f32,
        xf.as_ptr() as *const f32,
    );
    // Shape i's launch; where its fused / accumulating form declines (nothing launched), the
    // separate matvecs the dispatch then runs.
    // SAFETY (each call): the buffers above are live on `stream`, sized for the shape; `ob`
    // holds 2 x 9728 f32, enough for every shape's rows.
    let launch = |i: usize| -> Result<bool, ck::CudaError> {
        unsafe {
            let done = match i {
                0 => ck::matvec_gen_mixed_multi_f32(
                    stream,
                    &[
                        (kind, wq.as_ptr(), op, 4096),
                        (kind, wk.as_ptr(), op.add(4096), 1024),
                        (ck::CudaPackedKind::Q4_K, wv.as_ptr(), op.add(5120), 1024),
                    ],
                    xdp,
                    D,
                ),
                1 => ck::matvec_gen_multi_f32(
                    stream,
                    fmt,
                    &[(wg.as_ptr(), op, 9728), (wu.as_ptr(), op.add(9728), 9728)],
                    xdp,
                    D,
                ),
                2 => gen_sep_matvec(stream, kind, wo.as_ptr(), xop, op, D, 4096).map(|()| true),
                _ => ck::matvec_gen_accum_f32(stream, fmt, wd.as_ptr(), xfp, op, D, 9728),
            }?;
            if !done {
                match i {
                    0 => {
                        gen_sep_matvec(stream, kind, wq.as_ptr(), xdp, op, 4096, D)?;
                        gen_sep_matvec(stream, kind, wk.as_ptr(), xdp, op.add(4096), 1024, D)?;
                        gen_sep_matvec(
                            stream,
                            ck::CudaPackedKind::Q4_K,
                            wv.as_ptr(),
                            xdp,
                            op.add(5120),
                            1024,
                            D,
                        )?;
                    }
                    1 => {
                        gen_sep_matvec(stream, kind, wg.as_ptr(), xdp, op, 9728, D)?;
                        gen_sep_matvec(stream, kind, wu.as_ptr(), xdp, op.add(9728), 9728, D)?;
                    }
                    _ => gen_sep_matvec(stream, kind, wd.as_ptr(), xfp, op, D, 9728)?,
                }
            }
            Ok(true)
        }
    };
    const LABELS: [&str; 4] = ["qkv", "gate/up", "o", "down"];
    let mut best = [[f64::INFINITY; 2]; 4];
    for (i, (b, label)) in best.iter_mut().zip(LABELS).enumerate() {
        w8(false);
        match launch(i) {
            Err(e) => return ("KERNEL_ERR", format!("{label} perf launch: {e}")),
            Ok(false) => continue,
            Ok(true) => {}
        }
        for _round in 0..3 {
            for (mode, on) in [(0usize, false), (1, true)] {
                w8(on);
                let t = ck::time_queued(stream, ITERS, || {
                    let _ = launch(i);
                });
                match t {
                    Some(t) => b[mode] = b[mode].min(t * 1e6 / ITERS as f64),
                    None => return ("KERNEL_ERR", format!("{label} perf sync failed")),
                }
            }
        }
    }
    let (mut sf, mut sw) = (0f64, 0f64);
    let mut worse = false;
    let mut detail = format!(
        "vs per-128 ref cos>={:.6} max_rel<={:.4}; us f32/w8:",
        worst.0, worst.1
    );
    for (&[f, w], label) in best.iter().zip(LABELS) {
        if !f.is_finite() {
            continue;
        }
        sf += f;
        sw += w;
        worse |= w > f * 1.02;
        detail.push_str(&format!(" {label} {f:.1}/{w:.1}"));
    }
    detail.push_str(&format!(" sum {sf:.1}/{sw:.1}"));
    if sf > 0.0 && sw <= sf * 0.97 && !worse {
        ("OK", detail)
    } else {
        ("SLOW", detail)
    }
}

fn cu_emit(name: &str, verdict: &str, detail: &str) {
    probe_rec_push(name, verdict);
    println!("  {name:<24} {verdict:<11} {detail}");
}

/// Verdict from a cos / max_rel pair, appending to the running counts.
fn cu_grade(
    name: &str,
    gpu: &[f32],
    cpu: &[f32],
    cos_min: f64,
    rel_max: f64,
    counts: &mut std::collections::BTreeMap<&'static str, usize>,
) {
    let (cos, max_rel) = compare(gpu, cpu);
    let ok = cos > cos_min && max_rel < rel_max;
    let key: &'static str = if ok { "OK" } else { "MISCOMPUTE" };
    *counts.entry(key).or_default() += 1;
    cu_emit(name, key, &format!("cos={cos:.6} max_rel={max_rel:.4}"));
}

/// Grade a Blackwell / MX tensor-core GEMM output (`out[n*M + m]`, col-major in
/// M) with the numpy-`allclose` abs-floor instead of `compare()`'s bare
/// `max_rel`. A lossy W4A4 / W8A8 TC GEMM has near-zero reference elements where
/// `|g-c| / (|c| + 1e-3)` false-trips (cos high, but one ref≈0 element reads
/// rel≈1) — the SAME artifact the whole-layer graph grade avoids, and exactly
/// what flagged `mxfp8_tc` / `mxfp6_tc` (cos=0.986) as MISCOMPUTE on real sm_120.
/// `abs_tol` scales to 2% of the output peak so a GROSS layout bug (a real
/// scale/fragment TV-layout error) still fails while quant noise on a near-zero
/// element passes; `rel_tol` stays loose to absorb the residual rounding between
/// the kernel's and the reference's (now matched, W4A4/W8A8/W6A6 — see
/// `fair_tc_activation`) per-block activation quant.
///
/// Also LOCALIZES the worst element → (output row m, token col n): for a scale /
/// fragment TV-layout bug this shows WHICH rows are wrong (e.g. only rows 8..15
/// ⇒ the FP4 row-pair-order coin-flip the header flags SPARK-VALIDATE), turning
/// a blind kernel fix into a one-pass on-device localization.
fn cu_tc_grade(
    name: &str,
    gpu: &[f32],
    cpu: &[f32],
    m: usize,
    counts: &mut std::collections::BTreeMap<&'static str, usize>,
) {
    let max_abs_cpu = cpu.iter().fold(0f64, |a, &c| a.max((c as f64).abs()));
    let abs_tol = (0.02 * max_abs_cpu).max(5e-3);
    const TC_REL_TOL: f64 = 0.60;
    let (cos, within, worst_abs, tol_frac) = allclose_grade(gpu, cpu, abs_tol, TC_REL_TOL);
    let key: &'static str = if cos > 0.85 && within {
        "OK"
    } else {
        "MISCOMPUTE"
    };
    *counts.entry(key).or_default() += 1;
    // Worst gate-tripping element (largest tol-fraction), mapped back to the
    // (row, col) of the N×M output so clustered-row failures are legible.
    let mut wi = 0usize;
    let mut wfrac = 0f64;
    for i in 0..gpu.len().min(cpu.len()) {
        let allowed = abs_tol + TC_REL_TOL * (cpu[i] as f64).abs();
        let frac = (gpu[i] as f64 - cpu[i] as f64).abs() / allowed;
        if frac > wfrac {
            wfrac = frac;
            wi = i;
        }
    }
    let (wn, wm) = if m > 0 { (wi / m, wi % m) } else { (0, 0) };
    // On a MISCOMPUTE, break the failures down so ONE pod run localizes the
    // TV-layout bug instead of a blind coin-flip. The m16n8 tile produces rows
    // in two halves — [tile*16 .. +8) and [tile*16+8 .. +16) (the `g` and `g+8`
    // fragment rows). A per-block-scale / compressed-A layout bug that drops
    // rowA1 shows up as failures CLUSTERED in the hi half (`hi8 >> lo8`) → the
    // row-pair fix; a wrong scale-byte order or column map spreads across both;
    // a metadata/fragment-wide bug fails ~every row (`bad_rows ≈ M`).
    let mut detail = format!(
        "cos={cos:.6} worst_abs={worst_abs:.4} tol_frac={tol_frac:.3} abs_tol={abs_tol:.4} \
         fail@row{wm}/col{wn} ref={:.4} gpu={:.4}",
        cpu.get(wi).copied().unwrap_or(0.0),
        gpu.get(wi).copied().unwrap_or(0.0)
    );
    if key == "MISCOMPUTE" && m > 0 {
        let (mut lo8, mut hi8) = (0usize, 0usize);
        let mut row_bad = vec![false; m];
        for i in 0..gpu.len().min(cpu.len()) {
            let allowed = abs_tol + TC_REL_TOL * (cpu[i] as f64).abs();
            if (gpu[i] as f64 - cpu[i] as f64).abs() > allowed {
                let mrow = i % m; // out[n*M + m] ⇒ row = i mod M
                if mrow % 16 < 8 {
                    lo8 += 1;
                } else {
                    hi8 += 1;
                }
                row_bad[mrow] = true;
            }
        }
        let bad_rows = row_bad.iter().filter(|&&b| b).count();
        detail.push_str(&format!(
            " | fails lo8={lo8} hi8={hi8} bad_rows={bad_rows}/{m}"
        ));
    }
    cu_emit(name, key, &detail);
}

/// Blackwell FP4 tensor-core GEMM parity probe. Builds N f32 activation rows,
/// computes the batched CPU reference `out[n*M + m]` via the scalar FP4 matvec
/// (`cpu_row` is the per-row W×x kernel), runs the TC GEMM, and grades with a
/// loose W4A4-vs-W4A16 gate. `w` is the packed FP4 weight (M×K).
/// Which Blackwell TC GEMM a probe exercises.
#[derive(Clone, Copy)]
enum TcGemm {
    Nvfp4,
    Nvfp4Tma,
    Mxfp4,
    Mxfp8,
    Mxfp6,
    /// Hopper sm_90a FP8 `wgmma` GEMM (MXFP8 W8A8) — same weight/ref as
    /// `Mxfp8`, but dispatches the Hopper `wgmma` kernel (non-TMA).
    Fp8Wgmma,
}

/// Round-trip `x` (N×K row-major) through the SAME per-block activation
/// quantization the Blackwell/MX TC kernels apply on the fly, so the CPU
/// reference is a FAIR W4A4 / W8A8 / W6A6 comparand instead of W4A16 (full-
/// precision activations). Grading a lossy-activation kernel against a full-
/// precision reference conflated the format's inherent activation loss (NVFP4
/// E2M1 is 1-bit-mantissa → cos≈0.5 even for a CORRECT kernel; E4M3/E3M2 trip
/// the abs-floor on large elements → mxfp8/mxfp6 cos≈0.986) with a kernel bug —
/// the same unfairness the Q8_0/Q4_K W8A8 probes already avoid with an int8
/// activation round-trip. The TC kernels' codecs are ports of these CPU codecs
/// (per rsl_blackwell.cuh) with the same block size + scale convention, so the
/// round-trip reproduces the kernel's effective activations.
fn fair_tc_activation(which: TcGemm, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    match which {
        TcGemm::Nvfp4 | TcGemm::Nvfp4Tma => {
            let mut pk = [0u8; 9]; // NVFP4: per-16, 8 code + 1 E4M3 scale
            for base in (0..x.len()).step_by(16) {
                k::nvfp4::quantize_block(&x[base..base + 16], &mut pk);
                k::nvfp4::dequantize_block(&pk, &mut out[base..base + 16]);
            }
        }
        TcGemm::Mxfp4 => {
            let mut pk = [0u8; 17]; // MXFP4: per-32, 16 code + 1 E8M0 scale
            for base in (0..x.len()).step_by(32) {
                k::mxfp_kv::quantize_block_mxfp4(&x[base..base + 32], &mut pk);
                k::mxfp_kv::dequantize_row_mxfp4(&pk, &mut out[base..base + 32]);
            }
        }
        TcGemm::Mxfp8 | TcGemm::Fp8Wgmma => {
            let mut pk = [0u8; 33]; // MXFP8: per-32, 32 E4M3 + 1 E8M0 scale
            for base in (0..x.len()).step_by(32) {
                k::mxfp_kv::quantize_block_mxfp8(&x[base..base + 32], &mut pk);
                k::mxfp_kv::dequantize_row_mxfp8(&pk, &mut out[base..base + 32]);
            }
        }
        TcGemm::Mxfp6 => {
            let mut pk = [0u8; 25]; // MXFP6: per-32, 24 code bytes + 1 E8M0 scale
            for base in (0..x.len()).step_by(32) {
                k::mxfp_kv::quantize_block_mxfp6(&x[base..base + 32], &mut pk);
                k::mxfp_kv::dequantize_row_mxfp6(&pk, &mut out[base..base + 32]);
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cu_tc_gemm_probe(
    stream: &ck::CudaStream,
    name: &str,
    which: TcGemm,
    w: &[u8],
    cpu_row: fn(&[u8], &[f32], &mut [f32], usize, usize),
    m: usize,
    k: usize,
    n: usize,
    counts: &mut std::collections::BTreeMap<&'static str, usize>,
) {
    let x = gen_x(n * k, 123);
    // FAIR reference: feed `cpu_row` the activations round-tripped through the
    // kernel's own per-block quant (W4A4 / W8A8 / W6A6), NOT raw f32 (W4A16) —
    // otherwise the format's activation loss reads as a kernel MISCOMPUTE. The
    // GEMM still gets the raw `x` (it quantizes internally).
    let x_ref = fair_tc_activation(which, &x);
    // Batched reference: out[n*M + m] = row_n · W[m] (col-major in M, as the
    // GEMM writes it).
    let mut cpu = vec![0f32; n * m];
    for ni in 0..n {
        let mut row = vec![0f32; m];
        cpu_row(w, &x_ref[ni * k..(ni + 1) * k], &mut row, m, k);
        cpu[ni * m..(ni + 1) * m].copy_from_slice(&row);
    }
    let (Some(wb), Some(xb), Some(mut ob)) = (
        ck::CudaDeviceBuffer::from_host(stream, w),
        cu_upload_f32(stream, &x),
        ck::CudaDeviceBuffer::alloc(stream, n * m * 4),
    ) else {
        cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
        *counts.entry("KERNEL_ERR").or_default() += 1;
        return;
    };
    let wp = wb.as_ptr();
    let xp = xb.as_ptr() as *const f32;
    let op = ob.as_mut_ptr() as *mut f32;
    // SAFETY: wb (M×K packed blocks), xb (N·K f32), ob (N·M f32) are live device
    // buffers on `stream`; the wrappers synchronize before returning.
    let res = unsafe {
        match which {
            TcGemm::Nvfp4 => {
                ck::gemm_fp4_tc_f32(ck::CudaFp4TcKind::Nvfp4, stream, wp, xp, op, m, n, k)
            }
            TcGemm::Nvfp4Tma => ck::gemm_nvfp4_tc_tma_f32(stream, wp, xp, op, m, n, k),
            TcGemm::Mxfp4 => {
                ck::gemm_fp4_tc_f32(ck::CudaFp4TcKind::Mxfp4, stream, wp, xp, op, m, n, k)
            }
            TcGemm::Mxfp8 => ck::gemm_mxfp8_tc_f32(stream, wp, xp, op, m, n, k),
            TcGemm::Mxfp6 => ck::gemm_mxfp6_tc_f32(stream, wp, xp, op, m, n, k),
            TcGemm::Fp8Wgmma => ck::gemm_mxfp8_wgmma_f32(stream, wp, xp, op, m, n, k, false),
        }
    };
    match res {
        Err(e) => {
            cu_emit(name, "KERNEL_ERR", &format!("{e}"));
            *counts.entry("KERNEL_ERR").or_default() += 1;
        }
        Ok(()) => {
            let gpu = cu_download_f32(&ob, n * m);
            // Opt-in element-by-element dump of the REAL (random-data) output vs the
            // fair reference, so the error STRUCTURE is visible (ratio≈-1 ⇒ sign
            // flip; ≈const ⇒ scale; wild ⇒ K-routing/data). The controlled probes
            // all pass on positive uniform data, so this looks at what random signed
            // data actually does.
            if std::env::var("RUSTLLAMA_FP4_LAYOUT_PROBE").is_ok() {
                fp4_dump_tile(name, &gpu, &cpu, m, n);
            }
            cu_tc_grade(name, &gpu, &cpu, m, counts);
        }
    }
}

/// Print the first elements of a TC-GEMM output next to the fair reference, with
/// the gpu/cpu ratio — the quickest read of an error's STRUCTURE (sign flip vs
/// scale vs permutation vs noise) when the controlled layout probes all pass.
fn fp4_dump_tile(name: &str, gpu: &[f32], cpu: &[f32], m: usize, _n: usize) {
    let lim = gpu.len().min(cpu.len()).min(24);
    println!("  [fp4-tile] {name}: first {lim} out elems (idx r,c | cpu gpu ratio)");
    for i in 0..lim {
        let (r, c) = (i % m, i / m);
        let ratio = if cpu[i].abs() > 1e-5 {
            format!("{:+.3}", gpu[i] / cpu[i])
        } else {
            "  n/a".to_string()
        };
        println!(
            "    [{i:3}] r{r:<2} c{c:<2} cpu={:+.5} gpu={:+.5} ratio={ratio}",
            cpu[i], gpu[i]
        );
    }
}

/// On-device diagnostic (env `RUSTLLAMA_FP4_LAYOUT_PROBE=1`): pin the NVFP4
/// `scale_vec::4X` scale-byte → K-microblock order that Colfax/PTX leave
/// undocumented (the prime suspect for nvfp4/mxfp4 cos≈0.49 while the 1-byte
/// `scale_vec::1X` mxfp8/mxfp6 are nearly right). Controlled input, M=16 N=8
/// K=64 (one `m16n8k64` atom = 4 per-16 microblocks):
///   - weight microblock `b` of every row = 2^b (quantize_block([2^b;16]) →
///     codes all encode 6.0, block-scale 2^b/6, so the dequantized element = 2^b);
///   - activations = 6.0 in exactly ONE K-microblock `t` per run, 0 elsewhere
///     (so the kernel's per-16 activation scale = 1.0 for every block).
/// Then out[m,n] = Σ over block t's 16 elems of 2^applied · 6.0 = 96·2^applied,
/// where `applied` is the scale byte the kernel actually used for block t. The
/// four single-block runs read back the byte→block map: correct is
/// out_t = 96·2^t; any permutation IS the layout bug (fix = reorder the `sfa`
/// byte packing in rsl_bw_gemm_nvfp4_kernel). Pure controlled input + readback —
/// no kernel change, so it can't perturb the real path.
fn fp4_scale_byte_probe(stream: &ck::CudaStream) {
    let (m, n, kd) = (16usize, 8usize, 64usize);
    let blocks = kd / 16; // 4 per-16 microblocks in the atom
                          // Controlled weight: row-major [m][blocks][9]; block b = quantize_block([2^b;16]).
    let mut w = vec![0u8; m * blocks * 9];
    for r in 0..m {
        for b in 0..blocks {
            let v = (1u32 << b) as f32; // 1, 2, 4, 8
            let blk = vec![v; 16];
            let off = (r * blocks + b) * 9;
            k::nvfp4::quantize_block(&blk, &mut w[off..off + 9]);
        }
    }
    let Some(wb) = ck::CudaDeviceBuffer::from_host(stream, &w) else {
        cu_emit("fp4:scale_byte_probe", "KERNEL_ERR", "w-alloc-failed");
        return;
    };
    let mut applied = [-1i32; 4];
    let mut raw = [0f32; 4];
    for t in 0..blocks {
        let mut x = vec![0f32; n * kd]; // zero everywhere; 6.0 only in microblock t
        for ni in 0..n {
            for j in 0..16 {
                x[ni * kd + t * 16 + j] = 6.0;
            }
        }
        let (Some(xb), Some(mut ob)) = (
            cu_upload_f32(stream, &x),
            ck::CudaDeviceBuffer::alloc(stream, n * m * 4),
        ) else {
            cu_emit("fp4:scale_byte_probe", "KERNEL_ERR", "xo-alloc-failed");
            return;
        };
        // SAFETY: wb (M×K nvfp4), xb (N·K f32), ob (N·M f32) are live on `stream`.
        let res = unsafe {
            ck::gemm_fp4_tc_f32(
                ck::CudaFp4TcKind::Nvfp4,
                stream,
                wb.as_ptr(),
                xb.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                m,
                n,
                kd,
            )
        };
        if let Err(e) = res {
            cu_emit(
                "fp4:scale_byte_probe",
                "KERNEL_ERR",
                &format!("run t={t}: {e}"),
            );
            return;
        }
        let out = cu_download_f32(&ob, n * m);
        raw[t] = out[0]; // out[n=0, m=0]
                         // out_t = 96 · 2^applied → applied = round(log2(out_t / 96)).
        let a = ((out[0] as f64 / 96.0).max(1e-9)).log2().round() as i32;
        applied[t] = a;
    }
    let correct = (0..blocks).all(|t| applied[t] == t as i32);
    let detail = format!(
        "byte applied to K-microblock[0,1,2,3] = {applied:?} (correct=[0,1,2,3]); \
         raw out[0]={raw:?} (expect [96,192,384,768]) — {}",
        if correct {
            "ORDER OK (scale layout fine; bug is elsewhere)"
        } else {
            "ORDER WRONG → reorder the sfa byte packing to this permutation"
        }
    );
    cu_emit(
        "fp4:scale_byte_probe",
        if correct { "OK" } else { "MISCOMPUTE" },
        &detail,
    );
}

/// On-device diagnostic (same env gate): pin the NVFP4 output-fragment ROW (M)
/// and COLUMN (N) assignment — the suspect for cos≈0.49 with ALL rows bad, which
/// is the signature of a row-pair swap (output rows g ↔ g+8 mislabeled → half the
/// rows land wrong → cos ~0.5). The scale probe missed it (uniform-across-rows
/// weights). Controlled input, M=16 N=8 K=64:
///   ROW test: weight row r = (r+1) everywhere (per-16-block uniform → dequant
///     r+1), activation = 6.0 everywhere → out[row r] = 64·(r+1)·6 = 384·(r+1).
///     out[*,0] reads which weight-row landed at each output row.
///   COL test: weight = 1.0, activation col c = (c+1) everywhere → out[*,col c]
///     = 64·(c+1). out[0,*] reads the column assignment.
/// Identity maps = fragment layout correct; a permutation IS the bug.
fn fp4_rowcol_probe(stream: &ck::CudaStream) {
    let (m, n, kd) = (16usize, 8usize, 64usize);
    let blocks = kd / 16;
    let run = |w: &[u8], x: &[f32]| -> Option<Vec<f32>> {
        let (wb, xb, mut ob) = (
            ck::CudaDeviceBuffer::from_host(stream, w)?,
            cu_upload_f32(stream, x)?,
            ck::CudaDeviceBuffer::alloc(stream, n * m * 4)?,
        );
        // SAFETY: wb (M×K nvfp4), xb (N·K f32), ob (N·M f32) live on `stream`.
        let r = unsafe {
            ck::gemm_fp4_tc_f32(
                ck::CudaFp4TcKind::Nvfp4,
                stream,
                wb.as_ptr(),
                xb.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                m,
                n,
                kd,
            )
        };
        r.ok().map(|()| cu_download_f32(&ob, n * m))
    };
    // ROW test.
    let mut wrow = vec![0u8; m * blocks * 9];
    for r in 0..m {
        for b in 0..blocks {
            let off = (r * blocks + b) * 9;
            k::nvfp4::quantize_block(&vec![(r + 1) as f32; 16], &mut wrow[off..off + 9]);
        }
    }
    let Some(orow) = run(&wrow, &vec![6.0f32; n * kd]) else {
        cu_emit("fp4:rowcol_probe", "KERNEL_ERR", "row-run-failed");
        return;
    };
    // out[*,0] = indices 0..m. applied weight-row at output-row p = out/384 - 1.
    let row_raw: Vec<f32> = (0..m).map(|p| orow[p]).collect();
    let row_map: Vec<i32> = row_raw
        .iter()
        .map(|&v| ((v as f64 / 384.0).round() as i32) - 1)
        .collect();
    // COL test.
    let mut wone = vec![0u8; m * blocks * 9];
    for r in 0..m {
        for b in 0..blocks {
            let off = (r * blocks + b) * 9;
            k::nvfp4::quantize_block(&vec![1.0f32; 16], &mut wone[off..off + 9]);
        }
    }
    let mut xcol = vec![0f32; n * kd];
    for c in 0..n {
        for v in xcol[c * kd..(c + 1) * kd].iter_mut() {
            *v = (c + 1) as f32;
        }
    }
    let Some(ocol) = run(&wone, &xcol) else {
        cu_emit("fp4:rowcol_probe", "KERNEL_ERR", "col-run-failed");
        return;
    };
    // out[0,c] = index c*M. applied activation-col at output-col c = out/64 - 1.
    let col_raw: Vec<f32> = (0..n).map(|c| ocol[c * m]).collect();
    let col_map: Vec<i32> = col_raw
        .iter()
        .map(|&v| ((v as f64 / 64.0).round() as i32) - 1)
        .collect();
    let row_ok = (0..m).all(|p| row_map[p] == p as i32);
    let col_ok = (0..n).all(|c| col_map[c] == c as i32);
    let detail = format!(
        "ROW out-row→weight-row = {row_map:?} (ident=ok; raw={row_raw:?}); \
         COL out-col→act-col = {col_map:?} (ident=ok; raw={col_raw:?}) — {}",
        match (row_ok, col_ok) {
            (true, true) => "BOTH OK (row/col fragment layout fine; bug is in K routing)",
            (false, true) => "ROW PERMUTED → fix the d[]→row map (likely g↔g+8)",
            (true, false) => "COL PERMUTED → fix the d[]→col map",
            (false, false) => "ROW+COL PERMUTED",
        }
    );
    cu_emit(
        "fp4:rowcol_probe",
        if row_ok && col_ok { "OK" } else { "MISCOMPUTE" },
        &detail,
    );
}

/// On-device diagnostic (same env gate): pin the within-microblock A↔B K-element
/// pairing — the last unconfirmed suspect for cos≈0.49 (scale, row/col and the A
/// data layout are all confirmed correct, but every other probe used
/// within-block-UNIFORM data, so element-level K pairing was never exercised).
/// Weight row 0, microblock 0 (K0-15) = a distinct recoverable ramp (max 6 →
/// block scale 1 → dequant = the values); all other weight 0. Sweep an activation
/// delta at K=j (j=0..15, value 6.0, else 0): out[0,0] = W[0, A-element the HW
/// paired with B-position j] · 6. So out/6 identifies that A-element; the map
/// B-j → A-index should be identity. A permutation IS the bug and names the fix
/// (reorder the B-fragment K fill in rsl_bw_gemm_nvfp4_kernel).
fn fp4_kpair_probe(stream: &ck::CudaStream) {
    let (m, n, kd) = (16usize, 8usize, 64usize);
    let blocks = kd / 16;
    // 16 recoverable weight values (positions 0..13 distinct; 14,15 reuse 0.5/1.0).
    let wvals: [f32; 16] = [
        6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.25, 0.75,
    ];
    let mut w = vec![0u8; m * blocks * 9];
    k::nvfp4::quantize_block(&wvals, &mut w[0..9]); // row 0, microblock 0; rest stays 0
    let Some(wb) = ck::CudaDeviceBuffer::from_host(stream, &w) else {
        cu_emit("fp4:kpair_probe", "KERNEL_ERR", "w-alloc");
        return;
    };
    let mut paired = [0f32; 16];
    for j in 0..16usize {
        let mut x = vec![0f32; n * kd];
        for ni in 0..n {
            x[ni * kd + j] = 6.0; // delta at K=j
        }
        let (Some(xb), Some(mut ob)) = (
            cu_upload_f32(stream, &x),
            ck::CudaDeviceBuffer::alloc(stream, n * m * 4),
        ) else {
            cu_emit("fp4:kpair_probe", "KERNEL_ERR", "xo-alloc");
            return;
        };
        // SAFETY: live device buffers on `stream`.
        let res = unsafe {
            ck::gemm_fp4_tc_f32(
                ck::CudaFp4TcKind::Nvfp4,
                stream,
                wb.as_ptr(),
                xb.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                m,
                n,
                kd,
            )
        };
        if let Err(e) = res {
            cu_emit("fp4:kpair_probe", "KERNEL_ERR", &format!("j={j}: {e}"));
            return;
        }
        paired[j] = cu_download_f32(&ob, n * m)[0] / 6.0; // = W[0, HW-paired A-index]
    }
    // Recover the A-index each B-position paired with (nearest wvals entry).
    let a_idx: Vec<i32> = paired
        .iter()
        .map(|&v| {
            wvals
                .iter()
                .position(|&w| (w - v).abs() < 0.2)
                .map(|p| p as i32)
                .unwrap_or(-1)
        })
        .collect();
    let identity = (0..14).all(|j| a_idx[j] == j as i32); // positions 0..13 are unambiguous
    let detail = format!(
        "B-pos→A-idx = {a_idx:?} (identity=ok); paired(out/6)={paired:?} — {}",
        if identity {
            "WITHIN-BLOCK OK (pairing fine)"
        } else {
            "PERMUTED → reorder the B-fragment K fill to match"
        }
    );
    cu_emit(
        "fp4:kpair_probe",
        if identity { "OK" } else { "MISCOMPUTE" },
        &detail,
    );
}

/// On-device diagnostic (same env gate): localize the nvfp4 bug to one atom vs
/// across atoms. Every other probe used K=64 (ONE m16n8k64 atom) and passed, but
/// the real failing probe is K=128 (TWO atoms). Run random data at K=64 and
/// K=128 and report cos vs the fair reference:
///   K64 ~1.0 but K128 ~0.5  ⇒ the SECOND-atom / multi-atom accumulation path;
///   both ~0.5               ⇒ within atom 0 (microblocks 1-3, since mb0 is
///                             confirmed correct by the K-pair probe).
fn fp4_atom_probe(stream: &ck::CudaStream) {
    let (m, n) = (16usize, 8usize);
    for &kd in &[64usize, 128usize] {
        let wsrc = gen_x(m * kd, 77);
        let mut w = vec![0u8; m * (kd / 16) * 9];
        k::nvfp4::quantize_matrix(m, kd, &wsrc, &mut w);
        let x = gen_x(n * kd, 123);
        let x_ref = fair_tc_activation(TcGemm::Nvfp4, &x);
        let mut cpu = vec![0f32; n * m];
        for ni in 0..n {
            let mut row = vec![0f32; m];
            k::nvfp4::matvec_nvfp4_w_f32_a(&w, &x_ref[ni * kd..(ni + 1) * kd], &mut row, m, kd);
            cpu[ni * m..(ni + 1) * m].copy_from_slice(&row);
        }
        let (Some(wb), Some(xb), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(stream, &w),
            cu_upload_f32(stream, &x),
            ck::CudaDeviceBuffer::alloc(stream, n * m * 4),
        ) else {
            cu_emit("fp4:atom_probe", "KERNEL_ERR", "alloc");
            return;
        };
        // SAFETY: live device buffers on `stream`.
        let res = unsafe {
            ck::gemm_fp4_tc_f32(
                ck::CudaFp4TcKind::Nvfp4,
                stream,
                wb.as_ptr(),
                xb.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                m,
                n,
                kd,
            )
        };
        if let Err(e) = res {
            cu_emit("fp4:atom_probe", "KERNEL_ERR", &format!("K{kd}: {e}"));
            return;
        }
        let gpu = cu_download_f32(&ob, n * m);
        let (mut dot, mut ng, mut nc) = (0f64, 0f64, 0f64);
        for i in 0..n * m {
            dot += gpu[i] as f64 * cpu[i] as f64;
            ng += (gpu[i] as f64).powi(2);
            nc += (cpu[i] as f64).powi(2);
        }
        let cos = if ng > 0.0 && nc > 0.0 {
            dot / (ng.sqrt() * nc.sqrt())
        } else {
            0.0
        };
        cu_emit(
            &format!("fp4:atom_probe:K{kd}"),
            if cos > 0.99 { "OK" } else { "MISCOMPUTE" },
            &format!("cos={cos:.4} ({} atom(s))", kd / 64),
        );
    }
}

/// On-device diagnostic (same env gate): FULL atom-0 K sweep (all 64 K) to pin
/// the exact within-atom mispairing (mb0 OK, mb1-3 broken per fp4_atom_probe).
/// Weight row 0, microblock b = CODEBOOK[p]·2^b (block max 6·2^b at p=7 → block
/// scale exactly 2^b; all powers/codebook values are E4M3/E2M1-exact → no
/// rounding fuzz). Sweep an activation delta at K=j (value 6.0): out[0,0] =
/// W[0, A-element the HW paired with B-j]·6. Recover that element's K-index from
/// its (sign, |CODEBOOK|, 2^b-scale) signature → the map B-j → A-K for all 64.
/// Identity = correct; the permutation names the B-fragment K-fill fix.
fn fp4_atom0_sweep(stream: &ck::CudaStream) {
    let (m, n, kd) = (16usize, 8usize, 64usize);
    let blocks = kd / 16; // 4
    const CB: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let wval = |k: usize| -> f32 { CB[k % 16] * ((1u32 << (k / 16)) as f32) };
    let mut w = vec![0u8; m * blocks * 9];
    for b in 0..blocks {
        let vals: Vec<f32> = (0..16).map(|p| CB[p] * ((1u32 << b) as f32)).collect();
        let off = b * 9; // row 0, block b
        k::nvfp4::quantize_block(&vals, &mut w[off..off + 9]);
    }
    let Some(wb) = ck::CudaDeviceBuffer::from_host(stream, &w) else {
        cu_emit("fp4:atom0_sweep", "KERNEL_ERR", "w-alloc");
        return;
    };
    // Recover a K-index from a measured W value (nearest wval over all 64).
    let recover = |v: f32| -> i32 {
        let mut best = -1i32;
        let mut bd = f32::MAX;
        for k in 0..kd {
            let d = (wval(k) - v).abs();
            if d < bd {
                bd = d;
                best = k as i32;
            }
        }
        if bd < 0.05 {
            best
        } else {
            -1
        }
    };
    let mut map = vec![-1i32; kd];
    for j in 0..kd {
        let mut x = vec![0f32; n * kd];
        for ni in 0..n {
            x[ni * kd + j] = 6.0;
        }
        let (Some(xb), Some(mut ob)) = (
            cu_upload_f32(stream, &x),
            ck::CudaDeviceBuffer::alloc(stream, n * m * 4),
        ) else {
            cu_emit("fp4:atom0_sweep", "KERNEL_ERR", "xo-alloc");
            return;
        };
        // SAFETY: live device buffers on `stream`.
        let res = unsafe {
            ck::gemm_fp4_tc_f32(
                ck::CudaFp4TcKind::Nvfp4,
                stream,
                wb.as_ptr(),
                xb.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                m,
                n,
                kd,
            )
        };
        if let Err(e) = res {
            cu_emit("fp4:atom0_sweep", "KERNEL_ERR", &format!("j={j}: {e}"));
            return;
        }
        map[j] = recover(cu_download_f32(&ob, n * m)[0] / 6.0);
    }
    let ident = (0..kd).all(|j| map[j] == j as i32);
    cu_emit(
        "fp4:atom0_sweep",
        if ident { "OK" } else { "MISCOMPUTE" },
        &format!(
            "B-K → A-K (64): {map:?} — {}",
            if ident { "identity" } else { "PERMUTED" }
        ),
    );
}

/// On-device diagnostic (same env gate): MXFP4 scale_vec::2X scale-byte → 32-block
/// mapping (the suspect for mxfp4's 0.968 residual after the A-swap fix; mxfp4
/// packs its 2 E8M0 scale bytes at register bytes 0,1 but 2X may want 0,2 on the
/// per-16 byte grid). Weight 32-block b = 6·8^b (block0 scale 1, block1 scale 8 —
/// both E8M0-exact and well separated), activation delta swept over K: out[0,0] =
/// W[0, paired]·6 = 36·8^(block of paired). So out=36 ⇒ scale-1 (block0) applied,
/// out=288 ⇒ scale-8 (block1). For K0-31 expect 36, K32-63 expect 288; anything
/// else reveals the 2X byte misplacement (e.g. block1 reading a zero byte ⇒ 0/36).
fn fp4_mxfp4_scale_probe(stream: &ck::CudaStream) {
    let (m, n, kd) = (16usize, 8usize, 64usize);
    let blk = 32usize;
    let nblk = kd / blk; // 2
    let bytes = 17; // MXFP4_BLOCK_BYTES
    let mut w = vec![0u8; m * nblk * bytes];
    for r in 0..m {
        for b in 0..nblk {
            let v = 6.0f32 * (8f32).powi(b as i32); // block0=6 (scale1), block1=48 (scale8)
            let off = (r * nblk + b) * bytes;
            k::mxfp_kv::quantize_block_mxfp4(&vec![v; 32], &mut w[off..off + bytes]);
        }
    }
    let Some(wb) = ck::CudaDeviceBuffer::from_host(stream, &w) else {
        cu_emit("fp4:mxfp4_scale", "KERNEL_ERR", "w-alloc");
        return;
    };
    let mut got = Vec::new();
    for &j in &[0usize, 16, 31, 32, 48, 63] {
        let mut x = vec![0f32; n * kd];
        for ni in 0..n {
            x[ni * kd + j] = 6.0;
        }
        let (Some(xb), Some(mut ob)) = (
            cu_upload_f32(stream, &x),
            ck::CudaDeviceBuffer::alloc(stream, n * m * 4),
        ) else {
            cu_emit("fp4:mxfp4_scale", "KERNEL_ERR", "xo-alloc");
            return;
        };
        // SAFETY: live device buffers on `stream`.
        let res = unsafe {
            ck::gemm_fp4_tc_f32(
                ck::CudaFp4TcKind::Mxfp4,
                stream,
                wb.as_ptr(),
                xb.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                m,
                n,
                kd,
            )
        };
        if let Err(e) = res {
            cu_emit("fp4:mxfp4_scale", "KERNEL_ERR", &format!("j={j}: {e}"));
            return;
        }
        got.push((j, cu_download_f32(&ob, n * m)[0]));
    }
    // Expect out=36 for K<32, out=288 for K>=32.
    let ok = got
        .iter()
        .all(|&(j, v)| (v - if j < 32 { 36.0 } else { 288.0 }).abs() < 1.0);
    cu_emit(
        "fp4:mxfp4_scale",
        if ok { "OK" } else { "MISCOMPUTE" },
        &format!("(K,out) = {got:?} (expect 36 for K<32, 288 for K>=32)"),
    );
}

/// On-device diagnostic (same env gate): sp24 output-row assignment. The 2:4
/// kernel's compressed-A uses the same [rowG,rowG,rowG+8,rowG+8] register
/// structure that was WRONG for dense nvfp4 — so a row scramble is a prime
/// component of its cos 0.117. Weight row r = [big_r,big_r,0,0] per 4-group
/// (big_r=(r+1)*0.5, prunes deterministically to 2*big_r; the two zeros drop),
/// activation uniform 1.0: out[row r] = 16 groups * 2 * big_r * 1 = 32*big_r =
/// 16*(r+1). out[*,0] reads which weight-row landed at each output row; identity
/// = rows OK (then the residual is metadata/K-pairing), a permutation = the
/// compressed-A register-row order (same class as the nvfp4 a1<->a2 fix).
fn fp4_sp24_row_probe(stream: &ck::CudaStream) {
    let (m, n, kd) = (16usize, 8usize, 64usize);
    // Dense E4M3 weight, row-major. Row r group = [big,big,0,0], big=(r+1)*0.5.
    let mut w = vec![0u8; m * kd];
    for r in 0..m {
        let big = (r + 1) as f32 * 0.5;
        for g in 0..(kd / 4) {
            let base = r * kd + g * 4;
            w[base] = k::nvfp4::f32_to_e4m3(big);
            w[base + 1] = k::nvfp4::f32_to_e4m3(big);
            // base+2, base+3 stay 0 (E4M3 +0) → pruned.
        }
    }
    let x = vec![1.0f32; n * kd];
    let (Some(wb), Some(xb), Some(mut ob)) = (
        ck::CudaDeviceBuffer::from_host(stream, &w),
        cu_upload_f32(stream, &x),
        ck::CudaDeviceBuffer::alloc(stream, n * m * 4),
    ) else {
        cu_emit("fp4:sp24_row", "KERNEL_ERR", "alloc");
        return;
    };
    // SAFETY: live device buffers on `stream`.
    let res = unsafe {
        ck::gemm_fp8_sp24_f32(
            stream,
            wb.as_ptr() as *const std::ffi::c_void,
            xb.as_ptr() as *const f32,
            ob.as_mut_ptr() as *mut f32,
            m,
            n,
            kd,
        )
    };
    if let Err(e) = res {
        cu_emit("fp4:sp24_row", "KERNEL_ERR", &format!("{e}"));
        return;
    }
    let out = cu_download_f32(&ob, n * m);
    let raw: Vec<f32> = (0..m).map(|p| out[p]).collect(); // out[*,0]
    let row_map: Vec<i32> = raw
        .iter()
        .map(|&v| ((v / 16.0).round() as i32) - 1)
        .collect();
    let ok = (0..m).all(|p| row_map[p] == p as i32);
    cu_emit(
        "fp4:sp24_row",
        if ok { "OK" } else { "MISCOMPUTE" },
        &format!("out-row→weight-row = {row_map:?} (ident=ok; raw={raw:?})"),
    );
}

/// On-device diagnostic (same env gate): map sp24's compressed-A thread→row
/// layout by lighting ONE weight row at a time. The all-rows probe showed
/// out[g]=weight-row(g+4) + the high half duplicating the low half — ambiguous.
/// Here, for each weight row R, set ONLY row R nonzero ([6,6,0,0]/group → prunes
/// to 2·6), activation uniform 1.0, and record which OUTPUT rows light up
/// (out≈32·6=192). That gives the exact weight-row R → output-row(s) map with no
/// cross-row ambiguity → the compressed-A register-row fix.
fn fp4_sp24_rowmap_probe(stream: &ck::CudaStream) {
    let (m, n, kd) = (16usize, 8usize, 64usize);
    let mut lines = String::new();
    for rr in 0..m {
        let mut w = vec![0u8; m * kd];
        for g in 0..(kd / 4) {
            let base = rr * kd + g * 4;
            w[base] = k::nvfp4::f32_to_e4m3(6.0);
            w[base + 1] = k::nvfp4::f32_to_e4m3(6.0);
        }
        let x = vec![1.0f32; n * kd];
        let (Some(wb), Some(xb), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(stream, &w),
            cu_upload_f32(stream, &x),
            ck::CudaDeviceBuffer::alloc(stream, n * m * 4),
        ) else {
            cu_emit("fp4:sp24_rowmap", "KERNEL_ERR", "alloc");
            return;
        };
        // SAFETY: live device buffers on `stream`.
        let res = unsafe {
            ck::gemm_fp8_sp24_f32(
                stream,
                wb.as_ptr() as *const std::ffi::c_void,
                xb.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                m,
                n,
                kd,
            )
        };
        if let Err(e) = res {
            cu_emit("fp4:sp24_rowmap", "KERNEL_ERR", &format!("R={rr}: {e}"));
            return;
        }
        let out = cu_download_f32(&ob, n * m);
        // Which output rows (col 0) lit up (|out|>1)?
        let lit: Vec<usize> = (0..m).filter(|&p| out[p].abs() > 1.0).collect();
        lines.push_str(&format!("wR{rr}->outrows{lit:?} "));
    }
    cu_emit("fp4:sp24_rowmap", "INFO", &lines);
}

/// E4M3 byte -> f32 (reuse the CPU kernel's decoder).
fn ck_e4m3(b: u8) -> f32 {
    k::nvfp4::e4m3_to_f32(b)
}

/// 2:4 magnitude-pruned DENSE reference: out[n*M+m] = sum over each 4-group of
/// K of the 2 largest-|.| E4M3 weights dotted with x. Mirrors the sparse
/// kernel's prune + compute (minus the kernel's activation E4M3 round-trip), so
/// the probe isolates the mma.sp fragment/metadata layout. `w` row-major E4M3.
fn sp24_ref(w: &[u8], x: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n * m];
    for ni in 0..n {
        for mi in 0..m {
            let mut acc = 0f32;
            let mut kk = 0;
            while kk < k {
                let mags = [
                    ck_e4m3(w[mi * k + kk]).abs(),
                    ck_e4m3(w[mi * k + kk + 1]).abs(),
                    ck_e4m3(w[mi * k + kk + 2]).abs(),
                    ck_e4m3(w[mi * k + kk + 3]).abs(),
                ];
                let mut i0 = 0;
                for t in 1..4 {
                    if mags[t] > mags[i0] {
                        i0 = t;
                    }
                }
                let mut i1 = usize::MAX;
                for t in 0..4 {
                    if t != i0 && (i1 == usize::MAX || mags[t] > mags[i1]) {
                        i1 = t;
                    }
                }
                acc += ck_e4m3(w[mi * k + kk + i0]) * x[ni * k + kk + i0];
                acc += ck_e4m3(w[mi * k + kk + i1]) * x[ni * k + kk + i1];
                kk += 4;
            }
            out[ni * m + mi] = acc;
        }
    }
    out
}

// ---- CPU references for the forward-pass kernels ----

fn ref_rope(qk: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, inv_freq: &[f32]) {
    ref_rope_layout(qk, n_heads, head_dim, pos, inv_freq, false);
}

/// [`ref_rope`] with the pair layout chosen: half-split (j, j + half), or INTERLEAVED
/// (2j, 2j + 1) — a llama-family GGUF's q / k rows as stored.
fn ref_rope_layout(
    qk: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: &[f32],
    il: bool,
) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for j in 0..half {
            let angle = pos as f32 * inv_freq[j];
            let (si, c) = angle.sin_cos();
            let (lo, hi) = if il {
                (base + 2 * j, base + 2 * j + 1)
            } else {
                (base + j, base + j + half)
            };
            let x0 = qk[lo];
            let x1 = qk[hi];
            qk[lo] = x0 * c - x1 * si;
            qk[hi] = x0 * si + x1 * c;
        }
    }
}

fn ref_silu_mul(x: &[f32], y: &[f32]) -> Vec<f32> {
    x.iter()
        .zip(y)
        .map(|(&xv, &yv)| (xv / (1.0 + (-xv).exp())) * yv)
        .collect()
}

// Retained as the simple (window=0, softcap=0) flash-decode reference twin of
// `ref_flash_prefill`. The quant-KV CUDA/MLX probes now grade against the
// `_capped_windowed` reference (so they exercise SWA + soft-cap), so this twin
// has no live caller at the moment — kept for symmetry + ad-hoc reference use.
#[allow(dead_code)]
fn ref_flash_decode(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len: usize,
) -> Vec<f32> {
    let n_gqa = n_heads / n_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0f32; n_heads * head_dim];
    for hh in 0..n_heads {
        let kv_h = hh / n_gqa;
        let qb = hh * head_dim;
        let ob = hh * head_dim;
        let (mut m, mut l) = (f32::NEG_INFINITY, 0.0f32);
        for t in 0..kv_len {
            let koff = (kv_h * max_ctx + t) * head_dim;
            let mut sdot = 0.0f32;
            for i in 0..head_dim {
                sdot += q[qb + i] * kc[koff + i];
            }
            sdot *= scale;
            let m_new = m.max(sdot);
            let rescale = if m.is_finite() {
                (m - m_new).exp()
            } else {
                0.0
            };
            let p = (sdot - m_new).exp();
            l = l * rescale + p;
            for i in 0..head_dim {
                out[ob + i] = out[ob + i] * rescale + p * vc[koff + i];
            }
            m = m_new;
        }
        let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
        for i in 0..head_dim {
            out[ob + i] *= inv;
        }
    }
    out
}

fn ref_flash_prefill(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    kv_len_base: usize,
    n_new: usize,
) -> Vec<f32> {
    let n_gqa = n_heads / n_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0f32; n_new * n_heads * head_dim];
    for qp in 0..n_new {
        for hh in 0..n_heads {
            let kv_h = hh / n_gqa;
            let qoff = (qp * n_heads + hh) * head_dim;
            let kv_len_for_q = kv_len_base + qp + 1;
            let (mut m, mut l) = (f32::NEG_INFINITY, 0.0f32);
            for t in 0..kv_len_for_q {
                let koff = (kv_h * max_ctx + t) * head_dim;
                let mut sdot = 0.0f32;
                for i in 0..head_dim {
                    sdot += q[qoff + i] * kc[koff + i];
                }
                sdot *= scale;
                let m_new = m.max(sdot);
                let rescale = if m.is_finite() {
                    (m - m_new).exp()
                } else {
                    0.0
                };
                let p = (sdot - m_new).exp();
                l = l * rescale + p;
                for i in 0..head_dim {
                    out[qoff + i] = out[qoff + i] * rescale + p * vc[koff + i];
                }
                m = m_new;
            }
            let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
            for i in 0..head_dim {
                out[qoff + i] *= inv;
            }
        }
    }
    out
}

/// C-A CUDA coherence helper: dispatch the single-row packed matvec for one of
/// the 14 fused-capable formats by name, so the coherence probe can run gate +
/// up without triplicating the match. SAFETY: `w`/`x`/`o` must be live device
/// buffers sized `(m,k)`/`(k)`/`(m)`; the wrapper synchronizes before returning.
#[allow(clippy::too_many_arguments)]
unsafe fn cuda_coh_matvec(
    dtype: &str,
    s: &ck::CudaStream,
    w: *const std::ffi::c_void,
    x: *const f32,
    o: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), ck::CudaError> {
    match dtype {
        "q8_0" => ck::matvec_q8_0_packed_f32(s, w, x, o, m, k),
        "q4_k" => ck::matvec_q4_k_packed_f32(s, w, x, o, m, k),
        "q6_k" => ck::matvec_q6_k_packed_f32(s, w, x, o, m, k),
        "q5_k" => ck::matvec_q5_k_packed_f32(s, w, x, o, m, k),
        "iq4_nl" => ck::matvec_iq4_nl_packed_f32(s, w, x, o, m, k),
        "iq4_xs" => ck::matvec_iq4_xs_packed_f32(s, w, x, o, m, k),
        "iq1_s" => ck::matvec_iq1_s_packed_f32(s, w, x, o, m, k),
        "iq1_m" => ck::matvec_iq1_m_packed_f32(s, w, x, o, m, k),
        "iq2_xxs" => ck::matvec_iq2_xxs_packed_f32(s, w, x, o, m, k),
        "iq2_xs" => ck::matvec_iq2_xs_packed_f32(s, w, x, o, m, k),
        "iq2_s" => ck::matvec_iq2_s_packed_f32(s, w, x, o, m, k),
        "iq3_xxs" => ck::matvec_iq3_xxs_packed_f32(s, w, x, o, m, k),
        "iq3_s" => ck::matvec_iq3_s_packed_f32(s, w, x, o, m, k),
        "ptq1_0" => ck::matvec_ptq1_0_packed_f32(s, w, x, o, m, k),
        _ => Err(ck::CudaError::Kernel(-999)),
    }
}

/// C-A CUDA coherence helper: dispatch the fused gate+up matvec for one of the
/// 14 fused-capable formats by name. SAFETY as [`cuda_coh_matvec`], with two
/// weights + two outputs.
#[allow(clippy::too_many_arguments)]
unsafe fn cuda_coh_fused(
    dtype: &str,
    s: &ck::CudaStream,
    gw: *const std::ffi::c_void,
    uw: *const std::ffi::c_void,
    x: *const f32,
    go: *mut f32,
    uo: *mut f32,
    m: usize,
    k: usize,
) -> Result<(), ck::CudaError> {
    match dtype {
        "q8_0" => ck::matvec_q8_0_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "q4_k" => ck::matvec_q4_k_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "q6_k" => ck::matvec_q6_k_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "q5_k" => ck::matvec_q5_k_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "iq4_nl" => ck::matvec_iq4_nl_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "iq4_xs" => ck::matvec_iq4_xs_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "iq1_s" => ck::matvec_iq1_s_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "iq1_m" => ck::matvec_iq1_m_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "iq2_xxs" => ck::matvec_iq2_xxs_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "iq2_xs" => ck::matvec_iq2_xs_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "iq2_s" => ck::matvec_iq2_s_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "iq3_xxs" => ck::matvec_iq3_xxs_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "iq3_s" => ck::matvec_iq3_s_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        "ptq1_0" => ck::matvec_ptq1_0_gate_up_fused(s, gw, uw, x, go, uo, m, k),
        _ => Err(ck::CudaError::Kernel(-999)),
    }
}

/// One `gemm:moe_grouped` case: experts with `cnts` rows each (zero-row experts are not
/// routed groups, as in the engine), `dm` = d_model, `df` = an expert's d_ff, Q4_K gate/up
/// and a `down` ("q8_0" / "q5_0") down projection, run once per expert (the reference) and
/// grouped. Returns (gate/up worst difference relative to the largest output, number of
/// down values whose bits differ, per-expert ms, grouped ms, number of SwiGLU-epilogue
/// values whose bits differ from the grouped gate / up through silu_mul — over the 16-row
/// tiles and over mixed 16- / 24-row records) — the times over `iters` repeats when
/// `iters > 0`. `Err(("SKIP", ..))` where the grouped Q4_K kernel does not run.
fn moe_grouped_case(
    stream: &ck::CudaStream,
    dm: usize,
    df: usize,
    cnts: &[usize],
    down: &str,
    iters: usize,
) -> Result<(f64, usize, f64, f64, usize), (&'static str, String)> {
    let alloc = || ("KERNEL_ERR", "device-alloc-failed".to_string());
    let kerr = |e: ck::CudaError| ("KERNEL_ERR", format!("{e}"));
    let q4 = LAYOUTS.iter().find(|l| l.name == "q4_k").expect("layout");
    let ql = LAYOUTS.iter().find(|l| l.name == down).expect("layout");
    let (kind, down_fn): (ck::CudaPackedKind, unsafe fn(_, _, _, _, _, _, _) -> _) =
        if down == "q8_0" {
            (ck::CudaPackedKind::Q8_0, ck::gemm_q8_0_f32)
        } else {
            (ck::CudaPackedKind::Q5_0, ck::gemm_q5_0_f32)
        };
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut nk = 0usize;
    for &c in cnts.iter().filter(|&&c| c > 0) {
        runs.push((nk, c));
        nk += c;
    }
    let ng = runs.len();
    let mut wbufs: Vec<ck::CudaDeviceBuffer> = Vec::new();
    let mut ptrs: [Vec<u64>; 3] = Default::default();
    for gi in 0..ng {
        for (c, (lay, m, k)) in [(q4, df, dm), (q4, df, dm), (ql, dm, df)]
            .into_iter()
            .enumerate()
        {
            let b = ck::CudaDeviceBuffer::from_host(
                stream,
                &gen_quant_bytes(lay, m, k, 0x7100 + (c * 64 + gi) as u32),
            )
            .ok_or_else(alloc)?;
            ptrs[c].push(b.as_ptr() as u64);
            wbufs.push(b);
        }
    }
    let mut tbl: Vec<u8> = ptrs
        .iter()
        .flatten()
        .flat_map(|p| p.to_ne_bytes())
        .collect();
    tbl.resize(tbl.len().next_multiple_of(16), 0);
    let toff = tbl.len();
    let n_tiles = ck::moe_expert_tiles(runs.iter().copied(), &mut tbl);
    let tb = ck::CudaDeviceBuffer::from_host(stream, &tbl).ok_or_else(alloc)?;
    let base = tb.as_ptr() as usize;
    let xb = cu_upload_f32(stream, &gen_x(nk * dm, 4242)).ok_or_else(alloc)?;
    let ab = cu_upload_f32(stream, &gen_x(nk * df, 4343)).ok_or_else(alloc)?;
    let mut outs: Vec<ck::CudaDeviceBuffer> = [df, df, dm, df, df, dm]
        .iter()
        .map(|&w| ck::CudaDeviceBuffer::alloc(stream, nk * w * 4))
        .collect::<Option<_>>()
        .ok_or_else(alloc)?;
    let o: Vec<*mut f32> = outs
        .iter_mut()
        .map(|b| b.as_mut_ptr() as *mut f32)
        .collect();
    let (xp, ap) = (xb.as_ptr() as *const f32, ab.as_ptr() as *const f32);
    let wp = |i: usize| wbufs[i].as_ptr();
    // SAFETY (both closures): every pointer is a live device buffer on `stream` sized
    // above; the row offsets stay inside the runs.
    let per = || -> Result<(), ck::CudaError> {
        for (gi, &(st, c)) in runs.iter().enumerate() {
            unsafe {
                ck::gemm_q4_k_w8a8_tc(
                    stream,
                    wp(gi * 3),
                    xp.add(st * dm),
                    o[0].add(st * df),
                    df,
                    dm,
                    c,
                )?;
                ck::gemm_q4_k_w8a8_tc(
                    stream,
                    wp(gi * 3 + 1),
                    xp.add(st * dm),
                    o[1].add(st * df),
                    df,
                    dm,
                    c,
                )?;
                down_fn(
                    stream,
                    wp(gi * 3 + 2),
                    ap.add(st * df),
                    o[2].add(st * dm),
                    dm,
                    df,
                    c,
                )?;
            }
        }
        Ok(())
    };
    let tiles = (base + toff) as *const std::ffi::c_void;
    let grp = || -> Result<bool, ck::CudaError> {
        unsafe {
            let ran = ck::moe_gemm_q4k_pair(
                stream,
                base as *const _,
                ng,
                tiles,
                n_tiles,
                xp,
                nk,
                dm,
                df,
                o[3],
                o[4],
            )?;
            ck::moe_gemm_legacy_f32(
                stream,
                kind,
                (base + 2 * ng * 8) as *const _,
                tiles,
                n_tiles,
                ap,
                df,
                dm,
                o[5],
            )?;
            Ok(ran)
        }
    };
    per().map_err(kerr)?;
    if !grp().map_err(kerr)? {
        return Err((
            "SKIP",
            "grouped Q4_K kernel not used here (pre-sm_80 or switched off)".into(),
        ));
    }
    let mut gu_worst = 0f64;
    for (r, g, w) in [(0usize, 3usize, df), (1, 4, df)] {
        let a = cu_download_f32(&outs[r], nk * w);
        let b = cu_download_f32(&outs[g], nk * w);
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        for (p, q) in a.iter().zip(&b) {
            let d = if p.is_finite() && q.is_finite() {
                ((p - q).abs() / scale) as f64
            } else {
                f64::INFINITY
            };
            gu_worst = gu_worst.max(if p.to_bits() == q.to_bits() { 0.0 } else { d });
        }
    }
    // The SwiGLU epilogue form the engine runs: silu(gate) * up stored by the GEMM, over the
    // same 16-row tiles and over the device sort's mixed 16- / 24-row records (w3 125, built
    // here by its host form), and quantizing its rows through a `perm` from an un-gathered
    // input: each must be the grouped gate / up through silu_mul, bit for bit.
    let mut sw_diff = 0usize;
    {
        let mut sref = ck::CudaDeviceBuffer::alloc(stream, nk * df * 4).ok_or_else(alloc)?;
        let mut sw = ck::CudaDeviceBuffer::alloc(stream, nk * df * 4).ok_or_else(alloc)?;
        // SAFETY: live buffers of nk * df floats on `stream`.
        unsafe { ck::silu_mul_f32(stream, o[3], o[4], sref.as_mut_ptr() as *mut f32, nk * df) }
            .map_err(kerr)?;
        let want = cu_download_f32(&sref, nk * df);
        let (mut b2, mut b3) = (Vec::new(), Vec::new());
        let (n2, n3) = ck::moe_gu_tiles(runs.iter().copied(), 125, false, &mut b2, &mut b3);
        b2.resize(b2.len().max(16), 0);
        b3.resize(b3.len().max(16), 0);
        let t2b = ck::CudaDeviceBuffer::from_host(stream, &b2).ok_or_else(alloc)?;
        let t3b = ck::CudaDeviceBuffer::from_host(stream, &b3).ok_or_else(alloc)?;
        // The gathered form too: the rows stored reversed and `perm` naming them back, over
        // the mixed records.
        let xh = gen_x(nk * dm, 4242);
        let xrev: Vec<f32> = xh.chunks(dm).rev().flatten().copied().collect();
        let xrb = cu_upload_f32(stream, &xrev).ok_or_else(alloc)?;
        let pv: Vec<u8> = (0..nk)
            .flat_map(|r| ((nk - 1 - r) as i32).to_ne_bytes())
            .collect();
        let pb = ck::CudaDeviceBuffer::from_host(stream, &pv).ok_or_else(alloc)?;
        let (t2p, t3p) = (
            t2b.as_ptr() as *const std::ffi::c_void,
            t3b.as_ptr() as *const std::ffi::c_void,
        );
        let lists = [
            (tiles, n_tiles, std::ptr::null(), 0, xp, std::ptr::null()),
            (t2p, n2, t3p, n3, xp, std::ptr::null()),
            (
                t2p,
                n2,
                t3p,
                n3,
                xrb.as_ptr() as *const f32,
                pb.as_ptr() as *const i32,
            ),
        ];
        for (t2, c2, t3, c3, xin, perm) in lists {
            // SAFETY: the tables / records / buffers above, on `stream`.
            let ran = unsafe {
                ck::moe_gemm_q4k_swiglu(
                    stream,
                    base as *const _,
                    ng,
                    t2,
                    c2,
                    t3,
                    c3,
                    xin,
                    perm,
                    nk,
                    dm,
                    df,
                    sw.as_mut_ptr() as *mut f32,
                )
            }
            .map_err(kerr)?;
            if ran {
                let got = cu_download_f32(&sw, nk * df);
                sw_diff += got
                    .iter()
                    .zip(&want)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count();
            }
        }
    }
    let da = cu_download_f32(&outs[2], nk * dm);
    let db = cu_download_f32(&outs[5], nk * dm);
    let dn_diff = da
        .iter()
        .zip(&db)
        .filter(|(p, q)| p.to_bits() != q.to_bits())
        .count();
    let (mut t_per, mut t_grp) = (0f64, 0f64);
    if iters > 0 {
        for _ in 0..2 {
            per().map_err(kerr)?;
            grp().map_err(kerr)?;
        }
        let _ = cu_download_f32(&outs[5], 1);
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            per().map_err(kerr)?;
        }
        let _ = cu_download_f32(&outs[2], 1);
        t_per = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            grp().map_err(kerr)?;
        }
        let _ = cu_download_f32(&outs[5], 1);
        t_grp = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
    }
    drop(tb);
    Ok((gu_worst, dn_diff, t_per, t_grp, sw_diff))
}

/// One `gemm:moe_down_w8a8` case: experts with `cnts` rows each, a `down` ("q8_0" /
/// "q5_0") `dm x df` down projection per expert, run grouped on int8 tensor cores and as
/// the f32 grouped GEMM over the SAME activations round-tripped through the per-32 int8
/// quantization (the fair reference: the integer dot is exact, so only the f32 fold order
/// differs). Returns (cosine, worst difference relative to the largest reference output,
/// f32 grouped ms, int8 grouped ms — the times over `iters` repeats when `iters > 0`, the
/// f32 one on the raw activations). `Err(("SKIP", ..))` where the int8 kernel does not run.
fn moe_down_w8a8_case(
    stream: &ck::CudaStream,
    dm: usize,
    df: usize,
    cnts: &[usize],
    down: &str,
    iters: usize,
) -> Result<(f64, f64, f64, f64, usize), (&'static str, String)> {
    let alloc = || ("KERNEL_ERR", "device-alloc-failed".to_string());
    let kerr = |e: ck::CudaError| ("KERNEL_ERR", format!("{e}"));
    let ql = LAYOUTS.iter().find(|l| l.name == down).expect("layout");
    let kind = if down == "q8_0" {
        ck::CudaPackedKind::Q8_0
    } else {
        ck::CudaPackedKind::Q5_0
    };
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut nk = 0usize;
    for &c in cnts.iter().filter(|&&c| c > 0) {
        runs.push((nk, c));
        nk += c;
    }
    let mut wbufs: Vec<ck::CudaDeviceBuffer> = Vec::new();
    let mut tbl: Vec<u8> = Vec::new();
    for gi in 0..runs.len() {
        let b = ck::CudaDeviceBuffer::from_host(
            stream,
            &gen_quant_bytes(ql, dm, df, 0x7300 + gi as u32),
        )
        .ok_or_else(alloc)?;
        tbl.extend_from_slice(&(b.as_ptr() as u64).to_ne_bytes());
        wbufs.push(b);
    }
    tbl.resize(tbl.len().next_multiple_of(16), 0);
    let toff = tbl.len();
    let n_tiles = ck::moe_expert_tiles(runs.iter().copied(), &mut tbl);
    let tb = ck::CudaDeviceBuffer::from_host(stream, &tbl).ok_or_else(alloc)?;
    let base = tb.as_ptr() as usize;
    let (wt, tiles) = (
        base as *const std::ffi::c_void,
        (base + toff) as *const std::ffi::c_void,
    );
    let a = gen_x(nk * df, 4343);
    let ab = cu_upload_f32(stream, &a).ok_or_else(alloc)?;
    let rb = cu_upload_f32(stream, &int8_act_roundtrip(&a)).ok_or_else(alloc)?;
    let mut ob = ck::CudaDeviceBuffer::alloc(stream, nk * dm * 4).ok_or_else(alloc)?;
    let mut fb = ck::CudaDeviceBuffer::alloc(stream, nk * dm * 4).ok_or_else(alloc)?;
    let (ap, rp) = (ab.as_ptr() as *const f32, rb.as_ptr() as *const f32);
    let (op, fp) = (ob.as_mut_ptr() as *mut f32, fb.as_mut_ptr() as *mut f32);
    // SAFETY (all three): live device buffers on `stream` sized above.
    let f32_down = |x: *const f32| unsafe {
        ck::moe_gemm_legacy_f32(stream, kind, wt, tiles, n_tiles, x, df, dm, fp)
    };
    let w8_down = || unsafe {
        ck::moe_gemm_legacy_w8a8(
            stream,
            kind,
            wt,
            tiles,
            n_tiles,
            std::ptr::null(),
            0,
            ap,
            nk,
            df,
            dm,
            op,
        )
    };
    f32_down(rp).map_err(kerr)?;
    if !w8_down().map_err(kerr)? {
        return Err(("SKIP", "int8 MoE down not used here (pre-sm_80)".into()));
    }
    let r = cu_download_f32(&fb, nk * dm);
    let g = cu_download_f32(&ob, nk * dm);
    // Over the gate/up launch's mixed 16- / 24-row records (the engine's lists, w3 125): the
    // same bits as over the 16-row tiles.
    let mix_diff = {
        let (mut b2, mut b3) = (Vec::new(), Vec::new());
        let (n2, n3) = ck::moe_gu_tiles(runs.iter().copied(), 125, false, &mut b2, &mut b3);
        b2.resize(b2.len().max(16), 0);
        b3.resize(b3.len().max(16), 0);
        let t2b = ck::CudaDeviceBuffer::from_host(stream, &b2).ok_or_else(alloc)?;
        let t3b = ck::CudaDeviceBuffer::from_host(stream, &b3).ok_or_else(alloc)?;
        let mut mb = ck::CudaDeviceBuffer::alloc(stream, nk * dm * 4).ok_or_else(alloc)?;
        // SAFETY: the tables / records / buffers above, on `stream`.
        unsafe {
            ck::moe_gemm_legacy_w8a8(
                stream,
                kind,
                wt,
                t2b.as_ptr() as *const std::ffi::c_void,
                n2,
                t3b.as_ptr() as *const std::ffi::c_void,
                n3,
                ap,
                nk,
                df,
                dm,
                mb.as_mut_ptr() as *mut f32,
            )
        }
        .map_err(kerr)?;
        cu_download_f32(&mb, nk * dm)
            .iter()
            .zip(&g)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count()
    };
    let scale = r.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6) as f64;
    let (mut dot, mut nr, mut ng, mut worst) = (0f64, 0f64, 0f64, 0f64);
    for (&p, &q) in r.iter().zip(&g) {
        let (p, q) = (p as f64, q as f64);
        dot += p * q;
        nr += p * p;
        ng += q * q;
        worst = worst.max(if q.is_finite() {
            (p - q).abs() / scale
        } else {
            f64::INFINITY
        });
    }
    let cos = dot / (nr.sqrt() * ng.sqrt()).max(1e-30);
    let (mut t_f, mut t_w) = (0f64, 0f64);
    if iters > 0 {
        for _ in 0..2 {
            f32_down(ap).map_err(kerr)?;
            w8_down().map_err(kerr)?;
        }
        let _ = cu_download_f32(&ob, 1);
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            f32_down(ap).map_err(kerr)?;
        }
        let _ = cu_download_f32(&fb, 1);
        t_f = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            w8_down().map_err(kerr)?;
        }
        let _ = cu_download_f32(&ob, 1);
        t_w = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
    }
    drop(tb);
    Ok((cos, worst, t_f, t_w, mix_diff))
}

pub fn run_cuda_parity() -> anyhow::Result<()> {
    println!("CUDA kernel parity harness (native NVIDIA backend, in-process)");
    let n_dev = ck::device_count();
    if n_dev == 0 {
        println!("no CUDA device visible (no NVIDIA driver / GPU, or CPU-only host) — all SKIP");
        println!("\nsummary: SKIP (no CUDA device)");
        return Ok(());
    }
    match ck::device_info(0) {
        Ok(info) => println!(
            "CUDA device 0: {} ({} MB, compute {}.{}), {} device(s) total",
            info.name,
            info.total_mem_bytes / (1024 * 1024),
            info.compute_capability.0,
            info.compute_capability.1,
            n_dev,
        ),
        Err(_) => println!("{n_dev} CUDA device(s) (info query failed)"),
    }
    let Some(stream) = ck::CudaStream::create(0) else {
        println!("failed to create a CUDA stream on device 0 — all SKIP");
        return Ok(());
    };
    println!();
    let mut counts: std::collections::BTreeMap<&'static str, usize> = Default::default();

    // B2 (Kindi rmsfold): the device-resident folded-projection chain —
    // `ck::rmsnorm_dev_f32` → `ck::hadamard_forward` (the rotated-normed
    // activation kept resident, which the 3 qkv matvecs then read) — vs the CPU
    // reference `rmsnorm_f32_row` then `hadamard::hadamard_forward`. Single row
    // (decode shape). Banks the SAME `fused:rmsfold` verdict the SYCL probe does
    // (collect_cuda_verdicts records it; on a CUDA box the SYCL probe SKIPs →
    // None → filtered, so only this Some persists). cos-dominant, loose rel: the
    // WHT reduction + its near-zero cancelling elements vs f32 device noise.
    {
        let name = "fused:rmsfold";
        const RK: usize = 256; // multiple of BLOCK and of 128 (PTQ1_0 alignment)
        const RBLOCK: usize = 64;
        const REPS: f32 = 1e-5;
        let x = gen_x(RK, 86);
        let wnorm = gen_x(RK, 87);
        let signs: Vec<f32> = (0..RK)
            .map(|i| {
                if (i * 2654435761usize) & 0x10 == 0 {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect();
        let mut xn = vec![0f32; RK];
        k::rmsnorm_f32_row(&x, &wnorm, &mut xn, REPS);
        let mut cpu = vec![0f32; RK];
        k::hadamard::hadamard_forward(&xn, &signs, RBLOCK, &mut cpu);
        match (
            cu_upload_f32(&stream, &x),
            cu_upload_f32(&stream, &wnorm),
            ck::CudaDeviceBuffer::alloc(&stream, RK * 4), // hnorm
            cu_upload_f32(&stream, &signs),
            ck::CudaDeviceBuffer::alloc(&stream, RK * 4), // y (rotated)
        ) {
            (Some(xb), Some(wnb), Some(mut hnb), Some(sgb), Some(mut yb)) => {
                // SAFETY: five live device buffers on `stream` sized RK; each
                // wrapper synchronizes before returning, so stage 1's hnorm is
                // readable by stage 2 and the readback doesn't race.
                let rms = unsafe {
                    ck::rmsnorm_dev_f32(
                        &stream,
                        xb.as_ptr() as *const f32,
                        wnb.as_ptr() as *const f32,
                        hnb.as_mut_ptr() as *mut f32,
                        1,
                        RK,
                        REPS,
                    )
                };
                if let Err(e) = rms {
                    cu_emit(name, "KERNEL_ERR", &format!("rmsnorm {e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                } else {
                    let had = unsafe {
                        ck::hadamard_forward(
                            &stream,
                            hnb.as_ptr() as *const f32,
                            sgb.as_ptr() as *const f32,
                            yb.as_mut_ptr() as *mut f32,
                            RK,
                            RBLOCK,
                        )
                    };
                    match had {
                        Err(e) => {
                            cu_emit(name, "KERNEL_ERR", &format!("hadamard {e}"));
                            *counts.entry("KERNEL_ERR").or_default() += 1;
                        }
                        Ok(()) => {
                            let gpu = cu_download_f32(&yb, RK);
                            let (cos, max_rel) = compare(&gpu, &cpu);
                            let key: &'static str = if cos > 0.999 && max_rel < 0.05 {
                                "OK"
                            } else {
                                "MISCOMPUTE"
                            };
                            *counts.entry(key).or_default() += 1;
                            cu_emit(name, key, &format!("cos={cos:.6} max_rel={max_rel:.4}"));
                        }
                    }
                }
            }
            _ => {
                cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
        }
    }

    // B2 (Kindi smfold): the device-resident FFN down-proj-input rotation —
    // `silu_mul_f32` → `hadamard_forward` — vs CPU `k::silu_mul_f32` then
    // `k::hadamard::hadamard_forward`. Banks the SAME `fused:smfold` verdict the
    // SYCL `probe_smfold` does. cos-dominant, loose rel (device f32 noise ~1e-5
    // vs the 1e-3 denom floor ⇒ no false-trip).
    {
        let name = "fused:smfold";
        const SK: usize = 256; // multiple of BLOCK and of 128
        const SBLOCK: usize = 64;
        let gate = gen_x(SK, 88);
        let up = gen_x(SK, 89);
        let signs: Vec<f32> = (0..SK)
            .map(|i| {
                if (i * 2654435761usize) & 0x10 == 0 {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect();
        let mut act = vec![0f32; SK];
        k::silu_mul_f32(&gate, &up, &mut act);
        let mut cpu = vec![0f32; SK];
        k::hadamard::hadamard_forward(&act, &signs, SBLOCK, &mut cpu);
        match (
            cu_upload_f32(&stream, &gate),
            cu_upload_f32(&stream, &up),
            ck::CudaDeviceBuffer::alloc(&stream, SK * 4), // act
            cu_upload_f32(&stream, &signs),
            ck::CudaDeviceBuffer::alloc(&stream, SK * 4), // y (rotated)
        ) {
            (Some(gb), Some(ub), Some(mut ab), Some(sgb), Some(mut yb)) => {
                // SAFETY: five live device buffers on `stream` sized SK; each
                // wrapper synchronizes before returning, so stage 1's act is
                // readable by stage 2 and the readback doesn't race.
                let sm = unsafe {
                    ck::silu_mul_f32(
                        &stream,
                        gb.as_ptr() as *const f32,
                        ub.as_ptr() as *const f32,
                        ab.as_mut_ptr() as *mut f32,
                        SK,
                    )
                };
                if let Err(e) = sm {
                    cu_emit(name, "KERNEL_ERR", &format!("silu_mul {e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                } else {
                    let had = unsafe {
                        ck::hadamard_forward(
                            &stream,
                            ab.as_ptr() as *const f32,
                            sgb.as_ptr() as *const f32,
                            yb.as_mut_ptr() as *mut f32,
                            SK,
                            SBLOCK,
                        )
                    };
                    match had {
                        Err(e) => {
                            cu_emit(name, "KERNEL_ERR", &format!("hadamard {e}"));
                            *counts.entry("KERNEL_ERR").or_default() += 1;
                        }
                        Ok(()) => {
                            let gpu = cu_download_f32(&yb, SK);
                            let (cos, max_rel) = compare(&gpu, &cpu);
                            let key: &'static str = if cos > 0.999 && max_rel < 0.05 {
                                "OK"
                            } else {
                                "MISCOMPUTE"
                            };
                            *counts.entry(key).or_default() += 1;
                            cu_emit(name, key, &format!("cos={cos:.6} max_rel={max_rel:.4}"));
                        }
                    }
                }
            }
            _ => {
                cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
        }
    }

    // ---- Packed matvecs the CUDA backend implements ----
    // All 25 packed formats SYCL grades — CUDA ships + dispatches the same set,
    // so grade them all here too (was 17, then the first 7 before that). The
    // final 8 (q4_0/q5_0/q4_1/q5_1/q2_k/q3_k/q8_k/pq2_0) were graded on SYCL but
    // not CUDA; now CUDA matches SYCL format-for-format, single-row AND batched.
    // K constraints (ptq1_0 %128, q8_0/q4_0/q5_0/q4_1/q5_1 %32, the K-quants
    // %256) are all satisfied by MV_K=2048.
    for dtype in [
        "ptq1_0", "q8_0", "q4_k", "q6_k", "mxfp4", "mxfp6", "mxfp8", "q5_k", "iq4_nl", "iq4_xs",
        "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "q4_0", "q5_0", "q4_1",
        "q5_1", "q2_k", "q3_k", "q8_k", "pq2_0",
    ] {
        let name = format!("matvec:{dtype}");
        let layout = LAYOUTS.iter().find(|l| l.name == dtype).expect("layout");
        let x = gen_x(MV_K, 42);
        let Some((w, cpu_out)) = finite_ref(layout, cpu_matvec_for(dtype), &x) else {
            cu_emit(&name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let (Some(wb), Some(xb), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, MV_M * 4),
        ) else {
            cu_emit(&name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: all three are live device buffers on `stream` sized for
        // (M,K); the wrapper synchronizes before returning.
        let res = unsafe {
            let w = wb.as_ptr();
            let x = xb.as_ptr() as *const f32;
            let o = ob.as_mut_ptr() as *mut f32;
            match dtype {
                "ptq1_0" => ck::matvec_ptq1_0_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "q8_0" => ck::matvec_q8_0_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "q4_k" => ck::matvec_q4_k_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "q6_k" => ck::matvec_q6_k_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "mxfp4" => ck::matvec_mxfp4_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "mxfp6" => ck::matvec_mxfp6_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "mxfp8" => ck::matvec_mxfp8_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "q5_k" => ck::matvec_q5_k_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "iq4_nl" => ck::matvec_iq4_nl_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "iq4_xs" => ck::matvec_iq4_xs_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "iq1_s" => ck::matvec_iq1_s_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "iq1_m" => ck::matvec_iq1_m_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "iq2_xxs" => ck::matvec_iq2_xxs_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "iq2_xs" => ck::matvec_iq2_xs_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "iq2_s" => ck::matvec_iq2_s_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "iq3_xxs" => ck::matvec_iq3_xxs_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "iq3_s" => ck::matvec_iq3_s_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "q4_0" => ck::matvec_q4_0_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "q5_0" => ck::matvec_q5_0_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "q4_1" => ck::matvec_q4_1_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "q5_1" => ck::matvec_q5_1_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "q2_k" => ck::matvec_q2_k_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "q3_k" => ck::matvec_q3_k_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "q8_k" => ck::matvec_q8_k_packed_f32(&stream, w, x, o, MV_M, MV_K),
                "pq2_0" => ck::matvec_pq2_0_packed_f32(&stream, w, x, o, MV_M, MV_K),
                _ => unreachable!(),
            }
        };
        match res {
            Err(e) => {
                cu_emit(&name, "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Ok(()) => cu_grade(
                &name,
                &cu_download_f32(&ob, MV_M),
                &cpu_out,
                0.999,
                0.02,
                &mut counts,
            ),
        }
    }

    // ---- Fused multi-matrix MMVQ (decode q/k/v + gate/up in one launch) ----
    // Qwen3-like mixed q/k/v: Q4_K q + Q4_K k + Q6_K v sharing one input, at
    // K=2560 (bpr 10 → the 5-warp MMVQ instantiation, not the MV_K=2048 one). Graded
    // vs the CPU reference AND required BIT-IDENTICAL to the separate MMVQ matvecs
    // (same per-row body + warp count — the fusion must change nothing but launches).
    'mmvq_multi: {
        let name = "matvec:mmvq_multi";
        const FK: usize = 2560;
        let shapes: [(&str, usize); 3] = [("q4_k", 192), ("q4_k", 64), ("q6_k", 64)];
        let x = gen_x(FK, 4242);
        let mut ws = Vec::new();
        let mut cpu_all = Vec::new();
        for (si, &(dt, m)) in shapes.iter().enumerate() {
            let layout = LAYOUTS.iter().find(|l| l.name == dt).expect("layout");
            let w = gen_quant_bytes(layout, m, FK, 0xFACE ^ (si as u32 * 7919));
            let mut r = vec![0f32; m];
            cpu_matvec_for(dt)(&w, &x, &mut r, m, FK);
            cpu_all.extend_from_slice(&r);
            ws.push(w);
        }
        let total: usize = shapes.iter().map(|s| s.1).sum();
        let bufs: Vec<_> = ws
            .iter()
            .map(|w| ck::CudaDeviceBuffer::from_host(&stream, w))
            .collect();
        let (Some(xb), Some(mut fo), Some(mut so)) = (
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, total * 4),
            ck::CudaDeviceBuffer::alloc(&stream, total * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            break 'mmvq_multi;
        };
        if bufs.iter().any(|b| b.is_none()) || !cpu_all.iter().all(|v| v.is_finite()) {
            cu_emit(name, "SKIP", "alloc-or-nonfinite-ref");
            *counts.entry("SKIP").or_default() += 1;
        } else {
            let xp = xb.as_ptr() as *const f32;
            let fp = fo.as_mut_ptr() as *mut f32;
            let sp = so.as_mut_ptr() as *mut f32;
            let mut mats = Vec::new();
            let mut off = 0usize;
            // SAFETY: every weight buffer is (m, FK) packed; fo/so hold `total` f32s;
            // all live on `stream`. Separate + fused write disjoint row ranges.
            let res = unsafe {
                let mut sep: Result<(), ck::CudaError> = Ok(());
                for (si, &(dt, m)) in shapes.iter().enumerate() {
                    let wp = bufs[si].as_ref().unwrap().as_ptr();
                    mats.push((dt == "q6_k", wp, fp.add(off), m));
                    if sep.is_ok() {
                        sep = if dt == "q6_k" {
                            ck::matvec_q6_k_packed_f32(&stream, wp, xp, sp.add(off), m, FK)
                        } else {
                            ck::matvec_q4_k_packed_f32(&stream, wp, xp, sp.add(off), m, FK)
                        };
                    }
                    off += m;
                }
                sep.and_then(|()| ck::matvec_mmvq_multi_f32(&stream, &mats, xp, FK))
            };
            match res {
                Err(e) => {
                    cu_emit(name, "KERNEL_ERR", &format!("{e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                Ok(false) => {
                    cu_emit(
                        name,
                        "SKIP",
                        "fusion-disabled (RUSTLLAMA_MMVQ_FUSE=0 / MMVQ off)",
                    );
                    *counts.entry("SKIP").or_default() += 1;
                }
                Ok(true) => {
                    let fused = cu_download_f32(&fo, total);
                    let sep = cu_download_f32(&so, total);
                    let ndiff = fused
                        .iter()
                        .zip(&sep)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    if ndiff != 0 {
                        cu_emit(
                            name,
                            "MISCOMPUTE",
                            &format!("{ndiff}/{total} differ from separate MMVQ"),
                        );
                        *counts.entry("MISCOMPUTE").or_default() += 1;
                    } else {
                        cu_grade(name, &fused, &cpu_all, 0.999, 0.02, &mut counts);
                    }
                }
            }
        }
    }

    // ---- Q5_K MMVQ: the standalone rows kernel, a fused Q5_K + Q6_K group, accum ----
    // Q5_K_M models' q/k (Q5_K) and v (Q6_K) as ONE launch of the multi kernel's Q5
    // instantiation: BIT-IDENTICAL to the separate MMVQ matvecs and graded vs the CPU
    // reference; the down's `out += W·x` must equal the matvec's output added to the old
    // values. 193 rows: a tail block at 2 and 4 rows a block.
    'q5k_multi: {
        let name = "matvec:q5_k_mmvq_multi";
        const FK: usize = 2560;
        let shapes: [(&str, usize); 3] = [("q5_k", 193), ("q5_k", 64), ("q6_k", 64)];
        let x = gen_x(FK, 4545);
        let mut ws = Vec::new();
        let mut cpu_all = Vec::new();
        for (si, &(dt, m)) in shapes.iter().enumerate() {
            let layout = LAYOUTS.iter().find(|l| l.name == dt).expect("layout");
            let w = gen_quant_bytes(layout, m, FK, 0xC0DE ^ (si as u32 * 7919));
            let mut r = vec![0f32; m];
            cpu_matvec_for(dt)(&w, &x, &mut r, m, FK);
            cpu_all.extend_from_slice(&r);
            ws.push(w);
        }
        let total: usize = shapes.iter().map(|s| s.1).sum();
        let base = gen_x(shapes[0].1, 4546);
        let bufs: Vec<_> = ws
            .iter()
            .map(|w| ck::CudaDeviceBuffer::from_host(&stream, w))
            .collect();
        let (Some(xb), Some(mut fo), Some(mut so), Some(mut ab)) = (
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, total * 4),
            ck::CudaDeviceBuffer::alloc(&stream, total * 4),
            cu_upload_f32(&stream, &base),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            break 'q5k_multi;
        };
        if bufs.iter().any(|b| b.is_none()) || !cpu_all.iter().all(|v| v.is_finite()) {
            cu_emit(name, "SKIP", "alloc-or-nonfinite-ref");
            *counts.entry("SKIP").or_default() += 1;
            break 'q5k_multi;
        }
        if !ck::q5_k_mmvq_on() {
            cu_emit(name, "SKIP", "Q5_K MMVQ off (RUSTLLAMA_Q5K_MMVQ=0)");
            *counts.entry("SKIP").or_default() += 1;
            break 'q5k_multi;
        }
        let xp = xb.as_ptr() as *const f32;
        let fp = fo.as_mut_ptr() as *mut f32;
        let sp = so.as_mut_ptr() as *mut f32;
        let mut mats = Vec::new();
        let mut off = 0usize;
        // SAFETY: every weight buffer is (m, FK) packed; fo/so hold `total` f32s, ab
        // shapes[0].1; all live on `stream`. Separate + fused write disjoint row ranges.
        let res = unsafe {
            let mut sep: Result<(), ck::CudaError> = Ok(());
            for (si, &(dt, m)) in shapes.iter().enumerate() {
                let wp = bufs[si].as_ref().unwrap().as_ptr();
                mats.push((dt == "q6_k", wp, fp.add(off), m));
                if sep.is_ok() {
                    sep = if dt == "q6_k" {
                        ck::matvec_q6_k_packed_f32(&stream, wp, xp, sp.add(off), m, FK)
                    } else {
                        ck::matvec_q5_k_packed_f32(&stream, wp, xp, sp.add(off), m, FK)
                    };
                }
                off += m;
            }
            sep.and_then(|()| {
                let f = ck::matvec_mmvq_multi_q5(&stream, &mats, xp, FK)?;
                let a = ck::matvec_q5_k_accum_f32(
                    &stream,
                    bufs[0].as_ref().unwrap().as_ptr(),
                    xp,
                    ab.as_mut_ptr() as *mut f32,
                    shapes[0].1,
                    FK,
                )?;
                Ok((f, a))
            })
        };
        match res {
            Err(e) => {
                cu_emit(name, "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Ok((false, _)) | Ok((_, false)) => {
                cu_emit(
                    name,
                    "SKIP",
                    "fusion-disabled (RUSTLLAMA_MMVQ_FUSE=0 / MMVQ off)",
                );
                *counts.entry("SKIP").or_default() += 1;
            }
            Ok((true, true)) => {
                let fused = cu_download_f32(&fo, total);
                let sep = cu_download_f32(&so, total);
                let acc = cu_download_f32(&ab, shapes[0].1);
                let ndiff = fused
                    .iter()
                    .zip(&sep)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let adiff = acc
                    .iter()
                    .zip(base.iter().zip(&sep))
                    .filter(|(a, (b, s))| a.to_bits() != (*b + *s).to_bits())
                    .count();
                if ndiff != 0 || adiff != 0 {
                    cu_emit(
                        name,
                        "MISCOMPUTE",
                        &format!(
                            "{ndiff}/{total} fused differ from separate, {adiff}/{} accum \
                             differ from matvec + add",
                            shapes[0].1
                        ),
                    );
                    *counts.entry("MISCOMPUTE").or_default() += 1;
                } else {
                    cu_grade(name, &sep, &cpu_all, 0.999, 0.02, &mut counts);
                }
            }
        }
    }

    // ---- The generic MMVQ family: standalone, a fused one-format group, accum ----
    // The decode matvecs of the formats with no MMVQ kernel of their own (Q4_0, Q4_1, Q5_0,
    // Q5_1, IQ4_NL, IQ4_XS, Q3_K, Q2_K, IQ3_S): the fused q/k/v launch must be BIT-IDENTICAL to the
    // separate matvecs, `out += W·x` equal to the matvec's output added to the old values,
    // and the matvecs graded vs the CPU reference. 193 rows (tail blocks at 2 and 4 rows a
    // block); K = 2560 and, for the 32-weight blocks, 1408 (44 blocks a row, not a multiple
    // of 256; every other Q4_0 / Q5_0 block starts 2 bytes off a word), 9728 / 4096 for some
    // super-block formats (several passes of a block's warps over a row). Type-39 MXFP4 also
    // at 2880 (gpt-oss's width: 90 blocks a row, every other row 2 bytes off a word).
    for &(dt, fk) in &[
        ("q4_0", 2560usize),
        ("q4_0", 1408),
        ("q4_1", 2560),
        ("q5_0", 2560),
        ("q5_0", 1408),
        ("q5_1", 2560),
        ("iq4_nl", 2560),
        ("iq4_nl", 1408),
        ("iq4_xs", 2560),
        ("q3_k", 2560),
        ("q2_k", 2560),
        ("q2_k", 9728),
        ("iq3_s", 2560),
        ("iq3_s", 4096),
        ("mxfp4g", 2560),
        ("mxfp4g", 2880),
    ] {
        let name = format!("matvec:gen_mmvq_multi:{dt}@{fk}");
        let name = name.as_str();
        let kind = match dt {
            "q4_0" => ck::CudaPackedKind::Q4_0,
            "q4_1" => ck::CudaPackedKind::Q4_1,
            "q5_0" => ck::CudaPackedKind::Q5_0,
            "q5_1" => ck::CudaPackedKind::Q5_1,
            "iq4_nl" => ck::CudaPackedKind::Iq4_Nl,
            "iq4_xs" => ck::CudaPackedKind::Iq4_Xs,
            "q3_k" => ck::CudaPackedKind::Q3_K,
            "iq3_s" => ck::CudaPackedKind::Iq3_S,
            "mxfp4g" => ck::CudaPackedKind::Mxfp4Ggml,
            _ => ck::CudaPackedKind::Q2_K,
        };
        let Some(fmt) = ck::gen_mmvq_fmt(kind) else {
            continue;
        };
        if !ck::gen_mmvq_on() {
            cu_emit(name, "SKIP", "generic MMVQ off (RUSTLLAMA_QX_MMVQ=0)");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        }
        let shapes: [usize; 3] = [193, 64, 96];
        let layout = layout_of(dt);
        let x = gen_x(fk, 4747);
        let mut ws = Vec::new();
        let mut cpu_all = Vec::new();
        for (si, &m) in shapes.iter().enumerate() {
            let w = gen_quant_bytes(layout, m, fk, 0xD00D ^ (si as u32 * 7919));
            let mut r = vec![0f32; m];
            cpu_matvec_for(dt)(&w, &x, &mut r, m, fk);
            cpu_all.extend_from_slice(&r);
            ws.push(w);
        }
        let total: usize = shapes.iter().sum();
        let base = gen_x(shapes[0], 4748);
        let bufs: Vec<_> = ws
            .iter()
            .map(|w| ck::CudaDeviceBuffer::from_host(&stream, w))
            .collect();
        let (Some(xb), Some(mut fo), Some(mut so), Some(mut ab)) = (
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, total * 4),
            ck::CudaDeviceBuffer::alloc(&stream, total * 4),
            cu_upload_f32(&stream, &base),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        if bufs.iter().any(|b| b.is_none()) || !cpu_all.iter().all(|v| v.is_finite()) {
            cu_emit(name, "SKIP", "alloc-or-nonfinite-ref");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        }
        let xp = xb.as_ptr() as *const f32;
        let fp = fo.as_mut_ptr() as *mut f32;
        let sp = so.as_mut_ptr() as *mut f32;
        let mut mats = Vec::new();
        let mut off = 0usize;
        // SAFETY: every weight buffer is (m, fk) of `dt`; fo/so hold `total` f32s, ab
        // shapes[0]; all live on `stream`. Separate + fused write disjoint row ranges.
        let res = unsafe {
            let mut sep: Result<(), ck::CudaError> = Ok(());
            for (si, &m) in shapes.iter().enumerate() {
                let wp = bufs[si].as_ref().unwrap().as_ptr();
                let op = sp.add(off);
                mats.push((wp, fp.add(off), m));
                if sep.is_ok() {
                    sep = match kind {
                        ck::CudaPackedKind::Q4_0 => {
                            ck::matvec_q4_0_packed_f32(&stream, wp, xp, op, m, fk)
                        }
                        ck::CudaPackedKind::Q4_1 => {
                            ck::matvec_q4_1_packed_f32(&stream, wp, xp, op, m, fk)
                        }
                        ck::CudaPackedKind::Q5_0 => {
                            ck::matvec_q5_0_packed_f32(&stream, wp, xp, op, m, fk)
                        }
                        ck::CudaPackedKind::Q5_1 => {
                            ck::matvec_q5_1_packed_f32(&stream, wp, xp, op, m, fk)
                        }
                        ck::CudaPackedKind::Iq4_Nl => {
                            ck::matvec_iq4_nl_packed_f32(&stream, wp, xp, op, m, fk)
                        }
                        ck::CudaPackedKind::Iq4_Xs => {
                            ck::matvec_iq4_xs_packed_f32(&stream, wp, xp, op, m, fk)
                        }
                        ck::CudaPackedKind::Q3_K => {
                            ck::matvec_q3_k_packed_f32(&stream, wp, xp, op, m, fk)
                        }
                        ck::CudaPackedKind::Iq3_S => {
                            ck::matvec_iq3_s_packed_f32(&stream, wp, xp, op, m, fk)
                        }
                        ck::CudaPackedKind::Mxfp4Ggml => {
                            ck::matvec_mxfp4g_packed_f32(&stream, wp, xp, op, m, fk)
                        }
                        _ => ck::matvec_q2_k_packed_f32(&stream, wp, xp, op, m, fk),
                    };
                }
                off += m;
            }
            sep.and_then(|()| {
                let f = ck::matvec_gen_multi_f32(&stream, fmt, &mats, xp, fk)?;
                let a = ck::matvec_gen_accum_f32(
                    &stream,
                    fmt,
                    bufs[0].as_ref().unwrap().as_ptr(),
                    xp,
                    ab.as_mut_ptr() as *mut f32,
                    shapes[0],
                    fk,
                )?;
                Ok((f, a))
            })
        };
        match res {
            Err(e) => {
                cu_emit(name, "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Ok((false, _)) | Ok((_, false)) => {
                cu_emit(
                    name,
                    "SKIP",
                    "fusion off / not applicable (RUSTLLAMA_MMVQ_FUSE=0)",
                );
                *counts.entry("SKIP").or_default() += 1;
            }
            Ok((true, true)) => {
                let fused = cu_download_f32(&fo, total);
                let sep = cu_download_f32(&so, total);
                let acc = cu_download_f32(&ab, shapes[0]);
                let ndiff = fused
                    .iter()
                    .zip(&sep)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let adiff = acc
                    .iter()
                    .zip(base.iter().zip(&sep))
                    .filter(|(a, (b, s))| a.to_bits() != (*b + *s).to_bits())
                    .count();
                if ndiff != 0 || adiff != 0 {
                    cu_emit(
                        name,
                        "MISCOMPUTE",
                        &format!(
                            "{ndiff}/{total} fused differ from separate, {adiff}/{} accum \
                             differ from matvec + add",
                            shapes[0]
                        ),
                    );
                    *counts.entry("MISCOMPUTE").or_default() += 1;
                } else {
                    cu_grade(name, &sep, &cpu_all, 0.999, 0.02, &mut counts);
                }
            }
        }
    }

    // ---- The generic MMVQ family beside Q4_K / Q5_K: one fused q/k/v launch ----
    // IQ3_M / Q2_K / Q3_K_M / IQ4_XS models' q and k are a generic-family format and their v
    // Q4_K or Q5_K: the fused launch (matvec_gen_mixed_multi_f32) must give every row the
    // bits of its separate matvec — the v rows the Q4_K / Q5_K MMVQ kernel's — and the rows
    // are graded vs the CPU reference. 97 v rows (a one-row tail block at 2 rows a block);
    // K = 2560 (5 warps a block: the Q4_K / Q5_K body on 4, the fifth adding zeros) and
    // 9728 (4 warps).
    for &(dt, vt, fk) in &[
        ("q2_k", "q4_k", 2560usize),
        ("q2_k", "q4_k", 9728),
        ("iq3_s", "q4_k", 2560),
        ("q3_k", "q4_k", 2560),
        ("q3_k", "q5_k", 2560),
        ("iq4_xs", "q5_k", 2560),
        ("q4_0", "q4_k", 2560),
    ] {
        let name = format!("matvec:gen_mmvq_mixed:{dt}+{vt}@{fk}");
        let name = name.as_str();
        let kind_of = |s: &str| match s {
            "q4_0" => ck::CudaPackedKind::Q4_0,
            "iq4_xs" => ck::CudaPackedKind::Iq4_Xs,
            "q3_k" => ck::CudaPackedKind::Q3_K,
            "iq3_s" => ck::CudaPackedKind::Iq3_S,
            "q4_k" => ck::CudaPackedKind::Q4_K,
            "q5_k" => ck::CudaPackedKind::Q5_K,
            _ => ck::CudaPackedKind::Q2_K,
        };
        if !ck::gen_mmvq_on() {
            cu_emit(name, "SKIP", "generic MMVQ off (RUSTLLAMA_QX_MMVQ=0)");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        }
        let shapes: [(&str, usize); 3] = [(dt, 193), (dt, 64), (vt, 97)];
        let x = gen_x(fk, 5757);
        let mut ws = Vec::new();
        let mut cpu_all = Vec::new();
        for (si, &(t, m)) in shapes.iter().enumerate() {
            let layout = LAYOUTS.iter().find(|l| l.name == t).expect("layout");
            let w = gen_quant_bytes(layout, m, fk, 0xBEEF ^ (si as u32 * 7919));
            let mut r = vec![0f32; m];
            cpu_matvec_for(t)(&w, &x, &mut r, m, fk);
            cpu_all.extend_from_slice(&r);
            ws.push(w);
        }
        let total: usize = shapes.iter().map(|s| s.1).sum();
        let bufs: Vec<_> = ws
            .iter()
            .map(|w| ck::CudaDeviceBuffer::from_host(&stream, w))
            .collect();
        let (Some(xb), Some(mut fo), Some(mut so)) = (
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, total * 4),
            ck::CudaDeviceBuffer::alloc(&stream, total * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        if bufs.iter().any(|b| b.is_none()) || !cpu_all.iter().all(|v| v.is_finite()) {
            cu_emit(name, "SKIP", "alloc-or-nonfinite-ref");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        }
        let xp = xb.as_ptr() as *const f32;
        let fp = fo.as_mut_ptr() as *mut f32;
        let sp = so.as_mut_ptr() as *mut f32;
        let mut mats = Vec::new();
        let mut off = 0usize;
        // SAFETY: every weight buffer is (m, fk) of its kind; fo/so hold `total` f32s; all
        // live on `stream`. Separate + fused write disjoint row ranges.
        let res = unsafe {
            let mut sep: Result<(), ck::CudaError> = Ok(());
            for (si, &(t, m)) in shapes.iter().enumerate() {
                let wp = bufs[si].as_ref().unwrap().as_ptr();
                let op = sp.add(off);
                mats.push((kind_of(t), wp, fp.add(off), m));
                if sep.is_ok() {
                    sep = match t {
                        "q4_0" => ck::matvec_q4_0_packed_f32(&stream, wp, xp, op, m, fk),
                        "iq4_xs" => ck::matvec_iq4_xs_packed_f32(&stream, wp, xp, op, m, fk),
                        "q3_k" => ck::matvec_q3_k_packed_f32(&stream, wp, xp, op, m, fk),
                        "iq3_s" => ck::matvec_iq3_s_packed_f32(&stream, wp, xp, op, m, fk),
                        "q4_k" => ck::matvec_q4_k_packed_f32(&stream, wp, xp, op, m, fk),
                        "q5_k" => ck::matvec_q5_k_packed_f32(&stream, wp, xp, op, m, fk),
                        _ => ck::matvec_q2_k_packed_f32(&stream, wp, xp, op, m, fk),
                    };
                }
                off += m;
            }
            sep.and_then(|()| ck::matvec_gen_mixed_multi_f32(&stream, &mats, xp, fk))
        };
        match res {
            Err(e) => {
                cu_emit(name, "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Ok(false) => {
                cu_emit(
                    name,
                    "SKIP",
                    "fusion off / not applicable (RUSTLLAMA_MMVQ_FUSE=0, Q4_K / Q5_K rows env)",
                );
                *counts.entry("SKIP").or_default() += 1;
            }
            Ok(true) => {
                let fused = cu_download_f32(&fo, total);
                let sep = cu_download_f32(&so, total);
                let ndiff = fused
                    .iter()
                    .zip(&sep)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                if ndiff != 0 {
                    cu_emit(
                        name,
                        "MISCOMPUTE",
                        &format!("{ndiff}/{total} fused differ from separate"),
                    );
                    *counts.entry("MISCOMPUTE").or_default() += 1;
                } else {
                    cu_grade(name, &sep, &cpu_all, 0.999, 0.02, &mut counts);
                }
            }
        }
    }

    // ---- Generic-format W8A8 decode matvecs (verdict matvec:gen_w8a8:<fmt>, LOSSY +
    // perf-gated) ----
    // Q3_K / Q2_K / IQ3_S decode matvecs over int8 activations, one scale a 128 (each lane's 16
    // weights of a super-block lie in one 128-half, so a row's super-block is one integer dot),
    // and the int8-only IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ1_M ones (their row-dot
    // kernels where off). Graded and timed per format with only its bit of the backend mask
    // set (`gen_w8a8_probe`); the mask the dispatch pushed is restored after each.
    {
        let saved_mask = ck::gen_w8a8_mask();
        for &(dt, fmt_bit) in &[
            ("q3_k", 6u32),
            ("q2_k", 7),
            ("iq3_s", 8),
            ("iq3_xxs", 9),
            ("iq2_xxs", 10),
            ("iq2_xs", 11),
            ("iq2_s", 12),
            ("iq1_s", 13),
            ("iq1_m", 14),
            ("nvfp4g", 15),
        ] {
            let name = format!("{}{dt}", rustllama_tuner::VERDICT_MATVEC_GEN_W8A8_PREFIX);
            if !ck::gen_mmvq_on() || std::env::var_os("RUSTLLAMA_QX_W8A8").is_some() {
                cu_emit(
                    &name,
                    "SKIP",
                    "generic MMVQ off or RUSTLLAMA_QX_W8A8 pinned",
                );
                *counts.entry("SKIP").or_default() += 1;
                continue;
            }
            let (verdict, detail) = gen_w8a8_probe(&stream, dt, fmt_bit);
            ck::set_gen_w8a8_mask(saved_mask);
            *counts.entry(verdict).or_default() += 1;
            cu_emit(&name, verdict, &detail);
        }
    }

    // ---- Q8_0 MMVQ: fused multi launch + the residual-accumulating form ----
    // Q8_0 models' q/k/v run as ONE launch of the Q8_0 MMVQ body (matvec_q80_multi_f32):
    // it must be BIT-IDENTICAL to the separate Q8_0 matvecs (same per-row body and rows a
    // block) and graded vs the CPU reference; the FFN down's `out += W·x` form must equal
    // the plain matvec's output added to the old values (one f32 add, so exactly). K =
    // 1056 (33 blocks a row: every other row starts 2 bytes off a word, so both load
    // alignments run) and 193 rows (a tail block of one row).
    'q80_multi: {
        let name = "matvec:q8_0_mmvq_multi";
        const FK: usize = 1056;
        let shapes: [usize; 3] = [193, 64, 96];
        let layout = LAYOUTS.iter().find(|l| l.name == "q8_0").expect("layout");
        let x = gen_x(FK, 4343);
        let mut ws = Vec::new();
        let mut cpu_all = Vec::new();
        for (si, &m) in shapes.iter().enumerate() {
            let w = gen_quant_bytes(layout, m, FK, 0xBEEF ^ (si as u32 * 7919));
            let mut r = vec![0f32; m];
            cpu_matvec_for("q8_0")(&w, &x, &mut r, m, FK);
            cpu_all.extend_from_slice(&r);
            ws.push(w);
        }
        let total: usize = shapes.iter().sum();
        let base = gen_x(shapes[0], 4344);
        let bufs: Vec<_> = ws
            .iter()
            .map(|w| ck::CudaDeviceBuffer::from_host(&stream, w))
            .collect();
        let (Some(xb), Some(mut fo), Some(mut so), Some(mut ab)) = (
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, total * 4),
            ck::CudaDeviceBuffer::alloc(&stream, total * 4),
            cu_upload_f32(&stream, &base),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            break 'q80_multi;
        };
        if bufs.iter().any(|b| b.is_none()) || !cpu_all.iter().all(|v| v.is_finite()) {
            cu_emit(name, "SKIP", "alloc-or-nonfinite-ref");
            *counts.entry("SKIP").or_default() += 1;
            break 'q80_multi;
        }
        let xp = xb.as_ptr() as *const f32;
        let fp = fo.as_mut_ptr() as *mut f32;
        let sp = so.as_mut_ptr() as *mut f32;
        let mut mats = Vec::new();
        let mut off = 0usize;
        // SAFETY: every weight buffer is (m, FK) Q8_0; fo/so hold `total` f32s, ab
        // shapes[0]; all live on `stream`. Separate + fused write disjoint row ranges.
        let res = unsafe {
            let mut sep: Result<(), ck::CudaError> = Ok(());
            for (si, &m) in shapes.iter().enumerate() {
                let wp = bufs[si].as_ref().unwrap().as_ptr();
                mats.push((wp, fp.add(off), m));
                if sep.is_ok() {
                    sep = ck::matvec_q8_0_packed_f32(&stream, wp, xp, sp.add(off), m, FK);
                }
                off += m;
            }
            sep.and_then(|()| {
                let f = ck::matvec_q80_multi_f32(&stream, &mats, xp, FK)?;
                let a = ck::matvec_q8_0_accum_f32(
                    &stream,
                    bufs[0].as_ref().unwrap().as_ptr(),
                    xp,
                    ab.as_mut_ptr() as *mut f32,
                    shapes[0],
                    FK,
                )?;
                Ok((f, a))
            })
        };
        match res {
            Err(e) => {
                cu_emit(name, "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Ok((false, _)) | Ok((_, false)) => {
                cu_emit(
                    name,
                    "SKIP",
                    "Q8_0 MMVQ / fusion off (RUSTLLAMA_Q80_MMVQ=0 / RUSTLLAMA_MMVQ_FUSE=0)",
                );
                *counts.entry("SKIP").or_default() += 1;
            }
            Ok((true, true)) => {
                let fused = cu_download_f32(&fo, total);
                let sep = cu_download_f32(&so, total);
                let acc = cu_download_f32(&ab, shapes[0]);
                let ndiff = fused
                    .iter()
                    .zip(&sep)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let adiff = acc
                    .iter()
                    .zip(base.iter().zip(&sep))
                    .filter(|(a, (b, s))| a.to_bits() != (*b + *s).to_bits())
                    .count();
                if ndiff != 0 || adiff != 0 {
                    cu_emit(
                        name,
                        "MISCOMPUTE",
                        &format!(
                            "{ndiff}/{total} fused differ from separate, {adiff}/{} accum \
                             differ from matvec + add",
                            shapes[0]
                        ),
                    );
                    *counts.entry("MISCOMPUTE").or_default() += 1;
                } else {
                    cu_grade(name, &sep, &cpu_all, 0.999, 0.02, &mut counts);
                }
            }
        }
    }

    // ---- Fused multi-matrix MMVQ, W4A8 flavor (int8 activations on the Q4_K rows) ----
    // The graph decode runs q/k/v + gate/up through this when the `matvec:q4_k_w4a8`
    // verdict is on: one int8 quant pass of the shared input, Q4_K rows via the DP4A
    // body, Q6_K rows f32. Required BIT-IDENTICAL to the separate launches of the
    // same flavor (W4A8 for Q4_K, f32 MMVQ for Q6_K), and graded vs the FAIR reference
    // (int8-activation round-trip for the Q4_K rows, raw x for the Q6_K rows).
    'mmvq_multi_w4a8: {
        let name = "matvec:mmvq_multi_w4a8";
        const FK: usize = 2560;
        let shapes: [(&str, usize); 3] = [("q4_k", 192), ("q4_k", 64), ("q6_k", 64)];
        let x = gen_x(FK, 4242);
        let xr = int8_act_roundtrip(&x);
        let mut ws = Vec::new();
        let mut cpu_all = Vec::new();
        for (si, &(dt, m)) in shapes.iter().enumerate() {
            let layout = LAYOUTS.iter().find(|l| l.name == dt).expect("layout");
            let w = gen_quant_bytes(layout, m, FK, 0xFACE ^ (si as u32 * 7919));
            let mut r = vec![0f32; m];
            let xin = if dt == "q4_k" { &xr } else { &x };
            cpu_matvec_for(dt)(&w, xin, &mut r, m, FK);
            cpu_all.extend_from_slice(&r);
            ws.push(w);
        }
        let total: usize = shapes.iter().map(|s| s.1).sum();
        let bufs: Vec<_> = ws
            .iter()
            .map(|w| ck::CudaDeviceBuffer::from_host(&stream, w))
            .collect();
        let (Some(xb), Some(mut fo), Some(mut so)) = (
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, total * 4),
            ck::CudaDeviceBuffer::alloc(&stream, total * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            break 'mmvq_multi_w4a8;
        };
        if bufs.iter().any(|b| b.is_none()) || !cpu_all.iter().all(|v| v.is_finite()) {
            cu_emit(name, "SKIP", "alloc-or-nonfinite-ref");
            *counts.entry("SKIP").or_default() += 1;
            break 'mmvq_multi_w4a8;
        }
        let xp = xb.as_ptr() as *const f32;
        let fp = fo.as_mut_ptr() as *mut f32;
        let sp = so.as_mut_ptr() as *mut f32;
        let mut mats = Vec::new();
        let mut off = 0usize;
        // SAFETY: as the f32 probe above — (m, FK) packed weights, `total`-f32 outputs,
        // all live on `stream`; separate + fused write disjoint row ranges.
        let res = unsafe {
            let mut sep: Result<(), ck::CudaError> = Ok(());
            for (si, &(dt, m)) in shapes.iter().enumerate() {
                let wp = bufs[si].as_ref().unwrap().as_ptr();
                mats.push((dt == "q6_k", wp, fp.add(off), m));
                if sep.is_ok() {
                    sep = if dt == "q6_k" {
                        ck::matvec_q6_k_packed_f32(&stream, wp, xp, sp.add(off), m, FK)
                    } else {
                        ck::matvec_q4_k_w4a8(&stream, wp, xp, sp.add(off), m, FK)
                    };
                }
                off += m;
            }
            sep.and_then(|()| ck::matvec_mmvq_multi(&stream, &mats, xp, FK, true))
        };
        match res {
            Err(e) => {
                cu_emit(name, "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Ok(false) => {
                cu_emit(name, "SKIP", "fusion-disabled (RUSTLLAMA_MMVQ_FUSE=0)");
                *counts.entry("SKIP").or_default() += 1;
            }
            Ok(true) => {
                let fused = cu_download_f32(&fo, total);
                let sep = cu_download_f32(&so, total);
                let ndiff = fused
                    .iter()
                    .zip(&sep)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                if ndiff != 0 {
                    cu_emit(
                        name,
                        "MISCOMPUTE",
                        &format!("{ndiff}/{total} differ from separate W4A8/MMVQ"),
                    );
                    *counts.entry("MISCOMPUTE").or_default() += 1;
                } else {
                    cu_grade(name, &fused, &cpu_all, 0.999, 0.05, &mut counts);
                }
            }
        }
    }

    // ---- Q4_K / Q6_K accumulate matvec (FFN down residual fold) ----
    // out += W·x must equal (init + base matvec), BIT-FOR-BIT (the dot is unchanged; only
    // the store adds instead of sets). Validates the decode_fuse_final_add fold.
    for dt in ["q4_k", "q6_k"] {
        let name = format!("matvec:{dt}_accum");
        let layout = LAYOUTS.iter().find(|l| l.name == dt).expect("layout");
        let x = gen_x(MV_K, 909);
        let Some((w, _)) = finite_ref(layout, cpu_matvec_for(dt), &x) else {
            cu_emit(&name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let init = gen_x(MV_M, 707); // the pre-existing residual in `out`
        let (Some(wb), Some(xb), Some(mut ob), Some(mut oacc)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, MV_M * 4),
            cu_upload_f32(&stream, &init),
        ) else {
            cu_emit(&name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: wb (M,K) packed, xb (K) f32, ob/oacc (M) f32, all live on `stream`.
        let res = unsafe {
            let (wp, xp) = (wb.as_ptr(), xb.as_ptr() as *const f32);
            let base = if dt == "q4_k" {
                ck::matvec_q4_k_packed_f32(&stream, wp, xp, ob.as_mut_ptr() as *mut f32, MV_M, MV_K)
            } else {
                ck::matvec_q6_k_packed_f32(&stream, wp, xp, ob.as_mut_ptr() as *mut f32, MV_M, MV_K)
            };
            base.and_then(|()| {
                if dt == "q4_k" {
                    ck::matvec_q4_k_accum_f32(
                        &stream,
                        wp,
                        xp,
                        oacc.as_mut_ptr() as *mut f32,
                        MV_M,
                        MV_K,
                    )
                } else {
                    ck::matvec_q6_k_accum_f32(
                        &stream,
                        wp,
                        xp,
                        oacc.as_mut_ptr() as *mut f32,
                        MV_M,
                        MV_K,
                    )
                }
            })
        };
        match res {
            Err(e) => {
                cu_emit(&name, "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Ok(false) => {
                cu_emit(&name, "SKIP", "accum path unavailable (MMVQ off)");
                *counts.entry("SKIP").or_default() += 1;
            }
            Ok(true) => {
                let base = cu_download_f32(&ob, MV_M);
                let acc = cu_download_f32(&oacc, MV_M);
                let ndiff = (0..MV_M)
                    .filter(|&i| acc[i].to_bits() != (init[i] + base[i]).to_bits())
                    .count();
                let key: &'static str = if ndiff == 0 { "OK" } else { "MISCOMPUTE" };
                *counts.entry(key).or_default() += 1;
                cu_emit(&name, key, &format!("{ndiff}/{MV_M} != init+base"));
            }
        }
    }

    // ---- iq3_xxs per-weight divergence diagnostic (multi-block) ----
    // iq3_xxs miscomputes on-device though its arithmetic matches the CPU/SYCL
    // reference. A single-block (K=256) sweep MATCHES, but the full matvec
    // (K=2048, 8 blocks/row) diverges — so the defect is multi-block (per-block
    // byte / x offset, or weight-value-dependent). Probe M=1, K=2048 with
    // unit-vector inputs x=e_j ⇒ out[0] = weight j; the weight spans 8 blocks,
    // each with d=f16(1.0) and per-block-varied grid/sign bytes. Dump the first
    // divergent weights with their decoded (block / ib32 / l / grid1-or-2 /
    // byte) so the pattern is obvious (e.g. "only block≥1" = an offset bug, or
    // "specific grid index" = a value bug). CPU ref via the matvec probe's path.
    {
        let name = "iq3_xxs:perweight";
        let cpu = cpu_matvec_for("iq3_xxs");
        const NB: usize = 8; // blocks per row
        const K: usize = NB * 256; // 2048
        let mut w = vec![0u8; NB * 98];
        for b in 0..NB {
            let o = b * 98;
            w[o] = 0x00;
            w[o + 1] = 0x3c; // f16 1.0
            for i in 0..64 {
                w[o + 2 + i] = ((b * 31 + i * 7 + 3) & 0xff) as u8;
            }
            for i in 0..32 {
                w[o + 66 + i] = ((b * 17 + i * 13 + 5) & 0xff) as u8;
            }
        }
        match (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            ck::CudaDeviceBuffer::alloc(&stream, 4),
        ) {
            (Some(wb), Some(mut ob)) => {
                let mut diverged: Vec<(usize, f32, f32)> = Vec::new();
                for j in 0..K {
                    let mut xj = vec![0f32; K];
                    xj[j] = 1.0;
                    let mut cpu_out = [0f32; 1];
                    cpu(&w, &xj, &mut cpu_out, 1, K);
                    let Some(xb) = cu_upload_f32(&stream, &xj) else {
                        continue;
                    };
                    let ok = unsafe {
                        ck::matvec_iq3_xxs_packed_f32(
                            &stream,
                            wb.as_ptr(),
                            xb.as_ptr() as *const f32,
                            ob.as_mut_ptr() as *mut f32,
                            1,
                            K,
                        )
                    };
                    if ok.is_err() {
                        continue;
                    }
                    let gpu = cu_download_f32(&ob, 1)[0];
                    let c = cpu_out[0];
                    let denom = c.abs().max(1e-6);
                    if (gpu - c).abs() / denom > 1e-3 {
                        diverged.push((j, c, gpu));
                    }
                }
                if diverged.is_empty() {
                    cu_emit(name, "OK", &format!("all {K} weights match ({NB} blocks)"));
                    *counts.entry("OK").or_default() += 1;
                } else {
                    // Per-block divergence histogram so "only block≥1" is obvious.
                    let mut per_block = [0usize; NB];
                    for &(j, _, _) in &diverged {
                        per_block[j / 256] += 1;
                    }
                    cu_emit(
                        name,
                        "MISCOMPUTE",
                        &format!(
                            "{} / {K} weights diverge; per-block {:?}",
                            diverged.len(),
                            per_block
                        ),
                    );
                    *counts.entry("MISCOMPUTE").or_default() += 1;
                    for &(j, c, g) in diverged.iter().take(24) {
                        let blk = j / 256;
                        let p = j % 256;
                        let ib32 = p / 32;
                        let pp = p % 32;
                        let l = pp / 8;
                        let pl = pp % 8;
                        let which = if pl < 4 { "g1" } else { "g2" };
                        let byte = pl % 4;
                        println!(
                            "      w[{j:>4}] cpu={c:+.4} gpu={g:+.4}  (blk={blk} ib32={ib32} l={l} {which} byte={byte})"
                        );
                    }
                }
            }
            _ => {
                cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
        }
    }

    // ---- Batched (prefill) packed matvecs ----
    // The CUDA batched kernels (`matvec_<fmt>_packed_f32_batched`, the N-lifted
    // prefill twins) run during prefill for every non-Q4_K format (and Q4_K
    // when the GEMM gate doesn't hold) but were NEVER graded — the matvec loop
    // above only exercises the single-row kernels, and the SYCL `matvecb:` probe
    // is SYCL-only. Grade the same 17 formats batched here: [N,M] GPU output vs
    // the CPU reference run per-row. (Q4_K's prefill GEMM is graded separately as
    // `gemm:q4_k_f32`; this grades the generic batched matvec path.)
    for dtype in [
        "ptq1_0", "q8_0", "q4_k", "q6_k", "mxfp4", "mxfp6", "mxfp8", "q5_k", "iq4_nl", "iq4_xs",
        "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "q4_0", "q5_0", "q4_1",
        "q5_1", "q2_k", "q3_k", "q8_k", "pq2_0",
    ] {
        let name = format!("matvecb:{dtype}");
        let layout = LAYOUTS.iter().find(|l| l.name == dtype).expect("layout");
        let cpu = cpu_matvec_for(dtype);
        let x = gen_x(MV_N * MV_K, 42);
        // Pick a weight whose row-0 CPU output is finite, then run the CPU
        // reference for all N rows (mirrors the SYCL batched probe).
        let Some((w, _)) = finite_ref(layout, cpu, &x[0..MV_K]) else {
            cu_emit(&name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let mut cpu_out = vec![0f32; MV_N * MV_M];
        for row in 0..MV_N {
            cpu(
                &w,
                &x[row * MV_K..(row + 1) * MV_K],
                &mut cpu_out[row * MV_M..(row + 1) * MV_M],
                MV_M,
                MV_K,
            );
        }
        if !cpu_out.iter().all(|v| v.is_finite()) {
            cu_emit(&name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        }
        let (Some(wb), Some(xb), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, MV_N * MV_M * 4),
        ) else {
            cu_emit(&name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: w (M,K), x (N,K), o (N,M) are live device buffers on `stream`;
        // each batched wrapper derives extents from (M,K,N) and synchronizes.
        let res = unsafe {
            let w = wb.as_ptr();
            let x = xb.as_ptr() as *const f32;
            let o = ob.as_mut_ptr() as *mut f32;
            match dtype {
                "ptq1_0" => {
                    ck::matvec_ptq1_0_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N)
                }
                "q8_0" => ck::matvec_q8_0_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "q4_k" => ck::matvec_q4_k_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "q6_k" => ck::matvec_q6_k_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "mxfp4" => ck::matvec_mxfp4_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "mxfp6" => ck::matvec_mxfp6_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "mxfp8" => ck::matvec_mxfp8_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "q5_k" => ck::matvec_q5_k_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "iq4_nl" => {
                    ck::matvec_iq4_nl_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N)
                }
                "iq4_xs" => {
                    ck::matvec_iq4_xs_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N)
                }
                "iq1_s" => ck::matvec_iq1_s_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "iq1_m" => ck::matvec_iq1_m_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "iq2_xxs" => {
                    ck::matvec_iq2_xxs_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N)
                }
                "iq2_xs" => {
                    ck::matvec_iq2_xs_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N)
                }
                "iq2_s" => ck::matvec_iq2_s_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "iq3_xxs" => {
                    ck::matvec_iq3_xxs_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N)
                }
                "iq3_s" => ck::matvec_iq3_s_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "q4_0" => ck::matvec_q4_0_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "q5_0" => ck::matvec_q5_0_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "q4_1" => ck::matvec_q4_1_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "q5_1" => ck::matvec_q5_1_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "q2_k" => ck::matvec_q2_k_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "q3_k" => ck::matvec_q3_k_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "q8_k" => ck::matvec_q8_k_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                "pq2_0" => ck::matvec_pq2_0_packed_f32_batched(&stream, w, x, o, MV_M, MV_K, MV_N),
                _ => unreachable!(),
            }
        };
        match res {
            Err(e) => {
                cu_emit(&name, "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Ok(()) => cu_grade(
                &name,
                &cu_download_f32(&ob, MV_N * MV_M),
                &cpu_out,
                0.999,
                0.02,
                &mut counts,
            ),
        }
    }

    // ---- Fused gate+up matvec (decode) ----
    // One launch computes gate_out + up_out, reusing each format's row_dot — so
    // bit-exact to the single matvec. Grades the concatenated [gate; up] output
    // against two independent CPU matvecs (distinct gate/up weights), confirming
    // the dual-output write + the fusion wiring. Same 14 formats as SYCL.
    for dtype in [
        "q8_0", "q4_k", "q6_k", "q5_k", "iq4_nl", "iq4_xs", "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs",
        "iq2_s", "iq3_xxs", "iq3_s", "ptq1_0",
    ] {
        let name = format!("fused:{dtype}");
        let layout = LAYOUTS.iter().find(|l| l.name == dtype).expect("layout");
        let x = gen_x(MV_K, 44);
        let cpu = cpu_matvec_for(dtype);
        let Some((wg, cpu_g)) = finite_ref(layout, cpu, &x) else {
            cu_emit(&name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        // Second, distinct weight for `up`.
        let wu = gen_quant_bytes(layout, MV_M, MV_K, 0xBEEF0007);
        let mut cpu_u = vec![0f32; MV_M];
        cpu(&wu, &x, &mut cpu_u, MV_M, MV_K);
        if !cpu_u.iter().all(|v| v.is_finite()) {
            cu_emit(&name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        }
        let (Some(gwb), Some(uwb), Some(xb), Some(mut gob), Some(mut uob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &wg),
            ck::CudaDeviceBuffer::from_host(&stream, &wu),
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, MV_M * 4),
            ck::CudaDeviceBuffer::alloc(&stream, MV_M * 4),
        ) else {
            cu_emit(&name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: five live device buffers on `stream` sized for (M,K)/M; the
        // wrapper synchronizes before returning.
        let res = unsafe {
            let gw = gwb.as_ptr();
            let uw = uwb.as_ptr();
            let xp = xb.as_ptr() as *const f32;
            let go = gob.as_mut_ptr() as *mut f32;
            let uo = uob.as_mut_ptr() as *mut f32;
            match dtype {
                "q8_0" => ck::matvec_q8_0_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K),
                "q4_k" => ck::matvec_q4_k_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K),
                "q6_k" => ck::matvec_q6_k_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K),
                "q5_k" => ck::matvec_q5_k_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K),
                "iq4_nl" => {
                    ck::matvec_iq4_nl_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K)
                }
                "iq4_xs" => {
                    ck::matvec_iq4_xs_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K)
                }
                "iq1_s" => ck::matvec_iq1_s_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K),
                "iq1_m" => ck::matvec_iq1_m_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K),
                "iq2_xxs" => {
                    ck::matvec_iq2_xxs_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K)
                }
                "iq2_xs" => {
                    ck::matvec_iq2_xs_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K)
                }
                "iq2_s" => ck::matvec_iq2_s_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K),
                "iq3_xxs" => {
                    ck::matvec_iq3_xxs_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K)
                }
                "iq3_s" => ck::matvec_iq3_s_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K),
                "ptq1_0" => {
                    ck::matvec_ptq1_0_gate_up_fused(&stream, gw, uw, xp, go, uo, MV_M, MV_K)
                }
                _ => unreachable!(),
            }
        };
        match res {
            Err(e) => {
                cu_emit(&name, "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Ok(()) => {
                let mut got = cu_download_f32(&gob, MV_M);
                got.extend_from_slice(&cu_download_f32(&uob, MV_M));
                let mut refv = cpu_g.clone();
                refv.extend_from_slice(&cpu_u);
                cu_grade(&name, &got, &refv, 0.999, 0.02, &mut counts);
            }
        }
    }

    // ---- C-A: real-MoE-forward coherence (verdict moe:gate_up_coherent:<dtype>) ----
    // CUDA twin of the SYCL coherence probe (WRITE-BLIND — settles on the pod):
    // the per-expert FFN (several experts, non-512 shapes, SwiGLU, routing sum)
    // graded FUSED ≡ SEPARATE two-matvec ≡ CPU. `accel::moe_gate_up_fused_enabled`
    // ANDs this with the bare `fused:` parity above, so a generic-GEMM pass alone
    // cannot re-enable the 2026-09-06 incident path.
    for dtype in [
        "q8_0", "q4_k", "q6_k", "q5_k", "iq4_nl", "iq4_xs", "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs",
        "iq2_s", "iq3_xxs", "iq3_s", "ptq1_0",
    ] {
        let name = format!("moe:gate_up_coherent:{dtype}");
        let layout = LAYOUTS.iter().find(|l| l.name == dtype).expect("layout");
        let cpu = cpu_matvec_for(dtype);
        let mut worst_cos_cpu = 1.0f64;
        let mut worst_rel_cpu = 0.0f64;
        let mut worst_cos_sep = 1.0f64;
        let mut worst_rel_sep = 0.0f64;
        let mut failed: Option<(&'static str, String)> = None;
        'shapes: for (si, &(m, k)) in MOE_COH_SHAPES.iter().enumerate() {
            let x = gen_x(k, 0x5EED_0001 ^ (si as u32).wrapping_mul(7919));
            let Some(xb) = cu_upload_f32(&stream, &x) else {
                failed = Some(("KERNEL_ERR", "device-alloc-failed(x)".into()));
                break 'shapes;
            };
            let mut inter_cpu = vec![0f32; m];
            let mut inter_sep = vec![0f32; m];
            let mut inter_fused = vec![0f32; m];
            for e in 0..MOE_COH_EXPERTS {
                let w_route = MOE_COH_ROUTE_W[e];
                let sg = 0xC0DE_0000u32 ^ ((si * 97 + e * 13) as u32);
                let su = 0xBEEF_0000u32 ^ ((si * 131 + e * 17) as u32);
                let Some((wg, cpu_g)) = coh_gen_finite(layout, cpu, m, k, &x, sg) else {
                    failed = Some(("SKIP", "no-finite-reference(gate)".into()));
                    break 'shapes;
                };
                let Some((wu, cpu_u)) = coh_gen_finite(layout, cpu, m, k, &x, su) else {
                    failed = Some(("SKIP", "no-finite-reference(up)".into()));
                    break 'shapes;
                };
                let (
                    Some(gwb),
                    Some(uwb),
                    Some(mut sg_o),
                    Some(mut su_o),
                    Some(mut fg_o),
                    Some(mut fu_o),
                ) = (
                    ck::CudaDeviceBuffer::from_host(&stream, &wg),
                    ck::CudaDeviceBuffer::from_host(&stream, &wu),
                    ck::CudaDeviceBuffer::alloc(&stream, m * 4),
                    ck::CudaDeviceBuffer::alloc(&stream, m * 4),
                    ck::CudaDeviceBuffer::alloc(&stream, m * 4),
                    ck::CudaDeviceBuffer::alloc(&stream, m * 4),
                )
                else {
                    failed = Some(("KERNEL_ERR", "device-alloc-failed(expert)".into()));
                    break 'shapes;
                };
                // SAFETY: live device buffers on `stream` sized (M,K)/(M); each
                // wrapper synchronizes before returning.
                let res = unsafe {
                    let gw = gwb.as_ptr();
                    let uw = uwb.as_ptr();
                    let xp = xb.as_ptr() as *const f32;
                    let sgo = sg_o.as_mut_ptr() as *mut f32;
                    let suo = su_o.as_mut_ptr() as *mut f32;
                    let fgo = fg_o.as_mut_ptr() as *mut f32;
                    let fuo = fu_o.as_mut_ptr() as *mut f32;
                    cuda_coh_matvec(dtype, &stream, gw, xp, sgo, m, k)
                        .and_then(|()| cuda_coh_matvec(dtype, &stream, uw, xp, suo, m, k))
                        .and_then(|()| cuda_coh_fused(dtype, &stream, gw, uw, xp, fgo, fuo, m, k))
                };
                if let Err(e_) = res {
                    failed = Some(("KERNEL_ERR", format!("{e_}")));
                    break 'shapes;
                }
                let sg_out = cu_download_f32(&sg_o, m);
                let su_out = cu_download_f32(&su_o, m);
                let fg_out = cu_download_f32(&fg_o, m);
                let fu_out = cu_download_f32(&fu_o, m);
                for j in 0..m {
                    inter_cpu[j] += w_route * silu(cpu_g[j]) * cpu_u[j];
                    inter_sep[j] += w_route * silu(sg_out[j]) * su_out[j];
                    inter_fused[j] += w_route * silu(fg_out[j]) * fu_out[j];
                }
            }
            let (cos_cpu, rel_cpu) = compare(&inter_fused, &inter_cpu);
            let (cos_sep, rel_sep) = compare(&inter_fused, &inter_sep);
            worst_cos_cpu = worst_cos_cpu.min(cos_cpu);
            worst_rel_cpu = worst_rel_cpu.max(rel_cpu);
            worst_cos_sep = worst_cos_sep.min(cos_sep);
            worst_rel_sep = worst_rel_sep.max(rel_sep);
        }
        if let Some((v, detail)) = failed {
            cu_emit(&name, v, &detail);
            *counts.entry(v).or_default() += 1;
            continue;
        }
        let cpu_ok = worst_cos_cpu > 0.999 && worst_rel_cpu < 0.05;
        let sep_ok = worst_cos_sep > 0.9995 && worst_rel_sep < 0.02;
        let verdict = if cpu_ok && sep_ok { "OK" } else { "MISCOMPUTE" };
        cu_emit(
            &name,
            verdict,
            &format!(
                "cos_cpu={worst_cos_cpu:.6} rel_cpu={worst_rel_cpu:.4} \
                 cos_sep={worst_cos_sep:.6} rel_sep={worst_rel_sep:.4}"
            ),
        );
        *counts.entry(verdict).or_default() += 1;
    }

    // ---- Q4_K prefill GEMM (verdict: gemm:q4_k_f32, BIT-EXACT + perf-gated) ----
    // Two-part gate (the GEMM is bit-exact, but it's dispatched FIRST, so it must
    // also be the fastest or it would regress): (1) correctness vs the f32 Q4_K
    // matvec reference at the bit-exact tolerance (0.999/0.02); (2) it must beat
    // the bit-exact batched matvec on a prefill shape, else "SLOW" and the
    // dispatch keeps the existing path. Fail-closed.
    #[allow(clippy::never_loop)]
    for _gemm in 0..1usize {
        const GEMM_N: usize = 8;
        let name = "gemm:q4_k_f32";
        let layout = LAYOUTS.iter().find(|l| l.name == "q4_k").expect("layout");
        let cpu = cpu_matvec_for("q4_k");
        let xb_host: Vec<f32> = gen_x(GEMM_N * MV_K, 2024);
        let Some((w, _)) = finite_ref(layout, cpu, &xb_host[..MV_K]) else {
            cu_emit(name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let mut cpu_out = vec![0f32; GEMM_N * MV_M];
        for r in 0..GEMM_N {
            let mut row = vec![0f32; MV_M];
            cpu(&w, &xb_host[r * MV_K..(r + 1) * MV_K], &mut row, MV_M, MV_K);
            cpu_out[r * MV_M..(r + 1) * MV_M].copy_from_slice(&row);
        }
        let (Some(wb), Some(xbd), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            cu_upload_f32(&stream, &xb_host),
            ck::CudaDeviceBuffer::alloc(&stream, GEMM_N * MV_M * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: three live device buffers on `stream` sized for (N,M)/(N,K);
        // the wrapper synchronizes before returning.
        let res = unsafe {
            ck::gemm_q4_k_f32(
                &stream,
                wb.as_ptr(),
                xbd.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                MV_M,
                MV_K,
                GEMM_N,
            )
        };
        if let Err(e) = res {
            cu_emit(name, "KERNEL_ERR", &format!("{e}"));
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        }
        // (1) Correctness — bit-exact vs the f32 Q4_K matvec reference.
        let (cos, max_rel) = compare(&cu_download_f32(&ob, GEMM_N * MV_M), &cpu_out);
        if !(cos > 0.999 && max_rel < 0.02) {
            cu_emit(
                name,
                "MISCOMPUTE",
                &format!("cos={cos:.6} max_rel={max_rel:.4}"),
            );
            *counts.entry("MISCOMPUTE").or_default() += 1;
            continue;
        }
        // (2) Performance — the GEMM is dispatched FIRST, so enable it only if it
        // beats the bit-exact batched matvec on a prefill shape; otherwise "SLOW"
        // (decided off) and the existing path runs.
        const PM: usize = 2048;
        const PK: usize = 4096;
        const PN: usize = 512; // the real prefill chunk — a GEMM needs the batch
        const WARMUP: usize = 3;
        const ITERS: usize = 20;
        let wp = gen_quant_bytes(layout, PM, PK, 0xF00D);
        let xp: Vec<f32> = gen_x(PN * PK, 91);
        let (Some(wpb), Some(xpb), Some(mut opb)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &wp),
            cu_upload_f32(&stream, &xp),
            ck::CudaDeviceBuffer::alloc(&stream, PN * PM * 4),
        ) else {
            cu_emit(name, "SLOW", "perf-shape device alloc failed");
            *counts.entry("SLOW").or_default() += 1;
            continue;
        };
        let (wptr, xptr, optr) = (
            wpb.as_ptr(),
            xpb.as_ptr() as *const f32,
            opb.as_mut_ptr() as *mut f32,
        );
        // SAFETY: live device buffers sized for (PM,PK,PN); each wrapper syncs
        // per call, so the ratios are fair.
        let (t_gemm, t_bit) = unsafe {
            for _ in 0..WARMUP {
                let _ = ck::gemm_q4_k_f32(&stream, wptr, xptr, optr, PM, PK, PN);
                let _ = ck::matvec_q4_k_packed_f32_batched(&stream, wptr, xptr, optr, PM, PK, PN);
            }
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::gemm_q4_k_f32(&stream, wptr, xptr, optr, PM, PK, PN);
            }
            let tg = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::matvec_q4_k_packed_f32_batched(&stream, wptr, xptr, optr, PM, PK, PN);
            }
            let tb = t1.elapsed().as_secs_f64();
            (tg, tb)
        };
        let detail = format!(
            "gemm {:.3} vs matvec {:.3} ms/call ({PM}x{PK}x{PN})",
            t_gemm * 1e3 / ITERS as f64,
            t_bit * 1e3 / ITERS as f64,
        );
        if t_gemm < t_bit * 0.95 {
            cu_emit(name, "OK", &detail);
            *counts.entry("OK").or_default() += 1;
        } else {
            cu_emit(name, "SLOW", &detail);
            *counts.entry("SLOW").or_default() += 1;
        }
    }

    // ---- Q8_0 prefill GEMM (verdict: gemm:q8_0_f32, BIT-EXACT + perf-gated) ----
    // The LOSSLESS Q8_0 twin of the `gemm:q4_k_f32` probe. Same two-part gate:
    // (1) correctness vs the f32 Q8_0 matvec reference at the bit-exact tolerance
    // (0.999/0.02 — NO int8 round-trip, the f32 GEMM is lossless); (2) it must beat
    // the Q8_0 f32 BATCHED matvec on a prefill shape, else "SLOW". Dispatched BELOW
    // the lossy int8-TC Q8_0 GEMM, so it is the fast lossless Q8_0 prefill path when
    // the TC GEMM is perf-gated off. Fail-closed. `gemm:q5_0_f32` is the same register-
    // blocked kernel over Q5_0's blocks (the MoE expert down projections of some
    // Q4_K_M quants), graded the same way.
    type GemmFn = unsafe fn(
        &ck::CudaStream,
        *const std::ffi::c_void,
        *const f32,
        *mut f32,
        usize,
        usize,
        usize,
    ) -> Result<(), ck::CudaError>;
    let legacy_gemms: [(&str, &str, GemmFn, GemmFn); 2] = [
        (
            "gemm:q8_0_f32",
            "q8_0",
            ck::gemm_q8_0_f32,
            ck::matvec_q8_0_packed_f32_batched,
        ),
        (
            "gemm:q5_0_f32",
            "q5_0",
            ck::gemm_q5_0_f32,
            ck::matvec_q5_0_packed_f32_batched,
        ),
    ];
    for &(name, lname, gemm_fn, batched_fn) in &legacy_gemms {
        const GEMM_N: usize = 8;
        let layout = LAYOUTS.iter().find(|l| l.name == lname).expect("layout");
        let cpu = cpu_matvec_for(lname);
        let xb_host: Vec<f32> = gen_x(GEMM_N * MV_K, 2025);
        let Some((w, _)) = finite_ref(layout, cpu, &xb_host[..MV_K]) else {
            cu_emit(name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let mut cpu_out = vec![0f32; GEMM_N * MV_M];
        for r in 0..GEMM_N {
            let mut row = vec![0f32; MV_M];
            cpu(&w, &xb_host[r * MV_K..(r + 1) * MV_K], &mut row, MV_M, MV_K);
            cpu_out[r * MV_M..(r + 1) * MV_M].copy_from_slice(&row);
        }
        let (Some(wb), Some(xbd), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            cu_upload_f32(&stream, &xb_host),
            ck::CudaDeviceBuffer::alloc(&stream, GEMM_N * MV_M * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: three live device buffers on `stream` sized for (N,M)/(N,K);
        // the wrapper synchronizes before returning.
        let res = unsafe {
            gemm_fn(
                &stream,
                wb.as_ptr(),
                xbd.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                MV_M,
                MV_K,
                GEMM_N,
            )
        };
        if let Err(e) = res {
            cu_emit(name, "KERNEL_ERR", &format!("{e}"));
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        }
        // (1) Correctness — bit-exact vs the f32 Q8_0 matvec reference.
        let (cos, max_rel) = compare(&cu_download_f32(&ob, GEMM_N * MV_M), &cpu_out);
        if !(cos > 0.999 && max_rel < 0.02) {
            cu_emit(
                name,
                "MISCOMPUTE",
                &format!("cos={cos:.6} max_rel={max_rel:.4}"),
            );
            *counts.entry("MISCOMPUTE").or_default() += 1;
            continue;
        }
        // (2) Performance — the GEMM replaces the re-streaming batched matvec, so
        // enable it only if it beats the Q8_0 f32 batched matvec on a prefill shape;
        // otherwise "SLOW" (decided off) and the existing path runs.
        const PM: usize = 2048;
        const PK: usize = 4096;
        const PN: usize = 512;
        const WARMUP: usize = 3;
        const ITERS: usize = 20;
        let wp = gen_quant_bytes(layout, PM, PK, 0x5A5A);
        let xp: Vec<f32> = gen_x(PN * PK, 73);
        let (Some(wpb), Some(xpb), Some(mut opb)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &wp),
            cu_upload_f32(&stream, &xp),
            ck::CudaDeviceBuffer::alloc(&stream, PN * PM * 4),
        ) else {
            cu_emit(name, "SLOW", "perf-shape device alloc failed");
            *counts.entry("SLOW").or_default() += 1;
            continue;
        };
        let (wptr, xptr, optr) = (
            wpb.as_ptr(),
            xpb.as_ptr() as *const f32,
            opb.as_mut_ptr() as *mut f32,
        );
        // SAFETY: live device buffers sized for (PM,PK,PN); each wrapper syncs
        // per call, so the ratios are fair.
        let (t_gemm, t_bit) = unsafe {
            for _ in 0..WARMUP {
                let _ = gemm_fn(&stream, wptr, xptr, optr, PM, PK, PN);
                let _ = batched_fn(&stream, wptr, xptr, optr, PM, PK, PN);
            }
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = gemm_fn(&stream, wptr, xptr, optr, PM, PK, PN);
            }
            let tg = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = batched_fn(&stream, wptr, xptr, optr, PM, PK, PN);
            }
            let tb = t1.elapsed().as_secs_f64();
            (tg, tb)
        };
        let detail = format!(
            "gemm {:.3} vs matvec {:.3} ms/call ({PM}x{PK}x{PN})",
            t_gemm * 1e3 / ITERS as f64,
            t_bit * 1e3 / ITERS as f64,
        );
        if t_gemm < t_bit * 0.95 {
            cu_emit(name, "OK", &detail);
            *counts.entry("OK").or_default() += 1;
        } else {
            cu_emit(name, "SLOW", &detail);
            *counts.entry("SLOW").or_default() += 1;
        }
    }

    // gemm:moe_grouped — a MoE prefill layer's routed experts in ONE launch per GEMM (every
    // expert's Q4_K gate and up; their Q8_0 / Q5_0 downs) against one launch per expert: the
    // downs to the bit (same arithmetic, same K order), gate/up within the short-batch
    // tolerance (a lone expert's launch may split K), over runs of 0..37 rows (a 16-row
    // tile boundary, a run past it twice). Then perf at a Qwen1.5-MoE layer's shapes, 16
    // experts of ~8 rows (a 128-token prompt's share): on only where grouped is faster.
    {
        let name = "gemm:moe_grouped";
        let mut res: Result<String, (&'static str, String)> = Ok(String::new());
        let mut details: Vec<String> = Vec::new();
        for down in ["q8_0", "q5_0"] {
            match moe_grouped_case(&stream, 512, 384, &[5, 0, 16, 37, 1, 9, 17], down, 0) {
                Ok((gu, dn, _, _, sw)) if gu <= 1e-5 && dn == 0 && sw == 0 => {
                    details.push(format!(
                        "{down}: gate/up within {gu:.1e}, down + SwiGLU epilogue bit-identical"
                    ))
                }
                Ok((gu, dn, _, _, sw)) => {
                    res = Err((
                        "MISCOMPUTE",
                        format!(
                            "{down}: gate/up worst/scale {gu:.3e}, {dn} down / {sw} SwiGLU values differ"
                        ),
                    ));
                    break;
                }
                Err(e) => {
                    res = Err(e);
                    break;
                }
            }
        }
        if res.is_ok() {
            let cnts = [8, 7, 9, 8, 6, 10, 8, 8, 7, 9, 8, 8, 6, 10, 8, 8];
            res = match moe_grouped_case(&stream, 2048, 1408, &cnts, "q5_0", 10) {
                Ok((gu, dn, tp, tg, sw)) if gu <= 1e-5 && dn == 0 && sw == 0 => {
                    let d = format!("{}; grouped {tg:.3} vs per-expert {tp:.3} ms (16 experts x ~8 rows, 2048/1408)", details.join("; "));
                    if tg < tp * 0.95 {
                        Ok(d)
                    } else {
                        Err(("SLOW", d))
                    }
                }
                Ok((gu, dn, _, _, sw)) => Err((
                    "MISCOMPUTE",
                    format!(
                        "2048/1408: gate/up worst/scale {gu:.3e}, {dn} down / {sw} SwiGLU values differ"
                    ),
                )),
                Err(e) => Err(e),
            };
        }
        let (status, detail) = match res {
            Ok(d) => ("OK", d),
            Err((st, d)) => (st, d),
        };
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    }

    // gemm:moe_down_w8a8 — those grouped expert downs on int8 tensor cores, off the raw
    // Q8_0 / Q5_0 blocks (half of them 2 bytes off a word boundary; Q5_0's high bits and
    // -16 offset rebuilt in registers): against the f32 grouped GEMM over int8-round-
    // tripped activations, both kinds, a partial 32-row tile (520 rows) and runs across
    // the 16-row tile boundary. Then perf at a Qwen1.5-MoE layer's shapes with ~32 rows an
    // expert (a 512-token prompt's share): on only where it beats the f32 grouped GEMM.
    {
        let name = rustllama_tuner::VERDICT_GEMM_MOE_DOWN_W8A8;
        let mut res: Result<Vec<String>, (&'static str, String)> = Ok(Vec::new());
        'cases: for (dm, df) in [(512usize, 384usize), (520, 256)] {
            for down in ["q8_0", "q5_0"] {
                match moe_down_w8a8_case(&stream, dm, df, &[5, 0, 16, 37, 1, 9, 17], down, 0) {
                    Ok((cos, w, _, _, 0)) if cos > 0.99999 && w <= 1e-3 => {
                        if let Ok(d) = res.as_mut() {
                            d.push(format!("{down} {dm}x{df}: worst/scale {w:.1e}"));
                        }
                    }
                    Ok((cos, w, _, _, mx)) => {
                        res = Err((
                            "MISCOMPUTE",
                            format!(
                                "{down} {dm}x{df}: cos {cos:.6}, worst/scale {w:.3e}, {mx} differ over 16/24-row records"
                            ),
                        ));
                        break 'cases;
                    }
                    Err(e) => {
                        res = Err(e);
                        break 'cases;
                    }
                }
            }
        }
        let res = res.and_then(|d| {
            let cnts = [
                32, 28, 36, 30, 34, 40, 24, 32, 31, 33, 29, 35, 32, 30, 34, 32,
            ];
            let mut slow = false;
            let mut d = d;
            for down in ["q8_0", "q5_0"] {
                let (cos, w, tf, tw, mx) =
                    moe_down_w8a8_case(&stream, 2048, 1408, &cnts, down, 10)?;
                if !(cos > 0.99999 && w <= 1e-3 && mx == 0) {
                    return Err((
                        "MISCOMPUTE",
                        format!(
                            "{down} 2048x1408: cos {cos:.6}, worst/scale {w:.3e}, {mx} differ over 16/24-row records"
                        ),
                    ));
                }
                slow |= tw >= tf * 0.95;
                d.push(format!(
                    "{down} int8 {tw:.3} vs f32 {tf:.3} ms (16 experts x ~32 rows)"
                ));
            }
            if slow {
                Err(("SLOW", d.join("; ")))
            } else {
                Ok(d.join("; "))
            }
        });
        let (status, detail) = match res {
            Ok(d) => ("OK", d),
            Err((st, d)) => (st, d),
        };
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    }

    // moe:dev_sort — a MoE prefill layer's rows sorted by expert on the device must be the
    // host counting sort exactly: perm, combine, and the tile records (expert id, first
    // row, rows <= 16) followed by empty records — and the expert gate/up launch's two
    // record lists (16- / 24-row, moe_gu_tiles' cut). Skewed picks (a hot expert past
    // several tiles, cold ones absent) over 60 experts, top-4, at 1 / 37 / 512 tokens.
    {
        let name = rustllama_tuner::VERDICT_MOE_DEV_SORT;
        let mut res: Result<String, (&'static str, String)> = Ok(String::new());
        'sort: for n in [1usize, 37, 512] {
            const NE: usize = 60;
            const TK: usize = 4;
            let nk = n * TK;
            let max_tiles = nk.div_ceil(16) + NE;
            // Picks: distinct per row, skewed toward low experts.
            let mut ids = vec![0i32; nk];
            let mut st = 0x9E37_79B9u32 ^ n as u32;
            for r in 0..n {
                let mut j = 0;
                while j < TK {
                    st ^= st << 13;
                    st ^= st >> 17;
                    st ^= st << 5;
                    let u = (st % 97) as usize;
                    let e = (u * u / 97 % NE) as i32;
                    if !ids[r * TK..r * TK + j].contains(&e) {
                        ids[r * TK + j] = e;
                        j += 1;
                    }
                }
            }
            // Host reference.
            let mut start = vec![0usize; NE + 1];
            for &e in &ids {
                start[e as usize + 1] += 1;
            }
            for e in 0..NE {
                start[e + 1] += start[e];
            }
            let (mut perm, mut comb) = (vec![0i32; nk], vec![0i32; nk]);
            let mut fill = start.clone();
            for (i, &e) in ids.iter().enumerate() {
                let row = fill[e as usize];
                fill[e as usize] += 1;
                perm[row] = (i / TK) as i32;
                comb[i] = row as i32;
            }
            let mut tiles: Vec<i32> = Vec::new();
            for e in 0..NE {
                let c = start[e + 1] - start[e];
                let mut r = 0;
                while r < c {
                    let k = (c - r).min(16);
                    tiles.extend_from_slice(&[e as i32, (start[e] + r) as i32, k as i32, 0]);
                    r += k;
                }
            }
            let n_real = tiles.len() / 4;
            tiles.resize(max_tiles * 4, 0);
            const W3: usize = 125;
            // Both cuts: uniform at 1 token, mixed at 37 and 512.
            let uni = n == 1;
            let (m2, m3) = ck::moe_gu_bounds(nk, NE, uni);
            let (mut h2, mut h3) = (Vec::new(), Vec::new());
            let _ = ck::moe_gu_tiles(
                (0..NE).map(|e| (start[e], start[e + 1] - start[e])),
                W3,
                uni,
                &mut h2,
                &mut h3,
            );
            h2.resize(m2 * 16, 0);
            h3.resize(m3 * 16, 0);
            let to_i = |b: &[u8]| -> Vec<i32> {
                b.chunks_exact(4)
                    .map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };
            let (h2, h3) = (to_i(&h2), to_i(&h3));
            let ib = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_ne_bytes()).collect() };
            let (Some(db), Some(pb), Some(cb), Some(tb), Some(g2b), Some(g3b)) = (
                ck::CudaDeviceBuffer::from_host(&stream, &ib(&ids)),
                ck::CudaDeviceBuffer::alloc(&stream, nk * 4),
                ck::CudaDeviceBuffer::alloc(&stream, nk * 4),
                // Pre-filled with junk: the empty records must be written.
                ck::CudaDeviceBuffer::from_host(&stream, &vec![0x5Au8; max_tiles * 16]),
                ck::CudaDeviceBuffer::from_host(&stream, &vec![0x5Au8; m2 * 16]),
                ck::CudaDeviceBuffer::from_host(&stream, &vec![0x5Au8; m3 * 16]),
            ) else {
                res = Err(("KERNEL_ERR", "device-alloc-failed".into()));
                break 'sort;
            };
            // SAFETY: the buffers above, sized for nk picks / max_tiles records.
            let r = unsafe {
                ck::moe_sort_rows(
                    &stream,
                    db.as_ptr() as *const i32,
                    nk,
                    TK,
                    NE,
                    pb.as_ptr() as *mut i32,
                    cb.as_ptr() as *mut i32,
                    tb.as_ptr() as *mut i32,
                    max_tiles,
                    Some((
                        g2b.as_ptr() as *mut i32,
                        m2,
                        g3b.as_ptr() as *mut i32,
                        m3,
                        W3,
                        uni,
                    )),
                )
            };
            if let Err(e) = r {
                res = Err(("KERNEL_ERR", format!("{e}")));
                break 'sort;
            }
            let dl = |b: &ck::CudaDeviceBuffer, len: usize| -> Vec<i32> {
                cu_download_f32(b, len)
                    .iter()
                    .map(|v| v.to_bits() as i32)
                    .collect()
            };
            let (gp, gc, gt) = (dl(&pb, nk), dl(&cb, nk), dl(&tb, max_tiles * 4));
            let (g2, g3) = (dl(&g2b, m2 * 4), dl(&g3b, m3 * 4));
            if gp != perm || gc != comb || gt != tiles || g2 != h2 || g3 != h3 {
                let diff = |a: &[i32], b: &[i32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
                res = Err((
                    "MISCOMPUTE",
                    format!(
                        "{n} tokens: perm {} / comb {} / tile ints {} / gate-up ints {} + {} differ",
                        diff(&gp, &perm),
                        diff(&gc, &comb),
                        diff(&gt, &tiles),
                        diff(&g2, &h2),
                        diff(&g3, &h3)
                    ),
                ));
                break 'sort;
            }
            if let Ok(d) = res.as_mut() {
                d.push_str(&format!("{n} tok exact ({n_real} tiles); "));
            }
        }
        let (status, detail) = match res {
            Ok(d) => ("OK", d),
            Err((st, d)) => (st, d),
        };
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    }

    // gemm:q4_k_group — the grouped Q4_K launch (q/k/v stacked; gate+up with SwiGLU in
    // registers) must give exactly the bits of one launch per matrix (+ silu_mul) — and with
    // the GeGLU activation set (Gemma), of the same launches + gelu_mul. Row
    // counts that are not multiples of the 128- / 64-row tiles and a partial token tile.
    // Up to 48 tokens (the register-direct kernel: 13 / 20 / 27 / 33 / 37 / 48) the stacked
    // q/k/v launch splits K differently from three separate ones, so it is graded to a tight
    // relative tolerance instead of bits, and SwiGLU (not grouped there) is not part of it.
    // Up to 64 tokens a lone matrix runs the K-split direct kernel while the grouped launch is
    // the super-block kernel: the same int8 dots folded in a different f32 order, so 49..64
    // tokens get the same tolerance. The second shape set is a Qwen1.5-MoE layer's: K 2048,
    // q/k/v of 2048 rows each, and a 1408-row expert gate/up (a whole number of 64-row
    // tiles) at the row counts its experts see. The stream-K tail is off here: it splits
    // other tiles of a stacked launch than of the separate ones (gemm:ws_stream_k grades it).
    ck::set_gemm_ws_sk(Some(false));
    let mut grp_detail: Vec<String> = Vec::new();
    let mut grp_fail: Option<(&str, String)> = None;
    let grp_cases: [(usize, usize, [usize; 3], usize); 13] = [
        (200, 2560, [512, 136, 120], 700),
        (13, 2560, [512, 136, 120], 700),
        (20, 2560, [512, 136, 120], 700),
        (27, 2560, [512, 136, 120], 700),
        (446, 2048, [2048, 2048, 2048], 1408),
        (37, 2048, [2048, 2048, 2048], 1408),
        (37, 2560, [512, 136, 120], 700),
        (33, 2048, [2048, 2048, 2048], 1408),
        (48, 2048, [2048, 2048, 2048], 1408),
        (63, 2048, [2048, 2048, 2048], 1408),
        (64, 2048, [2048, 2048, 2048], 1408),
        (100, 2048, [2048, 2048, 2048], 1408),
        (37, 2048, [2048, 2048, 2048], 704),
    ];
    for &(gn, gk, ms, mf) in &grp_cases {
        let short = gn <= 48;
        let tol = gn <= 64;
        let layout = LAYOUTS.iter().find(|l| l.name == "q4_k").expect("layout");
        let x: Vec<f32> = gen_x(gn * gk, 977);
        let wsrc: Vec<Vec<u8>> = ms
            .iter()
            .chain(std::iter::once(&mf))
            .chain(std::iter::once(&mf))
            .enumerate()
            .map(|(i, &m)| gen_quant_bytes(layout, m, gk, 0x6100 + i as u32))
            .collect();
        let verdict: Result<String, (&str, String)>;
        let dev: Option<Vec<ck::CudaDeviceBuffer>> = wsrc
            .iter()
            .map(|w| ck::CudaDeviceBuffer::from_host(&stream, w))
            .collect();
        let xb = cu_upload_f32(&stream, &x);
        let outs: Option<Vec<ck::CudaDeviceBuffer>> = [
            ms[0], ms[1], ms[2], mf, mf, mf, ms[0], ms[1], ms[2], mf, mf, mf,
        ]
        .iter()
        .map(|&m| ck::CudaDeviceBuffer::alloc(&stream, gn * m * 4))
        .collect();
        match (dev, xb, outs) {
            (Some(wd), Some(xb), Some(mut ob)) => {
                let xp = xb.as_ptr() as *const f32;
                let op: Vec<*mut f32> = ob.iter_mut().map(|b| b.as_mut_ptr() as *mut f32).collect();
                // SAFETY: device buffers sized above on `stream`.
                let res = unsafe {
                    (|| -> Result<bool, ck::CudaError> {
                        // Reference: one call per matrix, then silu(gate) * up.
                        for i in 0..3 {
                            ck::gemm_q4_k_w8a8_tc(
                                &stream,
                                wd[i].as_ptr(),
                                xp,
                                op[i],
                                ms[i],
                                gk,
                                gn,
                            )?;
                        }
                        ck::gemm_q4_k_w8a8_tc(&stream, wd[3].as_ptr(), xp, op[3], mf, gk, gn)?;
                        ck::gemm_q4_k_w8a8_tc(&stream, wd[4].as_ptr(), xp, op[4], mf, gk, gn)?;
                        ck::silu_mul_f32(&stream, op[3], op[4], op[5], gn * mf)?;
                        // Grouped.
                        let a = ck::gemm_q4_k_group(
                            &stream,
                            &[wd[0].as_ptr(), wd[1].as_ptr(), wd[2].as_ptr()],
                            &[op[6], op[7], op[8]],
                            &ms,
                            xp,
                            gk,
                            gn,
                            false,
                        )?;
                        let b = short
                            || ck::gemm_q4_k_group(
                                &stream,
                                &[wd[3].as_ptr(), wd[4].as_ptr()],
                                &[op[9], op[9]],
                                &[mf, mf],
                                xp,
                                gk,
                                gn,
                                true,
                            )?;
                        // GeGLU: the same grouped launch with gelu_tanh in its epilogue.
                        let c = short || {
                            ck::gelu_mul_f32(&stream, op[3], op[4], op[10], gn * mf)?;
                            ck::set_glu_act(&stream, true);
                            let r = ck::gemm_q4_k_group(
                                &stream,
                                &[wd[3].as_ptr(), wd[4].as_ptr()],
                                &[op[11], op[11]],
                                &[mf, mf],
                                xp,
                                gk,
                                gn,
                                true,
                            );
                            ck::set_glu_act(&stream, false);
                            r?
                        };
                        Ok(a && b && c)
                    })()
                };
                match res {
                    Err(e) => verdict = Err(("KERNEL_ERR", format!("{e}"))),
                    Ok(false) => {
                        verdict = Err((
                            "SKIP",
                            "grouped kernel not used here (pre-sm_80 or switched off)".into(),
                        ))
                    }
                    Ok(true) => {
                        let pairs: &[(usize, usize, usize)] = if short {
                            &[(0, 6, ms[0]), (1, 7, ms[1]), (2, 8, ms[2])]
                        } else {
                            &[
                                (0, 6, ms[0]),
                                (1, 7, ms[1]),
                                (2, 8, ms[2]),
                                (5, 9, mf),
                                (10, 11, mf),
                            ]
                        };
                        // Bits (long batch), or the worst difference relative to the
                        // matrix's largest output (up to 64 tokens: float addition order).
                        let mut worst = 0f64;
                        let mut worst_at = 0usize;
                        let mut n_diff = 0usize;
                        for &(r, g, m) in pairs {
                            let a = cu_download_f32(&ob[r], gn * m);
                            let b = cu_download_f32(&ob[g], gn * m);
                            let scale = a.iter().fold(0f32, |s, v| s.max(v.abs())).max(1e-6);
                            for (p, q) in a.iter().zip(&b) {
                                if p.to_bits() != q.to_bits() {
                                    n_diff += 1;
                                    let rel = if tol {
                                        ((p - q).abs() / scale) as f64
                                    } else {
                                        ((p - q).abs() / p.abs().max(1e-6)) as f64
                                    };
                                    if rel.max(f64::MIN_POSITIVE) > worst {
                                        worst = rel.max(f64::MIN_POSITIVE);
                                        worst_at = r;
                                    }
                                }
                            }
                        }
                        let ok = if tol { worst <= 1e-5 } else { worst == 0.0 };
                        verdict = if ok {
                            Ok(if tol {
                                format!("n={gn}: within {worst:.1e} of per-matrix launches")
                            } else {
                                format!("n={gn}: bit-identical to per-matrix launches (qkv {}/{}/{}, swiglu {mf}, k {gk})", ms[0], ms[1], ms[2])
                            })
                        } else {
                            Err((
                                "MISCOMPUTE",
                                format!(
                                    "n={gn} k={gk} swiglu {mf}: differs from per-matrix launches: max_rel={worst:.3e} (output {worst_at}; {n_diff} values differ)"
                                ),
                            ))
                        };
                    }
                }
            }
            _ => verdict = Err(("KERNEL_ERR", "device-alloc-failed".into())),
        }
        if let Err((st, d)) = &verdict {
            eprintln!("  [q4_k_group case] {st}: {d}");
        }
        match verdict {
            Ok(d) => grp_detail.push(d),
            Err(e) => {
                if grp_fail.is_none() {
                    grp_fail = Some(e);
                }
            }
        }
    }
    ck::set_gemm_ws_sk(None);
    {
        let name = "gemm:q4_k_group";
        let (status, detail) = match grp_fail {
            None => ("OK", grp_detail.join("; ")),
            Some((st, d)) => (st, d),
        };
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    }

    // gemm:ws_stream_k — the warp-specialized GEMMs' stream-K tail (RslWsSk in the .cu): a
    // launch's last partial wave of tiles is split by K across every SM, and the last piece
    // of each tile to finish adds up the pieces' partial sums. Only the float addition order
    // of those tiles may change, so each launch is graded against the same launch with every
    // tile whole, within 1e-5 of its largest output. Shapes (as split on a 48-SM GPU): the
    // Q4_K o projection at 512 tokens (160 tiles, the last 16 split, pieces straddling two
    // tiles), the FFN down at 128 (40 tiles, all split), a 4-tile launch whose pieces are
    // single super-blocks, the stacked q/k launch at 512 (320 tiles, 32 split), and the two
    // Q6_K (int8 repack) shapes, the FFN down and the v projection, at 512.
    {
        let name = "gemm:ws_stream_k";
        // (kind, rows, k, n): kind 0 = one Q4_K matrix, 1 = a stacked Q4_K group, 2 = Q6_K.
        let cases: [(u8, &[usize], usize, usize); 6] = [
            (0, &[2560], 4096, 512),
            (0, &[2560], 9728, 128),
            (0, &[256], 2048, 100),
            (1, &[4096, 1024], 2560, 512),
            (2, &[2560], 9728, 512),
            (2, &[1024], 2560, 512),
        ];
        let mut detail: Vec<String> = Vec::new();
        let mut fail: Option<(&str, String)> = None;
        for &(kind, ms, sk_k, sk_n) in &cases {
            let lname = if kind == 2 { "q6_k" } else { "q4_k" };
            let layout = LAYOUTS.iter().find(|l| l.name == lname).expect("layout");
            let x: Vec<f32> = gen_x(sk_n * sk_k, 733);
            let dev: Option<Vec<ck::CudaDeviceBuffer>> = ms
                .iter()
                .enumerate()
                .map(|(i, &m)| {
                    let w = gen_quant_bytes(layout, m, sk_k, 0x5C00 + i as u32);
                    ck::CudaDeviceBuffer::from_host(&stream, &w)
                })
                .collect();
            let outs: Option<Vec<ck::CudaDeviceBuffer>> = ms
                .iter()
                .chain(ms.iter())
                .map(|&m| ck::CudaDeviceBuffer::alloc(&stream, sk_n * m * 4))
                .collect();
            let (Some(wd), Some(mut ob), Some(xb)) = (dev, outs, cu_upload_f32(&stream, &x)) else {
                fail = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                break;
            };
            let xp = xb.as_ptr() as *const f32;
            let op: Vec<*mut f32> = ob.iter_mut().map(|b| b.as_mut_ptr() as *mut f32).collect();
            let nm = ms.len();
            let wp: Vec<_> = wd.iter().map(|b| b.as_ptr()).collect();
            // Whole tiles into the first half of `op`, stream-K into the second.
            let mut used = true;
            let mut err: Option<ck::CudaError> = None;
            for (half, split) in [(0usize, false), (1, true)] {
                ck::set_gemm_ws_sk(Some(split));
                let o = &op[half * nm..half * nm + nm];
                // SAFETY: device buffers sized above on `stream`.
                let r = unsafe {
                    match kind {
                        0 => ck::gemm_q4_k_w8a8_tc(&stream, wp[0], xp, o[0], ms[0], sk_k, sk_n)
                            .map(|_| true),
                        1 => ck::gemm_q4_k_group(&stream, &wp, o, ms, xp, sk_k, sk_n, false),
                        _ => ck::gemm_q6_k_via_q8_0(&stream, wp[0], xp, o[0], ms[0], sk_k, sk_n)
                            .map(|_| true),
                    }
                };
                ck::set_gemm_ws_sk(None);
                match r {
                    Ok(u) => used &= u,
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
            if let Some(e) = err {
                fail = Some(("KERNEL_ERR", format!("{lname} {ms:?}x{sk_k} n={sk_n}: {e}")));
                break;
            }
            if !used {
                fail = Some((
                    "SKIP",
                    "grouped kernel not used here (pre-sm_80 or switched off)".into(),
                ));
                break;
            }
            let mut worst = 0f64;
            let mut n_diff = 0usize;
            for i in 0..nm {
                let a = cu_download_f32(&ob[i], sk_n * ms[i]);
                let b = cu_download_f32(&ob[nm + i], sk_n * ms[i]);
                let scale = a.iter().fold(0f32, |s, v| s.max(v.abs())).max(1e-6);
                for (p, q) in a.iter().zip(&b) {
                    if p.to_bits() != q.to_bits() {
                        n_diff += 1;
                        // NaN-safe: a NaN difference counts as the worst.
                        let rel = ((p - q).abs() / scale) as f64;
                        worst = if rel.is_nan() {
                            f64::INFINITY
                        } else {
                            worst.max(rel)
                        };
                    }
                }
            }
            if worst > 1e-5 {
                fail = Some((
                    "MISCOMPUTE",
                    format!(
                        "{lname} {ms:?}x{sk_k} n={sk_n}: split tiles differ from whole ones: max {worst:.3e} of the largest output ({n_diff} values)"
                    ),
                ));
                break;
            }
            detail.push(format!(
                "{lname} {ms:?}x{sk_k} n={sk_n}: within {worst:.1e} ({n_diff} values differ)"
            ));
        }
        let (status, detail) = match fail {
            None => ("OK", detail.join("; ")),
            Some((st, d)) => (st, d),
        };
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    }

    // fused:defer_reduce — a short-batch GEMM armed with the K-split hand-off
    // (gemm_arm_defer_reduce) leaves its partials for the residual add to sum: the
    // result must be the bits of the GEMM's own reduce followed by the plain add. The
    // Q4_K o-projection shape into add + RMSNorm, the Q6_K FFN-down shape into the plain
    // add (both split K at 8 tokens). The deferred run's GEMM output starts as NaN, so
    // the detail can say whether the hand-off really took the output's place.
    {
        let name = "fused:defer_reduce";
        const DN: usize = 8;
        const DD: usize = 2560;
        let mut detail: Vec<String> = Vec::new();
        let mut fail: Option<(&str, String)> = None;
        for (lname, dk) in [("q4_k", 4096usize), ("q6_k", 9728usize)] {
            let layout = LAYOUTS.iter().find(|l| l.name == lname).expect("layout");
            let w = gen_quant_bytes(layout, DD, dk, 0x7D00 + dk as u32);
            let x: Vec<f32> = gen_x(DN * dk, 311);
            let h0: Vec<f32> = gen_x(DN * DD, 523);
            let nw: Vec<f32> = gen_x(DD, 97);
            let nan = vec![f32::NAN; DN * DD];
            let (
                Some(wb),
                Some(xb),
                Some(mut hr),
                Some(mut hd),
                Some(nb),
                Some(mut orf),
                Some(mut odf),
                Some(mut yr),
                Some(mut yd),
            ) = (
                ck::CudaDeviceBuffer::from_host(&stream, &w),
                cu_upload_f32(&stream, &x),
                cu_upload_f32(&stream, &h0),
                cu_upload_f32(&stream, &h0),
                cu_upload_f32(&stream, &nw),
                ck::CudaDeviceBuffer::alloc(&stream, DN * DD * 4),
                cu_upload_f32(&stream, &nan),
                ck::CudaDeviceBuffer::alloc(&stream, DN * DD * 4),
                ck::CudaDeviceBuffer::alloc(&stream, DN * DD * 4),
            )
            else {
                fail = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                break;
            };
            let q6 = lname == "q6_k";
            let (xp, np) = (xb.as_ptr() as *const f32, nb.as_ptr() as *const f32);
            let (hrp, hdp) = (hr.as_mut_ptr() as *mut f32, hd.as_mut_ptr() as *mut f32);
            let (orp, odp) = (orf.as_mut_ptr() as *mut f32, odf.as_mut_ptr() as *mut f32);
            let (yrp, ydp) = (yr.as_mut_ptr() as *mut f32, yd.as_mut_ptr() as *mut f32);
            let gemm = |out: *mut f32| -> Result<(), ck::CudaError> {
                // SAFETY: device buffers sized above on `stream`.
                unsafe {
                    if q6 {
                        ck::gemm_q6_k_via_q8_0(&stream, wb.as_ptr(), xp, out, DD, dk, DN)
                    } else {
                        ck::gemm_q4_k_w8a8_tc(&stream, wb.as_ptr(), xp, out, DD, dk, DN)
                    }
                }
            };
            // SAFETY: device buffers sized above on `stream`.
            let res = (|| -> Result<bool, ck::CudaError> {
                gemm(orp)?;
                unsafe {
                    if q6 {
                        ck::add_f32(&stream, hrp, orp, DN * DD)?;
                    } else {
                        ck::add_rmsnorm_f32(&stream, hrp, orp, np, yrp, DN, DD, 1e-6)?;
                    }
                    ck::gemm_arm_defer_reduce(&stream);
                }
                if let Err(e) = gemm(odp) {
                    unsafe { ck::gemm_disarm_defer_reduce(&stream) };
                    return Err(e);
                }
                let deferred = cu_download_f32(&odf, DN * DD).iter().all(|v| v.is_nan());
                unsafe {
                    if q6 {
                        ck::add_f32_after_gemm(&stream, hdp, odp, DN * DD)?;
                    } else {
                        ck::add_rmsnorm_f32_after_gemm(&stream, hdp, odp, np, ydp, DN, DD, 1e-6)?;
                    }
                }
                Ok(deferred)
            })();
            let deferred = match res {
                Ok(d) => d,
                Err(e) => {
                    fail = Some(("KERNEL_ERR", format!("{lname} {e}")));
                    break;
                }
            };
            let bits = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count()
            };
            let dh = bits(
                &cu_download_f32(&hr, DN * DD),
                &cu_download_f32(&hd, DN * DD),
            );
            let dy = if q6 {
                0
            } else {
                bits(
                    &cu_download_f32(&yr, DN * DD),
                    &cu_download_f32(&yd, DN * DD),
                )
            };
            if dh != 0 || dy != 0 {
                fail = Some((
                    "MISCOMPUTE",
                    format!("{lname}: {dh} residual / {dy} norm values differ from reduce + add"),
                ));
                break;
            }
            detail.push(format!(
                "{lname} {DD}x{dk} n={DN}: bit-identical ({})",
                if deferred { "deferred" } else { "not deferred" }
            ));
        }
        let (status, detail) = match fail {
            None => ("OK", detail.join("; ")),
            Some((st, d)) => (st, d),
        };
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    }

    // fused:qkv_post — the prefill block's q/k norm + RoPE and K/V mirror + staging writes
    // in one launch (qkv_post_f32) against the six launches it replaces
    // (qk_norm_rope_rows_f32 for q and k, then a kv_scatter_rows per K/V for the mirror and
    // for the staging), and with q/k/v biases the add_bias_rows before them: every byte of
    // q, both mirrors and both stagings must match. f16 and f32 mirrors and stagings, with
    // and without the q/k norms and the biases, an 8-token chunk at column 0 and a 13-token
    // one at column 37.
    {
        let name = "fused:qkv_post";
        const NH: usize = 32;
        const NKV: usize = 8;
        const HD: usize = 128;
        const MC: usize = 64;
        let mut detail: Vec<String> = Vec::new();
        let mut fail: Option<(&str, String)> = None;
        let cases: [(usize, usize, bool, bool, bool, bool); 4] = [
            (8, 0, true, true, true, false),
            (13, 37, true, false, true, true),
            (8, 5, false, false, true, true),
            (13, 0, true, true, false, true),
        ];
        'case: for &(n, base, mf16, sf16, norms, bias) in &cases {
            let q0 = gen_x(n * NH * HD, 7001 + n as u32);
            let k0 = gen_x(n * NKV * HD, 7003 + n as u32);
            let v0 = gen_x(n * NKV * HD, 7005 + n as u32);
            let qw = gen_x(HD, 7007);
            let kw = gen_x(HD, 7009);
            let (bq0, bk0, bv0) = (
                gen_x(NH * HD, 7011),
                gen_x(NKV * HD, 7013),
                gen_x(NKV * HD, 7015),
            );
            let invf: Vec<f32> = (0..HD / 2)
                .map(|i| 1.0 / 1_000_000f32.powf(2.0 * i as f32 / HD as f32))
                .collect();
            let (me, se) = (if mf16 { 2 } else { 4 }, if sf16 { 2 } else { 4 });
            let mzero = vec![0u8; NKV * MC * HD * me];
            let szero = vec![0u8; n * NKV * HD * se];
            let mut runs = Vec::new();
            for fused in [false, true] {
                let (
                    Some(mut qb),
                    Some(mut kb),
                    Some(mut vb),
                    Some(qwb),
                    Some(kwb),
                    Some(ifb),
                    Some(mut kmb),
                    Some(mut vmb),
                    Some(mut ksb),
                    Some(mut vsb),
                    Some(bqb),
                    Some(bkb),
                    Some(bvb),
                ) = (
                    cu_upload_f32(&stream, &q0),
                    cu_upload_f32(&stream, &k0),
                    cu_upload_f32(&stream, &v0),
                    cu_upload_f32(&stream, &qw),
                    cu_upload_f32(&stream, &kw),
                    cu_upload_f32(&stream, &invf),
                    ck::CudaDeviceBuffer::from_host(&stream, &mzero),
                    ck::CudaDeviceBuffer::from_host(&stream, &mzero),
                    ck::CudaDeviceBuffer::from_host(&stream, &szero),
                    ck::CudaDeviceBuffer::from_host(&stream, &szero),
                    cu_upload_f32(&stream, &bq0),
                    cu_upload_f32(&stream, &bk0),
                    cu_upload_f32(&stream, &bv0),
                )
                else {
                    fail = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                    break 'case;
                };
                let (qp, kp, vp) = (
                    qb.as_mut_ptr() as *mut f32,
                    kb.as_mut_ptr() as *mut f32,
                    vb.as_mut_ptr() as *mut f32,
                );
                let bias_p = bias.then(|| {
                    (
                        bqb.as_ptr() as *const f32,
                        bkb.as_ptr() as *const f32,
                        bvb.as_ptr() as *const f32,
                    )
                });
                let (qn, kn) = if norms {
                    (
                        Some(qwb.as_ptr() as *const f32),
                        Some(kwb.as_ptr() as *const f32),
                    )
                } else {
                    (None, None)
                };
                let ifp = ifb.as_ptr() as *const f32;
                let (kmp, vmp, ksp, vsp) = (
                    kmb.as_mut_ptr(),
                    vmb.as_mut_ptr(),
                    ksb.as_mut_ptr(),
                    vsb.as_mut_ptr(),
                );
                // SAFETY: device buffers sized above on `stream`; base + n <= MC.
                let res = unsafe {
                    if fused {
                        ck::qkv_post_f32(
                            &stream, qp, kp, vp, qn, kn, bias_p, ifp, kmp, vmp, mf16, ksp, vsp,
                            sf16, n, NH, NKV, HD, MC, base, 1e-6, false,
                        )
                    } else {
                        (|| -> Result<bool, ck::CudaError> {
                            if let Some((bqp, bkp, bvp)) = bias_p {
                                ck::add_bias_rows_f32(&stream, qp, bqp, n, NH * HD)?;
                                ck::add_bias_rows_f32(&stream, kp, bkp, n, NKV * HD)?;
                                ck::add_bias_rows_f32(&stream, vp, bvp, n, NKV * HD)?;
                            }
                            ck::qk_norm_rope_rows_f32(
                                &stream, qp, qn, n, NH, HD, base, ifp, 1e-6, false,
                            )?;
                            ck::qk_norm_rope_rows_f32(
                                &stream, kp, kn, n, NKV, HD, base, ifp, 1e-6, false,
                            )?;
                            for (dst, src, pitch, col, f16) in [
                                (kmp, kp as *const f32, MC, base, mf16),
                                (vmp, vp as *const f32, MC, base, mf16),
                                (ksp, kp as *const f32, n, 0, sf16),
                                (vsp, vp as *const f32, n, 0, sf16),
                            ] {
                                if f16 {
                                    ck::kv_scatter_rows_f16(
                                        &stream,
                                        dst as *mut u16,
                                        src,
                                        n,
                                        NKV,
                                        HD,
                                        pitch,
                                        col,
                                    )?;
                                } else {
                                    ck::kv_scatter_rows_f32(
                                        &stream,
                                        dst as *mut f32,
                                        src,
                                        n,
                                        NKV,
                                        HD,
                                        pitch,
                                        col,
                                    )?;
                                }
                            }
                            Ok(true)
                        })()
                    }
                };
                match res {
                    Ok(true) => {}
                    Ok(false) => {
                        fail = Some((
                            "SKIP",
                            "no fused form (RUSTLLAMA_PREFILL_QKV_POST=0?)".into(),
                        ));
                        break 'case;
                    }
                    Err(e) => {
                        fail = Some(("KERNEL_ERR", format!("n={n} fused={fused} {e}")));
                        break 'case;
                    }
                }
                runs.push([
                    cu_download_f32(&qb, n * NH * HD),
                    cu_download_f32(&kmb, mzero.len() / 4),
                    cu_download_f32(&vmb, mzero.len() / 4),
                    cu_download_f32(&ksb, szero.len() / 4),
                    cu_download_f32(&vsb, szero.len() / 4),
                ]);
            }
            let diff: Vec<usize> = (0..5)
                .map(|i| {
                    runs[0][i]
                        .iter()
                        .zip(&runs[1][i])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count()
                })
                .collect();
            if diff.iter().any(|&d| d != 0) {
                fail = Some((
                    "MISCOMPUTE",
                    format!(
                        "n={n} base={base} mirror_f16={mf16} stage_f16={sf16} norms={norms} \
                         bias={bias}: words differing q/kmirror/vmirror/kstage/vstage = {diff:?}"
                    ),
                ));
                break;
            }
            detail.push(format!(
                "n={n}@{base} m{} s{}{}{}",
                if mf16 { "16" } else { "32" },
                if sf16 { "16" } else { "32" },
                if norms { "" } else { " no-norm" },
                if bias { " bias" } else { "" }
            ));
        }
        let (status, detail) = match fail {
            None => ("OK", format!("bit-identical: {}", detail.join(", "))),
            Some((st, d)) => (st, d),
        };
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    }

    // fused:qkv_defer_quant — three launch-saving fusions around the prefill block's GEMMs,
    // each against the launches it replaces, every bit: (1) a producer writing its output's
    // int8 quantization (arm_act_quant) that the GEMMs' hold adopts, vs the GEMMs
    // quantizing it themselves — the attention norm, the GQA flash prefill before o, and the
    // FFN's add + RMSNorm (graded against the add and then the norm, as the next layer's
    // attention norm now takes the previous FFN's add); (2) the q / k / v GEMMs leaving their K-split partials
    // (gemm_defer_qkv) for qkv_post to sum, vs their own reduces — the Q4_K group launch,
    // and raw Q3_K q / k with a Q4_K v;
    // (3) silu_mul_quant (the SwiGLU product quantized for the down projection under the
    // hold) vs silu_mul and the down GEMM's own quantization. The fused run's k output
    // starts as NaN, so the detail says whether the hand-off took its place.
    {
        let name = "fused:qkv_defer_quant";
        const D: usize = 2560;
        const NH: usize = 32;
        const NKV: usize = 8;
        const HD: usize = 128;
        const MC: usize = 64;
        const DFF: usize = 9728;
        let (dq, dkv) = (NH * HD, NKV * HD);
        let mut detail: Vec<String> = Vec::new();
        let mut fail: Option<(&str, String)> = None;
        let l4 = LAYOUTS.iter().find(|l| l.name == "q4_k").expect("layout");
        let l3 = LAYOUTS.iter().find(|l| l.name == "q3_k").expect("layout");
        let ws = [
            gen_quant_bytes(l4, dq, D, 0x9A01),
            gen_quant_bytes(l4, dkv, D, 0x9A02),
            gen_quant_bytes(l4, dkv, D, 0x9A03),
            gen_quant_bytes(l3, dq, D, 0x9A04),
            gen_quant_bytes(l3, dkv, D, 0x9A05),
            gen_quant_bytes(l3, DFF, D, 0x9A06),
            gen_quant_bytes(l3, DFF, D, 0x9A07),
            gen_quant_bytes(l4, D, DFF, 0x9A08),
            gen_quant_bytes(l4, D, dq, 0x9A0C),
        ];
        let wb: Vec<Option<ck::CudaDeviceBuffer>> = ws
            .iter()
            .map(|w| ck::CudaDeviceBuffer::from_host(&stream, w))
            .collect();
        let nw = gen_x(D, 0x9A09);
        let (qw, kw) = (gen_x(HD, 0x9A0A), gen_x(HD, 0x9A0B));
        let invf: Vec<f32> = (0..HD / 2)
            .map(|i| 1.0 / 1_000_000f32.powf(2.0 * i as f32 / HD as f32))
            .collect();
        let consts = [
            cu_upload_f32(&stream, &nw),
            cu_upload_f32(&stream, &qw),
            cu_upload_f32(&stream, &kw),
            cu_upload_f32(&stream, &invf),
        ];
        if wb.iter().any(|b| b.is_none()) || consts.iter().any(|b| b.is_none()) {
            fail = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
        }
        let wp: Vec<*const std::ffi::c_void> = wb
            .iter()
            .map(|b| b.as_ref().map_or(std::ptr::null(), |b| b.as_ptr()))
            .collect();
        let cp: Vec<*const f32> = consts
            .iter()
            .map(|b| {
                b.as_ref()
                    .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32)
            })
            .collect();
        let (nwp, qwp, kwp, ifp) = (cp[0], cp[1], cp[2], cp[3]);
        let cases: [(usize, bool); 4] = [(8, false), (20, false), (8, true), (24, true)];
        'case: for &(n, raw) in &cases {
            if fail.is_some() {
                break;
            }
            let h0 = gen_x(n * D, 0x9B00 + n as u32);
            let br = gen_x(n * D, 0x9C00 + n as u32);
            let nan_q = vec![f32::NAN; n * dq];
            let nan_kv = vec![f32::NAN; n * dkv];
            let mzero = vec![0f32; NKV * MC * HD / 2]; // f16 mirrors
            let mut runs: Vec<Vec<Vec<f32>>> = Vec::new();
            let mut deferred = false;
            for fused in [false, true] {
                let (
                    Some(mut hb),
                    Some(bb),
                    Some(mut yb),
                    Some(mut qb),
                    Some(mut kb),
                    Some(mut vb),
                    Some(mut kmb),
                    Some(mut vmb),
                    Some(mut ksb),
                    Some(mut vsb),
                    Some(mut gb),
                    Some(mut ab),
                    Some(mut ob),
                    Some(mut atb),
                    Some(mut pob),
                ) = (
                    cu_upload_f32(&stream, &h0),
                    cu_upload_f32(&stream, &br),
                    ck::CudaDeviceBuffer::alloc(&stream, n * D * 4),
                    cu_upload_f32(&stream, &nan_q),
                    cu_upload_f32(&stream, &nan_kv),
                    cu_upload_f32(&stream, &nan_kv),
                    cu_upload_f32(&stream, &mzero),
                    cu_upload_f32(&stream, &mzero),
                    ck::CudaDeviceBuffer::alloc(&stream, n * dkv * 4),
                    ck::CudaDeviceBuffer::alloc(&stream, n * dkv * 4),
                    ck::CudaDeviceBuffer::alloc(&stream, n * DFF * 4),
                    ck::CudaDeviceBuffer::alloc(&stream, n * DFF * 4),
                    ck::CudaDeviceBuffer::alloc(&stream, n * D * 4),
                    ck::CudaDeviceBuffer::alloc(&stream, n * dq * 4),
                    ck::CudaDeviceBuffer::alloc(&stream, n * D * 4),
                )
                else {
                    fail = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                    break 'case;
                };
                let p = |b: &mut ck::CudaDeviceBuffer| b.as_mut_ptr() as *mut f32;
                let (hp, yp, qp, kp, vp) =
                    (p(&mut hb), p(&mut yb), p(&mut qb), p(&mut kb), p(&mut vb));
                let (gp, ap, op) = (p(&mut gb), p(&mut ab), p(&mut ob));
                let (atp, pop) = (p(&mut atb), p(&mut pob));
                let brp = bb.as_ptr() as *const f32;
                let (kmp, vmp, ksp, vsp) = (
                    kmb.as_mut_ptr(),
                    vmb.as_mut_ptr(),
                    ksb.as_mut_ptr(),
                    vsb.as_mut_ptr(),
                );
                let yc = yp as *const f32;
                // SAFETY: device buffers sized above on `stream`; n <= MC.
                let res = (|| -> Result<Option<bool>, ck::CudaError> {
                    unsafe {
                        if fused {
                            ck::arm_act_quant(&stream);
                        }
                        ck::rmsnorm_dev_f32(&stream, hp, nwp, yp, n, D, 1e-6)?;
                        ck::gemm_quant_hold(&stream, true);
                        if fused {
                            ck::gemm_defer_qkv(&stream, true);
                        }
                        let g = (|| -> Result<bool, ck::CudaError> {
                            if raw {
                                let q3 = ck::CudaPackedKind::Q3_K;
                                Ok(ck::gemm_raw_w8a8(&stream, q3, wp[3], yc, qp, dq, D, n)?
                                    && ck::gemm_raw_w8a8(&stream, q3, wp[4], yc, kp, dkv, D, n)?
                                    && {
                                        ck::gemm_q4_k_w8a8_tc(&stream, wp[2], yc, vp, dkv, D, n)?;
                                        true
                                    })
                            } else {
                                ck::gemm_q4_k_group(
                                    &stream,
                                    &wp[0..3],
                                    &[qp, kp, vp],
                                    &[dq, dkv, dkv],
                                    yc,
                                    D,
                                    n,
                                    false,
                                )
                            }
                        })();
                        if fused {
                            ck::gemm_defer_qkv(&stream, false);
                        }
                        ck::gemm_quant_hold(&stream, false);
                        let handled = match g {
                            Ok(h) => h,
                            Err(e) => {
                                let _ = ck::gemm_defer_flush(&stream);
                                return Err(e);
                            }
                        };
                        if !handled {
                            let _ = ck::gemm_defer_flush(&stream);
                            return Ok(None);
                        }
                        let d = fused && cu_download_f32(&kb, n * dkv).iter().all(|v| v.is_nan());
                        if !ck::qkv_post_f32(
                            &stream,
                            qp,
                            kp,
                            vp,
                            Some(qwp),
                            Some(kwp),
                            None,
                            ifp,
                            kmp,
                            vmp,
                            true,
                            ksp,
                            vsp,
                            false,
                            n,
                            NH,
                            NKV,
                            HD,
                            MC,
                            0,
                            1e-6,
                            false,
                        )? {
                            return Ok(None);
                        }
                        // Attention over the f16 mirrors (the GQA kernel), then o.
                        if fused {
                            ck::arm_act_quant(&stream);
                        }
                        ck::flash_attn_prefill_f16_tc(
                            &stream,
                            qp,
                            kmp as *const f32,
                            vmp as *const f32,
                            atp,
                            NH,
                            NKV,
                            HD,
                            MC,
                            0,
                            n,
                            0,
                            0.0,
                            true,
                        )?;
                        ck::gemm_quant_hold(&stream, true);
                        let og = ck::gemm_q4_k_w8a8_tc(&stream, wp[8], atp, pop, D, dq, n);
                        ck::gemm_quant_hold(&stream, false);
                        og?;
                        // The FFN's norm: the residual add + RMSNorm in one launch with the
                        // quantization (fused; as the next layer's attention norm takes the
                        // FFN add left pending) vs the add, then the norm.
                        if fused {
                            ck::arm_act_quant(&stream);
                            ck::add_rmsnorm_f32(&stream, hp, brp, nwp, yp, n, D, 1e-6)?;
                        } else {
                            ck::add_f32(&stream, hp, brp, n * D)?;
                            ck::rmsnorm_dev_f32(&stream, hp, nwp, yp, n, D, 1e-6)?;
                        }
                        ck::gemm_quant_hold(&stream, true);
                        let q3 = ck::CudaPackedKind::Q3_K;
                        let f = (|| -> Result<bool, ck::CudaError> {
                            if !(ck::gemm_raw_w8a8(&stream, q3, wp[5], yc, gp, DFF, D, n)?
                                && ck::gemm_raw_w8a8(&stream, q3, wp[6], yc, ap, DFF, D, n)?)
                            {
                                return Ok(false);
                            }
                            if fused {
                                ck::silu_mul_quant_f32(&stream, gp, ap, ap, n * DFF)?;
                            } else {
                                ck::silu_mul_f32(&stream, gp, ap, ap, n * DFF)?;
                            }
                            ck::gemm_q4_k_w8a8_tc(&stream, wp[7], ap, op, D, DFF, n)?;
                            Ok(true)
                        })();
                        ck::gemm_quant_hold(&stream, false);
                        if !f? {
                            return Ok(None);
                        }
                        Ok(Some(d))
                    }
                })();
                match res {
                    Ok(Some(d)) => deferred |= d,
                    Ok(None) => {
                        fail = Some((
                            "SKIP",
                            format!("n={n} raw={raw}: a launch has no form here"),
                        ));
                        break 'case;
                    }
                    Err(e) => {
                        fail = Some(("KERNEL_ERR", format!("n={n} raw={raw} fused={fused} {e}")));
                        break 'case;
                    }
                }
                runs.push(vec![
                    cu_download_f32(&qb, n * dq),
                    cu_download_f32(&kmb, mzero.len()),
                    cu_download_f32(&vmb, mzero.len()),
                    cu_download_f32(&ksb, n * dkv),
                    cu_download_f32(&vsb, n * dkv),
                    cu_download_f32(&ab, n * DFF),
                    cu_download_f32(&ob, n * D),
                    cu_download_f32(&atb, n * dq),
                    cu_download_f32(&pob, n * D),
                    cu_download_f32(&hb, n * D),
                ]);
            }
            let diff: Vec<usize> = (0..runs[0].len())
                .map(|i| {
                    runs[0][i]
                        .iter()
                        .zip(&runs[1][i])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count()
                })
                .collect();
            if diff.iter().any(|&d| d != 0) {
                fail = Some((
                    "MISCOMPUTE",
                    format!(
                        "n={n} raw={raw}: words differing q/kmirror/vmirror/kstage/vstage/act/down/attn/o/hidden \
                         = {diff:?}"
                    ),
                ));
                break;
            }
            detail.push(format!(
                "n={n} {} ({})",
                if raw {
                    "q3_k q/k + q4_k v"
                } else {
                    "q4_k group"
                },
                if deferred { "deferred" } else { "not deferred" }
            ));
        }
        let (status, detail) = match fail {
            None => ("OK", format!("bit-identical: {}", detail.join(", "))),
            Some((st, d)) => (st, d),
        };
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    }

    // prefill:layer_graph — the per-layer prefill CUDA graphs (CudaMatvecCache::
    // prefill_layer_graph_run): a stack of dense layers through the eager prefill block
    // with the graphs forbidden, then six times with them allowed — issued eagerly (first
    // sight), captured, replayed; a layer's issue state alternates between runs, so each of
    // its two states is seen, captured and replayed on every other run — each run's output
    // hidden state and host K/V caches against the first, every bit. The real path's flags (int8 GEMMs, raw Q3_K q / k
    // leaving K-split partials to qkv_post, the f16 mirror + TC flash, the residual fold
    // across layers), an f16 host cache, and two chunk lengths (8: the in-line K/V drain,
    // 24: the helper thread's). The detail counts the replays — a run that never replayed
    // graded nothing.
    {
        let name = "prefill:layer_graph";
        const D: usize = 1024;
        const NH: usize = 8;
        const NKV: usize = 2;
        const HD: usize = 128;
        const DFF: usize = 1536;
        const MC: usize = 64;
        const NL: usize = 4;
        const EPS: f32 = 1e-6;
        let (dq, dkv) = (NH * HD, NKV * HD);
        let l4 = LAYOUTS.iter().find(|l| l.name == "q4_k").expect("layout");
        let l3 = LAYOUTS.iter().find(|l| l.name == "q3_k").expect("layout");
        struct Lw {
            w: [Vec<u8>; 7],
            norms: [Vec<f32>; 4],
        }
        let lws: Vec<Lw> = (0..NL as u32)
            .map(|l| {
                let s = 0xB100 + 16 * l;
                let nrm = |n: usize, sd: u32| -> Vec<f32> {
                    gen_x(n, sd).iter().map(|x| 0.5 + 0.2 * x).collect()
                };
                Lw {
                    w: [
                        gen_quant_bytes(l3, dq, D, s),
                        gen_quant_bytes(l3, dkv, D, s + 1),
                        gen_quant_bytes(l4, dkv, D, s + 2),
                        gen_quant_bytes(l4, D, dq, s + 3),
                        gen_quant_bytes(l4, DFF, D, s + 4),
                        gen_quant_bytes(l4, DFF, D, s + 5),
                        gen_quant_bytes(l4, D, DFF, s + 6),
                    ],
                    norms: [
                        nrm(D, s + 7),
                        nrm(D, s + 8),
                        nrm(HD, s + 9),
                        nrm(HD, s + 10),
                    ],
                }
            })
            .collect();
        let invf: Vec<f32> = (0..HD / 2)
            .map(|i| 1.0 / 1_000_000f32.powf(2.0 * i as f32 / HD as f32))
            .collect();
        type Out = (Vec<f32>, Vec<Vec<u16>>, Vec<Vec<u16>>);
        let run = |cache: &mut ck::CudaMatvecCache, n: usize, h0: &[f32]| -> Option<Out> {
            use ck::CudaPackedKind::{Q3_K, Q4_K};
            let mut hidden = h0.to_vec();
            let mut hn2 = vec![0f32; n * D];
            let mut kc: Vec<Vec<u16>> = (0..NL).map(|_| vec![0u16; NKV * MC * HD]).collect();
            let mut vc: Vec<Vec<u16>> = (0..NL).map(|_| vec![0u16; NKV * MC * HD]).collect();
            for (l, lw) in lws.iter().enumerate() {
                let w =
                    |i: usize, k: ck::CudaPackedKind| (k, lw.w[i].as_ptr() as usize, &lw.w[i][..]);
                // SAFETY: weights / norms outlive the call; host caches are NKV*MC*HD; n <= MC.
                let ok = unsafe {
                    cache.prefill_attn_block_f32(
                        w(0, Q3_K),
                        w(1, Q3_K),
                        w(2, Q4_K),
                        w(3, Q4_K),
                        &lw.norms[0],
                        &lw.norms[1],
                        Some(&lw.norms[2]),
                        Some(&lw.norms[3]),
                        None,
                        &invf,
                        &mut hidden,
                        &mut hn2,
                        ck::HostKv::F16(kc[l].as_mut_slice()),
                        ck::HostKv::F16(vc[l].as_mut_slice()),
                        Some((w(4, Q4_K), w(5, Q4_K), w(6, Q4_K), DFF)),
                        None,
                        NH,
                        NKV,
                        HD,
                        D,
                        0,
                        n,
                        MC,
                        NL,
                        l,
                        EPS,
                        0,
                        0.0,
                        l == 0,
                        l == NL - 1,
                    )
                };
                if !ok {
                    return None;
                }
            }
            cache.join_decode_drain();
            Some((hidden, kc, vc))
        };
        let mut detail: Vec<String> = Vec::new();
        let mut fail: Option<(&str, String)> = None;
        match ck::CudaMatvecCache::new(0, 64 << 20) {
            None => fail = Some(("KERNEL_ERR", "cache-create-failed".to_string())),
            Some(mut cache) => {
                cache.set_prefill_gemm(false, false, true, true);
                cache.set_prefill_raw_w8a8(true);
                cache.set_prefill_flash_tc(true);
                cache.set_kv_mirror_f16(true);
                'case: for &n in &[8usize, 24] {
                    let h0 = gen_x(n * D, 0xB200 + n as u32);
                    cache.set_prefill_layer_graph(false);
                    let Some(r0) = run(&mut cache, n, &h0) else {
                        fail = Some(("KERNEL_ERR", format!("n={n}: eager block failed")));
                        break 'case;
                    };
                    cache.set_prefill_layer_graph(true);
                    let s0 = cache.prefill_layer_graph_stats();
                    for rep in 0..6 {
                        let Some(r) = run(&mut cache, n, &h0) else {
                            fail = Some(("KERNEL_ERR", format!("n={n} run {rep}: block failed")));
                            break 'case;
                        };
                        let hb = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        let diff = if hb(&r.0) != hb(&r0.0) {
                            Some("hidden")
                        } else if r.1 != r0.1 {
                            Some("k cache")
                        } else if r.2 != r0.2 {
                            Some("v cache")
                        } else {
                            None
                        };
                        if let Some(what) = diff {
                            fail = Some(("MISCOMPUTE", format!("n={n} run {rep}: {what} differs")));
                            break 'case;
                        }
                    }
                    let s1 = cache.prefill_layer_graph_stats();
                    let (rp, cp) = (s1[0] - s0[0], s1[1] - s0[1]);
                    // Two graphs a layer (split where the K/V drain starts).
                    if rp < 2 * NL as u64 || cp < 2 * NL as u64 {
                        fail = Some((
                            "MISCOMPUTE",
                            format!("n={n}: replayed {rp} / captured {cp} layer parts, want >= {0} / {0}", 2 * NL),
                        ));
                        break 'case;
                    }
                    detail.push(format!(
                        "n={n}: {NL} layers, {cp} parts captured, {rp} replayed"
                    ));
                }
            }
        }
        let (key, d) = match fail {
            Some((k, d)) => (k, d),
            None => (
                "OK",
                format!("bit-identical to eager: {}", detail.join(", ")),
            ),
        };
        cu_emit(name, key, &d);
        *counts.entry(key).or_default() += 1;
    }

    // step:moe — the decode step graph's MoE FFN: the device router + top-k
    // (moe_route_topk) and the picked experts' gate/up and down matvecs read through
    // per-expert device pointer tables (moe_step_gate_up / moe_step_down), against the
    // CPU path's semantics (`moe::route_topk_into_spec`: softmax or sigmoid scores, the
    // selection bias steering only which experts win, descending with ties to the lower
    // index, renormalize, scale; then the picked experts' matvecs summed in pick order
    // and the (sigmoid-gated) shared output, added into the residual). The picks must be
    // the same experts in the same order; the routing weights and the residual within
    // f32 accumulation-order error. Every expert-kind mix real MoE GGUFs ship, both
    // gatings, renormalized or not, with a selection bias and a gated shared expert in
    // some. `accel` gates the MoE step on this verdict (fail-closed).
    {
        let name = "step:moe";
        const D: usize = 2048;
        const NE: usize = 16;
        const TK: usize = 4;
        // (gate/up, down, d_ff, sigmoid, norm_topk, weights_scale, sel_bias, shared)
        #[allow(clippy::type_complexity)]
        let cases: [(&str, &str, usize, bool, bool, f32, bool, bool); 5] = [
            ("q4_k", "q5_0", 1408, false, false, 1.0, false, true), // Qwen1.5-MoE
            ("q4_k", "q8_0", 1408, false, true, 1.0, false, false),
            ("q8_0", "q4_0", 1408, true, true, 2.5, true, false), // DeepSeek-style
            ("q6_k", "q6_k", 1536, false, true, 1.0, false, true),
            ("q4_0", "q4_k", 1536, true, false, 1.0, true, true),
        ];
        let kind_of = |n: &str| match n {
            "q4_k" => ck::CudaPackedKind::Q4_K,
            "q8_0" => ck::CudaPackedKind::Q8_0,
            "q6_k" => ck::CudaPackedKind::Q6_K,
            "q5_0" => ck::CudaPackedKind::Q5_0,
            _ => ck::CudaPackedKind::Q4_0,
        };
        let mut detail: Vec<String> = Vec::new();
        let mut fail: Option<(&str, String)> = None;
        for (ci, &(gk, dk, ff, sigmoid, norm_topk, wscale, has_bias, has_shared)) in
            cases.iter().enumerate()
        {
            let tag = format!("{gk}/{dk}");
            let lg = LAYOUTS.iter().find(|l| l.name == gk).expect("layout");
            let ld = LAYOUTS.iter().find(|l| l.name == dk).expect("layout");
            let seed = 0x5E00 + 16 * ci as u32;
            let gate = gen_quant_bytes(lg, NE * ff, D, seed);
            let up = gen_quant_bytes(lg, NE * ff, D, seed + 1);
            let down = gen_quant_bytes(ld, NE * D, ff, seed + 2);
            let x = gen_x(D, seed + 3);
            // Router rows scaled so the logits are O(1): decisive picks, weights that
            // are neither one-hot nor flat.
            let router: Vec<f32> = gen_x(NE * D, seed + 4)
                .iter()
                .map(|v| v * 4.0 / (D as f32).sqrt())
                .collect();
            let bias: Vec<f32> = gen_x(NE, seed + 5).iter().map(|v| v * 0.1).collect();
            let sgate: Vec<f32> = gen_x(D, seed + 6)
                .iter()
                .map(|v| v * 4.0 / (D as f32).sqrt())
                .collect();
            let shared_out = gen_x(D, seed + 7);
            let h0 = gen_x(D, seed + 8);

            // ---- CPU reference ----
            let mut score: Vec<f32> = (0..NE)
                .map(|e| {
                    let row = &router[e * D..(e + 1) * D];
                    row.iter()
                        .zip(&x)
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .sum::<f64>() as f32
                })
                .collect();
            if sigmoid {
                for v in score.iter_mut() {
                    *v = 1.0 / (1.0 + (-*v).exp());
                }
            } else {
                let mx = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for v in score.iter_mut() {
                    *v = (*v - mx).exp();
                    sum += *v;
                }
                for v in score.iter_mut() {
                    *v /= sum;
                }
            }
            let sel = |e: usize| score[e] + if has_bias { bias[e] } else { 0.0 };
            let picks = rustllama_models::moe::top_k_by(NE, TK, sel);
            let mut wts: Vec<f32> = picks.iter().map(|&e| score[e]).collect();
            if norm_topk {
                let s: f32 = wts.iter().sum();
                for w in wts.iter_mut() {
                    *w /= s;
                }
            }
            for w in wts.iter_mut() {
                *w *= wscale;
            }
            let sscale = if has_shared {
                let a: f64 = sgate
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| *a as f64 * *b as f64)
                    .sum();
                (1.0 / (1.0 + (-a).exp())) as f32
            } else {
                0.0
            };
            let (cg, cd) = (cpu_matvec_for(gk), cpu_matvec_for(dk));
            let (gbe, dbe) = (gate.len() / NE, down.len() / NE);
            let mut acc = vec![0f32; D];
            for (j, &e) in picks.iter().enumerate() {
                let (mut g, mut u) = (vec![0f32; ff], vec![0f32; ff]);
                cg(&gate[e * gbe..(e + 1) * gbe], &x, &mut g, ff, D);
                cg(&up[e * gbe..(e + 1) * gbe], &x, &mut u, ff, D);
                let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
                let mut dn = vec![0f32; D];
                cd(&down[e * dbe..(e + 1) * dbe], &act, &mut dn, D, ff);
                for (a, v) in acc.iter_mut().zip(&dn) {
                    *a += wts[j] * v;
                }
            }
            let want: Vec<f32> = (0..D)
                .map(|c| {
                    h0[c]
                        + acc[c]
                        + if has_shared {
                            sscale * shared_out[c]
                        } else {
                            0.0
                        }
                })
                .collect();

            // ---- device ----
            let (
                Some(gb),
                Some(ub),
                Some(db),
                Some(xb),
                Some(rb),
                Some(bb),
                Some(sgb),
                Some(sob),
                Some(mut hb),
                Some(mut ffb),
                Some(mut picks_b),
            ) = (
                ck::CudaDeviceBuffer::from_host(&stream, &gate),
                ck::CudaDeviceBuffer::from_host(&stream, &up),
                ck::CudaDeviceBuffer::from_host(&stream, &down),
                cu_upload_f32(&stream, &x),
                cu_upload_f32(&stream, &router),
                cu_upload_f32(&stream, &bias),
                cu_upload_f32(&stream, &sgate),
                cu_upload_f32(&stream, &shared_out),
                cu_upload_f32(&stream, &h0),
                ck::CudaDeviceBuffer::alloc(&stream, TK * ff * 4),
                ck::CudaDeviceBuffer::alloc(&stream, 48 * 4),
            )
            else {
                fail = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                break;
            };
            // The per-expert pointer tables (gate | up | down), as the step builds them.
            let mut tbl: Vec<u8> = Vec::with_capacity(3 * NE * 8);
            for (base, per) in [(gb.as_ptr(), gbe), (ub.as_ptr(), gbe), (db.as_ptr(), dbe)] {
                for e in 0..NE {
                    tbl.extend_from_slice(&(base as u64 + (e * per) as u64).to_ne_bytes());
                }
            }
            let Some(tb) = ck::CudaDeviceBuffer::from_host(&stream, &tbl) else {
                fail = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                break;
            };
            let tab = |c: usize| (tb.as_ptr() as usize + c * NE * 8) as *const std::ffi::c_void;
            let pp = picks_b.as_mut_ptr() as *mut f32;
            // SAFETY: device pointers p_ids [16 i32] | p_wts [16] | p_sscale [1], the
            // pointer tables cover every expert index the router can pick.
            let (p_ids, p_wts, p_ss) =
                unsafe { (pp as *mut std::ffi::c_int, pp.add(16), pp.add(32)) };
            let routing = ck::MoeRouting {
                n_exp: NE,
                top_k: TK,
                sigmoid,
                norm_topk,
                weights_scale: wscale,
            };
            // SAFETY: buffers sized above on `stream`.
            let res = unsafe {
                ck::moe_route_topk(
                    &stream,
                    xb.as_ptr() as *const f32,
                    rb.as_ptr() as *const f32,
                    if has_bias {
                        bb.as_ptr() as *const f32
                    } else {
                        std::ptr::null()
                    },
                    if has_shared {
                        sgb.as_ptr() as *const f32
                    } else {
                        std::ptr::null()
                    },
                    D,
                    routing,
                    p_ids,
                    p_wts,
                    p_ss,
                )
                .and_then(|_| {
                    ck::moe_step_gate_up(
                        &stream,
                        kind_of(gk),
                        tab(0),
                        tab(1),
                        p_ids,
                        xb.as_ptr() as *const f32,
                        ffb.as_mut_ptr() as *mut f32,
                        TK,
                        ff,
                        D,
                    )
                })
                .and_then(|_| {
                    ck::moe_step_down(
                        &stream,
                        kind_of(dk),
                        tab(2),
                        p_ids,
                        p_wts,
                        ffb.as_ptr() as *const f32,
                        if has_shared {
                            sob.as_ptr() as *const f32
                        } else {
                            std::ptr::null()
                        },
                        if has_shared { p_ss } else { std::ptr::null() },
                        hb.as_mut_ptr() as *mut f32,
                        TK,
                        D,
                        ff,
                    )
                })
            };
            if let Err(e) = res {
                fail = Some(("KERNEL_ERR", format!("{tag} {e}")));
                break;
            }
            let small = cu_download_f32(&picks_b, 48);
            let got_ids: Vec<usize> = small[..TK].iter().map(|v| v.to_bits() as usize).collect();
            let got_w = &small[16..16 + TK];
            if got_ids != picks {
                fail = Some((
                    "MISCOMPUTE",
                    format!("{tag}: picked {got_ids:?}, CPU picks {picks:?}"),
                ));
                break;
            }
            let w_err = got_w
                .iter()
                .zip(&wts)
                .map(|(g, c)| ((g - c).abs() / c.abs().max(1e-6)) as f64)
                .fold(0f64, f64::max);
            let ss_err = if has_shared {
                ((small[32] - sscale).abs() / sscale.abs().max(1e-6)) as f64
            } else {
                0.0
            };
            let got = cu_download_f32(&hb, D);
            let (cos, within, worst_abs, _) =
                allclose_grade(&got, &want, GRAPH_ALLCLOSE_ABS_TOL, 1e-3);
            if w_err > 1e-4 || ss_err > 1e-4 || cos < 0.99999 || !within {
                fail = Some((
                    "MISCOMPUTE",
                    format!(
                        "{tag}: weight rel {w_err:.2e}, shared scale rel {ss_err:.2e}, \
                         cos {cos:.6}, worst |d| {worst_abs:.2e}"
                    ),
                ));
                break;
            }
            detail.push(format!("{tag} cos={cos:.7} |d|<={worst_abs:.1e}"));
        }
        let (status, detail) = match fail {
            None => ("OK", detail.join("; ")),
            Some((st, d)) => (st, d),
        };
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    }

    // ---- Q4_K int8 tensor-core GEMM (verdict: gemm:q4_k_w8a8_tc, W8A8 LOSSY) ----
    // Two-part gate: (1) correctness vs the FAIR W8A8 reference (the SAME per-32
    // int8 activation round-trip, then the f32 Q4_K matvec — int8 TC math is
    // exact, so only quant rounding differs); (2) it must beat the LOSSLESS f32
    // GEMM on a prefill shape, else "SLOW" (the f32 GEMM stays the path). It is
    // dispatched FIRST when enabled, so this gate decides lossy-vs-lossless.
    #[allow(clippy::never_loop)]
    for _tc in 0..1usize {
        let name = "gemm:q4_k_w8a8_tc";
        let layout = LAYOUTS.iter().find(|l| l.name == "q4_k").expect("layout");
        let cpu = cpu_matvec_for("q4_k");
        // Every batch size class the kernels split on: the register-direct kernel with one,
        // two and three token fragments (8, 13, 16, 20), as 16-token chunks (27, 32) and as
        // 24-token chunks, the second partial or full (37, 48); the full-tile 64-row kernel
        // (80), and the super-block-round kernel with one partly filled token tile (100) and
        // with a full tile plus a partial one (200).
        const TC_NS: [usize; 11] = [8, 13, 16, 20, 27, 32, 37, 48, 80, 100, 200];
        let mut failed: Option<(&str, String)> = None;
        for &tc_n in &TC_NS {
            let xb_host: Vec<f32> = gen_x(tc_n * MV_K, 4242);
            let Some((w, _)) = finite_ref(layout, cpu, &xb_host[..MV_K]) else {
                failed = Some(("SKIP", "no-finite-reference".to_string()));
                break;
            };
            let mut cpu_out = vec![0f32; tc_n * MV_M];
            for r in 0..tc_n {
                let xr = int8_act_roundtrip(&xb_host[r * MV_K..(r + 1) * MV_K]);
                let mut row = vec![0f32; MV_M];
                cpu(&w, &xr, &mut row, MV_M, MV_K);
                cpu_out[r * MV_M..(r + 1) * MV_M].copy_from_slice(&row);
            }
            let (Some(wb), Some(xbd), Some(mut ob)) = (
                ck::CudaDeviceBuffer::from_host(&stream, &w),
                cu_upload_f32(&stream, &xb_host),
                ck::CudaDeviceBuffer::alloc(&stream, tc_n * MV_M * 4),
            ) else {
                failed = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                break;
            };
            // SAFETY: live device buffers on `stream` sized for (N,M)/(N,K).
            let res = unsafe {
                ck::gemm_q4_k_w8a8_tc(
                    &stream,
                    wb.as_ptr(),
                    xbd.as_ptr() as *const f32,
                    ob.as_mut_ptr() as *mut f32,
                    MV_M,
                    MV_K,
                    tc_n,
                )
            };
            if let Err(e) = res {
                failed = Some(("KERNEL_ERR", format!("n={tc_n} {e}")));
                break;
            }
            let (cos, max_rel) = compare(&cu_download_f32(&ob, tc_n * MV_M), &cpu_out);
            if !(cos > 0.999 && max_rel < 0.05) {
                failed = Some((
                    "MISCOMPUTE",
                    format!("n={tc_n} cos={cos:.6} max_rel={max_rel:.4}"),
                ));
                break;
            }
        }
        if let Some((status, detail)) = failed {
            cu_emit(name, status, &detail);
            *counts.entry(status).or_default() += 1;
            continue;
        }
        const PM: usize = 2048;
        const PK: usize = 4096;
        const PN: usize = 512;
        const WARMUP: usize = 3;
        const ITERS: usize = 20;
        let wp = gen_quant_bytes(layout, PM, PK, 0x8AC8);
        let xp: Vec<f32> = gen_x(PN * PK, 55);
        let (Some(wpb), Some(xpb), Some(mut opb)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &wp),
            cu_upload_f32(&stream, &xp),
            ck::CudaDeviceBuffer::alloc(&stream, PN * PM * 4),
        ) else {
            cu_emit(name, "SLOW", "perf-shape device alloc failed");
            *counts.entry("SLOW").or_default() += 1;
            continue;
        };
        let (wptr, xptr, optr) = (
            wpb.as_ptr(),
            xpb.as_ptr() as *const f32,
            opb.as_mut_ptr() as *mut f32,
        );
        // SAFETY: live device buffers sized for (PM,PK,PN); each wrapper syncs.
        let (t_tc, t_gemm) = unsafe {
            for _ in 0..WARMUP {
                let _ = ck::gemm_q4_k_w8a8_tc(&stream, wptr, xptr, optr, PM, PK, PN);
                let _ = ck::gemm_q4_k_f32(&stream, wptr, xptr, optr, PM, PK, PN);
            }
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::gemm_q4_k_w8a8_tc(&stream, wptr, xptr, optr, PM, PK, PN);
            }
            let tt = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::gemm_q4_k_f32(&stream, wptr, xptr, optr, PM, PK, PN);
            }
            let tg = t1.elapsed().as_secs_f64();
            (tt, tg)
        };
        let detail = format!(
            "tc {:.3} vs f32gemm {:.3} ms/call ({PM}x{PK}x{PN})",
            t_tc * 1e3 / ITERS as f64,
            t_gemm * 1e3 / ITERS as f64,
        );
        if t_tc < t_gemm * 0.95 {
            cu_emit(name, "OK", &detail);
            *counts.entry("OK").or_default() += 1;
        } else {
            cu_emit(name, "SLOW", &detail);
            *counts.entry("SLOW").or_default() += 1;
        }
    }

    // ---- Q5_K int8 tensor-core GEMM (verdict: gemm:q5_k_w8a8_tc, W8A8 LOSSY) ----
    // The Q4_K int8 kernels in their Q5_K forms (the fifth weight bits OR'd into the nibbles
    // as the MMA operands are built). Three gates: (1) every batch-size class — the
    // register-direct kernel's one, two and three token fragments and its 16- / 24-token
    // chunks, the warp-specialized kernel with partial and full token tiles — and, forced,
    // the warp-specialized kernel on the short batches and with its tail tiles stream-K split,
    // within the fair W8A8 reference's tolerance (int8-round-tripped activations through the
    // Q5_K CPU matvec, as gemm:q4_k_w8a8_tc); (2) the q/k/v and SwiGLU groups against
    // per-matrix launches (bits past 64 tokens, else within 1e-5 of the largest output: the
    // stacked register-direct launch may split K differently); (3) faster than the batched
    // matvec it replaces, at 8 and at 512 tokens.
    #[allow(clippy::never_loop)]
    'q5k: for _tc in 0..1usize {
        let name = "gemm:q5_k_w8a8_tc";
        let layout = LAYOUTS.iter().find(|l| l.name == "q5_k").expect("layout");
        let cpu = cpu_matvec_for("q5_k");
        const Q5_NS: [usize; 12] = [8, 13, 16, 20, 27, 32, 37, 48, 64, 80, 100, 200];
        let mut failed: Option<(&str, String)> = None;
        let mut worst_cos = 1.0f64;
        'ns: for &tc_n in &Q5_NS {
            let xb_host: Vec<f32> = gen_x(tc_n * MV_K, 4243);
            let Some((w, _)) = finite_ref(layout, cpu, &xb_host[..MV_K]) else {
                failed = Some(("SKIP", "no-finite-reference".to_string()));
                break;
            };
            let mut cpu_out = vec![0f32; tc_n * MV_M];
            for r in 0..tc_n {
                let xr = int8_act_roundtrip(&xb_host[r * MV_K..(r + 1) * MV_K]);
                let mut row = vec![0f32; MV_M];
                cpu(&w, &xr, &mut row, MV_M, MV_K);
                cpu_out[r * MV_M..(r + 1) * MV_M].copy_from_slice(&row);
            }
            let (Some(wb), Some(xbd), Some(mut ob)) = (
                ck::CudaDeviceBuffer::from_host(&stream, &w),
                cu_upload_f32(&stream, &xb_host),
                ck::CudaDeviceBuffer::alloc(&stream, tc_n * MV_M * 4),
            ) else {
                failed = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                break;
            };
            // (force to the staged = warp-specialized kernel, force stream-K, tag)
            let runs: &[(Option<bool>, Option<bool>, &str)] = if tc_n <= 48 {
                &[(None, None, "reg"), (Some(false), None, "ws")]
            } else {
                &[(None, Some(false), "ws"), (None, Some(true), "ws+sk")]
            };
            for &(small, split, tag) in runs {
                ck::set_gemm_small_reg(small);
                ck::set_gemm_ws_sk(split);
                // SAFETY: live device buffers on `stream` sized for (N,M)/(N,K).
                let res = unsafe {
                    ck::gemm_q5_k_w8a8_tc(
                        &stream,
                        wb.as_ptr(),
                        xbd.as_ptr() as *const f32,
                        ob.as_mut_ptr() as *mut f32,
                        MV_M,
                        MV_K,
                        tc_n,
                    )
                };
                ck::set_gemm_small_reg(None);
                ck::set_gemm_ws_sk(None);
                match res {
                    Err(e) => {
                        failed = Some(("KERNEL_ERR", format!("n={tc_n} {tag} {e}")));
                        break 'ns;
                    }
                    Ok(false) => {
                        failed = Some((
                            "SKIP",
                            "not handled here (pre-sm_80 or switched off)".into(),
                        ));
                        break 'ns;
                    }
                    Ok(true) => {}
                }
                let (cos, max_rel) = compare(&cu_download_f32(&ob, tc_n * MV_M), &cpu_out);
                worst_cos = worst_cos.min(cos);
                if !(cos > 0.999 && max_rel < 0.05) {
                    failed = Some((
                        "MISCOMPUTE",
                        format!("n={tc_n} {tag} cos={cos:.6} max_rel={max_rel:.4}"),
                    ));
                    break 'ns;
                }
            }
        }
        if let Some((status, detail)) = failed {
            cu_emit(name, status, &detail);
            *counts.entry(status).or_default() += 1;
            continue;
        }
        // (2) the groups, whole tiles (a stream-K split tile's sums run in another order).
        ck::set_gemm_ws_sk(Some(false));
        let gcases: [(usize, usize, [usize; 3], usize); 4] = [
            (16, 2048, [2048, 512, 512], 1408),
            (27, 2560, [512, 136, 120], 700),
            (100, 2048, [2048, 512, 512], 1408),
            (200, 2560, [512, 136, 120], 704),
        ];
        let mut gdetail: Vec<String> = Vec::new();
        for &(gn, gk, ms, mf) in &gcases {
            let short = gn <= 48;
            let tol = gn <= 64;
            let x: Vec<f32> = gen_x(gn * gk, 979);
            let dev: Option<Vec<ck::CudaDeviceBuffer>> = ms
                .iter()
                .chain([mf, mf].iter())
                .enumerate()
                .map(|(i, &m)| {
                    let w = gen_quant_bytes(layout, m, gk, 0x6500 + i as u32);
                    ck::CudaDeviceBuffer::from_host(&stream, &w)
                })
                .collect();
            let outs: Option<Vec<ck::CudaDeviceBuffer>> =
                [ms[0], ms[1], ms[2], mf, mf, mf, ms[0], ms[1], ms[2], mf]
                    .iter()
                    .map(|&m| ck::CudaDeviceBuffer::alloc(&stream, gn * m * 4))
                    .collect();
            let (Some(wd), Some(xb), Some(mut ob)) = (dev, cu_upload_f32(&stream, &x), outs) else {
                failed = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                break;
            };
            let xp = xb.as_ptr() as *const f32;
            let op: Vec<*mut f32> = ob.iter_mut().map(|b| b.as_mut_ptr() as *mut f32).collect();
            // SAFETY: device buffers sized above on `stream`.
            let res = unsafe {
                (|| -> Result<bool, ck::CudaError> {
                    let mut used = true;
                    for i in 0..3 {
                        used &= ck::gemm_q5_k_w8a8_tc(
                            &stream,
                            wd[i].as_ptr(),
                            xp,
                            op[i],
                            ms[i],
                            gk,
                            gn,
                        )?;
                    }
                    used &= ck::gemm_q5_k_w8a8_tc(&stream, wd[3].as_ptr(), xp, op[3], mf, gk, gn)?;
                    used &= ck::gemm_q5_k_w8a8_tc(&stream, wd[4].as_ptr(), xp, op[4], mf, gk, gn)?;
                    ck::silu_mul_f32(&stream, op[3], op[4], op[5], gn * mf)?;
                    used &= ck::gemm_q5_k_group(
                        &stream,
                        &[wd[0].as_ptr(), wd[1].as_ptr(), wd[2].as_ptr()],
                        &[op[6], op[7], op[8]],
                        &ms,
                        xp,
                        gk,
                        gn,
                        false,
                    )?;
                    if !short {
                        used &= ck::gemm_q5_k_group(
                            &stream,
                            &[wd[3].as_ptr(), wd[4].as_ptr()],
                            &[op[9], op[9]],
                            &[mf, mf],
                            xp,
                            gk,
                            gn,
                            true,
                        )?;
                    }
                    Ok(used)
                })()
            };
            match res {
                Err(e) => {
                    failed = Some(("KERNEL_ERR", format!("group n={gn}: {e}")));
                    break;
                }
                Ok(false) => {
                    failed = Some(("SKIP", format!("group n={gn}: not handled here")));
                    break;
                }
                Ok(true) => {}
            }
            let pairs: &[(usize, usize, usize)] = if short {
                &[(0, 6, ms[0]), (1, 7, ms[1]), (2, 8, ms[2])]
            } else {
                &[(0, 6, ms[0]), (1, 7, ms[1]), (2, 8, ms[2]), (5, 9, mf)]
            };
            let mut worst = 0f64;
            let mut n_diff = 0usize;
            for &(r, g, m) in pairs {
                let a = cu_download_f32(&ob[r], gn * m);
                let b = cu_download_f32(&ob[g], gn * m);
                let scale = a.iter().fold(0f32, |s, v| s.max(v.abs())).max(1e-6);
                for (p, q) in a.iter().zip(&b) {
                    if p.to_bits() != q.to_bits() {
                        n_diff += 1;
                        let rel = if tol {
                            ((p - q).abs() / scale) as f64
                        } else {
                            ((p - q).abs() / p.abs().max(1e-6)) as f64
                        };
                        worst = if rel.is_nan() {
                            f64::INFINITY
                        } else {
                            worst.max(rel.max(f64::MIN_POSITIVE))
                        };
                    }
                }
            }
            let ok = if tol { worst <= 1e-5 } else { worst == 0.0 };
            if !ok {
                failed = Some((
                    "MISCOMPUTE",
                    format!(
                        "group n={gn} k={gk} qkv {ms:?} swiglu {mf}: differs from per-matrix launches: max_rel={worst:.3e} ({n_diff} values)"
                    ),
                ));
                break;
            }
            gdetail.push(if tol {
                format!("group n={gn} within {worst:.1e}")
            } else {
                format!("group n={gn} bit-identical")
            });
        }
        ck::set_gemm_ws_sk(None);
        if let Some((status, detail)) = failed {
            cu_emit(name, status, &detail);
            *counts.entry(status).or_default() += 1;
            continue;
        }
        // (3) faster than the batched matvec, at a short and a long prefill batch.
        const PM: usize = 2048;
        const PK: usize = 4096;
        let wp = gen_quant_bytes(layout, PM, PK, 0x8AC9);
        let mut pdetail: Vec<String> = Vec::new();
        let mut slow = false;
        for pn in [8usize, 512] {
            let xp: Vec<f32> = gen_x(pn * PK, 57);
            let (Some(wpb), Some(xpb), Some(mut opb)) = (
                ck::CudaDeviceBuffer::from_host(&stream, &wp),
                cu_upload_f32(&stream, &xp),
                ck::CudaDeviceBuffer::alloc(&stream, pn * PM * 4),
            ) else {
                cu_emit(name, "SLOW", "perf-shape device alloc failed");
                *counts.entry("SLOW").or_default() += 1;
                continue 'q5k;
            };
            let (wptr, xptr, optr) = (
                wpb.as_ptr(),
                xpb.as_ptr() as *const f32,
                opb.as_mut_ptr() as *mut f32,
            );
            let iters = if pn > 64 { 5 } else { 20 };
            // SAFETY: live device buffers sized for (PM,PK,pn); each wrapper syncs.
            let (t_tc, t_mv) = unsafe {
                for _ in 0..2 {
                    let _ = ck::gemm_q5_k_w8a8_tc(&stream, wptr, xptr, optr, PM, PK, pn);
                    let _ =
                        ck::matvec_q5_k_packed_f32_batched(&stream, wptr, xptr, optr, PM, PK, pn);
                }
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = ck::gemm_q5_k_w8a8_tc(&stream, wptr, xptr, optr, PM, PK, pn);
                }
                let tt = t0.elapsed().as_secs_f64();
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ =
                        ck::matvec_q5_k_packed_f32_batched(&stream, wptr, xptr, optr, PM, PK, pn);
                }
                (tt, t1.elapsed().as_secs_f64())
            };
            slow |= t_tc >= t_mv * 0.95;
            pdetail.push(format!(
                "n={pn}: {:.3} vs matvec {:.3} ms",
                t_tc * 1e3 / iters as f64,
                t_mv * 1e3 / iters as f64
            ));
        }
        let detail = format!(
            "cos>={worst_cos:.6} over {} batch sizes; {}; {} ({PM}x{PK})",
            Q5_NS.len(),
            gdetail.join(", "),
            pdetail.join(", ")
        );
        let status = if slow { "SLOW" } else { "OK" };
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    }

    // ---- raw-block int8 tensor-core GEMM (verdict: gemm:raw_w8a8_tc, W8A8 LOSSY) ----
    // Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / Q3_K / IQ3_S / Q2_K / IQ3_XXS / IQ2_XXS /
    // IQ2_XS / IQ2_S / IQ1_S / IQ1_M / type-39 MXFP4 prefill straight off the GGUF blocks
    // (each kernel decodes them into its int8 slab as it stages; no repacked copy; Q4_1 / Q5_1
    // add their block minimum times the activation sum in the fold). Per format: (1) every
    // batch-size class — the register-direct kernel's one, two and three token fragments and
    // its 16- / 24-token chunks and its stream-K form (forced; Q3_K / Q2_K / IQ3_S), the
    // warp-specialized kernel with partial and full token tiles, forced onto the short batches
    // and with its tail tiles stream-K split — at a full
    // and a ragged (200-row) shape, within the fair W8A8 reference's tolerance
    // (int8-round-tripped activations through the format's CPU matvec); (2) faster than the
    // batched matvec it replaces, at 8 and at 512 tokens. One verdict for the sixteen formats.
    #[allow(clippy::never_loop)]
    'raw: for _tc in 0..1usize {
        let name = "gemm:raw_w8a8_tc";
        const RAW_NS: [usize; 10] = [8, 13, 20, 27, 32, 37, 48, 64, 100, 200];
        const PM: usize = 2048;
        const PK: usize = 4096;
        type Bmv = unsafe fn(
            &ck::CudaStream,
            *const std::ffi::c_void,
            *const f32,
            *mut f32,
            usize,
            usize,
            usize,
        ) -> Result<(), ck::CudaError>;
        let fmts: [(&str, ck::CudaPackedKind, Bmv); 16] = [
            (
                "q4_0",
                ck::CudaPackedKind::Q4_0,
                ck::matvec_q4_0_packed_f32_batched,
            ),
            (
                "q5_0",
                ck::CudaPackedKind::Q5_0,
                ck::matvec_q5_0_packed_f32_batched,
            ),
            (
                "iq4_nl",
                ck::CudaPackedKind::Iq4_Nl,
                ck::matvec_iq4_nl_packed_f32_batched,
            ),
            (
                "iq4_xs",
                ck::CudaPackedKind::Iq4_Xs,
                ck::matvec_iq4_xs_packed_f32_batched,
            ),
            (
                "q3_k",
                ck::CudaPackedKind::Q3_K,
                ck::matvec_q3_k_packed_f32_batched,
            ),
            (
                "q4_1",
                ck::CudaPackedKind::Q4_1,
                ck::matvec_q4_1_packed_f32_batched,
            ),
            (
                "q5_1",
                ck::CudaPackedKind::Q5_1,
                ck::matvec_q5_1_packed_f32_batched,
            ),
            (
                "iq3_s",
                ck::CudaPackedKind::Iq3_S,
                ck::matvec_iq3_s_packed_f32_batched,
            ),
            (
                "q2_k",
                ck::CudaPackedKind::Q2_K,
                ck::matvec_q2_k_packed_f32_batched,
            ),
            (
                "iq3_xxs",
                ck::CudaPackedKind::Iq3_Xxs,
                ck::matvec_iq3_xxs_packed_f32_batched,
            ),
            (
                "iq2_xxs",
                ck::CudaPackedKind::Iq2_Xxs,
                ck::matvec_iq2_xxs_packed_f32_batched,
            ),
            (
                "iq1_s",
                ck::CudaPackedKind::Iq1_S,
                ck::matvec_iq1_s_packed_f32_batched,
            ),
            (
                "iq2_xs",
                ck::CudaPackedKind::Iq2_Xs,
                ck::matvec_iq2_xs_packed_f32_batched,
            ),
            (
                "iq2_s",
                ck::CudaPackedKind::Iq2_S,
                ck::matvec_iq2_s_packed_f32_batched,
            ),
            (
                "iq1_m",
                ck::CudaPackedKind::Iq1_M,
                ck::matvec_iq1_m_packed_f32_batched,
            ),
            (
                "mxfp4g",
                ck::CudaPackedKind::Mxfp4Ggml,
                ck::matvec_mxfp4g_packed_f32_batched,
            ),
        ];
        let mut failed: Option<(&str, String)> = None;
        let mut worst_cos = 1.0f64;
        let mut pdetail: Vec<String> = Vec::new();
        let mut slow = false;
        'fmt: for &(dt, kind, bmv) in &fmts {
            let layout = layout_of(dt);
            let cpu = cpu_matvec_for(dt);
            for &(gm, gk) in &[(MV_M, MV_K), (200usize, 2560usize)] {
                let w = gen_quant_bytes(layout, gm, gk, 0x7A11 ^ gm as u32);
                for &tc_n in &RAW_NS {
                    let xb_host: Vec<f32> = gen_x(tc_n * gk, 4251);
                    let mut cpu_out = vec![0f32; tc_n * gm];
                    for r in 0..tc_n {
                        let xr = int8_act_roundtrip(&xb_host[r * gk..(r + 1) * gk]);
                        let mut row = vec![0f32; gm];
                        cpu(&w, &xr, &mut row, gm, gk);
                        cpu_out[r * gm..(r + 1) * gm].copy_from_slice(&row);
                    }
                    let (Some(wb), Some(xbd), Some(mut ob)) = (
                        ck::CudaDeviceBuffer::from_host(&stream, &w),
                        cu_upload_f32(&stream, &xb_host),
                        ck::CudaDeviceBuffer::alloc(&stream, tc_n * gm * 4),
                    ) else {
                        failed = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                        break 'fmt;
                    };
                    // (force to the warp-specialized kernel, force its stream-K tail, force the
                    // register-direct kernel's stream-K form — Q3_K / Q2_K at 9..24 tokens,
                    // IQ3_S at 8..24; it engages on its own only past these shapes — tag)
                    type Run = (Option<bool>, Option<bool>, Option<bool>, &'static str);
                    let runs: &[Run] = if tc_n <= 24 {
                        &[
                            (None, None, None, "reg"),
                            (None, None, Some(true), "reg+sk"),
                            (Some(false), None, None, "ws"),
                        ]
                    } else if tc_n <= 48 {
                        &[(None, None, None, "reg"), (Some(false), None, None, "ws")]
                    } else {
                        &[
                            (None, Some(false), None, "ws"),
                            (None, Some(true), None, "ws+sk"),
                        ]
                    };
                    for &(small, split, reg_sk, tag) in runs {
                        ck::set_gemm_small_reg(small);
                        ck::set_gemm_ws_sk(split);
                        ck::set_gemm_reg_sk(reg_sk);
                        // SAFETY: live device buffers on `stream` sized for (N,M)/(N,K).
                        let res = unsafe {
                            ck::gemm_raw_w8a8(
                                &stream,
                                kind,
                                wb.as_ptr(),
                                xbd.as_ptr() as *const f32,
                                ob.as_mut_ptr() as *mut f32,
                                gm,
                                gk,
                                tc_n,
                            )
                        };
                        ck::set_gemm_small_reg(None);
                        ck::set_gemm_ws_sk(None);
                        ck::set_gemm_reg_sk(None);
                        match res {
                            Err(e) => {
                                failed = Some(("KERNEL_ERR", format!("{dt} n={tc_n} {tag} {e}")));
                                break 'fmt;
                            }
                            Ok(false) => {
                                failed = Some((
                                    "SKIP",
                                    "not handled here (pre-sm_80 or RUSTLLAMA_GEMM_RAW=0)".into(),
                                ));
                                break 'fmt;
                            }
                            Ok(true) => {}
                        }
                        let (cos, max_rel) = compare(&cu_download_f32(&ob, tc_n * gm), &cpu_out);
                        worst_cos = worst_cos.min(cos);
                        if !(cos > 0.999 && max_rel < 0.05) {
                            failed = Some((
                                "MISCOMPUTE",
                                format!(
                                    "{dt} {gm}x{gk} n={tc_n} {tag} cos={cos:.6} max_rel={max_rel:.4}"
                                ),
                            ));
                            break 'fmt;
                        }
                    }
                }
            }
            // (2) faster than the batched matvec, at a short and a long prefill batch.
            let wp = gen_quant_bytes(layout, PM, PK, 0x8ACA);
            for pn in [8usize, 512] {
                let xp: Vec<f32> = gen_x(pn * PK, 57);
                let (Some(wpb), Some(xpb), Some(mut opb)) = (
                    ck::CudaDeviceBuffer::from_host(&stream, &wp),
                    cu_upload_f32(&stream, &xp),
                    ck::CudaDeviceBuffer::alloc(&stream, pn * PM * 4),
                ) else {
                    cu_emit(name, "SLOW", "perf-shape device alloc failed");
                    *counts.entry("SLOW").or_default() += 1;
                    continue 'raw;
                };
                let (wptr, xptr, optr) = (
                    wpb.as_ptr(),
                    xpb.as_ptr() as *const f32,
                    opb.as_mut_ptr() as *mut f32,
                );
                let iters = if pn > 64 { 3 } else { 10 };
                // SAFETY: live device buffers sized for (PM,PK,pn); each wrapper syncs.
                let (t_tc, t_mv) = unsafe {
                    for _ in 0..2 {
                        let _ = ck::gemm_raw_w8a8(&stream, kind, wptr, xptr, optr, PM, PK, pn);
                        let _ = bmv(&stream, wptr, xptr, optr, PM, PK, pn);
                    }
                    let t0 = std::time::Instant::now();
                    for _ in 0..iters {
                        let _ = ck::gemm_raw_w8a8(&stream, kind, wptr, xptr, optr, PM, PK, pn);
                    }
                    let tt = t0.elapsed().as_secs_f64();
                    let t1 = std::time::Instant::now();
                    for _ in 0..iters {
                        let _ = bmv(&stream, wptr, xptr, optr, PM, PK, pn);
                    }
                    (tt, t1.elapsed().as_secs_f64())
                };
                slow |= t_tc >= t_mv * 0.95;
                pdetail.push(format!(
                    "{dt} n={pn}: {:.3} vs {:.3} ms",
                    t_tc * 1e3 / iters as f64,
                    t_mv * 1e3 / iters as f64
                ));
            }
        }
        // (3) the SwiGLU epilogue the warp-specialized int8 kernel applies to an armed `up`
        // GEMM (whole and stream-K tiles): bit-identical to `up` then silu_mul — here and on
        // the int8 repack ladder (Q8_0) the same kernel runs.
        let mut edetail = String::new();
        if failed.is_none() {
            let (em, ek) = (1408usize, 2560usize);
            'epi: for (tag, kind) in [
                ("q4_0", ck::CudaPackedKind::Q4_0),
                ("q8_0", ck::CudaPackedKind::Q8_0),
            ] {
                let lay = LAYOUTS.iter().find(|l| l.name == tag).expect("layout");
                let w = gen_quant_bytes(lay, em, ek, 0x51E0);
                for (en, split) in [(100usize, false), (200, true)] {
                    let x = gen_x(en * ek, 77);
                    let gt = gen_x(en * em, 78);
                    let (Some(wb), Some(xb), Some(gb), Some(mut ub), Some(mut fb)) = (
                        ck::CudaDeviceBuffer::from_host(&stream, &w),
                        cu_upload_f32(&stream, &x),
                        cu_upload_f32(&stream, &gt),
                        ck::CudaDeviceBuffer::alloc(&stream, en * em * 4),
                        ck::CudaDeviceBuffer::alloc(&stream, en * em * 4),
                    ) else {
                        failed = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                        break 'epi;
                    };
                    let (up, fu) = (ub.as_mut_ptr() as *mut f32, fb.as_mut_ptr() as *mut f32);
                    let xp = xb.as_ptr() as *const f32;
                    let gp = gb.as_ptr() as *const f32;
                    ck::set_gemm_ws_sk(Some(split));
                    // SAFETY: live device buffers sized for (en, em, ek) on `stream`.
                    let res = unsafe {
                        (|| -> Result<bool, ck::CudaError> {
                            let gemm = |o: *mut f32| -> Result<bool, ck::CudaError> {
                                if kind == ck::CudaPackedKind::Q8_0 {
                                    ck::gemm_q8_0_w8a8_tc(&stream, wb.as_ptr(), xp, o, em, ek, en)
                                        .map(|_| true)
                                } else {
                                    ck::gemm_raw_w8a8(&stream, kind, wb.as_ptr(), xp, o, em, ek, en)
                                }
                            };
                            let used = gemm(up)?;
                            ck::silu_mul_f32(&stream, gp, up, up, en * em)?;
                            ck::gemm_arm_silu_gate(&stream, gp);
                            let used2 = gemm(fu);
                            let done = ck::gemm_take_silu_done(&stream);
                            Ok(used && used2? && done)
                        })()
                    };
                    ck::set_gemm_ws_sk(None);
                    match res {
                        Err(e) => {
                            failed = Some(("KERNEL_ERR", format!("epilogue {tag} n={en}: {e}")));
                            break 'epi;
                        }
                        Ok(false) => {
                            failed = Some((
                                "MISCOMPUTE",
                                format!("epilogue {tag} n={en}: not applied by the kernel"),
                            ));
                            break 'epi;
                        }
                        Ok(true) => {}
                    }
                    let a = cu_download_f32(&ub, en * em);
                    let b = cu_download_f32(&fb, en * em);
                    let nd = a
                        .iter()
                        .zip(&b)
                        .filter(|(p, q)| p.to_bits() != q.to_bits())
                        .count();
                    if nd != 0 {
                        failed = Some((
                            "MISCOMPUTE",
                            format!("epilogue {tag} n={en}: {nd} values differ from up + silu_mul"),
                        ));
                        break 'epi;
                    }
                }
            }
            edetail = "SwiGLU epilogue bit-identical (q4_0, q8_0; whole + stream-K); ".into();
        }
        // (4) the grouped SwiGLU launch (gate + up in one, the product's quantization for the
        // down projection under a hold): `act` bit-identical to gate and up launched one by
        // one (whole tiles) then silu_mul, and a down projection over the held quantization
        // bit-identical to one quantizing the product itself.
        let mut gdetail = String::new();
        if failed.is_none() {
            let (gm, dm) = (1536usize, 512usize);
            let q40 = ck::CudaPackedKind::Q4_0;
            ck::set_gemm_ws_sk(Some(false));
            // K = 1152: a 32-weight format's K % 128 row (Gemma 3 1B), whole 128-weight rounds
            // of the warp-specialized kernel, one by one and grouped.
            'grp: for (tag, kind, gk) in [
                ("q4_0", ck::CudaPackedKind::Q4_0, 2560usize),
                ("q4_1", ck::CudaPackedKind::Q4_1, 2560),
                ("q3_k", ck::CudaPackedKind::Q3_K, 2560),
                ("iq4_xs", ck::CudaPackedKind::Iq4_Xs, 2560),
                ("iq2_xxs", ck::CudaPackedKind::Iq2_Xxs, 2560),
                ("iq2_s", ck::CudaPackedKind::Iq2_S, 2560),
                ("iq1_m", ck::CudaPackedKind::Iq1_M, 2560),
                ("q5_0", ck::CudaPackedKind::Q5_0, 1152),
                ("q4_1", ck::CudaPackedKind::Q4_1, 1152),
                ("mxfp4g", ck::CudaPackedKind::Mxfp4Ggml, 1152),
            ] {
                let lay = layout_of(tag);
                let ld = LAYOUTS.iter().find(|l| l.name == "q4_0").expect("layout");
                let wg = gen_quant_bytes(lay, gm, gk, 0x6A10);
                let wu = gen_quant_bytes(lay, gm, gk, 0x6A11);
                let wdn = gen_quant_bytes(ld, dm, gm, 0x6A12);
                for gn in [100usize, 200] {
                    let x = gen_x(gn * gk, 91);
                    let (
                        Some(wgb),
                        Some(wub),
                        Some(wdb),
                        Some(xb),
                        Some(mut gb),
                        Some(mut ub),
                        Some(mut ab),
                        Some(mut r1b),
                        Some(mut r2b),
                    ) = (
                        ck::CudaDeviceBuffer::from_host(&stream, &wg),
                        ck::CudaDeviceBuffer::from_host(&stream, &wu),
                        ck::CudaDeviceBuffer::from_host(&stream, &wdn),
                        cu_upload_f32(&stream, &x),
                        ck::CudaDeviceBuffer::alloc(&stream, gn * gm * 4),
                        ck::CudaDeviceBuffer::alloc(&stream, gn * gm * 4),
                        ck::CudaDeviceBuffer::alloc(&stream, gn * gm * 4),
                        ck::CudaDeviceBuffer::alloc(&stream, gn * dm * 4),
                        ck::CudaDeviceBuffer::alloc(&stream, gn * dm * 4),
                    )
                    else {
                        failed = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                        break 'grp;
                    };
                    let (gp, up, ap) = (
                        gb.as_mut_ptr() as *mut f32,
                        ub.as_mut_ptr() as *mut f32,
                        ab.as_mut_ptr() as *mut f32,
                    );
                    let (r1, r2) = (r1b.as_mut_ptr() as *mut f32, r2b.as_mut_ptr() as *mut f32);
                    let (wgp, wup, wdp) = (wgb.as_ptr(), wub.as_ptr(), wdb.as_ptr());
                    let xp = xb.as_ptr() as *const f32;
                    // SAFETY: live device buffers sized for (gn, gm, gk, dm) on `stream`.
                    let res = unsafe {
                        (|| -> Result<bool, ck::CudaError> {
                            let a = ck::gemm_raw_w8a8(&stream, kind, wgp, xp, gp, gm, gk, gn)?;
                            let b = ck::gemm_raw_w8a8(&stream, kind, wup, xp, up, gm, gk, gn)?;
                            ck::silu_mul_f32(&stream, gp, up, up, gn * gm)?;
                            let c = ck::gemm_raw_w8a8(&stream, q40, wdp, up, r1, dm, gm, gn)?;
                            ck::gemm_quant_hold(&stream, true);
                            let grouped =
                                ck::gemm_raw_swiglu(&stream, kind, wgp, wup, xp, ap, gm, gk, gn)
                                    .and_then(|g| {
                                        Ok(g && ck::gemm_raw_w8a8(
                                            &stream, q40, wdp, ap, r2, dm, gm, gn,
                                        )?)
                                    });
                            ck::gemm_quant_hold(&stream, false);
                            Ok(a && b && c && grouped?)
                        })()
                    };
                    let what = match res {
                        Err(e) => Some(("KERNEL_ERR", format!("grouped SwiGLU {tag} n={gn}: {e}"))),
                        Ok(false) => Some((
                            "MISCOMPUTE",
                            format!("grouped SwiGLU {tag} n={gn}: not run by the kernels"),
                        )),
                        Ok(true) => {
                            let nd = |p: &ck::CudaDeviceBuffer, q: &ck::CudaDeviceBuffer, ne| {
                                let (a, b) = (cu_download_f32(p, ne), cu_download_f32(q, ne));
                                a.iter()
                                    .zip(&b)
                                    .filter(|(u, v)| u.to_bits() != v.to_bits())
                                    .count()
                            };
                            let (n_act, n_dn) = (nd(&ub, &ab, gn * gm), nd(&r1b, &r2b, gn * dm));
                            (n_act + n_dn != 0).then(|| {
                                (
                                    "MISCOMPUTE",
                                    format!(
                                        "grouped SwiGLU {tag} n={gn}: {n_act} product / {n_dn} down values differ"
                                    ),
                                )
                            })
                        }
                    };
                    if what.is_some() {
                        failed = what;
                        break 'grp;
                    }
                }
            }
            ck::set_gemm_ws_sk(None);
            if failed.is_none() {
                gdetail =
                    "grouped SwiGLU + down quant bit-identical (q4_0, q4_1, q3_k, iq4_xs, iq2_xxs, iq2_s, iq1_m; k%128 q5_0, q4_1, mxfp4g); ".into();
            }
        }
        // (5) Q8_0 / Q5_0 / Q4_0 / IQ4_NL / MXFP4 rows of 128-weight multiples that are not
        // whole 256s (Gemma 3 1B's 1152, Qwen2.5-0.5B's 896): the raw blocks' int8 GEMM in its K % 128 form
        // (gemm_legacy_w8a8_dense), within the fair W8A8 reference's tolerance at both tile
        // widths and ragged rows / tokens; and its time vs the batched matvec at 512 tokens.
        let mut ldetail = String::new();
        if failed.is_none() {
            'leg: for (tag, kind) in [
                ("q8_0", ck::CudaPackedKind::Q8_0),
                ("q5_0", ck::CudaPackedKind::Q5_0),
                ("q4_0", ck::CudaPackedKind::Q4_0),
                ("iq4_nl", ck::CudaPackedKind::Iq4_Nl),
                ("mxfp4g", ck::CudaPackedKind::Mxfp4Ggml),
            ] {
                let lay = layout_of(tag);
                let cpu = cpu_matvec_for(tag);
                for &(lm, lk) in &[(1000usize, 1152usize), (200, 896)] {
                    let w = gen_quant_bytes(lay, lm, lk, 0x1E6A ^ lm as u32);
                    for ln in [5usize, 16, 17, 40, 200] {
                        let xh = gen_x(ln * lk, 4417);
                        let mut cpu_out = vec![0f32; ln * lm];
                        for r in 0..ln {
                            let xr = int8_act_roundtrip(&xh[r * lk..(r + 1) * lk]);
                            cpu(&w, &xr, &mut cpu_out[r * lm..(r + 1) * lm], lm, lk);
                        }
                        let (Some(wb), Some(xb), Some(mut ob)) = (
                            ck::CudaDeviceBuffer::from_host(&stream, &w),
                            cu_upload_f32(&stream, &xh),
                            ck::CudaDeviceBuffer::alloc(&stream, ln * lm * 4),
                        ) else {
                            failed = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                            break 'leg;
                        };
                        // SAFETY: live device buffers on `stream` sized for (ln, lm, lk).
                        let res = unsafe {
                            ck::gemm_legacy_w8a8_dense(
                                &stream,
                                kind,
                                wb.as_ptr(),
                                xb.as_ptr() as *const f32,
                                ob.as_mut_ptr() as *mut f32,
                                lm,
                                lk,
                                ln,
                            )
                        };
                        match res {
                            Err(e) => {
                                failed = Some(("KERNEL_ERR", format!("k%128 {tag} n={ln}: {e}")));
                                break 'leg;
                            }
                            Ok(false) => {
                                failed = Some(("MISCOMPUTE", format!("k%128 {tag}: not handled")));
                                break 'leg;
                            }
                            Ok(true) => {}
                        }
                        // Graded as gemm:moe_down_w8a8 grades this kernel: the integer dot
                        // is exact, so against the fair reference only the f32 fold order
                        // differs — the worst error relative to the largest output (a
                        // per-element relative error is dominated by near-zero outputs).
                        let got = cu_download_f32(&ob, ln * lm);
                        let (cos, _) = compare(&got, &cpu_out);
                        let se = scale_err(&got, &cpu_out);
                        worst_cos = worst_cos.min(cos);
                        if !(cos > 0.99999 && se <= 1e-3) {
                            failed = Some((
                                "MISCOMPUTE",
                                format!(
                                    "k%128 {tag} {lm}x{lk} n={ln} cos={cos:.6} worst/scale={se:.3e}"
                                ),
                            ));
                            break 'leg;
                        }
                    }
                }
                // Time at a Gemma 3 1B FFN shape, 512 tokens, vs the batched matvec.
                let (pm, pk, pn) = (6912usize, 1152usize, 512usize);
                let wp = gen_quant_bytes(lay, pm, pk, 0x1E6B);
                let xp = gen_x(pn * pk, 58);
                let (Some(wpb), Some(xpb), Some(mut opb)) = (
                    ck::CudaDeviceBuffer::from_host(&stream, &wp),
                    cu_upload_f32(&stream, &xp),
                    ck::CudaDeviceBuffer::alloc(&stream, pn * pm * 4),
                ) else {
                    continue;
                };
                let (wptr, xptr, optr) = (
                    wpb.as_ptr(),
                    xpb.as_ptr() as *const f32,
                    opb.as_mut_ptr() as *mut f32,
                );
                let bmv = |w, x, o| {
                    // SAFETY: the caller's live device buffers sized for (pm, pk, pn).
                    unsafe { ck::launch_packed_matvec_batched(&stream, kind, w, x, o, pm, pk, pn) }
                };
                // SAFETY: live device buffers sized for (pm, pk, pn); each wrapper syncs.
                let (t_l, t_mv) = unsafe {
                    for _ in 0..2 {
                        let _ =
                            ck::gemm_legacy_w8a8_dense(&stream, kind, wptr, xptr, optr, pm, pk, pn);
                        let _ = bmv(wptr, xptr, optr);
                    }
                    let t0 = std::time::Instant::now();
                    for _ in 0..5 {
                        let _ =
                            ck::gemm_legacy_w8a8_dense(&stream, kind, wptr, xptr, optr, pm, pk, pn);
                    }
                    let tl = t0.elapsed().as_secs_f64();
                    let t1 = std::time::Instant::now();
                    for _ in 0..5 {
                        let _ = bmv(wptr, xptr, optr);
                    }
                    (tl, t1.elapsed().as_secs_f64())
                };
                slow |= t_l >= t_mv * 0.95;
                ldetail.push_str(&format!(
                    "k%128 {tag} {pm}x{pk} n={pn}: {:.3} vs {:.3} ms; ",
                    t_l * 1e3 / 5.0,
                    t_mv * 1e3 / 5.0
                ));
            }
        }
        if let Some((status, detail)) = failed {
            cu_emit(name, status, &detail);
            *counts.entry(status).or_default() += 1;
            continue;
        }
        let detail = format!(
            "cos>={worst_cos:.6} over {} batch sizes x 2 shapes; {edetail}{gdetail}{ldetail}vs matvec ({PM}x{PK}): {}",
            RAW_NS.len(),
            pdetail.join(", ")
        );
        let status = if slow { "SLOW" } else { "OK" };
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    }

    // ---- Q6_K int8 prefill GEMM (gemm:q6_k_via_q8_0) ----
    // The path Q6_K tensors take on prefill (ffn_down / attn_v of a Q4_K_M model). The
    // default kernels read the Q6_K blocks themselves (RSL_W8_Q6K: the int8 is q - 32, each
    // sub-block two k16 MMAs combined with its per-16 scales — exact Q6_K, int8 activations),
    // so they are graded against the FAIR W8A8 reference (int8-round-tripped activations
    // through the Q6_K CPU matvec) as the raw formats are. The staged reference run (the
    // forced-off `small_reg` switch) still goes through the Q6_K -> Q8_0 re-quantized repack,
    // so it is held to direction only (cosine, against the CPU and the default kernels).
    // Batch sizes: the register-direct kernel's one, two, three and four token fragments
    // (8, 13, 16, 21, 27, 32), the warp-specialized kernel with part and whole token tiles
    // (37, 48, 64, 200), and from 64 tokens its stream-K tail forced on.
    #[allow(clippy::never_loop)]
    for _tc in 0..1usize {
        let name = "gemm:q6_k_via_q8_0";
        let layout = LAYOUTS.iter().find(|l| l.name == "q6_k").expect("layout");
        let cpu = cpu_matvec_for("q6_k");
        const Q6_NS: [usize; 10] = [8, 13, 16, 21, 27, 32, 37, 48, 64, 200];
        let mut failed: Option<(&str, String)> = None;
        let mut worst = (1.0f64, 0.0f64, 1.0f64); // cos vs CPU, max_rel vs CPU, cos vs staged
        for &tc_n in &Q6_NS {
            let xb_host: Vec<f32> = gen_x(tc_n * MV_K, 4242);
            let Some((w, _)) = finite_ref(layout, cpu, &xb_host[..MV_K]) else {
                failed = Some(("SKIP", "no-finite-reference".to_string()));
                break;
            };
            let mut cpu_out = vec![0f32; tc_n * MV_M];
            for r in 0..tc_n {
                let xr = int8_act_roundtrip(&xb_host[r * MV_K..(r + 1) * MV_K]);
                let mut row = vec![0f32; MV_M];
                cpu(&w, &xr, &mut row, MV_M, MV_K);
                cpu_out[r * MV_M..(r + 1) * MV_M].copy_from_slice(&row);
            }
            let (Some(wb), Some(xbd), Some(mut ob)) = (
                ck::CudaDeviceBuffer::from_host(&stream, &w),
                cu_upload_f32(&stream, &xb_host),
                ck::CudaDeviceBuffer::alloc(&stream, tc_n * MV_M * 4),
            ) else {
                failed = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                break;
            };
            // [staged kernels, default kernels, (64+) default with the stream-K tail forced]
            // on the same device buffers.
            let mut outs: Vec<Vec<f32>> = Vec::new();
            let runs: &[(Option<bool>, Option<bool>)] = if tc_n >= 64 {
                &[(Some(false), None), (None, None), (None, Some(true))]
            } else {
                &[(Some(false), None), (None, None)]
            };
            for &(force, split) in runs {
                ck::set_gemm_small_reg(force);
                ck::set_gemm_ws_sk(split);
                // SAFETY: live device buffers on `stream` sized for (N,M)/(N,K).
                let res = unsafe {
                    ck::gemm_q6_k_via_q8_0(
                        &stream,
                        wb.as_ptr(),
                        xbd.as_ptr() as *const f32,
                        ob.as_mut_ptr() as *mut f32,
                        MV_M,
                        MV_K,
                        tc_n,
                    )
                };
                ck::set_gemm_small_reg(None);
                ck::set_gemm_ws_sk(None);
                if let Err(e) = res {
                    failed = Some(("KERNEL_ERR", format!("n={tc_n} {e}")));
                    break;
                }
                outs.push(cu_download_f32(&ob, tc_n * MV_M));
            }
            if failed.is_some() {
                break;
            }
            let (cos_s, _) = compare(&outs[0], &cpu_out);
            for (ri, out) in outs.iter().enumerate().skip(1) {
                let (cos_c, rel_c) = compare(out, &cpu_out);
                let (cos_k, _) = compare(out, &outs[0]);
                worst = (worst.0.min(cos_c), worst.1.max(rel_c), worst.2.min(cos_k));
                if !(cos_c > 0.999 && rel_c < 0.05 && cos_k > 0.9999 && cos_s > 0.999) {
                    let tag = if ri == 2 { "ws+sk" } else { "default" };
                    failed = Some((
                        "MISCOMPUTE",
                        format!(
                            "n={tc_n} {tag} vs-cpu cos={cos_c:.7} max_rel={rel_c:.5}; vs-staged \
                             cos={cos_k:.6}; staged vs-cpu cos={cos_s:.6}"
                        ),
                    ));
                    break;
                }
            }
            if failed.is_some() {
                break;
            }
        }
        let (status, detail) = match failed {
            Some((st, d)) => (st, d),
            None => (
                "OK",
                format!(
                    "vs fair W8A8 ref: cos>={:.7} max_rel<={:.2e}; vs staged (re-quantized): \
                     cos>={:.6} (n={Q6_NS:?})",
                    worst.0, worst.1, worst.2
                ),
            ),
        };
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    }

    // ---- Q8_0 int8 tensor-core GEMM (verdict: gemm:q8_0_w8a8_tc, W8A8 LOSSY; T3c) ----
    // The Q8_0 twin of the Q4_K W8A8 TC probe. Same two-part gate: (1) correctness
    // vs the FAIR W8A8 reference (per-32 int8 activation round-trip then the f32
    // Q8_0 matvec — int8 TC math is exact, only quant rounding differs); (2) it must
    // beat the Q8_0 prefill fallback on-device. Q8_0 has NO weight-reuse f32 GEMM,
    // so the perf baseline is the f32 BATCHED matvec (what the TC path replaces).
    // Batch sizes as the Q6_K probe's: the default kernels (the raw-block ones, RSL_W8_Q80 —
    // register-direct, warp-specialized, from 64 tokens also with the stream-K tail forced)
    // are also graded against the staged kernels (the forced-off `small_reg` run, over the
    // int8 repack): the same int8 codes and scales, only the float sum grouping differs.
    #[allow(clippy::never_loop)]
    for _tc in 0..1usize {
        let name = "gemm:q8_0_w8a8_tc";
        let layout = LAYOUTS.iter().find(|l| l.name == "q8_0").expect("layout");
        let cpu = cpu_matvec_for("q8_0");
        const Q8_NS: [usize; 10] = [8, 13, 16, 21, 27, 32, 37, 48, 64, 200];
        let mut failed: Option<(&str, String)> = None;
        for &tc_n in &Q8_NS {
            let xb_host: Vec<f32> = gen_x(tc_n * MV_K, 4242);
            let Some((w, _)) = finite_ref(layout, cpu, &xb_host[..MV_K]) else {
                failed = Some(("SKIP", "no-finite-reference".to_string()));
                break;
            };
            let mut cpu_out = vec![0f32; tc_n * MV_M];
            for r in 0..tc_n {
                let xr = int8_act_roundtrip(&xb_host[r * MV_K..(r + 1) * MV_K]);
                let mut row = vec![0f32; MV_M];
                cpu(&w, &xr, &mut row, MV_M, MV_K);
                cpu_out[r * MV_M..(r + 1) * MV_M].copy_from_slice(&row);
            }
            let (Some(wb), Some(xbd), Some(mut ob)) = (
                ck::CudaDeviceBuffer::from_host(&stream, &w),
                cu_upload_f32(&stream, &xb_host),
                ck::CudaDeviceBuffer::alloc(&stream, tc_n * MV_M * 4),
            ) else {
                failed = Some(("KERNEL_ERR", "device-alloc-failed".to_string()));
                break;
            };
            // [staged kernels, default kernels, (64+) default with the stream-K tail forced]
            // on the same device buffers.
            let mut outs: Vec<Vec<f32>> = Vec::new();
            let runs: &[(Option<bool>, Option<bool>)] = if tc_n >= 64 {
                &[(Some(false), None), (None, None), (None, Some(true))]
            } else {
                &[(Some(false), None), (None, None)]
            };
            for &(force, split) in runs {
                ck::set_gemm_small_reg(force);
                ck::set_gemm_ws_sk(split);
                // SAFETY: live device buffers on `stream` sized for (N,M)/(N,K).
                let res = unsafe {
                    ck::gemm_q8_0_w8a8_tc(
                        &stream,
                        wb.as_ptr(),
                        xbd.as_ptr() as *const f32,
                        ob.as_mut_ptr() as *mut f32,
                        MV_M,
                        MV_K,
                        tc_n,
                    )
                };
                ck::set_gemm_small_reg(None);
                ck::set_gemm_ws_sk(None);
                if let Err(e) = res {
                    failed = Some(("KERNEL_ERR", format!("n={tc_n} {e}")));
                    break;
                }
                outs.push(cu_download_f32(&ob, tc_n * MV_M));
            }
            if failed.is_some() {
                break;
            }
            let (cos_s, rel_s) = compare(&outs[0], &cpu_out);
            for (ri, out) in outs.iter().enumerate().skip(1) {
                let (cos_k, rel_k) = compare(out, &outs[0]);
                let (cos_d, rel_d) = compare(out, &cpu_out);
                if !(cos_k > 0.99999
                    && rel_k < 0.01
                    && cos_s > 0.999
                    && rel_s < 0.05
                    && cos_d > 0.999
                    && rel_d < 0.05)
                {
                    let tag = if ri == 2 { "ws+sk" } else { "default" };
                    failed = Some((
                        "MISCOMPUTE",
                        format!(
                            "n={tc_n} {tag} vs-staged cos={cos_k:.7} max_rel={rel_k:.5}; vs-cpu \
                             staged cos={cos_s:.6} max_rel={rel_s:.4}, {tag} cos={cos_d:.6} \
                             max_rel={rel_d:.4}"
                        ),
                    ));
                    break;
                }
            }
            if failed.is_some() {
                break;
            }
        }
        if let Some((st, d)) = failed {
            cu_emit(name, st, &d);
            *counts.entry(st).or_default() += 1;
            continue;
        }
        const PM: usize = 2048;
        const PK: usize = 4096;
        const PN: usize = 512;
        const WARMUP: usize = 3;
        const ITERS: usize = 20;
        let wp = gen_quant_bytes(layout, PM, PK, 0x8AC8);
        let xp: Vec<f32> = gen_x(PN * PK, 55);
        let (Some(wpb), Some(xpb), Some(mut opb)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &wp),
            cu_upload_f32(&stream, &xp),
            ck::CudaDeviceBuffer::alloc(&stream, PN * PM * 4),
        ) else {
            cu_emit(name, "SLOW", "perf-shape device alloc failed");
            *counts.entry("SLOW").or_default() += 1;
            continue;
        };
        let (wptr, xptr, optr) = (
            wpb.as_ptr(),
            xpb.as_ptr() as *const f32,
            opb.as_mut_ptr() as *mut f32,
        );
        // SAFETY: live device buffers sized for (PM,PK,PN); each wrapper syncs.
        let (t_tc, t_bat) = unsafe {
            for _ in 0..WARMUP {
                let _ = ck::gemm_q8_0_w8a8_tc(&stream, wptr, xptr, optr, PM, PK, PN);
                let _ = ck::matvec_q8_0_packed_f32_batched(&stream, wptr, xptr, optr, PM, PK, PN);
            }
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::gemm_q8_0_w8a8_tc(&stream, wptr, xptr, optr, PM, PK, PN);
            }
            let tt = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::matvec_q8_0_packed_f32_batched(&stream, wptr, xptr, optr, PM, PK, PN);
            }
            let tb = t1.elapsed().as_secs_f64();
            (tt, tb)
        };
        let detail = format!(
            "tc {:.3} vs f32bat {:.3} ms/call ({PM}x{PK}x{PN})",
            t_tc * 1e3 / ITERS as f64,
            t_bat * 1e3 / ITERS as f64,
        );
        if t_tc < t_bat * 0.95 {
            cu_emit(name, "OK", &detail);
            *counts.entry("OK").or_default() += 1;
        } else {
            cu_emit(name, "SLOW", &detail);
            *counts.entry("SLOW").or_default() += 1;
        }
    }

    // ---- Q8_0 W8A8 128x64 TILE correctness (opt-in: RUSTLLAMA_GEMM_128x64) ----
    // The 128x64 prefill GEMM tile is the SAME int8-TC math as the 64x64/128x128
    // kernels, only the warp->fragment tiling differs — so the one thing that can
    // break it is an indexing bug in the frag map / scale fold / masked write-out.
    // This probe grades THAT: it runs ONLY when the env that routes N>=64 through
    // the 128x64 kernel is set (so the user's A/B run validates it in the same
    // pass), at N=128 (a full 2 token-blocks so both wmc halves are exercised),
    // vs the identical fair-W8A8 reference the 64x64 probe uses. The env is read
    // once by the launcher at first call, so the user must export it at process
    // start (`RUSTLLAMA_GEMM_128x64=1 rustllama doctor --cuda-parity`).
    #[allow(clippy::never_loop)]
    for _t1x64 in 0..1usize {
        if std::env::var("RUSTLLAMA_GEMM_128x64").is_err() {
            break; // not opted in → the launcher stays on the 64x64 path, nothing to grade
        }
        const N2: usize = 128;
        let name = "gemm:q8_0_w8a8_tc_128x64";
        let layout = LAYOUTS.iter().find(|l| l.name == "q8_0").expect("layout");
        let cpu = cpu_matvec_for("q8_0");
        let xb_host: Vec<f32> = gen_x(N2 * MV_K, 0x1264);
        let Some((w, _)) = finite_ref(layout, cpu, &xb_host[..MV_K]) else {
            cu_emit(name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let mut cpu_out = vec![0f32; N2 * MV_M];
        for r in 0..N2 {
            let xr = int8_act_roundtrip(&xb_host[r * MV_K..(r + 1) * MV_K]);
            let mut row = vec![0f32; MV_M];
            cpu(&w, &xr, &mut row, MV_M, MV_K);
            cpu_out[r * MV_M..(r + 1) * MV_M].copy_from_slice(&row);
        }
        let (Some(wb), Some(xbd), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            cu_upload_f32(&stream, &xb_host),
            ck::CudaDeviceBuffer::alloc(&stream, N2 * MV_M * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: live device buffers on `stream` sized for (N2,M)/(N2,K). With the
        // env set, the launcher routes this N>=64 call through the 128x64 kernel.
        let res = unsafe {
            ck::gemm_q8_0_w8a8_tc(
                &stream,
                wb.as_ptr(),
                xbd.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                MV_M,
                MV_K,
                N2,
            )
        };
        if let Err(e) = res {
            cu_emit(name, "KERNEL_ERR", &format!("{e}"));
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        }
        // Grade with the abs-floored TC grader (cu_tc_grade), NOT compare()'s bare
        // max_rel: a W8A8 GEMM has near-zero reference elements where
        // |g-c|/(|c|+1e-3) false-trips — `cos=1.000000` but max_rel blows up on one
        // ref≈0 element (the documented trap; the N=8 probe above only dodges it
        // because its data has no such element). cu_tc_grade uses numpy-allclose
        // (abs_tol = 2% of the output peak) so quant noise on a near-zero element
        // passes while a GROSS frag-map/scale bug still fails — AND it localizes the
        // worst element to (row, col) so a real bug points at the clustered rows.
        let gpu_out = cu_download_f32(&ob, N2 * MV_M);
        cu_tc_grade(name, &gpu_out, &cpu_out, MV_M, &mut counts);
    }

    // The 128x128 @ 1024-thread (32-warp) prefill GEMM tile — SAME int8-TC math +
    // per-32 scale fold + shared staging helper as the 64x64/128x64 kernels, only
    // the warp->fragment map (8x4 warps, 1x2 frag pair/warp) + thread count differ.
    // What can break it: the frag map / scale fold / masked write-out at 32 warps.
    // Runs ONLY when RUSTLLAMA_GEMM_128T routes N>=128 through the 128t kernel (so
    // the user's perf A/B validates it in the same pass), at N=256 (2 full 128-token
    // blocks so both token halves + all 8 frag rows are exercised), graded vs the
    // same fair-W8A8 reference. Export the env at process start.
    #[allow(clippy::never_loop)]
    for _t128t in 0..1usize {
        if std::env::var("RUSTLLAMA_GEMM_128T").is_err() {
            break; // not opted in → the launcher stays on the 64x64 path, nothing to grade
        }
        const N2: usize = 256;
        let name = "gemm:q8_0_w8a8_tc_128t";
        let layout = LAYOUTS.iter().find(|l| l.name == "q8_0").expect("layout");
        let cpu = cpu_matvec_for("q8_0");
        let xb_host: Vec<f32> = gen_x(N2 * MV_K, 0x1287);
        let Some((w, _)) = finite_ref(layout, cpu, &xb_host[..MV_K]) else {
            cu_emit(name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let mut cpu_out = vec![0f32; N2 * MV_M];
        for r in 0..N2 {
            let xr = int8_act_roundtrip(&xb_host[r * MV_K..(r + 1) * MV_K]);
            let mut row = vec![0f32; MV_M];
            cpu(&w, &xr, &mut row, MV_M, MV_K);
            cpu_out[r * MV_M..(r + 1) * MV_M].copy_from_slice(&row);
        }
        let (Some(wb), Some(xbd), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            cu_upload_f32(&stream, &xb_host),
            ck::CudaDeviceBuffer::alloc(&stream, N2 * MV_M * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: live device buffers on `stream` sized for (N2,M)/(N2,K). With the
        // env set, the launcher routes this N>=128 call through the 128t kernel.
        let res = unsafe {
            ck::gemm_q8_0_w8a8_tc(
                &stream,
                wb.as_ptr(),
                xbd.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                MV_M,
                MV_K,
                N2,
            )
        };
        if let Err(e) = res {
            cu_emit(name, "KERNEL_ERR", &format!("{e}"));
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        }
        let gpu_out = cu_download_f32(&ob, N2 * MV_M);
        cu_tc_grade(name, &gpu_out, &cpu_out, MV_M, &mut counts);
    }

    // The 64x128 fragment-direct GEMM — the ONE thing that can break it is the
    // accumulator-fragment TV map it folds the per-32 scales with (row/col of each
    // acc_frag.x[i]) + the masked write-out; a wrong map scrambles the output. This
    // probe grades THAT at N=256 (2 full 128-token blocks → both wmc halves + all 4
    // frag rows exercised) vs the same fair-W8A8 reference. Runs only when the env
    // routes N>=128 through the 64x128 kernel; export it at process start.
    #[allow(clippy::never_loop)]
    for _t64x128 in 0..1usize {
        // Force the 64x128 path via the capture-safe override (NOT the env) so
        // validate-kernels banks the verdict unconditionally; cleared at the end.
        ck::set_gemm_64x128(Some(true));
        const N2: usize = 256;
        let name = "gemm:q8_0_w8a8_tc_64x128";
        let layout = LAYOUTS.iter().find(|l| l.name == "q8_0").expect("layout");
        let cpu = cpu_matvec_for("q8_0");
        let xb_host: Vec<f32> = gen_x(N2 * MV_K, 0x64A8);
        let Some((w, _)) = finite_ref(layout, cpu, &xb_host[..MV_K]) else {
            cu_emit(name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let mut cpu_out = vec![0f32; N2 * MV_M];
        for r in 0..N2 {
            let xr = int8_act_roundtrip(&xb_host[r * MV_K..(r + 1) * MV_K]);
            let mut row = vec![0f32; MV_M];
            cpu(&w, &xr, &mut row, MV_M, MV_K);
            cpu_out[r * MV_M..(r + 1) * MV_M].copy_from_slice(&row);
        }
        let (Some(wb), Some(xbd), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            cu_upload_f32(&stream, &xb_host),
            ck::CudaDeviceBuffer::alloc(&stream, N2 * MV_M * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: live device buffers on `stream` sized for (N2,M)/(N2,K). With the
        // env set, the launcher routes this N>=128 call through the 64x128 kernel.
        let res = unsafe {
            ck::gemm_q8_0_w8a8_tc(
                &stream,
                wb.as_ptr(),
                xbd.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                MV_M,
                MV_K,
                N2,
            )
        };
        if let Err(e) = res {
            cu_emit(name, "KERNEL_ERR", &format!("{e}"));
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        }
        let gpu_out = cu_download_f32(&ob, N2 * MV_M);
        cu_tc_grade(name, &gpu_out, &cpu_out, MV_M, &mut counts);

        // PERF half (banks `gemm:q8_0_w8a8_tc_64x128_faster`): time the 64x128 tile
        // vs the 64x64 TC GEMM at a prefill shape, toggling the override. accel ANDs
        // this with the correctness verdict above, so the tile auto-enables only
        // where it's both bit-exact AND faster.
        const PM: usize = 2048;
        const PK: usize = 4096;
        const PN: usize = 512;
        const WARMUP: usize = 3;
        const ITERS: usize = 20;
        let fname = "gemm:q8_0_w8a8_tc_64x128_faster";
        let wp = gen_quant_bytes(layout, PM, PK, 0x64F5);
        let xp: Vec<f32> = gen_x(PN * PK, 91);
        if let (Some(wpb), Some(xpb), Some(mut opb)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &wp),
            cu_upload_f32(&stream, &xp),
            ck::CudaDeviceBuffer::alloc(&stream, PN * PM * 4),
        ) {
            let (wptr, xptr, optr) = (
                wpb.as_ptr(),
                xpb.as_ptr() as *const f32,
                opb.as_mut_ptr() as *mut f32,
            );
            // SAFETY: live device buffers sized for (PM,PK,PN); each wrapper syncs.
            let (t_128, t_64) = unsafe {
                ck::set_gemm_64x128(Some(true));
                for _ in 0..WARMUP {
                    let _ = ck::gemm_q8_0_w8a8_tc(&stream, wptr, xptr, optr, PM, PK, PN);
                }
                let t0 = std::time::Instant::now();
                for _ in 0..ITERS {
                    let _ = ck::gemm_q8_0_w8a8_tc(&stream, wptr, xptr, optr, PM, PK, PN);
                }
                let t128 = t0.elapsed().as_secs_f64();
                ck::set_gemm_64x128(Some(false)); // force the 64x64 TC baseline
                for _ in 0..WARMUP {
                    let _ = ck::gemm_q8_0_w8a8_tc(&stream, wptr, xptr, optr, PM, PK, PN);
                }
                let t1 = std::time::Instant::now();
                for _ in 0..ITERS {
                    let _ = ck::gemm_q8_0_w8a8_tc(&stream, wptr, xptr, optr, PM, PK, PN);
                }
                let t64 = t1.elapsed().as_secs_f64();
                ck::set_gemm_64x128(Some(true)); // restore (cleared after the loop)
                (t128, t64)
            };
            let detail = format!(
                "64x128 {:.3} vs 64x64 {:.3} ms/call ({PM}x{PK}x{PN})",
                t_128 * 1e3 / ITERS as f64,
                t_64 * 1e3 / ITERS as f64,
            );
            if t_128 < t_64 * 0.95 {
                cu_emit(fname, "OK", &detail);
                *counts.entry("OK").or_default() += 1;
            } else {
                cu_emit(fname, "SLOW", &detail);
                *counts.entry("SLOW").or_default() += 1;
            }
        }
    }
    // Clear the forced override so it doesn't leak into later probes / normal use.
    ck::set_gemm_64x128(None);

    // ---- Q4_K W4A8 DECODE matvec (verdict: matvec:q4_k_w4a8, LOSSY + perf-gated) ----
    // The decode (single-row) twin of the W8A8 GEMM above. Same two-part gate:
    // (1) correctness vs the FAIR W8A8 reference (int8-activation round-trip →
    // f32 Q4_K matvec — the int8 dot is exact, only activation rounding differs);
    // (2) it must beat the bit-exact f32 warp matvec on a decode shape, else
    // "SLOW". Dispatched FIRST on single-row Q4_K decode when enabled, so this
    // gate decides lossy-vs-lossless — matching how `gemm:q4_k_w8a8_tc` gates
    // prefill.
    #[allow(clippy::never_loop)]
    for _w4 in 0..1usize {
        let name = "matvec:q4_k_w4a8";
        let layout = LAYOUTS.iter().find(|l| l.name == "q4_k").expect("layout");
        let cpu = cpu_matvec_for("q4_k");
        let x = gen_x(MV_K, 4343);
        let Some((w, _)) = finite_ref(layout, cpu, &x) else {
            cu_emit(name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        // Fair W4A8 reference: int8-activation round-trip, then the f32 Q4_K matvec.
        let xr = int8_act_roundtrip(&x);
        let mut cpu_out = vec![0f32; MV_M];
        cpu(&w, &xr, &mut cpu_out, MV_M, MV_K);
        let (Some(wb), Some(xbd), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, MV_M * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: live device buffers on `stream` sized (M,K)/(K)/(M).
        let res = unsafe {
            ck::matvec_q4_k_w4a8(
                &stream,
                wb.as_ptr(),
                xbd.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                MV_M,
                MV_K,
            )
        };
        if let Err(e) = res {
            cu_emit(name, "KERNEL_ERR", &format!("{e}"));
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        }
        let (cos, max_rel) = compare(&cu_download_f32(&ob, MV_M), &cpu_out);
        if !(cos > 0.999 && max_rel < 0.05) {
            cu_emit(
                name,
                "MISCOMPUTE",
                &format!("cos={cos:.6} max_rel={max_rel:.4}"),
            );
            *counts.entry("MISCOMPUTE").or_default() += 1;
            continue;
        }
        // Perf: W4A8 vs the bit-exact f32 warp matvec on a decode shape (M×1).
        const PM: usize = 4096;
        const PK: usize = 4096;
        const WARMUP: usize = 3;
        const ITERS: usize = 50;
        let wp = gen_quant_bytes(layout, PM, PK, 0x9AD9);
        let xp: Vec<f32> = gen_x(PK, 57);
        let (Some(wpb), Some(xpb), Some(mut opb)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &wp),
            cu_upload_f32(&stream, &xp),
            ck::CudaDeviceBuffer::alloc(&stream, PM * 4),
        ) else {
            cu_emit(name, "SLOW", "perf-shape device alloc failed");
            *counts.entry("SLOW").or_default() += 1;
            continue;
        };
        let (wptr, xptr, optr) = (
            wpb.as_ptr(),
            xpb.as_ptr() as *const f32,
            opb.as_mut_ptr() as *mut f32,
        );
        // SAFETY: live device buffers sized (PM,PK); each wrapper syncs.
        let (t_w4a8, t_f32) = unsafe {
            for _ in 0..WARMUP {
                let _ = ck::matvec_q4_k_w4a8(&stream, wptr, xptr, optr, PM, PK);
                let _ = ck::matvec_q4_k_packed_f32(&stream, wptr, xptr, optr, PM, PK);
            }
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::matvec_q4_k_w4a8(&stream, wptr, xptr, optr, PM, PK);
            }
            let t4 = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::matvec_q4_k_packed_f32(&stream, wptr, xptr, optr, PM, PK);
            }
            let tf = t1.elapsed().as_secs_f64();
            (t4, tf)
        };
        let detail = format!(
            "w4a8 {:.4} vs f32 {:.4} ms/call ({PM}x{PK})",
            t_w4a8 * 1e3 / ITERS as f64,
            t_f32 * 1e3 / ITERS as f64,
        );
        if t_w4a8 < t_f32 * 0.95 {
            cu_emit(name, "OK", &detail);
            *counts.entry("OK").or_default() += 1;
        } else {
            cu_emit(name, "SLOW", &detail);
            *counts.entry("SLOW").or_default() += 1;
        }
    }

    // ---- Q4_K MMVQ rows-per-block: 4-row vs 2-row, per-system (verdict:
    // matvec:q4_k_rows4, LOSSLESS + perf-gated) ----
    // The 4-row body reuses each loaded f32 activation across 4 weight rows, halving the
    // L1 activation traffic per weight byte vs the 2-row default — the output is bit-
    // identical, but the extra per-row accumulators cost registers/occupancy, so the win
    // is GPU- AND shape-dependent: it shows up in the FUSED decode matvec (qkv + gate/up
    // sharing one post-norm input), NOT a lone square matvec (measured ~neutral there). So
    // time the fused multi kernel at a Q4_K_M layer's real decode shapes, both via
    // set_q4k_rows. accel pushes rows=4 where OK, else the 2-row default. Lossless ⇒ a
    // perf-only gate (the separate `matvec:mmvq_multi` probe grades the fused output).
    'q4k_rows4: {
        let name = "matvec:q4_k_rows4";
        const FK: usize = 2560; // d_model — qkv + gate/up share the post-norm input
                                // (is_q6_k, M): a Q4_K_M layer's qkv (q,k Q4_K + v Q6_K) and gate/up (both Q4_K).
        let shapes: [(bool, usize); 5] = [
            (false, 4096),
            (false, 1024),
            (true, 1024),
            (false, 9728),
            (false, 9728),
        ];
        let x = gen_x(FK, 4344);
        let mut wbufs: Vec<ck::CudaDeviceBuffer> = Vec::with_capacity(5);
        for (i, &(q6k, m)) in shapes.iter().enumerate() {
            let layout = LAYOUTS
                .iter()
                .find(|l| l.name == if q6k { "q6_k" } else { "q4_k" })
                .expect("layout");
            let seed = 0x51D5u32.wrapping_add((i as u32).wrapping_mul(40503));
            let w = gen_quant_bytes(layout, m, FK, seed);
            match ck::CudaDeviceBuffer::from_host(&stream, &w) {
                Some(b) => wbufs.push(b),
                None => break,
            }
        }
        let (Some(xb), Some(mut oq), Some(mut og)) = (
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, (4096 + 1024 + 1024) * 4),
            ck::CudaDeviceBuffer::alloc(&stream, (9728 + 9728) * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            break 'q4k_rows4;
        };
        if wbufs.len() != 5 {
            cu_emit(name, "KERNEL_ERR", "weight-upload-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            break 'q4k_rows4;
        }
        let xp = xb.as_ptr() as *const f32;
        let qp = oq.as_mut_ptr() as *mut f32;
        let gp = og.as_mut_ptr() as *mut f32;
        // SAFETY: out offsets lie within the 6144/19456-f32 allocs; wbufs live on `stream`.
        let (qkv_mats, gu_mats) = unsafe {
            (
                vec![
                    (false, wbufs[0].as_ptr(), qp, 4096usize),
                    (false, wbufs[1].as_ptr(), qp.add(4096), 1024usize),
                    (true, wbufs[2].as_ptr(), qp.add(5120), 1024usize),
                ],
                vec![
                    (false, wbufs[3].as_ptr(), gp, 9728usize),
                    (false, wbufs[4].as_ptr(), gp.add(9728), 9728usize),
                ],
            )
        };
        // Confirm the fused path is actually handled (else the rows body isn't exercised).
        ck::set_q4k_rows(Some(4));
        // SAFETY: mats/x/out live on `stream`.
        match unsafe { ck::matvec_mmvq_multi_f32(&stream, &qkv_mats, xp, FK) } {
            Err(e) => {
                ck::set_q4k_rows(None);
                cu_emit(name, "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
                break 'q4k_rows4;
            }
            Ok(false) => {
                ck::set_q4k_rows(None);
                cu_emit(
                    name,
                    "SKIP",
                    "fusion-disabled (RUSTLLAMA_MMVQ_FUSE=0 / MMVQ off)",
                );
                *counts.entry("SKIP").or_default() += 1;
                break 'q4k_rows4;
            }
            Ok(true) => {}
        }
        const WARMUP: usize = 5;
        const ITERS: usize = 60;
        // SAFETY: as above; each wrapper syncs, so elapsed covers kernel execution.
        let t_r4 = unsafe {
            ck::set_q4k_rows(Some(4));
            for _ in 0..WARMUP {
                let _ = ck::matvec_mmvq_multi_f32(&stream, &qkv_mats, xp, FK);
                let _ = ck::matvec_mmvq_multi_f32(&stream, &gu_mats, xp, FK);
            }
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::matvec_mmvq_multi_f32(&stream, &qkv_mats, xp, FK);
                let _ = ck::matvec_mmvq_multi_f32(&stream, &gu_mats, xp, FK);
            }
            t0.elapsed().as_secs_f64()
        };
        let t_r2 = unsafe {
            ck::set_q4k_rows(Some(2));
            for _ in 0..WARMUP {
                let _ = ck::matvec_mmvq_multi_f32(&stream, &qkv_mats, xp, FK);
                let _ = ck::matvec_mmvq_multi_f32(&stream, &gu_mats, xp, FK);
            }
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::matvec_mmvq_multi_f32(&stream, &qkv_mats, xp, FK);
                let _ = ck::matvec_mmvq_multi_f32(&stream, &gu_mats, xp, FK);
            }
            t0.elapsed().as_secs_f64()
        };
        ck::set_q4k_rows(None); // reset the override for the rest of the harness
        let detail = format!(
            "rows4 {:.4} vs rows2 {:.4} ms/iter (qkv+gate/up, FK={FK})",
            t_r4 * 1e3 / ITERS as f64,
            t_r2 * 1e3 / ITERS as f64,
        );
        if t_r4 < t_r2 * 0.97 {
            cu_emit(name, "OK", &detail);
            *counts.entry("OK").or_default() += 1;
        } else {
            cu_emit(name, "SLOW", &detail);
            *counts.entry("SLOW").or_default() += 1;
        }
    }

    // ---- Q8_0 W8A8 DECODE matvec (verdict: matvec:q8_0_w8a8, LOSSY + perf-gated) ----
    // T3a — the Q8_0 (symmetric, no min term) analog of the Q4_K W4A8 probe above.
    // Same two-part gate: (1) correctness vs the FAIR W8A8 reference (int8-activation
    // round-trip → the f32 Q8_0 matvec — int8 dot is exact, only activation rounding
    // differs); (2) it must beat the bit-exact f32 warp matvec on a decode shape,
    // else "SLOW". Dispatched FIRST on single-row Q8_0 decode when enabled.
    #[allow(clippy::never_loop)]
    for _w8 in 0..1usize {
        let name = "matvec:q8_0_w8a8";
        let layout = LAYOUTS.iter().find(|l| l.name == "q8_0").expect("layout");
        let cpu = cpu_matvec_for("q8_0");
        let x = gen_x(MV_K, 4349);
        let Some((w, _)) = finite_ref(layout, cpu, &x) else {
            cu_emit(name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        // Fair W8A8 reference: int8-activation round-trip, then the f32 Q8_0 matvec.
        let xr = int8_act_roundtrip(&x);
        let mut cpu_out = vec![0f32; MV_M];
        cpu(&w, &xr, &mut cpu_out, MV_M, MV_K);
        let (Some(wb), Some(xbd), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, MV_M * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: live device buffers on `stream` sized (M,K)/(K)/(M).
        let res = unsafe {
            ck::matvec_q8_0_w8a8(
                &stream,
                wb.as_ptr(),
                xbd.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                MV_M,
                MV_K,
            )
        };
        if let Err(e) = res {
            cu_emit(name, "KERNEL_ERR", &format!("{e}"));
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        }
        let (cos, max_rel) = compare(&cu_download_f32(&ob, MV_M), &cpu_out);
        if !(cos > 0.999 && max_rel < 0.05) {
            cu_emit(
                name,
                "MISCOMPUTE",
                &format!("cos={cos:.6} max_rel={max_rel:.4}"),
            );
            *counts.entry("MISCOMPUTE").or_default() += 1;
            continue;
        }
        // Perf: W8A8 vs the bit-exact f32 warp matvec on a decode shape (M×1).
        const PM: usize = 4096;
        const PK: usize = 4096;
        const WARMUP: usize = 3;
        const ITERS: usize = 50;
        let wp = gen_quant_bytes(layout, PM, PK, 0x9AE0);
        let xp: Vec<f32> = gen_x(PK, 59);
        let (Some(wpb), Some(xpb), Some(mut opb)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &wp),
            cu_upload_f32(&stream, &xp),
            ck::CudaDeviceBuffer::alloc(&stream, PM * 4),
        ) else {
            cu_emit(name, "SLOW", "perf-shape device alloc failed");
            *counts.entry("SLOW").or_default() += 1;
            continue;
        };
        let (wptr, xptr, optr) = (
            wpb.as_ptr(),
            xpb.as_ptr() as *const f32,
            opb.as_mut_ptr() as *mut f32,
        );
        // SAFETY: live device buffers sized (PM,PK); each wrapper syncs.
        let (t_w8a8, t_f32) = unsafe {
            for _ in 0..WARMUP {
                let _ = ck::matvec_q8_0_w8a8(&stream, wptr, xptr, optr, PM, PK);
                let _ = ck::matvec_q8_0_packed_f32(&stream, wptr, xptr, optr, PM, PK);
            }
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::matvec_q8_0_w8a8(&stream, wptr, xptr, optr, PM, PK);
            }
            let t8 = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::matvec_q8_0_packed_f32(&stream, wptr, xptr, optr, PM, PK);
            }
            let tf = t1.elapsed().as_secs_f64();
            (t8, tf)
        };
        let detail = format!(
            "w8a8 {:.4} vs f32 {:.4} ms/call ({PM}x{PK})",
            t_w8a8 * 1e3 / ITERS as f64,
            t_f32 * 1e3 / ITERS as f64,
        );
        if t_w8a8 < t_f32 * 0.95 {
            cu_emit(name, "OK", &detail);
            *counts.entry("OK").or_default() += 1;
        } else {
            cu_emit(name, "SLOW", &detail);
            *counts.entry("SLOW").or_default() += 1;
        }
    }

    // ---- Q4_0 W8A8 DECODE matvec (verdict: matvec:q4_0_w8a8, LOSSY; T3b) ----
    // Symmetric Q4_0 (weight = nibble-8). Same two-part gate as the Q8_0 probe:
    // correctness vs the fair W8A8 reference, then perf vs the f32 warp matvec.
    #[allow(clippy::never_loop)]
    for _w8 in 0..1usize {
        let name = "matvec:q4_0_w8a8";
        let layout = LAYOUTS.iter().find(|l| l.name == "q4_0").expect("layout");
        let cpu = cpu_matvec_for("q4_0");
        let x = gen_x(MV_K, 4451);
        let Some((w, _)) = finite_ref(layout, cpu, &x) else {
            cu_emit(name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let xr = int8_act_roundtrip(&x);
        let mut cpu_out = vec![0f32; MV_M];
        cpu(&w, &xr, &mut cpu_out, MV_M, MV_K);
        let (Some(wb), Some(xbd), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, MV_M * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: live device buffers on `stream` sized (M,K)/(K)/(M).
        let res = unsafe {
            ck::matvec_q4_0_w8a8(
                &stream,
                wb.as_ptr(),
                xbd.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                MV_M,
                MV_K,
            )
        };
        if let Err(e) = res {
            cu_emit(name, "KERNEL_ERR", &format!("{e}"));
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        }
        let (cos, max_rel) = compare(&cu_download_f32(&ob, MV_M), &cpu_out);
        if !(cos > 0.999 && max_rel < 0.05) {
            cu_emit(
                name,
                "MISCOMPUTE",
                &format!("cos={cos:.6} max_rel={max_rel:.4}"),
            );
            *counts.entry("MISCOMPUTE").or_default() += 1;
            continue;
        }
        const PM: usize = 4096;
        const PK: usize = 4096;
        const WARMUP: usize = 3;
        const ITERS: usize = 50;
        let wp = gen_quant_bytes(layout, PM, PK, 0x9AE1);
        let xp: Vec<f32> = gen_x(PK, 60);
        let (Some(wpb), Some(xpb), Some(mut opb)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &wp),
            cu_upload_f32(&stream, &xp),
            ck::CudaDeviceBuffer::alloc(&stream, PM * 4),
        ) else {
            cu_emit(name, "SLOW", "perf-shape device alloc failed");
            *counts.entry("SLOW").or_default() += 1;
            continue;
        };
        let (wptr, xptr, optr) = (
            wpb.as_ptr(),
            xpb.as_ptr() as *const f32,
            opb.as_mut_ptr() as *mut f32,
        );
        // SAFETY: live device buffers sized (PM,PK); each wrapper syncs.
        let (t_w8a8, t_f32) = unsafe {
            for _ in 0..WARMUP {
                let _ = ck::matvec_q4_0_w8a8(&stream, wptr, xptr, optr, PM, PK);
                let _ = ck::matvec_q4_0_packed_f32(&stream, wptr, xptr, optr, PM, PK);
            }
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::matvec_q4_0_w8a8(&stream, wptr, xptr, optr, PM, PK);
            }
            let t8 = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::matvec_q4_0_packed_f32(&stream, wptr, xptr, optr, PM, PK);
            }
            let tf = t1.elapsed().as_secs_f64();
            (t8, tf)
        };
        let detail = format!(
            "w8a8 {:.4} vs f32 {:.4} ms/call ({PM}x{PK})",
            t_w8a8 * 1e3 / ITERS as f64,
            t_f32 * 1e3 / ITERS as f64,
        );
        if t_w8a8 < t_f32 * 0.95 {
            cu_emit(name, "OK", &detail);
            *counts.entry("OK").or_default() += 1;
        } else {
            cu_emit(name, "SLOW", &detail);
            *counts.entry("SLOW").or_default() += 1;
        }
    }

    // ---- Q5_0 W8A8 DECODE matvec (verdict: matvec:q5_0_w8a8, LOSSY; T3b) ----
    // Symmetric Q5_0 (weight = (nibble | 5th_bit<<4) - 16). Same gate as Q4_0.
    #[allow(clippy::never_loop)]
    for _w8 in 0..1usize {
        let name = "matvec:q5_0_w8a8";
        let layout = LAYOUTS.iter().find(|l| l.name == "q5_0").expect("layout");
        let cpu = cpu_matvec_for("q5_0");
        let x = gen_x(MV_K, 4452);
        let Some((w, _)) = finite_ref(layout, cpu, &x) else {
            cu_emit(name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let xr = int8_act_roundtrip(&x);
        let mut cpu_out = vec![0f32; MV_M];
        cpu(&w, &xr, &mut cpu_out, MV_M, MV_K);
        let (Some(wb), Some(xbd), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &w),
            cu_upload_f32(&stream, &x),
            ck::CudaDeviceBuffer::alloc(&stream, MV_M * 4),
        ) else {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        };
        // SAFETY: live device buffers on `stream` sized (M,K)/(K)/(M).
        let res = unsafe {
            ck::matvec_q5_0_w8a8(
                &stream,
                wb.as_ptr(),
                xbd.as_ptr() as *const f32,
                ob.as_mut_ptr() as *mut f32,
                MV_M,
                MV_K,
            )
        };
        if let Err(e) = res {
            cu_emit(name, "KERNEL_ERR", &format!("{e}"));
            *counts.entry("KERNEL_ERR").or_default() += 1;
            continue;
        }
        let (cos, max_rel) = compare(&cu_download_f32(&ob, MV_M), &cpu_out);
        if !(cos > 0.999 && max_rel < 0.05) {
            cu_emit(
                name,
                "MISCOMPUTE",
                &format!("cos={cos:.6} max_rel={max_rel:.4}"),
            );
            *counts.entry("MISCOMPUTE").or_default() += 1;
            continue;
        }
        const PM: usize = 4096;
        const PK: usize = 4096;
        const WARMUP: usize = 3;
        const ITERS: usize = 50;
        let wp = gen_quant_bytes(layout, PM, PK, 0x9AE2);
        let xp: Vec<f32> = gen_x(PK, 61);
        let (Some(wpb), Some(xpb), Some(mut opb)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &wp),
            cu_upload_f32(&stream, &xp),
            ck::CudaDeviceBuffer::alloc(&stream, PM * 4),
        ) else {
            cu_emit(name, "SLOW", "perf-shape device alloc failed");
            *counts.entry("SLOW").or_default() += 1;
            continue;
        };
        let (wptr, xptr, optr) = (
            wpb.as_ptr(),
            xpb.as_ptr() as *const f32,
            opb.as_mut_ptr() as *mut f32,
        );
        // SAFETY: live device buffers sized (PM,PK); each wrapper syncs.
        let (t_w8a8, t_f32) = unsafe {
            for _ in 0..WARMUP {
                let _ = ck::matvec_q5_0_w8a8(&stream, wptr, xptr, optr, PM, PK);
                let _ = ck::matvec_q5_0_packed_f32(&stream, wptr, xptr, optr, PM, PK);
            }
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::matvec_q5_0_w8a8(&stream, wptr, xptr, optr, PM, PK);
            }
            let t8 = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            for _ in 0..ITERS {
                let _ = ck::matvec_q5_0_packed_f32(&stream, wptr, xptr, optr, PM, PK);
            }
            let tf = t1.elapsed().as_secs_f64();
            (t8, tf)
        };
        let detail = format!(
            "w8a8 {:.4} vs f32 {:.4} ms/call ({PM}x{PK})",
            t_w8a8 * 1e3 / ITERS as f64,
            t_f32 * 1e3 / ITERS as f64,
        );
        if t_w8a8 < t_f32 * 0.95 {
            cu_emit(name, "OK", &detail);
            *counts.entry("OK").or_default() += 1;
        } else {
            cu_emit(name, "SLOW", &detail);
            *counts.entry("SLOW").or_default() += 1;
        }
    }

    // ---- Blackwell SM12x FP4 tensor-core GEMM (W4A4) ----
    // The new hand-rolled block-scaled `mma.sync` path (cuda/rsl_blackwell.cuh).
    // SKIP unless this is a real SM12x Blackwell device built with the TC path
    // (RUSTLLAMA_CUDA_ARCHS including sm_120a/121a). The TC GEMM quantizes the
    // activation to FP4 on the fly (W4A4), while the CPU reference keeps f32
    // activations (W4A16), so the gate is deliberately LOOSE — it catches gross
    // fragment/scale layout bugs (which drive cosine toward 0), not the
    // activation-quant error. On-device numbers on the Spark settle the real
    // tolerance; until then every assumption tagged SPARK-VALIDATE in the
    // header is what this probe exists to check.
    if !ck::blackwell_tc_available(0) {
        for nm in [
            "gemm:nvfp4_tc(W4A4)",
            "gemm:nvfp4_tc_tma(W4A4)",
            "gemm:mxfp4_tc(W4A4)",
            "gemm:mxfp8_tc(W8A8)",
            "gemm:mxfp6_tc(W6A6)",
            "gemm:fp8_sp24(2:4)",
        ] {
            cu_emit(nm, "SKIP", "not-sm12x-blackwell-or-no-tc-build");
            *counts.entry("SKIP").or_default() += 1;
        }
    } else {
        // Opt-in on-device layout diagnostic: pin the NVFP4 scale_vec::4X
        // scale-byte → K-microblock order (the undocumented suspect for the
        // nvfp4/mxfp4 cos≈0.49). One pod run reads back the byte permutation.
        if std::env::var("RUSTLLAMA_FP4_LAYOUT_PROBE").is_ok() {
            fp4_scale_byte_probe(&stream);
            fp4_rowcol_probe(&stream);
            fp4_kpair_probe(&stream);
            fp4_atom_probe(&stream);
            fp4_atom0_sweep(&stream);
            fp4_mxfp4_scale_probe(&stream);
            fp4_sp24_row_probe(&stream);
            fp4_sp24_rowmap_probe(&stream);
        }
        let (m, kd, n) = (64usize, 128usize, 16usize); // K % 64 == 0 (and % 32)
                                                       // NVFP4 weight: quantize random f32 → valid per-16 E4M3 blocks.
        let wsrc = gen_x(m * kd, 77);
        let mut wnv = vec![0u8; m * (kd / 16) * 9];
        k::nvfp4::quantize_matrix(m, kd, &wsrc, &mut wnv);
        cu_tc_gemm_probe(
            &stream,
            "gemm:nvfp4_tc(W4A4)",
            TcGemm::Nvfp4,
            &wnv,
            k::nvfp4::matvec_nvfp4_w_f32_a,
            m,
            kd,
            n,
            &mut counts,
        );
        // TMA-staged NVFP4 (Phase 4): same weight/ref, cp.async.bulk staging.
        cu_tc_gemm_probe(
            &stream,
            "gemm:nvfp4_tc_tma(W4A4)",
            TcGemm::Nvfp4Tma,
            &wnv,
            k::nvfp4::matvec_nvfp4_w_f32_a,
            m,
            kd,
            n,
            &mut counts,
        );
        // MXFP4/6/8 weights: reuse the harness's valid-byte synth (E8M0 blocks).
        let wmx4 = gen_quant_bytes(
            LAYOUTS.iter().find(|l| l.name == "mxfp4").unwrap(),
            m,
            kd,
            0xC0FFEE,
        );
        cu_tc_gemm_probe(
            &stream,
            "gemm:mxfp4_tc(W4A4)",
            TcGemm::Mxfp4,
            &wmx4,
            k::mxfp::matvec_mxfp4_w_f32_a,
            m,
            kd,
            n,
            &mut counts,
        );
        let wmx8 = gen_quant_bytes(
            LAYOUTS.iter().find(|l| l.name == "mxfp8").unwrap(),
            m,
            kd,
            0xBEEF11,
        );
        cu_tc_gemm_probe(
            &stream,
            "gemm:mxfp8_tc(W8A8)",
            TcGemm::Mxfp8,
            &wmx8,
            k::mxfp::matvec_mxfp8_w_f32_a,
            m,
            kd,
            n,
            &mut counts,
        );
        let wmx6 = gen_quant_bytes(
            LAYOUTS.iter().find(|l| l.name == "mxfp6").unwrap(),
            m,
            kd,
            0xBEEF22,
        );
        cu_tc_gemm_probe(
            &stream,
            "gemm:mxfp6_tc(W6A6)",
            TcGemm::Mxfp6,
            &wmx6,
            k::mxfp::matvec_mxfp6_w_f32_a,
            m,
            kd,
            n,
            &mut counts,
        );

        // 2:4 structured-sparse FP8 (Phase 5). Dense E4M3 weight; pruned
        // on-device. Graded vs the 2:4-pruned dense reference (loose: the GPU
        // path also E4M3-quantizes the activation). This probe is what reveals
        // whether the compressed-A / metadata layout is right on the Spark.
        let wsp: Vec<u8> = gen_x(m * kd, 97)
            .iter()
            .map(|&v| k::nvfp4::f32_to_e4m3(v))
            .collect();
        let xsp = gen_x(n * kd, 131);
        let cpu_sp = sp24_ref(&wsp, &xsp, m, kd, n);
        if let (Some(wb), Some(xb), Some(mut ob)) = (
            ck::CudaDeviceBuffer::from_host(&stream, &wsp),
            cu_upload_f32(&stream, &xsp),
            ck::CudaDeviceBuffer::alloc(&stream, n * m * 4),
        ) {
            // SAFETY: wb (M·K E4M3 bytes), xb (N·K f32), ob (N·M f32) live on stream.
            let res = unsafe {
                ck::gemm_fp8_sp24_f32(
                    &stream,
                    wb.as_ptr(),
                    xb.as_ptr() as *const f32,
                    ob.as_mut_ptr() as *mut f32,
                    m,
                    n,
                    kd,
                )
            };
            match res {
                Err(e) => {
                    cu_emit("gemm:fp8_sp24(2:4)", "KERNEL_ERR", &format!("{e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                Ok(()) => cu_tc_grade(
                    "gemm:fp8_sp24(2:4)",
                    &cu_download_f32(&ob, n * m),
                    &cpu_sp,
                    m,
                    &mut counts,
                ),
            }
        }
    }

    // ---- Hopper sm_90a FP8 wgmma GEMM (MXFP8 W8A8) ----
    // SKIP on non-Hopper (including Blackwell sm_12x, which is compute-major
    // 12, not 9). On a real GH200 this validates the wgmma kernel so
    // `hopper_tc_enabled()` auto-enables it — symmetric with the Blackwell FP4
    // path above. Same MXFP8 weight + W8A16 CPU reference as `gemm:mxfp8_tc`;
    // the only difference is the kernel dispatched.
    if ck::hopper_tc_available(0) {
        let (m, kd, n) = (64usize, 128usize, 16usize); // K % 32 == 0 (wgmma k-dim)
        let whop = gen_quant_bytes(
            LAYOUTS.iter().find(|l| l.name == "mxfp8").unwrap(),
            m,
            kd,
            0xBEEF33,
        );
        cu_tc_gemm_probe(
            &stream,
            "gemm:fp8_wgmma",
            TcGemm::Fp8Wgmma,
            &whop,
            k::mxfp::matvec_mxfp8_w_f32_a,
            m,
            kd,
            n,
            &mut counts,
        );
    } else {
        cu_emit("gemm:fp8_wgmma", "SKIP", "not-a-hopper-device");
        *counts.entry("SKIP").or_default() += 1;
    }

    // ---- Dense f32 matvec (host-copy reference wrapper) ----
    {
        let m = 64usize;
        let kd = 128usize;
        let w = gen_x(m * kd, 7);
        let x = gen_x(kd, 11);
        let mut cpu = vec![0f32; m];
        for r in 0..m {
            let mut acc = 0.0f32;
            for c in 0..kd {
                acc += w[r * kd + c] * x[c];
            }
            cpu[r] = acc;
        }
        let mut gpu = vec![0f32; m];
        match ck::matvec_f32(&w, &x, &mut gpu, m, kd) {
            Ok(()) => cu_grade("matvec:f32", &gpu, &cpu, 0.9999, 0.01, &mut counts),
            Err(e) => {
                cu_emit("matvec:f32", "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
        }
    }

    // ---- RMSNorm (host-copy reference wrapper) ----
    {
        let rows = 4usize;
        let d = 256usize;
        let x = gen_x(rows * d, 21);
        let wv = gen_x(d, 22);
        let eps = 1e-5f32;
        let mut cpu = vec![0f32; rows * d];
        for r in 0..rows {
            let mut ss = 0.0f32;
            for i in 0..d {
                ss += x[r * d + i] * x[r * d + i];
            }
            let inv = 1.0 / (ss / d as f32 + eps).sqrt();
            for i in 0..d {
                cpu[r * d + i] = x[r * d + i] * inv * wv[i];
            }
        }
        let mut gpu = vec![0f32; rows * d];
        match ck::rmsnorm_f32(&x, &wv, &mut gpu, rows, d, eps) {
            Ok(()) => cu_grade("rmsnorm:f32", &gpu, &cpu, 0.9999, 0.01, &mut counts),
            Err(e) => {
                cu_emit("rmsnorm:f32", "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
        }
    }

    // ---- P17: Gated-DeltaNet chunked-prefill recurrence ----
    // The SYCL `ssm:delta_net` probe's construction: head-major packed inputs (q/k
    // L2-normed per token), CPU chunked reference per head, graded against the CUDA
    // kernel's per-token output AND the final recurrent state (concatenated). The CUDA
    // kernel is the hybrid forward's chunked delta rule (its PRE form; key dims 64 / 128,
    // value dims a multiple of 32, its own 32-row chunks); the dispatch gate reads this
    // verdict.
    {
        const H: usize = 4;
        const T: usize = 100;
        const QK: usize = 64;
        const VD: usize = 64;
        const L0: usize = 8;
        let mut q = gen_x(H * T * QK, 71);
        let mut kk = gen_x(H * T * QK, 72);
        let v = gen_x(H * T * VD, 73);
        for row in 0..H * T {
            k::delta_net::l2norm_f32_inplace(&mut q[row * QK..(row + 1) * QK], 1e-6);
            k::delta_net::l2norm_f32_inplace(&mut kk[row * QK..(row + 1) * QK], 1e-6);
        }
        let g: Vec<f32> = gen_x(H * T, 74)
            .iter()
            .map(|x| -0.05 - 0.25 * x.abs())
            .collect();
        let beta: Vec<f32> = gen_x(H * T, 75)
            .iter()
            .map(|x| 0.1 + 0.8 * x.abs())
            .collect();
        let mut cpu_out = vec![0f32; H * T * VD];
        let mut cpu_state = vec![0f32; H * QK * VD];
        for h in 0..H {
            k::delta_net::delta_rule_prefill_chunked_with_chunk(
                &q[h * T * QK..(h + 1) * T * QK],
                &kk[h * T * QK..(h + 1) * T * QK],
                &v[h * T * VD..(h + 1) * T * VD],
                &g[h * T..(h + 1) * T],
                &beta[h * T..(h + 1) * T],
                &mut cpu_state[h * QK * VD..(h + 1) * QK * VD],
                &mut cpu_out[h * T * VD..(h + 1) * T * VD],
                T,
                QK,
                VD,
                L0,
            );
        }
        let mut gpu_out = vec![0f32; H * T * VD];
        let mut gpu_state = vec![0f32; H * QK * VD];
        match ck::delta_net_chunk_f32(
            &q,
            &kk,
            &v,
            &g,
            &beta,
            &mut gpu_state,
            &mut gpu_out,
            H,
            T,
            QK,
            VD,
            L0,
        ) {
            Ok(()) => {
                let mut gpu_all = gpu_out.clone();
                gpu_all.extend_from_slice(&gpu_state);
                let mut cpu_all = cpu_out.clone();
                cpu_all.extend_from_slice(&cpu_state);
                cu_grade(
                    "ssm:delta_net",
                    &gpu_all,
                    &cpu_all,
                    0.999,
                    0.02,
                    &mut counts,
                );
            }
            Err(e) => {
                cu_emit("ssm:delta_net", "KERNEL_ERR", &format!("{e}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
        }
    }

    // ---- RoPE (device-resident), half-split and interleaved ----
    for il in [false, true] {
        let name = if il { "rope:f32_il" } else { "rope:f32" };
        let n_heads = 8usize;
        let head_dim = 64usize;
        let pos = 37usize;
        let qk = gen_x(n_heads * head_dim, 31);
        let inv_freq: Vec<f32> = (0..head_dim / 2)
            .map(|j| (10000f32).powf(-2.0 * j as f32 / head_dim as f32))
            .collect();
        let mut cpu = qk.clone();
        ref_rope_layout(&mut cpu, n_heads, head_dim, pos, &inv_freq, il);
        if let (Some(mut qb), Some(fb)) = (
            cu_upload_f32(&stream, &qk),
            cu_upload_f32(&stream, &inv_freq),
        ) {
            // SAFETY: qb/fb are live device f32 buffers on `stream`.
            let res = unsafe {
                ck::rope_f32(
                    &stream,
                    qb.as_mut_ptr() as *mut f32,
                    n_heads,
                    head_dim,
                    pos,
                    fb.as_ptr() as *const f32,
                    il,
                )
            };
            match res {
                Ok(()) => cu_grade(
                    name,
                    &cu_download_f32(&qb, n_heads * head_dim),
                    &cpu,
                    0.9999,
                    0.01,
                    &mut counts,
                ),
                Err(e) => {
                    cu_emit(name, "KERNEL_ERR", &format!("{e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
            }
        }
    }
    // The prefill block's batched RoPE (row r at base + r): the scalar kernel at head_dim 64,
    // the one-warp-a-row float4 kernel at 128, each layout.
    for (head_dim, il) in [(64usize, false), (64, true), (128, false), (128, true)] {
        let name = match (head_dim, il) {
            (64, false) => "rope:rows_f32",
            (64, true) => "rope:rows_f32_il",
            (_, false) => "rope:rows_w128",
            _ => "rope:rows_w128_il",
        };
        let (n_heads, n_rows, base) = (4usize, 3usize, 21usize);
        let qk = gen_x(n_rows * n_heads * head_dim, 33);
        let inv_freq: Vec<f32> = (0..head_dim / 2)
            .map(|j| (10000f32).powf(-2.0 * j as f32 / head_dim as f32))
            .collect();
        let mut cpu = qk.clone();
        for (r, row) in cpu.chunks_mut(n_heads * head_dim).enumerate() {
            ref_rope_layout(row, n_heads, head_dim, base + r, &inv_freq, il);
        }
        if let (Some(mut qb), Some(fb)) = (
            cu_upload_f32(&stream, &qk),
            cu_upload_f32(&stream, &inv_freq),
        ) {
            // SAFETY: qb holds n_rows * n_heads * head_dim f32, fb head_dim / 2, on `stream`.
            let res = unsafe {
                ck::qk_norm_rope_rows_f32(
                    &stream,
                    qb.as_mut_ptr() as *mut f32,
                    None,
                    n_rows,
                    n_heads,
                    head_dim,
                    base,
                    fb.as_ptr() as *const f32,
                    1e-6,
                    il,
                )
            };
            match res {
                Ok(()) => cu_grade(
                    name,
                    &cu_download_f32(&qb, qk.len()),
                    &cpu,
                    0.9999,
                    0.01,
                    &mut counts,
                ),
                Err(e) => {
                    cu_emit(name, "KERNEL_ERR", &format!("{e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
            }
        }
    }

    // ---- Fused qk-norm + RoPE: device-pos twin vs host-pos + CPU ref ----
    // The whole-step graph fuses qk-head-norm + RoPE reading the position from a device
    // buffer (qk_norm_rope_f32_dpos). Validate it (1) BIT-IDENTICAL to the trusted
    // host-pos fused kernel at the same position, and (2) vs the CPU reference
    // (per-head RMSNorm·w then RoPE).
    for il in [false, true] {
        'qknr_dpos: {
            let name = if il {
                "attn:qk_norm_rope_dpos_il"
            } else {
                "attn:qk_norm_rope_dpos"
            };
            let n_heads = 8usize;
            let head_dim = 128usize;
            let pos = 37i32;
            let buf = gen_x(n_heads * head_dim, 61);
            let w = gen_x(head_dim, 62);
            let eps = 1e-6f32;
            let inv_freq: Vec<f32> = (0..head_dim / 2)
                .map(|j| (10000f32).powf(-2.0 * j as f32 / head_dim as f32))
                .collect();
            // CPU ref: per-head RMSNorm(×w) then RoPE at `pos`.
            let mut cpu = buf.clone();
            for h in 0..n_heads {
                let row = &mut cpu[h * head_dim..(h + 1) * head_dim];
                let ss: f32 = row.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
                let inv = 1.0 / (ss + eps).sqrt();
                for (i, v) in row.iter_mut().enumerate() {
                    *v = *v * inv * w[i];
                }
            }
            ref_rope_layout(&mut cpu, n_heads, head_dim, pos as usize, &inv_freq, il);
            let dpos_bytes = pos.to_ne_bytes();
            let (Some(mut bh), Some(mut bd), Some(wb), Some(fb), Some(pb)) = (
                cu_upload_f32(&stream, &buf),
                cu_upload_f32(&stream, &buf),
                cu_upload_f32(&stream, &w),
                cu_upload_f32(&stream, &inv_freq),
                ck::CudaDeviceBuffer::from_host(&stream, &dpos_bytes),
            ) else {
                cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
                *counts.entry("KERNEL_ERR").or_default() += 1;
                break 'qknr_dpos;
            };
            // SAFETY: all live device buffers on `stream`; bh/bd are (n_heads·head_dim)
            // f32, wb is head_dim f32, fb is head_dim/2 f32, pb holds one i32.
            // Fused-K-scatter validation: run the host kernel again WITH a mirror and check
            // it writes the rotated K (as f16) to [head, pos, :]. max_ctx chosen > pos.
            const MC: usize = 64;
            let (Some(mut bm), Some(mut km)) = (
                cu_upload_f32(&stream, &buf),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * MC * head_dim * 2),
            ) else {
                cu_emit(name, "KERNEL_ERR", "mirror-alloc-failed");
                *counts.entry("KERNEL_ERR").or_default() += 1;
                break 'qknr_dpos;
            };
            let res = unsafe {
                ck::qk_norm_rope_f32(
                    &stream,
                    bh.as_mut_ptr() as *mut f32,
                    wb.as_ptr() as *const f32,
                    fb.as_ptr() as *const f32,
                    n_heads,
                    head_dim,
                    pos as usize,
                    1,
                    eps,
                    std::ptr::null_mut(),
                    0,
                    il,
                )
                .and_then(|()| {
                    ck::qk_norm_rope_f32_dpos(
                        &stream,
                        bd.as_mut_ptr() as *mut f32,
                        wb.as_ptr() as *const f32,
                        fb.as_ptr() as *const f32,
                        n_heads,
                        head_dim,
                        pb.as_ptr() as *const i32,
                        eps,
                        std::ptr::null_mut(),
                        0,
                        il,
                    )
                })
                .and_then(|()| {
                    ck::qk_norm_rope_f32(
                        &stream,
                        bm.as_mut_ptr() as *mut f32,
                        wb.as_ptr() as *const f32,
                        fb.as_ptr() as *const f32,
                        n_heads,
                        head_dim,
                        pos as usize,
                        1,
                        eps,
                        km.as_mut_ptr() as *mut std::ffi::c_void,
                        MC,
                        il,
                    )
                })
            };
            match res {
                Err(e) => {
                    cu_emit(name, "KERNEL_ERR", &format!("{e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                Ok(()) => {
                    let host = cu_download_f32(&bh, n_heads * head_dim);
                    let dpos = cu_download_f32(&bd, n_heads * head_dim);
                    let ndiff = host
                        .iter()
                        .zip(&dpos)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    // Fused-scatter: the mirror at [h, pos, :] must equal f16(rotated K).
                    let mirror: Vec<u16> = {
                        let raw = cu_download_f32(&km, n_heads * MC * head_dim / 2); // reinterpret
                        let mut v = vec![0u16; n_heads * MC * head_dim];
                        for (i, f) in raw.iter().enumerate() {
                            let b = f.to_bits();
                            v[2 * i] = (b & 0xFFFF) as u16;
                            v[2 * i + 1] = (b >> 16) as u16;
                        }
                        v
                    };
                    let mref = cu_download_f32(&bm, n_heads * head_dim); // host rotated K (f32)
                    let mut sdiff = 0usize;
                    for h in 0..n_heads {
                        for e in 0..head_dim {
                            let got = half::f16::from_bits(
                                mirror[(h * MC + pos as usize) * head_dim + e],
                            )
                            .to_f32();
                            let want = half::f16::from_f32(mref[h * head_dim + e]).to_f32();
                            if got.to_bits() != want.to_bits() {
                                sdiff += 1;
                            }
                        }
                    }
                    if ndiff != 0 {
                        cu_emit(
                            name,
                            "MISCOMPUTE",
                            &format!("{ndiff}/{} differ from host-pos fused", host.len()),
                        );
                        *counts.entry("MISCOMPUTE").or_default() += 1;
                    } else if sdiff != 0 {
                        cu_emit(
                            name,
                            "MISCOMPUTE",
                            &format!(
                                "{sdiff}/{} fused K-scatter f16 mismatches",
                                n_heads * head_dim
                            ),
                        );
                        *counts.entry("MISCOMPUTE").or_default() += 1;
                    } else {
                        cu_grade(name, &dpos, &cpu, 0.9999, 0.01, &mut counts);
                    }
                }
            }
        }
    }

    // ---- SwiGLU (device-resident) ----
    {
        let n = 4096usize;
        let x = gen_x(n, 41);
        let y = gen_x(n, 43);
        let cpu = ref_silu_mul(&x, &y);
        if let (Some(xb), Some(yb), Some(mut ob)) = (
            cu_upload_f32(&stream, &x),
            cu_upload_f32(&stream, &y),
            ck::CudaDeviceBuffer::alloc(&stream, n * 4),
        ) {
            // SAFETY: three live device f32 buffers of length n on `stream`.
            let res = unsafe {
                ck::silu_mul_f32(
                    &stream,
                    xb.as_ptr() as *const f32,
                    yb.as_ptr() as *const f32,
                    ob.as_mut_ptr() as *mut f32,
                    n,
                )
            };
            match res {
                Ok(()) => cu_grade(
                    "silu_mul:f32",
                    &cu_download_f32(&ob, n),
                    &cpu,
                    0.9999,
                    0.01,
                    &mut counts,
                ),
                Err(e) => {
                    cu_emit("silu_mul:f32", "KERNEL_ERR", &format!("{e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
            }
        }
    }

    // ---- Embedding lookup (device-resident, device ids) ----
    {
        let vocab = 100usize;
        let d = 128usize;
        let table = gen_x(vocab * d, 51);
        let ids: Vec<i32> = [5i32, 0, 99, -1, 42].to_vec();
        let n_ids = ids.len();
        let mut cpu = vec![0f32; n_ids * d];
        for (i, &row) in ids.iter().enumerate() {
            if row >= 0 {
                cpu[i * d..(i + 1) * d]
                    .copy_from_slice(&table[row as usize * d..(row as usize + 1) * d]);
            }
        }
        let id_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, n_ids * 4) };
        if let (Some(tb), Some(ib), Some(mut ob)) = (
            cu_upload_f32(&stream, &table),
            ck::CudaDeviceBuffer::from_host(&stream, id_bytes),
            ck::CudaDeviceBuffer::alloc(&stream, n_ids * d * 4),
        ) {
            // SAFETY: table [vocab*d] f32, ids [n_ids] i32, out [n_ids*d] f32,
            // all live device buffers on `stream`.
            let res = unsafe {
                ck::embedding_lookup_f32(
                    &stream,
                    tb.as_ptr() as *const f32,
                    ib.as_ptr() as *const std::os::raw::c_int,
                    ob.as_mut_ptr() as *mut f32,
                    n_ids,
                    d,
                )
            };
            match res {
                Ok(()) => cu_grade(
                    "embedding:f32",
                    &cu_download_f32(&ob, n_ids * d),
                    &cpu,
                    0.99999,
                    0.0001,
                    &mut counts,
                ),
                Err(e) => {
                    cu_emit("embedding:f32", "KERNEL_ERR", &format!("{e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
            }
        }
    }

    // ---- FlashAttention decode + prefill (device-resident, f32) ----
    // Each kernel runs THREE cases folded into its single verdict: passthrough
    // (window=0/softcap=0 — must stay bit-identical to the pre-feature kernel), a
    // sliding-window case, and the Gemma2 attention-logit softcap (50.0 — the real
    // value). The CPU reference applies the SAME (window, softcap) via the fused
    // `gqa_attention_flash_{decode,prefill}_capped_windowed` (which at (0,0.0) is
    // the full attention, matching `ref_flash_*`), so a kernel that ignores either
    // uniform fails the verdict (fail-closed). WRITE-BLIND here (no NVIDIA GPU) —
    // validated on-device later via `--cuda-parity`.
    {
        let (n_heads, n_kv_heads, head_dim, max_ctx, kv_len) =
            (8usize, 2usize, 64usize, 128usize, 40usize);
        let q = gen_x(n_heads * head_dim, 61);
        let kc = gen_x(n_kv_heads * max_ctx * head_dim, 63);
        let vc = gen_x(n_kv_heads * max_ctx * head_dim, 67);
        // (window, softcap): kv_len=40 so window=16 genuinely trims to the last 16.
        let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
        if let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
            cu_upload_f32(&stream, &q),
            cu_upload_f32(&stream, &kc),
            cu_upload_f32(&stream, &vc),
            ck::CudaDeviceBuffer::alloc(&stream, n_heads * head_dim * 4),
        ) {
            let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
            let mut err: Option<String> = None;
            for (window, softcap) in dec_cases {
                let mut cpu = vec![0f32; n_heads * head_dim];
                k::gqa_attention_flash_decode_capped_windowed(
                    &q,
                    &kc,
                    &vc,
                    &mut cpu,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len,
                    window as usize,
                    softcap,
                );
                // SAFETY: q/out [n_heads*head_dim], k/v [n_kv_heads*max_ctx*head_dim] device f32.
                let res = unsafe {
                    ck::flash_attn_decode_f32(
                        &stream,
                        qb.as_ptr() as *const f32,
                        kb.as_ptr() as *const f32,
                        vb.as_ptr() as *const f32,
                        ob.as_mut_ptr() as *mut f32,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as i32,
                        softcap,
                    )
                };
                if let Err(e) = res {
                    err = Some(format!("{e}"));
                    break;
                }
                let (cos, max_rel) = compare(&cu_download_f32(&ob, n_heads * head_dim), &cpu);
                worst_cos = worst_cos.min(cos);
                worst_rel = worst_rel.max(max_rel);
            }
            match err {
                Some(e) => {
                    cu_emit("attn:decode", "KERNEL_ERR", &e);
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                None => {
                    let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.02 {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        "attn:decode",
                        key,
                        &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50)"),
                    );
                }
            }
        }

        // attn:kv_mirror_f16 (whole-mirror f16 KV): the f16-KV decode flash
        // (`flash_attn_decode_f16kv`) reads K/V from an f16 mirror; graded vs the
        // SAME f32 CPU flash-decode reference over the f16-rounded K/V (the kernel's
        // real input), so what is left is the kernel's own error. Same 3 folded cases
        // (passthrough / swa16 / softcap50). Shapes: max_ctx 256 (one split ⇒ the base
        // 1-block-per-head kernel), a Qwen3-like 32q/8kv max_ctx 2048 that engages the
        // f16 split-KV path (swa16 there also leaves most of the window's splits empty),
        // then the tiled GQA kernel's cases below. Worst case across all is graded.
        {
            let to_f16_bytes = |v: &[f32]| -> Vec<u8> {
                let bits: Vec<u16> = v
                    .iter()
                    .map(|&x| half::f16::from_f32(x).to_bits())
                    .collect();
                unsafe { std::slice::from_raw_parts(bits.as_ptr() as *const u8, bits.len() * 2) }
                    .to_vec()
            };
            let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
            // (n_heads, n_kv_heads, head_dim, max_ctx, kv_len). Past the first two: the
            // tiled GQA kernel sizes its splits from kv_len, so short windows (one split:
            // the direct write; two; ragged tile tails) and each group size (2 / 4 / 8, and
            // 3 / 6 / 7, which it runs padded to 4 / 8) and head_dim 256.
            let shapes: [(usize, usize, usize, usize, usize); 13] = [
                (8, 2, 128, 256, 200),
                (32, 8, 128, 2048, 1900),
                (32, 8, 128, 4096, 7),
                (32, 8, 128, 4096, 70),
                (32, 8, 128, 4096, 577),
                (32, 4, 128, 2048, 333),
                (16, 8, 128, 2048, 130),
                (16, 4, 256, 2048, 301),
                (24, 8, 128, 2048, 333),
                (24, 8, 128, 4096, 70),
                (12, 2, 128, 2048, 577),
                (28, 4, 128, 2048, 130),
                (12, 4, 256, 2048, 301),
            ];
            let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
            let mut err: Option<String> = None;
            let mut ran = false;
            for (si, (n_heads, n_kv_heads, head_dim, max_ctx, kv_len)) in
                shapes.into_iter().enumerate()
            {
                if err.is_some() {
                    break;
                }
                let q = gen_x(n_heads * head_dim, 71 + si as u32 * 100);
                // The reference reads the f16-rounded K/V the kernel reads, so the grade is
                // the kernel's error, not f16's (a short window can leave an output element
                // near zero, where f16 rounding alone is ~5% relative).
                let f16_rt = |v: Vec<f32>| -> Vec<f32> {
                    v.into_iter()
                        .map(|x| half::f16::from_f32(x).to_f32())
                        .collect()
                };
                let kc = f16_rt(gen_x(n_kv_heads * max_ctx * head_dim, 73 + si as u32 * 100));
                let vc = f16_rt(gen_x(n_kv_heads * max_ctx * head_dim, 79 + si as u32 * 100));
                let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
                    cu_upload_f32(&stream, &q),
                    ck::CudaDeviceBuffer::from_host(&stream, &to_f16_bytes(&kc)),
                    ck::CudaDeviceBuffer::from_host(&stream, &to_f16_bytes(&vc)),
                    ck::CudaDeviceBuffer::alloc(&stream, n_heads * head_dim * 4),
                ) else {
                    continue;
                };
                ran = true;
                for (window, softcap) in dec_cases {
                    let mut cpu = vec![0f32; n_heads * head_dim];
                    k::gqa_attention_flash_decode_capped_windowed(
                        &q,
                        &kc,
                        &vc,
                        &mut cpu,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: q/out f32 [n_heads*head_dim]; k/v f16 [n_kv_heads*max_ctx*head_dim].
                    let res = unsafe {
                        ck::flash_attn_decode_f16kv(
                            &stream,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr() as *const u16,
                            vb.as_ptr() as *const u16,
                            ob.as_mut_ptr() as *mut f32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_len,
                            window as i32,
                            softcap,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e}"));
                        break;
                    }
                    let (cos, max_rel) = compare(&cu_download_f32(&ob, n_heads * head_dim), &cpu);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
            }
            if ran {
                match err {
                    Some(e) => {
                        cu_emit("attn:kv_mirror_f16", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        // The reference reads the same f16 K/V: only f32 summation order
                        // is left (measured < 5e-5 relative).
                        let key: &'static str = if worst_cos > 0.99999 && worst_rel < 1e-3 {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            "attn:kv_mirror_f16",
                            key,
                            &format!(
                                "cos={worst_cos:.6} max_rel={worst_rel:.4} f16-KV \
                                 (pass+swa16+cap50; base ctx256 + split shapes)"
                            ),
                        );
                    }
                }
            }
        }

        // attn:decode_splitfused (fused single-kernel split-KV, atomic last-block-
        // combines): splits KV across n_splits blocks/head (fills the SMs) and combines
        // in-kernel (NO 2nd node) — graded vs the SAME f32 CPU flash-decode reference.
        // F32, only fp-reassociation vs the single kernel, so a tight tolerance. This
        // probe is the correctness gate for the atomic arrival + last-block reduction (a
        // reduction/ordering bug collapses cos). WRITE-BLIND (no NVIDIA here) — pod-run.
        {
            let (n_heads, n_kv_heads, head_dim, max_ctx, kv_len) =
                (8usize, 2usize, 128usize, 256usize, 200usize);
            let n_splits = 4usize;
            let q = gen_x(n_heads * head_dim, 83);
            let kc = gen_x(n_kv_heads * max_ctx * head_dim, 89);
            let vc = gen_x(n_kv_heads * max_ctx * head_dim, 97);
            let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
            if let (Some(qb), Some(kb), Some(vb), Some(mut ob), Some(mut pb), Some(mut cb)) = (
                cu_upload_f32(&stream, &q),
                cu_upload_f32(&stream, &kc),
                cu_upload_f32(&stream, &vc),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * head_dim * 4),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * n_splits * (head_dim + 2) * 4),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * 4),
            ) {
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in dec_cases {
                    let mut cpu = vec![0f32; n_heads * head_dim];
                    k::gqa_attention_flash_decode_capped_windowed(
                        &q,
                        &kc,
                        &vc,
                        &mut cpu,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: q/out f32 [n_heads*head_dim], k/v f32 [n_kv_heads*max_ctx*head_dim],
                    // partials [n_heads*n_splits*(head_dim+2)] f32, counter [n_heads] i32.
                    let res = unsafe {
                        ck::flash_attn_decode_splitfused_f32(
                            &stream,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr() as *const f32,
                            vb.as_ptr() as *const f32,
                            pb.as_mut_ptr() as *mut f32,
                            cb.as_mut_ptr() as *mut i32,
                            ob.as_mut_ptr() as *mut f32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_len,
                            n_splits,
                            window as i32,
                            softcap,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e}"));
                        break;
                    }
                    let (cos, max_rel) = compare(&cu_download_f32(&ob, n_heads * head_dim), &cpu);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                match err {
                    Some(e) => {
                        cu_emit("attn:decode_splitfused", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if worst_cos > 0.9999 && worst_rel < 0.005 {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            "attn:decode_splitfused",
                            key,
                            &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} n_splits={n_splits} (pass+swa16+cap50)"),
                        );
                    }
                }
            }
        }

        // attn:decode_flash_gqa (GQA-group-shared split-KV decode flash): keys the grid
        // on the KV head and runs all n_gqa query heads of the group in ONE block, so
        // each K/V position is read ONCE per group (vs n_gqa× in attn:decode_splitfused).
        // BIT-EXACT to the split-fused body run n_gqa times — same f32 online-softmax, so
        // graded vs the SAME f32 CPU flash-decode reference at a tight tolerance. Shape
        // n_heads=8 / n_kv_heads=2 ⇒ n_gqa=4 (a supported template). This is the
        // CORRECTNESS gate for the shared-load dot + the per-kv-head atomic combine (a
        // reduction/ordering bug collapses cos). WRITE-BLIND (no NVIDIA here) — pod-run.
        {
            let (n_heads, n_kv_heads, head_dim, max_ctx, kv_len) =
                (8usize, 2usize, 128usize, 256usize, 200usize);
            let n_splits = 4usize;
            let q = gen_x(n_heads * head_dim, 83);
            let kc = gen_x(n_kv_heads * max_ctx * head_dim, 89);
            let vc = gen_x(n_kv_heads * max_ctx * head_dim, 97);
            let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
            if let (Some(qb), Some(kb), Some(vb), Some(mut ob), Some(mut pb), Some(mut cb)) = (
                cu_upload_f32(&stream, &q),
                cu_upload_f32(&stream, &kc),
                cu_upload_f32(&stream, &vc),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * head_dim * 4),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * n_splits * (head_dim + 2) * 4),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * 4),
            ) {
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in dec_cases {
                    let mut cpu = vec![0f32; n_heads * head_dim];
                    k::gqa_attention_flash_decode_capped_windowed(
                        &q,
                        &kc,
                        &vc,
                        &mut cpu,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: same contract as attn:decode_splitfused; the counter is
                    // indexed by kv-head (n_kv_heads ≤ n_heads, so [n_heads] is safe).
                    let res = unsafe {
                        ck::flash_attn_decode_splitfused_gqa_f32(
                            &stream,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr() as *const f32,
                            vb.as_ptr() as *const f32,
                            pb.as_mut_ptr() as *mut f32,
                            cb.as_mut_ptr() as *mut i32,
                            ob.as_mut_ptr() as *mut f32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_len,
                            n_splits,
                            window as i32,
                            softcap,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e}"));
                        break;
                    }
                    let (cos, max_rel) = compare(&cu_download_f32(&ob, n_heads * head_dim), &cpu);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                match err {
                    Some(e) => {
                        cu_emit("attn:decode_flash_gqa", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if worst_cos > 0.9999 && worst_rel < 0.005 {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            "attn:decode_flash_gqa",
                            key,
                            &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} n_gqa=4 n_splits={n_splits} (pass+swa16+cap50)"),
                        );
                    }
                }
            }
        }

        // attn:decode_flash_pipe4 (float4 + depth-2 pipelined split-KV decode flash): the
        // profiler-directed fix for the 87% load-latency-bound loop — float4-vectorized
        // K/V loads + a depth-2 register prefetch. The dot REASSOCIATES (lane owns 4
        // contiguous dims vs 4 strided), so graded vs the SAME f32 CPU flash-decode
        // reference within the split-fused reassociation tolerance (cos>0.9999). Shape
        // head_dim=128 ⇒ VC=1 (the common decode head_dim). This is the CORRECTNESS gate
        // for the vectorized layout + the pipelined loop. WRITE-BLIND (no NVIDIA) — pod-run.
        {
            let (n_heads, n_kv_heads, head_dim, max_ctx, kv_len) =
                (8usize, 2usize, 128usize, 256usize, 200usize);
            let n_splits = 4usize;
            let q = gen_x(n_heads * head_dim, 83);
            let kc = gen_x(n_kv_heads * max_ctx * head_dim, 89);
            let vc = gen_x(n_kv_heads * max_ctx * head_dim, 97);
            let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
            if let (Some(qb), Some(kb), Some(vb), Some(mut ob), Some(mut pb), Some(mut cb)) = (
                cu_upload_f32(&stream, &q),
                cu_upload_f32(&stream, &kc),
                cu_upload_f32(&stream, &vc),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * head_dim * 4),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * n_splits * (head_dim + 2) * 4),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * 4),
            ) {
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in dec_cases {
                    let mut cpu = vec![0f32; n_heads * head_dim];
                    k::gqa_attention_flash_decode_capped_windowed(
                        &q,
                        &kc,
                        &vc,
                        &mut cpu,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: same contract as attn:decode_splitfused (per-q-head partials,
                    // [n_heads] counter).
                    let res = unsafe {
                        ck::flash_attn_decode_splitfused_pipe4_f32(
                            &stream,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr() as *const f32,
                            vb.as_ptr() as *const f32,
                            pb.as_mut_ptr() as *mut f32,
                            cb.as_mut_ptr() as *mut i32,
                            ob.as_mut_ptr() as *mut f32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_len,
                            n_splits,
                            window as i32,
                            softcap,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e}"));
                        break;
                    }
                    let (cos, max_rel) = compare(&cu_download_f32(&ob, n_heads * head_dim), &cpu);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                match err {
                    Some(e) => {
                        cu_emit("attn:decode_flash_pipe4", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if worst_cos > 0.9999 && worst_rel < 0.005 {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            "attn:decode_flash_pipe4",
                            key,
                            &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} VC=1 n_splits={n_splits} (pass+swa16+cap50)"),
                        );
                    }
                }
            }
        }

        // attn:decode_pipeline (software-pipelined decode flash — prefetch the next
        // position's K+V to overlap the load latency the clock64 profiler found
        // dominant, K 46% + V 41%). This probe is the CORRECTNESS gate only: the pipe
        // kernel is BIT-EXACT to the base decode kernel, so it is graded vs the SAME f32
        // CPU flash-decode reference as attn:decode (pass/SWA16/cap50, must stay cos≈1).
        // PERF is gated SEPARATELY by `tune --decode-pipeline` (a whole-decode reload
        // A/B) — NOT here: an isolated back-to-back kernel A/B keeps K/V warm in L2 and
        // wrongly reports the pipe slower; the real win needs the FFN matvecs to evict
        // K/V so each attention call pays cold-DRAM latency. Forces the pipe kernel on
        // via ck::set_decode_attn_pipeline, then restores. WRITE-BLIND off NVIDIA — pod-run.
        {
            let (n_heads, n_kv_heads, head_dim, max_ctx, kv_len) =
                (16usize, 8usize, 128usize, 512usize, 512usize);
            let q = gen_x(n_heads * head_dim, 131);
            let kc = gen_x(n_kv_heads * max_ctx * head_dim, 137);
            let vc = gen_x(n_kv_heads * max_ctx * head_dim, 139);
            let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
            if let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
                cu_upload_f32(&stream, &q),
                cu_upload_f32(&stream, &kc),
                cu_upload_f32(&stream, &vc),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * head_dim * 4),
            ) {
                let (qp, kp, vp) = (
                    qb.as_ptr() as *const f32,
                    kb.as_ptr() as *const f32,
                    vb.as_ptr() as *const f32,
                );
                // Grade the pipe kernel vs the CPU reference across pass/SWA16/cap50.
                ck::set_decode_attn_pipeline(Some(true));
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in dec_cases {
                    let mut cpu = vec![0f32; n_heads * head_dim];
                    k::gqa_attention_flash_decode_capped_windowed(
                        &q,
                        &kc,
                        &vc,
                        &mut cpu,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: q/out f32 [n_heads*head_dim]; k/v f32 [n_kv_heads*max_ctx*head_dim].
                    let res = unsafe {
                        ck::flash_attn_decode_f32(
                            &stream,
                            qp,
                            kp,
                            vp,
                            ob.as_mut_ptr() as *mut f32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_len,
                            window as i32,
                            softcap,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e}"));
                        break;
                    }
                    let (cos, max_rel) = compare(&cu_download_f32(&ob, n_heads * head_dim), &cpu);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                // Restore the env-driven default — don't leave the override latched for
                // later decode probes (they must read the base kernel). PERF is NOT
                // measured here: an isolated back-to-back kernel A/B keeps K/V warm in
                // L2 and reports the pipe SLOWER, but the real decode step evicts K/V
                // between attention calls where the prefetch wins — so the perf gate is
                // the whole-decode `tune --decode-pipeline` reload A/B, not this probe.
                ck::set_decode_attn_pipeline(None);
                match err {
                    Some(e) => {
                        cu_emit("attn:decode_pipeline", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if worst_cos > 0.9999 && worst_rel < 0.005 {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            "attn:decode_pipeline",
                            key,
                            &format!(
                                "cos={worst_cos:.6} max_rel={worst_rel:.4} ({n_heads}x{head_dim} kv{kv_len}) bit-exact; perf via tune --decode-pipeline"
                            ),
                        );
                    }
                }
            }
        }

        // attn:paged_decode_cuda (GPU paged attention, Phase C): the block-table
        // flash-decode graded vs the SAME CPU reference, with a SCATTERED block
        // table so the page indirection is genuinely exercised. The synthetic
        // paged pool stores logical position t at page=block_table[t/page_size],
        // in_page=t%page_size (the Phase A geometry), so a kernel that mis-maps
        // blocks fails the verdict. WRITE-BLIND (no NVIDIA here) — validated on
        // the pod.
        {
            let (n_heads, n_kv_heads, head_dim, kv_len) = (8usize, 2usize, 128usize, 40usize);
            let (layer_idx, n_layers, page_size) = (1usize, 3usize, 16usize);
            let max_ctx = kv_len; // CPU reference attends [0, kv_len)
            let num_blocks = kv_len.div_ceil(page_size); // ceil(40/16) = 3
            let total_pages = 8usize;
            // Scattered logical-block -> physical-page map (distinct pages).
            let block_table: Vec<i32> = (0..num_blocks)
                .map(|i| ((i * 3 + 2) % total_pages) as i32)
                .collect();
            let q = gen_x(n_heads * head_dim, 61);
            let kc = gen_x(n_kv_heads * max_ctx * head_dim, 63);
            let vc = gen_x(n_kv_heads * max_ctx * head_dim, 67);
            // Scatter (t, h) K/V into the physical page the block table points at.
            let head_stride = page_size * head_dim;
            let kv_stride = n_kv_heads * head_stride;
            let layer_stride = 2 * kv_stride;
            let page_stride = n_layers * layer_stride;
            let mut pool = vec![0f32; total_pages * page_stride];
            for t in 0..kv_len {
                let page = block_table[t / page_size] as usize;
                let in_page = t % page_size;
                for h in 0..n_kv_heads {
                    let src = (h * max_ctx + t) * head_dim;
                    let base = page * page_stride
                        + layer_idx * layer_stride
                        + h * head_stride
                        + in_page * head_dim;
                    pool[base..base + head_dim].copy_from_slice(&kc[src..src + head_dim]);
                    pool[base + kv_stride..base + kv_stride + head_dim]
                        .copy_from_slice(&vc[src..src + head_dim]);
                }
            }
            let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
            if let (Some(qb), Some(poolb), Some(btb), Some(mut ob)) = (
                cu_upload_f32(&stream, &q),
                cu_upload_f32(&stream, &pool),
                cu_upload_i32(&stream, &block_table),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * head_dim * 4),
            ) {
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in dec_cases {
                    let mut cpu = vec![0f32; n_heads * head_dim];
                    k::gqa_attention_flash_decode_capped_windowed(
                        &q,
                        &kc,
                        &vc,
                        &mut cpu,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: q/out [n_heads*head_dim] device f32; pool = the slab;
                    // block_table = [num_blocks] i32 device.
                    let res = unsafe {
                        ck::flash_attn_decode_paged_f32(
                            &stream,
                            qb.as_ptr() as *const f32,
                            poolb.as_ptr() as *const f32,
                            btb.as_ptr() as *const i32,
                            ob.as_mut_ptr() as *mut f32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            layer_idx,
                            n_layers,
                            page_size,
                            kv_len,
                            window as i32,
                            softcap,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e}"));
                        break;
                    }
                    let (cos, max_rel) = compare(&cu_download_f32(&ob, n_heads * head_dim), &cpu);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                match err {
                    Some(e) => {
                        cu_emit("attn:paged_decode_cuda", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.02 {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            "attn:paged_decode_cuda",
                            key,
                            &format!(
                                "cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50)"
                            ),
                        );
                    }
                }
            }
        }

        let (kv_base, n_new) = (10usize, 6usize);
        let qp = gen_x(n_new * n_heads * head_dim, 71);
        // Prefill queries reach abs pos 15, so window=16 would not trim — use
        // window=4 to genuinely trim (query 15 attends 12..15).
        let pre_cases: [(u32, f32); 3] = [(0, 0.0), (4, 0.0), (0, 50.0)];
        if let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
            cu_upload_f32(&stream, &qp),
            cu_upload_f32(&stream, &kc),
            cu_upload_f32(&stream, &vc),
            ck::CudaDeviceBuffer::alloc(&stream, n_new * n_heads * head_dim * 4),
        ) {
            let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
            let mut err: Option<String> = None;
            for (window, softcap) in pre_cases {
                let mut cpu_p = vec![0f32; n_new * n_heads * head_dim];
                k::gqa_attention_flash_prefill_capped_windowed(
                    &qp,
                    &kc,
                    &vc,
                    &mut cpu_p,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_base,
                    n_new,
                    window as usize,
                    softcap,
                );
                // SAFETY: q/out [n_new*n_heads*head_dim], k/v caches device f32.
                let res = unsafe {
                    ck::flash_attn_prefill_f32(
                        &stream,
                        qb.as_ptr() as *const f32,
                        kb.as_ptr() as *const f32,
                        vb.as_ptr() as *const f32,
                        ob.as_mut_ptr() as *mut f32,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_base,
                        n_new,
                        window as i32,
                        softcap,
                    )
                };
                if let Err(e) = res {
                    err = Some(format!("{e}"));
                    break;
                }
                let (cos, max_rel) =
                    compare(&cu_download_f32(&ob, n_new * n_heads * head_dim), &cpu_p);
                worst_cos = worst_cos.min(cos);
                worst_rel = worst_rel.max(max_rel);
            }
            match err {
                Some(e) => {
                    cu_emit("attn:prefill", "KERNEL_ERR", &e);
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                None => {
                    let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.02 {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        "attn:prefill",
                        key,
                        &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa4+cap50)"),
                    );
                }
            }
        }

        // attn:prefill_tc_f16kv — the TC prefill launcher over an f16 K/V mirror, which is
        // what the device-resident prefill block runs (the probe below uses an f32
        // history). Covers the shapes the GQA-grouped kernel splits on: group sizes 4, 8
        // and 1, and 3, 6, 7 (not dividing its 64 rows: idle rows at a block's end), a
        // partly filled last position block, a cached prefix (kv_len_base > 0), and
        // window + softcap; at head_dim 128 and 256 (Gemma, Qwen 3.5: 16-key tiles). K/V
        // are rounded to f16 on the host so the CPU reference sees the same values; Q is
        // sharpened (x3) so the softmax is not near-uniform.
        {
            // (n_heads, n_kv_heads, kv_base, n_new, window, softcap, head_dim)
            let cases: [(usize, usize, usize, usize, i32, f32, usize); 14] = [
                (32, 8, 0, 200, 0, 0.0, 128),
                (32, 8, 61, 77, 40, 0.0, 128),
                (32, 8, 5, 45, 0, 50.0, 128),
                (32, 4, 3, 50, 0, 0.0, 128),
                (16, 16, 0, 33, 0, 0.0, 128),
                (24, 8, 0, 200, 0, 0.0, 128),
                (24, 8, 29, 85, 40, 0.0, 128),
                (12, 2, 7, 61, 0, 0.0, 128),
                (28, 4, 0, 130, 0, 30.0, 128),
                (8, 4, 0, 200, 0, 0.0, 256),
                (8, 4, 61, 77, 40, 50.0, 256),
                (4, 1, 3, 130, 0, 0.0, 256),
                (16, 4, 29, 85, 0, 0.0, 256),
                (6, 2, 0, 45, 16, 30.0, 256),
            ];
            let max_ctx = 320usize;
            let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
            let mut err: Option<String> = None;
            for (ci, &(nh, nkv, base, nn, win, cap, hd)) in cases.iter().enumerate() {
                let qv: Vec<f32> = gen_x(nn * nh * hd, 101 + ci as u32)
                    .iter()
                    .map(|x| x * 3.0)
                    .collect();
                let kf: Vec<f32> = gen_x(nkv * max_ctx * hd, 103 + ci as u32)
                    .iter()
                    .map(|&x| half::f16::from_f32(x).to_f32())
                    .collect();
                let vf: Vec<f32> = gen_x(nkv * max_ctx * hd, 107 + ci as u32)
                    .iter()
                    .map(|&x| half::f16::from_f32(x).to_f32())
                    .collect();
                let to_f16 = |x: &[f32]| -> Vec<u8> {
                    x.iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                        .collect()
                };
                let mut cpu = vec![0f32; nn * nh * hd];
                k::gqa_attention_flash_prefill_capped_windowed(
                    &qv,
                    &kf,
                    &vf,
                    &mut cpu,
                    nh,
                    nkv,
                    hd,
                    max_ctx,
                    base,
                    nn,
                    win as usize,
                    cap,
                );
                let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
                    cu_upload_f32(&stream, &qv),
                    ck::CudaDeviceBuffer::from_host(&stream, &to_f16(&kf)),
                    ck::CudaDeviceBuffer::from_host(&stream, &to_f16(&vf)),
                    ck::CudaDeviceBuffer::alloc(&stream, nn * nh * hd * 4),
                ) else {
                    err = Some("alloc".to_string());
                    break;
                };
                // Each case whole, then with the later half of its blocks cut into 3 key
                // pieces merged by their last piece (the tail split's form; by default it
                // runs only deep into long prompts).
                for force in [0, 3] {
                    ck::set_attn_split_force(force);
                    // SAFETY: q/out [nn*nh*hd] f32, k/v [nkv*max_ctx*hd] f16 on device;
                    // base + nn <= max_ctx.
                    let res = unsafe {
                        ck::flash_attn_prefill_f16_tc(
                            &stream,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr() as *const f32,
                            vb.as_ptr() as *const f32,
                            ob.as_mut_ptr() as *mut f32,
                            nh,
                            nkv,
                            hd,
                            max_ctx,
                            base,
                            nn,
                            win,
                            cap,
                            true,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("case {ci} (split {force}): {e}"));
                        break;
                    }
                    let (cos, max_rel) = compare(&cu_download_f32(&ob, nn * nh * hd), &cpu);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                ck::set_attn_split_force(0);
                if err.is_some() {
                    break;
                }
            }
            match err {
                Some(e) => {
                    cu_emit("attn:prefill_tc_f16kv", "KERNEL_ERR", &e);
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                None => {
                    // fp16 Q and P: graded like attn:prefill_tc, on the worst case.
                    let key: &'static str = if worst_cos > 0.999 {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        "attn:prefill_tc_f16kv",
                        key,
                        &format!(
                            "cos={worst_cos:.6} max_rel={worst_rel:.4} (gqa 4/8/1/3/6/7, prefix, swa40, cap; hd 128/256; whole + key split 3)"
                        ),
                    );
                }
            }
        }

        // attn:prefill_pvh — the GQA prefill (head_dim 128) with each 32-key tile's P V
        // accumulated in fp16: the f16kv cases at head_dim 128 vs the CPU reference; a case
        // whose softmax is near-uniform over large positive V (~20000), so every tile's fp16
        // sum overflows and must be redone at f32 (finite, at the f32 kernel's error); then
        // both forms timed at a long key range (Qwen3-4B's 32 / 8 heads, 1024 rows over a
        // 3072-key prefix) — on only where it is also faster there.
        {
            // (n_heads, n_kv_heads, kv_base, n_new, window, softcap, q scale, v scale, v offset)
            type PvCase = (usize, usize, usize, usize, i32, f32, f32, f32, f32);
            let hd = 128usize;
            let to_f16 = |x: &[f32]| -> Vec<u8> {
                x.iter()
                    .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                    .collect()
            };
            // (gpu output, CPU reference (empty when `cpu_ref` is false), ms a launch)
            let pv_case = |ci: usize,
                           c: PvCase,
                           max_ctx: usize,
                           pvh: bool,
                           cpu_ref: bool,
                           iters: u32|
             -> Result<(Vec<f32>, Vec<f32>, f64), String> {
                let (nh, nkv, base, nn, win, cap, qs, vs, vo) = c;
                let qv: Vec<f32> = gen_x(nn * nh * hd, 301 + ci as u32)
                    .iter()
                    .map(|x| x * qs)
                    .collect();
                let kf: Vec<f32> = gen_x(nkv * max_ctx * hd, 303 + ci as u32)
                    .iter()
                    .map(|&x| half::f16::from_f32(x).to_f32())
                    .collect();
                let vf: Vec<f32> = gen_x(nkv * max_ctx * hd, 307 + ci as u32)
                    .iter()
                    .map(|&x| half::f16::from_f32(x * vs + vo).to_f32())
                    .collect();
                let mut cpu = Vec::new();
                if cpu_ref {
                    cpu = vec![0f32; nn * nh * hd];
                    k::gqa_attention_flash_prefill_capped_windowed(
                        &qv,
                        &kf,
                        &vf,
                        &mut cpu,
                        nh,
                        nkv,
                        hd,
                        max_ctx,
                        base,
                        nn,
                        win as usize,
                        cap,
                    );
                }
                let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
                    cu_upload_f32(&stream, &qv),
                    ck::CudaDeviceBuffer::from_host(&stream, &to_f16(&kf)),
                    ck::CudaDeviceBuffer::from_host(&stream, &to_f16(&vf)),
                    ck::CudaDeviceBuffer::alloc(&stream, nn * nh * hd * 4),
                ) else {
                    return Err("alloc".to_string());
                };
                ck::set_attn_pvh(Some(pvh));
                // SAFETY: q/out [nn*nh*hd] f32, k/v [nkv*max_ctx*hd] f16 on device;
                // base + nn <= max_ctx.
                let launch = |ob: &mut ck::CudaDeviceBuffer| unsafe {
                    ck::flash_attn_prefill_f16_tc(
                        &stream,
                        qb.as_ptr() as *const f32,
                        kb.as_ptr() as *const f32,
                        vb.as_ptr() as *const f32,
                        ob.as_mut_ptr() as *mut f32,
                        nh,
                        nkv,
                        hd,
                        max_ctx,
                        base,
                        nn,
                        win,
                        cap,
                        true,
                    )
                };
                launch(&mut ob).map_err(|e| format!("case {ci}: {e}"))?;
                let gpu = cu_download_f32(&ob, nn * nh * hd);
                let mut ms = 0.0;
                if iters > 0 {
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        launch(&mut ob).map_err(|e| format!("case {ci}: {e}"))?;
                    }
                    let _ = cu_download_f32(&ob, 1);
                    ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                }
                Ok((gpu, cpu, ms))
            };
            let cases: [PvCase; 8] = [
                (32, 8, 0, 200, 0, 0.0, 3.0, 1.0, 0.0),
                (32, 8, 61, 77, 40, 0.0, 3.0, 1.0, 0.0),
                (32, 8, 5, 45, 0, 50.0, 3.0, 1.0, 0.0),
                (32, 4, 3, 50, 0, 0.0, 3.0, 1.0, 0.0),
                (16, 16, 0, 33, 0, 0.0, 3.0, 1.0, 0.0),
                (24, 8, 29, 85, 40, 0.0, 3.0, 1.0, 0.0),
                (28, 4, 0, 130, 0, 30.0, 3.0, 1.0, 0.0),
                // the overflow case: q ~0, V ~20000 — a 32-key tile sums to ~640000
                (32, 8, 0, 200, 0, 0.0, 0.01, 1000.0, 20000.0),
            ];
            let mut err: Option<String> = None;
            let (mut worst_cos, mut worst_rel, mut ovf_cos) = (1.0f64, 0.0f64, 1.0f64);
            let mut ovf_finite = true;
            for (ci, &c) in cases.iter().enumerate() {
                match pv_case(ci, c, 320, true, true, 0) {
                    Ok((gpu, cpu, _)) => {
                        let (cos, rel) = compare(&gpu, &cpu);
                        if ci + 1 == cases.len() {
                            ovf_finite = gpu.iter().all(|v| v.is_finite());
                            ovf_cos = cos;
                        } else {
                            worst_cos = worst_cos.min(cos);
                            worst_rel = worst_rel.max(rel);
                        }
                    }
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
            let mut times = (0.0f64, 0.0f64);
            let mut big_cos = 1.0f64;
            let correct = worst_cos > 0.999 && ovf_finite && ovf_cos > 0.99999;
            if err.is_none() && correct {
                let big: PvCase = (32, 8, 3072, 1024, 0, 0.0, 3.0, 1.0, 0.0);
                let h = pv_case(100, big, 4096, true, false, 10);
                let f = pv_case(100, big, 4096, false, false, 10);
                match (h, f) {
                    (Ok((gh, _, th)), Ok((gf, _, tf))) => {
                        big_cos = compare(&gh, &gf).0;
                        times = (th, tf);
                    }
                    (Err(e), _) | (_, Err(e)) => err = Some(e),
                }
            }
            ck::set_attn_pvh(None);
            match err {
                Some(e) => {
                    cu_emit(rustllama_tuner::VERDICT_ATTN_PVH, "KERNEL_ERR", &e);
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                None => {
                    let key: &'static str = if !correct || big_cos <= 0.9999 {
                        "MISCOMPUTE"
                    } else if times.0 < 0.97 * times.1 {
                        "OK"
                    } else {
                        "SLOW"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        rustllama_tuner::VERDICT_ATTN_PVH,
                        key,
                        &format!(
                            "cos={worst_cos:.6} max_rel={worst_rel:.2e} overflow_cos={ovf_cos:.7} finite={ovf_finite} big_cos={big_cos:.6}; 1024 rows x 4096 keys {:.3} ms vs {:.3} ms f32-accumulate",
                            times.0, times.1
                        ),
                    );
                }
            }
        }

        // attn:prefill_bidir_f16 — a BIDIRECTIONAL encoder's attention (EmbeddingGemma: the
        // GQA prefill kernel's BI form): every row also sees the call's keys up to `future`
        // positions after it — all of them on a full layer, the symmetric band beside a
        // window. EmbeddingGemma's shape (group 3, head_dim 256), full and banded, a window
        // wider than the call, head_dim 128 with a soft-cap, and a cached prefix; vs a naive
        // f64 reference over the same f16-rounded K/V.
        {
            // (n_heads, n_kv_heads, kv_base, n_new, window, future, softcap, head_dim)
            let cases: [(usize, usize, usize, usize, i32, i32, f32, usize); 6] = [
                (3, 1, 0, 130, 0, i32::MAX, 0.0, 256),
                (3, 1, 0, 200, 9, 8, 0.0, 256),
                (3, 1, 0, 90, 257, 256, 0.0, 256),
                (8, 4, 0, 77, 0, i32::MAX, 30.0, 128),
                (16, 4, 5, 45, 16, 15, 0.0, 128),
                (6, 2, 0, 61, 0, i32::MAX, 0.0, 256),
            ];
            let max_ctx = 320usize;
            let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
            let mut err: Option<String> = None;
            for (ci, &(nh, nkv, base, nn, win, fut, cap, hd)) in cases.iter().enumerate() {
                let qv: Vec<f32> = gen_x(nn * nh * hd, 211 + ci as u32)
                    .iter()
                    .map(|x| x * 3.0)
                    .collect();
                let kf: Vec<f32> = gen_x(nkv * max_ctx * hd, 213 + ci as u32)
                    .iter()
                    .map(|&x| half::f16::from_f32(x).to_f32())
                    .collect();
                let vf: Vec<f32> = gen_x(nkv * max_ctx * hd, 217 + ci as u32)
                    .iter()
                    .map(|&x| half::f16::from_f32(x).to_f32())
                    .collect();
                let to_f16 = |x: &[f32]| -> Vec<u8> {
                    x.iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                        .collect()
                };
                // The reference: row i (position base + i), head h over keys lo..=hi of kv
                // head h / G, scores scaled by 1/sqrt(hd), soft-capped, softmaxed.
                let g = nh / nkv;
                let end = base + nn - 1;
                let mut cpu = vec![0f32; nn * nh * hd];
                for i in 0..nn {
                    let p = base + i;
                    let lo = if win > 0 {
                        (p + 1).saturating_sub(win as usize)
                    } else {
                        0
                    };
                    let hi = p.saturating_add(fut as usize).min(end);
                    for h in 0..nh {
                        let kh = h / g;
                        let qr = &qv[(i * nh + h) * hd..][..hd];
                        let sc: Vec<f64> = (lo..=hi)
                            .map(|t| {
                                let kr = &kf[(kh * max_ctx + t) * hd..][..hd];
                                let d: f64 =
                                    qr.iter().zip(kr).map(|(a, b)| *a as f64 * *b as f64).sum();
                                let x = d / (hd as f64).sqrt();
                                if cap > 0.0 {
                                    cap as f64 * (x / cap as f64).tanh()
                                } else {
                                    x
                                }
                            })
                            .collect();
                        let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let e: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
                        let z: f64 = e.iter().sum();
                        let o = &mut cpu[(i * nh + h) * hd..][..hd];
                        for (j, t) in (lo..=hi).enumerate() {
                            let vr = &vf[(kh * max_ctx + t) * hd..][..hd];
                            for (od, vd) in o.iter_mut().zip(vr) {
                                *od += (e[j] / z * *vd as f64) as f32;
                            }
                        }
                    }
                }
                let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
                    cu_upload_f32(&stream, &qv),
                    ck::CudaDeviceBuffer::from_host(&stream, &to_f16(&kf)),
                    ck::CudaDeviceBuffer::from_host(&stream, &to_f16(&vf)),
                    ck::CudaDeviceBuffer::alloc(&stream, nn * nh * hd * 4),
                ) else {
                    err = Some("alloc".to_string());
                    break;
                };
                // SAFETY: q/out [nn*nh*hd] f32, k/v [nkv*max_ctx*hd] f16 on device;
                // base + nn <= max_ctx.
                let res = unsafe {
                    ck::flash_attn_prefill_bidir_f16(
                        &stream,
                        qb.as_ptr() as *const f32,
                        kb.as_ptr() as *const std::ffi::c_void,
                        vb.as_ptr() as *const std::ffi::c_void,
                        ob.as_mut_ptr() as *mut f32,
                        nh,
                        nkv,
                        hd,
                        max_ctx,
                        base,
                        nn,
                        win,
                        fut,
                        cap,
                    )
                };
                if let Err(e) = res {
                    err = Some(format!("case {ci}: {e}"));
                    break;
                }
                let (cos, max_rel) = compare(&cu_download_f32(&ob, nn * nh * hd), &cpu);
                worst_cos = worst_cos.min(cos);
                worst_rel = worst_rel.max(max_rel);
            }
            match err {
                Some(e) => {
                    cu_emit("attn:prefill_bidir_f16", "KERNEL_ERR", &e);
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                None => {
                    let key: &'static str = if worst_cos > 0.999 {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        "attn:prefill_bidir_f16",
                        key,
                        &format!(
                            "cos={worst_cos:.6} max_rel={worst_rel:.4} (gqa 3/2/4, full + band, prefix, cap; hd 128/256)"
                        ),
                    );
                }
            }
        }

        // bert:dev_cuda — the BERT encoder's device ops (bert_arch's device forward):
        // bidirectional attention over f32 q / k / v rows with their biases (head_dim 32 /
        // 64: bge-small, bge-base; one row, a partial tile, no biases), the post-LN residual
        // LayerNorm (x + (o + bias); the embedding's plain LayerNorm), and bias + gelu_tanh;
        // each vs an f64 reference of the host forward's arithmetic.
        {
            let mut err: Option<String> = None;
            let (mut worst_cos, mut worst_abs) = (1.0f64, 0.0f64);
            let mut grade = |gpu: &[f32], cpu: &[f32]| {
                let (cos, _) = compare(gpu, cpu);
                worst_cos = worst_cos.min(cos);
                for (g, c) in gpu.iter().zip(cpu) {
                    worst_abs = worst_abs.max((g - c).abs() as f64);
                }
            };
            // (n, n_heads, head_dim, biases)
            let attn_cases: [(usize, usize, usize, bool); 5] = [
                (142, 12, 32, true),
                (77, 12, 64, true),
                (1, 4, 64, true),
                (33, 6, 32, false),
                (300, 2, 64, true),
            ];
            for (ci, &(nn, nh, hd, with_b)) in attn_cases.iter().enumerate() {
                let d = nh * hd;
                let q = gen_x(nn * d, 301 + ci as u32);
                let k = gen_x(nn * d, 307 + ci as u32);
                let v = gen_x(nn * d, 311 + ci as u32);
                let (bq, bk, bv) = (
                    gen_x(d, 313 + ci as u32),
                    gen_x(d, 317 + ci as u32),
                    gen_x(d, 331 + ci as u32),
                );
                let mut cpu = vec![0f32; nn * d];
                let at = |x: &[f32], b: &[f32], r: usize, c: usize| -> f64 {
                    x[r * d + c] as f64 + if with_b { b[c] as f64 } else { 0.0 }
                };
                for i in 0..nn {
                    for h in 0..nh {
                        let sc: Vec<f64> = (0..nn)
                            .map(|j| {
                                (0..hd)
                                    .map(|c| {
                                        at(&q, &bq, i, h * hd + c) * at(&k, &bk, j, h * hd + c)
                                    })
                                    .sum::<f64>()
                                    / (hd as f64).sqrt()
                            })
                            .collect();
                        let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let e: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
                        let z: f64 = e.iter().sum();
                        for c in 0..hd {
                            let o: f64 =
                                (0..nn).map(|j| e[j] / z * at(&v, &bv, j, h * hd + c)).sum();
                            cpu[i * d + h * hd + c] = o as f32;
                        }
                    }
                }
                let (Some(qb), Some(kb), Some(vb), Some(bqb), Some(bkb), Some(bvb), Some(mut ob)) = (
                    cu_upload_f32(&stream, &q),
                    cu_upload_f32(&stream, &k),
                    cu_upload_f32(&stream, &v),
                    cu_upload_f32(&stream, &bq),
                    cu_upload_f32(&stream, &bk),
                    cu_upload_f32(&stream, &bv),
                    ck::CudaDeviceBuffer::alloc(&stream, nn * d * 4),
                ) else {
                    err = Some("alloc".to_string());
                    break;
                };
                let bias = if with_b {
                    [
                        bqb.as_ptr() as *const f32,
                        bkb.as_ptr() as *const f32,
                        bvb.as_ptr() as *const f32,
                    ]
                } else {
                    [std::ptr::null(); 3]
                };
                // SAFETY: q / k / v / out [nn * d], the biases [d], device memory on `stream`.
                let res = unsafe {
                    ck::bert_attn_f32(
                        &stream,
                        qb.as_ptr() as *const f32,
                        kb.as_ptr() as *const f32,
                        vb.as_ptr() as *const f32,
                        bias,
                        ob.as_mut_ptr() as *mut f32,
                        nn,
                        nh,
                        hd,
                    )
                };
                if let Err(e) = res {
                    err = Some(format!("attn case {ci}: {e}"));
                    break;
                }
                grade(&cu_download_f32(&ob, nn * d), &cpu);
            }
            // (rows, d, residual)
            let ln_cases: [(usize, usize, bool); 4] = [
                (37, 384, true),
                (5, 768, true),
                (9, 1024, false),
                (3, 100, true),
            ];
            for (ci, &(nr, d, with_res)) in ln_cases.iter().enumerate() {
                if err.is_some() {
                    break;
                }
                let eps = 1e-12f32;
                let x: Vec<f32> = gen_x(nr * d, 341 + ci as u32)
                    .iter()
                    .map(|v| v * 4.0)
                    .collect();
                let r = gen_x(nr * d, 347 + ci as u32);
                let rb = gen_x(d, 349 + ci as u32);
                let w: Vec<f32> = gen_x(d, 353 + ci as u32).iter().map(|v| 1.0 + v).collect();
                let b = gen_x(d, 359 + ci as u32);
                let mut cpu = vec![0f32; nr * d];
                for i in 0..nr {
                    let t: Vec<f64> = (0..d)
                        .map(|c| {
                            let mut t = x[i * d + c];
                            if with_res {
                                t += r[i * d + c] + rb[c];
                            }
                            t as f64
                        })
                        .collect();
                    let mean = t.iter().sum::<f64>() / d as f64;
                    let var = t.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / d as f64;
                    let inv = 1.0 / (var + eps as f64).sqrt();
                    for c in 0..d {
                        cpu[i * d + c] = ((t[c] - mean) * inv * w[c] as f64 + b[c] as f64) as f32;
                    }
                }
                let (Some(mut xb), Some(rbuf), Some(rbb), Some(wb), Some(bb)) = (
                    cu_upload_f32(&stream, &x),
                    cu_upload_f32(&stream, &r),
                    cu_upload_f32(&stream, &rb),
                    cu_upload_f32(&stream, &w),
                    cu_upload_f32(&stream, &b),
                ) else {
                    err = Some("alloc".to_string());
                    break;
                };
                let (rp, rbp) = if with_res {
                    (rbuf.as_ptr() as *const f32, rbb.as_ptr() as *const f32)
                } else {
                    (std::ptr::null(), std::ptr::null())
                };
                // SAFETY: x / res [nr * d], rb / w / b [d], device memory on `stream`.
                let res = unsafe {
                    ck::add_layernorm_rows_f32(
                        &stream,
                        xb.as_mut_ptr() as *mut f32,
                        rp,
                        rbp,
                        wb.as_ptr() as *const f32,
                        bb.as_ptr() as *const f32,
                        nr,
                        d,
                        eps,
                    )
                };
                if let Err(e) = res {
                    err = Some(format!("layernorm case {ci}: {e}"));
                    break;
                }
                grade(&cu_download_f32(&xb, nr * d), &cpu);
            }
            if err.is_none() {
                let (nr, d) = (19usize, 1536usize);
                let x: Vec<f32> = gen_x(nr * d, 367).iter().map(|v| v * 9.0).collect();
                let b = gen_x(d, 373);
                let cpu: Vec<f32> = x
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        let t = (v + b[i % d]) as f64;
                        let u = 0.7978845608028654 * (t + 0.044715 * t * t * t);
                        (0.5 * t * (1.0 + u.tanh())) as f32
                    })
                    .collect();
                match (cu_upload_f32(&stream, &x), cu_upload_f32(&stream, &b)) {
                    (Some(mut xb), Some(bb)) => {
                        // SAFETY: x [nr * d], bias [d], device memory on `stream`.
                        let res = unsafe {
                            ck::bias_gelu_rows_f32(
                                &stream,
                                xb.as_mut_ptr() as *mut f32,
                                bb.as_ptr() as *const f32,
                                nr,
                                d,
                            )
                        };
                        match res {
                            Ok(()) => grade(&cu_download_f32(&xb, nr * d), &cpu),
                            Err(e) => err = Some(format!("gelu: {e}")),
                        }
                    }
                    _ => err = Some("alloc".to_string()),
                }
            }
            match err {
                Some(e) => {
                    cu_emit("bert:dev_cuda", "KERNEL_ERR", &e);
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                None => {
                    let key: &'static str = if worst_cos > 0.99999 && worst_abs < 1e-3 {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        "bert:dev_cuda",
                        key,
                        &format!(
                            "cos={worst_cos:.7} max_abs={worst_abs:.2e} (attn hd 32/64 +-bias, add+LayerNorm, bias+gelu)"
                        ),
                    );
                }
            }
        }

        // fused:norm_add_rmsnorm — a sandwich norm's block end in one launch (gen_arch's
        // device layers: Gemma 2 / 3, GLM-4) vs rmsnorm_dev_f32 + add_rmsnorm_f32, with y
        // over the branch as the forward runs it: hidden and y bit-identical. One row and
        // several; a thread a float4, several float4s a thread (d / 4 > 1024), a part warp.
        {
            let mut err: Option<String> = None;
            let mut diffs = 0usize;
            let cases: [(usize, usize); 6] = [
                (1, 2304),
                (7, 2304),
                (3, 1152),
                (2, 4608),
                (5, 3584),
                (1, 72),
            ];
            'cases: for (ci, &(nr, d)) in cases.iter().enumerate() {
                let h0 = gen_x(nr * d, 401 + ci as u32);
                let b0: Vec<f32> = gen_x(nr * d, 409 + ci as u32)
                    .iter()
                    .map(|v| v * 7.0)
                    .collect();
                let pw = gen_x(d, 419 + ci as u32);
                let nw = gen_x(d, 421 + ci as u32);
                let mut outs: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
                for fused in [false, true] {
                    let (Some(mut hb), Some(mut bb), Some(pb), Some(nb)) = (
                        cu_upload_f32(&stream, &h0),
                        cu_upload_f32(&stream, &b0),
                        cu_upload_f32(&stream, &pw),
                        cu_upload_f32(&stream, &nw),
                    ) else {
                        err = Some("alloc".to_string());
                        break 'cases;
                    };
                    let (hp, bp) = (hb.as_mut_ptr() as *mut f32, bb.as_mut_ptr() as *mut f32);
                    let (pp, np) = (pb.as_ptr() as *const f32, nb.as_ptr() as *const f32);
                    // SAFETY: hidden / branch [nr * d], the weights [d], device memory on
                    // `stream`.
                    let res = unsafe {
                        if fused {
                            ck::norm_add_rmsnorm_f32(&stream, hp, bp, pp, np, bp, nr, d, 1e-6)
                        } else {
                            ck::rmsnorm_dev_f32(&stream, bp, pp, bp, nr, d, 1e-6).and_then(|_| {
                                ck::add_rmsnorm_f32(&stream, hp, bp, np, bp, nr, d, 1e-6)
                            })
                        }
                    };
                    if let Err(e) = res {
                        err = Some(format!("case {ci} fused={fused}: {e}"));
                        break 'cases;
                    }
                    outs.push((cu_download_f32(&hb, nr * d), cu_download_f32(&bb, nr * d)));
                }
                let bits = |a: &[f32], b: &[f32]| {
                    a.iter()
                        .zip(b)
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count()
                };
                diffs += bits(&outs[0].0, &outs[1].0) + bits(&outs[0].1, &outs[1].1);
            }
            let (key, detail): (&'static str, String) = match err {
                Some(e) => ("KERNEL_ERR", e),
                None if diffs == 0 => ("OK", "bit-identical (6 shapes, hidden + y)".to_string()),
                None => (
                    "MISCOMPUTE",
                    format!("{diffs} values differ from the two launches"),
                ),
            };
            *counts.entry(key).or_default() += 1;
            cu_emit("fused:norm_add_rmsnorm", key, &detail);
        }

        // The 512-wide f16-mirror attention (Gemma 4's global layers): the GQA-shared kernel
        // over prefill rows, and its split-KV decode (device position, last-block combine),
        // vs the CPU flash prefill on the same f16-rounded K/V (attn:rows_f16_wide, the
        // tensor-core prefill held off); then the tensor-core prefill (attn:rows_f16_wide_tc):
        // fp16 Q and P, graded like attn:prefill_tc_f16kv, AND timed against the CUDA-core
        // kernel at a 512-token prefill.
        {
            // (n_heads, n_kv_heads, kv_base, n_new, window, softcap, decode)
            type WideCase = (usize, usize, usize, usize, i32, f32, bool);
            let (hd, max_ctx) = (512usize, 768usize);
            let mut err: Option<String> = None;
            if !ck::ensure_decode_attn_scratch(&stream, 8, hd) {
                err = Some("decode scratch".to_string());
            }
            let to_f16 = |x: &[f32]| -> Vec<u8> {
                x.iter()
                    .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                    .collect()
            };
            // One case: (cos, max_rel) vs the CPU reference, and the launch's wall time over
            // `iters` repeats (0: none timed).
            let wide_case =
                |ci: usize, c: WideCase, iters: u32| -> Result<(f64, f64, f64), String> {
                    let (nh, nkv, base, nn, win, cap, dec) = c;
                    let qv: Vec<f32> = gen_x(nn * nh * hd, 201 + ci as u32)
                        .iter()
                        .map(|x| x * 3.0)
                        .collect();
                    let kf: Vec<f32> = gen_x(nkv * max_ctx * hd, 203 + ci as u32)
                        .iter()
                        .map(|&x| half::f16::from_f32(x).to_f32())
                        .collect();
                    let vf: Vec<f32> = gen_x(nkv * max_ctx * hd, 207 + ci as u32)
                        .iter()
                        .map(|&x| half::f16::from_f32(x).to_f32())
                        .collect();
                    let mut cpu = vec![0f32; nn * nh * hd];
                    k::gqa_attention_flash_prefill_capped_windowed(
                        &qv,
                        &kf,
                        &vf,
                        &mut cpu,
                        nh,
                        nkv,
                        hd,
                        max_ctx,
                        base,
                        nn,
                        win as usize,
                        cap,
                    );
                    let (Some(qb), Some(kb), Some(vb), Some(mut ob), Some(pb)) = (
                        cu_upload_f32(&stream, &qv),
                        ck::CudaDeviceBuffer::from_host(&stream, &to_f16(&kf)),
                        ck::CudaDeviceBuffer::from_host(&stream, &to_f16(&vf)),
                        ck::CudaDeviceBuffer::alloc(&stream, nn * nh * hd * 4),
                        cu_upload_i32(&stream, &[base as i32]),
                    ) else {
                        return Err("alloc".to_string());
                    };
                    // SAFETY: q/out [nn*nh*hd] f32, k/v [nkv*max_ctx*hd] f16 on device, the
                    // position one int; base + nn <= max_ctx.
                    let launch = |ob: &mut ck::CudaDeviceBuffer| unsafe {
                        ck::flash_attn_rows_f16(
                            &stream,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr() as *const std::ffi::c_void,
                            vb.as_ptr() as *const std::ffi::c_void,
                            ob.as_mut_ptr() as *mut f32,
                            nh,
                            nkv,
                            hd,
                            max_ctx,
                            if dec {
                                pb.as_ptr() as *const i32
                            } else {
                                std::ptr::null()
                            },
                            if dec { 0 } else { base },
                            nn,
                            win,
                            cap,
                        )
                    };
                    launch(&mut ob).map_err(|e| format!("case {ci}: {e}"))?;
                    let (cos, max_rel) = compare(&cu_download_f32(&ob, nn * nh * hd), &cpu);
                    let mut ms = 0.0;
                    if iters > 0 {
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            launch(&mut ob).map_err(|e| format!("case {ci}: {e}"))?;
                        }
                        let _ = cu_download_f32(&ob, 1);
                        ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    }
                    Ok((cos, max_rel, ms))
                };
            let cases: [WideCase; 8] = [
                (8, 1, 0, 77, 0, 0.0, false),
                (8, 1, 150, 40, 64, 30.0, false),
                (4, 2, 3, 50, 0, 0.0, false),
                (2, 1, 0, 33, 0, 0.0, false),
                (8, 1, 600, 1, 0, 0.0, true),
                (8, 1, 450, 1, 128, 50.0, true),
                (4, 2, 300, 1, 0, 0.0, true),
                (8, 1, 5, 1, 0, 0.0, true),
            ];
            ck::set_attn_wide_tc(Some(false));
            let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
            for (ci, &c) in cases.iter().enumerate() {
                if err.is_some() {
                    break;
                }
                match wide_case(ci, c, 0) {
                    Ok((cos, rel, _)) => {
                        worst_cos = worst_cos.min(cos);
                        worst_rel = worst_rel.max(rel);
                    }
                    Err(e) => err = Some(e),
                }
            }
            match &err {
                Some(e) => {
                    cu_emit("attn:rows_f16_wide", "KERNEL_ERR", e);
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                None => {
                    // f32 arithmetic over f16 K/V: only the summation order differs.
                    let key: &'static str = if worst_cos > 0.99999 && worst_rel < 1e-2 {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        "attn:rows_f16_wide",
                        key,
                        &format!(
                            "cos={worst_cos:.7} max_rel={worst_rel:.2e} (hd 512, gqa 8/2/2; prefill, swa64, cap; split decode)"
                        ),
                    );
                }
            }
            if err.is_none() {
                // The tensor-core prefill: the prefill cases above, a group of 3 (pad rows),
                // one of 32 (one position a block) and a long prefix.
                let tc_cases: [WideCase; 7] = [
                    cases[0],
                    cases[1],
                    cases[2],
                    cases[3],
                    (6, 2, 10, 45, 0, 0.0, false),
                    (32, 1, 0, 19, 0, 20.0, false),
                    (8, 1, 300, 200, 100, 0.0, false),
                ];
                ck::set_attn_wide_tc(Some(true));
                let (mut tc_cos, mut tc_rel) = (1.0f64, 0.0f64);
                for (ci, &c) in tc_cases.iter().enumerate() {
                    match wide_case(ci, c, 0) {
                        Ok((cos, rel, _)) => {
                            tc_cos = tc_cos.min(cos);
                            tc_rel = tc_rel.max(rel);
                        }
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                // Timing: Gemma 4 E2B's global layer at 512 tokens, each kernel.
                let big: WideCase = (8, 1, 0, 512, 0, 0.0, false);
                let mut times = (0.0f64, 0.0f64);
                if err.is_none() && tc_cos > 0.999 {
                    let tc = wide_case(100, big, 10);
                    ck::set_attn_wide_tc(Some(false));
                    let cc = wide_case(100, big, 10);
                    match (tc, cc) {
                        (Ok((cos, rel, t1)), Ok((_, _, t0))) => {
                            tc_cos = tc_cos.min(cos);
                            tc_rel = tc_rel.max(rel);
                            times = (t1, t0);
                        }
                        (Err(e), _) | (_, Err(e)) => err = Some(e),
                    }
                }
                match err {
                    Some(e) => {
                        cu_emit("attn:rows_f16_wide_tc", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if tc_cos <= 0.999 {
                            "MISCOMPUTE"
                        } else if times.0 < times.1 {
                            "OK"
                        } else {
                            "SLOW"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            rustllama_tuner::VERDICT_ATTN_WIDE_TC,
                            key,
                            &format!(
                                "cos={tc_cos:.6} max_rel={tc_rel:.2e} (hd 512, gqa 8/2/2/3/32, swa, cap); 512 tokens {:.3} ms vs {:.3} ms CUDA cores",
                                times.0, times.1
                            ),
                        );
                    }
                }
            }
            ck::set_attn_wide_tc(None);
        }

        // The hybrid forward's per-row delta rule as a state column a thread (hyb:delta_col)
        // and the chunked form (hyb:delta_chunked) vs the multi-warp per-row kernel on the
        // same device inputs — every output row and the final state (only the float
        // summation order differs) — then all three timed at Qwen 3.5 4B's shape over 512
        // rows. The chunked form must beat the faster per-row kernel.
        {
            // (rows, v heads, key heads, key dim, value dim)
            type DrCase = (usize, usize, usize, usize, usize);
            // mode 0: the multi-warp kernel, 1: the column kernel, 2: chunked
            let dr_run = |c: DrCase,
                          seed: u32,
                          mode: u8,
                          iters: u32|
             -> Result<(Vec<f32>, Vec<f32>, f64), String> {
                let (n, n_v, n_qk, qk, vd) = c;
                let cw = 2 * n_qk * qk + n_v * vd;
                let qkv: Vec<f32> = gen_x(n * cw, seed).iter().map(|x| x * 2.0).collect();
                let al = gen_x(n * n_v, seed + 1);
                let be: Vec<f32> = gen_x(n * n_v, seed + 2).iter().map(|x| x * 4.0).collect();
                // decays from ~0.95 to ~0.02 a row (-exp(A_log) times softplus)
                let ssm_a: Vec<f32> = gen_x(n_v, seed + 3)
                    .iter()
                    .map(|x| -(0.05 + 2.8 * (x + 0.7)))
                    .collect();
                let dt = gen_x(n_v, seed + 4);
                let st0: Vec<f32> = gen_x(n_v * qk * vd, seed + 5)
                    .iter()
                    .map(|x| x * 0.3)
                    .collect();
                let scr_n = ck::hyb_delta_chunk_floats(n, n_v, qk).max(1);
                let (
                    Some(qb),
                    Some(ab),
                    Some(bb),
                    Some(sab),
                    Some(dtb),
                    Some(mut sb),
                    Some(mut ob),
                    Some(mut scr),
                ) = (
                    cu_upload_f32(&stream, &qkv),
                    cu_upload_f32(&stream, &al),
                    cu_upload_f32(&stream, &be),
                    cu_upload_f32(&stream, &ssm_a),
                    cu_upload_f32(&stream, &dt),
                    cu_upload_f32(&stream, &st0),
                    ck::CudaDeviceBuffer::alloc(&stream, n * n_v * vd * 4),
                    ck::CudaDeviceBuffer::alloc(&stream, scr_n * 4),
                )
                else {
                    return Err("alloc".to_string());
                };
                ck::set_hyb_delta_chunk(Some(mode == 2));
                ck::set_hyb_delta_col(Some(mode == 1));
                // SAFETY: every pointer is a device buffer of the sizes the call reads /
                // writes (qkv n x cw, alpha / beta n x n_v, state n_v x qk x vd, o n x n_v x
                // vd, scr_n floats of scratch).
                let mut launch = |sb: &mut ck::CudaDeviceBuffer, ob: &mut ck::CudaDeviceBuffer| unsafe {
                    ck::hyb_delta_rule(
                        &stream,
                        qb.as_ptr() as *const f32,
                        ab.as_ptr() as *const f32,
                        bb.as_ptr() as *const f32,
                        sab.as_ptr() as *const f32,
                        dtb.as_ptr() as *const f32,
                        sb.as_mut_ptr() as *mut f32,
                        ob.as_mut_ptr() as *mut f32,
                        n,
                        n_v,
                        n_qk,
                        qk,
                        cw,
                        vd,
                        scr.as_mut_ptr() as *mut f32,
                        scr_n,
                    )
                    .map_err(|e| format!("{e}"))
                };
                let r = launch(&mut sb, &mut ob);
                let out = (
                    cu_download_f32(&ob, n * n_v * vd),
                    cu_download_f32(&sb, n_v * qk * vd),
                );
                let mut ms = 0.0;
                if r.is_ok() && iters > 0 {
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        if let Err(e) = launch(&mut sb, &mut ob) {
                            ck::set_hyb_delta_chunk(None);
                            ck::set_hyb_delta_col(None);
                            return Err(e);
                        }
                    }
                    let _ = cu_download_f32(&ob, 1);
                    ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                }
                ck::set_hyb_delta_chunk(None);
                ck::set_hyb_delta_col(None);
                r?;
                Ok((out.0, out.1, ms))
            };
            let cases: [(DrCase, u32); 3] = [
                ((200, 4, 2, 128, 64), 301),
                ((77, 6, 3, 64, 32), 311),
                ((512, 32, 16, 128, 128), 321),
            ];
            // Per form (column, chunked): (o cos, o err, state cos, state err), and the
            // 512-row times of the three forms.
            let mut stats = [(1.0f64, 0.0f64, 1.0f64, 0.0f64); 2];
            let mut times = [0.0f64; 3];
            let mut err: Option<String> = None;
            'cases: for (ci, &(c, seed)) in cases.iter().enumerate() {
                let iters = if ci == 2 { 10 } else { 0 };
                let (o0, s0, t0) = match dr_run(c, seed, 0, iters) {
                    Ok(r) => r,
                    Err(e) => {
                        err = Some(format!("case {ci}: {e}"));
                        break;
                    }
                };
                if ci == 2 {
                    times[0] = t0;
                }
                for (fi, mode) in [1u8, 2].into_iter().enumerate() {
                    match dr_run(c, seed, mode, iters) {
                        Ok((o1, s1, t1)) => {
                            let st = &mut stats[fi];
                            st.0 = st.0.min(compare(&o1, &o0).0);
                            st.1 = st.1.max(scale_err(&o1, &o0));
                            st.2 = st.2.min(compare(&s1, &s0).0);
                            st.3 = st.3.max(scale_err(&s1, &s0));
                            if ci == 2 {
                                times[mode as usize] = t1;
                            }
                        }
                        Err(e) => {
                            err = Some(format!("case {ci} mode {mode}: {e}"));
                            break 'cases;
                        }
                    }
                }
            }
            let names = [
                rustllama_tuner::VERDICT_HYB_DELTA_COL,
                rustllama_tuner::VERDICT_HYB_DELTA_CHUNKED,
            ];
            match err {
                Some(e) => {
                    for v in names {
                        cu_emit(v, "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                }
                None => {
                    let ok = |st: &(f64, f64, f64, f64)| {
                        st.0 > 0.99999 && st.2 > 0.99999 && st.1 < 1e-4 && st.3 < 1e-4
                    };
                    let col_ok = ok(&stats[0]);
                    // The per-row kernel the forward runs: the column kernel where it passes
                    // and is faster.
                    let col_on = col_ok && times[1] < times[0];
                    let per_row = if col_on { times[1] } else { times[0] };
                    for (fi, v) in names.into_iter().enumerate() {
                        let st = &stats[fi];
                        let (t, base) = if fi == 0 {
                            (times[1], times[0])
                        } else {
                            (times[2], per_row)
                        };
                        let key: &'static str = if !ok(st) {
                            "MISCOMPUTE"
                        } else if t < base {
                            "OK"
                        } else {
                            "SLOW"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            v,
                            key,
                            &format!(
                                "o cos={:.7} err={:.1e}, state cos={:.7} err={:.1e} (n 200/77/512, qk 128/64, tail chunks); 512 rows x 32 heads {t:.3} ms vs {base:.3} ms {}",
                                st.0,
                                st.1,
                                st.2,
                                st.3,
                                if fi == 0 { "multi-warp" } else { "per row" }
                            ),
                        );
                    }
                }
            }
        }

        // Timing: the warp-cooperative FA-2 prefill kernel at a REALISTIC prefill
        // shape (the parity tile above is 6 tokens — too small to time past launch
        // overhead). Reports the kernel's on-device cost + its speedup over the
        // scalar CPU reference — the honest available comparison, since the naive
        // one-thread-per-query kernel this FA-2 replaced was removed (no in-tree
        // A/B). Human diagnostic only; emits no verdict and doesn't touch `counts`.
        {
            let (th, tkv, thd, tmax, tnew) = (32usize, 4usize, 128usize, 512usize, 256usize);
            let kv_base = 0usize;
            let q = gen_x(tnew * th * thd, 71);
            let kc = gen_x(tkv * tmax * thd, 73);
            let vc = gen_x(tkv * tmax * thd, 79);
            if let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
                cu_upload_f32(&stream, &q),
                cu_upload_f32(&stream, &kc),
                cu_upload_f32(&stream, &vc),
                ck::CudaDeviceBuffer::alloc(&stream, tnew * th * thd * 4),
            ) {
                // SAFETY: q/out [tnew*th*thd], k/v [tkv*tmax*thd] device f32;
                // kv_base + tnew = tnew <= tmax holds.
                let launch = |ob: &mut ck::CudaDeviceBuffer| unsafe {
                    ck::flash_attn_prefill_f32(
                        &stream,
                        qb.as_ptr() as *const f32,
                        kb.as_ptr() as *const f32,
                        vb.as_ptr() as *const f32,
                        ob.as_mut_ptr() as *mut f32,
                        th,
                        tkv,
                        thd,
                        tmax,
                        kv_base,
                        tnew,
                        0,   // timing-only: full causal (no SWA window)
                        0.0, // no softcap
                    )
                };
                if launch(&mut ob).is_ok() {
                    // Warmup done (the launch above); a download forces completion.
                    let _ = cu_download_f32(&ob, tnew * th * thd);
                    const ITERS: u32 = 20;
                    let t0 = Instant::now();
                    for _ in 0..ITERS {
                        let _ = launch(&mut ob);
                    }
                    // One D2H after the N serialized stream launches syncs them all.
                    let _ = cu_download_f32(&ob, tnew * th * thd);
                    let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / ITERS as f64;
                    let c0 = Instant::now();
                    let cpu_ref =
                        ref_flash_prefill(&q, &kc, &vc, th, tkv, thd, tmax, kv_base, tnew);
                    let cpu_ms = c0.elapsed().as_secs_f64() * 1000.0;
                    let speedup = if gpu_ms > 0.0 { cpu_ms / gpu_ms } else { 0.0 };
                    println!(
                        "  attn:prefill TIMING [{th}h/{tkv}kv/{thd}d, {tnew} new tokens]: \
                         GPU {gpu_ms:.3} ms/launch vs CPU ref {cpu_ms:.1} ms (~{speedup:.0}x)"
                    );
                    // FP16 tensor-core flash-attn at the SAME shape → attn:prefill_tc:
                    // graded vs the CPU reference (fp16 tolerance) AND timed against the
                    // scalar kernel. Banks OK only when CORRECT and ≥10% faster
                    // (fail-closed: correct-but-slower ⇒ SLOW ⇒ off; head_dim=128 here
                    // is 16-aligned so the TC path runs).
                    let tc_launch = |ob: &mut ck::CudaDeviceBuffer| unsafe {
                        ck::flash_attn_prefill_f16_tc(
                            &stream,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr() as *const f32,
                            vb.as_ptr() as *const f32,
                            ob.as_mut_ptr() as *mut f32,
                            th,
                            tkv,
                            thd,
                            tmax,
                            kv_base,
                            tnew,
                            0,
                            0.0,
                            false, // kv_f16: this probe uses an f32 K/V history
                        )
                    };
                    match tc_launch(&mut ob) {
                        Ok(()) => {
                            let tc_out = cu_download_f32(&ob, tnew * th * thd);
                            let (cos, max_rel) = compare(&tc_out, &cpu_ref);
                            let t2 = Instant::now();
                            for _ in 0..ITERS {
                                let _ = tc_launch(&mut ob);
                            }
                            let _ = cu_download_f32(&ob, tnew * th * thd);
                            let tc_ms = t2.elapsed().as_secs_f64() * 1000.0 / ITERS as f64;
                            let correct = cos > 0.99;
                            let faster = tc_ms < 0.9 * gpu_ms;
                            let key: &'static str = if !correct {
                                "MISCOMPUTE"
                            } else if faster {
                                "OK"
                            } else {
                                "SLOW"
                            };
                            *counts.entry(key).or_default() += 1;
                            cu_emit(
                                "attn:prefill_tc",
                                key,
                                &format!(
                                    "cos={cos:.6} max_rel={max_rel:.4} tc={tc_ms:.3}ms scalar={gpu_ms:.3}ms ({})",
                                    if faster { "\u{2265}10% faster" } else { "not \u{2265}10% faster" }
                                ),
                            );
                        }
                        Err(e) => {
                            cu_emit("attn:prefill_tc", "KERNEL_ERR", &format!("{e}"));
                            *counts.entry("KERNEL_ERR").or_default() += 1;
                        }
                    }
                }
            }
        }
    }

    // ---- Quantized-KV FlashAttention decode + prefill (MXFP4/6/8, NVFP4) ----
    // Same geometry as the f32 flash section above; K/V are quantized to each
    // format's block layout on the CPU (byte-identical to the engine's KV
    // writer), then the native quant-KV kernels dequantize them on the fly.
    // Graded against a SAME-QUANT reference (the identical packed K/V
    // dequantized on the CPU, run through the f32 flash reference), so the probe
    // measures the KERNEL's correctness, not the KV quantization loss — a
    // correct kernel then passes the per-format tolerance with margin. (Was
    // graded vs the full-precision f32 K/V, which conflated the two and flagged
    // the correct kernels as MISCOMPUTE on their relative-error metric.)
    {
        let (n_heads, n_kv_heads, head_dim, max_ctx, kv_len) =
            (8usize, 2usize, 64usize, 128usize, 40usize);
        let (kv_base, n_new) = (10usize, 6usize);
        let q = gen_x(n_heads * head_dim, 61);
        let kc = gen_x(n_kv_heads * max_ctx * head_dim, 63);
        let vc = gen_x(n_kv_heads * max_ctx * head_dim, 67);
        let qp = gen_x(n_new * n_heads * head_dim, 71);
        // Cover both readers from one packed cache: decode reads kv_len rows,
        // prefill reads kv_base+n_new rows.
        let upto = kv_len.max(kv_base + n_new);
        for fmt in QUANT_KV_FORMATS {
            let dname = format!("attn:decode_{}", fmt.name);
            let pname = format!("attn:prefill_{}", fmt.name);
            if head_dim % fmt.block_elems != 0 {
                cu_emit(&dname, "SKIP", "head-dim-not-block-aligned");
                cu_emit(&pname, "SKIP", "head-dim-not-block-aligned");
                *counts.entry("SKIP").or_default() += 2;
                continue;
            }
            let kp = quantize_kv_cache(fmt, &kc, n_kv_heads, head_dim, max_ctx, upto);
            let vp = quantize_kv_cache(fmt, &vc, n_kv_heads, head_dim, max_ctx, upto);

            // Same-quant reference: dequantize the identical packed K/V and run
            // the f32 flash reference on THAT (per-format — each format
            // round-trips differently). F1: the `_capped_windowed` reference
            // applies the per-case (window, softcap) just like the f32 flash
            // section above, so the probe actually exercises the kernel's SWA +
            // Gemma2 soft-cap (fail-closed: a kernel that ignores either uniform
            // misses the combined verdict). At (0,0.0) it equals `ref_flash_*`.
            let kc_dq = dequant_kv_cache(fmt, &kp, n_kv_heads, head_dim, max_ctx, upto);
            let vc_dq = dequant_kv_cache(fmt, &vp, n_kv_heads, head_dim, max_ctx, upto);

            // decode — fold passthrough + sliding-window (kv_len=40 ⇒ window=16
            // trims) + Gemma2 soft-cap into the one `attn:decode_<fmt>` verdict.
            if let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
                cu_upload_f32(&stream, &q),
                ck::CudaDeviceBuffer::from_host(&stream, &kp),
                ck::CudaDeviceBuffer::from_host(&stream, &vp),
                ck::CudaDeviceBuffer::alloc(&stream, n_heads * head_dim * 4),
            ) {
                let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in dec_cases {
                    let mut cpu_dec = vec![0f32; n_heads * head_dim];
                    k::gqa_attention_flash_decode_capped_windowed(
                        &q,
                        &kc_dq,
                        &vc_dq,
                        &mut cpu_dec,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: q/out are F32 device buffers [n_heads*head_dim];
                    // k/v are packed device buffers [n_kv_heads*max_ctx*
                    // bytes_per_row]; the wrappers synchronize before returning.
                    let res = unsafe {
                        let q = qb.as_ptr() as *const f32;
                        let k = kb.as_ptr();
                        let v = vb.as_ptr();
                        let o = ob.as_mut_ptr() as *mut f32;
                        match fmt.name {
                            "mxfp4" => ck::flash_attn_decode_mxfp4(
                                &stream,
                                q,
                                k,
                                v,
                                o,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                max_ctx,
                                kv_len,
                                window as i32,
                                softcap,
                            ),
                            "mxfp6" => ck::flash_attn_decode_mxfp6(
                                &stream,
                                q,
                                k,
                                v,
                                o,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                max_ctx,
                                kv_len,
                                window as i32,
                                softcap,
                            ),
                            "mxfp8" => ck::flash_attn_decode_mxfp8(
                                &stream,
                                q,
                                k,
                                v,
                                o,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                max_ctx,
                                kv_len,
                                window as i32,
                                softcap,
                            ),
                            "nvfp4" => ck::flash_attn_decode_nvfp4(
                                &stream,
                                q,
                                k,
                                v,
                                o,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                max_ctx,
                                kv_len,
                                window as i32,
                                softcap,
                            ),
                            "q4_0" => ck::flash_attn_decode_q4_0(
                                &stream,
                                q,
                                k,
                                v,
                                o,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                max_ctx,
                                kv_len,
                                window as i32,
                                softcap,
                            ),
                            _ => unreachable!(),
                        }
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e}"));
                        break;
                    }
                    let (cos, max_rel) =
                        compare(&cu_download_f32(&ob, n_heads * head_dim), &cpu_dec);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                match err {
                    Some(e) => {
                        cu_emit(&dname, "KERNEL_ERR", &format!("{e}"));
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str =
                            if worst_cos > fmt.cos_min && worst_rel < fmt.rel_max {
                                "OK"
                            } else {
                                "MISCOMPUTE"
                            };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            &dname,
                            key,
                            &format!(
                                "cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50)"
                            ),
                        );
                    }
                }
            }

            // prefill — queries reach abs pos 15, so window=4 genuinely trims
            // (query 15 attends 12..15). Same three-case fold.
            if let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
                cu_upload_f32(&stream, &qp),
                ck::CudaDeviceBuffer::from_host(&stream, &kp),
                ck::CudaDeviceBuffer::from_host(&stream, &vp),
                ck::CudaDeviceBuffer::alloc(&stream, n_new * n_heads * head_dim * 4),
            ) {
                let pre_cases: [(u32, f32); 3] = [(0, 0.0), (4, 0.0), (0, 50.0)];
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in pre_cases {
                    let mut cpu_pre = vec![0f32; n_new * n_heads * head_dim];
                    k::gqa_attention_flash_prefill_capped_windowed(
                        &qp,
                        &kc_dq,
                        &vc_dq,
                        &mut cpu_pre,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_base,
                        n_new,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: q/out F32 [n_new*n_heads*head_dim]; k/v packed as above.
                    let res = unsafe {
                        let q = qb.as_ptr() as *const f32;
                        let k = kb.as_ptr();
                        let v = vb.as_ptr();
                        let o = ob.as_mut_ptr() as *mut f32;
                        match fmt.name {
                            "mxfp4" => ck::flash_attn_prefill_mxfp4(
                                &stream,
                                q,
                                k,
                                v,
                                o,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                max_ctx,
                                kv_base,
                                n_new,
                                window as i32,
                                softcap,
                            ),
                            "mxfp6" => ck::flash_attn_prefill_mxfp6(
                                &stream,
                                q,
                                k,
                                v,
                                o,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                max_ctx,
                                kv_base,
                                n_new,
                                window as i32,
                                softcap,
                            ),
                            "mxfp8" => ck::flash_attn_prefill_mxfp8(
                                &stream,
                                q,
                                k,
                                v,
                                o,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                max_ctx,
                                kv_base,
                                n_new,
                                window as i32,
                                softcap,
                            ),
                            "nvfp4" => ck::flash_attn_prefill_nvfp4(
                                &stream,
                                q,
                                k,
                                v,
                                o,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                max_ctx,
                                kv_base,
                                n_new,
                                window as i32,
                                softcap,
                            ),
                            "q4_0" => ck::flash_attn_prefill_q4_0(
                                &stream,
                                q,
                                k,
                                v,
                                o,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                max_ctx,
                                kv_base,
                                n_new,
                                window as i32,
                                softcap,
                            ),
                            _ => unreachable!(),
                        }
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e}"));
                        break;
                    }
                    let (cos, max_rel) =
                        compare(&cu_download_f32(&ob, n_new * n_heads * head_dim), &cpu_pre);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                match err {
                    Some(e) => {
                        cu_emit(&pname, "KERNEL_ERR", &format!("{e}"));
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str =
                            if worst_cos > fmt.cos_min && worst_rel < fmt.rel_max {
                                "OK"
                            } else {
                                "MISCOMPUTE"
                            };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            &pname,
                            key,
                            &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa4+cap50)"),
                        );
                    }
                }
            }
        }
    }

    // ---- Q8_0 KV FlashAttention decode + prefill (per-row-scale layout) ----
    // Q8_0 KV is a plain i8 slab + a SEPARATE per-row f32 scale buffer (not a
    // QuantKvFormat block), so it takes its own quantizer + the kernel's k/v
    // scale args. Same-quant reference (dequant the identical slab+scales, run
    // f32 flash) → bit-close, so a tight 8-bit tolerance.
    {
        let (n_heads, n_kv_heads, head_dim, max_ctx, kv_len) =
            (8usize, 2usize, 64usize, 128usize, 40usize);
        let (kv_base, n_new) = (10usize, 6usize);
        let q = gen_x(n_heads * head_dim, 61);
        let kc = gen_x(n_kv_heads * max_ctx * head_dim, 63);
        let vc = gen_x(n_kv_heads * max_ctx * head_dim, 67);
        let qp = gen_x(n_new * n_heads * head_dim, 71);
        let upto = kv_len.max(kv_base + n_new);
        let (kslab, ksc) = quantize_kv_q8_0(&kc, n_kv_heads, head_dim, max_ctx, upto);
        let (vslab, vsc) = quantize_kv_q8_0(&vc, n_kv_heads, head_dim, max_ctx, upto);
        let kdq = dequant_kv_q8_0(&kslab, &ksc, n_kv_heads, head_dim, max_ctx, upto);
        let vdq = dequant_kv_q8_0(&vslab, &vsc, n_kv_heads, head_dim, max_ctx, upto);
        // decode — fold the three (window, softcap) cases into one verdict, with
        // the `_capped_windowed` f32 reference on the dequantized slab (at (0,0.0)
        // it equals `ref_flash_decode`). kv_len=40 ⇒ window=16 trims.
        if let (Some(qb), Some(kb), Some(vb), Some(ksb), Some(vsb), Some(mut ob)) = (
            cu_upload_f32(&stream, &q),
            ck::CudaDeviceBuffer::from_host(&stream, i8_as_bytes(&kslab)),
            ck::CudaDeviceBuffer::from_host(&stream, i8_as_bytes(&vslab)),
            cu_upload_f32(&stream, &ksc),
            cu_upload_f32(&stream, &vsc),
            ck::CudaDeviceBuffer::alloc(&stream, n_heads * head_dim * 4),
        ) {
            let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
            let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
            let mut err: Option<String> = None;
            for (window, softcap) in dec_cases {
                let mut cpu_dec = vec![0f32; n_heads * head_dim];
                k::gqa_attention_flash_decode_capped_windowed(
                    &q,
                    &kdq,
                    &vdq,
                    &mut cpu_dec,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len,
                    window as usize,
                    softcap,
                );
                // SAFETY: q/out F32; k/v i8 slabs; k/v scales F32 — all live device
                // buffers on `stream`; the wrapper synchronizes before returning.
                let res = unsafe {
                    ck::flash_attn_decode_q8_0(
                        &stream,
                        qb.as_ptr() as *const f32,
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ksb.as_ptr() as *const f32,
                        vsb.as_ptr() as *const f32,
                        ob.as_mut_ptr() as *mut f32,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as i32,
                        softcap,
                    )
                };
                if let Err(e) = res {
                    err = Some(format!("{e}"));
                    break;
                }
                let (cos, max_rel) = compare(&cu_download_f32(&ob, n_heads * head_dim), &cpu_dec);
                worst_cos = worst_cos.min(cos);
                worst_rel = worst_rel.max(max_rel);
            }
            match err {
                Some(e) => {
                    cu_emit("attn:decode_q8_0", "KERNEL_ERR", &format!("{e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                None => {
                    let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.05 {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        "attn:decode_q8_0",
                        key,
                        &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50)"),
                    );
                }
            }
        }
        // prefill — queries reach abs pos 15, so window=4 genuinely trims.
        if let (Some(qb), Some(kb), Some(vb), Some(ksb), Some(vsb), Some(mut ob)) = (
            cu_upload_f32(&stream, &qp),
            ck::CudaDeviceBuffer::from_host(&stream, i8_as_bytes(&kslab)),
            ck::CudaDeviceBuffer::from_host(&stream, i8_as_bytes(&vslab)),
            cu_upload_f32(&stream, &ksc),
            cu_upload_f32(&stream, &vsc),
            ck::CudaDeviceBuffer::alloc(&stream, n_new * n_heads * head_dim * 4),
        ) {
            let pre_cases: [(u32, f32); 3] = [(0, 0.0), (4, 0.0), (0, 50.0)];
            let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
            let mut err: Option<String> = None;
            for (window, softcap) in pre_cases {
                let mut cpu_pre = vec![0f32; n_new * n_heads * head_dim];
                k::gqa_attention_flash_prefill_capped_windowed(
                    &qp,
                    &kdq,
                    &vdq,
                    &mut cpu_pre,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_base,
                    n_new,
                    window as usize,
                    softcap,
                );
                // SAFETY: as the decode arm, with q/out sized for n_new queries.
                let res = unsafe {
                    ck::flash_attn_prefill_q8_0(
                        &stream,
                        qb.as_ptr() as *const f32,
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ksb.as_ptr() as *const f32,
                        vsb.as_ptr() as *const f32,
                        ob.as_mut_ptr() as *mut f32,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_base,
                        n_new,
                        window as i32,
                        softcap,
                    )
                };
                if let Err(e) = res {
                    err = Some(format!("{e}"));
                    break;
                }
                let (cos, max_rel) =
                    compare(&cu_download_f32(&ob, n_new * n_heads * head_dim), &cpu_pre);
                worst_cos = worst_cos.min(cos);
                worst_rel = worst_rel.max(max_rel);
            }
            match err {
                Some(e) => {
                    cu_emit("attn:prefill_q8_0", "KERNEL_ERR", &format!("{e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                None => {
                    let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.05 {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        "attn:prefill_q8_0",
                        key,
                        &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa4+cap50)"),
                    );
                }
            }
        }
    }

    // ---- TQ (TurboQuant) KV FlashAttention decode + prefill ----
    // WHT-packed bits-per-element slab + per-row f32 scales + a runtime `bits`
    // arg. Same-quant reference at TQ_PROBE_BITS (parity is bits-independent).
    {
        let (n_heads, n_kv_heads, head_dim, max_ctx, kv_len) =
            (8usize, 2usize, 64usize, 128usize, 40usize);
        let (kv_base, n_new) = (10usize, 6usize);
        let bits = TQ_PROBE_BITS;
        let q = gen_x(n_heads * head_dim, 61);
        let kc = gen_x(n_kv_heads * max_ctx * head_dim, 63);
        let vc = gen_x(n_kv_heads * max_ctx * head_dim, 67);
        let qp = gen_x(n_new * n_heads * head_dim, 71);
        let upto = kv_len.max(kv_base + n_new);
        let (kslab, ksc) = quantize_kv_tq(&kc, bits, n_kv_heads, head_dim, max_ctx, upto);
        let (vslab, vsc) = quantize_kv_tq(&vc, bits, n_kv_heads, head_dim, max_ctx, upto);
        let kdq = dequant_kv_tq(&kslab, &ksc, bits, n_kv_heads, head_dim, max_ctx, upto);
        let vdq = dequant_kv_tq(&vslab, &vsc, bits, n_kv_heads, head_dim, max_ctx, upto);
        // decode — fold the three (window, softcap) cases into one verdict, with
        // the `_capped_windowed` f32 reference on the dequantized slab (at (0,0.0)
        // it equals `ref_flash_decode`). kv_len=40 ⇒ window=16 trims.
        if let (Some(qb), Some(kb), Some(vb), Some(ksb), Some(vsb), Some(mut ob)) = (
            cu_upload_f32(&stream, &q),
            ck::CudaDeviceBuffer::from_host(&stream, &kslab),
            ck::CudaDeviceBuffer::from_host(&stream, &vslab),
            cu_upload_f32(&stream, &ksc),
            cu_upload_f32(&stream, &vsc),
            ck::CudaDeviceBuffer::alloc(&stream, n_heads * head_dim * 4),
        ) {
            let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
            let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
            let mut err: Option<String> = None;
            for (window, softcap) in dec_cases {
                let mut cpu_dec = vec![0f32; n_heads * head_dim];
                k::gqa_attention_flash_decode_capped_windowed(
                    &q,
                    &kdq,
                    &vdq,
                    &mut cpu_dec,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_len,
                    window as usize,
                    softcap,
                );
                // SAFETY: q/out F32; k/v packed TQ slabs; k/v scales F32 — live
                // device buffers on `stream`.
                let res = unsafe {
                    ck::flash_attn_decode_tq(
                        &stream,
                        qb.as_ptr() as *const f32,
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ksb.as_ptr() as *const f32,
                        vsb.as_ptr() as *const f32,
                        bits as u32,
                        ob.as_mut_ptr() as *mut f32,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as i32,
                        softcap,
                    )
                };
                if let Err(e) = res {
                    err = Some(format!("{e}"));
                    break;
                }
                let (cos, max_rel) = compare(&cu_download_f32(&ob, n_heads * head_dim), &cpu_dec);
                worst_cos = worst_cos.min(cos);
                worst_rel = worst_rel.max(max_rel);
            }
            match err {
                Some(e) => {
                    cu_emit("attn:decode_tq", "KERNEL_ERR", &format!("{e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                None => {
                    let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.05 {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        "attn:decode_tq",
                        key,
                        &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50)"),
                    );
                }
            }
        }
        // prefill — queries reach abs pos 15, so window=4 genuinely trims.
        if let (Some(qb), Some(kb), Some(vb), Some(ksb), Some(vsb), Some(mut ob)) = (
            cu_upload_f32(&stream, &qp),
            ck::CudaDeviceBuffer::from_host(&stream, &kslab),
            ck::CudaDeviceBuffer::from_host(&stream, &vslab),
            cu_upload_f32(&stream, &ksc),
            cu_upload_f32(&stream, &vsc),
            ck::CudaDeviceBuffer::alloc(&stream, n_new * n_heads * head_dim * 4),
        ) {
            let pre_cases: [(u32, f32); 3] = [(0, 0.0), (4, 0.0), (0, 50.0)];
            let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
            let mut err: Option<String> = None;
            for (window, softcap) in pre_cases {
                let mut cpu_pre = vec![0f32; n_new * n_heads * head_dim];
                k::gqa_attention_flash_prefill_capped_windowed(
                    &qp,
                    &kdq,
                    &vdq,
                    &mut cpu_pre,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    kv_base,
                    n_new,
                    window as usize,
                    softcap,
                );
                // SAFETY: as the decode arm, q/out sized for n_new queries.
                let res = unsafe {
                    ck::flash_attn_prefill_tq(
                        &stream,
                        qb.as_ptr() as *const f32,
                        kb.as_ptr(),
                        vb.as_ptr(),
                        ksb.as_ptr() as *const f32,
                        vsb.as_ptr() as *const f32,
                        bits as u32,
                        ob.as_mut_ptr() as *mut f32,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_base,
                        n_new,
                        window as i32,
                        softcap,
                    )
                };
                if let Err(e) = res {
                    err = Some(format!("{e}"));
                    break;
                }
                let (cos, max_rel) =
                    compare(&cu_download_f32(&ob, n_new * n_heads * head_dim), &cpu_pre);
                worst_cos = worst_cos.min(cos);
                worst_rel = worst_rel.max(max_rel);
            }
            match err {
                Some(e) => {
                    cu_emit("attn:prefill_tq", "KERNEL_ERR", &format!("{e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
                None => {
                    let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.05 {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        "attn:prefill_tq",
                        key,
                        &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa4+cap50)"),
                    );
                }
            }
        }
    }

    // ---- Greedy argmax ----
    {
        let vocab = 4096usize;
        let mut logits = gen_x(vocab, 81);
        logits[1234] = 12.5; // unique max
        let cpu_idx = 1234i32;
        if let (Some(lb), Some(mut ob)) = (
            cu_upload_f32(&stream, &logits),
            ck::CudaDeviceBuffer::alloc(&stream, 4),
        ) {
            // SAFETY: logits [vocab] f32, out_idx [1] i32 device buffers.
            let res = unsafe {
                ck::argmax_f32(
                    &stream,
                    lb.as_ptr() as *const f32,
                    vocab,
                    ob.as_mut_ptr() as *mut std::os::raw::c_int,
                )
            };
            match res {
                Ok(()) => {
                    let mut idx = [0i32; 1];
                    let ib: &mut [u8] =
                        unsafe { std::slice::from_raw_parts_mut(idx.as_mut_ptr() as *mut u8, 4) };
                    let _ = ob.copy_to_host(ib);
                    let ok = idx[0] == cpu_idx;
                    let key: &'static str = if ok { "OK" } else { "MISCOMPUTE" };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        "argmax:f32",
                        key,
                        &format!("gpu_idx={} cpu_idx={cpu_idx}", idx[0]),
                    );
                }
                Err(e) => {
                    cu_emit("argmax:f32", "KERNEL_ERR", &format!("{e}"));
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
            }
        }
    }

    // ---- Qwen3 per-head q/k RMSNorm (device, #2 activation residency) ----
    // In-place RMSNorm of each head's head_dim slice with a shared weight;
    // graded vs the CPU `rmsnorm_f32_row` per head (parallel reduce → not
    // bit-exact, cos/max_rel gated).
    {
        let name = "attn:qk_head_norm";
        const NH: usize = 4; // heads
        const HD: usize = 128; // head_dim
        let x = gen_x(NH * HD, 0x9E3F);
        let w = gen_x(HD, 0x0000_517A);
        let eps = 1e-6f32;
        let mut cpu = x.clone();
        let mut tmp = vec![0f32; HD];
        for h in 0..NH {
            k::rmsnorm_f32_row(&x[h * HD..(h + 1) * HD], &w, &mut tmp, eps);
            cpu[h * HD..(h + 1) * HD].copy_from_slice(&tmp);
        }
        match (cu_upload_f32(&stream, &x), cu_upload_f32(&stream, &w)) {
            (Some(mut buf), Some(wb)) => {
                // SAFETY: buf (NH*HD f32) + wb (HD f32) are live device buffers
                // on `stream`; qk_head_norm writes `buf` in place + synchronizes.
                let ok = unsafe {
                    ck::qk_head_norm_f32(
                        &stream,
                        buf.as_mut_ptr() as *mut f32,
                        wb.as_ptr() as *const f32,
                        NH,
                        HD,
                        eps,
                    )
                }
                .is_ok()
                    && ck::consume_error_count() == 0;
                if ok {
                    cu_grade(
                        name,
                        &cu_download_f32(&buf, NH * HD),
                        &cpu,
                        0.999,
                        0.02,
                        &mut counts,
                    );
                } else {
                    cu_emit(name, "KERNEL_ERR", "kernel-failed");
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
            }
            _ => {
                cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
        }
    }

    // ---- Grouped routed-expert FFN (MoE tiered-expert decode fast path) ----
    // Builds NP experts of gate/up/down for each warp-cooperative quant, runs the
    // whole top-k FFN on-device in one pass, and grades vs a CPU reference over
    // the IDENTICAL packed weights (per-expert matvec → silu_mul → down matvec →
    // weighted sum). Not bit-exact — the GPU accumulates the weighted sum via
    // atomicAdd (FMA reassociation only) — so cos/max_rel gated. The probe name
    // MUST match `accel::moe_ffn_grouped_verdict_name` so the dispatch gate reads
    // the right verdict.
    for (name, dtype, kind) in [
        ("moe:ffn_grouped_q4k", "q4_k", ck::CudaPackedKind::Q4_K),
        ("moe:ffn_grouped_q8_0", "q8_0", ck::CudaPackedKind::Q8_0),
        ("moe:ffn_grouped_q6_k", "q6_k", ck::CudaPackedKind::Q6_K),
    ] {
        const D: usize = 512; // d_model == d_ff; divisible by both 256 and 32
        const NP: usize = 4; // routed experts
        let layout = LAYOUTS.iter().find(|l| l.name == dtype).expect("layout");
        let cpu_mv = cpu_matvec_for(dtype);
        let x = gen_x(D, 0x00A1_1CE5);
        let weights: [f32; NP] = [0.9, 0.05, 0.03, 0.02];
        let mut wg: Vec<Vec<u8>> = Vec::with_capacity(NP);
        let mut wu: Vec<Vec<u8>> = Vec::with_capacity(NP);
        let mut wd: Vec<Vec<u8>> = Vec::with_capacity(NP);
        for e in 0..NP as u32 {
            wg.push(gen_quant_bytes(layout, D, D, 0x6A7E ^ (e * 101)));
            wu.push(gen_quant_bytes(layout, D, D, 0x0D97 ^ (e * 131)));
            wd.push(gen_quant_bytes(layout, D, D, 0xD074 ^ (e * 151)));
        }
        // CPU reference: Σ_e w_e · (Wdown_e · silu(Wgate_e·x) ⊙ (Wup_e·x)).
        let mut cpu = vec![0f32; D];
        let (mut g, mut u, mut ff, mut dn) =
            (vec![0f32; D], vec![0f32; D], vec![0f32; D], vec![0f32; D]);
        for e in 0..NP {
            cpu_mv(&wg[e], &x, &mut g, D, D);
            cpu_mv(&wu[e], &x, &mut u, D, D);
            k::silu_mul_f32(&g, &u, &mut ff);
            cpu_mv(&wd[e], &ff, &mut dn, D, D);
            for j in 0..D {
                cpu[j] += weights[e] * dn[j];
            }
        }
        // GPU: per-expert device-resident weights + the grouped entry on a fresh
        // cache. (All device-0 streams share the runtime primary context, so
        // these plain-device pointers are valid in the cache's stream — the real
        // path uses managed memory, which is cross-context either way.)
        let mut keep = Vec::with_capacity(3 * NP);
        let mut gp: Vec<*const core::ffi::c_void> = Vec::with_capacity(NP);
        let mut upp: Vec<*const core::ffi::c_void> = Vec::with_capacity(NP);
        let mut dp: Vec<*const core::ffi::c_void> = Vec::with_capacity(NP);
        let mut alloc_ok = true;
        for e in 0..NP {
            match (
                ck::CudaDeviceBuffer::from_host(&stream, &wg[e]),
                ck::CudaDeviceBuffer::from_host(&stream, &wu[e]),
                ck::CudaDeviceBuffer::from_host(&stream, &wd[e]),
            ) {
                (Some(a), Some(b), Some(c)) => {
                    gp.push(a.as_ptr());
                    upp.push(b.as_ptr());
                    dp.push(c.as_ptr());
                    keep.push(a);
                    keep.push(b);
                    keep.push(c);
                }
                _ => {
                    alloc_ok = false;
                    break;
                }
            }
        }
        if !alloc_ok {
            cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
        } else if let Some(mut cache) = ck::CudaMatvecCache::new(0, 1 << 20) {
            let mut out_gpu = vec![0f32; D];
            let wv = weights.to_vec();
            // SAFETY: every ptr is a live device buffer of `kind` held in `keep`
            // on device 0, valid for the call; dims are kind-aligned.
            let ok = unsafe {
                cache.moe_ffn_grouped_dev_resident(
                    kind,
                    &x,
                    &gp,
                    &upp,
                    &dp,
                    &wv,
                    &mut out_gpu,
                    D,
                    D,
                )
            };
            if ok {
                cu_grade(name, &out_gpu, &cpu, 0.999, 0.02, &mut counts);
            } else {
                cu_emit(name, "KERNEL_ERR", "grouped-ffn-returned-false");
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
        } else {
            cu_emit(name, "KERNEL_ERR", "cache-create-failed");
            *counts.entry("KERNEL_ERR").or_default() += 1;
        }
        drop(keep);
    }

    // ---- Feature 1b: CUDA-graph device-resident attention block ----
    // Drive `CudaMatvecCache::decode_attn_block_f32_graph` (the whole attention
    // block captured into a cudaGraph + replayed) vs a CPU reference computing the
    // IDENTICAL op sequence on identical inputs. Validates the CHAINING + the
    // capture/replay + the async D2D KV-mirror scatter (not just the individual
    // kernels, which are covered above). Q4_K weights, a small realistic shape, a
    // short pre-seeded F32 KV history so the flash spans multiple positions. The
    // CUDA block's mirror is full F32 (no f16 rounding), so the only non-exactness
    // is the device parallel reduce in rmsnorm/flash — gated like the f32 flash
    // probe (cos > 0.995, max_rel < 0.10). Name MUST equal the dispatch verdict
    // `attn:dev_resident_block_cuda_graph` so a later validate-kernels run reads it.
    {
        let name = "attn:dev_resident_block_cuda_graph";
        const HEAD_DIM: usize = 128;
        const N_HEADS: usize = 8;
        const N_KV: usize = 2;
        const D_MODEL: usize = 1024;
        const MAX_CTX: usize = 64;
        const POS: usize = 5; // 5 seeded history rows + this token => kv_len = 6
        const EPS: f32 = 1e-5;
        const THETA: f32 = 10000.0;
        let d_q = N_HEADS * HEAD_DIM;
        let d_kv = N_KV * HEAD_DIM;
        let half = HEAD_DIM / 2;
        let kv_len = POS + 1;

        let layout = LAYOUTS
            .iter()
            .find(|l| l.name == "q4_k")
            .expect("q4_k layout");
        let cpu_mv = cpu_matvec_for("q4_k");
        let wq = gen_quant_bytes(layout, d_q, D_MODEL, 0x1111);
        let wk = gen_quant_bytes(layout, d_kv, D_MODEL, 0x2222);
        let wv = gen_quant_bytes(layout, d_kv, D_MODEL, 0x3333);
        let wo = gen_quant_bytes(layout, D_MODEL, d_q, 0x4444);

        let mut rng = XorShift(0xC0DEC0DE);
        let hidden0: Vec<f32> = (0..D_MODEL).map(|_| rng.f32_pm(0.6)).collect();
        let attn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
        let ffn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
        let inv_freq: Vec<f32> = (0..half)
            .map(|j| 1.0f32 / THETA.powf(2.0 * j as f32 / HEAD_DIM as f32))
            .collect();
        // F32 KV history rows [0, POS) per kv-head (head-major) — NO f16 rounding
        // (the CUDA mirror is f32, unlike the SYCL f16 mirror).
        let hist_elems = N_KV * MAX_CTX * HEAD_DIM;
        let mut kcache = vec![0f32; hist_elems];
        let mut vcache = vec![0f32; hist_elems];
        for h in 0..N_KV {
            for t in 0..POS {
                for dd in 0..HEAD_DIM {
                    let idx = (h * MAX_CTX + t) * HEAD_DIM + dd;
                    kcache[idx] = rng.f32_pm(0.6);
                    vcache[idx] = rng.f32_pm(0.6);
                }
            }
        }

        // ---- CPU reference (identical op sequence) ----
        let rope = |qk: &mut [f32], nh: usize| {
            for hh in 0..nh {
                let base = hh * HEAD_DIM;
                for j in 0..half {
                    let angle = POS as f32 * inv_freq[j];
                    let (s, c) = angle.sin_cos();
                    let x0 = qk[base + j];
                    let x1 = qk[base + j + half];
                    qk[base + j] = x0 * c - x1 * s;
                    qk[base + j + half] = x0 * s + x1 * c;
                }
            }
        };
        let mut hnorm = vec![0f32; D_MODEL];
        k::rmsnorm_f32_row(&hidden0, &attn_norm, &mut hnorm, EPS);
        let mut q_ref = vec![0f32; d_q];
        let mut k_ref = vec![0f32; d_kv];
        let mut v_ref = vec![0f32; d_kv];
        cpu_mv(&wq, &hnorm, &mut q_ref, d_q, D_MODEL);
        cpu_mv(&wk, &hnorm, &mut k_ref, d_kv, D_MODEL);
        cpu_mv(&wv, &hnorm, &mut v_ref, d_kv, D_MODEL);
        // The 4th case's q / k / v biases (Qwen2-style), added before RoPE.
        let bias_of = |n: usize, m: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * m % 101) as f32 - 50.0) * 0.01)
                .collect()
        };
        let (bq, bk, bv) = (bias_of(d_q, 37), bias_of(d_kv, 53), bias_of(d_kv, 29));
        let add =
            |r: &[f32], b: &[f32]| -> Vec<f32> { r.iter().zip(b).map(|(x, y)| x + y).collect() };
        let (mut qb_ref, mut kb_ref, vb_ref) =
            (add(&q_ref, &bq), add(&k_ref, &bk), add(&v_ref, &bv));
        rope(&mut q_ref, N_HEADS);
        rope(&mut k_ref, N_KV);
        rope(&mut qb_ref, N_HEADS);
        rope(&mut kb_ref, N_KV);
        // Reference KV cache: the f32 history + the new post-RoPE K / plain V at
        // POS, exactly what the device mirror holds after the scatter.
        let mut ref_k = kcache.clone();
        let mut ref_v = vcache.clone();
        let mut ref_kb = kcache.clone();
        let mut ref_vb = vcache.clone();
        for h in 0..N_KV {
            for dd in 0..HEAD_DIM {
                let idx = (h * MAX_CTX + POS) * HEAD_DIM + dd;
                ref_k[idx] = k_ref[h * HEAD_DIM + dd];
                ref_v[idx] = v_ref[h * HEAD_DIM + dd];
                ref_kb[idx] = kb_ref[h * HEAD_DIM + dd];
                ref_vb[idx] = vb_ref[h * HEAD_DIM + dd];
            }
        }
        // Three cases drive the ONE `attn:dev_resident_block_cuda_graph` verdict
        // (q_ref/k_ref/v_ref/ref_k/ref_v above are case-independent; only the
        // attention + downstream + device run depend on the uniforms):
        //   (0, 0.0)           passthrough — must stay bit-identical.
        //   (GRAPH_DEV_WINDOW, 0.0) SWA — kv_len=6 here, so a small window=3 trims.
        //   (0, 50.0)          Gemma2 attention-logit softcap (the real value).
        // The CPU reference applies the same via `gqa_attention_one_step_capped_
        // windowed`; `hidden` is graded as a DELTA (so the shared input residual
        // can't mask a window/cap miscompute) + `hnorm2` raw. WRITE-BLIND here (no
        // NVIDIA GPU) — validated on-device later via `--cuda-parity`.
        //   (0, 0.0, biased)   q / k / v biases (Qwen1.5 / 2 / 2.5) added in the block.
        const GRAPH_DEV_WINDOW: usize = 3;
        let cases: [(u32, f32, bool); 4] = [
            (0, 0.0, false),
            (GRAPH_DEV_WINDOW as u32, 0.0, false),
            (0, 50.0, false),
            (0, 0.0, true),
        ];
        match ck::CudaMatvecCache::new(0, 16 << 20) {
            None => {
                cu_emit(name, "KERNEL_ERR", "cache-create-failed");
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Some(mut cache) => {
                // numpy-allclose accumulators across the 3 cases: worst cos, the
                // AND of per-case within-tolerance, and the worst abs / tol-used
                // for the detail string (see `allclose_grade`).
                let mut worst_cos = 1.0f64;
                let mut worst_abs = 0.0f64;
                let mut worst_tol_frac = 0.0f64;
                let mut all_within = true;
                // None = all ran OK; Some(reason) = a SKIP condition broke the loop.
                let mut skip: Option<&'static str> = None;
                for (window, softcap, biased) in cases {
                    // CPU reference attention + o-proj + residual + post-norm.
                    let (q_c, rk_c, rv_c) = if biased {
                        (&qb_ref, &ref_kb, &ref_vb)
                    } else {
                        (&q_ref, &ref_k, &ref_v)
                    };
                    let mut attn_ref = vec![0f32; d_q];
                    k::gqa_attention_one_step_capped_windowed(
                        q_c,
                        rk_c,
                        rv_c,
                        &mut attn_ref,
                        N_HEADS,
                        N_KV,
                        HEAD_DIM,
                        MAX_CTX,
                        kv_len,
                        window as usize,
                        softcap,
                    );
                    let mut o_ref = vec![0f32; D_MODEL];
                    cpu_mv(&wo, &attn_ref, &mut o_ref, D_MODEL, d_q);
                    let mut hidden_ref = hidden0.clone();
                    for i in 0..D_MODEL {
                        hidden_ref[i] += o_ref[i];
                    }
                    let mut hnorm2_ref = vec![0f32; D_MODEL];
                    k::rmsnorm_f32_row(&hidden_ref, &ffn_norm, &mut hnorm2_ref, EPS);
                    if !hidden_ref
                        .iter()
                        .chain(hnorm2_ref.iter())
                        .all(|v| v.is_finite())
                    {
                        skip = Some("cpu-reference-nonfinite");
                        break;
                    }
                    let mut hidden_dev = hidden0.clone();
                    let mut hnorm2_dev = vec![0f32; D_MODEL];
                    let mut k_row = vec![0f32; d_kv];
                    let mut v_row = vec![0f32; d_kv];
                    // SAFETY: host buffers are sized to the dims; weight slices live for
                    // the call; the cache owns the stream + mirror. n_layers = 1, layer 0.
                    // Re-seeding the mirror each case resets its valid_len to POS so the
                    // POS-write + flash re-run independently. window/softcap = this case.
                    let ok = unsafe {
                        cache.seed_attn_mirror_f32(
                            0,
                            ck::HostKvRef::F32(&kcache),
                            ck::HostKvRef::F32(&vcache),
                            POS,
                            N_KV,
                            HEAD_DIM,
                            MAX_CTX,
                            1,
                        ) && cache.decode_attn_block_f32_graph(
                            (ck::CudaPackedKind::Q4_K, wq.as_ptr() as usize, &wq),
                            (ck::CudaPackedKind::Q4_K, wk.as_ptr() as usize, &wk),
                            (ck::CudaPackedKind::Q4_K, wv.as_ptr() as usize, &wv),
                            (ck::CudaPackedKind::Q4_K, wo.as_ptr() as usize, &wo),
                            &attn_norm,
                            &ffn_norm,
                            None,
                            None,
                            if biased {
                                Some((&bq[..], &bk[..], &bv[..]))
                            } else {
                                None
                            },
                            &inv_freq,
                            &mut hidden_dev,
                            &mut hnorm2_dev,
                            &mut k_row,
                            &mut v_row,
                            N_HEADS,
                            N_KV,
                            HEAD_DIM,
                            D_MODEL,
                            POS,
                            MAX_CTX,
                            1,
                            0,
                            EPS,
                            window as i32,
                            softcap,
                            None,
                            true,
                            true,
                        )
                    };
                    if !ok {
                        skip = Some("graph-block-declined");
                        break;
                    }
                    // Grade the residual hidden DELTA + the post-attn norm jointly.
                    let mut gpu: Vec<f32> = hidden_dev
                        .iter()
                        .zip(&hidden0)
                        .map(|(h, h0)| h - h0)
                        .collect();
                    gpu.extend_from_slice(&hnorm2_dev);
                    let mut cpu: Vec<f32> = hidden_ref
                        .iter()
                        .zip(&hidden0)
                        .map(|(h, h0)| h - h0)
                        .collect();
                    cpu.extend_from_slice(&hnorm2_ref);
                    // numpy-allclose grade (near-zero elements ⇒ bare max_rel
                    // false-positives). Keep the cos bar + rel_tol=0.10; add the
                    // 5e-3 absolute floor.
                    let (cos, within, wabs, wfrac) =
                        allclose_grade(&gpu, &cpu, GRAPH_ALLCLOSE_ABS_TOL, 0.10);
                    worst_cos = worst_cos.min(cos);
                    worst_abs = worst_abs.max(wabs);
                    worst_tol_frac = worst_tol_frac.max(wfrac);
                    all_within &= within;
                }
                match skip {
                    Some(reason) => {
                        cu_emit(name, "SKIP", reason);
                        *counts.entry("SKIP").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if worst_cos > 0.995 && all_within {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            name,
                            key,
                            &format!(
                                "cos={worst_cos:.6} worst_abs={worst_abs:.5} \
                                 tol_used={worst_tol_frac:.3} (pass+swa{GRAPH_DEV_WINDOW}+cap50)"
                            ),
                        );
                    }
                }
            }
        }
    }

    // ---- P7: WHOLE-LAYER CUDA-graph capture (attention + dense SwiGLU FFN) ----
    // The attention-only graph is validated above; this drives the `dense_ffn =
    // Some(..)` arm of `decode_attn_block_f32_graph` so the ENTIRE decode layer —
    // attention block AND the SwiGLU FFN (gate/up → silu_mul → down → residual) —
    // is captured into ONE cudaGraph and replayed, graded vs a CPU reference that
    // computes the identical attention+FFN chain. This is the only coverage of
    // the FFN-INSIDE-the-graph path. Verdict name = the correctness anchor
    // `layer:dev_resident_cuda_graph`. WRITE-BLIND (no NVIDIA GPU here) —
    // validated on-device via `--cuda-parity`. Looser bar than the attention-only
    // probe (cos>0.99, rel<0.15) because the FFN adds three more device matvecs +
    // a silu_mul reduce on top of the attention chain.
    {
        let name = rustllama_tuner::VERDICT_LAYER_DEV_RESIDENT_CUDA_GRAPH;
        const HEAD_DIM: usize = 128;
        const N_HEADS: usize = 8;
        const N_KV: usize = 2;
        const D_MODEL: usize = 1024;
        const D_FF: usize = 256; // Q4_K `down` has k=D_FF → must be a multiple of 256
        const MAX_CTX: usize = 64;
        const POS: usize = 5;
        const EPS: f32 = 1e-5;
        const THETA: f32 = 10000.0;
        let d_q = N_HEADS * HEAD_DIM;
        let d_kv = N_KV * HEAD_DIM;
        let half = HEAD_DIM / 2;
        let kv_len = POS + 1;

        let layout = LAYOUTS
            .iter()
            .find(|l| l.name == "q4_k")
            .expect("q4_k layout");
        let cpu_mv = cpu_matvec_for("q4_k");
        let wq = gen_quant_bytes(layout, d_q, D_MODEL, 0x1A1A);
        let wk = gen_quant_bytes(layout, d_kv, D_MODEL, 0x2B2B);
        let wv = gen_quant_bytes(layout, d_kv, D_MODEL, 0x3C3C);
        let wo = gen_quant_bytes(layout, D_MODEL, d_q, 0x4D4D);
        // Dense FFN weights: gate/up [D_FF × D_MODEL], down [D_MODEL × D_FF].
        let wg = gen_quant_bytes(layout, D_FF, D_MODEL, 0x5E5E);
        let wu = gen_quant_bytes(layout, D_FF, D_MODEL, 0x6F6F);
        let wd = gen_quant_bytes(layout, D_MODEL, D_FF, 0x7070);

        let mut rng = XorShift(0x5EED_1B0B);
        let hidden0: Vec<f32> = (0..D_MODEL).map(|_| rng.f32_pm(0.6)).collect();
        let attn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
        let ffn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
        let inv_freq: Vec<f32> = (0..half)
            .map(|j| 1.0f32 / THETA.powf(2.0 * j as f32 / HEAD_DIM as f32))
            .collect();
        let hist_elems = N_KV * MAX_CTX * HEAD_DIM;
        let mut kcache = vec![0f32; hist_elems];
        let mut vcache = vec![0f32; hist_elems];
        for h in 0..N_KV {
            for t in 0..POS {
                for dd in 0..HEAD_DIM {
                    let idx = (h * MAX_CTX + t) * HEAD_DIM + dd;
                    kcache[idx] = rng.f32_pm(0.6);
                    vcache[idx] = rng.f32_pm(0.6);
                }
            }
        }

        // ---- CPU reference: attention block + SwiGLU FFN + residual ----
        let rope = |qk: &mut [f32], nh: usize| {
            for hh in 0..nh {
                let base = hh * HEAD_DIM;
                for j in 0..half {
                    let angle = POS as f32 * inv_freq[j];
                    let (s, c) = angle.sin_cos();
                    let x0 = qk[base + j];
                    let x1 = qk[base + j + half];
                    qk[base + j] = x0 * c - x1 * s;
                    qk[base + j + half] = x0 * s + x1 * c;
                }
            }
        };
        let mut hnorm = vec![0f32; D_MODEL];
        k::rmsnorm_f32_row(&hidden0, &attn_norm, &mut hnorm, EPS);
        let mut q_ref = vec![0f32; d_q];
        let mut k_ref = vec![0f32; d_kv];
        let mut v_ref = vec![0f32; d_kv];
        cpu_mv(&wq, &hnorm, &mut q_ref, d_q, D_MODEL);
        cpu_mv(&wk, &hnorm, &mut k_ref, d_kv, D_MODEL);
        cpu_mv(&wv, &hnorm, &mut v_ref, d_kv, D_MODEL);
        rope(&mut q_ref, N_HEADS);
        rope(&mut k_ref, N_KV);
        let mut ref_k = kcache.clone();
        let mut ref_v = vcache.clone();
        for h in 0..N_KV {
            for dd in 0..HEAD_DIM {
                let idx = (h * MAX_CTX + POS) * HEAD_DIM + dd;
                ref_k[idx] = k_ref[h * HEAD_DIM + dd];
                ref_v[idx] = v_ref[h * HEAD_DIM + dd];
            }
        }
        let mut attn_ref = vec![0f32; d_q];
        k::gqa_attention_one_step_capped_windowed(
            &q_ref,
            &ref_k,
            &ref_v,
            &mut attn_ref,
            N_HEADS,
            N_KV,
            HEAD_DIM,
            MAX_CTX,
            kv_len,
            0,
            0.0,
        );
        let mut o_ref = vec![0f32; D_MODEL];
        cpu_mv(&wo, &attn_ref, &mut o_ref, D_MODEL, d_q);
        let mut hidden1 = hidden0.clone();
        for i in 0..D_MODEL {
            hidden1[i] += o_ref[i];
        }
        let mut hnorm2_ref = vec![0f32; D_MODEL];
        k::rmsnorm_f32_row(&hidden1, &ffn_norm, &mut hnorm2_ref, EPS);
        // SwiGLU FFN from the post-attn norm, then residual add.
        let mut gate_ref = vec![0f32; D_FF];
        let mut up_ref = vec![0f32; D_FF];
        cpu_mv(&wg, &hnorm2_ref, &mut gate_ref, D_FF, D_MODEL);
        cpu_mv(&wu, &hnorm2_ref, &mut up_ref, D_FF, D_MODEL);
        let mut act_ref = vec![0f32; D_FF];
        k::silu_mul_f32(&gate_ref, &up_ref, &mut act_ref);
        let mut ffn_out_ref = vec![0f32; D_MODEL];
        cpu_mv(&wd, &act_ref, &mut ffn_out_ref, D_MODEL, D_FF);
        let mut hidden_final = hidden1.clone();
        for i in 0..D_MODEL {
            hidden_final[i] += ffn_out_ref[i];
        }

        match ck::CudaMatvecCache::new(0, 16 << 20) {
            None => {
                cu_emit(name, "KERNEL_ERR", "cache-create-failed");
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Some(mut cache) => {
                let mut hidden_dev = hidden0.clone();
                let mut hnorm2_dev = vec![0f32; D_MODEL];
                let mut k_row = vec![0f32; d_kv];
                let mut v_row = vec![0f32; d_kv];
                // SAFETY: host buffers sized to dims; weight slices live for the
                // call; cache owns the stream + mirror. n_layers=1, layer 0,
                // passthrough window/softcap, dense FFN captured in the graph.
                let ok = unsafe {
                    cache.seed_attn_mirror_f32(
                        0,
                        ck::HostKvRef::F32(&kcache),
                        ck::HostKvRef::F32(&vcache),
                        POS,
                        N_KV,
                        HEAD_DIM,
                        MAX_CTX,
                        1,
                    ) && cache.decode_attn_block_f32_graph(
                        (ck::CudaPackedKind::Q4_K, wq.as_ptr() as usize, &wq),
                        (ck::CudaPackedKind::Q4_K, wk.as_ptr() as usize, &wk),
                        (ck::CudaPackedKind::Q4_K, wv.as_ptr() as usize, &wv),
                        (ck::CudaPackedKind::Q4_K, wo.as_ptr() as usize, &wo),
                        &attn_norm,
                        &ffn_norm,
                        None,
                        None,
                        None,
                        &inv_freq,
                        &mut hidden_dev,
                        &mut hnorm2_dev,
                        &mut k_row,
                        &mut v_row,
                        N_HEADS,
                        N_KV,
                        HEAD_DIM,
                        D_MODEL,
                        POS,
                        MAX_CTX,
                        1,
                        0,
                        EPS,
                        0,
                        0.0,
                        Some((
                            (
                                ck::CudaPackedKind::Q4_K,
                                wg.as_ptr() as usize,
                                wg.as_slice(),
                            ),
                            (
                                ck::CudaPackedKind::Q4_K,
                                wu.as_ptr() as usize,
                                wu.as_slice(),
                            ),
                            (
                                ck::CudaPackedKind::Q4_K,
                                wd.as_ptr() as usize,
                                wd.as_slice(),
                            ),
                            D_FF,
                        )),
                        true,
                        true,
                    )
                };
                if !ok {
                    cu_emit(name, "SKIP", "whole-layer-graph-declined");
                    *counts.entry("SKIP").or_default() += 1;
                } else {
                    // Grade the residual hidden DELTA (so the shared input can't
                    // mask an FFN miscompute). The delta already covers the WHOLE
                    // layer — o-projection (attention) AND the SwiGLU ffn_out both
                    // land in `hidden`, and a wrong post-attn norm would corrupt
                    // ffn_out → the delta. So the delta is complete coverage here.
                    //
                    // HARNESS FIX: the post-attn norm `h_norm2` is graded ONLY when
                    // the FFN ran on the HOST. With the FFN fused in-graph (this
                    // probe always passes `dense_ffn = Some`), the device chain
                    // CONSUMES h_norm2 on-device and never downloads it (see
                    // `decode_attn_block_f32_graph_impl`: the `if dense_ffn.is_none()`
                    // D2H), so `hnorm2_dev` stays at its initial zeros. Appending it
                    // graded a buffer the path deliberately leaves unwritten →
                    // `fail@norm[..] gpu=0.0000` — a HARNESS artifact, not a capture
                    // bug (the real output, the delta, matched: cos≈1.0 because the
                    // delta dominates magnitude). Grade h_norm2 only when it's real.
                    let ffn_fused = true; // this probe captures the FFN in-graph
                    let mut gpu: Vec<f32> = hidden_dev
                        .iter()
                        .zip(&hidden0)
                        .map(|(h, h0)| h - h0)
                        .collect();
                    let mut cpu: Vec<f32> = hidden_final
                        .iter()
                        .zip(&hidden0)
                        .map(|(h, h0)| h - h0)
                        .collect();
                    if !ffn_fused {
                        gpu.extend_from_slice(&hnorm2_dev);
                        cpu.extend_from_slice(&hnorm2_ref);
                    }
                    // numpy-allclose grade: a whole-layer output has near-zero
                    // elements, so bare `max_rel` false-positives (cos=1.0 but
                    // one ref≈0 element reads rel≈0.999). Keep the cos bar +
                    // rel_tol=0.15; add the 5e-3 absolute floor.
                    const GRAPH_REL_TOL: f64 = 0.15;
                    let (cos, within, worst_abs, tol_frac) =
                        allclose_grade(&gpu, &cpu, GRAPH_ALLCLOSE_ABS_TOL, GRAPH_REL_TOL);
                    let key: &'static str = if cos > 0.99 && within {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    // Pinpoint the element that actually TRIPS the gate (worst
                    // tol-fraction) — NOT necessarily the global-worst-abs element,
                    // which may be a large-but-in-tolerance value. Its ref magnitude
                    // + which half it sits in (residual delta [0,D_MODEL) vs post-
                    // attn norm) disambiguates the MISCOMPUTE: a near-zero ref over
                    // the 5e-3 floor ⇒ too-tight tolerance (loosen the floor); a
                    // mid/large ref off by a real margin ⇒ a genuine FFN-in-graph
                    // miscompute (graph-capture bug). Cheap, so always reported.
                    let mut wi = 0usize;
                    let mut wfrac = 0f64;
                    for i in 0..gpu.len() {
                        let allowed =
                            GRAPH_ALLCLOSE_ABS_TOL + GRAPH_REL_TOL * (cpu[i] as f64).abs();
                        let frac = (gpu[i] as f64 - cpu[i] as f64).abs() / allowed;
                        if frac > wfrac {
                            wfrac = frac;
                            wi = i;
                        }
                    }
                    let part = if wi < D_MODEL { "delta" } else { "norm" };
                    let w_allowed = GRAPH_ALLCLOSE_ABS_TOL + GRAPH_REL_TOL * (cpu[wi] as f64).abs();
                    let w_abs = (gpu[wi] as f64 - cpu[wi] as f64).abs();
                    cu_emit(
                        name,
                        key,
                        &format!(
                            "cos={cos:.6} worst_abs={worst_abs:.5} tol_used={tol_frac:.3} (attn+ffn) \
                             fail@{part}[{wi}] ref={:.4} gpu={:.4} abs={w_abs:.4} allowed={w_allowed:.4}",
                            cpu[wi], gpu[wi]
                        ),
                    );
                }
            }
        }
    }

    // ---- T2 (B1): WHOLE-DECODE-STEP CUDA-graph capture (ALL dense layers) ----
    // The per-layer graph is validated above; this drives
    // `decode_step_graph_f32`, which captures EVERY dense layer's attention +
    // SwiGLU-FFN chain into ONE cudaGraph replayed with ONE launch + ONE sync for
    // the whole token (vs the per-layer graph's one launch + sync PER layer). The
    // captured kernels are IDENTICAL to the per-layer graph, so this grades
    // correctness against a CPU reference that stacks the SAME attn+FFN chain over
    // N synthetic dense layers — a layer-indexing / residual-threading bug in the
    // step driver surfaces as a MISCOMPUTE. Verdict = the gate's anchor
    // `step:dev_resident_cuda_graph` (read by `accel::dev_step_cuda_graph_enabled`,
    // which is otherwise dead: nothing wrote this key, so the whole-step graph
    // could only be forced on by `RUSTLLAMA_DEV_STEP_GRAPH=1`). Emitting OK here
    // auto-enables it on the next load (first-load self-heal re-runs
    // `--validate-kernels` on a build change).
    //
    // PERF: the step graph runs the SAME kernels as the already-perf-gated
    // per-layer graph with STRICTLY FEWER launches/syncs (1 vs N), so it is
    // structurally never slower — correctness-gating is sufficient. (A measured
    // perf A/B — a `tune --dev-attn` step arm — would be a future hardening; the
    // gate reads one verdict today.) WRITE-BLIND (no NVIDIA GPU here) — validated
    // on-device via `--cuda-parity`.
    {
        let name = rustllama_tuner::VERDICT_STEP_DEV_RESIDENT_CUDA_GRAPH;
        const HEAD_DIM: usize = 128;
        const N_HEADS: usize = 8;
        const N_KV: usize = 2;
        const D_MODEL: usize = 1024;
        const D_FF: usize = 256; // Q4_K `down` has k=D_FF → multiple of 256
        const MAX_CTX: usize = 64;
        const POS: usize = 5;
        const EPS: f32 = 1e-5;
        const THETA: f32 = 10000.0;
        const N_LAYERS: usize = 6; // >1 so cross-layer residual threading is exercised
        let d_q = N_HEADS * HEAD_DIM;
        let d_kv = N_KV * HEAD_DIM;
        let half = HEAD_DIM / 2;
        let kv_len = POS + 1;

        let layout = LAYOUTS
            .iter()
            .find(|l| l.name == "q4_k")
            .expect("q4_k layout");
        let cpu_mv = cpu_matvec_for("q4_k");
        let inv_freq: Vec<f32> = (0..half)
            .map(|j| 1.0f32 / THETA.powf(2.0 * j as f32 / HEAD_DIM as f32))
            .collect();

        // Per-layer DISTINCT weights + norms (so a layer-index mixup surfaces).
        struct Lw {
            wq: Vec<u8>,
            wk: Vec<u8>,
            wv: Vec<u8>,
            wo: Vec<u8>,
            wg: Vec<u8>,
            wu: Vec<u8>,
            wd: Vec<u8>,
            attn_norm: Vec<f32>,
            ffn_norm: Vec<f32>,
        }
        let mut rng = XorShift(0x57E9_1D0B);
        let mut lws: Vec<Lw> = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let s = (l as u32).wrapping_mul(0x9E37_79B1).wrapping_add(1);
            lws.push(Lw {
                wq: gen_quant_bytes(layout, d_q, D_MODEL, 0x1A1A ^ s),
                wk: gen_quant_bytes(layout, d_kv, D_MODEL, 0x2B2B ^ s),
                wv: gen_quant_bytes(layout, d_kv, D_MODEL, 0x3C3C ^ s),
                wo: gen_quant_bytes(layout, D_MODEL, d_q, 0x4D4D ^ s),
                wg: gen_quant_bytes(layout, D_FF, D_MODEL, 0x5E5E ^ s),
                wu: gen_quant_bytes(layout, D_FF, D_MODEL, 0x6F6F ^ s),
                wd: gen_quant_bytes(layout, D_MODEL, D_FF, 0x7070 ^ s),
                attn_norm: (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect(),
                ffn_norm: (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect(),
            });
        }

        // Per-layer KV caches: history slots [0,POS) filled (slot POS = this token).
        let hist_elems = N_KV * MAX_CTX * HEAD_DIM;
        let mut kcaches: Vec<Vec<f32>> = (0..N_LAYERS).map(|_| vec![0f32; hist_elems]).collect();
        let mut vcaches: Vec<Vec<f32>> = (0..N_LAYERS).map(|_| vec![0f32; hist_elems]).collect();
        for l in 0..N_LAYERS {
            for h in 0..N_KV {
                for t in 0..POS {
                    for dd in 0..HEAD_DIM {
                        let idx = (h * MAX_CTX + t) * HEAD_DIM + dd;
                        kcaches[l][idx] = rng.f32_pm(0.6);
                        vcaches[l][idx] = rng.f32_pm(0.6);
                    }
                }
            }
        }
        let hidden0: Vec<f32> = (0..D_MODEL).map(|_| rng.f32_pm(0.6)).collect();

        let rope = |qk: &mut [f32], nh: usize| {
            for hh in 0..nh {
                let base = hh * HEAD_DIM;
                for j in 0..half {
                    let angle = POS as f32 * inv_freq[j];
                    let (s, c) = angle.sin_cos();
                    let x0 = qk[base + j];
                    let x1 = qk[base + j + half];
                    qk[base + j] = x0 * c - x1 * s;
                    qk[base + j + half] = x0 * s + x1 * c;
                }
            }
        };

        // ---- CPU reference: stack the N dense layers; hidden threads forward ----
        let mut hidden_cpu = hidden0.clone();
        for (li, lw) in lws.iter().enumerate() {
            let mut hnorm = vec![0f32; D_MODEL];
            k::rmsnorm_f32_row(&hidden_cpu, &lw.attn_norm, &mut hnorm, EPS);
            let mut q_ref = vec![0f32; d_q];
            let mut k_ref = vec![0f32; d_kv];
            let mut v_ref = vec![0f32; d_kv];
            cpu_mv(&lw.wq, &hnorm, &mut q_ref, d_q, D_MODEL);
            cpu_mv(&lw.wk, &hnorm, &mut k_ref, d_kv, D_MODEL);
            cpu_mv(&lw.wv, &hnorm, &mut v_ref, d_kv, D_MODEL);
            rope(&mut q_ref, N_HEADS);
            rope(&mut k_ref, N_KV);
            // Append this token's K/V at [POS] into a scratch copy of the history.
            let mut rk = kcaches[li].clone();
            let mut rv = vcaches[li].clone();
            for h in 0..N_KV {
                for dd in 0..HEAD_DIM {
                    let idx = (h * MAX_CTX + POS) * HEAD_DIM + dd;
                    rk[idx] = k_ref[h * HEAD_DIM + dd];
                    rv[idx] = v_ref[h * HEAD_DIM + dd];
                }
            }
            let mut attn = vec![0f32; d_q];
            k::gqa_attention_one_step_capped_windowed(
                &q_ref, &rk, &rv, &mut attn, N_HEADS, N_KV, HEAD_DIM, MAX_CTX, kv_len, 0, 0.0,
            );
            let mut o = vec![0f32; D_MODEL];
            cpu_mv(&lw.wo, &attn, &mut o, D_MODEL, d_q);
            for i in 0..D_MODEL {
                hidden_cpu[i] += o[i];
            }
            let mut hn2 = vec![0f32; D_MODEL];
            k::rmsnorm_f32_row(&hidden_cpu, &lw.ffn_norm, &mut hn2, EPS);
            let mut g = vec![0f32; D_FF];
            let mut u = vec![0f32; D_FF];
            cpu_mv(&lw.wg, &hn2, &mut g, D_FF, D_MODEL);
            cpu_mv(&lw.wu, &hn2, &mut u, D_FF, D_MODEL);
            let mut act = vec![0f32; D_FF];
            k::silu_mul_f32(&g, &u, &mut act);
            let mut fo = vec![0f32; D_MODEL];
            cpu_mv(&lw.wd, &act, &mut fo, D_MODEL, D_FF);
            for i in 0..D_MODEL {
                hidden_cpu[i] += fo[i];
            }
        }

        match ck::CudaMatvecCache::new(0, 64 << 20) {
            None => {
                cu_emit(name, "KERNEL_ERR", "cache-create-failed");
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Some(mut cache) => {
                let step_layers: Vec<ck::StepLayer> = lws
                    .iter()
                    .map(|lw| ck::StepLayer {
                        wq: (ck::CudaPackedKind::Q4_K, lw.wq.as_ptr() as usize, &lw.wq),
                        wk: (ck::CudaPackedKind::Q4_K, lw.wk.as_ptr() as usize, &lw.wk),
                        wv: (ck::CudaPackedKind::Q4_K, lw.wv.as_ptr() as usize, &lw.wv),
                        wo: (ck::CudaPackedKind::Q4_K, lw.wo.as_ptr() as usize, &lw.wo),
                        dense_ffn: Some((
                            (
                                ck::CudaPackedKind::Q4_K,
                                lw.wg.as_ptr() as usize,
                                lw.wg.as_slice(),
                            ),
                            (
                                ck::CudaPackedKind::Q4_K,
                                lw.wu.as_ptr() as usize,
                                lw.wu.as_slice(),
                            ),
                            (
                                ck::CudaPackedKind::Q4_K,
                                lw.wd.as_ptr() as usize,
                                lw.wd.as_slice(),
                            ),
                            D_FF,
                        )),
                        qkv_bias: None,
                        moe: None,
                        attn_norm: &lw.attn_norm,
                        post_norm: &lw.ffn_norm,
                        q_norm: None,
                        k_norm: None,
                        inv_freq: &inv_freq,
                        window: 0,
                        softcap: 0.0,
                    })
                    .collect();
                let mut hidden_dev = hidden0.clone();
                let mut kc_refs: Vec<ck::HostKv<'_>> = kcaches
                    .iter_mut()
                    .map(|c| ck::HostKv::F32(c.as_mut_slice()))
                    .collect();
                let mut vc_refs: Vec<ck::HostKv<'_>> = vcaches
                    .iter_mut()
                    .map(|c| ck::HostKv::F32(c.as_mut_slice()))
                    .collect();
                // SAFETY: weight + norm slices in `lws` outlive the call; host KV
                // caches sized d_kv*max_ctx; pos < max_ctx.
                let ok = unsafe {
                    cache.decode_step_graph_f32(
                        &step_layers,
                        &mut hidden_dev,
                        &mut kc_refs,
                        &mut vc_refs,
                        N_HEADS,
                        N_KV,
                        HEAD_DIM,
                        D_MODEL,
                        POS,
                        MAX_CTX,
                        EPS,
                    )
                };
                if !ok {
                    cu_emit(name, "SKIP", "step-graph-declined");
                    *counts.entry("SKIP").or_default() += 1;
                } else {
                    // Grade the residual hidden DELTA after the full N-layer stack
                    // (the delta covers every layer's o-proj + ffn_out — the whole
                    // step). Same cos>0.99 / rel<0.15 bar + 5e-3 floor as the
                    // per-layer FFN-in-graph probe.
                    let gpu: Vec<f32> = hidden_dev
                        .iter()
                        .zip(&hidden0)
                        .map(|(h, h0)| h - h0)
                        .collect();
                    let cpu: Vec<f32> = hidden_cpu
                        .iter()
                        .zip(&hidden0)
                        .map(|(h, h0)| h - h0)
                        .collect();
                    const GRAPH_REL_TOL: f64 = 0.15;
                    let (cos, within, worst_abs, tol_frac) =
                        allclose_grade(&gpu, &cpu, GRAPH_ALLCLOSE_ABS_TOL, GRAPH_REL_TOL);
                    let key: &'static str = if cos > 0.99 && within {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    let mut wi = 0usize;
                    let mut wfrac = 0f64;
                    for i in 0..gpu.len() {
                        let allowed =
                            GRAPH_ALLCLOSE_ABS_TOL + GRAPH_REL_TOL * (cpu[i] as f64).abs();
                        let frac = (gpu[i] as f64 - cpu[i] as f64).abs() / allowed;
                        if frac > wfrac {
                            wfrac = frac;
                            wi = i;
                        }
                    }
                    let w_allowed = GRAPH_ALLCLOSE_ABS_TOL + GRAPH_REL_TOL * (cpu[wi] as f64).abs();
                    let w_abs = (gpu[wi] as f64 - cpu[wi] as f64).abs();
                    cu_emit(
                        name,
                        key,
                        &format!(
                            "cos={cos:.6} worst_abs={worst_abs:.5} tol_used={tol_frac:.3} \
                             ({N_LAYERS}L attn+ffn) fail@[{wi}] ref={:.4} gpu={:.4} abs={w_abs:.4} allowed={w_allowed:.4}",
                            cpu[wi], gpu[wi]
                        ),
                    );
                }
            }
        }
    }

    // ---- T-prefill-graph: WHOLE-PREFILL-STEP CUDA-graph capture (ALL layers) ----
    // Drives `prefill_step_graph_f32`, which captures EVERY dense layer's BATCHED
    // (n_new>1) attention+FFN prefill chain into ONE cudaGraph replayed with ONE
    // launch + ONE sync for the whole chunk (vs the eager prefill block's one launch
    // + a SYNCHRONOUS per-layer K/V D2H PER layer). Grades correctness against a CPU
    // reference that stacks the SAME batched chain over N synthetic dense layers with
    // CAUSAL multi-query attention (query i attends [0,i]) — a layer-indexing /
    // residual-threading / per-query-position bug surfaces as a MISCOMPUTE. Verdict
    // `prefill:step_cuda_graph` (read by `accel::prefill_step_cuda_graph_enabled`).
    // The fresh cache leaves the prefill-GEMM flags OFF, so the captured matvecs are
    // the BIT-EXACT batched warp path (the lossy TC GEMM has its own verdict); this
    // probe validates the graph ORCHESTRATION + chain math. WRITE-BLIND (no NVIDIA
    // here) — validated on-device via `--cuda-parity`.
    {
        let name = rustllama_tuner::VERDICT_PREFILL_STEP_CUDA_GRAPH;
        const HEAD_DIM: usize = 128;
        const N_HEADS: usize = 8;
        const N_KV: usize = 2;
        const D_MODEL: usize = 1024;
        const D_FF: usize = 256; // Q4_K `down` has k=D_FF → multiple of 256
        const MAX_CTX: usize = 64;
        const N_NEW: usize = 4; // >1 so batching + causal masking are exercised
        const EPS: f32 = 1e-5;
        const THETA: f32 = 10000.0;
        const N_LAYERS: usize = 6; // >1 so cross-layer residual threading is exercised
        let d_q = N_HEADS * HEAD_DIM;
        let d_kv = N_KV * HEAD_DIM;
        let half = HEAD_DIM / 2;

        let layout = LAYOUTS
            .iter()
            .find(|l| l.name == "q4_k")
            .expect("q4_k layout");
        let cpu_mv = cpu_matvec_for("q4_k");
        let inv_freq: Vec<f32> = (0..half)
            .map(|j| 1.0f32 / THETA.powf(2.0 * j as f32 / HEAD_DIM as f32))
            .collect();

        // Per-layer DISTINCT weights + norms (so a layer-index mixup surfaces).
        struct Lw {
            wq: Vec<u8>,
            wk: Vec<u8>,
            wv: Vec<u8>,
            wo: Vec<u8>,
            wg: Vec<u8>,
            wu: Vec<u8>,
            wd: Vec<u8>,
            attn_norm: Vec<f32>,
            ffn_norm: Vec<f32>,
        }
        let mut rng = XorShift(0x9A3B_17C5);
        let mut lws: Vec<Lw> = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let s = (l as u32).wrapping_mul(0x9E37_79B1).wrapping_add(1);
            lws.push(Lw {
                wq: gen_quant_bytes(layout, d_q, D_MODEL, 0x1A1A ^ s),
                wk: gen_quant_bytes(layout, d_kv, D_MODEL, 0x2B2B ^ s),
                wv: gen_quant_bytes(layout, d_kv, D_MODEL, 0x3C3C ^ s),
                wo: gen_quant_bytes(layout, D_MODEL, d_q, 0x4D4D ^ s),
                wg: gen_quant_bytes(layout, D_FF, D_MODEL, 0x5E5E ^ s),
                wu: gen_quant_bytes(layout, D_FF, D_MODEL, 0x6F6F ^ s),
                wd: gen_quant_bytes(layout, D_MODEL, D_FF, 0x7070 ^ s),
                attn_norm: (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect(),
                ffn_norm: (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect(),
            });
        }

        // Per-token position-i RoPE (absolute pos == row index, kv_len_base==0).
        let rope_at = |qk: &mut [f32], nh: usize, pos: usize| {
            for hh in 0..nh {
                let base = hh * HEAD_DIM;
                for j in 0..half {
                    let angle = pos as f32 * inv_freq[j];
                    let (sn, cs) = angle.sin_cos();
                    let x0 = qk[base + j];
                    let x1 = qk[base + j + half];
                    qk[base + j] = x0 * cs - x1 * sn;
                    qk[base + j + half] = x0 * sn + x1 * cs;
                }
            }
        };

        // The chunk's embeds: N_NEW rows of D_MODEL (row-major [n_new, d_model]).
        let hidden0: Vec<f32> = (0..N_NEW * D_MODEL).map(|_| rng.f32_pm(0.6)).collect();

        // ---- CPU reference: stack N dense layers; hidden[n_new,d] threads forward,
        //      each query attends causally over [0, i] within the chunk. ----
        let mut hidden_cpu = hidden0.clone();
        for lw in lws.iter() {
            // Per-layer KV cache (head-major [N_KV, MAX_CTX, HEAD_DIM]); fill [0,N_NEW).
            let mut rk = vec![0f32; N_KV * MAX_CTX * HEAD_DIM];
            let mut rv = vec![0f32; N_KV * MAX_CTX * HEAD_DIM];
            let mut q_rows = vec![0f32; N_NEW * d_q];
            for i in 0..N_NEW {
                let mut hnorm = vec![0f32; D_MODEL];
                k::rmsnorm_f32_row(
                    &hidden_cpu[i * D_MODEL..(i + 1) * D_MODEL],
                    &lw.attn_norm,
                    &mut hnorm,
                    EPS,
                );
                let mut q_i = vec![0f32; d_q];
                let mut k_i = vec![0f32; d_kv];
                let mut v_i = vec![0f32; d_kv];
                cpu_mv(&lw.wq, &hnorm, &mut q_i, d_q, D_MODEL);
                cpu_mv(&lw.wk, &hnorm, &mut k_i, d_kv, D_MODEL);
                cpu_mv(&lw.wv, &hnorm, &mut v_i, d_kv, D_MODEL);
                rope_at(&mut q_i, N_HEADS, i);
                rope_at(&mut k_i, N_KV, i);
                for h in 0..N_KV {
                    for dd in 0..HEAD_DIM {
                        let idx = (h * MAX_CTX + i) * HEAD_DIM + dd;
                        rk[idx] = k_i[h * HEAD_DIM + dd];
                        rv[idx] = v_i[h * HEAD_DIM + dd];
                    }
                }
                q_rows[i * d_q..(i + 1) * d_q].copy_from_slice(&q_i);
            }
            // Causal attention per query i over keys [0, i]; o-proj + residual.
            for i in 0..N_NEW {
                let mut attn = vec![0f32; d_q];
                k::gqa_attention_one_step_capped_windowed(
                    &q_rows[i * d_q..(i + 1) * d_q],
                    &rk,
                    &rv,
                    &mut attn,
                    N_HEADS,
                    N_KV,
                    HEAD_DIM,
                    MAX_CTX,
                    i + 1,
                    0,
                    0.0,
                );
                let mut o = vec![0f32; D_MODEL];
                cpu_mv(&lw.wo, &attn, &mut o, D_MODEL, d_q);
                for dd in 0..D_MODEL {
                    hidden_cpu[i * D_MODEL + dd] += o[dd];
                }
            }
            // FFN per row.
            for i in 0..N_NEW {
                let mut hn2 = vec![0f32; D_MODEL];
                k::rmsnorm_f32_row(
                    &hidden_cpu[i * D_MODEL..(i + 1) * D_MODEL],
                    &lw.ffn_norm,
                    &mut hn2,
                    EPS,
                );
                let mut g = vec![0f32; D_FF];
                let mut u = vec![0f32; D_FF];
                cpu_mv(&lw.wg, &hn2, &mut g, D_FF, D_MODEL);
                cpu_mv(&lw.wu, &hn2, &mut u, D_FF, D_MODEL);
                let mut act = vec![0f32; D_FF];
                k::silu_mul_f32(&g, &u, &mut act);
                let mut fo = vec![0f32; D_MODEL];
                cpu_mv(&lw.wd, &act, &mut fo, D_MODEL, D_FF);
                for dd in 0..D_MODEL {
                    hidden_cpu[i * D_MODEL + dd] += fo[dd];
                }
            }
        }

        match ck::CudaMatvecCache::new(0, 64 << 20) {
            None => {
                cu_emit(name, "KERNEL_ERR", "cache-create-failed");
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Some(mut cache) => {
                let step_layers: Vec<ck::StepLayer> = lws
                    .iter()
                    .map(|lw| ck::StepLayer {
                        wq: (ck::CudaPackedKind::Q4_K, lw.wq.as_ptr() as usize, &lw.wq),
                        wk: (ck::CudaPackedKind::Q4_K, lw.wk.as_ptr() as usize, &lw.wk),
                        wv: (ck::CudaPackedKind::Q4_K, lw.wv.as_ptr() as usize, &lw.wv),
                        wo: (ck::CudaPackedKind::Q4_K, lw.wo.as_ptr() as usize, &lw.wo),
                        dense_ffn: Some((
                            (
                                ck::CudaPackedKind::Q4_K,
                                lw.wg.as_ptr() as usize,
                                lw.wg.as_slice(),
                            ),
                            (
                                ck::CudaPackedKind::Q4_K,
                                lw.wu.as_ptr() as usize,
                                lw.wu.as_slice(),
                            ),
                            (
                                ck::CudaPackedKind::Q4_K,
                                lw.wd.as_ptr() as usize,
                                lw.wd.as_slice(),
                            ),
                            D_FF,
                        )),
                        qkv_bias: None,
                        moe: None,
                        attn_norm: &lw.attn_norm,
                        post_norm: &lw.ffn_norm,
                        q_norm: None,
                        k_norm: None,
                        inv_freq: &inv_freq,
                        window: 0,
                        softcap: 0.0,
                    })
                    .collect();
                let mut hidden_dev = hidden0.clone();
                // Fresh per-layer host KV caches (head-major); base 0 so no history.
                let mut kcaches: Vec<Vec<f32>> = (0..N_LAYERS)
                    .map(|_| vec![0f32; N_KV * MAX_CTX * HEAD_DIM])
                    .collect();
                let mut vcaches: Vec<Vec<f32>> = (0..N_LAYERS)
                    .map(|_| vec![0f32; N_KV * MAX_CTX * HEAD_DIM])
                    .collect();
                let mut kc_refs: Vec<ck::HostKv<'_>> = kcaches
                    .iter_mut()
                    .map(|c| ck::HostKv::F32(c.as_mut_slice()))
                    .collect();
                let mut vc_refs: Vec<ck::HostKv<'_>> = vcaches
                    .iter_mut()
                    .map(|c| ck::HostKv::F32(c.as_mut_slice()))
                    .collect();
                // SAFETY: weight + norm slices in `lws` outlive the call; host KV
                // caches sized N_KV*MAX_CTX*HEAD_DIM; kv_len_base 0 + N_NEW <= MAX_CTX.
                let ok = unsafe {
                    cache.prefill_step_graph_f32(
                        &step_layers,
                        &mut hidden_dev,
                        &mut kc_refs,
                        &mut vc_refs,
                        N_HEADS,
                        N_KV,
                        HEAD_DIM,
                        D_MODEL,
                        0,
                        N_NEW,
                        MAX_CTX,
                        EPS,
                    )
                };
                if !ok {
                    cu_emit(name, "SKIP", "prefill-step-graph-declined");
                    *counts.entry("SKIP").or_default() += 1;
                } else {
                    // Grade the residual hidden DELTA after the full N-layer stack over
                    // ALL n_new rows (same cos>0.99 / rel<0.15 bar as the decode step).
                    let gpu: Vec<f32> = hidden_dev
                        .iter()
                        .zip(&hidden0)
                        .map(|(h, h0)| h - h0)
                        .collect();
                    let cpu: Vec<f32> = hidden_cpu
                        .iter()
                        .zip(&hidden0)
                        .map(|(h, h0)| h - h0)
                        .collect();
                    const GRAPH_REL_TOL: f64 = 0.15;
                    let (cos, within, worst_abs, tol_frac) =
                        allclose_grade(&gpu, &cpu, GRAPH_ALLCLOSE_ABS_TOL, GRAPH_REL_TOL);
                    let key: &'static str = if cos > 0.99 && within {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    let mut wi = 0usize;
                    let mut wfrac = 0f64;
                    for i in 0..gpu.len() {
                        let allowed =
                            GRAPH_ALLCLOSE_ABS_TOL + GRAPH_REL_TOL * (cpu[i] as f64).abs();
                        let frac = (gpu[i] as f64 - cpu[i] as f64).abs() / allowed;
                        if frac > wfrac {
                            wfrac = frac;
                            wi = i;
                        }
                    }
                    let w_allowed = GRAPH_ALLCLOSE_ABS_TOL + GRAPH_REL_TOL * (cpu[wi] as f64).abs();
                    let w_abs = (gpu[wi] as f64 - cpu[wi] as f64).abs();
                    cu_emit(
                        name,
                        key,
                        &format!(
                            "cos={cos:.6} worst_abs={worst_abs:.5} tol_used={tol_frac:.3} \
                             ({N_LAYERS}L×{N_NEW}tok attn+ffn) fail@[{wi}] ref={:.4} gpu={:.4} abs={w_abs:.4} allowed={w_allowed:.4}",
                            cpu[wi], gpu[wi]
                        ),
                    );
                }
            }
        }
    }

    // ---- C1: resident-state Gated-DeltaNet single-token DECODE step ----
    // Grades `CudaDeltaNetCache::step` (the fused 2-pass recurrence + l2norm/
    // q-scale + gated_rmsnorm, one block per V-head, resident S) vs the CPU
    // per-head reference built from the SAME `k::delta_net` kernels the Ssm arm
    // uses. Grades BOTH v_out AND the UPDATED state S — the recurrence carries S
    // across tokens, so a state miscompute is the dangerous one (it compounds).
    // Verdict `ssm:delta_net_step` (read by `accel::delta_net_step_enabled`).
    // WRITE-BLIND (no NVIDIA here) — validated on the pod via `--cuda-parity`.
    {
        let name = rustllama_tuner::VERDICT_SSM_DELTA_NET_STEP;
        const QK: usize = 128;
        const VD: usize = 128;
        const N_V: usize = 8; // > N_QK so the h % n_qk_heads K-group mapping is exercised
        const N_QK: usize = 4;
        const EPS: f32 = 1e-5;
        let q_block = QK * N_QK;
        let k_block = QK * N_QK;
        let qkv_dim = q_block + k_block + VD * N_V;
        let mut rng = XorShift(0xDE17_A9E7);
        let u01 = |r: &mut XorShift| r.f32_pm(0.5) + 0.5; // [0,1)
        let qkv_conv: Vec<f32> = (0..qkv_dim).map(|_| rng.f32_pm(0.8)).collect();
        let gate: Vec<f32> = (0..N_V * VD).map(|_| rng.f32_pm(0.8)).collect();
        // decay is the pre-exp `g` (the kernel exps it); keep g < 0 so exp(g)∈(0,1).
        let decay: Vec<f32> = (0..N_V).map(|_| -(0.05 + 0.30 * u01(&mut rng))).collect();
        let beta: Vec<f32> = (0..N_V).map(|_| 0.5 + 0.4 * u01(&mut rng)).collect();
        let ssm_norm: Vec<f32> = (0..VD).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
        let s0: Vec<f32> = (0..N_V * QK * VD).map(|_| rng.f32_pm(0.3)).collect();

        // CPU reference: per head, the exact Ssm-arm recurrence sequence.
        let mut s_cpu = s0.clone();
        let mut vout_cpu = vec![0f32; N_V * VD];
        let qs = 1.0f32 / (QK as f32).sqrt();
        for h in 0..N_V {
            let kh = h % N_QK;
            let mut q: Vec<f32> = qkv_conv[kh * QK..kh * QK + QK].to_vec();
            let mut kv: Vec<f32> = qkv_conv[q_block + kh * QK..q_block + kh * QK + QK].to_vec();
            let v = &qkv_conv[q_block + k_block + h * VD..q_block + k_block + h * VD + VD];
            k::delta_net::l2norm_f32_inplace(&mut q, 1e-6);
            k::delta_net::l2norm_f32_inplace(&mut kv, 1e-6);
            for x in q.iter_mut() {
                *x *= qs;
            }
            let mut out_head = vec![0f32; VD];
            let sh = &mut s_cpu[h * QK * VD..h * QK * VD + QK * VD];
            k::delta_net::delta_rule_step_f32(
                &q,
                &kv,
                v,
                decay[h],
                beta[h],
                sh,
                &mut out_head,
                QK,
                VD,
            );
            k::delta_net::gated_rmsnorm_f32_inplace(
                &mut out_head,
                &gate[h * VD..h * VD + VD],
                &ssm_norm,
                EPS,
            );
            vout_cpu[h * VD..h * VD + VD].copy_from_slice(&out_head);
        }

        match ck::CudaDeltaNetCache::new(0) {
            None => {
                cu_emit(name, "KERNEL_ERR", "cache-create-failed");
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
            Some(mut cache) => {
                let mut vout_gpu = vec![0f32; N_V * VD];
                let ok = cache.step(
                    0,
                    &qkv_conv,
                    &gate,
                    &decay,
                    &beta,
                    &ssm_norm,
                    &mut vout_gpu,
                    Some(&s0),
                    N_V,
                    N_QK,
                    QK,
                    VD,
                    q_block,
                    k_block,
                    EPS,
                );
                if !ok {
                    cu_emit(name, "SKIP", "step-declined");
                    *counts.entry("SKIP").or_default() += 1;
                } else {
                    let mut s_gpu = vec![0f32; N_V * QK * VD];
                    cache.download_state(0, &mut s_gpu);
                    // Grade v_out ++ updated state S together.
                    let mut gpu = vout_gpu.clone();
                    gpu.extend_from_slice(&s_gpu);
                    let mut cpu = vout_cpu.clone();
                    cpu.extend_from_slice(&s_cpu);
                    let (cos, within, worst_abs, tol_frac) =
                        allclose_grade(&gpu, &cpu, GRAPH_ALLCLOSE_ABS_TOL, 0.05);
                    let key: &'static str = if cos > 0.999 && within {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        name,
                        key,
                        &format!(
                            "cos={cos:.6} worst_abs={worst_abs:.5} tol_used={tol_frac:.3} (vout+state {N_V}h)"
                        ),
                    );
                }
            }
        }
    }

    // ---- PP-0: multi-GPU peer-copy transport (foundation for pipeline handoff +
    // TP collectives). On a single-GPU box the round-trip is src==dst, so this
    // grades the API + exact byte fidelity; the real P2P transport is confirmed on
    // multi-GPU HW. WRITE-BLIND.
    {
        let name = rustllama_tuner::VERDICT_PEER_COPY;
        match ck::peer_copy_self_check(0) {
            None => {
                cu_emit(name, "SKIP", "no-cuda-device");
                *counts.entry("SKIP").or_default() += 1;
            }
            Some((passed, worst)) => {
                let key: &'static str = if passed { "OK" } else { "MISCOMPUTE" };
                *counts.entry(key).or_default() += 1;
                cu_emit(
                    name,
                    key,
                    &format!(
                        "worst_abs={worst:.5} (single-GPU self-copy; P2P transport validated on multi-GPU HW)"
                    ),
                );
            }
        }
    }

    // ---- TP-1: multi-GPU collectives (all-reduce SUM + all-gather), hand-rolled
    // over the PP-0 peer transport + add_f32 (no NCCL). On a single-GPU box the K
    // participant buffers live on one device, so this grades the recombine ALGEBRA
    // (sum / concat) + the peer/add plumbing; the real P2P collective is confirmed
    // on multi-GPU HW. WRITE-BLIND.
    {
        let name = rustllama_tuner::VERDICT_COLLECTIVE_ALL_REDUCE;
        match ck::collective_all_reduce_self_check(0) {
            None => {
                cu_emit(name, "SKIP", "no-cuda-device");
                *counts.entry("SKIP").or_default() += 1;
            }
            Some((passed, worst)) => {
                let key: &'static str = if passed { "OK" } else { "MISCOMPUTE" };
                *counts.entry(key).or_default() += 1;
                cu_emit(
                    name,
                    key,
                    &format!(
                        "worst_abs={worst:.5} (K=3 star-reduce + broadcast; P2P sum validated on multi-GPU HW)"
                    ),
                );
            }
        }
    }
    {
        let name = rustllama_tuner::VERDICT_COLLECTIVE_ALL_GATHER;
        match ck::collective_all_gather_self_check(0) {
            None => {
                cu_emit(name, "SKIP", "no-cuda-device");
                *counts.entry("SKIP").or_default() += 1;
            }
            Some((passed, worst)) => {
                let key: &'static str = if passed { "OK" } else { "MISCOMPUTE" };
                *counts.entry(key).or_default() += 1;
                cu_emit(
                    name,
                    key,
                    &format!(
                        "worst_abs={worst:.5} (K=3 concat; P2P gather validated on multi-GPU HW)"
                    ),
                );
            }
        }
    }

    // ---- TP-2: ROW-parallel (K-split) packed matvec. The contraction dim K is
    // split into block-aligned slices, each device computes a partial, and the sum
    // is graded vs the WHOLE single-device matvec. On one GPU the two logical
    // slices run on device 0 → validates the strided-extraction + reduce ALGEBRA;
    // the real cross-device split is confirmed on multi-GPU HW. WRITE-BLIND.
    {
        let name = rustllama_tuner::VERDICT_MATVEC_TP_ROW;
        match rustllama_models::accel::tp_row_self_check() {
            None => {
                cu_emit(name, "SKIP", "no-cuda-device");
                *counts.entry("SKIP").or_default() += 1;
            }
            Some((passed, worst)) => {
                let key: &'static str = if passed { "OK" } else { "MISCOMPUTE" };
                *counts.entry(key).or_default() += 1;
                cu_emit(
                    name,
                    key,
                    &format!(
                        "worst_abs={worst:.5} (Q8_0 K-split=2 vs whole; cross-device split on multi-GPU HW)"
                    ),
                );
            }
        }
    }

    // ---- TP-3: head-parallel attention. The Q-heads (+ GQA-matched KV-heads) are
    // split into groups, flash-prefill runs per group, and the concatenated outputs
    // are graded vs the WHOLE single-call attention. Each head is independent, so
    // the split is bit-exact; on one GPU the groups run on device 0 → validates the
    // head-split + concat ALGEBRA. Real cross-device head shard on multi-GPU HW.
    // WRITE-BLIND.
    {
        let name = rustllama_tuner::VERDICT_ATTN_HEAD_PARALLEL;
        match rustllama_models::accel::attn_head_parallel_self_check() {
            None => {
                cu_emit(name, "SKIP", "no-cuda-device");
                *counts.entry("SKIP").or_default() += 1;
            }
            Some((passed, worst)) => {
                let key: &'static str = if passed { "OK" } else { "MISCOMPUTE" };
                *counts.entry(key).or_default() += 1;
                cu_emit(
                    name,
                    key,
                    &format!(
                        "worst_abs={worst:.5} (8/4-head → 2 groups vs whole; cross-device shard on multi-GPU HW)"
                    ),
                );
            }
        }
    }

    // ---- CP: context-parallel decode attention. The KV is split along POSITION into
    // 2 blocks, each block's online-softmax partial is computed on a (separate, if ≥2)
    // CUDA device, and the two partials are merged on the host with the exact flash
    // rescale, graded vs a CPU softmax-attention reference. Position-split + merge is
    // bit-exact (softmax depends on the k vectors, not the index); on one GPU both
    // blocks run on device 0 → validates the partial + merge algebra + wrapper. Real
    // cross-device position split on multi-GPU HW. WRITE-BLIND.
    {
        let name = rustllama_tuner::VERDICT_ATTN_CONTEXT_PARALLEL;
        match rustllama_models::accel::attn_context_parallel_self_check() {
            None => {
                cu_emit(name, "SKIP", "no-cuda-device");
                *counts.entry("SKIP").or_default() += 1;
            }
            Some((passed, worst)) => {
                let key: &'static str = if passed { "OK" } else { "MISCOMPUTE" };
                *counts.entry(key).or_default() += 1;
                cu_emit(
                    name,
                    key,
                    &format!(
                        "worst_abs={worst:.5} (40 pos → 2 position blocks → online-softmax merge vs whole; cross-device on multi-GPU HW)"
                    ),
                );
            }
        }
    }

    println!();
    let summary: Vec<String> = counts.iter().map(|(k, v)| format!("{k}={v}")).collect();
    println!("summary: {}", summary.join("  "));
    let bad = counts.get("MISCOMPUTE").copied().unwrap_or(0)
        + counts.get("KERNEL_ERR").copied().unwrap_or(0);
    if bad > 0 {
        println!(
            "\n{bad} CUDA kernel(s) did NOT match their CPU reference (MISCOMPUTE = wrong \
             numbers; KERNEL_ERR = launch/alloc failure). Investigate before enabling the \
             CUDA backend for these."
        );
    } else if counts.get("OK").copied().unwrap_or(0) > 0 {
        println!("\nall exercised CUDA kernels match their CPU references.");
    }
    Ok(())
}

// ===============================================================
// CPU parity (`rustllama doctor --cpu-parity`)
// ===============================================================
//
// The CPU kernel layer is the *reference* the SYCL and CUDA harnesses
// above grade their GPU kernels against — so a CPU self-check can't
// compare the CPU against a GPU. What it CAN do is exercise the CPU
// layer's own fast paths against a slow, obviously-correct reference:
// the SIMD (AVX-512 / AVX2 / NEON) and rayon-parallel matvecs against a
// naive scalar loop, on THIS host's actual CPU. Which path a kernel
// takes is chosen at runtime by `is_x86_feature_detected!`, so the SIMD
// code that actually ran is a property of the machine, not the build —
// exactly what a `doctor` self-test should confirm. Runs in-process (no
// device to lose); the per-family PASS/FAIL output mirrors the CUDA
// harness above (reusing `cu_grade` / `cu_emit` / `compare`).
//
// Only the matvec families carry a SIMD/parallel seam worth checking
// (f32, f16, and the PTQ1_0 ternary fastdot/batched paths). The
// scalar-only quant matvecs (Q*/IQ*) ARE the reference here — there is
// no second CPU implementation to compare them against — so they are
// validated indirectly by the SYCL/CUDA harnesses (which grade the GPU
// kernels against them) and by the crate's own unit tests, not here.

/// Naive scalar f32 matvec — the obviously-correct reference the SIMD
/// and rayon-parallel f32 paths are graded against. Deliberately
/// un-optimized (single accumulator, source order) so it shares no
/// code with the kernels under test.
fn ref_matvec_f32_scalar(w: &[f32], x: &[f32], out: &mut [f32], m: usize, k: usize) {
    for i in 0..m {
        let row = &w[i * k..(i + 1) * k];
        let mut acc = 0f32;
        for p in 0..k {
            acc += row[p] * x[p];
        }
        out[i] = acc;
    }
}

/// Which CPU SIMD ISA the matvec kernels will dispatch to on this host,
/// for the harness banner. Informational only — the kernels detect the
/// same features the same way at call time.
fn cpu_simd_level() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            "AVX-512"
        } else if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            "AVX2+FMA"
        } else {
            "scalar (no AVX2/FMA)"
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        "NEON"
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "scalar"
    }
}

/// MoE tiered-expert SYCL PROMOTION self-check (`doctor --sycl-tier-parity`).
/// Drives the real promotion + device-resident matvec via the engine (which
/// owns the accel layer) and prints a single OK / MISCOMPUTE / SKIP line. The
/// kernel is already covered by `--sycl-parity`; this validates the promotion
/// plumbing the tier uniquely uses, and SKIPs cleanly off dedicated-SYCL HW.
pub fn run_sycl_tier_parity() -> anyhow::Result<()> {
    println!("MoE tiered-expert SYCL promotion self-check (dedicated Arc/PVC; in-process)");
    match rustllama_engine::sycl_tier_self_check() {
        rustllama_engine::SyclTierCheck::Skip(why) => {
            println!("tier:sycl_promote  SKIP  {why}");
            println!("\nsummary: SKIP");
        }
        rustllama_engine::SyclTierCheck::Pass { cos, max_rel } => {
            println!("tier:sycl_promote  OK    cos={cos:.6} max_rel={max_rel:.4}");
            println!("\nsummary: OK=1 MISCOMPUTE=0");
        }
        rustllama_engine::SyclTierCheck::Miscompute { cos, max_rel } => {
            println!("tier:sycl_promote  MISCOMPUTE  cos={cos:.6} max_rel={max_rel:.4}");
            println!(
                "\nsummary: OK=0 MISCOMPUTE=1 — promoted-expert matvec disagrees with the CPU reference"
            );
        }
    }
    Ok(())
}

pub fn run_cpu_parity() -> anyhow::Result<()> {
    println!(
        "CPU kernel parity harness (matvec SIMD / rayon-parallel paths vs a naive scalar \
         reference, in-process)"
    );
    println!("CPU SIMD dispatch on this host: {}", cpu_simd_level());
    println!();
    let mut counts: std::collections::BTreeMap<&'static str, usize> = Default::default();

    // ---- Dense f32 matvec: SIMD-serial + rayon-parallel vs naive scalar ----
    // MV_M (512) is above the parallel crossover (256 default), so the
    // auto-dispatcher `matvec_f32` takes its rayon path here.
    {
        let (m, kd) = (MV_M, MV_K);
        let w = gen_x(m * kd, 101);
        let x = gen_x(kd, 103);
        let mut refv = vec![0f32; m];
        ref_matvec_f32_scalar(&w, &x, &mut refv, m, kd);

        let mut simd = vec![0f32; m];
        k::matvec_f32_serial(&w, &x, &mut simd, m, kd);
        cu_grade(
            "matvec:f32 simd-serial",
            &simd,
            &refv,
            0.9999,
            0.01,
            &mut counts,
        );

        let mut par = vec![0f32; m];
        k::matvec_f32(&w, &x, &mut par, m, kd);
        cu_grade(
            "matvec:f32 parallel",
            &par,
            &refv,
            0.9999,
            0.01,
            &mut counts,
        );
    }

    // ---- F16 matvec: SIMD-serial + rayon-parallel vs the naive scalar gemm ----
    // `gemm_f16_w_f32_a` (N=1) is the always-scalar reference the serial
    // matvec itself falls back to when no AVX2/F16C is detected.
    {
        let (m, kd) = (MV_M, MV_K);
        let wf = gen_x(m * kd, 111);
        let w: Vec<half::f16> = wf.iter().map(|&v| half::f16::from_f32(v)).collect();
        let x = gen_x(kd, 113);
        let mut refv = vec![0f32; m];
        k::gemm_f16_w_f32_a(&w, &x, &mut refv, m, 1, kd);

        let mut simd = vec![0f32; m];
        k::matvec_f16_w_f32_a_serial(&w, &x, &mut simd, m, kd);
        cu_grade(
            "matvec:f16 simd-serial",
            &simd,
            &refv,
            0.9999,
            0.01,
            &mut counts,
        );

        let mut par = vec![0f32; m];
        k::matvec_f16_w_f32_a(&w, &x, &mut par, m, kd);
        cu_grade(
            "matvec:f16 parallel",
            &par,
            &refv,
            0.9999,
            0.01,
            &mut counts,
        );
    }

    // ---- PTQ1_0 ternary: production fastdot + batched vs the reference kernel ----
    // Reuses the SYCL harness's quant-byte synthesis + finite-reference
    // guard. `matvec_ptq1_0_w_f32_a` is the reference (AVX2 → scalar);
    // `_fast` and `_batched` are the reassociated SIMD paths, gated to
    // tolerance (not bitwise) by their own contracts.
    {
        let layout = LAYOUTS
            .iter()
            .find(|l| l.name == "ptq1_0")
            .expect("ptq1_0 layout");
        let x = gen_x(MV_K, 121);
        match finite_ref(layout, cpu_matvec_for("ptq1_0"), &x) {
            Some((w, refv)) => {
                let mut fast = vec![0f32; MV_M];
                k::matvec_ptq1_0_w_f32_a_fast(&w, &x, &mut fast, MV_M, MV_K);
                cu_grade(
                    "matvec:ptq1_0 fastdot",
                    &fast,
                    &refv,
                    0.999,
                    0.02,
                    &mut counts,
                );

                // Batched decode/replay path, single activation row.
                let mut batched = vec![0f32; MV_M];
                k::matvec_ptq1_0_w_f32_a_batched(&w, &x, &mut batched, MV_M, MV_K, 1);
                cu_grade(
                    "matvec:ptq1_0 batched",
                    &batched,
                    &refv,
                    0.999,
                    0.02,
                    &mut counts,
                );
            }
            None => {
                cu_emit("matvec:ptq1_0", "SKIP", "no-finite-reference");
                *counts.entry("SKIP").or_default() += 1;
            }
        }
    }

    // ---- W·A8 (int8-activation) matvec / GEMM: the `cpu:w8a8:<fmt>` verdicts ----
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    for (_, v) in cpu_w8a8_probes() {
        let verdict = match v {
            None => "SKIP",
            Some(v) if !v.correct => "MISCOMPUTE",
            Some(_) => "OK",
        };
        *counts.entry(verdict).or_default() += 1;
    }

    println!();
    let summary: Vec<String> = counts.iter().map(|(k, v)| format!("{k}={v}")).collect();
    println!("summary: {}", summary.join("  "));
    let bad = counts.get("MISCOMPUTE").copied().unwrap_or(0);
    if bad > 0 {
        println!(
            "\n{bad} CPU matvec path(s) diverged from the scalar reference beyond tolerance \
             (MISCOMPUTE) — a SIMD/parallel kernel is miscomputing on this CPU. Investigate \
             before trusting the CPU layer as the parity reference / inference fallback."
        );
    } else if counts.get("OK").copied().unwrap_or(0) > 0 {
        println!(
            "\nall exercised CPU SIMD / parallel matvec paths match the scalar reference on \
             this host."
        );
    }
    Ok(())
}

// ===============================================================
// Metal (MLX) parity (`rustllama doctor --metal-parity`)
// ===============================================================
//
// The Apple-Metal analogue of the CUDA harness: run each native Metal kernel
// against its CPU reference on identical inputs, in-process. Everything SKIPs
// off Apple Silicon (`mk::device_count()==0` on the inert stub), so this runs
// clean (all SKIP) on Windows/Linux and does the real comparison only on a Mac.
//
// Covers the packed-quant matvecs (the bulk of the write-blind Metal kernels:
// all K-quants the shared LAYOUTS describe, the IQ grids, IQ4, MXFP, PTQ1_0)
// plus the host-pointer dense f32 matvec + rmsnorm. The forward-pass primitives
// (rope/silu/embedding), F32 + quantized-KV flash, and argmax are a follow-on
// (they need device-buffer plumbing + their own references); the matvec probes
// here exercise the highest-risk dequant math first.

/// Map a LAYOUTS dtype name to the MLX packed-matvec kind. `None` for names the
/// shared harness describes but the MLX cache doesn't enumerate (there are none
/// today — kept for symmetry with the CUDA/SYCL mappers).
fn mlx_kind_for(name: &str) -> Option<mk::MlxPackedKind> {
    use mk::MlxPackedKind as P;
    Some(match name {
        "q8_0" => P::Q8_0,
        "q4_k" => P::Q4_K,
        "q5_k" => P::Q5_K,
        "q6_k" => P::Q6_K,
        "iq4_nl" => P::Iq4_Nl,
        "iq4_xs" => P::Iq4_Xs,
        "iq1_s" => P::Iq1_S,
        "iq1_m" => P::Iq1_M,
        "iq2_xxs" => P::Iq2_Xxs,
        "iq2_xs" => P::Iq2_Xs,
        "iq2_s" => P::Iq2_S,
        "iq3_xxs" => P::Iq3_Xxs,
        "iq3_s" => P::Iq3_S,
        "ptq1_0" => P::Ptq1_0,
        "mxfp4" => P::Mxfp4,
        "mxfp6" => P::Mxfp6,
        "mxfp8" => P::Mxfp8,
        _ => return None,
    })
}

/// The fast Metal kernels (`mlx/rsl_mlx_fast.metal`): per format, the decode matvec
/// (`matvec:mlx_fast:<fmt>`) and the simdgroup prefill GEMM (`gemm:mlx_simd:<fmt>`), each
/// graded against the CPU reference over shapes with ragged edges (M not a multiple of the
/// row tile, a super-block count not a multiple of the lanes' stride, token counts on and
/// off the 32-token tile), then timed against the base kernel on a model-sized shape — OK
/// (the verdict that turns it on) only where correct AND faster, SLOW otherwise. SKIP where
/// the fast library is absent (`rsl_mlx_fast.metal` did not compile on this toolchain) or
/// the kernel's pipeline did not build. The caller's mask is restored after.
fn probe_metal_fast(
    cache: &mut mk::MlxMatvecCache,
    counts: &mut std::collections::BTreeMap<&'static str, usize>,
) {
    let saved = mk::fast_mask();
    let avail = cache.fast_available();
    let mut emit = |name: &str, status: &'static str, detail: String| {
        cu_emit(name, status, &detail);
        *counts.entry(status).or_default() += 1;
    };
    // Synthetic cache keys: every probe weight gets its own (a freed Vec's address can be
    // reused, and the cache keys weights by key).
    let mut next_key = 0x7a57_0000usize;
    let mut key = || {
        next_key += 1;
        next_key
    };
    for (fi, &(fname, kind)) in mk::FAST_FORMATS.iter().enumerate() {
        let Some(layout) = LAYOUTS.iter().find(|l| l.name == fname) else {
            continue;
        };
        let cpu = cpu_matvec_for(fname);
        for gemm in [false, true] {
            let name = if gemm {
                format!("gemm:mlx_simd:{fname}")
            } else {
                format!("matvec:mlx_fast:{fname}")
            };
            let bit = if gemm {
                mk::fast_gemm_bit(fi)
            } else {
                mk::fast_decode_bit(fi)
            };
            if avail & bit == 0 {
                let why = if avail == 0 {
                    "fast-kernel library not built / not loaded"
                } else {
                    "pipeline did not build"
                };
                emit(&name, "SKIP", why.into());
                continue;
            }
            // Correctness: (M, K, N) with ragged edges; N = 1 for the decode kernel.
            let shapes: &[(usize, usize, usize)] = if gemm {
                &[
                    (200, 2560, 2),
                    (200, 2560, 7),
                    (130, 1024, 33),
                    (64, 512, 70),
                ]
            } else {
                &[(512, 2048, 1), (1001, 2560, 1), (6, 512, 1)]
            };
            let mut worst = (1.0f64, 0.0f64);
            let mut failed: Option<(&'static str, String)> = None;
            for (si, &(m, k, n)) in shapes.iter().enumerate() {
                let x = gen_x(n * k, 0x5EED_F000 ^ si as u32);
                let Some((w, _)) = coh_gen_finite(layout, cpu, m, k, &x[..k], 0xFA57 + si as u32)
                else {
                    failed = Some(("SKIP", "no-finite-reference".into()));
                    break;
                };
                let mut refv = vec![0f32; n * m];
                for t in 0..n {
                    cpu(
                        &w,
                        &x[t * k..(t + 1) * k],
                        &mut refv[t * m..(t + 1) * m],
                        m,
                        k,
                    );
                }
                if !refv.iter().all(|v| v.is_finite()) {
                    failed = Some(("SKIP", "no-finite-reference".into()));
                    break;
                }
                let mut out = vec![0f32; n * m];
                mk::set_fast_mask(bit);
                let wk = key();
                let ok = if gemm {
                    cache.matvec_packed_batched(kind, wk, &w, &x, &mut out, m, k, n)
                } else {
                    cache.matvec_packed(kind, wk, &w, &x, &mut out, m, k)
                };
                mk::set_fast_mask(saved);
                if !ok {
                    failed = Some(("KERNEL_ERR", format!("m={m} k={k} n={n}: dispatch failed")));
                    break;
                }
                let (cos, rel) = compare(&out, &refv);
                worst = (worst.0.min(cos), worst.1.max(rel));
                if !(cos > 0.999 && rel < 0.02) {
                    failed = Some((
                        "MISCOMPUTE",
                        format!("m={m} k={k} n={n}: cos={cos:.6} max_rel={rel:.4}"),
                    ));
                    break;
                }
            }
            if let Some((st, d)) = failed {
                emit(&name, st, d);
                continue;
            }
            // Speed vs the base kernel on a model-sized shape, the same call path both ways
            // (upload of x, dispatch, download of out).
            let (m, k, n, iters) = if gemm {
                (2048usize, 2048usize, 128usize, 3usize)
            } else {
                (4096, 4096, 1, 20)
            };
            let x = gen_x(n * k, 0x7173);
            let w = gen_quant_bytes(layout, m, k, 0x7174);
            let wk = key();
            let mut out = vec![0f32; n * m];
            let mut time = |mask: u32, out: &mut Vec<f32>| -> Option<f64> {
                mk::set_fast_mask(mask);
                let mut run = || {
                    if gemm {
                        cache.matvec_packed_batched(kind, wk, &w, &x, out, m, k, n)
                    } else {
                        cache.matvec_packed(kind, wk, &w, &x, out, m, k)
                    }
                };
                let r = if run() {
                    let t0 = Instant::now();
                    let mut ok = true;
                    for _ in 0..iters {
                        ok &= run();
                    }
                    ok.then(|| t0.elapsed().as_secs_f64() * 1e6 / iters as f64)
                } else {
                    None
                };
                mk::set_fast_mask(saved);
                r
            };
            let (Some(base_us), Some(fast_us)) = (time(0, &mut out), time(bit, &mut out)) else {
                emit(&name, "KERNEL_ERR", "timing dispatch failed".into());
                continue;
            };
            let faster = fast_us < base_us;
            emit(
                &name,
                if faster { "OK" } else { "SLOW" },
                format!(
                    "cos>={:.6} max_rel<={:.4}; {m}x{k} n={n}: fast {fast_us:.0} us vs base \
                     {base_us:.0} us ({:.2}x){}",
                    worst.0,
                    worst.1,
                    base_us / fast_us.max(1e-9),
                    if faster { "" } else { "  -> stays off" }
                ),
            );
        }
    }
    mk::set_fast_mask(saved);
}

pub fn run_metal_parity() -> anyhow::Result<()> {
    println!("Metal (MLX) kernel parity harness (Apple GPU backend, in-process)");
    let n_dev = mk::device_count();
    if n_dev == 0 {
        println!("no Metal device visible (non-Apple-Silicon host, or no Metal GPU) — all SKIP");
        println!("\nsummary: SKIP (no Metal device)");
        return Ok(());
    }
    let budget = match mk::device_info(0) {
        Ok(info) => {
            println!(
                "Metal device 0: {} ({} MB), {} device(s) total",
                info.name,
                info.total_mem_bytes / (1024 * 1024),
                n_dev,
            );
            ((info.total_mem_bytes as f64) * 0.85) as usize
        }
        Err(_) => {
            println!("{n_dev} Metal device(s) (info query failed)");
            0
        }
    };
    let Some(mut cache) = mk::MlxMatvecCache::new(0, budget) else {
        println!("failed to create MlxMatvecCache on device 0 — all SKIP");
        println!("\nsummary: SKIP (no cache)");
        return Ok(());
    };
    println!();
    let mut counts: std::collections::BTreeMap<&'static str, usize> = Default::default();

    // ---- Packed matvecs the MLX backend implements ----
    for layout in LAYOUTS {
        let Some(kind) = mlx_kind_for(layout.name) else {
            continue;
        };
        let name = format!("matvec:{}", layout.name);
        let x = gen_x(MV_K, 42);
        let Some((w, cpu_out)) = finite_ref(layout, cpu_matvec_for(layout.name), &x) else {
            cu_emit(&name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let mut out = vec![0f32; MV_M];
        let ok = cache.matvec_packed(kind, w.as_ptr() as usize, &w, &x, &mut out, MV_M, MV_K);
        if ok {
            cu_grade(&name, &out, &cpu_out, 0.999, 0.02, &mut counts);
        } else {
            cu_emit(&name, "KERNEL_ERR", "matvec_packed returned false");
            *counts.entry("KERNEL_ERR").or_default() += 1;
        }
    }

    // ---- Batched (prefill) packed matvecs ----
    // MLX twin of the CUDA/SYCL `matvecb:` probe: the N-lifted prefill kernels
    // (`MlxMatvecCache::matvec_packed_batched`) run during prefill but were
    // ungraded. Grade [N,M] GPU output vs the CPU reference run per-row.
    for layout in LAYOUTS {
        let Some(kind) = mlx_kind_for(layout.name) else {
            continue;
        };
        let name = format!("matvecb:{}", layout.name);
        let cpu = cpu_matvec_for(layout.name);
        let x = gen_x(MV_N * MV_K, 42);
        let Some((w, _)) = finite_ref(layout, cpu, &x[0..MV_K]) else {
            cu_emit(&name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let mut cpu_out = vec![0f32; MV_N * MV_M];
        for row in 0..MV_N {
            cpu(
                &w,
                &x[row * MV_K..(row + 1) * MV_K],
                &mut cpu_out[row * MV_M..(row + 1) * MV_M],
                MV_M,
                MV_K,
            );
        }
        if !cpu_out.iter().all(|v| v.is_finite()) {
            cu_emit(&name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        }
        let mut out = vec![0f32; MV_N * MV_M];
        let ok = cache.matvec_packed_batched(
            kind,
            w.as_ptr() as usize,
            &w,
            &x,
            &mut out,
            MV_M,
            MV_K,
            MV_N,
        );
        if ok {
            cu_grade(&name, &out, &cpu_out, 0.999, 0.02, &mut counts);
        } else {
            cu_emit(&name, "KERNEL_ERR", "matvec_packed_batched returned false");
            *counts.entry("KERNEL_ERR").or_default() += 1;
        }
    }

    // ---- Fast kernels (mlx/rsl_mlx_fast.metal) ----
    probe_metal_fast(&mut cache, &mut counts);

    // ---- Fused gate+up matvec (decode) ----
    // MLX twin of the CUDA/SYCL fused probe: one dispatch computes gate+up,
    // graded against two independent CPU matvecs. Distinct synthetic cache keys
    // (not host pointers) so no stale-weight aliasing across iterations.
    for (idx, dtype) in [
        "q8_0", "q4_k", "q6_k", "q5_k", "iq4_nl", "iq4_xs", "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs",
        "iq2_s", "iq3_xxs", "iq3_s", "ptq1_0",
    ]
    .iter()
    .enumerate()
    {
        let Some(kind) = mlx_kind_for(dtype) else {
            continue;
        };
        let name = format!("fused:{dtype}");
        let layout = LAYOUTS.iter().find(|l| l.name == *dtype).expect("layout");
        let x = gen_x(MV_K, 44);
        let cpu = cpu_matvec_for(dtype);
        let Some((wg, cpu_g)) = finite_ref(layout, cpu, &x) else {
            cu_emit(&name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        };
        let wu = gen_quant_bytes(layout, MV_M, MV_K, 0xBEEF0007);
        let mut cpu_u = vec![0f32; MV_M];
        cpu(&wu, &x, &mut cpu_u, MV_M, MV_K);
        if !cpu_u.iter().all(|v| v.is_finite()) {
            cu_emit(&name, "SKIP", "no-finite-reference");
            *counts.entry("SKIP").or_default() += 1;
            continue;
        }
        let (g_key, u_key) = (0x6a7e_0000 + idx * 2, 0x6a7e_0000 + idx * 2 + 1);
        let mut gout = vec![0f32; MV_M];
        let mut uout = vec![0f32; MV_M];
        let ok = cache.matvec_gate_up_fused(
            kind, g_key, &wg, u_key, &wu, &x, &mut gout, &mut uout, MV_M, MV_K,
        );
        if ok {
            let mut got = gout.clone();
            got.extend_from_slice(&uout);
            let mut refv = cpu_g.clone();
            refv.extend_from_slice(&cpu_u);
            cu_grade(&name, &got, &refv, 0.999, 0.02, &mut counts);
        } else {
            cu_emit(&name, "KERNEL_ERR", "matvec_gate_up_fused returned false");
            *counts.entry("KERNEL_ERR").or_default() += 1;
        }
    }

    // ---- C-A: real-MoE-forward coherence (verdict moe:gate_up_coherent:<dtype>) ----
    // MLX twin of the SYCL/CUDA coherence probe (WRITE-BLIND — settles on a Mac):
    // the per-expert FFN (several experts, non-512 shapes, SwiGLU, routing sum)
    // graded FUSED ≡ SEPARATE two-matvec ≡ CPU. `accel::moe_gate_up_fused_enabled`
    // ANDs this with the bare `fused:` parity above. Distinct per-expert cache
    // keys so no stale-weight aliasing across iterations.
    for (di, dtype) in [
        "q8_0", "q4_k", "q6_k", "q5_k", "iq4_nl", "iq4_xs", "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs",
        "iq2_s", "iq3_xxs", "iq3_s", "ptq1_0",
    ]
    .iter()
    .enumerate()
    {
        let Some(kind) = mlx_kind_for(dtype) else {
            continue;
        };
        let name = format!("moe:gate_up_coherent:{dtype}");
        let layout = LAYOUTS.iter().find(|l| l.name == *dtype).expect("layout");
        let cpu = cpu_matvec_for(dtype);
        let mut worst_cos_cpu = 1.0f64;
        let mut worst_rel_cpu = 0.0f64;
        let mut worst_cos_sep = 1.0f64;
        let mut worst_rel_sep = 0.0f64;
        let mut failed: Option<(&'static str, String)> = None;
        'shapes: for (si, &(m, k)) in MOE_COH_SHAPES.iter().enumerate() {
            let x = gen_x(k, 0x5EED_0001 ^ (si as u32).wrapping_mul(7919));
            let mut inter_cpu = vec![0f32; m];
            let mut inter_sep = vec![0f32; m];
            let mut inter_fused = vec![0f32; m];
            for e in 0..MOE_COH_EXPERTS {
                let w_route = MOE_COH_ROUTE_W[e];
                let sg = 0xC0DE_0000u32 ^ ((si * 97 + e * 13) as u32);
                let su = 0xBEEF_0000u32 ^ ((si * 131 + e * 17) as u32);
                let Some((wg, cpu_g)) = coh_gen_finite(layout, cpu, m, k, &x, sg) else {
                    failed = Some(("SKIP", "no-finite-reference(gate)".into()));
                    break 'shapes;
                };
                let Some((wu, cpu_u)) = coh_gen_finite(layout, cpu, m, k, &x, su) else {
                    failed = Some(("SKIP", "no-finite-reference(up)".into()));
                    break 'shapes;
                };
                // Unique cache keys per (dtype, shape, expert, gate/up).
                let base = 0x4D0E_0000 + ((di * 64 + si * 8 + e) * 2);
                let (g_key, u_key) = (base, base + 1);
                let mut sep_g = vec![0f32; m];
                let mut sep_u = vec![0f32; m];
                let mut fus_g = vec![0f32; m];
                let mut fus_u = vec![0f32; m];
                let ok_sep = cache.matvec_packed(kind, g_key, &wg, &x, &mut sep_g, m, k)
                    && cache.matvec_packed(kind, u_key, &wu, &x, &mut sep_u, m, k);
                if !ok_sep {
                    failed = Some(("KERNEL_ERR", "separate matvec returned false".into()));
                    break 'shapes;
                }
                let ok_fused = cache.matvec_gate_up_fused(
                    kind, g_key, &wg, u_key, &wu, &x, &mut fus_g, &mut fus_u, m, k,
                );
                if !ok_fused {
                    failed = Some(("KERNEL_ERR", "matvec_gate_up_fused returned false".into()));
                    break 'shapes;
                }
                for j in 0..m {
                    inter_cpu[j] += w_route * silu(cpu_g[j]) * cpu_u[j];
                    inter_sep[j] += w_route * silu(sep_g[j]) * sep_u[j];
                    inter_fused[j] += w_route * silu(fus_g[j]) * fus_u[j];
                }
            }
            let (cos_cpu, rel_cpu) = compare(&inter_fused, &inter_cpu);
            let (cos_sep, rel_sep) = compare(&inter_fused, &inter_sep);
            worst_cos_cpu = worst_cos_cpu.min(cos_cpu);
            worst_rel_cpu = worst_rel_cpu.max(rel_cpu);
            worst_cos_sep = worst_cos_sep.min(cos_sep);
            worst_rel_sep = worst_rel_sep.max(rel_sep);
        }
        if let Some((v, detail)) = failed {
            cu_emit(&name, v, &detail);
            *counts.entry(v).or_default() += 1;
            continue;
        }
        let cpu_ok = worst_cos_cpu > 0.999 && worst_rel_cpu < 0.05;
        let sep_ok = worst_cos_sep > 0.9995 && worst_rel_sep < 0.02;
        let verdict = if cpu_ok && sep_ok { "OK" } else { "MISCOMPUTE" };
        cu_emit(
            &name,
            verdict,
            &format!(
                "cos_cpu={worst_cos_cpu:.6} rel_cpu={worst_rel_cpu:.4} \
                 cos_sep={worst_cos_sep:.6} rel_sep={worst_rel_sep:.4}"
            ),
        );
        *counts.entry(verdict).or_default() += 1;
    }

    // ---- Dense f32 matvec (host-pointer reference path) ----
    {
        let (m, kd) = (MV_M, MV_K);
        let w = gen_x(m * kd, 201);
        let x = gen_x(kd, 203);
        let mut cpu = vec![0f32; m];
        ref_matvec_f32_scalar(&w, &x, &mut cpu, m, kd);
        let mut gpu = vec![0f32; m];
        match mk::matvec_f32(&w, &x, &mut gpu, m, kd) {
            Ok(()) => cu_grade("matvec:f32", &gpu, &cpu, 0.9999, 0.01, &mut counts),
            Err(e) => {
                cu_emit("matvec:f32", "KERNEL_ERR", &format!("{e:?}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
        }
    }

    // ---- RMSNorm (host-pointer reference path) ----
    {
        let rows = 4usize;
        let d = 256usize;
        let x = gen_x(rows * d, 21);
        let wv = gen_x(d, 22);
        let eps = 1e-5f32;
        let mut cpu = vec![0f32; rows * d];
        for r in 0..rows {
            let mut ss = 0.0f32;
            for i in 0..d {
                ss += x[r * d + i] * x[r * d + i];
            }
            let inv = 1.0 / (ss / d as f32 + eps).sqrt();
            for i in 0..d {
                cpu[r * d + i] = x[r * d + i] * inv * wv[i];
            }
        }
        let mut gpu = vec![0f32; rows * d];
        match mk::rmsnorm_f32(&x, &wv, &mut gpu, rows, d, eps) {
            Ok(()) => cu_grade("rmsnorm:f32", &gpu, &cpu, 0.9999, 0.01, &mut counts),
            Err(e) => {
                cu_emit("rmsnorm:f32", "KERNEL_ERR", &format!("{e:?}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
        }
    }

    // ---- P17: Gated-DeltaNet chunked-prefill recurrence (write-blind) ----
    // Metal twin of the SYCL/CUDA `ssm:delta_net` probe: head-major packed inputs
    // (q/k L2-normed per token), CPU chunked reference per head, graded against the
    // Metal kernel's per-token output AND the final recurrent state (concatenated).
    {
        const H: usize = 4;
        const T: usize = 40;
        const QK: usize = 16;
        const VD: usize = 24;
        const L0: usize = 8;
        let mut q = gen_x(H * T * QK, 71);
        let mut kk = gen_x(H * T * QK, 72);
        let v = gen_x(H * T * VD, 73);
        for row in 0..H * T {
            k::delta_net::l2norm_f32_inplace(&mut q[row * QK..(row + 1) * QK], 1e-6);
            k::delta_net::l2norm_f32_inplace(&mut kk[row * QK..(row + 1) * QK], 1e-6);
        }
        let g: Vec<f32> = gen_x(H * T, 74)
            .iter()
            .map(|x| -0.05 - 0.25 * x.abs())
            .collect();
        let beta: Vec<f32> = gen_x(H * T, 75)
            .iter()
            .map(|x| 0.1 + 0.8 * x.abs())
            .collect();
        let mut cpu_out = vec![0f32; H * T * VD];
        let mut cpu_state = vec![0f32; H * QK * VD];
        for h in 0..H {
            k::delta_net::delta_rule_prefill_chunked_with_chunk(
                &q[h * T * QK..(h + 1) * T * QK],
                &kk[h * T * QK..(h + 1) * T * QK],
                &v[h * T * VD..(h + 1) * T * VD],
                &g[h * T..(h + 1) * T],
                &beta[h * T..(h + 1) * T],
                &mut cpu_state[h * QK * VD..(h + 1) * QK * VD],
                &mut cpu_out[h * T * VD..(h + 1) * T * VD],
                T,
                QK,
                VD,
                L0,
            );
        }
        let mut gpu_out = vec![0f32; H * T * VD];
        let mut gpu_state = vec![0f32; H * QK * VD];
        match mk::delta_net_chunk_f32(
            &q,
            &kk,
            &v,
            &g,
            &beta,
            &mut gpu_state,
            &mut gpu_out,
            H,
            T,
            QK,
            VD,
            L0,
        ) {
            Ok(()) => {
                let mut gpu_all = gpu_out.clone();
                gpu_all.extend_from_slice(&gpu_state);
                let mut cpu_all = cpu_out.clone();
                cpu_all.extend_from_slice(&cpu_state);
                cu_grade(
                    "ssm:delta_net",
                    &gpu_all,
                    &cpu_all,
                    0.999,
                    0.02,
                    &mut counts,
                );
            }
            Err(e) => {
                cu_emit("ssm:delta_net", "KERNEL_ERR", &format!("{e:?}"));
                *counts.entry("KERNEL_ERR").or_default() += 1;
            }
        }
    }

    // ---- Device-resident forward kernels: RoPE / SwiGLU / embedding / flash ----
    // The Metal twins of the CUDA device-resident probes (previously ungraded by
    // ANY harness). Same geometry, CPU references, and tolerances as the CUDA
    // section, so verdicts line up across backends. These need a raw MlxStream
    // (the matvec cache owns its own private one); skip the lot if one can't be
    // created. Emits rope:f32 / silu_mul:f32 / embedding:f32 / attn:decode /
    // attn:prefill. WRITE-BLIND (authored off-Apple) — first real check is here.
    if let Some(fs) = mk::MlxStream::create(0) {
        // B2 (Kindi rmsfold): device-resident folded-projection chain
        // `mk::rmsnorm_dev_f32` → `mk::hadamard_forward` (the rotated-normed
        // activation kept resident, which the 3 qkv matvecs read) vs the CPU
        // reference `rmsnorm_f32_row` then `hadamard::hadamard_forward`. Single
        // row (decode shape). Banks the SAME `fused:rmsfold` verdict SYCL/CUDA
        // do (collect_metal_verdicts records it; on a Mac the SYCL+CUDA probes
        // SKIP → None → filtered, so only this Some persists). cos-dominant,
        // loose rel — the WHT reduction + its near-zero cancelling elements.
        {
            let name = "fused:rmsfold";
            const RK: usize = 256; // multiple of BLOCK and of 128 (PTQ1_0 alignment)
            const RBLOCK: usize = 64;
            const REPS: f32 = 1e-5;
            let x = gen_x(RK, 86);
            let wnorm = gen_x(RK, 87);
            let signs: Vec<f32> = (0..RK)
                .map(|i| {
                    if (i * 2654435761usize) & 0x10 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                })
                .collect();
            let mut xn = vec![0f32; RK];
            k::rmsnorm_f32_row(&x, &wnorm, &mut xn, REPS);
            let mut cpu = vec![0f32; RK];
            k::hadamard::hadamard_forward(&xn, &signs, RBLOCK, &mut cpu);
            match (
                mk_upload_f32(&fs, &x),
                mk_upload_f32(&fs, &wnorm),
                mk::MlxDeviceBuffer::alloc(&fs, RK * 4), // hnorm
                mk_upload_f32(&fs, &signs),
                mk::MlxDeviceBuffer::alloc(&fs, RK * 4), // y (rotated)
            ) {
                (Some(xb), Some(wnb), Some(mut hnb), Some(sgb), Some(mut yb)) => {
                    // SAFETY: five live device buffers on `fs` sized RK; each
                    // wrapper synchronizes before returning, so stage 1's hnorm is
                    // readable by stage 2 and the readback doesn't race.
                    let rms = unsafe {
                        mk::rmsnorm_dev_f32(
                            &fs,
                            xb.as_ptr() as *const f32,
                            wnb.as_ptr() as *const f32,
                            hnb.as_mut_ptr() as *mut f32,
                            1,
                            RK,
                            REPS,
                        )
                    };
                    if let Err(e) = rms {
                        cu_emit(name, "KERNEL_ERR", &format!("rmsnorm {e}"));
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    } else {
                        let had = unsafe {
                            mk::hadamard_forward(
                                &fs,
                                hnb.as_ptr() as *const f32,
                                sgb.as_ptr() as *const f32,
                                yb.as_mut_ptr() as *mut f32,
                                RK,
                                RBLOCK,
                            )
                        };
                        match had {
                            Err(e) => {
                                cu_emit(name, "KERNEL_ERR", &format!("hadamard {e}"));
                                *counts.entry("KERNEL_ERR").or_default() += 1;
                            }
                            Ok(()) => {
                                let gpu = mk_download_f32(&yb, RK);
                                let (cos, max_rel) = compare(&gpu, &cpu);
                                let key: &'static str = if cos > 0.999 && max_rel < 0.05 {
                                    "OK"
                                } else {
                                    "MISCOMPUTE"
                                };
                                *counts.entry(key).or_default() += 1;
                                cu_emit(name, key, &format!("cos={cos:.6} max_rel={max_rel:.4}"));
                            }
                        }
                    }
                }
                _ => {
                    cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
            }
        }
        // B2 (Kindi smfold): the FFN down-input chain `mk::silu_mul_f32` →
        // `mk::hadamard_forward` (the SiLU-gate product rotated, resident, which
        // the down matvec reads) vs CPU `silu_mul_f32` then `hadamard::
        // hadamard_forward`. Banks the SAME `fused:smfold` verdict SYCL/CUDA do.
        {
            let name = "fused:smfold";
            const SK: usize = 256; // d_ff stand-in: multiple of BLOCK + 128
            const SBLOCK: usize = 64;
            let gate = gen_x(SK, 88);
            let up = gen_x(SK, 89);
            let signs: Vec<f32> = (0..SK)
                .map(|i| {
                    if (i * 2654435761usize) & 0x10 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                })
                .collect();
            let mut act = vec![0f32; SK];
            k::silu_mul_f32(&gate, &up, &mut act);
            let mut cpu = vec![0f32; SK];
            k::hadamard::hadamard_forward(&act, &signs, SBLOCK, &mut cpu);
            match (
                mk_upload_f32(&fs, &gate),
                mk_upload_f32(&fs, &up),
                mk::MlxDeviceBuffer::alloc(&fs, SK * 4), // act (silu product)
                mk_upload_f32(&fs, &signs),
                mk::MlxDeviceBuffer::alloc(&fs, SK * 4), // y (rotated down input)
            ) {
                (Some(gb), Some(ub), Some(mut ab), Some(sgb), Some(mut yb)) => {
                    // SAFETY: five live device buffers on `fs` sized SK; each
                    // wrapper synchronizes before returning, so the silu product is
                    // readable by the Hadamard and the readback doesn't race.
                    let silu = unsafe {
                        mk::silu_mul_f32(
                            &fs,
                            gb.as_ptr() as *const f32,
                            ub.as_ptr() as *const f32,
                            ab.as_mut_ptr() as *mut f32,
                            SK,
                        )
                    };
                    if let Err(e) = silu {
                        cu_emit(name, "KERNEL_ERR", &format!("silu_mul {e}"));
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    } else {
                        let had = unsafe {
                            mk::hadamard_forward(
                                &fs,
                                ab.as_ptr() as *const f32,
                                sgb.as_ptr() as *const f32,
                                yb.as_mut_ptr() as *mut f32,
                                SK,
                                SBLOCK,
                            )
                        };
                        match had {
                            Err(e) => {
                                cu_emit(name, "KERNEL_ERR", &format!("hadamard {e}"));
                                *counts.entry("KERNEL_ERR").or_default() += 1;
                            }
                            Ok(()) => {
                                let gpu = mk_download_f32(&yb, SK);
                                let (cos, max_rel) = compare(&gpu, &cpu);
                                let key: &'static str = if cos > 0.999 && max_rel < 0.05 {
                                    "OK"
                                } else {
                                    "MISCOMPUTE"
                                };
                                *counts.entry(key).or_default() += 1;
                                cu_emit(name, key, &format!("cos={cos:.6} max_rel={max_rel:.4}"));
                            }
                        }
                    }
                }
                _ => {
                    cu_emit(name, "KERNEL_ERR", "device-alloc-failed");
                    *counts.entry("KERNEL_ERR").or_default() += 1;
                }
            }
        }
        // RoPE
        {
            let n_heads = 8usize;
            let head_dim = 64usize;
            let pos = 37usize;
            let qk = gen_x(n_heads * head_dim, 31);
            let inv_freq: Vec<f32> = (0..head_dim / 2)
                .map(|j| (10000f32).powf(-2.0 * j as f32 / head_dim as f32))
                .collect();
            let mut cpu = qk.clone();
            ref_rope(&mut cpu, n_heads, head_dim, pos, &inv_freq);
            if let (Some(mut qb), Some(fb)) =
                (mk_upload_f32(&fs, &qk), mk_upload_f32(&fs, &inv_freq))
            {
                // SAFETY: qb/fb are live device f32 buffers on `fs`.
                let res = unsafe {
                    mk::rope_f32(
                        &fs,
                        qb.as_mut_ptr() as *mut f32,
                        n_heads,
                        head_dim,
                        pos,
                        fb.as_ptr() as *const f32,
                    )
                };
                match res {
                    Ok(()) => cu_grade(
                        "rope:f32",
                        &mk_download_f32(&qb, n_heads * head_dim),
                        &cpu,
                        0.9999,
                        0.01,
                        &mut counts,
                    ),
                    Err(e) => {
                        cu_emit("rope:f32", "KERNEL_ERR", &format!("{e:?}"));
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                }
            }
        }

        // SwiGLU (silu(x) * y)
        {
            let n = 4096usize;
            let x = gen_x(n, 41);
            let y = gen_x(n, 43);
            let cpu = ref_silu_mul(&x, &y);
            if let (Some(xb), Some(yb), Some(mut ob)) = (
                mk_upload_f32(&fs, &x),
                mk_upload_f32(&fs, &y),
                mk::MlxDeviceBuffer::alloc(&fs, n * 4),
            ) {
                // SAFETY: three live device f32 buffers of length n on `fs`.
                let res = unsafe {
                    mk::silu_mul_f32(
                        &fs,
                        xb.as_ptr() as *const f32,
                        yb.as_ptr() as *const f32,
                        ob.as_mut_ptr() as *mut f32,
                        n,
                    )
                };
                match res {
                    Ok(()) => cu_grade(
                        "silu_mul:f32",
                        &mk_download_f32(&ob, n),
                        &cpu,
                        0.9999,
                        0.01,
                        &mut counts,
                    ),
                    Err(e) => {
                        cu_emit("silu_mul:f32", "KERNEL_ERR", &format!("{e:?}"));
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                }
            }
        }

        // Embedding lookup (device ids; row < 0 ⇒ zeros)
        {
            let vocab = 100usize;
            let d = 128usize;
            let table = gen_x(vocab * d, 51);
            let ids: Vec<i32> = [5i32, 0, 99, -1, 42].to_vec();
            let n_ids = ids.len();
            let mut cpu = vec![0f32; n_ids * d];
            for (i, &row) in ids.iter().enumerate() {
                if row >= 0 {
                    cpu[i * d..(i + 1) * d]
                        .copy_from_slice(&table[row as usize * d..(row as usize + 1) * d]);
                }
            }
            let id_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, n_ids * 4) };
            if let (Some(tb), Some(ib), Some(mut ob)) = (
                mk_upload_f32(&fs, &table),
                mk::MlxDeviceBuffer::from_host(&fs, id_bytes),
                mk::MlxDeviceBuffer::alloc(&fs, n_ids * d * 4),
            ) {
                // SAFETY: table [vocab*d] f32, ids [n_ids] i32, out [n_ids*d]
                // f32, all live device buffers on `fs`.
                let res = unsafe {
                    mk::embedding_lookup_f32(
                        &fs,
                        tb.as_ptr() as *const f32,
                        ib.as_ptr() as *const std::os::raw::c_int,
                        ob.as_mut_ptr() as *mut f32,
                        n_ids,
                        d,
                    )
                };
                match res {
                    Ok(()) => cu_grade(
                        "embedding:f32",
                        &mk_download_f32(&ob, n_ids * d),
                        &cpu,
                        0.99999,
                        0.0001,
                        &mut counts,
                    ),
                    Err(e) => {
                        cu_emit("embedding:f32", "KERNEL_ERR", &format!("{e:?}"));
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                }
            }
        }

        // FlashAttention decode + prefill (f32). Each kernel runs THREE cases
        // folded into its single verdict: passthrough (window=0/softcap=0 — must
        // stay bit-identical), a sliding-window case, and the Gemma2 softcap (50.0).
        // The CPU reference applies the SAME (window, softcap) via the fused
        // `gqa_attention_flash_{decode,prefill}_capped_windowed`, so a kernel that
        // ignores either uniform fails the verdict (fail-closed). WRITE-BLIND here
        // (Metal is Apple-only) — validated on-device later via `--metal-parity`.
        {
            let (n_heads, n_kv_heads, head_dim, max_ctx, kv_len) =
                (8usize, 2usize, 64usize, 128usize, 40usize);
            let q = gen_x(n_heads * head_dim, 61);
            let kc = gen_x(n_kv_heads * max_ctx * head_dim, 63);
            let vc = gen_x(n_kv_heads * max_ctx * head_dim, 67);
            // kv_len=40 ⇒ window=16 genuinely trims to the last 16 cached positions.
            let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
            if let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
                mk_upload_f32(&fs, &q),
                mk_upload_f32(&fs, &kc),
                mk_upload_f32(&fs, &vc),
                mk::MlxDeviceBuffer::alloc(&fs, n_heads * head_dim * 4),
            ) {
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in dec_cases {
                    let mut cpu = vec![0f32; n_heads * head_dim];
                    k::gqa_attention_flash_decode_capped_windowed(
                        &q,
                        &kc,
                        &vc,
                        &mut cpu,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: q/out [n_heads*head_dim], k/v [n_kv_heads*max_ctx*
                    // head_dim] device f32 on `fs`.
                    let res = unsafe {
                        mk::flash_attn_decode_f32(
                            &fs,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr() as *const f32,
                            vb.as_ptr() as *const f32,
                            ob.as_mut_ptr() as *mut f32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_len,
                            window as i32,
                            softcap,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e:?}"));
                        break;
                    }
                    let (cos, max_rel) = compare(&mk_download_f32(&ob, n_heads * head_dim), &cpu);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                match err {
                    Some(e) => {
                        cu_emit("attn:decode", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.02 {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            "attn:decode",
                            key,
                            &format!(
                                "cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50)"
                            ),
                        );
                    }
                }
            }

            // attn:paged_decode_mlx (GPU paged attention, Phase F): the Metal
            // block-table flash-decode graded vs the SAME CPU reference, with a
            // SCATTERED block table so the page indirection is genuinely
            // exercised (the Phase A/E/F geometry). WRITE-BLIND here (Metal is
            // Apple-only) — validated on-device later via `--metal-parity`.
            {
                let (nh_p, nkv_p, hd_p, kvlen_p) = (8usize, 2usize, 64usize, 40usize);
                let (layer_idx, n_layers, page_size) = (1usize, 3usize, 16usize);
                let max_ctx_p = kvlen_p; // CPU reference attends [0, kv_len)
                let num_blocks = kvlen_p.div_ceil(page_size); // ceil(40/16) = 3
                let total_pages = 8usize;
                // Scattered logical-block -> physical-page map (distinct pages).
                let block_table: Vec<i32> = (0..num_blocks)
                    .map(|i| ((i * 3 + 2) % total_pages) as i32)
                    .collect();
                let qd = gen_x(nh_p * hd_p, 61);
                let kcd = gen_x(nkv_p * max_ctx_p * hd_p, 63);
                let vcd = gen_x(nkv_p * max_ctx_p * hd_p, 67);
                // Scatter (t, h) K/V into the physical page the block table points
                // at, byte-identical to the host `PagedKvStore` geometry.
                let head_stride = page_size * hd_p;
                let kv_stride = nkv_p * head_stride;
                let layer_stride = 2 * kv_stride;
                let page_stride = n_layers * layer_stride;
                let mut pool = vec![0f32; total_pages * page_stride];
                for t in 0..kvlen_p {
                    let page = block_table[t / page_size] as usize;
                    let in_page = t % page_size;
                    for h in 0..nkv_p {
                        let src = (h * max_ctx_p + t) * hd_p;
                        let base = page * page_stride
                            + layer_idx * layer_stride
                            + h * head_stride
                            + in_page * hd_p;
                        pool[base..base + hd_p].copy_from_slice(&kcd[src..src + hd_p]);
                        pool[base + kv_stride..base + kv_stride + hd_p]
                            .copy_from_slice(&vcd[src..src + hd_p]);
                    }
                }
                let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
                if let (Some(qb), Some(poolb), Some(btb), Some(mut ob)) = (
                    mk_upload_f32(&fs, &qd),
                    mk_upload_f32(&fs, &pool),
                    mk_upload_i32(&fs, &block_table),
                    mk::MlxDeviceBuffer::alloc(&fs, nh_p * hd_p * 4),
                ) {
                    let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                    let mut err: Option<String> = None;
                    for (window, softcap) in dec_cases {
                        let mut cpu = vec![0f32; nh_p * hd_p];
                        k::gqa_attention_flash_decode_capped_windowed(
                            &qd,
                            &kcd,
                            &vcd,
                            &mut cpu,
                            nh_p,
                            nkv_p,
                            hd_p,
                            max_ctx_p,
                            kvlen_p,
                            window as usize,
                            softcap,
                        );
                        // SAFETY: q/out [nh*hd] f32; pool = the slab; block_table =
                        // [num_blocks] i32 — all device buffers on `fs`.
                        let res = unsafe {
                            mk::flash_attn_decode_paged_f32(
                                &fs,
                                qb.as_ptr() as *const f32,
                                poolb.as_ptr() as *const f32,
                                btb.as_ptr() as *const i32,
                                ob.as_mut_ptr() as *mut f32,
                                nh_p,
                                nkv_p,
                                hd_p,
                                layer_idx,
                                n_layers,
                                page_size,
                                kvlen_p,
                                window as i32,
                                softcap,
                            )
                        };
                        if let Err(e) = res {
                            err = Some(format!("{e:?}"));
                            break;
                        }
                        let (cos, max_rel) = compare(&mk_download_f32(&ob, nh_p * hd_p), &cpu);
                        worst_cos = worst_cos.min(cos);
                        worst_rel = worst_rel.max(max_rel);
                    }
                    match err {
                        Some(e) => {
                            cu_emit("attn:paged_decode_mlx", "KERNEL_ERR", &e);
                            *counts.entry("KERNEL_ERR").or_default() += 1;
                        }
                        None => {
                            let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.02 {
                                "OK"
                            } else {
                                "MISCOMPUTE"
                            };
                            *counts.entry(key).or_default() += 1;
                            cu_emit(
                                "attn:paged_decode_mlx",
                                key,
                                &format!(
                                    "cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50)"
                                ),
                            );
                        }
                    }
                }
            }

            let (kv_base, n_new) = (10usize, 6usize);
            let qp = gen_x(n_new * n_heads * head_dim, 71);
            // Prefill queries reach abs pos 15, so window=4 genuinely trims.
            let pre_cases: [(u32, f32); 3] = [(0, 0.0), (4, 0.0), (0, 50.0)];
            if let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
                mk_upload_f32(&fs, &qp),
                mk_upload_f32(&fs, &kc),
                mk_upload_f32(&fs, &vc),
                mk::MlxDeviceBuffer::alloc(&fs, n_new * n_heads * head_dim * 4),
            ) {
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in pre_cases {
                    let mut cpu_p = vec![0f32; n_new * n_heads * head_dim];
                    k::gqa_attention_flash_prefill_capped_windowed(
                        &qp,
                        &kc,
                        &vc,
                        &mut cpu_p,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_base,
                        n_new,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: q/out [n_new*n_heads*head_dim], k/v caches device f32.
                    let res = unsafe {
                        mk::flash_attn_prefill_f32(
                            &fs,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr() as *const f32,
                            vb.as_ptr() as *const f32,
                            ob.as_mut_ptr() as *mut f32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_base,
                            n_new,
                            window as i32,
                            softcap,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e:?}"));
                        break;
                    }
                    let (cos, max_rel) =
                        compare(&mk_download_f32(&ob, n_new * n_heads * head_dim), &cpu_p);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                match err {
                    Some(e) => {
                        cu_emit("attn:prefill", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.02 {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            "attn:prefill",
                            key,
                            &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa4+cap50)"),
                        );
                    }
                }
            }
        }

        // ---- Quantized-KV FlashAttention decode + prefill ----
        // Metal twins of the CUDA quant-KV flash probes, with the IDENTICAL
        // SAME-QUANT reference: quantize K/V to each format's block layout,
        // dequantize the exact packed bytes on the CPU, run the f32 flash
        // reference on THAT — so the probe measures kernel correctness, not KV
        // quantization loss (a full-precision ref would false-flag correct
        // kernels on relative error). Same QUANT_KV_FORMATS set + per-format
        // tolerances as CUDA. Previously ungraded on Metal.
        {
            let (n_heads, n_kv_heads, head_dim, max_ctx, kv_len) =
                (8usize, 2usize, 64usize, 128usize, 40usize);
            let (kv_base, n_new) = (10usize, 6usize);
            let q = gen_x(n_heads * head_dim, 61);
            let kc = gen_x(n_kv_heads * max_ctx * head_dim, 63);
            let vc = gen_x(n_kv_heads * max_ctx * head_dim, 67);
            let qp = gen_x(n_new * n_heads * head_dim, 71);
            // Decode reads kv_len rows; prefill reads kv_base+n_new. Quantize up
            // to the larger so one packed cache serves both readers.
            let upto = kv_len.max(kv_base + n_new);
            for fmt in QUANT_KV_FORMATS {
                let dname = format!("attn:decode_{}", fmt.name);
                let pname = format!("attn:prefill_{}", fmt.name);
                if head_dim % fmt.block_elems != 0 {
                    cu_emit(&dname, "SKIP", "head-dim-not-block-aligned");
                    cu_emit(&pname, "SKIP", "head-dim-not-block-aligned");
                    *counts.entry("SKIP").or_default() += 2;
                    continue;
                }
                let kp = quantize_kv_cache(fmt, &kc, n_kv_heads, head_dim, max_ctx, upto);
                let vp = quantize_kv_cache(fmt, &vc, n_kv_heads, head_dim, max_ctx, upto);
                let kc_dq = dequant_kv_cache(fmt, &kp, n_kv_heads, head_dim, max_ctx, upto);
                let vc_dq = dequant_kv_cache(fmt, &vp, n_kv_heads, head_dim, max_ctx, upto);

                // decode — fold passthrough + sliding-window (kv_len=40 ⇒ window=16
                // trims) + Gemma2 soft-cap into the one `attn:decode_<fmt>` verdict,
                // via the `_capped_windowed` f32 ref on the dequantized cache (at
                // (0,0.0) it equals `ref_flash_decode`).
                if let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
                    mk_upload_f32(&fs, &q),
                    mk::MlxDeviceBuffer::from_host(&fs, &kp),
                    mk::MlxDeviceBuffer::from_host(&fs, &vp),
                    mk::MlxDeviceBuffer::alloc(&fs, n_heads * head_dim * 4),
                ) {
                    let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
                    let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                    let mut err: Option<String> = None;
                    for (window, softcap) in dec_cases {
                        let mut cpu_dec = vec![0f32; n_heads * head_dim];
                        k::gqa_attention_flash_decode_capped_windowed(
                            &q,
                            &kc_dq,
                            &vc_dq,
                            &mut cpu_dec,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_len,
                            window as usize,
                            softcap,
                        );
                        // SAFETY: q/out F32 [n_heads*head_dim]; k/v packed device
                        // buffers [n_kv_heads*max_ctx*bytes_per_row] on `fs`.
                        let res = unsafe {
                            let q = qb.as_ptr() as *const f32;
                            let k = kb.as_ptr();
                            let v = vb.as_ptr();
                            let o = ob.as_mut_ptr() as *mut f32;
                            match fmt.name {
                                "mxfp4" => mk::flash_attn_decode_mxfp4(
                                    &fs,
                                    q,
                                    k,
                                    v,
                                    o,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    max_ctx,
                                    kv_len,
                                    window as i32,
                                    softcap,
                                ),
                                "mxfp6" => mk::flash_attn_decode_mxfp6(
                                    &fs,
                                    q,
                                    k,
                                    v,
                                    o,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    max_ctx,
                                    kv_len,
                                    window as i32,
                                    softcap,
                                ),
                                "mxfp8" => mk::flash_attn_decode_mxfp8(
                                    &fs,
                                    q,
                                    k,
                                    v,
                                    o,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    max_ctx,
                                    kv_len,
                                    window as i32,
                                    softcap,
                                ),
                                "nvfp4" => mk::flash_attn_decode_nvfp4(
                                    &fs,
                                    q,
                                    k,
                                    v,
                                    o,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    max_ctx,
                                    kv_len,
                                    window as i32,
                                    softcap,
                                ),
                                "q4_0" => mk::flash_attn_decode_q4_0(
                                    &fs,
                                    q,
                                    k,
                                    v,
                                    o,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    max_ctx,
                                    kv_len,
                                    window as i32,
                                    softcap,
                                ),
                                _ => unreachable!(),
                            }
                        };
                        if let Err(e) = res {
                            err = Some(format!("{e:?}"));
                            break;
                        }
                        let (cos, max_rel) =
                            compare(&mk_download_f32(&ob, n_heads * head_dim), &cpu_dec);
                        worst_cos = worst_cos.min(cos);
                        worst_rel = worst_rel.max(max_rel);
                    }
                    match err {
                        Some(e) => {
                            cu_emit(&dname, "KERNEL_ERR", &e);
                            *counts.entry("KERNEL_ERR").or_default() += 1;
                        }
                        None => {
                            let key: &'static str =
                                if worst_cos > fmt.cos_min && worst_rel < fmt.rel_max {
                                    "OK"
                                } else {
                                    "MISCOMPUTE"
                                };
                            *counts.entry(key).or_default() += 1;
                            cu_emit(
                                &dname,
                                key,
                                &format!(
                                    "cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50)"
                                ),
                            );
                        }
                    }
                }

                // prefill — queries reach abs pos 15, so window=4 genuinely trims.
                if let (Some(qb), Some(kb), Some(vb), Some(mut ob)) = (
                    mk_upload_f32(&fs, &qp),
                    mk::MlxDeviceBuffer::from_host(&fs, &kp),
                    mk::MlxDeviceBuffer::from_host(&fs, &vp),
                    mk::MlxDeviceBuffer::alloc(&fs, n_new * n_heads * head_dim * 4),
                ) {
                    let pre_cases: [(u32, f32); 3] = [(0, 0.0), (4, 0.0), (0, 50.0)];
                    let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                    let mut err: Option<String> = None;
                    for (window, softcap) in pre_cases {
                        let mut cpu_pre = vec![0f32; n_new * n_heads * head_dim];
                        k::gqa_attention_flash_prefill_capped_windowed(
                            &qp,
                            &kc_dq,
                            &vc_dq,
                            &mut cpu_pre,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_base,
                            n_new,
                            window as usize,
                            softcap,
                        );
                        // SAFETY: q/out F32 [n_new*n_heads*head_dim]; k/v packed as above.
                        let res = unsafe {
                            let q = qb.as_ptr() as *const f32;
                            let k = kb.as_ptr();
                            let v = vb.as_ptr();
                            let o = ob.as_mut_ptr() as *mut f32;
                            match fmt.name {
                                "mxfp4" => mk::flash_attn_prefill_mxfp4(
                                    &fs,
                                    q,
                                    k,
                                    v,
                                    o,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    max_ctx,
                                    kv_base,
                                    n_new,
                                    window as i32,
                                    softcap,
                                ),
                                "mxfp6" => mk::flash_attn_prefill_mxfp6(
                                    &fs,
                                    q,
                                    k,
                                    v,
                                    o,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    max_ctx,
                                    kv_base,
                                    n_new,
                                    window as i32,
                                    softcap,
                                ),
                                "mxfp8" => mk::flash_attn_prefill_mxfp8(
                                    &fs,
                                    q,
                                    k,
                                    v,
                                    o,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    max_ctx,
                                    kv_base,
                                    n_new,
                                    window as i32,
                                    softcap,
                                ),
                                "nvfp4" => mk::flash_attn_prefill_nvfp4(
                                    &fs,
                                    q,
                                    k,
                                    v,
                                    o,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    max_ctx,
                                    kv_base,
                                    n_new,
                                    window as i32,
                                    softcap,
                                ),
                                "q4_0" => mk::flash_attn_prefill_q4_0(
                                    &fs,
                                    q,
                                    k,
                                    v,
                                    o,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    max_ctx,
                                    kv_base,
                                    n_new,
                                    window as i32,
                                    softcap,
                                ),
                                _ => unreachable!(),
                            }
                        };
                        if let Err(e) = res {
                            err = Some(format!("{e:?}"));
                            break;
                        }
                        let (cos, max_rel) =
                            compare(&mk_download_f32(&ob, n_new * n_heads * head_dim), &cpu_pre);
                        worst_cos = worst_cos.min(cos);
                        worst_rel = worst_rel.max(max_rel);
                    }
                    match err {
                        Some(e) => {
                            cu_emit(&pname, "KERNEL_ERR", &e);
                            *counts.entry("KERNEL_ERR").or_default() += 1;
                        }
                        None => {
                            let key: &'static str =
                                if worst_cos > fmt.cos_min && worst_rel < fmt.rel_max {
                                    "OK"
                                } else {
                                    "MISCOMPUTE"
                                };
                            *counts.entry(key).or_default() += 1;
                            cu_emit(
                                &pname,
                                key,
                                &format!(
                                    "cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa4+cap50)"
                                ),
                            );
                        }
                    }
                }
            }
        }

        // ---- Q8_0 KV FlashAttention decode + prefill (per-row-scale layout) ----
        // Metal twin of the CUDA Q8_0 KV probe: plain i8 slab + separate per-row
        // f32 scales, same-quant reference. Reuses the forward-pass MlxStream.
        {
            let (n_heads, n_kv_heads, head_dim, max_ctx, kv_len) =
                (8usize, 2usize, 64usize, 128usize, 40usize);
            let (kv_base, n_new) = (10usize, 6usize);
            let q = gen_x(n_heads * head_dim, 61);
            let kc = gen_x(n_kv_heads * max_ctx * head_dim, 63);
            let vc = gen_x(n_kv_heads * max_ctx * head_dim, 67);
            let qp = gen_x(n_new * n_heads * head_dim, 71);
            let upto = kv_len.max(kv_base + n_new);
            let (kslab, ksc) = quantize_kv_q8_0(&kc, n_kv_heads, head_dim, max_ctx, upto);
            let (vslab, vsc) = quantize_kv_q8_0(&vc, n_kv_heads, head_dim, max_ctx, upto);
            let kdq = dequant_kv_q8_0(&kslab, &ksc, n_kv_heads, head_dim, max_ctx, upto);
            let vdq = dequant_kv_q8_0(&vslab, &vsc, n_kv_heads, head_dim, max_ctx, upto);
            // decode — fold the three (window, softcap) cases into one verdict, with
            // the `_capped_windowed` f32 ref on the dequantized slab (at (0,0.0) it
            // equals `ref_flash_decode`). kv_len=40 ⇒ window=16 trims.
            if let (Some(qb), Some(kb), Some(vb), Some(ksb), Some(vsb), Some(mut ob)) = (
                mk_upload_f32(&fs, &q),
                mk::MlxDeviceBuffer::from_host(&fs, i8_as_bytes(&kslab)),
                mk::MlxDeviceBuffer::from_host(&fs, i8_as_bytes(&vslab)),
                mk_upload_f32(&fs, &ksc),
                mk_upload_f32(&fs, &vsc),
                mk::MlxDeviceBuffer::alloc(&fs, n_heads * head_dim * 4),
            ) {
                let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in dec_cases {
                    let mut cpu_dec = vec![0f32; n_heads * head_dim];
                    k::gqa_attention_flash_decode_capped_windowed(
                        &q,
                        &kdq,
                        &vdq,
                        &mut cpu_dec,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: q/out F32; k/v i8 slabs; k/v scales F32 — all live
                    // device buffers on `fs`.
                    let res = unsafe {
                        mk::flash_attn_decode_q8_0(
                            &fs,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr(),
                            vb.as_ptr(),
                            ksb.as_ptr() as *const f32,
                            vsb.as_ptr() as *const f32,
                            ob.as_mut_ptr() as *mut f32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_len,
                            window as i32,
                            softcap,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e:?}"));
                        break;
                    }
                    let (cos, max_rel) =
                        compare(&mk_download_f32(&ob, n_heads * head_dim), &cpu_dec);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                match err {
                    Some(e) => {
                        cu_emit("attn:decode_q8_0", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.05 {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            "attn:decode_q8_0",
                            key,
                            &format!(
                                "cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50)"
                            ),
                        );
                    }
                }
            }
            // prefill — queries reach abs pos 15, so window=4 genuinely trims.
            if let (Some(qb), Some(kb), Some(vb), Some(ksb), Some(vsb), Some(mut ob)) = (
                mk_upload_f32(&fs, &qp),
                mk::MlxDeviceBuffer::from_host(&fs, i8_as_bytes(&kslab)),
                mk::MlxDeviceBuffer::from_host(&fs, i8_as_bytes(&vslab)),
                mk_upload_f32(&fs, &ksc),
                mk_upload_f32(&fs, &vsc),
                mk::MlxDeviceBuffer::alloc(&fs, n_new * n_heads * head_dim * 4),
            ) {
                let pre_cases: [(u32, f32); 3] = [(0, 0.0), (4, 0.0), (0, 50.0)];
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in pre_cases {
                    let mut cpu_pre = vec![0f32; n_new * n_heads * head_dim];
                    k::gqa_attention_flash_prefill_capped_windowed(
                        &qp,
                        &kdq,
                        &vdq,
                        &mut cpu_pre,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_base,
                        n_new,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: as the decode arm, with q/out sized for n_new queries.
                    let res = unsafe {
                        mk::flash_attn_prefill_q8_0(
                            &fs,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr(),
                            vb.as_ptr(),
                            ksb.as_ptr() as *const f32,
                            vsb.as_ptr() as *const f32,
                            ob.as_mut_ptr() as *mut f32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_base,
                            n_new,
                            window as i32,
                            softcap,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e:?}"));
                        break;
                    }
                    let (cos, max_rel) =
                        compare(&mk_download_f32(&ob, n_new * n_heads * head_dim), &cpu_pre);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                match err {
                    Some(e) => {
                        cu_emit("attn:prefill_q8_0", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.05 {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            "attn:prefill_q8_0",
                            key,
                            &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa4+cap50)"),
                        );
                    }
                }
            }
        }

        // ---- TQ (TurboQuant) KV FlashAttention decode + prefill ----
        // Metal twin of the CUDA TQ probe: WHT-packed slab + per-row scales +
        // `bits`, same-quant reference at TQ_PROBE_BITS. Reuses the MlxStream.
        {
            let (n_heads, n_kv_heads, head_dim, max_ctx, kv_len) =
                (8usize, 2usize, 64usize, 128usize, 40usize);
            let (kv_base, n_new) = (10usize, 6usize);
            let bits = TQ_PROBE_BITS;
            let q = gen_x(n_heads * head_dim, 61);
            let kc = gen_x(n_kv_heads * max_ctx * head_dim, 63);
            let vc = gen_x(n_kv_heads * max_ctx * head_dim, 67);
            let qp = gen_x(n_new * n_heads * head_dim, 71);
            let upto = kv_len.max(kv_base + n_new);
            let (kslab, ksc) = quantize_kv_tq(&kc, bits, n_kv_heads, head_dim, max_ctx, upto);
            let (vslab, vsc) = quantize_kv_tq(&vc, bits, n_kv_heads, head_dim, max_ctx, upto);
            let kdq = dequant_kv_tq(&kslab, &ksc, bits, n_kv_heads, head_dim, max_ctx, upto);
            let vdq = dequant_kv_tq(&vslab, &vsc, bits, n_kv_heads, head_dim, max_ctx, upto);
            // decode — fold the three (window, softcap) cases into one verdict, with
            // the `_capped_windowed` f32 ref on the dequantized slab (at (0,0.0) it
            // equals `ref_flash_decode`). kv_len=40 ⇒ window=16 trims.
            if let (Some(qb), Some(kb), Some(vb), Some(ksb), Some(vsb), Some(mut ob)) = (
                mk_upload_f32(&fs, &q),
                mk::MlxDeviceBuffer::from_host(&fs, &kslab),
                mk::MlxDeviceBuffer::from_host(&fs, &vslab),
                mk_upload_f32(&fs, &ksc),
                mk_upload_f32(&fs, &vsc),
                mk::MlxDeviceBuffer::alloc(&fs, n_heads * head_dim * 4),
            ) {
                let dec_cases: [(u32, f32); 3] = [(0, 0.0), (16, 0.0), (0, 50.0)];
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in dec_cases {
                    let mut cpu_dec = vec![0f32; n_heads * head_dim];
                    k::gqa_attention_flash_decode_capped_windowed(
                        &q,
                        &kdq,
                        &vdq,
                        &mut cpu_dec,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_len,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: q/out F32; k/v packed TQ slabs; k/v scales F32 — live
                    // device buffers on `fs`.
                    let res = unsafe {
                        mk::flash_attn_decode_tq(
                            &fs,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr(),
                            vb.as_ptr(),
                            ksb.as_ptr() as *const f32,
                            vsb.as_ptr() as *const f32,
                            bits as u32,
                            ob.as_mut_ptr() as *mut f32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_len,
                            window as i32,
                            softcap,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e:?}"));
                        break;
                    }
                    let (cos, max_rel) =
                        compare(&mk_download_f32(&ob, n_heads * head_dim), &cpu_dec);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                match err {
                    Some(e) => {
                        cu_emit("attn:decode_tq", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.05 {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            "attn:decode_tq",
                            key,
                            &format!(
                                "cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa16+cap50)"
                            ),
                        );
                    }
                }
            }
            // prefill — queries reach abs pos 15, so window=4 genuinely trims.
            if let (Some(qb), Some(kb), Some(vb), Some(ksb), Some(vsb), Some(mut ob)) = (
                mk_upload_f32(&fs, &qp),
                mk::MlxDeviceBuffer::from_host(&fs, &kslab),
                mk::MlxDeviceBuffer::from_host(&fs, &vslab),
                mk_upload_f32(&fs, &ksc),
                mk_upload_f32(&fs, &vsc),
                mk::MlxDeviceBuffer::alloc(&fs, n_new * n_heads * head_dim * 4),
            ) {
                let pre_cases: [(u32, f32); 3] = [(0, 0.0), (4, 0.0), (0, 50.0)];
                let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
                let mut err: Option<String> = None;
                for (window, softcap) in pre_cases {
                    let mut cpu_pre = vec![0f32; n_new * n_heads * head_dim];
                    k::gqa_attention_flash_prefill_capped_windowed(
                        &qp,
                        &kdq,
                        &vdq,
                        &mut cpu_pre,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        max_ctx,
                        kv_base,
                        n_new,
                        window as usize,
                        softcap,
                    );
                    // SAFETY: as the decode arm, q/out sized for n_new queries.
                    let res = unsafe {
                        mk::flash_attn_prefill_tq(
                            &fs,
                            qb.as_ptr() as *const f32,
                            kb.as_ptr(),
                            vb.as_ptr(),
                            ksb.as_ptr() as *const f32,
                            vsb.as_ptr() as *const f32,
                            bits as u32,
                            ob.as_mut_ptr() as *mut f32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            max_ctx,
                            kv_base,
                            n_new,
                            window as i32,
                            softcap,
                        )
                    };
                    if let Err(e) = res {
                        err = Some(format!("{e:?}"));
                        break;
                    }
                    let (cos, max_rel) =
                        compare(&mk_download_f32(&ob, n_new * n_heads * head_dim), &cpu_pre);
                    worst_cos = worst_cos.min(cos);
                    worst_rel = worst_rel.max(max_rel);
                }
                match err {
                    Some(e) => {
                        cu_emit("attn:prefill_tq", "KERNEL_ERR", &e);
                        *counts.entry("KERNEL_ERR").or_default() += 1;
                    }
                    None => {
                        let key: &'static str = if worst_cos > 0.999 && worst_rel < 0.05 {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        };
                        *counts.entry(key).or_default() += 1;
                        cu_emit(
                            "attn:prefill_tq",
                            key,
                            &format!("cos={worst_cos:.6} max_rel={worst_rel:.4} (pass+swa4+cap50)"),
                        );
                    }
                }
            }
        }

        // ---- Feature 1c: device-resident DECODE attention block ----
        // The orchestration probe (Metal twin of the SYCL `probe_decode_block`):
        // the WHOLE per-layer decode attention chain in ONE command buffer
        // (rsl_mlx_decode_attn_block_f32) vs a CPU reference computing the
        // identical sequence on identical inputs. The individual kernels (matvec /
        // flash / rmsnorm / rope) are already covered above, so this validates the
        // CHAINING, the f32-activation residency, and the F32 KV-mirror
        // scatter/read. The MLX mirror is F32 (unlike the SYCL block's f16
        // mirror), so the chain is bit-exact to the CPU reference up to float
        // reduction order — no f16 rounding anywhere. Q4_K weights, a small
        // realistic shape, a short pre-seeded KV history (so the flash spans
        // multiple positions). Same loose gate as the SYCL decode-block probe
        // (cos > 0.995, max_rel < 0.10) — the f32 mirror only makes passing
        // easier, so this won't false-pass a broken kernel.
        //
        // Like the SYCL probe, this exercises the FFN-INCLUSIVE path: it supplies
        // the dense SwiGLU FFN weights (gate/up/down) so the block runs the whole
        // dense layer on-device, and grades the FINAL `hidden` (attention + FFN
        // residual) vs a CPU reference computing attention AND the same SwiGLU FFN.
        {
            const HEAD_DIM: usize = 128;
            const N_HEADS: usize = 8;
            const N_KV: usize = 2;
            const D_MODEL: usize = 1024;
            const D_FF: usize = 2048; // SwiGLU FFN inner dim (256-aligned for Q4_K)
            const MAX_CTX: usize = 64;
            const POS: usize = 5; // 5 seeded history rows + this token => kv_len = 6
            const EPS: f32 = 1e-5;
            const THETA: f32 = 10000.0;
            let name = "attn:dev_resident_block_mlx";
            let d_q = N_HEADS * HEAD_DIM;
            let d_kv = N_KV * HEAD_DIM;
            let half = HEAD_DIM / 2;
            let kv_len = POS + 1;
            const MLX_DEV_WINDOW: usize = 3;
            let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
            // Set on the FIRST non-OK outcome, which ends both loops.
            let mut early: Option<(&'static str, String)> = None;
            let saved_mask = mk::fast_mask();
            // Two variants drive the ONE verdict: 0 = Llama-style (Q4_K everywhere, no
            // head norm, no bias); 1 = Qwen-style — the Qwen3 per-head q / k RMSNorm,
            // q / k / v biases (Qwen1.5 / 2), and the formats a Q4_K_M / legacy model
            // mixes in (k Q4_0, v and down Q6_K, up Q8_0), each through the block's
            // format-code table (`mlx_block_matvec_kernel`).
            for variant in 0..2u32 {
                if early.is_some() {
                    break;
                }
                let qwen = variant == 1;
                // (format, block code) of q, k, v, o, gate, up, down — the same synthesis +
                // CPU matvec the matvec probes use, so the per-row dequant matches the kernel.
                // Wq [d_q x D_MODEL], Wk/Wv [d_kv x D_MODEL], Wo [D_MODEL x d_q],
                // Wgate/Wup [D_FF x D_MODEL], Wdown [D_MODEL x D_FF].
                let fmts: [(&str, i32); 7] = if qwen {
                    [
                        ("q4_k", 0),
                        ("q4_0", 3),
                        ("q6_k", 2),
                        ("q4_k", 0),
                        ("q4_k", 0),
                        ("q8_0", 1),
                        ("q6_k", 2),
                    ]
                } else {
                    [("q4_k", 0); 7]
                };
                let lay = |i: usize| {
                    LAYOUTS
                        .iter()
                        .find(|l| l.name == fmts[i].0)
                        .expect("block probe layout")
                };
                let mv = |i: usize| cpu_matvec_for(fmts[i].0);
                let sd = variant << 16;
                let wq = gen_quant_bytes(lay(0), d_q, D_MODEL, 0x1111 ^ sd);
                let wk = gen_quant_bytes(lay(1), d_kv, D_MODEL, 0x2222 ^ sd);
                let wv = gen_quant_bytes(lay(2), d_kv, D_MODEL, 0x3333 ^ sd);
                let wo = gen_quant_bytes(lay(3), D_MODEL, d_q, 0x4444 ^ sd);
                let wgate = gen_quant_bytes(lay(4), D_FF, D_MODEL, 0x5555 ^ sd);
                let wup = gen_quant_bytes(lay(5), D_FF, D_MODEL, 0x6666 ^ sd);
                let wdown = gen_quant_bytes(lay(6), D_MODEL, D_FF, 0x7777 ^ sd);
                let mut rng = XorShift(0xDEC0DE);
                let hidden0: Vec<f32> = (0..D_MODEL).map(|_| rng.f32_pm(0.6)).collect();
                let attn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
                let ffn_norm: Vec<f32> = (0..D_MODEL).map(|_| 0.5 + rng.f32_pm(0.2)).collect();
                let inv_freq: Vec<f32> = (0..half)
                    .map(|j| 1.0f32 / THETA.powf(2.0 * j as f32 / HEAD_DIM as f32))
                    .collect();
                let q_hn: Vec<f32> = (0..HEAD_DIM).map(|_| 0.8 + rng.f32_pm(0.3)).collect();
                let k_hn: Vec<f32> = (0..HEAD_DIM).map(|_| 0.8 + rng.f32_pm(0.3)).collect();
                let b_q: Vec<f32> = (0..d_q).map(|_| rng.f32_pm(0.3)).collect();
                let b_k: Vec<f32> = (0..d_kv).map(|_| rng.f32_pm(0.3)).collect();
                let b_v: Vec<f32> = (0..d_kv).map(|_| rng.f32_pm(0.3)).collect();
                // F32 KV history [0,POS) per kv-head (head-major) — exact, no
                // rounding (the MLX mirror is f32). Rows >= POS stay zero; the block
                // writes row POS itself.
                let mirror_elems = N_KV * MAX_CTX * HEAD_DIM;
                let mut k_hist = vec![0f32; mirror_elems];
                let mut v_hist = vec![0f32; mirror_elems];
                for h in 0..N_KV {
                    for t in 0..POS {
                        for d in 0..HEAD_DIM {
                            let idx = (h * MAX_CTX + t) * HEAD_DIM + d;
                            k_hist[idx] = rng.f32_pm(0.6);
                            v_hist[idx] = rng.f32_pm(0.6);
                        }
                    }
                }
                // ---- CPU reference (identical op sequence, all f32) ----
                let rope = |qk: &mut [f32], nh: usize| {
                    for hh in 0..nh {
                        let base = hh * HEAD_DIM;
                        for j in 0..half {
                            let angle = POS as f32 * inv_freq[j];
                            let (s, c) = angle.sin_cos();
                            let x0 = qk[base + j];
                            let x1 = qk[base + j + half];
                            qk[base + j] = x0 * c - x1 * s;
                            qk[base + j + half] = x0 * s + x1 * c;
                        }
                    }
                };
                let mut hnorm = vec![0f32; D_MODEL];
                k::rmsnorm_f32_row(&hidden0, &attn_norm, &mut hnorm, EPS);
                let mut q_ref = vec![0f32; d_q];
                let mut k_ref = vec![0f32; d_kv];
                let mut v_ref = vec![0f32; d_kv];
                mv(0)(&wq, &hnorm, &mut q_ref, d_q, D_MODEL);
                mv(1)(&wk, &hnorm, &mut k_ref, d_kv, D_MODEL);
                mv(2)(&wv, &hnorm, &mut v_ref, d_kv, D_MODEL);
                if qwen {
                    for (row, b) in [(&mut q_ref, &b_q), (&mut k_ref, &b_k), (&mut v_ref, &b_v)] {
                        for (x, y) in row.iter_mut().zip(b.iter()) {
                            *x += y;
                        }
                    }
                    let mut tmp = vec![0f32; HEAD_DIM];
                    for (row, w, nh) in [(&mut q_ref, &q_hn, N_HEADS), (&mut k_ref, &k_hn, N_KV)] {
                        for h in 0..nh {
                            let s = &mut row[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                            k::rmsnorm_f32_row(s, w, &mut tmp, EPS);
                            s.copy_from_slice(&tmp);
                        }
                    }
                }
                rope(&mut q_ref, N_HEADS);
                rope(&mut k_ref, N_KV);
                // The full f32 KV cache the reference flash reads: history [0,POS) +
                // the new (post-RoPE K / plain V) at POS — matching exactly what the
                // device mirror holds after the block's KV-write.
                let mut kcache = k_hist.clone();
                let mut vcache = v_hist.clone();
                for h in 0..N_KV {
                    for d in 0..HEAD_DIM {
                        let idx = (h * MAX_CTX + POS) * HEAD_DIM + d;
                        kcache[idx] = k_ref[h * HEAD_DIM + d];
                        vcache[idx] = v_ref[h * HEAD_DIM + d];
                    }
                }
                // The llama-style layer runs in that family's stored layout: its q / k rows
                // and the K history INTERLEAVED (2i + j for half-split j·hd/2 + i), rotated
                // as such (`rope_interleaved`). The reference stays half-split: the residual
                // is the same to float order (the attention's dots over permuted dims).
                let il = !qwen;
                let il_rows = |w: &[u8], i: usize| {
                    if il {
                        let row = D_MODEL / lay(i).block_elems * lay(i).block_bytes;
                        rope_il_perm(w, row, HEAD_DIM)
                    } else {
                        w.to_vec()
                    }
                };
                // Allocate device weights + the F32 KV mirror ONCE. q_ref/k_ref/v_ref/
                // kcache/vcache above are case-independent; the per-case loop only
                // recomputes the attention + downstream reference and resets
                // `hidden_dev`. The mirror history [0,POS) is uploaded once and the
                // block only overwrites row POS (deterministic from the reset hidden),
                // so no re-seed is needed between cases.
                if let (
                    Some(bwq),
                    Some(bwk),
                    Some(bwv),
                    Some(bwo),
                    Some(bwg),
                    Some(bwu),
                    Some(bwd),
                    Some(mut kmir),
                    Some(mut vmir),
                ) = (
                    mk::MlxDeviceBuffer::from_host(&fs, &il_rows(&wq, 0)),
                    mk::MlxDeviceBuffer::from_host(&fs, &il_rows(&wk, 1)),
                    mk::MlxDeviceBuffer::from_host(&fs, &wv),
                    mk::MlxDeviceBuffer::from_host(&fs, &wo),
                    mk::MlxDeviceBuffer::from_host(&fs, &wgate),
                    mk::MlxDeviceBuffer::from_host(&fs, &wup),
                    mk::MlxDeviceBuffer::from_host(&fs, &wdown),
                    mk_upload_f32(
                        &fs,
                        &if il {
                            rope_il_perm(&k_hist, 1, HEAD_DIM)
                        } else {
                            k_hist.clone()
                        },
                    ),
                    mk_upload_f32(&fs, &v_hist),
                ) {
                    // Three cases drive the ONE `attn:dev_resident_block_mlx` verdict:
                    //   (0, 0.0)            passthrough — must stay bit-identical.
                    //   (MLX_DEV_WINDOW, 0.0) SWA — kv_len=6, so window=3 trims.
                    //   (0, 50.0)           Gemma2 attention-logit softcap (real value).
                    // The CPU reference applies the same via `gqa_attention_one_step_
                    // capped_windowed`; grade the residual DELTA so the shared input
                    // residual can't mask a window/cap miscompute. WRITE-BLIND (Metal
                    // is Apple-only) — validated on-device later via `--metal-parity`.
                    let cases: [(u32, f32); 3] =
                        [(0, 0.0), (MLX_DEV_WINDOW as u32, 0.0), (0, 50.0)];
                    // Every case twice: on the base matvecs, then with the fast decode
                    // matvecs allowed (`rsl_mlx_fast.metal`; the block takes them through
                    // `mlx_block_mv` wherever their pipeline built) — one verdict covers the
                    // block whichever the forward pass's mask picks.
                    let fast_decode =
                        (0..mk::FAST_FORMATS.len()).fold(0, |m, i| m | mk::fast_decode_bit(i));
                    let runs = [0u32, fast_decode]
                        .into_iter()
                        .flat_map(|m| cases.map(|c| (m, c)));
                    for (mask, (window, softcap)) in runs {
                        // CPU reference attention + o-proj + residual + post-norm + FFN.
                        let mut attn_ref = vec![0f32; d_q];
                        k::gqa_attention_one_step_capped_windowed(
                            &q_ref,
                            &kcache,
                            &vcache,
                            &mut attn_ref,
                            N_HEADS,
                            N_KV,
                            HEAD_DIM,
                            MAX_CTX,
                            kv_len,
                            window as usize,
                            softcap,
                        );
                        let mut o_ref = vec![0f32; D_MODEL];
                        mv(3)(&wo, &attn_ref, &mut o_ref, D_MODEL, d_q);
                        let mut hidden_ref = hidden0.clone();
                        for i in 0..D_MODEL {
                            hidden_ref[i] += o_ref[i];
                        }
                        let mut hnorm2_ref = vec![0f32; D_MODEL];
                        k::rmsnorm_f32_row(&hidden_ref, &ffn_norm, &mut hnorm2_ref, EPS);
                        let mut gate_ref = vec![0f32; D_FF];
                        let mut up_ref = vec![0f32; D_FF];
                        mv(4)(&wgate, &hnorm2_ref, &mut gate_ref, D_FF, D_MODEL);
                        mv(5)(&wup, &hnorm2_ref, &mut up_ref, D_FF, D_MODEL);
                        let mut act_ref = vec![0f32; D_FF];
                        k::silu_mul_f32(&gate_ref, &up_ref, &mut act_ref);
                        let mut ffn_out_ref = vec![0f32; D_MODEL];
                        mv(6)(&wdown, &act_ref, &mut ffn_out_ref, D_MODEL, D_FF);
                        for i in 0..D_MODEL {
                            hidden_ref[i] += ffn_out_ref[i];
                        }
                        if !hidden_ref.iter().all(|v| v.is_finite()) {
                            early = Some(("SKIP", "cpu-reference-nonfinite".to_string()));
                            break;
                        }
                        let mut hidden_dev = hidden0.clone();
                        let mut hnorm2_dev = vec![0f32; D_MODEL];
                        let mut k_row_dev = vec![0f32; d_kv];
                        let mut v_row_dev = vec![0f32; d_kv];
                        // SAFETY: weights/FFN weights/mirror are live device buffers on
                        // `fs`; the host slices are sized to the dims; kq/kk/kv/ko + FFN
                        // codes = this variant's formats; the head norms / biases are
                        // head_dim / d_q / d_kv long; the block syncs before returning. The
                        // dense-FFN tuple exercises the FFN path. window/softcap = this case.
                        mk::set_fast_mask(mask);
                        let res = unsafe {
                            mk::decode_attn_block_f32(
                                &fs,
                                bwq.as_ptr(),
                                fmts[0].1,
                                bwk.as_ptr(),
                                fmts[1].1,
                                bwv.as_ptr(),
                                fmts[2].1,
                                bwo.as_ptr(),
                                fmts[3].1,
                                Some((
                                    bwg.as_ptr(),
                                    fmts[4].1,
                                    bwu.as_ptr(),
                                    fmts[5].1,
                                    bwd.as_ptr(),
                                    fmts[6].1,
                                    D_FF as u32,
                                )),
                                attn_norm.as_ptr(),
                                ffn_norm.as_ptr(),
                                inv_freq.as_ptr(),
                                if qwen {
                                    q_hn.as_ptr()
                                } else {
                                    std::ptr::null()
                                },
                                if qwen {
                                    k_hn.as_ptr()
                                } else {
                                    std::ptr::null()
                                },
                                if qwen {
                                    [b_q.as_ptr(), b_k.as_ptr(), b_v.as_ptr()]
                                } else {
                                    [std::ptr::null(); 3]
                                },
                                hidden_dev.as_mut_ptr(),
                                hnorm2_dev.as_mut_ptr(),
                                k_row_dev.as_mut_ptr(),
                                v_row_dev.as_mut_ptr(),
                                kmir.as_mut_ptr(),
                                vmir.as_mut_ptr(),
                                N_HEADS as u32,
                                N_KV as u32,
                                HEAD_DIM as u32,
                                D_MODEL as u32,
                                POS as u32,
                                MAX_CTX as u32,
                                kv_len as u32,
                                EPS,
                                window as i32,
                                softcap,
                                il,
                            )
                        };
                        mk::set_fast_mask(saved_mask);
                        match res {
                            // `ffn_ran` must be true — dispatchable Q4_K FFN weights are
                            // supplied. Grade the residual DELTA so the shared input
                            // residual can't mask a miscompute.
                            Ok((true, ffn_ran)) => {
                                if !ffn_ran {
                                    early = Some(("MISCOMPUTE", "ffn-leg-did-not-run".to_string()));
                                    break;
                                }
                                let gpu_delta: Vec<f32> = hidden_dev
                                    .iter()
                                    .zip(&hidden0)
                                    .map(|(h, h0)| h - h0)
                                    .collect();
                                let cpu_delta: Vec<f32> = hidden_ref
                                    .iter()
                                    .zip(&hidden0)
                                    .map(|(h, h0)| h - h0)
                                    .collect();
                                let (cos, max_rel) = compare(&gpu_delta, &cpu_delta);
                                worst_cos = worst_cos.min(cos);
                                worst_rel = worst_rel.max(max_rel);
                            }
                            Ok((false, _)) => {
                                early = Some(("SKIP", "block-declined".to_string()));
                                break;
                            }
                            Err(e) => {
                                early = Some(("KERNEL_ERR", format!("{e:?}")));
                                break;
                            }
                        }
                    }
                } else {
                    early = Some(("SKIP", "device-alloc-failed".to_string()));
                }
            }
            mk::set_fast_mask(saved_mask);
            match early {
                Some((verdict, detail)) => {
                    cu_emit(name, verdict, &detail);
                    *counts.entry(verdict).or_default() += 1;
                }
                None => {
                    let key: &'static str = if worst_cos > 0.995 && worst_rel < 0.10 {
                        "OK"
                    } else {
                        "MISCOMPUTE"
                    };
                    *counts.entry(key).or_default() += 1;
                    cu_emit(
                        name,
                        key,
                        &format!(
                            "cos={worst_cos:.6} max_rel={worst_rel:.4} \
                                 (pass+swa{MLX_DEV_WINDOW}+cap50 x llama (interleaved RoPE) / qwen variants, base + \
                                 fast matvecs)"
                        ),
                    );
                }
            }
        }
    }

    // `hyb:dev_mlx`: the hybrid (qwen35) forward's own kernels against the CPU reference the
    // SYCL probe uses. Its projections are the base / fast matvecs and GEMMs graded above.
    {
        let name = rustllama_tuner::VERDICT_HYB_DEV_MLX;
        let started = Instant::now();
        let (key, detail): (&'static str, String) = match mk::MlxStream::create(0) {
            Some(s) if mk::hyb::available(&s) => {
                let dev = MlxHybProbe {
                    s: &s,
                    open: std::cell::Cell::new(false),
                };
                let r = hyb_kernel_check(&dev);
                let _ = dev.sync();
                let ms = started.elapsed().as_millis();
                match r {
                    Err(e) => ("KERNEL_ERR", format!("{e} ms={ms}")),
                    Ok((cos, err, timing)) => (
                        if hyb_check_ok(cos, err) {
                            "OK"
                        } else {
                            "MISCOMPUTE"
                        },
                        format!(
                            "cos={cos:.6} err={err:.1e} (conv, delta rule, gated norm, attn post / gate / flash); {timing}; ms={ms}"
                        ),
                    ),
                }
            }
            _ => (
                "SKIP",
                "the hybrid kernel library did not build".to_string(),
            ),
        };
        cu_emit(name, key, &detail);
        *counts.entry(key).or_default() += 1;
    }

    println!();
    let summary: Vec<String> = counts.iter().map(|(k, v)| format!("{k}={v}")).collect();
    println!("summary: {}", summary.join("  "));
    let bad = counts.get("MISCOMPUTE").copied().unwrap_or(0)
        + counts.get("KERNEL_ERR").copied().unwrap_or(0);
    if bad > 0 {
        println!(
            "\n{bad} Metal kernel(s) diverged from the CPU reference or failed to launch — \
             investigate before trusting the Metal backend (these kernels were authored \
             write-blind on a non-Apple host; this harness is their first real check)."
        );
    } else if counts.get("OK").copied().unwrap_or(0) > 0 {
        println!("\nall exercised Metal kernels match the CPU reference on this device.");
    }
    Ok(())
}

// =====================================================================
// NPU compute-offload parity (`rustllama doctor --npu-parity`)
// =====================================================================

/// Grade the NPU MatMul offloads (Phase 5) against the CPU reference — Intel
/// (OpenVINO) and AMD (ONNX Runtime + VitisAI). Each SKIPs cleanly off its
/// vendor's NPU / runtime. The first real numeric validation of the write-blind
/// offload paths (the dispatch verdicts auto-enable each only on OK).
pub fn run_npu_parity() -> anyhow::Result<()> {
    fn report(label: &str, r: rustllama_npu::NpuParity, verdict_name: &str) -> &'static str {
        if !r.supported {
            println!("  {label:<22} SKIP        no NPU device / runtime not loaded");
            return "SKIP";
        }
        let v = if r.pass { "OK" } else { "MISCOMPUTE" };
        println!(
            "  {label:<22} {v:<11} cos={:.6} max_rel={:.4}",
            r.cos, r.max_rel
        );
        let _ = verdict_name;
        if r.pass {
            "OK"
        } else {
            "MISCOMPUTE"
        }
    }

    println!("NPU compute-offload parity (Phase 5)");
    let intel = report(
        "intel matmul:f32",
        rustllama_npu::npu_matmul_parity(),
        "npu:matmul_f32",
    );
    let amd = report(
        "amd   matmul:f32",
        rustllama_npu::amd_npu_matmul_parity(),
        "npu:amd_matmul_f32",
    );

    let any_ok = intel == "OK" || amd == "OK";
    let any_bad = intel == "MISCOMPUTE" || amd == "MISCOMPUTE";
    if any_bad {
        println!(
            "\nsummary: MISCOMPUTE — an NPU MatMul offload disagrees with the CPU \
             reference; that dispatch stays fail-closed (offload off)."
        );
    } else if any_ok {
        println!(
            "\nsummary: OK — the NPU MatMul offload matches the CPU reference; the \
             dispatch verdict can auto-enable it."
        );
    } else {
        println!("\nsummary: SKIP (no NPU offload available on this host)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{allclose_grade, GRAPH_ALLCLOSE_ABS_TOL};

    /// The artifact that triggered the fix: a whole-layer output identical
    /// except one element where the reference is ≈ 0 and the device differs by
    /// ~1e-3 (an f32 reduce-order noise). `compare()`'s bare `max_rel` reads
    /// ≈ 0.999 here (1e-3 / 1e-3) — a FALSE MISCOMPUTE — but allclose PASSES it
    /// because |g-c| ≤ abs_tol, and cos stays ≈ 1.0.
    #[test]
    fn allclose_passes_near_zero_reference_reduce_noise() {
        let cpu = [1.0f32, -2.0, 0.5, 1e-6];
        let gpu = [1.0f32, -2.0, 0.5, 1.0e-3];
        let (cos, within, worst_abs, _frac) =
            allclose_grade(&gpu, &cpu, GRAPH_ALLCLOSE_ABS_TOL, 0.15);
        assert!(
            within,
            "near-zero-reference reduce noise must be within tolerance"
        );
        assert!(cos > 0.99, "cos must stay high (output is correct): {cos}");
        assert!(worst_abs < GRAPH_ALLCLOSE_ABS_TOL, "worst_abs={worst_abs}");

        // Cross-check: the OLD bare-max_rel grade would FALSE-POSITIVE here.
        let (_c, old_max_rel) = super::compare(&gpu, &cpu);
        assert!(
            old_max_rel > 0.15,
            "sanity: the old max_rel grade would (wrongly) fail this: {old_max_rel}"
        );
    }

    /// A genuine element error (ref = 1.0, gpu = 1.3) exceeds `abs_tol +
    /// rel_tol*|c|` and must FAIL — allclose is not a blanket pass.
    #[test]
    fn allclose_fails_real_element_error() {
        let cpu = [1.0f32, 2.0, 3.0];
        let gpu = [1.3f32, 2.0, 3.0];
        // Whole-layer tolerance (rel_tol = 0.15): allowed = 5e-3 + 0.15 = 0.155,
        // and 0.3 > 0.155 → out of tolerance.
        let (_cos, within, worst_abs, tol_frac) =
            allclose_grade(&gpu, &cpu, GRAPH_ALLCLOSE_ABS_TOL, 0.15);
        assert!(!within, "a 30% element error must be out of tolerance");
        assert!((worst_abs - 0.3).abs() < 1e-6, "worst_abs={worst_abs}");
        assert!(tol_frac > 1.0, "tol budget must be exceeded: {tol_frac}");
    }

    /// Identical vectors pass with cos = 1.0 and zero error.
    #[test]
    fn allclose_passes_identical() {
        let v = [0.0f32, 1.0, -3.5, 42.0];
        let (cos, within, worst_abs, tol_frac) =
            allclose_grade(&v, &v, GRAPH_ALLCLOSE_ABS_TOL, 0.10);
        assert!(within);
        assert!((cos - 1.0).abs() < 1e-12, "cos={cos}");
        assert_eq!(worst_abs, 0.0);
        assert_eq!(tol_frac, 0.0);
    }
}
