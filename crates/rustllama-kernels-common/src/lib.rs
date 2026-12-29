//! What every GPU kernel backend shares, in one place instead of one copy a backend.
//!
//! - [`PackedKind`]: the packed (GGUF block) weight kinds a device matvec cache uploads
//!   and dispatches — CUDA's and Metal's caches had byte-identical copies of the enum
//!   and its layout math (`CudaPackedKind`, `MlxPackedKind`, now aliases of this one).
//! - [`BlockFmt`]: the format codes the device-resident decode / prefill blocks take
//!   across the FFI. SYCL and Metal had numbered them differently past code 3; one table
//!   now, and its C header ([`formats_header`], `rsl_formats.h`) is what the C++ / ObjC++
//!   sources switch on, so the numbers cannot drift apart again.
//! - [`build_support`]: the kernel crates' build-script helpers (the IQ codebook tables
//!   generated from rustllama-gguf's sources, the kernel-source hash, the shared-library
//!   copy) — three copies of each before.
//!
//! std only and toolchain-free: a normal dependency of the kernel crates and of
//! rustllama-models, and a build dependency of the kernel crates.

pub mod build_support;

/// A packed quant a device matvec cache can upload and dispatch. Variant names match the
/// GGUF quant names; each backend maps them to its own kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum PackedKind {
    Ptq1_0,
    Q8_0,
    Q4_K,
    Q6_K,
    // K-quants
    Q5_K,
    Q2_K,
    Q8_K,
    // Legacy (per-block scale) quants
    Q4_0,
    Q5_0,
    Q4_1,
    Q5_1,
    // IQ codebook / grid quants
    Iq4_Nl,
    Iq4_Xs,
    Iq2_Xxs,
    Iq2_Xs,
    Iq2_S,
    Iq3_Xxs,
    Iq3_S,
    Iq1_S,
    Iq1_M,
    // NVIDIA FP4 (E2M1 + FP8 E4M3 per-16 scale)
    Nvfp4,
    // GGUF type 40 NVFP4 as stored: 36-byte blocks of 64 (four E4M3 scales, four code runs)
    Nvfp4Ggml,
    // OCP Microscaling FP4/FP6/FP8 (E8M0 shared scale, 32-elem blocks)
    Mxfp4,
    Mxfp6,
    Mxfp8,
    // GGUF type 39 MXFP4 as stored: 17-byte blocks of 32 (the E8M0 scale, then IQ4_NL's
    // nibble order)
    Mxfp4Ggml,
    // 3-bit K-quant
    Q3_K,
    // PrismML Bonsai 2-bit
    Pq2_0,
    // GGUF type 42: 18-byte blocks of 64 (an f16 d, then 2-bit codes four a byte;
    // weight d·(code − 1))
    Q2_0,
    // Apple MLX affine, re-laid at load (`rustllama_gguf::ma`): blocks of 64 weights of one
    // row, an f16 scale and bias, then the codes (w = s·q + b). 2 / 3 / 4 / 5 / 6 / 8 bits.
    Ma2,
    Ma3,
    Ma4,
    Ma5,
    Ma6,
    Ma8,
}

impl PackedKind {
    /// K must be a multiple of this for the kernel's block layout.
    pub fn k_alignment(self) -> usize {
        use PackedKind::*;
        match self {
            Nvfp4 => 16,
            Nvfp4Ggml | Q2_0 | Ma2 | Ma3 | Ma4 | Ma5 | Ma6 | Ma8 => 64,
            Q8_0 | Q4_0 | Q5_0 | Q4_1 | Q5_1 | Iq4_Nl | Mxfp4 | Mxfp4Ggml | Mxfp6 | Mxfp8 => 32,
            Ptq1_0 | Pq2_0 => 128,
            Q4_K | Q6_K | Q5_K | Q2_K | Q8_K | Q3_K | Iq4_Xs | Iq2_Xxs | Iq2_Xs | Iq2_S
            | Iq3_Xxs | Iq3_S | Iq1_S | Iq1_M => 256,
        }
    }

    /// Bytes per row for a K-wide weight row in this quant's layout.
    pub fn row_bytes(self, k: usize) -> usize {
        use PackedKind::*;
        match self {
            Ptq1_0 => (k / 128) * 28,
            Q8_0 => (k / 32) * 34,
            Q4_K => (k / 256) * 144,
            Q6_K => (k / 256) * 210,
            Q5_K => (k / 256) * 176,
            Q2_K => (k / 256) * 84,
            Q8_K => (k / 256) * 292,
            Q4_0 => (k / 32) * 18,
            Q5_0 => (k / 32) * 22,
            Q4_1 => (k / 32) * 20,
            Q5_1 => (k / 32) * 24,
            Iq4_Nl => (k / 32) * 18,
            Iq4_Xs => (k / 256) * 136,
            Iq2_Xxs => (k / 256) * 66,
            Iq2_Xs => (k / 256) * 74,
            Iq2_S => (k / 256) * 82,
            Iq3_Xxs => (k / 256) * 98,
            Iq3_S => (k / 256) * 110,
            Iq1_S => (k / 256) * 50,
            Iq1_M => (k / 256) * 56,
            Nvfp4 => (k / 16) * 9,
            Nvfp4Ggml => (k / 64) * 36,
            Mxfp4 | Mxfp4Ggml => (k / 32) * 17,
            Mxfp6 => (k / 32) * 25,
            Mxfp8 => (k / 32) * 33,
            Q3_K => (k / 256) * 110,
            Pq2_0 => (k / 128) * 34,
            Q2_0 => (k / 64) * 18,
            Ma2 => (k / 64) * 20,
            Ma3 => (k / 64) * 28,
            Ma4 => (k / 64) * 36,
            Ma5 => (k / 64) * 44,
            Ma6 => (k / 64) * 52,
            Ma8 => (k / 64) * 68,
        }
    }
}

/// A weight format of the device-resident decode / prefill blocks, by the code passed to
/// them across the FFI (`RSL_FMT_*` in `rsl_formats.h`). SYCL's blocks take every code
/// (each where its verdict passed), Metal's `0..=18` (the GGUF formats its base matvec
/// library has; types 39 / 40 / 42 are re-laid at load where Metal runs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum BlockFmt {
    Q4K = 0,
    Q8_0 = 1,
    Q6K = 2,
    Q4_0 = 3,
    Q4_1 = 4,
    Q5_0 = 5,
    Q5_1 = 6,
    Iq4Nl = 7,
    Iq4Xs = 8,
    Q5K = 9,
    Q3K = 10,
    Q2K = 11,
    Iq3S = 12,
    Iq3Xxs = 13,
    Iq2Xxs = 14,
    Iq2Xs = 15,
    Iq2S = 16,
    Iq1S = 17,
    Iq1M = 18,
    /// GGUF type 39 MXFP4 as stored (gpt-oss).
    Mxfp4G = 19,
    /// GGUF type 40 NVFP4 as stored (Inkling's experts).
    Nvfp4G = 20,
    /// GGUF type 42 Q2_0.
    Q2_0 = 21,
    /// Apple MLX affine (`rustllama_gguf::ma`; GGUF ids 1040..1045): 64 weights a block, an
    /// f16 scale + bias, then 2 / 3 / 4 / 5 / 6 / 8-bit codes.
    Ma2 = 22,
    Ma3 = 23,
    Ma4 = 24,
    Ma5 = 25,
    Ma6 = 26,
    Ma8 = 27,
    /// Strata S_K quantization formats (compact MoE experts).
    /// Each is a superblock-based format with variable byte sizes per 256 weights.
    Sk1_5 = 28,  // Ternary base-3, 58 bytes/superblock
    Sk2_K = 29,  // 2-bit unsigned, 70 bytes/superblock
    Sk3_K = 30,  // 3-bit split representation, 102 bytes/superblock
    Sk4_K = 31,  // 4-bit nibble-packed, 134 bytes/superblock (PRIORITY)
    Sk5_K = 32,  // 5-bit split representation, 166 bytes/superblock
    Sk6_K = 33,  // 6-bit split representation, 198 bytes/superblock
    Sk2_E8P = 34, // 2-bit with E8P codebook, 70 bytes/superblock
    Sk8_K = 35,  // Direct int8, 262 bytes/superblock (PRIORITY)
}

impl BlockFmt {
    /// Every format, in code order (`ALL[c].code() == c`).
    pub const ALL: [BlockFmt; 36] = [
        BlockFmt::Q4K,
        BlockFmt::Q8_0,
        BlockFmt::Q6K,
        BlockFmt::Q4_0,
        BlockFmt::Q4_1,
        BlockFmt::Q5_0,
        BlockFmt::Q5_1,
        BlockFmt::Iq4Nl,
        BlockFmt::Iq4Xs,
        BlockFmt::Q5K,
        BlockFmt::Q3K,
        BlockFmt::Q2K,
        BlockFmt::Iq3S,
        BlockFmt::Iq3Xxs,
        BlockFmt::Iq2Xxs,
        BlockFmt::Iq2Xs,
        BlockFmt::Iq2S,
        BlockFmt::Iq1S,
        BlockFmt::Iq1M,
        BlockFmt::Mxfp4G,
        BlockFmt::Nvfp4G,
        BlockFmt::Q2_0,
        BlockFmt::Ma2,
        BlockFmt::Ma3,
        BlockFmt::Ma4,
        BlockFmt::Ma5,
        BlockFmt::Ma6,
        BlockFmt::Ma8,
        BlockFmt::Sk1_5,
        BlockFmt::Sk2_K,
        BlockFmt::Sk3_K,
        BlockFmt::Sk4_K,
        BlockFmt::Sk5_K,
        BlockFmt::Sk6_K,
        BlockFmt::Sk2_E8P,
        BlockFmt::Sk8_K,
    ];

    /// Every code's bit (`1 << code`): the code masks the FFIs carry (the blocks' int8
    /// codes in flag bits 8.., `RSL_FMT_MASK` in C++).
    pub const MASK: u64 = (1u64 << Self::ALL.len()) - 1;

    /// The code the blocks take.
    pub fn code(self) -> i32 {
        self as i32
    }

    /// The format with this code.
    pub fn from_code(code: i32) -> Option<BlockFmt> {
        usize::try_from(code)
            .ok()
            .and_then(|c| Self::ALL.get(c).copied())
    }

    /// The packed kind of this format's weights.
    pub fn packed_kind(self) -> PackedKind {
        match self {
            BlockFmt::Q4K => PackedKind::Q4_K,
            BlockFmt::Q8_0 => PackedKind::Q8_0,
            BlockFmt::Q6K => PackedKind::Q6_K,
            BlockFmt::Q4_0 => PackedKind::Q4_0,
            BlockFmt::Q4_1 => PackedKind::Q4_1,
            BlockFmt::Q5_0 => PackedKind::Q5_0,
            BlockFmt::Q5_1 => PackedKind::Q5_1,
            BlockFmt::Iq4Nl => PackedKind::Iq4_Nl,
            BlockFmt::Iq4Xs => PackedKind::Iq4_Xs,
            BlockFmt::Q5K => PackedKind::Q5_K,
            BlockFmt::Q3K => PackedKind::Q3_K,
            BlockFmt::Q2K => PackedKind::Q2_K,
            BlockFmt::Iq3S => PackedKind::Iq3_S,
            BlockFmt::Iq3Xxs => PackedKind::Iq3_Xxs,
            BlockFmt::Iq2Xxs => PackedKind::Iq2_Xxs,
            BlockFmt::Iq2Xs => PackedKind::Iq2_Xs,
            BlockFmt::Iq2S => PackedKind::Iq2_S,
            BlockFmt::Iq1S => PackedKind::Iq1_S,
            BlockFmt::Iq1M => PackedKind::Iq1_M,
            BlockFmt::Mxfp4G => PackedKind::Mxfp4Ggml,
            BlockFmt::Nvfp4G => PackedKind::Nvfp4Ggml,
            BlockFmt::Q2_0 => PackedKind::Q2_0,
            BlockFmt::Ma2 => PackedKind::Ma2,
            BlockFmt::Ma3 => PackedKind::Ma3,
            BlockFmt::Ma4 => PackedKind::Ma4,
            BlockFmt::Ma5 => PackedKind::Ma5,
            BlockFmt::Ma6 => PackedKind::Ma6,
            BlockFmt::Ma8 => PackedKind::Ma8,
            // S_K quantized expert formats (Strata container) - no direct PackedKind mapping
            // These are handled specially in the Strata loader and GPU kernels
            _ => PackedKind::Q4_K, // Fallback for now
        }
    }

    /// The format of a packed kind, where the blocks have one.
    pub fn of_packed_kind(kind: PackedKind) -> Option<BlockFmt> {
        Self::ALL.into_iter().find(|f| f.packed_kind() == kind)
    }

    /// Weights a block (the K alignment the blocks need).
    pub fn block_len(self) -> usize {
        self.packed_kind().k_alignment()
    }

    /// The lower-case GGUF name — the suffix of the per-format verdicts
    /// (`matvec:<name>`, `matvecb:<name>`, `gemm:w8a8_sycl:<name>`).
    pub fn name(self) -> &'static str {
        match self {
            BlockFmt::Q4K => "q4_k",
            BlockFmt::Q8_0 => "q8_0",
            BlockFmt::Q6K => "q6_k",
            BlockFmt::Q4_0 => "q4_0",
            BlockFmt::Q4_1 => "q4_1",
            BlockFmt::Q5_0 => "q5_0",
            BlockFmt::Q5_1 => "q5_1",
            BlockFmt::Iq4Nl => "iq4_nl",
            BlockFmt::Iq4Xs => "iq4_xs",
            BlockFmt::Q5K => "q5_k",
            BlockFmt::Q3K => "q3_k",
            BlockFmt::Q2K => "q2_k",
            BlockFmt::Iq3S => "iq3_s",
            BlockFmt::Iq3Xxs => "iq3_xxs",
            BlockFmt::Iq2Xxs => "iq2_xxs",
            BlockFmt::Iq2Xs => "iq2_xs",
            BlockFmt::Iq2S => "iq2_s",
            BlockFmt::Iq1S => "iq1_s",
            BlockFmt::Iq1M => "iq1_m",
            BlockFmt::Mxfp4G => "mxfp4g",
            BlockFmt::Nvfp4G => "nvfp4g",
            BlockFmt::Q2_0 => "q2_0",
            BlockFmt::Ma2 => "ma2",
            BlockFmt::Ma3 => "ma3",
            BlockFmt::Ma4 => "ma4",
            BlockFmt::Ma5 => "ma5",
            BlockFmt::Ma6 => "ma6",
            BlockFmt::Ma8 => "ma8",
            // S_K quantized expert formats (Strata container)
            BlockFmt::Sk1_5 => "sk1_5",
            BlockFmt::Sk2_K => "sk2_k",
            BlockFmt::Sk3_K => "sk3_k",
            BlockFmt::Sk4_K => "sk4_k",
            BlockFmt::Sk5_K => "sk5_k",
            BlockFmt::Sk6_K => "sk6_k",
            BlockFmt::Sk2_E8P => "sk2_e8p",
            BlockFmt::Sk8_K => "sk8_k",
        }
    }
}

/// `rsl_formats.h`: one `#define RSL_FMT_<NAME> <code>` a [`BlockFmt`] (+ `RSL_FMT_COUNT`),
/// valid C, C++, ObjC++, SYCL and Metal. The kernel crates' build scripts write it into
/// their `OUT_DIR`, which every kernel compile has on its include path.
pub fn formats_header() -> String {
    let mut h = String::from(
        "// AUTO-GENERATED from rustllama-kernels-common's BlockFmt by the kernel crate's\n\
         // build.rs. Do not edit: the device blocks' weight format codes, one numbering\n\
         // for every backend.\n#pragma once\n",
    );
    for f in BlockFmt::ALL {
        h.push_str(&format!(
            "#define RSL_FMT_{} {}\n",
            f.name().to_ascii_uppercase(),
            f.code()
        ));
    }
    h.push_str(&format!("#define RSL_FMT_COUNT {}\n", BlockFmt::ALL.len()));
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_codes_are_dense_and_round_trip() {
        for (i, f) in BlockFmt::ALL.into_iter().enumerate() {
            assert_eq!(f.code(), i as i32);
            assert_eq!(BlockFmt::from_code(i as i32), Some(f));
            assert_eq!(BlockFmt::of_packed_kind(f.packed_kind()), Some(f));
        }
        assert_eq!(BlockFmt::from_code(-1), None);
        assert_eq!(BlockFmt::from_code(BlockFmt::ALL.len() as i32), None);
        assert_eq!(BlockFmt::of_packed_kind(PackedKind::Nvfp4), None);
    }

    #[test]
    fn header_defines_every_code() {
        let h = formats_header();
        assert!(h.contains("#define RSL_FMT_Q4_K 0\n"));
        assert!(h.contains("#define RSL_FMT_IQ3_S 12\n"));
        assert!(h.contains("#define RSL_FMT_IQ1_M 18\n"));
        assert!(h.contains("#define RSL_FMT_NVFP4G 20\n"));
        assert!(h.contains("#define RSL_FMT_Q2_0 21\n"));
        assert!(h.contains("#define RSL_FMT_MA2 22\n"));
        assert!(h.contains("#define RSL_FMT_MA8 27\n"));
        assert!(h.contains("#define RSL_FMT_COUNT 28\n"));
        assert_eq!(BlockFmt::MASK, 0x0FFF_FFFF);
    }

    #[test]
    fn layouts() {
        assert_eq!(PackedKind::Q4_K.row_bytes(2560), 10 * 144);
        assert_eq!(BlockFmt::Q8_0.block_len(), 32);
        assert_eq!(BlockFmt::Iq3S.block_len(), 256);
        assert_eq!(PackedKind::Q2_0.row_bytes(128), 36);
        assert_eq!(BlockFmt::Q2_0.block_len(), 64);
        assert_eq!(BlockFmt::Mxfp4G.packed_kind().row_bytes(64), 34);
        assert_eq!(PackedKind::Ma4.row_bytes(128), 72);
        assert_eq!(BlockFmt::Ma3.block_len(), 64);
        assert_eq!(BlockFmt::Ma8.packed_kind().row_bytes(64), 68);
    }
}
